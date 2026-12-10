// The path tracer's surface material on the GPU: a line-by-line port of PathTracerBSDF and the coat albedo table lookup in
// plugins/visualizer/src/PathTracerMaterial.cpp (a GGX dielectric coat over a diffuse base, with diffuse transmission through thin sheets).
// Any change there must be made here too; the radiance conformance tests compare them. Needs scene.glsl (materials) and the tables buffer
// MATERIAL_TABLES_BINDING (the coat albedo table, from pathtracer_material::coatAlbedoTables()), which the including shader defines.

layout(std430, set = 0, binding = MATERIAL_TABLES_BINDING) readonly buffer MaterialTables {
    float data[];
} tables_buf; // coat albedo values, then their cosine-weighted means, then the pixel filter's inverse distribution (see VulkanBackend)

const float PI = 3.14159265358979323846;
const float MINIMUM_ROUGHNESS = 0.03;
const int COAT_MU_COUNT = 64;
const int COAT_ROUGHNESS_COUNT = 32;
const int COAT_SPECULAR_COUNT = 9;
const uint COAT_AVERAGES_OFFSET = uint(COAT_MU_COUNT * COAT_ROUGHNESS_COUNT * COAT_SPECULAR_COUNT);
const uint FILTER_TABLE_OFFSET = COAT_AVERAGES_OFFSET + uint(COAT_ROUGHNESS_COUNT * COAT_SPECULAR_COUNT);

float luminanceOf(vec3 color) {
    return 0.2126 * color.x + 0.7152 * color.y + 0.0722 * color.z;
}

// Orthonormal tangent and bitangent completing a unit normal
void basisOf(vec3 normal, out vec3 tangent, out vec3 bitangent) {
    vec3 helper = (abs(normal.x) > 0.9) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    tangent = cross(helper, normal);
    tangent = tangent / length(tangent);
    bitangent = cross(normal, tangent);
}

// Unit direction distributed as the cosine about a normal
vec3 cosineDirection(vec3 normal, float u1, float u2) {
    vec3 tangent, bitangent;
    basisOf(normal, tangent, bitangent);
    float radius = sqrt(u1);
    float phi = 2.0 * PI * u2;
    return radius * cos(phi) * tangent + radius * sin(phi) * bitangent + sqrt(max(0.0, 1.0 - u1)) * normal;
}

float refractiveIndexOf(float f0) {
    float root = sqrt(min(max(f0, 0.0), 0.99));
    return (1.0 + root) / (1.0 - root);
}

float dielectricFresnel(float c, float eta) {
    c = min(max(c, 0.0), 1.0);
    float g_squared = eta * eta - 1.0 + c * c;
    if (g_squared <= 0.0) {
        return 1.0;
    }
    float g = sqrt(g_squared);
    float a = (g - c) / (g + c);
    float b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0);
    return 0.5 * a * a * (1.0 + b * b);
}

float ggxLambda(float mu, float alpha) {
    float mu_squared = max(mu * mu, 1e-12);
    float tan_squared = max(0.0, (1.0 - mu_squared) / mu_squared);
    return 0.5 * (-1.0 + sqrt(1.0 + alpha * alpha * tan_squared));
}

float ggxD(float mu_h, float alpha) {
    if (mu_h <= 0.0) {
        return 0.0;
    }
    float alpha_squared = alpha * alpha;
    float t = mu_h * mu_h * (alpha_squared - 1.0) + 1.0;
    return alpha_squared / (PI * t * t);
}

// Heitz (2018), "Sampling the GGX distribution of visible normals"
vec3 sampleVisibleNormal(vec3 view_local, float alpha, float u1, float u2) {
    vec3 stretched = vec3(alpha * view_local.x, alpha * view_local.y, view_local.z);
    stretched = stretched / length(stretched);
    float length_squared = stretched.x * stretched.x + stretched.y * stretched.y;
    vec3 t1 = (length_squared > 0.0) ? vec3(-stretched.y, stretched.x, 0.0) / sqrt(length_squared) : vec3(1.0, 0.0, 0.0);
    vec3 t2 = cross(stretched, t1);
    float radius = sqrt(u1);
    float phi = 2.0 * PI * u2;
    float p1 = radius * cos(phi);
    float p2 = radius * sin(phi);
    float s = 0.5 * (1.0 + stretched.z);
    p2 = (1.0 - s) * sqrt(max(0.0, 1.0 - p1 * p1)) + s * p2;
    vec3 normal_stretched = p1 * t1 + p2 * t2 + sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2)) * stretched;
    vec3 normal = vec3(alpha * normal_stretched.x, alpha * normal_stretched.y, max(0.0, normal_stretched.z));
    return normal / length(normal);
}

float alphaOfRoughness(float roughness) {
    float clamped = max(roughness, MINIMUM_ROUGHNESS);
    return clamped * clamped;
}

// The coat albedo table (CoatAlbedoTable): nodes at mu = t^3, roughness = minimum + (1 - minimum) t^2 and specular = t^2
float coatMuOf(int m) {
    float t = float(m) / float(COAT_MU_COUNT - 1);
    return max(1e-7, t * t * t);
}

float coatValue(int m, int r, int s) {
    return tables_buf.data[(s * COAT_ROUGHNESS_COUNT + r) * COAT_MU_COUNT + m];
}

void coatCell(float parameter, int count, out int lower, out float fraction) {
    float position = min(max(parameter, 0.0), 1.0) * float(count - 1);
    lower = min(int(position), count - 2);
    fraction = position - float(lower);
}

void coatLocate(float mu, float alpha, float f0, out int m0, out float fm, out int r0, out float fr, out int s0, out float fs) {
    float first_mu = coatMuOf(0);
    if (mu <= first_mu) {
        m0 = 0;
        fm = 0.0;
    } else {
        float unused;
        // std::cbrt on the CPU; the segment found is the same except at a node, where the interpolation is continuous
        coatCell(pow(min(mu, 1.0), 1.0 / 3.0), COAT_MU_COUNT, m0, unused);
        fm = min(max((mu - coatMuOf(m0)) / (coatMuOf(m0 + 1) - coatMuOf(m0)), 0.0), 1.0);
    }
    float roughness = sqrt(max(alpha, 0.0));
    coatCell(sqrt(max(roughness - MINIMUM_ROUGHNESS, 0.0) / (1.0 - MINIMUM_ROUGHNESS)), COAT_ROUGHNESS_COUNT, r0, fr);
    coatCell(sqrt(max(f0, 0.0) / 0.08), COAT_SPECULAR_COUNT, s0, fs);
}

float coatAlbedo(float mu, float alpha, float f0) {
    if (f0 <= 0.0) {
        return 0.0;
    }
    int m0, r0, s0;
    float fm, fr, fs;
    coatLocate(mu, alpha, f0, m0, fm, r0, fr, s0, fs);
    float result = 0.0;
    for (int ds = 0; ds < 2; ds++) {
        for (int dr = 0; dr < 2; dr++) {
            float weight = (ds != 0 ? fs : 1.0 - fs) * (dr != 0 ? fr : 1.0 - fr);
            result += weight * ((1.0 - fm) * coatValue(m0, r0 + dr, s0 + ds) + fm * coatValue(m0 + 1, r0 + dr, s0 + ds));
        }
    }
    return result;
}

float coatAlbedoAverage(float alpha, float f0) {
    if (f0 <= 0.0) {
        return 0.0;
    }
    int m0, r0, s0;
    float fm, fr, fs;
    coatLocate(1.0, alpha, f0, m0, fm, r0, fr, s0, fs);
    float result = 0.0;
    for (int ds = 0; ds < 2; ds++) {
        for (int dr = 0; dr < 2; dr++) {
            result += (ds != 0 ? fs : 1.0 - fs) * (dr != 0 ? fr : 1.0 - fr) * tables_buf.data[COAT_AVERAGES_OFFSET + uint((s0 + ds) * COAT_ROUGHNESS_COUNT + r0 + dr)];
        }
    }
    return result;
}

struct BSDF {
    vec3 outgoing;
    vec3 front; // facet normal on the outgoing side
    vec3 surface; // smooth normal on the outgoing side (the facet normal of a surface shaded as facets): it separates reflection from transmission
    vec3 shading;
    bool has_shading_normal;
    float mu_o;
    float alpha;
    float f0;
    vec3 diffuse_albedo;
    vec3 transmitted_albedo;
    float coat_out;
    float diffuse_normalization;
    float specular_probability;
    float diffuse_probability;
    float transmission_probability;
};

// PathTracerBSDF::PathTracerBSDF()
BSDF makeBSDF(uint material, vec3 albedo, vec3 facet_normal, vec3 smooth_normal, vec3 shading_normal, vec3 outgoing) {
    BSDF b;
    b.outgoing = outgoing;
    float side = (dot(facet_normal, outgoing) >= 0.0) ? 1.0 : -1.0;
    b.front = side * facet_normal;
    b.surface = side * smooth_normal;
    b.shading = side * shading_normal;
    b.has_shading_normal = dot(b.surface, b.shading) < 1.0 - 1e-6;
    bool surface_bent = false;
    if (dot(b.front, b.surface) < 1.0 - 1e-6) {
        const float MINIMUM_SURFACE_VIEW_COSINE = 0.02;
        float a = dot(b.surface, outgoing);
        float c = dot(b.front, outgoing);
        if (a < MINIMUM_SURFACE_VIEW_COSINE) {
            if (c > MINIMUM_SURFACE_VIEW_COSINE) {
                vec3 bent = b.surface + ((MINIMUM_SURFACE_VIEW_COSINE - a) / (c - MINIMUM_SURFACE_VIEW_COSINE)) * b.front;
                b.surface = bent / length(bent);
            } else {
                b.surface = b.front;
            }
            surface_bent = true;
        }
    }
    if (!b.has_shading_normal) {
        if (surface_bent) {
            b.shading = b.surface;
        }
    } else {
        const float MINIMUM_VIEW_COSINE = 0.01;
        float a = dot(b.shading, outgoing);
        float c = dot(b.surface, outgoing);
        if (a < MINIMUM_VIEW_COSINE) {
            if (c > MINIMUM_VIEW_COSINE) {
                vec3 bent = b.shading + ((MINIMUM_VIEW_COSINE - a) / (c - MINIMUM_VIEW_COSINE)) * b.surface;
                b.shading = bent / length(bent);
            } else {
                b.shading = b.surface;
                b.has_shading_normal = false;
            }
        }
    }
    b.mu_o = dot(b.shading, outgoing);
    uint base = 8u * material;
    float roughness = materials_buf.data[base];
    float specular = materials_buf.data[base + 1u];
    float transmission = materials_buf.data[base + 2u];
    bool transmission_color_set = floatBitsToUint(materials_buf.data[base + 3u]) != 0u;
    vec3 transmission_color = vec3(materials_buf.data[base + 4u], materials_buf.data[base + 5u], materials_buf.data[base + 6u]);
    b.alpha = alphaOfRoughness(roughness);
    b.f0 = 0.08 * specular;
    b.diffuse_albedo = (1.0 - transmission) * albedo;
    b.transmitted_albedo = transmission * (transmission_color_set ? transmission_color : albedo);
    if (!(b.mu_o > 0.0)) {
        b.coat_out = 0.0;
        b.diffuse_normalization = 0.0;
        b.specular_probability = 0.0;
        b.diffuse_probability = 0.0;
        b.transmission_probability = 0.0;
        return b;
    }
    float coat_albedo = coatAlbedo(b.mu_o, b.alpha, b.f0);
    b.coat_out = 1.0 - coat_albedo;
    b.diffuse_normalization = 1.0 / (1.0 - coatAlbedoAverage(b.alpha, b.f0));
    b.specular_probability = coat_albedo;
    b.diffuse_probability = b.coat_out * luminanceOf(b.diffuse_albedo);
    b.transmission_probability = b.coat_out * luminanceOf(b.transmitted_albedo);
    float total = b.specular_probability + b.diffuse_probability + b.transmission_probability;
    if (total > 0.0) {
        b.specular_probability /= total;
        b.diffuse_probability /= total;
        b.transmission_probability /= total;
    }
    return b;
}

float bsdfCoatTransmittance(BSDF b, float mu) {
    return 1.0 - coatAlbedo(mu, b.alpha, b.f0);
}

float bsdfSpecularValue(BSDF b, vec3 incoming) {
    float mu_i = dot(b.shading, incoming);
    if (b.f0 <= 0.0 || mu_i <= 0.0) {
        return 0.0;
    }
    vec3 half_vector = b.outgoing + incoming;
    float half_length = length(half_vector);
    if (!(half_length > 0.0)) {
        return 0.0;
    }
    half_vector = half_vector / half_length;
    float outgoing_half = dot(b.outgoing, half_vector);
    if (outgoing_half <= 0.0) {
        return 0.0;
    }
    float g2 = 1.0 / (1.0 + ggxLambda(b.mu_o, b.alpha) + ggxLambda(mu_i, b.alpha));
    return ggxD(dot(b.shading, half_vector), b.alpha) * g2 * dielectricFresnel(outgoing_half, refractiveIndexOf(b.f0)) / (4.0 * b.mu_o);
}

float bsdfSpecularPdf(BSDF b, vec3 incoming) {
    if (b.f0 <= 0.0) {
        return 0.0;
    }
    vec3 half_vector = b.outgoing + incoming;
    float half_length = length(half_vector);
    if (!(half_length > 0.0)) {
        return 0.0;
    }
    half_vector = half_vector / half_length;
    if (dot(b.outgoing, half_vector) <= 0.0) {
        return 0.0;
    }
    float g1 = 1.0 / (1.0 + ggxLambda(b.mu_o, b.alpha));
    return g1 * ggxD(dot(b.shading, half_vector), b.alpha) / (4.0 * b.mu_o);
}

float bsdfTerminatorSoftening(BSDF b, vec3 face_surface, vec3 face_shading, vec3 incoming) {
    if (!b.has_shading_normal) {
        return 1.0;
    }
    float mu_shading = dot(face_shading, incoming);
    float mu_surface = dot(face_surface, incoming);
    float alignment = dot(face_surface, face_shading);
    if (mu_shading <= 0.0 || mu_surface <= 0.0 || alignment <= 1e-6) {
        return 0.0;
    }
    float g = min(1.0, mu_surface / (mu_shading * alignment));
    return g * (1.0 + g * (1.0 - g));
}

vec3 bsdfEvaluate(BSDF b, vec3 incoming, out float pdf) {
    pdf = 0.0;
    if (!(b.mu_o > 0.0)) {
        return vec3(0.0);
    }
    float shading_cosine = dot(b.shading, incoming);
    pdf = b.specular_probability * bsdfSpecularPdf(b, incoming) + b.diffuse_probability * max(0.0, shading_cosine) / PI + b.transmission_probability * max(0.0, -shading_cosine) / PI;
    float surface_cosine = dot(b.surface, incoming);
    if (surface_cosine > 0.0) {
        if (shading_cosine <= 0.0) {
            return vec3(0.0);
        }
        float softening = bsdfTerminatorSoftening(b, b.surface, b.shading, incoming);
        float diffuse = softening * b.coat_out * bsdfCoatTransmittance(b, shading_cosine) * b.diffuse_normalization * shading_cosine / PI;
        float specular = softening * bsdfSpecularValue(b, incoming);
        return vec3(specular) + diffuse * b.diffuse_albedo;
    }
    if (surface_cosine < 0.0) {
        if (shading_cosine >= 0.0) {
            return vec3(0.0);
        }
        float transmitted = bsdfTerminatorSoftening(b, -b.surface, -b.shading, incoming) * b.coat_out * bsdfCoatTransmittance(b, -shading_cosine) * b.diffuse_normalization * (-shading_cosine) / PI;
        return transmitted * b.transmitted_albedo;
    }
    return vec3(0.0);
}

bool bsdfSample(BSDF b, float u_lobe, float u1, float u2, out vec3 incoming, out vec3 weight, out float pdf) {
    weight = vec3(0.0);
    pdf = 0.0;
    incoming = vec3(0.0);
    if (!(b.mu_o > 0.0) || b.specular_probability + b.diffuse_probability + b.transmission_probability <= 0.0) {
        return false;
    }
    if (u_lobe < b.specular_probability) {
        vec3 tangent, bitangent;
        basisOf(b.shading, tangent, bitangent);
        vec3 view_local = vec3(dot(b.outgoing, tangent), dot(b.outgoing, bitangent), b.mu_o);
        vec3 h_local = sampleVisibleNormal(view_local, b.alpha, u1, u2);
        vec3 half_vector = h_local.x * tangent + h_local.y * bitangent + h_local.z * b.shading;
        incoming = 2.0 * dot(b.outgoing, half_vector) * half_vector - b.outgoing;
    } else if (u_lobe < b.specular_probability + b.diffuse_probability) {
        incoming = cosineDirection(b.shading, u1, u2);
    } else {
        incoming = cosineDirection(-b.shading, u1, u2);
    }
    float incoming_length = length(incoming);
    if (!(incoming_length > 0.0)) {
        return false;
    }
    incoming = incoming / incoming_length;
    vec3 value = bsdfEvaluate(b, incoming, pdf);
    if (!(pdf > 0.0) || !(value.x > 0.0 || value.y > 0.0 || value.z > 0.0)) {
        return false;
    }
    weight = value / pdf;
    return true;
}
