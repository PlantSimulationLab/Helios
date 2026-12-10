/** \file "PathTracerMaterial.cpp" Surface materials of the Visualizer's path tracer.

    Copyright (C) 2016-2026 Brian Bailey

    This library is free software; you can redistribute it and/or
    modify it under the terms of the GNU Lesser General Public
    License as published by the Free Software Foundation; either
    version 2.1 of the License, or (at your option) any later version.

    This library is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
    Lesser General Public License for more details.

    SPDX-License-Identifier: LGPL-2.1-or-later

*/

#include "PathTracerMaterial.h"

using namespace helios;

namespace {

    constexpr float MINIMUM_ROUGHNESS = 0.03f;

    float luminanceOf(const vec3 &color) {
        return 0.2126f * color.x + 0.7152f * color.y + 0.0722f * color.z;
    }

    //! Orthonormal tangent and bitangent completing a unit normal
    void basisOf(const vec3 &normal, vec3 &tangent, vec3 &bitangent) {
        const vec3 helper = (std::fabs(normal.x) > 0.9f) ? make_vec3(0, 1, 0) : make_vec3(1, 0, 0);
        tangent = cross(helper, normal);
        tangent = tangent / tangent.magnitude();
        bitangent = cross(normal, tangent);
    }

    //! Unit direction distributed as the cosine about a normal
    vec3 cosineDirection(const vec3 &normal, float u1, float u2) {
        vec3 tangent, bitangent;
        basisOf(normal, tangent, bitangent);
        const float radius = std::sqrt(u1);
        const float phi = 2.f * PI_F * u2;
        return radius * std::cos(phi) * tangent + radius * std::sin(phi) * bitangent + std::sqrt(std::max(0.f, 1.f - u1)) * normal;
    }

    //! Refractive index whose normal-incidence Fresnel reflectance is f0
    float refractiveIndexOf(float f0) {
        const float root = std::sqrt(std::min(std::max(f0, 0.f), 0.99f));
        return (1.f + root) / (1.f - root);
    }

    //! Unpolarized Fresnel reflectance of a dielectric of relative refractive index eta >= 1, entered from outside at a cosine c
    float dielectricFresnel(float c, float eta) {
        c = std::min(std::max(c, 0.f), 1.f);
        const float g_squared = eta * eta - 1.f + c * c;
        if (g_squared <= 0.f) {
            return 1.f;
        }
        const float g = std::sqrt(g_squared);
        const float a = (g - c) / (g + c);
        const float b = (c * (g + c) - 1.f) / (c * (g - c) + 1.f);
        return 0.5f * a * a * (1.f + b * b);
    }

    //! Smith's Lambda of the GGX distribution for a direction at cosine mu to the normal
    float ggxLambda(float mu, float alpha) {
        const float mu_squared = std::max(mu * mu, 1e-12f);
        const float tan_squared = std::max(0.f, (1.f - mu_squared) / mu_squared);
        return 0.5f * (-1.f + std::sqrt(1.f + alpha * alpha * tan_squared));
    }

    //! GGX distribution of microfacet normals at cosine mu_h to the normal
    float ggxD(float mu_h, float alpha) {
        if (mu_h <= 0.f) {
            return 0.f;
        }
        const float alpha_squared = alpha * alpha;
        const float t = mu_h * mu_h * (alpha_squared - 1.f) + 1.f;
        return alpha_squared / (PI_F * t * t);
    }

    //! Microfacet normal sampled from the distribution of normals visible from a direction, in the local frame of the normal (+z)
    /** Heitz (2018), "Sampling the GGX distribution of visible normals", JCGT 7(4). */
    vec3 sampleVisibleNormal(const vec3 &view_local, float alpha, float u1, float u2) {
        vec3 stretched = make_vec3(alpha * view_local.x, alpha * view_local.y, view_local.z);
        stretched = stretched / stretched.magnitude();
        const float length_squared = stretched.x * stretched.x + stretched.y * stretched.y;
        const vec3 t1 = (length_squared > 0.f) ? make_vec3(-stretched.y, stretched.x, 0.f) / std::sqrt(length_squared) : make_vec3(1, 0, 0);
        const vec3 t2 = cross(stretched, t1);
        const float radius = std::sqrt(u1);
        const float phi = 2.f * PI_F * u2;
        const float p1 = radius * std::cos(phi);
        float p2 = radius * std::sin(phi);
        const float s = 0.5f * (1.f + stretched.z);
        p2 = (1.f - s) * std::sqrt(std::max(0.f, 1.f - p1 * p1)) + s * p2;
        const vec3 normal_stretched = p1 * t1 + p2 * t2 + std::sqrt(std::max(0.f, 1.f - p1 * p1 - p2 * p2)) * stretched;
        vec3 normal = make_vec3(alpha * normal_stretched.x, alpha * normal_stretched.y, std::max(0.f, normal_stretched.z));
        return normal / normal.magnitude();
    }

    //! Table of the coat's directional reflectance E over cosine, roughness and specular strength, with its cosine-weighted means
    /**
     * E is estimated as the mean of F G2 / G1 over visible-normal samples, the estimator the sampler uses, on a stratified grid. Between
     * nodes it is interpolated linearly in each axis; the mean over cosines is the exact integral of that interpolant, so the diffuse
     * weighting conserves energy to rounding.
     */
    class CoatAlbedoTable {
    public:
        static constexpr int mu_count = pathtracer_material::COAT_TABLE_MU_COUNT;
        static constexpr int roughness_count = pathtracer_material::COAT_TABLE_ROUGHNESS_COUNT;
        static constexpr int specular_count = pathtracer_material::COAT_TABLE_SPECULAR_COUNT;

        CoatAlbedoTable() : values(size_t(mu_count) * roughness_count * specular_count), averages(size_t(roughness_count) * specular_count) {
#pragma omp parallel for
            for (int index = 0; index < mu_count * roughness_count * specular_count; index++) {
                const int m = index % mu_count;
                const int r = (index / mu_count) % roughness_count;
                const int s = index / (mu_count * roughness_count);
                const uint samples_per_axis = 32;
                values[size_t(index)] = pathtracer_material::coatAlbedoReference(muOf(m), pathtracer_material::alphaOfRoughness(roughnessOf(r)), 0.08f * specularOf(s), samples_per_axis);
            }
            // Exact integral of 2 E(mu) mu over [0,1] for the piecewise-linear E (constant below the first node)
            for (int s = 0; s < specular_count; s++) {
                for (int r = 0; r < roughness_count; r++) {
                    double integral = value(0, r, s) * muOf(0) * muOf(0); // 2 * E0 * mu0^2 / 2
                    for (int m = 0; m + 1 < mu_count; m++) {
                        const double a = muOf(m), b = muOf(m + 1);
                        const double ea = value(m, r, s), eb = value(m + 1, r, s);
                        const double slope = (eb - ea) / (b - a);
                        // 2 * integral of (ea + slope (mu - a)) mu from a to b
                        integral += 2.0 * ((ea - slope * a) * (b * b - a * a) / 2.0 + slope * (b * b * b - a * a * a) / 3.0);
                    }
                    averages[size_t(s) * roughness_count + r] = float(integral);
                }
            }
        }

        [[nodiscard]] float albedo(float mu, float alpha, float f0) const {
            int m0, r0, s0;
            float fm, fr, fs;
            locate(mu, alpha, f0, m0, fm, r0, fr, s0, fs);
            float result = 0.f;
            for (int ds = 0; ds < 2; ds++) {
                for (int dr = 0; dr < 2; dr++) {
                    const float weight = (ds ? fs : 1.f - fs) * (dr ? fr : 1.f - fr);
                    result += weight * ((1.f - fm) * value(m0, r0 + dr, s0 + ds) + fm * value(m0 + 1, r0 + dr, s0 + ds));
                }
            }
            return result;
        }

        [[nodiscard]] float average(float alpha, float f0) const {
            int m0, r0, s0;
            float fm, fr, fs;
            locate(1.f, alpha, f0, m0, fm, r0, fr, s0, fs);
            float result = 0.f;
            for (int ds = 0; ds < 2; ds++) {
                for (int dr = 0; dr < 2; dr++) {
                    result += (ds ? fs : 1.f - fs) * (dr ? fr : 1.f - fr) * averages[size_t(s0 + ds) * roughness_count + r0 + dr];
                }
            }
            return result;
        }

        [[nodiscard]] const std::vector<float> &allValues() const {
            return values;
        }
        [[nodiscard]] const std::vector<float> &allAverages() const {
            return averages;
        }

    private:
        std::vector<float> values;
        std::vector<float> averages;

        //! Cosine of node m: nodes crowd toward grazing incidence (mu = t^3 for evenly spaced t), where the masking and Fresnel reflectance of a smooth coat change over cosines of the order of its GGX width
        static float muOf(int m) {
            const float t = float(m) / float(mu_count - 1);
            return std::max(1e-7f, t * t * t);
        }
        //! Roughness of node r: nodes crowd toward smooth coats (evenly spaced in the square root of the roughness above its minimum), whose albedo near grazing changes fastest with roughness
        static float roughnessOf(int r) {
            const float t = float(r) / float(roughness_count - 1);
            return MINIMUM_ROUGHNESS + (1.f - MINIMUM_ROUGHNESS) * t * t;
        }
        //! Specular strength of node s: evenly spaced in its square root, to which the refractive index minus one is nearly proportional
        static float specularOf(int s) {
            const float t = float(s) / float(specular_count - 1);
            return t * t;
        }
        [[nodiscard]] float value(int m, int r, int s) const {
            return values[(size_t(s) * roughness_count + r) * mu_count + m];
        }
        static void cell(float parameter, int count, int &lower, float &fraction) {
            const float position = std::min(std::max(parameter, 0.f), 1.f) * float(count - 1);
            lower = std::min(int(position), count - 2);
            fraction = position - float(lower);
        }
        static void locate(float mu, float alpha, float f0, int &m0, float &fm, int &r0, float &fr, int &s0, float &fs) {
            // Below the first cosine node E is held constant, as the average assumes
            const float first_mu = muOf(0);
            if (mu <= first_mu) {
                m0 = 0;
                fm = 0.f;
            } else {
                // The segment from the node spacing, then a fraction linear in mu, as the average assumes
                float unused;
                cell(std::cbrt(std::min(mu, 1.f)), mu_count, m0, unused);
                fm = std::min(std::max((mu - muOf(m0)) / (muOf(m0 + 1) - muOf(m0)), 0.f), 1.f);
            }
            const float roughness = std::sqrt(std::max(alpha, 0.f));
            cell(std::sqrt(std::max(roughness - MINIMUM_ROUGHNESS, 0.f) / (1.f - MINIMUM_ROUGHNESS)), roughness_count, r0, fr);
            cell(std::sqrt(std::max(f0, 0.f) / 0.08f), specular_count, s0, fs);
        }
    };

    const CoatAlbedoTable &coatTable() {
        static const CoatAlbedoTable table; // thread-safe initialization; built on first use, before any parallel shading
        return table;
    }

    //! Read an optional float material datum within [0,1]
    float readUnitFloat(const Material &material, const char *label, float default_value) {
        if (!material.doesMaterialDataExist(label)) {
            return default_value;
        }
        if (material.getMaterialDataType(label) != HELIOS_TYPE_FLOAT) {
            helios_runtime_error("ERROR (Visualizer path tracer): Material data \"" + std::string(label) + "\" of material \"" + material.label + "\" must be a float.");
        }
        float value;
        material.getMaterialData(label, value);
        if (!(value >= 0.f && value <= 1.f)) {
            helios_runtime_error("ERROR (Visualizer path tracer): Material data \"" + std::string(label) + "\" of material \"" + material.label + "\" is " + std::to_string(value) + "; it must lie between 0 and 1.");
        }
        return value;
    }

} // namespace

float pathtracer_material::alphaOfRoughness(float roughness) {
    const float clamped = std::max(roughness, MINIMUM_ROUGHNESS);
    return clamped * clamped;
}

float pathtracer_material::coatAlbedoReference(float mu, float alpha, float f0, uint samples_per_axis) {
    if (f0 <= 0.f) {
        return 0.f;
    }
    const float eta = refractiveIndexOf(f0);
    const vec3 view = make_vec3(std::sqrt(std::max(0.f, 1.f - mu * mu)), 0.f, mu);
    const float lambda_view = ggxLambda(mu, alpha);
    double sum = 0.0;
    for (uint i = 0; i < samples_per_axis; i++) {
        for (uint j = 0; j < samples_per_axis; j++) {
            const float u1 = (float(i) + 0.5f) / float(samples_per_axis);
            const float u2 = (float(j) + 0.5f) / float(samples_per_axis);
            const vec3 h = sampleVisibleNormal(view, alpha, u1, u2);
            const float view_h = view * h;
            const vec3 incoming = 2.f * view_h * h - view;
            if (incoming.z <= 0.f || view_h <= 0.f) {
                continue;
            }
            // F G2 / G1 with the height-correlated G2
            const float lambda_incoming = ggxLambda(incoming.z, alpha);
            sum += double(dielectricFresnel(view_h, eta) * (1.f + lambda_view) / (1.f + lambda_view + lambda_incoming));
        }
    }
    return float(sum / double(samples_per_axis * samples_per_axis));
}

float pathtracer_material::coatAlbedo(float mu, float alpha, float f0) {
    if (f0 <= 0.f) {
        return 0.f;
    }
    return coatTable().albedo(mu, alpha, f0);
}

void pathtracer_material::coatAlbedoTables(std::vector<float> &values, std::vector<float> &averages) {
    values = coatTable().allValues();
    averages = coatTable().allAverages();
}

float pathtracer_material::coatAlbedoAverage(float alpha, float f0) {
    if (f0 <= 0.f) {
        return 0.f;
    }
    return coatTable().average(alpha, f0);
}

PathTracerMaterial helios::pathTracerMaterialFromContext(const Context *context, uint UUID) {
    if (context == nullptr) {
        helios_runtime_error("ERROR (Visualizer path tracer): The Context pointer is null.");
    }
    const Material &material = context->getMaterial(context->getPrimitiveMaterialID(UUID));
    PathTracerMaterial result;
    result.roughness = readUnitFloat(material, "render_roughness", 0.5f);
    result.specular = readUnitFloat(material, "render_specular", 0.5f);
    result.transmission = readUnitFloat(material, "render_transmission", 0.f);
    if (material.doesMaterialDataExist("render_transmission_color")) {
        if (material.getMaterialDataType("render_transmission_color") != HELIOS_TYPE_VEC3) {
            helios_runtime_error("ERROR (Visualizer path tracer): Material data \"render_transmission_color\" of material \"" + material.label + "\" must be a vec3 (an sRGB-encoded color).");
        }
        vec3 color;
        material.getMaterialData("render_transmission_color", color);
        for (const float component: {color.x, color.y, color.z}) {
            if (!(component >= 0.f && component <= 1.f)) {
                helios_runtime_error("ERROR (Visualizer path tracer): A component of material data \"render_transmission_color\" of material \"" + material.label + "\" is " + std::to_string(component) + "; each must lie between 0 and 1.");
            }
        }
        result.transmission_color_set = true;
        auto decode = [](float value) { return (value <= 0.04045f) ? value / 12.92f : std::pow((value + 0.055f) / 1.055f, 2.4f); };
        result.transmission_color = make_vec3(decode(color.x), decode(color.y), decode(color.z));
    }
    if (result.transmission > 0.f && context->getPrimitiveType(UUID) == PRIMITIVE_TYPE_VOXEL) {
        helios_runtime_error("ERROR (Visualizer path tracer): Primitive " + std::to_string(UUID) + " is a voxel whose material \"" + material.label +
                             "\" has render_transmission above 0. Transmission is through thin sheets (patches and triangles); a voxel is a closed box.");
    }
    return result;
}

PathTracerBSDF::PathTracerBSDF(const PathTracerMaterial &material, const vec3 &albedo, const vec3 &facet_normal, const vec3 &shading_normal, const vec3 &outgoing_direction) :
    PathTracerBSDF(material, albedo, facet_normal, facet_normal, shading_normal, outgoing_direction) {
}

PathTracerBSDF::PathTracerBSDF(const PathTracerMaterial &material, const vec3 &albedo, const vec3 &facet_normal, const vec3 &smooth_normal, const vec3 &shading_normal, const vec3 &outgoing_direction) : outgoing(outgoing_direction) {
    const float side = (facet_normal * outgoing_direction >= 0.f) ? 1.f : -1.f;
    front = side * facet_normal;
    surface = side * smooth_normal;
    shading = side * shading_normal;
    has_shading_normal = (surface * shading) < 1.f - 1e-6f;
    bool surface_bent = false;
    if ((front * surface) < 1.f - 1e-6f) {
        // The viewer is in front of the facet, but near the outline of a coarse object may be (almost) behind the smooth surface, which
        // would leave the point black: bend the smooth normal toward the facet normal just enough that the viewer is at a cosine of at
        // least MINIMUM_SURFACE_VIEW_COSINE (or use the facet normal at grazing view). Twice the least cosine of the shading normal
        // below, so that a shading normal can in turn be bent toward this one.
        constexpr float MINIMUM_SURFACE_VIEW_COSINE = 0.02f;
        const float a = surface * outgoing;
        const float b = front * outgoing;
        if (a < MINIMUM_SURFACE_VIEW_COSINE) {
            if (b > MINIMUM_SURFACE_VIEW_COSINE) {
                const vec3 bent = surface + ((MINIMUM_SURFACE_VIEW_COSINE - a) / (b - MINIMUM_SURFACE_VIEW_COSINE)) * front;
                surface = bent / bent.magnitude();
            } else {
                surface = front;
            }
            surface_bent = true;
        }
    }
    if (!has_shading_normal) {
        if (surface_bent) {
            shading = surface; // without a normal map the shading normal is the smooth normal
        }
    } else {
        // A shading normal tilted so far that the viewer is (almost) behind it would leave the point black: bend it toward the smooth
        // normal just enough that the viewer is at a cosine of at least MINIMUM_VIEW_COSINE (or use the smooth normal at grazing view)
        constexpr float MINIMUM_VIEW_COSINE = 0.01f;
        const float a = shading * outgoing;
        const float b = surface * outgoing;
        if (a < MINIMUM_VIEW_COSINE) {
            if (b > MINIMUM_VIEW_COSINE) {
                const vec3 bent = shading + ((MINIMUM_VIEW_COSINE - a) / (b - MINIMUM_VIEW_COSINE)) * surface;
                shading = bent / bent.magnitude();
            } else {
                shading = surface;
                has_shading_normal = false;
            }
        }
    }
    mu_o = shading * outgoing;
    alpha = pathtracer_material::alphaOfRoughness(material.roughness);
    f0 = 0.08f * material.specular;
    const float transmission = material.transmission;
    diffuse_albedo = (1.f - transmission) * albedo;
    transmitted_albedo = transmission * (material.transmission_color_set ? material.transmission_color : albedo);

    if (!(mu_o > 0.f)) {
        // Seen from below the shading hemisphere: nothing is scattered
        coat_out = 0.f;
        diffuse_normalization = 0.f;
        specular_probability = diffuse_probability = transmission_probability = 0.f;
        return;
    }
    const float coat_albedo = pathtracer_material::coatAlbedo(mu_o, alpha, f0);
    coat_out = 1.f - coat_albedo;
    diffuse_normalization = 1.f / (1.f - pathtracer_material::coatAlbedoAverage(alpha, f0));
    specular_probability = coat_albedo;
    diffuse_probability = coat_out * luminanceOf(diffuse_albedo);
    transmission_probability = coat_out * luminanceOf(transmitted_albedo);
    const float total = specular_probability + diffuse_probability + transmission_probability;
    if (total > 0.f) {
        specular_probability /= total;
        diffuse_probability /= total;
        transmission_probability /= total;
    }
}

float PathTracerBSDF::coatTransmittance(float mu) const {
    return 1.f - pathtracer_material::coatAlbedo(mu, alpha, f0);
}

float PathTracerBSDF::specularValue(const vec3 &incoming) const {
    // f_s mu_i = D G2 F / (4 mu_o)
    const float mu_i = shading * incoming;
    if (f0 <= 0.f || mu_i <= 0.f) {
        return 0.f;
    }
    vec3 half = outgoing + incoming;
    const float half_length = half.magnitude();
    if (!(half_length > 0.f)) {
        return 0.f;
    }
    half = half / half_length;
    const float outgoing_half = outgoing * half;
    if (outgoing_half <= 0.f) {
        return 0.f;
    }
    const float g2 = 1.f / (1.f + ggxLambda(mu_o, alpha) + ggxLambda(mu_i, alpha));
    return ggxD(shading * half, alpha) * g2 * dielectricFresnel(outgoing_half, refractiveIndexOf(f0)) / (4.f * mu_o);
}

float PathTracerBSDF::specularPdf(const vec3 &incoming) const {
    // The density of visible-normal sampling: G1(o) D(h) / (4 mu_o), for a half vector facing the outgoing direction
    if (f0 <= 0.f) {
        return 0.f;
    }
    vec3 half = outgoing + incoming;
    const float half_length = half.magnitude();
    if (!(half_length > 0.f)) {
        return 0.f;
    }
    half = half / half_length;
    if (outgoing * half <= 0.f) {
        return 0.f;
    }
    const float g1 = 1.f / (1.f + ggxLambda(mu_o, alpha));
    return g1 * ggxD(shading * half, alpha) / (4.f * mu_o);
}

float PathTracerBSDF::terminatorSoftening(const vec3 &face_surface, const vec3 &face_shading, const vec3 &incoming) const {
    // Chiang, Li and Burley (2019), "Taming the shadow terminator", as the Visualizer's OpenGL shader and the radiation model apply it:
    // for a normal map, measured from the normal the map tilts
    if (!has_shading_normal) {
        return 1.f;
    }
    const float mu_shading = face_shading * incoming;
    const float mu_surface = face_surface * incoming;
    const float alignment = face_surface * face_shading;
    if (mu_shading <= 0.f || mu_surface <= 0.f || alignment <= 1e-6f) {
        return 0.f;
    }
    const float g = std::min(1.f, mu_surface / (mu_shading * alignment));
    return g * (1.f + g * (1.f - g));
}

vec3 PathTracerBSDF::evaluate(const vec3 &incoming, float &pdf) const {
    pdf = 0.f;
    if (!(mu_o > 0.f)) {
        return make_vec3(0, 0, 0);
    }
    const float shading_cosine = shading * incoming;
    // Density of each lobe's sampler, whichever face the direction is on
    pdf = specular_probability * specularPdf(incoming) + diffuse_probability * std::max(0.f, shading_cosine) / PI_F + transmission_probability * std::max(0.f, -shading_cosine) / PI_F;

    // The smooth surface, not the flat facet that stands for it, tells light that is reflected from light that is transmitted
    const float surface_cosine = surface * incoming;
    if (surface_cosine > 0.f) {
        // Reflection
        if (shading_cosine <= 0.f) {
            return make_vec3(0, 0, 0);
        }
        const float softening = terminatorSoftening(surface, shading, incoming);
        const float diffuse = softening * coat_out * coatTransmittance(shading_cosine) * diffuse_normalization * shading_cosine / PI_F;
        const float specular = softening * specularValue(incoming);
        return make_vec3(specular + diffuse * diffuse_albedo.x, specular + diffuse * diffuse_albedo.y, specular + diffuse * diffuse_albedo.z);
    }
    if (surface_cosine < 0.f) {
        // Transmission through the sheet
        if (shading_cosine >= 0.f) {
            return make_vec3(0, 0, 0);
        }
        const float transmitted = terminatorSoftening(-1.f * surface, -1.f * shading, incoming) * coat_out * coatTransmittance(-shading_cosine) * diffuse_normalization * (-shading_cosine) / PI_F;
        return transmitted * transmitted_albedo;
    }
    return make_vec3(0, 0, 0);
}

bool PathTracerBSDF::sample(float u_lobe, float u1, float u2, vec3 &incoming, vec3 &weight, float &pdf) const {
    weight = make_vec3(0, 0, 0);
    pdf = 0.f;
    if (!(mu_o > 0.f) || specular_probability + diffuse_probability + transmission_probability <= 0.f) {
        return false;
    }
    if (u_lobe < specular_probability) {
        vec3 tangent, bitangent;
        basisOf(shading, tangent, bitangent);
        const vec3 view_local = make_vec3(outgoing * tangent, outgoing * bitangent, mu_o);
        const vec3 h_local = sampleVisibleNormal(view_local, alpha, u1, u2);
        const vec3 half = h_local.x * tangent + h_local.y * bitangent + h_local.z * shading;
        incoming = 2.f * (outgoing * half) * half - outgoing;
    } else if (u_lobe < specular_probability + diffuse_probability) {
        incoming = cosineDirection(shading, u1, u2);
    } else {
        incoming = cosineDirection(-1.f * shading, u1, u2);
    }
    const float length = incoming.magnitude();
    if (!(length > 0.f)) {
        return false;
    }
    incoming = incoming / length;
    const vec3 value = evaluate(incoming, pdf);
    if (!(pdf > 0.f) || !(value.x > 0.f || value.y > 0.f || value.z > 0.f)) {
        return false;
    }
    weight = value / pdf;
    return true;
}
