// Camera, lights and pixel filter of a radiance render on the GPU: line-by-line ports of PathTracerEnvironment (radiance, sample, pdf,
// horizonRadiance), PathTracerSunDisc (contains, sample) and PathTracerPixelFilter::sampleOffset() in plugins/visualizer/src/PathTracer.cpp
// and PathTracerFilm.cpp. Any change there must be made here too. Needs material.glsl (constants and the tables buffer, which holds the
// filter table), traversal.glsl (wrapIndex) and the bindings RENDER_PARAMETERS_BINDING and ENVIRONMENT_BINDING, which the including shader
// defines.

// A light source (PathTracerLightSet::Light), as PathTracerVulkanBackend.cpp packs it
struct LightSource {
    vec4 position_shape; // center, shape (0 sphere, 1 rectangle, 2 disk)
    vec4 axis_x; // unit vector, half length along it (the radius of a sphere or disk)
    vec4 axis_y;
    vec4 normal_area; // unit vector a rectangle or disk emits along, area
    vec4 radiance_strength; // radiance, luminance of the exitance
};

// vec4 and uvec4 members only, so that the layout is that of the host struct (RenderParameters in PathTracerVulkanBackend.cpp)
layout(std430, set = 0, binding = RENDER_PARAMETERS_BINDING) readonly buffer RenderParameters {
    vec4 camera_position; // xyz
    vec4 camera_forward; // unit viewing direction
    vec4 camera_right;
    vec4 camera_up;
    vec4 projection; // tan(fov / 2), principal point x and y in normalized device coordinates, width / height
    vec4 lens; // aperture diameter, focus distance
    uvec4 image; // width, height, first pixel of the batch, pixels in the batch
    uvec4 settings; // sample, seed, max bounces, sampling (0 multiple importance, 1 light only, 2 reflection only)
    uvec4 flags; // sun shines, sky shines, sun visible to camera, fade below horizon for camera
    uvec4 filter_info; // 0 box, 1 tabulated (Blackman-Harris); entries in the table
    uvec4 environment_info; // 1 for a map, 0 for uniform; map width, map height
    vec4 sky_uniform; // radiance of a uniform environment
    vec4 sun_direction; // xyz, 1 if the sun is enabled
    vec4 sun_tangent; // xyz, half-angle
    vec4 sun_bitangent; // xyz, 1 - cos(half-angle)
    vec4 sun_disc; // sin^2(half-angle), cos(half-angle), solid angle
    vec4 sun_radiance;
    uvec4 scene_info; // x: 1 if the scene has no primitives (its buffers are then placeholders, and every ray leaves the scene); y: 0 if the
                      // sample starts the sums of its pixels in the samples buffer, 1 if it is added to them; z: number of light sources
    LightSource lights[]; // the light sources (light_source.glsl)
} parameters;

layout(std430, set = 0, binding = ENVIRONMENT_BINDING) readonly buffer Environment {
    float data[];
} environment_buf; // a map's texels (3 per texel, row-major from the zenith), texel probabilities, row CDF (height + 1), column CDFs (height * (width + 1))

uint environmentWidth() {
    return parameters.environment_info.y;
}
uint environmentHeight() {
    return parameters.environment_info.z;
}
uint environmentProbabilityOffset() {
    return 3u * environmentWidth() * environmentHeight();
}
uint environmentRowCDFOffset() {
    return environmentProbabilityOffset() + environmentWidth() * environmentHeight();
}
uint environmentColumnCDFOffset() {
    return environmentRowCDFOffset() + environmentHeight() + 1u;
}

vec3 environmentTexel(uint row, uint column) {
    uint base = 3u * (row * environmentWidth() + column);
    return vec3(environment_buf.data[base], environment_buf.data[base + 1u], environment_buf.data[base + 2u]);
}

float environmentTexelSolidAngle(uint row) {
    float cos_top = cos(PI * float(row) / float(environmentHeight()));
    float cos_bottom = cos(PI * float(row + 1u) / float(environmentHeight()));
    return (2.0 * PI / float(environmentWidth())) * (cos_top - cos_bottom);
}

// Azimuth in [0, 2 pi) measured from +x toward +y (std::atan2, which gives 0 for a direction straight up or down)
float environmentAzimuth(vec3 direction) {
    float phi = (direction.x == 0.0 && direction.y == 0.0) ? 0.0 : atan(direction.y, direction.x);
    if (phi < 0.0) {
        phi += 2.0 * PI;
    }
    return phi;
}

void environmentTexelOf(vec3 direction, out uint row, out uint column) {
    float theta = acos(min(max(direction.z, -1.0), 1.0));
    float phi = environmentAzimuth(direction);
    row = min(uint(theta / PI * float(environmentHeight())), environmentHeight() - 1u);
    column = min(uint(phi / (2.0 * PI) * float(environmentWidth())), environmentWidth() - 1u);
}

vec3 environmentRadiance(vec3 direction) {
    if (parameters.environment_info.x == 0u) {
        return parameters.sky_uniform.xyz;
    }
    uint width = environmentWidth();
    uint height = environmentHeight();
    float theta = acos(min(max(direction.z, -1.0), 1.0));
    float phi = environmentAzimuth(direction);
    float u = phi / (2.0 * PI) * float(width) - 0.5;
    float v = theta / PI * float(height) - 0.5;
    float u_floor = floor(u);
    float v_floor = floor(v);
    float fu = u - u_floor;
    float fv = v - v_floor;
    uint column0 = uint(wrapIndex(int(u_floor), width));
    uint column1 = (column0 + 1u) % width;
    int first_row = 0;
    int last_row = int(height) - 1;
    if (height % 2u == 0u) {
        if (direction.z >= 0.0) {
            last_row = int(height / 2u) - 1;
        } else {
            first_row = int(height / 2u);
        }
    }
    uint row0 = uint(min(max(int(v_floor), first_row), last_row));
    uint row1 = uint(min(max(int(v_floor) + 1, first_row), last_row));
    return (1.0 - fv) * ((1.0 - fu) * environmentTexel(row0, column0) + fu * environmentTexel(row0, column1)) + fv * ((1.0 - fu) * environmentTexel(row1, column0) + fu * environmentTexel(row1, column1));
}

// Index of the first of count values starting at offset that is greater than u (std::upper_bound), or count if none is
uint environmentUpperBound(uint offset, uint count, float u) {
    uint low = 0u;
    uint high = count;
    while (low < high) {
        uint middle = (low + high) / 2u;
        if (environment_buf.data[offset + middle] > u) {
            high = middle;
        } else {
            low = middle + 1u;
        }
    }
    return low;
}

vec3 environmentSample(float u1, float u2, out float pdf) {
    if (parameters.environment_info.x == 0u) {
        float z = 1.0 - 2.0 * u1;
        float radius = sqrt(max(0.0, 1.0 - z * z));
        float phi = 2.0 * PI * u2;
        pdf = 1.0 / (4.0 * PI);
        return vec3(radius * cos(phi), radius * sin(phi), z);
    }
    uint width = environmentWidth();
    uint height = environmentHeight();
    uint row_offset = environmentRowCDFOffset();
    uint row = min(environmentUpperBound(row_offset, height + 1u, u1), height) - 1u;
    float row_low = environment_buf.data[row_offset + row];
    float row_high = environment_buf.data[row_offset + row + 1u];
    float within_row = (row_high > row_low) ? min(max((u1 - row_low) / (row_high - row_low), 0.0), 1.0) : 0.5;
    uint columns_offset = environmentColumnCDFOffset() + row * (width + 1u);
    uint column = min(environmentUpperBound(columns_offset, width + 1u, u2), width) - 1u;
    float column_low = environment_buf.data[columns_offset + column];
    float column_high = environment_buf.data[columns_offset + column + 1u];
    float within_column = (column_high > column_low) ? min(max((u2 - column_low) / (column_high - column_low), 0.0), 1.0) : 0.5;
    float cos_top = cos(PI * float(row) / float(height));
    float cos_bottom = cos(PI * float(row + 1u) / float(height));
    float cos_theta = cos_top - within_row * (cos_top - cos_bottom);
    float sin_theta = sqrt(max(0.0, 1.0 - cos_theta * cos_theta));
    float phi = 2.0 * PI * (float(column) + within_column) / float(width);
    pdf = environment_buf.data[environmentProbabilityOffset() + row * width + column] / environmentTexelSolidAngle(row);
    return vec3(sin_theta * cos(phi), sin_theta * sin(phi), cos_theta);
}

float environmentPdf(vec3 direction) {
    if (parameters.environment_info.x == 0u) {
        return 1.0 / (4.0 * PI);
    }
    uint row, column;
    environmentTexelOf(direction, row, column);
    return environment_buf.data[environmentProbabilityOffset() + row * environmentWidth() + column] / environmentTexelSolidAngle(row);
}

vec3 environmentHorizonRadiance(vec3 direction) {
    if (parameters.environment_info.x == 0u) {
        return parameters.sky_uniform.xyz;
    }
    uint width = environmentWidth();
    uint row = environmentHeight() / 2u - 1u;
    float phi = environmentAzimuth(direction);
    float u = phi / (2.0 * PI) * float(width) - 0.5;
    float u_floor = floor(u);
    float fu = u - u_floor;
    uint column0 = uint(wrapIndex(int(u_floor), width));
    uint column1 = (column0 + 1u) % width;
    return (1.0 - fu) * environmentTexel(row, column0) + fu * environmentTexel(row, column1);
}

bool sunContains(vec3 unit_direction) {
    if (parameters.sun_direction.w == 0.0) {
        return false;
    }
    vec3 direction = parameters.sun_direction.xyz;
    float cosine = dot(unit_direction, direction);
    if (parameters.sun_tangent.w < 0.5 * PI) {
        vec3 perpendicular = cross(unit_direction, direction);
        return cosine > 0.0 && dot(perpendicular, perpendicular) <= parameters.sun_disc.x;
    }
    return cosine >= parameters.sun_disc.y;
}

vec3 sunSample(float u1, float u2) {
    float one_minus_cos_theta = u1 * parameters.sun_bitangent.w;
    float cos_theta = 1.0 - one_minus_cos_theta;
    float sin_theta = sqrt(max(0.0, one_minus_cos_theta * (2.0 - one_minus_cos_theta)));
    float phi = 2.0 * PI * u2;
    return sin_theta * cos(phi) * parameters.sun_tangent.xyz + sin_theta * sin(phi) * parameters.sun_bitangent.xyz + cos_theta * parameters.sun_direction.xyz;
}

float pixelFilterOffset(float u) {
    if (parameters.filter_info.x == 0u) {
        return u - 0.5;
    }
    int table_size = int(parameters.filter_info.y);
    float position = min(max(u, 0.0), 1.0) * float(table_size - 1);
    int lower = min(int(position), table_size - 2);
    float fraction = position - float(lower);
    return (1.0 - fraction) * tables_buf.data[FILTER_TABLE_OFFSET + uint(lower)] + fraction * tables_buf.data[FILTER_TABLE_OFFSET + uint(lower + 1)];
}
