// Shading data of the path tracer's scene on the GPU (bindings 6 to 12 of set 0, see VulkanScene): vertices, color textures, normal maps, materials
// and vertex normals, with line-by-line ports of the CPU tracer's surface functions (PathTracer::surfaceUV(), surfaceAlbedo(), surfaceSmoothNormal(), surfaceLift() and surfaceShadingNormal() in
// plugins/visualizer/src/PathTracer.cpp, and NormalMapTexels::sampleBilinear() and applyTangentSpaceNormal() in core/src/global.cpp).
// Any change there must be made here too; the first-hit conformance test compares them. Include after traversal.glsl.

layout(std430, set = 0, binding = 6) readonly buffer SceneVertices {
    float data[];
} vertices_buf; // 3 per vertex
layout(std430, set = 0, binding = 7) readonly buffer TextureTexels {
    uint data[];
} texture_texels_buf; // words 0-255: the linear value of each 8-bit sRGB value (float bits); then one word per texel, sRGB red, green and blue in
                      // bytes 0, 1 and 2, row 0 at the top
layout(std430, set = 0, binding = 8) readonly buffer TextureInfo {
    uvec4 data[];
} texture_info_buf; // per texture: width, height, first word, 0
layout(std430, set = 0, binding = 9) readonly buffer NormalMapTexels {
    uint data[];
} normal_texels_buf; // signed 16-bit x (low half) and y (high half) of each texel's tangent-space normal, row 0 at the top
layout(std430, set = 0, binding = 10) readonly buffer NormalMapInfo {
    uvec4 data[];
} normal_info_buf; // per map: width, height, first texel, 0
layout(std430, set = 0, binding = 11) readonly buffer SceneMaterials {
    float data[];
} materials_buf; // 8 per material (PathTracerSceneMaterial): roughness, specular, transmission, transmission color set (bits), transmission color, 0
layout(std430, set = 0, binding = 12) readonly buffer SceneVertexNormals {
    float data[];
} vertex_normals_buf; // 3 per vertex normal, three vertex normals per smooth triangle (PathTracerSceneData::vertex_normals)

// Word offset in a scene record of the first of a triangle's three vertex normals in vertex_normals_buf, or -1 (with the other offsets
// of PathTracerSceneRecord in traversal.glsl; here because only shading reads it)
const uint RECORD_VERTEX_NORMAL_OFFSET = 23u;

vec3 sceneVertex(uint record, uint k) {
    uint base = 3u * (recordWord(record, RECORD_VERTEX_OFFSET) + k);
    return vec3(vertices_buf.data[base], vertices_buf.data[base + 1u], vertices_buf.data[base + 2u]);
}

// Vertex normal k of a triangle that has vertex normals (RECORD_VERTEX_NORMAL_OFFSET is not -1)
vec3 sceneVertexNormal(uint record, uint k) {
    uint base = 3u * (recordWord(record, RECORD_VERTEX_NORMAL_OFFSET) + k);
    return vec3(vertex_normals_buf.data[base], vertex_normals_buf.data[base + 1u], vertex_normals_buf.data[base + 2u]);
}

// Barycentric coordinates of a point in the plane of a triangle: point = v0 + beta (v1 - v0) + gamma (v2 - v0); false for a triangle without area
bool triangleBarycentrics(vec3 v0, vec3 v1, vec3 v2, vec3 point, out float beta, out float gamma) {
    vec3 e1 = v1 - v0;
    vec3 e2 = v2 - v0;
    vec3 d = point - v0;
    float dot11 = dot(e1, e1);
    float dot12 = dot(e1, e2);
    float dot22 = dot(e2, e2);
    float denominator = dot11 * dot22 - dot12 * dot12;
    beta = 0.0;
    gamma = 0.0;
    if (abs(denominator) < 1e-20) {
        return false;
    }
    beta = (dot22 * dot(d, e1) - dot12 * dot(d, e2)) / denominator;
    gamma = (dot11 * dot(d, e2) - dot12 * dot(d, e1)) / denominator;
    return true;
}

// Texture coordinate of a point on a patch or triangle (the mapping of CollisionDetection::isHitTexelOpaque())
vec2 surfaceUV(uint record, vec3 point) {
    vec3 v0 = sceneVertex(record, 0u);
    vec3 v1 = sceneVertex(record, 1u);
    vec2 uv0 = sceneUV(record, 0u);
    vec2 uv1 = sceneUV(record, 1u);
    vec2 uv2 = sceneUV(record, 2u);
    if (recordWord(record, RECORD_TYPE) == PRIMITIVE_PATCH) {
        // Patch corners are (BL, BR, TR, TL); project the point onto the (BL->BR, BL->TL) basis
        vec3 v3 = recordWord(record, RECORD_VERTEX_COUNT) > 3u ? sceneVertex(record, 3u) : vec3(0.0);
        vec2 uv3 = recordWord(record, RECORD_UV_COUNT) > 3u ? sceneUV(record, 3u) : vec2(0.0);
        vec3 e1 = v1 - v0;
        vec3 e2 = v3 - v0;
        vec3 d = point - v0;
        float e1_sq = dot(e1, e1);
        float e2_sq = dot(e2, e2);
        float s = min(max((e1_sq > 0.0) ? dot(d, e1) / e1_sq : 0.0, 0.0), 1.0);
        float t = min(max((e2_sq > 0.0) ? dot(d, e2) / e2_sq : 0.0, 0.0), 1.0);
        return (1.0 - s) * (1.0 - t) * uv0 + s * (1.0 - t) * uv1 + s * t * uv2 + (1.0 - s) * t * uv3;
    }
    float beta, gamma;
    if (!triangleBarycentrics(v0, v1, sceneVertex(record, 2u), point, beta, gamma)) {
        return uv0; // degenerate triangle: it has no area to be seen on
    }
    return uv0 + beta * (uv1 - uv0) + gamma * (uv2 - uv0);
}

// The linear color of a texel: its 8-bit sRGB values decoded through the table, which holds the CPU's decoded values exactly
vec3 textureTexel(uvec4 info, int column, int row) {
    uint encoded = texture_texels_buf.data[info.z + uint(row) * info.x + uint(column)];
    return vec3(uintBitsToFloat(texture_texels_buf.data[encoded & 0xFFu]), uintBitsToFloat(texture_texels_buf.data[(encoded >> 8u) & 0xFFu]), uintBitsToFloat(texture_texels_buf.data[(encoded >> 16u) & 0xFFu]));
}

// Linear color of a point: the record's color, or its texture interpolated bilinearly between texel centres, repeated outside [0,1)
vec3 surfaceAlbedo(uint record, vec3 point) {
    int texture_index = recordInt(record, RECORD_COLOR_TEXTURE);
    if (texture_index < 0) {
        return recordVector(record, RECORD_COLOR);
    }
    uvec4 info = texture_info_buf.data[uint(texture_index)];
    vec2 uv = surfaceUV(record, point);
    uv.x -= floor(uv.x);
    uv.y -= floor(uv.y);
    // Image row 0 is the top, where v = 1
    float x = uv.x * float(info.x) - 0.5;
    float y = (1.0 - uv.y) * float(info.y) - 0.5;
    float x_floor = floor(x);
    float y_floor = floor(y);
    float fx = x - x_floor;
    float fy = y - y_floor;
    int x0 = wrapIndex(int(x_floor), info.x);
    int x1 = wrapIndex(int(x_floor) + 1, info.x);
    int y0 = wrapIndex(int(y_floor), info.y);
    int y1 = wrapIndex(int(y_floor) + 1, info.y);
    vec3 c00 = textureTexel(info, x0, y0);
    vec3 c10 = textureTexel(info, x1, y0);
    vec3 c01 = textureTexel(info, x0, y1);
    vec3 c11 = textureTexel(info, x1, y1);
    return (1.0 - fy) * ((1.0 - fx) * c00 + fx * c10) + fy * ((1.0 - fx) * c01 + fx * c11);
}

// NormalMapTexels::getNormal()
vec3 normalMapTexel(uvec4 info, int column, int row_from_top) {
    uint packed_xy = normal_texels_buf.data[info.z + uint(row_from_top) * info.x + uint(column)];
    float x = float(bitfieldExtract(int(packed_xy), 0, 16)) / 32767.0;
    float y = float(bitfieldExtract(int(packed_xy), 16, 16)) / 32767.0;
    float z = sqrt(max(0.0, 1.0 - x * x - y * y));
    return normalize(vec3(x, y, z));
}

// NormalMapTexels::sampleBilinear(): texel centres at ((column + 0.5) / (W - 1), 1 - (row + 0.5) / (H - 1)), edge texels beyond them
vec3 normalMapSample(uint map, vec2 uv) {
    uvec4 info = normal_info_buf.data[map];
    int width = int(info.x);
    int height = int(info.y);
    float fx = float(width - 1) * uv.x - 0.5;
    float fy = float(height - 1) * (1.0 - uv.y) - 0.5;
    int x0 = int(floor(fx));
    int y0 = int(floor(fy));
    float wx = fx - float(x0);
    float wy = fy - float(y0);
    int c0 = clamp(x0, 0, width - 1);
    int c1 = clamp(x0 + 1, 0, width - 1);
    int r0 = clamp(y0, 0, height - 1);
    int r1 = clamp(y0 + 1, 0, height - 1);
    vec3 blended = (1.0 - wy) * ((1.0 - wx) * normalMapTexel(info, c0, r0) + wx * normalMapTexel(info, c1, r0)) + wy * ((1.0 - wx) * normalMapTexel(info, c0, r1) + wx * normalMapTexel(info, c1, r1));
    return normalize(blended);
}

// applyTangentSpaceNormal(): a MikkTSpace-style orthonormal frame from dP/du, with the bitangent on the side of dP/dv
vec3 applyTangentSpaceNormal(vec3 tangent_normal, vec3 dPdu, vec3 dPdv, vec3 normal) {
    vec3 T = dPdu - normal * dot(normal, dPdu);
    float lt = length(T);
    if (lt < 1e-12) {
        return normal;
    }
    T = T / lt;
    vec3 B = cross(normal, T);
    float side = dot(B, dPdv);
    if (side == 0.0) {
        return normal;
    }
    if (side < 0.0) {
        B = -B;
    }
    return normalize(tangent_normal.x * T + tangent_normal.y * B + tangent_normal.z * normal);
}

// Unit normal of the smooth surface a patch or triangle stands for at a point on it: its vertex normals interpolated to the point, or the
// facet normal if it has none
vec3 surfaceSmoothNormal(uint record, vec3 point) {
    vec3 facet_normal = recordVector(record, RECORD_FACET_NORMAL);
    if (recordInt(record, RECORD_VERTEX_NORMAL_OFFSET) < 0) {
        return facet_normal;
    }
    float beta, gamma;
    if (!triangleBarycentrics(sceneVertex(record, 0u), sceneVertex(record, 1u), sceneVertex(record, 2u), point, beta, gamma)) {
        return facet_normal; // a triangle too small for its barycentric coordinates to be told
    }
    // The vertex normals all lie on the facet normal's side (PathTracerSceneData::vertex_normals), so their blend cannot vanish
    vec3 normal = (1.0 - beta - gamma) * sceneVertexNormal(record, 0u) + beta * sceneVertexNormal(record, 1u) + gamma * sceneVertexNormal(record, 2u);
    return normal / length(normal);
}

// PathTracer::surfaceLift(): displacement from a point on a triangle with vertex normals to the smooth surface it stands for, on the
// side of the face whose facet normal is front (Hanika 2021); zero for a primitive without vertex normals
vec3 surfaceLift(uint record, vec3 point, vec3 front) {
    vec3 lift = vec3(0.0);
    if (recordInt(record, RECORD_VERTEX_NORMAL_OFFSET) < 0) {
        return lift;
    }
    vec3 v0 = sceneVertex(record, 0u);
    vec3 v1 = sceneVertex(record, 1u);
    vec3 v2 = sceneVertex(record, 2u);
    float beta, gamma;
    if (!triangleBarycentrics(v0, v1, v2, point, beta, gamma)) {
        return lift;
    }
    float side = (dot(front, recordVector(record, RECORD_FACET_NORMAL)) >= 0.0) ? 1.0 : -1.0;
    for (uint corner = 0u; corner < 3u; corner++) {
        vec3 vertex = corner == 0u ? v0 : (corner == 1u ? v1 : v2);
        float weight = corner == 0u ? 1.0 - beta - gamma : (corner == 1u ? beta : gamma);
        vec3 normal = side * sceneVertexNormal(record, corner);
        float below = dot(point - vertex, normal);
        if (below < 0.0) {
            lift = lift - (max(weight, 0.0) * below) * normal;
        }
    }
    return lift;
}

// Shading normal of a point on a patch or triangle: its smooth normal there (surfaceSmoothNormal()), tilted by the normal map if any
vec3 surfaceShadingNormal(uint record, vec3 point, vec3 smooth_normal) {
    int map = recordInt(record, RECORD_NORMAL_MAP);
    if (map < 0 || recordWord(record, RECORD_HAS_TANGENT_FRAME) == 0u) {
        return smooth_normal;
    }
    vec3 tangent_normal = normalMapSample(uint(map), surfaceUV(record, point));
    return applyTangentSpaceNormal(tangent_normal, recordVector(record, RECORD_DPDU), recordVector(record, RECORD_DPDV), smooth_normal);
}
