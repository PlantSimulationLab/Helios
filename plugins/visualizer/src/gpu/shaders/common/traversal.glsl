// Ray traversal of the path tracer's scene on the GPU: nearest hit or any hit, with the CPU tracer's (the collision detection plug-in's)
// primitives, hit tolerances and texture-mask texels (see PathTracerRayBackend.h).
//
// The scene occupies storage buffers 0 to 5 of set 0 (see VulkanScene), and the stack-overflow counter buffer TRAVERSAL_STATUS_BINDING, which
// the including shader must define. The compressed 8-wide BVH node layout and its decoding are those of the radiation plug-in's Vulkan
// backend (plugins/radiation/shaders/common/bvh_traversal.glsl at commit 98f421392), built by PathTracerBVHBuilder. Primitive index i is
// record i of the scene data (PathTracerSceneRecord, read word by word: its float[3] fields are packed, not aligned to 16 bytes).
//
// Leaf records, 4 vec4 per primitive slot (in BVH leaf order):
//   patch / triangle: (v0, primitive index bits) (dual basis u, flags bits) (dual basis v, |e1|^2) (unit normal, |e2|^2)
//   voxel:            (lower corner = vertex 0, primitive index bits) (unit x axis, flags bits) (unit y axis, 0) (upper corner = vertex 6, 0)
// Patch parameters (s, t) along the edges v0->v1 and v0->v3, or triangle barycentrics along v0->v1 and v0->v2, are dot products of the
// offset from v0 with the dual basis.
//
// With TRAVERSAL_HARDWARE defined (the "_hardware" variant of each shader, see ShaderSources.cmake) the device's ray-tracing hardware finds
// the hits (GL_EXT_ray_query, which the including shader must enable) in an acceleration structure of triangles: two per patch, one per
// triangle and twelve per voxel. Binding 0 then holds the leaf slot of each of those triangles instead of the BVH nodes, the leaf records
// are in primitive order (slot i is primitive i), and the including shader defines TRAVERSAL_ACCELERATION_STRUCTURE_BINDING. The device's
// triangle test is exact where the software test has tolerances: a ray must meet the triangle itself (no overshoot of the edges, and
// rays nearly parallel to it are not turned away), which matters to rays that graze an edge. The device also chooses the nearest hit by
// its own distances, which are off by micrometres where vertices are far from the ray, so of two surfaces closer together than that it
// can choose the other one. The nearest distance a primitive is hit from is the software test's, as are the distance, the edge parameters
// and so the texture-mask texel of a hit, which are computed from the leaf record.

#ifdef TRAVERSAL_HARDWARE
layout(std430, set = 0, binding = 0) readonly buffer TraversalTriangleSlots {
    uint words[];
} triangle_slots_buf; // word 0: the number of triangles in the structure's first geometry; then the leaf slot of each triangle, geometry by geometry
layout(set = 0, binding = TRAVERSAL_ACCELERATION_STRUCTURE_BINDING) uniform accelerationStructureEXT scene_structure;
#else
layout(std430, set = 0, binding = 0) readonly buffer TraversalNodes {
    float data[];
} bvh_buf;
#endif
layout(std430, set = 0, binding = 1) readonly buffer TraversalLeafRecords {
    vec4 records[];
} leaf_records_buf;
layout(std430, set = 0, binding = 2) readonly buffer SceneRecords {
    uint words[];
} records_buf; // 24 words per primitive (PathTracerSceneRecord)
layout(std430, set = 0, binding = 3) readonly buffer SceneUVs {
    float data[];
} uvs_buf; // 2 per texture coordinate
layout(std430, set = 0, binding = 4) readonly buffer TraversalMaskBits {
    uint words[];
} mask_bits_buf; // 1 = opaque, rows from the top; bit k at position k % 32 of word k / 32
layout(std430, set = 0, binding = 5) readonly buffer TraversalMaskInfo {
    uvec4 data[];
} mask_info_buf; // per mask: width, height, first bit, 0
layout(std430, set = 0, binding = TRAVERSAL_STATUS_BINDING) buffer TraversalStatus {
    uint stack_overflows; // rays whose traversal could not finish: its stack overflowed or, with hardware traversal, the ray met more near
                          // hits than it passes over (their result would be wrong; the host raises an error)
} traversal_status_buf;

const uint TRAVERSAL_MISS = 0xFFFFFFFFu;
const uint LEAF_FLAG_TRIANGLE = 1u;
const uint LEAF_FLAG_NEVER_HIT = 2u;
const uint LEAF_FLAG_VOXEL = 4u;
const uint TRAVERSAL_STACK_SIZE = 80u;
const uint TRAVERSAL_SLOT_MASKS[8] = uint[8](0x00u, 0x01u, 0x03u, 0x07u, 0x0Fu, 0x1Fu, 0x3Fu, 0x7Fu);
// The collision detection plug-in's tolerances (see traversalIntersectFacet() for those of patches and triangles): hits nearer than 1e-6 are
// ignored; triangle barycentrics may overshoot the edges by 1e-5
const float TRAVERSAL_MIN_DISTANCE = 1e-6;
const float TRAVERSAL_EDGE_EPSILON = 1e-5;
const float TRAVERSAL_FLOAT_MAX = 3.402823466e+38;

// Word offsets of the fields of a scene record (PathTracerSceneRecord; checked by static_assert in PathTracerScene.h)
const uint RECORD_WORDS = 24u;
const uint RECORD_UUID = 0u;
const uint RECORD_TYPE = 1u;
const uint RECORD_VERTEX_OFFSET = 2u;
const uint RECORD_VERTEX_COUNT = 3u;
const uint RECORD_UV_OFFSET = 4u;
const uint RECORD_UV_COUNT = 5u;
const uint RECORD_MATERIAL = 6u;
const uint RECORD_COLOR_TEXTURE = 7u;
const uint RECORD_NORMAL_MAP = 8u;
const uint RECORD_HAS_TANGENT_FRAME = 9u;
const uint RECORD_COLOR = 10u;
const uint RECORD_FACET_NORMAL = 13u;
const uint RECORD_DPDU = 16u;
const uint RECORD_DPDV = 19u;
const uint RECORD_MASK = 22u;
// Context primitive types
const uint PRIMITIVE_PATCH = 0u;
const uint PRIMITIVE_TRIANGLE = 1u;
const uint PRIMITIVE_VOXEL = 2u;

// Index into [0, size) of a texel coordinate that may be negative, repeating every size texels. GLSL leaves % undefined for a negative
// operand (NVIDIA's -1 % 5 is not -1), so the coordinate is first moved up by whole periods and % sees only non-negative numbers.
int wrapIndex(int coordinate, uint size) {
    int period = int(size);
    if (coordinate < 0) {
        coordinate += period * ((period - 1 - coordinate) / period);
    }
    return coordinate % period;
}

uint recordWord(uint record, uint field) {
    return records_buf.words[record * RECORD_WORDS + field];
}

int recordInt(uint record, uint field) {
    return int(records_buf.words[record * RECORD_WORDS + field]);
}

vec3 recordVector(uint record, uint field) {
    uint base = record * RECORD_WORDS + field;
    return vec3(uintBitsToFloat(records_buf.words[base]), uintBitsToFloat(records_buf.words[base + 1u]), uintBitsToFloat(records_buf.words[base + 2u]));
}

// Texture coordinate k of a record
vec2 sceneUV(uint record, uint k) {
    uint base = 2u * (recordWord(record, RECORD_UV_OFFSET) + k);
    return vec2(uvs_buf.data[base], uvs_buf.data[base + 1u]);
}

vec3 traversalInverseDirection(vec3 direction) {
    const float LARGE = 1e30;
    return vec3(abs(direction.x) > 1e-30 ? 1.0 / direction.x : LARGE, abs(direction.y) > 1e-30 ? 1.0 / direction.y : LARGE, abs(direction.z) > 1e-30 ? 1.0 / direction.z : LARGE);
}

uint traversalSlotFlags(uint slot) {
    return floatBitsToUint(leaf_records_buf.records[slot * 4u + 1u].w);
}

// Index (into the scene's primitive list) of the primitive in a leaf slot
uint traversalSlotPrimitive(uint slot) {
    return floatBitsToUint(leaf_records_buf.records[slot * 4u].w);
}

// Ray against a patch or triangle: plane, then the edge parameters, with the tolerances of the collision detection plug-in's tests
// (CollisionDetection::triangleIntersect() and patchIntersect()), which differ between the two:
// - triangle: parallel when the cosine between the ray and the normal is at most 1e-5; hits nearer than 1e-5 (10 micrometres) ignored;
//   barycentrics may overshoot the edges by 1e-5;
// - patch: parallel when that cosine is at most 1e-8; hits nearer than TRAVERSAL_MIN_DISTANCE ignored; the offset from v0 projected on an
//   edge e (offset . e, in squared length units) may overshoot by 1e-8, i.e. the edge parameter by 1e-8 / |e|^2.
bool traversalIntersectFacet(uint slot, vec3 origin, vec3 direction, float max_distance, out float distance, out vec2 parameters) {
    uint base = slot * 4u;
    vec4 anchor = leaf_records_buf.records[base];
    vec4 dual_u = leaf_records_buf.records[base + 1u];
    vec4 dual_v = leaf_records_buf.records[base + 2u];
    vec4 normal = leaf_records_buf.records[base + 3u];
    bool is_triangle = (floatBitsToUint(dual_u.w) & LEAF_FLAG_TRIANGLE) != 0u;
    distance = 0.0;
    parameters = vec2(0.0);
    float denominator = dot(direction, normal.xyz);
    if (abs(denominator) <= (is_triangle ? 1e-5 : 1e-8)) {
        return false;
    }
    distance = dot(anchor.xyz - origin, normal.xyz) / denominator;
    if (distance <= (is_triangle ? 1e-5 : TRAVERSAL_MIN_DISTANCE) || distance >= max_distance) {
        return false;
    }
    vec3 offset = origin + direction * distance - anchor.xyz;
    parameters = vec2(dot(offset, dual_u.xyz), dot(offset, dual_v.xyz));
    if (is_triangle) {
        return parameters.x >= -TRAVERSAL_EDGE_EPSILON && parameters.y >= -TRAVERSAL_EDGE_EPSILON && parameters.x + parameters.y <= 1.0 + TRAVERSAL_EDGE_EPSILON;
    }
    // The squared edge lengths are in the w components of the dual-basis v and normal records
    float epsilon_u = 1e-8 / dual_v.w;
    float epsilon_v = 1e-8 / normal.w;
    return parameters.x >= -epsilon_u && parameters.x <= 1.0 + epsilon_u && parameters.y >= -epsilon_v && parameters.y <= 1.0 + epsilon_v;
}

// Axes of a voxel's frame (its z axis is perpendicular to the other two: voxels rotate only about z)
void traversalVoxelAxes(uint slot, out vec3 axes[3]) {
    axes[0] = leaf_records_buf.records[slot * 4u + 1u].xyz;
    axes[1] = leaf_records_buf.records[slot * 4u + 2u].xyz;
    axes[2] = normalize(cross(axes[0], axes[1]));
}

// Ray against a voxel: the slab test of CollisionDetection::intersectCachedPrimitive(), in the voxel's frame. A ray starting inside the
// voxel meets it where it leaves.
bool traversalIntersectVoxel(uint slot, vec3 origin, vec3 direction, float max_distance, out float distance) {
    vec3 lower = leaf_records_buf.records[slot * 4u].xyz;
    vec3 upper = leaf_records_buf.records[slot * 4u + 3u].xyz;
    vec3 axes[3];
    traversalVoxelAxes(slot, axes);
    float near_distance = -TRAVERSAL_FLOAT_MAX;
    float far_distance = TRAVERSAL_FLOAT_MAX;
    distance = 0.0;
    for (int axis = 0; axis < 3; axis++) {
        float slab_min = min(dot(lower, axes[axis]), dot(upper, axes[axis]));
        float slab_max = max(dot(lower, axes[axis]), dot(upper, axes[axis]));
        float direction_component = dot(direction, axes[axis]);
        float origin_component = dot(origin, axes[axis]);
        if (abs(direction_component) < 1e-8) {
            if (origin_component < slab_min || origin_component > slab_max) {
                return false;
            }
        } else {
            float t1 = (slab_min - origin_component) / direction_component;
            float t2 = (slab_max - origin_component) / direction_component;
            near_distance = max(near_distance, min(t1, t2));
            far_distance = min(far_distance, max(t1, t2));
            if (near_distance > far_distance) {
                return false;
            }
        }
    }
    if (far_distance < 0.0) {
        return false;
    }
    distance = (near_distance >= TRAVERSAL_MIN_DISTANCE) ? near_distance : far_distance;
    return distance >= TRAVERSAL_MIN_DISTANCE && distance < max_distance;
}

// Outward unit normal of the face of a voxel at a point on it: the face whose axis has the largest coordinate relative to the half-extent
vec3 traversalVoxelNormal(uint slot, vec3 point) {
    vec3 lower = leaf_records_buf.records[slot * 4u].xyz;
    vec3 upper = leaf_records_buf.records[slot * 4u + 3u].xyz;
    vec3 axes[3];
    traversalVoxelAxes(slot, axes);
    vec3 offset = point - 0.5 * (lower + upper);
    float local[3];
    float relative[3];
    for (int axis = 0; axis < 3; axis++) {
        local[axis] = dot(offset, axes[axis]);
        relative[axis] = abs(local[axis]) / (0.5 * abs(dot(upper - lower, axes[axis])));
    }
    int face = (relative[0] >= relative[1] && relative[0] >= relative[2]) ? 0 : (relative[1] >= relative[2] ? 1 : 2);
    return (local[face] > 0.0 ? 1.0 : -1.0) * axes[face];
}

// Whether the texture mask of a primitive is opaque at a hit (CollisionDetection::isHitTexelOpaque): (u,v) wrapped into [0,1), column
// int(u * width), row int((1 - v) * height) from the top
bool traversalHitIsOpaque(uint primitive, vec2 parameters, bool is_triangle) {
    int mask_index = recordInt(primitive, RECORD_MASK);
    if (mask_index < 0) {
        return true;
    }
    uvec4 mask = mask_info_buf.data[uint(mask_index)];
    if (mask.x == 0u || mask.y == 0u) {
        return true;
    }
    uint uv_count = recordWord(primitive, RECORD_UV_COUNT);
    vec2 uv;
    if (is_triangle) {
        if (uv_count != 3u) {
            return true;
        }
        vec2 uv0 = sceneUV(primitive, 0u);
        uv = uv0 + parameters.x * (sceneUV(primitive, 1u) - uv0) + parameters.y * (sceneUV(primitive, 2u) - uv0);
    } else {
        float s = clamp(parameters.x, 0.0, 1.0);
        float t = clamp(parameters.y, 0.0, 1.0);
        if (uv_count == 4u) {
            uv = (1.0 - s) * (1.0 - t) * sceneUV(primitive, 0u) + s * (1.0 - t) * sceneUV(primitive, 1u) + s * t * sceneUV(primitive, 2u) + (1.0 - s) * t * sceneUV(primitive, 3u);
        } else {
            uv = vec2(s, t);
        }
    }
    uv -= floor(uv);
    int column = clamp(int(uv.x * float(mask.x)), 0, int(mask.x) - 1);
    int row = clamp(int((1.0 - uv.y) * float(mask.y)), 0, int(mask.y) - 1);
    uint bit = mask.z + uint(row) * mask.x + uint(column);
    return ((mask_bits_buf.words[bit >> 5u] >> (bit & 31u)) & 1u) != 0u;
}

#ifdef TRAVERSAL_HARDWARE

// Distance and edge parameters of the point where a ray meets the plane of a patch or triangle that the device found it to hit at
// device_distance: the plane distance of traversalIntersectFacet() where that test would compute it (the ray not nearly parallel to the
// plane), so that hits have the software traversal's distances; otherwise the device's distance, which stays accurate at grazing angles.
void traversalFacetHit(uint slot, vec3 origin, vec3 direction, float device_distance, out float distance, out vec2 parameters) {
    uint base = slot * 4u;
    vec4 anchor = leaf_records_buf.records[base];
    vec4 dual_u = leaf_records_buf.records[base + 1u];
    vec4 dual_v = leaf_records_buf.records[base + 2u];
    vec4 normal = leaf_records_buf.records[base + 3u];
    bool is_triangle = (floatBitsToUint(dual_u.w) & LEAF_FLAG_TRIANGLE) != 0u;
    float denominator = dot(direction, normal.xyz);
    distance = device_distance;
    if (abs(denominator) > (is_triangle ? 1e-5 : 1e-8)) {
        distance = dot(anchor.xyz - origin, normal.xyz) / denominator;
    }
    vec3 offset = origin + direction * distance - anchor.xyz;
    parameters = vec2(dot(offset, dual_u.xyz), dot(offset, dual_v.xyz));
}

// Leaf slot of a triangle of the acceleration structure
uint traversalTriangleSlot(int geometry, int triangle) {
    uint first = (geometry == 0) ? 0u : triangle_slots_buf.words[0];
    return triangle_slots_buf.words[1u + first + uint(triangle)];
}

// The software test's nearest distance of a triangle (see traversalIntersectFacet()); everything else is hit from TRAVERSAL_MIN_DISTANCE
const float TRAVERSAL_TRIANGLE_MIN_DISTANCE = 1e-5;
// Hits the software test would not make that a ray may pass over, one query each (they are rare, and seldom more than two to a ray). A ray
// that meets more is counted in the status buffer, for the host to raise an error (VulkanScene::unfinishedTraversalMessage()).
const int TRAVERSAL_PASSED_OVER_HITS = 16;

// Trace a ray (unit direction) with the device's ray-tracing hardware. Returns the leaf slot hit, or TRAVERSAL_MISS; distance is set for a
// hit. With any_hit, stops at the first hit found (not necessarily the nearest).
//
// A patch or triangle is hit only where the software test would hit it by distance: beyond the nearest distance of its kind, measured to
// its plane. That differs from the device's own answer in two cases, both for a ray that leaves a surface from a few micrometres off it:
// - the device has one nearest distance for a ray, the software test one per kind of primitive. A triangle is not hit nearer than
//   TRAVERSAL_TRIANGLE_MIN_DISTANCE (the ray can start on its wrong side by rounding), a patch from TRAVERSAL_MIN_DISTANCE;
// - the device finds the distance to a triangle from vertices relative to the ray, which loses the micrometres when the vertices are
//   hundreds of units away: a ray leaving a large patch is then found to meet it just ahead, where its plane is in fact behind.
// So the ray is traced from the smaller distance, and where it meets a hit the software test would not make, it is traced again from just
// beyond that hit (for the nearest hit, since a first hit found beyond it could hide a nearer one).
uint traceSceneRay(vec3 origin, vec3 direction, bool any_hit, float max_distance, out float distance) {
    float min_distance = TRAVERSAL_MIN_DISTANCE;
    bool first_hit_suffices = any_hit;
    distance = TRAVERSAL_FLOAT_MAX;
    if (!(max_distance > min_distance)) {
        return TRAVERSAL_MISS; // a ray to something right at its origin, which the device does not take
    }
    for (int passed_over = 0; passed_over <= TRAVERSAL_PASSED_OVER_HITS; passed_over++) {
        rayQueryEXT query;
        rayQueryInitializeEXT(query, scene_structure, first_hit_suffices ? gl_RayFlagsTerminateOnFirstHitEXT : gl_RayFlagsNoneEXT, 0xFFu, origin, min_distance, direction, max_distance);
        // The device commits the hits of primitives without a texture mask itself; the triangles of masked primitives come here as candidates
        while (rayQueryProceedEXT(query)) {
            if (rayQueryGetIntersectionTypeEXT(query, false) != gl_RayQueryCandidateIntersectionTriangleEXT) {
                continue;
            }
            uint candidate_slot = traversalTriangleSlot(rayQueryGetIntersectionGeometryIndexEXT(query, false), rayQueryGetIntersectionPrimitiveIndexEXT(query, false));
            bool candidate_is_triangle = (traversalSlotFlags(candidate_slot) & LEAF_FLAG_TRIANGLE) != 0u;
            float candidate_distance;
            vec2 parameters;
            traversalFacetHit(candidate_slot, origin, direction, rayQueryGetIntersectionTEXT(query, false), candidate_distance, parameters);
            if (candidate_distance <= (candidate_is_triangle ? TRAVERSAL_TRIANGLE_MIN_DISTANCE : TRAVERSAL_MIN_DISTANCE)) {
                continue;
            }
            if (traversalHitIsOpaque(traversalSlotPrimitive(candidate_slot), parameters, candidate_is_triangle)) {
                rayQueryConfirmIntersectionEXT(query);
            }
        }
        if (rayQueryGetIntersectionTypeEXT(query, true) == gl_RayQueryCommittedIntersectionNoneEXT) {
            return TRAVERSAL_MISS;
        }
        uint slot = traversalTriangleSlot(rayQueryGetIntersectionGeometryIndexEXT(query, true), rayQueryGetIntersectionPrimitiveIndexEXT(query, true));
        uint flags = traversalSlotFlags(slot);
        float device_distance = rayQueryGetIntersectionTEXT(query, true);
        if ((flags & LEAF_FLAG_VOXEL) != 0u) {
            // The slab test's distance where it finds the hit too (a ray along an edge of the box can meet a face the slab test rejects)
            if (!traversalIntersectVoxel(slot, origin, direction, TRAVERSAL_FLOAT_MAX, distance)) {
                distance = device_distance;
            }
            return slot;
        }
        vec2 unused_parameters;
        traversalFacetHit(slot, origin, direction, device_distance, distance, unused_parameters);
        if (distance > (((flags & LEAF_FLAG_TRIANGLE) != 0u) ? TRAVERSAL_TRIANGLE_MIN_DISTANCE : TRAVERSAL_MIN_DISTANCE)) {
            return slot;
        }
        // Not a hit of the software test: pass over it. The nearest hit is wanted from here on, from the same distance if this hit was
        // only the first one found, otherwise from the next distance the device can tell from this one.
        if (first_hit_suffices) {
            first_hit_suffices = false;
        } else {
            min_distance = uintBitsToFloat(floatBitsToUint(device_distance) + 2u);
            if (!(min_distance < max_distance)) {
                distance = TRAVERSAL_FLOAT_MAX;
                return TRAVERSAL_MISS;
            }
        }
    }
    // More such hits than a ray passes over: what it meets is not known, which the host must not take for a miss
    atomicAdd(traversal_status_buf.stack_overflows, 1u);
    distance = TRAVERSAL_FLOAT_MAX;
    return TRAVERSAL_MISS;
}

#else

// Trace a ray (unit direction) no farther than max_distance (TRAVERSAL_FLOAT_MAX for no limit). Returns the leaf slot hit, or TRAVERSAL_MISS; distance is set for a hit. With any_hit, stops at the first
// hit found (not necessarily the nearest).
uint traceSceneRay(vec3 origin, vec3 direction, bool any_hit, float max_distance, out float distance) {
    vec3 inverse_direction = traversalInverseDirection(direction);
    uint stack[TRAVERSAL_STACK_SIZE];
    int stack_size = 0;
    stack[stack_size++] = 0u;
    float closest = max_distance;
    uint closest_slot = TRAVERSAL_MISS;
    bool overflowed = false;

    while (stack_size > 0) {
        uint node = stack[--stack_size];
        uint base = node * 32u;
        vec3 node_origin = vec3(bvh_buf.data[base], bvh_buf.data[base + 1u], bvh_buf.data[base + 2u]);
        uint exponents = floatBitsToUint(bvh_buf.data[base + 3u]);
        float scale_x = uintBitsToFloat((exponents & 0xFFu) << 23);
        float scale_y = uintBitsToFloat(((exponents >> 8u) & 0xFFu) << 23);
        float scale_z = uintBitsToFloat(((exponents >> 16u) & 0xFFu) << 23);
        uint quantized[12];
        for (uint k = 0u; k < 12u; k++) {
            quantized[k] = floatBitsToUint(bvh_buf.data[base + 4u + k]);
        }
        uint hit_children = 0u;
        for (uint child = 0u; child < 8u; child++) {
            uint word = child >> 2u;
            int bit = int((child & 3u) * 8u);
            vec3 child_min = node_origin + vec3(float(bitfieldExtract(quantized[0u + word], bit, 8)) * scale_x, float(bitfieldExtract(quantized[2u + word], bit, 8)) * scale_y, float(bitfieldExtract(quantized[4u + word], bit, 8)) * scale_z);
            vec3 child_max = node_origin + vec3(float(bitfieldExtract(quantized[6u + word], bit, 8)) * scale_x, float(bitfieldExtract(quantized[8u + word], bit, 8)) * scale_y, float(bitfieldExtract(quantized[10u + word], bit, 8)) * scale_z);
            vec3 t1 = (child_min - origin) * inverse_direction;
            vec3 t2 = (child_max - origin) * inverse_direction;
            vec3 t_low = min(t1, t2);
            vec3 t_high = max(t1, t2);
            float entry = max(max(t_low.x, t_low.y), t_low.z);
            float exit = min(min(t_high.x, t_high.y), t_high.z);
            if (entry <= exit && exit >= 0.0 && entry <= closest) {
                hit_children |= (1u << child);
            }
        }
        if (hit_children == 0u) {
            continue;
        }
        uint internal_mask = floatBitsToUint(bvh_buf.data[base + 16u]) & 0xFFu;
        uint first_child_node = floatBitsToUint(bvh_buf.data[base + 18u]);
        uint remaining = hit_children;
        while (remaining != 0u) {
            uint child = findLSB(remaining);
            remaining &= remaining - 1u;
            if ((internal_mask & (1u << child)) != 0u) {
                if (stack_size < int(TRAVERSAL_STACK_SIZE)) {
                    stack[stack_size++] = first_child_node + bitCount(internal_mask & TRAVERSAL_SLOT_MASKS[child]);
                } else {
                    overflowed = true;
                }
                continue;
            }
            uint first_slot = floatBitsToUint(bvh_buf.data[base + 20u + child]);
            uint count_word = floatBitsToUint(bvh_buf.data[base + 28u + (child >> 1u)]);
            uint slot_count = bitfieldExtract(count_word, int((child & 1u) * 16u), 16);
            for (uint k = 0u; k < slot_count; k++) {
                uint slot = first_slot + k;
                uint flags = traversalSlotFlags(slot);
                if ((flags & LEAF_FLAG_NEVER_HIT) != 0u) {
                    continue;
                }
                float hit_distance;
                if ((flags & LEAF_FLAG_VOXEL) != 0u) {
                    if (!traversalIntersectVoxel(slot, origin, direction, closest, hit_distance)) {
                        continue;
                    }
                } else {
                    vec2 parameters;
                    if (!traversalIntersectFacet(slot, origin, direction, closest, hit_distance, parameters)) {
                        continue;
                    }
                    if (!traversalHitIsOpaque(traversalSlotPrimitive(slot), parameters, (flags & LEAF_FLAG_TRIANGLE) != 0u)) {
                        continue;
                    }
                }
                closest = hit_distance;
                closest_slot = slot;
                if (any_hit) {
                    distance = closest;
                    return closest_slot;
                }
            }
        }
    }
    if (overflowed) {
        atomicAdd(traversal_status_buf.stack_overflows, 1u);
    }
    distance = closest;
    return closest_slot;
}

#endif

// Unit normal of the face hit at a point (its sign is not specified for patches and triangles)
vec3 traversalHitNormal(uint slot, vec3 point) {
    if ((traversalSlotFlags(slot) & LEAF_FLAG_VOXEL) != 0u) {
        return traversalVoxelNormal(slot, point);
    }
    return leaf_records_buf.records[slot * 4u + 3u].xyz;
}
