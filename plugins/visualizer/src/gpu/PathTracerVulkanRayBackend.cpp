/** \file "PathTracerVulkanRayBackend.cpp" Ray queries of the path tracer answered on the Vulkan device, and other device-side helpers.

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

#include "PathTracerBVHBuilder.h"
#include "PathTracerVulkan.h"

using namespace helios;
using namespace helios::pathtracer_gpu;

namespace {

    // Leaf record flags, as in shaders/common/traversal.glsl
    constexpr uint32_t LEAF_FLAG_TRIANGLE = 1u;
    constexpr uint32_t LEAF_FLAG_NEVER_HIT = 2u;
    constexpr uint32_t LEAF_FLAG_VOXEL = 4u;
    // Primitive types of the BVH build
    constexpr uint32_t BVH_TYPE_PATCH = 0u;
    constexpr uint32_t BVH_TYPE_TRIANGLE = 1u;
    constexpr uint32_t BVH_TYPE_VOXEL = 2u;
    constexpr uint32_t MISS_INDEX = 0xFFFFFFFFu;
    constexpr uint32_t RAY_QUERY_WORKGROUP_SIZE = 64; // local_size_x of ray_query.comp
    //! Rays traced per dispatch at most, so that the ray and result buffers stay small (64 MB of rays and results)
    constexpr size_t MAX_RAYS_PER_DISPATCH = size_t(1) << 20;

    //! The scene in the layout of shaders/common/traversal.glsl (bindings 0 to 5)
    struct TraversalScene {
        std::vector<uint8_t> nodes;
        std::vector<float> leaf_records; // 16 floats per leaf slot
        std::vector<uint32_t> mask_texels;
        std::vector<uint32_t> mask_info; // 4 per mask
        std::vector<int32_t> primitive_info; // 4 per primitive
        std::vector<float> primitive_uv; // 8 per primitive
    };

    void setFacetRecord(float *record, const std::vector<vec3> &vertices, bool triangle, uint32_t primitive) {
        // Dual basis (du, dv) of the edges e1 = v1 - v0 and e2 = v3 - v0 (patch) or v2 - v0 (triangle) in the facet's plane, in double precision:
        // du.e1 = dv.e2 = 1 and du.e2 = dv.e1 = 0, so the edge parameters of a point are the dot products of its offset from v0 with them
        const vec3 &v0 = vertices[0];
        const vec3 &far_vertex = triangle ? vertices[2] : vertices[3];
        const double e1[3] = {double(vertices[1].x) - v0.x, double(vertices[1].y) - v0.y, double(vertices[1].z) - v0.z};
        const double e2[3] = {double(far_vertex.x) - v0.x, double(far_vertex.y) - v0.y, double(far_vertex.z) - v0.z};
        const double normal[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
        const double normal_length = std::sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
        uint32_t flags = triangle ? LEAF_FLAG_TRIANGLE : 0u;
        double du[3] = {0, 0, 0}, dv[3] = {0, 0, 0}, unit_normal[3] = {0, 0, 1};
        if (normal_length > 0) {
            for (int c = 0; c < 3; c++) {
                unit_normal[c] = normal[c] / normal_length;
            }
            du[0] = (e2[1] * unit_normal[2] - e2[2] * unit_normal[1]) / normal_length;
            du[1] = (e2[2] * unit_normal[0] - e2[0] * unit_normal[2]) / normal_length;
            du[2] = (e2[0] * unit_normal[1] - e2[1] * unit_normal[0]) / normal_length;
            dv[0] = (unit_normal[1] * e1[2] - unit_normal[2] * e1[1]) / normal_length;
            dv[1] = (unit_normal[2] * e1[0] - unit_normal[0] * e1[2]) / normal_length;
            dv[2] = (unit_normal[0] * e1[1] - unit_normal[1] * e1[0]) / normal_length;
        } else {
            flags |= LEAF_FLAG_NEVER_HIT; // a facet of zero area
        }
        record[0] = v0.x;
        record[1] = v0.y;
        record[2] = v0.z;
        std::memcpy(&record[3], &primitive, 4);
        for (int c = 0; c < 3; c++) {
            record[4 + c] = float(du[c]);
            record[8 + c] = float(dv[c]);
            record[12 + c] = float(unit_normal[c]);
        }
        std::memcpy(&record[7], &flags, 4);
        // Squared edge lengths, for the patch edge tolerance of the collision detection plug-in (1e-8 in squared length units); a facet of
        // zero area is never hit, so its values only need to be finite
        const double e1_squared = e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2];
        const double e2_squared = e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2];
        record[11] = float(e1_squared > 0 ? e1_squared : 1.0);
        record[15] = float(e2_squared > 0 ? e2_squared : 1.0);
    }

    void setVoxelRecord(float *record, const std::vector<vec3> &vertices, uint32_t primitive) {
        // As the collision detection plug-in caches a voxel: vertex 0, the opposite corner (vertex 6), and the unit axes along the edges from
        // vertex 0 to vertices 1 and 3; a voxel with an edge of zero length cannot be hit
        const vec3 x_edge = vertices[1] - vertices[0];
        const vec3 y_edge = vertices[3] - vertices[0];
        const vec3 z_edge = vertices[4] - vertices[0];
        uint32_t flags = LEAF_FLAG_VOXEL;
        vec3 x_axis(0, 0, 0), y_axis(0, 0, 0);
        if (x_edge.magnitude() == 0.f || y_edge.magnitude() == 0.f || z_edge.magnitude() == 0.f) {
            flags |= LEAF_FLAG_NEVER_HIT;
        } else {
            x_axis = x_edge / x_edge.magnitude();
            y_axis = y_edge / y_edge.magnitude();
        }
        record[0] = vertices[0].x;
        record[1] = vertices[0].y;
        record[2] = vertices[0].z;
        std::memcpy(&record[3], &primitive, 4);
        record[4] = x_axis.x;
        record[5] = x_axis.y;
        record[6] = x_axis.z;
        std::memcpy(&record[7], &flags, 4);
        record[8] = y_axis.x;
        record[9] = y_axis.y;
        record[10] = y_axis.z;
        record[11] = 0.f;
        record[12] = vertices[6].x;
        record[13] = vertices[6].y;
        record[14] = vertices[6].z;
        record[15] = 0.f;
    }

    //! The traversal scene of Context primitives; primitive index i is UUIDs[i]
    TraversalScene buildTraversalScene(Context *context, const std::vector<uint> &UUIDs) {
        const size_t primitive_count = UUIDs.size();
        BVHGeometry geometry;
        geometry.primitive_count = primitive_count;
        geometry.primitive_types.resize(primitive_count);
        geometry.bounds.resize(primitive_count);
        std::vector<std::vector<vec3>> vertices(primitive_count);
        TraversalScene scene;
        scene.primitive_info.assign(4 * primitive_count, 0);
        scene.primitive_uv.assign(8 * primitive_count, 0.f);
        std::map<const std::vector<std::vector<bool>> *, int> mask_index_of_data;

        for (size_t index = 0; index < primitive_count; index++) {
            const uint UUID = UUIDs[index];
            const PrimitiveType type = context->getPrimitiveType(UUID);
            if (type == PRIMITIVE_TYPE_PATCH) {
                geometry.primitive_types[index] = BVH_TYPE_PATCH;
            } else if (type == PRIMITIVE_TYPE_TRIANGLE) {
                geometry.primitive_types[index] = BVH_TYPE_TRIANGLE;
            } else if (type == PRIMITIVE_TYPE_VOXEL) {
                geometry.primitive_types[index] = BVH_TYPE_VOXEL;
            } else {
                helios_runtime_error("ERROR (PathTracerVulkanRayBackend::build): Primitive " + std::to_string(UUID) + " is of a type the path tracer cannot trace (only patches, triangles and voxels).");
            }
            vertices[index] = context->getPrimitiveVertices(UUID);
            AABB bounds{vertices[index][0], vertices[index][0]};
            for (const vec3 &vertex: vertices[index]) {
                bounds.expand(AABB{vertex, vertex});
            }
            geometry.bounds[index] = bounds;

            // Texture mask (voxels have none: the collision detection plug-in does not cut them)
            scene.primitive_info[4 * index] = -1;
            if (type != PRIMITIVE_TYPE_VOXEL && context->primitiveTextureHasTransparencyChannel(UUID)) {
                const std::vector<std::vector<bool>> *mask = context->getPrimitiveTextureTransparencyData(UUID);
                const int2 size = context->getPrimitiveTextureSize(UUID);
                auto found = mask_index_of_data.find(mask);
                int mask_index;
                if (found == mask_index_of_data.end()) {
                    mask_index = int(scene.mask_info.size() / 4);
                    mask_index_of_data[mask] = mask_index;
                    const uint32_t first_texel = uint32_t(scene.mask_texels.size());
                    scene.mask_info.insert(scene.mask_info.end(), {uint32_t(size.x), uint32_t(size.y), first_texel, 0u});
                    for (int row = 0; row < size.y; row++) {
                        for (int column = 0; column < size.x; column++) {
                            const bool opaque = row < int(mask->size()) && column < int((*mask)[row].size()) && (*mask)[row][column];
                            scene.mask_texels.push_back(opaque ? 1u : 0u);
                        }
                    }
                } else {
                    mask_index = found->second;
                }
                scene.primitive_info[4 * index] = mask_index;
                const std::vector<vec2> uv = context->getPrimitiveTextureUV(UUID);
                scene.primitive_info[4 * index + 1] = int(uv.size());
                for (size_t k = 0; k < uv.size() && k < 4; k++) {
                    scene.primitive_uv[8 * index + 2 * k] = uv[k].x;
                    scene.primitive_uv[8 * index + 2 * k + 1] = uv[k].y;
                }
            }
        }

        BVHBuilder builder;
        const std::vector<BVHNode> binary_nodes = builder.build(geometry);
        const std::vector<CWBVH_Node> wide_nodes = builder.convertToCWBVH(binary_nodes);
        if (wide_nodes.empty()) {
            helios_runtime_error("ERROR (PathTracerVulkanRayBackend::build): The BVH of " + std::to_string(primitive_count) + " primitives could not be built.");
        }
        scene.nodes.resize(wide_nodes.size() * sizeof(CWBVH_Node));
        std::memcpy(scene.nodes.data(), wide_nodes.data(), scene.nodes.size());

        const std::vector<uint32_t> &leaf_order = builder.getPrimitiveIndices();
        scene.leaf_records.assign(std::max<size_t>(1, leaf_order.size()) * 16, 0.f);
        for (size_t slot = 0; slot < leaf_order.size(); slot++) {
            const uint32_t primitive = leaf_order[slot];
            float *record = &scene.leaf_records[16 * slot];
            const uint32_t type = geometry.primitive_types[primitive];
            if (type == BVH_TYPE_VOXEL) {
                setVoxelRecord(record, vertices[primitive], primitive);
            } else {
                setFacetRecord(record, vertices[primitive], type == BVH_TYPE_TRIANGLE, primitive);
            }
        }
        return scene;
    }

    //! Rays and results of one dispatch of ray_query.comp
    struct RayQueryParameters {
        uint32_t ray_count;
        uint32_t any_hit;
    };

    class VulkanRayBackend final : public PathTracerRayBackend {
    public:
        explicit VulkanRayBackend(Context *context) : context(context), device(VulkanDevice::acquire()) {
            pipeline = device->createPipeline("ray_query", 9, sizeof(RayQueryParameters), RAY_QUERY_WORKGROUP_SIZE);
            status = device->createBuffer(sizeof(uint32_t));
        }

        void build(const std::vector<uint> &UUIDs) override {
            if (UUIDs.empty()) {
                helios_runtime_error("ERROR (PathTracerVulkanRayBackend::build): No primitives were given.");
            }
            const TraversalScene scene = buildTraversalScene(context, UUIDs);
            auto upload = [&](VulkanBuffer &buffer, const void *data, size_t bytes) {
                buffer = device->createBuffer(bytes);
                device->upload(buffer, data, bytes);
            };
            upload(nodes, scene.nodes.data(), scene.nodes.size());
            upload(leaf_records, scene.leaf_records.data(), scene.leaf_records.size() * sizeof(float));
            upload(mask_texels, scene.mask_texels.data(), scene.mask_texels.size() * sizeof(uint32_t));
            upload(mask_info, scene.mask_info.data(), scene.mask_info.size() * sizeof(uint32_t));
            upload(primitive_info, scene.primitive_info.data(), scene.primitive_info.size() * sizeof(int32_t));
            upload(primitive_uv, scene.primitive_uv.data(), scene.primitive_uv.size() * sizeof(float));
            UUID_of_index = UUIDs;
            built = true;
        }

        void traceNearest(const vec3 *origins, const vec3 *directions, size_t count, float *distance, vec3 *normal, uint *UUID) override {
            trace(origins, directions, count, false, [&](size_t first, size_t chunk) {
                for (size_t k = 0; k < chunk; k++) {
                    const float *result = &results_host[8 * k];
                    uint32_t index;
                    std::memcpy(&index, &result[1], 4);
                    if (index == MISS_INDEX) {
                        UUID[first + k] = PATH_TRACER_NO_HIT;
                        continue;
                    }
                    if (index >= UUID_of_index.size()) {
                        helios_runtime_error("ERROR (PathTracerVulkanRayBackend::traceNearest): The device reported primitive index " + std::to_string(index) + " of " + std::to_string(UUID_of_index.size()) + ".");
                    }
                    UUID[first + k] = UUID_of_index[index];
                    distance[first + k] = result[0];
                    normal[first + k] = make_vec3(result[4], result[5], result[6]);
                }
            });
        }

        void traceOccluded(const vec3 *origins, const vec3 *directions, size_t count, uint8_t *occluded) override {
            trace(origins, directions, count, true, [&](size_t first, size_t chunk) {
                for (size_t k = 0; k < chunk; k++) {
                    occluded[first + k] = results_host[4 * k] > 0.5f ? 1 : 0;
                }
            });
        }

    private:
        //! Trace the rays in chunks; after each chunk, results_host holds its results and \p read_results(first ray, ray count) reads them
        void trace(const vec3 *origins, const vec3 *directions, size_t count, bool any_hit, const std::function<void(size_t, size_t)> &read_results) {
            if (!built) {
                helios_runtime_error("ERROR (PathTracerVulkanRayBackend): Rays were traced before build() was called.");
            }
            const size_t rays_per_dispatch = std::min(MAX_RAYS_PER_DISPATCH, size_t(device->info().max_workgroup_count_x) * RAY_QUERY_WORKGROUP_SIZE);
            const size_t result_floats_per_ray = any_hit ? 4 : 8;
            for (size_t first = 0; first < count; first += rays_per_dispatch) {
                const size_t chunk = std::min(rays_per_dispatch, count - first);
                if (rays.size() < chunk * 8 * sizeof(float)) {
                    rays = device->createBuffer(chunk * 8 * sizeof(float));
                    results = device->createBuffer(chunk * 8 * sizeof(float));
                }
                rays_host.resize(8 * chunk);
                for (size_t k = 0; k < chunk; k++) {
                    const vec3 &origin = origins[first + k];
                    const vec3 &direction = directions[first + k];
                    float *ray = &rays_host[8 * k];
                    ray[0] = origin.x;
                    ray[1] = origin.y;
                    ray[2] = origin.z;
                    ray[3] = 0.f;
                    ray[4] = direction.x;
                    ray[5] = direction.y;
                    ray[6] = direction.z;
                    ray[7] = 0.f;
                }
                device->upload(rays, rays_host.data(), rays_host.size() * sizeof(float));
                const uint32_t no_overflows = 0;
                device->upload(status, &no_overflows, sizeof(no_overflows));
                const RayQueryParameters parameters{uint32_t(chunk), any_hit ? 1u : 0u};
                device->dispatch(*pipeline, {&nodes, &leaf_records, &mask_texels, &mask_info, &primitive_info, &primitive_uv, &rays, &results, &status}, &parameters, chunk);
                uint32_t overflows = 0;
                device->download(status, &overflows, sizeof(overflows));
                if (overflows > 0) {
                    helios_runtime_error("ERROR (PathTracerVulkanRayBackend): The BVH traversal stack overflowed for " + std::to_string(overflows) + " rays, whose hits would be wrong. The scene's BVH is unusually deep; render it on the CPU.");
                }
                results_host.resize(result_floats_per_ray * chunk);
                device->download(results, results_host.data(), results_host.size() * sizeof(float));
                read_results(first, chunk);
            }
        }

        Context *context;
        // The device is declared first, so that it is destroyed after the pipeline and buffers that belong to it
        std::shared_ptr<VulkanDevice> device;
        std::unique_ptr<VulkanComputePipeline> pipeline;
        VulkanBuffer nodes, leaf_records, mask_texels, mask_info, primitive_info, primitive_uv, rays, results, status;
        std::vector<float> rays_host, results_host;
        std::vector<uint> UUID_of_index;
        bool built = false;
    };

} // namespace

std::unique_ptr<PathTracerRayBackend> helios::pathtracer_gpu::createVulkanRayBackend(Context *context) {
    return std::make_unique<VulkanRayBackend>(context);
}

std::vector<float> helios::pathtracer_gpu::evaluateRandomNumbersOnDevice(const std::vector<RandomNumberQuery> &queries, bool device_only_memory) {
    const std::shared_ptr<VulkanDevice> device = VulkanDevice::acquire();
    struct Parameters {
        uint32_t query_count;
    };
    const std::unique_ptr<VulkanComputePipeline> pipeline = device->createPipeline("random_numbers", 2, sizeof(Parameters), 64);
    std::vector<uint32_t> packed(4 * queries.size());
    for (size_t index = 0; index < queries.size(); index++) {
        packed[4 * index] = queries[index].seed;
        packed[4 * index + 1] = queries[index].pixel;
        packed[4 * index + 2] = queries[index].sample;
        packed[4 * index + 3] = queries[index].dimension;
    }
    VulkanBuffer query_buffer = device->createBuffer(packed.size() * sizeof(uint32_t), device_only_memory);
    VulkanBuffer value_buffer = device->createBuffer(queries.size() * sizeof(uint32_t), device_only_memory);
    device->upload(query_buffer, packed.data(), packed.size() * sizeof(uint32_t));
    const Parameters parameters{uint32_t(queries.size())};
    device->dispatch(*pipeline, {&query_buffer, &value_buffer}, &parameters, queries.size());
    std::vector<float> values(queries.size());
    device->download(value_buffer, values.data(), values.size() * sizeof(float));
    return values;
}
