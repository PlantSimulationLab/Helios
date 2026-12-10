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

#include "PathTracerVulkanScene.h"

using namespace helios;
using namespace helios::pathtracer_gpu;

namespace {

    constexpr uint32_t MISS_INDEX = 0xFFFFFFFFu;
    constexpr uint32_t RAY_QUERY_WORKGROUP_SIZE = 64; // local_size_x of ray_query.comp
    //! Rays traced per dispatch at most, so that the ray and result buffers stay small (64 MB of rays and results)
    constexpr size_t MAX_RAYS_PER_DISPATCH = size_t(1) << 20;

    //! Rays and results of one dispatch of ray_query.comp
    struct RayQueryParameters {
        uint32_t ray_count;
        uint32_t any_hit;
    };

    class VulkanRayBackend final : public PathTracerRayBackend {
    public:
        VulkanRayBackend(Context *context, PathTracerTraversal traversal) : device(VulkanDevice::acquire()), scene_builder(context), scene(device, useHardwareTraversal(traversal, device->info())) {
            pipeline = device->createPipeline(scene.hardwareTraversal() ? "ray_query_hardware" : "ray_query", VulkanScene::TRAVERSAL_BINDING_COUNT + 3, sizeof(RayQueryParameters), RAY_QUERY_WORKGROUP_SIZE, scene.hardwareTraversal());
            status = device->createBuffer(sizeof(uint32_t));
        }

        void build(const std::vector<uint> &UUIDs) override {
            if (UUIDs.empty()) {
                helios_runtime_error("ERROR (PathTracerVulkanRayBackend::build): No primitives were given.");
            }
            // Through the scene data the Vulkan path tracer renders from, so that the rays traced here meet the scene as its renders do;
            // only the geometry and the texture masks matter to ray queries, so the appearance given is a placeholder
            std::vector<PathTracerPrimitive> primitives(UUIDs.size());
            for (size_t index = 0; index < UUIDs.size(); index++) {
                primitives[index].UUID = UUIDs[index];
                primitives[index].use_normal_map = false;
                primitives[index].use_smooth_normals = false;
            }
            const PathTracerSceneData data = scene_builder.build(primitives);
            scene.update(data);
            UUID_of_index.resize(data.records.size());
            for (size_t index = 0; index < data.records.size(); index++) {
                UUID_of_index[index] = data.records[index].UUID;
            }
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
            std::vector<const VulkanBuffer *> bindings = scene.traversalBindings();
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
                std::vector<const VulkanBuffer *> dispatch_bindings = bindings;
                dispatch_bindings.insert(dispatch_bindings.end(), {&rays, &results, &status});
                device->dispatch(*pipeline, dispatch_bindings, &parameters, chunk, scene.accelerationStructure());
                uint32_t overflows = 0;
                device->download(status, &overflows, sizeof(overflows));
                if (overflows > 0) {
                    helios_runtime_error("ERROR (PathTracerVulkanRayBackend): " + scene.unfinishedTraversalMessage(overflows));
                }
                results_host.resize(result_floats_per_ray * chunk);
                device->download(results, results_host.data(), results_host.size() * sizeof(float));
                read_results(first, chunk);
            }
        }

        // The device is declared first, so that it is destroyed after the pipeline and buffers that belong to it
        std::shared_ptr<VulkanDevice> device;
        PathTracerSceneBuilder scene_builder;
        VulkanScene scene;
        std::unique_ptr<VulkanComputePipeline> pipeline;
        VulkanBuffer rays, results, status;
        std::vector<float> rays_host, results_host;
        std::vector<uint> UUID_of_index;
        bool built = false;
    };

} // namespace

std::unique_ptr<PathTracerRayBackend> helios::pathtracer_gpu::createVulkanRayBackend(Context *context, PathTracerTraversal traversal) {
    return std::make_unique<VulkanRayBackend>(context, traversal);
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

DeviceReadback helios::pathtracer_gpu::measureDeviceReadback(size_t bytes, bool device_only_memory) {
    if (bytes < 64) {
        helios_runtime_error("ERROR (pathtracer_gpu::measureDeviceReadback): The buffer must hold at least 64 bytes, but " + std::to_string(bytes) + " were asked for.");
    }
    const std::shared_ptr<VulkanDevice> device = VulkanDevice::acquire();
    std::vector<uint8_t> pattern(bytes);
    uint32_t state = 0x9E3779B9u;
    for (uint8_t &value: pattern) {
        state = state * 1664525u + 1013904223u;
        value = uint8_t(state >> 24);
    }
    VulkanBuffer buffer = device->createBuffer(bytes, device_only_memory);
    device->upload(buffer, pattern.data(), bytes);

    DeviceReadback result;
    result.contents_match = true;
    std::vector<uint8_t> read_back(bytes);
    // A third of the buffer, then all of it (a larger read after a smaller one), then a few bytes
    for (const size_t read_bytes: {bytes / 3, bytes, size_t(16)}) {
        std::fill(read_back.begin(), read_back.end(), uint8_t(0));
        device->download(buffer, read_back.data(), read_bytes);
        result.contents_match = result.contents_match && std::equal(read_back.begin(), read_back.begin() + std::ptrdiff_t(read_bytes), pattern.begin());
    }
    double fastest_seconds = std::numeric_limits<double>::max();
    for (int repeat = 0; repeat < 3; repeat++) {
        std::fill(read_back.begin(), read_back.end(), uint8_t(0));
        const auto start = std::chrono::steady_clock::now();
        device->download(buffer, read_back.data(), bytes);
        fastest_seconds = std::min(fastest_seconds, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        result.contents_match = result.contents_match && read_back == pattern;
    }
    result.megabytes_per_second = double(bytes) / 1048576.0 / std::max(fastest_seconds, 1e-9);
    return result;
}
