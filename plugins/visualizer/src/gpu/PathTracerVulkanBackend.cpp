/** \file "PathTracerVulkanBackend.cpp" Render backend of the path tracer on the Vulkan device.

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

#include "../PathTracer.h"
#include "PathTracerVulkanScene.h"

using namespace helios;
using namespace helios::pathtracer_gpu;

namespace {

    constexpr uint32_t FIRST_HIT_WORKGROUP_SIZE = 64; // local_size_x of first_hit.comp
    //! Pixels rendered per dispatch at most, so that the output buffer stays small (32 MB)
    constexpr size_t MAX_PIXELS_PER_DISPATCH = size_t(1) << 20;

    //! The push constants of first_hit.comp: vec4s only, so that the host and std430 layouts agree
    struct CameraConstants {
        float position[4];
        float forward[4];
        float right[4];
        float up[4];
        float projection[4]; // tan(fov / 2), principal point x and y in normalized device coordinates, width / height
        uint32_t image[4]; // width, height, first pixel of the batch, pixels in the batch
    };
    static_assert(sizeof(CameraConstants) == 96, "CameraConstants must match the push constant block of first_hit.comp");

    void setVector(float (&destination)[4], const vec3 &value) {
        destination[0] = value.x;
        destination[1] = value.y;
        destination[2] = value.z;
        destination[3] = 0.f;
    }

    class VulkanPathTracerBackend final : public PathTracerBackend {
    public:
        explicit VulkanPathTracerBackend(Context * /*context*/) : device(VulkanDevice::acquire()), scene(device) {
            pipeline = device->createPipeline("first_hit", VulkanScene::TRAVERSAL_BINDING_COUNT + VulkanScene::SHADING_BINDING_COUNT + 2, sizeof(CameraConstants), FIRST_HIT_WORKGROUP_SIZE);
            status = device->createBuffer(sizeof(uint32_t));
        }

        [[nodiscard]] std::string name() const override {
            return "vulkan";
        }

        void setSceneData(std::shared_ptr<const PathTracerSceneData> scene_data) override {
            if (scene_data == nullptr) {
                helios_runtime_error("ERROR (PathTracerVulkanBackend::setSceneData): The scene data is null.");
            }
            scene.update(*scene_data);
        }

        void renderFirstHit(const PathTracerCamera &camera, PathTracerFirstHit &result) override {
            // The camera is validated, and its basis computed, as on the CPU
            vec3 forward, right, up;
            PathTracer::cameraBasis(camera, forward, right, up);
            const uint width = camera.resolution.x;
            const uint height = camera.resolution.y;
            const size_t pixel_count = size_t(width) * height;
            result.albedo.assign(pixel_count, make_RGBcolor(0, 0, 0));
            result.pixel_UUIDs.assign(pixel_count, 0);
            result.depth.assign(pixel_count, -1.f);
            result.normal.assign(pixel_count, make_vec3(0, 0, 0));
            if (scene.empty()) {
                return;
            }

            CameraConstants constants{};
            setVector(constants.position, camera.position);
            setVector(constants.forward, forward);
            setVector(constants.right, right);
            setVector(constants.up, up);
            // The quantities of PathTracer::cameraRayDirection()
            constants.projection[0] = std::tan(0.5f * deg2rad(camera.vertical_fov_degrees));
            constants.projection[1] = camera.principal_point_set ? 2.f * camera.principal_point.x / float(width) - 1.f : 0.f;
            constants.projection[2] = camera.principal_point_set ? 1.f - 2.f * camera.principal_point.y / float(height) : 0.f;
            constants.projection[3] = float(width) / float(height);
            constants.image[0] = width;
            constants.image[1] = height;

            const size_t pixels_per_dispatch = std::min(MAX_PIXELS_PER_DISPATCH, size_t(device->info().max_workgroup_count_x) * FIRST_HIT_WORKGROUP_SIZE);
            std::vector<const VulkanBuffer *> bindings = scene.allBindings();
            bindings.push_back(&status);
            bindings.push_back(&output);
            std::vector<float> host(8 * std::min(pixels_per_dispatch, pixel_count));
            for (size_t first = 0; first < pixel_count; first += pixels_per_dispatch) {
                const size_t batch = std::min(pixels_per_dispatch, pixel_count - first);
                if (output.size() < batch * 8 * sizeof(float)) {
                    output = device->createBuffer(batch * 8 * sizeof(float));
                }
                constants.image[2] = uint32_t(first);
                constants.image[3] = uint32_t(batch);
                const uint32_t no_overflows = 0;
                device->upload(status, &no_overflows, sizeof(no_overflows));
                device->dispatch(*pipeline, bindings, &constants, batch);
                uint32_t overflows = 0;
                device->download(status, &overflows, sizeof(overflows));
                if (overflows > 0) {
                    helios_runtime_error("ERROR (PathTracerVulkanBackend::renderFirstHit): The BVH traversal stack overflowed for " + std::to_string(overflows) +
                                         " rays, whose hits would be wrong. The scene's BVH is unusually deep; render it on the CPU.");
                }
                device->download(output, host.data(), batch * 8 * sizeof(float));
                for (size_t k = 0; k < batch; k++) {
                    const float *hit = &host[8 * k];
                    uint32_t UUID_plus_one;
                    std::memcpy(&UUID_plus_one, &hit[7], 4);
                    if (UUID_plus_one == 0) {
                        continue;
                    }
                    const size_t pixel = first + k;
                    result.albedo[pixel] = make_RGBcolor(hit[0], hit[1], hit[2]);
                    result.depth[pixel] = hit[3];
                    result.normal[pixel] = make_vec3(hit[4], hit[5], hit[6]);
                    result.pixel_UUIDs[pixel] = UUID_plus_one;
                }
            }
        }

        void renderRadiance(const PathTracerCamera & /*camera*/, const PathTracerLighting & /*lighting*/, const PathTracerRenderSettings & /*settings*/, std::vector<vec3> & /*radiance*/, PathTracerFeatures * /*features*/) override {
            helios_runtime_error("ERROR (PathTracerVulkanBackend::renderRadiance): Rendering radiance on the Vulkan device is not implemented yet; render on the CPU device.");
        }

    private:
        // The device is declared first, so that it is destroyed after the pipeline and buffers that belong to it
        std::shared_ptr<VulkanDevice> device;
        VulkanScene scene;
        std::unique_ptr<VulkanComputePipeline> pipeline;
        VulkanBuffer status, output;
    };

} // namespace

std::unique_ptr<PathTracerBackend> helios::pathtracer_gpu::createVulkanBackend(Context *context) {
    return std::make_unique<VulkanPathTracerBackend>(context);
}
