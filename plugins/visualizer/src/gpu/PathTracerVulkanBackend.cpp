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

    constexpr uint32_t RADIANCE_WORKGROUP_SIZE = 64; // local_size_x of radiance.comp
    //! Pixels of one sample traced per dispatch at most: each dispatch then takes milliseconds to a few tenths of a second, well below the
    //! time after which an operating system resets a GPU that does not respond (two seconds on Windows)
    constexpr size_t MAX_RADIANCE_PIXELS_PER_DISPATCH = size_t(1) << 18;
    constexpr size_t MIN_RADIANCE_PIXELS_PER_DISPATCH = size_t(1) << 12;
    //! Longest a radiance dispatch should take, in seconds, before the batches are made smaller
    constexpr double MAX_DISPATCH_SECONDS = 0.5;
    constexpr size_t RADIANCE_FLOATS_PER_PIXEL = 20; // 5 vec4 per pixel of a batch in radiance.comp's output
    //! Samples of a pixel that the device adds up, in single precision, before the host reads the sums (a constant, so that an image does
    //! not depend on how its pixels are batched). Few enough for single precision to keep the sums of a slice to a few parts in 10^7; enough
    //! that reading the sums back costs little beside tracing the samples.
    constexpr uint RADIANCE_SAMPLES_PER_SLICE = 32;

    //! The render parameters of radiance.comp (common/lighting.glsl): vec4s and uvec4s only, so that the host and std430 layouts agree
    struct RenderParameters {
        float camera_position[4];
        float camera_forward[4];
        float camera_right[4];
        float camera_up[4];
        float projection[4];
        float lens[4];
        uint32_t image[4];
        uint32_t settings[4];
        uint32_t flags[4];
        uint32_t filter_info[4];
        uint32_t environment_info[4];
        float sky_uniform[4];
        float sun_direction[4];
        float sun_tangent[4];
        float sun_bitangent[4];
        float sun_disc[4];
        float sun_radiance[4];
        uint32_t scene_info[4];
    };
    static_assert(sizeof(RenderParameters) == 18 * 16, "RenderParameters must match the RenderParameters block of common/lighting.glsl");
    static_assert(VulkanScene::TRAVERSAL_BINDING_COUNT + VulkanScene::SHADING_BINDING_COUNT + 5 == PATH_TRACER_STORAGE_BUFFERS_NEEDED, "radiance.comp binds PATH_TRACER_STORAGE_BUFFERS_NEEDED storage buffers");

    //! A light source as LightSource in common/lighting.glsl; they follow the RenderParameters in the parameters buffer
    struct PackedLightSource {
        float position_shape[4];
        float axis_x[4];
        float axis_y[4];
        float normal_area[4];
        float radiance_strength[4];
    };
    static_assert(sizeof(PackedLightSource) == 5 * 16, "PackedLightSource must match the LightSource struct of common/lighting.glsl");

    void setVector(float (&destination)[4], const vec3 &value) {
        destination[0] = value.x;
        destination[1] = value.y;
        destination[2] = value.z;
        destination[3] = 0.f;
    }

    class VulkanPathTracerBackend final : public PathTracerBackend {
    public:
        VulkanPathTracerBackend(Context * /*context*/, PathTracerTraversal traversal) : device(VulkanDevice::acquire()), scene(device, useHardwareTraversal(traversal, device->info())) {
            const bool hardware = scene.hardwareTraversal();
            pipeline = device->createPipeline(hardware ? "first_hit_hardware" : "first_hit", VulkanScene::TRAVERSAL_BINDING_COUNT + VulkanScene::SHADING_BINDING_COUNT + 2, sizeof(CameraConstants), FIRST_HIT_WORKGROUP_SIZE, hardware);
            radiance_pipeline = device->createPipeline(hardware ? "radiance_hardware" : "radiance", VulkanScene::TRAVERSAL_BINDING_COUNT + VulkanScene::SHADING_BINDING_COUNT + 5, 0, RADIANCE_WORKGROUP_SIZE, hardware);
            status = device->createBuffer(sizeof(uint32_t));
            parameters_buffer = device->createBuffer(sizeof(RenderParameters));
        }

        [[nodiscard]] std::string name() const override {
            return scene.hardwareTraversal() ? "vulkan (hardware ray tracing)" : "vulkan";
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
                device->dispatch(*pipeline, bindings, &constants, batch, scene.accelerationStructure());
                uint32_t overflows = 0;
                device->download(status, &overflows, sizeof(overflows));
                if (overflows > 0) {
                    helios_runtime_error("ERROR (PathTracerVulkanBackend::renderFirstHit): " + scene.unfinishedTraversalMessage(overflows));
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

        void renderRadiance(const PathTracerCamera &camera, const PathTracerLighting &lighting, const PathTracerRenderSettings &settings, std::vector<vec3> &radiance, PathTracerFeatures *features) override {
            // The camera, settings and lights are validated, and set up, as on the CPU
            vec3 forward, right, up;
            PathTracer::cameraBasis(camera, forward, right, up);
            if (settings.samples_per_pixel == 0) {
                helios_runtime_error("ERROR (PathTracerVulkanBackend::renderRadiance): The number of samples per pixel must be at least 1.");
            }
            if (!(camera.aperture_diameter >= 0.f) || !std::isfinite(camera.aperture_diameter)) {
                helios_runtime_error("ERROR (PathTracerVulkanBackend::renderRadiance): The aperture diameter is " + std::to_string(camera.aperture_diameter) + "; it must be finite and not negative.");
            }
            if (camera.aperture_diameter > 0.f && (!(camera.focus_distance > 0.f) || !std::isfinite(camera.focus_distance))) {
                helios_runtime_error("ERROR (PathTracerVulkanBackend::renderRadiance): The focus distance is " + std::to_string(camera.focus_distance) + "; with an aperture it must be positive and finite.");
            }
            const PathTracerPixelFilter pixel_filter(settings.pixel_filter, settings.filter_width);
            const PathTracerEnvironment uniform_environment(lighting.sky_radiance);
            const PathTracerEnvironment &environment = (lighting.sky_map != nullptr) ? *lighting.sky_map : uniform_environment;
            const PathTracerSunDisc sun(lighting);
            const PathTracerLightSet lights(lighting.light_sources);

            const uint width = camera.resolution.x;
            const uint height = camera.resolution.y;
            const size_t pixel_count = size_t(width) * height;
            const bool keep_features = features != nullptr;
            PathTracerAccumulator accumulator(pixel_count, keep_features);
            // The tables: the coat albedo table, its means, and the pixel filter's inverse distribution (common/material.glsl)
            std::vector<float> tables, averages;
            pathtracer_material::coatAlbedoTables(tables, averages);
            tables.insert(tables.end(), averages.begin(), averages.end());
            tables.insert(tables.end(), pixel_filter.inverseCDF().begin(), pixel_filter.inverseCDF().end());
            VulkanBuffer tables_buffer = device->createBuffer(tables.size() * sizeof(float));
            device->upload(tables_buffer, tables.data(), tables.size() * sizeof(float));
            // The environment map and its sampling tables (common/lighting.glsl)
            std::vector<float> environment_data;
            if (environment.isMap()) {
                for (const vec3 &texel: environment.mapTexels()) {
                    environment_data.insert(environment_data.end(), {texel.x, texel.y, texel.z});
                }
                environment_data.insert(environment_data.end(), environment.texelProbabilities().begin(), environment.texelProbabilities().end());
                environment_data.insert(environment_data.end(), environment.rowCDF().begin(), environment.rowCDF().end());
                environment_data.insert(environment_data.end(), environment.columnCDF().begin(), environment.columnCDF().end());
            }
            VulkanBuffer environment_buffer = device->createBuffer(environment_data.size() * sizeof(float));
            device->upload(environment_buffer, environment_data.data(), environment_data.size() * sizeof(float));

            RenderParameters parameters{};
            setVector(parameters.camera_position, camera.position);
            setVector(parameters.camera_forward, forward);
            setVector(parameters.camera_right, right);
            setVector(parameters.camera_up, up);
            parameters.projection[0] = std::tan(0.5f * deg2rad(camera.vertical_fov_degrees));
            parameters.projection[1] = camera.principal_point_set ? 2.f * camera.principal_point.x / float(width) - 1.f : 0.f;
            parameters.projection[2] = camera.principal_point_set ? 1.f - 2.f * camera.principal_point.y / float(height) : 0.f;
            parameters.projection[3] = float(width) / float(height);
            parameters.lens[0] = camera.aperture_diameter;
            parameters.lens[1] = camera.focus_distance;
            parameters.image[0] = width;
            parameters.image[1] = height;
            parameters.settings[1] = settings.seed;
            parameters.settings[2] = settings.max_bounces;
            parameters.settings[3] = (settings.sampling == PathTracerSampling::LIGHT_ONLY) ? 1u : (settings.sampling == PathTracerSampling::REFLECTION_ONLY ? 2u : 0u);
            parameters.flags[0] = (sun.enabled && sun.sampling_weight > 0.f) ? 1u : 0u;
            parameters.flags[1] = (environment.samplingWeight() > 0.f) ? 1u : 0u;
            parameters.flags[2] = lighting.sun_visible_to_camera ? 1u : 0u;
            parameters.flags[3] = lighting.fade_below_horizon_for_camera ? 1u : 0u;
            parameters.filter_info[0] = (pixel_filter.filterType() == PathTracerPixelFilterType::BOX) ? 0u : 1u;
            parameters.filter_info[1] = uint32_t(pixel_filter.inverseCDF().size());
            parameters.environment_info[0] = environment.isMap() ? 1u : 0u;
            parameters.environment_info[1] = environment.mapWidth();
            parameters.environment_info[2] = environment.mapHeight();
            setVector(parameters.sky_uniform, environment.uniformRadiance());
            setVector(parameters.sun_direction, sun.direction);
            parameters.sun_direction[3] = sun.enabled ? 1.f : 0.f;
            setVector(parameters.sun_tangent, sun.tangent);
            parameters.sun_tangent[3] = sun.half_angle;
            setVector(parameters.sun_bitangent, sun.bitangent);
            parameters.sun_bitangent[3] = sun.one_minus_cos_half_angle;
            parameters.sun_disc[0] = sun.sin_half_angle_squared;
            parameters.sun_disc[1] = sun.cos_half_angle;
            parameters.sun_disc[2] = sun.solid_angle;
            setVector(parameters.sun_radiance, sun.radiance);
            parameters.scene_info[0] = scene.empty() ? 1u : 0u;
            parameters.scene_info[2] = uint32_t(lights.lights().size());
            // The parameters and the light sources after them, as one buffer
            std::vector<PackedLightSource> packed_lights(0);
            for (const PathTracerLightSet::Light &light: lights.lights()) {
                PackedLightSource packed{};
                setVector(packed.position_shape, light.source.position);
                packed.position_shape[3] = float(light.source.shape);
                setVector(packed.axis_x, light.source.axis_x);
                packed.axis_x[3] = light.source.half_x;
                setVector(packed.axis_y, light.source.axis_y);
                packed.axis_y[3] = light.source.half_y;
                setVector(packed.normal_area, light.normal);
                packed.normal_area[3] = light.area;
                setVector(packed.radiance_strength, light.radiance);
                packed.radiance_strength[3] = light.strength;
                packed_lights.push_back(packed);
            }
            const size_t parameters_bytes = sizeof(RenderParameters) + packed_lights.size() * sizeof(PackedLightSource);
            if (parameters_buffer.size() < parameters_bytes) {
                parameters_buffer = device->createBuffer(parameters_bytes);
            }
            std::vector<uint8_t> parameters_host(parameters_bytes);
            if (!packed_lights.empty()) {
                std::memcpy(parameters_host.data() + sizeof(RenderParameters), packed_lights.data(), packed_lights.size() * sizeof(PackedLightSource));
            }

            // The samples are traced a slice at a time: one dispatch per sample of the slice for a batch of pixels, each adding to the sums
            // the device keeps for the batch, which are then read back and added to the host's sums in double precision. Reading every
            // sample back (80 bytes per pixel) costs a quarter of a sample on a GPU that traces in software, and several times the tracing on
            // one with ray-tracing hardware. The slices are the same whatever the batches (each pixel's sums cover samples 0 to 31, 32 to 63,
            // ...), so the batches do not change the image.
            //
            // Batches shrink while a dispatch takes longer than MAX_DISPATCH_SECONDS, which keeps a slow GPU clear of the operating system's
            // reset. A batch keeps its size through its slice, so it is halved once per slice at most: when the first dispatch of a slice is
            // too slow the batch is started again smaller (its sums are started by that dispatch, so nothing of it remains), and when a
            // later one is, the batches that follow are smaller.
            size_t pixels_per_dispatch = std::min(MAX_RADIANCE_PIXELS_PER_DISPATCH, size_t(device->info().max_workgroup_count_x) * RADIANCE_WORKGROUP_SIZE);
            std::vector<const VulkanBuffer *> bindings = scene.allBindings();
            bindings.insert(bindings.end(), {&status, &tables_buffer, &environment_buffer, &parameters_buffer, &samples_buffer});
            std::vector<float> host(RADIANCE_FLOATS_PER_PIXEL * std::min(pixels_per_dispatch, pixel_count));
            for (uint slice_first = 0; slice_first < settings.samples_per_pixel; slice_first += std::min(RADIANCE_SAMPLES_PER_SLICE, settings.samples_per_pixel - slice_first)) {
                const uint slice_count = std::min(RADIANCE_SAMPLES_PER_SLICE, settings.samples_per_pixel - slice_first);
                long long non_finite = 0;
                for (size_t first = 0; first < pixel_count;) {
                    const size_t batch = std::min(pixels_per_dispatch, pixel_count - first);
                    if (samples_buffer.size() < batch * RADIANCE_FLOATS_PER_PIXEL * sizeof(float)) {
                        samples_buffer = device->createBuffer(batch * RADIANCE_FLOATS_PER_PIXEL * sizeof(float));
                    }
                    parameters.image[2] = uint32_t(first);
                    parameters.image[3] = uint32_t(batch);
                    const uint32_t no_overflows = 0;
                    device->upload(status, &no_overflows, sizeof(no_overflows));
                    bool start_again_smaller = false, halved = false;
                    for (uint k = 0; k < slice_count; k++) {
                        parameters.settings[0] = slice_first + k;
                        parameters.scene_info[1] = (k == 0) ? 0u : 1u; // the first sample starts the sums, the others add to them
                        std::memcpy(parameters_host.data(), &parameters, sizeof(parameters));
                        device->upload(parameters_buffer, parameters_host.data(), parameters_bytes);
                        const double dispatch_seconds = device->dispatch(*radiance_pipeline, bindings, nullptr, batch, scene.accelerationStructure());
                        if (!halved && dispatch_seconds > MAX_DISPATCH_SECONDS && pixels_per_dispatch > MIN_RADIANCE_PIXELS_PER_DISPATCH) {
                            pixels_per_dispatch = std::max(MIN_RADIANCE_PIXELS_PER_DISPATCH, pixels_per_dispatch / 2);
                            halved = true;
                            if (k == 0) {
                                start_again_smaller = true;
                                break;
                            }
                        }
                    }
                    if (start_again_smaller) {
                        continue;
                    }
                    uint32_t overflows = 0;
                    device->download(status, &overflows, sizeof(overflows));
                    if (overflows > 0) {
                        helios_runtime_error("ERROR (PathTracerVulkanBackend::renderRadiance): " + scene.unfinishedTraversalMessage(overflows));
                    }
                    device->download(samples_buffer, host.data(), batch * RADIANCE_FLOATS_PER_PIXEL * sizeof(float));
                    // The slice's sums, slices in sample order: (surface radiance, hits), (sky radiance, depth), (direct sun, sum of the
                    // luminance offsets), (albedo, sum of their squares), (normal, reference luminance), as radiance.comp adds them up
#pragma omp parallel for reduction(+ : non_finite)
                    for (long long k = 0; k < static_cast<long long>(batch); k++) {
                        const float *values = &host[RADIANCE_FLOATS_PER_PIXEL * size_t(k)];
                        const bool finite = accumulator.addSampleSums(first + size_t(k), uint(values[3]), make_vec3(values[0], values[1], values[2]), make_vec3(values[4], values[5], values[6]), make_vec3(values[8], values[9], values[10]),
                                                                      make_vec3(values[12], values[13], values[14]), make_vec3(values[16], values[17], values[18]), values[7], values[19], values[11], values[15]);
                        if (!finite) {
                            non_finite++;
                        }
                    }
                    first += batch;
                }
                if (non_finite > 0) {
                    helios_runtime_error("ERROR (PathTracerVulkanBackend::renderRadiance): Samples " + std::to_string(slice_first) + " to " + std::to_string(slice_first + slice_count - 1) + " gave a radiance that is not finite in " +
                                         std::to_string(non_finite) + " pixels. Check that the sky, sun and primitive colors are finite; otherwise this is a bug in the path tracer.");
                }
            }
            accumulator.finish(settings.samples_per_pixel, radiance, features);
        }

    private:
        // The device is declared first, so that it is destroyed after the pipeline and buffers that belong to it
        std::shared_ptr<VulkanDevice> device;
        VulkanScene scene;
        std::unique_ptr<VulkanComputePipeline> pipeline, radiance_pipeline;
        VulkanBuffer status, output, parameters_buffer, samples_buffer;
    };

} // namespace

std::unique_ptr<PathTracerBackend> helios::pathtracer_gpu::createVulkanBackend(Context *context, PathTracerTraversal traversal) {
    return std::make_unique<VulkanPathTracerBackend>(context, traversal);
}
