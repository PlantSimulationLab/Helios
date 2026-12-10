/** \file "PathTracerGPU.h" What the rest of the Visualizer sees of the path tracer's GPU (Vulkan) backend; free of Vulkan types (internal header).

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

#ifndef HELIOS_VISUALIZER_PATHTRACERGPU_H
#define HELIOS_VISUALIZER_PATHTRACERGPU_H

#include "../PathTracer.h"

//! GPU (Vulkan) implementation of the Visualizer's path tracer
/**
 * The Vulkan loader is opened at run time, never linked, so that a Visualizer built with this code starts, and renders on the CPU, on a
 * machine without Vulkan. Shaders are compiled to SPIR-V ahead of time and embedded in the library. Nothing here is shared with the
 * radiation plug-in's Vulkan backend, so the two can be linked into one program.
 */
namespace helios::pathtracer_gpu {

    //! What the path tracer's GPU backend knows of the Vulkan device it uses
    struct VulkanDeviceInfo {
        //! Device name reported by the driver
        std::string name;
        //! Vulkan version supported by the device (VK_MAKE_API_VERSION encoding)
        uint32_t api_version = 0;
        //! Whether the path tracer can trace its rays with the device's ray-tracing hardware: the device offers ray queries
        //! (VK_KHR_ray_query) with the extensions and features they need, and they are enabled
        bool ray_query = false;
        //! Why hardware ray queries cannot be used (empty when \ref ray_query is true)
        std::string ray_query_unavailable_reason;
        //! Largest storage buffer a shader can address, in bytes
        uint64_t max_storage_buffer_range = 0;
        //! Most storage buffers one compute shader can bind
        uint32_t max_storage_buffers_per_stage = 0;
        //! Largest workgroup count in x of one dispatch
        uint32_t max_workgroup_count_x = 0;
    };

    //! Whether a usable Vulkan device exists, and if not, why
    struct VulkanAvailability {
        //! True if a Vulkan device the path tracer can use was found
        bool available = false;
        //! Why no device is usable (empty when available)
        std::string reason;
        //! The device that would be used (valid when available)
        VulkanDeviceInfo info;
    };

    //! Whether the path tracer can render on a Vulkan device on this machine
    /**
     * Opens the loader and creates a device the first time, and remembers the answer for the rest of the process. Never raises an error. No
     * device is available while the environment variable HELIOS_NO_GPU is set (to anything but 0), as for every GPU backend of Helios.
     */
    [[nodiscard]] VulkanAvailability probeVulkan();

    //! Fail, under HELIOS_REQUIRE_GPU, where the path tracer would skip or fall back to the CPU for lack of a Vulkan device
    /**
     * Call at the point the path tracer, or a test of it, would do without Vulkan. As helios::requireGPUOrFail(), except that a machine
     * whose required GPU offers no Vulkan, such as an NVIDIA GPU in TCC mode under Windows, is exempted by setting the environment
     * variable HELIOS_REQUIRE_GPU_NO_VULKAN (to anything but 0): there, the path tracer does without Vulkan as on a machine without a GPU.
     * \param[in] context_message Description of what was about to be skipped, included in the error.
     */
    void requireVulkanOrFail(const std::string &context_message);

    //! As probeVulkan(), but trying only the given loader libraries, and without remembering the answer (for tests)
    /**
     * \param[in] loader_candidates File names or paths of Vulkan loader libraries, tried in order.
     */
    [[nodiscard]] VulkanAvailability probeVulkanWithLoaders(const std::vector<std::string> &loader_candidates);

    //! Loader libraries tried, in order, on this platform
    [[nodiscard]] std::vector<std::string> defaultVulkanLoaderCandidates();

    //! Render backend of the path tracer on the Vulkan device (PathTracerBackend::create() with PathTracerDevice::VULKAN)
    /**
     * Renders the same images as the CPU backend (PathTracer) from the same scene data, up to rounding.
     * \param[in] context Context holding the primitives.
     * \param[in] traversal How rays are traced on the device.
     * \note An error is raised, giving the reason, if no Vulkan device is available (see probeVulkan()), or if hardware traversal is asked
     *       of a device that cannot do it.
     */
    [[nodiscard]] std::unique_ptr<PathTracerBackend> createVulkanBackend(Context *context, PathTracerTraversal traversal = PathTracerTraversal::AUTO);

    //! Ray-tracing backend that answers the path tracer's ray queries on the Vulkan device
    /**
     * Follows the rules of PathTracerRayBackend: the same primitives, hit tolerances and texture-mask texels as the collision detection
     * backend, so that the CPU path tracer renders the same image with either (up to the rounding of hits on primitive edges).
     * \param[in] context Context holding the primitives.
     * \param[in] traversal How rays are traced on the device.
     * \note An error is raised if no Vulkan device is available (see probeVulkan()), or if hardware traversal is asked of a device that
     *       cannot do it.
     */
    [[nodiscard]] std::unique_ptr<PathTracerRayBackend> createVulkanRayBackend(Context *context, PathTracerTraversal traversal = PathTracerTraversal::AUTO);

    //! A query of the path tracer's random numbers, evaluated on the device by evaluateRandomNumbersOnDevice()
    struct RandomNumberQuery {
        uint seed = 0;
        uint pixel = 0;
        uint sample = 0;
        uint dimension = 0;
    };

    //! pathTracerRandom() of each query, computed by the GPU shader code (for testing that the device draws the same numbers as the CPU)
    /**
     * \param[in] queries The numbers to draw.
     * \param[in] device_only_memory If true, the queries and results are in device memory the host cannot see, copied through staging
     *            buffers, as on a discrete GPU (for testing that path on a GPU whose memory the host can see).
     * \note An error is raised if no Vulkan device is available.
     */
    [[nodiscard]] std::vector<float> evaluateRandomNumbersOnDevice(const std::vector<RandomNumberQuery> &queries, bool device_only_memory = false);

    //! What reading a buffer back from the device gave, measured by measureDeviceReadback()
    struct DeviceReadback {
        //! Whether every read returned the bytes that had been uploaded
        bool contents_match = false;
        //! Megabytes per second of the fastest of the timed reads of the whole buffer
        double megabytes_per_second = 0;
    };

    //! Upload a pattern to a buffer on the device and read it back (for testing that results come back intact and at a usable rate)
    /**
     * The buffer is read in part, in full and as a few bytes before the timed reads, so that the reads cover every route a download takes
     * and any staging memory is already in place when the time is taken.
     * \param[in] bytes Size of the buffer (at least 64).
     * \param[in] device_only_memory If true, the buffer is in device memory the host cannot see, as in evaluateRandomNumbersOnDevice().
     * \note An error is raised if no Vulkan device is available.
     */
    [[nodiscard]] DeviceReadback measureDeviceReadback(size_t bytes, bool device_only_memory = false);

} // namespace helios::pathtracer_gpu

#endif
