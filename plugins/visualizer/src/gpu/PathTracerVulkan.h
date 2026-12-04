/** \file "PathTracerVulkan.h" Vulkan device, buffers and compute pipelines of the path tracer's GPU backend (internal header, for src/gpu only).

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

#ifndef HELIOS_VISUALIZER_PATHTRACERVULKAN_H
#define HELIOS_VISUALIZER_PATHTRACERVULKAN_H

#include "PathTracerGPU.h"

// Function pointers are loaded at run time from the loader opened by VulkanDevice, so no Vulkan function is linked
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

namespace helios::pathtracer_gpu {

    //! Storage buffers the path tracer's largest shader (radiance.comp) binds; a device that allows fewer per shader stage is not used
    constexpr uint32_t PATH_TRACER_STORAGE_BUFFERS_NEEDED = 17;

    class VulkanDevice;

    //! A storage buffer on the device, released when destroyed (it must not outlive its device)
    class VulkanBuffer {
    public:
        VulkanBuffer() = default;
        ~VulkanBuffer();
        VulkanBuffer(const VulkanBuffer &) = delete;
        VulkanBuffer &operator=(const VulkanBuffer &) = delete;
        VulkanBuffer(VulkanBuffer &&other) noexcept;
        VulkanBuffer &operator=(VulkanBuffer &&other) noexcept;

        //! Size in bytes (at least 16: Vulkan has no empty buffers)
        [[nodiscard]] size_t size() const {
            return byte_size;
        }

    private:
        friend class VulkanDevice;
        void release();

        VulkanDevice *device = nullptr;
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        //! Host address of the memory, or null if the host cannot see it (copies then go through a staging buffer)
        void *mapped = nullptr;
        //! Whether the host reads \ref mapped through its cache. Reads of mapped memory that is not cached (device memory of a discrete GPU)
        //! cross the bus a few bytes at a time, so all but the smallest downloads of it go through a staging buffer too.
        bool mapped_is_host_cached = false;
        size_t byte_size = 0;
    };

    //! A compute shader with its bindings: storage buffers at bindings 0, 1, ... of set 0, and a push constant block
    class VulkanComputePipeline {
    public:
        VulkanComputePipeline() = default;
        ~VulkanComputePipeline();
        VulkanComputePipeline(const VulkanComputePipeline &) = delete;
        VulkanComputePipeline &operator=(const VulkanComputePipeline &) = delete;

    private:
        friend class VulkanDevice;

        VulkanDevice *device = nullptr;
        VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
        VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
        VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
        uint32_t storage_buffer_count = 0;
        uint32_t push_constant_bytes = 0;
        uint32_t local_size_x = 0;
    };

    //! The Vulkan device the path tracer renders on, shared by everything in the process that uses it
    /**
     * Work is submitted synchronously: each call returns when the device has finished it. Calls from different threads are serialized.
     */
    class VulkanDevice {
    public:
        //! The device in use, created if nothing holds it
        /**
         * \note An error is raised, giving the reason, if no usable device exists (see probeVulkan()).
         */
        [[nodiscard]] static std::shared_ptr<VulkanDevice> acquire();

        //! A new device, opened through the first of these loader libraries that loads (acquire() is the way to get the shared device)
        /**
         * \note An error is raised, giving the reason, if no usable device exists.
         */
        [[nodiscard]] static std::unique_ptr<VulkanDevice> create(const std::vector<std::string> &loader_candidates);

        ~VulkanDevice();
        VulkanDevice(const VulkanDevice &) = delete;
        VulkanDevice &operator=(const VulkanDevice &) = delete;

        //! The device's name and limits
        [[nodiscard]] const VulkanDeviceInfo &info() const;

        //! A storage buffer of at least \p bytes bytes (contents undefined), in memory the device reads fast
        /**
         * \param[in] bytes Size of the buffer.
         * \param[in] device_only_memory If true, the buffer is in memory the host cannot see, filled and read through staging buffers, as
         *            every buffer is on a discrete GPU without host-visible device memory (for testing that path on any GPU).
         * \note An error is raised if \p bytes exceeds the largest storage buffer the device can address, or if \p device_only_memory is set
         *       and the device has no such memory.
         */
        [[nodiscard]] VulkanBuffer createBuffer(size_t bytes, bool device_only_memory = false);

        //! Copy \p bytes bytes from the host into the start of a buffer
        void upload(VulkanBuffer &buffer, const void *data, size_t bytes);

        //! Copy \p bytes bytes from the start of a buffer to the host
        /**
         * Memory the host maps and reads through its cache is read directly. Any other buffer is first copied by the device to a staging
         * buffer in cached host memory, which the device keeps (at the size of the largest download so far) for later downloads.
         */
        void download(const VulkanBuffer &buffer, void *data, size_t bytes);

        //! A compute pipeline for an embedded shader
        /**
         * \param[in] shader_name Name of the embedded shader (its .comp file name without the extension).
         * \param[in] storage_buffer_count Number of storage buffers the shader declares, at bindings 0 to storage_buffer_count - 1.
         * \param[in] push_constant_bytes Size of the shader's push constant block (0 if it has none).
         * \param[in] local_size_x The shader's workgroup size in x (one-dimensional workgroups only).
         */
        [[nodiscard]] std::unique_ptr<VulkanComputePipeline> createPipeline(const std::string &shader_name, uint32_t storage_buffer_count, uint32_t push_constant_bytes, uint32_t local_size_x);

        //! Run a compute pipeline over \p invocation_count invocations and wait for it to finish
        /**
         * \param[in] pipeline Pipeline to run.
         * \param[in] buffers One buffer per binding of the pipeline, in binding order.
         * \param[in] push_constants The push constant block (the pipeline's push_constant_bytes bytes), or null if it has none.
         * \param[in] invocation_count Number of invocations. Whole workgroups are launched to cover them, so the shader must ignore the
         *            invocations beyond its own count.
         * \return Seconds from submission until the device finished.
         * \note An error is raised if the invocations need more workgroups than one dispatch allows (info().max_workgroup_count_x).
         */
        double dispatch(VulkanComputePipeline &pipeline, const std::vector<const VulkanBuffer *> &buffers, const void *push_constants, size_t invocation_count);

    private:
        VulkanDevice();
        struct Impl;
        std::unique_ptr<Impl> impl;
        std::recursive_mutex mutex;

        friend class VulkanBuffer;
        friend class VulkanComputePipeline;
        void destroyBuffer(VulkanBuffer &buffer);
        void destroyPipeline(VulkanComputePipeline &pipeline);
        //! Record and submit a one-off command buffer, and wait for it
        void submitAndWait(const std::function<void(VkCommandBuffer)> &record);
    };

    //! SPIR-V of a shader embedded in the library, by name (its .comp file name without the extension)
    /**
     * \note An error is raised if no shader of that name is embedded.
     */
    [[nodiscard]] const std::vector<uint32_t> &embeddedShader(const std::string &name);

} // namespace helios::pathtracer_gpu

#endif
