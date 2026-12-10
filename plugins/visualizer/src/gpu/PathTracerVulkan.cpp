/** \file "PathTracerVulkan.cpp" Vulkan device, buffers and compute pipelines of the path tracer's GPU backend.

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

#include "PathTracerVulkan.h"
#include "PathTracerShaderTable.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

using namespace helios;
using namespace helios::pathtracer_gpu;

namespace {

    const char *resultName(VkResult result) {
        switch (result) {
            case VK_SUCCESS:
                return "VK_SUCCESS";
            case VK_NOT_READY:
                return "VK_NOT_READY";
            case VK_TIMEOUT:
                return "VK_TIMEOUT";
            case VK_ERROR_OUT_OF_HOST_MEMORY:
                return "VK_ERROR_OUT_OF_HOST_MEMORY";
            case VK_ERROR_OUT_OF_DEVICE_MEMORY:
                return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
            case VK_ERROR_INITIALIZATION_FAILED:
                return "VK_ERROR_INITIALIZATION_FAILED";
            case VK_ERROR_DEVICE_LOST:
                return "VK_ERROR_DEVICE_LOST";
            case VK_ERROR_MEMORY_MAP_FAILED:
                return "VK_ERROR_MEMORY_MAP_FAILED";
            case VK_ERROR_LAYER_NOT_PRESENT:
                return "VK_ERROR_LAYER_NOT_PRESENT";
            case VK_ERROR_EXTENSION_NOT_PRESENT:
                return "VK_ERROR_EXTENSION_NOT_PRESENT";
            case VK_ERROR_FEATURE_NOT_PRESENT:
                return "VK_ERROR_FEATURE_NOT_PRESENT";
            case VK_ERROR_INCOMPATIBLE_DRIVER:
                return "VK_ERROR_INCOMPATIBLE_DRIVER";
            case VK_ERROR_TOO_MANY_OBJECTS:
                return "VK_ERROR_TOO_MANY_OBJECTS";
            default:
                return "an unnamed VkResult";
        }
    }

    void check(VkResult result, const char *call) {
        if (result != VK_SUCCESS) {
            helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice): " + std::string(call) + " failed with " + resultName(result) + " (VkResult " + std::to_string(int(result)) + ").");
        }
    }

    //! A shared library opened at run time
    class SharedLibrary {
    public:
        explicit SharedLibrary(const std::string &name) {
#ifdef _WIN32
            handle = static_cast<void *>(LoadLibraryA(name.c_str()));
#else
            handle = dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
        }
        ~SharedLibrary() {
            if (handle != nullptr) {
#ifdef _WIN32
                FreeLibrary(static_cast<HMODULE>(handle));
#else
                dlclose(handle);
#endif
            }
        }
        SharedLibrary(const SharedLibrary &) = delete;
        SharedLibrary &operator=(const SharedLibrary &) = delete;

        [[nodiscard]] bool loaded() const {
            return handle != nullptr;
        }
        [[nodiscard]] void *symbol(const char *name) const {
#ifdef _WIN32
            return reinterpret_cast<void *>(GetProcAddress(static_cast<HMODULE>(handle), name));
#else
            return dlsym(handle, name);
#endif
        }

    private:
        void *handle = nullptr;
    };

    //! memcpy, split across threads when large: a render reads tens of megabytes back per sample, and one thread copies only a few
    //! gigabytes per second
    void copyBytes(void *target, const void *source, size_t bytes) {
        constexpr size_t CHUNK_BYTES = size_t(1) << 20;
        if (bytes <= CHUNK_BYTES) {
            std::memcpy(target, source, bytes);
            return;
        }
        const long long chunk_count = static_cast<long long>((bytes + CHUNK_BYTES - 1) / CHUNK_BYTES);
#pragma omp parallel for
        for (long long chunk = 0; chunk < chunk_count; chunk++) {
            const size_t offset = size_t(chunk) * CHUNK_BYTES;
            std::memcpy(static_cast<char *>(target) + offset, static_cast<const char *>(source) + offset, std::min(CHUNK_BYTES, bytes - offset));
        }
    }

    bool noGPURequested() {
        const char *no_gpu = std::getenv("HELIOS_NO_GPU");
        return no_gpu != nullptr && std::string(no_gpu) != "0";
    }

    bool hasExtension(const std::vector<VkExtensionProperties> &extensions, const char *name) {
        return std::any_of(extensions.begin(), extensions.end(), [&](const VkExtensionProperties &extension) { return std::strcmp(extension.extensionName, name) == 0; });
    }

    //! A bare Vulkan instance (no device, so no GPU memory) kept from the first time the path tracer creates an instance until the process
    //! exits. NVIDIA's driver (580 on Linux, at least) tears down its EGL state when the last Vulkan instance of a process is destroyed: every
    //! headless Visualizer's OpenGL context is lost for good, and the next draw or path-traced render fails. While this instance lives, the
    //! instances of devices and probes are destroyed safely. A static destructor destroys it at exit (in a standalone test with the same
    //! driver, an instance left alive at exit after a device had been created on it aborted the process in the driver's own teardown).
    class InstanceAnchor {
    public:
        //! Create the anchor with the loader library \p loader_name the first time, and do nothing on later calls
        static void ensure(const std::string &loader_name) {
            static const InstanceAnchor anchor(loader_name);
        }

        InstanceAnchor(const InstanceAnchor &) = delete;
        InstanceAnchor &operator=(const InstanceAnchor &) = delete;

        ~InstanceAnchor() {
            destroy_instance(instance, nullptr);
        }

    private:
        explicit InstanceAnchor(const std::string &loader_name) : library(loader_name) {
            if (!library.loaded()) {
                helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice): The Vulkan loader library '" + loader_name + "' could not be opened a second time to keep a Vulkan instance for the rest of the process.");
            }
            const auto get_instance_proc_address = reinterpret_cast<PFN_vkGetInstanceProcAddr>(library.symbol("vkGetInstanceProcAddr"));
            const auto create_instance = reinterpret_cast<PFN_vkCreateInstance>(get_instance_proc_address(VK_NULL_HANDLE, "vkCreateInstance"));
            const auto enumerate_extensions = reinterpret_cast<PFN_vkEnumerateInstanceExtensionProperties>(get_instance_proc_address(VK_NULL_HANDLE, "vkEnumerateInstanceExtensionProperties"));
            // With portability enumeration where offered, as for the device's own instance: the loader refuses an instance whose only drivers
            // are portability drivers (MoltenVK) without it
            uint32_t extension_count = 0;
            check(enumerate_extensions(nullptr, &extension_count, nullptr), "vkEnumerateInstanceExtensionProperties (the instance kept until exit)");
            std::vector<VkExtensionProperties> extensions(extension_count);
            check(enumerate_extensions(nullptr, &extension_count, extensions.data()), "vkEnumerateInstanceExtensionProperties (the instance kept until exit)");
            const char *portability_enumeration = "VK_KHR_portability_enumeration";
            const bool has_portability_enumeration = hasExtension(extensions, portability_enumeration);
            VkApplicationInfo application{VK_STRUCTURE_TYPE_APPLICATION_INFO};
            application.pApplicationName = "Helios Visualizer path tracer (instance kept until exit)";
            application.apiVersion = VK_API_VERSION_1_1;
            VkInstanceCreateInfo instance_info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
            instance_info.pApplicationInfo = &application;
            if (has_portability_enumeration) {
                instance_info.enabledExtensionCount = 1;
                instance_info.ppEnabledExtensionNames = &portability_enumeration;
                instance_info.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
            }
            check(create_instance(&instance_info, nullptr, &instance), "vkCreateInstance (the instance kept until exit)");
            destroy_instance = reinterpret_cast<PFN_vkDestroyInstance>(get_instance_proc_address(instance, "vkDestroyInstance"));
        }

        SharedLibrary library; // declared first, so that it is closed after the instance is destroyed
        VkInstance instance = VK_NULL_HANDLE;
        PFN_vkDestroyInstance destroy_instance = nullptr;
    };

} // namespace

#define HELIOS_VK_FUNCTION(name) PFN_##name name = nullptr

struct VulkanDevice::Impl {
    std::unique_ptr<SharedLibrary> library;

    HELIOS_VK_FUNCTION(vkGetInstanceProcAddr);
    HELIOS_VK_FUNCTION(vkCreateInstance);
    HELIOS_VK_FUNCTION(vkEnumerateInstanceExtensionProperties);
    HELIOS_VK_FUNCTION(vkDestroyInstance);
    HELIOS_VK_FUNCTION(vkEnumeratePhysicalDevices);
    HELIOS_VK_FUNCTION(vkGetPhysicalDeviceProperties);
    HELIOS_VK_FUNCTION(vkGetPhysicalDeviceFeatures);
    HELIOS_VK_FUNCTION(vkGetPhysicalDeviceQueueFamilyProperties);
    HELIOS_VK_FUNCTION(vkGetPhysicalDeviceMemoryProperties);
    HELIOS_VK_FUNCTION(vkEnumerateDeviceExtensionProperties);
    HELIOS_VK_FUNCTION(vkCreateDevice);
    HELIOS_VK_FUNCTION(vkGetDeviceProcAddr);
    HELIOS_VK_FUNCTION(vkDestroyDevice);
    HELIOS_VK_FUNCTION(vkGetDeviceQueue);
    HELIOS_VK_FUNCTION(vkCreateBuffer);
    HELIOS_VK_FUNCTION(vkDestroyBuffer);
    HELIOS_VK_FUNCTION(vkGetBufferMemoryRequirements);
    HELIOS_VK_FUNCTION(vkAllocateMemory);
    HELIOS_VK_FUNCTION(vkFreeMemory);
    HELIOS_VK_FUNCTION(vkBindBufferMemory);
    HELIOS_VK_FUNCTION(vkMapMemory);
    HELIOS_VK_FUNCTION(vkCreateShaderModule);
    HELIOS_VK_FUNCTION(vkDestroyShaderModule);
    HELIOS_VK_FUNCTION(vkCreateDescriptorSetLayout);
    HELIOS_VK_FUNCTION(vkDestroyDescriptorSetLayout);
    HELIOS_VK_FUNCTION(vkCreatePipelineLayout);
    HELIOS_VK_FUNCTION(vkDestroyPipelineLayout);
    HELIOS_VK_FUNCTION(vkCreateComputePipelines);
    HELIOS_VK_FUNCTION(vkDestroyPipeline);
    HELIOS_VK_FUNCTION(vkCreateDescriptorPool);
    HELIOS_VK_FUNCTION(vkDestroyDescriptorPool);
    HELIOS_VK_FUNCTION(vkAllocateDescriptorSets);
    HELIOS_VK_FUNCTION(vkUpdateDescriptorSets);
    HELIOS_VK_FUNCTION(vkCreateCommandPool);
    HELIOS_VK_FUNCTION(vkDestroyCommandPool);
    HELIOS_VK_FUNCTION(vkAllocateCommandBuffers);
    HELIOS_VK_FUNCTION(vkBeginCommandBuffer);
    HELIOS_VK_FUNCTION(vkEndCommandBuffer);
    HELIOS_VK_FUNCTION(vkResetCommandBuffer);
    HELIOS_VK_FUNCTION(vkCmdBindPipeline);
    HELIOS_VK_FUNCTION(vkCmdBindDescriptorSets);
    HELIOS_VK_FUNCTION(vkCmdPushConstants);
    HELIOS_VK_FUNCTION(vkCmdDispatch);
    HELIOS_VK_FUNCTION(vkCmdCopyBuffer);
    HELIOS_VK_FUNCTION(vkCmdPipelineBarrier);
    HELIOS_VK_FUNCTION(vkQueueSubmit);
    HELIOS_VK_FUNCTION(vkCreateFence);
    HELIOS_VK_FUNCTION(vkDestroyFence);
    HELIOS_VK_FUNCTION(vkWaitForFences);
    HELIOS_VK_FUNCTION(vkResetFences);
    HELIOS_VK_FUNCTION(vkDeviceWaitIdle);
    // Hardware ray queries (null unless info.ray_query)
    HELIOS_VK_FUNCTION(vkGetBufferDeviceAddressKHR);
    HELIOS_VK_FUNCTION(vkCreateAccelerationStructureKHR);
    HELIOS_VK_FUNCTION(vkDestroyAccelerationStructureKHR);
    HELIOS_VK_FUNCTION(vkGetAccelerationStructureBuildSizesKHR);
    HELIOS_VK_FUNCTION(vkGetAccelerationStructureDeviceAddressKHR);
    HELIOS_VK_FUNCTION(vkCmdBuildAccelerationStructuresKHR);
    //! Alignment the device asks of the address of an acceleration structure build's scratch memory
    VkDeviceSize scratch_alignment = 1;

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    VkPhysicalDeviceMemoryProperties memory_properties{};
    //! Staging buffer of download(), kept between downloads at the size of the largest so far (a render downloads megabytes per sample, and
    //! allocating host memory for each would cost more than the copy)
    VulkanBuffer download_staging;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VulkanDeviceInfo info;

    //! Index of a memory type allowed by \p type_bits that has all of \p required, or UINT32_MAX
    uint32_t memoryType(uint32_t type_bits, VkMemoryPropertyFlags required) const {
        for (uint32_t index = 0; index < memory_properties.memoryTypeCount; index++) {
            if ((type_bits & (1u << index)) != 0 && (memory_properties.memoryTypes[index].propertyFlags & required) == required) {
                return index;
            }
        }
        return UINT32_MAX;
    }
};

#undef HELIOS_VK_FUNCTION

// ----------------------------------------------------------------------------------------------------------------------------------------
// Loader, instance and device

std::vector<std::string> helios::pathtracer_gpu::defaultVulkanLoaderCandidates() {
#if defined(_WIN32)
    return {"vulkan-1.dll"};
#elif defined(__APPLE__)
    // Homebrew's prefixes are not on the default library search path; MoltenVK can also stand in for the loader on its own
    std::vector<std::string> candidates = {"libvulkan.1.dylib", "libvulkan.dylib", "/opt/homebrew/lib/libvulkan.1.dylib", "/usr/local/lib/libvulkan.1.dylib"};
    if (const char *sdk = std::getenv("VULKAN_SDK"); sdk != nullptr && sdk[0] != '\0') {
        candidates.push_back(std::string(sdk) + "/lib/libvulkan.1.dylib");
    }
    candidates.insert(candidates.end(), {"libMoltenVK.dylib", "/opt/homebrew/lib/libMoltenVK.dylib", "/usr/local/lib/libMoltenVK.dylib"});
    return candidates;
#else
    return {"libvulkan.so.1", "libvulkan.so"};
#endif
}

VulkanDevice::VulkanDevice() : impl(std::make_unique<Impl>()) {
}

std::unique_ptr<VulkanDevice> VulkanDevice::create(const std::vector<std::string> &loader_candidates) {
    std::unique_ptr<VulkanDevice> created(new VulkanDevice());
    Impl &v = *created->impl;

    std::string tried, loaded_loader_name;
    for (const std::string &candidate: loader_candidates) {
        auto library = std::make_unique<SharedLibrary>(candidate);
        if (library->loaded()) {
            v.library = std::move(library);
            loaded_loader_name = candidate;
            break;
        }
        tried += (tried.empty() ? "" : ", ") + candidate;
    }
    if (v.library == nullptr) {
        helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice): The Vulkan loader library was not found (tried " + tried + "). Install a Vulkan driver and loader (on macOS: brew install vulkan-loader molten-vk) to render on the GPU.");
    }
    v.vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(v.library->symbol("vkGetInstanceProcAddr"));
    if (v.vkGetInstanceProcAddr == nullptr) {
        helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice): The Vulkan loader library does not export vkGetInstanceProcAddr.");
    }
#define HELIOS_VK_GLOBAL(name) v.name = reinterpret_cast<PFN_##name>(v.vkGetInstanceProcAddr(VK_NULL_HANDLE, #name))
    HELIOS_VK_GLOBAL(vkCreateInstance);
    HELIOS_VK_GLOBAL(vkEnumerateInstanceExtensionProperties);
#undef HELIOS_VK_GLOBAL
    if (v.vkCreateInstance == nullptr || v.vkEnumerateInstanceExtensionProperties == nullptr) {
        helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice): The Vulkan loader library does not provide vkCreateInstance.");
    }

    // Instance, with portability enumeration where offered (MoltenVK lists its devices only with it)
    uint32_t extension_count = 0;
    check(v.vkEnumerateInstanceExtensionProperties(nullptr, &extension_count, nullptr), "vkEnumerateInstanceExtensionProperties");
    std::vector<VkExtensionProperties> instance_extensions(extension_count);
    check(v.vkEnumerateInstanceExtensionProperties(nullptr, &extension_count, instance_extensions.data()), "vkEnumerateInstanceExtensionProperties");
    std::vector<const char *> enabled_instance_extensions;
    const bool portability_enumeration = hasExtension(instance_extensions, "VK_KHR_portability_enumeration");
    if (portability_enumeration) {
        enabled_instance_extensions.push_back("VK_KHR_portability_enumeration");
    }
    if (hasExtension(instance_extensions, "VK_KHR_get_physical_device_properties2")) {
        enabled_instance_extensions.push_back("VK_KHR_get_physical_device_properties2");
    }
    VkApplicationInfo application{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    application.pApplicationName = "Helios Visualizer path tracer";
    application.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo instance_info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instance_info.pApplicationInfo = &application;
    instance_info.enabledExtensionCount = uint32_t(enabled_instance_extensions.size());
    instance_info.ppEnabledExtensionNames = enabled_instance_extensions.data();
    if (portability_enumeration) {
        instance_info.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    }
    const VkResult instance_result = v.vkCreateInstance(&instance_info, nullptr, &v.instance);
    if (instance_result == VK_ERROR_INCOMPATIBLE_DRIVER) {
        helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice): The Vulkan loader found no driver for Vulkan 1.1 (VK_ERROR_INCOMPATIBLE_DRIVER). Install a Vulkan driver for the GPU (on macOS: brew install molten-vk) to render on it.");
    }
    check(instance_result, "vkCreateInstance");
    // Before this instance (or any later one) can be destroyed: see InstanceAnchor
    InstanceAnchor::ensure(loaded_loader_name);

#define HELIOS_VK_INSTANCE(name) v.name = reinterpret_cast<PFN_##name>(v.vkGetInstanceProcAddr(v.instance, #name))
    HELIOS_VK_INSTANCE(vkDestroyInstance);
    HELIOS_VK_INSTANCE(vkEnumeratePhysicalDevices);
    HELIOS_VK_INSTANCE(vkGetPhysicalDeviceProperties);
    HELIOS_VK_INSTANCE(vkGetPhysicalDeviceFeatures);
    HELIOS_VK_INSTANCE(vkGetPhysicalDeviceQueueFamilyProperties);
    HELIOS_VK_INSTANCE(vkGetPhysicalDeviceMemoryProperties);
    HELIOS_VK_INSTANCE(vkEnumerateDeviceExtensionProperties);
    HELIOS_VK_INSTANCE(vkCreateDevice);
    HELIOS_VK_INSTANCE(vkGetDeviceProcAddr);
#undef HELIOS_VK_INSTANCE

    // The device: a GPU (a software device is refused) with a compute queue and 64-bit integers in shaders (the random numbers need them),
    // discrete GPUs first
    uint32_t device_count = 0;
    check(v.vkEnumeratePhysicalDevices(v.instance, &device_count, nullptr), "vkEnumeratePhysicalDevices");
    std::vector<VkPhysicalDevice> devices(device_count);
    if (device_count > 0) {
        check(v.vkEnumeratePhysicalDevices(v.instance, &device_count, devices.data()), "vkEnumeratePhysicalDevices");
    }
    auto typeRank = [](VkPhysicalDeviceType type) {
        switch (type) {
            case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
                return 0;
            case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
                return 1;
            case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
                return 2;
            default:
                return 3;
        }
    };
    int best_rank = 4; // worse than any rank typeRank() gives
    uint32_t best_queue_family = 0;
    std::string rejected;
    for (VkPhysicalDevice candidate: devices) {
        VkPhysicalDeviceProperties properties;
        v.vkGetPhysicalDeviceProperties(candidate, &properties);
        VkPhysicalDeviceFeatures features;
        v.vkGetPhysicalDeviceFeatures(candidate, &features);
        const std::string name = properties.deviceName;
        if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            rejected += " '" + name + "' is a software (CPU) device;";
            continue;
        }
        if (features.shaderInt64 != VK_TRUE) {
            rejected += " '" + name + "' has no 64-bit integers in shaders (shaderInt64);";
            continue;
        }
        if (properties.limits.maxPerStageDescriptorStorageBuffers < PATH_TRACER_STORAGE_BUFFERS_NEEDED) {
            rejected +=
                    " '" + name + "' allows only " + std::to_string(properties.limits.maxPerStageDescriptorStorageBuffers) + " storage buffers per shader stage, and the path tracer needs " + std::to_string(PATH_TRACER_STORAGE_BUFFERS_NEEDED) + ";";
            continue;
        }
        uint32_t family_count = 0;
        v.vkGetPhysicalDeviceQueueFamilyProperties(candidate, &family_count, nullptr);
        std::vector<VkQueueFamilyProperties> families(family_count);
        v.vkGetPhysicalDeviceQueueFamilyProperties(candidate, &family_count, families.data());
        uint32_t compute_family = UINT32_MAX;
        for (uint32_t family = 0; family < family_count; family++) {
            if ((families[family].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
                compute_family = family;
                break;
            }
        }
        if (compute_family == UINT32_MAX) {
            rejected += " '" + name + "' has no compute queue;";
            continue;
        }
        if (typeRank(properties.deviceType) < best_rank) {
            best_rank = typeRank(properties.deviceType);
            v.physical_device = candidate;
            best_queue_family = compute_family;
        }
    }
    if (v.physical_device == VK_NULL_HANDLE) {
        if (device_count == 0) {
            helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice): The Vulkan loader found no device. Install a Vulkan driver for the GPU to render on it.");
        }
        rejected.pop_back();
        helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice): No Vulkan device can run the path tracer:" + rejected + ".");
    }
    v.queue_family = best_queue_family;

    VkPhysicalDeviceProperties properties;
    v.vkGetPhysicalDeviceProperties(v.physical_device, &properties);
    v.vkGetPhysicalDeviceMemoryProperties(v.physical_device, &v.memory_properties);
    v.info.name = properties.deviceName;
    v.info.api_version = properties.apiVersion;
    v.info.max_storage_buffer_range = properties.limits.maxStorageBufferRange;
    v.info.max_storage_buffers_per_stage = properties.limits.maxPerStageDescriptorStorageBuffers;
    v.info.max_workgroup_count_x = properties.limits.maxComputeWorkGroupCount[0];

    uint32_t device_extension_count = 0;
    check(v.vkEnumerateDeviceExtensionProperties(v.physical_device, nullptr, &device_extension_count, nullptr), "vkEnumerateDeviceExtensionProperties");
    std::vector<VkExtensionProperties> device_extensions(device_extension_count);
    check(v.vkEnumerateDeviceExtensionProperties(v.physical_device, nullptr, &device_extension_count, device_extensions.data()), "vkEnumerateDeviceExtensionProperties");
    std::vector<const char *> enabled_device_extensions;
    // A portability (non-conformant, e.g. MoltenVK) implementation must have its subset extension enabled
    if (hasExtension(device_extensions, "VK_KHR_portability_subset")) {
        enabled_device_extensions.push_back("VK_KHR_portability_subset");
    }

    // Hardware ray queries, when the device has everything they need: the extensions (ray queries, the acceleration structures they
    // traverse, and what those two depend on in Vulkan 1.1) and the three features. All or nothing: the reason is kept for whoever asks
    // for hardware traversal on a device without it.
    const char *const ray_query_extensions[] = {"VK_KHR_ray_query", "VK_KHR_acceleration_structure", "VK_KHR_deferred_host_operations", "VK_KHR_buffer_device_address", "VK_EXT_descriptor_indexing", "VK_KHR_spirv_1_4", "VK_KHR_shader_float_controls"};
    VkPhysicalDeviceRayQueryFeaturesKHR ray_query_features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR structure_features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceBufferDeviceAddressFeatures address_features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
    for (const char *extension: ray_query_extensions) {
        if (!hasExtension(device_extensions, extension)) {
            v.info.ray_query_unavailable_reason += (v.info.ray_query_unavailable_reason.empty() ? "the GPU '" + v.info.name + "' does not offer " : ", ") + std::string(extension);
        }
    }
    if (v.info.ray_query_unavailable_reason.empty()) {
        const auto get_features = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(v.vkGetInstanceProcAddr(v.instance, "vkGetPhysicalDeviceFeatures2"));
        const auto get_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(v.vkGetInstanceProcAddr(v.instance, "vkGetPhysicalDeviceProperties2"));
        if (get_features == nullptr || get_properties == nullptr) {
            v.info.ray_query_unavailable_reason = "the Vulkan loader does not provide vkGetPhysicalDeviceFeatures2 (Vulkan 1.1)";
        } else {
            VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            features.pNext = &ray_query_features;
            ray_query_features.pNext = &structure_features;
            structure_features.pNext = &address_features;
            get_features(v.physical_device, &features);
            if (ray_query_features.rayQuery != VK_TRUE || structure_features.accelerationStructure != VK_TRUE || address_features.bufferDeviceAddress != VK_TRUE) {
                v.info.ray_query_unavailable_reason = "the GPU '" + v.info.name + "' lists the ray query extensions but not their features (rayQuery, accelerationStructure, bufferDeviceAddress)";
            } else {
                VkPhysicalDeviceAccelerationStructurePropertiesKHR structure_properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
                VkPhysicalDeviceProperties2 device_properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
                device_properties.pNext = &structure_properties;
                get_properties(v.physical_device, &device_properties);
                v.scratch_alignment = std::max<VkDeviceSize>(1, structure_properties.minAccelerationStructureScratchOffsetAlignment);
            }
        }
    }
    v.info.ray_query = v.info.ray_query_unavailable_reason.empty();
    if (v.info.ray_query) {
        enabled_device_extensions.insert(enabled_device_extensions.end(), std::begin(ray_query_extensions), std::end(ray_query_extensions));
        // Only what is used: the features were filled in whole by the query
        ray_query_features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
        ray_query_features.rayQuery = VK_TRUE;
        structure_features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
        structure_features.accelerationStructure = VK_TRUE;
        address_features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
        address_features.bufferDeviceAddress = VK_TRUE;
        ray_query_features.pNext = &structure_features;
        structure_features.pNext = &address_features;
    }

    const float queue_priority = 1.f;
    VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue_info.queueFamilyIndex = v.queue_family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &queue_priority;
    VkPhysicalDeviceFeatures enabled_features{};
    enabled_features.shaderInt64 = VK_TRUE;
    VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    device_info.enabledExtensionCount = uint32_t(enabled_device_extensions.size());
    device_info.ppEnabledExtensionNames = enabled_device_extensions.data();
    device_info.pEnabledFeatures = &enabled_features;
    if (v.info.ray_query) {
        device_info.pNext = &ray_query_features;
    }
    check(v.vkCreateDevice(v.physical_device, &device_info, nullptr, &v.device), "vkCreateDevice");

#define HELIOS_VK_DEVICE(name)                                                                                                                                                                                                                           \
    v.name = reinterpret_cast<PFN_##name>(v.vkGetDeviceProcAddr(v.device, #name));                                                                                                                                                                       \
    if (v.name == nullptr) {                                                                                                                                                                                                                             \
        helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice): The Vulkan driver does not provide " #name ".");                                                                                                                                     \
    }
    HELIOS_VK_DEVICE(vkDestroyDevice);
    HELIOS_VK_DEVICE(vkGetDeviceQueue);
    HELIOS_VK_DEVICE(vkCreateBuffer);
    HELIOS_VK_DEVICE(vkDestroyBuffer);
    HELIOS_VK_DEVICE(vkGetBufferMemoryRequirements);
    HELIOS_VK_DEVICE(vkAllocateMemory);
    HELIOS_VK_DEVICE(vkFreeMemory);
    HELIOS_VK_DEVICE(vkBindBufferMemory);
    HELIOS_VK_DEVICE(vkMapMemory);
    HELIOS_VK_DEVICE(vkCreateShaderModule);
    HELIOS_VK_DEVICE(vkDestroyShaderModule);
    HELIOS_VK_DEVICE(vkCreateDescriptorSetLayout);
    HELIOS_VK_DEVICE(vkDestroyDescriptorSetLayout);
    HELIOS_VK_DEVICE(vkCreatePipelineLayout);
    HELIOS_VK_DEVICE(vkDestroyPipelineLayout);
    HELIOS_VK_DEVICE(vkCreateComputePipelines);
    HELIOS_VK_DEVICE(vkDestroyPipeline);
    HELIOS_VK_DEVICE(vkCreateDescriptorPool);
    HELIOS_VK_DEVICE(vkDestroyDescriptorPool);
    HELIOS_VK_DEVICE(vkAllocateDescriptorSets);
    HELIOS_VK_DEVICE(vkUpdateDescriptorSets);
    HELIOS_VK_DEVICE(vkCreateCommandPool);
    HELIOS_VK_DEVICE(vkDestroyCommandPool);
    HELIOS_VK_DEVICE(vkAllocateCommandBuffers);
    HELIOS_VK_DEVICE(vkBeginCommandBuffer);
    HELIOS_VK_DEVICE(vkEndCommandBuffer);
    HELIOS_VK_DEVICE(vkResetCommandBuffer);
    HELIOS_VK_DEVICE(vkCmdBindPipeline);
    HELIOS_VK_DEVICE(vkCmdBindDescriptorSets);
    HELIOS_VK_DEVICE(vkCmdPushConstants);
    HELIOS_VK_DEVICE(vkCmdDispatch);
    HELIOS_VK_DEVICE(vkCmdCopyBuffer);
    HELIOS_VK_DEVICE(vkCmdPipelineBarrier);
    HELIOS_VK_DEVICE(vkQueueSubmit);
    HELIOS_VK_DEVICE(vkCreateFence);
    HELIOS_VK_DEVICE(vkDestroyFence);
    HELIOS_VK_DEVICE(vkWaitForFences);
    HELIOS_VK_DEVICE(vkResetFences);
    HELIOS_VK_DEVICE(vkDeviceWaitIdle);
    if (v.info.ray_query) {
        HELIOS_VK_DEVICE(vkGetBufferDeviceAddressKHR);
        HELIOS_VK_DEVICE(vkCreateAccelerationStructureKHR);
        HELIOS_VK_DEVICE(vkDestroyAccelerationStructureKHR);
        HELIOS_VK_DEVICE(vkGetAccelerationStructureBuildSizesKHR);
        HELIOS_VK_DEVICE(vkGetAccelerationStructureDeviceAddressKHR);
        HELIOS_VK_DEVICE(vkCmdBuildAccelerationStructuresKHR);
    }
#undef HELIOS_VK_DEVICE
    v.vkGetDeviceQueue(v.device, v.queue_family, 0, &v.queue);

    VkCommandPoolCreateInfo command_pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    command_pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    command_pool_info.queueFamilyIndex = v.queue_family;
    check(v.vkCreateCommandPool(v.device, &command_pool_info, nullptr, &v.command_pool), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo command_buffer_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    command_buffer_info.commandPool = v.command_pool;
    command_buffer_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    command_buffer_info.commandBufferCount = 1;
    check(v.vkAllocateCommandBuffers(v.device, &command_buffer_info, &v.command_buffer), "vkAllocateCommandBuffers");
    VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    check(v.vkCreateFence(v.device, &fence_info, nullptr, &v.fence), "vkCreateFence");
    return created;
}

VulkanDevice::~VulkanDevice() {
    Impl &v = *impl;
    if (v.device != VK_NULL_HANDLE) {
        v.vkDeviceWaitIdle(v.device);
        v.download_staging.release(); // while the device it belongs to still exists
        if (v.fence != VK_NULL_HANDLE) {
            v.vkDestroyFence(v.device, v.fence, nullptr);
        }
        if (v.command_pool != VK_NULL_HANDLE) {
            v.vkDestroyCommandPool(v.device, v.command_pool, nullptr);
        }
        v.vkDestroyDevice(v.device, nullptr);
    }
    if (v.instance != VK_NULL_HANDLE && v.vkDestroyInstance != nullptr) {
        v.vkDestroyInstance(v.instance, nullptr);
    }
}

std::shared_ptr<VulkanDevice> VulkanDevice::acquire() {
    static std::mutex acquire_mutex;
    static std::weak_ptr<VulkanDevice> shared_device;
    std::lock_guard<std::mutex> lock(acquire_mutex);
    if (std::shared_ptr<VulkanDevice> existing = shared_device.lock()) {
        return existing;
    }
    if (noGPURequested()) {
        helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice): No GPU may be used because the environment variable HELIOS_NO_GPU is set. Unset it (or set it to 0) to render on the GPU.");
    }
    std::shared_ptr<VulkanDevice> device(create(defaultVulkanLoaderCandidates()));
    shared_device = device;
    return device;
}

const VulkanDeviceInfo &VulkanDevice::info() const {
    return impl->info;
}

VulkanAvailability helios::pathtracer_gpu::probeVulkanWithLoaders(const std::vector<std::string> &loader_candidates) {
    VulkanAvailability availability;
    if (noGPURequested()) {
        availability.reason = "the environment variable HELIOS_NO_GPU is set";
        return availability;
    }
    try {
        const std::unique_ptr<VulkanDevice> device = VulkanDevice::create(loader_candidates);
        availability.available = true;
        availability.info = device->info();
    } catch (const std::exception &error) {
        availability.reason = error.what();
    }
    return availability;
}

VulkanAvailability helios::pathtracer_gpu::probeVulkan() {
    static std::once_flag probed;
    static VulkanAvailability availability;
    std::call_once(probed, [] { availability = probeVulkanWithLoaders(defaultVulkanLoaderCandidates()); });
    return availability;
}

void helios::pathtracer_gpu::requireVulkanOrFail(const std::string &context_message) {
    const char *no_vulkan = std::getenv("HELIOS_REQUIRE_GPU_NO_VULKAN");
    if (no_vulkan != nullptr && std::string(no_vulkan) != "0") {
        return;
    }
    helios::requireGPUOrFail(context_message);
}

// ----------------------------------------------------------------------------------------------------------------------------------------
// Buffers

VulkanBuffer::~VulkanBuffer() {
    release();
}

VulkanBuffer::VulkanBuffer(VulkanBuffer &&other) noexcept {
    *this = std::move(other);
}

VulkanBuffer &VulkanBuffer::operator=(VulkanBuffer &&other) noexcept {
    if (this != &other) {
        release();
        device = other.device;
        buffer = other.buffer;
        memory = other.memory;
        mapped = other.mapped;
        mapped_is_host_cached = other.mapped_is_host_cached;
        byte_size = other.byte_size;
        other.device = nullptr;
        other.buffer = VK_NULL_HANDLE;
        other.memory = VK_NULL_HANDLE;
        other.mapped = nullptr;
        other.mapped_is_host_cached = false;
        other.byte_size = 0;
    }
    return *this;
}

void VulkanBuffer::release() {
    if (device != nullptr) {
        device->destroyBuffer(*this);
    }
    device = nullptr;
}

void VulkanDevice::destroyBuffer(VulkanBuffer &buffer) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if (buffer.buffer != VK_NULL_HANDLE) {
        impl->vkDestroyBuffer(impl->device, buffer.buffer, nullptr);
    }
    if (buffer.memory != VK_NULL_HANDLE) {
        impl->vkFreeMemory(impl->device, buffer.memory, nullptr);
    }
    buffer.buffer = VK_NULL_HANDLE;
    buffer.memory = VK_NULL_HANDLE;
    buffer.mapped = nullptr;
    buffer.mapped_is_host_cached = false;
    buffer.byte_size = 0;
}

VulkanBuffer VulkanDevice::createBuffer(size_t bytes, bool device_only_memory) {
    return allocateBuffer(bytes, device_only_memory ? BufferMemory::DEVICE_ONLY : BufferMemory::HOST_ACCESS_PREFERRED, 0);
}

VulkanBuffer VulkanDevice::createGeometryBuffer(size_t bytes) {
    if (!impl->info.ray_query) {
        helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice::createGeometryBuffer): Hardware ray queries cannot be used: " + impl->info.ray_query_unavailable_reason + ".");
    }
    return allocateBuffer(bytes, BufferMemory::HOST_ACCESS_PREFERRED, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
}

VulkanBuffer VulkanDevice::allocateBuffer(size_t bytes, BufferMemory memory, uint32_t extra_usage) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    Impl &v = *impl;
    if (bytes > v.info.max_storage_buffer_range) {
        helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice::createBuffer): A buffer of " + std::to_string(bytes) + " bytes is larger than the largest storage buffer the GPU '" + v.info.name + "' can address (" +
                             std::to_string(v.info.max_storage_buffer_range) + " bytes). Render a smaller scene, or render on the CPU.");
    }
    VulkanBuffer result;
    result.device = this;
    result.byte_size = std::max<size_t>(bytes, 16);
    VkBufferCreateInfo buffer_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    buffer_info.size = result.byte_size;
    buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VkBufferUsageFlags(extra_usage);
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    check(v.vkCreateBuffer(v.device, &buffer_info, nullptr, &result.buffer), "vkCreateBuffer");
    VkMemoryRequirements requirements;
    v.vkGetBufferMemoryRequirements(v.device, result.buffer, &requirements);
    // Memory of a buffer whose device address is taken must be allocated for that
    VkMemoryAllocateFlagsInfo address_flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    address_flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    const void *const allocation_extension = ((extra_usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0) ? &address_flags : nullptr;

    if (memory != BufferMemory::HOST_ACCESS_PREFERRED) {
        uint32_t device_only_type = UINT32_MAX;
        for (uint32_t index = 0; index < v.memory_properties.memoryTypeCount; index++) {
            const VkMemoryPropertyFlags flags = v.memory_properties.memoryTypes[index].propertyFlags;
            if ((requirements.memoryTypeBits & (1u << index)) != 0 && (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0 && (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) {
                device_only_type = index;
                break;
            }
        }
        if (device_only_type != UINT32_MAX) {
            VkMemoryAllocateInfo allocate_info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            allocate_info.pNext = allocation_extension;
            allocate_info.allocationSize = requirements.size;
            allocate_info.memoryTypeIndex = device_only_type;
            check(v.vkAllocateMemory(v.device, &allocate_info, nullptr, &result.memory), ("vkAllocateMemory of " + std::to_string(bytes) + " bytes").c_str());
            check(v.vkBindBufferMemory(v.device, result.buffer, result.memory, 0), "vkBindBufferMemory");
            return result;
        }
        if (memory == BufferMemory::DEVICE_ONLY) {
            helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice::createBuffer): The GPU '" + v.info.name + "' has no device-local memory that the host cannot see.");
        }
    }

    // Device-local memory the host can also see (all memory on unified-memory GPUs) is written directly, and read directly where the host
    // reads it through its cache (see download()); otherwise device-local memory, filled and read through staging buffers; host memory only
    // if the device has nothing else (it is then slow but correct)
    const VkMemoryPropertyFlags preferences[] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT};
    VkResult allocation_result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    for (const VkMemoryPropertyFlags preference: preferences) {
        const uint32_t type = v.memoryType(requirements.memoryTypeBits, preference);
        if (type == UINT32_MAX) {
            continue;
        }
        VkMemoryAllocateInfo allocate_info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocate_info.pNext = allocation_extension;
        allocate_info.allocationSize = requirements.size;
        allocate_info.memoryTypeIndex = type;
        // A small host-visible device-local heap (no resizable BAR) can refuse a large buffer that plain device-local memory takes
        allocation_result = v.vkAllocateMemory(v.device, &allocate_info, nullptr, &result.memory);
        if (allocation_result == VK_SUCCESS) {
            check(v.vkBindBufferMemory(v.device, result.buffer, result.memory, 0), "vkBindBufferMemory");
            const VkMemoryPropertyFlags flags = v.memory_properties.memoryTypes[type].propertyFlags;
            if ((flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0) {
                check(v.vkMapMemory(v.device, result.memory, 0, VK_WHOLE_SIZE, 0, &result.mapped), "vkMapMemory");
                result.mapped_is_host_cached = (flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
            }
            return result;
        }
        if (allocation_result != VK_ERROR_OUT_OF_DEVICE_MEMORY && allocation_result != VK_ERROR_OUT_OF_HOST_MEMORY) {
            break;
        }
    }
    check(allocation_result, ("vkAllocateMemory of " + std::to_string(bytes) + " bytes").c_str());
    return result;
}

// ----------------------------------------------------------------------------------------------------------------------------------------
// Acceleration structures (hardware ray queries)

VulkanAccelerationStructure::~VulkanAccelerationStructure() {
    if (device != nullptr) {
        device->destroyAccelerationStructure(*this);
    }
}

void VulkanDevice::destroyAccelerationStructure(VulkanAccelerationStructure &structure) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    Impl &v = *impl;
    if (structure.top != VK_NULL_HANDLE) {
        v.vkDestroyAccelerationStructureKHR(v.device, structure.top, nullptr);
    }
    if (structure.bottom != VK_NULL_HANDLE) {
        v.vkDestroyAccelerationStructureKHR(v.device, structure.bottom, nullptr);
    }
    structure.top = VK_NULL_HANDLE;
    structure.bottom = VK_NULL_HANDLE;
    structure.top_storage.release();
    structure.bottom_storage.release();
    structure.device = nullptr;
}

std::unique_ptr<VulkanAccelerationStructure> VulkanDevice::createAccelerationStructure(const VulkanBuffer &vertices, size_t vertex_count, const VulkanBuffer &indices, size_t opaque_triangle_count, size_t candidate_triangle_count) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    Impl &v = *impl;
    if (!v.info.ray_query) {
        helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice::createAccelerationStructure): Hardware ray queries cannot be used: " + v.info.ray_query_unavailable_reason + ".");
    }
    const size_t triangle_count = opaque_triangle_count + candidate_triangle_count;
    if (vertices.device != this || indices.device != this) {
        helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice::createAccelerationStructure): The vertex or index buffer belongs to another device.");
    }
    if (triangle_count > 0 && (vertex_count == 0 || vertices.byte_size < vertex_count * 3 * sizeof(float) || indices.byte_size < triangle_count * 3 * sizeof(uint32_t))) {
        helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice::createAccelerationStructure): The buffers do not hold " + std::to_string(vertex_count) + " vertices and " + std::to_string(triangle_count) + " triangles.");
    }
    if (triangle_count > UINT32_MAX / 3 || vertex_count > UINT32_MAX) {
        helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice::createAccelerationStructure): " + std::to_string(triangle_count) + " triangles are more than an acceleration structure can index. Render the scene on the CPU.");
    }
    auto bufferAddress = [&](const VulkanBuffer &buffer) {
        VkBufferDeviceAddressInfo address_info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        address_info.buffer = buffer.buffer;
        return v.vkGetBufferDeviceAddressKHR(v.device, &address_info);
    };
    // Build one structure from its geometries: size it, give it storage and scratch memory, and build it on the device
    auto build = [&](VkAccelerationStructureTypeKHR type, const std::vector<VkAccelerationStructureGeometryKHR> &geometries, const std::vector<uint32_t> &primitive_counts, const std::vector<VkAccelerationStructureBuildRangeInfoKHR> &ranges,
                     VulkanBuffer &storage, VkAccelerationStructureKHR &structure) {
        VkAccelerationStructureBuildGeometryInfoKHR build_info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        build_info.type = type;
        build_info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        build_info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        build_info.geometryCount = uint32_t(geometries.size());
        build_info.pGeometries = geometries.data();
        VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        v.vkGetAccelerationStructureBuildSizesKHR(v.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build_info, primitive_counts.data(), &sizes);
        storage = allocateBuffer(sizes.accelerationStructureSize, BufferMemory::DEVICE_PREFERRED, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
        VkAccelerationStructureCreateInfoKHR create_info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        create_info.buffer = storage.buffer;
        create_info.size = sizes.accelerationStructureSize;
        create_info.type = type;
        check(v.vkCreateAccelerationStructureKHR(v.device, &create_info, nullptr, &structure), "vkCreateAccelerationStructureKHR");
        // The scratch address must be aligned as the device asks; the buffer is made larger by the alignment so that it can be
        const VulkanBuffer scratch = allocateBuffer(sizes.buildScratchSize + v.scratch_alignment, BufferMemory::DEVICE_PREFERRED, VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
        const VkDeviceAddress scratch_address = bufferAddress(scratch);
        build_info.dstAccelerationStructure = structure;
        build_info.scratchData.deviceAddress = (scratch_address + v.scratch_alignment - 1) / v.scratch_alignment * v.scratch_alignment;
        const VkAccelerationStructureBuildRangeInfoKHR *const range_list = ranges.data();
        submitAndWait([&](VkCommandBuffer command_buffer) { v.vkCmdBuildAccelerationStructuresKHR(command_buffer, 1, &build_info, &range_list); });
    };

    auto structure = std::make_unique<VulkanAccelerationStructure>();
    structure->device = this;

    // Bottom level: the opaque triangles and the candidate triangles as two geometries (whichever of them exist), so that the device knows
    // from the geometry which hits to commit itself
    uint32_t instance_count = 0;
    VkAccelerationStructureInstanceKHR instance{};
    if (triangle_count > 0) {
        std::vector<VkAccelerationStructureGeometryKHR> geometries;
        std::vector<uint32_t> primitive_counts;
        std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
        const VkDeviceAddress vertex_address = bufferAddress(vertices);
        const VkDeviceAddress index_address = bufferAddress(indices);
        auto addGeometry = [&](size_t first_triangle, size_t count, bool opaque) {
            if (count == 0) {
                return;
            }
            VkAccelerationStructureGeometryKHR geometry{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
            geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            geometry.flags = opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : VkGeometryFlagsKHR(0);
            geometry.geometry.triangles = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
            geometry.geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
            geometry.geometry.triangles.vertexData.deviceAddress = vertex_address;
            geometry.geometry.triangles.vertexStride = 3 * sizeof(float);
            geometry.geometry.triangles.maxVertex = uint32_t(vertex_count - 1);
            geometry.geometry.triangles.indexType = VK_INDEX_TYPE_UINT32;
            geometry.geometry.triangles.indexData.deviceAddress = index_address;
            geometries.push_back(geometry);
            primitive_counts.push_back(uint32_t(count));
            // The offset of the geometry's first index, in bytes
            ranges.push_back({uint32_t(count), uint32_t(first_triangle * 3 * sizeof(uint32_t)), 0, 0});
        };
        addGeometry(0, opaque_triangle_count, true);
        addGeometry(opaque_triangle_count, candidate_triangle_count, false);
        build(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, geometries, primitive_counts, ranges, structure->bottom_storage, structure->bottom);

        VkAccelerationStructureDeviceAddressInfoKHR bottom_info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
        bottom_info.accelerationStructure = structure->bottom;
        instance.transform.matrix[0][0] = 1.f;
        instance.transform.matrix[1][1] = 1.f;
        instance.transform.matrix[2][2] = 1.f;
        instance.mask = 0xFF;
        instance.accelerationStructureReference = v.vkGetAccelerationStructureDeviceAddressKHR(v.device, &bottom_info);
        instance_count = 1;
    }

    // Top level: the one instance of the bottom level, or none
    VulkanBuffer instances = allocateBuffer(sizeof(instance), BufferMemory::HOST_ACCESS_PREFERRED, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
    upload(instances, &instance, sizeof(instance));
    VkAccelerationStructureGeometryKHR instance_geometry{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    instance_geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    instance_geometry.geometry.instances = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
    instance_geometry.geometry.instances.data.deviceAddress = bufferAddress(instances);
    build(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, {instance_geometry}, {instance_count}, {{instance_count, 0, 0, 0}}, structure->top_storage, structure->top);
    return structure;
}

void VulkanDevice::submitAndWait(const std::function<void(VkCommandBuffer)> &record) {
    Impl &v = *impl;
    check(v.vkResetCommandBuffer(v.command_buffer, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo begin_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(v.vkBeginCommandBuffer(v.command_buffer, &begin_info), "vkBeginCommandBuffer");
    record(v.command_buffer);
    // Make everything the device wrote visible to the host, which reads it once the fence has signalled
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    v.vkCmdPipelineBarrier(v.command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    check(v.vkEndCommandBuffer(v.command_buffer), "vkEndCommandBuffer");
    VkSubmitInfo submit_info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &v.command_buffer;
    check(v.vkQueueSubmit(v.queue, 1, &submit_info, v.fence), "vkQueueSubmit");
    const VkResult wait_result = v.vkWaitForFences(v.device, 1, &v.fence, VK_TRUE, UINT64_MAX);
    check(v.vkResetFences(v.device, 1, &v.fence), "vkResetFences");
    check(wait_result, "vkWaitForFences");
}

void VulkanDevice::upload(VulkanBuffer &buffer, const void *data, size_t bytes) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if (bytes > buffer.byte_size) {
        helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice::upload): " + std::to_string(bytes) + " bytes do not fit in a buffer of " + std::to_string(buffer.byte_size) + " bytes.");
    }
    if (bytes == 0) {
        return;
    }
    if (buffer.mapped != nullptr) {
        std::memcpy(buffer.mapped, data, bytes);
        return;
    }
    // Through a host-visible staging buffer
    Impl &v = *impl;
    VulkanBuffer staging;
    staging.device = this;
    staging.byte_size = bytes;
    VkBufferCreateInfo buffer_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    buffer_info.size = bytes;
    buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    check(v.vkCreateBuffer(v.device, &buffer_info, nullptr, &staging.buffer), "vkCreateBuffer (staging)");
    VkMemoryRequirements requirements;
    v.vkGetBufferMemoryRequirements(v.device, staging.buffer, &requirements);
    const uint32_t type = v.memoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (type == UINT32_MAX) {
        helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice::upload): The GPU has no host-visible memory for staging copies.");
    }
    VkMemoryAllocateInfo allocate_info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocate_info.allocationSize = requirements.size;
    allocate_info.memoryTypeIndex = type;
    check(v.vkAllocateMemory(v.device, &allocate_info, nullptr, &staging.memory), "vkAllocateMemory (staging)");
    check(v.vkBindBufferMemory(v.device, staging.buffer, staging.memory, 0), "vkBindBufferMemory (staging)");
    check(v.vkMapMemory(v.device, staging.memory, 0, VK_WHOLE_SIZE, 0, &staging.mapped), "vkMapMemory (staging)");
    std::memcpy(staging.mapped, data, bytes);
    submitAndWait([&](VkCommandBuffer command_buffer) {
        const VkBufferCopy region{0, 0, bytes};
        v.vkCmdCopyBuffer(command_buffer, staging.buffer, buffer.buffer, 1, &region);
    });
}

void VulkanDevice::download(const VulkanBuffer &buffer, void *data, size_t bytes) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if (bytes > buffer.byte_size) {
        helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice::download): " + std::to_string(bytes) + " bytes were asked of a buffer of " + std::to_string(buffer.byte_size) + " bytes.");
    }
    if (bytes == 0) {
        return;
    }
    // Mapped memory is read directly if the host reads it through its cache (all memory of a unified-memory GPU). A discrete GPU can offer
    // device memory that the host maps but reads uncached across the bus, at tens of megabytes per second: only a read too small to be
    // worth a submission is made from that.
    constexpr size_t LARGEST_UNCACHED_READ_BYTES = 4096;
    if (buffer.mapped != nullptr && (buffer.mapped_is_host_cached || bytes <= LARGEST_UNCACHED_READ_BYTES)) {
        copyBytes(data, buffer.mapped, bytes);
        return;
    }
    // Otherwise the device copies the bytes to a staging buffer in cached host memory, kept for later downloads
    Impl &v = *impl;
    VulkanBuffer &staging = v.download_staging;
    if (staging.byte_size < bytes) {
        staging.release();
        staging.device = this;
        VkBufferCreateInfo buffer_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        buffer_info.size = bytes;
        buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(v.vkCreateBuffer(v.device, &buffer_info, nullptr, &staging.buffer), "vkCreateBuffer (download staging)");
        VkMemoryRequirements requirements;
        v.vkGetBufferMemoryRequirements(v.device, staging.buffer, &requirements);
        // Coherent memory needs no invalidation before it is read; cached where the device offers that, since uncached host memory is
        // several times slower to read
        uint32_t type = v.memoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (type == UINT32_MAX) {
            type = v.memoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        }
        if (type == UINT32_MAX) {
            helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice::download): The GPU '" + v.info.name + "' has no host-visible memory for staging copies.");
        }
        VkMemoryAllocateInfo allocate_info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocate_info.allocationSize = requirements.size;
        allocate_info.memoryTypeIndex = type;
        check(v.vkAllocateMemory(v.device, &allocate_info, nullptr, &staging.memory), ("vkAllocateMemory of " + std::to_string(bytes) + " bytes (download staging)").c_str());
        check(v.vkBindBufferMemory(v.device, staging.buffer, staging.memory, 0), "vkBindBufferMemory (download staging)");
        check(v.vkMapMemory(v.device, staging.memory, 0, VK_WHOLE_SIZE, 0, &staging.mapped), "vkMapMemory (download staging)");
        staging.byte_size = bytes; // last, so that a failure above leaves a staging buffer that the next download replaces
    }
    submitAndWait([&](VkCommandBuffer command_buffer) {
        const VkBufferCopy region{0, 0, bytes};
        v.vkCmdCopyBuffer(command_buffer, buffer.buffer, staging.buffer, 1, &region);
    });
    copyBytes(data, staging.mapped, bytes);
}

// ----------------------------------------------------------------------------------------------------------------------------------------
// Pipelines

VulkanComputePipeline::~VulkanComputePipeline() {
    if (device != nullptr) {
        device->destroyPipeline(*this);
    }
}

void VulkanDevice::destroyPipeline(VulkanComputePipeline &pipeline) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    Impl &v = *impl;
    if (pipeline.descriptor_pool != VK_NULL_HANDLE) {
        v.vkDestroyDescriptorPool(v.device, pipeline.descriptor_pool, nullptr);
    }
    if (pipeline.pipeline != VK_NULL_HANDLE) {
        v.vkDestroyPipeline(v.device, pipeline.pipeline, nullptr);
    }
    if (pipeline.pipeline_layout != VK_NULL_HANDLE) {
        v.vkDestroyPipelineLayout(v.device, pipeline.pipeline_layout, nullptr);
    }
    if (pipeline.set_layout != VK_NULL_HANDLE) {
        v.vkDestroyDescriptorSetLayout(v.device, pipeline.set_layout, nullptr);
    }
    pipeline.device = nullptr;
}

std::unique_ptr<VulkanComputePipeline> VulkanDevice::createPipeline(const std::string &shader_name, uint32_t storage_buffer_count, uint32_t push_constant_bytes, uint32_t local_size_x, bool binds_acceleration_structure) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    Impl &v = *impl;
    if (binds_acceleration_structure && !v.info.ray_query) {
        helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice::createPipeline): Shader '" + shader_name + "' traces rays with the device's ray-tracing hardware, which cannot be used: " + v.info.ray_query_unavailable_reason + ".");
    }
    if (storage_buffer_count == 0 || storage_buffer_count > v.info.max_storage_buffers_per_stage) {
        helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice::createPipeline): Shader '" + shader_name + "' binds " + std::to_string(storage_buffer_count) + " storage buffers; the GPU '" + v.info.name + "' allows 1 to " +
                             std::to_string(v.info.max_storage_buffers_per_stage) + ".");
    }
    const std::vector<uint32_t> &code = embeddedShader(shader_name);

    auto pipeline = std::make_unique<VulkanComputePipeline>();
    pipeline->device = this;
    pipeline->storage_buffer_count = storage_buffer_count;
    pipeline->binds_acceleration_structure = binds_acceleration_structure;
    pipeline->push_constant_bytes = push_constant_bytes;
    pipeline->local_size_x = local_size_x;

    std::vector<VkDescriptorSetLayoutBinding> bindings(storage_buffer_count);
    for (uint32_t binding = 0; binding < storage_buffer_count; binding++) {
        bindings[binding] = {binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    if (binds_acceleration_structure) {
        bindings.push_back({storage_buffer_count, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    }
    VkDescriptorSetLayoutCreateInfo set_layout_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    set_layout_info.bindingCount = uint32_t(bindings.size());
    set_layout_info.pBindings = bindings.data();
    check(v.vkCreateDescriptorSetLayout(v.device, &set_layout_info, nullptr, &pipeline->set_layout), "vkCreateDescriptorSetLayout");

    const VkPushConstantRange push_range{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_constant_bytes};
    VkPipelineLayoutCreateInfo pipeline_layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipeline_layout_info.setLayoutCount = 1;
    pipeline_layout_info.pSetLayouts = &pipeline->set_layout;
    pipeline_layout_info.pushConstantRangeCount = (push_constant_bytes > 0) ? 1 : 0;
    pipeline_layout_info.pPushConstantRanges = &push_range;
    check(v.vkCreatePipelineLayout(v.device, &pipeline_layout_info, nullptr, &pipeline->pipeline_layout), "vkCreatePipelineLayout");

    VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    module_info.codeSize = code.size() * sizeof(uint32_t);
    module_info.pCode = code.data();
    VkShaderModule shader_module = VK_NULL_HANDLE;
    check(v.vkCreateShaderModule(v.device, &module_info, nullptr, &shader_module), ("vkCreateShaderModule for '" + shader_name + "'").c_str());
    VkComputePipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipeline_info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline_info.stage.module = shader_module;
    pipeline_info.stage.pName = "main";
    pipeline_info.layout = pipeline->pipeline_layout;
    const VkResult pipeline_result = v.vkCreateComputePipelines(v.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline->pipeline);
    v.vkDestroyShaderModule(v.device, shader_module, nullptr);
    check(pipeline_result, ("vkCreateComputePipelines for '" + shader_name + "'").c_str());

    const VkDescriptorPoolSize pool_sizes[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, storage_buffer_count}, {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1}};
    VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_info.maxSets = 1;
    pool_info.poolSizeCount = binds_acceleration_structure ? 2 : 1;
    pool_info.pPoolSizes = pool_sizes;
    check(v.vkCreateDescriptorPool(v.device, &pool_info, nullptr, &pipeline->descriptor_pool), "vkCreateDescriptorPool");
    VkDescriptorSetAllocateInfo set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    set_info.descriptorPool = pipeline->descriptor_pool;
    set_info.descriptorSetCount = 1;
    set_info.pSetLayouts = &pipeline->set_layout;
    check(v.vkAllocateDescriptorSets(v.device, &set_info, &pipeline->descriptor_set), "vkAllocateDescriptorSets");
    return pipeline;
}

double VulkanDevice::dispatch(VulkanComputePipeline &pipeline, const std::vector<const VulkanBuffer *> &buffers, const void *push_constants, size_t invocation_count, const VulkanAccelerationStructure *acceleration_structure) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    Impl &v = *impl;
    if (pipeline.device != this) {
        helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice::dispatch): The pipeline belongs to another device.");
    }
    if (buffers.size() != pipeline.storage_buffer_count) {
        helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice::dispatch): The pipeline binds " + std::to_string(pipeline.storage_buffer_count) + " buffers, but " + std::to_string(buffers.size()) + " were given.");
    }
    if (pipeline.push_constant_bytes > 0 && push_constants == nullptr) {
        helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice::dispatch): The pipeline has push constants, but none were given.");
    }
    if (pipeline.binds_acceleration_structure != (acceleration_structure != nullptr)) {
        helios_runtime_error(std::string("ERROR (pathtracer_gpu::VulkanDevice::dispatch): The pipeline ") +
                             (pipeline.binds_acceleration_structure ? "binds an acceleration structure, but none was given." : "binds no acceleration structure, but one was given."));
    }
    if (acceleration_structure != nullptr && (acceleration_structure->device != this || acceleration_structure->top == VK_NULL_HANDLE)) {
        helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice::dispatch): The acceleration structure was not built, or belongs to another device.");
    }
    if (invocation_count == 0) {
        return 0.0;
    }
    const size_t group_count = (invocation_count + pipeline.local_size_x - 1) / pipeline.local_size_x;
    if (group_count > v.info.max_workgroup_count_x) {
        helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice::dispatch): " + std::to_string(invocation_count) + " invocations need " + std::to_string(group_count) + " workgroups, more than the " + std::to_string(v.info.max_workgroup_count_x) +
                             " one dispatch of the GPU '" + v.info.name + "' allows; split the work.");
    }

    // The descriptor set is not in use: every submission is waited for
    std::vector<VkDescriptorBufferInfo> buffer_infos(buffers.size());
    std::vector<VkWriteDescriptorSet> writes(buffers.size());
    for (size_t binding = 0; binding < buffers.size(); binding++) {
        if (buffers[binding] == nullptr || buffers[binding]->device != this) {
            helios_runtime_error("ERROR (pathtracer_gpu::VulkanDevice::dispatch): The buffer for binding " + std::to_string(binding) + " is missing or belongs to another device.");
        }
        buffer_infos[binding] = {buffers[binding]->buffer, 0, VK_WHOLE_SIZE};
        writes[binding] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[binding].dstSet = pipeline.descriptor_set;
        writes[binding].dstBinding = uint32_t(binding);
        writes[binding].descriptorCount = 1;
        writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[binding].pBufferInfo = &buffer_infos[binding];
    }
    VkWriteDescriptorSetAccelerationStructureKHR structure_write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
    if (acceleration_structure != nullptr) {
        structure_write.accelerationStructureCount = 1;
        structure_write.pAccelerationStructures = &acceleration_structure->top;
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.pNext = &structure_write;
        write.dstSet = pipeline.descriptor_set;
        write.dstBinding = pipeline.storage_buffer_count;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        writes.push_back(write);
    }
    v.vkUpdateDescriptorSets(v.device, uint32_t(writes.size()), writes.data(), 0, nullptr);

    const auto start = std::chrono::steady_clock::now();
    submitAndWait([&](VkCommandBuffer command_buffer) {
        v.vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline);
        v.vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline_layout, 0, 1, &pipeline.descriptor_set, 0, nullptr);
        if (pipeline.push_constant_bytes > 0) {
            v.vkCmdPushConstants(command_buffer, pipeline.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pipeline.push_constant_bytes, push_constants);
        }
        v.vkCmdDispatch(command_buffer, uint32_t(group_count), 1, 1);
    });
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

bool helios::pathtracer_gpu::useHardwareTraversal(PathTracerTraversal traversal, const VulkanDeviceInfo &info) {
    if (traversal == PathTracerTraversal::SOFTWARE) {
        return false;
    }
    if (traversal == PathTracerTraversal::HARDWARE && !info.ray_query) {
        helios_runtime_error("ERROR (pathtracer_gpu): Tracing rays with the GPU's ray-tracing hardware was asked for, but it cannot be used: " + info.ray_query_unavailable_reason + ".");
    }
    return info.ray_query;
}

// ----------------------------------------------------------------------------------------------------------------------------------------
// Embedded shaders

const std::vector<uint32_t> &helios::pathtracer_gpu::embeddedShader(const std::string &name) {
    static std::mutex shader_mutex;
    static std::map<std::string, std::vector<uint32_t>> shaders;
    std::lock_guard<std::mutex> lock(shader_mutex);
    if (shaders.empty()) {
        for (size_t index = 0; index < embedded_shader_count; index++) {
            const EmbeddedShaderWords &shader = embedded_shader_table[index];
            shaders[shader.name] = std::vector<uint32_t>(shader.words, shader.words + shader.word_count);
        }
    }
    const auto found = shaders.find(name);
    if (found == shaders.end()) {
        helios_runtime_error("ERROR (pathtracer_gpu::embeddedShader): No shader named '" + name + "' is embedded in the Visualizer library.");
    }
    return found->second;
}
