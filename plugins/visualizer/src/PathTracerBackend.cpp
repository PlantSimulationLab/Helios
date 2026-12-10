/** \file "PathTracerBackend.cpp" Factory of the path tracer's render backends.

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

#include "PathTracer.h"
#include "gpu/PathTracerGPU.h"

using namespace helios;

std::unique_ptr<PathTracerBackend> PathTracerBackend::create(Context *context, PathTracerDevice device, PathTracerTraversal traversal) {
    switch (device) {
        case PathTracerDevice::AUTO: {
            // A usable Vulkan GPU, otherwise the CPU (on a machine that must test its GPU, falling back is a failure)
            const pathtracer_gpu::VulkanAvailability vulkan = pathtracer_gpu::probeVulkan();
            if (vulkan.available) {
                return pathtracer_gpu::createVulkanBackend(context, traversal);
            }
            pathtracer_gpu::requireVulkanOrFail("The path tracer's automatic device choice found no usable Vulkan GPU and would render on the CPU: " + vulkan.reason);
            return std::make_unique<PathTracer>(context);
        }
        case PathTracerDevice::CPU:
            return std::make_unique<PathTracer>(context);
        case PathTracerDevice::VULKAN:
            return pathtracer_gpu::createVulkanBackend(context, traversal);
    }
    helios_runtime_error("ERROR (PathTracerBackend::create): Unknown path tracer device " + std::to_string(int(device)) + ".");
    return nullptr;
}
