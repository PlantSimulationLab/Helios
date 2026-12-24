/** \file "OptiX8Backend.cpp" OptiX 8.1 ray tracing backend implementation.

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

#include "OptiX8Backend.h"

// OptiX function table definition (must be in exactly one .cpp)
#include <optix_function_table_definition.h>

#include "Context.h"

#include <algorithm>
#include <cfloat>
#include <fstream>

namespace helios {

// ---------------------------------------------------------------------------
// Construction / destruction
// ---------------------------------------------------------------------------

//! Lowest major compute capability of a GPU that can run the device code, which needs double-precision atomic addition (6 = Pascal)
static constexpr int MIN_COMPUTE_CAPABILITY_MAJOR = 6;

OptiX8Backend::OptiX8Backend() = default;

bool OptiX8Backend::probe() noexcept {
    // Cached process-wide so repeated availability checks do not re-enter the driver.
    // See VulkanComputeBackend::probe() for the rationale and the latching trade-off.
    static const bool probe_result = []() noexcept -> bool {
        if (gpuBackendsDisabledByEnvironment()) {
            return false;
        }
        try {
            int device_count = 0;
            cudaError_t rc = cudaGetDeviceCount(&device_count);
            if (rc != cudaSuccess || device_count == 0) {
                return false;
            }
            int device = 0;
            int compute_capability_major = 0;
            if (cudaGetDevice(&device) != cudaSuccess || cudaDeviceGetAttribute(&compute_capability_major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
                compute_capability_major < MIN_COMPUTE_CAPABILITY_MAJOR) {
                return false;
            }
            OptixResult optix_rc = optixInit();
            return (optix_rc == OPTIX_SUCCESS);
        } catch (...) {
            return false;
        }
    }();
    return probe_result;
}

OptiX8Backend::~OptiX8Backend() {
    if (is_initialized) {
        shutdown();
    }
}

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

void OptiX8Backend::initialize() {
    // Initialize CUDA
    CUDA_CHECK(cudaFree(nullptr)); // Force CUDA context initialization

    int device = 0;
    int compute_capability_major = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&compute_capability_major, cudaDevAttrComputeCapabilityMajor, device));
    if (compute_capability_major < MIN_COMPUTE_CAPABILITY_MAJOR) {
        helios_runtime_error("ERROR (OptiX8Backend::initialize): The GPU has compute capability " + std::to_string(compute_capability_major) + ".x, but the OptiX backends need " + std::to_string(MIN_COMPUTE_CAPABILITY_MAJOR) +
                             ".0 (Pascal) or higher. Use the Vulkan backend on this GPU (build with -DFORCE_VULKAN_BACKEND=ON), or select a newer GPU with the environment variable CUDA_VISIBLE_DEVICES.");
    }

    // Create CUDA stream
    CUDA_CHECK(cudaStreamCreate(&cuda_stream));

    // Initialize OptiX function table from the loaded driver
    OPTIX_CHECK(optixInit());

    // Create OptiX device context
    CUcontext cuda_context = nullptr; // use current context
    OptixDeviceContextOptions ctx_options = {};
    ctx_options.logCallbackFunction = [](unsigned int level, const char *tag, const char *message, void *) {
        if (level <= 2) {
            std::cerr << "[OptiX][" << tag << "] " << message << "\n";
        }
    };
    ctx_options.logCallbackLevel = 2;
    OPTIX_CHECK(optixDeviceContextCreate(cuda_context, &ctx_options, &optix_context));

    // Load device code (PTX or OptixIR) and compile module
    const std::string device_code_path = findDeviceCodeFile();
    std::ifstream file(device_code_path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        helios_runtime_error("ERROR (OptiX8Backend::initialize): Could not open device code file: " + device_code_path);
    }
    const std::streamsize file_size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<char> device_code(file_size);
    if (!file.read(device_code.data(), file_size)) {
        helios_runtime_error("ERROR (OptiX8Backend::initialize): Could not read device code file: " + device_code_path);
    }

    OptixModuleCompileOptions module_options = {};
    module_options.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
#ifndef NDEBUG
    module_options.optLevel   = OPTIX_COMPILE_OPTIMIZATION_LEVEL_0;
    module_options.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_FULL;
#else
    module_options.optLevel   = OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;
    module_options.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
#endif

    OptixPipelineCompileOptions pipeline_options = {};
    pipeline_options.usesMotionBlur                   = 0;
    pipeline_options.traversableGraphFlags            = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    pipeline_options.numPayloadValues                 = 2;   // two uint32 for pointer-in-registers
    pipeline_options.numAttributeValues               = 4;   // UUID + face, plus the two surface parameters the camera program interpolates a per-vertex quantity with
    pipeline_options.exceptionFlags                   = OPTIX_EXCEPTION_FLAG_NONE;
    pipeline_options.pipelineLaunchParamsVariableName = "params";
    pipeline_options.usesPrimitiveTypeFlags           = OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;

    char log[4096];
    size_t log_size = sizeof(log);

    OPTIX_CHECK(optixModuleCreate(
        optix_context,
        &module_options,
        &pipeline_options,
        device_code.data(),
        static_cast<size_t>(file_size),
        log, &log_size,
        &optix_module));

    // ---- Create program groups ----
    OptixProgramGroupOptions pg_options = {};

    // Raygen programs
    auto createRaygen = [&](const char *entry, OptixProgramGroup &pg) {
        OptixProgramGroupDesc desc = {};
        desc.kind                     = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        desc.raygen.module            = optix_module;
        desc.raygen.entryFunctionName = entry;
        log_size = sizeof(log);
        OPTIX_CHECK(optixProgramGroupCreate(optix_context, &desc, 1, &pg_options, log, &log_size, &pg));
        (void)log_size;
    };

    createRaygen("__raygen__direct",       pg_raygen_direct);
    createRaygen("__raygen__diffuse",      pg_raygen_diffuse);
    createRaygen("__raygen__camera",       pg_raygen_camera);
    createRaygen("__raygen__pixel_label",  pg_raygen_pixel_label);
    createRaygen("__raygen__direct_dual",  pg_raygen_direct_dual);  // with a background radiation field (see PerRayDataDual)
    createRaygen("__raygen__diffuse_dual", pg_raygen_diffuse_dual);
    createRaygen("__raygen__narrow",       pg_raygen_narrow);       // copies a double-precision buffer to single precision (see copyDoubleToFloat())

    // Miss programs
    auto createMiss = [&](const char *entry, OptixProgramGroup &pg) {
        OptixProgramGroupDesc desc = {};
        desc.kind                    = OPTIX_PROGRAM_GROUP_KIND_MISS;
        desc.miss.module             = optix_module;
        desc.miss.entryFunctionName  = entry;
        log_size = sizeof(log);
        OPTIX_CHECK(optixProgramGroupCreate(optix_context, &desc, 1, &pg_options, log, &log_size, &pg));
        (void)log_size;
    };

    createMiss("__miss__direct",       pg_miss_direct);
    createMiss("__miss__diffuse",      pg_miss_diffuse);
    createMiss("__miss__camera",       pg_miss_camera);
    createMiss("__miss__pixel_label",  pg_miss_pixel_label);
    createMiss("__miss__camera_shadow", pg_miss_camera_shadow); // a camera's shadow ray toward a source, traced with the direct hit group
    createMiss("__miss__direct_dual",  pg_miss_direct_dual);    // with a background radiation field (see DUAL_FIELD_SBT_OFFSET)
    createMiss("__miss__diffuse_dual", pg_miss_diffuse_dual);

    // Hit groups: one per ray type, and one more for each of the direct and diffuse ray types in a scene with a background radiation field (6 total; see DUAL_FIELD_SBT_OFFSET). All geometry uses __intersection__patch,
    // which dispatches internally on primitive type. With a single GAS and numSbtRecords=1,
    // the SBT hit record index = sbt_offset from optixTrace (stride=0 for all ray types).

    // ah_entry may be nullptr (no any-hit). The any-hit programs implement translucent-cover
    // (glass/plastic) pass-through with attenuation for the direct and diffuse ray types.
    auto createHitGroup = [&](const char *ch_entry, const char *is_entry, const char *ah_entry, OptixProgramGroup &pg) {
        OptixProgramGroupDesc desc = {};
        desc.kind                                   = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        desc.hitgroup.moduleCH                      = optix_module;
        desc.hitgroup.entryFunctionNameCH           = ch_entry;
        desc.hitgroup.moduleIS                      = optix_module;
        desc.hitgroup.entryFunctionNameIS           = is_entry;
        desc.hitgroup.moduleAH                      = ah_entry ? optix_module : nullptr;
        desc.hitgroup.entryFunctionNameAH           = ah_entry;
        log_size = sizeof(log);
        OPTIX_CHECK(optixProgramGroupCreate(optix_context, &desc, 1, &pg_options, log, &log_size, &pg));
        (void)log_size;
    };

    createHitGroup("__closesthit__direct",       "__intersection__patch", "__anyhit__direct",  pg_hit_direct);
    createHitGroup("__closesthit__diffuse",      "__intersection__patch", "__anyhit__diffuse", pg_hit_diffuse);
    createHitGroup("__closesthit__camera",       "__intersection__patch", nullptr,             pg_hit_camera);
    createHitGroup("__closesthit__pixel_label",  "__intersection__patch", nullptr,             pg_hit_pixel_label);
    // With a background radiation field (see DUAL_FIELD_SBT_OFFSET). A direct ray that hits anything but a periodic face is blocked in both fields.
    createHitGroup("__closesthit__direct",       "__intersection__patch", "__anyhit__direct_dual",  pg_hit_direct_dual);
    createHitGroup("__closesthit__diffuse_dual", "__intersection__patch", "__anyhit__diffuse_dual", pg_hit_diffuse_dual);

    // ---- Create pipeline ----
    OptixProgramGroup all_groups[] = {
        pg_raygen_direct, pg_raygen_diffuse, pg_raygen_camera, pg_raygen_pixel_label,
        pg_miss_direct,   pg_miss_diffuse,   pg_miss_camera,   pg_miss_pixel_label, pg_miss_camera_shadow,
        pg_hit_direct,    pg_hit_diffuse,    pg_hit_camera,    pg_hit_pixel_label,
        pg_raygen_direct_dual, pg_raygen_diffuse_dual, pg_miss_direct_dual, pg_miss_diffuse_dual, pg_hit_direct_dual, pg_hit_diffuse_dual,
        pg_raygen_narrow
    };

    OptixPipelineLinkOptions link_options = {};
    link_options.maxTraceDepth = 2; // the camera's closest-hit traces shadow rays toward the sources

    log_size = sizeof(log);
    OPTIX_CHECK(optixPipelineCreate(
        optix_context,
        &pipeline_options,
        &link_options,
        all_groups,
        sizeof(all_groups) / sizeof(all_groups[0]),
        log, &log_size,
        &optix_pipeline));

    // Set pipeline stack sizes using OptiX utilities
    OptixStackSizes stack_sizes = {};
    for (auto &pg : all_groups) {
        OPTIX_CHECK(optixUtilAccumulateStackSizes(pg, &stack_sizes, optix_pipeline));
    }
    uint32_t max_trace_depth = 2;
    uint32_t direct_callable_stack_size_from_traversal = 0;
    uint32_t direct_callable_stack_size_from_state     = 0;
    uint32_t continuation_stack_size                   = 0;
    OPTIX_CHECK(optixUtilComputeStackSizes(
        &stack_sizes,
        max_trace_depth,
        0, // maxCCDepth (no continuation callables)
        0, // maxDCDepth (no direct callables)
        &direct_callable_stack_size_from_traversal,
        &direct_callable_stack_size_from_state,
        &continuation_stack_size));
    OPTIX_CHECK(optixPipelineSetStackSize(
        optix_pipeline,
        direct_callable_stack_size_from_traversal,
        direct_callable_stack_size_from_state,
        continuation_stack_size,
        1 /* maxTraversableGraphDepth */));

    // Allocate device-side launch params buffer
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_params), sizeof(OptiX8LaunchParams)));
    memset(&h_params, 0, sizeof(h_params));

    is_initialized = true;
}

void OptiX8Backend::shutdown() {
    if (!is_initialized) {
        return;
    }

    // Synchronize before cleanup
    if (cuda_stream) {
        cudaStreamSynchronize(cuda_stream);
    }

    // Free device buffers
    freeGeometryBuffers();
    freeMaterialBuffers();

    auto freePtr = [](CUdeviceptr &ptr) {
        if (ptr) { cudaFree(reinterpret_cast<void *>(ptr)); ptr = 0; }
    };

    freePtr(d_radiation_in);
    freePtr(d_radiation_in_top);
    freePtr(d_radiation_out_top);
    freePtr(d_radiation_out_bottom);
    freePtr(d_smoothing_vertex_indices);
    freePtr(d_vertex_radiation_out_top);
    freePtr(d_vertex_radiation_out_bottom);
    freePtr(d_vertex_normals);
    freePtr(d_vertex_normal_map_moments);
    freePtr(d_scatter_buff_top);
    freePtr(d_scatter_buff_bottom);
    freePtr(d_forward_scatter);
    freePtr(d_narrow_staging);
    narrow_staging_count = 0;
    freePtr(d_radiation_in_camera);
    freePtr(d_scatter_buff_top_cam);
    freePtr(d_scatter_buff_bottom_cam);
    freePtr(d_white_reference_top_cam);
    freePtr(d_white_reference_bottom_cam);
    freePtr(d_radiation_specular);
    freePtr(d_camera_pixel_label);
    freePtr(d_camera_pixel_depth);
    freePtr(d_abandoned_ray_count);
    freePtr(d_source_positions);
    freePtr(d_source_rotations);
    freePtr(d_source_widths);
    freePtr(d_source_types);
    freePtr(d_source_fluxes);
    freePtr(d_source_fluxes_cam);
    freePtr(d_diffuse_flux);
    freePtr(d_diffuse_extinction);
    freePtr(d_diffuse_peak_dir);
    freePtr(d_diffuse_dist_norm);
    freePtr(d_sky_radiance_params);
    freePtr(d_camera_sky_radiance);
    freePtr(d_solar_disk_radiance);
    freePtr(d_camera_diffuse_flux);
    freePtr(d_band_emission_flag);
    freePtr(d_band_launch_flag);
    freePtr(d_mask_data);
    freePtr(d_mask_sizes);
    freePtr(d_mask_IDs);
    freePtr(d_uv_data);
    freePtr(d_uv_IDs);
    freePtr(d_params);

    // Free SBT device memory
    if (d_raygen_records)   { cudaFree(reinterpret_cast<void *>(d_raygen_records));   d_raygen_records   = 0; }
    if (d_miss_records)     { cudaFree(reinterpret_cast<void *>(d_miss_records));     d_miss_records     = 0; }
    if (d_hitgroup_records) { cudaFree(reinterpret_cast<void *>(d_hitgroup_records)); d_hitgroup_records = 0; }

    // Free GAS
    if (d_gas_output) { cudaFree(reinterpret_cast<void *>(d_gas_output)); d_gas_output = 0; }

    // Destroy program groups
    auto destroyPG = [](OptixProgramGroup &pg) {
        if (pg) { optixProgramGroupDestroy(pg); pg = nullptr; }
    };
    destroyPG(pg_raygen_direct); destroyPG(pg_raygen_diffuse);
    destroyPG(pg_raygen_camera); destroyPG(pg_raygen_pixel_label);
    destroyPG(pg_miss_direct);   destroyPG(pg_miss_diffuse);
    destroyPG(pg_miss_camera);   destroyPG(pg_miss_pixel_label);
    destroyPG(pg_miss_camera_shadow);
    destroyPG(pg_hit_direct);    destroyPG(pg_hit_diffuse);
    destroyPG(pg_hit_camera);    destroyPG(pg_hit_pixel_label);
    destroyPG(pg_raygen_direct_dual); destroyPG(pg_raygen_diffuse_dual);
    destroyPG(pg_raygen_narrow);
    destroyPG(pg_miss_direct_dual); destroyPG(pg_miss_diffuse_dual);
    destroyPG(pg_hit_direct_dual);  destroyPG(pg_hit_diffuse_dual);

    if (optix_pipeline) { optixPipelineDestroy(optix_pipeline); optix_pipeline = nullptr; }
    if (optix_module)   { optixModuleDestroy(optix_module);     optix_module   = nullptr; }
    if (optix_context)  { optixDeviceContextDestroy(optix_context); optix_context = nullptr; }
    if (cuda_stream)    { cudaStreamDestroy(cuda_stream); cuda_stream = nullptr; }

    is_initialized = false;
}

// ---------------------------------------------------------------------------
// Geometry management
// ---------------------------------------------------------------------------

void OptiX8Backend::updateGeometry(const RayTracingGeometry &geometry) {
    validateGeometryBeforeUpload(geometry);

    // Validate that all primitive types are supported by the OptiX 8.1 backend.
    // Supported: patch (0), triangle (1), tile (3) and periodic-boundary bbox (5). Disk (2) is not yet implemented.
    if (geometry.disk_count > 0) {
        helios_runtime_error("ERROR (OptiX8Backend::updateGeometry): Scene contains disk primitives, "
                             "which are not yet supported by the OptiX 8.1 backend.");
    }

    freeGeometryBuffers();

    auto upload = [this](CUdeviceptr &d_ptr, const void *src, size_t bytes) {
        if (bytes > 0 && src) {
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_ptr), bytes));
            CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_ptr), src, bytes, cudaMemcpyHostToDevice));
        }
    };

    upload(d_transform_matrix,      geometry.transform_matrices.data(),  geometry.transform_matrices.size()  * sizeof(float));
    upload(d_primitive_type,        geometry.primitive_types.data(),      geometry.primitive_types.size()      * sizeof(uint32_t));
    upload(d_primitive_positions,   geometry.primitive_positions.data(),  geometry.primitive_positions.size()  * sizeof(uint32_t));
    upload(d_primitive_uuid_arr,    geometry.primitive_UUIDs.data(),      geometry.primitive_UUIDs.size()      * sizeof(uint32_t));
    upload(d_primitiveID,           geometry.primitive_UUIDs.data(),      geometry.primitive_UUIDs.size()        * sizeof(uint32_t));
    upload(d_twosided_flag,         geometry.twosided_flags.data(),       geometry.twosided_flags.size()       * sizeof(char));
    upload(d_smoothing_vertex_indices, geometry.smoothing_vertex_indices.data(), geometry.smoothing_vertex_indices.size() * sizeof(int32_t));

    // object_subdivisions: vector<helios::int2> → flat int32 array (2 ints per prim)
    if (!geometry.object_subdivisions.empty()) {
        const size_t bytes = geometry.object_subdivisions.size() * sizeof(helios::int2);
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_object_subdivisions), bytes));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_object_subdivisions),
                              geometry.object_subdivisions.data(), bytes, cudaMemcpyHostToDevice));
    }

    upload(d_periodic_excluded, geometry.periodic_excluded.data(), geometry.periodic_excluded.size() * sizeof(uint8_t));
    if (geometry.bbox_count > 0) {
        upload(d_bbox_vertices, geometry.bboxes.vertices.data(),
               geometry.bboxes.vertices.size() * sizeof(helios::vec3));
    }

    // Extend primitive_type and primitive_uuid arrays to include bbox entries (type=5).
    // OptiX AABB indices are global: indices [0, Nprims) are real primitives,
    // indices [Nprims, Nprims+Nbboxes) are bbox faces.  The intersection dispatch
    // program reads params.primitive_type[optixGetPrimitiveIndex()] and needs
    // type-5 entries at those positions.
    if (geometry.bbox_count > 0) {
        const size_t Nprims  = geometry.primitive_count;
        const size_t Nbboxes = geometry.bbox_count;

        freeCUdeviceptr(d_primitive_type);
        std::vector<uint32_t> ext_types(geometry.primitive_types);
        ext_types.resize(Nprims + Nbboxes, 5u);
        upload(d_primitive_type, ext_types.data(), ext_types.size() * sizeof(uint32_t));

        freeCUdeviceptr(d_primitive_uuid_arr);
        std::vector<uint32_t> ext_uuids(geometry.primitive_UUIDs);
        ext_uuids.insert(ext_uuids.end(),
                         geometry.bboxes.UUIDs.begin(), geometry.bboxes.UUIDs.end());
        upload(d_primitive_uuid_arr, ext_uuids.data(), ext_uuids.size() * sizeof(uint32_t));
    }

    // ---- Texture mask and UV data ----
    {
        // Compute per-mask offsets (cumulative start index into mask_data)
        std::vector<uint32_t> mask_offsets;
        uint32_t cumulative = 0;
        for (const auto &sz : geometry.mask_sizes) {
            mask_offsets.push_back(cumulative);
            cumulative += static_cast<uint32_t>(sz.x) * static_cast<uint32_t>(sz.y);
        }

        // Convert vector<bool> to flat uint8 array (1=opaque, 0=transparent)
        std::vector<uint8_t> mask_data_u8(cumulative);
        for (uint32_t i = 0; i < cumulative; ++i) {
            mask_data_u8[i] = geometry.mask_data[i] ? 1u : 0u;
        }

        // Reformat UV data to flat [Nprims * 4] array (4 UV vertices per primitive).
        // uv_IDs[p] >= 0 flags whether primitive p has custom UV data; all textured
        // primitives store exactly 4 UV vertices in uv_data (triangles are padded).
        // The device reads uv_data only for primitives with uv_IDs >= 0, so without any it is a placeholder of one primitive's four entries rather than 32 bytes per primitive.
        const size_t Np = geometry.primitive_count;
        const bool any_uv = std::any_of(geometry.uv_IDs.begin(), geometry.uv_IDs.end(), [](int32_t id) { return id >= 0; });
        std::vector<helios::vec2> uv_flat((any_uv ? Np : 1) * 4, helios::make_vec2(0.f, 0.f));
        size_t uv_read = 0;
        for (size_t p = 0; p < Np && any_uv; ++p) {
            if (!geometry.uv_IDs.empty() && geometry.uv_IDs[p] >= 0) {
                for (int v = 0; v < 4 && uv_read < geometry.uv_data.size(); ++v) {
                    uv_flat[p * 4 + v] = geometry.uv_data[uv_read++];
                }
            }
        }

        freeCUdeviceptr(d_mask_data);
        freeCUdeviceptr(d_mask_offsets);
        freeCUdeviceptr(d_mask_sizes);
        freeCUdeviceptr(d_mask_IDs);
        freeCUdeviceptr(d_uv_data);
        freeCUdeviceptr(d_uv_IDs);

        upload(d_mask_data,    mask_data_u8.data(),                 mask_data_u8.size()  * sizeof(uint8_t));
        upload(d_mask_offsets, mask_offsets.data(),                 mask_offsets.size()  * sizeof(uint32_t));
        upload(d_mask_sizes,   geometry.mask_sizes.data(),          geometry.mask_sizes.size()  * sizeof(helios::int2));
        upload(d_mask_IDs,     geometry.mask_IDs.data(),            geometry.mask_IDs.size()    * sizeof(int32_t));
        upload(d_uv_data,      uv_flat.data(),                      uv_flat.size()       * sizeof(helios::vec2));
        upload(d_uv_IDs,       geometry.uv_IDs.data(),              geometry.uv_IDs.size()      * sizeof(int32_t));
    }

    // ---- Spectral texture class maps ----
    {
        std::vector<uint32_t> class_map_offsets;
        uint32_t cumulative = 0;
        for (const auto &sz : geometry.class_map_sizes) {
            class_map_offsets.push_back(cumulative);
            cumulative += static_cast<uint32_t>(sz.x) * static_cast<uint32_t>(sz.y);
        }
        freeCUdeviceptr(d_class_map_data);
        freeCUdeviceptr(d_class_map_offsets);
        freeCUdeviceptr(d_class_map_sizes);
        freeCUdeviceptr(d_class_map_IDs);
        upload(d_class_map_data,    geometry.class_map_data.data(),  geometry.class_map_data.size()  * sizeof(uint16_t));
        upload(d_class_map_offsets, class_map_offsets.data(),        class_map_offsets.size()        * sizeof(uint32_t));
        upload(d_class_map_sizes,   geometry.class_map_sizes.data(), geometry.class_map_sizes.size() * sizeof(helios::int2));
        upload(d_class_map_IDs,     geometry.class_map_IDs.data(),   geometry.class_map_IDs.size()   * sizeof(int32_t));
    }

    // ---- Normal maps: one packed buffer, absent (nullptr) when no primitive has a map so that the device programs skip them ----
    {
        freeCUdeviceptr(d_normal_maps);
        const std::vector<uint32_t> packed_normal_maps = helios::packNormalMaps(geometry);
        if (packed_normal_maps.at(0) != 0u) {
            upload(d_normal_maps, packed_normal_maps.data(), packed_normal_maps.size() * sizeof(uint32_t));
        }
        freeCUdeviceptr(d_normal_map_slots);
        freeCUdeviceptr(d_normal_map_moments);
        normal_map_slot_count = geometry.normal_map_slot_count;
        if (normal_map_slot_count > 0) {
            upload(d_normal_map_slots, geometry.normal_map_slots.data(), geometry.normal_map_slots.size() * sizeof(uint32_t));
        }
    }

    // Update h_params device pointers
    const uint32_t Nprims = static_cast<uint32_t>(geometry.primitive_count);
    h_params.transform_matrix         = reinterpret_cast<float *>(d_transform_matrix);
    h_params.primitive_type           = reinterpret_cast<uint32_t *>(d_primitive_type);
    h_params.primitive_positions      = reinterpret_cast<uint32_t *>(d_primitive_positions);
    h_params.primitive_uuid           = reinterpret_cast<uint32_t *>(d_primitive_uuid_arr);
    h_params.primitiveID              = reinterpret_cast<uint32_t *>(d_primitiveID);
    h_params.object_subdivisions      = reinterpret_cast<int32_t *>(d_object_subdivisions);
    h_params.twosided_flag            = reinterpret_cast<int8_t *>(d_twosided_flag);
    h_params.smoothing_vertex_indices = reinterpret_cast<int32_t *>(d_smoothing_vertex_indices);
    if (geometry.smoothing_vertex_indices.empty()) {
        // Camera flux smoothing is off for this geometry. Clear any vertex flux left over from a previous build so that the camera program cannot read a buffer describing geometry that no longer exists.
        freeCUdeviceptr(d_vertex_radiation_out_top);
        freeCUdeviceptr(d_vertex_radiation_out_bottom);
        h_params.vertex_radiation_out_top = nullptr;
        h_params.vertex_radiation_out_bottom = nullptr;
    }
    // Vertex normals describe the topology of the geometry they were built from, so a new geometry releases them; RadiationModel uploads them again when a camera needs them.
    freeCUdeviceptr(d_vertex_normals);
    h_params.vertex_normals = nullptr;
    h_params.vertex_normal_count = 0;
    freeCUdeviceptr(d_vertex_normal_map_moments);
    h_params.vertex_normal_map_moments = nullptr;
    h_params.bbox_vertices            = reinterpret_cast<float3 *>(d_bbox_vertices);
    h_params.Nprimitives              = Nprims;
    h_params.Nflux_slots              = static_cast<uint32_t>(geometry.fluxSlotCount());
    h_params.normal_map_slot_count    = static_cast<uint32_t>(geometry.normal_map_slot_count);
    h_params.bbox_UUID_base           = geometry.bbox_UUID_base;
    h_params.periodic_flag            = make_float2(geometry.periodic_flag.x, geometry.periodic_flag.y);
    h_params.periodic_tile_tracking   = geometry.periodicTileTracking() ? 1u : 0u;
    h_params.periodic_excluded        = reinterpret_cast<uint8_t *>(d_periodic_excluded);
    h_params.periodic_max_repeats     = ::make_int2(geometry.periodic_max_repeats.x, geometry.periodic_max_repeats.y);
    h_params.periodic_repeated_zbounds = make_float2(geometry.periodic_repeated_zbounds.x, geometry.periodic_repeated_zbounds.y);
    h_params.periodic_escape_offset   = geometry.periodic_escape_offset;
    h_params.mask_data                = reinterpret_cast<uint8_t *>(d_mask_data);
    h_params.mask_offsets             = reinterpret_cast<uint32_t *>(d_mask_offsets);
    h_params.mask_sizes               = reinterpret_cast<int32_t *>(d_mask_sizes);
    h_params.mask_IDs                 = reinterpret_cast<int32_t *>(d_mask_IDs);
    h_params.uv_data                  = reinterpret_cast<float2 *>(d_uv_data);
    h_params.uv_IDs                   = reinterpret_cast<int32_t *>(d_uv_IDs);
    h_params.class_map_data           = reinterpret_cast<uint16_t *>(d_class_map_data);
    h_params.class_map_offsets        = reinterpret_cast<uint32_t *>(d_class_map_offsets);
    h_params.class_map_sizes          = reinterpret_cast<int32_t *>(d_class_map_sizes);
    h_params.class_map_IDs            = reinterpret_cast<int32_t *>(d_class_map_IDs);
    h_params.normal_maps = reinterpret_cast<const uint32_t *>(d_normal_maps);
    h_params.normal_map_slots = reinterpret_cast<const uint32_t *>(d_normal_map_slots);
    h_params.normal_map_moments = nullptr; // sized by zeroRadiationBuffers()

    // Store counts
    current_primitive_count = geometry.primitive_count;
    current_flux_slot_count = geometry.fluxSlotCount();
    current_flux_field_count = geometry.periodicDualField() ? 2 : 1;
    current_patch_count     = geometry.patch_count;
    current_triangle_count  = geometry.triangle_count;
    current_disk_count      = geometry.disk_count;
    current_tile_count      = geometry.tile_count;
    current_bbox_count      = geometry.bbox_count;

    buildAABBs(geometry);
}

void OptiX8Backend::buildAccelerationStructure() {
    // An empty geometry set is built without complaint, matching OptiX6 (which sets primitive counts
    // of zero) and the Vulkan compute backend (whose build is a no-op). buildGAS() resets gas_handle
    // to 0 and returns early for zero primitives, so the four launch entry points below still refuse
    // to trace against a scene with no acceleration structure, and they say so accurately.
    //
    // Rejecting the empty build here instead was wrong on both counts: updateGeometry() is the only
    // caller, so the advice to "call updateGeometry() first" was emitted from inside the very
    // function it was asking for, and it made a legitimate sequence fail on OptiX8 alone — build
    // over an empty Context, add primitives, then runBand(), which since the introduction of
    // needsGeometryRebuild() detects the changed primitive count and rebuilds before tracing.
    buildGAS(static_cast<uint32_t>(current_primitive_count + current_bbox_count));
    buildSBT();
}

// ---------------------------------------------------------------------------
// Materials
// ---------------------------------------------------------------------------

void OptiX8Backend::updateMaterials(const RayTracingMaterial &materials) {
    freeMaterialBuffers();

    auto upload = [this](CUdeviceptr &d_ptr, const void *src, size_t bytes) {
        if (bytes > 0 && src) {
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_ptr), bytes));
            CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_ptr), src, bytes, cudaMemcpyHostToDevice));
        }
    };

    // rho/tau: always allocate at least Nrows*Nbands elements (zeroed) to prevent null pointer
    // dereference in device code when Nsources==0 (diffuse-only scenarios).
    {
        const size_t Nbands = materials.num_bands;
        const size_t alloc  = std::max(materials.row_reflectivity.size(), std::max(materials.num_rows * Nbands, (size_t)1));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_rho), alloc * sizeof(float)));
        CUDA_CHECK(cudaMemset(reinterpret_cast<void *>(d_rho), 0, alloc * sizeof(float)));
        if (!materials.row_reflectivity.empty()) {
            CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_rho), materials.row_reflectivity.data(),
                                  materials.row_reflectivity.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
    }
    {
        const size_t Nbands = materials.num_bands;
        const size_t alloc  = std::max(materials.row_transmissivity.size(), std::max(materials.num_rows * Nbands, (size_t)1));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_tau), alloc * sizeof(float)));
        CUDA_CHECK(cudaMemset(reinterpret_cast<void *>(d_tau), 0, alloc * sizeof(float)));
        if (!materials.row_transmissivity.empty()) {
            CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_tau), materials.row_transmissivity.data(),
                                  materials.row_transmissivity.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
    }
    // Optical rows: the material arrays hold one entry per row (see RayTracingMaterial::optical_row)
    if (!materials.optical_row.empty() && materials.optical_row.size() != current_primitive_count) {
        helios_runtime_error("ERROR (OptiX8Backend::updateMaterials): The optical rows describe " + std::to_string(materials.optical_row.size()) + " primitives, but the geometry has " + std::to_string(current_primitive_count) + ".");
    }
    upload(d_optical_row, materials.optical_row.data(), materials.optical_row.size() * sizeof(uint32_t));
    if (!materials.row_reflectivity_cam.empty())
        upload(d_rho_cam, materials.row_reflectivity_cam.data(),  materials.row_reflectivity_cam.size()  * sizeof(float));
    if (!materials.row_transmissivity_cam.empty())
        upload(d_tau_cam, materials.row_transmissivity_cam.data(), materials.row_transmissivity_cam.size() * sizeof(float));
    if (!materials.white_reference_cam.empty())
        upload(d_white_reference_cam, materials.white_reference_cam.data(), materials.white_reference_cam.size() * sizeof(float));

    // Spectral texture palettes. The per-primitive offsets and band flags are always uploaded so that the device can test them; every offset
    // is UINT32_MAX when no primitive has a spectral texture. The entries' values are optical rows of the material buffers (from palette_first_row).
    if (materials.palette_offset.size() != current_primitive_count || materials.palette_band_active.size() != materials.num_bands) {
        helios_runtime_error("ERROR (OptiX8Backend::updateMaterials): The spectral texture palette offsets (" + std::to_string(materials.palette_offset.size()) + ") or band flags (" +
                             std::to_string(materials.palette_band_active.size()) + ") do not match the " + std::to_string(current_primitive_count) + " primitives and " + std::to_string(materials.num_bands) + " bands.");
    }
    upload(d_palette_offset,      materials.palette_offset.data(),      materials.palette_offset.size()      * sizeof(uint32_t));
    upload(d_palette_band_active, materials.palette_band_active.data(), materials.palette_band_active.size() * sizeof(uint32_t));

    // Translucent cover (glass/plastic) buffers. Only uploaded if any primitive uses the glass model;
    // otherwise the device pointers stay null and the any-hit programs early-return (no overhead).
    bool any_glass = false;
    for (char g : materials.row_is_glass) {
        if (g != 0) { any_glass = true; break; }
    }
    if (any_glass) {
        // The device per-band cover-transmittance accumulator is a fixed-size array. Fail fast if the
        // band count exceeds it rather than silently corrupting energy.
        if (materials.num_bands > (size_t)HELIOS_MAX_RADIATION_BANDS) {
            helios_runtime_error("ERROR (OptiX8Backend): translucent cover (glass) materials are in use with " + std::to_string(materials.num_bands) +
                                 " radiation bands, which exceeds the compile-time maximum of " + std::to_string(HELIOS_MAX_RADIATION_BANDS) +
                                 " (HELIOS_MAX_RADIATION_BANDS). Reduce the number of bands or increase the cap.");
        }
        // [row][band]: glass does not depend on the source
        upload(d_glass_n,  materials.row_glass_n.data(),  materials.row_glass_n.size()  * sizeof(float));
        upload(d_glass_KL, materials.row_glass_KL.data(), materials.row_glass_KL.size() * sizeof(float));
        upload(d_is_glass, materials.row_is_glass.data(), materials.row_is_glass.size() * sizeof(char));
    }

    // Specular surface layers. Only uploaded if any primitive has one; otherwise the device pointers stay null and every
    // primitive is Lambertian.
    outgoing_components = materials.surface_layer_enabled ? 2 : 1;
    if (materials.surface_layer_enabled) {
        upload(d_surface_model,            materials.row_surface_model.data(),        materials.row_surface_model.size()        * sizeof(uint32_t)); // per optical row
        upload(d_surface_model_band_table, materials.surface_model_band_table.data(), materials.surface_model_band_table.size() * sizeof(uint32_t));
        upload(d_surface_layer_tables,     materials.surface_layer_tables.data(),     materials.surface_layer_tables.size()     * sizeof(float));
    }

    // Allocate radiation energy buffers (Nprims × Nbands_global). The outgoing and scattered buffers hold one block per
    // outgoing component.
    const size_t Nprims = current_primitive_count;
    const size_t Nbands = materials.num_bands;
    // The outgoing and scattered buffers also hold the background field's slots, if there is one
    const size_t outgoing_count = outgoing_components * current_flux_slot_count * Nbands;

    reallocDevice(d_radiation_in,         Nprims * Nbands * sizeof(double));
    reallocDevice(d_radiation_out_top,    outgoing_count * sizeof(float));
    reallocDevice(d_radiation_out_bottom, outgoing_count * sizeof(float));
    reallocDevice(d_scatter_buff_top,     outgoing_count * sizeof(double));
    reallocDevice(d_scatter_buff_bottom,  outgoing_count * sizeof(double));
    reallocDevice(d_forward_scatter,      Nprims * Nbands * sizeof(float));

    current_band_count   = Nbands;
    current_source_count = materials.num_sources;
    current_camera_count = materials.num_cameras;
    specular_reflection_enabled = materials.specular_reflection_enabled;

    // Update h_params
    h_params.optical_row          = reinterpret_cast<uint32_t *>(d_optical_row);
    h_params.Nrows                = static_cast<uint32_t>(materials.num_rows);
    h_params.rho                  = reinterpret_cast<float *>(d_rho);
    h_params.tau                  = reinterpret_cast<float *>(d_tau);
    h_params.rho_cam              = reinterpret_cast<float *>(d_rho_cam);
    h_params.tau_cam              = reinterpret_cast<float *>(d_tau_cam);
    h_params.white_reference_cam  = reinterpret_cast<float *>(d_white_reference_cam);
    h_params.palette_offset       = reinterpret_cast<uint32_t *>(d_palette_offset);
    h_params.palette_band_active  = reinterpret_cast<uint32_t *>(d_palette_band_active);
    h_params.Npalette_entries     = static_cast<uint32_t>(materials.num_palette_entries);
    h_params.palette_first_row    = static_cast<uint32_t>(materials.palette_first_row);
    h_params.glass_n              = reinterpret_cast<float *>(d_glass_n);
    h_params.glass_KL             = reinterpret_cast<float *>(d_glass_KL);
    h_params.is_glass             = reinterpret_cast<int8_t *>(d_is_glass);
    h_params.surface_model            = reinterpret_cast<uint32_t *>(d_surface_model);
    h_params.surface_model_band_table = reinterpret_cast<uint32_t *>(d_surface_model_band_table);
    h_params.surface_layer_tables     = reinterpret_cast<float *>(d_surface_layer_tables);
    h_params.surface_layer_table_size = materials.surface_layer_table_size;
    h_params.radiation_in         = reinterpret_cast<double *>(d_radiation_in);
    h_params.radiation_out_top    = reinterpret_cast<float *>(d_radiation_out_top);
    h_params.radiation_out_bottom = reinterpret_cast<float *>(d_radiation_out_bottom);
    h_params.scatter_buff_top     = reinterpret_cast<double *>(d_scatter_buff_top);
    h_params.scatter_buff_bottom  = reinterpret_cast<double *>(d_scatter_buff_bottom);
    h_params.Nsources             = static_cast<uint32_t>(materials.num_sources);
    h_params.Ncameras             = static_cast<uint32_t>(materials.num_cameras);
    h_params.Nbands_global        = static_cast<uint32_t>(Nbands);
}

// ---------------------------------------------------------------------------
// Sources
// ---------------------------------------------------------------------------

void OptiX8Backend::updateSources(const std::vector<RayTracingSource> &sources) {
    auto freePtr = [this](CUdeviceptr &ptr) { freeCUdeviceptr(ptr); };
    freePtr(d_source_positions);
    freePtr(d_source_rotations);
    freePtr(d_source_widths);
    freePtr(d_source_types);
    // d_source_fluxes is managed by uploadSourceFluxes()

    const size_t Nsources = sources.size();
    if (Nsources == 0) {
        current_source_count = 0;
        h_params.Nsources = 0;
        return;
    }

    std::vector<float3>   positions(Nsources);
    std::vector<float3>   rotations(Nsources);
    std::vector<float2>   widths(Nsources);
    std::vector<uint32_t> types(Nsources);

    for (size_t i = 0; i < Nsources; i++) {
        positions[i] = make_float3(sources[i].position.x, sources[i].position.y, sources[i].position.z);
        rotations[i] = make_float3(sources[i].rotation.x, sources[i].rotation.y, sources[i].rotation.z);
        widths[i]    = make_float2(sources[i].width.x,    sources[i].width.y);
        types[i]     = sources[i].type;
    }

    auto upload = [this](CUdeviceptr &d_ptr, const void *src, size_t bytes) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_ptr), bytes));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_ptr), src, bytes, cudaMemcpyHostToDevice));
    };

    upload(d_source_positions, positions.data(), Nsources * sizeof(float3));
    upload(d_source_rotations, rotations.data(), Nsources * sizeof(float3));
    upload(d_source_widths,    widths.data(),    Nsources * sizeof(float2));
    upload(d_source_types,     types.data(),     Nsources * sizeof(uint32_t));

    // Upload camera-weighted source fluxes (full 3D buffer [source][band][camera])
    // This is needed during direct ray tracing for specular accumulation in __miss__direct.
    // Layout matches OptiX 6: flattened as [src0_band0_cam0, src0_band0_cam1, ..., src0_band1_cam0, ...]
    freeCUdeviceptr(d_source_fluxes_cam);
    std::vector<float> fluxes_cam;
    for (size_t i = 0; i < Nsources; i++) {
        for (float f : sources[i].fluxes_cam) {
            fluxes_cam.push_back(f);
        }
    }
    if (!fluxes_cam.empty()) {
        upload(d_source_fluxes_cam, fluxes_cam.data(), fluxes_cam.size() * sizeof(float));
    }
    // Assign unconditionally so that empty weights give nullptr rather than the buffer freed above
    h_params.source_fluxes_cam = reinterpret_cast<float *>(d_source_fluxes_cam);

    current_source_count = Nsources;

    h_params.Nsources         = static_cast<uint32_t>(Nsources);
    h_params.source_positions = reinterpret_cast<float3 *>(d_source_positions);
    h_params.source_rotations = reinterpret_cast<float3 *>(d_source_rotations);
    h_params.source_widths    = reinterpret_cast<float2 *>(d_source_widths);
    h_params.source_types     = reinterpret_cast<uint32_t *>(d_source_types);
}

// ---------------------------------------------------------------------------
// Diffuse / sky
// ---------------------------------------------------------------------------

void OptiX8Backend::updateSkyModel(const std::vector<helios::vec4> &sky_radiance_params,
                                    const std::vector<float> &camera_sky_radiance,
                                    const helios::vec3 &sun_direction,
                                    const std::vector<float> &solar_disk_radiance,
                                    float solar_disk_cos_angle,
                                    const std::vector<float> &camera_diffuse_flux,
                                    const std::vector<uint32_t> &band_emission_flag) {
    if (sky_radiance_params.empty() || camera_sky_radiance.empty() || solar_disk_radiance.empty() || camera_diffuse_flux.empty() || band_emission_flag.empty()) {
        helios_runtime_error("ERROR (OptiX8Backend::updateSkyModel): Every per-band sky model vector must have one entry per launched band, but at least one is empty.");
    }

    // Upload sky_radiance_params (helios::vec4 → float4)
    freeCUdeviceptr(d_sky_radiance_params);
    if (!sky_radiance_params.empty()) {
        std::vector<float4> f4(sky_radiance_params.size());
        for (size_t i = 0; i < sky_radiance_params.size(); i++) {
            f4[i] = make_float4(sky_radiance_params[i].x, sky_radiance_params[i].y,
                                sky_radiance_params[i].z, sky_radiance_params[i].w);
        }
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_sky_radiance_params), f4.size() * sizeof(float4)));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_sky_radiance_params), f4.data(),
                              f4.size() * sizeof(float4), cudaMemcpyHostToDevice));
    }

    freeCUdeviceptr(d_camera_sky_radiance);
    if (!camera_sky_radiance.empty()) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_camera_sky_radiance),
                              camera_sky_radiance.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_camera_sky_radiance), camera_sky_radiance.data(),
                              camera_sky_radiance.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    freeCUdeviceptr(d_solar_disk_radiance);
    if (!solar_disk_radiance.empty()) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_solar_disk_radiance),
                              solar_disk_radiance.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_solar_disk_radiance), solar_disk_radiance.data(),
                              solar_disk_radiance.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    // camera_diffuse_flux: per-band hemispherical sky flux sampled by cameras on a miss when
    // band_emission_flag[b] is set. We keep this in a dedicated buffer (instead of reusing
    // h_params.diffuse_flux) because launchCameraRays does not refresh diffuse_flux, so the
    // global buffer can be stale or null in camera-only dispatches.
    freeCUdeviceptr(d_camera_diffuse_flux);
    if (!camera_diffuse_flux.empty()) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_camera_diffuse_flux),
                              camera_diffuse_flux.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_camera_diffuse_flux), camera_diffuse_flux.data(),
                              camera_diffuse_flux.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    freeCUdeviceptr(d_band_emission_flag);
    if (!band_emission_flag.empty()) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_band_emission_flag),
                              band_emission_flag.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_band_emission_flag), band_emission_flag.data(),
                              band_emission_flag.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }

    h_params.sky_radiance_params  = reinterpret_cast<float4 *>(d_sky_radiance_params);
    h_params.camera_sky_radiance  = reinterpret_cast<float *>(d_camera_sky_radiance);
    h_params.solar_disk_radiance  = reinterpret_cast<float *>(d_solar_disk_radiance);
    h_params.camera_diffuse_flux  = reinterpret_cast<float *>(d_camera_diffuse_flux);
    h_params.band_emission_flag   = reinterpret_cast<uint32_t *>(d_band_emission_flag);
    h_params.sun_direction        = make_float3(sun_direction.x, sun_direction.y, sun_direction.z);
    h_params.solar_disk_cos_angle = solar_disk_cos_angle;
}

// ---------------------------------------------------------------------------
// Ray launching
// ---------------------------------------------------------------------------

//! Number of primitives whose direct or diffuse rays one launch traces
/**
 * A launch has the primitive along its first dimension and the rays of each primitive along the other two. With the primitive
 * along the third dimension instead, a launch of few rays per primitive is thin in its first two dimensions and deep in the
 * third, which OptiX 8.1 starts far more slowly: 65,535 primitives at one ray each took 4.5 ms that way and 0.2 ms this way
 * (RTX A5500, driver 580), which was most of the time of a run with few rays per primitive.
 *
 * A launch is held to OptiX8Backend::max_threads_per_launch (2^26) threads, those of 65,536 primitives at 1,024 rays each, as
 * well as to the 65,535 primitives that launches have always been held to. Launching a million primitives in batches of that
 * size rather than at once costs about a millisecond.
 * \param[in] rays_per_primitive Number of rays launched from each primitive, which is at least 1
 * \param[in] max_threads_per_launch Largest number of threads in one launch
 */
static uint32_t primitivesPerLaunch(uint64_t rays_per_primitive, uint64_t max_threads_per_launch) {
    const uint64_t max_primitives_per_launch = 65535;
    return static_cast<uint32_t>(std::max<uint64_t>(1, std::min(max_primitives_per_launch, max_threads_per_launch / rays_per_primitive)));
}

void OptiX8Backend::launchDirectRays(const RayTracingLaunchParams &launch_params) {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX8Backend::launchDirectRays): Backend not initialized.");
    }
    if (gas_handle == 0) {
        helios_runtime_error("ERROR (OptiX8Backend::launchDirectRays): No acceleration structure. Add geometry to the Context, then call updateGeometry() after modifying Context geometry.");
    }

    applyLaunchParams(launch_params);

    // The kernels write one camera-scatter block per camera; refuse to index past buffers sized for another camera set.
    requireCameraScatterBuffersSized("launchDirectRays", launch_params.num_bands_launch);
    requireWhiteReferenceBuffersSized("launchDirectRays", launch_params.num_bands_launch);
    requireSpecularBufferSized("launchDirectRays", launch_params);

    // Early return when there are no rays to launch (e.g. setDirectRayCount(band,0) on an emission-only band), matching
    // launchDiffuseRays(). Without this, rays_per_primitive=0 gives launch_dim_x=0 and optixLaunch reports "width is 0".
    if (launch_params.rays_per_primitive == 0 || launch_params.launch_count == 0) {
        return;
    }

    // Upload band_launch_flag (vector<bool> → device bool array)
    if (d_band_launch_flag) { freeCUdeviceptr(d_band_launch_flag); }
    const size_t Nbands_g = launch_params.band_launch_flag.size();
    if (Nbands_g > 0) {
        std::vector<uint8_t> flags_u8(Nbands_g);
        for (size_t i = 0; i < Nbands_g; i++) {
            flags_u8[i] = launch_params.band_launch_flag[i] ? 1u : 0u;
        }
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_band_launch_flag), Nbands_g * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_band_launch_flag), flags_u8.data(),
                              Nbands_g * sizeof(uint8_t), cudaMemcpyHostToDevice));
    }
    h_params.band_launch_flag = reinterpret_cast<bool *>(d_band_launch_flag);
    h_params.traversable      = gas_handle;

    // 2D stratification on a square grid of ceil(sqrt(N)) x ceil(sqrt(N)) rays, as in the OptiX 6 and Vulkan backends. The direct
    // ray count N of a band need not be a square.
    const uint32_t launch_count  = launch_params.launch_count;
    const uint32_t rpp   = launch_params.rays_per_primitive;
    const uint32_t dim_x = static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(rpp))));
    const uint32_t dim_y = dim_x;
    h_params.launch_dim_x        = dim_x;
    h_params.launch_dim_y        = dim_y;


    // The direct raygen record, or that of a scene with a background radiation field
    OptixShaderBindingTable direct_sbt = sbt;
    direct_sbt.raygenRecord = current_flux_field_count == 2 ? d_raygen_record_direct_dual : d_raygen_record_direct;

    // Launch in batches of primitives, with the primitive along the first dimension of the launch (see primitivesPerLaunch())
    const uint32_t max_batch = primitivesPerLaunch(uint64_t(dim_x) * dim_y, max_threads_per_launch);
    uint32_t offset = launch_params.launch_offset;
    uint32_t remaining = launch_count;
    while (remaining > 0) {
        const uint32_t batch = std::min(remaining, max_batch);
        h_params.launch_offset = offset;
        uploadLaunchParams();
        OPTIX_CHECK(optixLaunch(optix_pipeline, cuda_stream, d_params,
                                sizeof(OptiX8LaunchParams), &direct_sbt,
                                batch, dim_x, dim_y));
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream));
        offset    += batch;
        remaining -= batch;
    }
}

void OptiX8Backend::launchDiffuseRays(const RayTracingLaunchParams &launch_params) {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX8Backend::launchDiffuseRays): Backend not initialized.");
    }
    if (gas_handle == 0) {
        helios_runtime_error("ERROR (OptiX8Backend::launchDiffuseRays): No acceleration structure. "
                             "Add geometry to the Context, then call updateGeometry() after modifying Context geometry.");
    }

    applyLaunchParams(launch_params);
    // Only scattering launches measure the forward scattering estimate; the primary diffuse launch skips it
    h_params.forward_scatter = launch_params.forward_scatter_enabled ? reinterpret_cast<float *>(d_forward_scatter) : nullptr;

    // The kernels write one camera-scatter block per camera; refuse to index past buffers sized for another camera set.
    requireCameraScatterBuffersSized("launchDiffuseRays", launch_params.num_bands_launch);
    requireWhiteReferenceBuffersSized("launchDiffuseRays", launch_params.num_bands_launch);
    requireSpecularBufferSized("launchDiffuseRays", launch_params);

    requireOutgoingUploadFits("launchDiffuseRays", launch_params.radiation_out_top.size(), launch_params.radiation_out_bottom.size());

    // Upload radiation_out buffers (emission + scattered energy from previous iteration).
    // This must happen here because RadiationModel adds emission to flux_top/bottom AFTER
    // calling uploadRadiationOut() for the direct-ray scatter, so the params always carry
    // the most up-to-date radiation_out data.
    if (!launch_params.radiation_out_top.empty() && d_radiation_out_top) {
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_radiation_out_top),
                              launch_params.radiation_out_top.data(),
                              launch_params.radiation_out_top.size() * sizeof(float),
                              cudaMemcpyHostToDevice));
    }
    if (!launch_params.radiation_out_bottom.empty() && d_radiation_out_bottom) {
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_radiation_out_bottom),
                              launch_params.radiation_out_bottom.data(),
                              launch_params.radiation_out_bottom.size() * sizeof(float),
                              cudaMemcpyHostToDevice));
    }

    // Upload band_launch_flag
    if (d_band_launch_flag) { freeCUdeviceptr(d_band_launch_flag); }
    const size_t Nbands_g = launch_params.band_launch_flag.size();
    if (Nbands_g > 0) {
        std::vector<uint8_t> flags_u8(Nbands_g);
        for (size_t i = 0; i < Nbands_g; i++) {
            flags_u8[i] = launch_params.band_launch_flag[i] ? 1u : 0u;
        }
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_band_launch_flag),
                              Nbands_g * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_band_launch_flag), flags_u8.data(),
                              Nbands_g * sizeof(uint8_t), cudaMemcpyHostToDevice));
    }
    h_params.band_launch_flag = reinterpret_cast<bool *>(d_band_launch_flag);
    h_params.traversable      = gas_handle;

    // Upload diffuse params from launch_params (re-upload each launch since params may vary)
    freeCUdeviceptr(d_diffuse_flux);
    freeCUdeviceptr(d_diffuse_extinction);
    freeCUdeviceptr(d_diffuse_peak_dir);
    freeCUdeviceptr(d_diffuse_dist_norm);
    freeCUdeviceptr(d_sky_radiance_params);

    auto upload_f = [this](CUdeviceptr &ptr, const std::vector<float> &v) {
        if (!v.empty()) {
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&ptr), v.size() * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(ptr), v.data(),
                                  v.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
    };
    upload_f(d_diffuse_flux,       launch_params.diffuse_flux);
    upload_f(d_diffuse_extinction, launch_params.diffuse_extinction);
    upload_f(d_diffuse_dist_norm,  launch_params.diffuse_dist_norm);

    if (!launch_params.diffuse_peak_dir.empty()) {
        std::vector<float3> pd_f3(launch_params.diffuse_peak_dir.size());
        for (size_t i = 0; i < launch_params.diffuse_peak_dir.size(); i++) {
            pd_f3[i] = make_float3(launch_params.diffuse_peak_dir[i].x,
                                   launch_params.diffuse_peak_dir[i].y,
                                   launch_params.diffuse_peak_dir[i].z);
        }
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_diffuse_peak_dir),
                              pd_f3.size() * sizeof(float3)));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_diffuse_peak_dir), pd_f3.data(),
                              pd_f3.size() * sizeof(float3), cudaMemcpyHostToDevice));
    }

    if (!launch_params.sky_radiance_params.empty()) {
        std::vector<float4> sky_f4(launch_params.sky_radiance_params.size());
        for (size_t i = 0; i < launch_params.sky_radiance_params.size(); i++) {
            sky_f4[i] = make_float4(launch_params.sky_radiance_params[i].x,
                                    launch_params.sky_radiance_params[i].y,
                                    launch_params.sky_radiance_params[i].z,
                                    launch_params.sky_radiance_params[i].w);
        }
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_sky_radiance_params),
                              sky_f4.size() * sizeof(float4)));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_sky_radiance_params), sky_f4.data(),
                              sky_f4.size() * sizeof(float4), cudaMemcpyHostToDevice));
    }

    h_params.diffuse_flux        = reinterpret_cast<float *>(d_diffuse_flux);
    h_params.diffuse_extinction  = reinterpret_cast<float *>(d_diffuse_extinction);
    h_params.diffuse_peak_dir    = reinterpret_cast<float3 *>(d_diffuse_peak_dir);
    h_params.diffuse_dist_norm   = reinterpret_cast<float *>(d_diffuse_dist_norm);
    h_params.sky_radiance_params = reinterpret_cast<float4 *>(d_sky_radiance_params);

    // Early return when there are no rays to launch (e.g. diffuseRayCount=0 during scattering)
    if (launch_params.rays_per_primitive == 0 || launch_params.launch_count == 0) {
        return;
    }

    // Set up 2D stratification launch dimensions
    // rays_per_primitive is always n*n (RadiationModel sets it as ceil(sqrt(N))^2)
    const uint32_t rpp   = launch_params.rays_per_primitive;
    const uint32_t dim_x = static_cast<uint32_t>(sqrtf(static_cast<float>(rpp)));
    const uint32_t dim_y = (dim_x > 0) ? (rpp / dim_x) : 1u;
    h_params.launch_dim_x = dim_x;
    h_params.launch_dim_y = dim_y;

    // The diffuse raygen record, or that of a scene with a background radiation field
    OptixShaderBindingTable diffuse_sbt = sbt;
    diffuse_sbt.raygenRecord = current_flux_field_count == 2 ? d_raygen_record_diffuse_dual : d_raygen_record_diffuse;

    // Launch in batches of primitives, with the primitive along the first dimension of the launch (see primitivesPerLaunch())
    const uint32_t max_batch    = primitivesPerLaunch(uint64_t(dim_x) * dim_y, max_threads_per_launch);
    const uint32_t launch_count = launch_params.launch_count;
    uint32_t offset    = launch_params.launch_offset;
    uint32_t remaining = launch_count;
    while (remaining > 0) {
        const uint32_t batch = std::min(remaining, max_batch);
        h_params.launch_offset = offset;
        uploadLaunchParams();
        OPTIX_CHECK(optixLaunch(optix_pipeline, cuda_stream, d_params,
                                sizeof(OptiX8LaunchParams), &diffuse_sbt,
                                batch, dim_x, dim_y));
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream));
        offset    += batch;
        remaining -= batch;
    }
}

void OptiX8Backend::launchCameraRays(const RayTracingLaunchParams &launch_params) {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX8Backend::launchCameraRays): Backend not initialized.");
    }
    if (gas_handle == 0) {
        helios_runtime_error("ERROR (OptiX8Backend::launchCameraRays): No acceleration structure. "
                             "Add geometry to the Context, then call updateGeometry() after modifying Context geometry.");
    }
    if (launch_params.band_launch_flag.empty()) {
        helios_runtime_error("ERROR (OptiX8Backend::launchCameraRays): The launch parameters do not say which bands are launched. "
                             "They are needed to tell which primitives are translucent covers (glass) that the ray passes through.");
    }

    applyLaunchParams(launch_params);
    requireSpecularBufferSized("launchCameraRays", launch_params);

    const uint32_t tile_w       = launch_params.camera_resolution.x;
    const uint32_t tile_h       = launch_params.camera_resolution.y;
    const uint32_t full_w       = launch_params.camera_resolution_full.x;
    const uint32_t full_h       = launch_params.camera_resolution_full.y;
    const uint32_t anti_samples = launch_params.antialiasing_samples;
    const uint32_t Nbands_l     = launch_params.num_bands_launch;
    const uint32_t cam_id       = launch_params.camera_id;

    // Allocate/zero radiation_in_camera when starting a new camera or when band count changes.
    // Multiple tiles for the same camera accumulate into the same buffer without re-zeroing.
    const size_t Npixels   = (size_t)full_w * full_h;
    const size_t cam_bytes = Npixels * Nbands_l * sizeof(float);
    if (cam_id != current_camera_launch_id || current_launch_band_count != Nbands_l) {
        reallocDevice(d_radiation_in_camera, cam_bytes);
        CUDA_CHECK(cudaMemset(reinterpret_cast<void *>(d_radiation_in_camera), 0, cam_bytes));
        // Free pixel label/depth buffers from previous camera so getCameraResults skips them
        // until zeroCameraPixelBuffers() is called for the new camera.
        freeCUdeviceptr(d_camera_pixel_label);
        freeCUdeviceptr(d_camera_pixel_depth);
        h_params.camera_pixel_label = nullptr;
        h_params.camera_pixel_depth = nullptr;
        current_camera_launch_id  = cam_id;
        current_launch_band_count = Nbands_l;
    }
    h_params.radiation_in_camera = reinterpret_cast<float *>(d_radiation_in_camera);

    // Upload band_launch_flag
    if (d_band_launch_flag) { freeCUdeviceptr(d_band_launch_flag); }
    const size_t Nbands_g = launch_params.band_launch_flag.size();
    if (Nbands_g > 0) {
        std::vector<uint8_t> flags_u8(Nbands_g);
        for (size_t i = 0; i < Nbands_g; i++) {
            flags_u8[i] = launch_params.band_launch_flag[i] ? 1u : 0u;
        }
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_band_launch_flag), Nbands_g * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_band_launch_flag), flags_u8.data(),
                              Nbands_g * sizeof(uint8_t), cudaMemcpyHostToDevice));
    }
    h_params.band_launch_flag = reinterpret_cast<bool *>(d_band_launch_flag);
    h_params.traversable      = gas_handle;

    // Camera launch: x=antialiasing_samples, y=tile_width, z=tile_height
    h_params.launch_dim_x = anti_samples;
    h_params.launch_dim_y = tile_w;

    uploadLaunchParams();

    OptixShaderBindingTable camera_sbt = sbt;
    camera_sbt.raygenRecord = d_raygen_record_camera;

    OPTIX_CHECK(optixLaunch(optix_pipeline, cuda_stream, d_params,
                            sizeof(OptiX8LaunchParams), &camera_sbt,
                            anti_samples, tile_w, tile_h));
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream));
}

void OptiX8Backend::launchPixelLabelRays(const RayTracingLaunchParams &launch_params) {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX8Backend::launchPixelLabelRays): Backend not initialized.");
    }
    if (gas_handle == 0) {
        helios_runtime_error("ERROR (OptiX8Backend::launchPixelLabelRays): No acceleration structure. "
                             "Add geometry to the Context, then call updateGeometry() after modifying Context geometry.");
    }
    if (launch_params.band_launch_flag.empty()) {
        helios_runtime_error("ERROR (OptiX8Backend::launchPixelLabelRays): The launch parameters do not say which bands are launched. "
                             "They are needed to tell which primitives are translucent covers (glass) that the ray passes through.");
    }

    applyLaunchParams(launch_params);

    const uint32_t tile_w = launch_params.camera_resolution.x;
    const uint32_t tile_h = launch_params.camera_resolution.y;

    // Upload band_launch_flag
    if (d_band_launch_flag) { freeCUdeviceptr(d_band_launch_flag); }
    const size_t Nbands_g = launch_params.band_launch_flag.size();
    if (Nbands_g > 0) {
        std::vector<uint8_t> flags_u8(Nbands_g);
        for (size_t i = 0; i < Nbands_g; i++) {
            flags_u8[i] = launch_params.band_launch_flag[i] ? 1u : 0u;
        }
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_band_launch_flag), Nbands_g * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_band_launch_flag), flags_u8.data(),
                              Nbands_g * sizeof(uint8_t), cudaMemcpyHostToDevice));
    }
    h_params.band_launch_flag = reinterpret_cast<bool *>(d_band_launch_flag);
    h_params.traversable      = gas_handle;

    // Pixel label launch: 1 ray per pixel center, no antialiasing
    h_params.launch_dim_x = 1u;
    h_params.launch_dim_y = tile_w;

    uploadLaunchParams();

    OptixShaderBindingTable pixel_label_sbt = sbt;
    pixel_label_sbt.raygenRecord = d_raygen_record_pixel_label;

    OPTIX_CHECK(optixLaunch(optix_pipeline, cuda_stream, d_params,
                            sizeof(OptiX8LaunchParams), &pixel_label_sbt,
                            1u, tile_w, tile_h));
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream));
}

// ---------------------------------------------------------------------------
// Results retrieval
// ---------------------------------------------------------------------------

void OptiX8Backend::getRadiationResults(RayTracingResults &results, uint32_t fields) {
    const size_t Nprims = current_primitive_count;
    const size_t Nbands = current_band_count;
    const size_t total  = Nprims * Nbands;

    results.num_primitives = Nprims;
    results.num_bands      = Nbands;
    results.num_sources    = current_source_count;
    results.num_cameras    = current_camera_count;
    // Fields not requested are left empty
    results.radiation_in.clear();
    results.radiation_out_top.clear();
    results.radiation_out_bottom.clear();
    results.scatter_buff_top.clear();
    results.scatter_buff_bottom.clear();
    results.scatter_buff_top_cam.clear();
    results.scatter_buff_bottom_cam.clear();
    results.spectral_incident.clear();

    if (total > 0) {
        const size_t outgoing_total = outgoing_components * current_flux_slot_count * Nbands;
        if ((fields & RESULT_RADIATION_IN) && d_radiation_in)          results.radiation_in         = downloadDoubleAsFloat(d_radiation_in,         total);
        if ((fields & RESULT_RADIATION_OUT) && d_radiation_out_top)    results.radiation_out_top    = downloadFloat(d_radiation_out_top,    outgoing_total);
        if ((fields & RESULT_RADIATION_OUT) && d_radiation_out_bottom) results.radiation_out_bottom = downloadFloat(d_radiation_out_bottom, outgoing_total);
        if ((fields & RESULT_SCATTER) && d_scatter_buff_top)           results.scatter_buff_top     = downloadDoubleAsFloat(d_scatter_buff_top,     outgoing_total);
        if ((fields & RESULT_SCATTER) && d_scatter_buff_bottom)        results.scatter_buff_bottom  = downloadDoubleAsFloat(d_scatter_buff_bottom,  outgoing_total);
    }
    if ((fields & RESULT_CAMERA_SCATTER) == 0) {
        return;
    }

    // Camera scatter buffers: one [prim][band] block per camera, Ncameras × Nprims × Nbands_launch (Nbands_launch may
    // differ from Nbands_global). Read back only when the allocation made by zeroCameraScatterBuffers() is exactly that
    // size, since a buffer allocated for an earlier camera set would be read past its end. Otherwise the vectors stay
    // empty, so a caller consuming camera scatter detects the mismatch rather than integrating garbage.
    if (Nprims > 0 && current_launch_band_count > 0 && current_camera_count > 0) {
        const size_t cam_total = outgoing_components * current_camera_count * current_flux_slot_count * current_launch_band_count;
        if (d_scatter_buff_top_cam && d_scatter_buff_bottom_cam && camera_scatter_buffer_bytes == cam_total * sizeof(float)) {
            results.scatter_buff_top_cam    = downloadFloat(d_scatter_buff_top_cam,    cam_total);
            results.scatter_buff_bottom_cam = downloadFloat(d_scatter_buff_bottom_cam, cam_total);
        }
        if (d_spectral_incident && spectral_incident_count > 0) {
            results.spectral_incident = downloadFloat(d_spectral_incident, spectral_incident_count);
        }
    }
}

void OptiX8Backend::uploadSpectralCameraFlux(const std::vector<uint32_t> &class_flux_offset, const std::vector<float> &class_flux) {
    freeCUdeviceptr(d_class_flux_offset);
    freeCUdeviceptr(d_class_flux);
    h_params.class_flux_offset = nullptr;
    h_params.class_flux        = nullptr;
    h_params.class_flux_slots  = 0;
    if (class_flux_offset.empty()) {
        return;
    }
    if (class_flux_offset.size() != current_flux_slot_count) {
        helios_runtime_error("ERROR (OptiX8Backend::uploadSpectralCameraFlux): There are " + std::to_string(class_flux_offset.size()) + " class-flux offsets for " + std::to_string(current_flux_slot_count) + " flux slots.");
    }
    const size_t bytes_offset = class_flux_offset.size() * sizeof(uint32_t);
    reallocDevice(d_class_flux_offset, bytes_offset);
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_class_flux_offset), class_flux_offset.data(), bytes_offset, cudaMemcpyHostToDevice));
    if (!class_flux.empty()) {
        reallocDevice(d_class_flux, class_flux.size() * sizeof(float));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_class_flux), class_flux.data(), class_flux.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    if (current_launch_band_count == 0 || class_flux.size() % (2 * current_launch_band_count) != 0) {
        helios_runtime_error("ERROR (OptiX8Backend::uploadSpectralCameraFlux): The class flux has " + std::to_string(class_flux.size()) + " values, which is not two faces of " + std::to_string(current_launch_band_count) + " launch bands per class.");
    }
    h_params.class_flux_offset = reinterpret_cast<uint32_t *>(d_class_flux_offset);
    h_params.class_flux        = reinterpret_cast<float *>(d_class_flux);
    h_params.class_flux_slots  = static_cast<uint32_t>(class_flux.size() / (2 * current_launch_band_count));
}

void OptiX8Backend::uploadSpectralVertexIncident(const std::vector<float> &vertex_values, uint32_t layer_count, uint32_t camera) {
    freeCUdeviceptr(d_vertex_spectral);
    h_params.vertex_spectral        = nullptr;
    h_params.vertex_spectral_layers = 0;
    h_params.vertex_spectral_count  = 0;
    h_params.vertex_spectral_camera = camera;
    if (vertex_values.empty() || layer_count == 0) {
        return;
    }
    if (layer_count != 2) {
        helios_runtime_error("ERROR (OptiX8Backend::uploadSpectralVertexIncident): The vertex values have " + std::to_string(layer_count) +
                             " layers, but the camera program reads exactly two: the radiation from the sky and other surfaces, and the emitted radiation.");
    }
    if (current_launch_band_count == 0 || vertex_values.size() % (2 * size_t(layer_count) * current_launch_band_count) != 0) {
        helios_runtime_error("ERROR (OptiX8Backend::uploadSpectralVertexIncident): " + std::to_string(vertex_values.size()) + " vertex values are not two faces of " + std::to_string(layer_count) + " layers of " +
                             std::to_string(current_launch_band_count) + " launch bands for a whole number of vertices.");
    }
    reallocDevice(d_vertex_spectral, vertex_values.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_vertex_spectral), vertex_values.data(), vertex_values.size() * sizeof(float), cudaMemcpyHostToDevice));
    h_params.vertex_spectral        = reinterpret_cast<float *>(d_vertex_spectral);
    h_params.vertex_spectral_layers = layer_count;
    h_params.vertex_spectral_count  = static_cast<uint32_t>(vertex_values.size() / (2 * size_t(layer_count) * current_launch_band_count));
}

void OptiX8Backend::getWhiteReferenceResults(std::vector<float> &white_reference_top, std::vector<float> &white_reference_bottom) {
    white_reference_top.clear();
    white_reference_bottom.clear();
    // Sized by zeroRadiationBuffers(), and left unallocated when there are no cameras
    if (!d_white_reference_top_cam || !d_white_reference_bottom_cam || white_reference_buffer_bytes == 0) {
        return;
    }
    const size_t count = white_reference_buffer_bytes / sizeof(float);
    white_reference_top    = downloadFloat(d_white_reference_top_cam,    count);
    white_reference_bottom = downloadFloat(d_white_reference_bottom_cam, count);
}

void OptiX8Backend::getForwardScatterResults(std::vector<float> &forward_scatter, size_t launch_band_count) {
    if (!d_forward_scatter || launch_band_count > current_band_count) {
        helios_runtime_error("ERROR (OptiX8Backend::getForwardScatterResults): The forward scattering buffer holds " + std::to_string(current_band_count) + " bands, fewer than the " + std::to_string(launch_band_count) +
                             " launched. updateMaterials() must be called before rays are launched.");
    }
    forward_scatter = downloadFloat(d_forward_scatter, current_primitive_count * launch_band_count);
}

void OptiX8Backend::getRadiationInTopResults(std::vector<float> &radiation_in_top) {
    if (!d_radiation_in_top || radiation_in_top_count == 0) {
        helios_runtime_error("ERROR (OptiX8Backend::getRadiationInTopResults): Face absorption tracking was not enabled by the last zeroRadiationBuffers() call, so the absorbed radiation that arrived on the top face was not recorded.");
    }
    radiation_in_top = downloadDoubleAsFloat(d_radiation_in_top, radiation_in_top_count);
}

size_t OptiX8Backend::getRadiationInTopBufferSize() const {
    return d_radiation_in_top ? radiation_in_top_count : 0;
}

size_t OptiX8Backend::getAbandonedRayCount() {
    if (!d_abandoned_ray_count) {
        return 0; // never zeroed, so no launch counted anything
    }
    uint32_t abandoned = 0;
    CUDA_CHECK(cudaMemcpy(&abandoned, reinterpret_cast<const void *>(d_abandoned_ray_count), sizeof(uint32_t), cudaMemcpyDeviceToHost));
    return abandoned;
}

void OptiX8Backend::getCameraResults(std::vector<float> &pixel_data, std::vector<uint> &pixel_labels,
                                      std::vector<float> &pixel_depths, uint camera_id,
                                      const helios::int2 &resolution) {
    const size_t Npixels = (size_t)resolution.x * resolution.y;

    if (d_radiation_in_camera && Npixels > 0 && current_launch_band_count > 0) {
        pixel_data = downloadFloat(d_radiation_in_camera, Npixels * current_launch_band_count);
    }
    // A non-finite pixel would make the auto-exposure gain NaN and the whole frame black with no error, as the Vulkan backend also checks
    for (size_t i = 0; i < pixel_data.size(); i++) {
        if (!std::isfinite(pixel_data[i])) {
            helios_runtime_error("ERROR (OptiX8Backend::getCameraResults): Ray tracing produced a non-finite value (" + std::to_string(pixel_data[i]) + ") for camera " + std::to_string(camera_id) + " at index " +
                                 std::to_string(i) + " of " + std::to_string(pixel_data.size()) + " of the pixel radiation buffer. The image is unusable; please report this with the scene that produced it.");
        }
    }

    if (d_camera_pixel_label && Npixels > 0) {
        auto labels_u32 = downloadUInt32(d_camera_pixel_label, Npixels);
        pixel_labels.assign(labels_u32.begin(), labels_u32.end());
    }

    if (d_camera_pixel_depth && Npixels > 0) {
        pixel_depths = downloadFloat(d_camera_pixel_depth, Npixels);
    }
}

// ---------------------------------------------------------------------------
// Buffer management utilities
// ---------------------------------------------------------------------------

void OptiX8Backend::zeroRadiationBuffers(size_t launch_band_count, bool track_face_absorption, bool record_normal_map_moments) {
    const size_t Nprims = current_primitive_count;

    // Absorbed radiation that arrived on the top face: allocated only while tracking is enabled, and null otherwise so the kernels skip the write
    radiation_in_top_count = track_face_absorption ? Nprims * launch_band_count : 0;
    reallocDevice(d_radiation_in_top, radiation_in_top_count * sizeof(double));
    if (radiation_in_top_count > 0) {
        CUDA_CHECK(cudaMemset(reinterpret_cast<void *>(d_radiation_in_top), 0, radiation_in_top_count * sizeof(double)));
    }
    h_params.radiation_in_top = reinterpret_cast<double *>(d_radiation_in_top);

    if (Nprims == 0 || launch_band_count == 0) return;

    if (launch_band_count > current_band_count) {
        helios_runtime_error("ERROR (OptiX8Backend::zeroRadiationBuffers): launch_band_count (" +
                             std::to_string(launch_band_count) + ") exceeds current_band_count (" +
                             std::to_string(current_band_count) + "). Call updateMaterials() first.");
    }

    // Reset camera launch ID so camera pixel buffers get re-zeroed in launchCameraRays()
    current_camera_launch_id = 0xFFFFFFFFu;

    const size_t absorbed_bytes = Nprims * launch_band_count * sizeof(double);
    // The outgoing components are [component][flux slot][launch band] blocks, so zeroing all of them clears the second one too
    const size_t outgoing_count = outgoing_components * current_flux_slot_count * launch_band_count;

    if (d_radiation_in)         CUDA_CHECK(cudaMemset(reinterpret_cast<void *>(d_radiation_in),         0, absorbed_bytes));
    if (d_radiation_out_top)    CUDA_CHECK(cudaMemset(reinterpret_cast<void *>(d_radiation_out_top),    0, outgoing_count * sizeof(float)));
    if (d_radiation_out_bottom) CUDA_CHECK(cudaMemset(reinterpret_cast<void *>(d_radiation_out_bottom), 0, outgoing_count * sizeof(float)));
    if (d_scatter_buff_top)     CUDA_CHECK(cudaMemset(reinterpret_cast<void *>(d_scatter_buff_top),     0, outgoing_count * sizeof(double)));
    if (d_scatter_buff_bottom)  CUDA_CHECK(cudaMemset(reinterpret_cast<void *>(d_scatter_buff_bottom),  0, outgoing_count * sizeof(double)));

    // The directions of the diffuse radiation reaching normal-mapped primitives, accumulated by every diffuse launch of a runBand() for the cameras
    // With a background field, its moments follow in a second set of slots
    const size_t moment_bytes = record_normal_map_moments ? current_flux_field_count * normal_map_slot_count * 2 * launch_band_count * 3 * sizeof(float) : 0;
    normal_map_moment_count = moment_bytes / sizeof(float);
    reallocDevice(d_normal_map_moments, moment_bytes);
    if (moment_bytes > 0) {
        CUDA_CHECK(cudaMemset(reinterpret_cast<void *>(d_normal_map_moments), 0, moment_bytes));
    }
    h_params.normal_map_moments = moment_bytes > 0 ? reinterpret_cast<float *>(d_normal_map_moments) : nullptr;

    // Each camera's white reference: one [prim][band] block per camera, zeroed only here so that it accumulates over all the
    // direct and diffuse launches of a runBand()
    const size_t white_reference_bytes = current_camera_count * Nprims * launch_band_count * sizeof(float);
    reallocDevice(d_white_reference_top_cam,    white_reference_bytes);
    reallocDevice(d_white_reference_bottom_cam, white_reference_bytes);
    if (white_reference_bytes > 0) {
        CUDA_CHECK(cudaMemset(reinterpret_cast<void *>(d_white_reference_top_cam),    0, white_reference_bytes));
        CUDA_CHECK(cudaMemset(reinterpret_cast<void *>(d_white_reference_bottom_cam), 0, white_reference_bytes));
    }
    h_params.white_reference_top_cam    = reinterpret_cast<float *>(d_white_reference_top_cam);
    h_params.white_reference_bottom_cam = reinterpret_cast<float *>(d_white_reference_bottom_cam);
    white_reference_buffer_bytes        = white_reference_bytes;

    // Zero the direct flux reaching primitives with a surface layer: [source × primitive × launch_band_count]. Without surface
    // layers nothing reads or writes it, so it is freed.
    const size_t specular_bytes = specular_reflection_enabled ? current_source_count * current_flux_slot_count * launch_band_count * sizeof(float) : 0;
    reallocDevice(d_radiation_specular, specular_bytes);
    if (specular_bytes > 0) {
        CUDA_CHECK(cudaMemset(reinterpret_cast<void *>(d_radiation_specular), 0, specular_bytes));
    }
    h_params.radiation_specular = reinterpret_cast<float *>(d_radiation_specular);
    radiation_specular_buffer_bytes = specular_bytes;
}

void OptiX8Backend::zeroAbandonedRayCount() {
    if (!d_abandoned_ray_count) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_abandoned_ray_count), sizeof(uint32_t)));
        h_params.abandoned_ray_count = reinterpret_cast<uint32_t *>(d_abandoned_ray_count);
    }
    CUDA_CHECK(cudaMemset(reinterpret_cast<void *>(d_abandoned_ray_count), 0, sizeof(uint32_t)));
}

void OptiX8Backend::zeroScatterBuffers() {
    const size_t total_bytes = outgoing_components * current_flux_slot_count * current_band_count * sizeof(double);
    if (total_bytes == 0) return;

    if (d_scatter_buff_top)    CUDA_CHECK(cudaMemset(reinterpret_cast<void *>(d_scatter_buff_top),    0, total_bytes));
    if (d_scatter_buff_bottom) CUDA_CHECK(cudaMemset(reinterpret_cast<void *>(d_scatter_buff_bottom), 0, total_bytes));
    if (d_forward_scatter)     CUDA_CHECK(cudaMemset(reinterpret_cast<void *>(d_forward_scatter),     0, current_primitive_count * current_band_count * sizeof(float)));
}

void OptiX8Backend::zeroCameraPixelBuffers(const helios::int2 &resolution) {
    const size_t Npixels = (size_t)resolution.x * resolution.y;
    if (Npixels == 0) return;

    reallocDevice(d_camera_pixel_label, Npixels * sizeof(uint32_t));
    reallocDevice(d_camera_pixel_depth,  Npixels * sizeof(float));
    CUDA_CHECK(cudaMemset(reinterpret_cast<void *>(d_camera_pixel_label), 0, Npixels * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(reinterpret_cast<void *>(d_camera_pixel_depth),  0, Npixels * sizeof(float)));

    h_params.camera_pixel_label = reinterpret_cast<uint32_t *>(d_camera_pixel_label);
    h_params.camera_pixel_depth = reinterpret_cast<float *>(d_camera_pixel_depth);

    // The class of the spectral texture seen in each pixel, recorded only when some primitive has a spectral texture
    if (h_params.Npalette_entries > 0) {
        reallocDevice(d_camera_pixel_class, Npixels * sizeof(uint32_t));
        CUDA_CHECK(cudaMemset(reinterpret_cast<void *>(d_camera_pixel_class), 0, Npixels * sizeof(uint32_t)));
        camera_pixel_class_count = Npixels;
    } else {
        freeCUdeviceptr(d_camera_pixel_class);
        camera_pixel_class_count = 0;
    }
    h_params.camera_pixel_class = reinterpret_cast<uint32_t *>(d_camera_pixel_class);
}

void OptiX8Backend::getCameraPixelSpectralClasses(std::vector<uint> &pixel_classes, const helios::int2 &resolution) {
    const size_t Npixels = (size_t)resolution.x * resolution.y;
    if (!d_camera_pixel_class || camera_pixel_class_count != Npixels || Npixels == 0) {
        helios_runtime_error("ERROR (OptiX8Backend::getCameraPixelSpectralClasses): No classes of spectral textures were recorded for a " + std::to_string(resolution.x) + " x " + std::to_string(resolution.y) +
                             " camera. They are recorded by the pixel-label launch when some primitive has a spectral texture.");
    }
    const std::vector<uint32_t> classes = downloadUInt32(d_camera_pixel_class, Npixels);
    pixel_classes.assign(classes.begin(), classes.end());
}

void OptiX8Backend::copyScatterToRadiation() {
    // The scattered radiation is summed in double precision and launched in single precision
    const size_t total = outgoing_components * current_flux_slot_count * current_band_count;
    if (d_scatter_buff_top && d_radiation_out_top) {
        copyDoubleToFloat(d_scatter_buff_top, d_radiation_out_top, total);
    }
    if (d_scatter_buff_bottom && d_radiation_out_bottom) {
        copyDoubleToFloat(d_scatter_buff_bottom, d_radiation_out_bottom, total);
    }
}

void OptiX8Backend::copyDoubleToFloat(CUdeviceptr source, CUdeviceptr destination, size_t count) {
    if (count == 0) {
        return;
    }
    if (d_raygen_records == 0) {
        helios_runtime_error("ERROR (OptiX8Backend::copyDoubleToFloat): The shader binding table has not been built. updateGeometry() must be called before the radiation is copied.");
    }
    OptixShaderBindingTable narrow_sbt = sbt;
    narrow_sbt.raygenRecord = d_raygen_record_narrow;
    h_params.narrow_source      = reinterpret_cast<const double *>(source);
    h_params.narrow_destination = reinterpret_cast<float *>(destination);
    for (size_t offset = 0; offset < count; offset += max_threads_per_launch) {
        h_params.narrow_offset = offset;
        uploadLaunchParams();
        OPTIX_CHECK(optixLaunch(optix_pipeline, cuda_stream, d_params, sizeof(OptiX8LaunchParams), &narrow_sbt,
                                static_cast<unsigned int>(std::min<size_t>(count - offset, max_threads_per_launch)), 1u, 1u));
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream));
    }
}

void OptiX8Backend::requireOutgoingUploadFits(const char *caller, size_t top_count, size_t bottom_count) const {
    // The device buffers hold one value per outgoing component, flux slot and band (see updateMaterials()); a larger upload would be written past their end
    const size_t capacity = outgoing_components * current_flux_slot_count * current_band_count;
    if (top_count > capacity || bottom_count > capacity) {
        helios_runtime_error(std::string("ERROR (OptiX8Backend::") + caller + "): The outgoing radiation to upload holds " + std::to_string(top_count) + " and " + std::to_string(bottom_count) + " values, but the device buffers hold " +
                             std::to_string(capacity) + " (" + std::to_string(outgoing_components) + " component(s), " + std::to_string(current_flux_slot_count) + " flux slots, " + std::to_string(current_band_count) +
                             " bands). updateGeometry() and updateMaterials() must be called for the current geometry before the outgoing radiation is uploaded.");
    }
}

void OptiX8Backend::uploadRadiationOut(const std::vector<float> &radiation_out_top,
                                        const std::vector<float> &radiation_out_bottom) {
    requireOutgoingUploadFits("uploadRadiationOut", radiation_out_top.size(), radiation_out_bottom.size());
    if (!radiation_out_top.empty() && d_radiation_out_top) {
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_radiation_out_top),
                              radiation_out_top.data(),
                              radiation_out_top.size() * sizeof(float),
                              cudaMemcpyHostToDevice));
    }
    if (!radiation_out_bottom.empty() && d_radiation_out_bottom) {
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_radiation_out_bottom),
                              radiation_out_bottom.data(),
                              radiation_out_bottom.size() * sizeof(float),
                              cudaMemcpyHostToDevice));
    }
}

void OptiX8Backend::uploadVertexRadiationOut(const std::vector<float> &vertex_radiation_out_top,
                                             const std::vector<float> &vertex_radiation_out_bottom) {
    if (vertex_radiation_out_top.empty() || vertex_radiation_out_bottom.empty()) {
        return; // camera flux smoothing is disabled, so there is nothing for the camera program to read
    }

    const size_t top_bytes    = vertex_radiation_out_top.size() * sizeof(float);
    const size_t bottom_bytes = vertex_radiation_out_bottom.size() * sizeof(float);

    // The buffers are [component][field][vertex][launch band]
    const size_t values_per_vertex = outgoing_components * current_flux_field_count * current_launch_band_count;
    if (values_per_vertex == 0 || vertex_radiation_out_top.size() % values_per_vertex != 0 || bottom_bytes != top_bytes) {
        helios_runtime_error("ERROR (OptiX8Backend::uploadVertexRadiationOut): The vertex outgoing radiation holds " + std::to_string(vertex_radiation_out_top.size()) + " and " + std::to_string(vertex_radiation_out_bottom.size()) +
                             " values, which is not a whole number of vertices for " + std::to_string(outgoing_components) + " component(s), " + std::to_string(current_flux_field_count) + " field(s) and " +
                             std::to_string(current_launch_band_count) + " launched band(s).");
    }

    reallocDevice(d_vertex_radiation_out_top, top_bytes);
    reallocDevice(d_vertex_radiation_out_bottom, bottom_bytes);

    CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_vertex_radiation_out_top), vertex_radiation_out_top.data(), top_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_vertex_radiation_out_bottom), vertex_radiation_out_bottom.data(), bottom_bytes, cudaMemcpyHostToDevice));

    h_params.vertex_radiation_out_top    = reinterpret_cast<float *>(d_vertex_radiation_out_top);
    h_params.vertex_radiation_out_bottom = reinterpret_cast<float *>(d_vertex_radiation_out_bottom);
    h_params.vertex_field_stride = static_cast<uint32_t>(vertex_radiation_out_top.size() / values_per_vertex);
}

void OptiX8Backend::uploadVertexNormals(const std::vector<float> &vertex_normals) {
    if (vertex_normals.size() % 3 != 0) {
        helios_runtime_error("ERROR (OptiX8Backend::uploadVertexNormals): The vertex normals hold " + std::to_string(vertex_normals.size()) + " values, which is not three per vertex.");
    }
    if (vertex_normals.empty()) {
        freeCUdeviceptr(d_vertex_normals);
        h_params.vertex_normals = nullptr;
        h_params.vertex_normal_count = 0;
        return;
    }

    const size_t bytes = vertex_normals.size() * sizeof(float);
    reallocDevice(d_vertex_normals, bytes);
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_vertex_normals), vertex_normals.data(), bytes, cudaMemcpyHostToDevice));
    h_params.vertex_normals = reinterpret_cast<float *>(d_vertex_normals);
    h_params.vertex_normal_count = static_cast<uint32_t>(vertex_normals.size() / 3);
}

void OptiX8Backend::getNormalMapMoments(std::vector<float> &moments) {
    moments.assign(normal_map_moment_count, 0.f);
    if (normal_map_moment_count > 0) {
        CUDA_CHECK(cudaMemcpy(moments.data(), reinterpret_cast<void *>(d_normal_map_moments), normal_map_moment_count * sizeof(float), cudaMemcpyDeviceToHost));
    }
}

void OptiX8Backend::uploadVertexNormalMapMoments(const std::vector<float> &vertex_moments) {
    if (vertex_moments.size() % 6 != 0) {
        helios_runtime_error("ERROR (OptiX8Backend::uploadVertexNormalMapMoments): The vertex moments hold " + std::to_string(vertex_moments.size()) + " values, which is not three per face of each vertex and band.");
    }
    if (vertex_moments.empty()) {
        freeCUdeviceptr(d_vertex_normal_map_moments);
        h_params.vertex_normal_map_moments = nullptr;
        return;
    }
    const size_t bytes = vertex_moments.size() * sizeof(float);
    reallocDevice(d_vertex_normal_map_moments, bytes);
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_vertex_normal_map_moments), vertex_moments.data(), bytes, cudaMemcpyHostToDevice));
    h_params.vertex_normal_map_moments = reinterpret_cast<const float *>(d_vertex_normal_map_moments);
}

void OptiX8Backend::zeroCameraScatterBuffers(size_t launch_band_count) {
    const size_t Nprims = current_primitive_count;
    if (Nprims == 0 || launch_band_count == 0 || current_camera_count == 0) return;

    // One [prim][band] block per camera, so each camera accumulates scatter weighted by its own response, and one set of
    // them per outgoing component
    const size_t bytes = outgoing_components * current_camera_count * current_flux_slot_count * launch_band_count * sizeof(float);
    reallocDevice(d_scatter_buff_top_cam,    bytes);
    reallocDevice(d_scatter_buff_bottom_cam, bytes);
    CUDA_CHECK(cudaMemset(reinterpret_cast<void *>(d_scatter_buff_top_cam),    0, bytes));
    CUDA_CHECK(cudaMemset(reinterpret_cast<void *>(d_scatter_buff_bottom_cam), 0, bytes));

    h_params.scatter_buff_top_cam    = reinterpret_cast<float *>(d_scatter_buff_top_cam);
    h_params.scatter_buff_bottom_cam = reinterpret_cast<float *>(d_scatter_buff_bottom_cam);
    current_launch_band_count        = launch_band_count;
    camera_scatter_buffer_bytes      = bytes;

    // The radiation reaching primitives with a spectral texture, which cameras need to see their classes: [face][source slot][prim][band]
    if (h_params.Npalette_entries > 0) {
        spectral_incident_count = 2 * (current_source_count + 1) * current_flux_slot_count * launch_band_count;
        reallocDevice(d_spectral_incident, spectral_incident_count * sizeof(float));
        CUDA_CHECK(cudaMemset(reinterpret_cast<void *>(d_spectral_incident), 0, spectral_incident_count * sizeof(float)));
    } else {
        freeCUdeviceptr(d_spectral_incident);
        spectral_incident_count = 0;
    }
    h_params.spectral_incident = reinterpret_cast<float *>(d_spectral_incident);
}

void OptiX8Backend::requireCameraScatterBuffersSized(const char *caller, size_t launch_band_count) const {
    if (current_camera_count == 0) {
        return; // The kernels loop over zero cameras and never touch the camera-scatter buffers
    }
    const size_t required_bytes = outgoing_components * current_camera_count * current_flux_slot_count * launch_band_count * sizeof(float);
    if (!d_scatter_buff_top_cam || !d_scatter_buff_bottom_cam || camera_scatter_buffer_bytes != required_bytes) {
        helios_runtime_error(std::string("ERROR (OptiX8Backend::") + caller + "): The camera-weighted scatter buffers hold " + std::to_string(camera_scatter_buffer_bytes) + " bytes, but " +
                             std::to_string(current_camera_count) + " camera(s) x " + std::to_string(current_flux_slot_count) + " flux slots x " + std::to_string(launch_band_count) +
                             " launched band(s) require " + std::to_string(required_bytes) + ". zeroCameraScatterBuffers() must be called for the current camera set before rays are launched.");
    }
}

void OptiX8Backend::requireWhiteReferenceBuffersSized(const char *caller, size_t launch_band_count) const {
    if (current_camera_count == 0) {
        return; // The kernels loop over zero cameras and never touch the white reference buffers
    }
    const size_t required_bytes = current_camera_count * current_primitive_count * launch_band_count * sizeof(float);
    if (!d_white_reference_top_cam || !d_white_reference_bottom_cam || white_reference_buffer_bytes != required_bytes) {
        helios_runtime_error(std::string("ERROR (OptiX8Backend::") + caller + "): The white reference buffers hold " + std::to_string(white_reference_buffer_bytes) + " bytes, but " +
                             std::to_string(current_camera_count) + " camera(s) x " + std::to_string(current_primitive_count) + " primitives x " + std::to_string(launch_band_count) +
                             " launched band(s) require " + std::to_string(required_bytes) + ". zeroRadiationBuffers() must be called for the current camera set before rays are launched.");
    }
}

void OptiX8Backend::getDirectFluxResults(std::vector<float> &direct_flux, size_t launch_band_count) {
    const size_t count = current_source_count * current_flux_slot_count * launch_band_count;
    if (!d_radiation_specular || radiation_specular_buffer_bytes != count * sizeof(float)) {
        helios_runtime_error("ERROR (OptiX8Backend::getDirectFluxResults): The direct radiation reaching the primitives holds " + std::to_string(radiation_specular_buffer_bytes) + " bytes, but " + std::to_string(current_source_count) +
                             " source(s), " + std::to_string(current_primitive_count) + " primitives and " + std::to_string(launch_band_count) + " launched band(s) require " + std::to_string(count * sizeof(float)) +
                             ". updateMaterials() must ask for it to be recorded, and zeroRadiationBuffers() be called, before the direct launch.");
    }
    direct_flux = downloadFloat(d_radiation_specular, count);
}

void OptiX8Backend::requireSpecularBufferSized(const char *caller, const RayTracingLaunchParams &launch_params) const {
    if (launch_params.specular_reflection_enabled == 0 || current_source_count == 0) {
        return; // The kernels do not read radiation_specular
    }
    const size_t required_bytes = current_source_count * current_flux_slot_count * launch_params.num_bands_launch * sizeof(float);
    if (!d_radiation_specular || radiation_specular_buffer_bytes != required_bytes) {
        helios_runtime_error(std::string("ERROR (OptiX8Backend::") + caller + "): The surface layers' reflection of direct radiation is read in this launch, but radiation_specular holds " + std::to_string(radiation_specular_buffer_bytes) +
                             " bytes instead of the " + std::to_string(required_bytes) +
                             " its sources, primitives and launched bands require. updateMaterials() must report surface layers, and zeroRadiationBuffers() be called, before rays are launched.");
    }
}

void OptiX8Backend::uploadSourceFluxes(const std::vector<float> &fluxes) {
    freeCUdeviceptr(d_source_fluxes);
    if (!fluxes.empty()) {
        const size_t bytes = fluxes.size() * sizeof(float);
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_source_fluxes), bytes));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_source_fluxes), fluxes.data(), bytes, cudaMemcpyHostToDevice));
    }
    // Assign unconditionally so an empty upload yields nullptr (not a dangling freed pointer that
    // would defeat the device-side null guards).
    h_params.source_fluxes = reinterpret_cast<float *>(d_source_fluxes);
}

void OptiX8Backend::uploadSourceFluxesCam(const std::vector<float> & /*fluxes_cam*/) {
    // No-op, as in the OptiX 6 backend. The camera weights of the source fluxes are uploaded with the sources in updateSources(),
    // laid out [source][launched band][camera] for every camera, which is what the direct miss program reads. The per-camera
    // [source][launched band] slice passed here before a camera launch is only used by the Vulkan backend; uploading it here
    // would overwrite that buffer with a differently laid out one.
}

// ---------------------------------------------------------------------------
// Diagnostics
// ---------------------------------------------------------------------------

void OptiX8Backend::queryGPUMemory() const {
    size_t free_bytes  = 0;
    size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const float free_mb  = static_cast<float>(free_bytes)  / (1024.0f * 1024.0f);
    const float total_mb = static_cast<float>(total_bytes) / (1024.0f * 1024.0f);
    std::cout << "GPU memory: " << free_mb << " MB free / " << total_mb << " MB total" << std::endl;
}

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------

void OptiX8Backend::freeCUdeviceptr(CUdeviceptr &ptr) {
    if (ptr) {
        cudaFree(reinterpret_cast<void *>(ptr));
        ptr = 0;
    }
}

void OptiX8Backend::freeGeometryBuffers() {
    freeCUdeviceptr(d_transform_matrix);
    freeCUdeviceptr(d_primitive_type);
    freeCUdeviceptr(d_primitive_positions);
    freeCUdeviceptr(d_primitive_uuid_arr);
    freeCUdeviceptr(d_primitiveID);
    freeCUdeviceptr(d_object_subdivisions);
    freeCUdeviceptr(d_twosided_flag);
    freeCUdeviceptr(d_periodic_excluded);
    freeCUdeviceptr(d_smoothing_vertex_indices);
    freeCUdeviceptr(d_vertex_normals);
    h_params.vertex_normals = nullptr;
    h_params.vertex_normal_count = 0;
    freeCUdeviceptr(d_vertex_normal_map_moments);
    h_params.vertex_normal_map_moments = nullptr;
    freeCUdeviceptr(d_bbox_vertices);
    freeCUdeviceptr(d_mask_data);
    freeCUdeviceptr(d_mask_offsets);
    freeCUdeviceptr(d_mask_sizes);
    freeCUdeviceptr(d_mask_IDs);
    freeCUdeviceptr(d_uv_data);
    freeCUdeviceptr(d_uv_IDs);
    freeCUdeviceptr(d_class_map_data);
    freeCUdeviceptr(d_class_map_offsets);
    freeCUdeviceptr(d_class_map_sizes);
    freeCUdeviceptr(d_class_map_IDs);
    freeCUdeviceptr(d_normal_maps);
    freeCUdeviceptr(d_normal_map_slots);
    freeCUdeviceptr(d_normal_map_moments);
    freeCUdeviceptr(d_aabbs);
    freeCUdeviceptr(d_gas_output);
    gas_handle = 0;
}

void OptiX8Backend::freeMaterialBuffers() {
    freeCUdeviceptr(d_optical_row);
    freeCUdeviceptr(d_rho);
    freeCUdeviceptr(d_tau);
    freeCUdeviceptr(d_rho_cam);
    freeCUdeviceptr(d_tau_cam);
    freeCUdeviceptr(d_white_reference_cam);
    freeCUdeviceptr(d_glass_n);
    freeCUdeviceptr(d_glass_KL);
    freeCUdeviceptr(d_is_glass);
    freeCUdeviceptr(d_surface_model);
    freeCUdeviceptr(d_surface_model_band_table);
    freeCUdeviceptr(d_surface_layer_tables);
    freeCUdeviceptr(d_palette_offset);
    freeCUdeviceptr(d_palette_band_active);
    freeCUdeviceptr(d_spectral_incident);
    spectral_incident_count = 0;
    freeCUdeviceptr(d_class_flux_offset);
    freeCUdeviceptr(d_class_flux);
    freeCUdeviceptr(d_camera_pixel_class);
    camera_pixel_class_count = 0;
    h_params.camera_pixel_class = nullptr;
    freeCUdeviceptr(d_vertex_spectral);
    h_params.vertex_spectral = nullptr;
    h_params.vertex_spectral_layers = 0;
    h_params.vertex_spectral_count = 0;
    // Reallocated by zeroCameraScatterBuffers() and uploadSpectralCameraFlux() only when there are cameras, so they must not keep pointing at the freed memory
    h_params.spectral_incident = nullptr;
    h_params.class_flux_offset = nullptr;
    h_params.class_flux        = nullptr;
    h_params.class_flux_slots  = 0;
}

void OptiX8Backend::reallocDevice(CUdeviceptr &ptr, size_t bytes) {
    freeCUdeviceptr(ptr);
    if (bytes > 0) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&ptr), bytes));
    }
}

std::vector<float> OptiX8Backend::downloadFloat(CUdeviceptr ptr, size_t count) const {
    std::vector<float> result(count);
    CUDA_CHECK(cudaMemcpy(result.data(), reinterpret_cast<const void *>(ptr),
                          count * sizeof(float), cudaMemcpyDeviceToHost));
    return result;
}

std::vector<float> OptiX8Backend::downloadDoubleAsFloat(CUdeviceptr ptr, size_t count) {
    // Rounded on the device a part at a time, which takes much less time for large scenes than downloading the doubles
    constexpr size_t max_staging_count = size_t(1) << 22;
    if (count == 0) {
        return {};
    }
    const size_t staging_count = std::min(count, max_staging_count);
    if (narrow_staging_count < staging_count) {
        narrow_staging_count = 0;
        reallocDevice(d_narrow_staging, staging_count * sizeof(float));
        narrow_staging_count = staging_count;
    }
    std::vector<float> result(count);
    for (size_t offset = 0; offset < count; offset += staging_count) {
        const size_t part_count = std::min(staging_count, count - offset);
        copyDoubleToFloat(ptr + offset * sizeof(double), d_narrow_staging, part_count);
        CUDA_CHECK(cudaMemcpy(result.data() + offset, reinterpret_cast<const void *>(d_narrow_staging),
                              part_count * sizeof(float), cudaMemcpyDeviceToHost));
    }
    return result;
}

std::vector<uint32_t> OptiX8Backend::downloadUInt32(CUdeviceptr ptr, size_t count) const {
    std::vector<uint32_t> result(count);
    CUDA_CHECK(cudaMemcpy(result.data(), reinterpret_cast<const void *>(ptr),
                          count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    return result;
}

void OptiX8Backend::buildAABBs(const RayTracingGeometry &geometry) {
    const uint32_t Nprims  = static_cast<uint32_t>(geometry.primitive_count);
    const uint32_t Nbboxes = static_cast<uint32_t>(geometry.bboxes.UUIDs.size());
    const uint32_t Ntotal  = Nprims + Nbboxes;
    if (Ntotal == 0) return;

    std::vector<OptixAabb> aabbs(Ntotal);
    const float eps = 1e-5f;

    auto store_aabb = [&](uint32_t pos, float mn_x, float mn_y, float mn_z,
                                        float mx_x, float mx_y, float mx_z) {
        if (mx_x - mn_x < eps) { mn_x -= eps; mx_x += eps; }
        if (mx_y - mn_y < eps) { mn_y -= eps; mx_y += eps; }
        if (mx_z - mn_z < eps) { mn_z -= eps; mx_z += eps; }
        aabbs[pos] = {mn_x, mn_y, mn_z, mx_x, mx_y, mx_z};
    };

    // Real primitives — AABB computed via canonical-space vertices + transform matrix
    for (uint32_t pos = 0; pos < Nprims; pos++) {
        const float *T    = &geometry.transform_matrices[pos * 16];
        const uint32_t pt = geometry.primitive_types[pos];

        float mn_x = FLT_MAX, mn_y = FLT_MAX, mn_z = FLT_MAX;
        float mx_x = -FLT_MAX, mx_y = -FLT_MAX, mx_z = -FLT_MAX;

        auto expand = [&](float x, float y, float z) {
            const float wx = T[0]*x + T[1]*y + T[2]*z + T[3];
            const float wy = T[4]*x + T[5]*y + T[6]*z + T[7];
            const float wz = T[8]*x + T[9]*y + T[10]*z + T[11];
            if (wx < mn_x) mn_x = wx; if (wx > mx_x) mx_x = wx;
            if (wy < mn_y) mn_y = wy; if (wy > mx_y) mx_y = wy;
            if (wz < mn_z) mn_z = wz; if (wz > mx_z) mx_z = wz;
        };

        if (pt == 0 || pt == 3) { // Patch or Tile: canonical space [-0.5, 0.5]^2
            expand(-0.5f, -0.5f, 0.f); expand( 0.5f, -0.5f, 0.f);
            expand(-0.5f,  0.5f, 0.f); expand( 0.5f,  0.5f, 0.f);
        } else if (pt == 1) { // Triangle: (0,0,0)-(0,1,0)-(1,1,0)
            expand(0.f, 0.f, 0.f); expand(0.f, 1.f, 0.f); expand(1.f, 1.f, 0.f);
        } else if (pt == 2) { // Disk: bounding box of unit circle
            expand(-0.5f, -0.5f, 0.f); expand( 0.5f, -0.5f, 0.f);
            expand(-0.5f,  0.5f, 0.f); expand( 0.5f,  0.5f, 0.f);
        } else {
            helios_runtime_error("ERROR (OptiX8Backend::buildAABBs): Primitive at position " + std::to_string(pos) + " has type " + std::to_string(pt) + ", which this backend cannot trace.");
        }

        store_aabb(pos, mn_x, mn_y, mn_z, mx_x, mx_y, mx_z);
    }

    // Bbox faces: AABB from actual world-space vertices (4 vertices per face), padded so that a ray starting closer to a face
    // than its minimum distance still reaches the intersection program, which wraps it when it is leaving the domain
    for (uint32_t b = 0; b < Nbboxes; b++) {
        float mn_x = FLT_MAX, mn_y = FLT_MAX, mn_z = FLT_MAX;
        float mx_x = -FLT_MAX, mx_y = -FLT_MAX, mx_z = -FLT_MAX;
        float max_abs_coordinate = 0.f;
        for (int v = 0; v < 4; v++) {
            const helios::vec3 &vtx = geometry.bboxes.vertices[b * 4 + v];
            mn_x = std::min(mn_x, vtx.x); mx_x = std::max(mx_x, vtx.x);
            mn_y = std::min(mn_y, vtx.y); mx_y = std::max(mx_y, vtx.y);
            mn_z = std::min(mn_z, vtx.z); mx_z = std::max(mx_z, vtx.z);
            max_abs_coordinate = std::max({max_abs_coordinate, std::fabs(vtx.x), std::fabs(vtx.y), std::fabs(vtx.z)});
        }
        const float pad = 1e-3f + 1e-6f * max_abs_coordinate;
        store_aabb(Nprims + b, mn_x - pad, mn_y - pad, mn_z - pad, mx_x + pad, mx_y + pad, mx_z + pad);
    }

    const size_t aabb_bytes = Ntotal * sizeof(OptixAabb);
    reallocDevice(d_aabbs, aabb_bytes);
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_aabbs), aabbs.data(), aabb_bytes, cudaMemcpyHostToDevice));
}

void OptiX8Backend::buildGAS(uint32_t Nprimitives) {
    if (d_gas_output) { cudaFree(reinterpret_cast<void *>(d_gas_output)); d_gas_output = 0; }
    gas_handle = 0;

    if (Nprimitives == 0 || !d_aabbs) return;

    // The direct-ray any-hit program multiplies the ray's transmittance by that of each translucent cover it passes, which
    // is only right if it runs once per intersection. Without this flag OptiX may call it more than once.
    const unsigned int build_flags[]       = {OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL};
    OptixBuildInputCustomPrimitiveArray ca = {};
    ca.aabbBuffers    = &d_aabbs;
    ca.numPrimitives  = Nprimitives;
    ca.strideInBytes  = sizeof(OptixAabb);
    ca.flags          = build_flags;
    ca.numSbtRecords  = 1;

    OptixBuildInput bi = {};
    bi.type                    = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    bi.customPrimitiveArray    = ca;

    OptixAccelBuildOptions opts = {};
    opts.buildFlags = OPTIX_BUILD_FLAG_ALLOW_COMPACTION | OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    opts.operation  = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes sizes = {};
    OPTIX_CHECK(optixAccelComputeMemoryUsage(optix_context, &opts, &bi, 1, &sizes));

    CUdeviceptr d_temp = 0, d_pre_compact = 0, d_compact_size = 0;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_temp),         sizes.tempSizeInBytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_pre_compact),  sizes.outputSizeInBytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_compact_size), sizeof(uint64_t)));

    OptixAccelEmitDesc emit = {};
    emit.type   = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
    emit.result = d_compact_size;

    OPTIX_CHECK(optixAccelBuild(optix_context, cuda_stream, &opts, &bi, 1,
                                d_temp, sizes.tempSizeInBytes,
                                d_pre_compact, sizes.outputSizeInBytes,
                                &gas_handle, &emit, 1));
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream));

    uint64_t compact_size = 0;
    CUDA_CHECK(cudaMemcpy(&compact_size, reinterpret_cast<const void *>(d_compact_size),
                          sizeof(uint64_t), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_gas_output), compact_size));
    OPTIX_CHECK(optixAccelCompact(optix_context, cuda_stream, gas_handle, d_gas_output, compact_size, &gas_handle));
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream));

    CUDA_CHECK(cudaFree(reinterpret_cast<void *>(d_temp)));
    CUDA_CHECK(cudaFree(reinterpret_cast<void *>(d_pre_compact)));
    CUDA_CHECK(cudaFree(reinterpret_cast<void *>(d_compact_size)));

    h_params.traversable = gas_handle;
}

void OptiX8Backend::buildSBT() {
    if (d_raygen_records)   { cudaFree(reinterpret_cast<void *>(d_raygen_records));   d_raygen_records   = 0; }
    if (d_miss_records)     { cudaFree(reinterpret_cast<void *>(d_miss_records));     d_miss_records     = 0; }
    if (d_hitgroup_records) { cudaFree(reinterpret_cast<void *>(d_hitgroup_records)); d_hitgroup_records = 0; }

    // Raygen records: header only (no data), one per raygen program
    struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) RaygenRecord {
        char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    };
    constexpr int N_rg = 7;
    std::vector<RaygenRecord> rg_recs(N_rg);
    OPTIX_CHECK(optixSbtRecordPackHeader(pg_raygen_direct,      &rg_recs[0]));
    OPTIX_CHECK(optixSbtRecordPackHeader(pg_raygen_diffuse,     &rg_recs[1]));
    OPTIX_CHECK(optixSbtRecordPackHeader(pg_raygen_camera,      &rg_recs[2]));
    OPTIX_CHECK(optixSbtRecordPackHeader(pg_raygen_pixel_label, &rg_recs[3]));
    OPTIX_CHECK(optixSbtRecordPackHeader(pg_raygen_direct_dual,  &rg_recs[4]));
    OPTIX_CHECK(optixSbtRecordPackHeader(pg_raygen_diffuse_dual, &rg_recs[5]));
    OPTIX_CHECK(optixSbtRecordPackHeader(pg_raygen_narrow,       &rg_recs[6]));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_raygen_records), N_rg * sizeof(RaygenRecord)));
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_raygen_records), rg_recs.data(),
                          N_rg * sizeof(RaygenRecord), cudaMemcpyHostToDevice));

    // Cache individual record device pointers (used to select raygen per launch type)
    d_raygen_record_direct      = d_raygen_records;
    d_raygen_record_diffuse     = d_raygen_records + 1 * sizeof(RaygenRecord);
    d_raygen_record_camera      = d_raygen_records + 2 * sizeof(RaygenRecord);
    d_raygen_record_pixel_label = d_raygen_records + 3 * sizeof(RaygenRecord);
    d_raygen_record_direct_dual  = d_raygen_records + 4 * sizeof(RaygenRecord);
    d_raygen_record_diffuse_dual = d_raygen_records + 5 * sizeof(RaygenRecord);
    d_raygen_record_narrow       = d_raygen_records + 6 * sizeof(RaygenRecord);

    // Miss records: header only, one per miss program (see DUAL_FIELD_SBT_OFFSET for their order)
    struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) MissRecord {
        char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    };
    constexpr int N_ms = 7;
    std::vector<MissRecord> ms_recs(N_ms);
    OPTIX_CHECK(optixSbtRecordPackHeader(pg_miss_direct,      &ms_recs[0]));
    OPTIX_CHECK(optixSbtRecordPackHeader(pg_miss_diffuse,     &ms_recs[1]));
    OPTIX_CHECK(optixSbtRecordPackHeader(pg_miss_camera,      &ms_recs[2]));
    OPTIX_CHECK(optixSbtRecordPackHeader(pg_miss_pixel_label, &ms_recs[3]));
    OPTIX_CHECK(optixSbtRecordPackHeader(pg_miss_camera_shadow, &ms_recs[4]));
    OPTIX_CHECK(optixSbtRecordPackHeader(pg_miss_direct_dual,  &ms_recs[DUAL_FIELD_SBT_OFFSET + 1]));
    OPTIX_CHECK(optixSbtRecordPackHeader(pg_miss_diffuse_dual, &ms_recs[DUAL_FIELD_SBT_OFFSET + 2]));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_miss_records), N_ms * sizeof(MissRecord)));
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_miss_records), ms_recs.data(),
                          N_ms * sizeof(MissRecord), cudaMemcpyHostToDevice));

    // Hit group records, one per ray type. The hit programs read everything they need from the launch parameters, so a record
    // holds only its header.
    struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) HitRecord {
        char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    };
    constexpr int N_hg = 6;
    std::vector<HitRecord> hg_recs(N_hg);
    OPTIX_CHECK(optixSbtRecordPackHeader(pg_hit_direct,      &hg_recs[0]));
    OPTIX_CHECK(optixSbtRecordPackHeader(pg_hit_diffuse,     &hg_recs[1]));
    OPTIX_CHECK(optixSbtRecordPackHeader(pg_hit_camera,      &hg_recs[2]));
    OPTIX_CHECK(optixSbtRecordPackHeader(pg_hit_pixel_label, &hg_recs[3]));
    OPTIX_CHECK(optixSbtRecordPackHeader(pg_hit_direct_dual,  &hg_recs[DUAL_FIELD_SBT_OFFSET]));
    OPTIX_CHECK(optixSbtRecordPackHeader(pg_hit_diffuse_dual, &hg_recs[DUAL_FIELD_SBT_OFFSET + 1]));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_hitgroup_records), N_hg * sizeof(HitRecord)));
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(d_hitgroup_records), hg_recs.data(),
                          N_hg * sizeof(HitRecord), cudaMemcpyHostToDevice));

    sbt = {};
    sbt.raygenRecord                = d_raygen_records; // updated per-launch type
    sbt.missRecordBase              = d_miss_records;
    sbt.missRecordStrideInBytes     = static_cast<uint32_t>(sizeof(MissRecord));
    sbt.missRecordCount             = N_ms;
    sbt.hitgroupRecordBase          = d_hitgroup_records;
    sbt.hitgroupRecordStrideInBytes = static_cast<uint32_t>(sizeof(HitRecord));
    sbt.hitgroupRecordCount         = N_hg;
}

void OptiX8Backend::uploadLaunchParams() {
    CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void *>(d_params), &h_params,
                               sizeof(OptiX8LaunchParams), cudaMemcpyHostToDevice, cuda_stream));
}

void OptiX8Backend::applyLaunchParams(const RayTracingLaunchParams &params) {
    h_params.launch_offset          = params.launch_offset;
    h_params.random_seed            = params.random_seed;
    h_params.Nbands_global          = params.num_bands_global;
    h_params.Nbands_launch          = params.num_bands_launch;
    h_params.launch_face            = params.launch_face;
    h_params.specular_reflection_enabled = params.specular_reflection_enabled;
    h_params.normal_map_direct = params.normal_map_direct;
    h_params.camera_direct_per_pixel = params.camera_direct_per_pixel;
    h_params.camera_direct_all = params.camera_direct_all;
    h_params.below_horizon_diffuse_enabled = params.below_horizon_diffuse_enabled;
    h_params.camera_ID              = params.camera_id;
    h_params.camera_position        = make_float3(params.camera_position.x, params.camera_position.y, params.camera_position.z);
    h_params.camera_tile            = ::make_int2(params.camera_tile.x, params.camera_tile.y);
    h_params.camera_direction       = make_float2(params.camera_direction.x, params.camera_direction.y);
    h_params.camera_focal_length    = params.camera_focal_length;
    h_params.camera_lens_diameter   = params.camera_lens_diameter;
    h_params.FOV_aspect_ratio       = params.camera_fov_aspect;
    h_params.camera_viewplane_length= params.camera_viewplane_length;
    h_params.camera_pixel_offset.x    = params.camera_pixel_offset.x;
    h_params.camera_pixel_offset.y    = params.camera_pixel_offset.y;
    h_params.camera_resolution_full.x = params.camera_resolution_full.x;
    h_params.camera_resolution_full.y = params.camera_resolution_full.y;
}

std::string OptiX8Backend::findDeviceCodeFile() const {
    // OptiX 8 uses either PTX or OptixIR (.optixir)
    // Use the non-throwing resolver so we can probe each candidate in order
    const std::vector<std::string> candidate_names = {
        "OptiX8DeviceCode.optixir",
        "OptiX8DeviceCode.ptx",
    };
    for (const auto &name : candidate_names) {
        auto path = helios::tryResolveFilePath("plugins/radiation/" + name);
        if (!path.empty()) {
            return path.string();
        }
    }
    helios_runtime_error(
        "ERROR (OptiX8Backend::findDeviceCodeFile): Could not find OptiX8DeviceCode.optixir or "
        "OptiX8DeviceCode.ptx in the radiation plugin asset directory. "
        "Ensure the radiation plugin was built with OptiX 8 support (HELIOS_HAVE_OPTIX8).");
    return ""; // unreachable
}

} // namespace helios
