/** \file "OptiX6Backend.cpp" OptiX 6.5 ray tracing backend implementation.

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

#include "OptiX6Backend.h"
#include "Context.h"
#include <algorithm>
#include <chrono>

using namespace helios;

// Forward declaration of error handling functions
static void sutilHandleError(RTcontext context, RTresult code, const char *file, int line);

//! Lowest major compute capability of a GPU that can run the device code, which needs double-precision atomic addition (6 = Pascal)
static constexpr int MIN_COMPUTE_CAPABILITY_MAJOR = 6;

//! Find the lowest major compute capability of the GPUs an OptiX context runs on
static RTresult lowestComputeCapabilityMajor(RTcontext context, int &compute_capability_major) {
    unsigned int device_count = 0;
    RTresult rc = rtContextGetDeviceCount(context, &device_count);
    if (rc != RT_SUCCESS) {
        return rc;
    }
    std::vector<int> devices(device_count);
    rc = rtContextGetDevices(context, devices.data());
    if (rc != RT_SUCCESS) {
        return rc;
    }
    compute_capability_major = std::numeric_limits<int>::max();
    for (int device: devices) {
        int compute_capability[2] = {0, 0};
        rc = rtDeviceGetAttribute(device, RT_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY, sizeof(compute_capability), compute_capability);
        if (rc != RT_SUCCESS) {
            return rc;
        }
        compute_capability_major = std::min(compute_capability_major, compute_capability[0]);
    }
    return RT_SUCCESS;
}

OptiX6Backend::OptiX6Backend() {
    // Constructor - initialization happens in initialize()
}

bool OptiX6Backend::probe() noexcept {
    // Cached process-wide so repeated availability checks do not re-enter the driver.
    // See VulkanComputeBackend::probe() for the rationale and the latching trade-off.
    static const bool probe_result = []() noexcept -> bool {
        if (gpuBackendsDisabledByEnvironment()) {
            return false;
        }
        try {
            RTcontext ctx = nullptr;
            RTresult rc = rtContextCreate(&ctx);
            if (rc != RT_SUCCESS) {
                return false;
            }
            // RAII guard ensures context is destroyed even if an exception occurs
            struct ContextGuard {
                RTcontext c;
                ~ContextGuard() { if (c) rtContextDestroy(c); }
            } guard{ctx};
            int compute_capability_major = 0;
            return lowestComputeCapabilityMajor(ctx, compute_capability_major) == RT_SUCCESS && compute_capability_major >= MIN_COMPUTE_CAPABILITY_MAJOR;
        } catch (...) {
            return false;
        }
    }();
    return probe_result;
}

OptiX6Backend::~OptiX6Backend() {
    if (is_initialized) {
        shutdown();
    }
}

void OptiX6Backend::initialize() {

    if (is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::initialize): Backend already initialized.");
    }

    /* Create OptiX Context */
    RT_CHECK_ERROR(rtContextCreate(&OptiX_Context));
    int compute_capability_major = 0;
    RT_CHECK_ERROR(lowestComputeCapabilityMajor(OptiX_Context, compute_capability_major));
    if (compute_capability_major < MIN_COMPUTE_CAPABILITY_MAJOR) {
        helios_runtime_error("ERROR (OptiX6Backend::initialize): A GPU in use has compute capability " + std::to_string(compute_capability_major) + ".x, but the OptiX backends need " + std::to_string(MIN_COMPUTE_CAPABILITY_MAJOR) +
                             ".0 (Pascal) or higher. Use the Vulkan backend on this GPU (build with -DFORCE_VULKAN_BACKEND=ON), or select only newer GPUs with the environment variable CUDA_VISIBLE_DEVICES.");
    }
    RT_CHECK_ERROR(rtContextSetPrintEnabled(OptiX_Context, 1));

    /* Set ray type and entry point counts */
    RT_CHECK_ERROR(rtContextSetRayTypeCount(OptiX_Context, RAYTYPE_COUNT));
    // ray types: 0=direct, 1=diffuse, 2=camera, 3=pixel_label, 4=camera shadow (traced from the camera's closest-hit toward each source),
    // 5=direct and 6=diffuse with a background radiation field

    RT_CHECK_ERROR(rtContextSetEntryPointCount(OptiX_Context, ENTRY_COUNT));
    // entry points: 0=direct_raygen, 1=diffuse_raygen, 2=camera_raygen, 3=pixel_label_raygen, 4=direct_raygen_dual, 5=diffuse_raygen_dual

    /* Declare ray type variables */
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "direct_ray_type", &direct_ray_type_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(direct_ray_type_RTvariable, RAYTYPE_DIRECT));
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "diffuse_ray_type", &diffuse_ray_type_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(diffuse_ray_type_RTvariable, RAYTYPE_DIFFUSE));
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "camera_ray_type", &camera_ray_type_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(camera_ray_type_RTvariable, RAYTYPE_CAMERA));
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "pixel_label_ray_type", &pixel_label_ray_type_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(pixel_label_ray_type_RTvariable, RAYTYPE_PIXEL_LABEL));
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "camera_shadow_ray_type", &camera_shadow_ray_type_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(camera_shadow_ray_type_RTvariable, RAYTYPE_CAMERA_SHADOW));
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "direct_dual_ray_type", &direct_dual_ray_type_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(direct_dual_ray_type_RTvariable, RAYTYPE_DIRECT_DUAL));
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "diffuse_dual_ray_type", &diffuse_dual_ray_type_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(diffuse_dual_ray_type_RTvariable, RAYTYPE_DIFFUSE_DUAL));

    /* Load ray generation programs from PTX */
    std::string ptx_path = helios::resolvePluginAsset("radiation", "cuda_compile_ptx_generated_rayGeneration.cu.ptx").string();
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, ptx_path.c_str(), "direct_raygen", &direct_raygen));
    RT_CHECK_ERROR(rtContextSetRayGenerationProgram(OptiX_Context, ENTRY_DIRECT, direct_raygen));
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, ptx_path.c_str(), "diffuse_raygen", &diffuse_raygen));
    RT_CHECK_ERROR(rtContextSetRayGenerationProgram(OptiX_Context, ENTRY_DIFFUSE, diffuse_raygen));
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, ptx_path.c_str(), "camera_raygen", &camera_raygen));
    RT_CHECK_ERROR(rtContextSetRayGenerationProgram(OptiX_Context, ENTRY_CAMERA, camera_raygen));
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, ptx_path.c_str(), "pixel_label_raygen", &pixel_label_raygen));
    RT_CHECK_ERROR(rtContextSetRayGenerationProgram(OptiX_Context, ENTRY_PIXEL_LABEL, pixel_label_raygen));
    // With a background radiation field (RayTracingGeometry::periodicDualField()), the direct and diffuse launches use these
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, ptx_path.c_str(), "direct_raygen_dual", &direct_raygen_dual));
    RT_CHECK_ERROR(rtContextSetRayGenerationProgram(OptiX_Context, ENTRY_DIRECT_DUAL, direct_raygen_dual));
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, ptx_path.c_str(), "diffuse_raygen_dual", &diffuse_raygen_dual));
    RT_CHECK_ERROR(rtContextSetRayGenerationProgram(OptiX_Context, ENTRY_DIFFUSE_DUAL, diffuse_raygen_dual));

    /* Load hit programs from PTX */
    std::string hit_ptx_path = helios::resolvePluginAsset("radiation", "cuda_compile_ptx_generated_rayHit.cu.ptx").string();
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, hit_ptx_path.c_str(), "closest_hit_direct", &closest_hit_direct));
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, hit_ptx_path.c_str(), "closest_hit_diffuse", &closest_hit_diffuse));
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, hit_ptx_path.c_str(), "closest_hit_camera", &closest_hit_camera));
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, hit_ptx_path.c_str(), "closest_hit_pixel_label", &closest_hit_pixel_label));
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, hit_ptx_path.c_str(), "miss_direct", &miss_direct));
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, hit_ptx_path.c_str(), "miss_diffuse", &miss_diffuse));
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, hit_ptx_path.c_str(), "miss_camera", &miss_camera));
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, hit_ptx_path.c_str(), "miss_pixel_label", &miss_pixel_label));
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, hit_ptx_path.c_str(), "miss_camera_shadow", &miss_camera_shadow));
    // Translucent cover (glass/plastic) any-hit programs: let direct/diffuse rays pass through covers.
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, hit_ptx_path.c_str(), "any_hit_direct", &any_hit_direct));
    // The direct and diffuse ray types of a scene with a background radiation field
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, hit_ptx_path.c_str(), "closest_hit_direct_dual", &closest_hit_direct_dual));
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, hit_ptx_path.c_str(), "closest_hit_diffuse_dual", &closest_hit_diffuse_dual));
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, hit_ptx_path.c_str(), "miss_direct_dual", &miss_direct_dual));
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, hit_ptx_path.c_str(), "miss_diffuse_dual", &miss_diffuse_dual));

    /* Set miss programs */
    RT_CHECK_ERROR(rtContextSetMissProgram(OptiX_Context, RAYTYPE_DIRECT, miss_direct));
    RT_CHECK_ERROR(rtContextSetMissProgram(OptiX_Context, RAYTYPE_DIFFUSE, miss_diffuse));
    RT_CHECK_ERROR(rtContextSetMissProgram(OptiX_Context, RAYTYPE_CAMERA, miss_camera));
    RT_CHECK_ERROR(rtContextSetMissProgram(OptiX_Context, RAYTYPE_PIXEL_LABEL, miss_pixel_label)); // sky pixels get depth -1
    RT_CHECK_ERROR(rtContextSetMissProgram(OptiX_Context, RAYTYPE_CAMERA_SHADOW, miss_camera_shadow)); // the source is reached
    RT_CHECK_ERROR(rtContextSetMissProgram(OptiX_Context, RAYTYPE_DIRECT_DUAL, miss_direct_dual));
    RT_CHECK_ERROR(rtContextSetMissProgram(OptiX_Context, RAYTYPE_DIFFUSE_DUAL, miss_diffuse_dual));

    /* Load intersection programs from PTX */
    std::string intersect_ptx_path = helios::resolvePluginAsset("radiation", "cuda_compile_ptx_generated_primitiveIntersection.cu.ptx").string();

    // Patch (rectangle) programs
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, intersect_ptx_path.c_str(), "rectangle_intersect", &rectangle_intersect));
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, intersect_ptx_path.c_str(), "rectangle_bounds", &rectangle_bounds));

    // Triangle programs
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, intersect_ptx_path.c_str(), "triangle_intersect", &triangle_intersect));
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, intersect_ptx_path.c_str(), "triangle_bounds", &triangle_bounds));

    // Disk programs
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, intersect_ptx_path.c_str(), "disk_intersect", &disk_intersect));
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, intersect_ptx_path.c_str(), "disk_bounds", &disk_bounds));

    // Tile programs
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, intersect_ptx_path.c_str(), "tile_intersect", &tile_intersect));
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, intersect_ptx_path.c_str(), "tile_bounds", &tile_bounds));

    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, intersect_ptx_path.c_str(), "bbox_intersect", &bbox_intersect));
    RT_CHECK_ERROR(rtProgramCreateFromPTXFile(OptiX_Context, intersect_ptx_path.c_str(), "bbox_bounds", &bbox_bounds));

    /* Create geometry objects for each primitive type */

    // Patch geometry
    RT_CHECK_ERROR(rtGeometryCreate(OptiX_Context, &patch_geometry));
    RT_CHECK_ERROR(rtGeometrySetBoundingBoxProgram(patch_geometry, rectangle_bounds));
    RT_CHECK_ERROR(rtGeometrySetIntersectionProgram(patch_geometry, rectangle_intersect));

    // Triangle geometry
    RT_CHECK_ERROR(rtGeometryCreate(OptiX_Context, &triangle_geometry));
    RT_CHECK_ERROR(rtGeometrySetBoundingBoxProgram(triangle_geometry, triangle_bounds));
    RT_CHECK_ERROR(rtGeometrySetIntersectionProgram(triangle_geometry, triangle_intersect));

    // Disk geometry
    RT_CHECK_ERROR(rtGeometryCreate(OptiX_Context, &disk_geometry));
    RT_CHECK_ERROR(rtGeometrySetBoundingBoxProgram(disk_geometry, disk_bounds));
    RT_CHECK_ERROR(rtGeometrySetIntersectionProgram(disk_geometry, disk_intersect));

    // Tile geometry
    RT_CHECK_ERROR(rtGeometryCreate(OptiX_Context, &tile_geometry));
    RT_CHECK_ERROR(rtGeometrySetBoundingBoxProgram(tile_geometry, tile_bounds));
    RT_CHECK_ERROR(rtGeometrySetIntersectionProgram(tile_geometry, tile_intersect));

    // Bbox geometry
    RT_CHECK_ERROR(rtGeometryCreate(OptiX_Context, &bbox_geometry));
    RT_CHECK_ERROR(rtGeometrySetBoundingBoxProgram(bbox_geometry, bbox_bounds));
    RT_CHECK_ERROR(rtGeometrySetIntersectionProgram(bbox_geometry, bbox_intersect));

    /* Create materials for each primitive type */

    // Patch material
    RT_CHECK_ERROR(rtMaterialCreate(OptiX_Context, &patch_material));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(patch_material, RAYTYPE_DIRECT, closest_hit_direct));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(patch_material, RAYTYPE_DIFFUSE, closest_hit_diffuse));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(patch_material, RAYTYPE_CAMERA, closest_hit_camera));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(patch_material, RAYTYPE_PIXEL_LABEL, closest_hit_pixel_label));
    // Translucent-cover pass-through (glass/plastic) for direct/diffuse rays only.
    RT_CHECK_ERROR(rtMaterialSetAnyHitProgram(patch_material, RAYTYPE_DIRECT, any_hit_direct));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(patch_material, RAYTYPE_CAMERA_SHADOW, closest_hit_direct)); // a camera's shadow ray is blocked, passes covers and wraps as a direct ray
    RT_CHECK_ERROR(rtMaterialSetAnyHitProgram(patch_material, RAYTYPE_CAMERA_SHADOW, any_hit_direct));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(patch_material, RAYTYPE_DIRECT_DUAL, closest_hit_direct_dual)); // with a background radiation field
    RT_CHECK_ERROR(rtMaterialSetAnyHitProgram(patch_material, RAYTYPE_DIRECT_DUAL, any_hit_direct));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(patch_material, RAYTYPE_DIFFUSE_DUAL, closest_hit_diffuse_dual));

    // Triangle material
    RT_CHECK_ERROR(rtMaterialCreate(OptiX_Context, &triangle_material));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(triangle_material, RAYTYPE_DIRECT, closest_hit_direct));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(triangle_material, RAYTYPE_DIFFUSE, closest_hit_diffuse));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(triangle_material, RAYTYPE_CAMERA, closest_hit_camera));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(triangle_material, RAYTYPE_PIXEL_LABEL, closest_hit_pixel_label));
    RT_CHECK_ERROR(rtMaterialSetAnyHitProgram(triangle_material, RAYTYPE_DIRECT, any_hit_direct));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(triangle_material, RAYTYPE_CAMERA_SHADOW, closest_hit_direct)); // a camera's shadow ray is blocked, passes covers and wraps as a direct ray
    RT_CHECK_ERROR(rtMaterialSetAnyHitProgram(triangle_material, RAYTYPE_CAMERA_SHADOW, any_hit_direct));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(triangle_material, RAYTYPE_DIRECT_DUAL, closest_hit_direct_dual)); // with a background radiation field
    RT_CHECK_ERROR(rtMaterialSetAnyHitProgram(triangle_material, RAYTYPE_DIRECT_DUAL, any_hit_direct));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(triangle_material, RAYTYPE_DIFFUSE_DUAL, closest_hit_diffuse_dual));

    // Disk material
    RT_CHECK_ERROR(rtMaterialCreate(OptiX_Context, &disk_material));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(disk_material, RAYTYPE_DIRECT, closest_hit_direct));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(disk_material, RAYTYPE_DIFFUSE, closest_hit_diffuse));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(disk_material, RAYTYPE_CAMERA, closest_hit_camera));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(disk_material, RAYTYPE_PIXEL_LABEL, closest_hit_pixel_label));
    RT_CHECK_ERROR(rtMaterialSetAnyHitProgram(disk_material, RAYTYPE_DIRECT, any_hit_direct));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(disk_material, RAYTYPE_CAMERA_SHADOW, closest_hit_direct)); // a camera's shadow ray is blocked, passes covers and wraps as a direct ray
    RT_CHECK_ERROR(rtMaterialSetAnyHitProgram(disk_material, RAYTYPE_CAMERA_SHADOW, any_hit_direct));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(disk_material, RAYTYPE_DIRECT_DUAL, closest_hit_direct_dual)); // with a background radiation field
    RT_CHECK_ERROR(rtMaterialSetAnyHitProgram(disk_material, RAYTYPE_DIRECT_DUAL, any_hit_direct));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(disk_material, RAYTYPE_DIFFUSE_DUAL, closest_hit_diffuse_dual));

    // Tile material
    RT_CHECK_ERROR(rtMaterialCreate(OptiX_Context, &tile_material));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(tile_material, RAYTYPE_DIRECT, closest_hit_direct));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(tile_material, RAYTYPE_DIFFUSE, closest_hit_diffuse));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(tile_material, RAYTYPE_CAMERA, closest_hit_camera));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(tile_material, RAYTYPE_PIXEL_LABEL, closest_hit_pixel_label));
    RT_CHECK_ERROR(rtMaterialSetAnyHitProgram(tile_material, RAYTYPE_DIRECT, any_hit_direct));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(tile_material, RAYTYPE_CAMERA_SHADOW, closest_hit_direct)); // a camera's shadow ray is blocked, passes covers and wraps as a direct ray
    RT_CHECK_ERROR(rtMaterialSetAnyHitProgram(tile_material, RAYTYPE_CAMERA_SHADOW, any_hit_direct));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(tile_material, RAYTYPE_DIRECT_DUAL, closest_hit_direct_dual)); // with a background radiation field
    RT_CHECK_ERROR(rtMaterialSetAnyHitProgram(tile_material, RAYTYPE_DIRECT_DUAL, any_hit_direct));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(tile_material, RAYTYPE_DIFFUSE_DUAL, closest_hit_diffuse_dual));

    // Bbox material
    RT_CHECK_ERROR(rtMaterialCreate(OptiX_Context, &bbox_material));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(bbox_material, RAYTYPE_DIRECT, closest_hit_direct));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(bbox_material, RAYTYPE_CAMERA_SHADOW, closest_hit_direct));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(bbox_material, RAYTYPE_DIFFUSE, closest_hit_diffuse));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(bbox_material, RAYTYPE_CAMERA, closest_hit_camera));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(bbox_material, RAYTYPE_PIXEL_LABEL, closest_hit_pixel_label));
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(bbox_material, RAYTYPE_DIRECT_DUAL, closest_hit_direct_dual)); // with a background radiation field
    RT_CHECK_ERROR(rtMaterialSetClosestHitProgram(bbox_material, RAYTYPE_DIFFUSE_DUAL, closest_hit_diffuse_dual));

    /* Create OptiX scene graph structure */

    // Create top level group
    RT_CHECK_ERROR(rtGroupCreate(OptiX_Context, &top_level_group));
    RT_CHECK_ERROR(rtGroupSetChildCount(top_level_group, 1));

    // Create top level acceleration (NoAccel for minimal overhead)
    RT_CHECK_ERROR(rtAccelerationCreate(OptiX_Context, &top_level_acceleration));
    RT_CHECK_ERROR(rtAccelerationSetBuilder(top_level_acceleration, "NoAccel"));
    RT_CHECK_ERROR(rtAccelerationSetTraverser(top_level_acceleration, "NoAccel"));
    RT_CHECK_ERROR(rtGroupSetAcceleration(top_level_group, top_level_acceleration));
    RT_CHECK_ERROR(rtAccelerationMarkDirty(top_level_acceleration));

    // Create transform node (identity matrix)
    RT_CHECK_ERROR(rtTransformCreate(OptiX_Context, &transform));
    float identity[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    RT_CHECK_ERROR(rtTransformSetMatrix(transform, 0, identity, nullptr));
    RT_CHECK_ERROR(rtGroupSetChild(top_level_group, 0, transform));

    // Create geometry group
    RT_CHECK_ERROR(rtGeometryGroupCreate(OptiX_Context, &base_geometry_group));
    RT_CHECK_ERROR(rtGeometryGroupSetChildCount(base_geometry_group, 5)); // patch, triangle, disk, tile, bbox
    RT_CHECK_ERROR(rtTransformSetChild(transform, base_geometry_group));

    // Create geometry acceleration (Trbvh for fast BVH building)
    RT_CHECK_ERROR(rtAccelerationCreate(OptiX_Context, &base_acceleration));
    RT_CHECK_ERROR(rtAccelerationSetBuilder(base_acceleration, "Trbvh"));
    RT_CHECK_ERROR(rtAccelerationSetTraverser(base_acceleration, "Bvh"));
    RT_CHECK_ERROR(rtGeometryGroupSetAcceleration(base_geometry_group, base_acceleration));
    RT_CHECK_ERROR(rtAccelerationMarkDirty(base_acceleration));

    // Create geometry instances
    RT_CHECK_ERROR(rtGeometryInstanceCreate(OptiX_Context, &patch_geometryinstance));
    RT_CHECK_ERROR(rtGeometryInstanceSetGeometry(patch_geometryinstance, patch_geometry));
    RT_CHECK_ERROR(rtGeometryInstanceSetMaterialCount(patch_geometryinstance, 1));
    RT_CHECK_ERROR(rtGeometryInstanceSetMaterial(patch_geometryinstance, 0, patch_material));
    RT_CHECK_ERROR(rtGeometryGroupSetChild(base_geometry_group, 0, patch_geometryinstance));

    RT_CHECK_ERROR(rtGeometryInstanceCreate(OptiX_Context, &triangle_geometryinstance));
    RT_CHECK_ERROR(rtGeometryInstanceSetGeometry(triangle_geometryinstance, triangle_geometry));
    RT_CHECK_ERROR(rtGeometryInstanceSetMaterialCount(triangle_geometryinstance, 1));
    RT_CHECK_ERROR(rtGeometryInstanceSetMaterial(triangle_geometryinstance, 0, triangle_material));
    RT_CHECK_ERROR(rtGeometryGroupSetChild(base_geometry_group, 1, triangle_geometryinstance));

    RT_CHECK_ERROR(rtGeometryInstanceCreate(OptiX_Context, &disk_geometryinstance));
    RT_CHECK_ERROR(rtGeometryInstanceSetGeometry(disk_geometryinstance, disk_geometry));
    RT_CHECK_ERROR(rtGeometryInstanceSetMaterialCount(disk_geometryinstance, 1));
    RT_CHECK_ERROR(rtGeometryInstanceSetMaterial(disk_geometryinstance, 0, disk_material));
    RT_CHECK_ERROR(rtGeometryGroupSetChild(base_geometry_group, 2, disk_geometryinstance));

    RT_CHECK_ERROR(rtGeometryInstanceCreate(OptiX_Context, &tile_geometryinstance));
    RT_CHECK_ERROR(rtGeometryInstanceSetGeometry(tile_geometryinstance, tile_geometry));
    RT_CHECK_ERROR(rtGeometryInstanceSetMaterialCount(tile_geometryinstance, 1));
    RT_CHECK_ERROR(rtGeometryInstanceSetMaterial(tile_geometryinstance, 0, tile_material));
    RT_CHECK_ERROR(rtGeometryGroupSetChild(base_geometry_group, 3, tile_geometryinstance));

    RT_CHECK_ERROR(rtGeometryInstanceCreate(OptiX_Context, &bbox_geometryinstance));
    RT_CHECK_ERROR(rtGeometryInstanceSetGeometry(bbox_geometryinstance, bbox_geometry));
    RT_CHECK_ERROR(rtGeometryInstanceSetMaterialCount(bbox_geometryinstance, 1));
    RT_CHECK_ERROR(rtGeometryInstanceSetMaterial(bbox_geometryinstance, 0, bbox_material));
    RT_CHECK_ERROR(rtGeometryGroupSetChild(base_geometry_group, 4, bbox_geometryinstance));

    // Set top_object variable
    RTvariable top_object;
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "top_object", &top_object));
    RT_CHECK_ERROR(rtVariableSetObject(top_object, top_level_group));

    /* Create all required buffers and variables */

    // Geometry buffers
    addBuffer("patch_vertices", patch_vertices_RTbuffer, patch_vertices_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT3, 2);
    addBuffer("triangle_vertices", triangle_vertices_RTbuffer, triangle_vertices_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT3, 2);
    addBuffer("disk_centers", disk_centers_RTbuffer, disk_centers_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT3, 1);
    addBuffer("disk_radii", disk_radii_RTbuffer, disk_radii_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT, 1);
    addBuffer("disk_normals", disk_normals_RTbuffer, disk_normals_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT3, 1);
    addBuffer("tile_vertices", tile_vertices_RTbuffer, tile_vertices_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT3, 2);
    addBuffer("bbox_vertices", bbox_vertices_RTbuffer, bbox_vertices_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT3, 2);

    // Primitive data buffers
    addBuffer("transform_matrix", transform_matrix_RTbuffer, transform_matrix_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT, 2);
    addBuffer("primitive_type", primitive_type_RTbuffer, primitive_type_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_UNSIGNED_INT, 1);
    addBuffer("primitive_solid_fraction", primitive_solid_fraction_RTbuffer, primitive_solid_fraction_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT, 1);
    addBuffer("twosided_flag", twosided_flag_RTbuffer, twosided_flag_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_BYTE, 1);
    addBuffer("periodic_excluded", periodic_excluded_RTbuffer, periodic_excluded_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_BYTE, 1);

    // UUID buffers
    addBuffer("patch_UUID", patch_UUID_RTbuffer, patch_UUID_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_UNSIGNED_INT, 1);
    addBuffer("triangle_UUID", triangle_UUID_RTbuffer, triangle_UUID_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_UNSIGNED_INT, 1);
    addBuffer("disk_UUID", disk_UUID_RTbuffer, disk_UUID_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_UNSIGNED_INT, 1);
    addBuffer("tile_UUID", tile_UUID_RTbuffer, tile_UUID_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_UNSIGNED_INT, 1);
    addBuffer("bbox_UUID", bbox_UUID_RTbuffer, bbox_UUID_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_UNSIGNED_INT, 1);

    // Mapping buffers
    addBuffer("objectID", objectID_RTbuffer, objectID_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_UNSIGNED_INT, 1);
    addBuffer("primitiveID", primitiveID_RTbuffer, primitiveID_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_UNSIGNED_INT, 1);
    addBuffer("primitive_positions", primitive_positions_RTbuffer, primitive_positions_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_UNSIGNED_INT, 1);
    addBuffer("object_subdivisions", object_subdivisions_RTbuffer, object_subdivisions_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_INT2, 1);

    // Material property buffers, indexed by optical row (see RayTracingMaterial::optical_row)
    addBuffer("optical_row", optical_row_RTbuffer, optical_row_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_UNSIGNED_INT, 1);
    initializeBuffer1Dui(optical_row_RTbuffer, std::vector<uint>(1, 0u));
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "Nrows", &Nrows_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(Nrows_RTvariable, 0u));
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "optical_rows_identity", &optical_rows_identity_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(optical_rows_identity_RTvariable, 1u));
    addBuffer("rho", rho_RTbuffer, rho_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT, 1);
    addBuffer("tau", tau_RTbuffer, tau_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT, 1);
    addBuffer("rho_cam", rho_cam_RTbuffer, rho_cam_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT, 1);
    addBuffer("tau_cam", tau_cam_RTbuffer, tau_cam_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT, 1);
    addBuffer("white_reference_cam", white_reference_cam_RTbuffer, white_reference_cam_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT, 1);

    // Translucent cover (glass/plastic) material buffers, [optical row][band].
    // is_glass is uploaded as float (1.0/0.0) widened from the host char vector.
    addBuffer("glass_n", glass_n_RTbuffer, glass_n_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT, 1);
    addBuffer("glass_KL", glass_KL_RTbuffer, glass_KL_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT, 1);
    addBuffer("is_glass", is_glass_RTbuffer, is_glass_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT, 1);
    // Cheap gate: 0 = no primitive uses the glass model (any-hit programs early-return).
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "glass_enabled", &glass_enabled_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(glass_enabled_RTvariable, 0));

    // Specular surface layer buffers; surface_layer_enabled = 0 means every primitive is Lambertian
    addBuffer("surface_model", surface_model_RTbuffer, surface_model_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_UNSIGNED_INT, 1);
    addBuffer("surface_model_band_table", surface_model_band_table_RTbuffer, surface_model_band_table_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_UNSIGNED_INT, 1);
    addBuffer("surface_layer_tables", surface_layer_tables_RTbuffer, surface_layer_tables_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT, 1);
    // Spectral texture class maps and palettes; a zero header means no primitive has a spectral texture
    addBuffer("spectral_class_maps", spectral_class_maps_RTbuffer, spectral_class_maps_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_UNSIGNED_INT, 1);
    addBuffer("spectral_palette", spectral_palette_RTbuffer, spectral_palette_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_UNSIGNED_INT, 1);
    initializeBuffer1Dui(spectral_class_maps_RTbuffer, std::vector<uint>(2, 0u));
    addBuffer("normal_maps", normal_maps_RTbuffer, normal_maps_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_UNSIGNED_INT, 1);
    // Word 0 is 0 until a geometry with normal maps is uploaded, so the programs skip them
    initializeBuffer1Dui(normal_maps_RTbuffer, std::vector<uint>{0u, 0u, 0u, 1u});
    addBuffer("normal_map_slots", normal_map_slots_RTbuffer, normal_map_slots_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_UNSIGNED_INT, 1);
    initializeBuffer1Dui(normal_map_slots_RTbuffer, std::vector<uint>{0xFFFFFFFFu});
    addBuffer("normal_map_moments", normal_map_moments_RTbuffer, normal_map_moments_RTvariable, RT_BUFFER_INPUT_OUTPUT, RT_FORMAT_FLOAT, 1);
    zeroBuffer1D(normal_map_moments_RTbuffer, 1);
    initializeBuffer1Dui(spectral_palette_RTbuffer, std::vector<uint>(7, 0u));
    addBuffer("spectral_incident", spectral_incident_RTbuffer, spectral_incident_RTvariable, RT_BUFFER_INPUT_OUTPUT, RT_FORMAT_FLOAT, 1);
    zeroBuffer1D(spectral_incident_RTbuffer, 1);
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "spectral_incident_enabled", &spectral_incident_enabled_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(spectral_incident_enabled_RTvariable, 0u));
    addBuffer("spectral_camera_flux", spectral_camera_flux_RTbuffer, spectral_camera_flux_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_UNSIGNED_INT, 1);
    initializeBuffer1Dui(spectral_camera_flux_RTbuffer, std::vector<uint>(3, 0u));
    addBuffer("spectral_vertex", spectral_vertex_RTbuffer, spectral_vertex_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_UNSIGNED_INT, 1);
    initializeBuffer1Dui(spectral_vertex_RTbuffer, std::vector<uint>(4, 0u));
    addBuffer("camera_pixel_class", camera_pixel_class_RTbuffer, camera_pixel_class_RTvariable, RT_BUFFER_INPUT_OUTPUT, RT_FORMAT_UNSIGNED_INT, 1);
    zeroBuffer1D(camera_pixel_class_RTbuffer, 1);
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "surface_layer_enabled", &surface_layer_enabled_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(surface_layer_enabled_RTvariable, 0));
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "surface_layer_table_size", &surface_layer_table_size_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(surface_layer_table_size_RTvariable, 2));

    // Radiation energy buffers
    addDoubleBuffer("radiation_in", radiation_in_RTbuffer, radiation_in_RTvariable, RT_BUFFER_INPUT_OUTPUT);
    addDoubleBuffer("radiation_in_top", radiation_in_top_RTbuffer, radiation_in_top_RTvariable, RT_BUFFER_INPUT_OUTPUT);
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "face_absorption_enabled", &face_absorption_enabled_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(face_absorption_enabled_RTvariable, 0));
    addBuffer("radiation_out_top", radiation_out_top_RTbuffer, radiation_out_top_RTvariable, RT_BUFFER_INPUT_OUTPUT, RT_FORMAT_FLOAT, 1);
    addBuffer("radiation_out_bottom", radiation_out_bottom_RTbuffer, radiation_out_bottom_RTvariable, RT_BUFFER_INPUT_OUTPUT, RT_FORMAT_FLOAT, 1);
    addBuffer("smoothing_vertex_indices", smoothing_vertex_indices_RTbuffer, smoothing_vertex_indices_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_INT, 1);
    addBuffer("vertex_radiation_out_top", vertex_radiation_out_top_RTbuffer, vertex_radiation_out_top_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT, 1);
    addBuffer("vertex_radiation_out_bottom", vertex_radiation_out_bottom_RTbuffer, vertex_radiation_out_bottom_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT, 1);
    addBuffer("vertex_normals", vertex_normals_RTbuffer, vertex_normals_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT, 1);
    addBuffer("vertex_normal_map_moments", vertex_normal_map_moments_RTbuffer, vertex_normal_map_moments_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT, 1);
    zeroBuffer1D(vertex_normal_map_moments_RTbuffer, 1);
    addBuffer("radiation_in_camera", radiation_in_camera_RTbuffer, radiation_in_camera_RTvariable, RT_BUFFER_INPUT_OUTPUT, RT_FORMAT_FLOAT, 1);
    addBuffer("camera_pixel_label", camera_pixel_label_RTbuffer, camera_pixel_label_RTvariable, RT_BUFFER_INPUT_OUTPUT, RT_FORMAT_UNSIGNED_INT, 1);
    addBuffer("camera_pixel_depth", camera_pixel_depth_RTbuffer, camera_pixel_depth_RTvariable, RT_BUFFER_INPUT_OUTPUT, RT_FORMAT_FLOAT, 1);
    addBuffer("abandoned_ray_count", abandoned_ray_count_RTbuffer, abandoned_ray_count_RTvariable, RT_BUFFER_INPUT_OUTPUT, RT_FORMAT_UNSIGNED_INT, 1);
    addDoubleBuffer("scatter_buff_top", scatter_buff_top_RTbuffer, scatter_buff_top_RTvariable, RT_BUFFER_INPUT_OUTPUT);
    addDoubleBuffer("scatter_buff_bottom", scatter_buff_bottom_RTbuffer, scatter_buff_bottom_RTvariable, RT_BUFFER_INPUT_OUTPUT);
    addBuffer("forward_scatter", forward_scatter_RTbuffer, forward_scatter_RTvariable, RT_BUFFER_INPUT_OUTPUT, RT_FORMAT_FLOAT, 1);
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "forward_scatter_enabled", &forward_scatter_enabled_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(forward_scatter_enabled_RTvariable, 0));
    addBuffer("radiation_specular", radiation_specular_RTbuffer, radiation_specular_RTvariable, RT_BUFFER_INPUT_OUTPUT, RT_FORMAT_FLOAT, 1);
    addBuffer("scatter_buff_top_cam", scatter_buff_top_cam_RTbuffer, scatter_buff_top_cam_RTvariable, RT_BUFFER_INPUT_OUTPUT, RT_FORMAT_FLOAT, 1);
    addBuffer("scatter_buff_bottom_cam", scatter_buff_bottom_cam_RTbuffer, scatter_buff_bottom_cam_RTvariable, RT_BUFFER_INPUT_OUTPUT, RT_FORMAT_FLOAT, 1);
    addBuffer("white_reference_top_cam", white_reference_top_cam_RTbuffer, white_reference_top_cam_RTvariable, RT_BUFFER_INPUT_OUTPUT, RT_FORMAT_FLOAT, 1);
    addBuffer("white_reference_bottom_cam", white_reference_bottom_cam_RTbuffer, white_reference_bottom_cam_RTvariable, RT_BUFFER_INPUT_OUTPUT, RT_FORMAT_FLOAT, 1);

    // Source buffers
    addBuffer("source_positions", source_positions_RTbuffer, source_positions_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT3, 1);
    addBuffer("source_widths", source_widths_RTbuffer, source_widths_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT2, 1);
    addBuffer("source_rotations", source_rotations_RTbuffer, source_rotations_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT3, 1);
    addBuffer("source_types", source_types_RTbuffer, source_types_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_UNSIGNED_INT, 1);
    addBuffer("source_fluxes", source_fluxes_RTbuffer, source_fluxes_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT, 1);
    addBuffer("source_fluxes_cam", source_fluxes_cam_RTbuffer, source_fluxes_cam_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT, 1);

    // Diffuse radiation buffers
    addBuffer("diffuse_flux", diffuse_flux_RTbuffer, diffuse_flux_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT, 1);
    addBuffer("diffuse_extinction", diffuse_extinction_RTbuffer, diffuse_extinction_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT, 1);
    addBuffer("diffuse_peak_dir", diffuse_peak_dir_RTbuffer, diffuse_peak_dir_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT3, 1);
    addBuffer("diffuse_dist_norm", diffuse_dist_norm_RTbuffer, diffuse_dist_norm_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT, 1);

    // Sky model buffers
    addBuffer("sky_radiance_params", sky_radiance_params_RTbuffer, sky_radiance_params_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT4, 1);
    addBuffer("camera_sky_radiance", camera_sky_radiance_RTbuffer, camera_sky_radiance_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT, 1);
    addBuffer("solar_disk_radiance", solar_disk_radiance_RTbuffer, solar_disk_radiance_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT, 1);
    addBuffer("camera_diffuse_flux", camera_diffuse_flux_RTbuffer, camera_diffuse_flux_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT, 1);
    addBuffer("band_emission_flag", band_emission_flag_RTbuffer, band_emission_flag_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_UNSIGNED_INT, 1);

    // Band control buffers
    addBuffer("band_launch_flag", band_launch_flag_RTbuffer, band_launch_flag_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_BYTE, 1);

    // Texture/masking buffers
    addBuffer("masksize", masksize_RTbuffer, masksize_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_INT2, 1);
    addBuffer("maskID", maskID_RTbuffer, maskID_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_INT, 1);
    addBuffer("uvdata", uvdata_RTbuffer, uvdata_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_FLOAT2, 2);
    addBuffer("uvID", uvID_RTbuffer, uvID_RTvariable, RT_BUFFER_INPUT, RT_FORMAT_INT, 1);

    // Special handling for 3D mask buffer
    RT_CHECK_ERROR(rtBufferCreate(OptiX_Context, RT_BUFFER_INPUT, &maskdata_RTbuffer));
    RT_CHECK_ERROR(rtBufferSetFormat(maskdata_RTbuffer, RT_FORMAT_BYTE));
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "maskdata", &maskdata_RTvariable));
    RT_CHECK_ERROR(rtVariableSetObject(maskdata_RTvariable, maskdata_RTbuffer));
    std::vector<std::vector<std::vector<bool>>> dummydata;
    initializeBuffer3Dbool(maskdata_RTbuffer, dummydata);

    // Context variables
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "Nprimitives", &Nprimitives_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(Nprimitives_RTvariable, 0));
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "Nflux_slots", &Nflux_slots_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(Nflux_slots_RTvariable, 0));
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "normal_map_slot_count", &normal_map_slot_count_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(normal_map_slot_count_RTvariable, 0));
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "vertex_field_stride", &vertex_field_stride_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(vertex_field_stride_RTvariable, 0));

    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "bbox_UUID_base", &bbox_UUID_base_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(bbox_UUID_base_RTvariable, UINT_MAX)); // Initialize to sentinel (no bboxes)

    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "Nsources", &Nsources_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(Nsources_RTvariable, 0));

    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "Nbands_global", &Nbands_global_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(Nbands_global_RTvariable, 0));

    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "Nbands_launch", &Nbands_launch_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(Nbands_launch_RTvariable, 0));

    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "Ncameras", &Ncameras_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(Ncameras_RTvariable, 0));

    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "periodic_flag", &periodic_flag_RTvariable));
    RT_CHECK_ERROR(rtVariableSet2f(periodic_flag_RTvariable, 0.f, 0.f));
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "periodic_tile_tracking", &periodic_tile_tracking_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(periodic_tile_tracking_RTvariable, 0));
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "periodic_excluded_present", &periodic_excluded_present_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(periodic_excluded_present_RTvariable, 0));
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "periodic_max_repeats", &periodic_max_repeats_RTvariable));
    RT_CHECK_ERROR(rtVariableSet2i(periodic_max_repeats_RTvariable, -1, -1));
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "periodic_repeated_zbounds", &periodic_repeated_zbounds_RTvariable));
    RT_CHECK_ERROR(rtVariableSet2f(periodic_repeated_zbounds_RTvariable, 0.f, 0.f));
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "periodic_escape_offset", &periodic_escape_offset_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1f(periodic_escape_offset_RTvariable, 0.f));
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "camera_tile", &camera_tile_RTvariable));
    RT_CHECK_ERROR(rtVariableSet2i(camera_tile_RTvariable, 0, 0));

    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "specular_reflection_enabled", &specular_reflection_enabled_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(specular_reflection_enabled_RTvariable, 0));
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "normal_map_direct", &normal_map_direct_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(normal_map_direct_RTvariable, 0));
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "camera_direct_per_pixel", &camera_direct_per_pixel_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(camera_direct_per_pixel_RTvariable, 0));
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "camera_direct_all", &camera_direct_all_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(camera_direct_all_RTvariable, 0));

    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "below_horizon_diffuse_enabled", &below_horizon_diffuse_enabled_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(below_horizon_diffuse_enabled_RTvariable, 0));

    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "scattering_iteration", &scattering_iteration_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(scattering_iteration_RTvariable, 0));

    // Launch control variables
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "random_seed", &random_seed_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(random_seed_RTvariable, std::chrono::system_clock::now().time_since_epoch().count()));

    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "launch_offset", &launch_offset_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(launch_offset_RTvariable, 0));

    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "launch_face", &launch_face_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(launch_face_RTvariable, 0));

    // Camera variables
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "camera_position", &camera_position_RTvariable));
    RT_CHECK_ERROR(rtVariableSet3f(camera_position_RTvariable, 0.f, 0.f, 0.f));

    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "camera_direction", &camera_direction_RTvariable));
    RT_CHECK_ERROR(rtVariableSet2f(camera_direction_RTvariable, 0.f, 0.f));

    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "camera_lens_diameter", &camera_lens_diameter_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1f(camera_lens_diameter_RTvariable, 0.f));

    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "FOV_aspect_ratio", &FOV_aspect_ratio_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1f(FOV_aspect_ratio_RTvariable, 1.f));


    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "camera_focal_length", &camera_focal_length_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1f(camera_focal_length_RTvariable, 0.f));

    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "camera_viewplane_length", &camera_viewplane_length_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1f(camera_viewplane_length_RTvariable, 0.f));


    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "camera_pixel_offset_x", &camera_pixel_offset_x_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(camera_pixel_offset_x_RTvariable, 0));

    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "camera_pixel_offset_y", &camera_pixel_offset_y_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(camera_pixel_offset_y_RTvariable, 0));

    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "camera_ID", &camera_ID_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1ui(camera_ID_RTvariable, 0));

    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "camera_resolution_full", &camera_resolution_full_RTvariable));
    RT_CHECK_ERROR(rtVariableSet2i(camera_resolution_full_RTvariable, 0, 0));

    // Sun direction for sky model
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "sun_direction", &sun_direction_RTvariable));
    RT_CHECK_ERROR(rtVariableSet3f(sun_direction_RTvariable, 0.f, 0.f, 1.f));

    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, "solar_disk_cos_angle", &solar_disk_cos_angle_RTvariable));
    RT_CHECK_ERROR(rtVariableSet1f(solar_disk_cos_angle_RTvariable, 0.f));

    is_initialized = true;
}

void OptiX6Backend::shutdown() {

    if (!is_initialized) {
        return; // Already shut down or never initialized
    }

    // Destroy OptiX context (this destroys all child objects automatically)
    if (OptiX_Context) {
        RT_CHECK_ERROR_NOEXIT(rtContextDestroy(OptiX_Context));
        OptiX_Context = nullptr;
    }

    is_initialized = false;
}

void OptiX6Backend::updateGeometry(const RayTracingGeometry &geometry) {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::updateGeometry): Backend not initialized.");
    }

    // Validate geometry before upload (debug builds only)
    // Catches buffer sizing errors that cause 90% of backend debugging issues
    validateGeometryBeforeUpload(geometry);

    // Convert geometry data to OptiX buffers
    geometryToBuffers(geometry);

    // Update primitive counts
    current_primitive_count = geometry.primitive_count;
    current_flux_slot_count = geometry.fluxSlotCount();
    current_flux_field_count = geometry.periodicDualField() ? 2 : 1;
    current_patch_count = geometry.patch_count;
    current_triangle_count = geometry.triangle_count;
    current_disk_count = geometry.disk_count;
    current_tile_count = geometry.tile_count;
    current_bbox_count = geometry.bbox_count;

    RT_CHECK_ERROR(rtVariableSet1ui(Nprimitives_RTvariable, geometry.primitive_count));
    RT_CHECK_ERROR(rtVariableSet1ui(Nflux_slots_RTvariable, static_cast<uint>(geometry.fluxSlotCount())));
    RT_CHECK_ERROR(rtVariableSet1ui(normal_map_slot_count_RTvariable, static_cast<uint>(geometry.normal_map_slot_count)));
    RT_CHECK_ERROR(rtVariableSet1ui(bbox_UUID_base_RTvariable, geometry.bbox_UUID_base));

    // Update periodic boundary flags
    RT_CHECK_ERROR(rtVariableSet2f(periodic_flag_RTvariable, geometry.periodic_flag.x, geometry.periodic_flag.y));
    RT_CHECK_ERROR(rtVariableSet1ui(periodic_tile_tracking_RTvariable, geometry.periodicTileTracking() ? 1u : 0u));
    RT_CHECK_ERROR(rtVariableSet2i(periodic_max_repeats_RTvariable, geometry.periodic_max_repeats.x, geometry.periodic_max_repeats.y));
    RT_CHECK_ERROR(rtVariableSet2f(periodic_repeated_zbounds_RTvariable, geometry.periodic_repeated_zbounds.x, geometry.periodic_repeated_zbounds.y));
    RT_CHECK_ERROR(rtVariableSet1f(periodic_escape_offset_RTvariable, geometry.periodic_escape_offset));
    // One flag per primitive position, bbox faces included; a single unused entry when no primitive is excluded
    std::vector<char> periodic_excluded(1, 0);
    if (!geometry.periodic_excluded.empty()) {
        periodic_excluded.assign(geometry.periodic_excluded.begin(), geometry.periodic_excluded.end());
        periodic_excluded.resize(geometry.periodic_excluded.size() + geometry.bbox_count, 0);
    }
    initializeBuffer1Dchar(periodic_excluded_RTbuffer, periodic_excluded);
    RT_CHECK_ERROR(rtVariableSet1ui(periodic_excluded_present_RTvariable, geometry.periodic_excluded.empty() ? 0u : 1u));

    // Mark acceleration structure as dirty (needs rebuild)
    RT_CHECK_ERROR(rtAccelerationMarkDirty(base_acceleration));
}

void OptiX6Backend::buildAccelerationStructure() {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::buildAccelerationStructure): Backend not initialized.");
    }

    // Set primitive counts for each geometry type (use type-specific counts, not total)
    RT_CHECK_ERROR(rtGeometrySetPrimitiveCount(patch_geometry, current_patch_count));
    RT_CHECK_ERROR(rtGeometrySetPrimitiveCount(triangle_geometry, current_triangle_count));
    RT_CHECK_ERROR(rtGeometrySetPrimitiveCount(disk_geometry, current_disk_count));
    RT_CHECK_ERROR(rtGeometrySetPrimitiveCount(tile_geometry, current_tile_count));
    RT_CHECK_ERROR(rtGeometrySetPrimitiveCount(bbox_geometry, current_bbox_count));

    // OptiX will automatically rebuild the acceleration structure on next launch
}

void OptiX6Backend::updateMaterials(const RayTracingMaterial &materials) {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::updateMaterials): Backend not initialized.");
    }


    materialsToBuffers(materials);

    // Update material counts
    current_band_count = materials.num_bands;
    current_source_count = materials.num_sources;
    current_camera_count = materials.num_cameras;
    specular_reflection_enabled = materials.specular_reflection_enabled;

    // Update Ncameras variable in backend's OptiX context
    RT_CHECK_ERROR(rtVariableSet1ui(Ncameras_RTvariable, materials.num_cameras));
}

void OptiX6Backend::updateSources(const std::vector<RayTracingSource> &sources) {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::updateSources): Backend not initialized.");
    }

    sourcesToBuffers(sources);

    // Update source count variable
    current_source_count = sources.size();
    RT_CHECK_ERROR(rtVariableSet1ui(Nsources_RTvariable, sources.size()));
}

void OptiX6Backend::updateSkyModel(const std::vector<helios::vec4> &sky_radiance_params, const std::vector<float> &camera_sky_radiance, const helios::vec3 &sun_direction, const std::vector<float> &solar_disk_radiance, float solar_disk_cos_angle,
                                    const std::vector<float> &camera_diffuse_flux, const std::vector<uint32_t> &band_emission_flag) {

    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::updateSkyModel): Backend not initialized.");
    }
    if (sky_radiance_params.empty() || camera_sky_radiance.empty() || solar_disk_radiance.empty() || camera_diffuse_flux.empty() || band_emission_flag.empty()) {
        helios_runtime_error("ERROR (OptiX6Backend::updateSkyModel): Every per-band sky model vector must have one entry per launched band, but at least one is empty.");
    }

    skyModelToBuffers(sky_radiance_params, camera_sky_radiance, sun_direction, solar_disk_radiance, solar_disk_cos_angle, camera_diffuse_flux, band_emission_flag);
}

void OptiX6Backend::launchDirectRays(const RayTracingLaunchParams &params) {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::launchDirectRays): Backend not initialized.");
    }

    // Validate context to ensure acceleration structure is built and buffers are synchronized
    RT_CHECK_ERROR(rtContextValidate(OptiX_Context));

    // Early return when there are no rays to launch (e.g. setDirectRayCount(band,0) on an emission-only band). Without
    // this, rays_per_primitive=0 divides by zero when sizing the batches and yields Nlaunches=0, so the launch below is
    // skipped silently rather than reported.
    if (params.rays_per_primitive == 0 || params.launch_count == 0) {
        return;
    }

    // OptiX 6.5 batching: limit total rays per launch to avoid GPU timeout/memory issues
    // Maximum rays per launch (1 billion = OptiX practical limit)
    size_t maxRays = 1024 * 1024 * 1024;
    uint n = std::ceil(std::sqrt(static_cast<double>(params.rays_per_primitive)));
    size_t rays_per_primitive = n * n;

    // Calculate batching parameters
    size_t maxPrims = std::floor(static_cast<float>(maxRays) / static_cast<float>(rays_per_primitive));
    size_t Nlaunches = std::ceil(rays_per_primitive * params.launch_count / static_cast<float>(maxRays));
    size_t prims_per_launch = std::min(static_cast<size_t>(params.launch_count), maxPrims);

    // Batch launches if primitive count exceeds limit
    for (size_t launch = 0; launch < Nlaunches; launch++) {
        size_t prims_this_launch;
        if ((launch + 1) * prims_per_launch > params.launch_count) {
            prims_this_launch = params.launch_count - launch * prims_per_launch;
        } else {
            prims_this_launch = prims_per_launch;
        }

        // Set launch offset for this batch
        uint launch_offset = params.launch_offset + launch * prims_per_launch;
        RT_CHECK_ERROR(rtVariableSet1ui(launch_offset_RTvariable, launch_offset));

        // Set launch parameters for this batch (excluding launch_offset which is set above)
        RT_CHECK_ERROR(rtVariableSet1ui(random_seed_RTvariable, params.random_seed));
        RT_CHECK_ERROR(rtVariableSet1ui(Nbands_global_RTvariable, params.num_bands_global));
        RT_CHECK_ERROR(rtVariableSet1ui(Nbands_launch_RTvariable, params.num_bands_launch));
        RT_CHECK_ERROR(rtVariableSet1ui(launch_face_RTvariable, params.launch_face));
        RT_CHECK_ERROR(rtVariableSet1ui(scattering_iteration_RTvariable, params.scattering_iteration));

        // Band launch flags (same for all batches)
        if (!params.band_launch_flag.empty()) {
            initializeBuffer1Dbool(band_launch_flag_RTbuffer, params.band_launch_flag);
        }

        // Specular reflection flag
        uint specular_enabled = params.specular_reflection_enabled ? 1 : 0;
        RT_CHECK_ERROR(rtVariableSet1ui(specular_reflection_enabled_RTvariable, specular_enabled));
        requireSpecularBufferSized("launchDirectRays", params);

        // Launch this batch: dimension = (n, n, primitives_this_batch)
        RT_CHECK_ERROR(rtContextLaunch3D(OptiX_Context, current_flux_field_count == 2 ? ENTRY_DIRECT_DUAL : ENTRY_DIRECT, n, n, prims_this_launch));
    }
}

void OptiX6Backend::launchDiffuseRays(const RayTracingLaunchParams &params) {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::launchDiffuseRays): Backend not initialized.");
    }

    // Upload emission/outgoing radiation if provided (upload once for all batches)
    if (!params.radiation_out_top.empty()) {
        initializeBuffer1Df(radiation_out_top_RTbuffer, params.radiation_out_top);
    }
    if (!params.radiation_out_bottom.empty()) {
        initializeBuffer1Df(radiation_out_bottom_RTbuffer, params.radiation_out_bottom);
    }

    // Upload diffuse parameters if provided (upload once for all batches)
    if (!params.diffuse_flux.empty()) {
        initializeBuffer1Df(diffuse_flux_RTbuffer, params.diffuse_flux);
    }
    if (!params.diffuse_extinction.empty()) {
        initializeBuffer1Df(diffuse_extinction_RTbuffer, params.diffuse_extinction);
    }
    if (!params.diffuse_peak_dir.empty()) {
        initializeBuffer1Dfloat3(diffuse_peak_dir_RTbuffer, params.diffuse_peak_dir);
    }
    if (!params.diffuse_dist_norm.empty()) {
        initializeBuffer1Df(diffuse_dist_norm_RTbuffer, params.diffuse_dist_norm);
    }
    if (!params.sky_radiance_params.empty()) {
        initializeBuffer1Dfloat4(sky_radiance_params_RTbuffer, params.sky_radiance_params);
    }

    // Validate context to ensure acceleration structure is built
    RT_CHECK_ERROR(rtContextValidate(OptiX_Context));

    // OptiX 6.5 batching: limit total rays per launch to avoid GPU timeout/memory issues
    // Maximum rays per launch (1 billion = OptiX practical limit)
    size_t maxRays = 1024 * 1024 * 1024;
    uint n = std::ceil(std::sqrt(static_cast<double>(params.rays_per_primitive)));
    size_t rays_per_primitive = n * n;

    // Calculate batching parameters
    size_t maxPrims = std::floor(static_cast<float>(maxRays) / static_cast<float>(rays_per_primitive));
    size_t Nlaunches = std::ceil(rays_per_primitive * params.launch_count / static_cast<float>(maxRays));
    size_t prims_per_launch = std::min(static_cast<size_t>(params.launch_count), maxPrims);

    // Batch launches if primitive count exceeds limit
    for (size_t launch = 0; launch < Nlaunches; launch++) {
        size_t prims_this_launch;
        if ((launch + 1) * prims_per_launch > params.launch_count) {
            prims_this_launch = params.launch_count - launch * prims_per_launch;
        } else {
            prims_this_launch = prims_per_launch;
        }

        // Set launch offset for this batch
        uint launch_offset = params.launch_offset + launch * prims_per_launch;
        RT_CHECK_ERROR(rtVariableSet1ui(launch_offset_RTvariable, launch_offset));

        // Set launch parameters for this batch (excluding launch_offset which is set above)
        RT_CHECK_ERROR(rtVariableSet1ui(random_seed_RTvariable, params.random_seed));
        RT_CHECK_ERROR(rtVariableSet1ui(Nbands_global_RTvariable, params.num_bands_global));
        RT_CHECK_ERROR(rtVariableSet1ui(Nbands_launch_RTvariable, params.num_bands_launch));
        RT_CHECK_ERROR(rtVariableSet1ui(launch_face_RTvariable, params.launch_face));
        RT_CHECK_ERROR(rtVariableSet1ui(scattering_iteration_RTvariable, params.scattering_iteration));

        // Band launch flags (same for all batches)
        if (!params.band_launch_flag.empty()) {
            initializeBuffer1Dbool(band_launch_flag_RTbuffer, params.band_launch_flag);
        }

        // Whether this launch evaluates the surface layers' reflection lobe of the direct radiation
        requireSpecularBufferSized("launchDiffuseRays", params);
        uint specular_enabled = params.specular_reflection_enabled ? 1 : 0;
        RT_CHECK_ERROR(rtVariableSet1ui(specular_reflection_enabled_RTvariable, specular_enabled));

        RT_CHECK_ERROR(rtVariableSet1ui(below_horizon_diffuse_enabled_RTvariable, params.below_horizon_diffuse_enabled ? 1 : 0));
        // Only scattering launches measure the forward scattering estimate; the primary diffuse launch skips it
        RT_CHECK_ERROR(rtVariableSet1ui(forward_scatter_enabled_RTvariable, params.forward_scatter_enabled ? 1 : 0));

        // Launch this batch: dimension = (n, n, primitives_this_batch)
        RT_CHECK_ERROR(rtContextLaunch3D(OptiX_Context, current_flux_field_count == 2 ? ENTRY_DIFFUSE_DUAL : ENTRY_DIFFUSE, n, n, prims_this_launch));
    }
}

void OptiX6Backend::launchCameraRays(const RayTracingLaunchParams &params) {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::launchCameraRays): Backend not initialized.");
    }
    if (params.band_launch_flag.empty()) {
        helios_runtime_error("ERROR (OptiX6Backend::launchCameraRays): The launch parameters do not say which bands are launched. "
                             "They are needed to tell which primitives are translucent covers (glass) that the ray passes through.");
    }


    // Set common launch parameters
    launchParamsToVariables(params);
    requireSpecularBufferSized("launchCameraRays", params);

    // Set camera-specific parameters
    RT_CHECK_ERROR(rtVariableSet3f(camera_position_RTvariable, params.camera_position.x, params.camera_position.y, params.camera_position.z));
    RT_CHECK_ERROR(rtVariableSet2i(camera_tile_RTvariable, params.camera_tile.x, params.camera_tile.y));

    RT_CHECK_ERROR(rtVariableSet2f(camera_direction_RTvariable, params.camera_direction.x, params.camera_direction.y));

    RT_CHECK_ERROR(rtVariableSet1f(camera_focal_length_RTvariable, params.camera_focal_length));
    RT_CHECK_ERROR(rtVariableSet1f(camera_lens_diameter_RTvariable, params.camera_lens_diameter));
    RT_CHECK_ERROR(rtVariableSet1f(FOV_aspect_ratio_RTvariable, params.camera_fov_aspect));

    RT_CHECK_ERROR(rtVariableSet1ui(camera_pixel_offset_x_RTvariable, params.camera_pixel_offset.x));
    RT_CHECK_ERROR(rtVariableSet1ui(camera_pixel_offset_y_RTvariable, params.camera_pixel_offset.y));
    RT_CHECK_ERROR(rtVariableSet1ui(camera_ID_RTvariable, params.camera_id));

    // Set the camera geometry parameters
    RT_CHECK_ERROR(rtVariableSet1f(camera_viewplane_length_RTvariable, params.camera_viewplane_length));
    RT_CHECK_ERROR(rtVariableSet2i(camera_resolution_full_RTvariable, params.camera_resolution_full.x, params.camera_resolution_full.y));

    // Only zero camera buffer when starting a new camera or band count changes.
    // Multiple tiles for the same camera accumulate into the same buffer without re-zeroing.
    size_t total_pixels = params.camera_resolution_full.x * params.camera_resolution_full.y;
    size_t buffer_size = total_pixels * params.num_bands_launch;
    if (params.camera_id != current_camera_launch_id || params.num_bands_launch != current_launch_band_count) {
        if (buffer_size > 0) {
            zeroBuffer1D(radiation_in_camera_RTbuffer, buffer_size);
        }
        current_camera_launch_id = params.camera_id;
        current_launch_band_count = params.num_bands_launch;
    }

    // Validate context to ensure acceleration structure is built and buffers are synchronized
    RT_CHECK_ERROR(rtContextValidate(OptiX_Context));

    // Launch camera rays: dimension = (antialiasing_samples, resolution.x, resolution.y) for pixel sampling
    RT_CHECK_ERROR(rtContextLaunch3D(OptiX_Context, ENTRY_CAMERA, params.antialiasing_samples, params.camera_resolution.x, params.camera_resolution.y));
}

void OptiX6Backend::launchPixelLabelRays(const RayTracingLaunchParams &params) {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::launchPixelLabelRays): Backend not initialized.");
    }
    if (params.band_launch_flag.empty()) {
        helios_runtime_error("ERROR (OptiX6Backend::launchPixelLabelRays): The launch parameters do not say which bands are launched. "
                             "They are needed to tell which primitives are translucent covers (glass) that the ray passes through.");
    }

    // Set launch parameters
    launchParamsToVariables(params);

    // Camera pose and pixel geometry from the launch parameters, so labels do not depend on a preceding launchCameraRays() call
    RT_CHECK_ERROR(rtVariableSet3f(camera_position_RTvariable, params.camera_position.x, params.camera_position.y, params.camera_position.z));
    RT_CHECK_ERROR(rtVariableSet2i(camera_tile_RTvariable, params.camera_tile.x, params.camera_tile.y));
    RT_CHECK_ERROR(rtVariableSet2f(camera_direction_RTvariable, params.camera_direction.x, params.camera_direction.y));
    RT_CHECK_ERROR(rtVariableSet1f(camera_focal_length_RTvariable, params.camera_focal_length));
    RT_CHECK_ERROR(rtVariableSet1f(FOV_aspect_ratio_RTvariable, params.camera_fov_aspect));
    RT_CHECK_ERROR(rtVariableSet1f(camera_viewplane_length_RTvariable, params.camera_viewplane_length));
    RT_CHECK_ERROR(rtVariableSet2i(camera_resolution_full_RTvariable, params.camera_resolution_full.x, params.camera_resolution_full.y));

    // Set camera pixel offset for tiling
    RT_CHECK_ERROR(rtVariableSet1ui(camera_pixel_offset_x_RTvariable, params.camera_pixel_offset.x));
    RT_CHECK_ERROR(rtVariableSet1ui(camera_pixel_offset_y_RTvariable, params.camera_pixel_offset.y));

    // NOTE: Camera pixel buffers must be zeroed BEFORE the tile loop, not here!
    // Zeroing happens in zeroCameraPixelBuffers() called from RadiationModel.cpp

    // Launch pixel label rays: dimension = (1, resolution.x, resolution.y) - no antialiasing
    RT_CHECK_ERROR(rtContextLaunch3D(OptiX_Context, ENTRY_PIXEL_LABEL, 1, params.camera_resolution.x, params.camera_resolution.y));
}

void OptiX6Backend::getRadiationResults(RayTracingResults &results, uint32_t fields) {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::getRadiationResults): Backend not initialized.");
    }

    // Extract the requested results from OptiX buffers
    buffersToResults(results, fields);

    // Set dimension information
    results.num_primitives = current_primitive_count;
    results.num_bands = current_band_count;
    results.num_sources = current_source_count;
    results.num_cameras = current_camera_count;
}

void OptiX6Backend::getCameraResults(std::vector<float> &pixel_data, std::vector<uint> &pixel_labels, std::vector<float> &pixel_depths, uint camera_id, const helios::int2 &resolution) {

    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::getCameraResults): Backend not initialized.");
    }

    // Extract camera pixel data from buffers
    pixel_data = getOptiXbufferData(radiation_in_camera_RTbuffer);
    pixel_labels = getOptiXbufferData_ui(camera_pixel_label_RTbuffer);
    pixel_depths = getOptiXbufferData(camera_pixel_depth_RTbuffer);

    // A non-finite pixel would make the auto-exposure gain NaN and the whole frame black with no error, as the Vulkan backend also checks
    for (size_t i = 0; i < pixel_data.size(); i++) {
        if (!std::isfinite(pixel_data[i])) {
            helios_runtime_error("ERROR (OptiX6Backend::getCameraResults): Ray tracing produced a non-finite value (" + std::to_string(pixel_data[i]) + ") for camera " + std::to_string(camera_id) + " at index " + std::to_string(i) + " of " +
                                 std::to_string(pixel_data.size()) + " of the pixel radiation buffer. The image is unusable; please report this with the scene that produced it.");
        }
    }
}

void OptiX6Backend::getWhiteReferenceResults(std::vector<float> &white_reference_top, std::vector<float> &white_reference_bottom) {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::getWhiteReferenceResults): Backend not initialized.");
    }

    white_reference_top.clear();
    white_reference_bottom.clear();
    if (current_camera_count == 0) {
        return; // The buffers hold a one-element placeholder
    }
    white_reference_top = getOptiXbufferData(white_reference_top_cam_RTbuffer);
    white_reference_bottom = getOptiXbufferData(white_reference_bottom_cam_RTbuffer);
}

void OptiX6Backend::getForwardScatterResults(std::vector<float> &forward_scatter, size_t launch_band_count) {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::getForwardScatterResults): Backend not initialized.");
    }
    const size_t required = current_primitive_count * launch_band_count;
    forward_scatter = getOptiXbufferData(forward_scatter_RTbuffer);
    if (forward_scatter.size() < required) {
        helios_runtime_error("ERROR (OptiX6Backend::getForwardScatterResults): The forward scattering buffer holds " + std::to_string(forward_scatter.size()) + " values, fewer than the " + std::to_string(required) +
                             " required. zeroScatterBuffers() must be called before the scattering launch.");
    }
    forward_scatter.resize(required);
}

void OptiX6Backend::getRadiationInTopResults(std::vector<float> &radiation_in_top) {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::getRadiationInTopResults): Backend not initialized.");
    }
    if (!face_absorption_enabled) {
        helios_runtime_error("ERROR (OptiX6Backend::getRadiationInTopResults): Face absorption tracking was not enabled by the last zeroRadiationBuffers() call, so the absorbed radiation that arrived on the top face was not recorded.");
    }
    radiation_in_top = getOptiXbufferData(radiation_in_top_RTbuffer);
}

size_t OptiX6Backend::getRadiationInTopBufferSize() const {
    RTsize allocated_size = 0;
    RT_CHECK_ERROR(rtBufferGetSize1D(radiation_in_top_RTbuffer, &allocated_size));
    return allocated_size;
}

size_t OptiX6Backend::getAbandonedRayCount() {
    return getOptiXbufferData_ui(abandoned_ray_count_RTbuffer).at(0);
}

void OptiX6Backend::zeroRadiationBuffers(size_t launch_band_count, bool track_face_absorption, bool record_normal_map_moments) {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::zeroRadiationBuffers): Backend not initialized.");
    }

    // Validation: launch bands cannot exceed global bands
    if (launch_band_count > current_band_count) {
        helios_runtime_error("ERROR (OptiX6Backend::zeroRadiationBuffers): launch_band_count (" + std::to_string(launch_band_count) + ") exceeds current_band_count (" + std::to_string(current_band_count) + ").");
    }

    // Reset camera launch ID so camera pixel buffers get re-zeroed in launchCameraRays().
    //
    // radiation_in_camera_RTbuffer accumulates across the tiles of one camera launch, so it is
    // zeroed only when the camera ID or launch band count changes. Nothing else ever reset this
    // latch, so a second runBand() rendering the SAME camera with the same bands matched the
    // existing ID, skipped the zero, and traced on top of the previous image -- doubling it.
    // Zeroing at the start of every runBand() is what OptiX8Backend already does; this is the
    // OptiX 6.5 counterpart, which it never had.
    current_camera_launch_id = UINT32_MAX;

    // Zero all radiation result buffers (use current_band_count for global accumulation)
    // Note: Bbox primitives don't accumulate radiation (they only wrap rays),
    // so buffers are sized for real primitives only
    // The outgoing and scattered buffers hold one block per outgoing component
    // The directions of the diffuse radiation reaching normal-mapped primitives, accumulated by every diffuse launch of a runBand() for the cameras
    // With a background field, its moments follow in a second set of slots
    normal_map_moment_count = record_normal_map_moments ? current_flux_field_count * normal_map_slot_count * 2 * launch_band_count * 3 : 0;
    zeroBuffer1D(normal_map_moments_RTbuffer, std::max<size_t>(1, normal_map_moment_count));

    // The outgoing and scattered buffers also hold the background field's slots, if there is one: [component][flux slot][band]
    size_t buffer_size = current_primitive_count * current_band_count;
    const size_t outgoing_size = outgoing_components * current_flux_slot_count * current_band_count;
    if (buffer_size > 0) {
        zeroBuffer1D(radiation_in_RTbuffer, buffer_size);
        zeroBuffer1D(radiation_out_top_RTbuffer, outgoing_size);
        zeroBuffer1D(radiation_out_bottom_RTbuffer, outgoing_size);
        zeroBuffer1D(scatter_buff_top_RTbuffer, outgoing_size);
        zeroBuffer1D(scatter_buff_bottom_RTbuffer, outgoing_size);
    }

    // Zero camera scatter buffers (use launch_band_count for per-launch sizing)
    // Camera scatter holds one [flux slot][band] block per camera: [camera][flux slot][band]
    // The white reference is [camera][primitive][band], that of the scene as it is, and is zeroed only here: it accumulates over all the launches of a runBand().
    if (current_camera_count > 0) {
        size_t cam_scatter_size = current_camera_count * current_flux_slot_count * launch_band_count;
        size_t white_reference_size = current_camera_count * current_primitive_count * launch_band_count;
        if (cam_scatter_size > 0) {
            zeroBuffer1D(scatter_buff_top_cam_RTbuffer, outgoing_components * cam_scatter_size);
            zeroBuffer1D(scatter_buff_bottom_cam_RTbuffer, outgoing_components * cam_scatter_size);
            zeroBuffer1D(white_reference_top_cam_RTbuffer, white_reference_size);
            zeroBuffer1D(white_reference_bottom_cam_RTbuffer, white_reference_size);
        }
    }

    // Zero the direct flux reaching primitives with a surface layer [source][flux slot][band]. Without surface layers nothing reads or
    // writes it, so it is shrunk to a one-element placeholder.
    size_t specular_size = current_source_count * current_flux_slot_count * current_band_count;
    if (specular_reflection_enabled && specular_size > 0) {
        zeroBuffer1D(radiation_specular_RTbuffer, specular_size);
    } else {
        zeroBuffer1D(radiation_specular_RTbuffer, 1);
    }

    // Absorbed radiation that arrived on the top face [primitive][launch band]. Without face absorption tracking the programs skip the write, so it is shrunk to a
    // one-element placeholder.
    const size_t radiation_in_top_size = current_primitive_count * launch_band_count;
    face_absorption_enabled = track_face_absorption && radiation_in_top_size > 0;
    zeroBuffer1D(radiation_in_top_RTbuffer, face_absorption_enabled ? radiation_in_top_size : 1);
    RT_CHECK_ERROR(rtVariableSet1ui(face_absorption_enabled_RTvariable, face_absorption_enabled ? 1 : 0));
}

void OptiX6Backend::zeroAbandonedRayCount() {
    zeroBuffer1D(abandoned_ray_count_RTbuffer, 1);
}

void OptiX6Backend::zeroScatterBuffers() {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::zeroScatterBuffers): Backend not initialized.");
    }

    // Zero primitive scatter buffers (between iterations), every outgoing component
    size_t buffer_size = outgoing_components * current_flux_slot_count * current_band_count;
    if (buffer_size > 0) {
        zeroBuffer1D(scatter_buff_top_RTbuffer, buffer_size);
        zeroBuffer1D(scatter_buff_bottom_RTbuffer, buffer_size);
        zeroBuffer1D(forward_scatter_RTbuffer, current_primitive_count * current_band_count); // per primitive: that of the scene as it is
    }

    // NOTE: Camera scatter buffers are NOT zeroed here
    // They accumulate across all scatter iterations and are only zeroed once in zeroRadiationBuffers()
}

void OptiX6Backend::uploadVertexRadiationOut(const std::vector<float> &vertex_radiation_out_top, const std::vector<float> &vertex_radiation_out_bottom) {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::uploadVertexRadiationOut): Backend not initialized.");
    }

    if (vertex_radiation_out_top.empty() || vertex_radiation_out_bottom.empty()) {
        return; // camera flux smoothing is disabled, so there is nothing for the camera program to read
    }

    // The buffers are [component][field][vertex][launch band]
    const size_t values_per_vertex = outgoing_components * current_flux_field_count * spectral_launch_band_count;
    if (values_per_vertex == 0 || vertex_radiation_out_top.size() % values_per_vertex != 0 || vertex_radiation_out_bottom.size() != vertex_radiation_out_top.size()) {
        helios_runtime_error("ERROR (OptiX6Backend::uploadVertexRadiationOut): The vertex outgoing radiation holds " + std::to_string(vertex_radiation_out_top.size()) + " and " + std::to_string(vertex_radiation_out_bottom.size()) +
                             " values, which is not a whole number of vertices for " + std::to_string(outgoing_components) + " component(s), " + std::to_string(current_flux_field_count) + " field(s) and " +
                             std::to_string(spectral_launch_band_count) + " launched band(s). zeroCameraScatterBuffers() must be called for the current launch before the vertex radiation is uploaded.");
    }
    RT_CHECK_ERROR(rtVariableSet1ui(vertex_field_stride_RTvariable, static_cast<uint>(vertex_radiation_out_top.size() / values_per_vertex)));

    initializeBuffer1Df(vertex_radiation_out_top_RTbuffer, vertex_radiation_out_top);
    initializeBuffer1Df(vertex_radiation_out_bottom_RTbuffer, vertex_radiation_out_bottom);
}

void OptiX6Backend::getNormalMapMoments(std::vector<float> &moments) {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::getNormalMapMoments): Backend not initialized.");
    }
    moments.clear();
    if (normal_map_moment_count == 0) {
        return;
    }
    moments = getOptiXbufferData(normal_map_moments_RTbuffer);
    if (moments.size() < normal_map_moment_count) {
        helios_runtime_error("ERROR (OptiX6Backend::getNormalMapMoments): The normal-map moment buffer holds " + std::to_string(moments.size()) + " values, but " + std::to_string(normal_map_moment_count) + " were recorded.");
    }
    moments.resize(normal_map_moment_count);
}

void OptiX6Backend::uploadVertexNormalMapMoments(const std::vector<float> &vertex_moments) {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::uploadVertexNormalMapMoments): Backend not initialized.");
    }
    if (vertex_moments.size() % 6 != 0) {
        helios_runtime_error("ERROR (OptiX6Backend::uploadVertexNormalMapMoments): The vertex moments hold " + std::to_string(vertex_moments.size()) + " values, which is not three per face of each vertex and band.");
    }
    if (vertex_moments.empty()) {
        zeroBuffer1D(vertex_normal_map_moments_RTbuffer, 1); // a single element reads as none
        return;
    }
    initializeBuffer1Df(vertex_normal_map_moments_RTbuffer, vertex_moments);
}

void OptiX6Backend::uploadVertexNormals(const std::vector<float> &vertex_normals) {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::uploadVertexNormals): Backend not initialized.");
    }
    if (vertex_normals.size() % 3 != 0) {
        helios_runtime_error("ERROR (OptiX6Backend::uploadVertexNormals): The vertex normals hold " + std::to_string(vertex_normals.size()) + " values, which is not three per vertex.");
    }
    if (vertex_normals.empty()) {
        zeroBuffer1D(vertex_normals_RTbuffer, 1); // a single element reads as no normals
        return;
    }
    initializeBuffer1Df(vertex_normals_RTbuffer, vertex_normals);
}

void OptiX6Backend::zeroCameraScatterBuffers(size_t launch_band_count) {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::zeroCameraScatterBuffers): Backend not initialized.");
    }

    // Validation: launch bands cannot exceed global bands
    if (launch_band_count > current_band_count) {
        helios_runtime_error("ERROR (OptiX6Backend::zeroCameraScatterBuffers): launch_band_count (" + std::to_string(launch_band_count) + ") exceeds current_band_count (" + std::to_string(current_band_count) + ").");
    }

    // Zero camera scatter buffers (use launch_band_count for per-launch sizing); one [flux slot][band] block per camera
    if (current_camera_count > 0) {
        size_t buffer_size = outgoing_components * current_camera_count * current_flux_slot_count * launch_band_count;
        if (buffer_size > 0) {
            zeroBuffer1D(scatter_buff_top_cam_RTbuffer, buffer_size);
            zeroBuffer1D(scatter_buff_bottom_cam_RTbuffer, buffer_size);
        }
    }

    // The radiation reaching primitives with a spectral texture, which cameras need to see their classes: [face][source slot][flux slot][band]
    spectral_launch_band_count = launch_band_count;
    spectral_incident_count = (current_camera_count > 0 && palette_entry_count > 0) ? 2 * (current_source_count + 1) * current_flux_slot_count * launch_band_count : 0;
    if (spectral_incident_count > 0) {
        zeroBuffer1D(spectral_incident_RTbuffer, spectral_incident_count);
    }
    RT_CHECK_ERROR(rtVariableSet1ui(spectral_incident_enabled_RTvariable, spectral_incident_count > 0 ? 1u : 0u));
}

void OptiX6Backend::uploadSpectralCameraFlux(const std::vector<uint32_t> &class_flux_offset, const std::vector<float> &class_flux) {
    if (!class_flux_offset.empty() && class_flux_offset.size() != current_flux_slot_count) {
        helios_runtime_error("ERROR (OptiX6Backend::uploadSpectralCameraFlux): There are " + std::to_string(class_flux_offset.size()) + " class-flux offsets for " + std::to_string(current_flux_slot_count) + " flux slots.");
    }
    initializeBuffer1Dui(spectral_camera_flux_RTbuffer, packSpectralCameraFlux(class_flux_offset, class_flux, spectral_launch_band_count));
}

void OptiX6Backend::uploadSpectralVertexIncident(const std::vector<float> &vertex_values, uint32_t layer_count, uint32_t camera) {
    initializeBuffer1Dui(spectral_vertex_RTbuffer, packSpectralVertexIncident(vertex_values, layer_count, spectral_launch_band_count, camera));
}

void OptiX6Backend::zeroCameraPixelBuffers(const helios::int2 &resolution) {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::zeroCameraPixelBuffers): Backend not initialized.");
    }

    // Zero pixel label and depth buffers for full resolution
    size_t total_pixels = resolution.x * resolution.y;
    if (total_pixels > 0) {
        zeroBuffer1D(camera_pixel_label_RTbuffer, total_pixels);
        zeroBuffer1D(camera_pixel_depth_RTbuffer, total_pixels);
    }

    // The class of the spectral texture seen in each pixel, written only where a primitive has a spectral texture
    camera_pixel_class_count = (palette_entry_count > 0) ? total_pixels : 0;
    if (camera_pixel_class_count > 0) {
        zeroBuffer1D(camera_pixel_class_RTbuffer, camera_pixel_class_count);
    }
}

void OptiX6Backend::getCameraPixelSpectralClasses(std::vector<uint> &pixel_classes, const helios::int2 &resolution) {
    const size_t total_pixels = size_t(resolution.x) * size_t(resolution.y);
    if (camera_pixel_class_count == 0 || camera_pixel_class_count != total_pixels) {
        helios_runtime_error("ERROR (OptiX6Backend::getCameraPixelSpectralClasses): No classes of spectral textures were recorded for a " + std::to_string(resolution.x) + " x " + std::to_string(resolution.y) +
                             " camera. They are recorded by the pixel-label launch when some primitive has a spectral texture.");
    }
    pixel_classes = getOptiXbufferData_ui(camera_pixel_class_RTbuffer);
}

void OptiX6Backend::copyScatterToRadiation() {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::copyScatterToRadiation): Backend not initialized.");
    }

    // Copy scatter buffer contents to radiation_out buffers
    copyBuffer1D(scatter_buff_top_RTbuffer, radiation_out_top_RTbuffer);
    copyBuffer1D(scatter_buff_bottom_RTbuffer, radiation_out_bottom_RTbuffer);
}

void OptiX6Backend::uploadRadiationOut(const std::vector<float> &radiation_out_top, const std::vector<float> &radiation_out_bottom) {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::uploadRadiationOut): Backend not initialized.");
    }

    if (!radiation_out_top.empty()) {
        initializeBuffer1Df(radiation_out_top_RTbuffer, radiation_out_top);
    }
    if (!radiation_out_bottom.empty()) {
        initializeBuffer1Df(radiation_out_bottom_RTbuffer, radiation_out_bottom);
    }
}

void OptiX6Backend::uploadSourceFluxes(const std::vector<float> &fluxes) {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::uploadSourceFluxes): Backend not initialized.");
    }

    if (!fluxes.empty()) {
        initializeBuffer1Df(source_fluxes_RTbuffer, fluxes);
    }
}

void OptiX6Backend::uploadSourceFluxesCam(const std::vector<float> &fluxes_cam) {
    // No-op for OptiX backend - source_fluxes_cam is uploaded as part of updateSources()
    // via sourcesToBuffers() which calls initializeBuffer1Df(source_fluxes_cam_RTbuffer, fluxes_cam)
    // OptiX handles camera spectral weights through its own mechanism in the source data structure
}

void OptiX6Backend::queryGPUMemory() const {
    if (!is_initialized) {
        std::cout << "Backend not initialized - cannot query GPU memory." << std::endl;
        return;
    }

    RTsize available_bytes;
    RT_CHECK_ERROR(rtContextGetAttribute(OptiX_Context, RT_CONTEXT_ATTRIBUTE_AVAILABLE_DEVICE_MEMORY, sizeof(RTsize), &available_bytes));
    std::cout << "GPU memory: " << static_cast<float>(available_bytes) / (1024.0f * 1024.0f) << " MB available" << std::endl;
}

std::string OptiX6Backend::getBackendName() const {
    return "OptiX 6.5";
}

// ========== Error Handling Helpers ==========

//! Raise the error of a failed OptiX call (RT_CHECK_ERROR)
static void sutilHandleError(RTcontext context, RTresult code, const char *file, int line) {
    const char *message = nullptr;
    rtContextGetErrorString(context, code, &message);
    helios_runtime_error("ERROR (OptiX6Backend): OptiX call failed: " + std::string(message != nullptr ? message : "unknown error") + " (" + std::string(file) + ":" + std::to_string(line) + ").");
}

// ========== Private Helper Methods: Buffer Management ==========

void OptiX6Backend::addBuffer(const char *name, RTbuffer &buffer, RTvariable &variable, RTbuffertype type, RTformat format, size_t dimension) {
    RT_CHECK_ERROR(rtBufferCreate(OptiX_Context, type, &buffer));
    RT_CHECK_ERROR(rtBufferSetFormat(buffer, format));
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, name, &variable));
    RT_CHECK_ERROR(rtVariableSetObject(variable, buffer));
    if (dimension == 1) {
        zeroBuffer1D(buffer, 1);
    } else if (dimension == 2) {
        zeroBuffer2D(buffer, helios::make_int2(1, 1));
    } else {
        helios_runtime_error("ERROR (OptiX6Backend::addBuffer): invalid buffer dimension of " + std::to_string(dimension) + ", must be 1 or 2.");
    }
}

void OptiX6Backend::addDoubleBuffer(const char *name, RTbuffer &buffer, RTvariable &variable, RTbuffertype type) {
    RT_CHECK_ERROR(rtBufferCreate(OptiX_Context, type, &buffer));
    RT_CHECK_ERROR(rtBufferSetFormat(buffer, RT_FORMAT_USER));
    RT_CHECK_ERROR(rtBufferSetElementSize(buffer, sizeof(double)));
    RT_CHECK_ERROR(rtContextDeclareVariable(OptiX_Context, name, &variable));
    RT_CHECK_ERROR(rtVariableSetObject(variable, buffer));
    zeroBuffer1D(buffer, 1);
}

void OptiX6Backend::requireDoubleElements(const char *caller, RTbuffer buffer) {
    RTsize element_size;
    RT_CHECK_ERROR(rtBufferGetElementSize(buffer, &element_size));
    if (element_size != sizeof(double)) {
        helios_runtime_error(std::string("ERROR (OptiX6Backend::") + caller + "): Buffers of user-defined format must hold double-precision values of " + std::to_string(sizeof(double)) + " bytes, but this one has elements of " +
                             std::to_string(element_size) + " bytes.");
    }
}

void OptiX6Backend::zeroBuffer1D(RTbuffer &buffer, size_t bsize) {
    RTformat format;
    RT_CHECK_ERROR(rtBufferGetFormat(buffer, &format));
    if (format == RT_FORMAT_USER) {
        requireDoubleElements("zeroBuffer1D", buffer);
    }

    RT_CHECK_ERROR(rtBufferSetSize1D(buffer, bsize));

    void *ptr;
    RT_CHECK_ERROR(rtBufferMap(buffer, &ptr));

    if (format == RT_FORMAT_FLOAT) {
        float *data = (float *) ptr;
        for (size_t i = 0; i < bsize; i++) {
            data[i] = 0.0f;
        }
    } else if (format == RT_FORMAT_USER) {
        double *data = (double *) ptr;
        for (size_t i = 0; i < bsize; i++) {
            data[i] = 0.0;
        }
    } else if (format == RT_FORMAT_FLOAT2) {
        optix::float2 *data = (optix::float2 *) ptr;
        for (size_t i = 0; i < bsize; i++) {
            data[i] = optix::make_float2(0, 0);
        }
    } else if (format == RT_FORMAT_FLOAT3) {
        optix::float3 *data = (optix::float3 *) ptr;
        for (size_t i = 0; i < bsize; i++) {
            data[i] = optix::make_float3(0, 0, 0);
        }
    } else if (format == RT_FORMAT_FLOAT4) {
        optix::float4 *data = (optix::float4 *) ptr;
        for (size_t i = 0; i < bsize; i++) {
            data[i] = optix::make_float4(0, 0, 0, 0);
        }
    } else if (format == RT_FORMAT_UNSIGNED_INT) {
        uint *data = (uint *) ptr;
        for (size_t i = 0; i < bsize; i++) {
            data[i] = 0;
        }
    } else if (format == RT_FORMAT_INT) {
        int *data = (int *) ptr;
        for (size_t i = 0; i < bsize; i++) {
            data[i] = 0;
        }
    } else if (format == RT_FORMAT_INT2) {
        optix::int2 *data = (optix::int2 *) ptr;
        for (size_t i = 0; i < bsize; i++) {
            data[i] = optix::make_int2(0, 0);
        }
    } else if (format == RT_FORMAT_BYTE) {
        char *data = (char *) ptr;
        for (size_t i = 0; i < bsize; i++) {
            data[i] = 0;
        }
    } else {
        RT_CHECK_ERROR(rtBufferUnmap(buffer));
        helios_runtime_error("ERROR (OptiX6Backend::zeroBuffer1D): Unsupported buffer format.");
    }

    RT_CHECK_ERROR(rtBufferUnmap(buffer));
}

void OptiX6Backend::zeroBuffer2D(RTbuffer &buffer, const helios::int2 &bsize) {
    RTformat format;
    RT_CHECK_ERROR(rtBufferGetFormat(buffer, &format));

    if (format == RT_FORMAT_FLOAT) {
        std::vector<std::vector<float>> array(bsize.y, std::vector<float>(bsize.x, 0.0f));
        initializeBuffer2Df(buffer, array);
    } else if (format == RT_FORMAT_FLOAT2) {
        std::vector<std::vector<helios::vec2>> array(bsize.y, std::vector<helios::vec2>(bsize.x, helios::make_vec2(0, 0)));
        initializeBuffer2Dfloat2(buffer, array);
    } else if (format == RT_FORMAT_FLOAT3) {
        std::vector<std::vector<optix::float3>> array(bsize.y, std::vector<optix::float3>(bsize.x, optix::make_float3(0, 0, 0)));
        initializeBuffer2Dfloat3(buffer, array);
    } else {
        helios_runtime_error("ERROR (OptiX6Backend::zeroBuffer2D): Unsupported buffer format.");
    }
}

void OptiX6Backend::initializeBuffer1Df(RTbuffer &buffer, const std::vector<float> &array) {
    size_t bsize = array.size();
    RT_CHECK_ERROR(rtBufferSetSize1D(buffer, bsize));

    RTformat format;
    RT_CHECK_ERROR(rtBufferGetFormat(buffer, &format));
    if (format != RT_FORMAT_FLOAT) {
        helios_runtime_error("ERROR (OptiX6Backend::initializeBuffer1Df): Buffer must have type float.");
    }

    void *ptr;
    RT_CHECK_ERROR(rtBufferMap(buffer, &ptr));
    float *data = (float *) ptr;
    for (size_t i = 0; i < bsize; i++) {
        data[i] = array[i];
    }
    RT_CHECK_ERROR(rtBufferUnmap(buffer));
}

void OptiX6Backend::initializeBuffer1Dui(RTbuffer &buffer, const std::vector<uint> &array) {
    size_t bsize = array.size();
    RT_CHECK_ERROR(rtBufferSetSize1D(buffer, bsize));

    RTformat format;
    RT_CHECK_ERROR(rtBufferGetFormat(buffer, &format));
    if (format != RT_FORMAT_UNSIGNED_INT) {
        helios_runtime_error("ERROR (OptiX6Backend::initializeBuffer1Dui): Buffer must have type unsigned int.");
    }

    void *ptr;
    RT_CHECK_ERROR(rtBufferMap(buffer, &ptr));
    uint *data = (uint *) ptr;
    for (size_t i = 0; i < bsize; i++) {
        data[i] = array[i];
    }
    RT_CHECK_ERROR(rtBufferUnmap(buffer));
}

void OptiX6Backend::initializeBuffer1Di(RTbuffer &buffer, const std::vector<int> &array) {
    size_t bsize = array.size();
    RT_CHECK_ERROR(rtBufferSetSize1D(buffer, bsize));

    RTformat format;
    RT_CHECK_ERROR(rtBufferGetFormat(buffer, &format));
    if (format != RT_FORMAT_INT) {
        helios_runtime_error("ERROR (OptiX6Backend::initializeBuffer1Di): Buffer must have type int.");
    }

    void *ptr;
    RT_CHECK_ERROR(rtBufferMap(buffer, &ptr));
    int *data = (int *) ptr;
    for (size_t i = 0; i < bsize; i++) {
        data[i] = array[i];
    }
    RT_CHECK_ERROR(rtBufferUnmap(buffer));
}

void OptiX6Backend::initializeBuffer1Dchar(RTbuffer &buffer, const std::vector<char> &array) {
    size_t bsize = array.size();
    RT_CHECK_ERROR(rtBufferSetSize1D(buffer, bsize));

    RTformat format;
    RT_CHECK_ERROR(rtBufferGetFormat(buffer, &format));
    if (format != RT_FORMAT_BYTE) {
        helios_runtime_error("ERROR (OptiX6Backend::initializeBuffer1Dchar): Buffer must have type char.");
    }

    void *ptr;
    RT_CHECK_ERROR(rtBufferMap(buffer, &ptr));
    char *data = (char *) ptr;
    for (size_t i = 0; i < bsize; i++) {
        data[i] = array[i];
    }
    RT_CHECK_ERROR(rtBufferUnmap(buffer));
}

void OptiX6Backend::initializeBuffer1Dbool(RTbuffer &buffer, const std::vector<bool> &array) {
    size_t bsize = array.size();
    RT_CHECK_ERROR(rtBufferSetSize1D(buffer, bsize));

    void *ptr;
    RT_CHECK_ERROR(rtBufferMap(buffer, &ptr));
    char *data = (char *) ptr;
    for (size_t i = 0; i < bsize; i++) {
        data[i] = array[i] ? 1 : 0;
    }
    RT_CHECK_ERROR(rtBufferUnmap(buffer));
}

void OptiX6Backend::initializeBuffer1Dfloat2(RTbuffer &buffer, const std::vector<helios::vec2> &array) {
    size_t bsize = array.size();
    RT_CHECK_ERROR(rtBufferSetSize1D(buffer, bsize));

    void *ptr;
    RT_CHECK_ERROR(rtBufferMap(buffer, &ptr));
    optix::float2 *data = (optix::float2 *) ptr;
    for (size_t i = 0; i < bsize; i++) {
        data[i] = optix::make_float2(array[i].x, array[i].y);
    }
    RT_CHECK_ERROR(rtBufferUnmap(buffer));
}

void OptiX6Backend::initializeBuffer1Dfloat3(RTbuffer &buffer, const std::vector<helios::vec3> &array) {
    size_t bsize = array.size();
    RT_CHECK_ERROR(rtBufferSetSize1D(buffer, bsize));

    void *ptr;
    RT_CHECK_ERROR(rtBufferMap(buffer, &ptr));
    optix::float3 *data = (optix::float3 *) ptr;
    for (size_t i = 0; i < bsize; i++) {
        data[i] = optix::make_float3(array[i].x, array[i].y, array[i].z);
    }
    RT_CHECK_ERROR(rtBufferUnmap(buffer));
}

void OptiX6Backend::initializeBuffer1Dfloat4(RTbuffer &buffer, const std::vector<helios::vec4> &array) {
    size_t bsize = array.size();
    RT_CHECK_ERROR(rtBufferSetSize1D(buffer, bsize));

    void *ptr;
    RT_CHECK_ERROR(rtBufferMap(buffer, &ptr));
    optix::float4 *data = (optix::float4 *) ptr;
    for (size_t i = 0; i < bsize; i++) {
        data[i] = optix::make_float4(array[i].x, array[i].y, array[i].z, array[i].w);
    }
    RT_CHECK_ERROR(rtBufferUnmap(buffer));
}

void OptiX6Backend::initializeBuffer1Dint2(RTbuffer &buffer, const std::vector<helios::int2> &array) {
    size_t bsize = array.size();
    RT_CHECK_ERROR(rtBufferSetSize1D(buffer, bsize));

    void *ptr;
    RT_CHECK_ERROR(rtBufferMap(buffer, &ptr));
    optix::int2 *data = (optix::int2 *) ptr;
    for (size_t i = 0; i < bsize; i++) {
        data[i] = optix::make_int2(array[i].x, array[i].y);
    }
    RT_CHECK_ERROR(rtBufferUnmap(buffer));
}

void OptiX6Backend::initializeBuffer2Dfloat2(RTbuffer &buffer, const std::vector<std::vector<helios::vec2>> &array) {
    helios::int2 bsize;
    bsize.y = array.size();
    bsize.x = (bsize.y == 0) ? 0 : array.front().size();

    RT_CHECK_ERROR(rtBufferSetSize2D(buffer, bsize.x, bsize.y));

    void *ptr;
    RT_CHECK_ERROR(rtBufferMap(buffer, &ptr));
    optix::float2 *data = (optix::float2 *) ptr;
    for (int j = 0; j < bsize.y; j++) {
        for (int i = 0; i < bsize.x; i++) {
            data[i + j * bsize.x] = optix::make_float2(array[j][i].x, array[j][i].y);
        }
    }
    RT_CHECK_ERROR(rtBufferUnmap(buffer));
}

void OptiX6Backend::initializeBuffer2Df(RTbuffer &buffer, const std::vector<std::vector<float>> &array) {
    helios::int2 bsize;
    bsize.y = array.size();
    bsize.x = (bsize.y == 0) ? 0 : array.front().size();

    RT_CHECK_ERROR(rtBufferSetSize2D(buffer, bsize.x, bsize.y));

    RTformat format;
    RT_CHECK_ERROR(rtBufferGetFormat(buffer, &format));
    if (format != RT_FORMAT_FLOAT) {
        helios_runtime_error("ERROR (OptiX6Backend::initializeBuffer2Df): Buffer must have type float.");
    }

    void *ptr;
    RT_CHECK_ERROR(rtBufferMap(buffer, &ptr));
    float *data = (float *) ptr;
    for (int j = 0; j < bsize.y; j++) {
        for (int i = 0; i < bsize.x; i++) {
            data[i + j * bsize.x] = array[j][i];
        }
    }
    RT_CHECK_ERROR(rtBufferUnmap(buffer));
}

void OptiX6Backend::initializeBuffer2Dui(RTbuffer &buffer, const std::vector<std::vector<uint>> &array) {
    helios::int2 bsize;
    bsize.y = array.size();
    bsize.x = (bsize.y == 0) ? 0 : array.front().size();

    RT_CHECK_ERROR(rtBufferSetSize2D(buffer, bsize.x, bsize.y));

    RTformat format;
    RT_CHECK_ERROR(rtBufferGetFormat(buffer, &format));
    if (format != RT_FORMAT_UNSIGNED_INT) {
        helios_runtime_error("ERROR (OptiX6Backend::initializeBuffer2Dui): Buffer must have type unsigned int.");
    }

    void *ptr;
    RT_CHECK_ERROR(rtBufferMap(buffer, &ptr));
    uint *data = (uint *) ptr;
    for (int j = 0; j < bsize.y; j++) {
        for (int i = 0; i < bsize.x; i++) {
            data[i + j * bsize.x] = array[j][i];
        }
    }
    RT_CHECK_ERROR(rtBufferUnmap(buffer));
}

void OptiX6Backend::initializeBuffer2Di(RTbuffer &buffer, const std::vector<std::vector<int>> &array) {
    helios::int2 bsize;
    bsize.y = array.size();
    bsize.x = (bsize.y == 0) ? 0 : array.front().size();

    RT_CHECK_ERROR(rtBufferSetSize2D(buffer, bsize.x, bsize.y));

    RTformat format;
    RT_CHECK_ERROR(rtBufferGetFormat(buffer, &format));
    if (format != RT_FORMAT_INT) {
        helios_runtime_error("ERROR (OptiX6Backend::initializeBuffer2Di): Buffer must have type int.");
    }

    void *ptr;
    RT_CHECK_ERROR(rtBufferMap(buffer, &ptr));
    int *data = (int *) ptr;
    for (int j = 0; j < bsize.y; j++) {
        for (int i = 0; i < bsize.x; i++) {
            data[i + j * bsize.x] = array[j][i];
        }
    }
    RT_CHECK_ERROR(rtBufferUnmap(buffer));
}

void OptiX6Backend::initializeBuffer2Dfloat3(RTbuffer &buffer, const std::vector<std::vector<helios::vec3>> &array) {
    // Convert helios::vec3 to optix::float3
    std::vector<std::vector<optix::float3>> optix_array;
    optix_array.resize(array.size());
    for (size_t j = 0; j < array.size(); j++) {
        optix_array[j].resize(array[j].size());
        for (size_t i = 0; i < array[j].size(); i++) {
            optix_array[j][i] = optix::make_float3(array[j][i].x, array[j][i].y, array[j][i].z);
        }
    }
    initializeBuffer2Dfloat3(buffer, optix_array);
}

void OptiX6Backend::initializeBuffer2Dfloat3(RTbuffer &buffer, const std::vector<std::vector<optix::float3>> &array) {
    helios::int2 bsize;
    bsize.y = array.size();
    bsize.x = (bsize.y == 0) ? 0 : array.front().size();

    RT_CHECK_ERROR(rtBufferSetSize2D(buffer, bsize.x, bsize.y));

    RTformat format;
    RT_CHECK_ERROR(rtBufferGetFormat(buffer, &format));
    if (format != RT_FORMAT_FLOAT3) {
        helios_runtime_error("ERROR (OptiX6Backend::initializeBuffer2Dfloat3): Buffer must have type float3.");
    }

    void *ptr;
    RT_CHECK_ERROR(rtBufferMap(buffer, &ptr));
    optix::float3 *data = (optix::float3 *) ptr;
    for (int j = 0; j < bsize.y; j++) {
        for (int i = 0; i < bsize.x; i++) {
            data[i + j * bsize.x] = array[j][i];
        }
    }
    RT_CHECK_ERROR(rtBufferUnmap(buffer));
}

void OptiX6Backend::initializeBuffer3Dbool(RTbuffer &buffer, const std::vector<std::vector<std::vector<bool>>> &array) {
    // Template implementation for 3D buffers
    helios::int3 bsize;
    bsize.z = array.size();
    bsize.y = (bsize.z == 0) ? 0 : array.front().size();
    bsize.x = (bsize.y == 0) ? 0 : array.front().front().size();

    RT_CHECK_ERROR(rtBufferSetSize3D(buffer, bsize.x, bsize.y, bsize.z));

    void *ptr;
    RT_CHECK_ERROR(rtBufferMap(buffer, &ptr));
    char *data = (char *) ptr;
    for (int k = 0; k < bsize.z; k++) {
        for (int j = 0; j < bsize.y; j++) {
            for (int i = 0; i < bsize.x; i++) {
                data[i + j * bsize.x + k * bsize.x * bsize.y] = array[k][j][i] ? 1 : 0;
            }
        }
    }
    RT_CHECK_ERROR(rtBufferUnmap(buffer));
}

void OptiX6Backend::copyBuffer1D(RTbuffer &source, RTbuffer &dest) {
    RTformat source_format, dest_format;
    RT_CHECK_ERROR(rtBufferGetFormat(source, &source_format));
    RT_CHECK_ERROR(rtBufferGetFormat(dest, &dest_format));
    if (source_format == RT_FORMAT_USER) {
        requireDoubleElements("copyBuffer1D", source);
    }
    if ((source_format != RT_FORMAT_FLOAT && source_format != RT_FORMAT_USER) || dest_format != RT_FORMAT_FLOAT) {
        helios_runtime_error("ERROR (OptiX6Backend::copyBuffer1D): Only a float or double buffer can be copied, to a float buffer.");
    }

    RTsize bsize;
    RT_CHECK_ERROR(rtBufferGetSize1D(source, &bsize));
    RT_CHECK_ERROR(rtBufferSetSize1D(dest, bsize));

    void *ptr_src;
    RT_CHECK_ERROR(rtBufferMap(source, &ptr_src));
    void *ptr_dest;
    RT_CHECK_ERROR(rtBufferMap(dest, &ptr_dest));
    float *data_dest = (float *) ptr_dest;

    if (source_format == RT_FORMAT_USER) {
        const double *data_src = (const double *) ptr_src;
        for (size_t i = 0; i < bsize; i++) {
            data_dest[i] = static_cast<float>(data_src[i]);
        }
    } else {
        const float *data_src = (const float *) ptr_src;
        for (size_t i = 0; i < bsize; i++) {
            data_dest[i] = data_src[i];
        }
    }

    RT_CHECK_ERROR(rtBufferUnmap(source));
    RT_CHECK_ERROR(rtBufferUnmap(dest));
}

std::vector<float> OptiX6Backend::getOptiXbufferData(RTbuffer buffer) {
    RTformat format;
    RT_CHECK_ERROR(rtBufferGetFormat(buffer, &format));
    if (format == RT_FORMAT_USER) {
        requireDoubleElements("getOptiXbufferData", buffer);
    } else if (format != RT_FORMAT_FLOAT) {
        helios_runtime_error("ERROR (OptiX6Backend::getOptiXbufferData): Only float and double buffers can be read as floats, but this one has OptiX format " + std::to_string(format) + ".");
    }

    RTsize bsize;
    RT_CHECK_ERROR(rtBufferGetSize1D(buffer, &bsize));

    void *ptr;
    RT_CHECK_ERROR(rtBufferMap(buffer, &ptr));

    std::vector<float> result(bsize);
    if (format == RT_FORMAT_USER) {
        const double *data = (const double *) ptr;
        for (size_t i = 0; i < bsize; i++) {
            result[i] = static_cast<float>(data[i]);
        }
    } else {
        const float *data = (const float *) ptr;
        for (size_t i = 0; i < bsize; i++) {
            result[i] = data[i];
        }
    }

    RT_CHECK_ERROR(rtBufferUnmap(buffer));
    return result;
}

std::vector<uint> OptiX6Backend::getOptiXbufferData_ui(RTbuffer buffer) {
    RTsize bsize;
    RT_CHECK_ERROR(rtBufferGetSize1D(buffer, &bsize));

    void *ptr;
    RT_CHECK_ERROR(rtBufferMap(buffer, &ptr));
    uint *data = (uint *) ptr;

    std::vector<uint> result(bsize);
    for (size_t i = 0; i < bsize; i++) {
        result[i] = data[i];
    }

    RT_CHECK_ERROR(rtBufferUnmap(buffer));
    return result;
}

void OptiX6Backend::geometryToBuffers(const RayTracingGeometry &geometry) {
    // Convert backend-agnostic geometry data to OptiX buffers

    // Transform matrices: 1D vector → 2D buffer [primitive+bbox][16]
    // Geometry data only contains transforms for real primitives (not bboxes)
    // We append identity transforms for bboxes here
    if (!geometry.transform_matrices.empty()) {
        size_t total_count = geometry.primitive_count + geometry.bbox_count;
        std::vector<std::vector<float>> transform_2d(total_count);

        // Copy real primitive transforms
        for (size_t p = 0; p < geometry.primitive_count; p++) {
            transform_2d[p].resize(16);
            for (int i = 0; i < 16; i++) {
                transform_2d[p][i] = geometry.transform_matrices[p * 16 + i];
            }
        }

        // Append identity transforms for bboxes
        for (size_t b = 0; b < geometry.bbox_count; b++) {
            size_t bbox_idx = geometry.primitive_count + b;
            transform_2d[bbox_idx].resize(16, 0.0f);
            transform_2d[bbox_idx][0] = 1.0f; // m00
            transform_2d[bbox_idx][5] = 1.0f; // m11
            transform_2d[bbox_idx][10] = 1.0f; // m22
            transform_2d[bbox_idx][15] = 1.0f; // m33
        }

        initializeBuffer2Df(transform_matrix_RTbuffer, transform_2d);
    }

    // Primitive types: append bbox entries for OptiX
    if (!geometry.primitive_types.empty()) {
        std::vector<uint> types_with_bbox = geometry.primitive_types;
        for (size_t i = 0; i < geometry.bbox_count; i++) {
            types_with_bbox.push_back(5); // type=5 for bbox
        }
        initializeBuffer1Dui(primitive_type_RTbuffer, types_with_bbox);
    }

    // Primitive IDs: append bbox UUIDs for OptiX
    if (!geometry.primitive_UUIDs.empty()) {
        std::vector<uint> ids_with_bbox = geometry.primitive_UUIDs;
        for (size_t i = 0; i < geometry.bbox_count; i++) {
            ids_with_bbox.push_back(geometry.bbox_UUID_base + i);
        }
        initializeBuffer1Dui(primitiveID_RTbuffer, ids_with_bbox);
    }

    // Primitive positions (UUID → array position lookup)
    if (!geometry.primitive_positions.empty()) {
        initializeBuffer1Dui(primitive_positions_RTbuffer, geometry.primitive_positions);
    }

    // Object IDs: append bbox object IDs for OptiX
    if (!geometry.object_IDs.empty()) {
        std::vector<uint> obj_ids_with_bbox = geometry.object_IDs;
        for (size_t i = 0; i < geometry.bbox_count; i++) {
            obj_ids_with_bbox.push_back(geometry.primitive_count + i);
        }
        initializeBuffer1Dui(objectID_RTbuffer, obj_ids_with_bbox);
    }

    // Two-sided flags: append bbox flags for OptiX
    if (!geometry.twosided_flags.empty()) {
        std::vector<char> flags_with_bbox = geometry.twosided_flags;
        for (size_t i = 0; i < geometry.bbox_count; i++) {
            flags_with_bbox.push_back(1); // bboxes are two-sided
        }
        initializeBuffer1Dchar(twosided_flag_RTbuffer, flags_with_bbox);
    }

    // Camera flux smoothing topology, four entries per primitive. The bbox primitives OptiX appends to the geometry take no part in smoothing, so their entries are negative.
    if (!geometry.smoothing_vertex_indices.empty()) {
        std::vector<int> indices_with_bbox = geometry.smoothing_vertex_indices;
        indices_with_bbox.resize(indices_with_bbox.size() + 4 * geometry.bbox_count, -1);
        initializeBuffer1Di(smoothing_vertex_indices_RTbuffer, indices_with_bbox);
    } else {
        // Smoothing is off, so leave a buffer too short for any primitive to index into; the camera program falls back to the per-primitive value.
        zeroBuffer1D(smoothing_vertex_indices_RTbuffer, 1);
        zeroBuffer1D(vertex_radiation_out_top_RTbuffer, 1);
        zeroBuffer1D(vertex_radiation_out_bottom_RTbuffer, 1);
    }
    // Vertex normals describe the topology of the geometry they were built from, so a new geometry releases them; RadiationModel uploads them again when a camera needs them. A single element reads as none.
    zeroBuffer1D(vertex_normals_RTbuffer, 1);
    zeroBuffer1D(vertex_normal_map_moments_RTbuffer, 1);

    // Solid fractions: append bbox fractions for OptiX
    if (!geometry.solid_fractions.empty()) {
        std::vector<float> fractions_with_bbox = geometry.solid_fractions;
        for (size_t i = 0; i < geometry.bbox_count; i++) {
            fractions_with_bbox.push_back(1.0f); // bboxes are fully solid
        }
        initializeBuffer1Df(primitive_solid_fraction_RTbuffer, fractions_with_bbox);
    }

    // Object subdivisions: append bbox subdivisions for OptiX
    if (!geometry.object_subdivisions.empty()) {
        std::vector<helios::int2> subdivs_with_bbox = geometry.object_subdivisions;
        for (size_t i = 0; i < geometry.bbox_count; i++) {
            subdivs_with_bbox.push_back(helios::make_int2(1, 1)); // no subdivisions
        }
        initializeBuffer1Dint2(object_subdivisions_RTbuffer, subdivs_with_bbox);
    }

    // Patch vertices: std::vector<vec3> → 2D buffer [patch][4]
    if (geometry.patch_count > 0 && !geometry.patches.vertices.empty()) {
        std::vector<std::vector<helios::vec3>> patch_verts_2d(geometry.patch_count);
        for (size_t p = 0; p < geometry.patch_count; p++) {
            patch_verts_2d[p].resize(4);
            for (int v = 0; v < 4; v++) {
                patch_verts_2d[p][v] = geometry.patches.vertices[p * 4 + v];
            }
        }
        initializeBuffer2Dfloat3(patch_vertices_RTbuffer, patch_verts_2d);

        // Patch UUIDs
        initializeBuffer1Dui(patch_UUID_RTbuffer, geometry.patches.UUIDs);
    }

    // Triangle vertices: std::vector<vec3> → 2D buffer [triangle][3]
    if (geometry.triangle_count > 0 && !geometry.triangles.vertices.empty()) {
        std::vector<std::vector<helios::vec3>> tri_verts_2d(geometry.triangle_count);
        for (size_t t = 0; t < geometry.triangle_count; t++) {
            tri_verts_2d[t].resize(3);
            for (int v = 0; v < 3; v++) {
                tri_verts_2d[t][v] = geometry.triangles.vertices[t * 3 + v];
            }
        }
        initializeBuffer2Dfloat3(triangle_vertices_RTbuffer, tri_verts_2d);

        // Triangle UUIDs
        initializeBuffer1Dui(triangle_UUID_RTbuffer, geometry.triangles.UUIDs);
    }

    // Disk geometry
    if (geometry.disk_count > 0) {
        initializeBuffer1Dfloat3(disk_centers_RTbuffer, geometry.disk_centers);
        initializeBuffer1Df(disk_radii_RTbuffer, geometry.disk_radii);
        initializeBuffer1Dfloat3(disk_normals_RTbuffer, geometry.disk_normals);
        initializeBuffer1Dui(disk_UUID_RTbuffer, geometry.disk_UUIDs);
    }

    // Tile vertices: std::vector<vec3> → 2D buffer [tile][4]
    if (geometry.tile_count > 0 && !geometry.tiles.vertices.empty()) {
        std::vector<std::vector<helios::vec3>> tile_verts_2d(geometry.tile_count);
        for (size_t t = 0; t < geometry.tile_count; t++) {
            tile_verts_2d[t].resize(4);
            for (int v = 0; v < 4; v++) {
                tile_verts_2d[t][v] = geometry.tiles.vertices[t * 4 + v];
            }
        }
        initializeBuffer2Dfloat3(tile_vertices_RTbuffer, tile_verts_2d);

        initializeBuffer1Dui(tile_UUID_RTbuffer, geometry.tiles.UUIDs);
    }

    // Bbox vertices: std::vector<vec3> → 2D buffer [bbox][4]
    // Bbox faces are 4-vertex rectangles (verified in primitiveIntersection.cu:390-393)
    if (geometry.bbox_count > 0 && !geometry.bboxes.vertices.empty()) {
        std::vector<std::vector<helios::vec3>> bbox_verts_2d(geometry.bbox_count);
        for (size_t b = 0; b < geometry.bbox_count; b++) {
            bbox_verts_2d[b].resize(4);
            for (int v = 0; v < 4; v++) {
                bbox_verts_2d[b][v] = geometry.bboxes.vertices[b * 4 + v];
            }
        }
        initializeBuffer2Dfloat3(bbox_vertices_RTbuffer, bbox_verts_2d);
        initializeBuffer1Dui(bbox_UUID_RTbuffer, geometry.bboxes.UUIDs);
    }

    // Texture masks
    if (!geometry.mask_data.empty()) {
        // Convert 1D bool array to 3D structure
        // CRITICAL: All masks must have same dimensions for 3D buffer, so pad to max size
        int max_width = 0, max_height = 0;
        for (const auto &size: geometry.mask_sizes) {
            max_width = std::max(max_width, size.x);
            max_height = std::max(max_height, size.y);
        }

        std::vector<std::vector<std::vector<bool>>> mask_3d;
        size_t offset = 0;
        for (size_t m = 0; m < geometry.mask_sizes.size(); m++) {
            int width = geometry.mask_sizes[m].x;
            int height = geometry.mask_sizes[m].y;
            // Pad to max dimensions (padded regions will be false)
            std::vector<std::vector<bool>> mask_2d(max_height, std::vector<bool>(max_width, false));
            for (int y = 0; y < height; y++) {
                for (int x = 0; x < width; x++) {
                    mask_2d[y][x] = geometry.mask_data[offset++];
                }
            }
            mask_3d.push_back(mask_2d);
        }
        initializeBuffer3Dbool(maskdata_RTbuffer, mask_3d);
        initializeBuffer1Dint2(masksize_RTbuffer, geometry.mask_sizes);
    }

    if (!geometry.mask_IDs.empty()) {
        initializeBuffer1Di(maskID_RTbuffer, geometry.mask_IDs);
    }

    // UV data
    // uv_IDs contains position indices (not offsets), used by CUDA to access uvdata[vertex][position]
    // uv_data is stored sequentially: 4 UVs per primitive that has UVs
    if (!geometry.uv_data.empty()) {
        // Convert 1D vec2 array to 2D structure: uv_2d[position][vertex]
        std::vector<std::vector<helios::vec2>> uv_2d(geometry.primitive_count);
        size_t uv_offset = 0;
        for (size_t p = 0; p < geometry.primitive_count; p++) {
            int uv_id = geometry.uv_IDs[p];
            if (uv_id >= 0) {
                // This primitive has UVs - read next 4 from uv_data
                uv_2d[p].resize(4);
                for (int v = 0; v < 4 && uv_offset < geometry.uv_data.size(); v++) {
                    uv_2d[p][v] = geometry.uv_data[uv_offset++];
                }
            } else {
                // No UVs - use default
                uv_2d[p] = {helios::make_vec2(0, 0), helios::make_vec2(1, 0), helios::make_vec2(1, 1), helios::make_vec2(0, 1)};
            }
        }
        initializeBuffer2Dfloat2(uvdata_RTbuffer, uv_2d);
    }

    if (!geometry.uv_IDs.empty()) {
        initializeBuffer1Di(uvID_RTbuffer, geometry.uv_IDs);
    }

    // Spectral texture class maps
    initializeBuffer1Dui(spectral_class_maps_RTbuffer, packSpectralClassMaps(geometry));
    initializeBuffer1Dui(normal_maps_RTbuffer, packNormalMaps(geometry));
    // A one-element placeholder holding "no slot" when no primitive has a map; the moments are sized by zeroRadiationBuffers()
    normal_map_slot_count = geometry.normal_map_slot_count;
    initializeBuffer1Dui(normal_map_slots_RTbuffer, normal_map_slot_count > 0 ? std::vector<uint>(geometry.normal_map_slots.begin(), geometry.normal_map_slots.end()) : std::vector<uint>{0xFFFFFFFFu});
}

void OptiX6Backend::materialsToBuffers(const RayTracingMaterial &materials) {
    // The material buffers hold one entry per optical row, [slot][row][band] (and [camera] for the camera-weighted ones), and the device looks up each primitive's row in
    // optical_row (see RayTracingMaterial::optical_row)
    if (!materials.optical_row.empty() && materials.optical_row.size() != current_primitive_count) {
        helios_runtime_error("ERROR (OptiX6Backend::updateMaterials): The optical rows describe " + std::to_string(materials.optical_row.size()) + " primitives, but the geometry has " + std::to_string(current_primitive_count) + ".");
    }
    if (materials.optical_row.empty()) {
        initializeBuffer1Dui(optical_row_RTbuffer, std::vector<uint>(1, 0u));
    } else {
        initializeBuffer1Dui(optical_row_RTbuffer, std::vector<uint>(materials.optical_row.begin(), materials.optical_row.end()));
    }
    RT_CHECK_ERROR(rtVariableSet1ui(optical_rows_identity_RTvariable, materials.optical_row.empty() ? 1u : 0u));
    RT_CHECK_ERROR(rtVariableSet1ui(Nrows_RTvariable, uint(materials.num_rows)));

    if (!materials.row_reflectivity.empty()) {
        initializeBuffer1Df(rho_RTbuffer, materials.row_reflectivity);
    }

    if (!materials.row_transmissivity.empty()) {
        initializeBuffer1Df(tau_RTbuffer, materials.row_transmissivity);
    }

    if (!materials.row_reflectivity_cam.empty()) {
        initializeBuffer1Df(rho_cam_RTbuffer, materials.row_reflectivity_cam);
    }

    if (!materials.row_transmissivity_cam.empty()) {
        initializeBuffer1Df(tau_cam_RTbuffer, materials.row_transmissivity_cam);
    }

    if (!materials.white_reference_cam.empty()) {
        initializeBuffer1Df(white_reference_cam_RTbuffer, materials.white_reference_cam);
    }

    // Translucent cover (glass/plastic) material buffers, [row][band]. The host sends them only when some primitive is glass; the device reads them only when
    // glass_enabled is set, and they are one-element placeholders otherwise.
    bool any_glass = false;
    for (char g: materials.row_is_glass) {
        if (g != 0) {
            any_glass = true;
            break;
        }
    }
    if (any_glass) {
        // The device per-band cover-transmittance accumulator (PerRayData::cover_transmittance) is a
        // fixed-size array of HELIOS_MAX_RADIATION_BANDS (32, defined in RayTracing.cuh). Fail fast if
        // the band count exceeds it rather than silently corrupting energy.
        constexpr size_t max_radiation_bands = 32; // must match HELIOS_MAX_RADIATION_BANDS / GLASS_MAX_BANDS
        if (materials.num_bands > max_radiation_bands) {
            helios_runtime_error("ERROR (OptiX6Backend): translucent cover (glass) materials are in use with " + std::to_string(materials.num_bands) + " radiation bands, which exceeds the compile-time maximum of " +
                                 std::to_string(max_radiation_bands) + " (HELIOS_MAX_RADIATION_BANDS). Reduce the number of bands or increase the cap.");
        }
        const size_t expected_glass_size = materials.num_rows * materials.num_bands;
        if (materials.row_is_glass.size() != expected_glass_size || materials.row_glass_n.size() != expected_glass_size || materials.row_glass_KL.size() != expected_glass_size) {
            helios_runtime_error("ERROR (OptiX6Backend::updateMaterials): The glass arrays hold " + std::to_string(materials.row_is_glass.size()) + " values, but " + std::to_string(expected_glass_size) + " (rows x bands) are required.");
        }
        initializeBuffer1Df(glass_n_RTbuffer, materials.row_glass_n);
        initializeBuffer1Df(glass_KL_RTbuffer, materials.row_glass_KL);
        // Widen char -> float (1.0/0.0) for the float-typed device buffer.
        initializeBuffer1Df(is_glass_RTbuffer, std::vector<float>(materials.row_is_glass.begin(), materials.row_is_glass.end()));
    } else {
        zeroBuffer1D(glass_n_RTbuffer, 1);
        zeroBuffer1D(glass_KL_RTbuffer, 1);
        zeroBuffer1D(is_glass_RTbuffer, 1);
    }
    RT_CHECK_ERROR(rtVariableSet1ui(glass_enabled_RTvariable, any_glass ? 1u : 0u));

    // Specular surface layers (a surface model per optical row), and the second outgoing component they need
    outgoing_components = materials.surface_layer_enabled ? 2 : 1;
    if (materials.surface_layer_enabled) {
        initializeBuffer1Dui(surface_model_RTbuffer, materials.row_surface_model);
        initializeBuffer1Dui(surface_model_band_table_RTbuffer, materials.surface_model_band_table);
        initializeBuffer1Df(surface_layer_tables_RTbuffer, materials.surface_layer_tables);
    } else {
        zeroBuffer1D(surface_model_RTbuffer, 1);
        zeroBuffer1D(surface_model_band_table_RTbuffer, 1);
        zeroBuffer1D(surface_layer_tables_RTbuffer, 1);
    }
    RT_CHECK_ERROR(rtVariableSet1ui(surface_layer_enabled_RTvariable, materials.surface_layer_enabled ? 1u : 0u));
    RT_CHECK_ERROR(rtVariableSet1ui(surface_layer_table_size_RTvariable, materials.surface_layer_table_size));

    // Spectral texture palettes, whose entries are optical rows of the material buffers. The radiation reaching their primitives is booked only once zeroCameraScatterBuffers() has sized its buffer.
    initializeBuffer1Dui(spectral_palette_RTbuffer, packSpectralPalettes(materials));
    palette_entry_count = materials.num_palette_entries;
    spectral_incident_count = 0;
    RT_CHECK_ERROR(rtVariableSet1ui(spectral_incident_enabled_RTvariable, 0u));
}

void OptiX6Backend::sourcesToBuffers(const std::vector<RayTracingSource> &sources) {
    // Convert source data to OptiX buffers

    if (sources.empty()) {
        return;
    }

    std::vector<helios::vec3> positions;
    std::vector<helios::vec2> widths;
    std::vector<helios::vec3> rotations;
    std::vector<uint> types;
    std::vector<float> fluxes_cam;

    for (const auto &source: sources) {
        positions.push_back(source.position);
        widths.push_back(source.width);
        rotations.push_back(source.rotation);
        types.push_back(source.type);

        // Flatten camera-weighted flux array
        for (float flux: source.fluxes_cam) {
            fluxes_cam.push_back(flux);
        }
    }

    initializeBuffer1Dfloat3(source_positions_RTbuffer, positions);
    initializeBuffer1Dfloat2(source_widths_RTbuffer, widths);
    initializeBuffer1Dfloat3(source_rotations_RTbuffer, rotations);
    initializeBuffer1Dui(source_types_RTbuffer, types);
    // source_fluxes is indexed [source][launched band] and is uploaded for each launch by uploadSourceFluxes(). The per-source fluxes here
    // are for every band in the model, so uploading them would hand the launched bands other bands' fluxes whenever the sources are
    // updated after the launch's fluxes (as runBand() does to compute camera-weighted fluxes).
    if (fluxes_cam.empty()) {
        fluxes_cam.push_back(1.f); // one-element placeholder: the camera weights are only set, and read, when the model has cameras
    }
    initializeBuffer1Df(source_fluxes_cam_RTbuffer, fluxes_cam);
}

void OptiX6Backend::skyModelToBuffers(const std::vector<helios::vec4> &sky_radiance_params, const std::vector<float> &camera_sky_radiance, const helios::vec3 &sun_direction, const std::vector<float> &solar_disk_radiance, float solar_disk_cos_angle,
                                       const std::vector<float> &camera_diffuse_flux, const std::vector<uint32_t> &band_emission_flag) {
    // Upload sky model parameters for camera rendering

    if (!sky_radiance_params.empty()) {
        initializeBuffer1Dfloat4(sky_radiance_params_RTbuffer, sky_radiance_params);
    }

    if (!camera_sky_radiance.empty()) {
        initializeBuffer1Df(camera_sky_radiance_RTbuffer, camera_sky_radiance);
    }

    // Set sun direction variable
    RT_CHECK_ERROR(rtVariableSet3f(sun_direction_RTvariable, sun_direction.x, sun_direction.y, sun_direction.z));

    if (!solar_disk_radiance.empty()) {
        initializeBuffer1Df(solar_disk_radiance_RTbuffer, solar_disk_radiance);
    }

    if (!camera_diffuse_flux.empty()) {
        initializeBuffer1Df(camera_diffuse_flux_RTbuffer, camera_diffuse_flux);
    }

    if (!band_emission_flag.empty()) {
        std::vector<uint> flags_u(band_emission_flag.begin(), band_emission_flag.end());
        initializeBuffer1Dui(band_emission_flag_RTbuffer, flags_u);
    }

    // Set solar disk angular size
    RT_CHECK_ERROR(rtVariableSet1f(solar_disk_cos_angle_RTvariable, solar_disk_cos_angle));
}

void OptiX6Backend::getDirectFluxResults(std::vector<float> &direct_flux, size_t launch_band_count) {
    if (!is_initialized) {
        helios_runtime_error("ERROR (OptiX6Backend::getDirectFluxResults): Backend not initialized.");
    }
    // The buffer is sized for every band but indexed with the launched-band stride, so the launch's values are its leading entries
    const size_t count = current_source_count * current_flux_slot_count * launch_band_count;
    RTsize allocated_size;
    RT_CHECK_ERROR(rtBufferGetSize1D(radiation_specular_RTbuffer, &allocated_size));
    if (!specular_reflection_enabled || count == 0 || allocated_size < count) {
        helios_runtime_error("ERROR (OptiX6Backend::getDirectFluxResults): The direct radiation reaching the primitives holds " + std::to_string(allocated_size) + " values, but " + std::to_string(current_source_count) + " source(s), " +
                             std::to_string(current_flux_slot_count) + " flux slots and " + std::to_string(launch_band_count) + " launched band(s) require " + std::to_string(count) +
                             ". updateMaterials() must ask for it to be recorded, and zeroRadiationBuffers() be called, before the direct launch.");
    }
    direct_flux = getOptiXbufferData(radiation_specular_RTbuffer);
    direct_flux.resize(count);
}

void OptiX6Backend::requireSpecularBufferSized(const char *caller, const RayTracingLaunchParams &params) {
    if (params.specular_reflection_enabled == 0 || current_source_count == 0) {
        return; // The programs do not touch radiation_specular
    }
    const size_t required_size = current_source_count * current_flux_slot_count * current_band_count;
    RTsize allocated_size;
    RT_CHECK_ERROR(rtBufferGetSize1D(radiation_specular_RTbuffer, &allocated_size));
    if (allocated_size != required_size) {
        helios_runtime_error(std::string("ERROR (OptiX6Backend::") + caller + "): The surface layers' reflection of direct radiation is used in this launch, but radiation_specular holds " + std::to_string(allocated_size) + " values instead of the " +
                             std::to_string(required_size) + " its sources, flux slots and bands require. updateMaterials() must report surface layers, and zeroRadiationBuffers() be called, before rays are launched.");
    }
}

void OptiX6Backend::launchParamsToVariables(const RayTracingLaunchParams &params) {
    // Set common launch parameters as OptiX variables

    RT_CHECK_ERROR(rtVariableSet1ui(random_seed_RTvariable, params.random_seed));
    RT_CHECK_ERROR(rtVariableSet1ui(launch_offset_RTvariable, params.launch_offset));
    RT_CHECK_ERROR(rtVariableSet1ui(Nbands_global_RTvariable, params.num_bands_global));
    RT_CHECK_ERROR(rtVariableSet1ui(Nbands_launch_RTvariable, params.num_bands_launch));
    RT_CHECK_ERROR(rtVariableSet1ui(launch_face_RTvariable, params.launch_face));
    RT_CHECK_ERROR(rtVariableSet1ui(scattering_iteration_RTvariable, params.scattering_iteration));

    // Band launch flags
    if (!params.band_launch_flag.empty()) {
        initializeBuffer1Dbool(band_launch_flag_RTbuffer, params.band_launch_flag);
    }

    // Specular reflection flag
    uint specular_enabled = params.specular_reflection_enabled ? 1 : 0;
    RT_CHECK_ERROR(rtVariableSet1ui(specular_reflection_enabled_RTvariable, specular_enabled));

    RT_CHECK_ERROR(rtVariableSet1ui(below_horizon_diffuse_enabled_RTvariable, params.below_horizon_diffuse_enabled ? 1 : 0));
    RT_CHECK_ERROR(rtVariableSet1ui(normal_map_direct_RTvariable, params.normal_map_direct));
    RT_CHECK_ERROR(rtVariableSet1ui(camera_direct_per_pixel_RTvariable, params.camera_direct_per_pixel));
    RT_CHECK_ERROR(rtVariableSet1ui(camera_direct_all_RTvariable, params.camera_direct_all));
}

void OptiX6Backend::buffersToResults(RayTracingResults &results, uint32_t fields) {
    // Extract the requested radiation results from OptiX buffers; the others are left empty
    results.radiation_in.clear();
    results.radiation_out_top.clear();
    results.radiation_out_bottom.clear();
    results.scatter_buff_top.clear();
    results.scatter_buff_bottom.clear();
    results.scatter_buff_top_cam.clear();
    results.scatter_buff_bottom_cam.clear();
    results.spectral_incident.clear();

    if (fields & RESULT_RADIATION_IN) {
        results.radiation_in = getOptiXbufferData(radiation_in_RTbuffer);
    }
    if (fields & RESULT_RADIATION_OUT) {
        results.radiation_out_top = getOptiXbufferData(radiation_out_top_RTbuffer);
        results.radiation_out_bottom = getOptiXbufferData(radiation_out_bottom_RTbuffer);
    }
    if (fields & RESULT_SCATTER) {
        results.scatter_buff_top = getOptiXbufferData(scatter_buff_top_RTbuffer);
        results.scatter_buff_bottom = getOptiXbufferData(scatter_buff_bottom_RTbuffer);
    }

    // Camera scatter buffers (if cameras present); current_camera_count since results.num_cameras is not set yet
    if (fields & RESULT_CAMERA_SCATTER) {
        if (current_camera_count > 0) {
            results.scatter_buff_top_cam = getOptiXbufferData(scatter_buff_top_cam_RTbuffer);
            results.scatter_buff_bottom_cam = getOptiXbufferData(scatter_buff_bottom_cam_RTbuffer);
        }
        if (spectral_incident_count > 0) {
            results.spectral_incident = getOptiXbufferData(spectral_incident_RTbuffer);
        }
    }
}
