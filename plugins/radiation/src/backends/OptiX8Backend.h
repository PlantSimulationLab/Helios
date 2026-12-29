/** \file "OptiX8Backend.h" OptiX 8.1 ray tracing backend implementation.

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

#ifndef OPTIX8_BACKEND_H
#define OPTIX8_BACKEND_H

#include "RayTracingBackend.h"
#include "../optix8/OptiX8LaunchParams.h"

// CUDA runtime
#include <cuda_runtime.h>

// OptiX 8.1 host API
#include <optix.h>
#include <optix_stubs.h>
#include <optix_stack_size.h>

// Standard library
#include <vector>
#include <string>

// CUDA error checking macro
#define CUDA_CHECK(call)                                                                          \
    do {                                                                                          \
        cudaError_t rc = call;                                                                    \
        if (rc != cudaSuccess) {                                                                  \
            helios_runtime_error("CUDA error in " + std::string(__FILE__) + ":" +                \
                                 std::to_string(__LINE__) + ": " + cudaGetErrorString(rc));       \
        }                                                                                         \
    } while (0)

// OptiX error checking macro
#define OPTIX_CHECK(call)                                                                         \
    do {                                                                                          \
        OptixResult rc = call;                                                                    \
        if (rc != OPTIX_SUCCESS) {                                                                \
            helios_runtime_error("OptiX error in " + std::string(__FILE__) + ":" +               \
                                 std::to_string(__LINE__) + ": " + optixGetErrorName(rc) +        \
                                 " (" + optixGetErrorString(rc) + ")");                           \
        }                                                                                         \
    } while (0)


namespace helios {

    /**
     * @brief OptiX 8.1 implementation of the ray tracing backend.
     *
     * Uses the modern OptiX 8 pipeline/SBT model. Compatible with NVIDIA
     * drivers >= 560 (required for OptiX 8.0+). Automatically selected when
     * HELIOS_HAVE_OPTIX8 is defined at compile time.
     *
     * Architecture:
     * - Single GAS with 6 AABB custom intersection programs (one per primitive type)
     * - Single pipeline: one raygen, closest-hit and miss program per ray type, and 6 intersection programs
     * - Launch params struct passed to optixLaunch for all data sharing
     * - PerRayData via pointer-in-two-payload-registers pattern
     */
    class OptiX8Backend : public RayTracingBackend {
    public:
        OptiX8Backend();
        ~OptiX8Backend() override;

        /**
         * @brief Lightweight probe to check if OptiX 8 hardware is available
         *
         * Checks CUDA device availability, the device's compute capability and OptiX driver
         * initialization without allocating persistent GPU resources.
         *
         * @return true if a CUDA device of compute capability 6.0 (Pascal) or higher exists and optixInit() succeeds
         */
        static bool probe() noexcept;

        // Lifecycle
        void initialize() override;
        void shutdown() override;

        // Geometry management
        void updateGeometry(const RayTracingGeometry &geometry) override;
        void buildAccelerationStructure() override;

        // Material/optical properties
        void updateMaterials(const RayTracingMaterial &materials) override;

        // Radiation sources
        void updateSources(const std::vector<RayTracingSource> &sources) override;

        // Sky radiation
        void updateSkyModel(const std::vector<helios::vec4> &sky_radiance_params,
                            const std::vector<float> &camera_sky_radiance,
                            const helios::vec3 &sun_direction,
                            const std::vector<float> &solar_disk_radiance,
                            float solar_disk_cos_angle,
                            const std::vector<float> &camera_diffuse_flux,
                            const std::vector<uint32_t> &band_emission_flag) override;

        // Ray launching
        void launchDirectRays(const RayTracingLaunchParams &params) override;
        void launchDiffuseRays(const RayTracingLaunchParams &params) override;
        void launchCameraRays(const RayTracingLaunchParams &params) override;
        void launchPixelLabelRays(const RayTracingLaunchParams &params) override;

        // Results retrieval
        void getRadiationResults(RayTracingResults &results, uint32_t fields = RESULT_ALL) override;
        void getCameraResults(std::vector<float> &pixel_data, std::vector<uint> &pixel_labels,
                              std::vector<float> &pixel_depths, uint camera_id,
                              const helios::int2 &resolution) override;
        void getWhiteReferenceResults(std::vector<float> &white_reference_top,
                                      std::vector<float> &white_reference_bottom) override;
        void getRadiationInTopResults(std::vector<float> &radiation_in_top) override;
        void getForwardScatterResults(std::vector<float> &forward_scatter, size_t launch_band_count) override;
        void getDirectFluxResults(std::vector<float> &direct_flux, size_t launch_band_count) override;
        [[nodiscard]] size_t getRadiationInTopBufferSize() const override;
        [[nodiscard]] size_t getAbandonedRayCount() override;

        // Buffer utilities
        void zeroRadiationBuffers(size_t launch_band_count, bool track_face_absorption, bool record_normal_map_moments) override;
        void zeroScatterBuffers() override;
        void zeroAbandonedRayCount() override;
        void zeroCameraPixelBuffers(const helios::int2 &resolution) override;
        void copyScatterToRadiation() override;
        void uploadRadiationOut(const std::vector<float> &radiation_out_top,
                                const std::vector<float> &radiation_out_bottom) override;
        void uploadSpectralCameraFlux(const std::vector<uint32_t> &class_flux_offset, const std::vector<float> &class_flux) override;
        void getCameraPixelSpectralClasses(std::vector<uint> &pixel_classes, const helios::int2 &resolution) override;
        void uploadSpectralVertexIncident(const std::vector<float> &vertex_values, uint32_t layer_count, uint32_t camera) override;
        void uploadVertexRadiationOut(const std::vector<float> &vertex_radiation_out_top,
                                      const std::vector<float> &vertex_radiation_out_bottom) override;
        void uploadVertexNormals(const std::vector<float> &vertex_normals) override;
        void getNormalMapMoments(std::vector<float> &moments) override;
        void uploadVertexNormalMapMoments(const std::vector<float> &vertex_moments) override;
        void zeroCameraScatterBuffers(size_t launch_band_count) override;
        void uploadSourceFluxes(const std::vector<float> &fluxes) override;
        void uploadSourceFluxesCam(const std::vector<float> &fluxes_cam) override;

        // Diagnostics
        void queryGPUMemory() const override;
        std::string getBackendName() const override { return "OptiX 8.1"; }
        //! The same budget as each batch of a direct or diffuse launch, so that no camera launch runs longer than they do
        [[nodiscard]] size_t maxRaysPerLaunch() const override {
            return max_threads_per_launch;
        }

    private:
        //! Largest number of threads (rays) in one optixLaunch
        /**
         * OptiX refuses a launch of more than 2^30 threads, and a launch that runs for seconds can exceed the watchdog of a
         * display driver, so direct and diffuse launches are batched, and camera launches tiled, to 2^26 threads.
         */
        static constexpr uint64_t max_threads_per_launch = uint64_t(1) << 26;

        // ---- OptiX pipeline objects ----
        OptixDeviceContext        optix_context    = nullptr;
        OptixModule               optix_module     = nullptr;
        OptixPipeline             optix_pipeline   = nullptr;
        CUstream                  cuda_stream      = nullptr;

        // Program groups
        OptixProgramGroup pg_raygen_direct       = nullptr;
        OptixProgramGroup pg_raygen_diffuse      = nullptr;
        OptixProgramGroup pg_raygen_camera       = nullptr;
        OptixProgramGroup pg_raygen_pixel_label  = nullptr;

        OptixProgramGroup pg_miss_direct         = nullptr;
        OptixProgramGroup pg_miss_diffuse        = nullptr;
        OptixProgramGroup pg_miss_camera         = nullptr;
        OptixProgramGroup pg_miss_pixel_label    = nullptr;
        OptixProgramGroup pg_miss_camera_shadow  = nullptr;

        OptixProgramGroup pg_hit_direct          = nullptr;
        OptixProgramGroup pg_hit_diffuse         = nullptr;
        OptixProgramGroup pg_hit_camera          = nullptr;
        OptixProgramGroup pg_hit_pixel_label     = nullptr;
        // Programs of the direct and diffuse ray types in a scene with a background radiation field (see DUAL_FIELD_SBT_OFFSET)
        OptixProgramGroup pg_raygen_direct_dual  = nullptr;
        OptixProgramGroup pg_raygen_diffuse_dual = nullptr;
        OptixProgramGroup pg_miss_direct_dual    = nullptr;
        OptixProgramGroup pg_miss_diffuse_dual   = nullptr;
        OptixProgramGroup pg_hit_direct_dual     = nullptr;
        OptixProgramGroup pg_hit_diffuse_dual    = nullptr;
        OptixProgramGroup pg_raygen_narrow       = nullptr; //!< Copies a double-precision buffer to single precision; traces no rays

        // ---- GAS / acceleration structure ----
        OptixTraversableHandle    gas_handle       = 0;
        CUdeviceptr               d_gas_output     = 0;

        // ---- SBT ----
        OptixShaderBindingTable   sbt              = {};
        CUdeviceptr               d_raygen_records = 0;
        CUdeviceptr               d_miss_records   = 0;
        CUdeviceptr               d_hitgroup_records= 0;

        // Per-raygen device pointers (byte offsets into d_raygen_records; set in buildSBT)
        CUdeviceptr               d_raygen_record_direct      = 0;
        CUdeviceptr               d_raygen_record_diffuse     = 0;
        CUdeviceptr               d_raygen_record_camera      = 0;
        CUdeviceptr               d_raygen_record_pixel_label = 0;
        CUdeviceptr               d_raygen_record_direct_dual  = 0; //!< with a background radiation field
        CUdeviceptr               d_raygen_record_diffuse_dual = 0;
        CUdeviceptr               d_raygen_record_narrow       = 0;

        // ---- Launch params (device copy) ----
        OptiX8LaunchParams        h_params         = {};
        CUdeviceptr               d_params         = 0;

        // ---- Geometry device buffers ----
        CUdeviceptr d_transform_matrix       = 0;
        CUdeviceptr d_primitive_type         = 0;
        CUdeviceptr d_primitive_positions    = 0;
        CUdeviceptr d_primitiveID            = 0;
        CUdeviceptr d_object_subdivisions    = 0;
        CUdeviceptr d_twosided_flag          = 0;

        // Per-type geometry
        CUdeviceptr d_bbox_vertices          = 0;
        CUdeviceptr d_periodic_excluded      = 0;

        // Global UUID array: d_primitive_uuid[global_pos] = UUID
        CUdeviceptr d_primitive_uuid_arr     = 0;

        // AABB buffer for GAS build (one AABB per primitive)
        CUdeviceptr d_aabbs                  = 0;

        // ---- Material device buffers ----
        CUdeviceptr d_optical_row            = 0; //!< Optical row of each primitive (unset when each primitive's row is its position)
        CUdeviceptr d_rho                    = 0;
        CUdeviceptr d_tau                    = 0;
        CUdeviceptr d_rho_cam                = 0;
        CUdeviceptr d_tau_cam                = 0;
        CUdeviceptr d_white_reference_cam    = 0; //!< Camera-weighted reflectivity of a white surface [source][band][camera]
        CUdeviceptr d_glass_n                = 0; //!< Translucent-cover refractive index
        CUdeviceptr d_glass_KL               = 0; //!< Translucent-cover Bouguer absorption K*L
        CUdeviceptr d_is_glass               = 0; //!< Translucent-cover material flag
        CUdeviceptr d_surface_model            = 0; //!< Surface model per primitive (see RayTracingMaterial::surface_model)
        CUdeviceptr d_surface_model_band_table = 0; //!< Albedo table of each surface model in each band
        CUdeviceptr d_surface_layer_tables     = 0; //!< Surface-layer directional albedo tables

        // ---- Radiation energy device buffers ----
        CUdeviceptr d_radiation_in           = 0;
        CUdeviceptr d_radiation_in_top       = 0; //!< Absorbed radiation that arrived on the top face [prim][launch band]; allocated only while face absorption tracking is enabled
        CUdeviceptr d_radiation_out_top      = 0;
        CUdeviceptr d_radiation_out_bottom   = 0;
        CUdeviceptr d_smoothing_vertex_indices = 0;
        CUdeviceptr d_vertex_radiation_out_top = 0;
        CUdeviceptr d_vertex_radiation_out_bottom = 0;
        CUdeviceptr d_vertex_normals = 0; //!< Shading normal per smoothing vertex; allocated only while smoothing is enabled and there is a source or a surface layer
        CUdeviceptr d_narrow_staging         = 0; //!< Single-precision copy of the part of a double-precision buffer being downloaded (see downloadDoubleAsFloat())
        size_t      narrow_staging_count     = 0; //!< Number of values d_narrow_staging holds
        CUdeviceptr d_scatter_buff_top       = 0;
        CUdeviceptr d_scatter_buff_bottom    = 0;
        CUdeviceptr d_forward_scatter        = 0; //!< Forward scattering estimate [prim][launch band] (see getForwardScatterResults())
        CUdeviceptr d_radiation_in_camera    = 0;
        CUdeviceptr d_scatter_buff_top_cam   = 0;
        CUdeviceptr d_scatter_buff_bottom_cam= 0;
        CUdeviceptr d_white_reference_top_cam    = 0; //!< Each camera's white reference (top face) [camera][prim][launch band]
        CUdeviceptr d_white_reference_bottom_cam = 0; //!< Each camera's white reference (bottom face) [camera][prim][launch band]
        CUdeviceptr d_radiation_specular     = 0;

        // ---- Camera device buffers ----
        CUdeviceptr d_camera_pixel_label     = 0;
        CUdeviceptr d_camera_pixel_depth     = 0;

        // ---- Ray counters ----
        CUdeviceptr d_abandoned_ray_count    = 0; //!< Direct and diffuse rays abandoned at the periodic wrap limit

        // ---- Source device buffers ----
        CUdeviceptr d_source_positions       = 0;
        CUdeviceptr d_source_rotations       = 0;
        CUdeviceptr d_source_widths          = 0;
        CUdeviceptr d_source_types           = 0;
        CUdeviceptr d_source_fluxes          = 0;
        CUdeviceptr d_source_fluxes_cam      = 0;

        // ---- Diffuse/sky device buffers ----
        CUdeviceptr d_diffuse_flux           = 0;
        CUdeviceptr d_diffuse_extinction     = 0;
        CUdeviceptr d_diffuse_peak_dir       = 0;
        CUdeviceptr d_diffuse_dist_norm      = 0;
        CUdeviceptr d_sky_radiance_params    = 0;
        CUdeviceptr d_camera_sky_radiance    = 0;
        CUdeviceptr d_solar_disk_radiance    = 0;
        CUdeviceptr d_camera_diffuse_flux    = 0;
        CUdeviceptr d_band_emission_flag     = 0;

        // ---- Band launch flag buffer ----
        CUdeviceptr d_band_launch_flag       = 0;

        // ---- Texture/mask device buffers ----
        CUdeviceptr d_mask_data              = 0; //!< flat uint8: 1=opaque, 0=transparent
        CUdeviceptr d_mask_offsets           = 0; //!< cumulative per-mask start index in mask_data
        CUdeviceptr d_mask_sizes             = 0; //!< 2 ints per mask: width, height
        CUdeviceptr d_mask_IDs               = 0; //!< per-primitive mask ID (-1 = no mask)
        CUdeviceptr d_uv_data                = 0; //!< uv_data[pos*4 + vtx]: flat UV, 4 verts per prim
        CUdeviceptr d_uv_IDs                 = 0; //!< per-primitive: -1=parametric, >=0=custom UV

        // ---- Spectral texture device buffers ----
        CUdeviceptr d_class_map_data         = 0; //!< flat uint16 classes, rows from the top
        CUdeviceptr d_class_map_offsets      = 0; //!< start index of each class map in class_map_data
        CUdeviceptr d_class_map_sizes        = 0; //!< 2 ints per class map: width, height
        CUdeviceptr d_class_map_IDs          = 0; //!< per-primitive class map (-1 = none)
        CUdeviceptr d_normal_maps = 0; //!< packed normal maps (include/NormalMapMath.h), 0 when no primitive has one
        CUdeviceptr d_normal_map_slots = 0; //!< slot of each normal-mapped primitive in d_normal_map_moments
        CUdeviceptr d_normal_map_moments = 0; //!< [slot][face][launch band][3] directions of the diffuse radiation reaching mapped primitives
        size_t normal_map_moment_count = 0; //!< Number of values in d_normal_map_moments, 0 when nothing is recorded
        CUdeviceptr d_vertex_normal_map_moments = 0; //!< [smoothing vertex][face][launch band][3] the same averaged onto the smoothing vertices, while smoothing is enabled and there are maps
        size_t normal_map_slot_count = 0; //!< number of slots
        CUdeviceptr d_palette_offset         = 0; //!< per-primitive first palette entry (UINT32_MAX = none)
        CUdeviceptr d_palette_band_active    = 0;
        CUdeviceptr d_spectral_incident      = 0; //!< radiation reaching primitives with a spectral texture (see RayTracingResults::spectral_incident)
        size_t      spectral_incident_count  = 0;
        CUdeviceptr d_class_flux_offset      = 0; //!< per-primitive first class-flux slot for the current camera
        CUdeviceptr d_class_flux             = 0; //!< camera-weighted outgoing radiation of each class
        CUdeviceptr d_camera_pixel_class     = 0; //!< class of the spectral texture seen in each pixel
        CUdeviceptr d_vertex_spectral        = 0; //!< smoothing-vertex radiation of primitives with a spectral texture
        size_t      camera_pixel_class_count = 0;

        // ---- State ----
        bool     is_initialized          = false;
        size_t   current_primitive_count = 0;
        //! Slots per primitive dimension of the outgoing, scattered, camera and direct-flux buffers: the primitive count, or twice it with a background field (RayTracingGeometry::fluxSlotCount())
        size_t   current_flux_slot_count = 0;
        size_t   current_flux_field_count = 1; //!< 2 with a background field (RayTracingGeometry::periodicDualField()), else 1
        size_t   current_patch_count     = 0;
        size_t   current_triangle_count  = 0;
        size_t   current_disk_count      = 0;
        size_t   current_tile_count      = 0;
        size_t   current_bbox_count      = 0;
        size_t   current_source_count    = 0;
        size_t   current_band_count      = 0;
        size_t   current_camera_count    = 0;
        size_t   current_launch_band_count = 0;   //!< Nbands_launch used for camera buffers
        size_t   camera_scatter_buffer_bytes = 0; //!< Bytes allocated to each of d_scatter_buff_top_cam/d_scatter_buff_bottom_cam by zeroCameraScatterBuffers()
        size_t   outgoing_components     = 1;   //!< Components of outgoing radiation per face: 2 when any primitive has a surface layer (see RayTracingMaterial::surface_model)
        size_t   white_reference_buffer_bytes = 0; //!< Bytes allocated to each of d_white_reference_top_cam/d_white_reference_bottom_cam by zeroRadiationBuffers()
        size_t   radiation_specular_buffer_bytes = 0; //!< Bytes allocated to d_radiation_specular by zeroRadiationBuffers()
        size_t   radiation_in_top_count = 0; //!< Elements allocated to d_radiation_in_top by zeroRadiationBuffers()
        bool     specular_reflection_enabled = false; //!< Set by updateMaterials(): some primitive has a surface layer, so d_radiation_specular is allocated
        uint32_t current_camera_launch_id  = 0xFFFFFFFFu; //!< Camera ID from last launchCameraRays

        // ---- Private helper methods ----

        /// Free a device pointer if non-null, then set it to 0
        void freeCUdeviceptr(CUdeviceptr &ptr);

        /// Raise an error unless the camera-scatter device buffers hold one [prim][band] block per current camera, as the kernels index them
        void requireCameraScatterBuffersSized(const char *caller, size_t launch_band_count) const;

        /// Raise an error unless the white reference device buffers hold one [prim][band] block per current camera, as the direct and diffuse kernels index them
        void requireWhiteReferenceBuffersSized(const char *caller, size_t launch_band_count) const;

        //! Raise an error if outgoing radiation to upload holds more values than the device buffers do
        void requireOutgoingUploadFits(const char *caller, size_t top_count, size_t bottom_count) const;

        /// Raise an error if a launch with specular reflection enabled would read or write a d_radiation_specular that zeroRadiationBuffers() did not allocate for it

        void requireSpecularBufferSized(const char *caller, const RayTracingLaunchParams &launch_params) const;

        /// Free all geometry-related device buffers
        void freeGeometryBuffers();

        /// Free all material-related device buffers
        void freeMaterialBuffers();

        /// Compute host-side AABBs for all primitives and upload to d_aabbs
        void buildAABBs(const RayTracingGeometry &geometry);

        /// Build or rebuild the GAS from the current d_aabbs buffer
        void buildGAS(uint32_t Nprimitives);

        /// Populate the SBT records after pipeline creation
        void buildSBT();

        /// Fill h_params from stored device pointers and upload to d_params
        void uploadLaunchParams();

        /// Apply RayTracingLaunchParams scalar fields to h_params
        void applyLaunchParams(const RayTracingLaunchParams &params);

        /// Reallocate a device buffer to a new size (frees old allocation)
        void reallocDevice(CUdeviceptr &ptr, size_t bytes);

        /// Copy `count` values of a device buffer of doubles to a device buffer of floats
        void copyDoubleToFloat(CUdeviceptr source, CUdeviceptr destination, size_t count);

        /// Download a device float buffer to a host vector
        std::vector<float> downloadFloat(CUdeviceptr ptr, size_t count) const;

        /// Download a device double buffer to a host vector, rounded to single precision
        std::vector<float> downloadDoubleAsFloat(CUdeviceptr ptr, size_t count);

        /// Download a device uint buffer to a host vector
        std::vector<uint32_t> downloadUInt32(CUdeviceptr ptr, size_t count) const;

        /// Locate the compiled PTX/OptixIR file for device programs
        std::string findDeviceCodeFile() const;
    };

} // namespace helios

#endif // OPTIX8_BACKEND_H
