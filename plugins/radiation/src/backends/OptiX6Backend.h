/** \file "OptiX6Backend.h" OptiX 6.5 ray tracing backend implementation.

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

#ifndef OPTIX6_BACKEND_H
#define OPTIX6_BACKEND_H

#include "RayTracingBackend.h"

// OptiX 6.5 includes
#include <optix.h>
#include <optixu/optixpp_namespace.h>
#include <optixu/optixu_vector_functions.h>
#include <optixu/optixu_vector_types.h>

namespace helios {

    // Ray type enumeration
    // The last two are the direct and diffuse rays of a scene with a background radiation field (RayTracingGeometry::periodicDualField()), which have their own closest-hit
    // and miss programs, so that the programs of a scene without one are those of one field
    enum RayType { RAYTYPE_DIRECT = 0, RAYTYPE_DIFFUSE = 1, RAYTYPE_CAMERA = 2, RAYTYPE_PIXEL_LABEL = 3, RAYTYPE_CAMERA_SHADOW = 4, RAYTYPE_DIRECT_DUAL = 5, RAYTYPE_DIFFUSE_DUAL = 6, RAYTYPE_COUNT = 7 };

    // Entry points (ray generation programs). The last two launch the direct and diffuse rays of a scene with a background radiation field.
    enum EntryPoint { ENTRY_DIRECT = 0, ENTRY_DIFFUSE = 1, ENTRY_CAMERA = 2, ENTRY_PIXEL_LABEL = 3, ENTRY_DIRECT_DUAL = 4, ENTRY_DIFFUSE_DUAL = 5, ENTRY_COUNT = 6 };

// OptiX error checking macros
#define RT_CHECK_ERROR(func)                                                                                                                                                                                                                             \
    do {                                                                                                                                                                                                                                                 \
        RTresult code = func;                                                                                                                                                                                                                            \
        if (code != RT_SUCCESS)                                                                                                                                                                                                                          \
            sutilHandleError(OptiX_Context, code, __FILE__, __LINE__);                                                                                                                                                                                   \
    } while (0)

#define RT_CHECK_ERROR_NOEXIT(func)                                                                                                                                                                                                                      \
    do {                                                                                                                                                                                                                                                 \
        RTresult code = func;                                                                                                                                                                                                                            \
        if (code != RT_SUCCESS) {                                                                                                                                                                                                                        \
            const char *message;                                                                                                                                                                                                                         \
            rtContextGetErrorString(OptiX_Context, code, &message);                                                                                                                                                                                      \
            std::cerr << "WARNING (OptiX cleanup): " << message << " (" << __FILE__ << ":" << __LINE__ << ")" << std::endl;                                                                                                                              \
        }                                                                                                                                                                                                                                                \
    } while (0)

    /**
     * @brief OptiX 6.5 implementation of the ray tracing backend
     *
     * This backend wraps the existing OptiX 6.5 code from RadiationModel,
     * providing the same functionality through the RayTracingBackend interface.
     */
    class OptiX6Backend : public RayTracingBackend {
    public:
        OptiX6Backend();
        ~OptiX6Backend() override;

        /**
         * @brief Probe whether OptiX 6.5 can create a context
         *
         * Creates and immediately destroys an RTcontext. This is the lightest
         * possible check for OptiX 6.5 since there is no equivalent to optixInit().
         *
         * @return true if rtContextCreate succeeds and every GPU it uses has compute capability 6.0 (Pascal) or higher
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

        // Diffuse/sky radiation

        void updateSkyModel(const std::vector<helios::vec4> &sky_radiance_params, const std::vector<float> &camera_sky_radiance, const helios::vec3 &sun_direction, const std::vector<float> &solar_disk_radiance, float solar_disk_cos_angle,
                            const std::vector<float> &camera_diffuse_flux, const std::vector<uint32_t> &band_emission_flag) override;

        // Ray launching
        void launchDirectRays(const RayTracingLaunchParams &params) override;
        void launchDiffuseRays(const RayTracingLaunchParams &params) override;
        void launchCameraRays(const RayTracingLaunchParams &params) override;
        void launchPixelLabelRays(const RayTracingLaunchParams &params) override;

        // Results retrieval
        void getRadiationResults(RayTracingResults &results, uint32_t fields = RESULT_ALL) override;
        void getCameraResults(std::vector<float> &pixel_data, std::vector<uint> &pixel_labels, std::vector<float> &pixel_depths, uint camera_id, const helios::int2 &resolution) override;
        void getWhiteReferenceResults(std::vector<float> &white_reference_top, std::vector<float> &white_reference_bottom) override;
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
        void uploadRadiationOut(const std::vector<float> &radiation_out_top, const std::vector<float> &radiation_out_bottom) override;
        void uploadVertexRadiationOut(const std::vector<float> &vertex_radiation_out_top, const std::vector<float> &vertex_radiation_out_bottom) override;
        void uploadVertexNormals(const std::vector<float> &vertex_normals) override;
        void getNormalMapMoments(std::vector<float> &moments) override;
        void uploadVertexNormalMapMoments(const std::vector<float> &vertex_moments) override;
        void uploadSpectralCameraFlux(const std::vector<uint32_t> &class_flux_offset, const std::vector<float> &class_flux) override;
        void getCameraPixelSpectralClasses(std::vector<uint> &pixel_classes, const helios::int2 &resolution) override;
        void uploadSpectralVertexIncident(const std::vector<float> &vertex_values, uint32_t layer_count, uint32_t camera) override;
        void zeroCameraScatterBuffers(size_t launch_band_count) override;
        void uploadSourceFluxes(const std::vector<float> &fluxes) override;
        void uploadSourceFluxesCam(const std::vector<float> &fluxes_cam) override;

        // Diagnostics
        void queryGPUMemory() const override;
        std::string getBackendName() const override;

        bool needsPerTypeGeometry() const override {
            return true;
        }

    private:
        // OptiX context and core objects
        RTcontext OptiX_Context;

        // Ray generation programs (4 ray types)
        RTprogram direct_raygen;
        RTprogram diffuse_raygen;
        RTprogram camera_raygen;
        RTprogram pixel_label_raygen;
        RTprogram direct_raygen_dual; //!< with a background radiation field
        RTprogram diffuse_raygen_dual;

        // Geometry and acceleration structures
        RTgeometrygroup base_geometry_group;
        RTacceleration base_acceleration;
        RTgroup top_level_group;
        RTacceleration top_level_acceleration;
        RTtransform transform;

        // Geometry objects (6 primitive types)
        RTgeometry patch_geometry;
        RTgeometry triangle_geometry;
        RTgeometry disk_geometry;
        RTgeometry tile_geometry;
        RTgeometry bbox_geometry;

        // Geometry instances
        RTgeometryinstance patch_geometryinstance;
        RTgeometryinstance triangle_geometryinstance;
        RTgeometryinstance disk_geometryinstance;
        RTgeometryinstance tile_geometryinstance;
        RTgeometryinstance bbox_geometryinstance;

        // Materials (one per primitive type)
        RTmaterial patch_material;
        RTmaterial triangle_material;
        RTmaterial disk_material;
        RTmaterial tile_material;
        RTmaterial bbox_material;

        // Intersection programs
        RTprogram rectangle_intersect;
        RTprogram rectangle_bounds;
        RTprogram triangle_intersect;
        RTprogram triangle_bounds;
        RTprogram disk_intersect;
        RTprogram disk_bounds;
        RTprogram tile_intersect;
        RTprogram tile_bounds;
        RTprogram bbox_intersect;
        RTprogram bbox_bounds;

        // Hit programs
        RTprogram closest_hit_direct;
        RTprogram closest_hit_diffuse;
        RTprogram closest_hit_camera;
        RTprogram closest_hit_pixel_label;
        RTprogram miss_direct;
        RTprogram miss_diffuse;
        RTprogram miss_camera;
        RTprogram miss_pixel_label;
        RTprogram miss_camera_shadow;
        RTprogram any_hit_direct;
        // Programs of the direct and diffuse ray types of a scene with a background radiation field (RAYTYPE_DIRECT_DUAL, RAYTYPE_DIFFUSE_DUAL)
        RTprogram closest_hit_direct_dual;
        RTprogram closest_hit_diffuse_dual;
        RTprogram miss_direct_dual;
        RTprogram miss_diffuse_dual;

        // Buffers: Geometry/Topology (17 buffers)
        RTbuffer patch_vertices_RTbuffer;
        RTvariable patch_vertices_RTvariable;
        RTbuffer triangle_vertices_RTbuffer;
        RTvariable triangle_vertices_RTvariable;
        RTbuffer disk_centers_RTbuffer;
        RTvariable disk_centers_RTvariable;
        RTbuffer disk_radii_RTbuffer;
        RTvariable disk_radii_RTvariable;
        RTbuffer disk_normals_RTbuffer;
        RTvariable disk_normals_RTvariable;
        RTbuffer tile_vertices_RTbuffer;
        RTvariable tile_vertices_RTvariable;
        RTbuffer bbox_vertices_RTbuffer;
        RTvariable bbox_vertices_RTvariable;
        RTbuffer object_subdivisions_RTbuffer;
        RTvariable object_subdivisions_RTvariable;
        RTbuffer primitive_type_RTbuffer;
        RTvariable primitive_type_RTvariable;
        RTbuffer primitive_solid_fraction_RTbuffer;
        RTvariable primitive_solid_fraction_RTvariable;

        // Buffers: UUIDs/Mapping (12 buffers)
        RTbuffer patch_UUID_RTbuffer;
        RTvariable patch_UUID_RTvariable;
        RTbuffer triangle_UUID_RTbuffer;
        RTvariable triangle_UUID_RTvariable;
        RTbuffer disk_UUID_RTbuffer;
        RTvariable disk_UUID_RTvariable;
        RTbuffer tile_UUID_RTbuffer;
        RTvariable tile_UUID_RTvariable;
        RTbuffer bbox_UUID_RTbuffer;
        RTvariable bbox_UUID_RTvariable;
        RTbuffer objectID_RTbuffer;
        RTvariable objectID_RTvariable;
        RTbuffer primitiveID_RTbuffer;
        RTvariable primitiveID_RTvariable;
        RTbuffer primitive_positions_RTbuffer;
        RTvariable primitive_positions_RTvariable;
        RTbuffer twosided_flag_RTbuffer;
        RTbuffer periodic_excluded_RTbuffer;
        RTvariable periodic_excluded_RTvariable;
        RTvariable twosided_flag_RTvariable;

        // Buffers: Material Properties (8 buffers)
        RTbuffer rho_RTbuffer;
        RTvariable rho_RTvariable;
        RTbuffer tau_RTbuffer;
        RTvariable tau_RTvariable;
        RTbuffer rho_cam_RTbuffer;
        RTvariable rho_cam_RTvariable;
        RTbuffer tau_cam_RTbuffer;
        RTvariable tau_cam_RTvariable;
        RTbuffer white_reference_cam_RTbuffer;
        RTvariable white_reference_cam_RTvariable;
        RTbuffer transform_matrix_RTbuffer;
        RTvariable transform_matrix_RTvariable;
        // Translucent cover (glass/plastic) material buffers (same layout as rho/tau)
        RTbuffer glass_n_RTbuffer;
        RTvariable glass_n_RTvariable;
        RTbuffer glass_KL_RTbuffer;
        RTvariable glass_KL_RTvariable;
        RTbuffer is_glass_RTbuffer;
        RTvariable is_glass_RTvariable;
        RTvariable glass_enabled_RTvariable;
        RTbuffer optical_row_RTbuffer; //!< Optical row of each primitive (see RayTracingMaterial::optical_row), or a one-element placeholder when each primitive's row is its position
        RTvariable optical_row_RTvariable;
        RTvariable Nrows_RTvariable; //!< Number of optical rows of the material buffers
        RTvariable optical_rows_identity_RTvariable; //!< 1 when each primitive's optical row is its position
        RTbuffer surface_model_RTbuffer; //!< Surface model per optical row (see RayTracingMaterial::row_surface_model)
        RTvariable surface_model_RTvariable;
        RTbuffer surface_model_band_table_RTbuffer; //!< Albedo table of each surface model in each band
        RTvariable surface_model_band_table_RTvariable;
        RTbuffer surface_layer_tables_RTbuffer; //!< Surface-layer directional albedo tables
        RTvariable surface_layer_tables_RTvariable;
        RTbuffer spectral_class_maps_RTbuffer; //!< Spectral texture class maps, packed (see helios::packSpectralClassMaps())
        RTvariable spectral_class_maps_RTvariable;
        RTbuffer normal_maps_RTbuffer; //!< Normal maps, packed (see helios::packNormalMaps() and include/NormalMapMath.h)
        RTvariable normal_maps_RTvariable;
        RTbuffer normal_map_slots_RTbuffer; //!< Slot of each normal-mapped primitive in normal_map_moments (RayTracingGeometry::normal_map_slots)
        RTvariable normal_map_slots_RTvariable;
        RTbuffer normal_map_moments_RTbuffer; //!< [slot][face][launch band][3] directions of the diffuse radiation reaching mapped primitives; with a background field, its moments follow in a second set of slots
        RTvariable normal_map_moments_RTvariable;
        size_t normal_map_slot_count = 0;
        size_t normal_map_moment_count = 0; //!< Number of values recorded in normal_map_moments_RTbuffer, 0 when nothing is recorded
        RTbuffer spectral_palette_RTbuffer; //!< Spectral texture palettes, packed (see helios::packSpectralPalettes())
        RTvariable spectral_palette_RTvariable;
        RTbuffer spectral_incident_RTbuffer; //!< Radiation reaching primitives with a spectral texture (see RayTracingResults::spectral_incident)
        RTvariable spectral_incident_RTvariable;
        RTvariable spectral_incident_enabled_RTvariable; //!< 1 when spectral_incident is sized for the current launch and is to be booked
        size_t spectral_incident_count = 0;
        size_t spectral_launch_band_count = 0; //!< Launch band count of the last zeroCameraScatterBuffers(), which the class flux and the vertex outgoing radiation are laid out by
        RTbuffer spectral_camera_flux_RTbuffer; //!< Camera-weighted outgoing radiation of each class, packed (see helios::packSpectralCameraFlux())
        RTvariable spectral_camera_flux_RTvariable;
        RTbuffer spectral_vertex_RTbuffer; //!< Smoothing-vertex radiation of primitives with a spectral texture, packed (see helios::packSpectralVertexIncident())
        RTvariable spectral_vertex_RTvariable;
        size_t palette_entry_count = 0; //!< Number of palette entries of the last materials uploaded
        RTbuffer camera_pixel_class_RTbuffer; //!< Class of the spectral texture seen in each pixel
        RTvariable camera_pixel_class_RTvariable;
        size_t camera_pixel_class_count = 0;
        RTvariable surface_layer_enabled_RTvariable;
        RTvariable surface_layer_table_size_RTvariable;

        // Buffers: Radiation Energy (10 buffers)
        RTbuffer radiation_in_RTbuffer;
        RTvariable radiation_in_RTvariable;
        RTbuffer radiation_in_top_RTbuffer; //!< Absorbed radiation that arrived on the top face [primitive][launch band]; a one-element placeholder unless face absorption tracking is enabled
        RTvariable radiation_in_top_RTvariable;
        RTvariable face_absorption_enabled_RTvariable;
        bool face_absorption_enabled = false; //!< Set by zeroRadiationBuffers()
        RTbuffer radiation_out_top_RTbuffer;
        RTvariable radiation_out_top_RTvariable;
        RTbuffer radiation_out_bottom_RTbuffer;
        RTvariable radiation_out_bottom_RTvariable;
        RTbuffer smoothing_vertex_indices_RTbuffer;
        RTvariable smoothing_vertex_indices_RTvariable;
        RTbuffer vertex_radiation_out_top_RTbuffer;
        RTvariable vertex_radiation_out_top_RTvariable;
        RTbuffer vertex_radiation_out_bottom_RTbuffer;
        RTvariable vertex_radiation_out_bottom_RTvariable;
        RTbuffer vertex_normals_RTbuffer; //!< Shading normal per smoothing vertex; one element unless smoothing is enabled and some primitive has a surface layer
        RTvariable vertex_normals_RTvariable;
        RTbuffer vertex_normal_map_moments_RTbuffer; //!< normal_map_moments averaged onto the smoothing vertices [field][vertex][face][launch band][3]; one element unless smoothing is enabled and there are maps
        RTvariable vertex_normal_map_moments_RTvariable;
        RTbuffer radiation_specular_RTbuffer;
        RTvariable radiation_specular_RTvariable;
        RTbuffer scatter_buff_top_RTbuffer;
        RTvariable scatter_buff_top_RTvariable;
        RTbuffer scatter_buff_bottom_RTbuffer;
        RTvariable scatter_buff_bottom_RTvariable;
        RTbuffer forward_scatter_RTbuffer; //!< Forward scattering estimate [primitive][launch band] (see getForwardScatterResults())
        RTvariable forward_scatter_RTvariable;
        RTvariable forward_scatter_enabled_RTvariable;
        RTbuffer radiation_in_camera_RTbuffer;
        RTvariable radiation_in_camera_RTvariable;
        RTbuffer scatter_buff_top_cam_RTbuffer;
        RTvariable scatter_buff_top_cam_RTvariable;
        RTbuffer scatter_buff_bottom_cam_RTbuffer;
        RTvariable scatter_buff_bottom_cam_RTvariable;
        RTbuffer white_reference_top_cam_RTbuffer;
        RTvariable white_reference_top_cam_RTvariable;
        RTbuffer white_reference_bottom_cam_RTbuffer;
        RTvariable white_reference_bottom_cam_RTvariable;

        // Buffers: Camera (3 buffers)
        RTbuffer camera_pixel_label_RTbuffer;
        RTvariable camera_pixel_label_RTvariable;
        RTbuffer camera_pixel_depth_RTbuffer;
        RTvariable camera_pixel_depth_RTvariable;

        // Buffers: Ray counters
        RTbuffer abandoned_ray_count_RTbuffer; //!< [1]: direct and diffuse rays abandoned at the periodic wrap limit
        RTvariable abandoned_ray_count_RTvariable;

        // Buffers: Diffuse/Sky (5 buffers)
        RTbuffer diffuse_flux_RTbuffer;
        RTvariable diffuse_flux_RTvariable;
        RTbuffer diffuse_extinction_RTbuffer;
        RTvariable diffuse_extinction_RTvariable;
        RTbuffer diffuse_peak_dir_RTbuffer;
        RTvariable diffuse_peak_dir_RTvariable;
        RTbuffer diffuse_dist_norm_RTbuffer;
        RTvariable diffuse_dist_norm_RTvariable;
        RTbuffer sky_radiance_params_RTbuffer;
        RTvariable sky_radiance_params_RTvariable;
        RTbuffer camera_sky_radiance_RTbuffer;
        RTvariable camera_sky_radiance_RTvariable;
        RTbuffer solar_disk_radiance_RTbuffer;
        RTvariable solar_disk_radiance_RTvariable;
        RTbuffer camera_diffuse_flux_RTbuffer;
        RTvariable camera_diffuse_flux_RTvariable;
        RTbuffer band_emission_flag_RTbuffer;
        RTvariable band_emission_flag_RTvariable;

        // Buffers: Sources/Texture (9 buffers)
        RTbuffer source_positions_RTbuffer;
        RTvariable source_positions_RTvariable;
        RTbuffer source_types_RTbuffer;
        RTvariable source_types_RTvariable;
        RTbuffer source_fluxes_RTbuffer;
        RTvariable source_fluxes_RTvariable;
        RTbuffer source_fluxes_cam_RTbuffer;
        RTvariable source_fluxes_cam_RTvariable;
        RTbuffer source_widths_RTbuffer;
        RTvariable source_widths_RTvariable;
        RTbuffer source_rotations_RTbuffer;
        RTvariable source_rotations_RTvariable;
        RTbuffer band_launch_flag_RTbuffer;
        RTvariable band_launch_flag_RTvariable;

        // Buffers: Texture/Masking (5 buffers)
        RTbuffer maskdata_RTbuffer;
        RTvariable maskdata_RTvariable;
        RTbuffer masksize_RTbuffer;
        RTvariable masksize_RTvariable;
        RTbuffer maskID_RTbuffer;
        RTvariable maskID_RTvariable;
        RTbuffer uvdata_RTbuffer;
        RTvariable uvdata_RTvariable;
        RTbuffer uvID_RTbuffer;
        RTvariable uvID_RTvariable;

        // RT Variables (non-buffer parameters)
        RTvariable direct_ray_type_RTvariable;
        RTvariable diffuse_ray_type_RTvariable;
        RTvariable camera_ray_type_RTvariable;
        RTvariable pixel_label_ray_type_RTvariable;
        RTvariable camera_shadow_ray_type_RTvariable;
        RTvariable direct_dual_ray_type_RTvariable;
        RTvariable diffuse_dual_ray_type_RTvariable;
        RTvariable random_seed_RTvariable;
        RTvariable launch_offset_RTvariable;
        RTvariable launch_face_RTvariable;
        RTvariable Nprimitives_RTvariable;
        RTvariable Nflux_slots_RTvariable; //!< RayTracingGeometry::fluxSlotCount()
        RTvariable normal_map_slot_count_RTvariable;
        RTvariable vertex_field_stride_RTvariable; //!< Number of smoothing vertices of the last uploadVertexRadiationOut()
        RTvariable bbox_UUID_base_RTvariable;
        RTvariable Nsources_RTvariable;
        RTvariable Nbands_global_RTvariable;
        RTvariable Nbands_launch_RTvariable;
        RTvariable Ncameras_RTvariable;
        RTvariable periodic_flag_RTvariable;
        RTvariable periodic_tile_tracking_RTvariable;
        RTvariable periodic_excluded_present_RTvariable;
        RTvariable periodic_max_repeats_RTvariable;
        RTvariable periodic_repeated_zbounds_RTvariable;
        RTvariable periodic_escape_offset_RTvariable;
        RTvariable camera_tile_RTvariable;
        RTvariable sun_direction_RTvariable;
        RTvariable solar_disk_cos_angle_RTvariable;
        RTvariable camera_position_RTvariable;
        RTvariable camera_direction_RTvariable;
        RTvariable camera_lens_diameter_RTvariable;
        RTvariable camera_focal_length_RTvariable;
        RTvariable FOV_aspect_ratio_RTvariable;
        RTvariable camera_resolution_RTvariable;
        RTvariable camera_viewplane_length_RTvariable;
        RTvariable camera_pixel_offset_x_RTvariable;
        RTvariable camera_pixel_offset_y_RTvariable;
        RTvariable camera_ID_RTvariable;
        RTvariable camera_resolution_full_RTvariable;
        RTvariable specular_reflection_enabled_RTvariable;
        RTvariable camera_direct_per_pixel_RTvariable; //!< Camera launches: 1 if smoothed primitives' direct radiation is evaluated per pixel sample (RayTracingLaunchParams::camera_direct_per_pixel)
        RTvariable camera_direct_all_RTvariable;
        RTvariable normal_map_direct_RTvariable; //!< Camera launches: 1 if normal-mapped primitives' direct radiation is shaded per hit point (RayTracingLaunchParams::normal_map_direct)
        RTvariable below_horizon_diffuse_enabled_RTvariable;
        RTvariable scattering_iteration_RTvariable;

        // Helper methods for buffer management (will be moved from RadiationModel)
        void addBuffer(const char *name, RTbuffer &buffer, RTvariable &variable, RTbuffertype type, RTformat format, size_t dimension);
        //! Create a one-dimensional device buffer of doubles, which OptiX 6 has no element format for
        void addDoubleBuffer(const char *name, RTbuffer &buffer, RTvariable &variable, RTbuffertype type);
        //! Raise an error unless a buffer of user-defined format holds doubles, the only such elements used here
        void requireDoubleElements(const char *caller, RTbuffer buffer);
        void zeroBuffer1D(RTbuffer &buffer, size_t bsize);
        void zeroBuffer2D(RTbuffer &buffer, const helios::int2 &bsize);
        void initializeBuffer1Df(RTbuffer &buffer, const std::vector<float> &array);
        void initializeBuffer1Dui(RTbuffer &buffer, const std::vector<uint> &array);
        void initializeBuffer1Di(RTbuffer &buffer, const std::vector<int> &array);
        void initializeBuffer1Dchar(RTbuffer &buffer, const std::vector<char> &array);
        void initializeBuffer1Dbool(RTbuffer &buffer, const std::vector<bool> &array);
        void initializeBuffer1Dfloat2(RTbuffer &buffer, const std::vector<helios::vec2> &array);
        void initializeBuffer1Dfloat3(RTbuffer &buffer, const std::vector<helios::vec3> &array);
        void initializeBuffer1Dfloat4(RTbuffer &buffer, const std::vector<helios::vec4> &array);
        void initializeBuffer1Dint2(RTbuffer &buffer, const std::vector<helios::int2> &array);
        void initializeBuffer2Df(RTbuffer &buffer, const std::vector<std::vector<float>> &array);
        void initializeBuffer2Dui(RTbuffer &buffer, const std::vector<std::vector<uint>> &array);
        void initializeBuffer2Di(RTbuffer &buffer, const std::vector<std::vector<int>> &array);
        void initializeBuffer2Dfloat2(RTbuffer &buffer, const std::vector<std::vector<helios::vec2>> &array);
        void initializeBuffer2Dfloat3(RTbuffer &buffer, const std::vector<std::vector<helios::vec3>> &array);
        void initializeBuffer2Dfloat3(RTbuffer &buffer, const std::vector<std::vector<optix::float3>> &array);
        void initializeBuffer3Dbool(RTbuffer &buffer, const std::vector<std::vector<std::vector<bool>>> &array);
        //! Copy a float buffer, or a double buffer rounded to single precision, to a float buffer
        void copyBuffer1D(RTbuffer &source, RTbuffer &dest);
        //! Contents of a float buffer, or of a double buffer rounded to single precision
        std::vector<float> getOptiXbufferData(RTbuffer buffer);
        std::vector<uint> getOptiXbufferData_ui(RTbuffer buffer);

        // Conversion methods: backend-agnostic → OptiX
        void geometryToBuffers(const RayTracingGeometry &geometry);
        void materialsToBuffers(const RayTracingMaterial &materials);
        void sourcesToBuffers(const std::vector<RayTracingSource> &sources);
        void skyModelToBuffers(const std::vector<helios::vec4> &sky_radiance_params, const std::vector<float> &camera_sky_radiance, const helios::vec3 &sun_direction, const std::vector<float> &solar_disk_radiance, float solar_disk_cos_angle,
                               const std::vector<float> &camera_diffuse_flux, const std::vector<uint32_t> &band_emission_flag);
        void launchParamsToVariables(const RayTracingLaunchParams &params);

        //! Raise an error if a launch with specular reflection enabled would index radiation_specular past its end
        /**
         * zeroRadiationBuffers() sizes radiation_specular, the direct flux reaching primitives with a surface layer, for every source, primitive and band only when the last
         * updateMaterials() call reported surface layers, and leaves a one-element placeholder otherwise.
         * \param[in] caller Name of the calling method, for the error message
         * \param[in] params Parameters of the launch about to be made
         */
        void requireSpecularBufferSized(const char *caller, const RayTracingLaunchParams &params);

        // Extraction methods: OptiX → backend-agnostic
        void buffersToResults(RayTracingResults &results, uint32_t fields);

        // Internal state tracking
        bool is_initialized = false;
        size_t current_primitive_count = 0;
        //! Slots per primitive dimension of the outgoing, scattered, camera and direct-flux buffers: the primitive count, or twice it with a background field (RayTracingGeometry::fluxSlotCount())
        size_t current_flux_slot_count = 0;
        size_t current_flux_field_count = 1; //!< 2 with a background field (RayTracingGeometry::periodicDualField()), else 1
        size_t current_patch_count = 0;
        size_t current_triangle_count = 0;
        size_t current_disk_count = 0;
        size_t current_tile_count = 0;
        size_t current_bbox_count = 0;
        size_t current_source_count = 0;
        size_t current_band_count = 0;
        size_t current_camera_count = 0;
        size_t outgoing_components = 1; //!< Components of outgoing radiation per face: 2 when any primitive has a surface layer (see RayTracingMaterial::surface_model)
        bool specular_reflection_enabled = false; //!< Set by updateMaterials(); radiation_specular is sized only when true
        uint32_t current_camera_launch_id = UINT32_MAX;
        size_t current_launch_band_count = 0;
    };

} // namespace helios

#endif // OPTIX6_BACKEND_H
