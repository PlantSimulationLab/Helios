/** \file "VulkanComputeBackend.h" Vulkan compute shader ray tracing backend.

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

#ifndef VULKAN_COMPUTE_BACKEND_H
#define VULKAN_COMPUTE_BACKEND_H

#include "RayTracingBackend.h"
#include "VulkanDevice.h"
#include "BVHBuilder.h"
#include <vulkan/vulkan.h>

// Suppress nullability warnings from VMA header on macOS
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnullability-completeness"
#endif
#include <vk_mem_alloc.h>
#ifdef __clang__
#pragma clang diagnostic pop
#endif

#include <memory>
#include <unordered_map>

namespace helios {

    /**
     * @brief Vulkan compute shader ray tracing backend
     *
     * Uses software BVH traversal in compute shaders (no VK_KHR_ray_tracing required).
     * Supports AMD, Intel, and Apple Silicon GPUs via Vulkan or MoltenVK.
     *
     * Performance target: 5-10x slower than OptiX (hardware RT).
     */
    class VulkanComputeBackend : public RayTracingBackend {
    public:
        VulkanComputeBackend();

        /**
         * @brief Probe whether Vulkan compute is available
         *
         * Creates a temporary VulkanDevice (which includes compute capability probing),
         * then destroys it. All resources are cleaned up before returning.
         *
         * @return true if a suitable Vulkan compute device exists and can execute shaders
         */
        static bool probe() noexcept;

        /**
         * @brief Constructor for test mode with shared device
         *
         * @param external_device Non-owning pointer to shared VulkanDevice (must be pre-initialized)
         *
         * INTERNAL TEST-ONLY CONSTRUCTOR
         * Used by test suite to share single VulkanDevice across all test cases.
         * Precondition: external_device must outlive this backend (satisfied by static singleton).
         */
        explicit VulkanComputeBackend(VulkanDevice *external_device);

        ~VulkanComputeBackend() override;

        //! Use the compare-and-swap float atomics even when the device supports float atomicAdd
        /**
         * INTERNAL TEST-ONLY SWITCH. The ray-generation shaders accumulate energy with float atomicAdd, which needs the device feature
         * shaderBufferFloat32AtomicAdd; on devices without it, initialize() loads the *_cas.spv shader variants, which add with an
         * atomicCompSwap loop. This forces those variants so that the test suite exercises them on any device.
         *
         * Must be called before initialize().
         */
        void forceCompareAndSwapFloatAtomics();

        //! Whether the pipelines use the compare-and-swap float atomic shader variants (set by initialize())
        [[nodiscard]] bool usesCompareAndSwapFloatAtomics() const {
            return use_cas_float_atomics;
        }

        // ========== Lifecycle Management ==========
        void initialize() override;
        void shutdown() override;

        // ========== Geometry Management ==========
        void updateGeometry(const RayTracingGeometry &geometry) override;
        void buildAccelerationStructure() override;

        // ========== Material/Optical Properties ==========
        void updateMaterials(const RayTracingMaterial &materials) override;

        // ========== Radiation Sources ==========
        void updateSources(const std::vector<RayTracingSource> &sources) override;

        // ========== Diffuse/Sky Radiation ==========

        void updateSkyModel(const std::vector<helios::vec4> &sky_radiance_params, const std::vector<float> &camera_sky_radiance, const helios::vec3 &sun_direction, const std::vector<float> &solar_disk_radiance, float solar_disk_cos_angle,
                            const std::vector<float> &camera_diffuse_flux, const std::vector<uint32_t> &band_emission_flag) override;

        // ========== Ray Launching ==========
        void launchDirectRays(const RayTracingLaunchParams &params) override;
        void launchDiffuseRays(const RayTracingLaunchParams &params) override;
        void launchCameraRays(const RayTracingLaunchParams &params) override;
        void launchPixelLabelRays(const RayTracingLaunchParams &params) override;

        // ========== Results Retrieval ==========
        void getRadiationResults(RayTracingResults &results, uint32_t fields = RESULT_ALL) override;
        void getCameraResults(std::vector<float> &pixel_data, std::vector<uint> &pixel_labels, std::vector<float> &pixel_depths, uint camera_id, const helios::int2 &resolution) override;
        void getWhiteReferenceResults(std::vector<float> &white_reference_top, std::vector<float> &white_reference_bottom) override;
        void getRadiationInTopResults(std::vector<float> &radiation_in_top) override;
        void getForwardScatterResults(std::vector<float> &forward_scatter, size_t launch_band_count) override;
        void getDirectFluxResults(std::vector<float> &direct_flux, size_t launch_band_count) override;
        [[nodiscard]] size_t getRadiationInTopBufferSize() const override;
        [[nodiscard]] size_t getAbandonedRayCount() override;

        // ========== Buffer Management Utilities ==========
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

        // ========== Diagnostics ==========
        void queryGPUMemory() const override;
        std::string getBackendName() const override {
            return "Vulkan Compute (software BVH)";
        }
        //! The same budget as each batch of a direct or diffuse launch, so that no camera dispatch runs longer than they do
        [[nodiscard]] size_t maxRaysPerLaunch() const override {
            return max_rays_per_launch;
        }

    private:
        //! Maximum number of rays (primitives * rays_per_primitive) submitted in a single
        //! command buffer.
        /**
         * A single vkCmdDispatch covering every primitive can exceed the host platform's
         * command-buffer execution watchdog and abort the whole submission with
         * VK_ERROR_DEVICE_LOST. This is observed on macOS/Metal (via MoltenVK), where the
         * GPU watchdog kills long-running command buffers (and is more aggressive while the
         * GPU is also driving the display). Apple's guidance for that failure is to split the
         * work into multiple grids, so direct and diffuse launches are batched over primitives
         * with this ray budget. The OptiX 6 backend batches for the same reason.
         *
         * Batching is numerically transparent: results accumulate into the same buffers via
         * atomic adds, and both ray-generation shaders already resolve their primitive from
         * launch_offset + batch index.
         *
         * Choosing this value is a trade-off, and it is deliberately NOT calibrated to the
         * largest launch that happens to survive. The watchdog threshold is not a fixed
         * number: the same launch that fails can succeed on a retry, because the limit
         * tightens when the GPU is simultaneously driving the display or serving other
         * clients. A budget tuned to the observed failure edge on an idle machine would fail
         * intermittently on a busy one.
         *
         * The cost of a smaller budget is bounded and measurable: each batch is one
         * command-buffer record + submit + blocking fence wait, measured at ~0.6 ms of fixed
         * overhead per batch (independent of the work inside the batch). Splitting a launch
         * into a handful of batches is therefore nearly free, while splitting it into many
         * hundreds is not — an 85-batch split of a small scene ran 7x slower than a
         * single-batch launch. This value keeps typical scenes in the low-batch regime while
         * staying far below any launch size observed to trigger device loss.
         */
        static constexpr size_t max_rays_per_launch = 64 * 1024 * 1024;

        //! Number of primitives to process per batched launch for a given per-primitive ray count.
        /**
         * \param[in] rays_per_primitive Number of rays launched for each primitive.
         * \param[in] launch_count Total number of primitives to be launched.
         * \return Primitive count per batch (at least 1, never more than launch_count).
         */
        static uint32_t primitivesPerLaunchBatch(uint32_t rays_per_primitive, uint32_t launch_count);

        //! Abort if a VMA memory map failed, rather than dereferencing the null pointer it left behind.
        /**
         * \param[in] map_result VkResult returned by vmaMapMemory.
         * \param[in] buffer_name Name of the buffer, used in the error message.
         */
        void requireMapSucceeded(int map_result, const char *buffer_name) const;

        //! Abort if any value in a downloaded result buffer is not finite.
        /**
         * A non-finite result is never recoverable and never meaningful, but until it is
         * detected it is also invisible: it propagates through the scattering iterations into
         * `radiation_out`, then into every camera pixel that hits an affected primitive, and
         * `RadiationCamera::applyCameraExposure` finally multiplies the whole frame by a NaN
         * gain. The end state is a uniformly black image with no diagnostic at all, which
         * reads as an exposure problem rather than as a failed trace. Checking here attributes
         * the failure to the launch that produced it while that information still exists.
         *
         * \param[in] data Result buffer just downloaded from the device.
         * \param[in] buffer_name Name of the buffer, used in the error message.
         * \param[in] stride Number of values per primitive (band count), used to decode the
         *                   offending index into a primitive and band. Pass 0 to report the
         *                   flat index only.
         */
        void requireFiniteResults(const std::vector<float> &data, const char *buffer_name, size_t stride) const;

        //! Description of the most recent launch, used to attribute a non-finite result to it.
        std::string last_launch_description = "no launch has been performed";

        // Vulkan device - either owned (production) or borrowed (test shared device)
        VulkanDevice *device;
        bool owns_device; // true = we own device, false = borrowed from test singleton
        BVHBuilder bvh_builder;

        // Vulkan buffers (managed by VMA)
        struct Buffer {
            VkBuffer buffer = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            VkDeviceSize size = 0;
        };

        // Geometry buffers (Set 0)
        Buffer bvh_buffer;
        Buffer transform_matrices_buffer;
        Buffer primitive_types_buffer;
        Buffer primitive_uuids_buffer;
        Buffer primitive_positions_buffer;
        Buffer object_subdivisions_buffer;
        Buffer twosided_flag_buffer;
        //! One 64-byte intersection record per BVH leaf slot, in leaf order (layout documented in shaders/common/intersections.glsl)
        Buffer leaf_records_buffer;
        Buffer normal_buffer; //!< Pre-computed world-space normals (vec3 per primitive)
        Buffer mask_data_buffer; //!< Flat uint mask texels: 0=transparent, 1=opaque
        Buffer mask_sizes_buffer; //!< ivec2 (width, height) per unique mask texture
        Buffer mask_offsets_buffer; //!< uint offset into mask_data for start of each mask
        Buffer mask_IDs_buffer; //!< int per primitive: mask index (-1 = no mask)
        Buffer uv_data_buffer; //!< vec2 UV coords: 4 per primitive (flat, indexed by prim_idx*4)
        Buffer uv_IDs_buffer; //!< int per primitive: -1 = default UVs, >=0 = has custom UVs
        Buffer bbox_vertices_buffer; //!< Bbox face vertices for periodic boundaries (12 floats per face)

        // Material/Source buffers (Set 1)
        Buffer source_positions_buffer;
        Buffer source_types_buffer;
        Buffer source_rotations_buffer;
        Buffer source_widths_buffer;
        Buffer source_fluxes_buffer;
        Buffer reflectivity_buffer;
        Buffer transmissivity_buffer;
        //! Camera-weighted reflectivity/transmissivity, indexed [source][primitive][band_global][camera].
        //! Distinct from rho/tau whenever a source spectrum and a non-uniform camera spectral response
        //! are both present; the camera image must be built from these rather than the band-weighted pair.
        Buffer reflectivity_cam_buffer;
        Buffer transmissivity_cam_buffer;
        Buffer white_reference_cam_buffer; //!< Camera-weighted reflectivity of a white surface [source][band][camera]
        //! Specular surface layers (see RayTracingMaterial::row_surface_model) and optical rows (RayTracingMaterial::optical_row), packed as uint words: an 8-word header (table size,
        //! or 0 when no primitive has a layer; band count; start of the band tables; start of the albedo tables; start of the optical rows, or 0 when each primitive's row is its
        //! index; number of optical rows; two unused), then the surface model of each optical row, the albedo table of each model in each band, the tables (float bits) and the
        //! optical row of each primitive (see shaders/common/optical_row.glsl)
        Buffer surface_layer_buffer;
        Buffer camera_info_buffer; //!< The camera being traced and the number of cameras, two uint words written before each camera launch, so the camera shader can index the camera-weighted materials
        //! The periodic copies of the domain rays track (set 0 binding 22): tile-tracking flag, repeat limits (x, y), z-range of the repeated geometry, escape offset, the camera's periodic copy (x, y),
        //! and the layout of the background radiation field (flux field count, flux slot count, normal-map slot count, smoothing vertex count), as twelve 32-bit words laid out as periodic_info below and
        //! PeriodicInfoBuffer in the shaders
        Buffer periodic_info_buffer;
        //! Host copy of periodic_info_buffer; words 6 and 7 (the camera's periodic copy) are written before each camera and pixel-label launch, and word 11 (the smoothing vertex count) with the vertex
        //! outgoing radiation
        uint32_t periodic_info[12] = {0u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u};
        //! Whether each primitive is excluded from the periodic boundary (RayTracingGeometry::periodic_excluded), one uint per primitive, set 0 binding 23; a one-element placeholder of 0 when none is
        Buffer periodic_excluded_buffer;
        //! Spectral texture palettes, packed into one buffer (layout in shaders/common/spectral_texture.glsl): material set, binding 18
        Buffer spectral_palette_buffer;
        //! Spectral texture class maps, packed into one buffer (layout in shaders/common/spectral_texture.glsl): geometry set, binding 19
        Buffer spectral_class_map_buffer;
        Buffer normal_map_slot_buffer; //!< Slot of each normal-mapped primitive in normal_map_moment_buffer, set 0 binding 21 (RayTracingGeometry::normal_map_slots)
        Buffer normal_map_moment_buffer; //!< [slot][face][launch band][3] directions of the diffuse radiation reaching mapped primitives, set 2 binding 23; with a background field, its slots follow those of the scene as it is
        size_t normal_map_slot_count = 0;
        Buffer normal_map_buffer; //!< Packed normal maps (include/NormalMapMath.h), set 0 binding 20; word 0 is 0 when no primitive has one
        //! Radiation reaching primitives with a spectral texture (see RayTracingResults::spectral_incident): results set, binding 16
        Buffer spectral_incident_buffer;
        //! Number of values in spectral_incident_buffer when it is in use, or 0 when it is a placeholder
        size_t spectral_incident_count = 0;
        //! Camera-weighted outgoing radiation of each class, packed (layout in shaders/common/spectral_texture.glsl): results set, binding 17
        Buffer spectral_camera_flux_buffer;
        //! Class of the spectral texture seen in each pixel by the pixel-label launch: results set, binding 18
        Buffer camera_pixel_class_buffer;
        //! Smoothing-vertex radiation of primitives with a spectral texture, packed by packSpectralVertexIncident(): results set, binding 19
        Buffer spectral_vertex_buffer;
        //! Number of palette entries of the last materials uploaded; the incident buffer is needed only when it is nonzero
        size_t palette_entry_count = 0;
        Buffer source_fluxes_cam_buffer; //!< Camera spectral response weights [source × band]
        Buffer band_map_buffer; //!< Maps launch band index → global band index [launch_band_count]
        Buffer is_glass_buffer; //!< Translucent-cover flag per [source][prim][band] (uint, source-0 slice used)
        Buffer glass_n_buffer; //!< Translucent-cover refractive index per [source][prim][band]
        Buffer glass_KL_buffer; //!< Translucent-cover Bouguer absorption K*L per [source][prim][band]

        // Result buffers (Set 2)
        Buffer radiation_in_buffer;
        Buffer forward_scatter_buffer; //!< Forward scattering estimate [primitive × launch band] (see getForwardScatterResults()); a one-element placeholder until zeroScatterBuffers()
        Buffer radiation_in_top_buffer; //!< Absorbed radiation that arrived on the top face [primitive × launch band]; a one-element placeholder unless face absorption tracking is enabled
        Buffer radiation_out_top_buffer;
        Buffer radiation_out_bottom_buffer;
        Buffer smoothing_vertex_indices_buffer;

        //! Bind a one-element placeholder in place of the vertex normals, which the camera shader takes to mean that there are none
        void bindVertexNormalsPlaceholder();

        void bindVertexNormalMapMomentsPlaceholder();
        Buffer vertex_radiation_out_top_buffer;
        Buffer vertex_radiation_out_bottom_buffer;
        Buffer vertex_normals_buffer; //!< Shading normal per smoothing vertex [vertex × 3]; a one-element placeholder unless smoothing is enabled and there is a source or a surface layer
        Buffer vertex_normal_map_moment_buffer; //!< normal_map_moment_buffer averaged onto the smoothing vertices [field][vertex][face][launch band][3], set 2 binding 24; a one-element placeholder unless smoothing and maps
        size_t normal_map_moment_count = 0; //!< Number of values recorded in normal_map_moment_buffer, 0 when nothing is recorded
        Buffer scatter_top_buffer;
        Buffer scatter_bottom_buffer;
        Buffer camera_radiation_buffer; //!< Camera pixel radiation values
        Buffer camera_pixel_label_buffer; //!< Camera pixel UUID labels
        Buffer camera_pixel_depth_buffer; //!< Camera pixel depth values
        Buffer camera_scatter_top_buffer; //!< Camera-weighted scatter (top face)
        Buffer camera_scatter_bottom_buffer; //!< Camera-weighted scatter (bottom face)
        Buffer white_reference_top_buffer; //!< Each camera's white reference (top face) [camera × primitive × launch band], accumulated over all the launches of a runBand()
        Buffer white_reference_bottom_buffer; //!< Each camera's white reference (bottom face), same layout
        Buffer radiation_specular_buffer; //!< Direct flux reaching primitives with a surface layer [source × primitive × band]

        // Sky parameter buffers (Set 3)
        Buffer diffuse_flux_buffer;
        Buffer diffuse_peak_dir_buffer;
        Buffer diffuse_extinction_buffer;
        Buffer diffuse_dist_norm_buffer;
        Buffer sky_radiance_params_buffer;
        Buffer camera_sky_radiance_buffer; //!< Zenith sky radiance for camera miss shader
        Buffer solar_disk_radiance_buffer; //!< Solar disk radiance for camera miss shader
        Buffer camera_diffuse_flux_buffer; //!< Per-band diffuse (hemispherical) sky flux for camera longwave/emission sky
        Buffer band_emission_flag_buffer;  //!< Per-band emission flag (uint), gates camera_diffuse_flux sampling

        // Ray counters (Set 4): [0] direct and diffuse rays abandoned at the periodic wrap limit since zeroAbandonedRayCount()
        Buffer ray_counters_buffer;

        // Descriptor sets
        VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
        VkDescriptorSetLayout set_layout_geometry = VK_NULL_HANDLE;
        VkDescriptorSetLayout set_layout_materials = VK_NULL_HANDLE;
        VkDescriptorSetLayout set_layout_results = VK_NULL_HANDLE;
        VkDescriptorSetLayout set_layout_sky = VK_NULL_HANDLE;
        VkDescriptorSetLayout set_layout_debug = VK_NULL_HANDLE; // Ray counters
        VkDescriptorSet set_geometry = VK_NULL_HANDLE;
        VkDescriptorSet set_materials = VK_NULL_HANDLE;
        VkDescriptorSet set_results = VK_NULL_HANDLE;
        VkDescriptorSet set_sky = VK_NULL_HANDLE;
        VkDescriptorSet set_debug = VK_NULL_HANDLE; // Debug counters

        // Cached sky/sun parameters (for camera push constants)
        helios::vec3 cached_sun_direction;
        float cached_solar_disk_cos_angle = 0.0f;

        // Compute pipelines
        VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
        VkPipeline pipeline_direct = VK_NULL_HANDLE;
        VkPipeline pipeline_diffuse = VK_NULL_HANDLE;
        VkPipeline pipeline_camera = VK_NULL_HANDLE;
        VkPipeline pipeline_pixel_label = VK_NULL_HANDLE;

        // Command resources - separate for transfer and compute to avoid synchronization issues
        VkCommandPool command_pool = VK_NULL_HANDLE;
        VkCommandBuffer transfer_command_buffer = VK_NULL_HANDLE; // For buffer uploads/downloads
        VkCommandBuffer compute_command_buffer = VK_NULL_HANDLE; // For compute shader dispatches
        VkFence transfer_fence = VK_NULL_HANDLE; // For synchronizing buffer operations
        VkFence compute_fence = VK_NULL_HANDLE; // For synchronizing compute operations

        // Timestamp queries for GPU profiling
        VkQueryPool timestamp_query_pool = VK_NULL_HANDLE;
        float timestamp_period = 1.0f; // Nanoseconds per timestamp unit

        // Geometry cache
        size_t primitive_count = 0;
        //! Slots per primitive dimension of the outgoing, scattered, camera and direct-flux buffers: the primitive count, or twice it with a background field (RayTracingGeometry::fluxSlotCount())
        size_t flux_slot_count = 0;
        size_t flux_field_count = 1; //!< 2 with a background field (RayTracingGeometry::periodicDualField()), else 1
        size_t band_count = 0; // Global band count (material buffer stride)
        size_t camera_count = 0; // Number of cameras (rho_cam/tau_cam trailing stride)
        size_t source_count = 0;

        // Periodic boundary state
        uint32_t bbox_count = 0; //!< Number of bbox faces (0-4)
        float periodic_flag_x = 0; //!< 1.0 if periodic in X direction
        float periodic_flag_y = 0; //!< 1.0 if periodic in Y direction
        float domain_bounds[4] = {}; //!< Domain bounds: xmin, xmax, ymin, ymax

        // Per-launch band tracking (for radiation I/O buffers)
        uint32_t launch_band_count = 0; // Current runBand() band count (set by zeroRadiationBuffers)
        bool face_absorption_enabled = false; //!< Set by zeroRadiationBuffers(): launches accumulate the top-face absorption into radiation_in_top
        std::vector<uint32_t> launch_to_global_band; // Maps launch band index → global band index

        //! Raise an error unless the camera-weighted scatter buffers are sized for the current camera set
        /**
         * The direct and diffuse shaders write one [primitive][band] block per camera, so launching against buffers still
         * sized for an earlier camera set indexes past their end. RadiationModel::runBand() sizes them with
         * zeroCameraScatterBuffers() before its first launch.
         * \param[in] caller Name of the calling method, for the error message
         */
        void requireCameraScatterBuffersSized(const char *caller) const;

        //! Upload the launch band -> global band map of a camera or pixel-label launch
        /**
         * The camera and pixel-label shaders read the map to tell which primitives are translucent covers (glass in every launched band) that the ray passes through.
         * \param[in] params Parameters of the launch about to be made; band_launch_flag must flag exactly the bands of the current runBand() launch
         * \param[in] caller Name of the calling method, for the error message
         */
        //! Write the camera's periodic copy of the domain into periodic_info and upload it to periodic_info_buffer
        void uploadPeriodicInfo(const helios::int2 &camera_tile);
        void uploadCameraBandMap(const RayTracingLaunchParams &params, const char *caller);

        //! Raise an error unless the white reference buffers are sized for the current camera set
        /**
         * The direct and diffuse shaders write one [primitive][band] block per camera. RadiationModel::runBand() sizes the buffers with zeroRadiationBuffers() before its first launch.
         * \param[in] caller Name of the calling method, for the error message
         */
        void requireWhiteReferenceBuffersSized(const char *caller) const;

        //! Raise an error if a launch with specular reflection enabled would index radiation_specular past its end
        /**
         * zeroRadiationBuffers() sizes radiation_specular for every source, primitive and launched band only when the last updateMaterials() call enabled specular reflection, and leaves a
         * one-element placeholder otherwise.
         * \param[in] caller Name of the calling method, for the error message
         * \param[in] params Parameters of the launch about to be made
         */
        void requireSpecularBufferSized(const char *caller, const RayTracingLaunchParams &params) const;

        bool specular_reflection_enabled = false; //!< Set by updateMaterials(); radiation_specular is sized only when true
        size_t outgoing_components = 1; //!< Components of outgoing radiation per face: 2 when any primitive has a surface layer (see RayTracingMaterial::surface_model)

        // Descriptor set update tracking
        bool descriptors_dirty = false;

        bool force_cas_float_atomics = false; //!< Set by forceCompareAndSwapFloatAtomics()
        bool use_cas_float_atomics = false; //!< Set by createPipelines(): the *_cas.spv shader variants are loaded

        /**
         * @brief Create Vulkan buffer with VMA
         */
        Buffer createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VmaMemoryUsage mem_usage);

        /**
         * @brief Destroy Vulkan buffer
         */
        void destroyBuffer(Buffer &buffer);

        //! Submit work to the compute queue and wait for its fence to signal
        /**
         * \param[in] submit_info Work to submit.
         * \param[in] fence Fence to reset, signal on completion and wait for.
         * \param[in] caller Name of the calling method, for the error raised if the submission or the wait fails.
         * \param[in] time_limit_seconds Seconds after which the work is treated as hung and an error is raised; 0 waits without limit.
         */
        void submitAndWait(const VkSubmitInfo &submit_info, VkFence fence, const char *caller, uint32_t time_limit_seconds = 0);

        //! Time limit for a buffer upload, download or clear (see submitAndWait())
        /**
         * Far longer than any transfer takes, even of a large buffer on a software Vulkan device, so that it only catches a GPU that has stopped responding without
         * reporting a lost device. Ray launches are not limited: one batch on a software device can legitimately take many minutes.
         */
        static constexpr uint32_t transfer_time_limit_seconds = 600;

        /**
         * @brief Upload data to buffer
         */
        void uploadBufferData(Buffer &buffer, const void *data, size_t size);

        /**
         * @brief Download data from buffer
         */
        void downloadBufferData(const Buffer &buffer, void *data, size_t size);

        //! Copy a host-visible result buffer to host memory, after all submitted compute work has finished
        /**
         * The result buffers are host-visible (VMA_MEMORY_USAGE_AUTO_PREFER_HOST) and mapped directly. Device-local result buffers read through a staging buffer
         * were measured about 4% slower per runBand() on a discrete NVIDIA GPU, with no lower host memory use.
         */
        /**
         * \param[in] buffer Buffer to read.
         * \param[out] data Destination of at least size bytes.
         * \param[in] size Bytes to read.
         * \param[in] buffer_name Name of the buffer, for the error raised if it cannot be mapped.
         */
        void readResultBuffer(const Buffer &buffer, void *data, size_t size, const char *buffer_name);

        //! Copy host memory into a host-visible result buffer, after all submitted compute work has finished
        /**
         * \param[in,out] buffer Buffer to write.
         * \param[in] data Source of size bytes.
         * \param[in] size Bytes to write.
         * \param[in] buffer_name Name of the buffer, for the error raised if it cannot be mapped.
         */
        void writeResultBuffer(Buffer &buffer, const void *data, size_t size, const char *buffer_name);

        //! Copy the first size bytes of one buffer to another on the device, after all submitted compute work has finished
        void copyBufferOnDevice(const Buffer &src, Buffer &dst, size_t size);

        //! Add the scene's flux slots of a buffer to its background field's, which after a direct launch hold only what the excluded primitives kept from the scene as it is
        /**
         * The buffer must hold only what that one direct launch booked. The background slots of the excluded primitives, which the background field does not contain, are left at zero.
         * \param[in,out] buffer A buffer of blocks of [flux slot][launch band] (see RayTracingGeometry::fluxSlotCount()).
         * \param[in] buffer_name Name of the buffer, for the error raised if it is not such a buffer.
         */
        void completeBackgroundField(Buffer &buffer, const char *buffer_name);

        //! Whether each primitive is excluded from the periodic boundary (see RayTracingGeometry::periodic_excluded); empty when none is
        std::vector<uint8_t> periodic_excluded_flags;
        //! Whether a direct launch has completed the background field since the radiation buffers were last zeroed (see completeBackgroundField())
        bool background_field_completed = false;

        /**
         * @brief Zero buffer contents
         */
        void zeroBuffer(Buffer &buffer);

        //! Create the ray counters buffer (Set 4) if it does not exist yet, zeroed
        void ensureRayCountersBuffer();

        /**
         * @brief Create descriptor sets
         */
        void createDescriptorSets();

        /**
         * @brief Create compute pipelines
         */
        void createPipelines();

        /**
         * @brief Load SPIR-V shader from file
         */
        VkShaderModule loadShader(const std::string &filename);

        /**
         * @brief Create command pool and allocate command buffer
         */
        void createCommandResources();

        /**
         * @brief Update descriptor set bindings with current buffers
         */
        void updateDescriptorSets();
    };

} // namespace helios

#endif // VULKAN_COMPUTE_BACKEND_H
