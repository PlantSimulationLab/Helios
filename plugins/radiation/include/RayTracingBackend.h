/** \file "RayTracingBackend.h" Abstract interface for ray tracing backends.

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

#ifndef RAYTRACING_BACKEND_H
#define RAYTRACING_BACKEND_H

#include "RayTracingTypes.h"
#include <memory>
#include <string>

namespace helios {

    /**
     * @brief Abstract interface for ray-tracing backends
     *
     * This interface provides a backend-agnostic API for ray tracing operations.
     * Implementations include:
     * - OptiX8Backend: OptiX 8.1 implementation (NVIDIA GPUs, drivers >= 560)
     * - OptiX6Backend: OptiX 6.5 implementation (NVIDIA GPUs, drivers < 560)
     * - VulkanComputeBackend: Vulkan compute shaders with software BVH (AMD, Intel, Apple Silicon GPUs)
     *
     * The interface is designed to support:
     * - 4 ray types: direct, diffuse, camera, pixel_label
     * - 6 primitive types: patch, triangle, disk, tile, voxel, bbox
     * - Multi-band spectral radiation
     * - Multiple radiation sources
     * - Camera rendering with depth and labeling
     * - Scattering/multi-bounce radiation
     */
    class RayTracingBackend {
    public:
        virtual ~RayTracingBackend() = default;

        // ========== Lifecycle Management ==========

        /**
         * @brief Initialize the ray tracing backend
         *
         * Creates the ray tracing context, allocates buffers, compiles/loads programs,
         * and sets up the acceleration structure.
         */
        virtual void initialize() = 0;

        /**
         * @brief Shutdown the ray tracing backend
         *
         * Destroys the context, frees all buffers and resources.
         */
        virtual void shutdown() = 0;

        // ========== Geometry Management ==========

        /**
         * @brief Update geometry data in the ray tracing backend
         *
         * @param[in] geometry Geometry data for all primitive types
         *
         * This uploads vertex data, transform matrices, UUIDs, texture masks,
         * and all other geometry-related data to the GPU.
         */
        virtual void updateGeometry(const RayTracingGeometry &geometry) = 0;

        /**
         * @brief Build or rebuild the acceleration structure
         *
         * Constructs the BVH or other acceleration structure for efficient ray traversal.
         * Should be called after updateGeometry() or when geometry changes.
         */
        virtual void buildAccelerationStructure() = 0;

        // ========== Material/Optical Properties ==========

        /**
         * @brief Update material properties (reflectivity, transmissivity, specular)
         *
         * @param[in] materials Material data for all primitives, sources, and bands
         */
        virtual void updateMaterials(const RayTracingMaterial &materials) = 0;

        // ========== Radiation Sources ==========

        /**
         * @brief Update radiation source definitions
         *
         * @param[in] sources Vector of radiation sources (collimated, sphere, sun, rectangle, disk)
         */
        virtual void updateSources(const std::vector<RayTracingSource> &sources) = 0;

        // ========== Diffuse/Sky Radiation ==========

        /**
         * @brief Update sky radiance model parameters (for camera rendering)
         *
         * @param[in] sky_radiance_params Prague sky model parameters per band (vec4)
         * @param[in] camera_sky_radiance Sky radiance for cameras per band
         * @param[in] sun_direction Direction to the sun
         * @param[in] solar_disk_radiance Solar disk radiance per band
         * @param[in] solar_disk_cos_angle Cosine of solar disk angular radius
         * @param[in] camera_diffuse_flux Diffuse (hemispherical) sky flux per band, sampled by cameras
         *            when band_emission_flag[b] is true. Allows cameras to see isotropic sky
         *            longwave/thermal emission.
         * @param[in] band_emission_flag Per-band flag (1 = emission enabled, 0 = disabled). Gates
         *            whether cameras add the isotropic sky-emission contribution from
         *            camera_diffuse_flux on a ray miss.
         */
        virtual void updateSkyModel(const std::vector<helios::vec4> &sky_radiance_params, const std::vector<float> &camera_sky_radiance, const helios::vec3 &sun_direction, const std::vector<float> &solar_disk_radiance,
                                    float solar_disk_cos_angle, const std::vector<float> &camera_diffuse_flux, const std::vector<uint32_t> &band_emission_flag) = 0;

        // ========== Ray Launching ==========

        /**
         * @brief Launch direct (unscattered) rays to radiation sources
         *
         * @param[in] params Launch parameters (dimensions, seed, band config, etc.)
         */
        virtual void launchDirectRays(const RayTracingLaunchParams &params) = 0;

        /**
         * @brief Launch diffuse (hemispherically-distributed) rays
         *
         * @param[in] params Launch parameters including diffuse distribution parameters
         */
        virtual void launchDiffuseRays(const RayTracingLaunchParams &params) = 0;

        /**
         * @brief Launch camera rays for image rendering
         *
         * @param[in] params Launch parameters including camera position, direction, FOV, etc.
         */
        virtual void launchCameraRays(const RayTracingLaunchParams &params) = 0;

        /**
         * @brief Launch pixel labeling rays (for primitive identification in images)
         *
         * @param[in] params Launch parameters with camera configuration
         */
        virtual void launchPixelLabelRays(const RayTracingLaunchParams &params) = 0;

        // ========== Results Retrieval ==========

        /**
         * @brief Get radiation simulation results
         *
         * @param[out] results Structure containing radiation_in, radiation_out, scatter buffers, etc.
         * @param[in] fields The fields to download, a combination of RayTracingResultField values; the others are left empty
         *
         * Retrieves absorbed and emitted radiation for all primitives and bands.
         */
        virtual void getRadiationResults(RayTracingResults &results, uint32_t fields = RESULT_ALL) = 0;

        /**
         * @brief Get camera rendering results
         *
         * @param[out] pixel_data Flattened pixel values [band][pixel_y][pixel_x]
         * @param[out] pixel_labels Primitive UUID for each pixel (0 if sky/miss)
         * @param[out] pixel_depths Depth value for each pixel
         * @param[in] camera_id Camera identifier
         * @param[in] resolution Camera resolution (width, height)
         */
        virtual void getCameraResults(std::vector<float> &pixel_data, std::vector<uint> &pixel_labels, std::vector<float> &pixel_depths, uint camera_id, const helios::int2 &resolution) = 0;

        /**
         * @brief Get the class of the spectral texture seen in each pixel by the last pixel-label launch
         *
         * @param[out] pixel_classes Class of the spectral texture of the primitive seen in each pixel (as pixel_labels of getCameraResults()), or 0 where the
         * pixel sees no primitive with a spectral texture
         * @param[in] resolution Camera resolution (width, height)
         *
         * Recorded by zeroCameraPixelBuffers() and the pixel-label launch only when some primitive has a spectral texture; it is an error to call this otherwise, or
         * for a resolution other than that of the last pixel-label launch.
         */
        virtual void getCameraPixelSpectralClasses(std::vector<uint> &pixel_classes, const helios::int2 &resolution) = 0;

        /**
         * @brief Get each camera's white reference, accumulated by every direct and diffuse launch since zeroRadiationBuffers()
         *
         * @param[out] white_reference_top White reference of the top face of every primitive [camera][primitive][launch band]
         * @param[out] white_reference_bottom White reference of the bottom face, same layout
         *
         * The white reference is what each camera would record from a spectrally flat, perfectly white surface in place of the primitive, lit by the light arriving there straight from a
         * radiation source or the sky. Both vectors are left empty when there are no cameras.
         */
        virtual void getWhiteReferenceResults(std::vector<float> &white_reference_top, std::vector<float> &white_reference_bottom) = 0;

        /**
         * @brief Get the absorbed radiation that arrived on the top face of each primitive
         *
         * @param[out] radiation_in_top Absorbed radiation per [primitive][launch band] that arrived on the side the primitive normal points to, accumulated by every direct and diffuse
         * launch since zeroRadiationBuffers(). The absorbed radiation that arrived on the bottom face is radiation_in minus this.
         *
         * Only surface absorption is split by face (not glass covers or voxels). Throws if the last zeroRadiationBuffers() call did not enable face absorption tracking.
         */
        virtual void getRadiationInTopResults(std::vector<float> &radiation_in_top) = 0;

        /**
         * @brief Number of float elements currently allocated for the top-face absorbed radiation buffer
         *
         * @return Primitive count times launched band count while face absorption tracking is enabled, and at most 1 (a placeholder, or 0 if the backend holds no buffer) otherwise
         */
        [[nodiscard]] virtual size_t getRadiationInTopBufferSize() const = 0;

        /**
         * @brief Get the forward scattering estimate of the diffuse launches since zeroScatterBuffers()
         *
         * In a launch with RayTracingLaunchParams::forward_scatter_enabled set, every ray that leaves a primitive and reaches a surface adds
         * the flux the primitive sends out along the ray times the fraction of it that surface scatters again (its reflectivity plus
         * transmissivity, or a cover's reflectance), attenuated by any covers on the way. Summed over a primitive's rays this is the share
         * of its outgoing flux that the next scattering generation will carry, a forward estimate whose total over all primitives,
         * weighted by area, cannot exceed the launched power times the largest re-scattered fraction in the scene.
         *
         * @param[out] forward_scatter Per [primitive][launch band], in the units of the outgoing flux (per unit area of the launching primitive)
         * @param[in] launch_band_count Number of launched bands
         */
        virtual void getForwardScatterResults(std::vector<float> &forward_scatter, size_t launch_band_count) = 0;

        /**
         * @brief Get the direct radiation of each source that reached each primitive in the direct launch since zeroRadiationBuffers()
         *
         * Recorded for the primitives with a surface layer, and with camera flux smoothing for every smoothed primitive (those whose first smoothing vertex index is not negative), when the direct launch
         * sets RayTracingLaunchParams::specular_reflection_enabled. Each value is the flux reaching the face toward the source, per unit area, including the attenuation of any translucent covers.
         *
         * @param[out] direct_flux Per [source][primitive][launch band]
         * @param[in] launch_band_count Number of launched bands
         */
        virtual void getDirectFluxResults(std::vector<float> &direct_flux, size_t launch_band_count) = 0;

        /**
         * @brief Number of direct and diffuse rays abandoned at the periodic wrap limit
         *
         * @return Rays that reached the periodic-boundary wrap limit (MAX_PERIODIC_WRAPS) and were treated as blocked, accumulated by every
         * direct and diffuse launch since zeroAbandonedRayCount()
         */
        [[nodiscard]] virtual size_t getAbandonedRayCount() = 0;

        // ========== Buffer Management Utilities ==========

        /**
         * @brief Zero the count of rays abandoned at the periodic wrap limit (see getAbandonedRayCount())
         */
        virtual void zeroAbandonedRayCount() = 0;

        /**
         * @brief Zero all radiation result buffers (radiation_in, radiation_out, radiation_specular, white reference)
         *
         * @param[in] launch_band_count Number of bands being launched in current iteration
         *
         * Camera scatter buffers are sized by launch_band_count (not global band count) to match
         * per-launch accumulation semantics. All other buffers use the global band count.
         *
         * The white reference buffers are sized [camera][primitive][launch band] and, unlike the camera scatter buffers, are zeroed only here, so they accumulate over all the launches
         * of a runBand() and are read once with getWhiteReferenceResults(). radiation_specular is allocated only when the last updateMaterials() call had specular reflection enabled.
         *
         * @param[in] track_face_absorption If true, every following direct and diffuse launch also accumulates the absorbed radiation that arrived on the top face of each primitive
         * (read with getRadiationInTopResults()), in a buffer sized [primitive][launch band]. If false, that buffer is reduced to a placeholder and the launches skip the write.
         * @param[in] record_normal_map_moments If true, the diffuse launches record, for each primitive with a normal map, the flux-weighted directions of the radiation reaching
         * each face (see RayTracingGeometry::normal_map_slots), with which cameras shade its scattered light; only needed when there are cameras. If false, the record is reduced to a
         * placeholder and the launches skip it.
         */
        virtual void zeroRadiationBuffers(size_t launch_band_count, bool track_face_absorption, bool record_normal_map_moments) = 0;

        /**
         * @brief Zero scatter buffers (scatter_buff_top, scatter_buff_bottom) and the forward scattering estimate (see getForwardScatterResults())
         */
        virtual void zeroScatterBuffers() = 0;

        /**
         * @brief Zero camera pixel label and depth buffers
         *
         * @param[in] resolution Full camera resolution (width, height)
         *
         * Must be called before launching pixel label rays for multiple tiles.
         * Each tile launch accumulates results without zeroing, so this must
         * be called once before the tile loop to initialize the buffers.
         */
        virtual void zeroCameraPixelBuffers(const helios::int2 &resolution) = 0;

        /**
         * @brief Copy scatter buffer contents to radiation buffers
         *
         * Used for multi-bounce radiation: scattering iteration results are accumulated
         * into the main radiation buffers.
         */
        virtual void copyScatterToRadiation() = 0;

        /**
         * @brief Upload radiation_out buffers directly (without launching rays)
         *
         * @param[in] radiation_out_top Top-face outgoing radiation [Nprims * Nbands]
         * @param[in] radiation_out_bottom Bottom-face outgoing radiation [Nprims * Nbands]
         *
         * Used to set outgoing radiation for scattering iterations.
         */
        virtual void uploadRadiationOut(const std::vector<float> &radiation_out_top, const std::vector<float> &radiation_out_bottom) = 0;

        /**
         * @brief Upload the outgoing radiation resampled onto the shared mesh vertices, for camera flux smoothing
         *
         * @param[in] vertex_radiation_out_top Top-face outgoing radiation at each shared vertex [component][Nvertices][Nbands]
         * @param[in] vertex_radiation_out_bottom Bottom-face outgoing radiation at each shared vertex [component][Nvertices][Nbands]
         *
         * Read by the camera hit program in place of the per-primitive value, and interpolated across the facet from the shared vertices its corners belong to. There is one component, or two when some
         * primitive has a specular surface layer, whose reflection is the second; the camera program reads the second only while uploadVertexNormals() has supplied normals. Both vectors are empty when
         * smoothing is disabled, in which case the backend has nothing to upload and cameras fall back to the per-primitive value.
         */
        virtual void uploadVertexRadiationOut(const std::vector<float> &vertex_radiation_out_top, const std::vector<float> &vertex_radiation_out_bottom) = 0;

        /**
         * @brief Upload the unit shading normal at each shared mesh vertex, for the specular surface layers seen by cameras with flux smoothing
         *
         * @param[in] vertex_normals Three values per shared vertex [Nvertices * 3], or empty to release the buffer
         *
         * With these present, the camera hit program interpolates a shading normal across each smoothed facet for the angle-dependent terms of a surface layer, and reads the layer's own outgoing component
         * from the second component of the vertex radiation (see uploadVertexRadiationOut()), and raises the origin of a shadow ray from a facet turned away from a source onto the smooth surface they
         * describe. RadiationModel supplies them only while smoothing is enabled and there is a source or some primitive has a layer. A geometry upload (updateGeometry()) releases them, because they
         * belong to the topology of the geometry they were built from.
         */
        virtual void uploadVertexNormals(const std::vector<float> &vertex_normals) = 0;

        /**
         * @brief Get the directions of the diffuse radiation that reached each primitive with a normal map in the diffuse launches since zeroRadiationBuffers()
         *
         * @param[out] moments Flux-weighted sums of the directions the radiation came from, per [normal-map slot][face (top, then bottom)][launch band][3] (see RayTracingGeometry::normal_map_slots), or
         * empty when the last zeroRadiationBuffers() call did not ask for them to be recorded
         */
        virtual void getNormalMapMoments(std::vector<float> &moments) = 0;

        /**
         * @brief Upload the directions of the diffuse radiation reaching primitives with a normal map, averaged onto the shared vertices of camera flux smoothing
         *
         * @param[in] vertex_moments Values per [smoothing vertex][face (top, then bottom)][launch band][3] (see RadiationModel::accumulateNormalMapMomentsAtVertices()), or empty to release the buffer
         *
         * With these present, a camera hit on a smoothed primitive with a normal map interpolates the directions from the facet's vertices, as it does the outgoing radiation, instead of reading the
         * primitive's own, so that the shading of its scattered light is continuous across the facets. A geometry upload (updateGeometry()) releases them.
         */
        virtual void uploadVertexNormalMapMoments(const std::vector<float> &vertex_moments) = 0;


        /**
         * @brief Upload the outgoing radiation of each class of each primitive with a spectral texture, for one camera
         *
         * @param[in] class_flux_offset First class-flux slot of each primitive [Nprims], or UINT32_MAX for a primitive without a spectral texture; class k of
         * primitive p is slot class_flux_offset[p] + k - 1
         * @param[in] class_flux Camera-weighted outgoing radiation per [face (top, then bottom)][class-flux slot][launch band]
         *
         * Read by the camera hit program in place of radiation_out for a primitive with a spectral texture, at the class of the texel it hits, in bands where
         * the palette applies (RayTracingMaterial::palette_band_active). Empty vectors remove it, so that cameras read radiation_out for every primitive.
         */
        virtual void uploadSpectralCameraFlux(const std::vector<uint32_t> &class_flux_offset, const std::vector<float> &class_flux) = 0;

        /**
         * @brief Upload the radiation reaching and leaving the faces of primitives with a spectral texture, averaged onto the vertices of camera flux smoothing
         *
         * With camera flux smoothing, a camera hit on a primitive with a spectral texture sees the class at the hit point in what the facet's face emits, plus the
         * class's camera-weighted reflectivity and transmissivity times the radiation reaching the same and the opposite face. The radiation from the sky and other
         * surfaces and the emitted radiation are interpolated from the facet's vertices (see RadiationModel::accumulateSpectralIncidentAtVertices()); the direct
         * radiation of the sources is taken from the facet itself, as for a primitive without a spectral texture.
         *
         * @param[in] vertex_values Values per [face (top, bottom)][layer][smoothing vertex][launch band]: layer 0 is the last source slot of
         * RayTracingResults::spectral_incident (the sky and other surfaces) and layer 1 the emitted radiation. Empty for none, which clears any earlier upload.
         * @param[in] layer_count Number of layers: 2, or 0 for none
         * @param[in] camera Index of the camera about to be traced, whose camera-weighted palette values the device uses
         */
        virtual void uploadSpectralVertexIncident(const std::vector<float> &vertex_values, uint32_t layer_count, uint32_t camera) = 0;

        /**
         * @brief Zero camera scatter buffers (scatter_buff_top_cam, scatter_buff_bottom_cam)
         *
         * @param[in] launch_band_count Number of bands being launched in current iteration
         *
         * Buffers are sized [camera][primitive][launch band], so each camera accumulates the scatter weighted by
         * its own spectral response, and by launch_band_count to prevent double-counting when accumulating camera
         * scatter across multiple ray launches.
         */
        virtual void zeroCameraScatterBuffers(size_t launch_band_count) = 0;

        /**
         * @brief Upload source flux values for launched bands
         *
         * @param[in] fluxes Source flux values indexed by [source * Nbands_launch + band]
         *
         * Used to set per-band source fluxes before direct ray launch.
         */
        virtual void uploadSourceFluxes(const std::vector<float> &fluxes) = 0;

        /**
         * @brief Upload camera-weighted source flux values for specular reflection
         *
         * @param[in] fluxes_cam Camera spectral response weights indexed by [source * Nbands_launch + band]
         *
         * Uploads per-camera spectral response weights used for specular reflection in camera rendering.
         * The weights represent ∫(source_spectrum × camera_response) / ∫(source_spectrum) for each
         * source/band combination. Called before each camera render with the current camera's weights.
         */
        virtual void uploadSourceFluxesCam(const std::vector<float> &fluxes_cam) = 0;

        // ========== Diagnostics ==========

        /**
         * @brief Query and report GPU memory usage
         */
        virtual void queryGPUMemory() const = 0;

        /**
         * @brief Get the name of the backend implementation
         *
         * @return Backend name (e.g., "OptiX 6.5", "OptiX 7.7", "Vulkan")
         */
        virtual std::string getBackendName() const = 0;

        //! Whether the backend reads the per-type vertex and UUID lists (RayTracingGeometry::patches, triangles and tiles), RayTracingGeometry::object_IDs and RayTracingGeometry::solid_fractions
        /**
         * The others build their geometry from the per-primitive transformation matrices, so the lists, about 60 bytes per primitive, are not made for them.
         */
        [[nodiscard]] virtual bool needsPerTypeGeometry() const {
            return false;
        }

        //! Largest number of rays the caller should submit in one camera or pixel-label launch
        /**
         * Camera launches are split into tiles of at most this many rays (pixels x antialiasing samples). The default is the
         * 2^30-ray launch limit of OptiX 6. A backend that bounds its own launches more tightly, for instance to stay under a
         * display driver's watchdog, overrides it.
         */
        [[nodiscard]] virtual size_t maxRaysPerLaunch() const {
            return size_t(1024) * 1024 * 1024;
        }

    protected:
        /**
         * @brief Validate geometry before upload (debug builds only)
         *
         * Backend implementers MUST call this at the START of updateGeometry().
         * Catches buffer sizing errors before GPU upload, preventing crashes.
         *
         * @param geometry Geometry to validate
         * @throws helios_runtime_error if validation fails with detailed error message
         * @note Compiled out in release builds (#ifndef NDEBUG) - zero cost
         */
        void validateGeometryBeforeUpload(const RayTracingGeometry &geometry) const {
#ifndef NDEBUG
            geometry.validate();
#endif
        }

    public:
        // ========== Factory Method ==========

        /**
         * @brief Create a ray tracing backend instance
         *
         * @param[in] backend_type Backend type string:
         *   - "auto": Probe compiled-in backends at runtime in priority order
         *     (OptiX 8 → OptiX 6 → Vulkan). Throws helios_runtime_error with
         *     diagnostic instructions if no compatible GPU hardware is found.
         *   - "optix8": OptiX 8.1 (NVIDIA drivers >= 560)
         *   - "optix6" / "optix": OptiX 8.1 if available, else OptiX 6.5
         *   - "vulkan_compute": Vulkan compute shaders (AMD, Intel, Apple Silicon GPUs)
         * @return Unique pointer to backend instance (not yet initialized — caller must call initialize())
         *
         * @note For "auto" mode, probe() verifies driver/hardware availability but not full
         * initialization capability (e.g., missing device code files, insufficient VRAM). If
         * initialize() fails after a successful probe, the error propagates directly without
         * fallthrough to the next backend.
         */
        static std::unique_ptr<RayTracingBackend> create(const std::string &backend_type);
    };

    /**
     * @brief Lightweight probe to check if any compiled-in GPU backend is available
     *
     * Probes backends in priority order (OptiX 8 → OptiX 6 → Vulkan) without
     * constructing or initializing a full backend. Suitable for use in availability
     * checks where creating a full backend would be wasteful.
     *
     * Each backend's probe() caches its own result process-wide, so repeated calls
     * do not re-enter the GPU driver.
     *
     * @return true if at least one compiled-in backend's probe() succeeds
     */
    bool probeAnyGPUBackend() noexcept;

    /**
     * @brief Check whether GPU backends have been vetoed by the HELIOS_NO_GPU environment variable
     *
     * Returns true when HELIOS_NO_GPU is set to any value other than "0". Every backend's
     * probe() honors this veto, so setting the variable makes a GPU-equipped machine behave
     * exactly like one with no compatible hardware: probeAnyGPUBackend() returns false and
     * RayTracingBackend::create("auto") throws. Explicitly requesting a backend by name
     * (e.g. create("vulkan_compute")) bypasses the veto.
     *
     * The environment is read once and the result cached for the lifetime of the process.
     *
     * @return true if GPU backend probing is disabled by the environment
     */
    bool gpuBackendsDisabledByEnvironment();

    // The counterpart to the veto above - helios::requireGPUOrFail(), which turns a would-be
    // GPU test skip into a failure when HELIOS_REQUIRE_GPU is set - lives in core/global.h so
    // that every GPU-using plugin can reach it, not just the radiation backend layer.

} // namespace helios

#endif // RAYTRACING_BACKEND_H
