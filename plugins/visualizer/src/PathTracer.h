/** \file "PathTracer.h" Ray-traced rendering of Context geometry for the Visualizer plug-in (internal header).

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

#ifndef HELIOS_VISUALIZER_PATHTRACER_H
#define HELIOS_VISUALIZER_PATHTRACER_H

#include "Context.h"
#include "PathTracerFilm.h"
#include "PathTracerLightSource.h"
#include "PathTracerRayBackend.h"
#include "PathTracerMaterial.h"
#include "PathTracerScene.h"


namespace helios {

    //! Pinhole camera of the path tracer, with the conventions of the Visualizer camera
    /**
     * The image is formed as the Visualizer forms it (see Visualizer::updatePerspectiveTransformation()): the camera looks from
     * \ref position toward \ref lookat, the field of view is the angle subtended by the image height, and an image row counts down
     * from the top.
     */
    struct PathTracerCamera {
        //! Position of the camera
        vec3 position;
        //! Point the camera looks at, which lies on the optical axis
        vec3 lookat;
        //! World direction that appears up in the image. Only its component perpendicular to the viewing direction matters; it must not be parallel to it.
        vec3 up = make_vec3(0, 0, 1);
        //! Angle subtended by the image height, in degrees (0 to 180, exclusive)
        float vertical_fov_degrees = 45.f;
        //! Image width and height in pixels
        uint2 resolution = make_uint2(0, 0);
        //! Whether \ref principal_point is used; when false the optical axis passes through the centre of the image
        bool principal_point_set = false;
        //! Where the optical axis meets the image, in pixels: x is the column measured from the left edge and y the row measured from the top edge (so (width/2, height/2) is the centre)
        vec2 principal_point = make_vec2(0, 0);
        //! Diameter of the lens aperture, in the units of the scene; 0 (the default) is a pinhole, with everything in focus
        float aperture_diameter = 0.f;
        //! Distance along the viewing direction to the plane in focus, in the units of the scene (used when \ref aperture_diameter is positive)
        float focus_distance = 1.f;
    };

    //! Per-pixel result of tracing the first surface seen through each pixel
    /**
     * Each vector is row-major with row 0 at the top of the image, as an image saved by the Visualizer.
     */
    struct PathTracerFirstHit {
        //! Linear (not sRGB-encoded) color of the surface seen in each pixel; black where none is seen
        std::vector<RGBcolor> albedo;
        //! UUID of the Context primitive seen in each pixel plus one, or 0 where none is seen (the convention of Visualizer::getPixelUUIDs())
        std::vector<uint> pixel_UUIDs;
        //! Distance from the camera to the surface seen in each pixel, measured along the viewing direction (the convention of Visualizer::getDepthImage()), or -1 where none is seen
        std::vector<float> depth;
        //! Unit shading normal (with the normal map, if any) of the surface seen in each pixel, on the side facing the camera; zero where none is seen
        std::vector<vec3> normal;
    };

    //! Environment light of the path tracer: radiance, sampling and sampling density by direction
    /**
     * The integrator uses only this interface, so that a uniform environment and a sky map are interchangeable.
     *
     * A map is equirectangular: row 0 is the zenith (+z) and the last row the nadir, rows evenly spaced in polar angle, and column c
     * covers azimuths from 2 pi c / width to 2 pi (c+1) / width, the azimuth being measured from +x toward +y. Radiance is
     * interpolated bilinearly between texel centres, except across the horizon when the number of rows is even: a direction above it
     * uses only the rows above, and one below only the rows below, since a sky map changes abruptly there. Directions are sampled texel by texel in proportion to each texel's luminance
     * times its solid angle (with a small floor so that no direction is impossible), and uniformly in solid angle within a texel.
     */
    class PathTracerEnvironment {
    public:
        //! An environment of the same radiance in every direction
        explicit PathTracerEnvironment(const vec3 &uniform_radiance = make_vec3(0, 0, 0));

        //! An environment given by an equirectangular map
        /**
         * \param[in] width Number of columns (azimuth), at least 2.
         * \param[in] height Number of rows (polar angle), at least 2.
         * \param[in] radiance Linear radiance of each texel as (r, g, b) in (x, y, z), row-major with row 0 at the zenith; width * height values, finite and not negative.
         */
        PathTracerEnvironment(uint width, uint height, std::vector<vec3> radiance);

        //! Radiance arriving from a direction (unit vector pointing away from the scene)
        [[nodiscard]] vec3 radiance(const vec3 &direction) const;

        //! Sample a direction from two uniform random numbers in [0,1), returning it with its density per steradian
        [[nodiscard]] vec3 sample(float u1, float u2, float &pdf) const;

        //! Density per steradian with which \ref sample() produces a direction
        [[nodiscard]] float pdf(const vec3 &direction) const;

        //! Luminance of the irradiance the environment would give an unobstructed horizontal surface facing up, zero when it gives no light and is then not sampled
        [[nodiscard]] float samplingWeight() const;

        //! Radiance just above the horizon at the azimuth of a direction: for a map, its last row of texels wholly above the horizon, interpolated in azimuth
        [[nodiscard]] vec3 horizonRadiance(const vec3 &direction) const;

        //! \name The environment's tables, for a GPU backend, which samples and interpolates the same values
        //!@{
        //! True for a map, false for a uniform environment
        [[nodiscard]] bool isMap() const {
            return is_map;
        }
        //! Radiance of a uniform environment
        [[nodiscard]] vec3 uniformRadiance() const {
            return uniform_radiance;
        }
        //! Columns of a map
        [[nodiscard]] uint mapWidth() const {
            return width;
        }
        //! Rows of a map
        [[nodiscard]] uint mapHeight() const {
            return height;
        }
        //! Texels of a map, row-major from the zenith
        [[nodiscard]] const std::vector<vec3> &mapTexels() const {
            return texels;
        }
        //! Cumulative sampling probability of the rows (height + 1 values)
        [[nodiscard]] const std::vector<float> &rowCDF() const {
            return row_cdf;
        }
        //! Cumulative sampling probability of the columns within each row (height * (width + 1) values)
        [[nodiscard]] const std::vector<float> &columnCDF() const {
            return column_cdf;
        }
        //! Probability of sampling each texel, row-major
        [[nodiscard]] const std::vector<float> &texelProbabilities() const {
            return texel_probability;
        }
        //!@}

    private:
        bool is_map = false;
        vec3 uniform_radiance;
        uint width = 0;
        uint height = 0;
        std::vector<vec3> texels;
        //! Cumulative sampling probability of the rows (height + 1 values, from 0 to 1)
        std::vector<float> row_cdf;
        //! Cumulative sampling probability of the columns within each row (height * (width + 1) values, each row from 0 to 1)
        std::vector<float> column_cdf;
        //! Probability of sampling each texel, row-major
        std::vector<float> texel_probability;
        float horizontal_irradiance_luminance = 0.f;

        //! Row and column of the texel containing a direction
        void texelOf(const vec3 &direction, uint &row, uint &column) const;
        //! Solid angle of a texel of a row
        [[nodiscard]] float texelSolidAngle(uint row) const;
    };

    //! Light reaching the scene: an environment (sky) surrounding it, optionally the sun as a small disc, and light sources placed in the scene
    struct PathTracerLighting {
        //! Radiance of the environment, the same from every direction, as linear (r, g, b) in (x, y, z); not limited to [0,1]. Camera rays that leave the scene see it. Not used when \ref sky_map is set.
        vec3 sky_radiance = make_vec3(0, 0, 0);
        //! Environment map to use instead of \ref sky_radiance, or null
        std::shared_ptr<const PathTracerEnvironment> sky_map;
        //! Whether the sun lights the scene
        bool sun_enabled = false;
        //! Direction toward the sun (need not be unit length)
        vec3 sun_direction = make_vec3(0, 0, 1);
        //! Angular diameter of the sun disc in degrees (0 to 180, exclusive)
        float sun_angular_diameter_degrees = 0.545f;
        //! Irradiance from the sun on a surface facing it, as linear (r, g, b) in (x, y, z); the disc's radiance is this divided by pi sin^2 of its half-angle
        vec3 sun_irradiance = make_vec3(0, 0, 0);
        //! Whether camera rays that leave the scene see the sun disc (as in a sky texture) or only the environment (as for a sun lamp)
        bool sun_visible_to_camera = false;
        //! Whether camera rays that leave the scene below the horizon see, instead of the environment itself, the radiance just above the horizon at their azimuth blended into the environment with weight f, all faded by f^3, where f = 1 + 2.5 z for
        //! a direction of vertical component z (black below z = -0.4). The view then continues the horizon without a seam and darkens downward. Light reaching surfaces is not affected.
        bool fade_below_horizon_for_camera = false;
        //! Light sources in the scene. Camera rays see each as a shape of its radiance, from the side it emits to.
        std::vector<PathTracerLightSource> light_sources;
    };

    //! How light paths are estimated at each surface they meet
    enum class PathTracerSampling {
        //! Combine sampling the lights and sampling the surface's reflection with multiple importance sampling (the normal mode)
        MULTIPLE_IMPORTANCE,
        //! Direct light only from sampling the lights; a reflected ray that leaves the scene adds nothing (for testing)
        LIGHT_ONLY,
        //! Direct light only from reflected rays that leave the scene; the lights are not sampled (for testing)
        REFLECTION_ONLY
    };

    //! Settings of a radiance render
    struct PathTracerRenderSettings {
        //! Paths traced through each pixel
        uint samples_per_pixel = 16;
        //! Number of times a path may reflect after the first surface it meets; 0 gives direct lighting only
        uint max_bounces = 8;
        //! Seed of the random sequence; the same seed, scene and settings give the same image
        uint seed = 0;
        //! How light is estimated at each surface
        PathTracerSampling sampling = PathTracerSampling::MULTIPLE_IMPORTANCE;
        //! Distribution of the samples over and around each pixel (uniform over the pixel by default)
        PathTracerPixelFilterType pixel_filter = PathTracerPixelFilterType::BOX;
        //! Half-width in pixels of the Blackman-Harris filter's support
        float filter_width = 1.5f;
    };

    //! Per-pixel sums of a radiance render, kept apart for denoising
    /**
     * The samples of a pixel whose camera ray met a surface and those whose ray left the scene are accumulated separately: the second see
     * the sky (and the sun disc) without noise, so only the first need denoising, and the two are recombined by coverage. Guides (albedo,
     * shading normal, depth) are averaged over the surface samples, so that they follow the pixel filter and the lens as the radiance does.
     * Each vector has one entry per pixel, row-major with row 0 at the top.
     */
    struct PathTracerFeatures {
        //! Number of samples of each pixel
        uint samples_per_pixel = 0;
        //! Number of samples whose camera ray met a surface
        std::vector<uint> surface_samples;
        //! Mean radiance of those samples, (r, g, b) in (x, y, z)
        std::vector<vec3> surface;
        //! The part of \ref surface that is sunlight reflected or transmitted straight to the camera by the surface the camera ray met, as estimated by sampling the sun disc (its share of the multiple-importance-sampled estimate; the share found by
        //! sampling the surface's scattering is in the rest of \ref surface)
        std::vector<vec3> direct_sun;
        //! Mean radiance of the samples whose camera ray left the scene or met a light source first
        std::vector<vec3> sky;
        //! Mean linear albedo, unit-normalized shading normal facing the camera (or zero) and depth along the view of the surface samples
        std::vector<vec3> albedo, normal;
        std::vector<float> depth;
        //! Sum and sum of squares over the surface samples of the luminance of each sample's radiance less its direct sunlight, divided by its albedo (floored at \ref PATH_TRACER_ALBEDO_FLOOR per channel)
        std::vector<double> demodulated_luminance_sum, demodulated_luminance_square_sum;

        //! Radiance of each pixel: the coverage-weighted mean of surface and sky radiance
        [[nodiscard]] std::vector<vec3> radiance() const;
    };

    //! Lowest albedo per channel by which surface radiance is divided before denoising and multiplied afterward, so that black texels do not divide by zero
    constexpr float PATH_TRACER_ALBEDO_FLOOR = 0.01f;

    //! The sun as the integrator sees it: a cone of uniform radiance about a direction (every backend sets it up from the lighting with this)
    struct PathTracerSunDisc {
        bool enabled = false;
        vec3 direction;
        vec3 tangent, bitangent;
        //! Half-angle of the disc in radians. The real sun's half-angle is 0.0048 rad, for which 1 - cos is 1.1e-5: computed as such in single
        //! precision it would be off by a few tenths of a percent, so it is kept as 2 sin^2(a/2), and directions are tested against the disc
        //! through their sine.
        float half_angle = 0.f;
        float one_minus_cos_half_angle = 0.f;
        float sin_half_angle_squared = 0.f;
        float cos_half_angle = 1.f;
        float solid_angle = 0.f;
        vec3 radiance;
        //! Luminance of the sun's irradiance, zero when it gives no light and is then not sampled
        float sampling_weight = 0.f;

        //! Set up the sun of the lighting
        /**
         * \note An error is raised for a sun direction that is zero or not finite, an angular diameter outside (0, 180) degrees, or an irradiance that is not finite and non-negative.
         */
        explicit PathTracerSunDisc(const PathTracerLighting &lighting);

        //! Whether a unit direction lies in the disc
        [[nodiscard]] bool contains(const vec3 &unit_direction) const;

        //! Direction uniform in solid angle within the disc
        [[nodiscard]] vec3 sample(float u1, float u2) const;
    };

    //! Per-pixel sums of the samples of a radiance render, and the radiance and features they give (every backend accumulates with this)
    /**
     * Sums are kept in double precision and each pixel's samples are added in sample order, one at a time (\ref addSample()) or as the sums
     * of consecutive samples that a device added up in single precision (\ref addSampleSums()), so that the result does not depend on how
     * the pixels are divided between threads or dispatches.
     */
    class PathTracerAccumulator {
    public:
        //! \param[in] pixel_count Number of pixels. \param[in] keep_features Whether to keep the sums the features need.
        PathTracerAccumulator(size_t pixel_count, bool keep_features);

        //! Add one sample of a pixel (each pixel's samples in sample order; different pixels may be added from different threads)
        /**
         * \param[in] pixel Pixel index.
         * \param[in] hit Whether the camera ray met a surface.
         * \param[in] surface Radiance of the sample when it met a surface.
         * \param[in] sky Radiance of the sample when it left the scene.
         * \param[in] sun Direct sunlight of the surface met (features only).
         * \param[in] albedo Albedo of the surface met (features only).
         * \param[in] normal Shading normal facing the camera of the surface met (features only).
         * \param[in] depth Depth along the view of the surface met (features only).
         * \return False if the sample's radiance is not finite (it is added nonetheless; the caller raises the error).
         */
        bool addSample(size_t pixel, bool hit, const vec3 &surface, const vec3 &sky, const vec3 &sun, const vec3 &albedo, const vec3 &normal, float depth);

        //! Add the sums of consecutive samples of a pixel, as a device adds them up before the host reads them (each pixel's sums in sample
        //! order; different pixels may be added from different threads)
        /**
         * The sums are of the quantities \ref addSample() takes, each sample adding zeros where it does not count: to the surface's sums if it
         * left the scene, to the sky's if it met a surface. The demodulated luminance (see \ref addSample()) is summed as its offset from a
         * reference, the luminance of the first of these samples that met a surface, so that single precision keeps the spread of a pixel
         * with little noise: the sum of the luminances is hits x reference + offset_sum, and the sum of their squares follows likewise.
         * \param[in] pixel Pixel index.
         * \param[in] hits Number of the samples that met a surface.
         * \param[in] surface_sum Sum of the radiance of the samples that met a surface.
         * \param[in] sky_sum Sum of the radiance of the samples that left the scene.
         * \param[in] sun_sum Sum of the direct sunlight of the surfaces met (features only).
         * \param[in] albedo_sum Sum of the albedo of the surfaces met (features only).
         * \param[in] normal_sum Sum of the shading normals of the surfaces met (features only).
         * \param[in] summed_depth Sum of the depths of the surfaces met (features only).
         * \param[in] luminance_reference Demodulated luminance of the first sample that met a surface (features only).
         * \param[in] luminance_offset_sum Sum over the samples that met a surface of the demodulated luminance less the reference (features only).
         * \param[in] luminance_offset_square_sum Sum of the squares of those offsets (features only).
         * \return False if a radiance sum is not finite (the sums are added nonetheless; the caller raises the error).
         */
        bool addSampleSums(size_t pixel, uint hits, const vec3 &surface_sum, const vec3 &sky_sum, const vec3 &sun_sum, const vec3 &albedo_sum, const vec3 &normal_sum, float summed_depth, float luminance_reference, float luminance_offset_sum,
                           float luminance_offset_square_sum);

        //! The mean radiance of each pixel over \p samples_per_pixel samples, and the features if kept and asked for
        void finish(uint samples_per_pixel, std::vector<vec3> &radiance, PathTracerFeatures *features) const;

    private:
        size_t pixel_count;
        bool keep_features;
        std::vector<double> surface_r, surface_g, surface_b, sky_r, sky_g, sky_b;
        std::vector<uint> hit_samples;
        std::vector<double> albedo_r, albedo_g, albedo_b, normal_x, normal_y, normal_z, depth_sum, sun_r, sun_g, sun_b, luminance_sum, luminance_square_sum;
    };

    //! Device a path-traced render runs on
    enum class PathTracerDevice {
        //! The best device available: a usable Vulkan GPU, otherwise the CPU
        AUTO,
        //! The CPU
        CPU,
        //! A GPU through Vulkan compute
        VULKAN
    };

    //! How a GPU backend finds the surfaces rays meet (the CPU backend has one way)
    enum class PathTracerTraversal {
        //! With the GPU's ray-tracing hardware where it can be used, otherwise in software
        AUTO,
        //! In software, through a bounding volume hierarchy built on the host: every GPU
        SOFTWARE,
        //! With the GPU's ray-tracing hardware (an error is raised, giving the reason, where it cannot be used)
        HARDWARE
    };

    //! A device that renders the path tracer's images: every backend renders the same scene data with the same model
    /**
     * A backend is given the scene (\ref setSceneData()) and renders from a camera. Backends are made by \ref create(); the CPU backend
     * (\ref PathTracer) is the reference implementation that the others are tested against.
     */
    class PathTracerBackend {
    public:
        virtual ~PathTracerBackend() = default;

        //! Name of the backend, as reported to the user (for example "cpu")
        [[nodiscard]] virtual std::string name() const = 0;

        //! Set the scene to render
        /**
         * The backend keeps the data and rebuilds its acceleration structure only when the scene's geometry generation differs from that
         * of the structure it holds.
         * \param[in] scene Scene data from a \ref PathTracerSceneBuilder, not null.
         */
        virtual void setSceneData(std::shared_ptr<const PathTracerSceneData> scene) = 0;

        //! Trace one ray through the centre of each pixel and report the first surface it meets
        /**
         * \param[in] camera Camera to render from.
         * \param[out] result Albedo, primitive and depth of each pixel.
         */
        virtual void renderFirstHit(const PathTracerCamera &camera, PathTracerFirstHit &result) = 0;

        //! Render the radiance reaching the camera through each pixel by path tracing
        /**
         * \param[in] camera Camera to render from.
         * \param[in] lighting Environment and sun.
         * \param[in] settings Sample count, bounce limit, seed and sampling mode.
         * \param[out] radiance Linear radiance of each pixel as (r, g, b) in (x, y, z), row-major with row 0 at the top.
         * \param[out] features If not null, the surface and sky parts of each pixel's radiance with the guides for denoising (see \ref PathTracerFeatures).
         */
        virtual void renderRadiance(const PathTracerCamera &camera, const PathTracerLighting &lighting, const PathTracerRenderSettings &settings, std::vector<vec3> &radiance, PathTracerFeatures *features = nullptr) = 0;

        //! Make a backend for a device
        /**
         * \param[in] context Context holding the scene's primitives, which must outlive the backend.
         * \param[in] device Device to render on. AUTO gives a usable Vulkan GPU, otherwise the CPU.
         * \param[in] traversal How a GPU backend traces rays (ignored by the CPU backend).
         * \return The backend.
         * \note Asking for a device whose backend is not available, or for hardware traversal on a GPU that cannot do it, raises an error.
         */
        [[nodiscard]] static std::unique_ptr<PathTracerBackend> create(Context *context, PathTracerDevice device, PathTracerTraversal traversal = PathTracerTraversal::AUTO);
    };

    //! The CPU backend: a ray tracer of the Context primitives the Visualizer draws
    /**
     * The tracer knows nothing about the Visualizer: it is given the scene to trace (\ref setScene()) and a camera, so it can be used and
     * tested without an OpenGL context. It shades every hit itself and asks a ray-tracing backend (\ref PathTracerRayBackend) only where
     * rays meet the scene; by default that is the BVH of the collision detection plug-in on the CPU, whose texture transparency is that of
     * the Context (a texel is opaque when its 8-bit alpha is at least 250).
     *
     * A tracer kept from one render to the next keeps its acceleration structure, rebuilding it only when the scene's geometry generation
     * changes (see \ref PathTracerSceneBuilder::build()).
     */
    class PathTracer : public PathTracerBackend {
    public:
        //! Create a tracer for primitives of a Context, tracing rays with the collision detection plug-in on the CPU
        /**
         * \param[in] context Context holding the geometry, which must outlive the tracer.
         */
        explicit PathTracer(Context *context);

        //! Create a tracer for primitives of a Context, tracing rays with the given ray backend
        /**
         * \param[in] context Context holding the geometry, which must outlive the tracer.
         * \param[in] ray_backend Ray-tracing backend over the same Context, not null.
         */
        PathTracer(Context *context, std::unique_ptr<PathTracerRayBackend> ray_backend);

        ~PathTracer() override;

        PathTracer(const PathTracer &) = delete;
        PathTracer &operator=(const PathTracer &) = delete;

        [[nodiscard]] std::string name() const override;

        void setSceneData(std::shared_ptr<const PathTracerSceneData> scene) override;

        //! Set the primitives to trace and how each appears
        /**
         * Builds the scene data with a builder the tracer keeps (\ref PathTracerSceneBuilder::build()) and sets it, so the acceleration
         * structure is rebuilt only when the primitives listed differ from the last call's or one of them changed in the Context since.
         * Primitives not listed are invisible to the tracer.
         * \param[in] primitives Each Context primitive to trace, listed once, with its appearance.
         * \note An error is raised if a UUID does not exist in the Context, is listed twice, is a voxel colored by a texture or with a
         * normal map (not supported), or is a triangle with a normal map but no texture (u,v) coordinates. A primitive's normal or bump map
         * is that of its Context material, used unless \ref PathTracerPrimitive::use_normal_map is false.
         */
        void setScene(const std::vector<PathTracerPrimitive> &primitives);

        //! Number of primitives in the scene given to \ref setScene()
        [[nodiscard]] size_t getScenePrimitiveCount() const;

        //! Trace one ray through the centre of each pixel and report the first surface it meets
        /**
         * \param[in] camera Camera to render from.
         * \param[out] result Albedo, primitive and depth of each pixel.
         * \note Unlike the Visualizer, which clips geometry nearer than its near plane, the tracer sees geometry at any distance in front of the camera.
         */
        void renderFirstHit(const PathTracerCamera &camera, PathTracerFirstHit &result) override;

        //! Render the radiance reaching the camera through each pixel by path tracing
        /**
         * Surfaces scatter light as their material says (see \ref PathTracerMaterial), the same on both faces. Each pixel averages \ref PathTracerRenderSettings::samples_per_pixel
         * paths through points spread uniformly over the pixel. Paths are cut short at random once they are three bounces deep (Russian roulette),
         * which does not bias the result. The result is deterministic: the same scene, camera, lighting and settings give the same image on any number of threads.
         * \param[in] camera Camera to render from.
         * \param[in] lighting Environment and sun.
         * \param[in] settings Sample count, bounce limit, seed and sampling mode.
         * \param[out] radiance Linear radiance of each pixel as (r, g, b) in (x, y, z), not limited to [0,1], row-major with row 0 at the top.
         * \param[out] features If not null, the surface and sky parts of each pixel's radiance with the guides for denoising (see \ref PathTracerFeatures); radiance equals features->radiance().
         * \note The sun disc is drawn where the camera sees the sky only if \ref PathTracerLighting::sun_visible_to_camera is set; otherwise it lights the scene only.
         */
        void renderRadiance(const PathTracerCamera &camera, const PathTracerLighting &lighting, const PathTracerRenderSettings &settings, std::vector<vec3> &radiance, PathTracerFeatures *features = nullptr) override;

        //! Validate a camera and compute its basis; raises an error naming what is wrong (every backend validates cameras with it)
        static void cameraBasis(const PathTracerCamera &camera, vec3 &forward, vec3 &right, vec3 &up);

        //! Direction of the ray through a point of the image plane, in continuous pixel coordinates ((0,0) is the top-left corner), scaled so that its component along the viewing direction is 1
        /**
         * A GPU backend computes the same expression in its shaders (see shaders/common/camera.glsl).
         */
        [[nodiscard]] static vec3 cameraRayDirection(const PathTracerCamera &camera, const vec3 &forward, const vec3 &right, const vec3 &up, float column, float row);

    private:
        //! Vertex k of a primitive of the scene
        [[nodiscard]] vec3 sceneVertex(const PathTracerSceneRecord &record, uint32_t k) const;

        //! Texture (u,v) of vertex k of a primitive of the scene
        [[nodiscard]] vec2 sceneUV(const PathTracerSceneRecord &record, uint32_t k) const;

        //! Texture (u,v) at a point on a patch or triangle, mapped as the collision detection transparency test maps it
        [[nodiscard]] vec2 surfaceUV(const PathTracerSceneRecord &record, const vec3 &point) const;

        //! Linear color of a primitive at a point on it
        [[nodiscard]] RGBcolor surfaceAlbedo(const PathTracerSceneRecord &record, const vec3 &point) const;

        //! Normal k of the three vertex normals of a triangle of the scene that has them (PathTracerSceneRecord::vertex_normal_offset is not -1)
        [[nodiscard]] vec3 sceneVertexNormal(const PathTracerSceneRecord &record, uint32_t k) const;

        //! Barycentric coordinates of a point in the plane of a triangle: point = v0 + beta (v1 - v0) + gamma (v2 - v0)
        /**
         * \return False, leaving beta and gamma unset, for a triangle without area.
         */
        [[nodiscard]] static bool triangleBarycentrics(const vec3 &v0, const vec3 &v1, const vec3 &v2, const vec3 &point, float &beta, float &gamma);

        //! Unit normal of the smooth surface a primitive stands for at a point on it, on the side of its facet normal: its vertex normals interpolated to the point, or the facet normal if it has none
        [[nodiscard]] vec3 surfaceSmoothNormal(const PathTracerSceneRecord &record, const vec3 &point) const;

        //! Shading normal of a primitive at a point on it: its smooth normal there (\ref surfaceSmoothNormal()), tilted by the normal map, if any
        [[nodiscard]] vec3 surfaceShadingNormal(const PathTracerSceneRecord &record, const vec3 &point, const vec3 &smooth_normal) const;

        //! Displacement from a point on a triangle with vertex normals to the smooth surface the triangle stands for, on the side of one of its faces
        /**
         * After Hanika (2021), "Hacking the shadow terminator" (Ray Tracing Gems II): the point is moved onto the plane through each vertex
         * perpendicular to that vertex's normal, where it lies below that plane, and the three moves are blended by the point's barycentric
         * coordinates. A ray that leaves a convex smooth surface for a direction below the flat triangle starts from there, so that it clears
         * the triangle and its neighbours as it would the surface. Zero where the surface is not convex toward that face, for a primitive
         * without vertex normals, and for a triangle too small for its barycentric coordinates to be told.
         * \param[in] record A patch or triangle of the scene.
         * \param[in] point Point on it.
         * \param[in] front Its facet normal on the side of the face to lift from.
         * \return The displacement, which never points behind that face.
         */
        [[nodiscard]] vec3 surfaceLift(const PathTracerSceneRecord &record, const vec3 &point, const vec3 &front) const;

        Context *context;
        std::unique_ptr<PathTracerRayBackend> ray_backend;
        //! Builder used by setScene(const std::vector<PathTracerPrimitive> &); made on first use
        std::unique_ptr<PathTracerSceneBuilder> scene_builder;
        //! The scene being rendered (null before the first setScene())
        std::shared_ptr<const PathTracerSceneData> scene;
        //! The scene's materials, as the shading code takes them
        std::vector<PathTracerMaterial> scene_materials;
        //! Index into scene->records of each UUID plus one, or 0 for a primitive not in the scene; indexed by UUID
        std::vector<uint> record_of_UUID;
        //! Whether the ray backend holds a structure built over the scene's primitives
        bool backend_built = false;
        //! Geometry generation of the scene the ray backend's structure was built for
        uint64_t built_generation = 0;
    };

    //! sRGB decoding of one color component in [0,1] (IEC 61966-2-1), as the Visualizer's shaders apply it
    [[nodiscard]] float srgbToLinear(float encoded);

    //! sRGB encoding of one linear color component, clamped to [0,1] (IEC 61966-2-1)
    [[nodiscard]] float linearToSrgb(float linear);

    //! Uniform random number in [0,1) for one dimension of one sample of one pixel, the same on every platform and thread
    /**
     * The path tracer draws every random number from this function, keyed by what the number is for rather than by the order in which
     * numbers are drawn, so a render does not depend on how the work is divided among threads. The numbers are scrambled Sobol points
     * rather than independent: dimensions 2k and 2k + 1 of a pixel's samples form a stratified pair (the first 2^m samples fall one in each
     * of 2^m equal cells of the unit square, in every elementary subdivision), which spreads the samples of a pixel evenly over its area,
     * the sun disc and the other random choices of a path, while different pairs and different pixels are independent.
     * \param[in] seed Seed of the render.
     * \param[in] pixel Index of the pixel (row * width + column).
     * \param[in] sample Index of the sample within the pixel.
     * \param[in] dimension Which random number of the sample's path.
     */
    [[nodiscard]] float pathTracerRandom(uint seed, uint pixel, uint sample, uint dimension);

    //! Both random numbers of a pair of dimensions, first_dimension and first_dimension + 1, computed together
    /**
     * Gives exactly what two calls of \ref pathTracerRandom() give, for about half the work, since the two dimensions of a pair share their
     * scrambling key and shuffled sample index.
     * \param[in] seed Seed of the render.
     * \param[in] pixel Index of the pixel (row * width + column).
     * \param[in] sample Index of the sample within the pixel.
     * \param[in] first_dimension First dimension of the pair; must be even.
     * \return The two numbers, the first dimension's in x.
     */
    [[nodiscard]] vec2 pathTracerRandomPair(uint seed, uint pixel, uint sample, uint first_dimension);

} // namespace helios

#endif
