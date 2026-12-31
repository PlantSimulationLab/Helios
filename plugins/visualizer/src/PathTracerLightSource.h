/** \file "PathTracerLightSource.h" Light sources of a finite size in the path tracer of the Visualizer plug-in (internal header).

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

#ifndef HELIOS_VISUALIZER_PATHTRACERLIGHTSOURCE_H
#define HELIOS_VISUALIZER_PATHTRACERLIGHTSOURCE_H

#include "Context.h"

namespace helios {

    //! A sphere, rectangle or disk that gives off light
    /**
     * Its surface has the same radiance in every direction it emits to: a sphere from all of its outside, a rectangle or disk from the
     * side its normal points to only. A light source is not geometry. It blocks no light, neither the sun's nor another source's, and only
     * a camera ray stops at one.
     */
    struct PathTracerLightSource {
        //! The values are those of Visualizer::LightSourceType, and the ones light_source.glsl reads
        enum Shape : uint32_t { SPHERE = 0, RECTANGLE = 1, DISK = 2 };
        Shape shape = SPHERE;
        //! Center
        vec3 position;
        //! Unit vectors along the sides of a rectangle, or two perpendicular radii of a disk. They emit toward cross(axis_x, axis_y). Not used for a sphere.
        vec3 axis_x = make_vec3(1, 0, 0), axis_y = make_vec3(0, 1, 0);
        //! Half the length of each side of a rectangle; the radius of a sphere or disk, in both
        float half_x = 0.f, half_y = 0.f;
        //! Light leaving each unit area of the surface, as linear (r, g, b) in (x, y, z), in the units of PathTracerLighting::sun_irradiance: a surface that sees nothing but the source receives this much
        vec3 exitance = make_vec3(0, 0, 0);
    };

    //! The light sources of a render as the integrator uses them (every backend sets them up with this)
    /**
     * At each surface point one source is chosen at random, more often the more light it could give there, and one point on it. Shadow rays
     * thus cost the same however many sources there are.
     */
    class PathTracerLightSet {
    public:
        //! A source with what is derived from it
        struct Light {
            PathTracerLightSource source;
            //! Unit vector a rectangle or disk emits along
            vec3 normal;
            float area = 0.f;
            vec3 radiance;
            //! Luminance of the exitance
            float strength = 0.f;
        };

        //! Set up the sources that give light
        /**
         * \note An error is raised for a source whose position, axes or exitance is not finite, whose size is not positive, whose axes are not perpendicular unit vectors, or whose exitance is negative.
         */
        explicit PathTracerLightSet(const std::vector<PathTracerLightSource> &sources);

        [[nodiscard]] bool empty() const {
            return light_list.empty();
        }
        //! The sources that give light, in the order given
        [[nodiscard]] const std::vector<Light> &lights() const {
            return light_list;
        }

        //! Sample a direction from a point toward a source
        /**
         * \param[in] point Point to be lit.
         * \param[in] u_choice Uniform random number in [0,1) that chooses the source.
         * \param[in] u1,u2 Uniform random numbers in [0,1) that choose the point on it.
         * \param[out] direction Unit vector toward the point on the source.
         * \param[out] distance Distance to it.
         * \param[out] pdf Density of the direction per steradian, times the probability of choosing the source.
         * \param[out] radiance Radiance arriving from there if nothing is in between.
         * \return False if no source gives light at the point.
         */
        bool sample(const vec3 &point, float u_choice, float u1, float u2, vec3 &direction, float &distance, float &pdf, vec3 &radiance) const;

        //! Density with which \ref sample() gives a direction that meets source \p index at \p distance, the probability of choosing the source included
        /**
         * \param[in] total Sum of \ref reach() over the sources.
         */
        [[nodiscard]] float pdf(size_t index, const vec3 &point, const vec3 &direction, float distance, float total) const;

        //! Whether a ray (unit direction) meets the emitting side of source \p index, and how far away
        [[nodiscard]] bool intersect(size_t index, const vec3 &origin, const vec3 &direction, float &distance) const;

        //! About how much light a source could give at a point (the luminance of its exitance times the share of the view it takes up from its nearest point); zero only where it gives none
        [[nodiscard]] float reach(size_t index, const vec3 &point) const;

        //! Sum of \ref reach() over the sources
        [[nodiscard]] float totalReach(const vec3 &point) const;

    private:
        std::vector<Light> light_list;
    };

} // namespace helios

#endif
