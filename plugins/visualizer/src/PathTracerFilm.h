/** \file "PathTracerFilm.h" View transforms and pixel filters of the Visualizer's path tracer (internal header).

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

#ifndef HELIOS_VISUALIZER_PATHTRACERFILM_H
#define HELIOS_VISUALIZER_PATHTRACERFILM_H

#include "Context.h"

namespace helios {

    //! How linear radiance becomes a displayed color
    enum class PathTracerViewTransform {
        //! Exposure, then clip to [0,1] and sRGB-encode: colors below 1 are exact, brighter ones clip
        STANDARD,
        //! An approximation of Blender's "AgX" view: highlights roll off toward white over about 6.5 stops above middle grey, and very bright saturated colors desaturate
        AGX
    };

    //! Displayed (sRGB-encoded) color of a linear Rec. 709 radiance
    /**
     * \param[in] linear Linear Rec. 709 color as (r, g, b) in (x, y, z), not limited to [0,1].
     * \param[in] transform View transform.
     * \param[in] exposure_stops Exposure in stops applied before the transform (each stop doubles the radiance).
     * \return sRGB-encoded color, each component in [0,1].
     * \note The AgX transform is fitted to Blender 4.0's AgX view (look "None", display sRGB), measured on 42,401 colors: grey is matched to
     * about 0.0006 and colors to an RMS of 0.005 (display values on a 0 to 1 scale), up to 0.09 for the most saturated.
     */
    [[nodiscard]] vec3 pathTracerDisplayColor(const vec3 &linear, PathTracerViewTransform transform, float exposure_stops);

    //! Shape of the weighting of samples over a pixel and its neighbourhood
    enum class PathTracerPixelFilterType {
        //! Uniform over the pixel
        BOX,
        //! Blackman-Harris window over plus or minus the filter width (in pixels) around the pixel centre, in each axis, as Cycles' default filter
        BLACKMAN_HARRIS
    };

    //! Sampler of positions in and around a pixel distributed as a pixel filter
    /**
     * Samples are drawn in proportion to the filter (filter importance sampling), so every sample carries the same weight and a pixel is the
     * plain mean of its samples. The filter is separable: each axis is drawn independently.
     */
    class PathTracerPixelFilter {
    public:
        //! Set up a filter
        /**
         * \param[in] type Filter shape.
         * \param[in] width For the Blackman-Harris filter, the half-width of its support in pixels (Cycles' "filter width"; 1.5 by default there); ignored for the box filter.
         * \note Raises an error for a width that is not positive and finite.
         */
        PathTracerPixelFilter(PathTracerPixelFilterType type, float width);

        //! Offset in pixels from the pixel centre along one axis, from a uniform random number in [0,1)
        [[nodiscard]] float sampleOffset(float u) const;

        //! The filter's shape
        [[nodiscard]] PathTracerPixelFilterType filterType() const {
            return type;
        }

        //! Offsets at evenly spaced values of the cumulative distribution, between which sampleOffset() interpolates (empty for the box filter); for a GPU backend, which samples the same table
        [[nodiscard]] const std::vector<float> &inverseCDF() const {
            return inverse_cdf;
        }

    private:
        PathTracerPixelFilterType type;
        //! Offsets at evenly spaced values of the cumulative distribution (Blackman-Harris only)
        std::vector<float> inverse_cdf;
    };

} // namespace helios

#endif
