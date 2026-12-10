/** \file "PathTracerDenoiser.h" Denoiser of the Visualizer's path tracer (internal header).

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

#ifndef HELIOS_VISUALIZER_PATHTRACERDENOISER_H
#define HELIOS_VISUALIZER_PATHTRACERDENOISER_H

#include "PathTracer.h"

namespace helios {

    //! Largest number of filter passes of the denoiser
    constexpr uint PATH_TRACER_DENOISE_MAX_PASSES = 10;

    //! Settings of the denoiser
    struct PathTracerDenoiseSettings {
        //! Number of filter passes, at most \ref PATH_TRACER_DENOISE_MAX_PASSES; each doubles the spacing of the taps (1, 2, 4, ... pixels), so 5 passes reach about 32 pixels. 0 leaves the image as it is.
        uint passes = 5;
        //! Strength of the luminance edge stop: neighbours whose luminance differs by more than about this many standard deviations of the noise of the two pixels are given little weight. Infinite turns the stop off.
        float sigma_luminance = 4.f;
        //! Exponent of the cosine between shading normals in the normal edge stop; 0 turns it off
        float normal_exponent = 128.f;
        //! Strength of the depth edge stop, in units of the depth change expected from the local depth gradient; infinite turns it off
        float sigma_depth = 1.f;
    };

    //! Denoise the surface part of a render in place
    /**
     * An edge-avoiding a-trous wavelet filter (Dammertz et al. 2010, "Edge-avoiding A-Trous wavelet transform for fast global illumination
     * filtering", HPG) on the surface radiance less its direct sunlight, divided by the albedo, guided by the shading normal and depth and
     * stopped at luminance edges by the noise of the two pixels compared, estimated from their samples and carried through the passes as in
     * Schied et al. (2017, "Spatiotemporal variance-guided filtering", HPG). Direct sunlight (\ref PathTracerFeatures::direct_sun) is added
     * back unfiltered: its pattern of sunlit and shaded surfaces is detail that normal and depth do not reveal, and its noise is small except
     * where samples of one pixel land on differently lit surfaces, which no filter can tell from detail. The sky part is left alone: pixels
     * without surface samples are neither changed nor used.
     * \param[in] width Image width in pixels.
     * \param[in] height Image height in pixels.
     * \param[in,out] features Sums of the render (see \ref PathTracerFeatures); its surface radiance is replaced by the denoised one.
     * \param[in] settings Number of passes and edge stops.
     * \note With fewer than 4 surface samples in a pixel (at the edge of a surface) its noise is estimated from its neighbours instead. With
     * fewer than 4 samples per pixel in the whole render there is no usable estimate, and the luminance stop is left out: the filter is then
     * guided by normal and depth only.
     */
    void denoisePathTracerFeatures(uint width, uint height, PathTracerFeatures &features, const PathTracerDenoiseSettings &settings);

} // namespace helios

#endif
