/** \file "NishitaSky.h" Single-scattering sky model for path-traced rendering in the Visualizer plug-in (internal header).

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

#ifndef HELIOS_VISUALIZER_NISHITASKY_H
#define HELIOS_VISUALIZER_NISHITASKY_H

#include "PathTracer.h"

namespace helios {

    //! Settings of the single-scattering sky
    /**
     * The model follows Nishita et al. (1993, "Display of the Earth taking into account atmospheric scattering", SIGGRAPH): sunlight
     * scattered once by air molecules (Rayleigh) and aerosols (Mie) in a spherical atmosphere, attenuated by both and by ozone on the
     * way in and out. The parameters have the meanings of the Nishita sky texture of Blender; the differences in result are listed at
     * Visualizer::setPathTraceSkyNishita().
     */
    struct NishitaSkyParameters {
        //! Direction toward the sun (need not be unit length)
        vec3 sun_direction = make_vec3(0, 0, 1);
        //! Multiplier of the whole sky, sun included
        float strength = 1.f;
        //! Multiplier of the sun disc only
        float sun_intensity = 1.f;
        //! Whether the sun disc is part of the sky (it then lights the scene and is seen by the camera)
        bool sun_disc = true;
        //! Angular diameter of the sun disc in degrees
        float sun_angular_diameter_degrees = 0.545f;
        //! Height of the observer above sea level in meters, from 0 to below the 60 km top of the atmosphere
        float altitude = 0.f;
        //! Multiplier of the density of air molecules (Rayleigh scattering)
        float air_density = 1.f;
        //! Multiplier of the density of aerosols (Mie scattering): 1 is a clear day, larger values haze
        float dust_density = 1.f;
        //! Multiplier of the density of ozone (absorption in the Chappuis band, which keeps a low-sun sky blue)
        float ozone_density = 1.f;
        //! Linear albedo (r, g, b) in (x, y, z) of the ground below the horizon, which reflects the sun and sky diffusely; each from 0 to 1. The default is a mid soil brown, sRGB (0.55, 0.45, 0.35).
        vec3 ground_albedo = make_vec3(0.2623f, 0.1714f, 0.1022f);
        //! Width of the sky map in texels (azimuth); the height is half of it
        uint map_width = 1024;
    };

    //! Sky computed from \ref NishitaSkyParameters, ready for \ref PathTracerLighting
    struct NishitaSky {
        //! Equirectangular map of the sky dome and ground (see \ref PathTracerEnvironment), linear Rec. 709 radiance
        std::shared_ptr<const PathTracerEnvironment> map;
        //! Irradiance from the sun disc on a surface facing it at the observer, linear Rec. 709; zero when the sun is below the horizon or the disc is off
        vec3 sun_irradiance = make_vec3(0, 0, 0);
        //! Irradiance of the sky dome (without the sun) on a horizontal surface facing up, linear Rec. 709
        vec3 sky_horizontal_irradiance = make_vec3(0, 0, 0);
    };

    //! Compute the sky map and the sun's irradiance
    /**
     * \param[in] parameters Sun direction, densities and the other settings of the sky.
     * \return The map and the sun irradiance. Radiance is the photometric Y channel divided by 683 lm/W (on the scale of Blender's sky
     * texture), so a sunlit white surface is of the order of 50 and an exposure of about -5 stops suits.
     * \note Raises an error for a zero sun direction, negative densities, strength or intensity, a ground albedo outside [0,1], an altitude
     * outside [0, 60 km) or an angular diameter outside (0, 180) degrees.
     */
    [[nodiscard]] NishitaSky computeNishitaSky(const NishitaSkyParameters &parameters);

    //! Raise an error, naming the calling function, if the parameters are invalid (see \ref computeNishitaSky())
    void validateNishitaSkyParameters(const NishitaSkyParameters &parameters, const std::string &caller);

    //! Internals of the sky model, exposed for testing
    namespace nishita {
        //! Number of wavelengths sampled, from 380 to 780 nm in steps of 20 nm
        constexpr int wavelength_count = 21;
        //! Wavelength of a sample in nm
        [[nodiscard]] float wavelength(int index);
        //! Rayleigh scattering coefficient of sea-level air at 15 C and 101325 Pa, in m^-1
        [[nodiscard]] float rayleighCoefficient(float wavelength_nm);
        //! CIE 1931 2-degree color matching functions (x, y, z), from the multi-lobe fit of Wyman, Sloan and Shirley (2013)
        [[nodiscard]] vec3 colorMatching(float wavelength_nm);
        //! Linear Rec. 709 color of CIE XYZ
        [[nodiscard]] vec3 xyzToLinearRec709(const vec3 &xyz);
        //! Optical depth of unit density (Rayleigh, Mie, ozone) in meters, integrated from a height above sea level along a direction to the top of the atmosphere; negative components if the ray meets the ground
        [[nodiscard]] vec3 opticalDepthToSpace(float height, float cos_zenith);
        //! The same optical depth interpolated from the table the sky model uses for sunlight; meaningful only above the horizon
        [[nodiscard]] vec3 tabulatedOpticalDepthToSpace(float height, float cos_zenith);
    } // namespace nishita

} // namespace helios

#endif
