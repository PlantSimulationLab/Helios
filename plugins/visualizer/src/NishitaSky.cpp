/** \file "NishitaSky.cpp" Single-scattering sky model for path-traced rendering in the Visualizer plug-in.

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

#include "NishitaSky.h"

using namespace helios;

namespace {

    constexpr double PI_D = 3.14159265358979323846;

    // ---- Atmosphere (the values of Nishita-type models, including Blender's sky texture and Bruneton's 2017 model) ----
    constexpr double earth_radius = 6360e3; // m
    constexpr double atmosphere_radius = 6420e3; // m: a 60 km atmosphere
    constexpr double rayleigh_scale_height = 8000.0; // m
    constexpr double mie_scale_height = 1200.0; // m
    constexpr double mie_scattering = 2e-5; // m^-1 at sea level, independent of wavelength
    constexpr double mie_extinction = 1.11 * mie_scattering; // single-scattering albedo of about 0.9
    constexpr double mie_asymmetry = 0.76;
    //! Ozone number density at the peak of its layer, for a 300 Dobson unit column spread over the 15 km-wide triangle below
    constexpr double ozone_peak_density = 300.0 * 2.687e20 / 15000.0; // molecules m^-3

    //! Extraterrestrial solar spectral irradiance at the mean Earth-Sun distance (W m^-2 nm^-1), averaged over 20 nm bins centred on
    //! 380, 400, ..., 780 nm, from the 1985 Wehrli spectrum (Wehrli, C., 1985, Extraterrestrial Solar Spectrum, Publication no. 615,
    //! PMO/WRC Davos) as distributed by the National Laboratory of the Rockies (formerly NREL), the copy in
    //! plugins/solarposition/assets/ssolar_goa/wehrli85.txt, whose data notice (NLR_DATA_NOTICE.txt there) asks that DOE/NLR/ALLIANCE
    //! be credited in publications using the data.
    constexpr float solar_irradiance[nishita::wavelength_count] = {1.0498f, 1.4153f, 1.6953f, 1.8026f, 2.0275f, 1.9723f, 1.9322f, 1.8511f, 1.8796f, 1.8487f, 1.8259f,
                                                                   1.7735f, 1.6955f, 1.6299f, 1.5457f, 1.4927f, 1.4166f, 1.3513f, 1.2924f, 1.2361f, 1.1887f};

    //! Ozone absorption cross-section (m^2) at 233 K, the mean of the measured values (0.01 nm grid, vacuum wavelengths) from c - 10 up to
    //! c + 10 nm for each bin centre c, from the absorption cross-sections of IUP Bremen (Serdyuchenko, A., Gorshelev, V., Weber, M.,
    //! Chehade, W. and Burrows, J. P., 2014, Atmos. Meas. Tech. 7, 625-636; Gorshelev et al., 2014, Atmos. Meas. Tech. 7, 609-624;
    //! file serdyuchenkogorshelev5digits.dat, version 25.07.2012, of the IUP Bremen "O3 Spectra (2011)" database).
    constexpr float ozone_cross_section[nishita::wavelength_count] = {2.5e-28f,  1.095e-27f, 4.141e-27f, 1.214e-26f, 2.992e-26f, 6.338e-26f, 1.191e-25f, 1.87e-25f,  2.923e-25f, 3.883e-25f, 4.535e-25f,
                                                                      4.86e-25f, 4.023e-25f, 2.938e-25f, 2.045e-25f, 1.341e-25f, 8.439e-26f, 5.835e-26f, 4.189e-26f, 2.844e-26f, 2.668e-26f};

    //! Relative ozone density: a triangle from 0 at 10 km to 1 at 25 km and back to 0 at 40 km
    double ozoneProfile(double height) {
        if (height < 10000.0 || height > 40000.0) {
            return 0.0;
        }
        return (height < 25000.0) ? (height - 10000.0) / 15000.0 : (40000.0 - height) / 15000.0;
    }

    //! Relative densities (Rayleigh, Mie, ozone) at a height above sea level
    void relativeDensities(double height, double &rayleigh, double &mie, double &ozone) {
        rayleigh = std::exp(-height / rayleigh_scale_height);
        mie = std::exp(-height / mie_scale_height);
        ozone = ozoneProfile(height);
    }

    //! Cosine of the zenith angle below which a ray from a height meets the ground
    double horizonCosine(double height) {
        const double radius = earth_radius + height;
        return -std::sqrt(std::max(0.0, 1.0 - (earth_radius / radius) * (earth_radius / radius)));
    }

    //! Optical depths of unit density along a ray to the top of the atmosphere, integrated numerically; false if the ray meets the ground
    bool integrateOpticalDepth(double height, double cos_zenith, double depth[3]) {
        depth[0] = depth[1] = depth[2] = 0.0;
        if (cos_zenith < horizonCosine(height)) {
            return false;
        }
        const double radius = earth_radius + height;
        const double sin_zenith = std::sqrt(std::max(0.0, 1.0 - cos_zenith * cos_zenith));
        const double length = -radius * cos_zenith + std::sqrt(radius * radius * cos_zenith * cos_zenith - radius * radius + atmosphere_radius * atmosphere_radius);
        constexpr int steps = 512;
        const double step = length / steps;
        for (int i = 0; i < steps; i++) {
            const double s = (i + 0.5) * step;
            const double x = s * sin_zenith;
            const double z = radius + s * cos_zenith;
            double rayleigh, mie, ozone;
            relativeDensities(std::sqrt(x * x + z * z) - earth_radius, rayleigh, mie, ozone);
            depth[0] += rayleigh * step;
            depth[1] += mie * step;
            depth[2] += ozone * step;
        }
        return true;
    }

    //! Table of optical depths to the top of the atmosphere over height (finer near the ground) and cosine of zenith angle
    class OpticalDepthTable {
    public:
        OpticalDepthTable() : values(size_t(height_count) * cosine_count * 3, 0.f) {
            int failed_cells = 0;
#pragma omp parallel for reduction(+ : failed_cells)
            for (int index = 0; index < height_count * cosine_count; index++) {
                const int h = index / cosine_count;
                const int c = index % cosine_count;
                // Below the horizon the sun is hidden, which callers test exactly. Those cells hold the grazing depth along the horizon, so
                // that a direction just above the horizon interpolates between finite, continuous values.
                const double cosine = std::max(cosineOf(c), horizonCosine(heightOf(h)) + 1e-9);
                double depth[3];
                if (!integrateOpticalDepth(heightOf(h), cosine, depth)) {
                    failed_cells++;
                    continue;
                }
                for (int k = 0; k < 3; k++) {
                    values[size_t(index) * 3 + k] = float(isExponential(k) ? std::log(depth[k] + log_offset) : depth[k]);
                }
            }
            if (failed_cells > 0) {
                helios_runtime_error("ERROR (computeNishitaSky): Failed to integrate the optical depth along the horizon in " + std::to_string(failed_cells) + " table cells; this is a bug in the sky model.");
            }
        }

        //! Bilinearly interpolated optical depths (Rayleigh, Mie, ozone); the exponentially stratified Rayleigh and Mie depths are interpolated in logarithm
        void lookup(double height, double cos_zenith, double depth[3]) const {
            const double h_param = std::sqrt(std::min(std::max(height / (atmosphere_radius - earth_radius), 0.0), 1.0)) * (height_count - 1);
            const double c_param = (std::min(std::max(cos_zenith, -1.0), 1.0) + 1.0) * 0.5 * (cosine_count - 1);
            const int h0 = std::min(int(h_param), height_count - 2);
            const int c0 = std::min(int(c_param), cosine_count - 2);
            const double fh = h_param - h0;
            const double fc = c_param - c0;
            for (int k = 0; k < 3; k++) {
                const double v00 = values[(size_t(h0) * cosine_count + c0) * 3 + k];
                const double v01 = values[(size_t(h0) * cosine_count + c0 + 1) * 3 + k];
                const double v10 = values[(size_t(h0 + 1) * cosine_count + c0) * 3 + k];
                const double v11 = values[(size_t(h0 + 1) * cosine_count + c0 + 1) * 3 + k];
                const double interpolated = (1.0 - fh) * ((1.0 - fc) * v00 + fc * v01) + fh * ((1.0 - fc) * v10 + fc * v11);
                depth[k] = isExponential(k) ? std::max(std::exp(interpolated) - log_offset, 0.0) : interpolated;
            }
        }

    private:
        static constexpr int height_count = 64;
        static constexpr int cosine_count = 1024;
        //! Added to a depth (m) before its logarithm is taken, since the depth from the top of the atmosphere is zero
        static constexpr double log_offset = 1e-3;
        //! Values are depths, or for the Rayleigh and Mie components the logarithms of depth plus log_offset
        std::vector<float> values;

        static bool isExponential(int component) {
            return component < 2;
        }

        static double heightOf(int index) {
            const double u = double(index) / (height_count - 1);
            return u * u * (atmosphere_radius - earth_radius);
        }
        static double cosineOf(int index) {
            return 2.0 * double(index) / (cosine_count - 1) - 1.0;
        }
    };

    const OpticalDepthTable &opticalDepthTable() {
        static const OpticalDepthTable table; // thread-safe initialization
        return table;
    }

    double rayleighPhase(double cosine) {
        return 3.0 / (16.0 * PI_D) * (1.0 + cosine * cosine);
    }

    //! Cornette-Shanks phase function
    double miePhase(double cosine) {
        const double g = mie_asymmetry;
        return 3.0 * (1.0 - g * g) * (1.0 + cosine * cosine) / (8.0 * PI_D * (2.0 + g * g) * std::pow(1.0 + g * g - 2.0 * g * cosine, 1.5));
    }

    //! Per-wavelength coefficients, computed once
    struct SpectralCoefficients {
        double rayleigh[nishita::wavelength_count];
        double ozone[nishita::wavelength_count]; // m^-1 at the peak of the ozone layer
        vec3 color_matching[nishita::wavelength_count]; // times the 20 nm bin width
        SpectralCoefficients() {
            for (int i = 0; i < nishita::wavelength_count; i++) {
                rayleigh[i] = nishita::rayleighCoefficient(nishita::wavelength(i));
                ozone[i] = double(ozone_cross_section[i]) * ozone_peak_density;
                color_matching[i] = 20.f * nishita::colorMatching(nishita::wavelength(i));
            }
        }
    };

    const SpectralCoefficients &spectralCoefficients() {
        static const SpectralCoefficients coefficients;
        return coefficients;
    }

    //! Linear Rec. 709 color of a spectrum sampled at the model's wavelengths, negative components clamped to zero
    vec3 spectrumToRec709(const double spectrum[nishita::wavelength_count]) {
        const SpectralCoefficients &coefficients = spectralCoefficients();
        vec3 xyz = make_vec3(0, 0, 0);
        for (int i = 0; i < nishita::wavelength_count; i++) {
            xyz = xyz + float(spectrum[i]) * coefficients.color_matching[i];
        }
        const vec3 rgb = nishita::xyzToLinearRec709(xyz);
        return make_vec3(std::max(rgb.x, 0.f), std::max(rgb.y, 0.f), std::max(rgb.z, 0.f));
    }

    //! Radiance of the sky dome seen from the observer in a direction at or above the horizon (spectral, before the overall strength)
    void skySpectrum(const vec3 &view, const vec3 &sun, const NishitaSkyParameters &parameters, double spectrum[nishita::wavelength_count]) {
        const SpectralCoefficients &coefficients = spectralCoefficients();
        const OpticalDepthTable &table = opticalDepthTable();
        for (int i = 0; i < nishita::wavelength_count; i++) {
            spectrum[i] = 0.0;
        }
        const double observer_radius = earth_radius + parameters.altitude;
        const double view_z = std::max(double(view.z), 0.0);
        const double length = -observer_radius * view_z + std::sqrt(observer_radius * observer_radius * view_z * view_z - observer_radius * observer_radius + atmosphere_radius * atmosphere_radius);
        const double cosine = view * sun;
        const double rayleigh_phase = rayleighPhase(cosine);
        const double mie_phase = miePhase(cosine);

        constexpr int steps = 64;
        const double step = length / steps;
        double view_depth[3] = {0.0, 0.0, 0.0};
        for (int s = 0; s < steps; s++) {
            const double distance = (s + 0.5) * step;
            const double px = distance * view.x;
            const double py = distance * view.y;
            const double pz = observer_radius + distance * view.z;
            const double radius = std::sqrt(px * px + py * py + pz * pz);
            const double height = radius - earth_radius;
            double rayleigh, mie, ozone;
            relativeDensities(height, rayleigh, mie, ozone);
            rayleigh *= parameters.air_density;
            mie *= parameters.dust_density;
            ozone *= parameters.ozone_density;
            // Optical depth from the observer to the middle of this segment
            view_depth[0] += 0.5 * rayleigh * step;
            view_depth[1] += 0.5 * mie * step;
            view_depth[2] += 0.5 * ozone * step;

            const double sun_cosine = (px * sun.x + py * sun.y + pz * sun.z) / radius;
            if (sun_cosine >= horizonCosine(height)) { // otherwise the Earth hides the sun from this point
                double sun_depth[3];
                table.lookup(height, sun_cosine, sun_depth);
                const double total_rayleigh = view_depth[0] + parameters.air_density * sun_depth[0];
                const double total_mie = view_depth[1] + parameters.dust_density * sun_depth[1];
                const double total_ozone = view_depth[2] + parameters.ozone_density * sun_depth[2];
                for (int i = 0; i < nishita::wavelength_count; i++) {
                    const double transmittance = std::exp(-(coefficients.rayleigh[i] * total_rayleigh + mie_extinction * total_mie + coefficients.ozone[i] * total_ozone));
                    spectrum[i] += transmittance * (coefficients.rayleigh[i] * rayleigh * rayleigh_phase + mie_scattering * mie * mie_phase) * step;
                }
            }
            view_depth[0] += 0.5 * rayleigh * step;
            view_depth[1] += 0.5 * mie * step;
            view_depth[2] += 0.5 * ozone * step;
        }
        for (int i = 0; i < nishita::wavelength_count; i++) {
            spectrum[i] *= solar_irradiance[i];
        }
    }

} // namespace

float nishita::wavelength(int index) {
    return 380.f + 20.f * float(index);
}

float nishita::rayleighCoefficient(float wavelength_nm) {
    // Bucholtz (1995): beta = 24 pi^3 (n^2 - 1)^2 / (lambda^4 N (n^2 + 2)^2) F, with the refractive index of standard air at 15 C from
    // Peck and Reeder (1972), the number density N of air at 288.15 K and 101325 Pa, and the King factor F for a depolarization of 0.0279
    const double wavenumber = 1000.0 / double(wavelength_nm); // um^-1
    const double n = 1.0 + (8060.51 + 2480990.0 / (132.274 - wavenumber * wavenumber) + 17455.7 / (39.32957 - wavenumber * wavenumber)) * 1e-8;
    const double number_density = 2.546899e25; // m^-3
    const double depolarization = 0.0279;
    const double king_factor = (6.0 + 3.0 * depolarization) / (6.0 - 7.0 * depolarization);
    const double lambda = double(wavelength_nm) * 1e-9;
    const double n2 = n * n;
    return float(24.0 * PI_D * PI_D * PI_D * (n2 - 1.0) * (n2 - 1.0) / (lambda * lambda * lambda * lambda * number_density * (n2 + 2.0) * (n2 + 2.0)) * king_factor);
}

vec3 nishita::colorMatching(float wavelength_nm) {
    // Wyman, Sloan and Shirley (2013), "Simple analytic approximations to the CIE XYZ color matching functions", JCGT 2(2), Table 1
    auto lobe = [wavelength_nm](float alpha, float beta, float gamma, float delta) {
        const float t = (wavelength_nm - beta) * ((wavelength_nm < beta) ? gamma : delta);
        return alpha * std::exp(-0.5f * t * t);
    };
    const float x = lobe(0.362f, 442.0f, 0.0624f, 0.0374f) + lobe(1.056f, 599.8f, 0.0264f, 0.0323f) + lobe(-0.065f, 501.1f, 0.0490f, 0.0382f);
    const float y = lobe(0.821f, 568.8f, 0.0213f, 0.0247f) + lobe(0.286f, 530.9f, 0.0613f, 0.0322f);
    const float z = lobe(1.217f, 437.0f, 0.0845f, 0.0278f) + lobe(0.681f, 459.0f, 0.0385f, 0.0725f);
    return make_vec3(x, y, z);
}

vec3 nishita::xyzToLinearRec709(const vec3 &xyz) {
    // ITU-R BT.709 primaries, D65 white
    return make_vec3(3.2404542f * xyz.x - 1.5371385f * xyz.y - 0.4985314f * xyz.z, -0.9692660f * xyz.x + 1.8760108f * xyz.y + 0.0415560f * xyz.z, 0.0556434f * xyz.x - 0.2040259f * xyz.y + 1.0572252f * xyz.z);
}

vec3 nishita::opticalDepthToSpace(float height, float cos_zenith) {
    double depth[3];
    if (!integrateOpticalDepth(height, cos_zenith, depth)) {
        return make_vec3(-1, -1, -1);
    }
    return make_vec3(float(depth[0]), float(depth[1]), float(depth[2]));
}

vec3 nishita::tabulatedOpticalDepthToSpace(float height, float cos_zenith) {
    double depth[3];
    opticalDepthTable().lookup(height, cos_zenith, depth);
    return make_vec3(float(depth[0]), float(depth[1]), float(depth[2]));
}

void helios::validateNishitaSkyParameters(const NishitaSkyParameters &parameters, const std::string &caller) {
    const std::string prefix = "ERROR (" + caller + "): ";
    const float sun_length = parameters.sun_direction.magnitude();
    if (!(sun_length > 0.f) || !std::isfinite(sun_length)) {
        helios_runtime_error(prefix + "The sun direction is zero or not finite.");
    }
    auto requireNonNegative = [&prefix](float value, const char *name) {
        if (!(value >= 0.f) || !std::isfinite(value)) {
            helios_runtime_error(prefix + "The " + name + " is " + std::to_string(value) + "; it must be finite and not negative.");
        }
    };
    requireNonNegative(parameters.strength, "strength");
    requireNonNegative(parameters.sun_intensity, "sun intensity");
    requireNonNegative(parameters.air_density, "air density");
    requireNonNegative(parameters.dust_density, "dust density");
    requireNonNegative(parameters.ozone_density, "ozone density");
    for (const float component: {parameters.ground_albedo.x, parameters.ground_albedo.y, parameters.ground_albedo.z}) {
        if (!(component >= 0.f && component <= 1.f)) {
            helios_runtime_error(prefix + "A component of the ground albedo is " + std::to_string(component) + "; each must lie between 0 and 1.");
        }
    }
    if (!(parameters.altitude >= 0.f && parameters.altitude < float(atmosphere_radius - earth_radius))) {
        helios_runtime_error(prefix + "The altitude is " + std::to_string(parameters.altitude) + " m; it must lie from 0 to below the 60 km top of the atmosphere.");
    }
    if (!(parameters.sun_angular_diameter_degrees > 0.f && parameters.sun_angular_diameter_degrees < 180.f)) {
        helios_runtime_error(prefix + "The sun's angular diameter is " + std::to_string(parameters.sun_angular_diameter_degrees) + " degrees; it must lie strictly between 0 and 180.");
    }
    if (parameters.map_width < 4 || parameters.map_width % 2 != 0) {
        helios_runtime_error(prefix + "The map width must be an even number of at least 4 texels.");
    }
}

NishitaSky helios::computeNishitaSky(const NishitaSkyParameters &parameters) {
    validateNishitaSkyParameters(parameters, "computeNishitaSky");
    const vec3 sun = parameters.sun_direction / parameters.sun_direction.magnitude();
    const SpectralCoefficients &coefficients = spectralCoefficients();

    NishitaSky sky;

    // The sun disc: the extraterrestrial spectrum attenuated along the sun's path to the observer
    if (parameters.sun_disc && sun.z >= horizonCosine(parameters.altitude)) {
        double sun_depth[3];
        integrateOpticalDepth(parameters.altitude, sun.z, sun_depth);
        double spectrum[nishita::wavelength_count];
        for (int i = 0; i < nishita::wavelength_count; i++) {
            spectrum[i] = solar_irradiance[i] * std::exp(-(coefficients.rayleigh[i] * parameters.air_density * sun_depth[0] + mie_extinction * parameters.dust_density * sun_depth[1] + coefficients.ozone[i] * parameters.ozone_density * sun_depth[2]));
        }
        sky.sun_irradiance = (parameters.strength * parameters.sun_intensity) * spectrumToRec709(spectrum);
    }

    // The sky dome in the upper half of the map. The optical depth table is built (once per process) before the parallel loop, so that its
    // own parallel construction is not nested inside it.
    static_cast<void>(opticalDepthTable());
    const uint width = parameters.map_width;
    const uint height = width / 2;
    std::vector<vec3> texels(size_t(width) * height);
    const int sky_texels = int(width * (height / 2));
#pragma omp parallel for schedule(dynamic, 64)
    for (int index = 0; index < sky_texels; index++) {
        const uint row = uint(index) / width;
        const uint column = uint(index) % width;
        const float theta = PI_F * (float(row) + 0.5f) / float(height);
        const float phi = 2.f * PI_F * (float(column) + 0.5f) / float(width);
        const vec3 view = make_vec3(std::sin(theta) * std::cos(phi), std::sin(theta) * std::sin(phi), std::cos(theta));
        double spectrum[nishita::wavelength_count];
        skySpectrum(view, sun, parameters, spectrum);
        texels[size_t(index)] = parameters.strength * spectrumToRec709(spectrum);
    }

    // Irradiance of the dome on a horizontal surface, from the texels (each row's solid angle times its mean cosine)
    vec3 dome_irradiance = make_vec3(0, 0, 0);
    for (uint row = 0; row < height / 2; row++) {
        const double theta_top = PI_D * double(row) / double(height);
        const double theta_bottom = PI_D * double(row + 1) / double(height);
        const float projected = float((2.0 * PI_D / double(width)) * 0.5 * (std::sin(theta_bottom) * std::sin(theta_bottom) - std::sin(theta_top) * std::sin(theta_top)));
        for (uint column = 0; column < width; column++) {
            dome_irradiance = dome_irradiance + projected * texels[size_t(row) * width + column];
        }
    }
    sky.sky_horizontal_irradiance = dome_irradiance;

    // The ground in the lower half: a Lambertian surface lit by the sun and the dome
    const vec3 ground_irradiance = dome_irradiance + std::max(sun.z, 0.f) * sky.sun_irradiance;
    const vec3 ground_radiance = make_vec3(parameters.ground_albedo.x * ground_irradiance.x, parameters.ground_albedo.y * ground_irradiance.y, parameters.ground_albedo.z * ground_irradiance.z) / PI_F;
    for (size_t index = size_t(sky_texels); index < texels.size(); index++) {
        texels[index] = ground_radiance;
    }

    sky.map = std::make_shared<const PathTracerEnvironment>(width, height, std::move(texels));
    return sky;
}
