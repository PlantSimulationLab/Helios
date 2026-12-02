/** \file "PathTracerDenoiser.cpp" Denoiser of the Visualizer's path tracer.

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

#include "PathTracerDenoiser.h"

using namespace helios;

namespace {

    float luminanceOf(const vec3 &color) {
        return 0.2126f * color.x + 0.7152f * color.y + 0.0722f * color.z;
    }

    //! The B3-spline kernel of the a-trous transform
    constexpr float KERNEL[5] = {1.f / 16.f, 1.f / 4.f, 3.f / 8.f, 1.f / 4.f, 1.f / 16.f};

    //! Variance blurred by a 3 x 3 Gaussian over the pixels with surface samples, which steadies a noisy per-pixel estimate
    std::vector<float> prefilterVariance(uint width, uint height, const std::vector<float> &variance, const std::vector<char> &valid) {
        std::vector<float> result(variance.size(), 0.f);
        constexpr float weights[3] = {0.25f, 0.5f, 0.25f};
#pragma omp parallel for
        for (long long index = 0; index < static_cast<long long>(variance.size()); index++) {
            if (!valid[index]) {
                continue;
            }
            const int row = int(index / width);
            const int column = int(index % width);
            float sum = 0.f, weight_sum = 0.f;
            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    const int r = row + dy, c = column + dx;
                    if (r < 0 || c < 0 || r >= int(height) || c >= int(width) || !valid[size_t(r) * width + c]) {
                        continue;
                    }
                    const float w = weights[dy + 1] * weights[dx + 1];
                    sum += w * variance[size_t(r) * width + c];
                    weight_sum += w;
                }
            }
            result[index] = sum / weight_sum;
        }
        return result;
    }

} // namespace

void helios::denoisePathTracerFeatures(uint width, uint height, PathTracerFeatures &features, const PathTracerDenoiseSettings &settings) {
    const size_t count = size_t(width) * height;
    if (features.surface.size() != count || features.surface_samples.size() != count || features.albedo.size() != count || features.normal.size() != count || features.depth.size() != count || features.demodulated_luminance_sum.size() != count ||
        features.direct_sun.size() != count || features.demodulated_luminance_square_sum.size() != count) {
        helios_runtime_error("ERROR (denoisePathTracerFeatures): The render buffers do not all have " + std::to_string(count) + " pixels (" + std::to_string(width) + " x " + std::to_string(height) + ").");
    }
    if (!(settings.sigma_luminance > 0.f) || !(settings.sigma_depth > 0.f) || !(settings.normal_exponent >= 0.f)) {
        helios_runtime_error("ERROR (denoisePathTracerFeatures): The luminance and depth edge stops must be positive (or infinite), and the normal exponent not negative.");
    }
    if (settings.passes > PATH_TRACER_DENOISE_MAX_PASSES) {
        helios_runtime_error("ERROR (denoisePathTracerFeatures): " + std::to_string(settings.passes) + " passes were asked for; at most " + std::to_string(PATH_TRACER_DENOISE_MAX_PASSES) + " are allowed (the last spaces its taps " +
                             std::to_string(1u << (PATH_TRACER_DENOISE_MAX_PASSES - 1)) + " pixels apart).");
    }
    for (size_t p = 0; p < count; p++) {
        if (features.surface_samples[p] > 0 && (!std::isfinite(features.surface[p].x) || !std::isfinite(features.surface[p].y) || !std::isfinite(features.surface[p].z) || !std::isfinite(features.direct_sun[p].x) ||
                                                !std::isfinite(features.direct_sun[p].y) || !std::isfinite(features.direct_sun[p].z) || !std::isfinite(features.depth[p]) || !std::isfinite(features.demodulated_luminance_square_sum[p]))) {
            helios_runtime_error("ERROR (denoisePathTracerFeatures): Pixel " + std::to_string(p) + " holds a value that is not finite, which the filter would spread to its neighbours.");
        }
    }
    if (settings.passes == 0) {
        return;
    }

    // Demodulate: divide the surface radiance by the albedo (floored), which leaves the lighting to filter and keeps texture detail
    std::vector<char> valid(count);
    std::vector<vec3> albedo(count), color(count);
    std::vector<float> luminance(count, 0.f), variance(count, 0.f);
    for (size_t p = 0; p < count; p++) {
        valid[p] = features.surface_samples[p] > 0 ? 1 : 0;
        albedo[p] = make_vec3(std::max(features.albedo[p].x, PATH_TRACER_ALBEDO_FLOOR), std::max(features.albedo[p].y, PATH_TRACER_ALBEDO_FLOOR), std::max(features.albedo[p].z, PATH_TRACER_ALBEDO_FLOOR));
        const vec3 indirect = features.surface[p] - features.direct_sun[p];
        color[p] = make_vec3(indirect.x / albedo[p].x, indirect.y / albedo[p].y, indirect.z / albedo[p].z);
        luminance[p] = luminanceOf(color[p]);
    }

    // Noise of each pixel: the variance of its mean demodulated luminance, from its samples, or from its neighbours when it has fewer than 4
    // (a pixel at the edge of a surface). A render with fewer than 4 samples per pixel gives no usable estimate anywhere: the luminance stop
    // is then left out, since a stop scaled by a poor estimate of skewed noise (a few bright samples among dim ones) dims the image.
    constexpr uint MINIMUM_SAMPLES = 4;
    const bool use_luminance_stop = std::isfinite(settings.sigma_luminance) && features.samples_per_pixel >= MINIMUM_SAMPLES;
#pragma omp parallel for
    for (long long index = 0; index < static_cast<long long>(count); index++) {
        const uint n = features.surface_samples[index];
        if (n >= MINIMUM_SAMPLES) {
            const double sum = features.demodulated_luminance_sum[index];
            const double sample_variance = (features.demodulated_luminance_square_sum[index] - sum * sum / n) / (n - 1);
            variance[index] = float(std::max(sample_variance, 0.0) / n);
        } else if (n > 0) {
            // Spread of the means of nearby pixels on the same surface (similar normal and depth), over a 7 x 7 window
            const int row = int(index / width);
            const int column = int(index % width);
            double sum = 0.0, square_sum = 0.0;
            int used = 0;
            for (int dy = -3; dy <= 3; dy++) {
                for (int dx = -3; dx <= 3; dx++) {
                    const int r = row + dy, c = column + dx;
                    if (r < 0 || c < 0 || r >= int(height) || c >= int(width)) {
                        continue;
                    }
                    const size_t q = size_t(r) * width + c;
                    if (!valid[q] || features.normal[q] * features.normal[index] < 0.9f || std::fabs(features.depth[q] - features.depth[index]) > 0.1f * std::fabs(features.depth[index])) {
                        continue;
                    }
                    sum += luminance[q];
                    square_sum += double(luminance[q]) * luminance[q];
                    used++;
                }
            }
            variance[index] = (used > 1) ? float(std::max((square_sum - sum * sum / used) / (used - 1), 0.0)) : 0.f;
        }
    }

    // Depth gradient per pixel (central differences where both neighbours have surface samples, else one-sided), for the depth stop
    std::vector<float> gradient_x(count, 0.f), gradient_y(count, 0.f);
    auto depthAt = [&](int r, int c, float &value) {
        if (r < 0 || c < 0 || r >= int(height) || c >= int(width) || !valid[size_t(r) * width + c]) {
            return false;
        }
        value = features.depth[size_t(r) * width + c];
        return true;
    };
#pragma omp parallel for
    for (long long index = 0; index < static_cast<long long>(count); index++) {
        if (!valid[index]) {
            continue;
        }
        const int row = int(index / width);
        const int column = int(index % width);
        const float centre = features.depth[index];
        float left, right, up, down;
        const bool has_left = depthAt(row, column - 1, left), has_right = depthAt(row, column + 1, right);
        const bool has_up = depthAt(row - 1, column, up), has_down = depthAt(row + 1, column, down);
        gradient_x[index] = (has_left && has_right) ? 0.5f * (right - left) : (has_right ? right - centre : (has_left ? centre - left : 0.f));
        gradient_y[index] = (has_up && has_down) ? 0.5f * (down - up) : (has_down ? down - centre : (has_up ? centre - up : 0.f));
    }

    std::vector<vec3> next_color(count);
    std::vector<float> next_variance(count);
    for (uint pass = 0; pass < settings.passes; pass++) {
        const int step = 1 << pass;
        const std::vector<float> stop_variance = prefilterVariance(width, height, variance, valid);
#pragma omp parallel for
        for (long long index = 0; index < static_cast<long long>(count); index++) {
            if (!valid[index]) {
                next_color[index] = color[index];
                next_variance[index] = variance[index];
                continue;
            }
            const int row = int(index / width);
            const int column = int(index % width);
            const vec3 &normal = features.normal[index];
            const float depth = features.depth[index];
            vec3 color_sum = make_vec3(0, 0, 0);
            float weight_sum = 0.f, variance_sum = 0.f;
            for (int dy = -2; dy <= 2; dy++) {
                for (int dx = -2; dx <= 2; dx++) {
                    const int r = row + dy * step, c = column + dx * step;
                    if (r < 0 || c < 0 || r >= int(height) || c >= int(width)) {
                        continue;
                    }
                    const size_t q = size_t(r) * width + c;
                    if (!valid[q]) {
                        continue;
                    }
                    float weight = KERNEL[dx + 2] * KERNEL[dy + 2];
                    if (settings.normal_exponent > 0.f && normal * normal > 0.f && features.normal[q] * features.normal[q] > 0.f) {
                        weight *= std::pow(std::max(0.f, normal * features.normal[q]), settings.normal_exponent);
                    }
                    if (std::isfinite(settings.sigma_depth)) {
                        const float expected = settings.sigma_depth * std::fabs(gradient_x[index] * float(dx * step) + gradient_y[index] * float(dy * step)) + 1e-3f * std::fabs(depth) * float(step);
                        weight *= std::exp(-std::fabs(depth - features.depth[q]) / std::max(expected, 1e-12f));
                    }
                    if (use_luminance_stop) {
                        // Scaled by the noise of both pixels, so that the stop is the same for q at p as for p at q: a noisy bright pixel that takes
                        // light from its quieter neighbours also gives them light, rather than its excess being lost
                        const float luminance_scale = settings.sigma_luminance * std::sqrt(0.5f * (stop_variance[index] + stop_variance[q])) + 1e-10f;
                        weight *= std::exp(-std::fabs(luminance[index] - luminance[q]) / luminance_scale);
                    }
                    color_sum = color_sum + weight * color[q];
                    weight_sum += weight;
                    variance_sum += weight * weight * variance[q];
                }
            }
            next_color[index] = color_sum / weight_sum; // the centre tap always has positive weight
            next_variance[index] = variance_sum / (weight_sum * weight_sum);
        }
        color.swap(next_color);
        variance.swap(next_variance);
        for (size_t p = 0; p < count; p++) {
            luminance[p] = luminanceOf(color[p]);
        }
    }

    // Remodulate with the same floored albedo
    for (size_t p = 0; p < count; p++) {
        if (valid[p]) {
            features.surface[p] = features.direct_sun[p] + make_vec3(color[p].x * albedo[p].x, color[p].y * albedo[p].y, color[p].z * albedo[p].z);
        }
    }
}
