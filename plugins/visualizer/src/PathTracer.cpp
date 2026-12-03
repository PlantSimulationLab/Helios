/** \file "PathTracer.cpp" Ray-traced rendering of Context geometry for the Visualizer plug-in.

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

#include "PathTracer.h"


using namespace helios;

namespace {
    constexpr uint MISS_UUID = PATH_TRACER_NO_HIT;
    constexpr double PI_D = 3.14159265358979323846;

    //! Lower-case file extension including the dot, e.g. ".png"
    std::string lowerCaseExtension(const std::string &file) {
        std::string extension = getFileExtension(file);
        std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char character) { return static_cast<char>(std::tolower(character)); });
        return extension;
    }
} // namespace

float helios::srgbToLinear(float encoded) {
    encoded = std::min(std::max(encoded, 0.f), 1.f);
    return (encoded <= 0.04045f) ? encoded / 12.92f : std::pow((encoded + 0.055f) / 1.055f, 2.4f);
}

float helios::linearToSrgb(float linear) {
    linear = std::min(std::max(linear, 0.f), 1.f);
    return (linear <= 0.0031308f) ? 12.92f * linear : 1.055f * std::pow(linear, 1.f / 2.4f) - 0.055f;
}

namespace {
    //! SplitMix64 finalizer, keeping the high 32 bits; integer arithmetic only, so the same on every platform
    uint32_t hashKey(uint64_t key) {
        key += 0x9E3779B97F4A7C15ull;
        key = (key ^ (key >> 30)) * 0xBF58476D1CE4E5B9ull;
        key = (key ^ (key >> 27)) * 0x94D049BB133111EBull;
        key ^= key >> 31;
        return uint32_t(key >> 32);
    }

    uint32_t reverseBits(uint32_t x) {
        x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
        x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
        x = ((x >> 4) & 0x0F0F0F0Fu) | ((x & 0x0F0F0F0Fu) << 4);
        x = ((x >> 8) & 0x00FF00FFu) | ((x & 0x00FF00FFu) << 8);
        return (x >> 16) | (x << 16);
    }

    //! Owen scrambling of a 32-bit fixed-point number by a seed: each bit is flipped or not as a function of the bits above it (Burley 2020)
    uint32_t owenScramble(uint32_t x, uint32_t seed) {
        // A Laine-Karras-style permutation lets each bit depend only on the bits below it, so it is applied to the reversed bits. This is the
        // variant of N. Vegdahl (2021, "Building a better LK hash"), which randomizes better than the original constants with an added seed.
        x = reverseBits(x);
        x ^= x * 0x3d20adeau;
        x += seed;
        x *= (seed >> 16) | 1u;
        x ^= x * 0x05526c56u;
        x ^= x * 0x53a22864u;
        return reverseBits(x);
    }

    //! SplitMix64 finalizer, all 64 bits
    uint64_t hashKey64(uint64_t key) {
        key += 0x9E3779B97F4A7C15ull;
        key = (key ^ (key >> 30)) * 0xBF58476D1CE4E5B9ull;
        key = (key ^ (key >> 27)) * 0x94D049BB133111EBull;
        return key ^ (key >> 31);
    }

    //! First (which = 0) or second (which = 1) dimension of point "index" of the Sobol sequence, as a 32-bit fixed-point number in [0,1)
    uint32_t sobolPoint(uint32_t index, uint which) {
        if (which == 0) {
            return reverseBits(index); // van der Corput
        }
        // Direction numbers of the second dimension (primitive polynomial x + 1): v_1 = 1/2, v_k = v_(k-1) xor v_(k-1)/2
        uint32_t direction = 1u << 31, result = 0;
        for (; index != 0; index >>= 1, direction ^= direction >> 1) {
            if (index & 1u) {
                result ^= direction;
            }
        }
        return result;
    }
} // namespace

namespace {
    //! Scrambling state of one pair of dimensions of one sample: the 64-bit key of the pair and the sample's shuffled Sobol index
    struct SobolPairState {
        uint64_t pair_key;
        uint32_t shuffled_index;
    };

    SobolPairState sobolPairState(uint seed, uint pixel, uint sample, uint pair);

    //! One dimension (which = 0 or 1) of a pair, from its scrambling state, as a float in [0,1)
    float sobolPairValue(const SobolPairState &state, uint which);
} // namespace

float helios::pathTracerRandom(uint seed, uint pixel, uint sample, uint dimension) {
    return sobolPairValue(sobolPairState(seed, pixel, sample, dimension / 2), dimension % 2);
}

vec2 helios::pathTracerRandomPair(uint seed, uint pixel, uint sample, uint first_dimension) {
    if (first_dimension % 2 != 0) {
        helios_runtime_error("ERROR (pathTracerRandomPair): The first dimension of a pair must be even; it is " + std::to_string(first_dimension) + ".");
    }
    const SobolPairState state = sobolPairState(seed, pixel, sample, first_dimension / 2);
    return make_vec2(sobolPairValue(state, 0), sobolPairValue(state, 1));
}

namespace {
    SobolPairState sobolPairState(uint seed, uint pixel, uint sample, uint pair) {
        // Shuffled, Owen-scrambled two-dimensional Sobol points (Burley 2020, "Practical hash-based Owen scrambling", JCGT 9(4)): dimensions
        // 2k and 2k + 1 form one stratified pair, whose first 2^m samples in a pixel fall one in each of 2^m equal cells of every elementary
        // subdivision of the unit square. Each pair of each pixel has its own scrambling and its own shuffle of the sample order, so pairs are
        // independent of each other and pixels independent of each other.
        // The three scrambling seeds of a pair are drawn from a 64-bit key, so that two pixels (or pairs) share their seeds only by a 64-bit collision
        SobolPairState state;
        state.pair_key = hashKey64((uint64_t(seed) * 0x9E3779B97F4A7C15ull) ^ (uint64_t(pixel) * 0xC2B2AE3D27D4EB4Full) ^ (uint64_t(pair) * 0x27D4EB2F165667C5ull));
        state.shuffled_index = owenScramble(sample, hashKey(state.pair_key));
        return state;
    }

    float sobolPairValue(const SobolPairState &state, uint which) {
        const uint32_t value = owenScramble(sobolPoint(state.shuffled_index, which), hashKey(state.pair_key + 1ull + which));
        // The top 24 bits give a float in [0,1) that can never round up to 1
        return float(value >> 8) * (1.f / 16777216.f);
    }
} // namespace

namespace {
    //! For each set flag, the number of set flags before it, computed in parallel; returns the number of set flags
    /**
     * A fixed number of blocks each count their set flags, a scan of the counts gives each block's start, and each block then numbers its
     * own flags, so the numbering (and hence any compaction done with it) is the same whatever the number of threads.
     */
    size_t numberSetFlags(const std::vector<char> &flags, std::vector<uint32_t> &position) {
        constexpr size_t BLOCKS = 256;
        const size_t count = flags.size();
        const size_t block_size = (count + BLOCKS - 1) / BLOCKS;
        std::array<size_t, BLOCKS + 1> block_start{};
        position.resize(count);
#pragma omp parallel for
        for (long long block = 0; block < static_cast<long long>(BLOCKS); block++) {
            const size_t end = std::min(count, size_t(block + 1) * block_size);
            size_t set = 0;
            for (size_t i = size_t(block) * block_size; i < end; i++) {
                set += (flags[i] != 0) ? 1 : 0;
            }
            block_start[block + 1] = set;
        }
        for (size_t block = 0; block < BLOCKS; block++) {
            block_start[block + 1] += block_start[block];
        }
#pragma omp parallel for
        for (long long block = 0; block < static_cast<long long>(BLOCKS); block++) {
            const size_t end = std::min(count, size_t(block + 1) * block_size);
            size_t running = block_start[block];
            for (size_t i = size_t(block) * block_size; i < end; i++) {
                position[i] = static_cast<uint32_t>(running);
                running += (flags[i] != 0) ? 1 : 0;
            }
        }
        return block_start[BLOCKS];
    }

    //! Luminance of a linear Rec. 709 color held as (r, g, b) in (x, y, z)
    float luminance(const vec3 &color) {
        return 0.2126f * color.x + 0.7152f * color.y + 0.0722f * color.z;
    }

    //! Component-wise product of a radiometric quantity and a color
    vec3 times(const vec3 &value, const RGBcolor &color) {
        return make_vec3(value.x * color.r, value.y * color.g, value.z * color.b);
    }

    //! Component-wise product of two radiometric quantities
    vec3 times(const vec3 &a, const vec3 &b) {
        return make_vec3(a.x * b.x, a.y * b.y, a.z * b.z);
    }

    //! Two unit vectors completing a unit normal to an orthonormal basis
    void orthonormalBasis(const vec3 &normal, vec3 &tangent, vec3 &bitangent) {
        const vec3 helper = (std::fabs(normal.x) > 0.9f) ? make_vec3(0, 1, 0) : make_vec3(1, 0, 0);
        tangent = cross(helper, normal);
        tangent = tangent / tangent.magnitude();
        bitangent = cross(normal, tangent);
    }

    bool isFiniteNonNegative(const vec3 &value) {
        return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z) && value.x >= 0.f && value.y >= 0.f && value.z >= 0.f;
    }

    //! The sun as the integrator sees it: a cone of uniform radiance about a direction
    struct SunDisc {
        bool enabled = false;
        vec3 direction;
        vec3 tangent, bitangent;
        // The real sun's half-angle is 0.0048 rad, for which 1 - cos is 1.1e-5: computed as such in single precision it would be off by
        // a few tenths of a percent, so it is kept as 2 sin^2(a/2), and directions are tested against the disc through their sine.
        float half_angle = 0.f;
        float one_minus_cos_half_angle = 0.f;
        float sin_half_angle_squared = 0.f;
        float cos_half_angle = 1.f;
        float solid_angle = 0.f;
        vec3 radiance;
        float sampling_weight = 0.f;

        explicit SunDisc(const PathTracerLighting &lighting) {
            if (!lighting.sun_enabled) {
                return;
            }
            const float length = lighting.sun_direction.magnitude();
            if (!(length > 0.f) || !std::isfinite(length)) {
                helios_runtime_error("ERROR (PathTracer::renderRadiance): The sun direction is zero or not finite. Give a direction toward the sun.");
            }
            if (!(lighting.sun_angular_diameter_degrees > 0.f && lighting.sun_angular_diameter_degrees < 180.f)) {
                helios_runtime_error("ERROR (PathTracer::renderRadiance): The sun's angular diameter is " + std::to_string(lighting.sun_angular_diameter_degrees) + " degrees; it must lie strictly between 0 and 180.");
            }
            if (!isFiniteNonNegative(lighting.sun_irradiance)) {
                helios_runtime_error("ERROR (PathTracer::renderRadiance): The sun irradiance must be finite and not negative.");
            }
            enabled = true;
            direction = lighting.sun_direction / length;
            orthonormalBasis(direction, tangent, bitangent);
            half_angle = 0.5f * deg2rad(lighting.sun_angular_diameter_degrees);
            const float sin_quarter_angle = std::sin(0.5f * half_angle);
            one_minus_cos_half_angle = 2.f * sin_quarter_angle * sin_quarter_angle;
            cos_half_angle = std::cos(half_angle);
            solid_angle = 2.f * PI_F * one_minus_cos_half_angle;
            // A disc of uniform radiance L and half-angle a gives irradiance L pi sin^2(a) on a surface facing it
            const float sin_half_angle = std::sin(half_angle);
            sin_half_angle_squared = sin_half_angle * sin_half_angle;
            radiance = lighting.sun_irradiance / (PI_F * sin_half_angle_squared);
            sampling_weight = luminance(lighting.sun_irradiance);
        }

        [[nodiscard]] bool contains(const vec3 &unit_direction) const {
            if (!enabled) {
                return false;
            }
            const float cosine = unit_direction * direction;
            if (half_angle < 0.5f * PI_F) {
                const vec3 perpendicular = cross(unit_direction, direction);
                return cosine > 0.f && perpendicular * perpendicular <= sin_half_angle_squared;
            }
            return cosine >= cos_half_angle;
        }

        //! Direction uniform in solid angle within the disc
        [[nodiscard]] vec3 sample(float u1, float u2) const {
            const float one_minus_cos_theta = u1 * one_minus_cos_half_angle;
            const float cos_theta = 1.f - one_minus_cos_theta;
            const float sin_theta = std::sqrt(std::max(0.f, one_minus_cos_theta * (2.f - one_minus_cos_theta)));
            const float phi = 2.f * PI_F * u2;
            return sin_theta * std::cos(phi) * tangent + sin_theta * std::sin(phi) * bitangent + cos_theta * direction;
        }
    };

    //! Random-number dimensions of a path: CAMERA_DIMENSIONS for the camera ray (the position in the pixel, then on the lens), then
    //! DIMENSIONS_PER_VERTEX for each surface the path meets
    constexpr uint CAMERA_DIMENSIONS = 4;
    constexpr uint DIMENSIONS_PER_VERTEX = 8;
    enum VertexDimension : uint { SUN_U1 = 0, SUN_U2, SKY_U1, SKY_U2, REFLECTION_U1, REFLECTION_U2, ROULETTE, LOBE };

    //! Light sampled by a shadow ray: each surface point samples the sun and the sky separately
    enum LightSlot : size_t { SUN_SLOT = 0, SKY_SLOT = 1, LIGHT_SLOT_COUNT = 2 };
    uint vertexDimension(uint vertex, VertexDimension which) {
        return CAMERA_DIMENSIONS + (vertex - 1) * DIMENSIONS_PER_VERTEX + uint(which);
    }
} // namespace

PathTracerEnvironment::PathTracerEnvironment(const vec3 &radiance) : uniform_radiance(radiance) {
    if (!isFiniteNonNegative(radiance)) {
        helios_runtime_error("ERROR (PathTracerEnvironment): The environment radiance must be finite and not negative.");
    }
    horizontal_irradiance_luminance = PI_F * luminance(uniform_radiance);
}

PathTracerEnvironment::PathTracerEnvironment(uint map_width, uint map_height, std::vector<vec3> radiance) : is_map(true), width(map_width), height(map_height), texels(std::move(radiance)) {
    if (width < 2 || height < 2) {
        helios_runtime_error("ERROR (PathTracerEnvironment): An environment map must be at least 2 x 2 texels; it is " + std::to_string(width) + " x " + std::to_string(height) + ".");
    }
    if (texels.size() != size_t(width) * height) {
        helios_runtime_error("ERROR (PathTracerEnvironment): An environment map of " + std::to_string(width) + " x " + std::to_string(height) + " texels needs " + std::to_string(size_t(width) * height) + " values; " + std::to_string(texels.size()) +
                             " were given.");
    }
    for (const vec3 &texel: texels) {
        if (!isFiniteNonNegative(texel)) {
            helios_runtime_error("ERROR (PathTracerEnvironment): Every texel of an environment map must be finite and not negative.");
        }
    }

    // Sampling weight of a texel: the largest luminance among it and its neighbours (interpolation brings a neighbour's radiance into
    // it) times its solid angle, plus a floor proportional to solid angle so that every direction can be sampled.
    const size_t texel_count = size_t(width) * height;
    std::vector<double> weight(texel_count);
    double total = 0.0;
    for (uint row = 0; row < height; row++) {
        const double solid_angle = texelSolidAngle(row);
        for (uint column = 0; column < width; column++) {
            float largest = 0.f;
            for (int dr = -1; dr <= 1; dr++) {
                const int neighbour_row = std::min(std::max(int(row) + dr, 0), int(height) - 1);
                for (int dc = -1; dc <= 1; dc++) {
                    const uint neighbour_column = uint((int(column) + dc + int(width)) % int(width));
                    largest = std::max(largest, luminance(texels[size_t(neighbour_row) * width + neighbour_column]));
                }
            }
            weight[size_t(row) * width + column] = double(largest) * solid_angle;
            total += weight[size_t(row) * width + column];
        }
    }
    const double floor_per_steradian = (total > 0.0) ? 1e-3 * total / (4.0 * PI_D) : 1.0;
    double weight_sum = 0.0;
    for (uint row = 0; row < height; row++) {
        for (uint column = 0; column < width; column++) {
            weight[size_t(row) * width + column] += floor_per_steradian * texelSolidAngle(row);
            weight_sum += weight[size_t(row) * width + column];
        }
    }

    texel_probability.resize(texel_count);
    row_cdf.assign(height + 1, 0.f);
    column_cdf.assign(size_t(height) * (width + 1), 0.f);
    double row_running = 0.0;
    for (uint row = 0; row < height; row++) {
        double row_total = 0.0;
        for (uint column = 0; column < width; column++) {
            row_total += weight[size_t(row) * width + column];
        }
        double column_running = 0.0;
        for (uint column = 0; column < width; column++) {
            const double value = weight[size_t(row) * width + column];
            texel_probability[size_t(row) * width + column] = float(value / weight_sum);
            column_running += value;
            column_cdf[size_t(row) * (width + 1) + column + 1] = float(column_running / row_total);
        }
        column_cdf[size_t(row) * (width + 1) + width] = 1.f;
        row_running += row_total;
        row_cdf[row + 1] = float(row_running / weight_sum);
    }
    row_cdf[height] = 1.f;

    // Irradiance on a horizontal surface facing up, for deciding whether the sky gives any light
    double irradiance = 0.0;
    for (uint row = 0; row < height; row++) {
        const double theta_top = PI_D * double(row) / double(height);
        const double theta_bottom = PI_D * double(row + 1) / double(height);
        if (theta_top >= 0.5 * PI_D) {
            break;
        }
        // Integral of cos(theta) d(omega) over the part of the row above the horizon
        const double theta_end = std::min(theta_bottom, 0.5 * PI_D);
        const double projected = (2.0 * PI_D / double(width)) * 0.5 * (std::sin(theta_end) * std::sin(theta_end) - std::sin(theta_top) * std::sin(theta_top));
        for (uint column = 0; column < width; column++) {
            irradiance += double(luminance(texels[size_t(row) * width + column])) * projected;
        }
    }
    horizontal_irradiance_luminance = float(irradiance);
}

float PathTracerEnvironment::texelSolidAngle(uint row) const {
    const float cos_top = std::cos(PI_F * float(row) / float(height));
    const float cos_bottom = std::cos(PI_F * float(row + 1) / float(height));
    return (2.f * PI_F / float(width)) * (cos_top - cos_bottom);
}

void PathTracerEnvironment::texelOf(const vec3 &direction, uint &row, uint &column) const {
    const float theta = std::acos(std::min(std::max(direction.z, -1.f), 1.f));
    float phi = std::atan2(direction.y, direction.x);
    if (phi < 0.f) {
        phi += 2.f * PI_F;
    }
    row = std::min(uint(theta / PI_F * float(height)), height - 1);
    column = std::min(uint(phi / (2.f * PI_F) * float(width)), width - 1);
}

vec3 PathTracerEnvironment::radiance(const vec3 &direction) const {
    if (!is_map) {
        return uniform_radiance;
    }
    // Bilinear interpolation between texel centres, repeating in azimuth and clamped at the poles
    const float theta = std::acos(std::min(std::max(direction.z, -1.f), 1.f));
    float phi = std::atan2(direction.y, direction.x);
    if (phi < 0.f) {
        phi += 2.f * PI_F;
    }
    const float u = phi / (2.f * PI_F) * float(width) - 0.5f;
    const float v = theta / PI_F * float(height) - 0.5f;
    const float u_floor = std::floor(u);
    const float v_floor = std::floor(v);
    const float fu = u - u_floor;
    const float fv = v - v_floor;
    const uint column0 = uint((int(u_floor) % int(width) + int(width)) % int(width));
    const uint column1 = (column0 + 1) % width;
    // With an even number of rows the horizon lies between two rows; interpolation stays on the side of the direction, since a sky map
    // changes abruptly there from sky to ground
    int first_row = 0;
    int last_row = int(height) - 1;
    if (height % 2 == 0) {
        if (direction.z >= 0.f) {
            last_row = int(height / 2) - 1;
        } else {
            first_row = int(height / 2);
        }
    }
    const uint row0 = uint(std::min(std::max(int(v_floor), first_row), last_row));
    const uint row1 = uint(std::min(std::max(int(v_floor) + 1, first_row), last_row));
    const vec3 &t00 = texels[size_t(row0) * width + column0];
    const vec3 &t01 = texels[size_t(row0) * width + column1];
    const vec3 &t10 = texels[size_t(row1) * width + column0];
    const vec3 &t11 = texels[size_t(row1) * width + column1];
    return (1.f - fv) * ((1.f - fu) * t00 + fu * t01) + fv * ((1.f - fu) * t10 + fu * t11);
}

vec3 PathTracerEnvironment::sample(float u1, float u2, float &pdf) const {
    if (!is_map) {
        // Uniform over the sphere, which is exact importance sampling for a uniform environment
        const float z = 1.f - 2.f * u1;
        const float radius = std::sqrt(std::max(0.f, 1.f - z * z));
        const float phi = 2.f * PI_F * u2;
        pdf = 1.f / (4.f * PI_F);
        return make_vec3(radius * std::cos(phi), radius * std::sin(phi), z);
    }
    // Row from the marginal distribution, then column within the row; what is left of each random number places the direction in the texel
    const uint row = uint(std::min(size_t(std::upper_bound(row_cdf.begin(), row_cdf.end(), u1) - row_cdf.begin()), size_t(height)) - 1);
    const float row_low = row_cdf[row];
    const float row_high = row_cdf[row + 1];
    const float within_row = (row_high > row_low) ? std::min(std::max((u1 - row_low) / (row_high - row_low), 0.f), 1.f) : 0.5f;
    const auto columns_begin = column_cdf.begin() + std::ptrdiff_t(size_t(row) * (width + 1));
    const uint column = uint(std::min(size_t(std::upper_bound(columns_begin, columns_begin + std::ptrdiff_t(width + 1), u2) - columns_begin), size_t(width)) - 1);
    const float column_low = column_cdf[size_t(row) * (width + 1) + column];
    const float column_high = column_cdf[size_t(row) * (width + 1) + column + 1];
    const float within_column = (column_high > column_low) ? std::min(std::max((u2 - column_low) / (column_high - column_low), 0.f), 1.f) : 0.5f;

    // Uniform in solid angle within the texel: uniform in azimuth and in cos(theta)
    const float cos_top = std::cos(PI_F * float(row) / float(height));
    const float cos_bottom = std::cos(PI_F * float(row + 1) / float(height));
    const float cos_theta = cos_top - within_row * (cos_top - cos_bottom);
    const float sin_theta = std::sqrt(std::max(0.f, 1.f - cos_theta * cos_theta));
    const float phi = 2.f * PI_F * (float(column) + within_column) / float(width);
    pdf = texel_probability[size_t(row) * width + column] / texelSolidAngle(row);
    return make_vec3(sin_theta * std::cos(phi), sin_theta * std::sin(phi), cos_theta);
}

float PathTracerEnvironment::pdf(const vec3 &direction) const {
    if (!is_map) {
        return 1.f / (4.f * PI_F);
    }
    uint row, column;
    texelOf(direction, row, column);
    return texel_probability[size_t(row) * width + column] / texelSolidAngle(row);
}

float PathTracerEnvironment::samplingWeight() const {
    return horizontal_irradiance_luminance;
}

vec3 PathTracerEnvironment::horizonRadiance(const vec3 &direction) const {
    if (!is_map) {
        return uniform_radiance;
    }
    // The last row whose texels lie wholly above the horizon (rows are evenly spaced in polar angle from the zenith), linear in azimuth
    const uint row = height / 2 - 1;
    float phi = std::atan2(direction.y, direction.x);
    if (phi < 0.f) {
        phi += 2.f * PI_F;
    }
    const float u = phi / (2.f * PI_F) * float(width) - 0.5f;
    const float u_floor = std::floor(u);
    const float fu = u - u_floor;
    const uint column0 = uint((int(u_floor) % int(width) + int(width)) % int(width));
    const uint column1 = (column0 + 1) % width;
    return (1.f - fu) * texels[size_t(row) * width + column0] + fu * texels[size_t(row) * width + column1];
}

PathTracer::PathTracer(Context *context_ptr) : context(context_ptr) {
    if (context == nullptr) {
        helios_runtime_error("ERROR (PathTracer::PathTracer): The Context pointer is null.");
    }
    backend = createCollisionDetectionRayBackend(context);
}

PathTracer::PathTracer(Context *context_ptr, std::unique_ptr<PathTracerRayBackend> backend_ptr) : context(context_ptr), backend(std::move(backend_ptr)) {
    if (context == nullptr) {
        helios_runtime_error("ERROR (PathTracer::PathTracer): The Context pointer is null.");
    }
    if (backend == nullptr) {
        helios_runtime_error("ERROR (PathTracer::PathTracer): The ray-tracing backend is null.");
    }
}

PathTracer::~PathTracer() = default;

void PathTracer::setScene(const std::vector<PathTracerPrimitive> &primitives) {
    records.clear();
    record_of_UUID.clear();

    std::vector<uint> scene_UUIDs;
    scene_UUIDs.reserve(primitives.size());
    records.reserve(primitives.size());
    for (const PathTracerPrimitive &primitive: primitives) {
        const uint UUID = primitive.UUID;
        if (!context->doesPrimitiveExist(UUID)) {
            helios_runtime_error("ERROR (PathTracer::setScene): Primitive " + std::to_string(UUID) + " does not exist in the Context.");
        }
        if (UUID >= record_of_UUID.size()) {
            record_of_UUID.resize(size_t(UUID) + 1, 0);
        }
        if (record_of_UUID[UUID] != 0) {
            helios_runtime_error("ERROR (PathTracer::setScene): Primitive " + std::to_string(UUID) + " is listed more than once. List each primitive once with its appearance.");
        }

        ShadingRecord record;
        record.UUID = UUID;
        record.type = context->getPrimitiveType(UUID);
        record.vertices = context->getPrimitiveVertices(UUID);
        record.linear_color = make_RGBcolor(srgbToLinear(primitive.color.r), srgbToLinear(primitive.color.g), srgbToLinear(primitive.color.b));
        record.material = primitive.material;
        const PathTracerMaterial &material = primitive.material;
        for (const float value: {material.roughness, material.specular, material.transmission, material.transmission_color.x, material.transmission_color.y, material.transmission_color.z}) {
            if (!(value >= 0.f && value <= 1.f)) {
                helios_runtime_error("ERROR (PathTracer::setScene): The material of primitive " + std::to_string(UUID) + " has a roughness, specular, transmission or transmission color component of " + std::to_string(value) +
                                     "; each must lie between 0 and 1.");
            }
        }
        if (record.type == PRIMITIVE_TYPE_VOXEL && material.transmission > 0.f) {
            helios_runtime_error("ERROR (PathTracer::setScene): Primitive " + std::to_string(UUID) + " is a voxel with transmission above 0. Transmission is through thin sheets (patches and triangles); a voxel is a closed box.");
        }
        if (primitive.use_normal_map) {
            record.normal_map = context->getMaterialNormalMapTexels(context->getPrimitiveMaterialID(UUID));
        }
        if (record.normal_map != nullptr && record.type == PRIMITIVE_TYPE_VOXEL) {
            helios_runtime_error("ERROR (PathTracer::setScene): Primitive " + std::to_string(UUID) + " is a voxel with a normal map, which the path tracer does not support. Clear the voxel's normal map.");
        }
        if (primitive.use_texture_color || record.normal_map != nullptr) {
            const std::string what = primitive.use_texture_color ? "to be colored by its texture" : "normal mapped";
            if (primitive.use_texture_color && context->getPrimitiveColorTextureFile(UUID).empty()) {
                helios_runtime_error("ERROR (PathTracer::setScene): Primitive " + std::to_string(UUID) + " is to be colored by its texture, but it has none. Set use_texture_color to false for it.");
            }
            if (record.type == PRIMITIVE_TYPE_VOXEL) {
                helios_runtime_error("ERROR (PathTracer::setScene): Primitive " + std::to_string(UUID) + " is a voxel colored by a texture, which the path tracer does not support yet. Set use_texture_color to false for it.");
            }
            record.uvs = context->getPrimitiveTextureUV(UUID);
            if (record.uvs.empty() && record.type == PRIMITIVE_TYPE_PATCH) {
                // A patch without (u,v) coordinates maps the whole image, as the Visualizer and the transparency test draw it
                record.uvs = {make_vec2(0, 0), make_vec2(1, 0), make_vec2(1, 1), make_vec2(0, 1)};
            }
            const size_t expected_uv_count = (record.type == PRIMITIVE_TYPE_PATCH) ? 4 : 3;
            if (record.uvs.size() != expected_uv_count) {
                helios_runtime_error("ERROR (PathTracer::setScene): Primitive " + std::to_string(UUID) + " is " + what + " but has " + std::to_string(record.uvs.size()) + " texture (u,v) coordinates instead of " + std::to_string(expected_uv_count) +
                                     ".");
            }
            if (primitive.use_texture_color) {
                record.color_texture = loadTexture(context->getPrimitiveColorTextureFile(UUID));
            }
        }

        if (record.type == PRIMITIVE_TYPE_PATCH || record.type == PRIMITIVE_TYPE_TRIANGLE) {
            // The orientation of the Context and of the radiation model: cross(v1 - v0, v3 - v0) for a patch (BL, BR, TR, TL), cross(v1 - v0, v2 - v0) for a triangle
            const std::vector<vec3> &v = record.vertices;
            const vec3 normal = cross(v[1] - v[0], (record.type == PRIMITIVE_TYPE_PATCH ? v[3] : v[2]) - v[0]);
            const float length = normal.magnitude();
            record.facet_normal = (length > 0.f) ? normal / length : make_vec3(0, 0, 1);
            if (record.normal_map != nullptr) {
                // The tangent frame of the Visualizer's OpenGL view and the radiation model (any three corners of a patch give the same affine frame)
                record.has_tangent_frame = computeTangentFrame(v[0], v[1], v[2], record.uvs[0], record.uvs[1], record.uvs[2], record.dPdu, record.dPdv);
            }
        }

        records.push_back(std::move(record));
        record_of_UUID[UUID] = static_cast<uint>(records.size()); // index plus one
        scene_UUIDs.push_back(UUID);
    }

    // The backend's structure depends only on the primitives' geometry and texture transparency, so it is kept when the same primitives
    // are listed and none of them has changed since it was built (appearance alone is in the shading records, rebuilt above)
    const uint64_t previous_mark = context_modification_mark;
    const std::vector<uint> modified_UUIDs = context->getModifiedUUIDs(context_modification_mark);
    std::sort(scene_UUIDs.begin(), scene_UUIDs.end());
    if (scene_UUIDs.empty()) {
        backend_built = false; // nothing to trace
        built_UUIDs.clear();
        return;
    }
    bool rebuild = !backend_built || scene_UUIDs != built_UUIDs;
    for (size_t i = 0; i < modified_UUIDs.size() && !rebuild; i++) {
        rebuild = std::binary_search(scene_UUIDs.begin(), scene_UUIDs.end(), modified_UUIDs[i]);
    }
    if (!rebuild) {
        // A deleted scene primitive could not have been listed again, so this only guards a UUID reused after deletion
        const std::vector<uint> deleted_UUIDs = context->getDeletedUUIDs(previous_mark);
        for (size_t i = 0; i < deleted_UUIDs.size() && !rebuild; i++) {
            rebuild = std::binary_search(scene_UUIDs.begin(), scene_UUIDs.end(), deleted_UUIDs[i]);
        }
    }
    if (rebuild) {
        backend_built = false;
        backend->build(scene_UUIDs);
        built_UUIDs = scene_UUIDs;
        backend_built = true;
    }
}

size_t PathTracer::getScenePrimitiveCount() const {
    return records.size();
}

int PathTracer::loadTexture(const std::string &texture_file) {
    const auto existing = texture_of_file.find(texture_file);
    if (existing != texture_of_file.end()) {
        return existing->second;
    }

    LinearTexture texture;
    const std::string extension = lowerCaseExtension(texture_file);
    if (extension == ".png") {
        std::vector<RGBAcolor> pixels;
        readPNG(texture_file, texture.width, texture.height, pixels);
        texture.texels.resize(pixels.size());
        for (size_t i = 0; i < pixels.size(); i++) {
            texture.texels[i] = make_RGBcolor(srgbToLinear(pixels[i].r), srgbToLinear(pixels[i].g), srgbToLinear(pixels[i].b));
        }
    } else if (extension == ".jpg" || extension == ".jpeg") {
        std::vector<RGBcolor> pixels;
        readJPEG(texture_file, texture.width, texture.height, pixels);
        texture.texels.resize(pixels.size());
        for (size_t i = 0; i < pixels.size(); i++) {
            texture.texels[i] = make_RGBcolor(srgbToLinear(pixels[i].r), srgbToLinear(pixels[i].g), srgbToLinear(pixels[i].b));
        }
    } else {
        helios_runtime_error("ERROR (PathTracer::loadTexture): Texture file '" + texture_file + "' is not a PNG or JPEG image.");
    }
    if (texture.width == 0 || texture.height == 0 || texture.texels.size() != size_t(texture.width) * texture.height) {
        helios_runtime_error("ERROR (PathTracer::loadTexture): Texture file '" + texture_file + "' holds no image data.");
    }

    textures.push_back(std::move(texture));
    const int index = static_cast<int>(textures.size()) - 1;
    texture_of_file[texture_file] = index;
    return index;
}

void PathTracer::cameraBasis(const PathTracerCamera &camera, vec3 &forward, vec3 &right, vec3 &up) {
    if (camera.resolution.x == 0 || camera.resolution.y == 0) {
        helios_runtime_error("ERROR (PathTracer): The camera resolution is " + std::to_string(camera.resolution.x) + " x " + std::to_string(camera.resolution.y) + " pixels; both must be positive.");
    }
    if (!(camera.vertical_fov_degrees > 0.f && camera.vertical_fov_degrees < 180.f)) {
        helios_runtime_error("ERROR (PathTracer): The camera field of view is " + std::to_string(camera.vertical_fov_degrees) + " degrees; it must lie strictly between 0 and 180.");
    }
    forward = camera.lookat - camera.position;
    const float forward_length = forward.magnitude();
    if (!(forward_length > 1e-9f)) {
        helios_runtime_error("ERROR (PathTracer): The camera looks at its own position, so it has no viewing direction. Give a look-at point different from the camera position.");
    }
    const float up_length = camera.up.magnitude();
    // The tolerance of Visualizer::cameraUpVector(), so that the two accept the same cameras
    if (!(up_length > 0.f) || cross(forward, camera.up).magnitude() <= 1e-6f * forward_length * up_length) {
        helios_runtime_error("ERROR (PathTracer): The camera up direction is zero or parallel to the viewing direction, so it does not fix the camera's roll. Give an up direction perpendicular to the view.");
    }
    // The basis of glm::lookAt(), which the Visualizer's view matrix is built with
    forward = forward / forward_length;
    right = cross(forward, camera.up);
    right = right / right.magnitude();
    up = cross(right, forward);
}

vec2 PathTracer::surfaceUV(const ShadingRecord &record, const vec3 &point) {
    // The same mapping as CollisionDetection::isHitTexelOpaque(), so that a texel's color and its transparency agree
    const std::vector<vec3> &v = record.vertices;
    const std::vector<vec2> &uv = record.uvs;
    if (record.type == PRIMITIVE_TYPE_PATCH) {
        // Patch corners are (BL, BR, TR, TL); project the point onto the (BL->BR, BL->TL) basis
        const vec3 e1 = v[1] - v[0];
        const vec3 e2 = v[3] - v[0];
        const vec3 d = point - v[0];
        const float e1_sq = e1 * e1;
        const float e2_sq = e2 * e2;
        const float s = std::min(std::max((e1_sq > 0.f) ? (d * e1) / e1_sq : 0.f, 0.f), 1.f);
        const float t = std::min(std::max((e2_sq > 0.f) ? (d * e2) / e2_sq : 0.f, 0.f), 1.f);
        return (1.f - s) * (1.f - t) * uv[0] + s * (1.f - t) * uv[1] + s * t * uv[2] + (1.f - s) * t * uv[3];
    }
    // Triangle: barycentric coordinates of the point
    const vec3 e1 = v[1] - v[0];
    const vec3 e2 = v[2] - v[0];
    const vec3 d = point - v[0];
    const float dot11 = e1 * e1;
    const float dot12 = e1 * e2;
    const float dot22 = e2 * e2;
    const float denominator = dot11 * dot22 - dot12 * dot12;
    if (std::fabs(denominator) < 1e-20f) {
        return uv[0]; // degenerate triangle: it has no area to be seen on
    }
    const float beta = (dot22 * (d * e1) - dot12 * (d * e2)) / denominator;
    const float gamma = (dot11 * (d * e2) - dot12 * (d * e1)) / denominator;
    return uv[0] + beta * (uv[1] - uv[0]) + gamma * (uv[2] - uv[0]);
}

RGBcolor PathTracer::surfaceAlbedo(const ShadingRecord &record, const vec3 &point) const {
    if (record.color_texture < 0) {
        return record.linear_color;
    }
    const LinearTexture &texture = textures[record.color_texture];
    vec2 uv = surfaceUV(record, point);
    // Repeat the image outside [0,1), as the transparency test does
    uv.x -= std::floor(uv.x);
    uv.y -= std::floor(uv.y);
    // Bilinear interpolation between texel centres; image row 0 is the top, where v = 1
    const float x = uv.x * float(texture.width) - 0.5f;
    const float y = (1.f - uv.y) * float(texture.height) - 0.5f;
    const float x_floor = std::floor(x);
    const float y_floor = std::floor(y);
    const float fx = x - x_floor;
    const float fy = y - y_floor;
    auto wrap = [](int coordinate, uint size) { return static_cast<size_t>(((coordinate % int(size)) + int(size)) % int(size)); };
    const size_t x0 = wrap(int(x_floor), texture.width);
    const size_t x1 = wrap(int(x_floor) + 1, texture.width);
    const size_t y0 = wrap(int(y_floor), texture.height);
    const size_t y1 = wrap(int(y_floor) + 1, texture.height);
    const RGBcolor &c00 = texture.texels[y0 * texture.width + x0];
    const RGBcolor &c10 = texture.texels[y0 * texture.width + x1];
    const RGBcolor &c01 = texture.texels[y1 * texture.width + x0];
    const RGBcolor &c11 = texture.texels[y1 * texture.width + x1];
    auto blend = [&](float a00, float a10, float a01, float a11) { return (1.f - fy) * ((1.f - fx) * a00 + fx * a10) + fy * ((1.f - fx) * a01 + fx * a11); };
    return make_RGBcolor(blend(c00.r, c10.r, c01.r, c11.r), blend(c00.g, c10.g, c01.g, c11.g), blend(c00.b, c10.b, c01.b, c11.b));
}

vec3 PathTracer::surfaceShadingNormal(const ShadingRecord &record, const vec3 &point) {
    if (record.normal_map == nullptr || !record.has_tangent_frame) {
        return record.facet_normal;
    }
    const vec3 tangent_normal = record.normal_map->sampleBilinear(surfaceUV(record, point));
    return applyTangentSpaceNormal(tangent_normal, record.dPdu, record.dPdv, record.facet_normal);
}

vec3 PathTracer::cameraRayDirection(const PathTracerCamera &camera, const vec3 &forward, const vec3 &right, const vec3 &up, float column, float row) {
    // The projection of Visualizer::updatePerspectiveTransformation(): normalized device coordinates run from -1 at the left (bottom)
    // to +1 at the right (top), the principal point is where the optical axis lands, and a point at depth d along the viewing direction
    // and offsets (a, b) d along right and up lands at x = principal_x + a / (aspect tan(fov/2)), y = principal_y + b / tan(fov/2).
    const float width = float(camera.resolution.x);
    const float height = float(camera.resolution.y);
    const float tan_half_fov = std::tan(0.5f * deg2rad(camera.vertical_fov_degrees));
    float principal_x = 0.f, principal_y = 0.f;
    if (camera.principal_point_set) {
        principal_x = 2.f * camera.principal_point.x / width - 1.f;
        principal_y = 1.f - 2.f * camera.principal_point.y / height;
    }
    const float x_ndc = 2.f * column / width - 1.f;
    const float y_ndc = 1.f - 2.f * row / height;
    const float a = (x_ndc - principal_x) * (width / height) * tan_half_fov;
    const float b = (y_ndc - principal_y) * tan_half_fov;
    return forward + a * right + b * up;
}

void PathTracer::renderFirstHit(const PathTracerCamera &camera, PathTracerFirstHit &result) {
    vec3 forward, right, up;
    cameraBasis(camera, forward, right, up);

    const uint width = camera.resolution.x;
    const uint height = camera.resolution.y;
    const size_t pixel_count = size_t(width) * height;
    result.albedo.assign(pixel_count, make_RGBcolor(0, 0, 0));
    result.pixel_UUIDs.assign(pixel_count, 0);
    result.depth.assign(pixel_count, -1.f);
    result.normal.assign(pixel_count, make_vec3(0, 0, 0));
    if (!backend_built) {
        return; // empty scene
    }

    std::vector<vec3> origins(pixel_count, camera.position);
    std::vector<vec3> directions(pixel_count);
#pragma omp parallel for
    for (long long pixel = 0; pixel < static_cast<long long>(pixel_count); pixel++) {
        const uint row = static_cast<uint>(pixel / width);
        const uint column = static_cast<uint>(pixel % width);
        // Unit length along the viewing direction, so depth = distance / |direction|
        directions[pixel] = cameraRayDirection(camera, forward, right, up, float(column) + 0.5f, float(row) + 0.5f);
    }

    std::vector<float> hit_distance(pixel_count);
    std::vector<vec3> hit_normal(pixel_count);
    std::vector<uint> hit_UUID(pixel_count);
    backend->traceNearest(origins.data(), directions.data(), pixel_count, hit_distance.data(), hit_normal.data(), hit_UUID.data());

    // An exception cannot leave an OpenMP parallel region, so a hit on a primitive outside the scene is recorded and raised afterwards
    uint UUID_outside_scene = MISS_UUID;
#pragma omp parallel for schedule(dynamic, 64)
    for (long long pixel = 0; pixel < static_cast<long long>(pixel_count); pixel++) {
        const uint UUID = hit_UUID[pixel];
        if (UUID == MISS_UUID) {
            continue;
        }
        if (UUID >= record_of_UUID.size() || record_of_UUID[UUID] == 0) {
#pragma omp critical(path_tracer_outside_scene)
            UUID_outside_scene = UUID;
            continue;
        }
        const ShadingRecord &record = records[record_of_UUID[UUID] - 1];
        const float direction_length = directions[pixel].magnitude();
        const vec3 hit_point = camera.position + (hit_distance[pixel] / direction_length) * directions[pixel];
        result.pixel_UUIDs[pixel] = UUID + 1;
        result.depth[pixel] = hit_distance[pixel] / direction_length;
        result.albedo[pixel] = surfaceAlbedo(record, hit_point);
        vec3 normal = (record.type == PRIMITIVE_TYPE_VOXEL) ? hit_normal[pixel] : surfaceShadingNormal(record, hit_point);
        const float facet_side = ((record.type == PRIMITIVE_TYPE_VOXEL) ? hit_normal[pixel] : record.facet_normal) * directions[pixel];
        if (facet_side > 0.f) {
            normal = -1.f * normal; // the face seen is the facet's back, whose shading normal is the negation
        }
        result.normal[pixel] = normal;
    }
    if (UUID_outside_scene != MISS_UUID) {
        helios_runtime_error("ERROR (PathTracer::renderFirstHit): A ray hit primitive " + std::to_string(UUID_outside_scene) + ", which is not in the scene given to setScene(). This is a bug in the path tracer.");
    }
}

std::vector<vec3> PathTracerFeatures::radiance() const {
    if (samples_per_pixel == 0) {
        helios_runtime_error("ERROR (PathTracerFeatures::radiance): The features hold no render (0 samples per pixel); fill them with PathTracer::renderRadiance() first.");
    }
    if (surface_samples.size() != surface.size() || sky.size() != surface.size()) {
        helios_runtime_error("ERROR (PathTracerFeatures::radiance): The surface sample counts (" + std::to_string(surface_samples.size()) + "), surface radiance (" + std::to_string(surface.size()) + ") and sky radiance (" +
                             std::to_string(sky.size()) + ") must have one entry per pixel each.");
    }
    std::vector<vec3> result(surface.size());
    const float inverse_samples = 1.f / float(samples_per_pixel);
    for (size_t pixel = 0; pixel < result.size(); pixel++) {
        const float coverage = float(surface_samples[pixel]) * inverse_samples;
        result[pixel] = coverage * surface[pixel] + (1.f - coverage) * sky[pixel];
    }
    return result;
}

void PathTracer::renderRadiance(const PathTracerCamera &camera, const PathTracerLighting &lighting, const PathTracerRenderSettings &settings, std::vector<vec3> &radiance, PathTracerFeatures *features) {
    vec3 forward, right, up;
    cameraBasis(camera, forward, right, up);
    if (settings.samples_per_pixel == 0) {
        helios_runtime_error("ERROR (PathTracer::renderRadiance): The number of samples per pixel must be at least 1.");
    }
    if (!(camera.aperture_diameter >= 0.f) || !std::isfinite(camera.aperture_diameter)) {
        helios_runtime_error("ERROR (PathTracer::renderRadiance): The aperture diameter is " + std::to_string(camera.aperture_diameter) + "; it must be finite and not negative.");
    }
    if (camera.aperture_diameter > 0.f && (!(camera.focus_distance > 0.f) || !std::isfinite(camera.focus_distance))) {
        helios_runtime_error("ERROR (PathTracer::renderRadiance): The focus distance is " + std::to_string(camera.focus_distance) + "; with an aperture it must be positive and finite.");
    }
    const PathTracerPixelFilter pixel_filter(settings.pixel_filter, settings.filter_width);
    const PathTracerEnvironment uniform_environment(lighting.sky_radiance);
    const PathTracerEnvironment &environment = (lighting.sky_map != nullptr) ? *lighting.sky_map : uniform_environment;
    const SunDisc sun(lighting);
    // Build the material tables now, outside the parallel shading loops
    static_cast<void>(pathtracer_material::coatAlbedo(1.f, 0.25f, 0.04f));

    const uint width = camera.resolution.x;
    const uint height = camera.resolution.y;
    const size_t pixel_count = size_t(width) * height;
    // Each sample's radiance is gathered per pixel (the surface part, from paths whose camera ray met a surface, and the sky part, from those
    // that left the scene), then added to the sums, so that the variance of each pixel's samples can be estimated
    std::vector<vec3> sample_surface(pixel_count), sample_sky(pixel_count);
    std::vector<char> sample_hit(pixel_count);
    std::vector<double> surface_r(pixel_count, 0.0), surface_g(pixel_count, 0.0), surface_b(pixel_count, 0.0), sky_r(pixel_count, 0.0), sky_g(pixel_count, 0.0), sky_b(pixel_count, 0.0);
    std::vector<uint> hit_samples(pixel_count, 0);
    // The guides, the direct sunlight and the noise sums are kept only when the features are asked for (they take about 150 bytes per pixel)
    const bool keep_features = features != nullptr;
    const size_t feature_count = keep_features ? pixel_count : 0;
    std::vector<vec3> sample_sun(feature_count), sample_albedo(feature_count), sample_normal(feature_count);
    std::vector<float> sample_depth(feature_count);
    std::vector<double> albedo_r(feature_count, 0.0), albedo_g(feature_count, 0.0), albedo_b(feature_count, 0.0), normal_x(feature_count, 0.0), normal_y(feature_count, 0.0), normal_z(feature_count, 0.0), depth_sum(feature_count, 0.0);
    std::vector<double> sun_r(feature_count, 0.0), sun_g(feature_count, 0.0), sun_b(feature_count, 0.0);
    std::vector<double> luminance_sum(feature_count, 0.0), luminance_square_sum(feature_count, 0.0);

    // Every surface point samples each light that shines -- one direction in the sun disc and one in the sky -- and continues the path by
    // sampling its scattering (reflection or transmission). The three estimates of the direct light are combined by multiple importance sampling (power heuristic, one
    // sample per strategy): a sample is weighted by its strategy's density squared over the sum of the squared densities of all the
    // strategies in use, for its direction. Sampling every light, rather than one chosen at random, keeps a sunlit surface from going dark
    // in the samples that would have chosen the sky. The radiance seen in a direction is that of the sky plus, inside the disc, the sun.
    const bool sun_shines = sun.enabled && sun.sampling_weight > 0.f;
    const bool sky_shines = environment.samplingWeight() > 0.f;
    const bool sample_lights = settings.sampling != PathTracerSampling::REFLECTION_ONLY;
    const bool count_escapes = settings.sampling != PathTracerSampling::LIGHT_ONLY;
    auto sunPdf = [&](const vec3 &direction) { return (sun_shines && sun.contains(direction)) ? 1.f / sun.solid_angle : 0.f; };
    auto skyPdf = [&](const vec3 &direction) { return sky_shines ? environment.pdf(direction) : 0.f; };
    auto misWeight = [&](float own_pdf, const vec3 &direction, float reflection_pdf) {
        const float sun_pdf = sample_lights ? sunPdf(direction) : 0.f;
        const float sky_pdf = sample_lights ? skyPdf(direction) : 0.f;
        const float reflected_pdf = count_escapes ? reflection_pdf : 0.f;
        const float denominator = sun_pdf * sun_pdf + sky_pdf * sky_pdf + reflected_pdf * reflected_pdf;
        return (denominator > 0.f) ? own_pdf * own_pdf / denominator : 0.f;
    };
    auto lightRadiance = [&](const vec3 &direction) {
        vec3 light = environment.radiance(direction);
        if (sun.contains(direction)) {
            light = light + sun.radiance;
        }
        return light;
    };

    struct PathState {
        uint pixel = 0;
        vec3 throughput; //!< Product of the path's reflection weights, (r, g, b) in (x, y, z) and not limited to [0,1] (Russian roulette divides it)
        float reflection_pdf = 0.f; //!< Density of the scattered direction this ray was sampled with, for multiple importance sampling
    };
    std::vector<vec3> origins, directions, next_origins, next_directions, shadow_origins, shadow_directions, packed_shadow_origins, packed_shadow_directions;
    std::vector<PathState> paths, next_paths;
    std::vector<char> continues, casts_shadow_ray;
    std::vector<uint32_t> packed_position;
    std::vector<vec3> shadow_contribution;
    std::vector<size_t> shadow_owner;
    std::vector<float> hit_distance;
    std::vector<vec3> hit_normal;
    std::vector<uint> hit_UUID;
    std::vector<uint8_t> shadow_occluded;

    for (uint sample = 0; sample < settings.samples_per_pixel; sample++) {
        // Camera rays through points distributed over and around each pixel as the pixel filter, from points on the lens aperture; the
        // pixel's sums of this sample start from zero
        paths.resize(pixel_count);
        origins.resize(pixel_count);
        directions.resize(pixel_count);
#pragma omp parallel for
        for (long long pixel = 0; pixel < static_cast<long long>(pixel_count); pixel++) {
            sample_surface[pixel] = make_vec3(0, 0, 0);
            sample_sky[pixel] = make_vec3(0, 0, 0);
            sample_hit[pixel] = 0;
            if (keep_features) {
                sample_sun[pixel] = make_vec3(0, 0, 0);
            }
            origins[pixel] = camera.position;
            const uint row = static_cast<uint>(pixel / width);
            const uint column = static_cast<uint>(pixel % width);
            const vec2 filter_u = pathTracerRandomPair(settings.seed, uint(pixel), sample, 0);
            const float offset_x = pixel_filter.sampleOffset(filter_u.x);
            const float offset_y = pixel_filter.sampleOffset(filter_u.y);
            const vec3 direction = cameraRayDirection(camera, forward, right, up, float(column) + 0.5f + offset_x, float(row) + 0.5f + offset_y);
            if (camera.aperture_diameter > 0.f) {
                // Thin lens: the ray passes through a point uniform on the aperture disc and through the point of the pinhole ray on the plane in focus
                const vec2 lens_u = pathTracerRandomPair(settings.seed, uint(pixel), sample, 2);
                const float u1 = lens_u.x;
                const float u2 = lens_u.y;
                const float radius = 0.5f * camera.aperture_diameter * std::sqrt(u1);
                const float angle = 2.f * PI_F * u2;
                const vec3 lens_point = camera.position + radius * std::cos(angle) * right + radius * std::sin(angle) * up;
                const vec3 focus_point = camera.position + camera.focus_distance * direction; // direction has a component of 1 along the view
                const vec3 through_lens = focus_point - lens_point;
                origins[pixel] = lens_point;
                directions[pixel] = through_lens / through_lens.magnitude();
            } else {
                directions[pixel] = direction / direction.magnitude();
            }
            paths[pixel] = {uint(pixel), make_vec3(1, 1, 1), 0.f};
        }

        for (uint vertex = 1; !paths.empty(); vertex++) {
            const size_t path_count = paths.size();
            hit_distance.resize(path_count);
            hit_normal.resize(path_count);
            hit_UUID.resize(path_count);
            if (backend_built) {
                backend->traceNearest(origins.data(), directions.data(), path_count, hit_distance.data(), hit_normal.data(), hit_UUID.data());
            } else {
                std::fill(hit_UUID.begin(), hit_UUID.end(), MISS_UUID); // empty scene
            }

            // Shadow rays in slots LIGHT_SLOT_COUNT * path + light
            shadow_origins.resize(LIGHT_SLOT_COUNT * path_count);
            shadow_directions.resize(LIGHT_SLOT_COUNT * path_count);
            shadow_contribution.resize(LIGHT_SLOT_COUNT * path_count);
            casts_shadow_ray.assign(LIGHT_SLOT_COUNT * path_count, 0);
            next_origins.resize(path_count);
            next_directions.resize(path_count);
            next_paths.resize(path_count);
            continues.assign(path_count, 0);

            // An exception cannot leave an OpenMP parallel region, so a hit on a primitive outside the scene is recorded and raised afterwards
            uint UUID_outside_scene = MISS_UUID;
            // Each path of this sample belongs to a different pixel, so each per-pixel sum is written by one thread
#pragma omp parallel for schedule(dynamic, 64) // paths differ widely in cost (sky misses, textured leaves), so threads take them in small batches
            for (long long i = 0; i < static_cast<long long>(path_count); i++) {
                const PathState &path = paths[i];
                const vec3 &direction = directions[i];
                const uint UUID = hit_UUID[i];

                if (UUID == MISS_UUID) {
                    // The ray leaves the scene. A camera ray sees the sky; a reflected ray brings light from the sky and the sun.
                    vec3 arriving;
                    if (vertex == 1) {
                        arriving = environment.radiance(direction);
                        if (lighting.sun_visible_to_camera && sun.contains(direction)) {
                            arriving = arriving + sun.radiance;
                        }
                        if (lighting.fade_below_horizon_for_camera && direction.z < 0.f) {
                            const float fade = std::max(0.f, 1.f + 2.5f * direction.z);
                            const vec3 blended = fade * environment.horizonRadiance(direction) + (1.f - fade) * arriving;
                            arriving = (fade * fade * fade) * blended;
                        }
                    } else if (count_escapes) {
                        arriving = misWeight(path.reflection_pdf, direction, path.reflection_pdf) * lightRadiance(direction);
                    } else {
                        continue;
                    }
                    const vec3 contribution = times(path.throughput, arriving);
                    if (vertex == 1) {
                        sample_sky[path.pixel] = contribution;
                    } else {
                        sample_surface[path.pixel] = sample_surface[path.pixel] + contribution;
                    }
                    continue;
                }

                if (vertex - 1 > settings.max_bounces) { // written so that max_bounces = UINT_MAX does not wrap around
                    continue; // the path has reflected as often as allowed; this ray was traced only for light it might bring from the sky
                }
                if (UUID >= record_of_UUID.size() || record_of_UUID[UUID] == 0) {
#pragma omp critical(path_tracer_outside_scene)
                    UUID_outside_scene = UUID;
                    continue;
                }
                const ShadingRecord &record = records[record_of_UUID[UUID] - 1];
                const vec3 point = origins[i] + hit_distance[i] * direction;
                // The facet normal from the vertices (a voxel's face normal from the hit), which decides reflection from transmission
                const vec3 facet_normal = (record.type == PRIMITIVE_TYPE_VOXEL) ? hit_normal[i] : record.facet_normal;
                const RGBcolor albedo_color = surfaceAlbedo(record, point);
                const vec3 albedo = make_vec3(albedo_color.r, albedo_color.g, albedo_color.b);
                const vec3 shading_normal = (record.type == PRIMITIVE_TYPE_VOXEL) ? facet_normal : surfaceShadingNormal(record, point);
                const PathTracerBSDF bsdf(record.material, albedo, facet_normal, shading_normal, -1.f * direction);
                if (vertex == 1) {
                    sample_hit[path.pixel] = 1;
                }
                if (vertex == 1 && keep_features) {
                    // Guides of the surface the camera ray met: its albedo, its shading normal on the side seen, and its depth along the view
                    sample_albedo[path.pixel] = albedo;
                    sample_normal[path.pixel] = (facet_normal * direction > 0.f) ? -1.f * shading_normal : shading_normal;
                    sample_depth[path.pixel] = hit_distance[i] * (direction * forward);
                }
                const vec3 front = bsdf.frontNormal();
                // Lift new rays off the surface, on the side they leave from, by an amount that grows with the coordinates so that rounding
                // does not make them hit it again
                const float offset = 1e-5f * (1.f + std::max(std::fabs(point.x), std::max(std::fabs(point.y), std::fabs(point.z))));
                auto leavingPoint = [&](const vec3 &leaving_direction) { return point + ((leaving_direction * front >= 0.f) ? offset : -offset) * front; };

                // Light sampling: one direction in the sun disc and one in the sky, each tested for occlusion by a shadow ray
                if (sample_lights) {
                    for (size_t slot = 0; slot < LIGHT_SLOT_COUNT; slot++) {
                        if ((slot == SUN_SLOT && !sun_shines) || (slot == SKY_SLOT && !sky_shines)) {
                            continue;
                        }
                        vec3 light_direction;
                        float own_pdf;
                        if (slot == SUN_SLOT) {
                            const vec2 sun_u = pathTracerRandomPair(settings.seed, path.pixel, sample, vertexDimension(vertex, SUN_U1));
                            light_direction = sun.sample(sun_u.x, sun_u.y);
                            own_pdf = sunPdf(light_direction);
                        } else {
                            float sampled_pdf;
                            const vec2 sky_u = pathTracerRandomPair(settings.seed, path.pixel, sample, vertexDimension(vertex, SKY_U1));
                            light_direction = environment.sample(sky_u.x, sky_u.y, sampled_pdf);
                            own_pdf = skyPdf(light_direction);
                        }
                        if (!(own_pdf > 0.f)) {
                            continue;
                        }
                        float scattering_pdf;
                        const vec3 scattering = bsdf.evaluate(light_direction, scattering_pdf);
                        if (!(scattering.x > 0.f || scattering.y > 0.f || scattering.z > 0.f)) {
                            continue;
                        }
                        const float weight = misWeight(own_pdf, light_direction, scattering_pdf);
                        const vec3 contribution = (weight / own_pdf) * times(times(path.throughput, scattering), lightRadiance(light_direction));
                        if (contribution.x > 0.f || contribution.y > 0.f || contribution.z > 0.f) {
                            const size_t shadow_slot = LIGHT_SLOT_COUNT * size_t(i) + slot;
                            shadow_origins[shadow_slot] = leavingPoint(light_direction);
                            shadow_directions[shadow_slot] = light_direction;
                            shadow_contribution[shadow_slot] = contribution;
                            casts_shadow_ray[shadow_slot] = 1;
                        }
                    }
                }

                // Scattering sampling: continue the path in a direction drawn from the material, weighted by its value over its density
                vec3 scattered, scattering_weight;
                float scattered_pdf;
                const vec2 reflection_u = pathTracerRandomPair(settings.seed, path.pixel, sample, vertexDimension(vertex, REFLECTION_U1));
                if (!bsdf.sample(pathTracerRandom(settings.seed, path.pixel, sample, vertexDimension(vertex, LOBE)), reflection_u.x, reflection_u.y, scattered, scattering_weight, scattered_pdf)) {
                    continue;
                }
                vec3 throughput = times(path.throughput, scattering_weight);
                if (vertex >= 3) {
                    // Russian roulette: continue with probability q and divide by it, which leaves the expected value unchanged
                    const float survival = std::min(0.95f, std::max(throughput.x, std::max(throughput.y, throughput.z)));
                    if (pathTracerRandom(settings.seed, path.pixel, sample, vertexDimension(vertex, ROULETTE)) >= survival) {
                        continue;
                    }
                    throughput = throughput / survival;
                }
                if (!(throughput.x > 0.f || throughput.y > 0.f || throughput.z > 0.f)) {
                    continue;
                }
                next_origins[i] = leavingPoint(scattered);
                next_directions[i] = scattered;
                next_paths[i] = {path.pixel, throughput, scattered_pdf};
                continues[i] = 1;
            }
            if (UUID_outside_scene != MISS_UUID) {
                helios_runtime_error("ERROR (PathTracer::renderRadiance): A ray hit primitive " + std::to_string(UUID_outside_scene) + ", which is not in the scene given to setScene(). This is a bug in the path tracer.");
            }

            // Shadow rays: the sampled light reaches the surface unless something lies between them. The rays cast are packed for tracing,
            // and shadow_owner maps each packed ray back to its slot.
            const size_t slot_count = LIGHT_SLOT_COUNT * path_count;
            const size_t shadow_count = numberSetFlags(casts_shadow_ray, packed_position);
            packed_shadow_origins.resize(shadow_count);
            packed_shadow_directions.resize(shadow_count);
            shadow_owner.resize(shadow_count);
#pragma omp parallel for
            for (long long slot = 0; slot < static_cast<long long>(slot_count); slot++) {
                if (casts_shadow_ray[slot]) {
                    const uint32_t packed = packed_position[slot];
                    packed_shadow_origins[packed] = shadow_origins[slot];
                    packed_shadow_directions[packed] = shadow_directions[slot];
                    shadow_owner[packed] = size_t(slot);
                }
            }
            if (shadow_count > 0) {
                shadow_occluded.resize(shadow_count);
                if (backend_built) {
                    backend->traceOccluded(packed_shadow_origins.data(), packed_shadow_directions.data(), shadow_count, shadow_occluded.data());
                } else {
                    std::fill(shadow_occluded.begin(), shadow_occluded.end(), uint8_t(0));
                }
                // Mark each slot whose ray was blocked; casts_shadow_ray is reused for "lit"
#pragma omp parallel for
                for (long long packed = 0; packed < static_cast<long long>(shadow_count); packed++) {
                    if (shadow_occluded[packed] != 0) {
                        casts_shadow_ray[shadow_owner[packed]] = 0;
                    }
                }
                // Both slots of a path add to its pixel, so they are added in one iteration, in a fixed order
#pragma omp parallel for
                for (long long i = 0; i < static_cast<long long>(path_count); i++) {
                    for (size_t slot = LIGHT_SLOT_COUNT * size_t(i); slot < LIGHT_SLOT_COUNT * size_t(i + 1); slot++) {
                        if (!casts_shadow_ray[slot]) {
                            continue;
                        }
                        const uint pixel = paths[i].pixel;
                        sample_surface[pixel] = sample_surface[pixel] + shadow_contribution[slot];
                        if (keep_features && vertex == 1 && slot == LIGHT_SLOT_COUNT * size_t(i) + SUN_SLOT) {
                            sample_sun[pixel] = shadow_contribution[slot];
                        }
                    }
                }
            }

            // Keep the paths that continue, in order
            const size_t continuing = numberSetFlags(continues, packed_position);
#pragma omp parallel for
            for (long long i = 0; i < static_cast<long long>(path_count); i++) {
                if (continues[i]) {
                    const uint32_t kept = packed_position[i];
                    origins[kept] = next_origins[i];
                    directions[kept] = next_directions[i];
                    paths[kept] = next_paths[i];
                }
            }
            paths.resize(continuing);
            origins.resize(continuing);
            directions.resize(continuing);
        }

        // Add this sample to the sums. A radiance that is not finite would spoil its pixel (and, through the denoiser, its neighbourhood),
        // so it stops the render.
        long long non_finite = 0;
#pragma omp parallel for reduction(+ : non_finite)
        for (long long pixel = 0; pixel < static_cast<long long>(pixel_count); pixel++) {
            if (!sample_hit[pixel]) {
                if (!std::isfinite(sample_sky[pixel].x) || !std::isfinite(sample_sky[pixel].y) || !std::isfinite(sample_sky[pixel].z)) {
                    non_finite++;
                }
                sky_r[pixel] += double(sample_sky[pixel].x);
                sky_g[pixel] += double(sample_sky[pixel].y);
                sky_b[pixel] += double(sample_sky[pixel].z);
                continue;
            }
            const vec3 &value = sample_surface[pixel];
            if (!std::isfinite(value.x) || !std::isfinite(value.y) || !std::isfinite(value.z)) {
                non_finite++;
            }
            surface_r[pixel] += double(value.x);
            surface_g[pixel] += double(value.y);
            surface_b[pixel] += double(value.z);
            hit_samples[pixel]++;
            if (!keep_features) {
                continue;
            }
            const vec3 &albedo = sample_albedo[pixel];
            sun_r[pixel] += double(sample_sun[pixel].x);
            sun_g[pixel] += double(sample_sun[pixel].y);
            sun_b[pixel] += double(sample_sun[pixel].z);
            albedo_r[pixel] += double(albedo.x);
            albedo_g[pixel] += double(albedo.y);
            albedo_b[pixel] += double(albedo.z);
            normal_x[pixel] += double(sample_normal[pixel].x);
            normal_y[pixel] += double(sample_normal[pixel].y);
            normal_z[pixel] += double(sample_normal[pixel].z);
            depth_sum[pixel] += double(sample_depth[pixel]);
            // Each sample is divided by its own albedo, whereas the denoiser divides the pixel's mean radiance by its mean albedo; the two differ
            // only where a pixel spans surfaces of different color, which makes the noise estimate there approximate
            const vec3 indirect = value - sample_sun[pixel];
            const double demodulated = 0.2126 * indirect.x / std::max(albedo.x, PATH_TRACER_ALBEDO_FLOOR) + 0.7152 * indirect.y / std::max(albedo.y, PATH_TRACER_ALBEDO_FLOOR) + 0.0722 * indirect.z / std::max(albedo.z, PATH_TRACER_ALBEDO_FLOOR);
            luminance_sum[pixel] += demodulated;
            luminance_square_sum[pixel] += demodulated * demodulated;
        }
        if (non_finite > 0) {
            helios_runtime_error("ERROR (PathTracer::renderRadiance): Sample " + std::to_string(sample) + " gave a radiance that is not finite in " + std::to_string(non_finite) +
                                 " pixels. Check that the sky, sun and primitive colors are finite; otherwise this is a bug in the path tracer.");
        }
    }

    radiance.resize(pixel_count);
    const double inverse_samples = 1.0 / double(settings.samples_per_pixel);
    for (size_t pixel = 0; pixel < pixel_count; pixel++) {
        radiance[pixel] = make_vec3(float((surface_r[pixel] + sky_r[pixel]) * inverse_samples), float((surface_g[pixel] + sky_g[pixel]) * inverse_samples), float((surface_b[pixel] + sky_b[pixel]) * inverse_samples));
    }
    if (features != nullptr) {
        PathTracerFeatures &out = *features;
        out.samples_per_pixel = settings.samples_per_pixel;
        out.surface_samples = hit_samples;
        out.surface.assign(pixel_count, make_vec3(0, 0, 0));
        out.direct_sun.assign(pixel_count, make_vec3(0, 0, 0));
        out.sky.assign(pixel_count, make_vec3(0, 0, 0));
        out.albedo.assign(pixel_count, make_vec3(0, 0, 0));
        out.normal.assign(pixel_count, make_vec3(0, 0, 0));
        out.depth.assign(pixel_count, 0.f);
        out.demodulated_luminance_sum = luminance_sum;
        out.demodulated_luminance_square_sum = luminance_square_sum;
        for (size_t pixel = 0; pixel < pixel_count; pixel++) {
            const uint hits = hit_samples[pixel];
            const uint misses = settings.samples_per_pixel - hits;
            if (misses > 0) {
                out.sky[pixel] = make_vec3(float(sky_r[pixel] / misses), float(sky_g[pixel] / misses), float(sky_b[pixel] / misses));
            }
            if (hits > 0) {
                out.surface[pixel] = make_vec3(float(surface_r[pixel] / hits), float(surface_g[pixel] / hits), float(surface_b[pixel] / hits));
                out.direct_sun[pixel] = make_vec3(float(sun_r[pixel] / hits), float(sun_g[pixel] / hits), float(sun_b[pixel] / hits));
                out.albedo[pixel] = make_vec3(float(albedo_r[pixel] / hits), float(albedo_g[pixel] / hits), float(albedo_b[pixel] / hits));
                const vec3 normal = make_vec3(float(normal_x[pixel]), float(normal_y[pixel]), float(normal_z[pixel]));
                const float length = normal.magnitude();
                // Zero (which turns the normal stop off for the pixel) when its samples saw opposite faces in equal measure
                out.normal[pixel] = (length > 0.f) ? normal / length : make_vec3(0, 0, 0);
                out.depth[pixel] = float(depth_sum[pixel] / hits);
            }
        }
    }
}
