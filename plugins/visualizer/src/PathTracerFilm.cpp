/** \file "PathTracerFilm.cpp" View transforms and pixel filters of the Visualizer's path tracer.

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

#include "PathTracerFilm.h"

using namespace helios;

namespace {

    float encodeSrgb(float value) {
        if (!(value > 0.f)) {
            return 0.f;
        }
        if (value >= 1.f) {
            return 1.f; // exactly, where the formula rounds to 0.99999994
        }
        return (value <= 0.0031308f) ? 12.92f * value : 1.055f * std::pow(value, 1.f / 2.4f) - 0.055f;
    }

    // ---- AgX approximation ----
    // Fitted by benchmarks/pathtracer_vs_cycles/agx_fit (measure_agx.py, fit_agx.py) to Blender 4.0.2's "AgX" view transform (look "None",
    // display "sRGB", exposure 0), measured by passing 42,401 linear Rec. 709 colors through Blender's color management:
    //   display = sRGB_encode( clip( OUTPUT_MATRIX * curve( n( INPUT_MATRIX * linear ) ), 0, 1 ) ),
    //   n(v) = clip( (log2 v - AGX_LOG2_MINIMUM) / AGX_LOG2_RANGE, 0, 1 )   (middle grey 0.18 at n = 10 / 16.5),
    // where curve() interpolates AGX_CURVE, Blender's display-linear output for grey (measured exactly, since both matrices keep grey grey:
    // their rows sum to 1), and the matrices were fitted to the colored samples by least squares on the displayed values.
    constexpr float AGX_LOG2_MINIMUM = -12.47393f;
    constexpr float AGX_LOG2_RANGE = 16.5f;
    constexpr float AGX_INPUT_MATRIX[3][3] = {{0.600789858f, 0.309065938f, 0.090144205f}, {0.114490544f, 0.770746975f, 0.114762481f}, {0.089920098f, 0.185291470f, 0.724788432f}};
    constexpr float AGX_OUTPUT_MATRIX[3][3] = {{1.708970199f, -0.570031979f, -0.138938220f}, {-0.193227891f, 1.233966597f, -0.040738706f}, {-0.166434698f, -0.267053595f, 1.433488292f}};
    constexpr int AGX_CURVE_SIZE = 256;
    constexpr float AGX_CURVE[AGX_CURVE_SIZE] = {
            0.0000000f, 0.0000000f, 0.0000000f, 0.0000000f, 0.0000010f, 0.0000012f, 0.0000012f, 0.0000024f, 0.0000035f, 0.0000047f, 0.0000059f, 0.0000073f, 0.0000094f, 0.0000118f, 0.0000142f, 0.0000166f, 0.0000201f, 0.0000236f, 0.0000277f,
            0.0000319f, 0.0000371f, 0.0000424f, 0.0000477f, 0.0000541f, 0.0000618f, 0.0000694f, 0.0000770f, 0.0000859f, 0.0000949f, 0.0001059f, 0.0001171f, 0.0001289f, 0.0001419f, 0.0001548f, 0.0001689f, 0.0001854f, 0.0002029f, 0.0002206f,
            0.0002405f, 0.0002599f, 0.0002816f, 0.0003034f, 0.0003284f, 0.0003554f, 0.0003836f, 0.0004130f, 0.0004443f, 0.0004765f, 0.0005101f, 0.0005483f, 0.0005889f, 0.0006307f, 0.0006753f, 0.0007212f, 0.0007694f, 0.0008188f, 0.0008757f,
            0.0009361f, 0.0009984f, 0.0010640f, 0.0011316f, 0.0012012f, 0.0012729f, 0.0013572f, 0.0014449f, 0.0015354f, 0.0016307f, 0.0017277f, 0.0018294f, 0.0019334f, 0.0020563f, 0.0021826f, 0.0023147f, 0.0024511f, 0.0025910f, 0.0027360f,
            0.0028883f, 0.0030653f, 0.0032466f, 0.0034360f, 0.0036312f, 0.0038324f, 0.0040402f, 0.0042617f, 0.0045150f, 0.0047770f, 0.0050483f, 0.0053284f, 0.0056174f, 0.0059153f, 0.0062356f, 0.0066000f, 0.0069765f, 0.0073657f, 0.0077679f,
            0.0081820f, 0.0086081f, 0.0090751f, 0.0095989f, 0.0101409f, 0.0107003f, 0.0112773f, 0.0118720f, 0.0124834f, 0.0131670f, 0.0139217f, 0.0147033f, 0.0155077f, 0.0163367f, 0.0171944f, 0.0180744f, 0.0190752f, 0.0201634f, 0.0212906f,
            0.0224537f, 0.0236491f, 0.0248850f, 0.0261576f, 0.0276223f, 0.0291932f, 0.0308200f, 0.0324981f, 0.0342286f, 0.0360115f, 0.0378476f, 0.0399883f, 0.0422574f, 0.0445998f, 0.0470162f, 0.0495134f, 0.0520800f, 0.0547228f, 0.0578307f,
            0.0610839f, 0.0644340f, 0.0678894f, 0.0714574f, 0.0751254f, 0.0789153f, 0.0833498f, 0.0879302f, 0.0926515f, 0.0975235f, 0.1025361f, 0.1076939f, 0.1130717f, 0.1191578f, 0.1254220f, 0.1318815f, 0.1385324f, 0.1453643f, 0.1523996f,
            0.1596979f, 0.1674972f, 0.1755155f, 0.1837401f, 0.1921980f, 0.2008786f, 0.2097704f, 0.2187710f, 0.2277116f, 0.2368466f, 0.2462072f, 0.2557756f, 0.2655507f, 0.2755464f, 0.2854215f, 0.2950266f, 0.3048169f, 0.3147950f, 0.3249601f,
            0.3353153f, 0.3458594f, 0.3560573f, 0.3659551f, 0.3759924f, 0.3861917f, 0.3965640f, 0.4070798f, 0.4177725f, 0.4279101f, 0.4377797f, 0.4477593f, 0.4578727f, 0.4681264f, 0.4785123f, 0.4890319f, 0.4988512f, 0.5084398f, 0.5181358f,
            0.5279507f, 0.5378699f, 0.5478871f, 0.5580165f, 0.5673210f, 0.5764931f, 0.5857647f, 0.5951106f, 0.6045534f, 0.6140740f, 0.6236799f, 0.6323769f, 0.6410447f, 0.6497707f, 0.6585925f, 0.6674566f, 0.6763896f, 0.6853743f, 0.6934430f,
            0.7015503f, 0.7097175f, 0.7179300f, 0.7262094f, 0.7345306f, 0.7428111f, 0.7502993f, 0.7578417f, 0.7654335f, 0.7730395f, 0.7807195f, 0.7884297f, 0.7959998f, 0.8029294f, 0.8098940f, 0.8169248f, 0.8239598f, 0.8310302f, 0.8381616f,
            0.8450509f, 0.8514636f, 0.8578878f, 0.8643552f, 0.8708434f, 0.8773600f, 0.8839048f, 0.8901748f, 0.8960951f, 0.9020057f, 0.9079716f, 0.9139277f, 0.9199376f, 0.9259412f, 0.9316443f, 0.9370749f, 0.9425238f, 0.9479913f, 0.9534772f,
            0.9589894f, 0.9645283f, 0.9695844f, 0.9744104f, 0.9792163f, 0.9840702f, 0.9889037f, 0.9937855f, 0.9986468f};
    float agxCurve(float n) {
        const float position = std::min(std::max(n, 0.f), 1.f) * float(AGX_CURVE_SIZE - 1);
        const int lower = std::min(int(position), AGX_CURVE_SIZE - 2);
        const float fraction = position - float(lower);
        return (1.f - fraction) * AGX_CURVE[lower] + fraction * AGX_CURVE[lower + 1];
    }

    vec3 agxDisplayLinear(const vec3 &linear) {
        const float in[3] = {linear.x, linear.y, linear.z};
        float curved[3];
        for (int row = 0; row < 3; row++) {
            const float value = AGX_INPUT_MATRIX[row][0] * in[0] + AGX_INPUT_MATRIX[row][1] * in[1] + AGX_INPUT_MATRIX[row][2] * in[2];
            const float n = (std::log2(std::max(value, 1e-10f)) - AGX_LOG2_MINIMUM) / AGX_LOG2_RANGE;
            curved[row] = agxCurve(n);
        }
        vec3 out;
        out.x = AGX_OUTPUT_MATRIX[0][0] * curved[0] + AGX_OUTPUT_MATRIX[0][1] * curved[1] + AGX_OUTPUT_MATRIX[0][2] * curved[2];
        out.y = AGX_OUTPUT_MATRIX[1][0] * curved[0] + AGX_OUTPUT_MATRIX[1][1] * curved[1] + AGX_OUTPUT_MATRIX[1][2] * curved[2];
        out.z = AGX_OUTPUT_MATRIX[2][0] * curved[0] + AGX_OUTPUT_MATRIX[2][1] * curved[1] + AGX_OUTPUT_MATRIX[2][2] * curved[2];
        return out;
    }

    //! Blackman-Harris window (4-term) over [-width, width], peaking at 0
    double blackmanHarris(double offset, double width) {
        const double phase = 2.0 * 3.14159265358979323846 * (offset / (2.0 * width) + 0.5);
        return 0.35875 - 0.48829 * std::cos(phase) + 0.14128 * std::cos(2.0 * phase) - 0.01168 * std::cos(3.0 * phase);
    }

    constexpr int FILTER_TABLE_SIZE = 1024;

} // namespace

vec3 helios::pathTracerDisplayColor(const vec3 &linear, PathTracerViewTransform transform, float exposure_stops) {
    const vec3 exposed = std::pow(2.f, exposure_stops) * linear;
    const vec3 display_linear = (transform == PathTracerViewTransform::AGX) ? agxDisplayLinear(exposed) : exposed;
    return make_vec3(encodeSrgb(display_linear.x), encodeSrgb(display_linear.y), encodeSrgb(display_linear.z));
}

PathTracerPixelFilter::PathTracerPixelFilter(PathTracerPixelFilterType filter_type, float width) : type(filter_type) {
    if (type == PathTracerPixelFilterType::BOX) {
        return;
    }
    if (!(width > 0.f) || !std::isfinite(width)) {
        helios_runtime_error("ERROR (PathTracerPixelFilter): The filter width is " + std::to_string(width) + " pixels; it must be positive and finite.");
    }
    // Cumulative distribution of the window on a fine grid (trapezoids), inverted at evenly spaced probabilities
    constexpr int grid = 4096;
    std::vector<double> cdf(grid + 1, 0.0);
    const double step = 2.0 * double(width) / grid;
    for (int i = 0; i < grid; i++) {
        const double a = -double(width) + i * step;
        cdf[i + 1] = cdf[i] + 0.5 * (blackmanHarris(a, width) + blackmanHarris(a + step, width)) * step;
    }
    inverse_cdf.resize(FILTER_TABLE_SIZE);
    int segment = 0;
    for (int k = 0; k < FILTER_TABLE_SIZE; k++) {
        const double target = cdf[grid] * double(k) / double(FILTER_TABLE_SIZE - 1);
        while (segment < grid - 1 && cdf[segment + 1] < target) {
            segment++;
        }
        const double span = cdf[segment + 1] - cdf[segment];
        const double fraction = (span > 0.0) ? std::min(std::max((target - cdf[segment]) / span, 0.0), 1.0) : 0.0;
        inverse_cdf[k] = float(-double(width) + (segment + fraction) * step);
    }
}

float PathTracerPixelFilter::sampleOffset(float u) const {
    if (type == PathTracerPixelFilterType::BOX) {
        return u - 0.5f;
    }
    const float position = std::min(std::max(u, 0.f), 1.f) * float(FILTER_TABLE_SIZE - 1);
    const int lower = std::min(int(position), FILTER_TABLE_SIZE - 2);
    const float fraction = position - float(lower);
    return (1.f - fraction) * inverse_cdf[lower] + fraction * inverse_cdf[lower + 1];
}
