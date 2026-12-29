/**
 * \file "global.cpp" global declarations.
 *
 * Copyright (C) 2016-2026 Brian Bailey
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include "global.h"

// EXR Libraries (reading and writing OpenEXR images)
// NOTE: tinyexr must be included before jpeglib because on Windows, tinyexr
// includes <windows.h> which defines INT32 as int, and libjpeg's jmorecfg.h
// has guards (#ifndef _BASETSD_H_) to skip its own conflicting typedef.
#define TINYEXR_USE_MINIZ 0
#include "zlib.h"
#define TINYEXR_IMPLEMENTATION
#include "tinyexr.h"

// PNG Libraries (reading and writing PNG images)
//! PNG debug level.
#define PNG_DEBUG 3
//! Macro to skip setjmp check.
#define PNG_SKIP_SETJMP_CHECK 1
#include "png.h"

// JPEG Libraries (reading and writing JPEG images)
extern "C" {
#include "jpeglib.h"
}

// EXIF/XMP segment builders for the metadata-aware writeJPEG overload
#include "exif_writer.h"

using namespace helios;

void helios::helios_runtime_error(const std::string &error_message) {
#ifdef HELIOS_DEBUG
    std::cerr << error_message << std::endl;
#endif
    throw(std::runtime_error(error_message));
}

bool helios::gpuRequiredByEnvironment() {
    // Deliberately NOT cached, unlike the HELIOS_NO_GPU veto that the backend probes consult.
    // That one is read on hot paths and must not re-enter getenv repeatedly; this one is called
    // at most once per test case, where the cost is irrelevant and a live read keeps the
    // behavior testable (a cached value fixed at first call could not be exercised both ways
    // within a single test binary).
    const char *require_gpu = std::getenv("HELIOS_REQUIRE_GPU");
    return require_gpu != nullptr && std::string(require_gpu) != "0";
}

void helios::requireGPUOrFail(const std::string &context_message) {
    if (!gpuRequiredByEnvironment()) {
        return;
    }

    // Both variables set asks for mutually exclusive behavior. Name the contradiction rather
    // than letting one silently win: a CI job configured this way would otherwise report a
    // "no GPU" failure it can never satisfy.
    const char *no_gpu = std::getenv("HELIOS_NO_GPU");
    if (no_gpu != nullptr && std::string(no_gpu) != "0") {
        helios_runtime_error("ERROR (requireGPUOrFail): HELIOS_REQUIRE_GPU and HELIOS_NO_GPU are both set, which is contradictory.\n\n"
                             "HELIOS_NO_GPU forces GPU detection to fail, so the GPU that HELIOS_REQUIRE_GPU demands can never be\n"
                             "found. Unset whichever one does not belong in this environment.");
    }

    helios_runtime_error("ERROR (requireGPUOrFail): HELIOS_REQUIRE_GPU is set, but no usable GPU was found.\n\n" + context_message +
                         "\n\n"
                         "This process is running where the purpose is to exercise GPU code paths, so skipping the GPU\n"
                         "tests would report success without testing anything. Failing instead.\n\n"
                         "To diagnose:\n"
                         "  - NVIDIA: run 'nvidia-smi' to verify the driver is loaded. A machine where the CUDA toolkit\n"
                         "    compiles but nvidia-smi fails usually has a kernel module that did not rebuild after an OS\n"
                         "    or kernel update.\n"
                         "  - Vulkan: run 'vulkaninfo --summary' to verify Vulkan support.\n\n"
                         "If this machine is not supposed to have a GPU, unset HELIOS_REQUIRE_GPU.");
}

RGBcolor RGB::red = make_RGBcolor(1.f, 0.f, 0.f);
RGBcolor RGB::blue = make_RGBcolor(0.f, 0.f, 1.f);
RGBcolor RGB::green = make_RGBcolor(0.f, 0.6f, 0.f);
RGBcolor RGB::cyan = make_RGBcolor(0.f, 1.f, 1.f);
RGBcolor RGB::magenta = make_RGBcolor(1.f, 0.f, 1.f);
RGBcolor RGB::yellow = make_RGBcolor(1.f, 1.f, 0.f);
RGBcolor RGB::orange = make_RGBcolor(1.f, 0.5f, 0.f);
RGBcolor RGB::violet = make_RGBcolor(0.5f, 0.f, 0.5f);
RGBcolor RGB::black = make_RGBcolor(0.f, 0.f, 0.f);
RGBcolor RGB::white = make_RGBcolor(1.f, 1.f, 1.f);
RGBcolor RGB::lime = make_RGBcolor(0.f, 1.f, 0.f);
RGBcolor RGB::silver = make_RGBcolor(0.75f, 0.75f, 0.75f);
RGBcolor RGB::gray = make_RGBcolor(0.5f, 0.5f, 0.5f);
RGBcolor RGB::navy = make_RGBcolor(0.f, 0.f, 0.5f);
RGBcolor RGB::brown = make_RGBcolor(0.55f, 0.27f, 0.075);
RGBcolor RGB::khaki = make_RGBcolor(0.94f, 0.92f, 0.55f);
RGBcolor RGB::greenyellow = make_RGBcolor(0.678f, 1.f, 0.184f);
RGBcolor RGB::forestgreen = make_RGBcolor(0.133f, 0.545f, 0.133f);
RGBcolor RGB::yellowgreen = make_RGBcolor(0.6, 0.8, 0.2);
RGBcolor RGB::goldenrod = make_RGBcolor(0.855, 0.647, 0.126);

RGBAcolor RGBA::red = make_RGBAcolor(RGB::red, 1.f);
RGBAcolor RGBA::blue = make_RGBAcolor(RGB::blue, 1.f);
RGBAcolor RGBA::green = make_RGBAcolor(RGB::green, 1.f);
RGBAcolor RGBA::cyan = make_RGBAcolor(RGB::cyan, 1.f);
RGBAcolor RGBA::magenta = make_RGBAcolor(RGB::magenta, 1.f);
RGBAcolor RGBA::yellow = make_RGBAcolor(RGB::yellow, 1.f);
RGBAcolor RGBA::orange = make_RGBAcolor(RGB::orange, 1.f);
RGBAcolor RGBA::violet = make_RGBAcolor(RGB::violet, 1.f);
RGBAcolor RGBA::black = make_RGBAcolor(RGB::black, 1.f);
RGBAcolor RGBA::white = make_RGBAcolor(RGB::white, 1.f);
RGBAcolor RGBA::lime = make_RGBAcolor(RGB::lime, 1.f);
RGBAcolor RGBA::silver = make_RGBAcolor(RGB::silver, 1.f);
RGBAcolor RGBA::gray = make_RGBAcolor(RGB::gray, 1.f);
RGBAcolor RGBA::navy = make_RGBAcolor(RGB::navy, 1.f);
RGBAcolor RGBA::brown = make_RGBAcolor(RGB::brown, 1.f);
RGBAcolor RGBA::khaki = make_RGBAcolor(RGB::khaki, 1.f);
RGBAcolor RGBA::greenyellow = make_RGBAcolor(RGB::greenyellow, 1.f);
RGBAcolor RGBA::forestgreen = make_RGBAcolor(RGB::forestgreen, 1.f);
RGBAcolor RGBA::yellowgreen = make_RGBAcolor(RGB::yellowgreen, 1.f);
RGBAcolor RGBA::goldenrod = make_RGBAcolor(RGB::goldenrod, 1.f);

SphericalCoord helios::nullrotation = make_SphericalCoord(0, 0);
vec3 helios::nullorigin = make_vec3(0, 0, 0);

RGBcolor helios::blend(const RGBcolor &color0, const RGBcolor &color1, float weight) {
    RGBcolor color_out;
    weight = clamp(weight, 0.f, 1.f);
    color_out.r = weight * color1.r + (1.f - weight) * color0.r;
    color_out.g = weight * color1.g + (1.f - weight) * color0.g;
    color_out.b = weight * color1.b + (1.f - weight) * color0.b;
    return color_out;
}

RGBAcolor helios::blend(const RGBAcolor &color0, const RGBAcolor &color1, float weight) {
    RGBAcolor color_out;
    weight = clamp(weight, 0.f, 1.f);
    color_out.r = weight * color1.r + (1.f - weight) * color0.r;
    color_out.g = weight * color1.g + (1.f - weight) * color0.g;
    color_out.b = weight * color1.b + (1.f - weight) * color0.b;
    color_out.a = weight * color1.a + (1.f - weight) * color0.a;
    return color_out;
}

vec3 helios::rotatePoint(const vec3 &position, const SphericalCoord &rotation) {
    return rotatePoint(position, rotation.elevation, rotation.azimuth);
}

vec3 helios::rotatePoint(const vec3 &position, float theta, float phi) {
    if (theta == 0.f && phi == 0.f) {
        return position;
    }

    float Ry[3][3], Rz[3][3];

    const float st = sin(theta);
    const float ct = cos(theta);

    const float sp = sin(phi);
    const float cp = cos(phi);

    // Setup the rotation matrix, this matrix is based off of the rotation matrix used in glRotatef.
    Ry[0][0] = ct;
    Ry[0][1] = 0.f;
    Ry[0][2] = st;
    Ry[1][0] = 0.f;
    Ry[1][1] = 1.f;
    Ry[1][2] = 0.f;
    Ry[2][0] = -st;
    Ry[2][1] = 0.f;
    Ry[2][2] = ct;

    Rz[0][0] = cp;
    Rz[0][1] = -sp;
    Rz[0][2] = 0.f;
    Rz[1][0] = sp;
    Rz[1][1] = cp;
    Rz[1][2] = 0.f;
    Rz[2][0] = 0.f;
    Rz[2][1] = 0.f;
    Rz[2][2] = 1.f;

    // Multiply Ry*Rz

    float rotMat[3][3] = {0.f};

    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
                rotMat[i][j] = rotMat[i][j] + Rz[i][k] * Ry[k][j];
            }
        }
    }

    // Multiply the rotation matrix with the position vector.
    vec3 tmp;
    tmp.x = rotMat[0][0] * position.x + rotMat[0][1] * position.y + rotMat[0][2] * position.z;
    tmp.y = rotMat[1][0] * position.x + rotMat[1][1] * position.y + rotMat[1][2] * position.z;
    tmp.z = rotMat[2][0] * position.x + rotMat[2][1] * position.y + rotMat[2][2] * position.z;

    return tmp;
}

vec3 helios::rotatePointAboutLine(const vec3 &point, const vec3 &line_base, const vec3 &line_direction, float theta) {
    if (theta == 0.f) {
        return point;
    }

    // for reference this was taken from http://inside.mines.edu/fs_home/gmurray/ArbitraryAxisRotation/

    vec3 position;

    vec3 tmp = line_direction;
    float mag = tmp.magnitude();
    if (mag < 1e-6f) {
        return point;
    }
    tmp = tmp / mag;
    const float u = tmp.x;
    const float v = tmp.y;
    const float w = tmp.z;

    const float a = line_base.x;
    const float b = line_base.y;
    const float c = line_base.z;

    const float x = point.x;
    const float y = point.y;
    const float z = point.z;

    const float st = sin(theta);
    const float ct = cos(theta);

    position.x = (a * (v * v + w * w) - u * (b * v + c * w - u * x - v * y - w * z)) * (1 - ct) + x * ct + (-c * v + b * w - w * y + v * z) * st;
    position.y = (b * (u * u + w * w) - v * (a * u + c * w - u * x - v * y - w * z)) * (1 - ct) + y * ct + (c * u - a * w + w * x - u * z) * st;
    position.z = (c * (u * u + v * v) - w * (a * u + b * v - u * x - v * y - w * z)) * (1 - ct) + z * ct + (-b * u + a * v - v * x + u * y) * st;

    return position;
}

float helios::calculateTriangleArea(const vec3 &v0, const vec3 &v1, const vec3 &v2) {
    vec3 edge1 = v1 - v0;
    vec3 edge2 = v2 - v0;
    return 0.5f * cross(edge1, edge2).magnitude();
}

namespace {

    // Number of days in the year preceding the first day of each month
    constexpr int days_before_month_nonleap[12] = {0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334};
    constexpr int days_before_month_leap[12] = {0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335};

    bool isGregorianLeapYear(int year) {
        return (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
    }

} // namespace

helios::Date helios::Julian2Calendar(int JulianDay, int year) {
    const bool leap = isGregorianLeapYear(year);
    const int days_in_year = leap ? 366 : 365;
    if (JulianDay < 1 || JulianDay > days_in_year) {
        helios_runtime_error("ERROR (Julian2Calendar): Julian day of " + std::to_string(JulianDay) + " is out of range for year " + std::to_string(year) + " (should be between 1 and " + std::to_string(days_in_year) + ").");
    }

    const int *days_before_month = leap ? days_before_month_leap : days_before_month_nonleap;

    int month = 12;
    for (int m = 1; m < 12; m++) {
        if (JulianDay <= days_before_month[m]) {
            month = m;
            break;
        }
    }

    return {JulianDay - days_before_month[month - 1], month, year};
}

int helios::Calendar2Julian(Date date) {
    if (date.month < 1 || date.month > 12) {
        helios_runtime_error("ERROR (Calendar2Julian): Month of year is out of range (month of " + std::to_string(date.month) + " was given).");
    }

    const int *days_before_month = date.isLeapYear() ? days_before_month_leap : days_before_month_nonleap;

    const int JD = days_before_month[date.month - 1] + date.day;
    if (JD <= 0 || JD > 366) {
        helios_runtime_error("ERROR (Calendar2Julian): Julian day of " + std::to_string(JD) + " is out of range (should be >0 and <=366).");
    }

    return JD;
}

int helios::Date::JulianDay() const {
    return Calendar2Julian(*this);
}

void helios::Date::incrementDay() {
    // Compute “Julian day of year” for *this
    const int jd = Calendar2Julian(*this);

    // 2) Sanity-check jd
    bool leap = isLeapYear();
    const int maxJD = leap ? 366 : 365;
    if (jd < 1 || jd > maxJD) {
        helios_runtime_error("ERROR (incrementDay): current date out of range (JD=" + std::to_string(jd) + ")");
    }

    // Advance
    if (jd < maxJD) {
        // still inside this year
        const Date next = Julian2Calendar(jd + 1, year);
        day = next.day;
        month = next.month;
        // year unchanged
    } else {
        // rollover to Jan 1 of next year
        year += 1;
        month = 1;
        day = 1;
    }
}

bool helios::Date::isLeapYear() const {
    return isGregorianLeapYear(year);
}

// Engine backing the free-function randu().
//
// This used to be std::rand(), scaled by RAND_MAX. RAND_MAX is only guaranteed to be at least
// 32767 and MSVC defines it as exactly that, whereas glibc defines it as 2147483647 - so the same
// code drew from ~32k distinct values on Windows and ~2.1 billion on Linux. That is not merely a
// resolution difference: randu(0,N-1) could only ever return one of ~32768 evenly-spaced indices
// on Windows, so for any collection larger than that most elements could never be selected at all.
// AerialLiDARcloud::RANSAC() samples point-cloud indices this way, and point clouds are routinely
// far larger than 32768 points. std::mt19937 has identical behaviour on every platform.
//
// There is one engine shared by every thread, guarded by a mutex. It is deliberately NOT
// thread_local: a thread-local engine cannot be seeded, because each thread would seed itself
// lazily from std::random_device, so seedRandomGenerator() would only ever reach the calling
// thread's sequence and a seed set on the main thread would silently do nothing anywhere else.
// Making the seed global is the entire point of exposing seedRandomGenerator(), so the state has
// to be shared and therefore has to be synchronized.
//
// The lock costs nothing in practice: no caller of the free randu() in this codebase is inside a
// parallel region. Code that does draw per-iteration inside an OpenMP loop should use the
// Context's own generator (Context::getRandomGenerator()) rather than these free functions.
static std::mutex random_generator_mutex;

static std::mt19937 &globalRandomGenerator() {
    // Seeded non-deterministically so that an unseeded run still varies between invocations.
    static std::mt19937 generator(std::random_device{}());
    return generator;
}

void helios::seedRandomGenerator(unsigned int seed) {
    std::lock_guard<std::mutex> lock(random_generator_mutex);
    globalRandomGenerator().seed(seed);
}

float helios::randu() {
    helios::uniform_real_distribution<float> uniform_distribution(0.f, 1.f);
    std::lock_guard<std::mutex> lock(random_generator_mutex);
    return uniform_distribution(globalRandomGenerator());
}

int helios::randu(int imin, int imax) {
    if (imin >= imax) { // preserves the previous contract for empty/inverted ranges
        return imin;
    }
    // uniform_int_distribution covers [imin,imax] inclusive with equal probability. The previous
    // "imin + lround(range * ru)" gave the two endpoints only half the weight of interior values,
    // because ru is drawn from a half-open interval and lround rounds to nearest.
    helios::uniform_int_distribution<int> uniform_distribution(imin, imax);
    std::lock_guard<std::mutex> lock(random_generator_mutex);
    return uniform_distribution(globalRandomGenerator());
}

float helios::acos_safe(float x) {
    if (x < -1.0)
        x = -1.0;
    else if (x > 1.0)
        x = 1.0;
    return acosf(x);
}

float helios::asin_safe(float x) {
    if (x < -1.0)
        x = -1.0;
    else if (x > 1.0)
        x = 1.0;
    return asinf(x);
}

bool helios::lineIntersection(const vec2 &p1, const vec2 &q1, const vec2 &p2, const vec2 &q2) {
    constexpr float EPSILON = 1e-9f;

    float ax = q1.x - p1.x; // direction of line a
    float ay = q1.y - p1.y;

    float bx = p2.x - q2.x; // direction of line b, reversed
    float by = p2.y - q2.y;

    float dx = p2.x - p1.x; // right-hand side
    float dy = p2.y - p1.y;

    float det = ax * by - ay * bx;

    if (std::abs(det) < EPSILON) {
        // Lines are parallel or collinear
        // Check if they are collinear by testing if p2 lies on line through p1 and q1
        float cross = dx * ay - dy * ax;
        if (std::abs(cross) > EPSILON) {
            return false; // Parallel but not collinear
        }

        // Lines are collinear - check if segments overlap
        // Project all points onto the dominant axis to avoid division by zero
        float dot_aa = ax * ax + ay * ay;
        if (dot_aa < EPSILON) {
            // First segment is a point
            return pointOnSegment(p1, p2, q2);
        }

        // Project onto the line through p1,q1
        float t0 = 0.0f; // p1 projection
        float t1 = 1.0f; // q1 projection
        float t2 = ((p2.x - p1.x) * ax + (p2.y - p1.y) * ay) / dot_aa; // p2 projection
        float t3 = ((q2.x - p1.x) * ax + (q2.y - p1.y) * ay) / dot_aa; // q2 projection

        // Ensure t2 <= t3
        if (t2 > t3) {
            std::swap(t2, t3);
        }

        // Check if intervals [t0,t1] and [t2,t3] overlap
        return !(t1 < t2 || t3 < t0);
    }

    // Lines are not parallel - check if intersection point lies on both segments
    float r = (dx * by - dy * bx) / det;
    float s = (ax * dy - ay * dx) / det;

    return (r >= 0 && r <= 1 && s >= 0 && s <= 1);
}

bool helios::pointOnSegment(const vec2 &point, const vec2 &seg_start, const vec2 &seg_end) {
    constexpr float EPSILON = 1e-9f;

    // Check if point is collinear with segment
    float cross = (point.y - seg_start.y) * (seg_end.x - seg_start.x) - (point.x - seg_start.x) * (seg_end.y - seg_start.y);
    if (std::abs(cross) > EPSILON) {
        return false;
    }

    // Check if point is within segment bounds
    float min_x = std::min(seg_start.x, seg_end.x);
    float max_x = std::max(seg_start.x, seg_end.x);
    float min_y = std::min(seg_start.y, seg_end.y);
    float max_y = std::max(seg_start.y, seg_end.y);

    return (point.x >= min_x - EPSILON && point.x <= max_x + EPSILON && point.y >= min_y - EPSILON && point.y <= max_y + EPSILON);
}

bool helios::pointInPolygon(const vec2 &p, const std::vector<vec2> &poly) {
    constexpr float EPS = 1e-6f;
    const std::size_t n = poly.size();
    if (n < 3) {
        return false;
    }

    /* vertex coincidence */
    for (const vec2 &v: poly) {
        if (std::abs(p.x - v.x) < EPS && std::abs(p.y - v.y) < EPS) {
            return true; // vertex counts as inside
        }
    }

    /* ray–edge crossings */
    int crossings = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const vec2 &a = poly[i];
        const vec2 &b = poly[(i + 1) % n];

        if ((a.y > p.y) != (b.y > p.y)) {

            float x_hit = a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y);

            if (x_hit >= p.x - EPS) {
                ++crossings;
            }
        }
    }

    return (crossings & 1) == 1;
}

helios::ProgressBar::ProgressBar(size_t total, int width, bool enable, const std::string &progress_message) : total_steps(total), current_step(0), bar_width(width), enabled(enable), message(progress_message) {
}

void helios::ProgressBar::update() {
    current_step++;
    double progress = (double) current_step / total_steps;

    if (enabled) {
        int filled = (int) (progress * bar_width);

        std::cout << "\r" << message << ": [";
        for (int i = 0; i < bar_width; ++i) {
            if (i < filled)
                std::cout << "=";
            else if (i == filled)
                std::cout << ">";
            else
                std::cout << " ";
        }
        std::cout << "] " << (int) (progress * 100) << "% (" << current_step << "/" << total_steps << ")";
        std::cout.flush();

        if (current_step >= total_steps) {
            std::cout << std::endl;
        }
    }

    if (callback) {
        callback(static_cast<float>(progress), message);
    }
}

void helios::ProgressBar::update(size_t step_number) {
    current_step = step_number;
    if (current_step > total_steps) {
        current_step = total_steps;
    }

    double progress = (double) current_step / total_steps;

    if (enabled) {
        int filled = (int) (progress * bar_width);

        std::cout << "\r" << message << ": [";
        for (int i = 0; i < bar_width; ++i) {
            if (i < filled)
                std::cout << "=";
            else if (i == filled)
                std::cout << ">";
            else
                std::cout << " ";
        }
        std::cout << "] " << (int) (progress * 100) << "% (" << current_step << "/" << total_steps << ")";
        std::cout.flush();

        if (current_step >= total_steps) {
            std::cout << std::endl;
        }
    }

    if (callback) {
        callback(static_cast<float>(progress), message);
    }
}

void helios::ProgressBar::finish() {
    // Drive the bar to 100% so the terminal step is reported. This must not be gated on `enabled`: update() already
    // suppresses console output internally when the bar is disabled, but it still fires the callback, which is a
    // separate output channel that otherwise would never observe completion when console messages are turned off.
    if (current_step < total_steps) {
        update(total_steps);
    }
}

void helios::ProgressBar::setEnabled(bool enable) {
    enabled = enable;
}

bool helios::ProgressBar::isEnabled() const {
    return enabled;
}

void helios::ProgressBar::setCallback(std::function<void(float, const std::string&)> cb) {
    callback = std::move(cb);
}

void helios::wait(float seconds) {
    int msec = (int) lround(seconds * 1000.f);
    std::this_thread::sleep_for(std::chrono::milliseconds(msec));
}

void helios::makeRotationMatrix(const float rotation, const char *axis, float (&T)[16]) {
    float sx = sin(rotation);
    float cx = cos(rotation);

    if (strcmp(axis, "x") == 0) {
        T[0] = 1.f; //(0,0)
        T[1] = 0.f; //(0,1)
        T[2] = 0.f; //(0,2)
        T[3] = 0.f; //(0,3)
        T[4] = 0.f; //(1,0)
        T[5] = cx; //(1,1)
        T[6] = -sx; //(1,2)
        T[7] = 0.f; //(1,3)
        T[8] = 0.f; //(2,0)
        T[9] = sx; //(2,1)
        T[10] = cx; //(2,2)
        T[11] = 0.f; //(2,3)
    } else if (strcmp(axis, "y") == 0) {
        T[0] = cx; //(0,0)
        T[1] = 0.f; //(0,1)
        T[2] = sx; //(0,2)
        T[3] = 0.f; //(0,3)
        T[4] = 0.f; //(1,0)
        T[5] = 1.f; //(1,1)
        T[6] = 0.f; //(1,2)
        T[7] = 0.f; //(1,3)
        T[8] = -sx; //(2,0)
        T[9] = 0.f; //(2,1)
        T[10] = cx; //(2,2)
        T[11] = 0.f; //(2,3)
    } else if (strcmp(axis, "z") == 0) {
        T[0] = cx; //(0,0)
        T[1] = -sx; //(0,1)
        T[2] = 0.f; //(0,2)
        T[3] = 0.f; //(0,3)
        T[4] = sx; //(1,0)
        T[5] = cx; //(1,1)
        T[6] = 0.f; //(1,2)
        T[7] = 0.f; //(1,3)
        T[8] = 0.f; //(2,0)
        T[9] = 0.f; //(2,1)
        T[10] = 1.f; //(2,2)
        T[11] = 0.f; //(2,3)
    } else {
        helios_runtime_error("ERROR (makeRotationMatrix): Rotation axis should be one of x, y, or z.");
    }
    T[12] = T[13] = T[14] = 0.f;
    T[15] = 1.f;
}

void helios::makeRotationMatrix(float rotation, const helios::vec3 &axis, float (&T)[16]) {
    vec3 u = axis;
    u.normalize();

    float sx = sin(rotation);
    float cx = cos(rotation);

    T[0] = cx + u.x * u.x * (1.f - cx); //(0,0)
    T[1] = u.x * u.y * (1.f - cx) - u.z * sx; //(0,1)
    T[2] = u.x * u.z * (1.f - cx) + u.y * sx; //(0,2)
    T[3] = 0.f; //(0,3)
    T[4] = u.y * u.x * (1.f - cx) + u.z * sx; //(1,0)
    T[5] = cx + u.y * u.y * (1.f - cx); //(1,1)
    T[6] = u.y * u.z * (1.f - cx) - u.x * sx; //(1,2)
    T[7] = 0.f; //(1,3)
    T[8] = u.z * u.x * (1.f - cx) - u.y * sx; //(2,0)
    T[9] = u.z * u.y * (1.f - cx) + u.x * sx; //(2,1)
    T[10] = cx + u.z * u.z * (1.f - cx); //(2,2)
    T[11] = 0.f; //(2,3)

    T[12] = T[13] = T[14] = 0.f;
    T[15] = 1.f;
}

void helios::makeRotationMatrix(float rotation, const helios::vec3 &origin, const helios::vec3 &axis, float (&T)[16]) {
    // Construct inverse translation matrix to translate back to the origin
    float Ttrans[16];
    makeIdentityMatrix(Ttrans);

    Ttrans[3] = -origin.x; //(0,3)
    Ttrans[7] = -origin.y; //(1,3)
    Ttrans[11] = -origin.z; //(2,3)

    // Construct rotation matrix
    vec3 u = axis;
    u.normalize();

    float sx = sin(rotation);
    float cx = cos(rotation);

    float Trot[16];
    makeIdentityMatrix(Trot);

    Trot[0] = cx + u.x * u.x * (1.f - cx); //(0,0)
    Trot[1] = u.x * u.y * (1.f - cx) - u.z * sx; //(0,1)
    Trot[2] = u.x * u.z * (1.f - cx) + u.y * sx; //(0,2)
    Trot[3] = 0.f; //(0,3)
    Trot[4] = u.y * u.x * (1.f - cx) + u.z * sx; //(1,0)
    Trot[5] = cx + u.y * u.y * (1.f - cx); //(1,1)
    Trot[6] = u.y * u.z * (1.f - cx) - u.x * sx; //(1,2)
    Trot[7] = 0.f; //(1,3)
    Trot[8] = u.z * u.x * (1.f - cx) - u.y * sx; //(2,0)
    Trot[9] = u.z * u.y * (1.f - cx) + u.x * sx; //(2,1)
    Trot[10] = cx + u.z * u.z * (1.f - cx); //(2,2)
    Trot[11] = 0.f; //(2,3)

    // Multiply first two matrices and store in 'T'
    matmult(Trot, Ttrans, T);

    // Construct transformation matrix to translate back to 'origin'
    Ttrans[3] = origin.x; //(0,3)
    Ttrans[7] = origin.y; //(1,3)
    Ttrans[11] = origin.z; //(2,3)

    matmult(Ttrans, T, T);
}

void helios::makeTranslationMatrix(const helios::vec3 &translation, float (&T)[16]) {
    T[0] = 1.f; //(0,0)
    T[1] = 0.f; //(0,1)
    T[2] = 0.f; //(0,2)
    T[3] = translation.x; //(0,3)
    T[4] = 0.f; //(1,0)
    T[5] = 1.f; //(1,1)
    T[6] = 0.f; //(1,2)
    T[7] = translation.y; //(1,3)
    T[8] = 0.f; //(2,0)
    T[9] = 0.f; //(2,1)
    T[10] = 1.f; //(2,2)
    T[11] = translation.z; //(2,3)
    T[12] = 0.f; //(3,0)
    T[13] = 0.f; //(3,1)
    T[14] = 0.f; //(3,2)
    T[15] = 1.f; //(3,3)
}

void helios::makeScaleMatrix(const helios::vec3 &scale, float (&transform)[16]) {
    transform[0] = scale.x; //(0,0)
    transform[1] = 0.f; //(0,1)
    transform[2] = 0.f; //(0,2)
    transform[3] = 0.f; //(0,3)
    transform[4] = 0.f; //(1,0)
    transform[5] = scale.y; //(1,1)
    transform[6] = 0.f; //(1,2)
    transform[7] = 0.f; //(1,3)
    transform[8] = 0.f; //(2,0)
    transform[9] = 0.f; //(2,1)
    transform[10] = scale.z; //(2,2)
    transform[11] = 0.f; //(2,3)
    transform[12] = 0.f; //(3,0)
    transform[13] = 0.f; //(3,1)
    transform[14] = 0.f; //(3,2)
    transform[15] = 1.f; //(3,3)
}

void helios::makeScaleMatrix(const helios::vec3 &scale, const helios::vec3 &point, float (&transform)[16]) {
    transform[0] = scale.x; //(0,0)
    transform[1] = 0.f; //(0,1)
    transform[2] = 0.f; //(0,2)
    transform[3] = point.x * (1 - scale.x); //(0,3)
    transform[4] = 0.f; //(1,0)
    transform[5] = scale.y; //(1,1)
    transform[6] = 0.f; //(1,2)
    transform[7] = point.y * (1 - scale.y); //(1,3)
    transform[8] = 0.f; //(2,0)
    transform[9] = 0.f; //(2,1)
    transform[10] = scale.z; //(2,2)
    transform[11] = point.z * (1 - scale.z); //(2,3)
    transform[12] = 0.f; //(3,0)
    transform[13] = 0.f; //(3,1)
    transform[14] = 0.f; //(3,2)
    transform[15] = 1.f; //(3,3)
}

void helios::matmult(const float ML[16], const float MR[16], float (&T)[16]) {
    float M[16] = {0.f};

    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            for (int k = 0; k < 4; k++) {
                M[4 * i + j] = M[4 * i + j] + ML[4 * i + k] * MR[4 * k + j];
            }
        }
    }

    for (int i = 0; i < 16; i++) {
        T[i] = M[i];
    }
}

void helios::vecmult(const float M[16], const helios::vec3 &v3, helios::vec3 &result) {
    float v[4] = {v3.x, v3.y, v3.z, 1.f};

    float V[4] = {0.f};

    for (int i = 0; i < 4; ++i) {
        for (int k = 0; k < 4; ++k) {
            V[i] += M[4 * i + k] * v[k];
        }
    }

    result.x = V[0];
    result.y = V[1];
    result.z = V[2];
}

void helios::vecmult(const float M[16], const float v[3], float (&result)[3]) {
    float V[4] = {0.f};
    float v4[4] = {v[0], v[1], v[2], 1.f};

    for (int j = 0; j < 4; j++) {
        for (int k = 0; k < 4; k++) {
            V[j] = V[j] + v4[k] * M[k + 4 * j];
        }
    }

    for (int i = 0; i < 3; i++) {
        result[i] = V[i];
    }
}

void helios::makeIdentityMatrix(float (&T)[16]) {
    /* [0,0] */
    T[0] = 1.f;
    /* [0,1] */
    T[1] = 0.f;
    /* [0,2] */
    T[2] = 0.f;
    /* [0,3] */
    T[3] = 0.f;
    /* [1,0] */
    T[4] = 0.f;
    /* [1,1] */
    T[5] = 1.f;
    /* [1,2] */
    T[6] = 0.f;
    /* [1,3] */
    T[7] = 0.f;
    /* [2,0] */
    T[8] = 0.f;
    /* [2,1] */
    T[9] = 0.f;
    /* [2,2] */
    T[10] = 1.f;
    /* [2,3] */
    T[11] = 0.f;
    /* [3,0] */
    T[12] = 0.f;
    /* [3,1] */
    T[13] = 0.f;
    /* [3,2] */
    T[14] = 0.f;
    /* [3,3] */
    T[15] = 1.f;
}

float helios::deg2rad(float deg) {
    return deg * float(M_PI) / 180.f;
}

float helios::rad2deg(float rad) {
    return rad * 180.f / float(M_PI);
}

float helios::atan2_2pi(float y, float x) {
    float v = 0;

    if (x > 0.f) {
        v = atanf(y / x);
    }
    if (y >= 0.f && x < 0.f) {
        v = float(M_PI) + atanf(y / x);
    }
    if (y < 0.f && x < 0.f) {
        v = -float(M_PI) + atanf(y / x);
    }
    if (y > 0.f && x == 0.f) {
        v = 0.5f * float(M_PI);
    }
    if (y < 0.f && x == 0.f) {
        v = -0.5f * float(M_PI);
    }
    if (v < 0.f) {
        v = v + 2.f * float(M_PI);
    }
    return v;
}

SphericalCoord helios::cart2sphere(const vec3 &Cartesian) {
    float radius = sqrtf(Cartesian.x * Cartesian.x + Cartesian.y * Cartesian.y + Cartesian.z * Cartesian.z);

    // Add small epsilon to prevent singularity when vector is exactly vertical (x=0, y=0)
    // This prevents gimbal lock for cameras pointing straight up/down
    // Use positive y offset so atan2(0, eps) gives azimuth = 0 (pointing in +y direction)
    float x_safe = Cartesian.x;
    float y_safe = Cartesian.y;
    if (fabsf(x_safe) < 1e-7f && fabsf(y_safe) < 1e-7f) {
        y_safe = 1e-7f; // Positive offset gives azimuth = 0 (+y direction)
    }

    return {radius, asin_safe(Cartesian.z / radius), atan2_2pi(x_safe, y_safe)};
}

vec3 helios::sphere2cart(const SphericalCoord &Spherical) {
    return {Spherical.radius * cosf(Spherical.elevation) * sinf(Spherical.azimuth), Spherical.radius * cosf(Spherical.elevation) * cosf(Spherical.azimuth), Spherical.radius * sinf(Spherical.elevation)};
}

vec2 helios::string2vec2(const char *str) {
    float o[2];
    std::string tmp;

    std::istringstream stream(str);
    int c = 0;
    while (stream >> tmp && c < 2) {
        if (!parse_float(tmp, o[c])) {
            helios_runtime_error("ERROR (string2vec2): Invalid float value '" + tmp + "' in input string '" + std::string(str) + "'");
        }
        c++;
    }

    if (c < 2) {
        helios_runtime_error("ERROR (string2vec2): Insufficient values in input string '" + std::string(str) + "'. Expected 2 values, got " + std::to_string(c));
    }

    return make_vec2(o[0], o[1]);
}

vec3 helios::string2vec3(const char *str) {
    float o[3];
    std::string tmp;

    std::istringstream stream(str);
    int c = 0;
    while (stream >> tmp && c < 3) {
        if (!parse_float(tmp, o[c])) {
            helios_runtime_error("ERROR (string2vec3): Invalid float value '" + tmp + "' in input string '" + std::string(str) + "'");
        }
        c++;
    }

    if (c < 3) {
        helios_runtime_error("ERROR (string2vec3): Insufficient values in input string '" + std::string(str) + "'. Expected 3 values, got " + std::to_string(c));
    }

    return make_vec3(o[0], o[1], o[2]);
}

vec4 helios::string2vec4(const char *str) {
    float o[4];
    std::string tmp;

    std::istringstream stream(str);
    int c = 0;
    while (stream >> tmp && c < 4) {
        if (!parse_float(tmp, o[c])) {
            helios_runtime_error("ERROR (string2vec4): Invalid float value '" + tmp + "' in input string '" + std::string(str) + "'");
        }
        c++;
    }

    if (c < 4) {
        helios_runtime_error("ERROR (string2vec4): Insufficient values in input string '" + std::string(str) + "'. Expected 4 values, got " + std::to_string(c));
    }

    return make_vec4(o[0], o[1], o[2], o[3]);
}

int2 helios::string2int2(const char *str) {
    int o[2];
    std::string tmp;

    std::istringstream stream(str);
    int c = 0;
    while (stream >> tmp && c < 2) {
        if (!parse_int(tmp, o[c])) {
            helios_runtime_error("ERROR (string2int2): Invalid int value '" + tmp + "' in input string '" + std::string(str) + "'");
        }
        c++;
    }

    if (c < 2) {
        helios_runtime_error("ERROR (string2int2): Insufficient values in input string '" + std::string(str) + "'. Expected 2 values, got " + std::to_string(c));
    }

    return make_int2(o[0], o[1]);
}

int3 helios::string2int3(const char *str) {
    int o[3];
    std::string tmp;

    std::istringstream stream(str);
    int c = 0;
    while (stream >> tmp && c < 3) {
        if (!parse_int(tmp, o[c])) {
            helios_runtime_error("ERROR (string2int3): Invalid int value '" + tmp + "' in input string '" + std::string(str) + "'");
        }
        c++;
    }

    if (c < 3) {
        helios_runtime_error("ERROR (string2int3): Insufficient values in input string '" + std::string(str) + "'. Expected 3 values, got " + std::to_string(c));
    }

    return make_int3(o[0], o[1], o[2]);
}

int4 helios::string2int4(const char *str) {
    int o[4];
    std::string tmp;

    std::istringstream stream(str);
    int c = 0;
    while (stream >> tmp && c < 4) {
        if (!parse_int(tmp, o[c])) {
            helios_runtime_error("ERROR (string2int4): Invalid int value '" + tmp + "' in input string '" + std::string(str) + "'");
        }
        c++;
    }

    if (c < 4) {
        helios_runtime_error("ERROR (string2int4): Insufficient values in input string '" + std::string(str) + "'. Expected 4 values, got " + std::to_string(c));
    }

    return make_int4(o[0], o[1], o[2], o[3]);
}

RGBAcolor helios::string2RGBcolor(const char *str) {
    float o[4] = {0, 0, 0, 1}; // Keep default alpha of 1
    std::string tmp;

    std::istringstream stream(str);
    int c = 0;
    while (stream >> tmp) {
        if (c >= 4) {
            helios_runtime_error("ERROR (string2RGBcolor): Too many values in input string '" + std::string(str) + "'. Expected at most 4 values (RGBA), but found additional value '" + tmp + "'");
        }

        if (!parse_float(tmp, o[c])) {
            helios_runtime_error("ERROR (string2RGBcolor): Invalid float value '" + tmp + "' in input string '" + std::string(str) + "'");
        }
        c++;
    }

    if (c < 3) {
        helios_runtime_error("ERROR (string2RGBcolor): Insufficient values in input string '" + std::string(str) + "'. Expected at least 3 values (RGB), got " + std::to_string(c));
    }

    return make_RGBAcolor(o[0], o[1], o[2], o[3]);
}

bool helios::parse_float(const std::string &input_string, float &converted_float) {
    try {
        size_t read = 0;
        std::string str = trim_whitespace(input_string);
        double converted_double = std::stod(str, &read);
        converted_float = (float) converted_double;
        if (str.size() != read)
            return false;
    } catch (std::invalid_argument &e) {
        return false;
    } catch (std::out_of_range &e) {
        // A magnitude the type cannot represent is a value this function cannot convert, which is what a false return means. Letting the exception escape instead surfaced a raw STL error to the caller.
        return false;
    }
    return true;
}

bool helios::parse_double(const std::string &input_string, double &converted_double) {
    try {
        size_t read = 0;
        std::string str = trim_whitespace(input_string);
        converted_double = std::stod(str, &read);
        if (str.size() != read)
            return false;
    } catch (std::invalid_argument &e) {
        return false;
    } catch (std::out_of_range &e) {
        return false;
    }
    return true;
}

bool helios::parse_int(const std::string &input_string, int &converted_int) {
    try {
        size_t read = 0;
        std::string str = trim_whitespace(input_string);
        converted_int = std::stoi(str, &read);
        if (str.size() != read)
            return false;
    } catch (std::invalid_argument &e) {
        return false;
    } catch (std::out_of_range &e) {
        return false;
    }
    return true;
}

bool helios::parse_int2(const std::string &input_string, int2 &converted_int2) {
    std::istringstream vecstream(input_string);
    std::vector<std::string> tmp_s(2);
    vecstream >> tmp_s[0];
    vecstream >> tmp_s[1];
    int2 tmp;
    if (!parse_int(tmp_s[0], tmp.x) || !parse_int(tmp_s[1], tmp.y)) {
        return false;
    } else {
        converted_int2 = tmp;
    }
    return true;
}

bool helios::parse_int3(const std::string &input_string, int3 &converted_int3) {
    std::istringstream vecstream(input_string);
    std::vector<std::string> tmp_s(3);
    vecstream >> tmp_s[0];
    vecstream >> tmp_s[1];
    vecstream >> tmp_s[2];
    int3 tmp;
    if (!parse_int(tmp_s[0], tmp.x) || !parse_int(tmp_s[1], tmp.y) || !parse_int(tmp_s[2], tmp.z)) {
        return false;
    } else {
        converted_int3 = tmp;
    }
    return true;
}

bool helios::parse_uint(const std::string &input_string, uint &converted_uint) {
    try {
        size_t read = 0;
        std::string str = trim_whitespace(input_string);
        // Parsed as a wider signed type because std::stoi cannot represent the upper half of the uint range: every value above INT_MAX threw std::out_of_range, so a uint that Helios had itself written to
        // file could not be read back. The result is range-checked against uint rather than int.
        long long converted_value = std::stoll(str, &read);
        if (str.size() != read || converted_value < 0 || converted_value > static_cast<long long>(std::numeric_limits<uint>::max())) {
            return false;
        } else {
            converted_uint = (uint) converted_value;
        }
    } catch (std::invalid_argument &e) {
        return false;
    } catch (std::out_of_range &e) {
        return false;
    }
    return true;
}

bool helios::parse_vec2(const std::string &input_string, vec2 &converted_vec2) {
    std::istringstream vecstream(input_string);
    std::vector<std::string> tmp_s(2);
    vecstream >> tmp_s[0];
    vecstream >> tmp_s[1];
    vec2 tmp;
    if (!parse_float(tmp_s[0], tmp.x) || !parse_float(tmp_s[1], tmp.y)) {
        return false;
    } else {
        converted_vec2 = tmp;
    }
    return true;
}

bool helios::parse_vec3(const std::string &input_string, vec3 &converted_vec3) {
    std::istringstream vecstream(input_string);
    std::vector<std::string> tmp_s(3);
    vecstream >> tmp_s[0];
    vecstream >> tmp_s[1];
    vecstream >> tmp_s[2];
    vec3 tmp;
    if (!parse_float(tmp_s[0], tmp.x) || !parse_float(tmp_s[1], tmp.y) || !parse_float(tmp_s[2], tmp.z)) {
        return false;
    } else {
        converted_vec3 = tmp;
    }
    return true;
}

bool helios::parse_RGBcolor(const std::string &input_string, RGBcolor &converted_rgb) {
    std::istringstream vecstream(input_string);
    std::vector<std::string> tmp_s(3);
    vecstream >> tmp_s[0];
    vecstream >> tmp_s[1];
    vecstream >> tmp_s[2];
    RGBcolor tmp;
    if (!parse_float(tmp_s[0], tmp.r) || !parse_float(tmp_s[1], tmp.g) || !parse_float(tmp_s[2], tmp.b)) {
        return false;
    } else {
        if (tmp.r < 0 || tmp.g < 0 || tmp.b < 0 || tmp.r > 1.f || tmp.g > 1.f || tmp.b > 1.f) {
            return false;
        }
        converted_rgb = tmp;
    }
    return true;
}

bool helios::open_xml_file(const std::string &xml_file, pugi::xml_document &xmldoc, std::string &error_string) {
    const std::string &fn = xml_file;
    std::string ext = getFileExtension(xml_file);
    if (ext != ".xml" && ext != ".XML") {
        error_string = "XML file " + fn + " is not XML format.";
        return false;
    }

    // Resolve file path using the build directory path resolution system
    std::filesystem::path resolvedPath;
    try {
        resolvedPath = resolveFilePath(xml_file);
    } catch (const std::runtime_error &e) {
        error_string = std::string(e.what());
        return false;
    }

    // load file
    pugi::xml_parse_result load_result = xmldoc.load_file(resolvedPath.string().c_str());

    // error checking
    if (!load_result) {
        error_string = "XML file " + xml_file + " parsed with errors: " + load_result.description();
        return false;
    }

    pugi::xml_node helios = xmldoc.child("helios");

    if (helios.empty()) {
        error_string = "XML file " + xml_file + " does not have tag '<helios> ... </helios>' bounding all other tags.";
        return false;
    }

    return true;
}

int helios::parse_xml_tag_int(const pugi::xml_node &node, const std::string &tag, const std::string &calling_function) {
    std::string value_string = node.child_value();
    if (value_string.empty()) {
        return 0;
    }
    int value;
    if (!parse_int(value_string, value)) {
        helios_runtime_error("ERROR (" + calling_function + "): Could not parse tag '" + tag + "' integer value.");
    }
    return value;
}

float helios::parse_xml_tag_float(const pugi::xml_node &node, const std::string &tag, const std::string &calling_function) {
    std::string value_string = node.child_value();
    if (value_string.empty()) {
        return 0;
    }
    float value;
    if (!parse_float(value_string, value)) {
        helios_runtime_error("ERROR (" + calling_function + "): Could not parse tag '" + tag + "' float value.");
    }
    return value;
}

vec2 helios::parse_xml_tag_vec2(const pugi::xml_node &node, const std::string &tag, const std::string &calling_function) {
    std::string value_string = node.child_value();
    if (value_string.empty()) {
        return {0, 0};
    }
    vec2 value;
    if (!parse_vec2(value_string, value)) {
        helios_runtime_error("ERROR (" + calling_function + "): Could not parse tag '" + tag + "' vec2 value.");
    }
    return value;
}

vec3 helios::parse_xml_tag_vec3(const pugi::xml_node &node, const std::string &tag, const std::string &calling_function) {
    std::string value_string = node.child_value();
    if (value_string.empty()) {
        return {0, 0, 0};
    }
    vec3 value;
    if (!parse_vec3(value_string, value)) {
        helios_runtime_error("ERROR (" + calling_function + "): Could not parse tag '" + tag + "' vec3 value.");
    }
    return value;
}

std::string helios::parse_xml_tag_string(const pugi::xml_node &node, const std::string &tag, const std::string &calling_function) {
    return deblank(node.child_value());
}

std::string helios::deblank(const char *input) {
    std::string out;
    out.reserve(std::strlen(input));
    for (const char *p = input; *p; ++p) {
        if (*p != ' ') {
            out.push_back(*p);
        }
    }
    return out;
}

std::string helios::deblank(const std::string &input) {
    return deblank(input.c_str());
}

std::string helios::trim_whitespace(const std::string &input) {
    static const std::string WHITESPACE = " \n\r\t\f\v";

    // Find first non-whitespace character
    size_t start = input.find_first_not_of(WHITESPACE);
    if (start == std::string::npos) {
        return ""; // String is all whitespace
    }

    // Find last non-whitespace character
    size_t end = input.find_last_not_of(WHITESPACE);

    // Return the trimmed substring
    return input.substr(start, end - start + 1);
}

std::vector<std::string> helios::separate_string_by_delimiter(const std::string &inputstring, const std::string &delimiter) {
    std::vector<std::string> separated_string;

    // Handle empty delimiter case
    if (delimiter.empty()) {
        helios_runtime_error("ERROR (helios::separate_string_by_delimiter): Delimiter cannot be an empty string.");
    }

    size_t pos = 0;
    size_t found;
    size_t max_characters = inputstring.size();
    size_t iter = 0;
    while ((found = inputstring.find(delimiter, pos)) != std::string::npos && iter <= max_characters) {
        separated_string.push_back(trim_whitespace(inputstring.substr(pos, found - pos)));
        pos = found + delimiter.size();
        iter++;
    }

    // add the remaining part (including case of no delimiter found)
    separated_string.push_back(trim_whitespace(inputstring.substr(pos)));

    return separated_string;
}

float helios::sum(const std::vector<float> &vect) {
    if (vect.empty()) {
        helios_runtime_error("ERROR (sum): Vector is empty.");
    }

    float m = 0;
    for (float i: vect) {
        m += i;
    }

    return m;
}

float helios::mean(const std::vector<float> &vect) {
    if (vect.empty()) {
        helios_runtime_error("ERROR (mean): Vector is empty.");
    }

    float m = 0;
    for (float i: vect) {
        m += i;
    }
    m /= float(vect.size());

    return m;
}

float helios::min(const std::vector<float> &vect) {
    if (vect.empty()) {
        helios_runtime_error("ERROR (min): Vector is empty.");
    }

    return *std::min_element(vect.begin(), vect.end());
}

int helios::min(const std::vector<int> &vect) {
    if (vect.empty()) {
        helios_runtime_error("ERROR (min): Vector is empty.");
    }

    return *std::min_element(vect.begin(), vect.end());
}

vec3 helios::min(const std::vector<vec3> &vect) {
    if (vect.empty()) {
        helios_runtime_error("ERROR (min): Vector is empty.");
    }

    vec3 vmin = vect.at(0);

    for (int i = 1; i < vect.size(); i++) {
        if (vect.at(i).x < vmin.x) {
            vmin.x = vect.at(i).x;
        }
        if (vect.at(i).y < vmin.y) {
            vmin.y = vect.at(i).y;
        }
        if (vect.at(i).z < vmin.z) {
            vmin.z = vect.at(i).z;
        }
    }

    return vmin;
}

float helios::max(const std::vector<float> &vect) {
    if (vect.empty()) {
        helios_runtime_error("ERROR (max): Vector is empty.");
    }

    return *std::max_element(vect.begin(), vect.end());
}

int helios::max(const std::vector<int> &vect) {
    if (vect.empty()) {
        helios_runtime_error("ERROR (max): Vector is empty.");
    }

    return *std::max_element(vect.begin(), vect.end());
}

vec3 helios::max(const std::vector<vec3> &vect) {
    if (vect.empty()) {
        helios_runtime_error("ERROR (max): Vector is empty.");
    }

    vec3 vmax = vect.at(0);

    for (int i = 1; i < vect.size(); i++) {
        if (vect.at(i).x > vmax.x) {
            vmax.x = vect.at(i).x;
        }
        if (vect.at(i).y > vmax.y) {
            vmax.y = vect.at(i).y;
        }
        if (vect.at(i).z > vmax.z) {
            vmax.z = vect.at(i).z;
        }
    }

    return vmax;
}

float helios::stdev(const std::vector<float> &vect) {
    if (vect.empty()) {
        helios_runtime_error("ERROR (stdev): Vector is empty.");
    }

    size_t size = vect.size();

    float m = 0;
    for (float i: vect) {
        m += i;
    }
    m /= float(size);

    float stdev = 0;
    for (float i: vect) {
        stdev += powf(i - m, 2.0);
    }

    return sqrtf(stdev / float(size));
}

float helios::median(std::vector<float> vect) {
    if (vect.empty()) {
        helios_runtime_error("ERROR (median): Vector is empty.");
    }

    size_t size = vect.size();

    sort(vect.begin(), vect.end());

    size_t middle_index = size / 2;

    float median;
    if (size % 2 == 0) {
        median = (vect.at(middle_index) + vect.at(middle_index - 1)) / 2.f;
    } else {
        median = vect.at(middle_index);
    }
    return median;
}

Date helios::CalendarDay(int Julian_day, int year) {
    // -----------------------------  input checks  ----------------------------
    if (Julian_day < 1 || Julian_day > 366)
        helios_runtime_error("ERROR (CalendarDay): Julian day out of range [1–366].");

    if (year < 1000)
        helios_runtime_error("ERROR (CalendarDay): Year must be given in YYYY format.");

    const bool leap = (year % 4 == 0 && year % 100 != 0) || // divisible by 4 but not by 100
                      (year % 400 == 0); // or divisible by 400

    if (!leap && Julian_day == 366)
        helios_runtime_error("ERROR (CalendarDay): Day 366 occurs only in leap years.");

    // -------------------  month lengths for the chosen year  -----------------
    // Index 0 = January, …, 11 = December
    int month_lengths[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (leap) // adjust February
        month_lengths[1] = 29;

    // ---------------------------  computation  ------------------------------
    int d_remaining = Julian_day; // days still to account for
    int month = 1; // 1‑based calendar month

    // subtract complete months until the remainder lies in the current month
    for (int i = 0; i < 12; ++i) {
        if (d_remaining > month_lengths[i]) {
            d_remaining -= month_lengths[i];
            ++month;
        } else {
            break;
        }
    }

    // d_remaining is now the calendar day of the computed month
    return make_Date(d_remaining, month, year);
}


int helios::JulianDay(int day, int month, int year) {
    return JulianDay(make_Date(day, month, year));
}

int helios::JulianDay(const Date &date) {
    int day = date.day;
    int month = date.month;
    int year = date.year;

    // Validate inputs
    if (month < 1 || month > 12) {
        helios_runtime_error("ERROR (JulianDay): Month of year is out of range (month of " + std::to_string(month) + " was given).");
    }

    // Get the correct number of days for the month (accounting for leap year in February)
    int daysInMonth[] = {0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};

    // Correct leap year calculation
    if (isGregorianLeapYear(year)) {
        daysInMonth[2] = 29;
    }

    if (day < 1 || day > daysInMonth[month]) {
        helios_runtime_error("ERROR (JulianDay): Day of month is out of range (day of " + std::to_string(day) + " was given for month " + std::to_string(month) + ").");
    }

    if (year < 1000) {
        helios_runtime_error("ERROR (JulianDay): Year should be specified in YYYY format.");
    }

    // Calculate day of year
    int dayOfYear = day;
    for (int m = 1; m < month; m++) {
        dayOfYear += daysInMonth[m];
    }

    return dayOfYear;
}

bool helios::PNGHasAlpha(const char *filename) {
    if (!filename) {
        helios_runtime_error("ERROR (PNGHasAlpha): Null filename provided.");
    }

    std::string fn(filename);
    auto dot_pos = fn.find_last_of('.');
    if (dot_pos == std::string::npos) {
        helios_runtime_error("ERROR (PNGHasAlpha): File " + fn + " has no extension.");
    }
    std::string ext = fn.substr(dot_pos + 1);
    if (ext != "png" && ext != "PNG") {
        helios_runtime_error("ERROR (PNGHasAlpha): File " + fn + " is not PNG format.");
    }

    // 3) Open file with RAII
    const std::string resolved_path = resolveFilePath(fn).string();
    auto fileCloser = [](FILE *f) {
        if (f)
            std::fclose(f);
    };
    std::unique_ptr<FILE, decltype(fileCloser)> fp(std::fopen(resolved_path.c_str(), "rb"), fileCloser);
    if (!fp) {
        helios_runtime_error("ERROR (PNGHasAlpha): File " + resolved_path + " could not be opened for reading.");
    }

    // 4) Read & validate PNG signature
    unsigned char header[8];
    if (std::fread(header, 1, 8, fp.get()) != 8 || png_sig_cmp(header, 0, 8)) {
        helios_runtime_error("ERROR (PNGHasAlpha): File " + fn + " is not a valid PNG file.");
    }

    png_structp png_ptr = nullptr;
    png_infop info_ptr = nullptr;

    try {
        // 5) Create libpng read & info structs
        png_ptr = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
        if (!png_ptr) {
            throw std::runtime_error("png_create_read_struct failed.");
        }
        info_ptr = png_create_info_struct(png_ptr);
        if (!info_ptr) {
            png_destroy_read_struct(&png_ptr, nullptr, nullptr);
            throw std::runtime_error("png_create_info_struct failed.");
        }

        // 6) Error handling via setjmp
        if (setjmp(png_jmpbuf(png_ptr))) {
            throw std::runtime_error("Error during PNG initialization.");
        }

        // 7) Initialize IO & read info
        png_init_io(png_ptr, fp.get());
        png_set_sig_bytes(png_ptr, 8);
        png_read_info(png_ptr, info_ptr);

        // 8) Inspect color type and tRNS chunk
        png_byte color_type = png_get_color_type(png_ptr, info_ptr);
        bool has_tRNS = png_get_valid(png_ptr, info_ptr, PNG_INFO_tRNS) != 0;

        // 9) Determine alpha presence
        bool has_alpha = ((color_type & PNG_COLOR_MASK_ALPHA) != 0) || has_tRNS;

        // 10) Clean up libpng structs
        png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);

        return has_alpha;
    } catch (const std::exception &e) {
        // Ensure libpng structs are freed on error
        if (png_ptr) {
            if (info_ptr)
                png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
            else
                png_destroy_read_struct(&png_ptr, nullptr, nullptr);
        }
        helios_runtime_error(std::string("ERROR (PNGHasAlpha): ") + e.what());
    }

    // Should never reach here
    return false;
}

std::vector<std::vector<bool>> helios::readPNGAlpha(const std::string &filename) {
    const std::string &fn = filename;
    auto dot = fn.find_last_of('.');
    if (dot == std::string::npos) {
        helios_runtime_error("ERROR (readPNGAlpha): File " + fn + " has no extension.");
    }
    std::string ext = fn.substr(dot + 1);
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
    if (ext != "png") {
        helios_runtime_error("ERROR (readPNGAlpha): File " + fn + " is not PNG format.");
    }

    const std::string resolved_path = resolveFilePath(filename).string();

    std::vector<std::vector<bool>> mask;
    png_structp png_ptr = nullptr;
    png_infop info_ptr = nullptr;

    try {
        // RAII for FILE*
        auto fileDeleter = [](FILE *f) {
            if (f)
                fclose(f);
        };
        std::unique_ptr<FILE, decltype(fileDeleter)> fp(fopen(resolved_path.c_str(), "rb"), fileDeleter);
        if (!fp) {
            throw std::runtime_error("File " + resolved_path + " could not be opened for reading.");
        }

        // Read & validate PNG signature
        unsigned char header[8];
        if (fread(header, 1, 8, fp.get()) != 8) {
            throw std::runtime_error("Failed to read PNG header from " + filename);
        }
        if (png_sig_cmp(header, 0, 8)) {
            throw std::runtime_error("File " + filename + " is not a valid PNG.");
        }

        // Create libpng structs
        png_ptr = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
        if (!png_ptr) {
            throw std::runtime_error("png_create_read_struct failed.");
        }

        info_ptr = png_create_info_struct(png_ptr);
        if (!info_ptr) {
            png_destroy_read_struct(&png_ptr, nullptr, nullptr);
            throw std::runtime_error("png_create_info_struct failed.");
        }

        // libpng error handling
        if (setjmp(png_jmpbuf(png_ptr))) {
            throw std::runtime_error("Error during PNG initialization.");
        }

        png_init_io(png_ptr, fp.get());
        png_set_sig_bytes(png_ptr, 8);
        png_read_info(png_ptr, info_ptr);

        uint width = png_get_image_width(png_ptr, info_ptr);
        uint height = png_get_image_height(png_ptr, info_ptr);
        png_byte color_type = png_get_color_type(png_ptr, info_ptr);
        png_byte bit_depth = png_get_bit_depth(png_ptr, info_ptr);
        bool has_alpha = (color_type & PNG_COLOR_MASK_ALPHA) != 0 || png_get_valid(png_ptr, info_ptr, PNG_INFO_tRNS) != 0;

        mask.resize(height);
        for (uint i = 0; i < height; i++) {
            mask.at(i).resize(width);
        }

        if (!has_alpha) {
            for (uint j = 0; j < height; ++j) {
                std::fill(mask.at(j).begin(), mask.at(j).end(), true);
            }
            png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
            return mask;
        }

        // Apply transformations to ensure we get RGBA format (4 bytes per pixel)
        if (bit_depth == 16) {
            png_set_strip_16(png_ptr);
        }
        if (color_type == PNG_COLOR_TYPE_PALETTE) {
            png_set_palette_to_rgb(png_ptr);
        }
        if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) {
            png_set_expand_gray_1_2_4_to_8(png_ptr);
        }
        if (png_get_valid(png_ptr, info_ptr, PNG_INFO_tRNS)) {
            png_set_tRNS_to_alpha(png_ptr);
        }
        // Only add filler if we don't already have alpha from tRNS
        if (!png_get_valid(png_ptr, info_ptr, PNG_INFO_tRNS) && (color_type == PNG_COLOR_TYPE_RGB || color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_PALETTE)) {
            png_set_filler(png_ptr, 0xFF, PNG_FILLER_AFTER);
        }
        if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA) {
            png_set_gray_to_rgb(png_ptr);
        }

        png_set_interlace_handling(png_ptr);
        png_read_update_info(png_ptr, info_ptr);

        // Prepare row pointers using RAII containers
        size_t rowbytes = png_get_rowbytes(png_ptr, info_ptr);
        std::vector<std::vector<png_byte>> row_data(height, std::vector<png_byte>(rowbytes));
        std::vector<png_bytep> row_pointers(height);
        for (uint y = 0; y < height; ++y) {
            row_pointers[y] = row_data[y].data();
        }

        // Read the image
        if (setjmp(png_jmpbuf(png_ptr))) {
            throw std::runtime_error("Error during PNG read.");
        }
        png_read_image(png_ptr, row_pointers.data());

        // Extract alpha mask
        for (uint j = 0; j < height; j++) {
            png_byte *row = row_pointers[j];
            for (uint i = 0; i < width; i++) {
                png_byte *ba = &(row[i * 4]);
                float alpha = ba[3];
                mask.at(j).at(i) = (alpha >= 250);
            }
        }

        png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);

    } catch (const std::exception &e) {
        if (png_ptr) {
            png_destroy_read_struct(&png_ptr, info_ptr ? &info_ptr : nullptr, nullptr);
        }
        helios_runtime_error(std::string("ERROR (readPNGAlpha): ") + e.what());
    }

    return mask;
}

void helios::readPNG(const std::string &filename, uint &width, uint &height, std::vector<helios::RGBAcolor> &texture) {
    // 1) Safe extension check
    auto ext_pos = filename.find_last_of('.');
    if (ext_pos == std::string::npos) {
        helios_runtime_error("ERROR (readPNG): File " + filename + " has no extension.");
    }
    std::string ext = filename.substr(ext_pos + 1);
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
    if (ext != "png") {
        helios_runtime_error("ERROR (readPNG): File " + filename + " is not PNG format.");
    }

    const std::string resolved_path = resolveFilePath(filename).string();

    png_structp png_ptr = nullptr;
    png_infop info_ptr = nullptr;

    try {
        //
        // 2) RAII for FILE*
        //
        auto fileDeleter = [](FILE *f) {
            if (f)
                fclose(f);
        };
        std::unique_ptr<FILE, decltype(fileDeleter)> fp(fopen(resolved_path.c_str(), "rb"), fileDeleter);
        if (!fp) {
            throw std::runtime_error("File " + resolved_path + " could not be opened.");
        }

        // 3) Read & validate PNG signature
        unsigned char header[8];
        if (fread(header, 1, 8, fp.get()) != 8) {
            throw std::runtime_error("Failed to read PNG header from " + filename);
        }
        if (png_sig_cmp(header, 0, 8)) {
            throw std::runtime_error("File " + filename + " is not a valid PNG.");
        }

        // 4) Create libpng structs
        png_ptr = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
        if (!png_ptr) {
            throw std::runtime_error("Failed to create PNG read struct.");
        }
        info_ptr = png_create_info_struct(png_ptr);
        if (!info_ptr) {
            png_destroy_read_struct(&png_ptr, nullptr, nullptr);
            throw std::runtime_error("Failed to create PNG info struct.");
        }

        // 5) libpng error handling
        if (setjmp(png_jmpbuf(png_ptr))) {
            throw std::runtime_error("Error during PNG initialization.");
        }

        // 6) Set up IO & read basic info
        png_init_io(png_ptr, fp.get());
        png_set_sig_bytes(png_ptr, 8);
        png_read_info(png_ptr, info_ptr);

        // 7) Transformations → strip 16-bit, expand palette/gray, add alpha
        png_byte bit_depth = png_get_bit_depth(png_ptr, info_ptr);
        png_byte color_type = png_get_color_type(png_ptr, info_ptr);

        if (bit_depth == 16) {
            png_set_strip_16(png_ptr);
        }
        if (color_type == PNG_COLOR_TYPE_PALETTE) {
            png_set_palette_to_rgb(png_ptr);
        }
        if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) {
            png_set_expand_gray_1_2_4_to_8(png_ptr);
        }
        if (png_get_valid(png_ptr, info_ptr, PNG_INFO_tRNS)) {
            png_set_tRNS_to_alpha(png_ptr);
        }
        // Ensure we have RGBA - but only add filler if we don't already have alpha from tRNS
        if (!png_get_valid(png_ptr, info_ptr, PNG_INFO_tRNS) && (color_type == PNG_COLOR_TYPE_RGB || color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_PALETTE)) {
            png_set_filler(png_ptr, 0xFF, PNG_FILLER_AFTER);
        }
        if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA) {
            png_set_gray_to_rgb(png_ptr);
        }

        // 8) Handle interlacing
        png_set_interlace_handling(png_ptr);

        // 9) Apply transforms & re-fetch info
        png_read_update_info(png_ptr, info_ptr);

        // 10) Get & validate dimensions
        size_t w = png_get_image_width(png_ptr, info_ptr);
        size_t h = png_get_image_height(png_ptr, info_ptr);
        // Prevent overflow when resizing vectors
        constexpr size_t max_pixels = (std::numeric_limits<size_t>::max)() / sizeof(helios::RGBAcolor);
        if (w == 0 || h == 0 || w > max_pixels / h) {
            throw std::runtime_error("Invalid image dimensions: " + std::to_string(w) + "×" + std::to_string(h));
        }
        width = scast<uint>(w);
        height = scast<uint>(h);

        // 11) Prepare row pointers
        size_t rowbytes = png_get_rowbytes(png_ptr, info_ptr);
        if (rowbytes < width * 4) {
            throw std::runtime_error("Unexpected row size: " + std::to_string(rowbytes));
        }
        std::vector<std::vector<png_byte>> row_data(height, std::vector<png_byte>(rowbytes));
        std::vector<png_bytep> row_pointers(height);
        for (uint y = 0; y < height; ++y) {
            row_pointers[y] = row_data[y].data();
        }

        // 12) Read the image
        if (setjmp(png_jmpbuf(png_ptr))) {
            throw std::runtime_error("Error during PNG read.");
        }
        png_read_image(png_ptr, row_pointers.data());

        // 13) Convert into normalized RGBAcolor
        texture.resize(scast<size_t>(width) * height);
        for (uint y = 0; y < height; ++y) {
            png_bytep row = row_pointers[y];
            for (uint x = 0; x < width; ++x) {
                png_bytep px = row + x * 4;
                auto &c = texture[y * width + x];
                c.r = px[0] / 255.0f;
                c.g = px[1] / 255.0f;
                c.b = px[2] / 255.0f;
                c.a = px[3] / 255.0f;
            }
        }
    } catch (const std::exception &e) {
        // Clean up libpng structs on error
        if (png_ptr) {
            if (info_ptr)
                png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
            else
                png_destroy_read_struct(&png_ptr, nullptr, nullptr);
        }
        helios_runtime_error("ERROR (readPNG): " + std::string(e.what()));
    }

    // Normal cleanup
    if (png_ptr) {
        if (info_ptr)
            png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
        else
            png_destroy_read_struct(&png_ptr, nullptr, nullptr);
    }
}


void helios::writePNG(const std::string &filename, uint width, uint height, const std::vector<helios::RGBAcolor> &pixel_data) {
    FILE *fp = fopen(filename.c_str(), "wb");
    if (!fp) {
        helios_runtime_error("ERROR (writePNG): failed to open image file.");
    }

    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) {
        helios_runtime_error("ERROR (writePNG): failed to create PNG write structure.");
    }

    png_infop info = png_create_info_struct(png);
    if (!info) {
        helios_runtime_error("ERROR (writePNG): failed to create PNG info structure.");
    }

    if (setjmp(png_jmpbuf(png))) {
        helios_runtime_error("ERROR (writePNG): init_io failed.");
    }

    png_init_io(png, fp);

    // Output is 8bit depth, RGBA format.
    png_set_IHDR(png, info, width, height, 8, PNG_COLOR_TYPE_RGBA, PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);

    // To remove the alpha channel for PNG_COLOR_TYPE_RGB format,
    // Use png_set_filler().
    // png_set_filler(png, 0, PNG_FILLER_AFTER);

    std::vector<unsigned char *> row_pointers;
    row_pointers.resize(height);

    std::vector<std::vector<unsigned char>> data;
    data.resize(height);

    for (uint row = 0; row < height; row++) {
        data.at(row).resize(4 * width);
        for (uint col = 0; col < width; col++) {
            data.at(row).at(4 * col) = (unsigned char) round(clamp(pixel_data.at(row * width + col).r, 0.f, 1.f) * 255.f);
            data.at(row).at(4 * col + 1) = (unsigned char) round(clamp(pixel_data.at(row * width + col).g, 0.f, 1.f) * 255.f);
            data.at(row).at(4 * col + 2) = (unsigned char) round(clamp(pixel_data.at(row * width + col).b, 0.f, 1.f) * 255.f);
            data.at(row).at(4 * col + 3) = (unsigned char) round(clamp(pixel_data.at(row * width + col).a, 0.f, 1.f) * 255.f);
        }
        row_pointers.at(row) = &data.at(row).at(0);
    }

    png_write_image(png, &row_pointers.at(0));
    png_write_end(png, nullptr);

    fclose(fp);

    png_destroy_write_struct(&png, &info);
}

namespace {
    // libpng reports an error by calling the error function, which must not return. The message is kept outside the caller's stack frame, whose
    // local variables are indeterminate after the longjmp back to its setjmp.
    thread_local char single_channel_png_error[256];

    void singleChannelPNGError(png_structp png_ptr, png_const_charp message) {
        std::snprintf(single_channel_png_error, sizeof(single_channel_png_error), "%s", message);
        png_longjmp(png_ptr, 1);
    }

    // Warnings (for example about an unusual color profile) do not affect the pixel values, so they are not printed
    void singleChannelPNGWarning(png_structp, png_const_charp) {
    }
} // namespace

void helios::readPNGSingleChannel(const std::string &filename, uint &width, uint &height, std::vector<uint16_t> &pixel_values) {
    const std::string prefix = "ERROR (readPNGSingleChannel): ";
    std::string extension = getFileExtension(filename);
    std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char c) { return std::tolower(c); });
    if (extension != ".png") {
        helios_runtime_error(prefix + "File " + filename + " is not PNG format. Save it as an 8-bit or 16-bit grayscale PNG.");
    }

    const std::string resolved_path = resolveFilePath(filename).string();
    std::unique_ptr<FILE, int (*)(FILE *)> fp(fopen(resolved_path.c_str(), "rb"), fclose);
    if (!fp) {
        helios_runtime_error(prefix + "File " + resolved_path + " could not be opened. Check that the file exists and that you have permission to read it.");
    }

    single_channel_png_error[0] = '\0';
    png_structp png_ptr = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, singleChannelPNGError, singleChannelPNGWarning);
    png_infop info_ptr = png_ptr != nullptr ? png_create_info_struct(png_ptr) : nullptr;
    if (png_ptr == nullptr || info_ptr == nullptr) {
        png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
        helios_runtime_error(prefix + "Failed to create the PNG structures for " + filename + ".");
    }

    std::string error;
    std::vector<std::vector<png_byte>> rows;
    std::vector<png_bytep> row_pointers;
    png_byte bit_depth = 0;
    // libpng reports errors by longjmp, so nothing with a destructor is created between setjmp and the reads
    if (setjmp(png_jmpbuf(png_ptr))) {
        error = "File " + filename + " could not be read as a PNG image (" + std::string(single_channel_png_error) + ").";
    } else {
        png_init_io(png_ptr, fp.get());
        png_read_info(png_ptr, info_ptr);
        bit_depth = png_get_bit_depth(png_ptr, info_ptr);
        const png_byte color_type = png_get_color_type(png_ptr, info_ptr);
        if (color_type == PNG_COLOR_TYPE_PALETTE) {
            error = "File " + filename + " is an indexed-color PNG, whose pixel values are indices into a color table and are expanded to colors when read. Save it as an 8-bit or 16-bit grayscale PNG with the same values.";
        } else if (color_type != PNG_COLOR_TYPE_GRAY) {
            error = "File " + filename + " has more than one channel (color or transparency). Save it as an 8-bit or 16-bit grayscale PNG without transparency.";
        } else if (bit_depth != 8 && bit_depth != 16) {
            error = "File " + filename + " has a bit depth of " + std::to_string(bit_depth) + ". Save it with a bit depth of 8 or 16.";
        } else if (png_get_valid(png_ptr, info_ptr, PNG_INFO_tRNS)) {
            error = "File " + filename + " marks one gray value as transparent. Save it without transparency.";
        } else {
            png_set_interlace_handling(png_ptr);
            png_read_update_info(png_ptr, info_ptr);
            width = png_get_image_width(png_ptr, info_ptr);
            height = png_get_image_height(png_ptr, info_ptr);
            rows.assign(height, std::vector<png_byte>(png_get_rowbytes(png_ptr, info_ptr)));
            row_pointers.resize(height);
            for (uint y = 0; y < height; y++) {
                row_pointers[y] = rows[y].data();
            }
            png_read_image(png_ptr, row_pointers.data());
        }
    }
    png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
    if (!error.empty()) {
        helios_runtime_error(prefix + error);
    }

    // 16-bit samples are stored most significant byte first
    pixel_values.resize(size_t(width) * height);
    for (uint y = 0; y < height; y++) {
        for (uint x = 0; x < width; x++) {
            pixel_values[size_t(y) * width + x] = bit_depth == 16 ? uint16_t((rows[y][2 * x] << 8) | rows[y][2 * x + 1]) : rows[y][x];
        }
    }
}

void helios::writePNGSingleChannel(const std::string &filename, uint width, uint height, const std::vector<uint16_t> &pixel_values, uint bit_depth) {
    const std::string prefix = "ERROR (writePNGSingleChannel): ";
    if (bit_depth != 8 && bit_depth != 16) {
        helios_runtime_error(prefix + "The bit depth must be 8 or 16, but " + std::to_string(bit_depth) + " was given.");
    }
    if (pixel_values.size() != size_t(width) * height) {
        helios_runtime_error(prefix + "There are " + std::to_string(pixel_values.size()) + " pixel values for a " + std::to_string(width) + "x" + std::to_string(height) + " image, which needs " + std::to_string(size_t(width) * height) + ".");
    }
    if (bit_depth == 8) {
        const auto largest = std::max_element(pixel_values.begin(), pixel_values.end());
        if (largest != pixel_values.end() && *largest > 255) {
            helios_runtime_error(prefix + "The value " + std::to_string(*largest) + " does not fit in an 8-bit image. Use a bit depth of 16.");
        }
    }

    const size_t bytes_per_pixel = bit_depth / 8;
    std::vector<std::vector<png_byte>> rows(height, std::vector<png_byte>(width * bytes_per_pixel));
    for (uint y = 0; y < height; y++) {
        for (uint x = 0; x < width; x++) {
            const uint16_t value = pixel_values[size_t(y) * width + x];
            if (bit_depth == 16) {
                rows[y][2 * x] = png_byte(value >> 8); // most significant byte first
                rows[y][2 * x + 1] = png_byte(value & 0xFF);
            } else {
                rows[y][x] = png_byte(value);
            }
        }
    }
    std::vector<png_bytep> row_pointers(height);
    for (uint y = 0; y < height; y++) {
        row_pointers[y] = rows[y].data();
    }

    FILE *fp = fopen(filename.c_str(), "wb");
    if (fp == nullptr) {
        helios_runtime_error(prefix + "File " + filename + " could not be opened for writing. Check that the directory exists and that you have permission to write to it.");
    }
    single_channel_png_error[0] = '\0';
    png_structp png_ptr = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, singleChannelPNGError, singleChannelPNGWarning);
    png_infop info_ptr = png_ptr != nullptr ? png_create_info_struct(png_ptr) : nullptr;
    if (png_ptr == nullptr || info_ptr == nullptr) {
        png_destroy_write_struct(&png_ptr, &info_ptr);
        fclose(fp);
        std::filesystem::remove(filename);
        helios_runtime_error(prefix + "Failed to create the PNG structures for " + filename + ".");
    }
    bool failed = false;
    if (setjmp(png_jmpbuf(png_ptr))) {
        failed = true;
    } else {
        png_init_io(png_ptr, fp);
        png_set_IHDR(png_ptr, info_ptr, width, height, int(bit_depth), PNG_COLOR_TYPE_GRAY, PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
        png_write_info(png_ptr, info_ptr);
        png_write_image(png_ptr, row_pointers.data());
        png_write_end(png_ptr, nullptr);
    }
    png_destroy_write_struct(&png_ptr, &info_ptr);
    // A failed write (including a failed flush when the file is closed) would leave a truncated image behind
    const bool closed = fclose(fp) == 0;
    if (failed || !closed) {
        std::filesystem::remove(filename);
        helios_runtime_error(prefix + "Writing " + filename + " failed" + (failed ? " (" + std::string(single_channel_png_error) + ")" : " when the file was closed") + ". Check that there is space on the disk.");
    }
}

namespace {

    //! A point in texture coordinates, for classMapAreaFractions()
    struct TextureCoordinate {
        double u;
        double v;
    };

    // Area of the part of a convex polygon inside the rectangle u0 <= u <= u1, v0 <= v <= v1, by Sutherland-Hodgman clipping
    double clippedPolygonArea(const std::vector<TextureCoordinate> &polygon, double u0, double u1, double v0, double v1) {
        std::vector<TextureCoordinate> clipped = polygon;
        auto clip = [&clipped](auto inside, auto intersect) {
            std::vector<TextureCoordinate> output;
            for (size_t i = 0; i < clipped.size(); i++) {
                const TextureCoordinate &current = clipped[i];
                const TextureCoordinate &previous = clipped[(i + clipped.size() - 1) % clipped.size()];
                if (inside(current)) {
                    if (!inside(previous)) {
                        output.push_back(intersect(previous, current));
                    }
                    output.push_back(current);
                } else if (inside(previous)) {
                    output.push_back(intersect(previous, current));
                }
            }
            clipped = output;
        };
        auto at_u = [](double edge) { return [edge](const TextureCoordinate &a, const TextureCoordinate &b) { return TextureCoordinate{edge, a.v + (b.v - a.v) * (edge - a.u) / (b.u - a.u)}; }; };
        auto at_v = [](double edge) { return [edge](const TextureCoordinate &a, const TextureCoordinate &b) { return TextureCoordinate{a.u + (b.u - a.u) * (edge - a.v) / (b.v - a.v), edge}; }; };
        clip([u0](const TextureCoordinate &p) { return p.u >= u0; }, at_u(u0));
        clip([u1](const TextureCoordinate &p) { return p.u <= u1; }, at_u(u1));
        clip([v0](const TextureCoordinate &p) { return p.v >= v0; }, at_v(v0));
        clip([v1](const TextureCoordinate &p) { return p.v <= v1; }, at_v(v1));
        double twice_area = 0;
        for (size_t i = 0; i < clipped.size(); i++) {
            const TextureCoordinate &a = clipped[i];
            const TextureCoordinate &b = clipped[(i + 1) % clipped.size()];
            twice_area += a.u * b.v - b.u * a.v;
        }
        return 0.5 * std::fabs(twice_area);
    }

} // namespace

namespace {

    // Calls visit(texel class, covered area) for each texel of a class above 0 that the polygon covers, until visit returns false
    template<typename Visitor>
    void visitCoveredTexels(const std::vector<uint16_t> &classes, const helios::int2 &resolution, const std::vector<helios::vec2> &uv, Visitor visit) {
        const int width = resolution.x;
        const int height = resolution.y;
        std::vector<TextureCoordinate> polygon;
        double u_min = 1e30, u_max = -1e30, v_min = 1e30, v_max = -1e30;
        for (const helios::vec2 &corner: uv) {
            polygon.push_back({corner.x, corner.y});
            u_min = std::min(u_min, double(corner.x));
            u_max = std::max(u_max, double(corner.x));
            v_min = std::min(v_min, double(corner.y));
            v_max = std::max(v_max, double(corner.y));
        }
        const double infinity = std::numeric_limits<double>::infinity();
        auto column_of = [width](double u) { return width == 1 ? 0 : std::clamp(int(std::floor((width - 1) * u)), 0, width - 1); };
        auto row_of = [height](double v) { return height == 1 ? 0 : std::clamp(int(std::floor((height - 1) * (1.0 - v))), 0, height - 1); };

        for (int row = row_of(v_max); row <= row_of(v_min); row++) {
            const double v_low = (height == 1 || row == height - 1) ? -infinity : 1.0 - double(row + 1) / double(height - 1);
            const double v_high = (height == 1 || row == 0) ? infinity : 1.0 - double(row) / double(height - 1);
            for (int column = column_of(u_min); column <= column_of(u_max); column++) {
                const uint16_t texel_class = classes.at(size_t(row) * width + column);
                if (texel_class == 0) {
                    continue;
                }
                const double u_low = (width == 1 || column == 0) ? -infinity : double(column) / double(width - 1);
                const double u_high = (width == 1 || column == width - 1) ? infinity : double(column + 1) / double(width - 1);
                const double area = clippedPolygonArea(polygon, std::max(u_low, u_min), std::min(u_high, u_max), std::max(v_low, v_min), std::min(v_high, v_max));
                if (area > 0 && !visit(texel_class, area)) {
                    return;
                }
            }
        }
    }

} // namespace

std::vector<std::pair<uint16_t, float>> helios::classMapAreaFractions(const std::vector<uint16_t> &classes, const helios::int2 &resolution, const std::vector<helios::vec2> &uv) {
    std::map<uint16_t, double> class_area;
    double total_area = 0;
    visitCoveredTexels(classes, resolution, uv, [&](uint16_t texel_class, double area) {
        class_area[texel_class] += area;
        total_area += area;
        return true;
    });

    std::vector<std::pair<uint16_t, float>> fractions;
    for (const auto &entry: class_area) {
        fractions.emplace_back(entry.first, float(entry.second / total_area));
    }
    return fractions;
}

bool helios::coversClassMap(const std::vector<uint16_t> &classes, const helios::int2 &resolution, const std::vector<helios::vec2> &uv) {
    bool covers = false;
    visitCoveredTexels(classes, resolution, uv, [&covers](uint16_t, double) {
        covers = true;
        return false;
    });
    return covers;
}


void helios::writePNG(const std::string &filename, uint width, uint height, const std::vector<unsigned char> &pixel_data) {

    // Convert pixel_data array into RGBcolor vector

    size_t pixels = width * height;

    std::vector<RGBAcolor> rgb_data;
    rgb_data.resize(pixels);

    size_t channels = pixel_data.size() / pixels;

    if (channels < 3) {
        helios_runtime_error("ERROR (writePNG): Pixel data must have at least 3 color channels");
    }

    // Convert pixel data into RGBA values
    for (size_t i = 0; i < pixels; i++) {
        rgb_data[i].r = float(pixel_data[i]) / 255.0f;
        rgb_data[i].g = float(pixel_data[i + pixels]) / 255.0f;
        rgb_data[i].b = float(pixel_data[i + 2 * pixels]) / 255.0f;
        rgb_data[i].a = channels > 3 ? float(pixel_data[i + 3 * pixels]) / 255.0f : 1.0f;
    }

    // Call RGB version of writePNG
    writePNG(filename, width, height, rgb_data);
}


//! Error exit function for JPEG library.
METHODDEF(void) jpg_error_exit(j_common_ptr cinfo) {
    char buffer[JMSG_LENGTH_MAX];
    (*cinfo->err->format_message)(cinfo, buffer);
    throw std::runtime_error(buffer);
}

void helios::readJPEG(const std::string &filename, uint &width, uint &height, std::vector<helios::RGBcolor> &pixel_data) {
    auto file_extension = getFileExtension(filename);
    if (file_extension != ".jpg" && file_extension != ".JPG" && file_extension != ".jpeg" && file_extension != ".JPEG") {
        helios_runtime_error("ERROR (Context::readJPEG): File " + filename + " is not JPEG format.");
    }

    jpeg_decompress_struct cinfo{};

    jpeg_error_mgr jerr{};
    JSAMPARRAY buffer;
    int row_stride;

    const std::string resolved_path = resolveFilePath(filename).string();
    std::unique_ptr<FILE, int (*)(FILE *)> infile(fopen(resolved_path.c_str(), "rb"), fclose);
    if (!infile) {
        helios_runtime_error("ERROR (Context::readJPEG): File " + resolved_path + " could not be opened. Check that the file exists and that you have permission to read it.");
    }

    cinfo.err = jpeg_std_error(&jerr);
    jerr.error_exit = jpg_error_exit;

    try {
        jpeg_create_decompress(&cinfo);
        jpeg_stdio_src(&cinfo, infile.get());
        (void) jpeg_read_header(&cinfo, (boolean) 1);

        (void) jpeg_start_decompress(&cinfo);

        row_stride = cinfo.output_width * cinfo.output_components;
        buffer = (*cinfo.mem->alloc_sarray)((j_common_ptr) &cinfo, JPOOL_IMAGE, row_stride, 1);

        width = cinfo.output_width;
        height = cinfo.output_height;

        if (cinfo.output_components != 3) {
            helios_runtime_error("ERROR (Context::readJPEG): Image file does not have RGB components.");
        } else if (width == 0 || height == 0) {
            helios_runtime_error("ERROR (Context::readJPEG): Image file is empty.");
        }

        pixel_data.resize(width * height);

        JSAMPLE *ba;
        int row = 0;
        while (cinfo.output_scanline < cinfo.output_height) {
            (void) jpeg_read_scanlines(&cinfo, buffer, 1);

            ba = buffer[0];

            for (int col = 0; col < row_stride; col += 3) {
                pixel_data.at(row * width + col / 3) = make_RGBcolor(ba[col] / 255.f, ba[col + 1] / 255.f, ba[col + 2] / 255.f);
            }

            row++;
        }

        (void) jpeg_finish_decompress(&cinfo);

        jpeg_destroy_decompress(&cinfo);
    } catch (...) {
        jpeg_destroy_decompress(&cinfo);
        throw;
    }
}

helios::int2 helios::getImageResolutionJPEG(const std::string &filename) {
    auto file_extension = getFileExtension(filename);
    if (file_extension != ".jpg" && file_extension != ".JPG" && file_extension != ".jpeg" && file_extension != ".JPEG") {
        helios_runtime_error("ERROR (Context::getImageResolutionJPEG): File " + filename + " is not JPEG format.");
    }

    jpeg_decompress_struct cinfo{};

    jpeg_error_mgr jerr{};
    const std::string resolved_path = resolveFilePath(filename).string();
    std::unique_ptr<FILE, int (*)(FILE *)> infile(fopen(resolved_path.c_str(), "rb"), fclose);
    if (!infile) {
        helios_runtime_error("ERROR (Context::getImageResolutionJPEG): File " + resolved_path + " could not be opened. Check that the file exists and that you have permission to read it.");
    }

    cinfo.err = jpeg_std_error(&jerr);
    jerr.error_exit = jpg_error_exit;

    try {
        jpeg_create_decompress(&cinfo);
        jpeg_stdio_src(&cinfo, infile.get());
        (void) jpeg_read_header(&cinfo, (boolean) 1);
        (void) jpeg_start_decompress(&cinfo);

        jpeg_destroy_decompress(&cinfo);
    } catch (...) {
        jpeg_destroy_decompress(&cinfo);
        throw;
    }

    return make_int2(cinfo.output_width, cinfo.output_height);
}

// ---------------------------------------------------------------------------
// Normal and bump maps
// ---------------------------------------------------------------------------

namespace {
    //! Whether a PNG file stores a single gray channel (with or without alpha), read from its header only
    bool pngIsGrayscale(const std::string &filename) {
        std::unique_ptr<FILE, int (*)(FILE *)> fp(fopen(filename.c_str(), "rb"), fclose);
        if (!fp) {
            helios::helios_runtime_error("ERROR (decodeNormalMapImage): File " + filename + " could not be opened. Check that the file exists and that you have permission to read it.");
        }
        single_channel_png_error[0] = '\0';
        png_structp png_ptr = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, singleChannelPNGError, singleChannelPNGWarning);
        png_infop info_ptr = png_ptr != nullptr ? png_create_info_struct(png_ptr) : nullptr;
        if (png_ptr == nullptr || info_ptr == nullptr) {
            png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
            helios::helios_runtime_error("ERROR (decodeNormalMapImage): Failed to create the PNG structures for " + filename + ".");
        }
        bool failed = false;
        png_byte color_type = 0;
        if (setjmp(png_jmpbuf(png_ptr))) {
            failed = true;
        } else {
            png_init_io(png_ptr, fp.get());
            png_read_info(png_ptr, info_ptr);
            color_type = png_get_color_type(png_ptr, info_ptr);
        }
        png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
        if (failed) {
            helios::helios_runtime_error("ERROR (decodeNormalMapImage): File " + filename + " could not be read as a PNG image (" + std::string(single_channel_png_error) + ").");
        }
        return color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA;
    }

    //! Image of a normal or bump map read into floating point channels, rows from the top
    struct NormalMapSourceImage {
        uint width = 0;
        uint height = 0;
        //! Three channels per texel for an RGB source, or one for a full-precision grayscale bump map
        std::vector<float> values;
        uint channels = 0;
    };

    std::string lowercaseExtension(const std::string &file) {
        std::string extension = helios::getFileExtension(file);
        std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char c) { return std::tolower(c); });
        return extension;
    }

    NormalMapSourceImage readNormalMapSource(const std::string &file, bool grayscale_at_full_precision) {
        NormalMapSourceImage image;
        const std::string extension = lowercaseExtension(file);
        if (extension == ".png") {
            if (grayscale_at_full_precision && pngIsGrayscale(file)) {
                // A gray PNG with an alpha channel cannot be read by readPNGSingleChannel(), so it goes through readPNG() at 8 bits
                std::vector<uint16_t> gray;
                bool has_alpha = helios::PNGHasAlpha(file.c_str());
                if (!has_alpha) {
                    std::unique_ptr<FILE, int (*)(FILE *)> fp(fopen(file.c_str(), "rb"), fclose);
                    png_structp png_ptr = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, singleChannelPNGError, singleChannelPNGWarning);
                    png_infop info_ptr = png_ptr != nullptr ? png_create_info_struct(png_ptr) : nullptr;
                    if (png_ptr == nullptr || info_ptr == nullptr || !fp) {
                        png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
                        helios::helios_runtime_error("ERROR (decodeNormalMapImage): File " + file + " could not be opened as a PNG image.");
                    }
                    volatile png_byte bit_depth = 8;
                    bool failed = false;
                    // libpng reports errors by longjmp, so setjmp stands alone as the condition, as the standard requires
                    if (setjmp(png_jmpbuf(png_ptr))) {
                        failed = true;
                    } else {
                        png_init_io(png_ptr, fp.get());
                        png_read_info(png_ptr, info_ptr);
                        bit_depth = png_get_bit_depth(png_ptr, info_ptr);
                    }
                    png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
                    if (failed) {
                        helios::helios_runtime_error("ERROR (decodeNormalMapImage): File " + file + " could not be read as a PNG image (" + std::string(single_channel_png_error) + ").");
                    }
                    if (bit_depth == 8 || bit_depth == 16) {
                        helios::readPNGSingleChannel(file, image.width, image.height, gray);
                        const float scale = bit_depth == 16 ? 1.f / 65535.f : 1.f / 255.f;
                        image.channels = 1;
                        image.values.resize(gray.size());
                        for (size_t i = 0; i < gray.size(); i++) {
                            image.values[i] = float(gray[i]) * scale;
                        }
                        return image;
                    }
                }
            }
            std::vector<helios::RGBAcolor> pixels;
            helios::readPNG(file, image.width, image.height, pixels);
            image.channels = 3;
            image.values.resize(pixels.size() * 3);
            for (size_t i = 0; i < pixels.size(); i++) {
                image.values[3 * i + 0] = pixels[i].r;
                image.values[3 * i + 1] = pixels[i].g;
                image.values[3 * i + 2] = pixels[i].b;
            }
        } else if (extension == ".jpg" || extension == ".jpeg") {
            std::vector<helios::RGBcolor> pixels;
            helios::readJPEG(file, image.width, image.height, pixels);
            image.channels = 3;
            image.values.resize(pixels.size() * 3);
            for (size_t i = 0; i < pixels.size(); i++) {
                image.values[3 * i + 0] = pixels[i].r;
                image.values[3 * i + 1] = pixels[i].g;
                image.values[3 * i + 2] = pixels[i].b;
            }
        } else {
            helios::helios_runtime_error("ERROR (decodeNormalMapImage): File " + file + " is not a PNG or JPEG image. Normal and bump maps must be PNG (.png) or JPEG (.jpg, .jpeg) files.");
        }
        if (image.width == 0 || image.height == 0) {
            helios::helios_runtime_error("ERROR (decodeNormalMapImage): File " + file + " has no pixels.");
        }
        return image;
    }

    //! Fraction of texels of an RGB source whose three channels are equal to within one 8-bit step
    float grayTexelFraction(const NormalMapSourceImage &image) {
        if (image.channels == 1) {
            return 1.f;
        }
        const size_t count = size_t(image.width) * image.height;
        size_t gray = 0;
        for (size_t i = 0; i < count; i++) {
            const float r = image.values[3 * i], g = image.values[3 * i + 1], b = image.values[3 * i + 2];
            // Within about one 8-bit step, since a grayscale image stored as an RGB JPEG decodes with channels a step apart
            if (std::fabs(r - g) < 1.5f / 255.f && std::fabs(g - b) < 1.5f / 255.f) {
                gray++;
            }
        }
        return float(gray) / float(count);
    }

    int16_t toSnorm16(float value) {
        return int16_t(std::lround(std::clamp(value, -1.f, 1.f) * 32767.f));
    }
} // namespace

helios::vec3 helios::NormalMapTexels::getNormal(int column, int row_from_top) const {
    const size_t index = 2 * (size_t(row_from_top) * size_t(resolution.x) + size_t(column));
    const float x = float(xy[index]) / 32767.f;
    const float y = float(xy[index + 1]) / 32767.f;
    const float z = std::sqrt(std::max(0.f, 1.f - x * x - y * y));
    return normalize(make_vec3(x, y, z));
}

helios::vec3 helios::NormalMapTexels::sampleNearest(const helios::vec2 &uv) const {
    const int column = std::clamp(int(std::floor(float(resolution.x - 1) * uv.x)), 0, resolution.x - 1);
    const int row = std::clamp(int(std::floor(float(resolution.y - 1) * (1.f - uv.y))), 0, resolution.y - 1);
    return getNormal(column, row);
}

helios::vec3 helios::NormalMapTexels::sampleBilinear(const helios::vec2 &uv) const {
    const float fx = float(resolution.x - 1) * uv.x - 0.5f;
    const float fy = float(resolution.y - 1) * (1.f - uv.y) - 0.5f;
    const int x0 = int(std::floor(fx));
    const int y0 = int(std::floor(fy));
    const float wx = fx - float(x0);
    const float wy = fy - float(y0);
    const int c0 = std::clamp(x0, 0, resolution.x - 1), c1 = std::clamp(x0 + 1, 0, resolution.x - 1);
    const int r0 = std::clamp(y0, 0, resolution.y - 1), r1 = std::clamp(y0 + 1, 0, resolution.y - 1);
    const vec3 blended = (1.f - wy) * ((1.f - wx) * getNormal(c0, r0) + wx * getNormal(c1, r0)) + wy * ((1.f - wx) * getNormal(c0, r1) + wx * getNormal(c1, r1));
    return normalize(blended);
}

size_t helios::NormalMapTexels::getMemoryBytes() const {
    return xy.size() * sizeof(int16_t);
}

helios::NormalMapTexels helios::decodeNormalMapImage(const std::string &file, NormalMapKind kind, float strength, bool flip_green) {
    const std::string prefix = "ERROR (decodeNormalMapImage): ";
    if (kind != NORMAL_MAP_TANGENT_SPACE && kind != NORMAL_MAP_BUMP) {
        helios_runtime_error(prefix + "The kind of map must be NORMAL_MAP_TANGENT_SPACE or NORMAL_MAP_BUMP.");
    }
    if (!std::isfinite(strength) || strength <= 0.f) {
        helios_runtime_error(prefix + "The strength of map " + file + " must be a finite value greater than zero, but " + std::to_string(strength) + " was given. To remove a map, clear it instead.");
    }
    if (kind == NORMAL_MAP_BUMP && flip_green) {
        helios_runtime_error(prefix + "Flipping the green channel applies only to tangent-space normal maps, but " + file + " was given as a bump map.");
    }
    const std::string resolved = resolveFilePath(file).string();

    NormalMapTexels texels;
    texels.file = resolved;
    texels.kind = kind;
    texels.strength = strength;
    texels.flip_green = flip_green;

    const NormalMapSourceImage image = readNormalMapSource(resolved, kind == NORMAL_MAP_BUMP);
    const int W = int(image.width), H = int(image.height);
    texels.resolution = make_int2(W, H);
    texels.xy.resize(2 * size_t(W) * size_t(H));

    if (kind == NORMAL_MAP_TANGENT_SPACE) {
        if (grayTexelFraction(image) >= 0.995f) {
            helios_runtime_error(prefix + "File " + file + " was given as a tangent-space normal map, but it is a grayscale image, which is a height (bump) map. Use setMaterialBumpMap() or setPrimitiveBumpMap() for it.");
        }
        for (size_t i = 0; i < size_t(W) * size_t(H); i++) {
            float x = 2.f * image.values[3 * i] - 1.f;
            float y = 2.f * image.values[3 * i + 1] - 1.f;
            float z = std::max(0.f, 2.f * image.values[3 * i + 2] - 1.f);
            if (flip_green) {
                y = -y;
            }
            vec3 n = make_vec3(x, y, z);
            if (n.magnitude() < 1e-6f) {
                n = make_vec3(0, 0, 1);
            }
            n.normalize();
            if (strength != 1.f) {
                n = make_vec3(strength * n.x, strength * n.y, n.z);
                n.normalize();
            }
            texels.xy[2 * i] = toSnorm16(n.x);
            texels.xy[2 * i + 1] = toSnorm16(n.y);
        }
    } else {
        std::vector<float> height(size_t(W) * size_t(H));
        for (size_t i = 0; i < height.size(); i++) {
            height[i] = image.channels == 1 ? image.values[i] : 0.2126f * image.values[3 * i] + 0.7152f * image.values[3 * i + 1] + 0.0722f * image.values[3 * i + 2];
        }
        auto h = [&](int row, int column) { return height[size_t(std::clamp(row, 0, H - 1)) * size_t(W) + size_t(std::clamp(column, 0, W - 1))]; };
        const float weights[3] = {3.f / 32.f, 10.f / 32.f, 3.f / 32.f};
        for (int row = 0; row < H; row++) {
            for (int column = 0; column < W; column++) {
                float gradient_right = 0.f;
                float gradient_up = 0.f;
                for (int k = -1; k <= 1; k++) {
                    gradient_right += weights[k + 1] * (h(row + k, column + 1) - h(row + k, column - 1));
                    gradient_up += weights[k + 1] * (h(row - 1, column + k) - h(row + 1, column + k));
                }
                vec3 n = make_vec3(-strength * gradient_right, -strength * gradient_up, 1.f);
                n.normalize();
                const size_t i = size_t(row) * size_t(W) + size_t(column);
                texels.xy[2 * i] = toSnorm16(n.x);
                texels.xy[2 * i + 1] = toSnorm16(n.y);
            }
        }
    }
    return texels;
}

helios::NormalMapKind helios::classifyBumpImage(const std::string &file) {
    const std::string resolved = resolveFilePath(file).string();
    const std::string extension = lowercaseExtension(resolved);
    if (extension == ".png" && pngIsGrayscale(resolved)) {
        return NORMAL_MAP_BUMP;
    }
    const NormalMapSourceImage image = readNormalMapSource(resolved, false);
    if (grayTexelFraction(image) >= 0.995f) {
        return NORMAL_MAP_BUMP;
    }
    double mean_x = 0, mean_y = 0, mean_z = 0;
    const size_t count = size_t(image.width) * image.height;
    for (size_t i = 0; i < count; i++) {
        mean_x += 2.0 * image.values[3 * i] - 1.0;
        mean_y += 2.0 * image.values[3 * i + 1] - 1.0;
        mean_z += 2.0 * image.values[3 * i + 2] - 1.0;
    }
    mean_x /= double(count);
    mean_y /= double(count);
    mean_z /= double(count);
    if (mean_z > 0.5 && std::fabs(mean_x) < 0.25 && std::fabs(mean_y) < 0.25) {
        return NORMAL_MAP_TANGENT_SPACE;
    }
    helios_runtime_error("ERROR (classifyBumpImage): File " + file + " is neither a grayscale height (bump) map nor a tangent-space normal map (whose colours average about (0.5, 0.5, 1)): its mean decoded normal is (" + std::to_string(mean_x) +
                         ", " + std::to_string(mean_y) + ", " + std::to_string(mean_z) + "). Check that the material's bump line names the right image.");
    return NORMAL_MAP_NONE;
}

bool helios::computeTangentFrame(const vec3 &p0, const vec3 &p1, const vec3 &p2, const vec2 &uv0, const vec2 &uv1, const vec2 &uv2, vec3 &dPdu, vec3 &dPdv) {
    const vec3 e1 = p1 - p0;
    const vec3 e2 = p2 - p0;
    const float du1 = uv1.x - uv0.x, dv1 = uv1.y - uv0.y;
    const float du2 = uv2.x - uv0.x, dv2 = uv2.y - uv0.y;
    const float J = du1 * dv2 - du2 * dv1;
    const float scale = (std::fabs(du1) + std::fabs(du2)) * (std::fabs(dv1) + std::fabs(dv2));
    if (!(std::fabs(J) > 1e-6f * scale) || scale == 0.f) {
        return false;
    }
    dPdu = (dv2 * e1 - dv1 * e2) / J;
    dPdv = (du1 * e2 - du2 * e1) / J;
    return true;
}

helios::vec3 helios::applyTangentSpaceNormal(const vec3 &tangent_normal, const vec3 &dPdu, const vec3 &dPdv, const vec3 &normal) {
    // An orthonormal frame, as in MikkTSpace (glTF, Blender): the tangent is dP/du made perpendicular to the normal, and the bitangent is perpendicular to both, on the side of dP/dv
    vec3 T = dPdu - normal * (normal * dPdu);
    const float lt = T.magnitude();
    if (lt < 1e-12f) {
        return normal;
    }
    T = T / lt;
    vec3 B = cross(normal, T);
    const float side = B * dPdv;
    if (side == 0.f) {
        return normal;
    }
    if (side < 0.f) {
        B = -1.f * B;
    }
    vec3 n = tangent_normal.x * T + tangent_normal.y * B + tangent_normal.z * normal;
    n.normalize();
    return n;
}

static void writeJPEGInternal(const std::string &a_filename, uint width, uint height, const std::vector<helios::RGBcolor> &pixel_data, const helios::ImageEXIFData *metadata) {

    std::string filename = a_filename;
    auto file_extension = helios::getFileExtension(filename);
    if (file_extension != ".jpg" && file_extension != ".JPG" && file_extension != ".jpeg" && file_extension != ".JPEG") {
        filename.append(".jpeg");
    }

    if (pixel_data.size() != width * height) {
        helios_runtime_error("ERROR (Context::writeJPEG): Pixel data does not have size of width*height.");
    }

    const uint bsize = 3 * width * height;
    std::vector<unsigned char> screen_shot_trans(bsize);

    size_t ii = 0;
    for (size_t i = 0; i < width * height; i++) {
        screen_shot_trans.at(ii) = (unsigned char) round(helios::clamp(pixel_data.at(i).r, 0.f, 1.f) * 255);
        screen_shot_trans.at(ii + 1) = (unsigned char) round(helios::clamp(pixel_data.at(i).g, 0.f, 1.f) * 255);
        screen_shot_trans.at(ii + 2) = (unsigned char) round(helios::clamp(pixel_data.at(i).b, 0.f, 1.f) * 255);
        ii += 3;
    }

    struct jpeg_compress_struct cinfo{};

    struct jpeg_error_mgr jerr{};

    cinfo.err = jpeg_std_error(&jerr);
    jerr.error_exit = jpg_error_exit;

    JSAMPROW row_pointer;
    int row_stride;

    std::unique_ptr<FILE, int (*)(FILE *)> outfile(fopen(filename.c_str(), "wb"), fclose);
    if (!outfile) {
        helios_runtime_error("ERROR (Context::writeJPEG): File " + filename + " could not be opened. Check that the file path is correct you have permission to write to it.");
    }

    jpeg_create_compress(&cinfo);
    jpeg_stdio_dest(&cinfo, outfile.get());

    cinfo.image_width = width; /* image width and height, in pixels */
    cinfo.image_height = height;
    cinfo.input_components = 3; /* # of color components per pixel */
    cinfo.in_color_space = JCS_RGB; /* colorspace of input image */

    jpeg_set_defaults(&cinfo);

    jpeg_set_quality(&cinfo, 100, (boolean) 1 /* limit to baseline-JPEG values */);

    jpeg_start_compress(&cinfo, (boolean) 1);

    if (metadata != nullptr) {
        // EXIF APP1 first, then optionally XMP APP1.
        std::vector<unsigned char> exif_seg = helios::detail::buildEXIFAppSegment(*metadata);
        jpeg_write_marker(&cinfo, JPEG_APP0 + 1, exif_seg.data(), static_cast<unsigned int>(exif_seg.size()));
        if (metadata->xmp_valid) {
            std::vector<unsigned char> xmp_seg = helios::detail::buildXMPAppSegment(*metadata);
            jpeg_write_marker(&cinfo, JPEG_APP0 + 1, xmp_seg.data(), static_cast<unsigned int>(xmp_seg.size()));
        }
    }

    try {
        row_stride = width * 3; /* JSAMPLEs per row in image_buffer */

        while (cinfo.next_scanline < cinfo.image_height) {
            row_pointer = (JSAMPROW) &screen_shot_trans[(cinfo.image_height - cinfo.next_scanline - 1) * row_stride];
            (void) jpeg_write_scanlines(&cinfo, &row_pointer, 1);
        }

        jpeg_finish_compress(&cinfo);
        jpeg_destroy_compress(&cinfo);
    } catch (...) {
        jpeg_destroy_compress(&cinfo);
        throw;
    }
}

void helios::writeJPEG(const std::string &a_filename, uint width, uint height, const std::vector<helios::RGBcolor> &pixel_data) {
    writeJPEGInternal(a_filename, width, height, pixel_data, nullptr);
}

void helios::writeJPEG(const std::string &a_filename, uint width, uint height, const std::vector<helios::RGBcolor> &pixel_data, const helios::ImageEXIFData &metadata) {
    writeJPEGInternal(a_filename, width, height, pixel_data, &metadata);
}

void helios::writeJPEG(const std::string &a_filename, uint width, uint height, const std::vector<unsigned char> &pixel_data) {

    // Convert pixel_data array into RGBcolor vector

    size_t pixels = width * height;

    std::vector<RGBcolor> rgb_data;
    rgb_data.resize(pixels);

    size_t channels = pixel_data.size() / pixels;

    if (channels < 3) {
        helios_runtime_error("ERROR (writeJPEG): Pixel data must have at least 3 color channels");
    }

    // Convert pixel data into RGB values
    for (size_t i = 0; i < pixels; i++) {
        rgb_data[i].r = scast<float>(pixel_data[i]) / 255.0f;
        rgb_data[i].g = scast<float>(pixel_data[i + pixels]) / 255.0f;
        rgb_data[i].b = scast<float>(pixel_data[i + 2 * pixels]) / 255.0f;
    }

    // Call RGB version of writeJPEG
    writeJPEG(a_filename, width, height, rgb_data);
}

void helios::writeEXR(const std::string &filename, uint width, uint height, const std::vector<float> &pixel_data, const std::string &channel_name) {

    if (pixel_data.size() != width * height) {
        helios_runtime_error("ERROR (writeEXR): pixel_data size (" + std::to_string(pixel_data.size()) + ") does not match width*height (" + std::to_string(width * height) + ").");
    }

    EXRHeader header;
    InitEXRHeader(&header);

    EXRImage image;
    InitEXRImage(&image);

    image.num_channels = 1;
    image.width = scast<int>(width);
    image.height = scast<int>(height);

    float *image_ptr[1];
    image_ptr[0] = const_cast<float *>(pixel_data.data());

    image.images = reinterpret_cast<unsigned char **>(image_ptr);

    header.num_channels = 1;
    header.channels = scast<EXRChannelInfo *>(malloc(sizeof(EXRChannelInfo)));
    strncpy(header.channels[0].name, channel_name.c_str(), 255);
    header.channels[0].name[255] = '\0';

    header.pixel_types = scast<int *>(malloc(sizeof(int)));
    header.requested_pixel_types = scast<int *>(malloc(sizeof(int)));
    header.pixel_types[0] = TINYEXR_PIXELTYPE_FLOAT;
    header.requested_pixel_types[0] = TINYEXR_PIXELTYPE_FLOAT;

    header.compression_type = TINYEXR_COMPRESSIONTYPE_ZIP;

    const char *err = nullptr;
    int ret = SaveEXRImageToFile(&image, &header, filename.c_str(), &err);

    free(header.channels);
    free(header.pixel_types);
    free(header.requested_pixel_types);

    if (ret != TINYEXR_SUCCESS) {
        std::string error_msg = "ERROR (writeEXR): Failed to write EXR file '" + filename + "'";
        if (err) {
            error_msg += ": " + std::string(err);
            FreeEXRErrorMessage(err);
        }
        helios_runtime_error(error_msg);
    }
}

void helios::writeEXR(const std::string &filename, uint width, uint height, const std::vector<std::vector<float>> &channel_data, const std::vector<std::string> &channel_names) {

    if (channel_data.size() != channel_names.size()) {
        helios_runtime_error("ERROR (writeEXR): channel_data size (" + std::to_string(channel_data.size()) + ") does not match channel_names size (" + std::to_string(channel_names.size()) + ").");
    }
    if (channel_data.empty()) {
        helios_runtime_error("ERROR (writeEXR): channel_data is empty.");
    }
    for (size_t c = 0; c < channel_data.size(); c++) {
        if (channel_data[c].size() != width * height) {
            helios_runtime_error("ERROR (writeEXR): channel_data[" + std::to_string(c) + "] size (" + std::to_string(channel_data[c].size()) + ") does not match width*height (" + std::to_string(width * height) + ").");
        }
    }

    int num_channels = scast<int>(channel_data.size());

    // Map band names to standard EXR channel names (R, G, B, A) for broad compatibility.
    // Names that don't map to a standard channel are kept as-is.
    auto mapChannelName = [](const std::string &name) -> std::string {
        std::string lower = name;
        std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
        if (lower == "r" || lower == "red") return "R";
        if (lower == "g" || lower == "green") return "G";
        if (lower == "b" || lower == "blue") return "B";
        if (lower == "a" || lower == "alpha") return "A";
        return name;
    };

    std::vector<std::string> exr_channel_names(num_channels);
    for (int c = 0; c < num_channels; c++) {
        exr_channel_names[c] = mapChannelName(channel_names[c]);
    }

    // Sort channels alphabetically (EXR convention)
    std::vector<size_t> sort_indices(num_channels);
    for (size_t i = 0; i < sort_indices.size(); i++) {
        sort_indices[i] = i;
    }
    std::sort(sort_indices.begin(), sort_indices.end(), [&](size_t a, size_t b) {
        return exr_channel_names[a] < exr_channel_names[b];
    });

    EXRHeader header;
    InitEXRHeader(&header);

    EXRImage image;
    InitEXRImage(&image);

    image.num_channels = num_channels;
    image.width = scast<int>(width);
    image.height = scast<int>(height);

    std::vector<float *> image_ptrs(num_channels);
    for (int c = 0; c < num_channels; c++) {
        image_ptrs[c] = const_cast<float *>(channel_data[sort_indices[c]].data());
    }
    image.images = reinterpret_cast<unsigned char **>(image_ptrs.data());

    header.num_channels = num_channels;
    header.channels = scast<EXRChannelInfo *>(malloc(sizeof(EXRChannelInfo) * num_channels));
    header.pixel_types = scast<int *>(malloc(sizeof(int) * num_channels));
    header.requested_pixel_types = scast<int *>(malloc(sizeof(int) * num_channels));

    for (int c = 0; c < num_channels; c++) {
        strncpy(header.channels[c].name, exr_channel_names[sort_indices[c]].c_str(), 255);
        header.channels[c].name[255] = '\0';
        header.pixel_types[c] = TINYEXR_PIXELTYPE_FLOAT;
        header.requested_pixel_types[c] = TINYEXR_PIXELTYPE_FLOAT;
    }

    header.compression_type = TINYEXR_COMPRESSIONTYPE_ZIP;

    const char *err = nullptr;
    int ret = SaveEXRImageToFile(&image, &header, filename.c_str(), &err);

    free(header.channels);
    free(header.pixel_types);
    free(header.requested_pixel_types);

    if (ret != TINYEXR_SUCCESS) {
        std::string error_msg = "ERROR (writeEXR): Failed to write EXR file '" + filename + "'";
        if (err) {
            error_msg += ": " + std::string(err);
            FreeEXRErrorMessage(err);
        }
        helios_runtime_error(error_msg);
    }
}

void helios::readEXR(const std::string &filename, uint &width, uint &height, std::vector<std::vector<float>> &channel_data, std::vector<std::string> &channel_names) {
    if (filename.empty()) {
        helios_runtime_error("ERROR (readEXR): The file name is empty.");
    }
    const std::string path = resolveFilePath(filename).string();

    auto fail = [&](const std::string &what, const char *err) {
        std::string message = "ERROR (readEXR): " + what + " '" + path + "'";
        if (err != nullptr) {
            message += ": " + std::string(err);
            FreeEXRErrorMessage(err);
        }
        helios_runtime_error(message);
    };

    EXRVersion version;
    if (ParseEXRVersionFromFile(&version, path.c_str()) != TINYEXR_SUCCESS) {
        fail("Could not read the EXR version of", nullptr);
    }
    if (version.multipart || version.non_image) {
        fail("Multipart and deep EXR files are not supported:", nullptr);
    }
    EXRHeader header;
    InitEXRHeader(&header);
    const char *err = nullptr;
    if (ParseEXRHeaderFromFile(&header, &version, path.c_str(), &err) != TINYEXR_SUCCESS) {
        fail("Could not read the EXR header of", err);
    }
    for (int c = 0; c < header.num_channels; c++) {
        header.requested_pixel_types[c] = TINYEXR_PIXELTYPE_FLOAT; // half and float channels are converted to float
    }
    EXRImage image;
    InitEXRImage(&image);
    if (LoadEXRImageFromFile(&image, &header, path.c_str(), &err) != TINYEXR_SUCCESS) {
        FreeEXRHeader(&header);
        fail("Could not read the pixels of", err);
    }
    if (image.tiles != nullptr || image.images == nullptr) {
        FreeEXRImage(&image);
        FreeEXRHeader(&header);
        fail("Tiled EXR files are not supported:", nullptr);
    }

    width = scast<uint>(image.width);
    height = scast<uint>(image.height);
    const size_t pixel_count = size_t(width) * size_t(height);
    channel_names.resize(header.num_channels);
    channel_data.assign(header.num_channels, std::vector<float>());
    for (int c = 0; c < header.num_channels; c++) {
        channel_names[c] = header.channels[c].name;
        if (header.pixel_types[c] == TINYEXR_PIXELTYPE_UINT) {
            const unsigned int *values = reinterpret_cast<const unsigned int *>(image.images[c]);
            channel_data[c].resize(pixel_count);
            for (size_t i = 0; i < pixel_count; i++) {
                channel_data[c][i] = float(values[i]);
            }
        } else {
            const float *values = reinterpret_cast<const float *>(image.images[c]);
            channel_data[c].assign(values, values + pixel_count);
        }
    }
    FreeEXRImage(&image);
    FreeEXRHeader(&header);
}

helios::vec3 helios::spline_interp3(float u, const vec3 &x_start, const vec3 &tan_start, const vec3 &x_end, const vec3 &tan_end) {
    // Perform interpolation between two 3D points using Cubic Hermite Spline

    if (u < 0 || u > 1.f) {
        static bool spline_interp3_clamp_warning_shown = false;
        if (!spline_interp3_clamp_warning_shown) {
            std::cerr << "WARNING (spline_interp3): Clamping query point 'u' to the interval (0,1)" << std::endl;
            spline_interp3_clamp_warning_shown = true;
        }
        u = clamp(u, 0.f, 1.f);
    }

    // Basis matrix
    float B[16] = {2.f, -2.f, 1.f, 1.f, -3.f, 3.f, -2.f, -1.f, 0, 0, 1.f, 0, 1.f, 0, 0, 0};

    // Control matrix
    const float C[12] = {x_start.x, x_start.y, x_start.z, x_end.x, x_end.y, x_end.z, tan_start.x, tan_start.y, tan_start.z, tan_end.x, tan_end.y, tan_end.z};

    // Parameter vector
    const float P[4] = {u * u * u, u * u, u, 1.f};

    float R[12] = {0.f};

    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 4; k++) {
                R[3 * i + j] = R[3 * i + j] + B[4 * i + k] * C[3 * k + j];
            }
        }
    }

    float xq[3] = {0.f};

    for (int j = 0; j < 3; j++) {
        for (int k = 0; k < 4; k++) {
            xq[j] = xq[j] + P[k] * R[3 * k + j];
        }
    }

    return make_vec3(xq[0], xq[1], xq[2]);
}

float helios::XMLloadfloat(const pugi::xml_node node, const char *field) {
    const char *field_str = node.child_value(field);

    float value;
    if (strlen(field_str) == 0) {
        value = 99999;
    } else {
        if (!parse_float(field_str, value)) {
            value = 99999;
        }
    }

    return value;
}

int helios::XMLloadint(const pugi::xml_node node, const char *field) {
    const char *field_str = node.child_value(field);

    int value;
    if (strlen(field_str) == 0) {
        value = 99999;
    } else {
        if (!parse_int(field_str, value)) {
            value = 99999;
        }
    }

    return value;
}

std::string helios::XMLloadstring(const pugi::xml_node node, const char *field) {
    const std::string field_str = deblank(node.child_value(field));

    std::string value;
    if (field_str.empty()) {
        value = "99999";
    } else {
        value = field_str; // note: pugi loads xml data as a character.  need to separate it into int
    }

    return value;
}

helios::vec2 helios::XMLloadvec2(const pugi::xml_node node, const char *field) {
    const char *field_str = node.child_value(field);

    helios::vec2 value;
    if (strlen(field_str) == 0) {
        value = make_vec2(99999, 99999);
    } else {
        value = string2vec2(field_str); // note: pugi loads xml data as a character.  need to separate it into 2 floats
    }

    return value;
}

helios::vec3 helios::XMLloadvec3(const pugi::xml_node node, const char *field) {
    const char *field_str = node.child_value(field);

    helios::vec3 value;
    if (strlen(field_str) == 0) {
        value = make_vec3(99999, 99999, 99999);
    } else {
        value = string2vec3(field_str); // note: pugi loads xml data as a character.  need to separate it into 3 floats
    }

    return value;
}

helios::vec4 helios::XMLloadvec4(const pugi::xml_node node, const char *field) {
    const char *field_str = node.child_value(field);

    helios::vec4 value;
    if (strlen(field_str) == 0) {
        value = make_vec4(99999, 99999, 99999, 99999);
    } else {
        value = string2vec4(field_str); // note: pugi loads xml data as a character.  need to separate it into 4 floats
    }

    return value;
}

helios::int2 helios::XMLloadint2(const pugi::xml_node node, const char *field) {
    const char *field_str = node.child_value(field);

    helios::int2 value;
    if (strlen(field_str) == 0) {
        value = make_int2(99999, 99999);
    } else {
        value = string2int2(field_str); // note: pugi loads xml data as a character.  need to separate it into 2 ints
    }

    return value;
}

helios::int3 helios::XMLloadint3(const pugi::xml_node node, const char *field) {
    const char *field_str = node.child_value(field);

    helios::int3 value;
    if (strlen(field_str) == 0) {
        value = make_int3(99999, 99999, 99999);
    } else {
        value = string2int3(field_str); // note: pugi loads xml data as a character.  need to separate it into 3 ints
    }

    return value;
}

helios::int4 helios::XMLloadint4(const pugi::xml_node node, const char *field) {
    const char *field_str = node.child_value(field);

    helios::int4 value;
    if (strlen(field_str) == 0) {
        value = make_int4(99999, 99999, 99999, 99999);
    } else {
        value = string2int4(field_str); // note: pugi loads xml data as a character.  need to separate it into 4 ints
    }

    return value;
}

helios::RGBcolor helios::XMLloadrgb(const pugi::xml_node node, const char *field) {
    const char *field_str = node.child_value(field);

    helios::RGBAcolor value;
    if (strlen(field_str) == 0) {
        value = make_RGBAcolor(1, 1, 1, 0);
    } else {
        value = string2RGBcolor(field_str); // note: pugi loads xml data as a character.  need to separate it into 3 floats
    }

    return make_RGBcolor(value.r, value.g, value.b);
}

helios::RGBAcolor helios::XMLloadrgba(const pugi::xml_node node, const char *field) {
    const char *field_str = node.child_value(field);

    helios::RGBAcolor value;
    if (strlen(field_str) == 0) {
        value = make_RGBAcolor(1, 1, 1, 1);
    } else {
        value = string2RGBcolor(field_str); // note: pugi loads xml data as a character.  need to separate it into 3 floats
    }

    return value;
}

float helios::fzero(float (*f)(float, std::vector<float> &, const void *), std::vector<float> &vars, const void *params, float init_guess, float err_tol, int max_iter, WarningAggregator *warnings) {
    constexpr float DELTA_SEED = 1e-3f; // Increased for better initial slope estimate
    constexpr float DENOM_EPS = 1e-10f; // Relaxed flat function detection
    constexpr float MAX_STEP_FACTOR = 0.5f; // Limit step size for stability

    /* ---- initial pair ---------------------------------------------- */
    float x0 = init_guess;
    float x1 = (std::fabs(init_guess) > 1.0f) ? init_guess * (1.0f + DELTA_SEED) : init_guess + DELTA_SEED;

    float f0 = f(x0, vars, params);
    float f1 = f(x1, vars, params);

    // If initial points have opposite signs, use bisection for robustness
    bool use_bisection = (f0 * f1 < 0);
    float bracket_low = use_bisection ? std::min(x0, x1) : 0;
    float bracket_high = use_bisection ? std::max(x0, x1) : 0;

    for (int iter = 0; iter < max_iter; ++iter) {

        float denom = f1 - f0;

        /* ------- flat or nearly flat function ----------------------- */
        if (std::fabs(denom) < DENOM_EPS) {
            if (std::fabs(f1) < err_tol) { // already "close enough"
                return x1;
            }
            // Try a different approach if function is flat
            if (use_bisection) {
                float x2 = 0.5f * (bracket_low + bracket_high);
                if (std::fabs(x2 - x1) < err_tol * std::fabs(x2)) {
                    return x2;
                }
                float f2 = f(x2, vars, params);
                if (f1 * f2 < 0) {
                    bracket_high = x1;
                } else {
                    bracket_low = x1;
                }
                x0 = x1;
                f0 = f1;
                x1 = x2;
                f1 = f2;
                continue;
            }
            if (warnings) {
                warnings->addWarning("fzero_stagnation", "fzero stagnated (|f'|≈0).");
            }
            return x1; // graceful exit, finite value
        }

        /* ------- secant update with step limiting -------------------- */
        float x2 = x1 - f1 * (x1 - x0) / denom;

        // Limit step size for stability
        float step = x2 - x1;
        float max_step = MAX_STEP_FACTOR * std::max(std::fabs(x1), 1.0f);
        if (std::fabs(step) > max_step) {
            step = (step > 0) ? max_step : -max_step;
            x2 = x1 + step;
        }

        if (!std::isfinite(x2)) { // overflow / NaN safeguard
            if (warnings) {
                warnings->addWarning("fzero_nonfinite", "fzero produced non-finite iterate.");
            }
            return x1;
        }

        float f2 = f(x2, vars, params);

        // Update brackets if using bisection fallback
        if (use_bisection) {
            if (f1 * f2 < 0) {
                bracket_high = x1;
            } else {
                bracket_low = x1;
            }
        }

        /* ------- convergence criteria -------------------------------- */
        float rel_step = std::fabs(x2 - x1) / (std::fabs(x2) + 1.0f);
        if (std::fabs(f2) < err_tol && rel_step < err_tol) {
            return x2;
        }

        /* ------- next iteration -------------------------------------- */
        x0 = x1;
        f0 = f1;
        x1 = x2;
        f1 = f2;
    }

    if (warnings) {
        warnings->addWarning("fzero_convergence_failure", "fzero did not converge after " + std::to_string(max_iter) + " iterations.");
    }
    return x1; // best finite estimate
}

float helios::fzero(float (*f)(float, std::vector<float> &, const void *), std::vector<float> &vars, const void *params, float init_guess, bool &converged, float err_tol, int max_iter) {
    constexpr float DELTA_SEED = 1e-3f; // Increased for better initial slope estimate
    constexpr float DENOM_EPS = 1e-10f; // Relaxed flat function detection
    constexpr float MAX_STEP_FACTOR = 0.5f; // Limit step size for stability

    converged = false; // Initialize as not converged

    /* ---- initial pair ---------------------------------------------- */
    float x0 = init_guess;
    float x1 = (std::fabs(init_guess) > 1.0f) ? init_guess * (1.0f + DELTA_SEED) : init_guess + DELTA_SEED;

    float f0 = f(x0, vars, params);
    float f1 = f(x1, vars, params);

    // If initial points have opposite signs, use bisection for robustness
    bool use_bisection = (f0 * f1 < 0);
    float bracket_low = use_bisection ? std::min(x0, x1) : 0;
    float bracket_high = use_bisection ? std::max(x0, x1) : 0;

    for (int iter = 0; iter < max_iter; ++iter) {

        float denom = f1 - f0;

        /* ------- flat or nearly flat function ----------------------- */
        if (std::fabs(denom) < DENOM_EPS) {
            if (std::fabs(f1) < err_tol) { // already "close enough"
                converged = true;
                return x1;
            }
            // Try a different approach if function is flat
            if (use_bisection) {
                float x2 = 0.5f * (bracket_low + bracket_high);
                if (std::fabs(x2 - x1) < err_tol * std::fabs(x2)) {
                    converged = true;
                    return x2;
                }
                float f2 = f(x2, vars, params);
                if (f1 * f2 < 0) {
                    bracket_high = x1;
                } else {
                    bracket_low = x1;
                }
                x0 = x1;
                f0 = f1;
                x1 = x2;
                f1 = f2;
                continue;
            }
            // Function is stagnated, not converged
            return x1; // graceful exit, finite value
        }

        /* ------- secant update with step limiting -------------------- */
        float x2 = x1 - f1 * (x1 - x0) / denom;

        // Limit step size for stability
        float step = x2 - x1;
        float max_step = MAX_STEP_FACTOR * std::max(std::fabs(x1), 1.0f);
        if (std::fabs(step) > max_step) {
            step = (step > 0) ? max_step : -max_step;
            x2 = x1 + step;
        }

        if (!std::isfinite(x2)) { // overflow / NaN safeguard
            return x1;
        }

        float f2 = f(x2, vars, params);

        // Update brackets if using bisection fallback
        if (use_bisection) {
            if (f1 * f2 < 0) {
                bracket_high = x1;
            } else {
                bracket_low = x1;
            }
        }

        /* ------- convergence criteria -------------------------------- */
        float rel_step = std::fabs(x2 - x1) / (std::fabs(x2) + 1.0f);
        if (std::fabs(f2) < err_tol && rel_step < err_tol) {
            converged = true;
            return x2;
        }

        /* ------- next iteration -------------------------------------- */
        x0 = x1;
        f0 = f1;
        x1 = x2;
        f1 = f2;
    }

    // Did not converge after max_iter iterations
    return x1; // best finite estimate
}

float helios::interp1(const std::vector<helios::vec2> &points, float x) {
    // Handle empty input
    if (points.empty()) {
        helios_runtime_error("ERROR (interp1): Cannot interpolate with empty points vector.");
    }

    // Handle single point case
    if (points.size() == 1) {
        return points[0].y;
    }

    // Fast path: check first if data is increasing (most common case)
    // This avoids full validation for performance-critical applications
    constexpr float EPSILON = 1.0E-5f;
    bool is_likely_increasing = points.size() < 2 || points[1].x > points[0].x;

    if (is_likely_increasing) {
        // Quick verification for increasing sequence
        bool is_valid_increasing = true;
        for (size_t i = 1; i < points.size() && is_valid_increasing; ++i) {
            float deltaX = points[i].x - points[i - 1].x;
            if (deltaX <= EPSILON) {
                is_valid_increasing = false;
            }
        }

        if (is_valid_increasing) {
            // Handle extrapolation cases
            if (x <= points.front().x) {
                return points.front().y;
            }
            if (x >= points.back().x) {
                return points.back().y;
            }

            // Optimized binary search for increasing sequence
            auto it = std::lower_bound(points.begin(), points.end(), x, [](const vec2 &point, float value) { return point.x < value; });

            size_t upper_idx = std::distance(points.begin(), it);
            size_t lower_idx = upper_idx - 1;

            const vec2 &p1 = points[lower_idx];
            const vec2 &p2 = points[upper_idx];

            // Linear interpolation
            float t = (x - p1.x) / (p2.x - p1.x);
            return p1.y + t * (p2.y - p1.y);
        }
    }

    // Fallback: full validation for decreasing or invalid sequences
    bool is_increasing = true;
    bool is_decreasing = true;

    for (size_t i = 1; i < points.size(); ++i) {
        float deltaX = points[i].x - points[i - 1].x;

        if (std::abs(deltaX) < EPSILON) {
            helios_runtime_error("ERROR (interp1): Adjacent X points cannot be equal.");
        }

        if (deltaX > 0) {
            is_decreasing = false;
        } else {
            is_increasing = false;
        }
    }

    if (!is_increasing && !is_decreasing) {
        helios_runtime_error("ERROR (interp1): X points must be monotonic (either all increasing or all decreasing).");
    }

    // Handle extrapolation cases
    if (is_decreasing) {
        if (x >= points.front().x) {
            return points.front().y;
        }
        if (x <= points.back().x) {
            return points.back().y;
        }

        // Optimized binary search for decreasing sequence
        auto it = std::lower_bound(points.begin(), points.end(), x, [](const vec2 &point, float value) { return point.x > value; });

        size_t upper_idx = std::distance(points.begin(), it);
        if (upper_idx == 0)
            upper_idx = 1;
        size_t lower_idx = upper_idx - 1;

        const vec2 &p1 = points[lower_idx];
        const vec2 &p2 = points[upper_idx];

        // Linear interpolation
        float t = (x - p1.x) / (p2.x - p1.x);
        return p1.y + t * (p2.y - p1.y);
    }

    // This should never be reached due to earlier validation
    helios_runtime_error("ERROR (interp1): Unexpected interpolation state.");
    return 0.0f; // Suppress compiler warning (never reached)
}

//! Fraction of blackbody emissive power emitted at wavelengths shorter than wavelength_nm
static double blackbodyFractionBelowWavelength(double wavelength_nm, double temperature_K) {
    // In terms of x = C2/(lambda*T), the fraction is (15/pi^4) * integral from x to infinity of t^3/(e^t-1) dt (Siegel & Howell, Thermal Radiation Heat Transfer).
    constexpr double second_radiation_constant_mK = 1.438776877e-2;
    const double normalization = 15.0 / (M_PI * M_PI * M_PI * M_PI);
    const double x = second_radiation_constant_mK / (wavelength_nm * 1e-9 * temperature_K);

    if (x >= 2.0) {
        // Exponential series, which converges rapidly for large x (20 terms leave an error below e^-40)
        double series_sum = 0.0;
        for (int n = 1; n <= 20; n++) {
            const double nd = n;
            series_sum += std::exp(-nd * x) / nd * (x * x * x + 3.0 * x * x / nd + 6.0 * x / (nd * nd) + 6.0 / (nd * nd * nd));
        }
        return normalization * series_sum;
    }

    // For small x, integrate the Bernoulli-number expansion of t^3/(e^t-1) from 0 to x and take the complement (truncation error in the fraction below 1e-5 at x = 2)
    const double x2 = x * x;
    const double integral_below_x = x * x2 * (1.0 / 3.0 - x / 8.0 + x2 / 60.0 - x2 * x2 / 5040.0 + x2 * x2 * x2 / 272160.0 - x2 * x2 * x2 * x2 / 13305600.0);
    return 1.0 - normalization * integral_below_x;
}

float helios::blackbodyBandFraction(float wavelength_min_nm, float wavelength_max_nm, float temperature_K) {
    if (temperature_K <= 0.f) {
        helios_runtime_error("ERROR (blackbodyBandFraction): Temperature must be greater than 0 K, but a value of " + std::to_string(temperature_K) + " K was given.");
    }
    if (wavelength_min_nm < 0.f || wavelength_max_nm <= wavelength_min_nm) {
        helios_runtime_error("ERROR (blackbodyBandFraction): Wavelength bounds must satisfy 0 <= wavelength_min_nm < wavelength_max_nm, but bounds of (" + std::to_string(wavelength_min_nm) + ", " + std::to_string(wavelength_max_nm) +
                             ") nm were given.");
    }

    // No power is emitted below zero wavelength
    const double fraction_below_min = wavelength_min_nm == 0.f ? 0.0 : blackbodyFractionBelowWavelength(wavelength_min_nm, temperature_K);
    return static_cast<float>(blackbodyFractionBelowWavelength(wavelength_max_nm, temperature_K) - fraction_below_min);
}

float helios::blackbodySpectralRadiance(float wavelength_nm, float temperature_K) {
    if (temperature_K <= 0.f) {
        helios_runtime_error("ERROR (blackbodySpectralRadiance): Temperature must be greater than 0 K, but a value of " + std::to_string(temperature_K) + " K was given.");
    }
    if (wavelength_nm <= 0.f) {
        helios_runtime_error("ERROR (blackbodySpectralRadiance): Wavelength must be greater than 0 nm, but a value of " + std::to_string(wavelength_nm) + " nm was given.");
    }
    // First and second radiation constants for spectral radiance, 2hc^2 (W m^2/sr) and hc/k (m K) (CODATA 2018)
    constexpr double first_radiation_constant = 1.191042972e-16;
    constexpr double second_radiation_constant_mK = 1.438776877e-2;
    const double wavelength_m = wavelength_nm * 1e-9;
    const double radiance_per_m = first_radiation_constant / (std::pow(wavelength_m, 5) * std::expm1(second_radiation_constant_mK / (wavelength_m * temperature_K)));
    return static_cast<float>(radiance_per_m * 1e-9);
}

std::string helios::getFileExtension(const std::string &filepath) {
    std::filesystem::path output_path_fs = filepath;
    return output_path_fs.extension().string();
}

std::string helios::getFileStem(const std::string &filepath) {
    std::filesystem::path output_path_fs = filepath;
    return output_path_fs.stem().string();
}

std::string helios::getFileName(const std::string &filepath) {
    std::filesystem::path output_path_fs = filepath;
    return output_path_fs.filename().string();
}

std::string helios::getFilePath(const std::string &filepath, bool trailingslash) {
    std::filesystem::path output_path_fs = filepath;
    std::filesystem::path output_path = output_path_fs.parent_path();
    std::string out_str = output_path.make_preferred().string();
    if (trailingslash && !out_str.empty()) {
        char last = out_str.back();
        if (last != '/' && last != '\\') {
            out_str += std::filesystem::path::preferred_separator;
        }
    }
    return out_str;
}

bool helios::validateOutputPath(std::string &output_path, const std::vector<std::string> &allowable_file_extensions) {
    if (output_path.empty()) { // path was empty
        return false;
    }

    std::filesystem::path output_path_fs = output_path;

    std::string output_file = output_path_fs.filename().string();
    std::string output_file_ext = output_path_fs.extension().string();
    std::string output_dir = output_path_fs.parent_path().string();

    if (output_file.empty()) { // path was a directory without a file

        // Make sure directory has a trailing slash. Test output_path itself, not output_dir:
        // parent_path() never keeps a trailing separator on any platform, so checking output_dir
        // was always true and appended a redundant separator (yielding "dir//", or "dir\/" on
        // Windows where parent_path() returns backslashes). Both separators are accepted here, as
        // in the sibling branch below.
        if (output_path.back() != '/' && output_path.back() != '\\') {
            output_path += "/";
        }
    } else if (isDirectoryPath(output_path)) {
        // Path is a directory (either exists as one or is clearly intended to be one)
        // Ensure it has a trailing slash so file concatenation works correctly
        if (output_path.back() != '/' && output_path.back() != '\\') {
            output_path += "/";
        }
    }

    // Create the output directory, and any missing directories above it, if it does not exist. The error_code overload is used so that a directory that cannot be created makes the
    // path invalid (callers raise their own error) instead of escaping as a std::filesystem::filesystem_error.
    if (!output_dir.empty() && !std::filesystem::exists(output_dir)) {
        std::error_code directory_error;
        std::filesystem::create_directories(output_dir, directory_error);
        if (directory_error) {
            return false;
        }
    }

    if (!output_file.empty() && !allowable_file_extensions.empty()) {
        // validate file extension
        bool valid_extension = false;
        for (const auto &ext: allowable_file_extensions) {
            if (output_file_ext == ext) {
                valid_extension = true;
                break;
            }
        }
        if (!valid_extension) {
            return false;
        }
    }

    return true;
}

bool helios::isDirectoryPath(const std::string &path) {
    if (path.empty()) {
        return false;
    }

    // Check if path exists and is a directory
    if (std::filesystem::exists(path) && std::filesystem::is_directory(path)) {
        return true;
    }

    // If path doesn't exist, use heuristics to determine if it's intended to be a directory

    // 1. Check for trailing slash (most reliable indicator)
    if (path.back() == '/' || path.back() == '\\') {
        return true;
    }

    // 2. Check if the last component has a file extension
    std::filesystem::path path_obj(path);
    std::string extension = path_obj.extension().string();

    // If there's no extension, it's likely a directory
    // (This handles cases like "./annotations" vs "./file.txt")
    if (extension.empty()) {
        std::string filename = path_obj.filename().string();

        // Handle special cases: dotfiles are usually files, not directories
        if (filename.front() == '.' && filename != "." && filename != "..") {
            return false; // .bashrc, .gitignore, .hidden files, etc.
        }

        // For other cases without extension, assume it's a directory
        // This fixes the bug where "./annotations" was treated as a file
        return true;
    }

    // 3. If it has an extension, it's likely a file
    return false;
}

//--------------------- HELIOS_BUILD PATH RESOLUTION -----------------------------------//

//! Get build directory path - requires HELIOS_BUILD environment variable
std::string getBuildDirectory() {
    // Try HELIOS_BUILD environment variable (required)
    if (const char *buildDir = std::getenv("HELIOS_BUILD")) {
        return std::string(buildDir);
    }

    // Fallback: assume current working directory contains the build
    // This is a simple fallback that should work for most use cases
    std::filesystem::path currentPath = std::filesystem::current_path();

    // If we're already in a build directory, use it
    if (std::filesystem::exists(currentPath / "plugins")) {
        return currentPath.string();
    }

    // If we're in a subdirectory, try going up to find build directory
    std::filesystem::path parent = currentPath.parent_path();
    if (std::filesystem::exists(parent / "plugins")) {
        return parent.string();
    }

    // Last resort: use current directory
    return currentPath.string();
}

std::filesystem::path helios::resolveAssetPath(const std::string &relativePath) {
    // This function is deprecated but kept for compatibility
    // It now just calls resolveFilePath
    return resolveFilePath(relativePath);
}

std::filesystem::path helios::tryResolvePluginAsset(const std::string &pluginName, const std::string &assetPath) {
    std::string pluginAssetPath = "plugins/" + pluginName + "/" + assetPath;
    return tryResolveFilePath(pluginAssetPath);
}

std::filesystem::path helios::resolvePluginAsset(const std::string &pluginName, const std::string &assetPath) {
    std::string pluginAssetPath = "plugins/" + pluginName + "/" + assetPath;
    return resolveFilePath(pluginAssetPath);
}


std::filesystem::path helios::tryResolveFilePath(const std::string &filename) {
    // Non-throwing version for probing file existence
    if (filename.empty()) {
        return {};
    }

    // 1. If absolute path, validate and return
    std::filesystem::path filepath(filename);
    if (filepath.is_absolute()) {
        if (std::filesystem::exists(filepath)) {
            return std::filesystem::canonical(filepath);
        } else {
            return {};
        }
    }

    // 2. First try: Check relative to current working directory
    std::filesystem::path currentDirPath = std::filesystem::current_path() / filename;
    if (std::filesystem::exists(currentDirPath)) {
        return std::filesystem::canonical(currentDirPath);
    }

    // 3. Second try: Resolve relative to build directory (fallback for HELIOS_BUILD)
    std::string buildDir = getBuildDirectory();
    std::filesystem::path buildDirPath = std::filesystem::path(buildDir) / filename;

    if (std::filesystem::exists(buildDirPath)) {
        return std::filesystem::canonical(buildDirPath);
    }

    // File not found in any location
    return {};
}

std::filesystem::path helios::resolveFilePath(const std::string &filename) {
    // Handle empty string case - return current working directory
    if (filename.empty()) {
        return std::filesystem::current_path();
    }

    // Try to resolve using the non-throwing version first
    std::filesystem::path result = tryResolveFilePath(filename);

    if (!result.empty()) {
        return result;
    }

    // File not found - provide clear error message
    std::filesystem::path currentDirPath = std::filesystem::current_path() / filename;
    std::string buildDir = getBuildDirectory();
    std::filesystem::path buildDirPath = std::filesystem::path(buildDir) / filename;

    helios_runtime_error("ERROR (helios::resolveFilePath): Could not locate asset file: " + filename + " (checked: " + currentDirPath.string() + " and " + buildDirPath.string() + "). " +
                         "Ensure file exists relative to current directory or HELIOS_BUILD path.");
    return {}; // This line should never be reached due to helios_runtime_error throwing
}

std::filesystem::path helios::resolveSpectraPath(const std::string &spectraFile) {
    // All spectral data files should be looked for in the radiation plugin's spectral_data directory
    std::string spectraPath = "plugins/radiation/spectral_data/" + spectraFile;
    return resolveFilePath(spectraPath);
}

bool helios::validateAssetPath(const std::filesystem::path &assetPath) {
    return std::filesystem::exists(assetPath) && std::filesystem::is_regular_file(assetPath);
}

std::filesystem::path helios::findProjectRoot(const std::filesystem::path &startPath) {
    std::filesystem::path currentPath = std::filesystem::absolute(startPath);

    while (!currentPath.empty() && currentPath != currentPath.parent_path()) {
        std::filesystem::path cmakeFile = currentPath / "CMakeLists.txt";
        if (std::filesystem::exists(cmakeFile) && std::filesystem::is_regular_file(cmakeFile)) {
            return currentPath;
        }
        currentPath = currentPath.parent_path();
    }

    return {}; // Return empty path if not found
}

std::filesystem::path helios::resolveProjectFile(const std::string &relativePath) {
    // Handle empty path
    if (relativePath.empty()) {
        helios_runtime_error("ERROR (resolveProjectFile): Cannot resolve empty file path.");
    }

    // If it's already absolute, just validate and return it
    std::filesystem::path inputPath(relativePath);
    if (inputPath.is_absolute()) {
        if (validateAssetPath(inputPath)) {
            return inputPath;
        } else {
            helios_runtime_error("ERROR (resolveProjectFile): Absolute path '" + relativePath + "' does not exist or is not a regular file.");
        }
    }

    // Strategy 1: Check current working directory
    std::filesystem::path cwdPath = std::filesystem::current_path() / relativePath;
    if (validateAssetPath(cwdPath)) {
        return std::filesystem::absolute(cwdPath);
    }

    // Strategy 2: Check project directory
    std::filesystem::path projectRoot = findProjectRoot();
    if (!projectRoot.empty()) {
        std::filesystem::path projectPath = projectRoot / relativePath;
        if (validateAssetPath(projectPath)) {
            return std::filesystem::absolute(projectPath);
        }
    }

    // Strategy 3: Check the build directory (HELIOS_BUILD), where files shipped with Helios are located
    const std::filesystem::path buildDirectory(getBuildDirectory());
    const std::filesystem::path buildPath = buildDirectory / relativePath;
    if (validateAssetPath(buildPath)) {
        return std::filesystem::absolute(buildPath);
    }

    // Error - file not found in any location
    std::string errorMsg = "ERROR (resolveProjectFile): Could not locate file '" + relativePath + "'. Searched in:\n";
    errorMsg += "  - Current working directory: " + std::filesystem::current_path().string() + "\n";
    if (!projectRoot.empty()) {
        errorMsg += "  - Project directory: " + projectRoot.string() + "\n";
    } else {
        errorMsg += "  - Project directory: (not found - no CMakeLists.txt found in parent directories)\n";
    }
    errorMsg += "  - Build directory (HELIOS_BUILD): " + buildDirectory.string() + "\n";
    errorMsg += "Ensure the file exists in one of these locations.";

    helios_runtime_error(errorMsg);
    return {}; // Never reached due to exception
}

std::vector<float> helios::importVectorFromFile(const std::string &filepath) {
    if (filepath.empty()) {
        helios_runtime_error("ERROR (helios::importVectorFromFile): The file path is empty.");
    }
    const std::string resolved_path = resolveFilePath(filepath).string();
    std::ifstream stream(resolved_path);

    if (!stream.is_open()) {
        helios_runtime_error("ERROR (helios::importVectorFromFile): File " + filepath + " could not be opened for reading. Check that it exists and that you have permission to read it.");
    }

    std::istream_iterator<float> start(stream), end;
    std::vector<float> vec(start, end);
    return vec;
}

float helios::sample_Beta_distribution(float mu, float nu, std::minstd_rand0 *generator) {
    // 1) draw two independent Gamma variates:
    //    X ~ Gamma(α=ν, 1),  Y ~ Gamma(β=μ, 1)
    helios::gamma_distribution<float> dist_nu(nu, 1.0);
    helios::gamma_distribution<float> dist_mu(mu, 1.0);

    float X = dist_nu(*generator);
    float Y = dist_mu(*generator);

    // 2) form the Beta = X/(X+Y)
    float b = X / (X + Y);

    // 3) rescale to θ_L = (π/2)*b
    return 0.5f * PI_F * b;
}

// Complete elliptic integral of the first kind via the arithmetic–geometric mean (AGM)
float compute_elliptic_integral_first_kind(float e) {
    // K(e) = π / (2 * AGM(1, sqrt(1 - e^2)))
    float a = 1.0f;
    float b = std::sqrt(1.0f - e * e);
    for (int iter = 0; iter < 10; ++iter) {
        float an = 0.5f * (a + b);
        float bn = std::sqrt(a * b);
        a = an;
        b = bn;
    }
    return PI_F / (2.0f * a);
}

// Ellipsoidal PDF for leaf azimuth distribution
// phi: sample angle [0,2π), e: eccentricity, phi0: rotation offset, K_e: precomputed ellip. integral
float evaluate_ellipsoidal_azimuth_PDF(float phi, float e, float phi0, float K_e) {
    float d = phi - phi0;
    float c2 = (1.f - e * e) * std::cos(d) * std::cos(d) + std::sin(d) * std::sin(d);
    return 1.f / (4.f * K_e * std::sqrt(c2));
}

// Sample phi from ellipsoidal distribution via rejection sampling
float helios::sample_ellipsoidal_azimuth(float e, float phi0_degrees, std::minstd_rand0 *generator) {
    // sanity‐check
    if (e < 0.f || e > 1.f) {
        helios_runtime_error("ERROR (helios::sample_ellipsoidal_azimuth): Eccentricity must be in [0,1].");
    }

    // convert rotation offset to radians
    float phi0 = deg2rad(phi0_degrees);

    // ellipse semiaxes: a=1, b = sqrt(1 - e^2)
    float a = 1.f;
    float b = std::sqrt(1.f - e * e);

    // sample the ellipse parameter t uniformly in [0,2π)
    helios::uniform_real_distribution<float> distT(0.f, 2.f * PI_F);
    float t = distT(*generator);

    // point on the ellipse boundary
    float x = a * std::cos(t);
    float y = b * std::sin(t);

    // compute its polar angle
    float phi = std::atan2(y, x) + phi0;

    // wrap into [0,2π)
    if (phi < 0.f)
        phi += 2.f * PI_F;
    else if (phi >= 2.f * PI_F)
        phi -= 2.f * PI_F;

    return phi;
}

// Regularized incomplete beta function I_x(a,b), evaluated with the Lentz continued fraction. Used by
// evaluate_Beta_distribution_CDF() below; the series converges fastest for x < (a+1)/(a+b+2), so the
// symmetry I_x(a,b) = 1 - I_{1-x}(b,a) is applied to stay on that side.
static float regularized_incomplete_beta(float x, float a, float b) {
    if (x <= 0.f) {
        return 0.f;
    }
    if (x >= 1.f) {
        return 1.f;
    }

    const bool swap = (x > (a + 1.f) / (a + b + 2.f));
    if (swap) {
        std::swap(a, b);
        x = 1.f - x;
    }

    // Leading factor x^a (1-x)^b / (a B(a,b)), formed in logs so that large parameters do not overflow.
    const double log_prefactor = std::lgamma(double(a) + double(b)) - std::lgamma(double(a)) - std::lgamma(double(b)) + double(a) * std::log(double(x)) + double(b) * std::log1p(-double(x));
    const double prefactor = std::exp(log_prefactor) / double(a);

    // Modified Lentz algorithm for the continued fraction.
    constexpr double tiny = 1e-30;
    constexpr double tolerance = 1e-9;
    double f = 1.0, c = 1.0, d = 0.0;
    for (int i = 0; i <= 300; ++i) {
        const int m = i / 2;
        double numerator;
        if (i == 0) {
            numerator = 1.0;
        } else if (i % 2 == 0) {
            numerator = double(m) * (double(b) - double(m)) * double(x) / ((double(a) + 2.0 * double(m) - 1.0) * (double(a) + 2.0 * double(m)));
        } else {
            numerator = -(double(a) + double(m)) * (double(a) + double(b) + double(m)) * double(x) / ((double(a) + 2.0 * double(m)) * (double(a) + 2.0 * double(m) + 1.0));
        }

        d = 1.0 + numerator * d;
        if (std::fabs(d) < tiny) {
            d = tiny;
        }
        d = 1.0 / d;

        c = 1.0 + numerator / c;
        if (std::fabs(c) < tiny) {
            c = tiny;
        }

        const double delta = c * d;
        f *= delta;
        if (std::fabs(delta - 1.0) < tolerance) {
            break;
        }
    }

    const float result = float(prefactor * (f - 1.0));
    return swap ? 1.f - result : result;
}

float helios::evaluate_Beta_distribution_CDF(float theta, float mu, float nu) {
    if (mu <= 0.f || nu <= 0.f) {
        helios_runtime_error("ERROR (helios::evaluate_Beta_distribution_CDF): Beta distribution parameters must be positive.");
    }

    // sample_Beta_distribution() draws Beta(alpha=nu, beta=mu) and scales it onto [0,pi/2], so the CDF of
    // the angle is the regularized incomplete beta of the same two parameters evaluated at theta/(pi/2).
    const float x = theta / (0.5f * PI_F);
    return regularized_incomplete_beta(x, nu, mu);
}

float helios::invert_Beta_distribution_CDF(float probability, float mu, float nu) {
    if (mu <= 0.f || nu <= 0.f) {
        helios_runtime_error("ERROR (helios::invert_Beta_distribution_CDF): Beta distribution parameters must be positive.");
    }
    if (probability < 0.f || probability > 1.f) {
        helios_runtime_error("ERROR (helios::invert_Beta_distribution_CDF): Cumulative probability must be in [0,1].");
    }

    if (probability <= 0.f) {
        return 0.f;
    }
    if (probability >= 1.f) {
        return 0.5f * PI_F;
    }

    // The CDF is monotonic on [0,pi/2], so a bisection is both robust and sufficient here: 60 halvings
    // take the bracket well below the precision of the float it is returned in.
    float lower = 0.f;
    float upper = 0.5f * PI_F;
    for (int iter = 0; iter < 60; ++iter) {
        const float midpoint = 0.5f * (lower + upper);
        if (evaluate_Beta_distribution_CDF(midpoint, mu, nu) < probability) {
            lower = midpoint;
        } else {
            upper = midpoint;
        }
    }
    return 0.5f * (lower + upper);
}

float helios::evaluate_ellipsoidal_azimuth_CDF(float phi, float e, float phi0_degrees) {
    if (e < 0.f || e > 1.f) {
        helios_runtime_error("ERROR (helios::evaluate_ellipsoidal_azimuth_CDF): Eccentricity must be in [0,1].");
    }

    // sample_ellipsoidal_azimuth() draws the ellipse parameter t uniformly on [0,2*pi) and returns the
    // polar angle of the boundary point at t. The CDF is therefore the value of t that produces this
    // angle, divided by 2*pi - the exact inverse of the sampler rather than an integral of the density.
    const float phi0 = deg2rad(phi0_degrees);
    const float a = 1.f;
    const float b = std::sqrt(1.f - e * e);

    float d = phi - phi0;
    // Wrap the offset angle into [0,2*pi) so that the recovered parameter is on the same branch.
    d = std::fmod(d, 2.f * PI_F);
    if (d < 0.f) {
        d += 2.f * PI_F;
    }

    // A fully degenerate ellipse (e=1) collapses onto the phi0 axis and has no invertible parameter.
    if (b < 1e-6f) {
        return (d < PI_F) ? 0.f : 1.f;
    }

    float t = std::atan2(a * std::sin(d), b * std::cos(d));
    if (t < 0.f) {
        t += 2.f * PI_F;
    }

    return t / (2.f * PI_F);
}

float helios::invert_ellipsoidal_azimuth_CDF(float probability, float e, float phi0_degrees) {
    if (e < 0.f || e > 1.f) {
        helios_runtime_error("ERROR (helios::invert_ellipsoidal_azimuth_CDF): Eccentricity must be in [0,1].");
    }
    if (probability < 0.f || probability > 1.f) {
        helios_runtime_error("ERROR (helios::invert_ellipsoidal_azimuth_CDF): Cumulative probability must be in [0,1].");
    }

    const float phi0 = deg2rad(phi0_degrees);
    const float a = 1.f;
    const float b = std::sqrt(1.f - e * e);

    const float t = probability * 2.f * PI_F;
    float phi = std::atan2(b * std::sin(t), a * std::cos(t)) + phi0;

    phi = std::fmod(phi, 2.f * PI_F);
    if (phi < 0.f) {
        phi += 2.f * PI_F;
    }
    return phi;
}

std::vector<float> helios::linspace(float start, float end, int num) {
    if (num <= 0) {
        helios_runtime_error("ERROR (linspace): Number of points must be greater than 0.");
    }

    if (num == 1) {
        return {start};
    }

    std::vector<float> result(num);
    float step = (end - start) / (num - 1);

    for (int i = 0; i < num; ++i) {
        result[i] = start + i * step;
    }

    result[num - 1] = end;

    return result;
}

std::vector<vec2> helios::linspace(const vec2 &start, const vec2 &end, int num) {
    if (num <= 0) {
        helios_runtime_error("ERROR (linspace): Number of points must be greater than 0.");
    }

    if (num == 1) {
        return {start};
    }

    std::vector<vec2> result(num);
    vec2 step = (end - start) / float(num - 1);

    for (int i = 0; i < num; ++i) {
        result[i] = start + step * float(i);
    }

    result[num - 1] = end;

    return result;
}

std::vector<vec3> helios::linspace(const vec3 &start, const vec3 &end, int num) {
    if (num <= 0) {
        helios_runtime_error("ERROR (linspace): Number of points must be greater than 0.");
    }

    if (num == 1) {
        return {start};
    }

    std::vector<vec3> result(num);
    vec3 step = (end - start) / float(num - 1);

    for (int i = 0; i < num; ++i) {
        result[i] = start + step * float(i);
    }

    result[num - 1] = end;

    return result;
}

std::vector<vec4> helios::linspace(const vec4 &start, const vec4 &end, int num) {
    if (num <= 0) {
        helios_runtime_error("ERROR (linspace): Number of points must be greater than 0.");
    }

    if (num == 1) {
        return {start};
    }

    std::vector<vec4> result(num);
    vec4 step = (end - start) / float(num - 1);

    for (int i = 0; i < num; ++i) {
        result[i] = start + step * float(i);
    }

    result[num - 1] = end;

    return result;
}

// float helios::sample_ellipsoidal_azimuth(
//     float e,
//     float phi0_degrees,
//     std::minstd_rand0 *generator
// ) {
//     // 1) sanity‐check
//     if (e < 0.f || e > 1.f) {
//         helios_runtime_error(
//             "ERROR (helios::sample_ellipsoidal_azimuth): "
//             "eccentricity must be in [0,1]."
//         );
//     }
//
//     // 2) trivial uniform case
//     std::uniform_real_distribution<float> distPhi(0.f, 2.f * PI_F);
//     if (e == 0.f) {
//         return distPhi(*generator);
//     }
//
//     // 3) precompute rotation offset
//     float phi0 = deg2rad(phi0_degrees);
//
//     // 4) rejection sampling: envelope = uniform φ, accept with ratio = (1–e²)/denominator
//     std::uniform_real_distribution<float> dist01(0.f, 1.f);
//--------- WarningAggregator Implementation ---------//

void helios::WarningAggregator::addWarning(const std::string &category, const std::string &message) {
    addWarning(category, message, 1);
}

void helios::WarningAggregator::addWarning(const std::string &category, const std::string &message, size_t count) {
    if (!enabled_ || count == 0) {
        return;
    }

    std::lock_guard<std::mutex> lock(mutex_);

    // Increment total count (always)
    counts_[category] += count;

    // Only store up to MAX_EXAMPLES messages to prevent memory issues
    auto &messages = warnings_[category];
    if (messages.size() < MAX_EXAMPLES) {
        messages.push_back(message);
    }
}

void helios::WarningAggregator::report(std::ostream &stream, bool compact) {
    std::lock_guard<std::mutex> lock(mutex_);

    if (counts_.empty()) {
        return; // Nothing to report
    }

    // Report each category
    for (const auto &entry: counts_) {
        const std::string &category = entry.first;
        size_t count = entry.second;

        stream << "WARNING: " << count << " instance" << (count > 1 ? "s" : "") << " of '" << category << "'";

        if (!compact) {
            // Original behavior: show examples
            const auto &messages = warnings_[category];

            // Show first few examples
            size_t examples_to_show = std::min(size_t(3), messages.size());
            stream << " (showing first " << examples_to_show << "):" << std::endl;

            for (size_t i = 0; i < examples_to_show; ++i) {
                stream << "  - " << messages[i] << std::endl;
            }

            if (count > MAX_EXAMPLES) {
                stream << "  (Note: More than " << MAX_EXAMPLES << " warnings of this type were encountered)" << std::endl;
            }
            stream << std::endl;
        } else {
            // Compact mode: just the count
            stream << std::endl;
        }
    }

    // Clear after reporting
    warnings_.clear();
    counts_.clear();
}

size_t helios::WarningAggregator::getCount(const std::string &category) const {
    std::lock_guard<std::mutex> lock(mutex_);

    auto it = counts_.find(category);
    if (it != counts_.end()) {
        return it->second;
    }
    return 0;
}

void helios::WarningAggregator::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    warnings_.clear();
    counts_.clear();
}

void helios::WarningAggregator::setEnabled(bool enabled) {
    enabled_ = enabled;
}

bool helios::WarningAggregator::isEnabled() const {
    return enabled_;
}

//     while (true) {
//         float phi = distPhi(*generator);
//         float d   = phi - phi0;
//         // wrap to [–π,π) for numerical stability
//         if      (d < -PI_F) d += 2.f*PI_F;
//         else if (d >=  PI_F) d -= 2.f*PI_F;
//
//         // denominator = (1–e²)·cos²d + sin²d
//         float c = std::cos(d), s = std::sin(d);
//         float denom = (1.f - e*e)*c*c + s*s;
//
//         // acceptance ratio ∈ (0,1]
//         float ratio = (1.f - e*e) / denom;
//
//         if (dist01(*generator) <= ratio) {
//             // wrap phi back into [0,2π)
//             if      (phi < 0.f)        phi += 2.f*PI_F;
//             else if (phi >= 2.f*PI_F)  phi -= 2.f*PI_F;
//             return phi;
//         }
//         // otherwise retry
//     }
// }
