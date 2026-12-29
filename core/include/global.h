/**
 * \file "global.h" Header file for all global function/object definitions.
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

#ifndef HELIOS_GLOBAL
#define HELIOS_GLOBAL

//! Pi constant.
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

//! Pi constant as a float.
constexpr float PI_F = 3.14159265358979323846f;

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef USE_OPENMP
#include <omp.h>
#endif

//! Begin a region in which uses of deprecated declarations do not warn
/**
 * A deprecated member still has to be copied by the assignment and duplication code of the structure holding it, and that code is not the caller the deprecation is aimed at. Wrapping those internal uses
 * keeps the warning pointed at user code that sets the parameter, rather than firing on the library's own bookkeeping. Pair each use with <code>HELIOS_POP_IGNORE_DEPRECATED</code>.
 */
#if defined(__clang__)
#define HELIOS_PUSH_IGNORE_DEPRECATED _Pragma("clang diagnostic push") _Pragma("clang diagnostic ignored \"-Wdeprecated-declarations\"")
#define HELIOS_POP_IGNORE_DEPRECATED _Pragma("clang diagnostic pop")
#elif defined(__GNUC__)
#define HELIOS_PUSH_IGNORE_DEPRECATED _Pragma("GCC diagnostic push") _Pragma("GCC diagnostic ignored \"-Wdeprecated-declarations\"")
#define HELIOS_POP_IGNORE_DEPRECATED _Pragma("GCC diagnostic pop")
#elif defined(_MSC_VER)
#define HELIOS_PUSH_IGNORE_DEPRECATED __pragma(warning(push)) __pragma(warning(disable : 4996))
#define HELIOS_POP_IGNORE_DEPRECATED __pragma(warning(pop))
#else
#define HELIOS_PUSH_IGNORE_DEPRECATED
#define HELIOS_POP_IGNORE_DEPRECATED
#endif

//! Unsigned integer type.
typedef unsigned int uint;

//! Static cast for converting between types.
template<typename To, typename From>
constexpr To scast(From &&v) noexcept {
    return static_cast<To>(std::forward<From>(v));
}


#include "helios_vector_types.h"
#include "portable_random.h"
#include "image_metadata.h"

// pugi XML parser
#include "pugixml.hpp"

// Standard library for file path resolution
#include <filesystem>

// Thread synchronization
#include <mutex>

// *** Groups *** //

//! Miscellaneous helper functions
/**
 * \defgroup functions Utility functions
 */

//! Basic geometric objects to construct the domain
/**
 * \defgroup primitives Geometric Primitives
 */

//! Geometric objects comprised of multiple primitives
/**
 * \defgroup compoundobjects Compound Objects
 */

namespace helios {

    //! Function to throw a runtime error
    /**
     * \param[in] error_message Message to be issued when error is thrown.
     */
    void helios_runtime_error(const std::string &error_message);

    //! Check whether a GPU is required by the HELIOS_REQUIRE_GPU environment variable
    /**
     * Returns true when HELIOS_REQUIRE_GPU is set to any value other than "0". This is the
     * counterpart to the HELIOS_NO_GPU veto: rather than changing what hardware probes report,
     * it changes what a *test* does when no GPU is found. Tests that normally skip on a machine
     * with no usable device must instead fail, so that a CI runner whose entire purpose is
     * exercising GPU code cannot report success after silently skipping every GPU test.
     *
     * Set it only on runners dedicated to GPU coverage; leave it unset everywhere else, so
     * developer machines and non-GPU CI runners keep skipping as before.
     *
     * The environment is read on every call rather than cached, so a process can observe a
     * change made with setenv().
     *
     * \return true if a usable GPU is mandatory for this process.
     */
    bool gpuRequiredByEnvironment();

    //! Fail if HELIOS_REQUIRE_GPU is set but no usable GPU was found
    /**
     * Call at the point a test would otherwise skip for lack of a GPU. Does nothing unless
     * HELIOS_REQUIRE_GPU is set. Setting both HELIOS_REQUIRE_GPU and HELIOS_NO_GPU is
     * contradictory and is reported as such rather than letting one silently win.
     *
     * \param[in] context_message Description of what was about to be skipped, included in the error.
     */
    void requireGPUOrFail(const std::string &context_message);

    //--------------------- HELPER FUNCTIONS -----------------------------------//

    //! Construct a rotation matrix to perform rotation about the x-, y-, or z-axis.
    /** 4x4 Affine rotation matrix
     * \param[in] rotation Rotation angle about axis in radians.
     * \param[in] axis Axis about which to rotate (one of 'x', 'y', or 'z').
     * \param[out] transform Transformation matrix in a 1D array
     * \ingroup functions
     */
    void makeRotationMatrix(float rotation, const char *axis, float (&transform)[16]);

    //! Construct a rotation matrix to perform rotation about an arbitrary axis passing through the origin.
    /** 4x4 Affine rotation matrix
     * \param[in] rotation Rotation angle about axis in radians.
     * \param[in] axis Vector describing axis about which to perform rotation.
     * \param[out] transform Transformation matrix in a 1D array
     * \ingroup functions
     */
    void makeRotationMatrix(float rotation, const helios::vec3 &axis, float (&transform)[16]);

    //! Construct a rotation matrix to perform rotation about an arbitrary line (not necessarily passing through the origin).
    /** 4x4 Affine rotation matrix
     * \param[in] rotation Rotation angle about axis in radians.
     * \param[in] origin Cartesian coordinate of the base/origin of rotation axis.
     * \param[in] axis Vector describing axis about which to perform rotation.
     * \param[out] transform Transformation matrix in a 1D array
     * \ingroup functions
     */
    void makeRotationMatrix(float rotation, const helios::vec3 &origin, const helios::vec3 &axis, float (&transform)[16]);

    //! Construct translation matrix
    /** 4x4 Affine translation matrix
     * \param[in] translation Distance to translate in x, y, and z directions.
     * \param[out] transform Transformation matrix in a 1D array
     * \ingroup functions
     */
    void makeTranslationMatrix(const helios::vec3 &translation, float (&transform)[16]);

    //! Construct matrix to scale about the origin
    /** 4x4 Affine scaling matrix
     * \param[in] scale Scaling factor to apply in x, y, and z directions.
     * \param[out] transform Transformation matrix in a 1D array
     * \ingroup functions
     */
    void makeScaleMatrix(const helios::vec3 &scale, float (&transform)[16]);

    //! Construct matrix to scale about arbitrary point in space
    /** 4x4 Affine scaling matrix
     * \param[in] scale Scaling factor to apply in x, y, and z directions.
     * \param[in] point Cartesian coordinates of point about which to scale
     * \param[out] transform Transformation matrix in a 1D array
     * \ingroup functions
     */
    void makeScaleMatrix(const helios::vec3 &scale, const helios::vec3 &point, float (&transform)[16]);

    //! Multiply 4x4 matrices: T=ML*MR
    /**
     * Performs matrix multiplication between two 4x4 matrices (ML and MR) and
     * stores the result in the output matrix T. This function implements the standard
     * matrix multiplication algorithm where each element of the result is the dot product
     * of the corresponding row of ML and column of MR.
     *
     * \param[in] ML The left 4x4 matrix in the multiplication
     * \param[in] MR The right 4x4 matrix in the multiplication
     * \param[out] T Reference to a 4x4 matrix where the result will be stored
     */
    void matmult(const float ML[16], const float MR[16], float (&T)[16]);

    //! Multiply 4x4 transformation matrix by 3-element vector: T=M*v
    /**
     * \param[in] M A 4x4 matrix represented as a 1D array of 16 elements in row-major order
     * \param[in] v A 3D vector represented as an array of 3 elements
     * \param[out] result The resulting 3D vector after matrix-vector multiplication
     */
    void vecmult(const float M[16], const float v[3], float (&result)[3]);

    //! Multiply 4x4 transformation matrix by 3D vector: T=M*v
    /**
     * \param[in] M A 4x4 matrix represented as a float array of size 16
     * \param[in] v3 Input 3D vector to be multiplied with the matrix
     * \param[out] result Output vector containing the result of the multiplication
     */
    void vecmult(const float M[16], const helios::vec3 &v3, helios::vec3 &result);

    //! Construct an identity matrix
    /**
     * \param[in,out] T A reference to a 16-element array representing a flat 4x4 matrix. The array will be filled with the identity matrix values.
     */
    void makeIdentityMatrix(float (&T)[16]);

    //! Convert degrees to radians
    /**
     * \param deg angle in degrees
     * \return angle in radians
     * \sa rad2deg()
     * \ingroup functions
     */
    [[nodiscard]] float deg2rad(float deg);

    //! Convert radians to degrees
    /**
     * \param rad angle in radians
     * \return angle in degrees
     * \sa deg2rad()
     * \ingroup functions
     */
    [[nodiscard]] float rad2deg(float rad);

    //! Four quadrant arc tangent between 0 and 2*pi
    /**
     * \note atan2_2pi(0,1) = 0, atan2_2pi(1,0) = pi/2, etc.
     * \ingroup functions
     */
    [[nodiscard]] float atan2_2pi(float y, float x);

    //! Convert Cartesian coordinates to spherical coordinates
    /**
     * \param[in] Cartesian (x,y,z) Cartesian coordinates
     * \returns SphericalCoord vector.
     * \sa sphere2cart(), SphericalCoord
     * \ingroup functions
     */
    [[nodiscard]] SphericalCoord cart2sphere(const vec3 &Cartesian);

    //! Convert Spherical coordinates to Cartesian coordinates
    /**
     * \param[in] Spherical (radius,elevation,azimuth) SphericalCoord vector
     * \returns vec3 vector of Cartesian coordinates
     * \sa cart2sphere()
     * \ingroup functions
     */
    [[nodiscard]] vec3 sphere2cart(const SphericalCoord &Spherical);

    //! Convert a space-delimited string into a vec2 vector
    /**
     * \ingroup functions
     */
    [[nodiscard]] vec2 string2vec2(const char *str);

    //! Convert a space-delimited string into a vec3 vector
    /**
     * \ingroup functions
     */
    [[nodiscard]] vec3 string2vec3(const char *str);

    //! Convert a space-delimited string into a vec4 vector
    /**
     * \ingroup functions
     */
    [[nodiscard]] vec4 string2vec4(const char *str);

    //! Convert a space-delimited string into an int2 vector
    /**
     * \ingroup functions
     */
    [[nodiscard]] int2 string2int2(const char *str);

    //! Convert a space-delimited string into an int3 vector
    /**
     * \ingroup functions
     */
    [[nodiscard]] int3 string2int3(const char *str);

    //! Convert a space-delimited string into an int4 vector
    /**
     * \ingroup functions
     */
    [[nodiscard]] int4 string2int4(const char *str);

    //! Convert a string into a float with error checking
    /**
     * \param[in] input_string String to be converted to numerical value
     * \param[out] converted_float Output numerical value converted from input string
     * \return True if conversion was successful, false if unsuccessful
     */
    bool parse_float(const std::string &input_string, float &converted_float);

    //! Convert a string into a double with error checking
    /**
     * \param[in] input_string String to be converted to numerical value
     * \param[out] converted_double Output numerical value converted from input string
     * \return True if conversion was successful, false if unsuccessful
     */
    bool parse_double(const std::string &input_string, double &converted_double);

    //! Convert a string into an integer with error checking
    /**
     * \param[in] input_string String to be converted to numerical value
     * \param[out] converted_int Output numerical value converted from input string
     * \return True if conversion was successful, false if unsuccessful
     */
    bool parse_int(const std::string &input_string, int &converted_int);

    //! Convert a string into an int2 with error checking
    /**
     * \param[in] input_string String to be converted to numerical value
     * \param[out] converted_int2 Output numerical value converted from input string
     * \return True if conversion was successful, false if unsuccessful
     */
    bool parse_int2(const std::string &input_string, int2 &converted_int2);

    //! Convert a string into an int3 with error checking
    /**
     * \param[in] input_string String to be converted to numerical value
     * \param[out] converted_int3 Output numerical value converted from input string
     * \return True if conversion was successful, false if unsuccessful
     */
    bool parse_int3(const std::string &input_string, int3 &converted_int3);

    //! Convert a string into an unsigned integer with error checking
    /**
     * \param[in] input_string String to be converted to numerical value
     * \param[out] converted_uint Output numerical value converted from input string
     * \return True if conversion was successful, false if unsuccessful
     */
    bool parse_uint(const std::string &input_string, uint &converted_uint);

    //! Convert a string into a vec2 with error checking
    /**
     * \param[in] input_string String to be converted to numerical value
     * \param[out] converted_vec2 Output numerical value converted from input string
     * \return True if conversion was successful, false if unsuccessful
     */
    bool parse_vec2(const std::string &input_string, vec2 &converted_vec2);

    //! Convert a string into a vec3 with error checking
    /**
     * \param[in] input_string String to be converted to numerical value
     * \param[out] converted_vec3 Output numerical value converted from input string
     * \return True if conversion was successful, false if unsuccessful
     */
    bool parse_vec3(const std::string &input_string, vec3 &converted_vec3);

    //! Convert a string into an RGBcolor with error checking
    /**
     * \param[in] input_string String to be converted to numerical value
     * \param[out] converted_rgb Output numerical value converted from input string
     * \return True if conversion was successful, false if unsuccessful
     */
    bool parse_RGBcolor(const std::string &input_string, RGBcolor &converted_rgb);

    //! Opens and parses an XML file into a pugi::xml_document object
    /**
     * \param[in] xml_file Path to the XML file to be opened and parsed
     * \param[out] xmldoc Reference to a pugi::xml_document object that will hold the parsed XML data
     * \param[out] error_string Reference to a string that will be populated with error information if the function fails
     * \return true if the XML file was successfully opened and parsed, false otherwise (in case of failure, check error_string for details)
     */
    bool open_xml_file(const std::string &xml_file, pugi::xml_document &xmldoc, std::string &error_string);

    //! Parse an XML tag containing an integer value
    /**
     * \param[in] node XML node containing the tag
     * \param[in] tag Name of the tag to be parsed
     * \param[in] calling_function Name of the function calling this function (for error reporting). e.g., Context::loadXML
     * \return Integer value of the tag
     */
    [[nodiscard]] int parse_xml_tag_int(const pugi::xml_node &node, const std::string &tag, const std::string &calling_function);

    //! Parse an XML tag containing a float value
    /**
     * \param[in] node XML node containing the tag
     * \param[in] tag Name of the tag to be parsed
     * \param[in] calling_function Name of the function calling this function (for error reporting). e.g., Context::loadXML
     * \return Float value of the tag
     */
    [[nodiscard]] float parse_xml_tag_float(const pugi::xml_node &node, const std::string &tag, const std::string &calling_function);

    //! Parse an XML tag containing a vec2 value (i.e., two space delimited floats)
    /**
     * \param[in] node XML node containing the tag
     * \param[in] tag Name of the tag to be parsed
     * \param[in] calling_function Name of the function calling this function (for error reporting). e.g., Context::loadXML
     * \return vec2 value of the tag
     */
    [[nodiscard]] vec2 parse_xml_tag_vec2(const pugi::xml_node &node, const std::string &tag, const std::string &calling_function);

    //! Parse an XML tag containing a vec3 value (i.e., three space delimited floats)
    /**
     * \param[in] node XML node containing the tag
     * \param[in] tag Name of the tag to be parsed
     * \param[in] calling_function Name of the function calling this function (for error reporting). e.g., Context::loadXML
     * \return vec3 value of the tag
     */
    [[nodiscard]] vec3 parse_xml_tag_vec3(const pugi::xml_node &node, const std::string &tag, const std::string &calling_function);

    //! Parse an XML tag containing a string
    /**
     * \param[in] node XML node containing the tag
     * \param[in] tag Name of the tag to be parsed
     * \param[in] calling_function Name of the function calling this function (for error reporting). e.g., Context::loadXML
     * \return String value of the tag
     */
    [[nodiscard]] std::string parse_xml_tag_string(const pugi::xml_node &node, const std::string &tag, const std::string &calling_function);

    //! Convert a space-delimited string into an RGBcolor vector
    /**
     * \ingroup functions
     */
    [[nodiscard]] RGBAcolor string2RGBcolor(const char *str);

    //! Remove all whitespace from character array
    /**
     * \ingroup functions
     */
    [[nodiscard]] std::string deblank(const char *input);

    //! Remove all whitespace from a string
    /**
     * \ingroup functions
     */
    [[nodiscard]] std::string deblank(const std::string &input);

    //! Remove leading and trailing whitespace from a string
    /**
     * \ingroup functions
     */
    [[nodiscard]] std::string trim_whitespace(const std::string &input);

    //! Separate string by delimiter and store into a vector
    /**
     * \param[in] inputstring String to be separated
     * \param[in] delimiter Delimiter character for separation
     * \return Vector of substrings. If inputstring does not contain delimiter, empty vector is returned
     * \ingroup functions
     */
    [[nodiscard]] std::vector<std::string> separate_string_by_delimiter(const std::string &inputstring, const std::string &delimiter);

    //! Clamp value to be within some specified bounds
    /**
     * \param[in] value Value to be clamped
     * \param[in] min Lower bound
     * \param[in] max Upper bound
     * \ingroup functions
     */
    template<typename anytype>
    [[nodiscard]] anytype clamp(anytype value, anytype min, anytype max) {
        static_assert(std::is_same_v<anytype, int> || std::is_same_v<anytype, uint> || std::is_same_v<anytype, float> || std::is_same_v<anytype, double> || std::is_same_v<anytype, char> || std::is_same_v<anytype, unsigned char>,
                      "helios::clamp() was called with an unsupported type.");
        if (value < min) {
            value = min;
        } else if (value > max) {
            value = max;
        }
        return value;
    }

    //! Sum of a vector of floats
    /**
     * \param[in] vect C++ vector of floats
     * \ingroup functions
     */
    [[nodiscard]] float sum(const std::vector<float> &vect);

    //! Mean value of a vector of floats
    /**
     * \param[in] vect C++ vector of floats
     * \ingroup functions
     */
    [[nodiscard]] float mean(const std::vector<float> &vect);

    //! Minimum value of a vector of floats
    /**
     * \param[in] vect C++ vector of floats
     * \ingroup functions
     */
    [[nodiscard]] float min(const std::vector<float> &vect);

    //! Minimum value of a vector of ints
    /**
     * \param[in] vect C++ vector of ints
     * \ingroup functions
     */
    [[nodiscard]] int min(const std::vector<int> &vect);

    //! Minimum value of a vector of vec3's
    /**
     * \param[in] vect C++ vector of vec3's
     * \ingroup functions
     */
    [[nodiscard]] vec3 min(const std::vector<vec3> &vect);

    //! Maximum value of a vector of floats
    /**
     * \param[in] vect C++ vector of floats
     * \ingroup functions
     */
    [[nodiscard]] float max(const std::vector<float> &vect);

    //! Maximum value of a vector of ints
    /**
     * \param[in] vect C++ vector of ints
     * \ingroup functions
     */
    [[nodiscard]] int max(const std::vector<int> &vect);

    //! Maximum value of a vector of vec3's
    /**
     * \param[in] vect C++ vector of vec3's
     * \ingroup functions
     */
    [[nodiscard]] vec3 max(const std::vector<vec3> &vect);

    //! Standard deviation of a vector of floats
    /**
     * \param[in] vect C++ vector of floats
     * \ingroup functions
     */
    [[nodiscard]] float stdev(const std::vector<float> &vect);

    //! Median of a vector of floats
    /**
     * \param[in] vect C++ vector of floats
     * \ingroup functions
     */
    [[nodiscard]] float median(std::vector<float> vect);

    //! Resize 2D C++ vector
    /**
     * \param[in] vec C++ vector
     * \param[in] Nx Size of vector in x-direction, i.e., vec.at(0).size()
     * \param[in] Ny Size of vector in y-direction, i.e., vec.size()
     * \ingroup functions
     */
    template<typename anytype>
    typename std::enable_if<std::is_default_constructible<anytype>::value>::type resize_vector(std::vector<std::vector<anytype>> &vec, size_t Nx, size_t Ny) {
        vec.assign(Ny, std::vector<anytype>(Nx));
    }

    //! Resize 3D C++ vector
    /**
     * \param[in] vec C++ vector
     * \param[in] Nx Size of vector in x-direction, i.e., vec[0][0].size()
     * \param[in] Ny Size of vector in y-direction, i.e., vec[0].size()
     * \param[in] Nz Size of vector in y-direction, i.e., vec.size()
     * \ingroup functions
     */
    template<typename anytype>
    typename std::enable_if<std::is_default_constructible<anytype>::value>::type resize_vector(std::vector<std::vector<std::vector<anytype>>> &vec, size_t Nx, size_t Ny, size_t Nz) {
        vec.assign(Nz, std::vector<std::vector<anytype>>(Ny, std::vector<anytype>(Nx)));
    }

    //! Resize 4D C++ vector
    /**
     * \param[in] vec C++ vector
     * \param[in] Nx Size of vector in x-direction, i.e., vec[0][0][0].size()
     * \param[in] Ny Size of vector in y-direction, i.e., vec[0][0].size()
     * \param[in] Nz Size of vector in y-direction, i.e., vec[0].size()
     * \param[in] Nw Size of vector in y-direction, i.e., vec.size()
     * \ingroup functions
     */
    template<typename anytype>
    typename std::enable_if<std::is_default_constructible<anytype>::value>::type resize_vector(std::vector<std::vector<std::vector<std::vector<anytype>>>> &vec, size_t Nx, size_t Ny, size_t Nz, size_t Nw) {
        vec.assign(Nw, std::vector<std::vector<std::vector<anytype>>>(Nz, std::vector<std::vector<anytype>>(Ny, std::vector<anytype>(Nx))));
    }

    //! Blend two RGB colors together
    /**
     * \param[in] color0 First color to blend
     * \param[in] color1 Second color to blend
     * \param[in] weight Weighting to apply to each color during blending. E.g., weight=0 will produce color0, weight=0.5 will be an average of color0 and color1, weight=1 will produce color1.
     */
    [[nodiscard]] RGBcolor blend(const RGBcolor &color0, const RGBcolor &color1, float weight);

    //! Blend two RGBA colors together
    /**
     * \param[in] color0 First color to blend
     * \param[in] color1 Second color to blend
     * \param[in] weight Weighting to apply to each color during blending. E.g., weight=0 will produce color0, weight=0.5 will be an average of color0 and color1, weight=1 will produce color1.
     */
    [[nodiscard]] RGBAcolor blend(const RGBAcolor &color0, const RGBAcolor &color1, float weight);

    //! Function to rotate a 3D vector given spherical angles elevation and azimuth
    /**
     * \param[in] position 3D coordinate of point to be rotated.
     * \param[in] rotation Spherical rotation angles (elevation,azimuth)
     * \ingroup functions
     */
    [[nodiscard]] vec3 rotatePoint(const vec3 &position, const SphericalCoord &rotation);

    //! Function to rotate a 3D vector given spherical angles elevation and azimuth
    /**
     * \param[in] position 3D coordinate of point to be rotated.
     * \param[in] theta elevation angle of rotation.
     * \param[in] phi azimuthal angle of rotation.
     * \ingroup functions
     */
    [[nodiscard]] vec3 rotatePoint(const vec3 &position, float theta, float phi);

    //! Rotate a 3D vector about an arbitrary line
    /**
     * \param[in] point 3D coordinate of point to be rotated
     * \param[in] line_base Point through which line passes
     * \param[in] line_direction Unit vector pointing in the direction of the line
     * \param[in] theta Rotation angle in radians
     */
    [[nodiscard]] vec3 rotatePointAboutLine(const vec3 &point, const vec3 &line_base, const vec3 &line_direction, float theta);

    //! Calculate the area of a triangle given its three vertices
    /**
     * \param[in] v0 (x,y,z) coordinate of first vertex
     * \param[in] v1 (x,y,z) coordinate of second vertex
     * \param[in] v2 (x,y,z) coordinate of third vertex
     * \return One-sided surface area of triangle
     * \ingroup functions
     */
    [[nodiscard]] float calculateTriangleArea(const vec3 &v0, const vec3 &v1, const vec3 &v2);

    //! Convert Julian day to calendar day (day,month,year)
    /**
     * \param[in] Julian_day Julian day of year (1-366)
     * \param[in] year Year in YYYY format
     * \return int3, with int3::x = day, int3::y = month, int3::z = year
     * \sa JulianDay()
     */
    [[nodiscard]] Date CalendarDay(int Julian_day, int year);

    //! Convert calendar day (day,month,year) to Julian day
    /**
     * \param[in] day Day of month (1-31)
     * \param[in] month Month of year (1-12)
     * \param[in] year Year in YYYY format
     * \return Julian day of year
     * \sa CalendarDay()
     */
    [[nodiscard]] int JulianDay(int day, int month, int year);

    //! Convert calendar day (day,month,year) to Julian day
    /**
     * \param[in] date Date vector
     * \return Julian day of year
     * \sa CalendarDay()
     * \ingroup functions
     */
    [[nodiscard]] int JulianDay(const Date &date);

    //! Seed the random number generator used by the free-function randu()
    /**
     * By default the generator is seeded non-deterministically from std::random_device, so each run
     * produces a different sequence. Call this with a fixed value to make a run reproducible.
     *
     * The generator is shared by all threads and access to it is synchronized, so a seed set from
     * any thread applies to every subsequent randu() call. Note that seeding fixes the sequence of
     * values drawn, not which thread draws which value: a parallel loop that calls randu() will
     * still consume that sequence in a scheduling-dependent order, so seeding alone does not make
     * such a loop reproducible. Give each iteration its own independently seeded generator, or use
     * the Context's generator (Context::getRandomGenerator()), when that is needed.
     *
     * \param[in] seed Value used to seed the generator
     * \ingroup functions
     */
    void seedRandomGenerator(unsigned int seed);

    //! Random number from a uniform distribution over [0,1)
    /**
     * \sa seedRandomGenerator()
     * \ingroup functions
     */
    [[nodiscard]] float randu();

    //! Random integer from a uniform distribution over the inclusive range [imin,imax]
    /**
     * Every value in the range, endpoints included, is equally likely. If imin >= imax, imin is
     * returned.
     *
     * \param[in] imin Lower bound of the range (inclusive)
     * \param[in] imax Upper bound of the range (inclusive)
     * \sa seedRandomGenerator()
     * \ingroup functions
     */
    [[nodiscard]] int randu(int imin, int imax);

    //! arccosine function to handle cases when round-off errors cause an argument <-1 or >1, and thus regular acos() returns NaN
    /**
     * \ingroup functions
     */
    [[nodiscard]] float acos_safe(float x);

    //! arcsine function to handle cases when round-off errors cause an argument <-1 or >1, and thus regular asin() returns NaN
    /**
     * \ingroup functions
     */
    [[nodiscard]] float asin_safe(float x);

    //! Exponentiation function for integer powers
    /**
     * \param[in] base Base to be raised to a power
     * \param[in] exp Exponent to which the base is raised (must be a non-negative integer)
     */
    template<typename T>
    T powi(T base, std::size_t exp) {
        static_assert(std::is_same_v<T, uint> || std::is_same_v<T, int> || std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, char> || std::is_same_v<T, size_t>, "helios::powi() was called with an unsupported type.");
        T result = static_cast<T>(1);
        while (exp > 0) {
            // If the low bit is set, multiply result by current base
            if (exp & 1) {
                result *= base;
            }
            // Square the base for the next bit
            base *= base;
            // Shift off the processed bit
            exp >>= 1;
        }
        return result;
    }

    //! Determine if two line segments intersect. The lines segments are defined by vertices (p1,q1) and (p2,q2)
    /**
     * \ingroup functions
     */
    [[nodiscard]] bool lineIntersection(const vec2 &p1, const vec2 &q1, const vec2 &p2, const vec2 &q2);

    //! Determines if a point lies on a given segment.
    /**
     * \param[in] point The point to check.
     * \param[in] seg_start The start point of the segment.
     * \param[in] seg_end The end point of the segment.
     * \return True if the point lies on the segment, otherwise false.
     */
    [[nodiscard]] bool pointOnSegment(const vec2 &point, const vec2 &seg_start, const vec2 &seg_end);

    //! Determine whether point lines within a polygon
    /**
     * \ingroup functions
     */
    [[nodiscard]] bool pointInPolygon(const vec2 &point, const std::vector<vec2> &polygon_verts);

    //! MATLAB-style timer.  Call tic() to start timer, call toc() to stop timer and print duration
    /**
     * \ingroup functions
     */
    struct Timer {
    public:
        Timer() {
            running = false;
        }

        //! Start timer
        void tic() {
            timer_start = std::chrono::high_resolution_clock::now();
            running = true;
        };

        //! Stop timer and print elapsed time
        double toc() const {
            return toc("");
        }

        //! Stop timer and print elapsed time and a user-defined message
        /**
         * \param[in] message Message to print with elapsed time
         * \note the timer print message can be turned off by passing the message argument  "mute"
         */
        double toc(const char *message) const {
            if (!running) {
                std::cerr << "ERROR (Timer): You must call `tic' before calling `toc'. Ignoring call to `toc'..." << std::endl;
                return 0;
            }

            auto timer_end = std::chrono::high_resolution_clock::now();
            ;
            double duration = std::chrono::duration<double>(timer_end - timer_start).count();
            if (strcmp(message, "mute") != 0) {
                std::cout << "Elapsed time is " << duration << " seconds: " << message << std::endl;
            }
            return duration;
        }

    private:
        bool running;
        std::chrono::high_resolution_clock::time_point timer_start;
    };

    //! Simple progress bar for console output
    /**
     * \ingroup functions
     */
    class ProgressBar {
    private:
        size_t total_steps;
        size_t current_step;
        int bar_width;
        bool enabled;
        std::string message;
        std::function<void(float, const std::string&)> callback;

    public:
        //! Constructor for ProgressBar
        /**
         * \param[in] total Total number of steps expected
         * \param[in] width Width of the progress bar in characters (default: 50)
         * \param[in] enable Whether to enable progress bar display (default: true)
         * \param[in] progress_message Custom message to display (default: "Progress")
         */
        ProgressBar(size_t total, int width = 50, bool enable = true, const std::string &progress_message = "Progress");

        //! Update progress bar by one step
        void update();

        //! Update progress bar to a specific step
        /**
         * \param[in] step_number Current step number (0-based)
         */
        void update(size_t step_number);

        //! Finish the progress bar and ensure it shows 100%
        void finish();

        //! Enable or disable the progress bar
        /**
         * \param[in] enable True to enable, false to disable
         */
        void setEnabled(bool enable);

        //! Check if progress bar is enabled
        /**
         * \return True if enabled, false otherwise
         */
        [[nodiscard]] bool isEnabled() const;

        //! Disable all progress bar output
        void disableMessages();

        //! Set a callback to receive progress updates
        /**
         * \param[in] cb Function that receives (progress_fraction, message_string).
         */
        void setCallback(std::function<void(float, const std::string&)> cb);
    };

    //! Wait/sleep for a specified amount of time
    /**
     * \param[in] seconds Number of seconds to wait
     * \ingroup functions
     */
    void wait(float seconds);

    //! Check whether PNG image file has an alpha/transparency channel
    /**
     * \param[in] filename Name of the PNG image file, resolved with resolveFilePath()
     */
    [[nodiscard]] bool PNGHasAlpha(const char *filename);

    //! Function to read the alpha channel from a PNG image
    /**
     * \param[in] filename Name of the PNG image file, resolved with resolveFilePath()
     * \return 2D mask, where false denotes no material
     */
    [[nodiscard]] std::vector<std::vector<bool>> readPNGAlpha(const std::string &filename);

    //! Function to read a PNG image file into pixel data array
    /**
     * \param[in] filename Name of the PNG image file, resolved with resolveFilePath()
     * \param[out] width Image width in pixels
     * \param[out] height Image height in pixels
     * \param[out] pixel_data Colors at each pixel (index at pixel_data[row*width+column])
     */
    void readPNG(const std::string &filename, uint &width, uint &height, std::vector<helios::RGBAcolor> &pixel_data);

    //! Function to write a PNG image based on pixel data
    /**
     * \param[in] filename Name of the PNG image file
     * \param[in] width Image width in pixels
     * \param[in] height Image height in pixels
     * \param[in] pixel_data Colors at each pixel (index at pixel_data[row*width+column])
     */
    void writePNG(const std::string &filename, uint width, uint height, const std::vector<helios::RGBAcolor> &pixel_data);

    //! Function to write a PNG image based on pixel data
    /**
     * \param[in] filename Name of the PNG image file
     * \param[in] width Image width in pixels
     * \param[in] height Image height in pixels
     * \param[in] pixel_data pixel_data Flat 1D array of pixel color data (index at pixel_data[(row*width+column)*width*height+channel]).
     * \note The length of pixel_data must be width*height*4 (or if it is width*height*3, the last channel is assumed opaque).
     */
    void writePNG(const std::string &filename, uint width, uint height, const std::vector<unsigned char> &pixel_data);

    //! Read a single-channel (grayscale) PNG image whose pixel values are integers, such as a class map
    /**
     * The values are returned exactly as stored, without scaling to [0,1], so that each pixel can be used as an index.
     * \param[in] filename Name of the PNG image file, which must be 8-bit or 16-bit grayscale without transparency. It is resolved with resolveFilePath().
     * \param[out] width Image width in pixels
     * \param[out] height Image height in pixels
     * \param[out] pixel_values Value of each pixel, row by row from the top of the image (index at pixel_values[row*width+column])
     * \note Color, indexed-color and grayscale-with-alpha images are rejected rather than converted, since converting them would change the values.
     */
    void readPNGSingleChannel(const std::string &filename, uint &width, uint &height, std::vector<uint16_t> &pixel_values);

    //! Write a single-channel (grayscale) PNG image whose pixel values are integers, such as a class map
    /**
     * \param[in] filename Name of the PNG image file
     * \param[in] width Image width in pixels
     * \param[in] height Image height in pixels
     * \param[in] pixel_values Value of each pixel, row by row from the top of the image (index at pixel_values[row*width+column])
     * \param[in] bit_depth 8 or 16. Every value must fit, so values above 255 need a bit depth of 16.
     */
    void writePNGSingleChannel(const std::string &filename, uint width, uint height, const std::vector<uint16_t> &pixel_values, uint bit_depth);

    //! Fraction of a primitive's (u,v) polygon in each class of a class map, leaving out class 0 (transparent texels)
    /**
     * Uses the texel convention of the radiation model and of texture masks: texture coordinate (u,v) falls in column floor((W-1) u) and row floor((H-1) (1-v)) from the top, clamped to the image, so column i covers
     * i/(W-1) <= u < (i+1)/(W-1) and the last column only u >= 1 (likewise for rows). Each texel's cell is clipped against the polygon, so a texel touching the polygon only along an edge or at a corner covers none of it.
     * \param[in] classes Class of each texel, row by row from the top of the image (index at classes[row*width+column]).
     * \param[in] resolution Width and height of the class map.
     * \param[in] uv (u,v) coordinates of the polygon's corners, in order (three for a triangle, four for a patch).
     * \return (class, fraction of the covered area) for each class with a nonzero area, in increasing order of class, or nothing if the polygon covers no texel of a class above 0.
     */
    [[nodiscard]] std::vector<std::pair<uint16_t, float>> classMapAreaFractions(const std::vector<uint16_t> &classes, const helios::int2 &resolution, const std::vector<helios::vec2> &uv);

    //! Whether a primitive's (u,v) polygon covers any texel of a class above 0 of a class map
    /**
     * The same as asking whether \ref helios::classMapAreaFractions() returns anything, but much faster, since it stops at the first texel found.
     * \param[in] classes Class of each texel, row by row from the top of the image (index at classes[row*width+column]).
     * \param[in] resolution Width and height of the class map.
     * \param[in] uv (u,v) coordinates of the polygon's corners, in order (three for a triangle, four for a patch).
     * \return True if the polygon covers part of a texel of a class above 0.
     */
    [[nodiscard]] bool coversClassMap(const std::vector<uint16_t> &classes, const helios::int2 &resolution, const std::vector<helios::vec2> &uv);

    //! Function to read a JPEG image file into pixel data array
    /**
     * \param[in] filename Name of the JPEG image file, resolved with resolveFilePath()
     * \param[out] width Image width in pixels
     * \param[out] height Image height in pixels
     * \param[out] pixel_data Colors at each pixel (index at pixel_data[row*width+column])
     */
    void readJPEG(const std::string &filename, uint &width, uint &height, std::vector<helios::RGBcolor> &pixel_data);

    //! Get the resolution of a JPEG image file
    /**
     * \param[in] filename Name of the JPEG image file, resolved with resolveFilePath()
     * \return Image width (x) and height (y) in pixels
     */
    [[nodiscard]] helios::int2 getImageResolutionJPEG(const std::string &filename);

    //! Kind of image held in a material's normal-map slot (see Context::setMaterialNormalMap() and Context::setMaterialBumpMap())
    enum NormalMapKind : uint8_t {
        //! No normal or bump map
        NORMAL_MAP_NONE = 0,
        //! Tangent-space normal map: the red, green and blue channels hold the x, y and z components of the surface normal, mapped from [-1,1] to [0,1]
        NORMAL_MAP_TANGENT_SPACE = 1,
        //! Bump (height) map: a grayscale image whose values are surface heights, from which the normals are derived
        NORMAL_MAP_BUMP = 2
    };

    //! Tangent-space surface normals decoded from a normal or bump map image (see decodeNormalMapImage())
    /**
     * The tangent space is that of OpenGL, glTF and Blender: +x points along increasing u (to the right in the image), +y along increasing v (up in the image), and +z along the surface normal of the
     * primitive. Each texel stores the x and y components of a unit normal with non-negative z as signed 16-bit normalized integers; z is reconstructed. The strength and green-channel flip given when
     * decoding are already applied, so consumers use the normals as they are.
     */
    struct NormalMapTexels {
        //! Image file the normals were decoded from (resolved path)
        std::string file;
        //! Kind of image the normals were decoded from
        NormalMapKind kind = NORMAL_MAP_NONE;
        //! Strength applied when decoding
        float strength = 1.f;
        //! Whether the green channel was flipped when decoding (DirectX convention)
        bool flip_green = false;
        //! Width and height of the image in texels
        helios::int2 resolution = make_int2(0, 0);
        //! x and y components of the normal at each texel as signed 16-bit normalized integers (x at xy[2*(row*width+column)], y at the following index), row by row from the top of the image
        std::vector<int16_t> xy;

        //! Unit normal of one texel
        /**
         * \param[in] column Column of the texel, from the left of the image
         * \param[in] row_from_top Row of the texel, from the top of the image
         * \return Unit tangent-space normal, with z >= 0
         */
        [[nodiscard]] helios::vec3 getNormal(int column, int row_from_top) const;

        //! Unit normal of the texel containing a (u,v) coordinate
        /**
         * Uses the texel convention of transparency masks and spectral class maps: column floor((W-1)u) and row floor((H-1)(1-v)) from the top, clamped to the image.
         * \param[in] uv (u,v) texture coordinate
         * \return Unit tangent-space normal
         */
        [[nodiscard]] helios::vec3 sampleNearest(const helios::vec2 &uv) const;

        //! Unit normal bilinearly interpolated at a (u,v) coordinate
        /**
         * The texel containing (u,v) in sampleNearest() has its centre at ((column+0.5)/(W-1), 1-(row+0.5)/(H-1)); the four texels around (u,v) are blended by distance to their centres, coordinates
         * beyond the outermost centres take the edge texels, and the result is renormalized.
         * \param[in] uv (u,v) texture coordinate
         * \return Unit tangent-space normal
         */
        [[nodiscard]] helios::vec3 sampleBilinear(const helios::vec2 &uv) const;

        //! Memory held by the decoded normals
        /**
         * \return Size of the texel data in bytes
         */
        [[nodiscard]] size_t getMemoryBytes() const;
    };

    //! Decode a normal map or bump map image into unit tangent-space normals
    /**
     * A tangent-space normal map (\p kind = NORMAL_MAP_TANGENT_SPACE) is read from an RGB(A) PNG (16-bit images are reduced to 8 bits) or a JPEG. Each channel c in [0,1] is decoded as 2c-1 without
     * sRGB decoding, z is clamped to be non-negative, the result is normalized, and its xy components are then scaled by \p strength before normalizing again (1 keeps the map as authored). With
     * \p flip_green the y component is negated, for maps made in the DirectX convention (green pointing down the image). An image whose red, green and blue channels are equal (a grayscale image) is
     * rejected, since it is almost certainly a height map.
     *
     * A bump map (\p kind = NORMAL_MAP_BUMP) is read from an 8- or 16-bit grayscale PNG at full precision, or from an RGB(A) PNG or a JPEG as the luminance 0.2126R + 0.7152G + 0.0722B of the stored
     * values. Its values h in [0,1] are heights, and \p strength is the displacement, in texels, of the full range from 0 to 1. The gradient is taken with a normalized Scharr kernel (weights 3, 10, 3
     * over 32) with the edge texels repeated beyond the border, so that a ramp rising by a per texel gives exactly a, and the normal is normalize(-strength*dh/dcolumn, -strength*dh/drow_up, 1), where
     * dh/drow_up is the rise toward the top of the image. \p flip_green is not allowed for bump maps.
     *
     * \param[in] file Path to the image (PNG or JPEG), resolved with resolveFilePath()
     * \param[in] kind NORMAL_MAP_TANGENT_SPACE or NORMAL_MAP_BUMP
     * \param[in] strength Finite value greater than zero (see above)
     * \param[in] flip_green Negate the y component of a tangent-space normal map
     * \return The decoded normals
     */
    [[nodiscard]] NormalMapTexels decodeNormalMapImage(const std::string &file, NormalMapKind kind, float strength, bool flip_green);

    //! Classify the image named in an OBJ material's bump line ("map_Bump" or "bump") as a bump map or a tangent-space normal map
    /**
     * Many exporters write tangent-space normal maps into "map_Bump". A grayscale image (a gray PNG, or red, green and blue equal in at least 99.5% of texels) is a bump map; otherwise the image is a
     * normal map if its decoded normals point mostly along +z (mean z above 0.5 with mean x and y within 0.25 of zero). Any other image raises an error.
     * \param[in] file Path to the image (PNG or JPEG)
     * \return NORMAL_MAP_BUMP or NORMAL_MAP_TANGENT_SPACE
     */
    [[nodiscard]] NormalMapKind classifyBumpImage(const std::string &file);

    //! Derivatives of position with respect to the texture coordinates over a triangle
    /**
     * For a triangle (or the first three corners of a patch) with corners p0, p1, p2 and texture coordinates uv0, uv1, uv2, computes dP/du and dP/dv, the directions in which the tangent-space +x
     * and +y axes of a normal map point on the surface (see NormalMapTexels). Mirrored texture coordinates give a dP/dv on the other side of dP/du, as they should.
     * \param[in] p0 First corner
     * \param[in] p1 Second corner
     * \param[in] p2 Third corner
     * \param[in] uv0 Texture coordinate of the first corner
     * \param[in] uv1 Texture coordinate of the second corner
     * \param[in] uv2 Texture coordinate of the third corner
     * \param[out] dPdu Derivative of position with respect to u
     * \param[out] dPdv Derivative of position with respect to v
     * \return False, with the outputs unchanged, if the texture coordinates are degenerate (collinear) so that no frame exists
     */
    [[nodiscard]] bool computeTangentFrame(const helios::vec3 &p0, const helios::vec3 &p1, const helios::vec3 &p2, const helios::vec2 &uv0, const helios::vec2 &uv1, const helios::vec2 &uv2, helios::vec3 &dPdu, helios::vec3 &dPdv);

    //! Transform a tangent-space normal into a surface direction
    /**
     * Builds an orthonormal frame as MikkTSpace (glTF, Blender) does: T is \p dPdu made perpendicular to \p normal and normalized, and B = +/- cross(normal, T), on the side of \p dPdv (mirrored texture
     * coordinates put it on the other side). Returns normalize(n.x*T + n.y*B + n.z*normal). The normal is the primitive's own unit normal (or a smoothed one), not one turned toward a viewer; the
     * opposite face of a thin surface uses the negated result.
     * \param[in] tangent_normal Tangent-space normal (e.g., from NormalMapTexels::sampleNearest())
     * \param[in] dPdu Derivative of position with respect to u (see computeTangentFrame())
     * \param[in] dPdv Derivative of position with respect to v
     * \param[in] normal Unit surface normal
     * \return Unit shading normal, or \p normal if dPdu is parallel to it or dPdv lies along T
     */
    [[nodiscard]] helios::vec3 applyTangentSpaceNormal(const helios::vec3 &tangent_normal, const helios::vec3 &dPdu, const helios::vec3 &dPdv, const helios::vec3 &normal);

    //! Function to write a JPEG image based on pixel data
    /**
     * \param[in] filename Name of the JPEG image file
     * \param[in] width Image width in pixels
     * \param[in] height Image height in pixels
     * \param[in] pixel_data Colors at each pixel (index at pixel_data[row*width+column])
     */
    void writeJPEG(const std::string &filename, uint width, uint height, const std::vector<helios::RGBcolor> &pixel_data);

    //! Function to write a JPEG image based on pixel data
    /**
     * \param[in] filename Name of the JPEG image file
     * \param[in] width Image width in pixels
     * \param[in] height Image height in pixels
     * \param[in] pixel_data Flat 1D array of pixel color data (index at pixel_data[(row*width+column)*width*height+channel]).
     * \note The length of pixel_data must be width*height*3 (or if it is width*height*4, the last channel is ignored).
     */
    void writeJPEG(const std::string &filename, uint width, uint height, const std::vector<unsigned char> &pixel_data);

    //! Function to write a JPEG image with embedded EXIF (APP1) and XMP (APP1) metadata
    /**
     * The metadata struct's populated fields are serialized into standard EXIF / XMP segments
     * embedded in the JPEG output. Fields left at their default-empty/zero values are omitted.
     * GPS tags are only written when `metadata.gps_valid` is true; XMP Camera:Yaw/Pitch/Roll
     * are only written when `metadata.xmp_valid` is true.
     *
     * \param[in] filename Name of the JPEG image file
     * \param[in] width Image width in pixels
     * \param[in] height Image height in pixels
     * \param[in] pixel_data Colors at each pixel (index at pixel_data[row*width+column])
     * \param[in] metadata Populated `helios::ImageEXIFData` describing camera intrinsics, orientation, and GPS.
     */
    void writeJPEG(const std::string &filename, uint width, uint height, const std::vector<helios::RGBcolor> &pixel_data, const helios::ImageEXIFData &metadata);

    //! Write a single-channel float image to an EXR file with lossless ZIP compression
    /**
     * \param[in] filename Name of the EXR image file
     * \param[in] width Image width in pixels
     * \param[in] height Image height in pixels
     * \param[in] pixel_data Float values at each pixel (index at pixel_data[row*width+column])
     * \param[in] channel_name Name of the EXR channel (default "Y" for grayscale; use "Z" for depth)
     */
    void writeEXR(const std::string &filename, uint width, uint height, const std::vector<float> &pixel_data, const std::string &channel_name = "Y");

    //! Write a multi-channel float image to an EXR file with lossless ZIP compression
    /**
     * \param[in] filename Name of the EXR image file
     * \param[in] width Image width in pixels
     * \param[in] height Image height in pixels
     * \param[in] channel_data Vector of per-channel float data, each of length width*height
     * \param[in] channel_names Names for each channel (e.g., {"R", "G", "B"}). Channels are sorted alphabetically per EXR convention.
     */
    void writeEXR(const std::string &filename, uint width, uint height, const std::vector<std::vector<float>> &channel_data, const std::vector<std::string> &channel_names);

    //! Read the channels of a single-part, scanline EXR image
    /**
     * \param[in] filename Name of the EXR image file, resolved as other input files are
     * \param[out] width Image width in pixels
     * \param[out] height Image height in pixels
     * \param[out] channel_data Float values of each channel at each pixel (index at channel_data[c][row*width+column], row 0 at the top), half and unsigned integer channels converted to float
     * \param[out] channel_names Name of each channel, in the order stored in the file (alphabetical for a file written by writeEXR())
     * \note Raises an error if the file cannot be read, or is multipart, deep or tiled.
     */
    void readEXR(const std::string &filename, uint &width, uint &height, std::vector<std::vector<float>> &channel_data, std::vector<std::string> &channel_names);

    //! Template function to flatten a 2D vector into a 1D vector
    /**
     * \ingroup functions
     * @tparam T Type of elements in the vector
     */
    template<typename T>
    [[nodiscard]] std::vector<T> flatten(const std::vector<std::vector<T>> &vec) {
        std::vector<T> result;
        for (const auto &row: vec) {
            result.insert(result.end(), row.begin(), row.end());
        }
        return result;
    }

    //! Template function to flatten a 3D vector into a 1D vector
    /**
     * \ingroup functions
     * @tparam T Type of elements in the vector
     */
    template<typename T>
    [[nodiscard]] std::vector<T> flatten(const std::vector<std::vector<std::vector<T>>> &vec) {
        std::vector<T> result;
        for (const auto &matrix: vec) {
            for (const auto &row: matrix) {
                result.insert(result.end(), row.begin(), row.end());
            }
        }
        return result;
    }

    //! Template function to flatten a 4D vector into a 1D vector
    /**
     * \ingroup functions
     * @tparam T Type of elements in the vector
     */
    template<typename T>
    [[nodiscard]] std::vector<T> flatten(const std::vector<std::vector<std::vector<std::vector<T>>>> &vec) {
        std::vector<T> result;
        for (const auto &tensor: vec) {
            for (const auto &matrix: tensor) {
                for (const auto &row: matrix) {
                    result.insert(result.end(), row.begin(), row.end());
                }
            }
        }
        return result;
    }

    //! Function to perform cubic Hermite spline interpolation
    /**
     * \param[in] u Interpolation point as a fraction of the distance between the start and end points (must be between 0 and 1).
     * \param[in] x_start (x,y,z) Cartesian coordinate of spline starting point.
     * \param[in] tan_start Vector tangent to spline at starting point.
     * \param[in] x_end (x,y,z) Cartesian coordinate of spline ending point.
     * \param[in] tan_end Vector tangent to spline at ending point.
     * \return Interpolated (x,y,z) Cartesian point.
     * \ingroup functions
     */
    [[nodiscard]] helios::vec3 spline_interp3(float u, const vec3 &x_start, const vec3 &tan_start, const vec3 &x_end, const vec3 &tan_end);

    //! Function to load and convert a field in a pugi XML node into a float
    /**
     * \param[in] node Pugi XML node
     * \param[in] field String corresponding to field value to be read
     */
    [[nodiscard]] float XMLloadfloat(pugi::xml_node node, const char *field);

    //! Function to load and convert a field in a pugi XML node into an int
    /**
     * \param[in] node Pugi XML node
     * \param[in] field String corresponding to field value to be read
     */
    [[nodiscard]] int XMLloadint(pugi::xml_node node, const char *field);

    //! Function to load and convert a field in a pugi XML node into a string
    /**
     * \param[in] node Pugi XML node
     * \param[in] field String corresponding to field value to be read
     */
    [[nodiscard]] std::string XMLloadstring(pugi::xml_node node, const char *field);

    //! Function to load and convert a field in a pugi XML node into a vec2
    /**
     * \param[in] node Pugi XML node
     * \param[in] field String corresponding to field value to be read
     */
    [[nodiscard]] helios::vec2 XMLloadvec2(pugi::xml_node node, const char *field);

    //! Function to load and convert a field in a pugi XML node into a vec3
    /**
     * \param[in] node Pugi XML node
     * \param[in] field String corresponding to field value to be read
     */
    [[nodiscard]] helios::vec3 XMLloadvec3(pugi::xml_node node, const char *field);

    //! Function to load and convert a field in a pugi XML node into a vec4
    /**
     * \param[in] node Pugi XML node
     * \param[in] field String corresponding to field value to be read
     */
    [[nodiscard]] helios::vec4 XMLloadvec4(pugi::xml_node node, const char *field);

    //! Function to load and convert a field in a pugi XML node into a vec2
    /**
     * \param[in] node Pugi XML node
     * \param[in] field String corresponding to field value to be read
     */
    [[nodiscard]] helios::int2 XMLloadint2(pugi::xml_node node, const char *field);

    //! Function to load and convert a field in a pugi XML node into a int3
    /**
     * \param[in] node Pugi XML node
     * \param[in] field String corresponding to field value to be read
     */
    [[nodiscard]] helios::int3 XMLloadint3(pugi::xml_node node, const char *field);

    //! Function to load and convert a field in a pugi XML node into a int4
    /**
     * \param[in] node Pugi XML node
     * \param[in] field String corresponding to field value to be read
     */
    [[nodiscard]] helios::int4 XMLloadint4(pugi::xml_node node, const char *field);

    //! Function to load and convert a field in a pugi XML node into an RGB color vector
    /**
     * \param[in] node Pugi XML node
     * \param[in] field String corresponding to field value to be read
     */
    [[nodiscard]] helios::RGBcolor XMLloadrgb(pugi::xml_node node, const char *field);

    //! Function to load and convert a field in a pugi XML node into an RGBA color vector
    /**
     * \param[in] node Pugi XML node
     * \param[in] field String corresponding to field value to be read
     */
    [[nodiscard]] helios::RGBAcolor XMLloadrgba(pugi::xml_node node, const char *field);

    // Forward declaration for fzero()
    class WarningAggregator;

    //! Use Newton-Raphson method to find the zero of a function
    /**
     * \param[in] function Function to be evaluated. The function should take as its first argument the value at which the function should be evaluated, as second argument any function arguments.
     * \param[in] variables Vector of function arguments
     * \param[in] parameters Pointer to any additional parameters needed by the function
     * \param[in] init_guess Initial guess for the zero of the function.
     * \param[in] err_tol [optional] Maximum allowable relative error in solution.
     * \param[in] max_iterations [optional] Maximum number of iterations to allow before exiting solver.
     * \param[in] warnings [optional] Pointer to WarningAggregator for collecting convergence warnings. If nullptr, warnings are not collected.
     */
    [[nodiscard]] float fzero(float (*function)(float value, std::vector<float> &variables, const void *parameters), std::vector<float> &variables, const void *parameters, float init_guess, float err_tol = 0.0001f, int max_iterations = 100,
                              WarningAggregator *warnings = nullptr);

    //! Use Newton-Raphson method to find the zero of a function with convergence status
    /**
     * \param[in] function Function to be evaluated. The function should take as its first argument the value at which the function should be evaluated, as second argument any function arguments.
     * \param[in] variables Vector of function arguments
     * \param[in] parameters Pointer to any additional parameters needed by the function
     * \param[in] init_guess Initial guess for the zero of the function.
     * \param[out] converged Boolean indicating whether the solver converged successfully.
     * \param[in] err_tol [optional] Maximum allowable relative error in solution.
     * \param[in] max_iterations [optional] Maximum number of iterations to allow before exiting solver.
     * \return Value of function zero (best estimate even if not converged).
     */
    [[nodiscard]] float fzero(float (*function)(float value, std::vector<float> &variables, const void *parameters), std::vector<float> &variables, const void *parameters, float init_guess, bool &converged, float err_tol = 0.0001f,
                              int max_iterations = 100);

    //! Function to perform linear interpolation based on a vector of discrete (x,y) values
    /**
     * \param[in] points Vector of (x,y) pairs. x values must be monotonically increasing and not duplicated.
     * \param[in] x x value at which to interpolate. If x is less than the first x-value in points or greater than the last x-value in points, interp1 will respectively return the first or last y value.
     * \return Value of y interpolated at location x.
     */
    [[nodiscard]] float interp1(const std::vector<helios::vec2> &points, float x);

    //! Fraction of total blackbody emissive power emitted between two wavelengths
    /**
     * Evaluates the integral of Planck's law between the two wavelengths divided by its integral over all wavelengths (sigma*T^4), using the series solutions given in Siegel & Howell, Thermal Radiation Heat Transfer. Multiplying the result
     * by epsilon*sigma*T^4 gives the in-band emitted flux of a gray surface.
     * \param[in] wavelength_min_nm Lower wavelength bound in nanometers (must be >= 0).
     * \param[in] wavelength_max_nm Upper wavelength bound in nanometers (must be greater than wavelength_min_nm).
     * \param[in] temperature_K Blackbody temperature in Kelvin (must be > 0).
     * \return Fraction of blackbody emissive power in the band, in the range [0,1].
     * \ingroup functions
     */
    [[nodiscard]] float blackbodyBandFraction(float wavelength_min_nm, float wavelength_max_nm, float temperature_K);

    //! Spectral radiance of a blackbody (Planck's law)
    /**
     * \param[in] wavelength_nm Wavelength in nanometers (must be > 0).
     * \param[in] temperature_K Blackbody temperature in Kelvin (must be > 0).
     * \return Spectral radiance in W/m^2/sr/nm. Its integral over all wavelengths is sigma*T^4/pi.
     * \ingroup functions
     */
    [[nodiscard]] float blackbodySpectralRadiance(float wavelength_nm, float temperature_K);

    //! Generate linearly spaced values between two endpoints
    /**
     * \param[in] start Starting value
     * \param[in] end Ending value
     * \param[in] num Number of uniformly spaced points to generate
     * \return Vector of linearly spaced float values
     * \ingroup functions
     */
    [[nodiscard]] std::vector<float> linspace(float start, float end, int num);

    //! Generate linearly spaced vec2 values between two endpoints
    /**
     * \param[in] start Starting vec2 value
     * \param[in] end Ending vec2 value
     * \param[in] num Number of uniformly spaced points to generate
     * \return Vector of linearly spaced vec2 values
     * \ingroup functions
     */
    [[nodiscard]] std::vector<vec2> linspace(const vec2 &start, const vec2 &end, int num);

    //! Generate linearly spaced vec3 values between two endpoints
    /**
     * \param[in] start Starting vec3 value
     * \param[in] end Ending vec3 value
     * \param[in] num Number of uniformly spaced points to generate
     * \return Vector of linearly spaced vec3 values
     * \ingroup functions
     */
    [[nodiscard]] std::vector<vec3> linspace(const vec3 &start, const vec3 &end, int num);

    //! Generate linearly spaced vec4 values between two endpoints
    /**
     * \param[in] start Starting vec4 value
     * \param[in] end Ending vec4 value
     * \param[in] num Number of uniformly spaced points to generate
     * \return Vector of linearly spaced vec4 values
     * \ingroup functions
     */
    [[nodiscard]] std::vector<vec4> linspace(const vec4 &start, const vec4 &end, int num);

    //! Parse a file string to get the extension
    /**
     * Example: /path/to/file/filename.ext -> extension=".ext"
     * \param[in] filepath String containing file path and name
     * \return File extension contained in input string
     * \note If the string does not contain an extension, an empty string is returned
     */
    [[nodiscard]] std::string getFileExtension(const std::string &filepath);

    //! Parse a file string to get the filename without extension
    /**
     * Example: /path/to/file/filename.ext -> stem="filename"
     * \param[in] filepath String containing file path and name
     * \return Filename without extension contained in input string
     * \note If the string does not contain a file name, an empty string is returned
     */
    [[nodiscard]] std::string getFileStem(const std::string &filepath);

    //! Parse a file string to get the filename including extension
    /**
     * Example: /path/to/file/filename.ext -> filename="filename.ext"
     * \param[in] filepath String containing file path and name
     * \return Filename including extension contained in input string
     * \note If the string does not contain a file name, an empty string is returned
     */
    [[nodiscard]] std::string getFileName(const std::string &filepath);

    //! Parse a file string to get the path (i.e., portion of the string before the file name).
    /**
     * Example: /path/to/file/filename.ext -> path="/path/to/file/"
     * \param[in] filepath String containing file path and name
     * \param[in] trailingslash If true, a trailing slash is added to the path
     * \return File path contained in input string
     * \note If the string does not contain a path, an empty string is returned
     */
    [[nodiscard]] std::string getFilePath(const std::string &filepath, bool trailingslash = true);

    //! Check whether output file and/or directory is valid. Add a trailing slash if it is a directory.
    /**
     * \param[inout] output_directory String containing the output directory or file name
     * \param[in] allowable_file_extensions Vector of allowable file extensions. If the output_directory is a file, it must have one of these extensions.
     * \return True if directory/file was valid, false otherwise
     * \note A missing output directory is created, together with any missing directories above it. If it cannot be created (for example because a component of the path is a regular file, or for lack of
     * permission), false is returned.
     */
    [[nodiscard]] bool validateOutputPath(std::string &output_directory, const std::vector<std::string> &allowable_file_extensions = {});

    //! Check whether a path string represents a directory path (as opposed to a file path)
    /**
     * \param[in] path String containing the path to check
     * \return True if the path represents a directory, false if it represents a file
     * \note This function uses multiple heuristics: trailing slash, existing filesystem paths, and common file extensions
     */
    [[nodiscard]] bool isDirectoryPath(const std::string &path);

    //--------------------- ASSET PATH RESOLUTION -----------------------------------//

    //! Resolve an asset file path; equivalent to resolveFilePath()
    /**
     * \param[in] relativePath Relative path to the asset file (e.g., "plugins/visualizer/shaders/shader.vert")
     * \return Absolute path to the asset file
     * \note The path is resolved relative to the current working directory, then the directory named by the HELIOS_BUILD environment variable (or, if it is not set, the
     * working directory or its parent, whichever contains a plugins/ directory). An executable must therefore be run from its build directory, or one directory below it,
     * unless HELIOS_BUILD is set. See resolveFilePath().
     * \ingroup functions
     */
    [[nodiscard]] std::filesystem::path resolveAssetPath(const std::string &relativePath);

    //! Resolve plugin-specific asset path
    /**
     * \param[in] pluginName Name of the plugin (e.g., "visualizer", "plantarchitecture", "radiation")
     * \param[in] assetPath Relative path within the plugin's asset directory
     * \return Absolute path to the plugin asset file
     * \ingroup functions
     */
    [[nodiscard]] std::filesystem::path resolvePluginAsset(const std::string &pluginName, const std::string &assetPath);

    //! Attempt to resolve a plugin asset path without throwing exceptions
    /**
     * Similar to resolvePluginAsset() but returns an empty path instead of throwing on failure.
     * Useful for probing whether a plugin asset exists.
     *
     * \param[in] pluginName Name of the plugin (e.g., "plantarchitecture")
     * \param[in] assetPath Path relative to plugin directory (e.g., "assets/textures/leaf.png")
     * \return Absolute canonical path to the asset if found, empty path otherwise
     * \ingroup functions
     */
    [[nodiscard]] std::filesystem::path tryResolvePluginAsset(const std::string &pluginName, const std::string &assetPath);

    //! Resolve file path using standard Helios resolution hierarchy
    /**
     * Resolves file paths using the following fallback sequence:
     * 1. If absolute path, validates existence and returns canonical path
     * 2. Checks relative to current working directory first
     * 3. Falls back to checking relative to the HELIOS_BUILD environment variable path, or, if HELIOS_BUILD is not set, relative to the current working directory or its parent,
     *    whichever contains a plugins/ directory
     * 4. Throws helios_runtime_error if file not found in either location
     *
     * \param[in] filename File name with or without path (e.g., "texture.jpg" or "models/texture.jpg")
     * \return Absolute canonical path to the file
     * \ingroup functions
     */
    [[nodiscard]] std::filesystem::path resolveFilePath(const std::string &filename);

    //! Attempt to resolve a file path without throwing exceptions
    /**
     * Similar to resolveFilePath() but returns an empty path instead of throwing on failure.
     * Useful for probing whether a file exists at various locations.
     *
     * \param[in] filename File name with or without path (e.g., "texture.jpg" or "models/texture.jpg")
     * \return Absolute canonical path to the file if found, empty path otherwise
     * \ingroup functions
     */
    [[nodiscard]] std::filesystem::path tryResolveFilePath(const std::string &filename);

    //! Resolve spectral data file path
    /**
     * \param[in] spectraFile Spectral data filename with or without path (e.g., "camera_spectral_library.xml")
     * \return Absolute path to the spectral data file
     * \ingroup functions
     */
    [[nodiscard]] std::filesystem::path resolveSpectraPath(const std::string &spectraFile);

    //! Validate that an asset file exists and is readable
    /**
     * \param[in] assetPath Path to the asset file to validate
     * \return True if the file exists and is readable, false otherwise
     * \ingroup functions
     */
    [[nodiscard]] bool validateAssetPath(const std::filesystem::path &assetPath);

    //! Find the project root directory (directory containing top-level CMakeLists.txt)
    /**
     * \param[in] startPath Starting directory for search (defaults to current working directory)
     * \return Absolute path to the project root directory, or empty path if not found
     * \note Searches upward from startPath for a directory containing CMakeLists.txt
     * \ingroup functions
     */
    [[nodiscard]] std::filesystem::path findProjectRoot(const std::filesystem::path &startPath = std::filesystem::current_path());

    //! Resolve file path using project-based resolution strategy
    /**
     * \param[in] relativePath Relative path to the file
     * \return Absolute path to the file
     * \note Resolution order: 1) Current working directory, 2) Project directory (the nearest parent of the working directory containing CMakeLists.txt), 3) Build directory given by the HELIOS_BUILD environment variable (see resolveFilePath()), 4) Error
     * \throws std::runtime_error if file cannot be found
     * \ingroup functions
     */
    [[nodiscard]] std::filesystem::path resolveProjectFile(const std::string &relativePath);

    //! Read values contained in a text file into a one-dimensional vector of floats
    /**
     * \param[in] filepath Path to text file, resolved with resolveFilePath()
     * \return One-dimensional vector of floats contained in text file
     */
    [[nodiscard]] std::vector<float> importVectorFromFile(const std::string &filepath);

    //! Sample from Beta(μ,ν) distribution
    /**
     *  Sample θ_L ∈ [0, π/2] from beta distribution given u∼Uniform[0,1]
     *  \param[in] mu First parameter of beta distribution
     *  \param[in] nu Second parameter of beta distribution
     *  \param[in] generator Random number generator
     */
    [[nodiscard]] float sample_Beta_distribution(float mu, float nu, std::minstd_rand0 *generator);

    /**
     * \brief Samples an azimuth angle for an ellipsoidal distribution.
     *
     * \param[in] e Eccentricity of the ellipsoidal distribution.
     * \param[in] phi0_degrees Azimuthal rotation of ellipse (degrees).
     * \param[in] generator Random number generator.
     * \return The sampled azimuth angle.
     */
    [[nodiscard]] float sample_ellipsoidal_azimuth(float e, float phi0_degrees, std::minstd_rand0 *generator);

    //! Cumulative distribution function of the Beta leaf-inclination distribution sampled by \ref helios::sample_Beta_distribution()
    /**
     * Gives the probability that a leaf inclination drawn by \ref helios::sample_Beta_distribution() is no greater than \a theta. The two functions share the same parameterization, in which \a nu is the first shape
     * parameter of the underlying Beta variate and \a mu the second, so that the mean inclination is (pi/2)*nu/(mu+nu).
     * \param[in] theta Leaf inclination angle (radians), measured from vertical and clamped to [0, pi/2].
     * \param[in] mu First parameter of beta distribution.
     * \param[in] nu Second parameter of beta distribution.
     * \return Cumulative probability in [0,1].
     */
    [[nodiscard]] float evaluate_Beta_distribution_CDF(float theta, float mu, float nu);

    //! Inverse of \ref helios::evaluate_Beta_distribution_CDF(), giving the inclination angle at a given cumulative probability
    /**
     * \param[in] probability Cumulative probability in [0,1].
     * \param[in] mu First parameter of beta distribution.
     * \param[in] nu Second parameter of beta distribution.
     * \return Leaf inclination angle (radians) in [0, pi/2].
     */
    [[nodiscard]] float invert_Beta_distribution_CDF(float probability, float mu, float nu);

    //! Cumulative distribution function of the ellipsoidal azimuth distribution sampled by \ref helios::sample_ellipsoidal_azimuth()
    /**
     * \param[in] phi Azimuth angle (radians), wrapped into [0, 2*pi).
     * \param[in] e Eccentricity of the ellipsoidal distribution.
     * \param[in] phi0_degrees Azimuthal rotation of ellipse (degrees).
     * \return Cumulative probability in [0,1], measured from the ellipse rotation \a phi0_degrees.
     */
    [[nodiscard]] float evaluate_ellipsoidal_azimuth_CDF(float phi, float e, float phi0_degrees);

    //! Inverse of \ref helios::evaluate_ellipsoidal_azimuth_CDF(), giving the azimuth angle at a given cumulative probability
    /**
     * \param[in] probability Cumulative probability in [0,1].
     * \param[in] e Eccentricity of the ellipsoidal distribution.
     * \param[in] phi0_degrees Azimuthal rotation of ellipse (degrees).
     * \return Azimuth angle (radians) in [0, 2*pi).
     */
    [[nodiscard]] float invert_ellipsoidal_azimuth_CDF(float probability, float e, float phi0_degrees);

    inline std::vector<float> &operator+=(std::vector<float> &lhs, const std::vector<float> &rhs) {
        // Make sure vectors have the same size
        if (lhs.size() != rhs.size()) {
            throw std::invalid_argument("Vector sizes must match for element-wise addition");
        }

        // Perform element-by-element addition
        for (size_t i = 0; i < lhs.size(); ++i) {
            lhs[i] += rhs[i];
        }

        return lhs;
    }

    inline std::vector<float> operator+(const std::vector<float> &vector1, const std::vector<float> &vector2) {
        if (vector1.size() != vector2.size()) {
            throw std::invalid_argument("Vector sizes must match for element-wise addition");
        }

        std::vector<float> result(vector1.size());
        for (std::size_t i = 0; i < vector1.size(); ++i) {
            result[i] = vector1[i] + vector2[i];
        }
        return result;
    }

    //! Add a scalar to each element of a vector
    /**
     * \param[in] vec Vector of floats
     * \param[in] scalar Scalar value to add
     * \return New vector with scalar added to each element
     * \ingroup functions
     */
    inline std::vector<float> operator+(const std::vector<float> &vec, float scalar) {
        std::vector<float> result(vec.size());
        for (std::size_t i = 0; i < vec.size(); ++i) {
            result[i] = vec[i] + scalar;
        }
        return result;
    }

    //! Add a scalar to each element of a vector (scalar on left)
    /**
     * \param[in] scalar Scalar value to add
     * \param[in] vec Vector of floats
     * \return New vector with scalar added to each element
     * \ingroup functions
     */
    inline std::vector<float> operator+(float scalar, const std::vector<float> &vec) {
        return vec + scalar;
    }

    //! Subtract a scalar from each element of a vector
    /**
     * \param[in] vec Vector of floats
     * \param[in] scalar Scalar value to subtract
     * \return New vector with scalar subtracted from each element
     * \ingroup functions
     */
    inline std::vector<float> operator-(const std::vector<float> &vec, float scalar) {
        std::vector<float> result(vec.size());
        for (std::size_t i = 0; i < vec.size(); ++i) {
            result[i] = vec[i] - scalar;
        }
        return result;
    }

    //! Subtract each element of a vector from a scalar
    /**
     * \param[in] scalar Scalar value
     * \param[in] vec Vector of floats to subtract from scalar
     * \return New vector with each element being scalar minus the vector element
     * \ingroup functions
     */
    inline std::vector<float> operator-(float scalar, const std::vector<float> &vec) {
        std::vector<float> result(vec.size());
        for (std::size_t i = 0; i < vec.size(); ++i) {
            result[i] = scalar - vec[i];
        }
        return result;
    }

    //! Multiply each element of a vector by a scalar
    /**
     * \param[in] vec Vector of floats
     * \param[in] scalar Scalar value to multiply
     * \return New vector with each element multiplied by scalar
     * \ingroup functions
     */
    inline std::vector<float> operator*(const std::vector<float> &vec, float scalar) {
        std::vector<float> result(vec.size());
        for (std::size_t i = 0; i < vec.size(); ++i) {
            result[i] = vec[i] * scalar;
        }
        return result;
    }

    //! Multiply each element of a vector by a scalar (scalar on left)
    /**
     * \param[in] scalar Scalar value to multiply
     * \param[in] vec Vector of floats
     * \return New vector with each element multiplied by scalar
     * \ingroup functions
     */
    inline std::vector<float> operator*(float scalar, const std::vector<float> &vec) {
        return vec * scalar;
    }

    //! Divide each element of a vector by a scalar
    /**
     * \param[in] vec Vector of floats
     * \param[in] scalar Scalar value to divide by
     * \return New vector with each element divided by scalar
     * \ingroup functions
     */
    inline std::vector<float> operator/(const std::vector<float> &vec, float scalar) {
        std::vector<float> result(vec.size());
        for (std::size_t i = 0; i < vec.size(); ++i) {
            result[i] = vec[i] / scalar;
        }
        return result;
    }

    //! Divide a scalar by each element of a vector
    /**
     * \param[in] scalar Scalar value (numerator)
     * \param[in] vec Vector of floats (denominators)
     * \return New vector with each element being scalar divided by vector element
     * \ingroup functions
     */
    inline std::vector<float> operator/(float scalar, const std::vector<float> &vec) {
        std::vector<float> result(vec.size());
        for (std::size_t i = 0; i < vec.size(); ++i) {
            result[i] = scalar / vec[i];
        }
        return result;
    }

    /**
     * \class PixelUVKey
     * \brief Represents a unique key for a pixel using its UV coordinates.
     *
     * Combines the U and V coordinates of a pixel into a unique identifier, which is then used for a hash table lookup to see if these (u,v)'s have been used before for a given texture.
     */
    struct PixelUVKey {
        std::vector<int> coords; // {x0,y0, x1,y1, …}
        bool operator==(PixelUVKey const &o) const noexcept {
            return coords == o.coords;
        }
    };

    /**
     * \brief A hash function object for PixelUVKey.
     *
     * Provides a way to generate unique hash values for PixelUVKey objects.
     */
    struct PixelUVKeyHash {
        size_t operator()(PixelUVKey const &k) const noexcept {
            uint64_t h = 146527; // arbitrary seed
            for (int v: k.coords) {
                // mix in v
                h ^= uint64_t(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            }
            return size_t(h);
        }
    };

    //! A utility struct to capture and store what is written to `std::cerr`.
    /**
     * This struct redirects the `std::cerr` stream to an internal string stream
     * while an instance of the struct exists. When the struct is destroyed,
     * it restores the original `std::cerr` output stream. The captured output
     * can be queried and cleared as needed.
     */
    struct capture_cerr {
        std::streambuf *old_buf;
        std::ostringstream captured_stream;

        capture_cerr() {
            old_buf = std::cerr.rdbuf(captured_stream.rdbuf());
        }

        ~capture_cerr() {
            std::cerr.rdbuf(old_buf);
        }

        //! Get the captured cerr output as a string
        std::string get_captured_output() const {
            return captured_stream.str();
        }

        //! Check if any output has been captured
        bool has_output() const {
            return !captured_stream.str().empty();
        }

        //! Clear the captured output
        void clear() {
            captured_stream.str("");
            captured_stream.clear();
        }

        //! Get the number of characters captured
        size_t size() const {
            return captured_stream.str().size();
        }
    };

    //! A utility struct to capture and store what is written to `std::cout`.
    /**
     * This struct redirects the `std::cout` stream to an internal string stream
     * while an instance of the struct exists. When the struct is destroyed,
     * it restores the original `std::cout` output stream. The captured output
     * can be queried and cleared as needed.
     */
    struct capture_cout {
        std::streambuf *old_buf;
        std::ostringstream captured_stream;

        capture_cout() {
            old_buf = std::cout.rdbuf(captured_stream.rdbuf());
        }

        ~capture_cout() {
            std::cout.rdbuf(old_buf);
        }

        //! Get the captured cout output as a string
        std::string get_captured_output() const {
            return captured_stream.str();
        }

        //! Check if any output has been captured
        bool has_output() const {
            return !captured_stream.str().empty();
        }

        //! Clear the captured output
        void clear() {
            captured_stream.str("");
            captured_stream.clear();
        }

        //! Get the number of characters captured
        size_t size() const {
            return captured_stream.str().size();
        }
    };


    //! Warning message aggregator for reducing console flooding
    /**
     * \brief Accumulates warning messages during loops/iterations and reports aggregated summaries.
     *
     * This class helps prevent console flooding when processing millions of primitives/objects
     * by collecting warnings and reporting counts with example messages instead of printing
     * each warning individually. Thread-safe for use in OpenMP parallel regions.
     *
     * Example usage:
     * \code{.cpp}
     * WarningAggregator warnings;
     * for(uint UUID : UUIDs) {
     *     if(someCondition) {
     *         warnings.addWarning("category_name", "Warning message here");
     *     }
     * }
     * warnings.report(std::cerr);  // Prints aggregated summary
     * \endcode
     *
     * \ingroup functions
     */
    class WarningAggregator {
    public:
        //! Constructor
        WarningAggregator() = default;

        //! Add a warning to be aggregated
        /**
         * \param[in] category Category identifier for this warning type (e.g., "fzero_convergence_failure")
         * \param[in] message The warning message text
         * \note Thread-safe: can be called from OpenMP parallel regions
         */
        void addWarning(const std::string &category, const std::string &message);

        //! Add several instances of the same warning at once
        /**
         * Equivalent in count to calling addWarning(category, message) \p count times, but the message is stored as a single example. Use this when instances have been tallied separately, for example per thread in an OpenMP loop, so that
         * the aggregator's lock is taken once rather than once per instance.
         * \param[in] category Category identifier for this warning type (e.g., "fzero_convergence_failure")
         * \param[in] message The warning message text
         * \param[in] count Number of instances to add. A count of zero adds nothing.
         * \note Thread-safe: can be called from OpenMP parallel regions
         */
        void addWarning(const std::string &category, const std::string &message, size_t count);

        //! Report all accumulated warnings and clear
        /**
         * \param[in] stream Output stream to write warnings to (default: std::cerr)
         * \param[in] compact If true, output single line per category with count only (default: false)
         * \note Standard format: "WARNING: N instances of 'category' (showing first 3):"
         * \note Compact format: "WARNING: N instances of 'category'"
         */
        void report(std::ostream &stream = std::cerr, bool compact = false);

        //! Get the count of warnings for a specific category
        /**
         * \param[in] category Category identifier
         * \return Number of warnings accumulated for this category
         */
        [[nodiscard]] size_t getCount(const std::string &category) const;

        //! Clear all accumulated warnings
        void clear();

        //! Enable or disable warning accumulation
        /**
         * \param[in] enabled True to enable, false to disable
         * \note When disabled, calls to addWarning() are ignored
         */
        void setEnabled(bool enabled);

        //! Check if warning accumulation is enabled
        /**
         * \return True if enabled, false otherwise
         */
        [[nodiscard]] bool isEnabled() const;

    private:
        mutable std::mutex mutex_; //!< Thread safety for OpenMP
        std::unordered_map<std::string, std::vector<std::string>> warnings_; //!< Storage: category -> messages
        std::unordered_map<std::string, size_t> counts_; //!< Total count per category (may exceed stored messages)
        bool enabled_ = true; //!< Whether to accumulate warnings
        static constexpr size_t MAX_EXAMPLES = 100; //!< Maximum examples to store per category
    };

    //! Default null SphericalCoord that applies no rotation
    extern SphericalCoord nullrotation;
    //! Default null vec3 that gives the origin (0,0,0)
    extern vec3 nullorigin;
} // namespace helios

#endif
