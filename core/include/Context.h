/**
 * \file "Context.h" Context header file.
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

#ifndef HELIOS_CONTEXT
#define HELIOS_CONTEXT

#include <set>
#include <unordered_set>
#include <tuple>
#include <utility>

#include "global.h"

//! Timeseries-related functions
/** \defgroup timeseries Timeseries */

namespace helios {

    class Context; // forward declaration of Context class

    //! Type of primitive element
    enum PrimitiveType {
        //! < Rectangular primitive
        PRIMITIVE_TYPE_PATCH = 0,
        //! < Triangular primitive
        PRIMITIVE_TYPE_TRIANGLE = 1,
        //! Rectangular prism primitive
        PRIMITIVE_TYPE_VOXEL = 2
    };

    //! Data types
    enum HeliosDataType {
        //! integer data type
        HELIOS_TYPE_INT = 0,
        //! unsigned integer data type
        HELIOS_TYPE_UINT = 1,
        //! floating point data type
        HELIOS_TYPE_FLOAT = 2,
        //! double data type
        HELIOS_TYPE_DOUBLE = 3,
        //! helios::vec2 data type
        HELIOS_TYPE_VEC2 = 4,
        //! helios::vec3 data type
        HELIOS_TYPE_VEC3 = 5,
        //! helios::vec4 data type
        HELIOS_TYPE_VEC4 = 6,
        //! helios::int2 data type
        HELIOS_TYPE_INT2 = 7,
        //! helios::int3 data type
        HELIOS_TYPE_INT3 = 8,
        //! helios::int4 data type
        HELIOS_TYPE_INT4 = 9,
        //! std::string data type
        HELIOS_TYPE_STRING = 10,
        //! bool data type
        HELIOS_TYPE_BOOL = 11,
        //! unknown/uninitialized data type (used for registry queries)
        HELIOS_TYPE_UNKNOWN = 12,
    };

    //! Texture map data structure
    class Texture {
    public:
        //! Default constructor
        Texture() = default;

        //! Constructor - initialize with given texture file
        /**
         * \param[in] texture_file Path to texture file. Note that file paths can be absolute, or relative to the directory in which the program is being run.
         */
        explicit Texture(const char *texture_file);

        //! Get the name/path of the texture map file
        [[nodiscard]] std::string getTextureFile() const;

        //! Get the size of the texture in pixels (horizontal x vertical)
        [[nodiscard]] int2 getImageResolution() const;

        //! Check whether the texture has a transparency channel
        [[nodiscard]] bool hasTransparencyChannel() const;

        //! Get the data in the texture transparency channel (if it exists)
        [[nodiscard]] const std::vector<std::vector<bool>> *getTransparencyData() const;

        //! Computes the solid fraction of the texture transparency channel within a given UV polygon.
        /**
         * \param[in] uvs A vector of 2D UV coordinates defining the vertices of the polygon.
         * \return The fraction of the polygon that is considered solid, as a float between 0.0 and 1.0.
         */
        [[nodiscard]] float getSolidFraction(const std::vector<vec2> &uvs);

    private:
        std::string filename;
        bool hastransparencychannel{};
        std::vector<std::vector<bool>> transparencydata;
        int2 image_resolution;
        float solidfraction{};
        std::unordered_map<PixelUVKey, float, PixelUVKeyHash> solidFracCache;

        /**
         * \brief Computes the solid fraction of the texture transparency channel within a given UV polygon.
         *
         * \param[in] uvs A vector of 2D UV coordinates defining the vertices of the polygon.
         * \return The fraction of the polygon that is considered solid, as a float between 0.0 and 1.0.
         */
        [[nodiscard]] float computeSolidFraction(const std::vector<vec2> &uvs) const;
    };

    //! Material data structure
    /** \brief Structure to store surface rendering properties that can be shared across multiple primitives.
     *
     * Materials store visualization properties such as color and texture information. Multiple primitives can reference the same material
     * to reduce memory usage when many primitives share the same appearance properties.
     *
     * Each material is assigned a unique string label that users use to reference the material. Internally, materials also have a
     * numeric ID for efficient primitive storage.
     */
    struct Material {
        //! Unique identifier for this material (internal use)
        uint materialID;

        //! String label for this material (user-facing identifier)
        std::string label;

        //! Diffuse RGBA color of the material
        RGBAcolor color;

        //! Path to texture image file (empty string if no texture)
        std::string texture_file;

        //! Flag indicating whether texture color should be overridden with the color value
        /** If true, primitives will use the color value even when a texture is present */
        bool texture_color_overridden;

        //! Flag indicating one-sided (0) or two-sided (1) radiation absorption/emission
        /** Value of 1 (default) means primitive absorbs/emits from both faces.
            Value of 0 means one-sided (absorb/emit from front face only). */
        uint twosided_flag;

        //! Normal map or bump map image of the material (empty string if none)
        /** See Context::setMaterialNormalMap() and Context::setMaterialBumpMap(). The image's (u,v) mapping is the primitive's texture mapping. */
        std::string normal_map_file;

        //! Kind of image held in normal_map_file (NORMAL_MAP_NONE if there is none)
        NormalMapKind normal_map_kind = NORMAL_MAP_NONE;

        //! Strength of the normal or bump map
        /** For a tangent-space normal map, a factor on the tilt of the normals (1 keeps the map as authored); for a bump map, the displacement in texels of the full height range. */
        float normal_map_strength = 1.f;

        //! Whether the normal map uses the DirectX convention, with green pointing down the image (tangent-space normal maps only)
        bool normal_map_flip_green = false;

        //! Reference count - number of primitives currently using this material
        /** Used for efficient copy-on-write material sharing */
        mutable uint reference_count;

        //! Material primitive data storage - type registry
        std::map<std::string, HeliosDataType> material_data_types;
        //! Material primitive data storage - integer data
        std::map<std::string, std::vector<int>> material_data_int;
        //! Material primitive data storage - unsigned integer data
        std::map<std::string, std::vector<uint>> material_data_uint;
        //! Material primitive data storage - float data
        std::map<std::string, std::vector<float>> material_data_float;
        //! Material primitive data storage - double data
        std::map<std::string, std::vector<double>> material_data_double;
        //! Material primitive data storage - vec2 data
        std::map<std::string, std::vector<vec2>> material_data_vec2;
        //! Material primitive data storage - vec3 data
        std::map<std::string, std::vector<vec3>> material_data_vec3;
        //! Material primitive data storage - vec4 data
        std::map<std::string, std::vector<vec4>> material_data_vec4;
        //! Material primitive data storage - int2 data
        std::map<std::string, std::vector<int2>> material_data_int2;
        //! Material primitive data storage - int3 data
        std::map<std::string, std::vector<int3>> material_data_int3;
        //! Material primitive data storage - int4 data
        std::map<std::string, std::vector<int4>> material_data_int4;
        //! Material primitive data storage - string data
        std::map<std::string, std::vector<std::string>> material_data_string;
        //! Material primitive data storage - bool data
        std::map<std::string, std::vector<bool>> material_data_bool;

        //! Default constructor
        Material() : materialID(0), label(""), color(make_RGBAcolor(0, 0, 0, 1)), texture_file(""), texture_color_overridden(false), twosided_flag(1), reference_count(0) {
        }

        //! Constructor with parameters
        Material(uint ID, const std::string &lbl, const RGBAcolor &c, const std::string &tex, bool override, uint twosided = 1) :
            materialID(ID), label(lbl), color(c), texture_file(tex), texture_color_overridden(override), twosided_flag(twosided), reference_count(0) {
        }

        //-------- Material Data Methods ---------- //

        //! Add scalar data value associated with this material
        /**
         * \tparam T Material data type
         * \param[in] label Name/label associated with data
         * \param[in] data Material data value (scalar)
         */
        template<typename T>
        void setMaterialData(const char *label, const T &data) {
            static_assert(std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, vec2> || std::is_same_v<T, vec3> || std::is_same_v<T, vec4> || std::is_same_v<T, int2> ||
                                  std::is_same_v<T, int3> || std::is_same_v<T, int4> || std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>,
                          "Material::setMaterialData() was called with an unsupported type.");

            if constexpr (std::is_same_v<T, int>) {
                material_data_int[label] = {data};
                material_data_types[label] = HELIOS_TYPE_INT;
            } else if constexpr (std::is_same_v<T, uint>) {
                material_data_uint[label] = {data};
                material_data_types[label] = HELIOS_TYPE_UINT;
            } else if constexpr (std::is_same_v<T, float>) {
                material_data_float[label] = {data};
                material_data_types[label] = HELIOS_TYPE_FLOAT;
            } else if constexpr (std::is_same_v<T, double>) {
                material_data_double[label] = {data};
                material_data_types[label] = HELIOS_TYPE_DOUBLE;
            } else if constexpr (std::is_same_v<T, vec2>) {
                material_data_vec2[label] = {data};
                material_data_types[label] = HELIOS_TYPE_VEC2;
            } else if constexpr (std::is_same_v<T, vec3>) {
                material_data_vec3[label] = {data};
                material_data_types[label] = HELIOS_TYPE_VEC3;
            } else if constexpr (std::is_same_v<T, vec4>) {
                material_data_vec4[label] = {data};
                material_data_types[label] = HELIOS_TYPE_VEC4;
            } else if constexpr (std::is_same_v<T, int2>) {
                material_data_int2[label] = {data};
                material_data_types[label] = HELIOS_TYPE_INT2;
            } else if constexpr (std::is_same_v<T, int3>) {
                material_data_int3[label] = {data};
                material_data_types[label] = HELIOS_TYPE_INT3;
            } else if constexpr (std::is_same_v<T, int4>) {
                material_data_int4[label] = {data};
                material_data_types[label] = HELIOS_TYPE_INT4;
            } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                material_data_string[label] = {data};
                material_data_types[label] = HELIOS_TYPE_STRING;
            }
        }

        //! Add vector data associated with this material
        /**
         * \tparam T Material data type
         * \param[in] label Name/label associated with data
         * \param[in] data Material data (vector)
         */
        template<typename T>
        void setMaterialData(const char *label, const std::vector<T> &data) {
            static_assert(std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, vec2> || std::is_same_v<T, vec3> || std::is_same_v<T, vec4> || std::is_same_v<T, int2> ||
                                  std::is_same_v<T, int3> || std::is_same_v<T, int4> || std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>,
                          "Material::setMaterialData() was called with an unsupported type.");

            if constexpr (std::is_same_v<T, int>) {
                material_data_int[label] = data;
                material_data_types[label] = HELIOS_TYPE_INT;
            } else if constexpr (std::is_same_v<T, uint>) {
                material_data_uint[label] = data;
                material_data_types[label] = HELIOS_TYPE_UINT;
            } else if constexpr (std::is_same_v<T, float>) {
                material_data_float[label] = data;
                material_data_types[label] = HELIOS_TYPE_FLOAT;
            } else if constexpr (std::is_same_v<T, double>) {
                material_data_double[label] = data;
                material_data_types[label] = HELIOS_TYPE_DOUBLE;
            } else if constexpr (std::is_same_v<T, vec2>) {
                material_data_vec2[label] = data;
                material_data_types[label] = HELIOS_TYPE_VEC2;
            } else if constexpr (std::is_same_v<T, vec3>) {
                material_data_vec3[label] = data;
                material_data_types[label] = HELIOS_TYPE_VEC3;
            } else if constexpr (std::is_same_v<T, vec4>) {
                material_data_vec4[label] = data;
                material_data_types[label] = HELIOS_TYPE_VEC4;
            } else if constexpr (std::is_same_v<T, int2>) {
                material_data_int2[label] = data;
                material_data_types[label] = HELIOS_TYPE_INT2;
            } else if constexpr (std::is_same_v<T, int3>) {
                material_data_int3[label] = data;
                material_data_types[label] = HELIOS_TYPE_INT3;
            } else if constexpr (std::is_same_v<T, int4>) {
                material_data_int4[label] = data;
                material_data_types[label] = HELIOS_TYPE_INT4;
            } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                material_data_string[label] = data;
                material_data_types[label] = HELIOS_TYPE_STRING;
            }
        }

        //! Get scalar data associated with this material
        /**
         * \tparam T Material data type
         * \param[in] label Name/label associated with data
         * \param[out] data Material data structure
         */
        template<typename T>
        void getMaterialData(const char *label, T &data) const {
            if (!doesMaterialDataExist(label)) {
                helios_runtime_error("ERROR (Material::getMaterialData): Material data " + std::string(label) + " does not exist for material " + std::to_string(materialID));
            }
            static_assert(std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, vec2> || std::is_same_v<T, vec3> || std::is_same_v<T, vec4> || std::is_same_v<T, int2> ||
                                  std::is_same_v<T, int3> || std::is_same_v<T, int4> || std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>,
                          "Material::getMaterialData() was called with an unsupported type.");

            HeliosDataType type = material_data_types.at(label);

            if constexpr (std::is_same_v<T, int>) {
                if (type == HELIOS_TYPE_INT) {
                    data = material_data_int.at(label).front();
                } else {
                    helios_runtime_error("ERROR (Material::getMaterialData): Attempted to get data for type int, but data " + std::string(label) + " for material " + std::to_string(materialID) + " does not have type int.");
                }
            } else if constexpr (std::is_same_v<T, uint>) {
                if (type == HELIOS_TYPE_UINT) {
                    data = material_data_uint.at(label).front();
                } else {
                    helios_runtime_error("ERROR (Material::getMaterialData): Attempted to get data for type uint, but data " + std::string(label) + " for material " + std::to_string(materialID) + " does not have type uint.");
                }
            } else if constexpr (std::is_same_v<T, float>) {
                if (type == HELIOS_TYPE_FLOAT) {
                    data = material_data_float.at(label).front();
                } else {
                    helios_runtime_error("ERROR (Material::getMaterialData): Attempted to get data for type float, but data " + std::string(label) + " for material " + std::to_string(materialID) + " does not have type float.");
                }
            } else if constexpr (std::is_same_v<T, double>) {
                if (type == HELIOS_TYPE_DOUBLE) {
                    data = material_data_double.at(label).front();
                } else {
                    helios_runtime_error("ERROR (Material::getMaterialData): Attempted to get data for type double, but data " + std::string(label) + " for material " + std::to_string(materialID) + " does not have type double.");
                }
            } else if constexpr (std::is_same_v<T, vec2>) {
                if (type == HELIOS_TYPE_VEC2) {
                    data = material_data_vec2.at(label).front();
                } else {
                    helios_runtime_error("ERROR (Material::getMaterialData): Attempted to get data for type vec2, but data " + std::string(label) + " for material " + std::to_string(materialID) + " does not have type vec2.");
                }
            } else if constexpr (std::is_same_v<T, vec3>) {
                if (type == HELIOS_TYPE_VEC3) {
                    data = material_data_vec3.at(label).front();
                } else {
                    helios_runtime_error("ERROR (Material::getMaterialData): Attempted to get data for type vec3, but data " + std::string(label) + " for material " + std::to_string(materialID) + " does not have type vec3.");
                }
            } else if constexpr (std::is_same_v<T, vec4>) {
                if (type == HELIOS_TYPE_VEC4) {
                    data = material_data_vec4.at(label).front();
                } else {
                    helios_runtime_error("ERROR (Material::getMaterialData): Attempted to get data for type vec4, but data " + std::string(label) + " for material " + std::to_string(materialID) + " does not have type vec4.");
                }
            } else if constexpr (std::is_same_v<T, int2>) {
                if (type == HELIOS_TYPE_INT2) {
                    data = material_data_int2.at(label).front();
                } else {
                    helios_runtime_error("ERROR (Material::getMaterialData): Attempted to get data for type int2, but data " + std::string(label) + " for material " + std::to_string(materialID) + " does not have type int2.");
                }
            } else if constexpr (std::is_same_v<T, int3>) {
                if (type == HELIOS_TYPE_INT3) {
                    data = material_data_int3.at(label).front();
                } else {
                    helios_runtime_error("ERROR (Material::getMaterialData): Attempted to get data for type int3, but data " + std::string(label) + " for material " + std::to_string(materialID) + " does not have type int3.");
                }
            } else if constexpr (std::is_same_v<T, int4>) {
                if (type == HELIOS_TYPE_INT4) {
                    data = material_data_int4.at(label).front();
                } else {
                    helios_runtime_error("ERROR (Material::getMaterialData): Attempted to get data for type int4, but data " + std::string(label) + " for material " + std::to_string(materialID) + " does not have type int4.");
                }
            } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                if (type == HELIOS_TYPE_STRING) {
                    data = material_data_string.at(label).front();
                } else {
                    helios_runtime_error("ERROR (Material::getMaterialData): Attempted to get data for type string, but data " + std::string(label) + " for material " + std::to_string(materialID) + " does not have type string.");
                }
            }
        }

        //! Get vector data associated with this material
        /**
         * \tparam T Material data type
         * \param[in] label Name/label associated with data
         * \param[out] data Material data structure
         */
        template<typename T>
        void getMaterialData(const char *label, std::vector<T> &data) const {
            if (!doesMaterialDataExist(label)) {
                helios_runtime_error("ERROR (Material::getMaterialData): Material data " + std::string(label) + " does not exist for material " + std::to_string(materialID));
            }
            static_assert(std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, vec2> || std::is_same_v<T, vec3> || std::is_same_v<T, vec4> || std::is_same_v<T, int2> ||
                                  std::is_same_v<T, int3> || std::is_same_v<T, int4> || std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>,
                          "Material::getMaterialData() was called with an unsupported type.");

            HeliosDataType type = material_data_types.at(label);

            if constexpr (std::is_same_v<T, int>) {
                if (type == HELIOS_TYPE_INT) {
                    data = material_data_int.at(label);
                } else {
                    helios_runtime_error("ERROR (Material::getMaterialData): Attempted to get data for type int, but data " + std::string(label) + " for material " + std::to_string(materialID) + " does not have type int.");
                }
            } else if constexpr (std::is_same_v<T, uint>) {
                if (type == HELIOS_TYPE_UINT) {
                    data = material_data_uint.at(label);
                } else {
                    helios_runtime_error("ERROR (Material::getMaterialData): Attempted to get data for type uint, but data " + std::string(label) + " for material " + std::to_string(materialID) + " does not have type uint.");
                }
            } else if constexpr (std::is_same_v<T, float>) {
                if (type == HELIOS_TYPE_FLOAT) {
                    data = material_data_float.at(label);
                } else {
                    helios_runtime_error("ERROR (Material::getMaterialData): Attempted to get data for type float, but data " + std::string(label) + " for material " + std::to_string(materialID) + " does not have type float.");
                }
            } else if constexpr (std::is_same_v<T, double>) {
                if (type == HELIOS_TYPE_DOUBLE) {
                    data = material_data_double.at(label);
                } else {
                    helios_runtime_error("ERROR (Material::getMaterialData): Attempted to get data for type double, but data " + std::string(label) + " for material " + std::to_string(materialID) + " does not have type double.");
                }
            } else if constexpr (std::is_same_v<T, vec2>) {
                if (type == HELIOS_TYPE_VEC2) {
                    data = material_data_vec2.at(label);
                } else {
                    helios_runtime_error("ERROR (Material::getMaterialData): Attempted to get data for type vec2, but data " + std::string(label) + " for material " + std::to_string(materialID) + " does not have type vec2.");
                }
            } else if constexpr (std::is_same_v<T, vec3>) {
                if (type == HELIOS_TYPE_VEC3) {
                    data = material_data_vec3.at(label);
                } else {
                    helios_runtime_error("ERROR (Material::getMaterialData): Attempted to get data for type vec3, but data " + std::string(label) + " for material " + std::to_string(materialID) + " does not have type vec3.");
                }
            } else if constexpr (std::is_same_v<T, vec4>) {
                if (type == HELIOS_TYPE_VEC4) {
                    data = material_data_vec4.at(label);
                } else {
                    helios_runtime_error("ERROR (Material::getMaterialData): Attempted to get data for type vec4, but data " + std::string(label) + " for material " + std::to_string(materialID) + " does not have type vec4.");
                }
            } else if constexpr (std::is_same_v<T, int2>) {
                if (type == HELIOS_TYPE_INT2) {
                    data = material_data_int2.at(label);
                } else {
                    helios_runtime_error("ERROR (Material::getMaterialData): Attempted to get data for type int2, but data " + std::string(label) + " for material " + std::to_string(materialID) + " does not have type int2.");
                }
            } else if constexpr (std::is_same_v<T, int3>) {
                if (type == HELIOS_TYPE_INT3) {
                    data = material_data_int3.at(label);
                } else {
                    helios_runtime_error("ERROR (Material::getMaterialData): Attempted to get data for type int3, but data " + std::string(label) + " for material " + std::to_string(materialID) + " does not have type int3.");
                }
            } else if constexpr (std::is_same_v<T, int4>) {
                if (type == HELIOS_TYPE_INT4) {
                    data = material_data_int4.at(label);
                } else {
                    helios_runtime_error("ERROR (Material::getMaterialData): Attempted to get data for type int4, but data " + std::string(label) + " for material " + std::to_string(materialID) + " does not have type int4.");
                }
            } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                if (type == HELIOS_TYPE_STRING) {
                    data = material_data_string.at(label);
                } else {
                    helios_runtime_error("ERROR (Material::getMaterialData): Attempted to get data for type string, but data " + std::string(label) + " for material " + std::to_string(materialID) + " does not have type string.");
                }
            }
        }

        //! Check if material data 'label' exists
        /**
         * \param[in] label Name/label associated with data
         * \return True if data exists, false otherwise
         */
        bool doesMaterialDataExist(const char *label) const {
            return material_data_types.find(label) != material_data_types.end();
        }

        //! Get the Helios data type of material data
        /**
         * \param[in] label Name/label associated with data
         * \return Helios data type of material data
         * \sa HeliosDataType
         */
        HeliosDataType getMaterialDataType(const char *label) const {
            if (!doesMaterialDataExist(label)) {
                helios_runtime_error("ERROR (Material::getMaterialDataType): Material data " + std::string(label) + " does not exist for material " + std::to_string(materialID));
            }
            return material_data_types.at(label);
        }

        //! Get the size/length of material data
        /**
         * \param[in] label Name/label associated with data
         * \return Size/length of material data array
         */
        uint getMaterialDataSize(const char *label) const {
            if (!doesMaterialDataExist(label)) {
                helios_runtime_error("ERROR (Material::getMaterialDataSize): Material data " + std::string(label) + " does not exist for material " + std::to_string(materialID));
            }
            HeliosDataType type = material_data_types.at(label);
            if (type == HELIOS_TYPE_INT) {
                return material_data_int.at(label).size();
            } else if (type == HELIOS_TYPE_UINT) {
                return material_data_uint.at(label).size();
            } else if (type == HELIOS_TYPE_FLOAT) {
                return material_data_float.at(label).size();
            } else if (type == HELIOS_TYPE_DOUBLE) {
                return material_data_double.at(label).size();
            } else if (type == HELIOS_TYPE_VEC2) {
                return material_data_vec2.at(label).size();
            } else if (type == HELIOS_TYPE_VEC3) {
                return material_data_vec3.at(label).size();
            } else if (type == HELIOS_TYPE_VEC4) {
                return material_data_vec4.at(label).size();
            } else if (type == HELIOS_TYPE_INT2) {
                return material_data_int2.at(label).size();
            } else if (type == HELIOS_TYPE_INT3) {
                return material_data_int3.at(label).size();
            } else if (type == HELIOS_TYPE_INT4) {
                return material_data_int4.at(label).size();
            } else if (type == HELIOS_TYPE_STRING) {
                return material_data_string.at(label).size();
            }
            return 0;
        }

        //! Clear the material data for this material
        /**
         * \param[in] label Name/label associated with data
         */
        void clearMaterialData(const char *label) {
            if (!doesMaterialDataExist(label)) {
                helios_runtime_error("ERROR (Material::clearMaterialData): Material data " + std::string(label) + " does not exist for material " + std::to_string(materialID));
            }
            HeliosDataType type = material_data_types.at(label);
            if (type == HELIOS_TYPE_INT) {
                material_data_int.erase(label);
            } else if (type == HELIOS_TYPE_UINT) {
                material_data_uint.erase(label);
            } else if (type == HELIOS_TYPE_FLOAT) {
                material_data_float.erase(label);
            } else if (type == HELIOS_TYPE_DOUBLE) {
                material_data_double.erase(label);
            } else if (type == HELIOS_TYPE_VEC2) {
                material_data_vec2.erase(label);
            } else if (type == HELIOS_TYPE_VEC3) {
                material_data_vec3.erase(label);
            } else if (type == HELIOS_TYPE_VEC4) {
                material_data_vec4.erase(label);
            } else if (type == HELIOS_TYPE_INT2) {
                material_data_int2.erase(label);
            } else if (type == HELIOS_TYPE_INT3) {
                material_data_int3.erase(label);
            } else if (type == HELIOS_TYPE_INT4) {
                material_data_int4.erase(label);
            } else if (type == HELIOS_TYPE_STRING) {
                material_data_string.erase(label);
            }
            material_data_types.erase(label);
        }

        //! Return labels for all material data for this particular material
        std::vector<std::string> listMaterialData() const {
            std::vector<std::string> data_labels;
            data_labels.reserve(material_data_types.size());
            for (const auto &data: material_data_types) {
                data_labels.push_back(data.first);
            }
            return data_labels;
        }
    };

    //! One class of a spectral palette: the optical spectra of a surface wherever its class map holds this class
    /**
     * A spectral texture gives a primitive spatially varying optical properties. A class map (a single-channel image laid over the primitive like its texture) holds a class at each texel, and a spectral palette lists the spectra of each class. See
     * \ref Context::setPrimitiveSpectralTexture().
     */
    struct SpectralTextureClass {
        //! Label of the global data (a std::vector<helios::vec2> of wavelength in nm and value) giving the reflectivity spectrum, as for the primitive data "reflectivity_spectrum"
        std::string reflectivity_spectrum;
        //! Label of the global data giving the transmissivity spectrum, as for the primitive data "transmissivity_spectrum". Empty for a class that transmits nothing.
        std::string transmissivity_spectrum;
        //! Free text recording where the spectra came from (for example "measured" or "assumed"). It is stored and written to XML but not otherwise used.
        std::string provenance;

        //! Two classes are equal when their spectrum labels and provenance are all equal
        bool operator==(const SpectralTextureClass &other) const {
            return reflectivity_spectrum == other.reflectivity_spectrum && transmissivity_spectrum == other.transmissivity_spectrum && provenance == other.provenance;
        }
        //! Two classes differ when any of their spectrum labels or their provenance differ
        bool operator!=(const SpectralTextureClass &other) const {
            return !(*this == other);
        }
    };

    //! \brief Structure for Global Data Entities
    struct GlobalData {

        //! \brief Integer data
        std::vector<int> global_data_int;
        //! \brief Unsigned integer data
        std::vector<uint> global_data_uint;
        //! \brief Float data
        std::vector<float> global_data_float;
        //! \brief Double data
        std::vector<double> global_data_double;
        //! \brief vec2 data
        std::vector<vec2> global_data_vec2;
        //! \brief vec3 data
        std::vector<vec3> global_data_vec3;
        //! \brief vec4 data
        std::vector<vec4> global_data_vec4;
        //! \brief int2 data
        std::vector<int2> global_data_int2;
        //! \brief int3 data
        std::vector<int3> global_data_int3;
        //! \brief int4 data
        std::vector<int4> global_data_int4;
        //! \brief String data
        std::vector<std::string> global_data_string;
        //! \brief Boolean data
        std::vector<bool> global_data_bool;

        //! \brief Size of the data
        size_t size;
        //! \brief Type of the data
        HeliosDataType type;
        //! \brief Version number for change detection (see Context::getGlobalDataVersion())
        uint64_t version = 0;
    };

    //--------------------- GEOMETRIC PRIMITIVES -----------------------------------//


    //---------- COMPOUND OBJECTS ----------------//

    /// Type of compound object
    enum ObjectType {
        //! Tile
        OBJECT_TYPE_TILE = 0,
        //! Sphere
        OBJECT_TYPE_SPHERE = 1,
        //! Tube
        OBJECT_TYPE_TUBE = 2,
        //! Box
        OBJECT_TYPE_BOX = 3,
        //! Disk
        OBJECT_TYPE_DISK = 4,
        //! Triangular Mesh
        OBJECT_TYPE_POLYMESH = 5,
        //! Cone/tapered cylinder
        OBJECT_TYPE_CONE = 6,
        //! Tile with adaptive (quadtree) sub-patch resolution
        OBJECT_TYPE_ADAPTIVE_TILE = 7,
        //! Not assigned to an object
        OBJECT_TYPE_NONE = -1
    };

    //! Provenance of the vertex normals stored on a \ref helios::Polymesh "Polymesh" object
    /**
     * A mesh loaded from a file that supplied normals reports \ref helios::NORMAL_SOURCE_AUTHORED. A file loader that finds no normals in the file generates them from the mesh connectivity and reports
     * \ref helios::NORMAL_SOURCE_COMPUTED, so that a curved surface does not shade faceted merely because its exporter omitted them. \ref helios::NORMAL_SOURCE_NONE therefore arises only for a mesh
     * assembled programmatically through \ref helios::Context::setPolymeshObjectTopology() without normals; consumers should fall back to the face normal in that case (see \ref helios::Polymesh::getVertexNormals()),
     * and can generate them with \ref helios::Polymesh::computeVertexNormals().
     */
    enum VertexNormalSource {
        //! No vertex normals are stored. Consumers should fall back to the face normal.
        NORMAL_SOURCE_NONE = 0,
        //! Vertex normals were authored in the source file (e.g. OBJ 'vn' records, or PLY nx,ny,nz vertex properties).
        NORMAL_SOURCE_AUTHORED = 1,
        //! Vertex normals were generated by \ref helios::Polymesh::computeVertexNormals().
        NORMAL_SOURCE_COMPUTED = 2
    };

    //! Granularity at which coincident vertices of a compound object are treated as the same shared vertex
    /**
     * A consumer that averages a per-face quantity onto the mesh vertices needs to know which faces meet at a vertex. For a swept or revolved surface the answer is not unique: a tube's facets are coarse
     * around the circumference, where the tessellation under-resolves the true curve, but fine along the axis, where consecutive nodes resolve genuine variation. Welding both ways therefore smooths away
     * detail that the tessellation actually captured, while welding only around the cross-section removes the faceting without touching the axial direction.
     *
     * Object types with no distinguished axis - a \ref helios::Polymesh "Polymesh", a \ref helios::Tile "Tile" - have only one sensible answer, and report the same topology for either mode.
     */
    enum VertexWeldMode {
        //! Treat every coincident vertex of the object as one shared vertex.
        WELD_FULL = 0,
        //! Weld only within a cross-section, leaving vertices at the same cross-sectional position on different segments distinct. Identical to \ref WELD_FULL for object types with no distinguished axis.
        WELD_CROSS_SECTION_ONLY = 1
    };

    class CompoundObject {
    public:
        //! Destructor
        /**
         * Declare as pure virtual to force this as an abstract base class (can not be directly instantiated)
         */
        virtual ~CompoundObject() = 0;

        //! Get the unique identifier for the object
        [[nodiscard]] uint getObjectID() const;

        //! Get an enumeration specifying the type of the object
        [[nodiscard]] helios::ObjectType getObjectType() const;

        //! Return the number of primitives contained in the object
        [[nodiscard]] uint getPrimitiveCount() const;

        //! Get the UUIDs for all primitives contained in the object
        [[nodiscard]] std::vector<uint> getPrimitiveUUIDs() const;

        //! Check whether a primitive is a member of the object based on its UUID
        [[nodiscard]] bool doesObjectContainPrimitive(uint UUID);

        //! Calculate the Cartesian (x,y,z) point of the center of a bounding box for the Compound Object
        [[nodiscard]] helios::vec3 getObjectCenter() const;

        //! Calculate the total one-sided surface area of the Compound Object
        [[nodiscard]] float getArea() const;

        //! Method to set the diffuse color for all primitives in the Compound Object
        /**
         * \param[in] color New color of primitives
         */
        void setColor(const helios::RGBcolor &color);

        //! Method to set the diffuse color (with transparency) for all primitives in the Compound Object
        /**
         * \param[in] color New color of primitives
         */
        void setColor(const helios::RGBAcolor &color);

        //! Override the color in the texture map for all primitives in the Compound Object, in which case the primitives will be colored by the constant RGB color, but will apply the transparency channel in the texture to determine its shape
        void overrideTextureColor();

        //! For all primitives in the Compound Object, use the texture map to color the primitives rather than the constant RGB color. This is method reverses a previous call to overrideTextureColor(). Note that using the texture color is the default
        //! behavior.
        void useTextureColor();

        //! Method to check whether this object has texture data
        [[nodiscard]] bool hasTexture() const;

        //! Method to return the texture map file of an Object
        /**
         * \return Texture file of the object's first primitive, which is empty if it has no texture or the object has no primitives. The primitives of an object can have different textures, as with a polymesh leaf textured differently on each side.
         */
        [[nodiscard]] std::string getTextureFile() const;

        //! Method to translate/shift a Compound Object
        /**
         * \param[in] shift Distance to translate in (x,y,z) directions.
         */
        void translate(const helios::vec3 &shift);

        //! Method to rotate a Compound Object about the x-, y-, or z-axis
        /**
         * \param[in] rotation_radians Rotation angle in radians.
         * \param[in] rotation_axis_xyz_string Axis about which to rotate (must be one of x, y, z )
         */
        void rotate(float rotation_radians, const char *rotation_axis_xyz_string);

        //! Method to rotate a Compound Object about an arbitrary axis passing through the origin
        /**
         * \param[in] rotation_radians Rotation angle in radians.
         * \param[in] rotation_axis_vector Vector describing axis about which to rotate.
         */
        void rotate(float rotation_radians, const helios::vec3 &rotation_axis_vector);

        //! Method to rotate a Compound Object about an arbitrary line (not necessarily passing through the origin)
        /**
         * \param[in] rotation_radians Rotation angle in radians.
         * \param[in] origin Cartesian coordinate of the base/origin of rotation axis.
         * \param[in] rotation_axis_vector Vector describing axis about which to rotate.
         */
        void rotate(float rotation_radians, const helios::vec3 &origin, const helios::vec3 &rotation_axis_vector);

        //! Method to scale a compound object in the x-, y- and z-directions
        /**
         * \param[in] scale Scaling factor to apply in the x-, y- and z-directions
         */
        void scale(const helios::vec3 &scale);

        //! Method to scale a compound object in the x-, y- and z-directions
        /**
         * \param[in] scale Scaling factor to apply in the x-, y- and z-directions
         */
        void scaleAboutCenter(const helios::vec3 &scale);

        //! Method to scale a compound object in the x-, y- and z-directions
        /**
         * \param[in] scale Scaling factor to apply in the x-, y- and z-directions
         * \param[in] point Cartesian coordinate of the point about which to scale
         */
        void scaleAboutPoint(const helios::vec3 &scale, const helios::vec3 &point);

        //! Method to return the Affine transformation matrix of a Compound Object
        /**
         * \param[out] T 1D vector corresponding to Compound Object transformation matrix
         */
        void getTransformationMatrix(float (&T)[16]) const;

        //! Method to set the Affine transformation matrix of a Compound Object
        /**
         * \param[in] T 1D vector corresponding to Compound Object transformation matrix
         */
        void setTransformationMatrix(float (&T)[16]);

        //! Method to set the UUIDs of object child primitives
        /**
         * \param[in] UUIDs Set of UUIDs corresponding to child primitives of object
         */
        void setPrimitiveUUIDs(const std::vector<uint> &UUIDs);

        //! Delete a single child member of the object
        /**
         * \param[in] UUID Universally unique identifier of primitive member
         */
        void deleteChildPrimitive(uint UUID);

        //! Delete multiple child member of the object based on a vector of UUIDs
        /**
         * \param[in] UUIDs Vector of universally unique identifiers for primitive members
         */
        void deleteChildPrimitive(const std::vector<uint> &UUIDs);

        //! Method to query whether all object primitives are intact
        /**
         * \return False if any primitives have been deleted from the object since creation; True otherwise.
         */
        [[nodiscard]] bool arePrimitivesComplete() const;

        //! Method to query whether the object's individual member primitives may be transformed independently
        /**
         * Most compound object types are defined by a shape that individual primitive transformations would destroy: a tile would no longer be planar, a tube no longer coherent. Their member primitives are
         * therefore locked, and the object-level transformation methods must be used instead. A \ref helios::Polymesh "Polymesh" has no such shape constraint - an arbitrary set of facets remains a valid
         * mesh however its vertices move - so its members can be transformed individually to deform the mesh.
         * \return True if member primitives may be transformed individually, false if only object-level transformations are permitted.
         */
        [[nodiscard]] virtual bool isDeformable() const {
            return false;
        }

        //! Method to query whether the object's surface has an analytically-defined normal at every point
        /**
         * A sphere, tube or cone is a tessellation of a smooth curved surface whose true normal is known in closed form, so the normal can be evaluated exactly at any point on that surface rather than being
         * inferred from the mesh. Object types whose faces are genuinely flat - a tile, a box, a disk - gain nothing from this, because the face normal is already the correct normal everywhere on the face.
         * \return True if \ref getPrimitiveVertexNormals() returns normals for this object's primitives, false if it returns an empty vector.
         */
        [[nodiscard]] virtual bool hasAnalyticVertexNormals() const {
            return false;
        }

        //! Get the analytic surface normals at each vertex of a member primitive
        /**
         * Normals are evaluated from the shape's own definition at each vertex position, and are returned in the same order as the vertices given by \ref helios::Context::getPrimitiveVertices(). Because they
         * are a function of position rather than of the order in which the object's primitives were created, they remain correct after the object has been transformed or its geometry modified.
         * \param[in] UUID Universally unique identifier of a primitive belonging to this object.
         * \return Vector of unit vertex normals, one per vertex of the primitive. Empty if the object type has no analytic normals, or if the normal is undefined for this primitive.
         */
        [[nodiscard]] virtual std::vector<helios::vec3> getPrimitiveVertexNormals(uint UUID) const {
            return {};
        }

        //! Get the analytic surface normals for many member primitives at once
        /**
         * Equivalent to calling \ref getPrimitiveVertexNormals(uint UUID) const for each UUID in turn, except that any per-object quantity needed to evaluate the normals is prepared once for the whole batch instead of
         * once per primitive. Prefer this overload when shading an entire object, because for a tube the per-object preparation is proportional to the number of nodes.
         * \param[in] UUIDs Universally unique identifiers of primitives belonging to this object.
         * \return Vector parallel to \p UUIDs, each entry holding one unit normal per vertex of the corresponding primitive.
         */
        [[nodiscard]] virtual std::vector<std::vector<helios::vec3>> getPrimitiveVertexNormals(const std::vector<uint> &UUIDs) const;

        //! Method to query whether the object exposes which of its member primitives meet at each mesh vertex
        /**
         * A consumer that averages a per-face quantity onto the mesh vertices - to reconstruct a smoothly varying field across a tessellation that under-resolves it - needs to identify the vertices two
         * adjacent faces have in common. That identity is available for a tessellated curved surface, whose vertices lie on a known lattice, and for a mesh that retained the index buffer of the file it was
         * loaded from. It is not available for an object assembled from unrelated primitives, whose facets need not meet at all.
         * \return True if \ref getPrimitiveSharedVertexIndices() returns indices for this object's primitives, false if it returns an empty vector.
         */
        [[nodiscard]] virtual bool hasSharedVertexTopology() const {
            return false;
        }

        //! Get the number of distinct shared vertices in the object's mesh
        /**
         * \param[in] weld_mode Granularity at which coincident vertices are treated as the same shared vertex.
         * \return Number of shared vertices, which is one greater than the largest index \ref getPrimitiveSharedVertexIndices() can return. Zero if the object exposes no topology.
         */
        [[nodiscard]] virtual size_t getSharedVertexCount(helios::VertexWeldMode weld_mode) const {
            return 0;
        }

        //! Get the shared mesh vertex that each vertex of a member primitive belongs to
        /**
         * Indices are returned in the same order as the vertices given by \ref helios::Context::getPrimitiveVertices(), so index \a k identifies the shared vertex at that primitive's \a k-th corner. Two
         * primitives that meet at a corner report the same index there, which is what lets a consumer accumulate a per-face quantity onto the vertices they have in common.
         * \param[in] UUID Universally unique identifier of a primitive belonging to this object.
         * \param[in] weld_mode Granularity at which coincident vertices are treated as the same shared vertex.
         * \return Vector of shared vertex indices, one per vertex of the primitive, each less than \ref getSharedVertexCount(). Empty if the object exposes no topology, or if the vertices of this primitive
         * cannot be located on the object's mesh.
         */
        [[nodiscard]] virtual std::vector<int> getPrimitiveSharedVertexIndices(uint UUID, helios::VertexWeldMode weld_mode) const {
            return {};
        }

        //! Get the shared mesh vertices for many member primitives at once
        /**
         * Equivalent to calling \ref getPrimitiveSharedVertexIndices(uint, helios::VertexWeldMode) const for each UUID in turn, except that any per-object quantity needed to locate the vertices is prepared
         * once for the whole batch instead of once per primitive. Prefer this overload when walking an entire object, because for a tube the per-object preparation is proportional to the number of nodes.
         * \param[in] UUIDs Universally unique identifiers of primitives belonging to this object.
         * \param[in] weld_mode Granularity at which coincident vertices are treated as the same shared vertex.
         * \return Vector parallel to \p UUIDs, each entry holding one shared vertex index per vertex of the corresponding primitive.
         */
        [[nodiscard]] virtual std::vector<std::vector<int>> getPrimitiveSharedVertexIndices(const std::vector<uint> &UUIDs, helios::VertexWeldMode weld_mode) const;

        //-------- Object Data Methods ---------- //

        //! Add data value associated with a compound object
        /**
         * \tparam T Object data type
         * \param[in] label Name/label associated with data
         * \param[in] data Primitive data value (scalar)
         */
        template<typename T>
        void setObjectData(const char *label, const T &data) {

            static_assert(std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, vec2> || std::is_same_v<T, vec3> || std::is_same_v<T, vec4> || std::is_same_v<T, int2> ||
                                  std::is_same_v<T, int3> || std::is_same_v<T, int4> || std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>,
                          "CompoundObject::setObjectData() was called with an unsupported type.");

            if constexpr (std::is_same_v<T, int>) {
                object_data_int[label] = {data};
                object_data_types[label] = HELIOS_TYPE_INT;
            } else if constexpr (std::is_same_v<T, uint>) {
                object_data_uint[label] = {data};
                object_data_types[label] = HELIOS_TYPE_UINT;
            } else if constexpr (std::is_same_v<T, float>) {
                object_data_float[label] = {data};
                object_data_types[label] = HELIOS_TYPE_FLOAT;
            } else if constexpr (std::is_same_v<T, double>) {
                object_data_double[label] = {data};
                object_data_types[label] = HELIOS_TYPE_DOUBLE;
            } else if constexpr (std::is_same_v<T, vec2>) {
                object_data_vec2[label] = {data};
                object_data_types[label] = HELIOS_TYPE_VEC2;
            } else if constexpr (std::is_same_v<T, vec3>) {
                object_data_vec3[label] = {data};
                object_data_types[label] = HELIOS_TYPE_VEC3;
            } else if constexpr (std::is_same_v<T, vec4>) {
                object_data_vec4[label] = {data};
                object_data_types[label] = HELIOS_TYPE_VEC4;
            } else if constexpr (std::is_same_v<T, int2>) {
                object_data_int2[label] = {data};
                object_data_types[label] = HELIOS_TYPE_INT2;
            } else if constexpr (std::is_same_v<T, int3>) {
                object_data_int3[label] = {data};
                object_data_types[label] = HELIOS_TYPE_INT3;
            } else if constexpr (std::is_same_v<T, int4>) {
                object_data_int4[label] = {data};
                object_data_types[label] = HELIOS_TYPE_INT4;
            } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                object_data_string[label] = {data};
                object_data_types[label] = HELIOS_TYPE_STRING;
            }
        }

        //! Add data value associated with a compound object
        /**
         * \tparam T Object data type
         * \param[in] label Name/label associated with data
         * \param[in] data Primitive data value (vector)
         */
        template<typename T>
        void setObjectData(const char *label, const std::vector<T> &data) {

            static_assert(std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, vec2> || std::is_same_v<T, vec3> || std::is_same_v<T, vec4> || std::is_same_v<T, int2> ||
                                  std::is_same_v<T, int3> || std::is_same_v<T, int4> || std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>,
                          "CompoundObject::setObjectData() was called with an unsupported type.");

            if constexpr (std::is_same_v<T, int>) {
                object_data_int[label] = data;
                object_data_types[label] = HELIOS_TYPE_INT;
            } else if constexpr (std::is_same_v<T, uint>) {
                object_data_uint[label] = data;
                object_data_types[label] = HELIOS_TYPE_UINT;
            } else if constexpr (std::is_same_v<T, float>) {
                object_data_float[label] = data;
                object_data_types[label] = HELIOS_TYPE_FLOAT;
            } else if constexpr (std::is_same_v<T, double>) {
                object_data_double[label] = data;
                object_data_types[label] = HELIOS_TYPE_DOUBLE;
            } else if constexpr (std::is_same_v<T, vec2>) {
                object_data_vec2[label] = data;
                object_data_types[label] = HELIOS_TYPE_VEC2;
            } else if constexpr (std::is_same_v<T, vec3>) {
                object_data_vec3[label] = data;
                object_data_types[label] = HELIOS_TYPE_VEC3;
            } else if constexpr (std::is_same_v<T, vec4>) {
                object_data_vec4[label] = data;
                object_data_types[label] = HELIOS_TYPE_VEC4;
            } else if constexpr (std::is_same_v<T, int2>) {
                object_data_int2[label] = data;
                object_data_types[label] = HELIOS_TYPE_INT2;
            } else if constexpr (std::is_same_v<T, int3>) {
                object_data_int3[label] = data;
                object_data_types[label] = HELIOS_TYPE_INT3;
            } else if constexpr (std::is_same_v<T, int4>) {
                object_data_int4[label] = data;
                object_data_types[label] = HELIOS_TYPE_INT4;
            } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                object_data_string[label] = data;
                object_data_types[label] = HELIOS_TYPE_STRING;
            }
        }

        //! Get data associated with a compound object
        /**
         * \param[in] label Name/label associated with data
         * \param[out] data Primitive data structure
         */
        template<typename T>
        void getObjectData(const char *label, T &data) const {
#ifdef HELIOS_DEBUG
            if (!doesObjectDataExist(label)) {
                helios_runtime_error("ERROR (CompoundObject::getObjectData): Object data " + std::string(label) + " does not exist for primitive " + std::to_string(OID));
            }
#endif

            static_assert(std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, vec2> || std::is_same_v<T, vec3> || std::is_same_v<T, vec4> || std::is_same_v<T, int2> ||
                                  std::is_same_v<T, int3> || std::is_same_v<T, int4> || std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>,
                          "CompoundObject::getObjectData() was called with an unsupported type.");

            HeliosDataType type = object_data_types.at(label);

            if constexpr (std::is_same_v<T, int>) {
                if (type == HELIOS_TYPE_INT) {
                    data = object_data_int.at(label).front();
                } else {
                    helios_runtime_error("ERROR (CompoundObject::getObjectData): Attempted to get data for type int, but data " + std::string(label) + " for object " + std::to_string(OID) + " does not have type int.");
                }
            } else if constexpr (std::is_same_v<T, uint>) {
                if (type == HELIOS_TYPE_UINT) {
                    data = object_data_uint.at(label).front();
                } else {
                    helios_runtime_error("ERROR (CompoundObject::getObjectData): Attempted to get data for type uint, but data " + std::string(label) + " for object " + std::to_string(OID) + " does not have type uint.");
                }
            } else if constexpr (std::is_same_v<T, float>) {
                if (type == HELIOS_TYPE_FLOAT) {
                    data = object_data_float.at(label).front();
                } else {
                    helios_runtime_error("ERROR (CompoundObject::getObjectData): Attempted to get data for type float, but data " + std::string(label) + " for object " + std::to_string(OID) + " does not have type float.");
                }
            } else if constexpr (std::is_same_v<T, double>) {
                if (type == HELIOS_TYPE_DOUBLE) {
                    data = object_data_double.at(label).front();
                } else {
                    helios_runtime_error("ERROR (CompoundObject::getObjectData): Attempted to get data for type double, but data " + std::string(label) + " for object " + std::to_string(OID) + " does not have type double.");
                }
            } else if constexpr (std::is_same_v<T, vec2>) {
                if (type == HELIOS_TYPE_VEC2) {
                    data = object_data_vec2.at(label).front();
                } else {
                    helios_runtime_error("ERROR (CompoundObject::getObjectData): Attempted to get data for type vec2, but data " + std::string(label) + " for object " + std::to_string(OID) + " does not have type vec2.");
                }
            } else if constexpr (std::is_same_v<T, vec3>) {
                if (type == HELIOS_TYPE_VEC3) {
                    data = object_data_vec3.at(label).front();
                } else {
                    helios_runtime_error("ERROR (CompoundObject::getObjectData): Attempted to get data for type vec3, but data " + std::string(label) + " for object " + std::to_string(OID) + " does not have type vec3.");
                }
            } else if constexpr (std::is_same_v<T, vec4>) {
                if (type == HELIOS_TYPE_VEC4) {
                    data = object_data_vec4.at(label).front();
                } else {
                    helios_runtime_error("ERROR (CompoundObject::getObjectData): Attempted to get data for type vec4, but data " + std::string(label) + " for object " + std::to_string(OID) + " does not have type vec4.");
                }
            } else if constexpr (std::is_same_v<T, int2>) {
                if (type == HELIOS_TYPE_INT2) {
                    data = object_data_int2.at(label).front();
                } else {
                    helios_runtime_error("ERROR (CompoundObject::getObjectData): Attempted to get data for type int2, but data " + std::string(label) + " for object " + std::to_string(OID) + " does not have type int2.");
                }
            } else if constexpr (std::is_same_v<T, int3>) {
                if (type == HELIOS_TYPE_INT3) {
                    data = object_data_int3.at(label).front();
                } else {
                    helios_runtime_error("ERROR (CompoundObject::getObjectData): Attempted to get data for type int3, but data " + std::string(label) + " for object " + std::to_string(OID) + " does not have type int3.");
                }
            } else if constexpr (std::is_same_v<T, int4>) {
                if (type == HELIOS_TYPE_INT4) {
                    data = object_data_int4.at(label).front();
                } else {
                    helios_runtime_error("ERROR (CompoundObject::getObjectData): Attempted to get data for type int4, but data " + std::string(label) + " for object " + std::to_string(OID) + " does not have type int4.");
                }
            } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                if (type == HELIOS_TYPE_STRING) {
                    data = object_data_string.at(label).front();
                } else {
                    helios_runtime_error("ERROR (CompoundObject::getObjectData): Attempted to get data for type string, but data " + std::string(label) + " for object " + std::to_string(OID) + " does not have type string.");
                }
            }
        }

        //! Get vector data associated with a compound object
        /**
         * \tparam T Object data type
         * \param[in] label Name/label associated with data
         * \param[out] data Primitive data structure
         */
        template<typename T>
        void getObjectData(const char *label, std::vector<T> &data) const {
#ifdef HELIOS_DEBUG
            if (!doesObjectDataExist(label)) {
                helios_runtime_error("ERROR (CompoundObject::getObjectData): Object data " + std::string(label) + " does not exist for object " + std::to_string(OID));
            }
#endif

            HeliosDataType type = object_data_types.at(label);

            if constexpr (std::is_same_v<T, int>) {
                if (type == HELIOS_TYPE_INT) {
                    data = object_data_int.at(label);
                } else {
                    helios_runtime_error("ERROR (CompoundObject::getObjectData): Attempted to get data for type int, but data " + std::string(label) + " for object " + std::to_string(OID) + " does not have type int.");
                }
            } else if constexpr (std::is_same_v<T, uint>) {
                if (type == HELIOS_TYPE_UINT) {
                    data = object_data_uint.at(label);
                } else {
                    helios_runtime_error("ERROR (CompoundObject::getObjectData): Attempted to get data for type uint, but data " + std::string(label) + " for object " + std::to_string(OID) + " does not have type uint.");
                }
            } else if constexpr (std::is_same_v<T, float>) {
                if (type == HELIOS_TYPE_FLOAT) {
                    data = object_data_float.at(label);
                } else {
                    helios_runtime_error("ERROR (CompoundObject::getObjectData): Attempted to get data for type float, but data " + std::string(label) + " for object " + std::to_string(OID) + " does not have type float.");
                }
            } else if constexpr (std::is_same_v<T, double>) {
                if (type == HELIOS_TYPE_DOUBLE) {
                    data = object_data_double.at(label);
                } else {
                    helios_runtime_error("ERROR (CompoundObject::getObjectData): Attempted to get data for type double, but data " + std::string(label) + " for object " + std::to_string(OID) + " does not have type double.");
                }
            } else if constexpr (std::is_same_v<T, vec2>) {
                if (type == HELIOS_TYPE_VEC2) {
                    data = object_data_vec2.at(label);
                } else {
                    helios_runtime_error("ERROR (CompoundObject::getObjectData): Attempted to get data for type vec2, but data " + std::string(label) + " for object " + std::to_string(OID) + " does not have type vec2.");
                }
            } else if constexpr (std::is_same_v<T, vec3>) {
                if (type == HELIOS_TYPE_VEC3) {
                    data = object_data_vec3.at(label);
                } else {
                    helios_runtime_error("ERROR (CompoundObject::getObjectData): Attempted to get data for type vec3, but data " + std::string(label) + " for object " + std::to_string(OID) + " does not have type vec3.");
                }
            } else if constexpr (std::is_same_v<T, vec4>) {
                if (type == HELIOS_TYPE_VEC4) {
                    data = object_data_vec4.at(label);
                } else {
                    helios_runtime_error("ERROR (CompoundObject::getObjectData): Attempted to get data for type vec4, but data " + std::string(label) + " for object " + std::to_string(OID) + " does not have type vec4.");
                }
            } else if constexpr (std::is_same_v<T, int2>) {
                if (type == HELIOS_TYPE_INT2) {
                    data = object_data_int2.at(label);
                } else {
                    helios_runtime_error("ERROR (CompoundObject::getObjectData): Attempted to get data for type int2, but data " + std::string(label) + " for object " + std::to_string(OID) + " does not have type int2.");
                }
            } else if constexpr (std::is_same_v<T, int3>) {
                if (type == HELIOS_TYPE_INT3) {
                    data = object_data_int3.at(label);
                } else {
                    helios_runtime_error("ERROR (CompoundObject::getObjectData): Attempted to get data for type int3, but data " + std::string(label) + " for object " + std::to_string(OID) + " does not have type int3.");
                }
            } else if constexpr (std::is_same_v<T, int4>) {
                if (type == HELIOS_TYPE_INT4) {
                    data = object_data_int4.at(label);
                } else {
                    helios_runtime_error("ERROR (CompoundObject::getObjectData): Attempted to get data for type int4, but data " + std::string(label) + " for object " + std::to_string(OID) + " does not have type int4.");
                }
            } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                if (type == HELIOS_TYPE_STRING) {
                    data = object_data_string.at(label);
                } else {
                    helios_runtime_error("ERROR (CompoundObject::getObjectData): Attempted to get data for type string, but data " + std::string(label) + " for object " + std::to_string(OID) + " does not have type string.");
                }
            }
        }

        //! Get the Helios data type of object data
        /**
         * \param[in] label Name/label associated with data
         * \return Helios data type of object data
         * \sa HeliosDataType
         */
        HeliosDataType getObjectDataType(const char *label) const;

        //! Get the size/length of object data
        /**
         * \param[in] label Name/label associated with data
         * \return Size/length of object data array
         */
        uint getObjectDataSize(const char *label) const;

        //! Check if object data 'label' exists
        /**
         * \param[in] label Name/label associated with data
         * \return True/false
         */
        bool doesObjectDataExist(const char *label) const;

        //! Clear the object data for this object
        /**
         * \param[in] label Name/label associated with data
         */
        void clearObjectData(const char *label);

        //! Return labels for all object data for this particular object
        [[nodiscard]] std::vector<std::string> listObjectData() const;

    protected:
        //! Hook invoked when a child primitive has just been removed from the object
        /**
         * Called by \ref deleteChildPrimitive(uint) after the UUID has been erased from the object's member list. The base implementation does nothing; derived types that maintain data indexed
         * against child primitives (e.g. \ref helios::Polymesh "Polymesh" face topology) override this to keep that data consistent.
         * \param[in] UUID Universally unique identifier of the primitive that was removed.
         */
        virtual void onChildPrimitiveDeleted(uint UUID) {
        }

        //! Hook invoked when several child primitives have just been removed from the object
        /**
         * Called by \ref deleteChildPrimitive(const std::vector<uint>&) after the UUIDs have been erased from the object's member list. The base implementation forwards to \ref onChildPrimitiveDeleted()
         * for each UUID; derived types whose per-primitive repair is expensive override this to repair once for the whole batch instead of once per primitive.
         * \param[in] UUIDs Universally unique identifiers of the primitives that were removed.
         */
        virtual void onChildPrimitivesDeleted(const std::vector<uint> &UUIDs) {
            for (uint UUID: UUIDs) {
                onChildPrimitiveDeleted(UUID);
            }
        }

        //! Object ID
        uint OID;

        //! Type of object
        helios::ObjectType type;

        //! UUIDs for all primitives contained in object
        std::vector<uint> UUIDs;

        //! Pointer to the Helios context object was added to
        helios::Context *context;

        //! Path to texture map file
        std::string texturefile;

        //! Affine transformation matrix
        float transform[16];

        //! Origin position of the object about which it can be scaled and rotated
        helios::vec3 object_origin;

        //! Flag to indicate whether all object primitives are intact. If any primitives have been deleted, this flag will be set to false.
        bool primitivesarecomplete = true;

        std::map<std::string, HeliosDataType> object_data_types;
        std::map<std::string, std::vector<int>> object_data_int;
        std::map<std::string, std::vector<uint>> object_data_uint;
        std::map<std::string, std::vector<float>> object_data_float;
        std::map<std::string, std::vector<double>> object_data_double;
        std::map<std::string, std::vector<vec2>> object_data_vec2;
        std::map<std::string, std::vector<vec3>> object_data_vec3;
        std::map<std::string, std::vector<vec4>> object_data_vec4;
        std::map<std::string, std::vector<int2>> object_data_int2;
        std::map<std::string, std::vector<int3>> object_data_int3;
        std::map<std::string, std::vector<int4>> object_data_int4;
        std::map<std::string, std::vector<std::string>> object_data_string;
        std::map<std::string, std::vector<bool>> object_data_bool;

        bool ishidden = false;

        friend class Context;
    };

    //! Tile compound object class
    class Tile final : public CompoundObject {
    public:
        //! Tile destructor
        ~Tile() override = default;

        //! Get the dimensions of the entire tile object
        [[nodiscard]] helios::vec2 getSize() const;

        //! Get the Cartesian coordinates of the center of the tile object
        [[nodiscard]] helios::vec3 getCenter() const;

        //! Get the number of sub-patch divisions of the tile
        [[nodiscard]] helios::int2 getSubdivisionCount() const;

        //! Set the number of tile sub-patch divisions
        /**
         * \param[in] subdiv Number of subdivisions in x- and y-directions.
         * \note This will delete all prior child primitives and add new UUIDs
         */
        void setSubdivisionCount(const helios::int2 &subdiv);

        //! Get the Cartesian coordinates of each of the four corners of the tile object
        [[nodiscard]] std::vector<helios::vec3> getVertices() const;

        //! Get a unit vector normal to the tile object surface
        [[nodiscard]] helios::vec3 getNormal() const;

        //! Get the normalized (u,v) coordinates of the texture at each of the four corners of the tile object
        [[nodiscard]] std::vector<helios::vec2> getTextureUV() const;

        //! Get the number of times the texture image is repeated across the tile object
        /**
         * \return Texture repeat count in the x- and y-directions, as specified when the tile object was created.
         * \note This is the count that was requested. It is retained so that it can be re-applied if the subdivision count is later changed. The count actually applied to the sub-patch texture coordinates is smaller
         * whenever the requested count does not evenly divide the subdivision count; use \ref getEffectiveTextureRepeat to query that value.
         */
        [[nodiscard]] helios::int2 getTextureRepeat() const;

        //! Get the number of texture repeats actually applied to the sub-patch texture coordinates
        /**
         * \return Requested texture repeat count, reduced so that it evenly divides the subdivision count.
         * \sa \ref getTextureRepeat
         */
        [[nodiscard]] helios::int2 getEffectiveTextureRepeat() const;

        //! Query whether the tile identifies which sub-patches meet at each vertex
        /**
         * Always true: the sub-patches of a tile are cells of a regular grid, so the vertices two neighbouring cells have in common are known exactly.
         * \return Always true.
         */
        [[nodiscard]] bool hasSharedVertexTopology() const override;

        //! Get the number of shared vertices in the tile's grid
        /**
         * A tile is planar and has no distinguished axis, so both weld modes describe the same topology.
         * \param[in] weld_mode Ignored; a tile reports the same topology for either mode.
         * \return Number of grid nodes, one more than the subdivision count in each direction.
         */
        [[nodiscard]] size_t getSharedVertexCount(helios::VertexWeldMode weld_mode) const override;

        //! Get the grid nodes that a sub-patch's corners coincide with
        /**
         * \param[in] UUID Universally unique identifier of a sub-patch belonging to this object.
         * \param[in] weld_mode Ignored; a tile reports the same topology for either mode.
         * \return The four grid node indices of this sub-patch's corners, in the order given by \ref helios::Context::getPrimitiveVertices(). Empty if the primitive's corners do not lie on the tile grid.
         */
        [[nodiscard]] std::vector<int> getPrimitiveSharedVertexIndices(uint UUID, helios::VertexWeldMode weld_mode) const override;

        using CompoundObject::getPrimitiveSharedVertexIndices;

    protected:
        //! Default constructor
        /**
         * \note This constructor is private and should not be used.
         */
        Tile(uint a_OID, const std::vector<uint> &a_UUIDs, const int2 &a_subdiv, const char *a_texturefile, const int2 &a_texture_repeat, helios::Context *a_context);

        helios::int2 subdiv;

        //! Number of times the texture image is repeated across the tile, as requested when the object was created
        helios::int2 texture_repeat = helios::make_int2(1, 1);

        friend class CompoundObject;
        friend class Context;
    };

    //! Parameters controlling the adaptive sub-patch refinement of an adaptive tile object
    /**
     * Sub-patch edge length grows with distance from \ref target, from \ref subpatch_size_min at the target itself up to \ref subpatch_size_max at the point of the tile farthest from the target. Refinement is
     * performed by recursive quadtree subdivision, so the achieved sizes are the requested sizes rounded onto a power-of-two ladder; both ends are typically within about 20% of the request. See the "Adaptive Tile
     * Objects" section of the User's Guide for the exact refinement law.
     */
    struct AdaptiveTileRefinement {
        //! Point of maximum refinement, in tile-local coordinates relative to the tile center and before rotation is applied
        /**
         * Defaults to the center of the tile. A target outside the tile is permitted, but the finest requested sub-patch size will then not be reached anywhere and a warning is issued.
         */
        helios::vec2 target = helios::make_vec2(0.f, 0.f);

        //! Requested edge length of the finest sub-patches, which occur at the target point
        /**
         * Defaults to 0.05, i.e. 5 cm in the usual case of a scene measured in meters. Set this from the feature you need resolved near the target, such as the width of the shadow cast by a leaf. Must be greater than
         * zero, and no smaller than the maximum divided by 16777216.
         */
        float subpatch_size_min = 0.05f;

        //! Requested edge length of the coarsest sub-patches, which occur farthest from the target point
        /**
         * Defaults to 1, i.e. 1 m in the usual case of a scene measured in meters. Must be greater than zero and no more than half the smaller tile dimension. This value sets the grid of coarsest-level cells that the
         * quadtree refines within, so it drives the cost of a large domain more strongly than the minimum does: halving it quadruples the number of cells the tile starts from.
         */
        float subpatch_size_max = 1.f;

        //! Exponent controlling how rapidly sub-patch size grows with distance from the target
        /**
         * Defaults to 0.35, which suits a typical ground plane. Useful values run from about 0.25 to 1; the parameter must be greater than zero.
         *
         * Values below 1 concentrate fine resolution tightly around the target; values above 1 spread it broadly across the tile; a value of 1 is linear in refinement level versus radius. The achieved sub-patch size
         * range is unaffected, but the sub-patch count is not, and it is by far the most consequential parameter for the cost of the tile. On a 50 m tile refined from 2 m down to 2 cm, against roughly 6.25 million
         * sub-patches for a uniform tile at the same fine resolution:
         *
         * value | sub-patches
         * ----- | -----------
         * 0.25  | roughly 9 thousand
         * 0.35  | roughly 21 thousand
         * 0.5   | roughly 61 thousand
         * 1     | roughly 471 thousand
         * 2     | roughly 2 million
         *
         * Use \ref helios::Context::predictAdaptiveTileObjectSubpatchCount "predictAdaptiveTileObjectSubpatchCount" to check the count for a particular tile before building it.
         */
        float transition_exponent = 0.35f;
    };

    //! Adaptive-resolution tile compound object class
    /**
     * A flat rectangular tile subdivided by a quadtree into coplanar, non-overlapping rectangular sub-patches whose edge length increases with distance from a target point. Unlike \ref Tile, the sub-patches are not
     * uniform in size, so there is no meaningful subdivision count and the sub-patches are ordered by quadtree traversal rather than row-major.
     */
    class AdaptiveTile final : public CompoundObject {
    public:
        //! Adaptive tile destructor
        ~AdaptiveTile() override = default;

        //! Get the dimensions of the entire adaptive tile object
        [[nodiscard]] helios::vec2 getSize() const;

        //! Get the Cartesian coordinates of the center of the adaptive tile object
        [[nodiscard]] helios::vec3 getCenter() const;

        //! Get the Cartesian coordinates of each of the four corners of the adaptive tile object
        [[nodiscard]] std::vector<helios::vec3> getVertices() const;

        //! Get a unit vector normal to the adaptive tile object surface
        [[nodiscard]] helios::vec3 getNormal() const;

        //! Get the normalized texture coordinates at each of the four corners of the adaptive tile object
        [[nodiscard]] std::vector<helios::vec2> getTextureUV() const;

        //! Get the refinement parameters that were requested when the object was created
        [[nodiscard]] AdaptiveTileRefinement getRefinement() const;

        //! Get the number of coarsest-level cells spanning the tile in the x- and y-directions
        /**
         * The base grid is the uniform grid of unrefined cells that the quadtree refines within. It is derived from the requested sub-patch size range and the tile dimensions.
         */
        [[nodiscard]] helios::int2 getBaseSubdivisionCount() const;

        //! Get the maximum quadtree refinement level, which is the number of times a base cell may be subdivided
        [[nodiscard]] uint getMaxRefinementLevel() const;

        //! Get the sub-patch edge lengths actually achieved, as opposed to those requested
        /**
         * \return Achieved minimum edge length in the x-component and achieved maximum edge length in the y-component.
         */
        [[nodiscard]] helios::vec2 getSubpatchSizeRange() const;

        //! Get the number of times the texture image is repeated across the adaptive tile object
        /**
         * The base grid is snapped to a multiple of the requested repeat count when the object is created, so unlike \ref Tile the requested count is always applied exactly and there is no effective-repeat variant.
         */
        [[nodiscard]] helios::int2 getTextureRepeat() const;

        //! Query whether the tile identifies which sub-patches meet at each vertex
        /**
         * Always true: however deeply the quadtree has refined, every sub-patch corner lands on the lattice of the finest refinement level, so the vertices neighbouring sub-patches have in common are known
         * exactly even where a coarse cell abuts a finer one.
         * \return Always true.
         */
        [[nodiscard]] bool hasSharedVertexTopology() const override;

        //! Get the number of shared vertices actually used by the tile's sub-patches
        /**
         * Only the lattice nodes that some sub-patch has a corner at are counted. The lattice of the finest refinement level spans the whole tile, but a quadtree that refined only where it had to leaves most
         * of that lattice unused, so counting the whole lattice would badly overstate the number of vertices the object has.
         * \param[in] weld_mode Ignored; a tile is planar and reports the same topology for either mode.
         * \return Number of distinct lattice nodes referenced by the object's sub-patches.
         */
        [[nodiscard]] size_t getSharedVertexCount(helios::VertexWeldMode weld_mode) const override;

        //! Get the shared vertices that a sub-patch's corners coincide with
        /**
         * \param[in] UUID Universally unique identifier of a sub-patch belonging to this object.
         * \param[in] weld_mode Ignored; a tile is planar and reports the same topology for either mode.
         * \return The four shared vertex indices of this sub-patch's corners, in the order given by \ref helios::Context::getPrimitiveVertices(). Empty if the primitive's corners do not lie on the lattice.
         */
        [[nodiscard]] std::vector<int> getPrimitiveSharedVertexIndices(uint UUID, helios::VertexWeldMode weld_mode) const override;

        using CompoundObject::getPrimitiveSharedVertexIndices;

    protected:
        //! Default constructor
        /**
         * \note This constructor is private and should not be used.
         */
        AdaptiveTile(uint a_OID, const std::vector<uint> &a_UUIDs, const AdaptiveTileRefinement &a_refinement, const helios::int2 &a_base_subdiv, uint a_max_level, const helios::vec2 &a_subpatch_size_range,
                     const char *a_texturefile, const helios::int2 &a_texture_repeat, helios::Context *a_context);

        //! Refinement parameters as requested when the object was created
        AdaptiveTileRefinement refinement;

        //! Number of coarsest-level cells spanning the tile, derived from the requested sub-patch size range
        helios::int2 base_subdiv = helios::make_int2(1, 1);

        //! Maximum number of times a base cell may be subdivided
        uint max_level = 0;

        //! Achieved minimum and maximum sub-patch edge lengths
        helios::vec2 subpatch_size_range = helios::make_vec2(0.f, 0.f);

        //! Number of times the texture image is repeated across the tile
        helios::int2 texture_repeat = helios::make_int2(1, 1);

        //! Number of lattice cells spanning the tile at the finest refinement level
        [[nodiscard]] helios::int2 getLatticeDivisions() const;

        //! Lazily-built map from packed lattice node coordinates to a contiguous shared vertex index
        mutable std::unordered_map<int64_t, int> lattice_node_to_vertex;

        //! Whether `lattice_node_to_vertex` reflects the current set of member sub-patches
        mutable bool lattice_map_valid = false;

        //! Discard the cached lattice map, so that it is rebuilt on next use
        void invalidateLatticeMap() const;

        //! Enumerate the lattice nodes the member sub-patches have corners at, and assign each a contiguous index
        /**
         * Indices are assigned in ascending order of the packed node key rather than in the order the sub-patches happen to be visited, so that the same geometry always produces the same numbering.
         */
        void buildLatticeMap() const;

        void onChildPrimitiveDeleted(uint UUID) override;

        void onChildPrimitivesDeleted(const std::vector<uint> &UUIDs) override;

        friend class CompoundObject;
        friend class Context;
    };

    //! Sphere compound object class
    class Sphere final : public CompoundObject {
    public:
        //! Sphere destructor
        ~Sphere() override = default;

        //! Get the radius of the sphere
        [[nodiscard]] helios::vec3 getRadius() const;

        //! Get the Cartesian coordinates of the center of the sphere object
        [[nodiscard]] helios::vec3 getCenter() const;

        //! Get the number of sub-patch divisions of the sphere object
        [[nodiscard]] uint getSubdivisionCount() const;

        //! Set the number of sphere tesselation divisions
        /**
         * \param[in] subdiv Number of subdivisions in zenithal and azimuthal directions.
         */
        void setSubdivisionCount(uint subdiv);

        //! Get the volume of the sphere object
        [[nodiscard]] float getVolume() const;

        //! Query whether the sphere's surface has an analytically-defined normal
        /**
         * \return Always true. The normal of an ellipsoid is known in closed form everywhere on its surface.
         */
        [[nodiscard]] bool hasAnalyticVertexNormals() const override {
            return true;
        }

        //! Get the analytic surface normals at each vertex of a member primitive
        /**
         * \param[in] UUID Universally unique identifier of a primitive belonging to this sphere.
         * \return Vector of unit vertex normals, in the vertex order of \ref helios::Context::getPrimitiveVertices(). Empty if the sphere's transformation is singular.
         */
        [[nodiscard]] std::vector<helios::vec3> getPrimitiveVertexNormals(uint UUID) const override;

        using CompoundObject::getPrimitiveVertexNormals;

        //! Query whether the object identifies which of its facets meet at each vertex
        /**
         * Always true: the facets of a sphere are cells of a regular lattice in the shape's own parameters, so the vertices two neighbouring facets have in common are known exactly.
         * \return Always true.
         */
        [[nodiscard]] bool hasSharedVertexTopology() const override;

        //! Get the number of shared vertices in the tessellation
        /**
         * Under \\ref helios::WELD_FULL each pole is one vertex and each intermediate ring carries one vertex per azimuthal division. Under \\ref helios::WELD_CROSS_SECTION_ONLY the rings bounding each zenith band are kept separate, so that a flux gradient running from pole to pole is not averaged across the bands that resolve it.
         * \param[in] weld_mode Granularity at which coincident vertices are treated as the same shared vertex.
         * \return Number of shared vertices. Zero if the object's facets were not all retained, in which case their lattice positions cannot be recovered.
         */
        [[nodiscard]] size_t getSharedVertexCount(helios::VertexWeldMode weld_mode) const override;

        //! Get the shared vertices that a facet's corners coincide with
        /**
         * A facet is located from its position in the object's primitive list, which the generator fills in lattice order. A textured object whose degenerate facets were discarded at creation, or any object a primitive has since been deleted from, no longer has that correspondence; the facet count is checked against the one the lattice implies and no topology is reported when they disagree.
         * \param[in] UUID Universally unique identifier of a primitive belonging to this object.
         * \param[in] weld_mode Granularity at which coincident vertices are treated as the same shared vertex.
         * \return The three shared vertex indices of this facet's corners, in the order given by \ref helios::Context::getPrimitiveVertices(). Empty if the object's facets were not all retained.
         */
        [[nodiscard]] std::vector<int> getPrimitiveSharedVertexIndices(uint UUID, helios::VertexWeldMode weld_mode) const override;

        //! Get the shared vertices for many facets at once
        /**
         * Locating a single facet requires a search through the object's primitive list, so resolving a whole object one facet at a time costs time quadratic in the number of facets. This overload indexes
         * the list once and is the one to use when walking an entire object.
         * \param[in] UUIDs Universally unique identifiers of primitives belonging to this object.
         * \param[in] weld_mode Granularity at which coincident vertices are treated as the same shared vertex.
         * \return Vector parallel to \p UUIDs, each entry holding one shared vertex index per vertex of the corresponding facet.
         */
        [[nodiscard]] std::vector<std::vector<int>> getPrimitiveSharedVertexIndices(const std::vector<uint> &UUIDs, helios::VertexWeldMode weld_mode) const override;

    protected:
        //! Default constructor
        /**
         * \note This constructor is private and should not be used.
         */
        Sphere(uint a_OID, const std::vector<uint> &a_UUIDs, uint a_subdiv, const char *a_texturefile, helios::Context *a_context);

        //! Evaluate the outward unit surface normal of the ellipsoid at an arbitrary point on its surface
        /**
         * \param[in] point Cartesian coordinate of a point lying on the sphere's surface.
         * \param[in] normal_matrix Inverse transpose of the linear part of the object transformation, as built by makeNormalMatrix().
         * \return Outward unit normal at \p point.
         */
        [[nodiscard]] helios::vec3 evaluateSurfaceNormal(const helios::vec3 &point, const float (&normal_matrix)[9]) const;

        uint subdiv;

        friend class CompoundObject;
        friend class Context;
    };

    //! Tube compound object class
    class Tube final : public CompoundObject {
    public:
        //! Tube destructor
        ~Tube() override = default;

        //! Get the Cartesian coordinates of each of the tube object nodes
        [[nodiscard]] std::vector<helios::vec3> getNodes() const;

        //! Get the current number of nodes in the tube object
        [[nodiscard]] uint getNodeCount() const;

        //! Get the radius at each of the tube object nodes
        [[nodiscard]] std::vector<float> getNodeRadii() const;

        //! Get the colors at each of the tube object nodes
        [[nodiscard]] std::vector<helios::RGBcolor> getNodeColors() const;

        //! Get positions of triangle vertices comprising the tube object
        [[nodiscard]] std::vector<std::vector<helios::vec3>> getTriangleVertices() const;

        //! Get the number of sub-triangle divisions of the tube object
        [[nodiscard]] uint getSubdivisionCount() const;

        //! Get the length of the tube object
        [[nodiscard]] float getLength() const;

        //! Get the volume of the tube object
        [[nodiscard]] float getVolume() const;

        //! Get the volume of a segment within the tube object
        /**
         * \param[in] segment_index Index of the tube segment
         */
        [[nodiscard]] float getSegmentVolume(uint segment_index) const;

        //! Append an additional segment to the existing tube object
        /**
         * \param[in] node_position Cartesian coordinates of the new tube segment node
         * \param[in] node_radius Radius of the new tube segment node
         * \param[in] node_color Color of the new tube segment node
         */
        void appendTubeSegment(const helios::vec3 &node_position, float node_radius, const helios::RGBcolor &node_color);

        //! Append an additional segment to the existing tube object
        /**
         * \param[in] node_position Cartesian coordinates of the new tube segment node
         * \param[in] node_radius Radius of the new tube segment node
         * \param[in] texturefile Name of image file for texture map
         * \param[in] textureuv_ufrac Fractional u-coordinate of texture map at the beginning (.x) and end (.y) of the segment
         */
        void appendTubeSegment(const helios::vec3 &node_position, float node_radius, const char *texturefile, const helios::vec2 &textureuv_ufrac);

        //! Scale the girth of the tube object
        /**
         * \param[in] S Scaling factor
         */
        void scaleTubeGirth(float S);

        //! Set tube radii at each segment node
        /**
         * \param[in] node_radii Vector of radii at each tube segment node
         */
        void setTubeRadii(const std::vector<float> &node_radii);

        //! Scale the length of the tube object
        /**
         * \param[in] S Scaling factor
         */
        void scaleTubeLength(float S);

        //! Set tube vertex coordinates at each segment node
        /**
         * \param[in] node_xyz Vector of Cartesian coordinates at each tube segment node
         */
        void setTubeNodes(const std::vector<helios::vec3> &node_xyz);

        //! Remove a portion of the tube downstream of a specified node
        /**
         * \param[in] node_index Index of the tube segment node beyond which will be removed
         */
        void pruneTubeNodes(uint node_index);

        //! Query whether the tube's surface has an analytically-defined normal
        /**
         * \return Always true. The tube is a generalized cylinder whose normal follows from its node positions and radii.
         */
        [[nodiscard]] bool hasAnalyticVertexNormals() const override {
            return true;
        }

        //! Get the analytic surface normals at each vertex of a member primitive
        /**
         * \param[in] UUID Universally unique identifier of a primitive belonging to this tube.
         * \return Vector of unit vertex normals, in the vertex order of \ref helios::Context::getPrimitiveVertices(). Empty if the tube has fewer than two nodes.
         */
        [[nodiscard]] std::vector<helios::vec3> getPrimitiveVertexNormals(uint UUID) const override;

        //! Get the analytic surface normals for many member primitives at once
        /**
         * The node positions, radii, axial tangents and taper slopes are computed once for the whole batch rather than once per primitive, which matters because that preparation is proportional to the number
         * of tube nodes while the number of primitives is proportional to nodes times radial subdivisions.
         * \param[in] UUIDs Universally unique identifiers of primitives belonging to this tube.
         * \return Vector parallel to \p UUIDs, each entry holding one unit normal per vertex of the corresponding primitive.
         */
        [[nodiscard]] std::vector<std::vector<helios::vec3>> getPrimitiveVertexNormals(const std::vector<uint> &UUIDs) const override;

        //! Query whether the object identifies which of its facets meet at each vertex
        /**
         * Always true: the facets of a tube are cells of a regular lattice in the shape's own parameters, so the vertices two neighbouring facets have in common are known exactly.
         * \return Always true.
         */
        [[nodiscard]] bool hasSharedVertexTopology() const override;

        //! Get the number of shared vertices in the tessellation
        /**
         * Under \\ref helios::WELD_FULL each node ring carries one vertex per radial division. Under \\ref helios::WELD_CROSS_SECTION_ONLY each segment carries its own pair of rings, so that variation along the tube - which consecutive nodes resolve - is not averaged away, while the coarse faceting around the circumference is.
         * \param[in] weld_mode Granularity at which coincident vertices are treated as the same shared vertex.
         * \return Number of shared vertices. Zero if the object's facets were not all retained, in which case their lattice positions cannot be recovered.
         */
        [[nodiscard]] size_t getSharedVertexCount(helios::VertexWeldMode weld_mode) const override;

        //! Get the shared vertices that a facet's corners coincide with
        /**
         * A facet is located from its position in the object's primitive list, which the generator fills in lattice order. A textured object whose degenerate facets were discarded at creation, or any object a primitive has since been deleted from, no longer has that correspondence; the facet count is checked against the one the lattice implies and no topology is reported when they disagree.
         * \param[in] UUID Universally unique identifier of a primitive belonging to this object.
         * \param[in] weld_mode Granularity at which coincident vertices are treated as the same shared vertex.
         * \return The three shared vertex indices of this facet's corners, in the order given by \ref helios::Context::getPrimitiveVertices(). Empty if the object's facets were not all retained.
         */
        [[nodiscard]] std::vector<int> getPrimitiveSharedVertexIndices(uint UUID, helios::VertexWeldMode weld_mode) const override;

        //! Get the shared vertices for many facets at once
        /**
         * Locating a single facet requires a search through the object's primitive list, so resolving a whole object one facet at a time costs time quadratic in the number of facets. This overload indexes
         * the list once and is the one to use when walking an entire object.
         * \param[in] UUIDs Universally unique identifiers of primitives belonging to this object.
         * \param[in] weld_mode Granularity at which coincident vertices are treated as the same shared vertex.
         * \return Vector parallel to \p UUIDs, each entry holding one shared vertex index per vertex of the corresponding facet.
         */
        [[nodiscard]] std::vector<std::vector<int>> getPrimitiveSharedVertexIndices(const std::vector<uint> &UUIDs, helios::VertexWeldMode weld_mode) const override;

    protected:
        //! Default constructor
        /**
         * \note This constructor is private and should not be used.
         */
        Tube(uint a_OID, const std::vector<uint> &a_UUIDs, const std::vector<vec3> &a_nodes, const std::vector<float> &a_radius, const std::vector<helios::RGBcolor> &a_colors, const std::vector<std::vector<helios::vec3>> &a_triangle_vertices,
             uint a_subdiv, const char *a_texturefile, helios::Context *a_context);

        //! Per-node quantities needed to evaluate the tube's surface normal, computed once for a batch of primitives
        /**
         * Building this is proportional to the number of tube nodes, so it is prepared once and reused across every vertex of every primitive being evaluated.
         */
        struct NormalFrame {
            //! Node positions in the global coordinate frame
            std::vector<helios::vec3> nodes_global;
            //! Node radii in the global coordinate frame
            std::vector<float> radii_global;
            //! Unit axial tangent at each node
            std::vector<helios::vec3> axis;
            //! Rate of change of radius with respect to arclength at each node
            std::vector<float> taper_slope;
            //! Cumulative arclength along the node polyline, used to narrow the search for the ring a point belongs to
            std::vector<float> cumulative_arclength;
        };

        //! Build the per-node quantities needed to evaluate the tube's surface normal
        [[nodiscard]] NormalFrame buildNormalFrame() const;

        //! Evaluate the outward unit surface normal of the tube at an arbitrary point on its surface
        /**
         * \param[in] point Cartesian coordinate of a point lying on the tube's surface.
         * \param[in] frame Per-node quantities built by buildNormalFrame().
         * \return Outward unit normal at \p point.
         */
        [[nodiscard]] helios::vec3 evaluateSurfaceNormal(const helios::vec3 &point, const NormalFrame &frame) const;

        std::vector<helios::vec3> nodes;

        std::vector<std::vector<helios::vec3>> triangle_vertices; // first index is the tube segment ring, second index is vertex within segment ring, third index is the vertex within triangle

        std::vector<float> radius;

        std::vector<helios::RGBcolor> colors;

        uint subdiv;

        void updateTriangleVertices() const;

        void recomputeCrossSections();

        //! Fold the object transformation matrix into the stored nodes, radii and ring vertices, and reset the matrix to identity
        /**
         * The node-editing methods take world coordinates and write the rebuilt ring vertices directly to the primitives, so they must operate on world-frame storage. Called at the start of each of them, so that
         * a tube that has been rotated, translated or scaled does not have its old transformation applied again on top of the edited world-frame values.
         */
        void bakeTransform();

        friend class CompoundObject;
        friend class Context;
    };

    //! Box compound object class
    class Box final : public CompoundObject {
    public:
        //! Box destructor
        ~Box() override = default;

        //! Get the dimensions of the box object in each Cartesian direction
        [[nodiscard]] helios::vec3 getSize() const;

        //! Get the Cartesian coordinates of the center of the box object
        [[nodiscard]] helios::vec3 getCenter() const;

        //! Get the number of sub-patch divisions of the box object in each Cartesian direction
        [[nodiscard]] helios::int3 getSubdivisionCount() const;

        //! Set the number of box sub-patch divisions
        /**
         * \param[in] subdiv Number of patch subdivisions in each direction.
         */
        void setSubdivisionCount(const helios::int3 &subdiv);

        //! Get the volume of the box object
        [[nodiscard]] float getVolume() const;

    protected:
        //! Default constructor
        /**
         * \note This constructor is private and should not be used.
         */
        Box(uint a_OID, const std::vector<uint> &a_UUIDs, const int3 &a_subdiv, const char *a_texturefile, helios::Context *a_context);

        helios::int3 subdiv;

        friend class CompoundObject;
        friend class Context;
    };

    //! Disk compound object class
    class Disk final : public CompoundObject {
    public:
        //! Disk destructor
        ~Disk() override = default;

        //! Get the lateral dimensions of the disk object
        [[nodiscard]] helios::vec2 getSize() const;

        //! Get the Cartesian coordinates of the center of the disk object
        [[nodiscard]] helios::vec3 getCenter() const;

        //! Get the number of sub-triangle divisions of the disk object
        [[nodiscard]] helios::int2 getSubdivisionCount() const;

        //! Set the number of disk sub-triangle divisions
        /**
         * \param[in] subdiv Number of triangle subdivisions.
         */
        void setSubdivisionCount(const helios::int2 &subdiv);

    protected:
        //! Default constructor
        /**
         * \note This constructor is private and should not be used.
         */
        Disk(uint a_OID, const std::vector<uint> &a_UUIDs, int2 a_subdiv, const char *a_texturefile, helios::Context *a_context);

        int2 subdiv;

        friend class CompoundObject;
        friend class Context;
    };

    //! Polymesh compound object class
    class Polymesh final : public CompoundObject {
    public:
        //! Polymesh destructor
        ~Polymesh() override = default;

        //! Query whether the mesh's individual member primitives may be transformed independently
        /**
         * Always true for a Polymesh: unlike a tile or a tube, a mesh has no shape invariant that an individual facet transformation would violate, so its facets may be moved to deform the mesh. When the
         * object carries an indexed face set, transforming a member primitive also updates the mesh vertices that facet references.
         * \note Neighbouring primitives sharing those vertices are not rewritten, so transform them too if the rendered geometry must follow. Applying <em>different</em> transformations to two facets that
         * share a vertex leaves that vertex wherever the last one processed put it, since a shared vertex can only hold one position; transform all facets sharing a vertex identically, or detach them from
         * the object first, if that matters.
         * \return Always true.
         */
        [[nodiscard]] bool isDeformable() const override {
            return true;
        }

        //! Query whether the mesh identifies which facets meet at each vertex
        /**
         * True whenever the object carries an indexed face set, which a mesh loaded from an OBJ or PLY file does and a mesh assembled from loose primitives by \ref helios::Context::addPolymeshObject() does not.
         * \return True if the object carries a face table, false otherwise.
         */
        [[nodiscard]] bool hasSharedVertexTopology() const override;

        //! Get the number of shared vertices in the mesh
        /**
         * A mesh has no distinguished axis, so both weld modes describe the same topology and this is always \ref getVertexCount().
         * \param[in] weld_mode Ignored; a mesh reports the same topology for either mode.
         * \return Number of mesh vertices.
         */
        [[nodiscard]] size_t getSharedVertexCount(helios::VertexWeldMode weld_mode) const override;

        //! Get the mesh vertices that a member primitive's face refers to
        /**
         * \param[in] UUID Universally unique identifier of a primitive belonging to this object.
         * \param[in] weld_mode Ignored; a mesh reports the same topology for either mode.
         * \return The three vertex indices of this primitive's face. Empty if the object carries no face table, or if the primitive has no face entry.
         */
        [[nodiscard]] std::vector<int> getPrimitiveSharedVertexIndices(uint UUID, helios::VertexWeldMode weld_mode) const override;

        using CompoundObject::getPrimitiveSharedVertexIndices;

        //! Move the mesh vertices, deforming the mesh
        /**
         * Writes every shared vertex of the mesh in a single pass and pushes the new positions out to the member primitives, which is how a mesh is deformed without tearing: each face is rebuilt from the
         * shared vertex array, so facets meeting at a vertex all pick up the same new position. Transforming the member primitives one at a time instead leaves a shared vertex wherever the last facet
         * processed put it, and re-inverts the object transformation matrix for every facet.
         *
         * The mesh topology is unchanged - this moves the existing vertices and cannot add or remove them - so the vertex count must match. Texture coordinates are untouched, and consequently so is each
         * primitive's solid fraction, which depends on the (u,v) coordinates rather than on the vertex positions.
         * \param[in] vertices_global Vertex positions in global Cartesian coordinates, parallel to and the same length as \ref getVertices().
         * \note Vertex normals are not recomputed and no longer describe the deformed surface; call \ref computeVertexNormals() again if exact normals are needed.
         */
        void setVertices(const std::vector<helios::vec3> &vertices_global);

        //! Update the stored mesh vertices of a member primitive after it has been transformed
        /**
         * Called by the Context after an individual member primitive has been moved, so that the indexed face set continues to describe the actual geometry. Because vertices are shared, updating them moves
         * every other face that references them, which is what keeps a deformed mesh welded rather than tearing it apart.
         * \param[in] UUID Universally unique identifier of the member primitive that was transformed.
         */
        void syncVerticesFromPrimitive(uint UUID);

        //! Get the volume of the polymesh object
        /**
         * The volume is computed by the divergence theorem, which requires a closed surface with consistent facet winding. When the object carries an indexed face set (see \ref getFaces()), the mesh is
         * separated into its connected pieces and only those that are closed contribute, so a solid modelled alongside open decoration - a fruit with its sepals or its stalk - reports the volume of the solid
         * rather than having none at all. An error is raised only when no piece of the mesh is closed, since there is then no volume to report. A Polymesh created by grouping loose primitives via
         * \ref helios::Context::addPolymeshObject() has no face table, in which case the volume is summed over the member primitives without any closure check.
         * \return Volume enclosed by the mesh.
         */
        [[nodiscard]] float getVolume() const;

        //-------- Mesh Topology Methods ---------- //

        //! Get the mesh vertex positions
        /**
         * Vertices are stored deduplicated in the object's local coordinate frame; this method applies the object's transformation matrix and returns them in global Cartesian coordinates.
         * \return Vector of vertex coordinates. Empty if the object carries no topology.
         */
        [[nodiscard]] std::vector<helios::vec3> getVertices() const;

        //! Get the mesh face table
        /**
         * Each entry holds three indices into the vertex array returned by \ref getVertices().
         * \return Vector of vertex index triples. Empty if the object carries no topology.
         */
        [[nodiscard]] std::vector<helios::int3> getFaces() const;

        //! Get the per-vertex normals of the mesh
        /**
         * Normals are stored in the object's local coordinate frame and are transformed by the inverse transpose of the object's transformation matrix before being returned, then renormalized. The inverse
         * transpose (rather than the matrix itself) is required so that normals remain perpendicular to the surface under non-uniform scaling.
         * \return Vector of unit vertex normals, parallel to \ref getVertices(). Empty if the mesh has no vertex normals, in which case consumers should fall back to the face normal.
         */
        [[nodiscard]] std::vector<helios::vec3> getVertexNormals() const;

        //! Get the per-vertex texture (u,v) coordinates of the mesh
        /**
         * \return Vector of texture coordinates, parallel to \ref getVertices(). Empty if the mesh has no texture coordinates.
         */
        [[nodiscard]] std::vector<helios::vec2> getVertexUV() const;

        //! Check whether the mesh carries per-vertex normals
        /**
         * \return True if vertex normals are present, false otherwise. When false, the face normal is the correct value for consumers to use.
         */
        [[nodiscard]] bool hasVertexNormals() const;

        //! Query where the mesh vertex normals came from
        /**
         * \return \ref NORMAL_SOURCE_AUTHORED if the normals were read from the source file, \ref NORMAL_SOURCE_COMPUTED if they were generated by \ref computeVertexNormals(), or \ref NORMAL_SOURCE_NONE if
         * the mesh has no vertex normals.
         */
        [[nodiscard]] helios::VertexNormalSource getVertexNormalSource() const;

        //! Get the number of vertices in the mesh
        [[nodiscard]] size_t getVertexCount() const;

        //! Get the number of faces in the mesh
        [[nodiscard]] size_t getFaceCount() const;

        //! Get the index of the mesh face corresponding to a member primitive
        /**
         * \param[in] UUID Universally unique identifier of a primitive belonging to this object.
         * \return Index into the face table returned by \ref getFaces().
         */
        [[nodiscard]] size_t getFaceIndexForPrimitive(uint UUID) const;

        //! Get the UUID of the primitive corresponding to a mesh face
        /**
         * \param[in] face_index Index into the face table returned by \ref getFaces().
         * \return Universally unique identifier of the corresponding primitive.
         */
        [[nodiscard]] uint getPrimitiveUUIDForFace(size_t face_index) const;

        //! Compute per-vertex normals for the mesh by area-weighted averaging of adjacent face normals
        /**
         * The OBJ and PLY file loaders call this automatically for a mesh whose source file did not supply normals, blending across every edge so that the mesh's shared-vertex topology is unchanged. Call it explicitly for a mesh assembled programmatically, or to regenerate normals at a different crease angle.
         * Faces meeting at an angle greater than the crease angle are treated as a hard edge and do not contribute to each other's shared vertex normal, so the crease remains sharp. Calling this method
         * replaces any existing vertex normals and sets the normal source to \ref NORMAL_SOURCE_COMPUTED.
         * \param[in] crease_angle_degrees Angle (in degrees) between adjacent face normals above which the shared edge is treated as a hard crease.
         */
        void computeVertexNormals(float crease_angle_degrees);

        //! Check whether the mesh surface is closed (every edge is shared by exactly two faces)
        /**
         * \return True if the mesh is closed, false if any boundary edge exists.
         */
        [[nodiscard]] bool isClosed() const;

        //! Get the boundary edges of the mesh
        /**
         * A boundary edge is an edge referenced by exactly one face.
         * \return Vector of vertex index pairs, each identifying one boundary edge.
         */
        [[nodiscard]] std::vector<helios::int2> getBoundaryEdges() const;

        //! Get the connected components of the mesh
        /**
         * Two faces belong to the same component if they share at least one vertex.
         * \return Vector of components, each a vector of face indices.
         */
        [[nodiscard]] std::vector<std::vector<size_t>> getConnectedComponents() const;

        //! Get the total surface area of the mesh faces
        /**
         * \return Sum of the areas of all faces, in global coordinates.
         */
        [[nodiscard]] float getSurfaceArea() const;

    protected:
        //! Default constructor
        /**
         * \note This constructor is private and should not be used.
         */
        Polymesh(uint a_OID, const std::vector<uint> &a_UUIDs, const char *a_texturefile, helios::Context *a_context);

        //! Repair the face table after a member primitive has been deleted
        /**
         * Removes the face corresponding to the deleted primitive, drops any vertex left unreferenced by the remaining faces, and reindexes the surviving faces so the topology remains valid and queryable.
         * \note Repairing a hole in this way makes the area-weighted vertex normals adjacent to the new boundary subtly incorrect, because the face that contributed to them no longer exists. Call
         * \ref computeVertexNormals() again if exact normals are required after deleting primitives.
         * \param[in] UUID Universally unique identifier of the primitive that was removed.
         */
        void onChildPrimitiveDeleted(uint UUID) override;

        //! Repair the face table after several member primitives have been deleted
        /**
         * Equivalent to calling \ref onChildPrimitiveDeleted() for each primitive, but removes all of the corresponding faces and compacts the vertex array in a single pass rather than once per primitive.
         * \param[in] UUIDs Universally unique identifiers of the primitives that were removed.
         */
        void onChildPrimitivesDeleted(const std::vector<uint> &UUIDs) override;

        //! Remove a set of faces from the mesh, drop any vertex left unreferenced, and reindex the remainder
        /**
         * \param[in] remove_face Flag per face indicating whether it should be removed (parallel to `faces`).
         */
        void removeFacesAndCompact(const std::vector<bool> &remove_face);

        //! Set the indexed face set for the mesh
        /**
         * \param[in] a_vertices Vertex positions in global coordinates (converted to the object-local frame internally).
         * \param[in] a_faces Vertex index triples.
         * \param[in] a_face_UUIDs UUID of the primitive corresponding to each face (parallel to a_faces).
         * \param[in] a_vertex_normals Per-vertex normals in global coordinates, or empty if the source supplied none.
         * \param[in] a_vertex_uv Per-vertex texture coordinates, or empty if the source supplied none.
         * \param[in] a_normal_source Provenance of the supplied normals.
         */
        void setTopology(const std::vector<helios::vec3> &a_vertices, const std::vector<helios::int3> &a_faces, const std::vector<uint> &a_face_UUIDs, const std::vector<helios::vec3> &a_vertex_normals,
                         const std::vector<helios::vec2> &a_vertex_uv, helios::VertexNormalSource a_normal_source);

        //! Discard the cached vertex-to-face and face-to-face adjacency
        void invalidateAdjacency() const;

        //! Build the vertex-to-face adjacency if it is not already cached
        void buildAdjacency() const;

        //! Vertex positions, in the object-local coordinate frame
        std::vector<helios::vec3> vertices;

        //! Per-vertex normals in the object-local coordinate frame. Empty if the mesh has no vertex normals.
        std::vector<helios::vec3> vertex_normals;

        //! Per-vertex texture coordinates. Empty if the mesh has no texture coordinates.
        std::vector<helios::vec2> vertex_uv;

        //! Vertex index triples defining each mesh face
        std::vector<helios::int3> faces;

        //! UUID of the primitive corresponding to each face (parallel to `faces`)
        std::vector<uint> face_UUIDs;

        //! Map from member primitive UUID to its index in `faces`
        std::unordered_map<uint, size_t> UUID_to_face;

        //! Provenance of the values in `vertex_normals`
        helios::VertexNormalSource normal_source = helios::NORMAL_SOURCE_NONE;

        //! Lazily-built adjacency: for each vertex, the indices of the faces referencing it
        mutable std::vector<std::vector<size_t>> vertex_to_faces;

        //! Whether `vertex_to_faces` reflects the current face table
        mutable bool adjacency_valid = false;

        friend class CompoundObject;
        friend class Context;
    };

    //! Cone compound object class
    class Cone final : public CompoundObject {
    public:
        //! Cone destructor
        ~Cone() override = default;

        //! Get the Cartesian coordinates of each of the cone object nodes
        /**
         * \return Vector of Cartesian coordinates of cone object nodes (length = 2).
         */
        [[nodiscard]] std::vector<helios::vec3> getNodeCoordinates() const;

        //! Get the Cartesian coordinates of a cone object node
        /**
         * \param[in] node_index Index of the cone node. Either 0 for the cone base, or 1 for the cone apex.
         * \return Cartesian coordinate of the cone node center.
         */
        [[nodiscard]] helios::vec3 getNodeCoordinate(int node_index) const;

        //! Get the radius at each of the cone object nodes
        /**
         * The object transformation is applied, so the radii describe the cone as it is currently transformed rather than as it was constructed.
         * \return Vector of radii at cone object nodes (length = 2).
         */
        [[nodiscard]] std::vector<float> getNodeRadii() const;

        //! Get the radius of a cone object node
        /**
         * The object transformation is applied, so the radius describes the cone as it is currently transformed rather than as it was constructed.
         * \param[in] node_index Index of the cone node. Either 0 for the cone base, or 1 for the cone apex.
         * \return Radius of the cone node.
         */
        [[nodiscard]] float getNodeRadius(int node_index) const;

        //! Get the number of sub-triangle divisions of the cone object
        [[nodiscard]] uint getSubdivisionCount() const;

        //! Set the number of radial sub-triangle divisions
        /**
         * \param[in] subdiv Number of radial sub-triangle divisions.
         */
        void setSubdivisionCount(uint subdiv);

        //! Get a unit vector pointing in the direction of the cone central axis
        [[nodiscard]] helios::vec3 getAxisUnitVector() const;

        //! Get the length of the cone along the axial direction
        [[nodiscard]] float getLength() const;

        //! Method to scale the length of the cone
        /**
         * \param[in] S Scaling factor
         */
        void scaleLength(float S);

        //! Method to scale the girth of the cone
        /**
         * \param[in] S Scaling factor
         */
        void scaleGirth(float S);

        //! Get the volume of the cone object
        [[nodiscard]] float getVolume() const;

        //! Query whether the cone's surface has an analytically-defined normal
        /**
         * \return Always true. The lateral surface of a cone has a closed-form normal everywhere except at an apex of zero radius.
         */
        [[nodiscard]] bool hasAnalyticVertexNormals() const override {
            return true;
        }

        //! Get the analytic surface normals at each vertex of a member primitive
        /**
         * A vertex lying exactly on an apex of zero radius has no defined surface normal, and the face normal of the primitive is returned for that vertex instead.
         * \param[in] UUID Universally unique identifier of a primitive belonging to this cone.
         * \return Vector of unit vertex normals, in the vertex order of \ref helios::Context::getPrimitiveVertices(). Empty if the cone has zero length.
         */
        [[nodiscard]] std::vector<helios::vec3> getPrimitiveVertexNormals(uint UUID) const override;

        using CompoundObject::getPrimitiveVertexNormals;

        //! Query whether the object identifies which of its facets meet at each vertex
        /**
         * Always true: the facets of a cone are cells of a regular lattice in the shape's own parameters, so the vertices two neighbouring facets have in common are known exactly.
         * \return Always true.
         */
        [[nodiscard]] bool hasSharedVertexTopology() const override;

        //! Get the number of shared vertices in the tessellation
        /**
         * A cone is a single segment, so both weld modes give the same answer: one vertex per radial division at each of the two ends.
         * \param[in] weld_mode Granularity at which coincident vertices are treated as the same shared vertex.
         * \return Number of shared vertices. Zero if the object's facets were not all retained, in which case their lattice positions cannot be recovered.
         */
        [[nodiscard]] size_t getSharedVertexCount(helios::VertexWeldMode weld_mode) const override;

        //! Get the shared vertices that a facet's corners coincide with
        /**
         * A facet is located from its position in the object's primitive list, which the generator fills in lattice order. A textured object whose degenerate facets were discarded at creation, or any object a primitive has since been deleted from, no longer has that correspondence; the facet count is checked against the one the lattice implies and no topology is reported when they disagree.
         * \param[in] UUID Universally unique identifier of a primitive belonging to this object.
         * \param[in] weld_mode Granularity at which coincident vertices are treated as the same shared vertex.
         * \return The three shared vertex indices of this facet's corners, in the order given by \ref helios::Context::getPrimitiveVertices(). Empty if the object's facets were not all retained.
         */
        [[nodiscard]] std::vector<int> getPrimitiveSharedVertexIndices(uint UUID, helios::VertexWeldMode weld_mode) const override;

        //! Get the shared vertices for many facets at once
        /**
         * Locating a single facet requires a search through the object's primitive list, so resolving a whole object one facet at a time costs time quadratic in the number of facets. This overload indexes
         * the list once and is the one to use when walking an entire object.
         * \param[in] UUIDs Universally unique identifiers of primitives belonging to this object.
         * \param[in] weld_mode Granularity at which coincident vertices are treated as the same shared vertex.
         * \return Vector parallel to \p UUIDs, each entry holding one shared vertex index per vertex of the corresponding facet.
         */
        [[nodiscard]] std::vector<std::vector<int>> getPrimitiveSharedVertexIndices(const std::vector<uint> &UUIDs, helios::VertexWeldMode weld_mode) const override;

    protected:
        //! Default constructor
        /**
         * \note This constructor is private and should not be used.
         */
        Cone(uint a_OID, const std::vector<uint> &a_UUIDs, const vec3 &a_node0, const vec3 &a_node1, float a_radius0, float a_radius1, uint a_subdiv, const char *a_texturefile, helios::Context *a_context);

        //! Apply the object transformation to a radius stored in the object's local coordinate frame
        /**
         * \param[in] radius_local Radius as stored at construction, in the object-local frame.
         * \return The corresponding radius of the cone as it is currently transformed.
         */
        [[nodiscard]] float transformedRadius(float radius_local) const;

        std::vector<helios::vec3> nodes;
        std::vector<float> radii;

        uint subdiv;

        friend class CompoundObject;
        friend class Context;
    };


    //! Primitive class
    /**
     * All primitive objects inherit this class, and it provides functionality universal to all primitives.  There may be additional functionality associated with specific primitive elements.
     * @private
     */
    class Primitive {
    public:
        //! Virtual destructor
        /**
         * Make this a pure virtual destructor so that this class cannot be instantiated.
         */
        virtual ~Primitive() = 0;

        //! Method to get the Primitive universal unique identifier (UUID)
        /**
         * \return UUID of primitive
         */
        [[nodiscard]] uint getUUID() const;

        //! Method to get the Primitive type
        /**
         * \sa PrimitiveType
         */
        [[nodiscard]] PrimitiveType getType() const;

        //! Method to set the ID of the parent object the primitive belongs to (default is object 0)
        /**
         * \param[in] objID Identifier of primitive's parent object.
         */
        void setParentObjectID(uint objID);

        //! Method to return the ID of the parent object the primitive belongs to (default is object 0)
        [[nodiscard]] uint getParentObjectID() const;

        //! Method to return the surface area of a Primitive
        [[nodiscard]] virtual float getArea() const = 0;

        //! Method to return the normal vector of a Primitive
        [[nodiscard]] virtual helios::vec3 getNormal() const = 0;

        //! Method to return the Affine transformation matrix of a Primitive
        /**
         * \param[out] T 1D vector corresponding to Primitive transformation matrix
         */
        void getTransformationMatrix(float (&T)[16]) const;

        //! Method to set the Affine transformation matrix of a Primitive
        /**
         * \param[in] T 1D vector corresponding to Primitive transformation matrix
         */
        void setTransformationMatrix(float (&T)[16]);

        //! Method to return the (x,y,z) coordinates of the vertices of a Primitve
        [[nodiscard]] virtual std::vector<helios::vec3> getVertices() const = 0;

        //! Method to return the (x,y,z) coordinates of the Primitive centroid
        [[nodiscard]] virtual helios::vec3 getCenter() const = 0;

        //! Method to return the diffuse color of a Primitive
        [[nodiscard]] helios::RGBcolor getColor() const;

        //! Method to return the diffuse color of a Primitive
        [[nodiscard]] helios::RGBcolor getColorRGB() const;

        //! Method to return the diffuse color of a Primitive with transparency
        [[nodiscard]] helios::RGBAcolor getColorRGBA() const;

        //! Method to set the diffuse color of a Primitive
        /**
         * \param[in] color New color of primitive
         */
        void setColor(const helios::RGBcolor &color);

        //! Method to set the diffuse color of a Primitive with transparency
        /**
         * \param[in] color New color of primitive
         */
        void setColor(const helios::RGBAcolor &color);

        //! Method to check whether this primitive has texture data
        [[nodiscard]] bool hasTexture() const;

        //! Method to return the texture map file of a Primitive
        [[nodiscard]] std::string getTextureFile() const;

        //! Method to set the texture map file of a Primitive
        /**
         * \param[in] texture Path to texture file
         */
        void setTextureFile(const char *texture);

        //! Get u-v texture coordinates at primitive vertices
        /**
         *\return 2D vector of u-v texture coordinates
         */
        [[nodiscard]] std::vector<vec2> getTextureUV();


        //! Set u-v texture coordinates at primitive vertices
        /**
         *\param[in] uv vector of u-v texture coordinates
         */
        void setTextureUV(const std::vector<vec2> &uv);

        //! Override the color in the texture map, in which case the primitive will be colored by the constant RGB color, but will apply the transparency channel in the texture to determine its shape
        void overrideTextureColor();

        //! Use the texture map to color the primitive rather than the constant RGB color. This is method reverses a previous call to overrideTextureColor(). Note that using the texture color is the default behavior.
        void useTextureColor();

        //! Check if color of texture map is overridden by the diffuse R-G-B color of the primitive
        [[nodiscard]] bool isTextureColorOverridden() const;

        //! Get fraction of primitive surface area that is non-transparent
        /**
         * \return Fraction of non-transparent area (=1 if primitive does not have a transparent texture).
         */
        [[nodiscard]] float getSolidFraction() const;

        //! Get fraction of primitive surface area that is non-transparent
        /**
         * \param[in] solidFraction Fraction of primitive surface area that is non-transparent
         */
        void setSolidFraction(float solidFraction);

        //! Method to transform a Primitive based on a transformation matrix
        /**
         * \param[in] T 4x4 Affine transformation matrix.
         */
        void applyTransform(float (&T)[16]);

        //! Method to translate/shift a Primitive
        /**
         * \param[in] shift Distance to translate in (x,y,z) directions.
         */
        void translate(const helios::vec3 &shift);

        //! Method to rotate a Primitive about the x-, y-, or z-axis
        /**
         * \param[in] rotation_radians Rotation angle in radians.
         * \param[in] rotation_axis_xyz_string Axis about which to rotate (must be one of x, y, z )
         */
        virtual void rotate(float rotation_radians, const char *rotation_axis_xyz_string) = 0;

        //! Method to rotate a Primitive about an arbitrary axis passing through the origin.
        /**
         * \param[in] rotation_radians Rotation angle in radians.
         * \param[in] rotation_axis_vector Vector describing axis about which to rotate.
         */
        virtual void rotate(float rotation_radians, const helios::vec3 &rotation_axis_vector) = 0;

        //! Method to rotate a Primitive about an arbitrary line (not necessarily passing through the origin)
        /**
         * \param[in] rotation_radians Rotation angle in radians.
         * \param[in] origin Cartesian coordinate of the base/origin of rotation axis.
         * \param[in] rotation_axis_vector Vector describing the direction of the axis about which to rotate.
         */
        virtual void rotate(float rotation_radians, const helios::vec3 &origin, const helios::vec3 &rotation_axis_vector) = 0;

        //! Method to scale the dimensions of a Primitive about the origin
        /**
         * \param[in] S Scaling factor
         */
        void scale(const helios::vec3 &S);

        //! Method to scale the dimensions of a Primitive about an arbitrary point
        /**
         * \param[in] S Scaling factor
         * \param[in] point Cartesian coordinates of the point about which to scale
         */
        void scale(const helios::vec3 &S, const helios::vec3 &point);

        //-------- Primitive Data Methods ---------- //

        //! Add data value associated with a primitive element
        /**
         * \tparam T Primitive data type
         * \param[in] label Name/label associated with data
         * \param[in] data Primitive data value (scalar)
         */
        template<typename T>
        void setPrimitiveData(const char *label, const T &data) {
            static_assert(std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, vec2> || std::is_same_v<T, vec3> || std::is_same_v<T, vec4> || std::is_same_v<T, int2> ||
                                  std::is_same_v<T, int3> || std::is_same_v<T, int4> || std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>,
                          "Primitive::setPrimitiveData() was called with an unsupported type.");

            if constexpr (std::is_same_v<T, int>) {
                primitive_data_int[label] = {data};
                primitive_data_types[label] = HELIOS_TYPE_INT;
            } else if constexpr (std::is_same_v<T, uint>) {
                primitive_data_uint[label] = {data};
                primitive_data_types[label] = HELIOS_TYPE_UINT;
            } else if constexpr (std::is_same_v<T, float>) {
                primitive_data_float[label] = {data};
                primitive_data_types[label] = HELIOS_TYPE_FLOAT;
            } else if constexpr (std::is_same_v<T, double>) {
                primitive_data_double[label] = {data};
                primitive_data_types[label] = HELIOS_TYPE_DOUBLE;
            } else if constexpr (std::is_same_v<T, vec2>) {
                primitive_data_vec2[label] = {data};
                primitive_data_types[label] = HELIOS_TYPE_VEC2;
            } else if constexpr (std::is_same_v<T, vec3>) {
                primitive_data_vec3[label] = {data};
                primitive_data_types[label] = HELIOS_TYPE_VEC3;
            } else if constexpr (std::is_same_v<T, vec4>) {
                primitive_data_vec4[label] = {data};
                primitive_data_types[label] = HELIOS_TYPE_VEC4;
            } else if constexpr (std::is_same_v<T, int2>) {
                primitive_data_int2[label] = {data};
                primitive_data_types[label] = HELIOS_TYPE_INT2;
            } else if constexpr (std::is_same_v<T, int3>) {
                primitive_data_int3[label] = {data};
                primitive_data_types[label] = HELIOS_TYPE_INT3;
            } else if constexpr (std::is_same_v<T, int4>) {
                primitive_data_int4[label] = {data};
                primitive_data_types[label] = HELIOS_TYPE_INT4;
            } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                primitive_data_string[label] = {data};
                primitive_data_types[label] = HELIOS_TYPE_STRING;
            }
            markDirty();
        }

        //! Add data value associated with a primitive element
        /**
         * \tparam T Primitive data type
         * \param[in] label Name/label associated with data
         * \param[in] data Primitive data (vector)
         */
        template<typename T>
        void setPrimitiveData(const char *label, const std::vector<T> &data) {
            static_assert(std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, vec2> || std::is_same_v<T, vec3> || std::is_same_v<T, vec4> || std::is_same_v<T, int2> ||
                                  std::is_same_v<T, int3> || std::is_same_v<T, int4> || std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>,
                          "Primitive::setPrimitiveData() was called with an unsupported type.");

            if constexpr (std::is_same_v<T, int>) {
                primitive_data_int[label] = data;
                primitive_data_types[label] = HELIOS_TYPE_INT;
            } else if constexpr (std::is_same_v<T, uint>) {
                primitive_data_uint[label] = data;
                primitive_data_types[label] = HELIOS_TYPE_UINT;
            } else if constexpr (std::is_same_v<T, float>) {
                primitive_data_float[label] = data;
                primitive_data_types[label] = HELIOS_TYPE_FLOAT;
            } else if constexpr (std::is_same_v<T, double>) {
                primitive_data_double[label] = data;
                primitive_data_types[label] = HELIOS_TYPE_DOUBLE;
            } else if constexpr (std::is_same_v<T, vec2>) {
                primitive_data_vec2[label] = data;
                primitive_data_types[label] = HELIOS_TYPE_VEC2;
            } else if constexpr (std::is_same_v<T, vec3>) {
                primitive_data_vec3[label] = data;
                primitive_data_types[label] = HELIOS_TYPE_VEC3;
            } else if constexpr (std::is_same_v<T, vec4>) {
                primitive_data_vec4[label] = data;
                primitive_data_types[label] = HELIOS_TYPE_VEC4;
            } else if constexpr (std::is_same_v<T, int2>) {
                primitive_data_int2[label] = data;
                primitive_data_types[label] = HELIOS_TYPE_INT2;
            } else if constexpr (std::is_same_v<T, int3>) {
                primitive_data_int3[label] = data;
                primitive_data_types[label] = HELIOS_TYPE_INT3;
            } else if constexpr (std::is_same_v<T, int4>) {
                primitive_data_int4[label] = data;
                primitive_data_types[label] = HELIOS_TYPE_INT4;
            } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                primitive_data_string[label] = data;
                primitive_data_types[label] = HELIOS_TYPE_STRING;
            }
            markDirty();
        }

        //! Get data associated with a primitive element
        /**
         * \tparam T Primitive data type
         * \param[in] label Name/label associated with data
         * \param[out] data Primitive data structure
         */
        template<typename T>
        void getPrimitiveData(const char *label, T &data) const {
#ifdef HELIOS_DEBUG
            if (!doesPrimitiveDataExist(label)) {
                helios_runtime_error("ERROR (Primitive::getPrimitiveData): Primitive data " + std::string(label) + " does not exist for primitive " + std::to_string(UUID));
            }
#endif
            static_assert(std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, vec2> || std::is_same_v<T, vec3> || std::is_same_v<T, vec4> || std::is_same_v<T, int2> ||
                                  std::is_same_v<T, int3> || std::is_same_v<T, int4> || std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>,
                          "Primitive::getPrimitiveData() was called with an unsupported type.");

            HeliosDataType type = primitive_data_types.at(label);

            if constexpr (std::is_same_v<T, int>) {
                if (type == HELIOS_TYPE_INT) {
                    data = primitive_data_int.at(label).front();
                } else {
                    helios_runtime_error("ERROR (Primitive::getPrimitiveData): Attempted to get data for type int, but data " + std::string(label) + " for primitive " + std::to_string(UUID) + " does not have type int.");
                }
            } else if constexpr (std::is_same_v<T, uint>) {
                if (type == HELIOS_TYPE_UINT) {
                    data = primitive_data_uint.at(label).front();
                } else {
                    helios_runtime_error("ERROR (Primitive::getPrimitiveData): Attempted to get data for type uint, but data " + std::string(label) + " for primitive " + std::to_string(UUID) + " does not have type uint.");
                }
            } else if constexpr (std::is_same_v<T, float>) {
                if (type == HELIOS_TYPE_FLOAT) {
                    data = primitive_data_float.at(label).front();
                } else {
                    helios_runtime_error("ERROR (Primitive::getPrimitiveData): Attempted to get data for type float, but data " + std::string(label) + " for primitive " + std::to_string(UUID) + " does not have type float.");
                }
            } else if constexpr (std::is_same_v<T, double>) {
                if (type == HELIOS_TYPE_DOUBLE) {
                    data = primitive_data_double.at(label).front();
                } else {
                    helios_runtime_error("ERROR (Primitive::getPrimitiveData): Attempted to get data for type double, but data " + std::string(label) + " for primitive " + std::to_string(UUID) + " does not have type double.");
                }
            } else if constexpr (std::is_same_v<T, vec2>) {
                if (type == HELIOS_TYPE_VEC2) {
                    data = primitive_data_vec2.at(label).front();
                } else {
                    helios_runtime_error("ERROR (Primitive::getPrimitiveData): Attempted to get data for type vec2, but data " + std::string(label) + " for primitive " + std::to_string(UUID) + " does not have type vec2.");
                }
            } else if constexpr (std::is_same_v<T, vec3>) {
                if (type == HELIOS_TYPE_VEC3) {
                    data = primitive_data_vec3.at(label).front();
                } else {
                    helios_runtime_error("ERROR (Primitive::getPrimitiveData): Attempted to get data for type vec3, but data " + std::string(label) + " for primitive " + std::to_string(UUID) + " does not have type vec3.");
                }
            } else if constexpr (std::is_same_v<T, vec4>) {
                if (type == HELIOS_TYPE_VEC4) {
                    data = primitive_data_vec4.at(label).front();
                } else {
                    helios_runtime_error("ERROR (Primitive::getPrimitiveData): Attempted to get data for type vec4, but data " + std::string(label) + " for primitive " + std::to_string(UUID) + " does not have type vec4.");
                }
            } else if constexpr (std::is_same_v<T, int2>) {
                if (type == HELIOS_TYPE_INT2) {
                    data = primitive_data_int2.at(label).front();
                } else {
                    helios_runtime_error("ERROR (Primitive::getPrimitiveData): Attempted to get data for type int2, but data " + std::string(label) + " for primitive " + std::to_string(UUID) + " does not have type int2.");
                }
            } else if constexpr (std::is_same_v<T, int3>) {
                if (type == HELIOS_TYPE_INT3) {
                    data = primitive_data_int3.at(label).front();
                } else {
                    helios_runtime_error("ERROR (Primitive::getPrimitiveData): Attempted to get data for type int3, but data " + std::string(label) + " for primitive " + std::to_string(UUID) + " does not have type int3.");
                }
            } else if constexpr (std::is_same_v<T, int4>) {
                if (type == HELIOS_TYPE_INT4) {
                    data = primitive_data_int4.at(label).front();
                } else {
                    helios_runtime_error("ERROR (Primitive::getPrimitiveData): Attempted to get data for type int4, but data " + std::string(label) + " for primitive " + std::to_string(UUID) + " does not have type int4.");
                }
            } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                if (type == HELIOS_TYPE_STRING) {
                    data = primitive_data_string.at(label).front();
                } else {
                    helios_runtime_error("ERROR (Primitive::getPrimitiveData): Attempted to get data for type string, but data " + std::string(label) + " for primitive " + std::to_string(UUID) + " does not have type string.");
                }
            }
        }

        //! Get vector data associated with a primitive element
        /**
         * \tparam T Primitive data type
         * \param[in] label Name/label associated with data
         * \param[out] data Primitive data structure
         */
        template<typename T>
        void getPrimitiveData(const char *label, std::vector<T> &data) const {
#ifdef HELIOS_DEBUG
            if (!doesPrimitiveDataExist(label)) {
                helios_runtime_error("ERROR (Primitive::getPrimitiveData): Primitive data " + std::string(label) + " does not exist for primitive " + std::to_string(UUID));
            }
#endif
            static_assert(std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, vec2> || std::is_same_v<T, vec3> || std::is_same_v<T, vec4> || std::is_same_v<T, int2> ||
                                  std::is_same_v<T, int3> || std::is_same_v<T, int4> || std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>,
                          "Primitive::getPrimitiveData() was called with an unsupported type.");

            HeliosDataType type = primitive_data_types.at(label);

            if constexpr (std::is_same_v<T, int>) {
                if (type == HELIOS_TYPE_INT) {
                    data = primitive_data_int.at(label);
                } else {
                    helios_runtime_error("ERROR (Primitive::getPrimitiveData): Attempted to get data for type int, but data " + std::string(label) + " for primitive " + std::to_string(UUID) + " does not have type int.");
                }
            } else if constexpr (std::is_same_v<T, uint>) {
                if (type == HELIOS_TYPE_UINT) {
                    data = primitive_data_uint.at(label);
                } else {
                    helios_runtime_error("ERROR (Primitive::getPrimitiveData): Attempted to get data for type uint, but data " + std::string(label) + " for primitive " + std::to_string(UUID) + " does not have type uint.");
                }
            } else if constexpr (std::is_same_v<T, float>) {
                if (type == HELIOS_TYPE_FLOAT) {
                    data = primitive_data_float.at(label);
                } else {
                    helios_runtime_error("ERROR (Primitive::getPrimitiveData): Attempted to get data for type float, but data " + std::string(label) + " for primitive " + std::to_string(UUID) + " does not have type float.");
                }
            } else if constexpr (std::is_same_v<T, double>) {
                if (type == HELIOS_TYPE_DOUBLE) {
                    data = primitive_data_double.at(label);
                } else {
                    helios_runtime_error("ERROR (Primitive::getPrimitiveData): Attempted to get data for type double, but data " + std::string(label) + " for primitive " + std::to_string(UUID) + " does not have type double.");
                }
            } else if constexpr (std::is_same_v<T, vec2>) {
                if (type == HELIOS_TYPE_VEC2) {
                    data = primitive_data_vec2.at(label);
                } else {
                    helios_runtime_error("ERROR (Primitive::getPrimitiveData): Attempted to get data for type vec2, but data " + std::string(label) + " for primitive " + std::to_string(UUID) + " does not have type vec2.");
                }
            } else if constexpr (std::is_same_v<T, vec3>) {
                if (type == HELIOS_TYPE_VEC3) {
                    data = primitive_data_vec3.at(label);
                } else {
                    helios_runtime_error("ERROR (Primitive::getPrimitiveData): Attempted to get data for type vec3, but data " + std::string(label) + " for primitive " + std::to_string(UUID) + " does not have type vec3.");
                }
            } else if constexpr (std::is_same_v<T, vec4>) {
                if (type == HELIOS_TYPE_VEC4) {
                    data = primitive_data_vec4.at(label);
                } else {
                    helios_runtime_error("ERROR (Primitive::getPrimitiveData): Attempted to get data for type vec4, but data " + std::string(label) + " for primitive " + std::to_string(UUID) + " does not have type vec4.");
                }
            } else if constexpr (std::is_same_v<T, int2>) {
                if (type == HELIOS_TYPE_INT2) {
                    data = primitive_data_int2.at(label);
                } else {
                    helios_runtime_error("ERROR (Primitive::getPrimitiveData): Attempted to get data for type int2, but data " + std::string(label) + " for primitive " + std::to_string(UUID) + " does not have type int2.");
                }
            } else if constexpr (std::is_same_v<T, int3>) {
                if (type == HELIOS_TYPE_INT3) {
                    data = primitive_data_int3.at(label);
                } else {
                    helios_runtime_error("ERROR (Primitive::getPrimitiveData): Attempted to get data for type int3, but data " + std::string(label) + " for primitive " + std::to_string(UUID) + " does not have type int3.");
                }
            } else if constexpr (std::is_same_v<T, int4>) {
                if (type == HELIOS_TYPE_INT4) {
                    data = primitive_data_int4.at(label);
                } else {
                    helios_runtime_error("ERROR (Primitive::getPrimitiveData): Attempted to get data for type int4, but data " + std::string(label) + " for primitive " + std::to_string(UUID) + " does not have type int4.");
                }
            } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                if (type == HELIOS_TYPE_STRING) {
                    data = primitive_data_string.at(label);
                } else {
                    helios_runtime_error("ERROR (Primitive::getPrimitiveData): Attempted to get data for type string, but data " + std::string(label) + " for primitive " + std::to_string(UUID) + " does not have type string.");
                }
            }
        }

        //! Get the Helios data type of primitive data
        /**
         * \param[in] label Name/label associated with data
         * \return Helios data type of primitive data
         * \sa HeliosDataType
         */
        HeliosDataType getPrimitiveDataType(const char *label) const;

        //! Get the size/length of primitive data
        /**
         * \param[in] label Name/label associated with data
         * \return Size/length of primitive data array
         */
        uint getPrimitiveDataSize(const char *label) const;

        //! Check if primitive data 'label' exists
        /**
         * \param[in] label Name/label associated with data
         * \return True/false
         */
        bool doesPrimitiveDataExist(const char *label) const;

        //! Clear the primitive data for this primitive
        /**
         * \param[in] label Name/label associated with data
         */
        void clearPrimitiveData(const char *label);

        //! Return labels for all primitive data for this particular primitive
        [[nodiscard]] std::vector<std::string> listPrimitiveData() const;

    protected:
        //! Unique universal identifier
        uint UUID;

        //! Type of primitive element (e.g., patch, triangle, etc.)
        PrimitiveType prim_type;

        //! Identifier of parent object (default is object 0)
        uint parent_object_ID;

        //! Check whether this primitive is locked against individual transformation by the compound object it belongs to
        /**
         * A primitive that belongs to no object, or that belongs to a deformable object such as a \ref helios::Polymesh "Polymesh", may be transformed individually. See \ref CompoundObject::isDeformable().
         * \return True if individual transformation should be refused.
         */
        [[nodiscard]] bool isTransformLockedByParentObject() const;

        //! Notify a deformable parent object that this primitive has been transformed, so it can update any geometry of its own that must follow
        void syncParentObjectAfterTransform() const;

        //! Reference to material containing color and texture properties
        /** Material ID 0 is the default material. Use Context methods to query/modify material properties. */
        uint materialID;

        //! Pointer to the parent Context (for material access in deprecated member methods)
        Context *context_ptr;

        //! Affine transformation matrix
        float transform[16];

        //! (u,v) texture coordinates
        std::vector<vec2> uv;

        //! fraction of surface area that is solid material (i.e., non-transparent)
        float solid_fraction;

        //! Index of the image that gives the primitive its color into Context::color_texture_files, where 0 means that its texture does (see Context::setPrimitiveColorTexture())
        uint color_texture_ID = 0;

        //! Index of the primitive's class map into Context::spectral_texture_class_maps, where 0 means that it has no spectral texture (see Context::setPrimitiveSpectralTexture())
        uint spectral_class_map_ID = 0;

        //! Index of the primitive's spectral palette into Context::spectral_palettes, which is 0 exactly when spectral_class_map_ID is 0
        uint spectral_palette_ID = 0;

        //! flag to indicate state of primitive has been changed
        bool dirty_flag;

        //! Process-wide clock that modification stamps are read from (see Context::getModifiedUUIDs())
        /**
         * Shared by every Context, so that a stamp can be taken in a primitive's constructor, before the primitive knows its
         * Context. A modification only reads it, so that primitives modified from parallel loops do not contend for it; only
         * Context::getModifiedUUIDs() advances it.
         */
        static std::atomic<uint64_t> modification_clock;

        //! The clock's value when the primitive was created, last marked dirty, or last hidden or shown (see Context::getModifiedUUIDs())
        uint64_t modification_stamp = modification_clock.load(std::memory_order_relaxed);

        //! Record that the primitive changed now, for Context::getModifiedUUIDs(), without marking it dirty
        void stampModification();

        //! Set dirty_flag and advance the parent Context's geometry revision (see Context::getGeometryRevision())
        void markDirty();

        //! Mark the primitive dirty and also advance the parent Context's shape revision (see Context::getShapeRevision()). Called by mutators that change the primitive's vertices, transform, texture mapping, or solid fraction.
        void markShapeModified();

        std::map<std::string, HeliosDataType> primitive_data_types;
        std::map<std::string, std::vector<int>> primitive_data_int;
        std::map<std::string, std::vector<uint>> primitive_data_uint;
        std::map<std::string, std::vector<float>> primitive_data_float;
        std::map<std::string, std::vector<double>> primitive_data_double;
        std::map<std::string, std::vector<vec2>> primitive_data_vec2;
        std::map<std::string, std::vector<vec3>> primitive_data_vec3;
        std::map<std::string, std::vector<vec4>> primitive_data_vec4;
        std::map<std::string, std::vector<int2>> primitive_data_int2;
        std::map<std::string, std::vector<int3>> primitive_data_int3;
        std::map<std::string, std::vector<int4>> primitive_data_int4;
        std::map<std::string, std::vector<std::string>> primitive_data_string;
        std::map<std::string, std::vector<bool>> primitive_data_bool;

        bool ishidden = false;

        friend class Context;
    };


    //! Rectangular geometric object
    /**
     * Position is given with respect to its center. Patches can only be added through the Context member method \ref Context::addPatch().
     * \image html doc/images/Patch.png "Sample image of a Patch." width=3cm
     * @private
     */
    class Patch : public Primitive {
    public:
        //! Patch destructor
        ~Patch() override = default;

        //! Get the primitive surface area
        /**
         * \return Surface area of the Patch.
         */
        [[nodiscard]] float getArea() const override;

        //! Get a unit vector normal to the primitive surface
        /**
         * \return Unit vector normal to the surface of the Patch.
         */
        [[nodiscard]] helios::vec3 getNormal() const override;

        //! Method to return the (x,y,z) coordinates of the vertices of a Primitive
        /**
         * \return Vector containing four sets of the (x,y,z) coordinates of each vertex.
         */
        [[nodiscard]] std::vector<helios::vec3> getVertices() const override;

        //! Get the size of the Patch in x- and y-directions
        /**
         * \return vec2 describing the length and width of the Patch.
         */
        [[nodiscard]] helios::vec2 getSize() const;

        //! Get the (x,y,z) coordinates of the Patch center point
        /**
         * \return vec3 describing (x,y,z) coordinate of Patch center.
         */
        [[nodiscard]] helios::vec3 getCenter() const override;

        //! Method to rotate a Primitive about the x-, y-, or z-axis
        /**
         * \param[in] rotation_radians Rotation angle in radians.
         * \param[in] rotation_axis_xyz_string Axis about which to rotate (must be one of x, y, z )
         */
        void rotate(float rotation_radians, const char *rotation_axis_xyz_string) override;

        //! Method to rotate a Primitive about an arbitrary axis passing through the origin
        /**
         * \param[in] rotation_radians Rotation angle in radians.
         * \param[in] rotation_axis_vector Vector describing axis about which to rotate.
         */
        void rotate(float rotation_radians, const helios::vec3 &rotation_axis_vector) override;

        //! Method to rotate a Primitive about an arbitrary line (not necessarily passing through the origin)
        /**
         * \param[in] rotation_radians Rotation angle in radians.
         * \param[in] origin Cartesian coordinate of the base/origin of rotation axis.
         * \param[in] rotation_axis_vector Vector describing the direction of the axis about which to rotate.
         */
        void rotate(float rotation_radians, const helios::vec3 &origin, const helios::vec3 &rotation_axis_vector) override;

    protected:
        //! Patch constructor - colored by RGBcolor
        /**
         * \note This constructor is private and should not be used.
         * \param[in] color RGB color of the Patch.
         * \param[in] parent_objID Identifier of the parent compound object.
         * \param[in] UUID Unique universal identifier.
         */
        Patch(const helios::RGBAcolor &color, uint parent_objID, uint UUID);

        //! Patch constructor - colored by texture map
        /**
         * \note This constructor is private and should not be used.
         * \param[in] texturefile Path to texture image.
         * \param[in] solid_fraction Fraction of the Patch surface area that is solid material.
         * \param[in] parent_objID Identifier of the parent compound object.
         * \param[in] UUID Unique universal identifier.
         */
        Patch(const char *texturefile, float solid_fraction, uint parent_objID, uint UUID);

        //! Patch constructor - colored by texture map with custom (u,v) coordinates
        /**
         * \note This constructor is private and should not be used.
         * \param[in] texturefile Path to texture image.
         * \param[in] uv Vector of (u,v) texture coordinates.
         * \param[in] textures Map of texture objects.
         * \param[in] parent_objID Identifier of the parent compound object.
         * \param[in] UUID Unique universal identifier.
         */
        Patch(const char *texturefile, const std::vector<helios::vec2> &uv, std::map<std::string, Texture> &textures, uint parent_objID, uint UUID);


        friend class Primitive;
        friend class Context;
    };

    //! Triangular geometric primitive object
    /**
     * A Triangle is specified by the positions of its three vertices. Triangles can only be added through the Context member method \ref Context::addTriangle().
     * \image html doc/images/Triangle.png "Sample image of a Triangle." width=3cm
     * @private
     */
    class Triangle : public Primitive {
    public:
        //! Triangle destructor
        ~Triangle() override = default;

        //! Get the primitive surface area
        /**
         * \return Surface area of the Triangle.
         */
        [[nodiscard]] float getArea() const override;

        //! Get a unit vector normal to the primitive surface
        /**
         * \return Unit vector normal to the surface of the Triangle.
         */
        [[nodiscard]] helios::vec3 getNormal() const override;

        //! Method to return the (x,y,z) coordinates of the vertices of a Primitive
        /**
         * \return Vector containing three sets of the (x,y,z) coordinates of each vertex.
         */
        [[nodiscard]] std::vector<helios::vec3> getVertices() const override;

        //! Method to return the (x,y,z) coordinates of a given Triangle vertex
        /**
         * \param[in] vertex_index Triangle vertex (0, 1, or 2)
         * \return (x,y,z) coordinates of triangle vertex
         */
        [[nodiscard]] helios::vec3 getVertex(int vertex_index) const;

        //! Method to return the (x,y,z) coordinates of a given Triangle's center (centroid)
        /**
         * \return (x,y,z) coordinates of triangle centroid
         */
        [[nodiscard]] helios::vec3 getCenter() const override;

        //! Method to rotate a Primitive about the x-, y-, or z-axis
        /**
         * \param[in] rotation_radians Rotation angle in radians.
         * \param[in] rotation_axis_xyz_string Axis about which to rotate (must be one of x, y, z )
         */
        void rotate(float rotation_radians, const char *rotation_axis_xyz_string) override;

        //! Method to rotate a Primitive about an arbitrary axis passing through the origin
        /**
         * \param[in] rotation_radians Rotation angle in radians.
         * \param[in] rotation_axis_vector Vector describing axis about which to rotate.
         */
        void rotate(float rotation_radians, const helios::vec3 &rotation_axis_vector) override;

        //! Method to rotate a Primitive about an arbitrary line (not necessarily passing through the origin)
        /**
         * \param[in] rotation_radians Rotation angle in radians.
         * \param[in] origin Cartesian coordinate of the base/origin of rotation axis.
         * \param[in] rotation_axis_vector Vector describing the direction of the axis about which to rotate.
         */
        void rotate(float rotation_radians, const helios::vec3 &origin, const helios::vec3 &rotation_axis_vector) override;

        //! Manually set the Triangle vertices
        /**
         * \param[in] vertex0 Cartesian coordinate of triangle vertex 0.
         * \param[in] vertex1 Cartesian coordinate of triangle vertex 1.
         * \param[in] vertex2 Cartesian coordinate of triangle vertex 2.
         */
        void setVertices(const helios::vec3 &vertex0, const helios::vec3 &vertex1, const helios::vec3 &vertex2);

    private:
        //! Triangle constructor - constant color
        /**
         * \note This constructor is private and should not be used.
         * \param[in] vertex0 Cartesian coordinate of triangle vertex 0.
         * \param[in] vertex1 Cartesian coordinate of triangle vertex 1.
         * \param[in] vertex2 Cartesian coordinate of triangle vertex 2.
         * \param[in] color RGB color of the Triangle.
         * \param[in] parent_objID Identifier of the parent compound object.
         * \param[in] UUID Unique universal identifier.
         */
        Triangle(const helios::vec3 &vertex0, const helios::vec3 &vertex1, const helios::vec3 &vertex2, const helios::RGBAcolor &color, uint parent_objID, uint UUID);

        //! Triangle constructor - texture map with known solid fraction
        /**
         * \note This constructor is private and should not be used.
         * \param[in] vertex0 Cartesian coordinate of triangle vertex 0.
         * \param[in] vertex1 Cartesian coordinate of triangle vertex 1.
         * \param[in] vertex2 Cartesian coordinate of triangle vertex 2.
         * \param[in] uv Vector of (u,v) texture coordinates.
         * \param[in] texturefile Path to texture image.
         * \param[in] solid_fraction Fraction of the Triangle surface area that is solid material.
         * \param[in] parent_objID Identifier of the parent compound object.
         * \param[in] UUID Unique universal identifier.
         */
        Triangle(const helios::vec3 &vertex0, const helios::vec3 &vertex1, const helios::vec3 &vertex2, const char *texturefile, const std::vector<helios::vec2> &uv, float solid_fraction, uint parent_objID, uint UUID);

        //! Triangle constructor - texture map with solid fraction to be computed
        /**
         * \note This constructor is private and should not be used.
         * \param[in] vertex0 Cartesian coordinate of triangle vertex 0.
         * \param[in] vertex1 Cartesian coordinate of triangle vertex 1.
         * \param[in] vertex2 Cartesian coordinate of triangle vertex 2.
         * \param[in] texturefile Path to texture image.
         * \param[in] uv Vector of (u,v) texture coordinates.
         * \param[in] textures Map of texture objects.
         * \param[in] parent_objID Identifier of the parent compound object.
         * \param[in] UUID Unique universal identifier.
         */
        Triangle(const helios::vec3 &vertex0, const helios::vec3 &vertex1, const helios::vec3 &vertex2, const char *texturefile, const std::vector<helios::vec2> &uv, std::map<std::string, Texture> &textures, uint parent_objID, uint UUID);

        void makeTransformationMatrix(const helios::vec3 &vertex0, const helios::vec3 &vertex1, const helios::vec3 &vertex2);

        bool edgeFunction(const helios::vec2 &a, const helios::vec2 &b, const helios::vec2 &c);

        friend class Primitive;
        friend class Context;
    };

    //! Parallelpiped geometric object filled with a participating medium
    /** Position is given with respect to its center. Voxels can only be added through the Context member method \ref Context::addVoxel().
     @private
     */
    class Voxel : public Primitive {
    public:
        //! Voxel destructor
        ~Voxel() override = default;

        //! Get the primitive surface area
        /**
         * \return Surface area of the Voxel.
         */
        [[nodiscard]] float getArea() const override;

        //! This method is not used for a Voxel
        [[nodiscard]] helios::vec3 getNormal() const override;

        //! Method to return the (x,y,z) coordinates of the vertices of a Primitve
        /**
         * \return Vector containing eight sets of the (x,y,z) coordinates of each vertex.
         */
        [[nodiscard]] std::vector<helios::vec3> getVertices() const override;

        //! Method to return the Volume of a Voxel
        /**
         * \return Volume of the Voxel.
         */
        float getVolume();

        //! Get the (x,y,z) coordinates of the Voxel center point
        /**
         * \return vec3 describing (x,y,z) coordinate of Voxel center.
         */
        [[nodiscard]] helios::vec3 getCenter() const override;

        //! Get the size of the Voxel in x-, y-, and z-directions
        /**
         * \return vec3 describing the length, width and depth of the Voxel.
         */
        [[nodiscard]] helios::vec3 getSize() const;

        //! Method to rotate a Primitive about the x-, y-, or z-axis
        /**
         * \param[in] rotation_radians Rotation angle in radians.
         * \param[in] rotation_axis_xyz_string Axis about which to rotate (must be one of x, y, z )
         */
        void rotate(float rotation_radians, const char *rotation_axis_xyz_string) override;

        //! Method to rotate a Primitive about an arbitrary axis passing through the origin
        /**
         * \param[in] rotation_radians Rotation angle in radians.
         * \param[in] rotation_axis_vector Vector describing axis about which to rotate.
         */
        void rotate(float rotation_radians, const helios::vec3 &rotation_axis_vector) override;


        //! Method to rotate a Primitive about an arbitrary line (not necessarily passing through the origin)
        /**
         * \param[in] rotation_radians Rotation angle in radians.
         * \param[in] origin Cartesian coordinate of the base/origin of rotation axis.
         * \param[in] rotation_axis_vector Vector describing the direction of the axis about which to rotate.
         */
        void rotate(float rotation_radians, const helios::vec3 &origin, const helios::vec3 &rotation_axis_vector) override;

    protected:
        //! Voxel constructors
        /**
         * \note This constructor is private and should not be used.
         * \param[in] color RGB color of the Voxel.
         * \param[in] parent_objID Identifier of the parent compound object.
         * \param[in] UUID Unique universal identifier.
         */
        Voxel(const helios::RGBAcolor &color, uint parent_objID, uint UUID);

        friend class Primitive;
        friend class Context;
    };

    //! Class for parsing XML input files
    class XMLparser {
    public:
        //! Parse vector data of type 'float' within an XML tag
        /**
         * \param[in] node_data PUGI XML node for tag containing vector data
         * \param[out] data Vector data parsed from XML node
         * \return 0 if parsing was successful, 1 if tag/node did not exist or was empty, 2 if tag/node contained invalid data that could not be converted properly.
         */
        static int parse_data_float(const pugi::xml_node &node_data, std::vector<float> &data);

        //! Parse vector data of type 'double' within an XML tag
        /**
         * \param[in] node_data PUGI XML node for tag containing vector data
         * \param[out] data Vector data parsed from XML node
         * \return 0 if parsing was successful, 1 if tag/node did not exist or was empty, 2 if tag/node contained invalid data that could not be converted properly.
         */
        static int parse_data_double(const pugi::xml_node &node_data, std::vector<double> &data);

        //! Parse vector data of type 'int' within an XML tag
        /**
         * \param[in] node_data PUGI XML node for tag containing vector data
         * \param[out] data Vector data parsed from XML node
         * \return 0 if parsing was successful, 1 if tag/node did not exist or was empty, 2 if tag/node contained invalid data that could not be converted properly.
         */
        static int parse_data_int(const pugi::xml_node &node_data, std::vector<int> &data);

        //! Parse vector data of type 'uint' within an XML tag
        /**
         * \param[in] node_data PUGI XML node for tag containing vector data
         * \param[out] data Vector data parsed from XML node
         * \return 0 if parsing was successful, 1 if tag/node did not exist or was empty, 2 if tag/node contained invalid data that could not be converted properly.
         */
        static int parse_data_uint(const pugi::xml_node &node_data, std::vector<uint> &data);

        //! Parse vector data of type 'string' within an XML tag
        /**
         * \param[in] node_data PUGI XML node for tag containing vector data
         * \param[out] data Vector data parsed from XML node
         * \return 0 if parsing was successful, 1 if tag/node did not exist or was empty, 2 if tag/node contained invalid data that could not be converted properly.
         */
        static int parse_data_string(const pugi::xml_node &node_data, std::vector<std::string> &data);

        //! Parse vector data of type 'vec2' within an XML tag
        /**
         * \param[in] node_data PUGI XML node for tag containing vector data
         * \param[out] data Vector data parsed from XML node
         * \return 0 if parsing was successful, 1 if tag/node did not exist or was empty, 2 if tag/node contained invalid data that could not be converted properly.
         */
        static int parse_data_vec2(const pugi::xml_node &node_data, std::vector<vec2> &data);

        //! Parse vector data of type 'vec3' within an XML tag
        /**
         * \param[in] node_data PUGI XML node for tag containing vector data
         * \param[out] data Vector data parsed from XML node
         * \return 0 if parsing was successful, 1 if tag/node did not exist or was empty, 2 if tag/node contained invalid data that could not be converted properly.
         */
        static int parse_data_vec3(const pugi::xml_node &node_data, std::vector<vec3> &data);

        //! Parse vector data of type 'vac4' within an XML tag
        /**
         * \param[in] node_data PUGI XML node for tag containing vector data
         * \param[out] data Vector data parsed from XML node
         * \return 0 if parsing was successful, 1 if tag/node did not exist or was empty, 2 if tag/node contained invalid data that could not be converted properly.
         */
        static int parse_data_vec4(const pugi::xml_node &node_data, std::vector<vec4> &data);

        //! Parse vector data of type 'int2' within an XML tag
        /**
         * \param[in] node_data PUGI XML node for tag containing vector data
         * \param[out] data Vector data parsed from XML node
         * \return 0 if parsing was successful, 1 if tag/node did not exist or was empty, 2 if tag/node contained invalid data that could not be converted properly.
         */
        static int parse_data_int2(const pugi::xml_node &node_data, std::vector<int2> &data);

        //! Parse vector data of type 'int3' within an XML tag
        /**
         * \param[in] node_data PUGI XML node for tag containing vector data
         * \param[out] data Vector data parsed from XML node
         * \return 0 if parsing was successful, 1 if tag/node did not exist or was empty, 2 if tag/node contained invalid data that could not be converted properly.
         */
        static int parse_data_int3(const pugi::xml_node &node_data, std::vector<int3> &data);

        //! Parse vector data of type 'int4' within an XML tag
        /**
         * \param[in] node_data PUGI XML node for tag containing vector data
         * \param[out] data Vector data parsed from XML node
         * \return 0 if parsing was successful, 1 if tag/node was empty, 2 if tag/node contained invalid data that could not be converted properly.
         */
        static int parse_data_int4(const pugi::xml_node &node_data, std::vector<int4> &data);

        //! Parse the value within an \<objID> (object ID) tag
        /**
         * \param[in] node_data PUGI XML node for tag containing vector data
         * \param[out] objID Object ID value parsed from XML node
         * \return 0 if parsing was successful, 1 if tag/node did not exist or was empty, 2 if tag/node contained invalid data that could not be converted properly.
         */
        static int parse_objID(const pugi::xml_node &node_data, uint &objID);

        //! Parse the value within a \<transform> (transformation matrix) tag
        /**
         * \param[in] node_data PUGI XML node for tag containing vector data
         * \param[out] transform Transformation matrix data parsed from XML node
         * \return 0 if parsing was successful, 1 if tag/node did not exist or was empty, 2 if tag/node contained invalid data that could not be converted properly, 3 if data was parsed successfully but tag did not contain 16 values.
         */
        static int parse_transform(const pugi::xml_node &node_data, float (&transform)[16]);

        //! Parse the value within an \<texture> (path to image texture) tag
        /**
         * \param[in] node_data PUGI XML node for tag containing vector data
         * \param[out] texture Path to image texture file parsed from XML node
         * \return 0 if parsing was successful, 1 if tag/node did not exist or was empty.
         */
        static int parse_texture(const pugi::xml_node &node_data, std::string &texture);

        //! Parse the value within a \<textureUV> (texture coordinates) tag
        /**
         * \param[in] node_data PUGI XML node for tag containing vector data
         * \param[out] uvs (u,v) texture coordinate data parsed from XML node
         * \return 0 if parsing was successful, 1 if tag/node did not exist or was empty, 2 if tag/node contained invalid data that could not be converted properly.
         */
        static int parse_textureUV(const pugi::xml_node &node_data, std::vector<vec2> &uvs);

        //! Parse the value within a \<solid_fraction> (primitive solid fraction) tag
        /**
         * \param[in] node_data PUGI XML node for tag containing vector data
         * \param[out] solid_fraction Primitive solid fraction value parsed from XML node
         * \return 0 if parsing was successful, 1 if tag/node did not exist or was empty, 2 if tag/node contained invalid data that could not be converted properly.
         */
        static int parse_solid_fraction(const pugi::xml_node &node_data, float &solid_fraction);

        //! Parse the value within a \<vertices> (primitive vertex coordinates) tag
        /**
         * \param[in] node_data PUGI XML node for tag containing vector data
         * \param[out] vertices (x,y,z) primitive vertex data parsed from XML node
         * \return 0 if parsing was successful, 1 if tag/node did not exist or was empty, 2 if tag/node contained invalid data that could not be converted properly.
         */
        static int parse_vertices(const pugi::xml_node &node_data, std::vector<float> &vertices);

        //! Parse the value within a \<subdivisions> (object sub-primitive resolution) tag
        /**
         * \param[in] node_data PUGI XML node for tag containing vector data
         * \param[out] subdivisions Scalar (uint) subdivisions value parsed from XML node
         * \return 0 if parsing was successful, 1 if tag/node did not exist or was empty, 2 if tag/node contained invalid data that could not be converted properly.
         */
        static int parse_subdivisions(const pugi::xml_node &node_data, uint &subdivisions);

        //! Parse the value within a \<subdivisions> (object sub-primitive resolution) tag
        /**
         * \param[in] node_data PUGI XML node for tag containing vector data
         * \param[out] subdivisions 2D (vec2) subdivisions parsed from XML node
         * \return 0 if parsing was successful, 1 if tag/node did not exist or was empty, 2 if tag/node contained invalid data that could not be converted properly.
         */
        static int parse_subdivisions(const pugi::xml_node &node_data, int2 &subdivisions);

        //! Parse the value within a \<subdivisions> (object sub-primitive resolution) tag
        /**
         * \param[in] node_data PUGI XML node for tag containing vector data
         * \param[out] subdivisions 3D (vec3) subdivisions parsed from XML node
         * \return 0 if parsing was successful, 1 if tag/node did not exist or was empty, 2 if tag/node contained invalid data that could not be converted properly.
         */
        static int parse_subdivisions(const pugi::xml_node &node_data, int3 &subdivisions);

        //! Parse the value within a \<texture_repeat> (tile object texture tiling count) tag
        /**
         * \param[in] node_data PUGI XML node for tag containing vector data
         * \param[out] texture_repeat 2D (int2) texture repeat count parsed from XML node
         * \return 0 if parsing was successful, 1 if tag/node did not exist or was empty, 2 if tag/node contained invalid data that could not be converted properly.
         * \note This tag is optional. Files written before it existed do not contain it, in which case a return value of 1 should be treated as the default repeat count of 1x1 rather than as an error.
         */
        static int parse_texture_repeat(const pugi::xml_node &node_data, int2 &texture_repeat);

        //! Parse the value within an \<adaptive_refinement> (adaptive tile object refinement parameters) tag
        /**
         * The tag contains five whitespace-separated values, in order: target x, target y, minimum sub-patch size, maximum sub-patch size, transition exponent.
         * \param[in] node_data PUGI XML node for tag containing vector data
         * \param[out] refinement Refinement parameters parsed from XML node
         * \return 0 if parsing was successful, 1 if tag/node did not exist or was empty, 2 if tag/node contained invalid data that could not be converted properly, 3 if it contained fewer than five values.
         */
        static int parse_adaptive_refinement(const pugi::xml_node &node_data, AdaptiveTileRefinement &refinement);

        //! Parse the value within a \<nodes> (coordinates defining nodes of a tube or cone) tag
        /**
         * \param[in] node_data PUGI XML node for tag containing vector data
         * \param[out] nodes Vector of node coordinate data parsed from XML node
         * \return 0 if parsing was successful, 1 if tag/node did not exist or was empty, 2 if tag/node contained invalid data that could not be converted properly.
         */
        static int parse_nodes(const pugi::xml_node &node_data, std::vector<vec3> &nodes);

        //! Parse the value within a \<radius> (radius at nodes of a tube or cone) tag
        /**
         * \param[in] node_data PUGI XML node for tag containing vector data
         * \param[out] radius Vector of radii at nodes parsed from XML node
         * \return 0 if parsing was successful, 1 if tag/node did not exist or was empty, 2 if tag/node contained invalid data that could not be converted properly.
         */
        static int parse_radius(const pugi::xml_node &node_data, std::vector<float> &radius);
    };

    //! Stores the state associated with simulation
    /** The Context provides an interface to global information about the application environment.   It allows access to application-level operations such as adding geometry, running models, and visualization. After creation, the Context must first
     * be initialized via a call to initializeContext(), after which geometry and models can be added and simulated.
     */
    class Context {
        friend class Primitive; // Allow Primitive methods to access private material data
        friend class CompoundObject; // Allow CompoundObject to apply bulk transforms to the primitives it owns

    private:

        //! Add a translation to the transformation matrices of a set of primitives, bypassing the parent-object transform lock
        /**
         * Applies the shift directly to the translation column of each primitive's matrix, which is what
         * left-multiplying by a translation matrix does for an affine transform, and does it with a single
         * lookup per primitive.
         *
         * Intended for CompoundObject::translate(), which moves the primitives it owns. Primitive::translate()
         * and Primitive::applyTransform() deliberately refuse to move a primitive that belongs to a compound
         * object, so they cannot be used here; the object is the thing entitled to move them.
         *
         * \param[in] UUIDs Unique universal identifiers of the primitives to translate. UUIDs that do not exist are skipped.
         * \param[in] shift Distance to translate by.
         * @private
         */
        void translateObjectPrimitives_private(const std::vector<uint> &UUIDs, const vec3 &shift);

        //---------- PRIMITIVE/OBJECT HELIOS::VECTORS ----------------//

        //! Get a pointer to a Primitive element from the Context
        /**
         * \param[in] UUID Unique universal identifier (UUID) of primitive element
         * @private
         */
        [[nodiscard]] Primitive *getPrimitivePointer_private(uint UUID) const;

        //! Get a pointer to a Patch from the Context
        /**
         * \param[in] UUID Unique universal identifier (UUID) of Patch
         * @private
         */
        [[nodiscard]] Patch *getPatchPointer_private(uint UUID) const;


        //! Get a pointer to a Triangle from the Context
        /**
         * \param[in] UUID Unique universal identifier (UUID) of Triangle
         * @private
         */
        [[nodiscard]] Triangle *getTrianglePointer_private(uint UUID) const;

        //! Get a pointer to a Voxel from the Context
        /**
         * \param[in] UUID Unique universal identifier (UUID) of Voxel
         * @private
         */
        [[nodiscard]] Voxel *getVoxelPointer_private(uint UUID) const;

        //! Get a pointer to an Object from the Context
        /**
         * \param[in] ObjID ID of Object
         * @private
         */
        [[nodiscard]] CompoundObject *getObjectPointer_private(uint ObjID) const;

        //! Get a pointer to a Tile Object from the Context
        /**
         * \param[in] ObjID ID of Tile Object
         * @private
         */
        [[nodiscard]] Tile *getTileObjectPointer_private(uint ObjID) const;

        //! Get a pointer to an Adaptive Tile Object from the Context
        /**
         * \param[in] ObjID ID of Adaptive Tile Object
         * @private
         */
        [[nodiscard]] AdaptiveTile *getAdaptiveTileObjectPointer_private(uint ObjID) const;

        //! Build an adaptive tile object around primitives that already exist in the Context
        /**
         * Used when reading an adaptive tile back from an XML file, where the sub-patch geometry has already been loaded and must be adopted rather than regenerated. Regenerating is both wasteful and unreliable: the
         * refinement predicate depends on transcendental functions that are not identically rounded across platforms, so a cell whose desired level lies within one unit in the last place of an integer could split
         * differently than it did when the file was written.
         * \param[in] UUIDs Sub-patch primitives to adopt, in quadtree traversal order.
         * \param[in] refinement Refinement parameters as originally requested.
         * \param[in] base_subdiv Number of coarsest-level cells spanning the tile.
         * \param[in] max_level Maximum quadtree refinement level.
         * \param[in] subpatch_size_range Achieved minimum and maximum sub-patch edge lengths.
         * \param[in] texturefile Name of image file for texture map, or an empty string if untextured.
         * \param[in] texture_repeat Number of times the texture image is repeated in the x- and y-directions.
         * \return Object ID of new adaptive tile object.
         * @private
         */
        uint addAdaptiveTileObject_fromPrimitives(const std::vector<uint> &UUIDs, const AdaptiveTileRefinement &refinement, const int2 &base_subdiv, uint max_level, const vec2 &subpatch_size_range,
                                                  const char *texturefile, const int2 &texture_repeat);

        //! Rebuild the sub-patch primitives of a tile object for a new subdivision count, preserving its orientation
        /**
         * The tile's existing transformation matrix fully describes its mapping from the canonical unit
         * tile (1x1, centered at the origin, lying in the x-y plane) to world space. New sub-patches are
         * generated in this canonical space and then mapped through the existing transform, so the tile's
         * position, size, orientation (including any in-plane rotation) and color/texture are preserved
         * exactly. Per-sub-patch primitive data is preserved by transferring it from the old sub-patch
         * whose grid cell contains each new sub-patch's center (an exact index-for-index copy when the
         * subdivision count is unchanged). The old sub-patch primitives are deleted.
         * \param[in] ObjID ID of the tile object to rebuild.
         * \param[in] new_subdiv New number of sub-patch subdivisions in the x- and y-directions.
         * @private
         */
        void regenerateTileObjectSubpatches(uint ObjID, const int2 &new_subdiv);

        //! Get a pointer to a Sphere Object from the Context
        /**
         * \param[in] ObjID ID of Sphere Object
         * @private
         */
        [[nodiscard]] Sphere *getSphereObjectPointer_private(uint ObjID) const;

        //! Get a pointer to a Tube Object from the Context
        /**
         * \param[in] ObjID ID of Tube Object
         * @private
         */
        [[nodiscard]] Tube *getTubeObjectPointer_private(uint ObjID) const;

        //! Get a pointer to a Box Object from the Context
        /**
         * \param[in] ObjID ID of Box Object
         * @private
         */
        [[nodiscard]] Box *getBoxObjectPointer_private(uint ObjID) const;

        //! Get a pointer to a Disk Object from the Context
        /**
         * \param[in] ObjID ID of Disk Object
         * @private
         */
        [[nodiscard]] Disk *getDiskObjectPointer_private(uint ObjID) const;

        //! Get a pointer to a Polymesh Object from the Context
        /**
         * \param[in] ObjID ID of Polymesh Object
         * @private
         */
        [[nodiscard]] Polymesh *getPolymeshObjectPointer_private(uint ObjID) const;

        //! Get a pointer to a Cone Object from the Context
        /**
         * \param[in] ObjID ID of Cone Object
         * @private
         */
        [[nodiscard]] Cone *getConeObjectPointer_private(uint ObjID) const;

        //! Validate primitives used in an area index calculation and sum their one-sided surface area
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives to sum.
         * \param[in] argument_name Name of the calling function's argument, used in error messages.
         * \return Sum of one-sided primitive area.
         * @private
         */
        [[nodiscard]] float sumAreaIndexPrimitives_private(const std::vector<uint> &UUIDs, const std::string &argument_name) const;

        //! Invalidate the getAllUUIDs cache when primitives are added/removed/hidden/shown
        void invalidateAllUUIDsCache() const {
            all_uuids_cache_valid = false;
        }

        //! Map containing a pointer to each primitive
        /**
         * \note A Primitive's index (key) in this map is its UUID
         */
        std::unordered_map<uint, Primitive *> primitives;

        //! Cache for getAllUUIDs() result to avoid repeated expensive iteration
        mutable std::vector<uint> cached_all_uuids;
        //! Flag indicating whether the getAllUUIDs cache is valid
        mutable bool all_uuids_cache_valid = false;

        //! Warning aggregator for API design warnings (e.g., inefficient API usage)
        mutable WarningAggregator api_warnings;

        //! List of primitives that have been deleted since geometry was last set as clean
        std::vector<uint> dirty_deleted_primitives;

        //! Every primitive deletion, as (modification clock value when deleted, UUID), in the order deleted (see getDeletedUUIDs(uint64_t) const)
        /**
         * Never emptied, so that a caller whose mark predates a deletion always finds it. The clock values never decrease along the list.
         */
        std::vector<std::pair<uint64_t, uint>> primitive_deletion_log;

        //! Change counter that stays cheap when advanced from many threads at once
        /**
         * Primitives are modified from OpenMP parallel loops (e.g., setPrimitiveData() on many UUIDs), where an atomic
         * increment per modification makes every thread contend for the same cache line. Instead, a modification only sets
         * a flag, and only when it is not already set, so the cache line stays shared once the flag is up. The revision
         * advances by one when it is read after a modification, so two reads return the same value exactly when no
         * modification happened in between.
         */
        struct RevisionCounter {
            void markModified() const {
                if (!modified.load(std::memory_order_relaxed)) {
                    modified.store(true, std::memory_order_relaxed);
                }
            }

            [[nodiscard]] uint64_t read() const {
                if (modified.exchange(false, std::memory_order_relaxed)) {
                    revision.fetch_add(1, std::memory_order_relaxed);
                }
                return revision.load(std::memory_order_relaxed);
            }

        private:
            mutable std::atomic<bool> modified{false};
            mutable std::atomic<uint64_t> revision{0};
        };

        //! Advanced whenever a primitive is marked dirty or deleted (see getGeometryRevision())
        RevisionCounter geometry_revision;

        //! Advanced whenever a primitive's shape (vertices, transform, texture mapping, or solid fraction) changes or a primitive is deleted (see getShapeRevision()). Unlike geometry_revision, changes to primitive data and color do not advance it.
        RevisionCounter shape_revision;

        //! Advanced whenever a material is added, deleted or renamed, or its properties or data change (see getMaterialRevision())
        RevisionCounter material_revision;

        //! Advanced whenever a primitive is given a spectral texture or a different spectral palette, or has its spectral texture removed (see getSpectralTextureRevision())
        RevisionCounter spectral_texture_revision;

        //! For each primitive data label, a counter advanced whenever data with that label is set, changed or removed on any primitive (see getPrimitiveDataRevision())
        std::unordered_map<std::string, RevisionCounter> primitive_data_revisions;

        //! Record that primitive data with a label was set, changed or removed on some primitive, for getPrimitiveDataRevision()
        /**
         * Every Context method that changes primitive data must call this for each label it changes: plug-ins rely on
         * getPrimitiveDataRevision() to know when a value they derived from primitive data is out of date. It is called from
         * the serial part of the setters, before any parallel loop over primitives, since the first use of a label inserts
         * into the map.
         * \param[in] label Label of the primitive data that changed
         */
        void markPrimitiveDataModified(const std::string &label) {
            primitive_data_revisions[label].markModified();
        }

        //! Map containing a pointer to each compound object
        std::unordered_map<uint, CompoundObject *> objects;

        //! Map containing data values for timeseries
        std::map<std::string, std::vector<float>> timeseries_data;

        //! Map containing floating point values corresponding to date/time in timeseries
        /** \note The date value is calculated as Julian_day + hour/24.f + minute/24.f/60.f */
        std::map<std::string, std::vector<double>> timeseries_datevalue;

        //------------ TEXTURES ----------------//

        std::map<std::string, Texture> textures;

        //! Images given to primitives by setPrimitiveColorTexture(). Index 0 is reserved to mean that a primitive has none.
        std::vector<std::string> color_texture_files = {""};

        //! Index of each image in color_texture_files
        std::map<std::string, uint> color_texture_IDs;

        //! Pairs of shape texture and color image that validateColorTexture() has already compared, since comparing them reads every pixel and a plant makes the same request for each of its leaves
        std::set<std::pair<std::string, std::string>> validated_color_textures;

        //! A class map given to primitives by setPrimitiveSpectralTexture()
        struct SpectralClassMap {
            std::string file;
            helios::int2 resolution = make_int2(0, 0);
            //! Class of each texel, row by row from the top of the image
            std::vector<uint16_t> classes;
            uint16_t largest_class = 0;
            bool has_class_zero = false;
        };

        //! Class maps given to primitives. Index 0 is reserved to mean that a primitive has none. A deque, so that appending does not move the entries that getSpectralTextureClassMap() returns references to.
        std::deque<SpectralClassMap> spectral_texture_class_maps = {SpectralClassMap{}};

        //! Index of each class map in spectral_texture_class_maps, by file
        std::map<std::string, uint> spectral_class_map_IDs;

        //! A palette registered by addSpectralPalette()
        struct SpectralPalette {
            std::string label;
            std::vector<SpectralTextureClass> classes;
        };

        //! Palettes registered by addSpectralPalette(). Index 0 is reserved to mean that a primitive has none. A deque, so that appending does not move the entries that getSpectralPalette() returns references to.
        std::deque<SpectralPalette> spectral_palettes = {SpectralPalette{}};

        //! Index of each palette in spectral_palettes, by label
        std::map<std::string, uint> spectral_palette_IDs;

        //! Pairs of shape texture and class map that validateSpectralClassMap() has already compared, since comparing them reads every texel and a plant makes the same request for each of its leaves
        std::set<std::pair<std::string, std::string>> validated_spectral_class_maps;

        //! Read a class map the first time it is used, and return its index in spectral_texture_class_maps
        uint addSpectralClassMap(const std::string &class_map_file);

        //! Raise an error explaining why a class map cannot be laid over a primitive, if it cannot
        void validateSpectralClassMap(uint UUID, uint class_map_ID);

        void addTexture(const char *texture_file);


        bool doesTextureFileExist(const char *texture_file) const;

        bool validateTextureFileExtenstion(const char *texture_file) const;

        //------------ MATERIALS ----------------//

        //! Reserved label for the default material
        static constexpr const char *DEFAULT_MATERIAL_LABEL = "__default__";

        //! Map containing all materials indexed by material ID
        std::map<uint, Material> materials;

        //! Map from material label to material ID for efficient lookup
        std::map<std::string, uint> material_label_to_id;

        //! IDs of materials renamed from automatic ones, which a primitive-level edit copies rather than changes (see setPrimitiveAppearance())
        std::set<uint> materials_renamed_from_automatic;

        //! Auto-incrementing material ID counter
        uint currentMaterialID;

        //! Internal method to add material (allows reserved __ prefix labels)
        /**
         * \param[in] label Material label
         * \param[in] color Initial color
         * \param[in] texture Initial texture file (optional)
         * \return Material ID of the newly created material
         * \note This is an internal method that bypasses the __ prefix restriction
         */
        uint addMaterial_internal(const std::string &label, const RGBAcolor &color, const std::string &texture = "");

        //! Generate material label from properties for automatic de-duplication
        std::string generateMaterialLabel(const RGBAcolor &color, const std::string &texture, bool texture_override) const;

        //! Properties of a material that make up a primitive's appearance, by which automatic materials are found again (see setPrimitiveAppearance())
        struct MaterialAppearance {
            RGBAcolor color;
            std::string texture_file;
            bool texture_color_overridden = false;
            std::string normal_map_file;
            NormalMapKind normal_map_kind = NORMAL_MAP_NONE;
            float normal_map_strength = 1.f;
            bool normal_map_flip_green = false;
        };

        //! The appearance properties of a material
        [[nodiscard]] static MaterialAppearance getMaterialAppearance(const Material &material);

        //! Generate the label of the automatic material with an appearance
        /** The normal map enters the hash only when there is one, so materials without a map keep the labels they have always had. */
        std::string generateMaterialLabel(const MaterialAppearance &appearance) const;

        //! Check if a material is shared by multiple primitives
        bool isMaterialShared(uint materialID) const;

        //! Create a copy of a material for a specific primitive (copy-on-write)
        uint copyMaterialForPrimitive(uint primitiveUUID);

        //! Recompute a primitive's solid fraction from the texture of its current material and its (u,v) coordinates
        /**
         * \param[in] primitive Primitive to update. Its shape revision advances, since the solid fraction and the transparency mask have changed.
         */
        void updatePrimitiveSolidFraction(Primitive *primitive);

        //! Change the material a primitive uses, keeping the reference counts, the primitive's solid fraction, and its dirty flag up to date
        /**
         * \param[in] primitive Primitive to update
         * \param[in] materialID ID of the material to use. Nothing happens if the primitive already uses it.
         */
        void setPrimitiveMaterial(Primitive *primitive, uint materialID);

        //! Give one primitive a new color, texture, or texture color override without changing an automatic material, which later primitives are given by the label that hashes its appearance
        /**
         * A primitive using an automatic material (or the default material) is moved to the automatic material of its new appearance, which is created if it does not exist yet; an automatic material carrying material data is copied instead. A named
         * material is edited in place when this primitive is its only user, and copied when it is shared; a material renamed from an automatic one, which a plug-in may give to the primitives it creates later, is always copied.
         * \param[in] primitive Primitive to update
         * \param[in] appearance New appearance of the primitive: color, texture file (empty for none, already added with addTexture()), texture color override, and normal or bump map
         */
        void setPrimitiveAppearance(Primitive *primitive, const MaterialAppearance &appearance);

        //! Check that a primitive can carry a normal or bump map, which needs a frame of (u,v) coordinates: a patch, or a triangle with (u,v) coordinates
        /**
         * \param[in] primitive Primitive to check
         * \param[in] caller Name of the calling function, for the error message
         * \param[in] map_file Normal or bump map file, for the error message
         */
        void validateNormalMapFrame(const Primitive *primitive, const std::string &caller, const std::string &map_file) const;

        //! Give a material a normal or bump map, including Helios's own (automatic) materials, as loadXML() does for the materials it reads; see setMaterialNormalMap()
        void setMaterialNormalMap_internal(const std::string &material_label, NormalMapKind kind, const std::string &map_file, float strength, bool flip_green);

        //! Remove a material's normal or bump map, including Helios's own (automatic) materials; see clearMaterialNormalMap()
        void clearMaterialNormalMap_internal(const std::string &material_label);

        //! Release decoded maps that no material names and that no consumer holds
        void pruneNormalMapCache();

        //! Decoded normal and bump maps, keyed by (file as given, kind, strength, green flip); see getNormalMapTexels()
        mutable std::map<std::tuple<std::string, uint8_t, float, bool>, std::shared_ptr<const NormalMapTexels>> normal_map_cache;

        //! Guards normal_map_cache, which const methods fill
        mutable std::mutex normal_map_cache_mutex;

        //! Mark every primitive using a material as dirty after the material has changed
        /**
         * \param[in] materialID ID of the material that changed
         * \param[in] texture_changed True if the material's texture changed, in which case the primitives' solid fractions are also recomputed and the shape revision advances
         */
        void markMaterialPrimitivesModified(uint materialID, bool texture_changed);

        //----------- GLOBAL DATA -------------//

        std::map<std::string, GlobalData> globaldata;

        //! Last version given to global data (see getGlobalDataVersion()). Taken from one counter for the whole Context, so that a label cleared or renamed and then set again never gets back a version it had before.
        uint64_t global_data_version_counter = 0;

        std::unordered_map<std::string, size_t> primitive_data_label_counts;
        std::unordered_map<std::string, size_t> object_data_label_counts;

        //----------- DATA TYPE CONSISTENCY REGISTRIES -------------//

        //! Registry to track the expected data type for each primitive data label across all primitives
        std::unordered_map<std::string, HeliosDataType> primitive_data_type_registry;

        //! Registry to track the expected data type for each object data label across all objects
        std::unordered_map<std::string, HeliosDataType> object_data_type_registry;

        //----------- VALUE-LEVEL CACHING REGISTRIES -------------//

        //! Generic value registries for primitive data - maps data_label -> {value -> reference_count}
        std::unordered_map<std::string, std::unordered_map<std::string, size_t>> primitive_string_value_registry;
        std::unordered_map<std::string, std::unordered_map<int, size_t>> primitive_int_value_registry;
        std::unordered_map<std::string, std::unordered_map<uint, size_t>> primitive_uint_value_registry;

        //! Generic value registries for object data - maps data_label -> {value -> reference_count}
        std::unordered_map<std::string, std::unordered_map<std::string, size_t>> object_string_value_registry;
        std::unordered_map<std::string, std::unordered_map<int, size_t>> object_int_value_registry;
        std::unordered_map<std::string, std::unordered_map<uint, size_t>> object_uint_value_registry;

        //! Sets to track which data labels have value-level caching enabled
        std::unordered_set<std::string> cached_primitive_data_labels;
        std::unordered_set<std::string> cached_object_data_labels;

        //! Increments the count associated with a given primitive data label.
        /**
         * \param[in] primitive_data_label The label of the primitive data whose count is to be incremented.
         */
        void incrementPrimitiveDataLabelCounter(const std::string &primitive_data_label);

        //! Find the primitives named by a list of UUIDs, for a setter that then writes primitive data to all of them
        /**
         * Each primitive is looked up once, in parallel, so that the setter writes through the pointers returned rather than
         * looking every primitive up again. Nothing is changed if a UUID names no primitive: an error naming the first such
         * UUID is raised before the setter has written anything.
         * \param[in] UUIDs UUIDs of the primitives to write to
         * \return Pointer to the primitive of each UUID, in the order given
         */
        [[nodiscard]] std::vector<Primitive *> findPrimitivesToSetData(const std::vector<uint> &UUIDs) const;

        //! Decrements the count associated with a given primitive data label.
        /**
         * \param[in] primitive_data_label The label of the primitive data whose count is to be decremented.
         */
        void decrementPrimitiveDataLabelCounter(const std::string &primitive_data_label);


        //! Increments the count associated with a given object data label.
        /**
         * \param[in] object_data_label The label of the object data whose count is to be incremented.
         */
        void incrementObjectDataLabelCounter(const std::string &object_data_label);

        //! Decrements the count associated with a given object data label.
        /**
         * \param[in] object_data_label The label of the object data whose count is to be decremented.
         */
        void decrementObjectDataLabelCounter(const std::string &object_data_label);

        //! Helper function to convert data type enum to string
        std::string dataTypeToString(HeliosDataType type) const;

        //! Helper function to check if type casting is supported between two types
        bool isTypeCastingSupported(HeliosDataType from_type, HeliosDataType to_type) const;

        //---------- CONTEXT PRIVATE MEMBER VARIABLES ---------//

        //! Simulation date (Date vector)
        /**
         * sa setDate(), getDate()
         */
        helios::Date sim_date;

        //! Simulation time (Time vector)
        /**
         \sa setTime(), getTime()
         */
        helios::Time sim_time;

        //! Simulation location (latitude, longitude, UTC offset)
        helios::Location sim_location;

        //! Random number generation engine
        std::minstd_rand0 generator;

        //! Random uniform distribution
        helios::uniform_real_distribution<float> unif_distribution;

        //! Random normal distribution (mean = zero, std dev = 1)
        helios::normal_distribution<float> norm_distribution;

        //---------- CONTEXT I/O ---------//

        std::vector<std::string> XMLfiles;

        struct OBJmaterial {

            RGBcolor color;
            std::string texture;
            uint materialID;
            bool textureHasTransparency = false;
            bool textureColorIsOverridden = false;
            //! Normal or bump map named by the material's "norm", "map_Bump" or "bump" line (empty if none)
            std::string normal_map;
            NormalMapKind normal_map_kind = NORMAL_MAP_NONE;
            //! Strength from the line's "-bm" option (1 if absent)
            float normal_map_strength = 1.f;
            //! GGX roughness of the material's specular surface layer ("specular_roughness" material data), negative if it has none; read from and written as the "Ns" line
            float specular_roughness = -1.f;
            //! Refractive index of the material's specular surface layer ("specular_n" material data), negative if it has none; read from the "Ks" and "illum" lines, written as the "Ks" line
            float specular_n = -1.f;

            OBJmaterial(const RGBcolor &a_color, std::string a_texture, uint a_materialID) : color{a_color}, texture{std::move(a_texture)}, materialID{a_materialID} {};
        };

        std::map<std::string, OBJmaterial> loadMTL(const std::string &filebase, const std::string &material_file, const RGBcolor &default_color);

        void loadMaterialData(pugi::xml_node mat_node, const std::string &material_label);

        void loadPData(pugi::xml_node p, uint UUID);

        void loadOData(pugi::xml_node p, uint ID);

        void loadOsubPData(pugi::xml_node p, uint ID, helios::WarningAggregator &warnings);

        void writeDataToXMLstream(const char *data_group, const std::vector<std::string> &data_labels, void *ptr, std::ofstream &outfile) const;

        //! Write primitives and their data to an XML file, optionally with every named material in the Context
        /**
         * \param[in] filename name of XML file.
         * \param[in] UUIDs Universal unique identifiers of primitives that should be written to XML file.
         * \param[in] quiet output messages are disabled if quiet is set to 'true'.
         * \param[in] write_all_named_materials If true, materials added with addMaterial() are written even when none of the primitives uses them.
         */
        void writeXML_private(const char *filename, const std::vector<uint> &UUIDs, bool quiet, bool write_all_named_materials) const;


        //---------- CONTEXT INITIALIZATION FLAGS ---------//

        uint currentUUID;

        uint currentObjectID;

        //---------- MEMORY HANDLING -----------------//

        //! Handles out-of-memory situations.
        /**
         * This function is called when the program runs out of host memory and
         * cannot continue execution.
         */
        static void out_of_memory_handler();

        //! Installs a handler to manage out-of-memory situations.
        /**
         * Configures the application to use a predefined handler for cases where memory allocation fails.
         */
        static void install_out_of_memory_handler();

    public:
        //! Context default constructor
        Context();

        //! Context destructor
        ~Context();

        //! Deleted copy constructor to prevent copying of Context
        Context(const Context &) = delete;

        //! Deleted assignment operator to prevent copying of Context
        void operator=(const Context &) = delete;

        //! Run a self-test of the Context. The Context self-test runs through validation checks of Context-related methods to ensure they are working properly.
        /**
         * \param[in] argc Number of command line arguments
         * \param[in] argv Array of command line argument strings
         * \return 0 if test was successful, 1 if test failed.
         */
        static int selfTest(int argc, char **argv);

        //! Set seed for random generator
        /**
         * \param[in] seed uint used to seed the generator
         */
        void seedRandomGenerator(uint seed);

        //! Get the random number generator engine
        /**
         * \return std::minstd_rand0 random number generator engine
         */
        std::minstd_rand0 *getRandomGenerator();

        //! Mark the Context geometry as "clean", meaning that the geometry has not been modified since last set as clean
        /**
         * \sa markGeometryDirty()
         * \sa isGeometryDirty()
         */
        void markGeometryClean();

        //! Mark the Context geometry as "dirty", meaning that the geometry has been modified since last set as clean
        /**
         * \sa markGeometryClean()
         * \sa isGeometryDirty()
         */
        void markGeometryDirty();

        //! Query whether the Context geometry is "dirty", meaning has the geometry been modified since last set as clean
        /**
         * \sa markGeometryClean()
         * \sa markGeometryDirty()
         */
        [[nodiscard]] bool isGeometryDirty() const;

        //! Get a counter that advances whenever any primitive is modified (marked dirty) or deleted
        /**
         * If two calls return the same value, no primitive was modified or deleted in between, so a plug-in that tracks
         * geometry changes can skip scanning the dirty list. Creating a primitive is not guaranteed to advance the counter;
         * compare getPrimitiveCount() as well to detect new primitives. Unlike the dirty flags, the counter is not reset by
         * markGeometryClean().
         * \return Current geometry revision
         * \sa getDirtyUUIDs()
         * \sa getDeletedUUIDs()
         */
        [[nodiscard]] uint64_t getGeometryRevision() const;

        //! Get a counter that advances whenever a primitive's shape changes or a primitive is deleted
        /**
         * A shape change is any change to a primitive's vertices or transformation (translation, rotation, scaling, setting
         * vertices or the transformation matrix), its texture file or (u,v) coordinates, or its solid fraction. Unlike
         * getGeometryRevision(), setting primitive data or color does not advance this counter, so a plug-in that caches
         * geometry (e.g., a ray-tracing acceleration structure) can detect that the cache is stale without being invalidated
         * by its own output data. markGeometryDirty() also advances the counter. Creating a primitive is not guaranteed to
         * advance the counter; compare getPrimitiveCount() as well to detect new primitives. The counter is not reset by
         * markGeometryClean().
         * \return Current shape revision
         * \sa getGeometryRevision()
         */
        [[nodiscard]] uint64_t getShapeRevision() const;

        //! Get a counter that advances whenever a material is added, deleted or renamed, its properties or data change, or a primitive is given a material with other properties
        /**
         * Material properties are its color, texture, texture color override and two-sided flag; material data is anything set by
         * setMaterialData() or removed by clearMaterialData(). Setting material data does not mark the primitives using the
         * material dirty, so a plug-in that caches something derived from material data (e.g., the visualizer's table of Phong
         * parameters) checks this counter instead. If two calls return the same value, no material changed in between, and no
         * primitive was moved to a material with a different two-sided flag or normal map, or to or from one with material data.
         * A primitive moved to a material that differs only in color or texture is marked dirty and does not advance the counter:
         * see getModifiedUUIDs().
         * \return Current material revision
         */
        [[nodiscard]] uint64_t getMaterialRevision() const;

        //! Get a counter that advances whenever primitive data with a given label is set, changed or removed on any primitive
        /**
         * getGeometryRevision() advances when any primitive data changes, including the data a plug-in writes as its own
         * output, so it cannot tell a plug-in whether its inputs changed. This counter is kept per label instead: if two calls
         * with the same label return the same value, no primitive had data with that label set (even to the value it already
         * had), scaled, incremented, copied onto it, renamed, or removed in between, and no primitive with that data was
         * deleted. A plug-in that derives something from primitive data (e.g., the radiation model's table of surface
         * reflectivities) can therefore keep it until the counter of one of the labels it read advances. Creating a primitive
         * by copying one that has the data is not guaranteed to advance the counter; compare getPrimitiveCount() as well to
         * detect new primitives.
         * \param[in] label Label of the primitive data
         * \return Current revision of the primitive data with that label, which is 0 if no primitive has ever had data with that label
         * \sa getGeometryRevision()
         */
        [[nodiscard]] uint64_t getPrimitiveDataRevision(const char *label) const;

        //! Get a counter that advances whenever the spectral texture or spectral palette of a primitive changes
        /**
         * If two calls return the same value, no primitive was given a spectral texture (setPrimitiveSpectralTexture(), or as a copy
         * of a primitive that has one by copyPrimitive()) or a different palette (setPrimitiveSpectralPalette()), and none had its
         * spectral texture removed, in between. Palettes
         * themselves cannot change once registered with addSpectralPalette().
         * \return Current spectral texture revision
         */
        [[nodiscard]] uint64_t getSpectralTextureRevision() const;

        //! Mark a primitive as "dirty", meaning it has been modified since last set as clean
        /**
         * \param[in] UUID Universal unique identifier of the primitive to mark dirty
         */
        void markPrimitiveDirty(uint UUID) const;

        //! Mark multiple primitives as "dirty", meaning they have been modified since last set as clean
        /**
         * \param[in] UUIDs Vector of universal unique identifiers of primitives to mark dirty
         */
        void markPrimitiveDirty(const std::vector<uint> &UUIDs) const;

        //! Mark a primitive as "clean", meaning it has not been modified since last set as clean
        /**
         * \param[in] UUID Universal unique identifier of the primitive to mark clean
         */
        void markPrimitiveClean(uint UUID) const;

        //! Mark multiple primitives as "clean", meaning they have not been modified since last set as clean
        /**
         * \param[in] UUIDs Vector of universal unique identifiers of primitives to mark clean
         */
        void markPrimitiveClean(const std::vector<uint> &UUIDs) const;

        //! Query whether a given primitive is "dirty", meaning it has been modified since last set as clean
        /**
         * \param[in] UUID Universal unique identifier of the primitive to query
         * \return True if the primitive is currently marked dirty; False otherwise
         */
        [[nodiscard]] bool isPrimitiveDirty(uint UUID) const;

        //! Add new default Patch geometric primitive, which is centered at the origin (0,0,0), has unit length and width, horizontal orientation, and black color
        /** Method to add a new default Patch to the Context
         * \ingroup primitives
         */
        uint addPatch();

        //! Add new Patch geometric primitive
        /** Method to add a new Patch to the Context given its center, and size.
         * \param[in] center 3D coordinates of Patch center
         * \param[in] size width and length of Patch
         * \return UUID of Patch
         * \note Assumes that patch is horizontal.
         * \ingroup primitives
         */
        uint addPatch(const helios::vec3 &center, const helios::vec2 &size);

        //! Add new Patch geometric primitive
        /** Method to add a new Patch to the Context given its center, size, and spherical rotation.
         * \param[in] center 3D coordinates of Patch center
         * \param[in] size width and length of Patch
         * \param[in] rotation Spherical rotation
         * \return UUID of Patch
         * \note Assumes that patch is horizontal.
         * \ingroup primitives
         */
        uint addPatch(const helios::vec3 &center, const helios::vec2 &size, const helios::SphericalCoord &rotation);

        //! Add new Patch geometric primitive
        /** Method to add a new Patch to the Context given its center, size, spherical rotation, and diffuse RGBcolor.
         * \param[in] center 3D coordinates of Patch center
         * \param[in] size width and length of Patch
         * \param[in] rotation Spherical rotation
         * \param[in] color diffuse R-G-B color of Patch
         * \return UUID of Patch
         */
        uint addPatch(const helios::vec3 &center, const helios::vec2 &size, const helios::SphericalCoord &rotation, const helios::RGBcolor &color);

        //! Add new Patch geometric primitive
        /** Method to add a new Patch to the Context given its center, size, spherical rotation, and diffuse RGBcolor.
         * \param[in] center 3D coordinates of Patch center
         * \param[in] size width and length of Patch
         * \param[in] rotation Spherical rotation
         * \param[in] color diffuse R-G-B-A color of Patch\return UUID of Patch
         */
        uint addPatch(const helios::vec3 &center, const helios::vec2 &size, const helios::SphericalCoord &rotation, const helios::RGBAcolor &color);

        //! Add new Patch geometric primitive
        /** Method to add a new Patch to the Context given its center, size, spherical rotation, and a texture map handle.
         * \param[in] center 3D coordinates of Patch center
         * \param[in] size width and length of Patch
         * \param[in] rotation Spherical rotation
         * \param[in] texture_file path to image file (JPEG or PNG) to be used as texture
         * \return UUID of Patch
         * \ingroup primitives
         */
        uint addPatch(const helios::vec3 &center, const helios::vec2 &size, const helios::SphericalCoord &rotation, const char *texture_file);

        //! Add new Patch geometric primitive
        /** Method to add a new Patch to the Context given its center, size, spherical rotation, and a texture map handle.
         * \param[in] center 3D coordinates of Patch center
         * \param[in] size width and length of Patch
         * \param[in] rotation Spherical rotation
         * \param[in] texture_file path to image file (JPEG or PNG) to be used as texture
         * \param[in] uv_center u-v coordinates of the center of texture map
         * \param[in] uv_size size of the texture in u-v coordinates
         * \return UUID of Patch
         * \ingroup primitives
         */
        uint addPatch(const helios::vec3 &center, const helios::vec2 &size, const helios::SphericalCoord &rotation, const char *texture_file, const helios::vec2 &uv_center, const helios::vec2 &uv_size);

        //! Add new Triangle geometric primitive
        /** Method to add a new Triangle to the Context given the (x,y,z) coordinates of its vertices.
         * \param[in] vertex0 3D coordinate of Triangle vertex #0
         * \param[in] vertex1 3D coordinate of Triangle vertex #1
         * \param[in] vertex2 3D coordinate of Triangle vertex #2
         * \return UUID of Triangle
         * \ingroup primitives
         */
        uint addTriangle(const helios::vec3 &vertex0, const helios::vec3 &vertex1, const helios::vec3 &vertex2);

        //! Add new Triangle geometric primitive
        /** Method to add a new Triangle to the Context given its the (x,y,z) coordinates of its vertices and diffuse RGBcolor.
         * \param[in] vertex0 3D coordinate of Triangle vertex #0
         * \param[in] vertex1 3D coordinate of Triangle vertex #1
         * \param[in] vertex2 3D coordinate of Triangle vertex #2
         * \param[in] color diffuse R-G-B color of Triangle
         * \return UUID of Triangle
         * \ingroup primitives
         */
        uint addTriangle(const helios::vec3 &vertex0, const helios::vec3 &vertex1, const helios::vec3 &vertex2, const helios::RGBcolor &color);

        //! Add new Triangle geometric primitive
        /** Method to add a new Triangle to the Context given its the (x,y,z) coordinates of its vertices and diffuse RGBAcolor.
         * \param[in] vertex0 3D coordinate of Triangle vertex #0
         * \param[in] vertex1 3D coordinate of Triangle vertex #1
         * \param[in] vertex2 3D coordinate of Triangle vertex #2
         * \param[in] color diffuse R-G-B-A color of Triangle
         * \return UUID of Triangle
         * \ingroup primitives
         */
        uint addTriangle(const helios::vec3 &vertex0, const helios::vec3 &vertex1, const helios::vec3 &vertex2, const helios::RGBAcolor &color);

        //! Add new Triangle geometric primitive
        /** Method to add a new Triangle to the Context given its the (x,y,z) coordinates of its vertices and diffuse RGBcolor.
         * \param[in] vertex0 3D coordinate of Triangle vertex #0
         * \param[in] vertex1 3D coordinate of Triangle vertex #1
         * \param[in] vertex2 3D coordinate of Triangle vertex #2
         * \param[in] texture_file path to image file (JPEG or PNG) to be used as texture
         * \param[in] uv0 u-v texture coordinates for vertex0
         * \param[in] uv1 u-v texture coordinates for vertex1
         * \param[in] uv2 u-v texture coordinates for vertex2
         * \return UUID of Triangle
         * \note Assumes a default color of black.
         * \ingroup primitives
         */
        uint addTriangle(const helios::vec3 &vertex0, const helios::vec3 &vertex1, const helios::vec3 &vertex2, const char *texture_file, const helios::vec2 &uv0, const helios::vec2 &uv1, const helios::vec2 &uv2);

        //! Add new Voxel geometric primitive
        /** Method to add a new Voxel to the Context given its center, and size.
         * \param[in] center 3D coordinates of Voxel center
         * \param[in] size width, length, and height of Voxel
         * \return UUID of Voxel
         * \note Assumes that voxel is horizontal.
         * \ingroup primitives
         */
        uint addVoxel(const helios::vec3 &center, const helios::vec3 &size);

        //! Add new Voxel geometric primitive
        /** Method to add a new Voxel to the Context given its center, size, and spherical rotation.
         * \param[in] center 3D coordinates of Voxel center
         * \param[in] size width, length, and height of Voxel
         * \param[in] rotation spherical rotation angle (elevation,azimuth) in radians of Voxel
         * \return UUID of Voxel
         * \note Assumes a default color of black.
         * \ingroup primitives
         */
        uint addVoxel(const helios::vec3 &center, const helios::vec3 &size, const float &rotation);

        //! Add new Voxel geometric primitive
        /** Method to add a new Voxel to the Context given its center, size, spherical rotation, and diffuse RGBcolor.
         * \param[in] center 3D coordinates of Voxel center
         * \param[in] size width, length, and height of Voxel
         * \param[in] rotation spherical rotation angle (elevation,azimuth) in radians of Voxel
         * \param[in] color diffuse R-G-B color of Voxel
         * \return UUID of Voxel
         */
        uint addVoxel(const helios::vec3 &center, const helios::vec3 &size, const float &rotation, const helios::RGBcolor &color);

        //! Add new Voxel geometric primitive
        /** Method to add a new Voxel to the Context given its center, size, spherical rotation, and diffuse RGBAcolor.
         * \param[in] center 3D coordinates of Voxel center
         * \param[in] size width, length, and height of Voxel
         * \param[in] rotation spherical rotation angle (elevation,azimuth) in radians of Voxel
         * \param[in] color diffuse R-G-B-A color of Voxel
         * \return UUID of Voxel
         */
        uint addVoxel(const helios::vec3 &center, const helios::vec3 &size, const float &rotation, const helios::RGBAcolor &color);

        //! Translate a primitive using its UUID
        /**
         * \param[in] UUID Unique universal identifier (UUID) of primitive to be translated
         * \param[in] shift Distance to translate in (x,y,z) directions
         */
        void translatePrimitive(uint UUID, const vec3 &shift);

        //! Translate a group of primitives using a vector of UUIDs
        /**
         * \param[in] UUIDs Vector of unique universal identifiers (UUIDs) of primitives to be translated
         * \param[in] shift Distance to translate in (x,y,z) directions
         */
        void translatePrimitive(const std::vector<uint> &UUIDs, const vec3 &shift);

        //! Rotate a primitive about the x, y, or z axis using its UUID
        /**
         * \param[in] UUID Unique universal identifier (UUID) of primitive to be translated
         * \param[in] rotation_rad Rotation angle in radians
         * \param[in] axis Axis about which to rotate (must be one of x, y, z )
         */
        void rotatePrimitive(uint UUID, float rotation_rad, const char *axis);

        //! Rotate a group of primitives about the x, y, or z axis using a vector of UUIDs
        /**
         * \param[in] UUIDs Unique universal identifier (UUID) of primitive to be translated
         * \param[in] rotation_rad Rotation angle in radians
         * \param[in] axis Axis about which to rotate (must be one of x, y, z )
         */
        void rotatePrimitive(const std::vector<uint> &UUIDs, float rotation_rad, const char *axis);

        //! Rotate a primitive about an arbitrary axis passing through the origin using its UUID
        /**
         * \param[in] UUID Unique universal identifier (UUID) of primitive to be translated
         * \param[in] rotation_rad Rotation angle in radians
         * \param[in] axis Vector describing axis about which to rotate
         */
        void rotatePrimitive(uint UUID, float rotation_rad, const helios::vec3 &axis);

        //! Rotate a group of primitives about an arbitrary axis passing through the origin using a vector of UUIDs
        /**
         * \param[in] UUIDs Unique universal identifier (UUID) of primitive to be translated
         * \param[in] rotation_rad Rotation angle in radians
         * \param[in] axis Vector describing axis about which to rotate
         */
        void rotatePrimitive(const std::vector<uint> &UUIDs, float rotation_rad, const vec3 &axis);

        //! Rotate a primitive about an arbitrary line (not necessarily passing through the origin) using its UUID
        /**
         * \param[in] UUID Unique universal identifier (UUID) of primitive to be translated
         * \param[in] rotation_rad Rotation angle in radians
         * \param[in] origin Cartesian coordinate of the base/origin of rotation axis
         * \param[in] axis Vector describing axis about which to rotate
         */
        void rotatePrimitive(uint UUID, float rotation_rad, const helios::vec3 &origin, const helios::vec3 &axis);

        //! Rotate a group of primitives about an arbitrary line (not necessarily passing through the origin) using a vector of UUIDs
        /**
         * \param[in] UUIDs Unique universal identifier (UUID) of primitive to be translated
         * \param[in] rotation_rad Rotation angle in radians
         * \param[in] origin Cartesian coordinate of the base/origin of rotation axis
         * \param[in] axis Vector describing axis about which to (rotate)
         */
        void rotatePrimitive(const std::vector<uint> &UUIDs, float rotation_rad, const helios::vec3 &origin, const vec3 &axis);

        //! Rotate the primitive such that it has a specified normal vector based on its UUID
        /**
         * \param[in] UUID Unique universal identifier (UUID) of primitive to be translated
         * \param[in] origin Cartesian coordinate of the base/origin of rotation axis
         * \param[in] new_normal New primitive normal vector after rotation
         */
        void setPrimitiveNormal(uint UUID, const helios::vec3 &origin, const helios::vec3 &new_normal);

        //! Rotate the primitive such that it has a specified normal vector using a vector of UUIDs
        /**
         * \param[in] UUIDs Unique universal identifier (UUID) of primitive to be translated
         * \param[in] origin Cartesian coordinate of the base/origin of rotation axis
         * \param[in] new_normal New primitive normal vector after rotation
         */
        void setPrimitiveNormal(const std::vector<uint> &UUIDs, const helios::vec3 &origin, const vec3 &new_normal);

        //! Rotate the primitive based on its UUID such that it has a the specified elevation angle but maintains the same azimuth angle
        /**
         * \param[in] UUID Unique universal identifier (UUID) of primitive to be translated
         * \param[in] origin Cartesian coordinate of the base/origin of rotation axis
         * \param[in] new_elevation New primitive elevation angle after rotation
         */
        void setPrimitiveElevation(uint UUID, const helios::vec3 &origin, float new_elevation);

        //! Rotate the primitive based on its UUID such that it has a the specified azimuth angle but maintains the same elevation angle
        /**
         * \param[in] UUID Unique universal identifier (UUID) of primitive to be translated
         * \param[in] origin Cartesian coordinate of the base/origin of rotation axis
         * \param[in] new_azimuth New primitive azimuth angle after rotation
         */
        void setPrimitiveAzimuth(uint UUID, const helios::vec3 &origin, float new_azimuth);

        //! Scale a primitive using its UUID relative to the origin (0,0,0)
        /**
         * \param[in] UUID Unique universal identifier (UUID) of primitive to be scaled
         * \param[in] S Scaling factor
         */
        void scalePrimitive(uint UUID, const helios::vec3 &S);

        //! Scale a group of primitives using a vector of UUIDs relative to the origin (0,0,0)
        /**
         * \param[in] UUIDs Vector of unique universal identifiers (UUIDs) of primitives to be scaled
         * \param[in] S Scaling factor
         */
        void scalePrimitive(const std::vector<uint> &UUIDs, const helios::vec3 &S);

        //! Scale a primitive using its UUID about an arbitrary point in space
        /**
         * \param[in] UUID Unique universal identifier (UUID) of primitive to be scaled
         * \param[in] S Scaling factor
         * \param[in] point Cartesian (x,y,z) coordinates of point about which to scale
         */
        void scalePrimitiveAboutPoint(uint UUID, const helios::vec3 &S, const helios::vec3 &point);

        //! Scale a group of primitives using a vector of UUIDs about an arbitrary point in space
        /**
         * \param[in] UUIDs Vector of unique universal identifiers (UUIDs) of primitives to be scaled
         * \param[in] S Scaling factor
         * \param[in] point Cartesian (x,y,z) coordinates of point about which to scale
         */
        void scalePrimitiveAboutPoint(const std::vector<uint> &UUIDs, const helios::vec3 &S, const helios::vec3 &point);

        //! Delete a single primitive from the context
        /**
         * \param[in] UUID Unique universal identifier (UUID) of primitive to be deleted
         */
        void deletePrimitive(uint UUID);

        //! Delete a group of primitives from the context
        /**
         * \param[in] UUIDs Vector of unique universal identifiers (UUIDs) of primitives to be deleted
         */
        void deletePrimitive(const std::vector<uint> &UUIDs);

        //! Make a copy of a primitive from the context
        /**
         * The copy is a standalone primitive belonging to no compound object, even when the source primitive is a member of one. Use \ref copyObject() to duplicate a compound object together with its members.
         * \param[in] UUID Unique universal identifier (UUID) of primitive to be copied
         * \return UUID for copied primitive
         */
        uint copyPrimitive(uint UUID);

        //! Make a copy of a group of primitives from the context
        /**
         * The copies are standalone primitives belonging to no compound object, even when the source primitives are members of one. Use \ref copyObject() to duplicate a compound object together with its members.
         * \param[in] UUIDs Vector of unique universal identifiers (UUIDs) of primitive to be copied
         * \return UUIDs for copied primitives
         */
        std::vector<uint> copyPrimitive(const std::vector<uint> &UUIDs);

        //! copy all primitive data from one primitive to another
        /**
         * \param[in] sourceUUID unique universal identifier (UUID) of primitive that is the source of data for copying
         * \param[in] destinationUUID unique universal identifier (UUID) of primitive that is the destination for data copying
         */
        void copyPrimitiveData(uint sourceUUID, uint destinationUUID);

        //! Rename primitive data for a primitive
        /**
         * \param[in] UUID unique universal identifier (UUID) of primitive that is the source of data for copying
         * \param[in] old_label old label of data to be renamed
         * \param[in] new_label new label of data to be renamed
         */
        void renamePrimitiveData(uint UUID, const char *old_label, const char *new_label);

        //! Duplicate/copy primitive data
        /**
         * \param[in] UUID unique universal identifier (UUID) of primitive that is the source of data for copying
         * \param[in] old_label old label of data to be copied
         * \param[in] new_label new label of data to be copied
         */
        void duplicatePrimitiveData(uint UUID, const char *old_label, const char *new_label);

        //! Check if primitive exists for a given UUID
        /**
         * \param[in] UUID Unique universal identifier of primitive element
         */
        [[nodiscard]] bool doesPrimitiveExist(uint UUID) const;

        //! Check if ALL primitives exists for a vector UUIDs
        /**
         * \param[in] UUIDs Vector of unique universal identifiers of primitive elements
         * \return true if all primitives exist, false if any do not exist
         */
        [[nodiscard]] bool doesPrimitiveExist(const std::vector<uint> &UUIDs) const;

        //! Get the size of a patch element
        /**
         * \param[in] UUID Unique universal identifier for patch.
         * \return Length x width of Patch element.
         * \note If the UUID passed to this method does not correspond to a Patch, an error will be thrown.
         */
        [[nodiscard]] helios::vec2 getPatchSize(uint UUID) const;

        //! Get the Cartesian (x,y,z) center position of a patch element
        /**
         * \param[in] UUID Unique universal identifier for patch.
         * \return Center position of Patch element.
         * \note If the UUID passed to this method does not correspond to a Patch, an error will be thrown.
         */
        [[nodiscard]] helios::vec3 getPatchCenter(uint UUID) const;

        //! Get a single vertex of a Triangle based on an index
        /**
         * \param[in] UUID Universal unique identifier of Triangle element.
         * \param[in] number Index of vertex (0, 1, or 2)
         * \return Cartesian (x,y,z) coordinate of triangle vertices indexed at "vertex"
         * \note If the UUID passed to this method does not correspond to a Triangle, an error will be thrown.
         */
        [[nodiscard]] helios::vec3 getTriangleVertex(uint UUID, uint number) const;

        //! //! Manually set the Triangle vertices
        /**
         * \param[in] UUID Unique universal identifier for Triangle.
         * \param[in] vertex0 Cartesian (x,y,z) coordinate of vertex 0
         * \param[in] vertex1 Cartesian (x,y,z) coordinate of vertex 1
         * \param[in] vertex2 Cartesian (x,y,z) coordinate of vertex 2
         */
        void setTriangleVertices(uint UUID, const helios::vec3 &vertex0, const helios::vec3 &vertex1, const helios::vec3 &vertex2);

        //! Get the Cartesian (x,y,z) center position of a voxel element
        /**
         * \param[in] UUID Unique universal identifier for voxel.
         * \return Center position of voxel element.
         * \note If the UUID passed to this method does not correspond to a voxel, an error will be thrown.
         */
        [[nodiscard]] helios::vec3 getVoxelCenter(uint UUID) const;

        //! Get the size of a voxel element
        /**
         * \param[in] UUID Unique universal identifier for voxel.
         * \return Length x width x height of voxel element.
         * \note If the UUID passed to this method does not correspond to a voxel, an error will be thrown.
         */
        [[nodiscard]] helios::vec3 getVoxelSize(uint UUID) const;

        //! Get the total number of Primitives in the Context
        /**
         * \param[in] include_hidden_primitives [optional] If true, the number of hidden primitives is included in the count.
         * \ingroup primitives
         */
        [[nodiscard]] size_t getPrimitiveCount(bool include_hidden_primitives = true) const;

        //! Get the total number of triangle Primitives in the Context
        /**
         * \param[in] include_hidden_primitives [optional] If true, the number of hidden primitives is included in the count.
         * \ingroup primitives
         */
        [[nodiscard]] size_t getTriangleCount(bool include_hidden_primitives = true) const;

        //! Get the total number of patch Primitives in the Context
        /**
         * \param[in] include_hidden_primitives [optional] If true, the number of hidden primitives is included in the count.
         * \ingroup primitives
         */
        [[nodiscard]] size_t getPatchCount(bool include_hidden_primitives = true) const;

        //! Get all primitive UUIDs currently in the Context
        [[nodiscard]] std::vector<uint> getAllUUIDs() const;

        //! Get all primitive UUIDs that are marked dirty.
        /**
         * \param[in] include_deleted_UUIDs [optional] If true, deleted UUIDs are included in the returned vector.
         * \return Vector of UUIDs for primitives that are marked dirty
         */
        [[nodiscard]] std::vector<uint> getDirtyUUIDs(bool include_deleted_UUIDs = false) const;

        //! Get the primitives created or modified since an earlier call, and advance the caller's mark
        /**
         * The dirty flags are shared: they stay set until whoever owns them calls markGeometryClean() or markPrimitiveClean(),
         * so a plug-in that only reads them sees every primitive ever modified, on every call, and has to work out for itself
         * which of them changed since it last looked. This gives each caller its own view instead. Keep one variable per caller,
         * starting at 0, and pass it on every call: each call returns the primitives created or modified since the previous
         * call that was given that variable, whatever other callers do and whether or not anything marks the geometry clean in
         * between. A modification is anything that marks a primitive dirty, and also hiding or showing it, which does not mark
         * it dirty: hidden primitives are returned like any other, so check isPrimitiveHidden(). Deleted primitives are not
         * returned (see getDeletedUUIDs()). The cost is one comparison per primitive in the Context.
         * \param[inout] mark The caller's mark: 0 on the first call, which returns every primitive, and afterwards whatever the
         * previous call left in it.
         * \return UUIDs of the primitives created or modified since the call that set \p mark
         */
        [[nodiscard]] std::vector<uint> getModifiedUUIDs(uint64_t &mark) const;

        //! Get all primitive UUIDs that were deleted since the Context was last marked clean.
        /**
         * \return Vector of UUIDs for primitives that were deleted since the Context was last marked clean
         * \sa getDeletedUUIDs(uint64_t) const, which gives each caller its own view
         */
        [[nodiscard]] std::vector<uint> getDeletedUUIDs() const;

        //! Get the primitives deleted since a caller's mark from getModifiedUUIDs()
        /**
         * The deletion counterpart of getModifiedUUIDs(). The list returned by getDeletedUUIDs() is emptied by markGeometryClean(),
         * so a caller that relies on it never learns of a primitive deleted and then marked clean before it looked. Deletions are also
         * recorded against the clock that getModifiedUUIDs() reads, so a caller can ask for those since its own mark whatever other
         * callers do. This does not advance the mark. To see each modification and each deletion exactly once, keep the mark from
         * before the call to getModifiedUUIDs() and pass that here:
         * \code
         * const uint64_t previous_mark = mark;
         * std::vector<uint> modified = context.getModifiedUUIDs(mark);
         * std::vector<uint> deleted = context.getDeletedUUIDs(previous_mark);
         * \endcode
         * Every deletion is kept for the life of the Context (12 bytes each), since any caller's mark may predate it.
         * \param[in] mark A mark set by getModifiedUUIDs(), or 0 for every deletion since the Context was created.
         * \return UUIDs of the primitives deleted since \p mark was set, in the order they were deleted
         */
        [[nodiscard]] std::vector<uint> getDeletedUUIDs(uint64_t mark) const;

        //! Hide primitive in the Context such that its UUID is not returned in Context::getAllUUIDs()
        /**
         * \param[in] UUID Primitive UUID to hide
         */
        void hidePrimitive(uint UUID) const;

        //! Hide primitives in the Context such that their UUIDs are not returned in Context::getAllUUIDs()
        /**
         * \param[in] UUIDs Vector of primitive UUIDs to hide
         */
        void hidePrimitive(const std::vector<uint> &UUIDs) const;

        //! Show a previously hidden primitive in the Context
        /**
         * \param[in] UUID Primitive UUID to show
         */
        void showPrimitive(uint UUID) const;

        //! Show previously hidden primitives in the Context
        /**
         * \param[in] UUIDs Vector of primitive UUIDs to show
         */
        void showPrimitive(const std::vector<uint> &UUIDs) const;

        //! Query whether a primitive is hidden
        /**
         * \param[in] UUID Unique universal identifier of primitive element
         * \return true if primitive is hidden, false if not
         */
        [[nodiscard]] bool isPrimitiveHidden(uint UUID) const;

        //! Delete UUIDs from vector if primitives no longer exist (1D vector)
        /**
         * \param[inout] UUIDs Vector of primitive UUIDs. UUIDs for primitives that do not exist will be deleted from the vector.
         */
        void cleanDeletedUUIDs(std::vector<uint> &UUIDs) const;

        //! Delete UUIDs from vector if primitives no longer exist (2D vector)
        /**
         * \param[inout] UUIDs Vector of primitive UUIDs. UUIDs for primitives that do not exist will be deleted from the vector.
         */
        void cleanDeletedUUIDs(std::vector<std::vector<uint>> &UUIDs) const;

        //! Delete UUIDs from vector if primitives no longer exist (3D vector)
        /**
         * \param[inout] UUIDs Vector of primitive UUIDs. UUIDs for primitives that do not exist will be deleted from the vector.
         */
        void cleanDeletedUUIDs(std::vector<std::vector<std::vector<uint>>> &UUIDs) const;

        //-------- Primitive Data Methods ---------- //

        //! Add data value associated with a primitive element
        /**
         * \tparam T Primitive data type
         * \param[in] UUID Unique universal identifier of Primitive element
         * \param[in] label Name/label associated with data
         * \param[in] data Primitive data value (scalar)
         */
        template<typename T>
        void setPrimitiveData(uint UUID, const char *label, const T &data) {
#ifdef HELIOS_DEBUG
            if (primitives.find(UUID) == primitives.end()) {
                helios_runtime_error("ERROR (Context::setPrimitiveData): UUID of " + std::to_string(UUID) + " does not exist in the Context.");
            }
#endif
            // Check if this primitive already has cached data for registry maintenance
            std::string label_str = std::string(label);
            bool had_cached_value = false;

            markPrimitiveDataModified(label_str);

            // Handle caching only for supported types, and avoid character arrays
            if constexpr (std::is_same_v<T, std::string> || std::is_same_v<T, int> || std::is_same_v<T, uint>) {
                if (isPrimitiveDataValueCachingEnabled(label_str) && primitives.at(UUID)->doesPrimitiveDataExist(label)) {
                    T old_cached_value{};
                    primitives.at(UUID)->getPrimitiveData(label, old_cached_value);
                    decrementPrimitiveValueRegistry(label_str, old_cached_value);
                    had_cached_value = true;
                }
            } else if constexpr (std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                if (isPrimitiveDataValueCachingEnabled(label_str) && primitives.at(UUID)->doesPrimitiveDataExist(label)) {
                    std::string old_cached_value;
                    primitives.at(UUID)->getPrimitiveData(label, old_cached_value);
                    decrementPrimitiveValueRegistry(label_str, old_cached_value);
                    had_cached_value = true;
                }
            }

            if (!primitives.at(UUID)->doesPrimitiveDataExist(label)) {
                incrementPrimitiveDataLabelCounter(label);
            }

            // Validate data type consistency and register/validate type
            HeliosDataType data_type;
            if constexpr (std::is_same_v<T, int>) {
                data_type = HELIOS_TYPE_INT;
            } else if constexpr (std::is_same_v<T, uint>) {
                data_type = HELIOS_TYPE_UINT;
            } else if constexpr (std::is_same_v<T, float>) {
                data_type = HELIOS_TYPE_FLOAT;
            } else if constexpr (std::is_same_v<T, double>) {
                data_type = HELIOS_TYPE_DOUBLE;
            } else if constexpr (std::is_same_v<T, vec2>) {
                data_type = HELIOS_TYPE_VEC2;
            } else if constexpr (std::is_same_v<T, vec3>) {
                data_type = HELIOS_TYPE_VEC3;
            } else if constexpr (std::is_same_v<T, vec4>) {
                data_type = HELIOS_TYPE_VEC4;
            } else if constexpr (std::is_same_v<T, int2>) {
                data_type = HELIOS_TYPE_INT2;
            } else if constexpr (std::is_same_v<T, int3>) {
                data_type = HELIOS_TYPE_INT3;
            } else if constexpr (std::is_same_v<T, int4>) {
                data_type = HELIOS_TYPE_INT4;
            } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                data_type = HELIOS_TYPE_STRING;
            }
            HeliosDataType target_type = registerOrValidatePrimitiveDataType(label, data_type);

            // Store data with type casting if needed
            if (target_type != data_type && isTypeCastingSupported(data_type, target_type)) {
                storeDataWithTypeCasting(UUID, label, data, target_type);
            } else {
                primitives.at(UUID)->setPrimitiveData(label, data);
            }

            // Update value registry if caching is enabled for this label (only for new data)
            if (isPrimitiveDataValueCachingEnabled(label_str) && !had_cached_value) {
                if constexpr (std::is_same_v<T, std::string> || std::is_same_v<T, int> || std::is_same_v<T, uint>) {
                    incrementPrimitiveValueRegistry(label_str, data);
                } else if constexpr (std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                    incrementPrimitiveValueRegistry(label_str, std::string(data));
                }
            } else if (isPrimitiveDataValueCachingEnabled(label_str) && had_cached_value) {
                // For updates, just add the new value (old value was already decremented)
                if constexpr (std::is_same_v<T, std::string> || std::is_same_v<T, int> || std::is_same_v<T, uint>) {
                    incrementPrimitiveValueRegistry(label_str, data);
                } else if constexpr (std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                    incrementPrimitiveValueRegistry(label_str, std::string(data));
                }
            }
        }

        //! Add vector data value associated with a primitive element
        /**
         * \tparam T Primitive data type
         * \note If the label already holds data of another numeric type, the values are cast to that type with a warning.
         * \param[in] UUID Unique universal identifier of Primitive element
         * \param[in] label Name/label associated with data
         * \param[in] data Primitive data value (vector)
         */
        template<typename T>
        void setPrimitiveData(uint UUID, const char *label, const std::vector<T> &data) {
#ifdef HELIOS_DEBUG
            if (primitives.find(UUID) == primitives.end()) {
                helios_runtime_error("ERROR (Context::setPrimitiveData): UUID of " + std::to_string(UUID) + " does not exist in the Context.");
            }
#endif
            if (!primitives.at(UUID)->doesPrimitiveDataExist(label)) {
                incrementPrimitiveDataLabelCounter(label);
            }
            markPrimitiveDataModified(label);

            // For vector data, register the base type (not vector type)
            HeliosDataType data_type;
            if constexpr (std::is_same_v<T, int>) {
                data_type = HELIOS_TYPE_INT;
            } else if constexpr (std::is_same_v<T, uint>) {
                data_type = HELIOS_TYPE_UINT;
            } else if constexpr (std::is_same_v<T, float>) {
                data_type = HELIOS_TYPE_FLOAT;
            } else if constexpr (std::is_same_v<T, double>) {
                data_type = HELIOS_TYPE_DOUBLE;
            } else if constexpr (std::is_same_v<T, vec2>) {
                data_type = HELIOS_TYPE_VEC2;
            } else if constexpr (std::is_same_v<T, vec3>) {
                data_type = HELIOS_TYPE_VEC3;
            } else if constexpr (std::is_same_v<T, vec4>) {
                data_type = HELIOS_TYPE_VEC4;
            } else if constexpr (std::is_same_v<T, int2>) {
                data_type = HELIOS_TYPE_INT2;
            } else if constexpr (std::is_same_v<T, int3>) {
                data_type = HELIOS_TYPE_INT3;
            } else if constexpr (std::is_same_v<T, int4>) {
                data_type = HELIOS_TYPE_INT4;
            } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                data_type = HELIOS_TYPE_STRING;
            }
            const HeliosDataType target_type = registerOrValidatePrimitiveDataType(label, data_type);

            // Cast to the type already registered for this label, as the scalar overload does
            if (target_type != data_type && isTypeCastingSupported(data_type, target_type)) {
                storePrimitiveDataVectorWithTypeCasting(UUID, label, data, target_type);
            } else {
                primitives.at(UUID)->setPrimitiveData(label, data);
            }
        }

        //! Add data value associated with a vector of primitive elements. Each element in UUIDs maps to each element in data.
        /**
         * \tparam T Primitive data type
         * \note The sizes of UUIDs and data must match, otherwise an error is raised.
         * \note If the label already holds data of another numeric type, the values are cast to that type with a warning, as for a single primitive.
         * \note If a UUID names a primitive that does not exist, an error is raised and no data is set.
         * \param[in] UUIDs Unique universal identifiers of Primitive elements
         * \param[in] label Name/label associated with data
         * \param[in] data Primitive data value (vector)
         */
        template<typename T>
        void setPrimitiveData(const std::vector<uint> &UUIDs, const char *label, const std::vector<T> &data) {
            if (UUIDs.size() != data.size()) {
                helios_runtime_error("ERROR (Context::setPrimitiveData): UUIDs and data vectors must be the same size, but " + std::to_string(UUIDs.size()) + " UUIDs and " + std::to_string(data.size()) + " data values were given for primitive data '" +
                                     std::string(label) + "'.");
            }
            const std::vector<Primitive *> targets = findPrimitivesToSetData(UUIDs);

            // Validate data type consistency and register/validate type (only once for all elements)
            HeliosDataType data_type = HELIOS_TYPE_UNKNOWN;
            HeliosDataType target_type = HELIOS_TYPE_UNKNOWN;
            if (!UUIDs.empty()) {
                if constexpr (std::is_same_v<T, int>) {
                    data_type = HELIOS_TYPE_INT;
                } else if constexpr (std::is_same_v<T, uint>) {
                    data_type = HELIOS_TYPE_UINT;
                } else if constexpr (std::is_same_v<T, float>) {
                    data_type = HELIOS_TYPE_FLOAT;
                } else if constexpr (std::is_same_v<T, double>) {
                    data_type = HELIOS_TYPE_DOUBLE;
                } else if constexpr (std::is_same_v<T, vec2>) {
                    data_type = HELIOS_TYPE_VEC2;
                } else if constexpr (std::is_same_v<T, vec3>) {
                    data_type = HELIOS_TYPE_VEC3;
                } else if constexpr (std::is_same_v<T, vec4>) {
                    data_type = HELIOS_TYPE_VEC4;
                } else if constexpr (std::is_same_v<T, int2>) {
                    data_type = HELIOS_TYPE_INT2;
                } else if constexpr (std::is_same_v<T, int3>) {
                    data_type = HELIOS_TYPE_INT3;
                } else if constexpr (std::is_same_v<T, int4>) {
                    data_type = HELIOS_TYPE_INT4;
                } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                    data_type = HELIOS_TYPE_STRING;
                }
                target_type = registerOrValidatePrimitiveDataType(label, data_type);
                markPrimitiveDataModified(label);
            }

            // Cast to the type already registered for this label, as the single-primitive overload does
            const bool cast_to_registered_type = target_type != data_type && isTypeCastingSupported(data_type, target_type);

            // The primitives that gain the data are counted in the loop that writes it. Counting them in a loop of its own
            // beforehand, which was not parallel, took twice as long as writing the data.
            size_t primitives_gaining_data = 0;
#ifdef USE_OPENMP
#pragma omp parallel for reduction(+ : primitives_gaining_data)
#endif
            for (int i = 0; i < (int) UUIDs.size(); ++i) {
                if (!targets[i]->doesPrimitiveDataExist(label)) {
                    primitives_gaining_data++;
                }
                if (cast_to_registered_type) {
                    storeDataWithTypeCasting(UUIDs[i], label, data[i], target_type);
                } else {
                    targets[i]->setPrimitiveData(label, data[i]);
                }
            }
            if (primitives_gaining_data > 0) {
                primitive_data_label_counts[label] += primitives_gaining_data;
            }
        }

        //! Add scalar data to multiple primitive elements
        /**
         * \tparam T Primitive data type
         * \note If a UUID names a primitive that does not exist, an error is raised and no data is set.
         * \param[in] UUIDs Vector of unique universal identifiers of Primitive elements
         * \param[in] label Name/label associated with data
         * \param[in] data Primitive data value (scalar)
         */
        template<typename T>
        void setPrimitiveData(const std::vector<uint> &UUIDs, const char *label, const T &data) {

            const std::vector<Primitive *> targets = findPrimitivesToSetData(UUIDs);

            // Validate data type consistency and register/validate type
            HeliosDataType data_type = HELIOS_TYPE_UNKNOWN;
            HeliosDataType target_type = HELIOS_TYPE_UNKNOWN;
            if (!UUIDs.empty()) {
                if constexpr (std::is_same_v<T, int>) {
                    data_type = HELIOS_TYPE_INT;
                } else if constexpr (std::is_same_v<T, uint>) {
                    data_type = HELIOS_TYPE_UINT;
                } else if constexpr (std::is_same_v<T, float>) {
                    data_type = HELIOS_TYPE_FLOAT;
                } else if constexpr (std::is_same_v<T, double>) {
                    data_type = HELIOS_TYPE_DOUBLE;
                } else if constexpr (std::is_same_v<T, vec2>) {
                    data_type = HELIOS_TYPE_VEC2;
                } else if constexpr (std::is_same_v<T, vec3>) {
                    data_type = HELIOS_TYPE_VEC3;
                } else if constexpr (std::is_same_v<T, vec4>) {
                    data_type = HELIOS_TYPE_VEC4;
                } else if constexpr (std::is_same_v<T, int2>) {
                    data_type = HELIOS_TYPE_INT2;
                } else if constexpr (std::is_same_v<T, int3>) {
                    data_type = HELIOS_TYPE_INT3;
                } else if constexpr (std::is_same_v<T, int4>) {
                    data_type = HELIOS_TYPE_INT4;
                } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                    data_type = HELIOS_TYPE_STRING;
                }
                target_type = registerOrValidatePrimitiveDataType(label, data_type);
                markPrimitiveDataModified(label);
            }

            // Cast to the type already registered for this label, as the single-primitive overload does
            const bool cast_to_registered_type = target_type != data_type && isTypeCastingSupported(data_type, target_type);

            // The primitives that gain the data are counted in the loop that writes it (see the overload above)
            size_t primitives_gaining_data = 0;
#ifdef USE_OPENMP
#pragma omp parallel for reduction(+ : primitives_gaining_data)
#endif
            for (int i = 0; i < (int) UUIDs.size(); ++i) {
                if (!targets[i]->doesPrimitiveDataExist(label)) {
                    primitives_gaining_data++;
                }
                if (cast_to_registered_type) {
                    storeDataWithTypeCasting(UUIDs[i], label, data, target_type);
                } else {
                    targets[i]->setPrimitiveData(label, data);
                }
            }
            if (primitives_gaining_data > 0) {
                primitive_data_label_counts[label] += primitives_gaining_data;
            }
        }

        //! Get data value associated with a primitive element
        /**
         * \tparam T Primitive data type
         * \param[in] UUID Unique universal identifier of Primitive element
         * \param[in] label Name/label associated with data
         * \param[in] data Primitive data value (scalar)
         */
        template<typename T>
        void getPrimitiveData(uint UUID, const char *label, T &data) const {
#ifdef HELIOS_DEBUG
            if (primitives.find(UUID) == primitives.end()) {
                helios_runtime_error("ERROR (Context::getPrimitiveData): UUID of " + std::to_string(UUID) + " does not exist in the Context.");
            }
#endif
            primitives.at(UUID)->getPrimitiveData(label, data);
        }

        //! Get data value associated with a vector of primitive elements.
        /**
         * \tparam T Primitive data type
         * \note the size of UUIDs and data must match
         * \param[in] UUID Unique universal identifier of Primitive element
         * \param[in] label Name/label associated with data
         * \param[in] data Primitive data value (vector)
         */
        template<typename T>
        void getPrimitiveData(uint UUID, const char *label, std::vector<T> &data) const {
#ifdef HELIOS_DEBUG
            if (primitives.find(UUID) == primitives.end()) {
                helios_runtime_error("ERROR (Context::getPrimitiveData): UUID of " + std::to_string(UUID) + " does not exist in the Context.");
            }
#endif
            primitives.at(UUID)->getPrimitiveData(label, data);
        }

        //! Get the Helios data type of primitive data
        /**
         * \param[in] UUID Unique universal identifier of Primitive element
         * \param[in] label Name/label associated with data
         * \return Helios data type of primitive data
         * \sa HeliosDataType
         */
        [[deprecated]]
        HeliosDataType getPrimitiveDataType(uint UUID, const char *label) const;

        //! Get the expected data type for a primitive data label (cached lookup)
        /**
         * \param[in] label Name/label associated with primitive data
         * \return Helios data type that all primitives with this label should have
         * \sa HeliosDataType
         * \note Returns HELIOS_TYPE_UNKNOWN if label doesn't exist in registry
         */
        HeliosDataType getPrimitiveDataType(const char *label) const;

        //! Get the size/length of primitive data
        /**
         * \param[in] UUID Unique universal identifier of Primitive element
         * \param[in] label Name/label associated with data
         * \return Size/length of primitive data array
         */
        uint getPrimitiveDataSize(uint UUID, const char *label) const;

        //! Check if primitive data 'label' exists
        /**
         * \param[in] UUID Unique universal identifier of Primitive element
         * \param[in] label Name/label associated with data
         * \return True/false
         */
        bool doesPrimitiveDataExist(uint UUID, const char *label) const;

        //! Clear primitive data for a single primitive based on its UUID
        /**
         * \param[in] UUID Unique universal identifier of Primitive element
         * \param[in] label Name/label associated with data
         */
        void clearPrimitiveData(uint UUID, const char *label);

        //! Clear primitive data for multiple primitives based on a vector of UUIDs
        /**
         * \param[in] UUIDs Vector of unique universal identifiers for Primitive elements
         * \param[in] label Name/label associated with data
         */
        void clearPrimitiveData(const std::vector<uint> &UUIDs, const char *label);

        //! Clear primitive data with the given label from every primitive in the Context (including hidden primitives), and release the registered data type for the label
        /**
         * \param[in] label Name/label associated with data
         * \note After this call, the label may be re-registered with a different type by a subsequent setPrimitiveData() call.
         */
        void clearPrimitiveData(const char *label);

        //! Lists all primitive data labels that exist in the Context.
        /**
         * \return A vector of strings containing the labels of all primitive data.
         */
        [[nodiscard]] std::vector<std::string> listAllPrimitiveDataLabels() const;


        //----------- VALUE-LEVEL CACHING CONFIGURATION ----------//

        //! Enable value-level caching for a primitive data label
        /**
         * \param[in] label The primitive data label to enable caching for. Must have string, int, or uint type.
         */
        void enablePrimitiveDataValueCaching(const std::string &label);

        //! Disable value-level caching for a primitive data label
        /**
         * \param[in] label The primitive data label to disable caching for.
         */
        void disablePrimitiveDataValueCaching(const std::string &label);

        //! Check if value-level caching is enabled for a primitive data label
        /**
         * \param[in] label The primitive data label to check.
         * \return True if caching is enabled, false otherwise.
         */
        [[nodiscard]] bool isPrimitiveDataValueCachingEnabled(const std::string &label) const;

        //! Enable value-level caching for an object data label
        /**
         * \param[in] label The object data label to enable caching for. Must have string, int, or uint type.
         */
        void enableObjectDataValueCaching(const std::string &label);

        //! Disable value-level caching for an object data label
        /**
         * \param[in] label The object data label to disable caching for.
         */
        void disableObjectDataValueCaching(const std::string &label);

        //! Check if value-level caching is enabled for an object data label
        /**
         * \param[in] label The object data label to check.
         * \return True if caching is enabled, false otherwise.
         */
        [[nodiscard]] bool isObjectDataValueCachingEnabled(const std::string &label) const;

        //----------- UNIQUE VALUE QUERY METHODS ----------//


        //! Method to get the Primitive type
        /**
         * \param[in] UUID Universal unique identifier of primitive.
         * \sa \ref PrimitiveType
         */
        [[nodiscard]] PrimitiveType getPrimitiveType(uint UUID) const;

        //! Method to set the ID of the parent object the primitive belongs to (default is object 0)
        /**
         * \param[in] UUID Universal unique identifier of primitive.
         * \param[in] objID Identifier of primitive's parent object.
         */
        void setPrimitiveParentObjectID(uint UUID, uint objID);

        //! Method to set the ID of the parent object the primitive belongs to (default is object 0) for a vector of UUIDs
        /**
         * \param[in] UUIDs Vector of universal unique identifiers of primitives.
         * \param[in] objID Identifier of primitive's parent object.
         */
        void setPrimitiveParentObjectID(const std::vector<uint> &UUIDs, uint objID);

        //! Method to return the ID of the parent object the primitive belongs to (default is object 0)
        /**
         * \param[in] UUID Universal unique identifier of primitive.
         */
        [[nodiscard]] uint getPrimitiveParentObjectID(uint UUID) const;

        //! Method to return the ID of the parent object the primitive belongs to (default is object 0)
        /**
         * \param[in] UUIDs Vector of universal unique identifiers of primitives.
         */
        [[nodiscard]] std::vector<uint> getPrimitiveParentObjectID(const std::vector<uint> &UUIDs) const;

        //! Method to return unique parent object IDs for a vector of primitive UUIDs
        /**
         * \param[in] UUIDs Vector of universal unique identifiers of primitives.
         */
        [[nodiscard]] std::vector<uint> getUniquePrimitiveParentObjectIDs(const std::vector<uint> &UUIDs) const;

        //! Method to return unique parent object IDs for a vector of primitive UUIDs
        /**
         * \param[in] UUIDs Vector of universal unique identifiers of primitives.
         * \param[in] include_ObjID_zero Include object ID 0 in the list of unique parent object IDs.
         */
        [[nodiscard]] std::vector<uint> getUniquePrimitiveParentObjectIDs(const std::vector<uint> &UUIDs, bool include_ObjID_zero) const;

        //! Method to return the surface area of a Primitive
        /**
         * \param[in] UUID Universal unique identifier of primitive.
         */
        [[nodiscard]] float getPrimitiveArea(uint UUID) const;

        //! Get the axis-aligned bounding box for a single primitive
        /**
         * \param[in] UUID Universal unique identifier of primitive
         * \param[out] min_corner (x,y,z) coordinate of the bounding box corner in the -x, -y and -z direction.
         * \param[out] max_corner (x,y,z) coordinate of the bounding box corner in the +x, +y and +z direction.
         */
        void getPrimitiveBoundingBox(uint UUID, vec3 &min_corner, vec3 &max_corner) const;

        //! Get the axis-aligned bounding box for a group of primitives
        /**
         * \param[in] UUIDs Vector of universal unique identifiers of primitives
         * \param[out] min_corner (x,y,z) coordinate of the bounding box corner in the -x, -y and -z direction.
         * \param[out] max_corner (x,y,z) coordinate of the bounding box corner in the +x, +y and +z direction.
         */
        void getPrimitiveBoundingBox(const std::vector<uint> &UUIDs, vec3 &min_corner, vec3 &max_corner) const;

        //! Hide compound object in the Context such that its object ID is not returned in Context::getAllObjectIDs(), and is not counted in Context::getObjectCount()
        /**
         * \param[in] ObjID Identifier of the object.
         */
        void hideObject(uint ObjID);

        //! Hide compound objects in the Context such that their object IDs are not returned in Context::getAllObjectIDs(), and are not counted in Context::getObjectCount()
        /**
         * \param[in] ObjIDs Identifier of the object.
         */
        void hideObject(const std::vector<uint> &ObjIDs);

        //! Show a previously hidden compound object in the Context
        /**
         * \param[in] ObjID Identifier of the object.
         */
        void showObject(uint ObjID);

        //! Show previously hidden compound objects in the Context
        /**
         * \param[in] ObjIDs Identifier of the object.
         */
        void showObject(const std::vector<uint> &ObjIDs);

        //! Query if an object is hidden
        /**
         * \param[in] ObjID Identifier of the object.
         * \return True if the object is hidden, false otherwise.
         */
        [[nodiscard]] bool isObjectHidden(uint ObjID) const;

        //! Method to return the one-sided surface area of an object
        /**
         * \param[in] ObjID Identifier of the object.
         */
        [[nodiscard]] float getObjectArea(uint ObjID) const;

        //! Method to return the average surface normal vector of an object
        /**
         * \param[in] ObjID Identifier of the object.
         */
        [[nodiscard]] helios::vec3 getObjectAverageNormal(uint ObjID) const;

        //! Method to return the number of primitives contained in the object
        /**
         * \param[in] ObjID Identifier of the object.
         */
        [[nodiscard]] uint getObjectPrimitiveCount(uint ObjID) const;

        //! Method to return the Cartesian (x,y,z) point of the center of a bounding box for the object
        /**
         * \param[in] ObjID Identifier of the object.
         */
        [[nodiscard]] helios::vec3 getObjectCenter(uint ObjID) const;

        //! Method to set the diffuse color of an Object
        /**
         * \param[in] ObjID Universal unique identifier of object.
         * \param[in] color New color of object
         */
        void setObjectColor(uint ObjID, const helios::RGBcolor &color) const;

        //! Method to set the diffuse color of an Object for a vector of ObjIDs
        /**
         * \param[in] ObjIDs Vector of identifiers of object.
         * \param[in] color New color of object
         */
        void setObjectColor(const std::vector<uint> &ObjIDs, const helios::RGBcolor &color) const;

        //! Method to set the diffuse color of an Object with transparency
        /**
         * \param[in] ObjID Identifier of object.
         * \param[in] color New color of object.
         */
        void setObjectColor(uint ObjID, const helios::RGBAcolor &color) const;

        //! Method to set the diffuse color of an Object with transparency for a vector of ObjIDs
        /**
         * \param[in] ObjIDs Vector of identifiers of objects.
         * \param[in] color New color of object.
         */
        void setObjectColor(const std::vector<uint> &ObjIDs, const helios::RGBAcolor &color) const;

        //! Method to return the texture map file of an Object
        /**
         * \param[in] ObjID Identifier of the object.
         * \return Texture file of the object's first primitive, which is empty if it has no texture or the object has no primitives. The primitives of an object can have different textures, as with a polymesh leaf textured differently on each side.
         */
        [[nodiscard]] std::string getObjectTextureFile(uint ObjID) const;

        //! Method to return the Affine transformation matrix of an Object
        /**
         * \param[in] ObjID Identifier of the object.
         * \param[out] T 1D vector corresponding to Primitive transformation matrix
         */
        void getObjectTransformationMatrix(uint ObjID, float (&T)[16]) const;

        //! Method to set the Affine transformation matrix of an Object
        /**
         * \param[in] ObjID Identifier of the object.
         * \param[in] T 1D vector corresponding to Primitive transformation matrix
         */
        void setObjectTransformationMatrix(uint ObjID, float (&T)[16]) const;

        //! Method to set the Affine transformation matrix of an Object for a vector Object IDs
        /**
         * \param[in] ObjIDs Vector of identifiers of the objects.
         * \param[in] T 1D vector corresponding to Primitive transformation matrix
         */
        void setObjectTransformationMatrix(const std::vector<uint> &ObjIDs, float (&T)[16]) const;

        //! Sets the average normal of a given object in the context
        /**
         * This function adjusts the transformation matrix of the specified object to align
         * its average normal with a given direction, while maintaining its forward direction
         * in world space.
         * \param[in] ObjID The unique identifier of the object whose average normal is being set.
         * \param[in] origin The origin point about which the rotation is applied.
         * \param[in] new_normal The desired new average normal direction for the object.
         */
        void setObjectAverageNormal(uint ObjID, const vec3 &origin, const vec3 &new_normal) const;

        //! Set the origin position of the object about which it can be rotated and scaled
        /**
         * Note that this does not change the position of the object in the scene, but rather sets the origin point about which the object can later be rotated and scaled.
         *
         * \param[in] ObjID Identifier of the object.
         * \param[in] origin (x,y,z) Coordinates of the new origin point.
         */
        void setObjectOrigin(uint ObjID, const vec3 &origin) const;

        //! Method to check whether an Object has texture data
        /**
         * \param[in] ObjID Identifier of the object.
         */
        [[nodiscard]] bool objectHasTexture(uint ObjID) const;

        //! Method to check if an Object contains a Primitive
        /**
         * \param[in] ObjID Identifier of the object.
         * \param[in] UUID Universal unique identifier of primitive.
         */
        [[nodiscard]] bool doesObjectContainPrimitive(uint ObjID, uint UUID) const;

        //! Override the color in the texture map for all primitives in the Compound Object, in which case the primitives will be colored by the constant RGB color, but will apply the transparency channel in the texture to determine its shape
        /**
         * \param[in] ObjID Identifier of the object.
         */
        void overrideObjectTextureColor(uint ObjID) const;

        //! Override the color in the texture map for all primitives in the Compound Object, in which case the primitives will be colored by the constant RGB color, but will apply the transparency channel in the texture to determine its shape
        /**
         * \param[in] ObjIDs Vector of object identifiers.
         */
        void overrideObjectTextureColor(const std::vector<uint> &ObjIDs) const;

        //! For all primitives in the Compound Object, use the texture map to color the primitives rather than the constant RGB color. This is function reverses a previous call to overrideTextureColor(). Note that using the texture color is the
        //! default behavior.
        /**
         * \param[in] ObjID Identifier of the object.
         */
        void useObjectTextureColor(uint ObjID) const;

        //! For all primitives in the Compound Object, use the texture map to color the primitives rather than the constant RGB color. This is function reverses a previous call to overrideTextureColor(). Note that using the texture color is the
        //! default behavior.
        /**
         * \param[in] ObjIDs Vector of object identifiers.
         */
        void useObjectTextureColor(const std::vector<uint> &ObjIDs);

        //! Get the axis-aligned bounding box for a single object
        /**
         * \param[in] ObjID Identifier of the object.
         * \param[out] min_corner (x,y,z) coordinate of the bounding box corner in the -x, -y and -z direction.
         * \param[out] max_corner (x,y,z) coordinate of the bounding box corner in the +x, +y and +z direction.
         */
        void getObjectBoundingBox(uint ObjID, vec3 &min_corner, vec3 &max_corner) const;

        //! Get the axis-aligned bounding box for a group of objects
        /**
         * \param[in] ObjIDs Vector of object identifiers.
         * \param[out] min_corner (x,y,z) coordinate of the bounding box corner in the -x, -y and -z direction.
         * \param[out] max_corner (x,y,z) coordinate of the bounding box corner in the +x, +y and +z direction.
         */
        void getObjectBoundingBox(const std::vector<uint> &ObjIDs, vec3 &min_corner, vec3 &max_corner) const;

        //! Prints object properties to console (useful for debugging purposes)
        /**
         * \param[in] ObjID Object ID of the object that's information will be printed'.
         */
        void printObjectInfo(uint ObjID) const;

        //! Return labels for all object data for this particular object
        [[nodiscard]] std::vector<std::string> listObjectData(uint ObjID) const;

        //! Return labels for all primitive data for this particular primitive
        [[nodiscard]] std::vector<std::string> listPrimitiveData(uint UUID) const;

        //! Get fraction of primitive surface area that is non-transparent
        /**
         * \param[in] UUID Universal unique identifier for primitive.
         * \return Fraction of non-transparent area (=1 if primitive does not have a semi-transparent texture).
         */
        [[nodiscard]] float getPrimitiveSolidFraction(uint UUID) const;

        //! Method to return the normal vector of a Primitive
        /**
         * \param[in] UUID Universal unique identifier of primitive.
         */
        [[nodiscard]] helios::vec3 getPrimitiveNormal(uint UUID) const;

        //! Method to return the Affine transformation matrix of a Primitive
        /**
         * \param[in] UUID Universal unique identifier of primitive.
         * \param[out] T 1D vector corresponding to Primitive transformation matrix
         */
        void getPrimitiveTransformationMatrix(uint UUID, float (&T)[16]) const;

        //! Method to set the Affine transformation matrix of a Primitive
        /**
         * \param[in] UUID Universal unique identifier of primitive.
         * \param[in] T 1D vector corresponding to Primitive transformation matrix
         */
        void setPrimitiveTransformationMatrix(uint UUID, float (&T)[16]);

        //! Method to set the Affine transformation matrix of a Primitive for a vector UUIDs
        /**
         * \param[in] UUIDs Vector of universal unique identifiers of primitives.
         * \param[in] T 1D vector corresponding to Primitive transformation matrix
         */
        void setPrimitiveTransformationMatrix(const std::vector<uint> &UUIDs, float (&T)[16]);

        //! Method to return the (x,y,z) coordinates of the vertices of a Primitive
        /**
         * \param[in] UUID Universal unique identifier of primitive.
         */
        [[nodiscard]] std::vector<helios::vec3> getPrimitiveVertices(uint UUID) const;

        //! Method to return the diffuse color of a Primitive
        /**
         * \param[in] UUID Universal unique identifier of primitive.
         */
        [[nodiscard]] helios::RGBcolor getPrimitiveColor(uint UUID) const;

        //! Method to return the diffuse color of a Primitive
        /**
         * \param[in] UUID Universal unique identifier of primitive.
         */
        [[nodiscard]] helios::RGBcolor getPrimitiveColorRGB(uint UUID) const;

        //! Method to return the diffuse color of a Primitive with transparency
        /**
         * \param[in] UUID Universal unique identifier of primitive.
         */
        [[nodiscard]] helios::RGBAcolor getPrimitiveColorRGBA(uint UUID) const;

        //! Method to set the diffuse color of a Primitive
        /**
         * \param[in] UUID Universal unique identifier of primitive.
         * \param[in] color New color of primitive
         * \note A primitive with an automatic material moves to the automatic material of its new appearance, so primitives created later with the original appearance are unaffected. A named material is changed in place if this primitive is its only user, and otherwise copied for this primitive (a material renamed from an automatic one is always copied, since a plug-in may give it to the primitives it creates later); to change a named material for every primitive using it, use setMaterialColor(), setMaterialTexture() or setMaterialTextureColorOverride().
         */
        void setPrimitiveColor(uint UUID, const helios::RGBcolor &color) const;

        //! Method to set the diffuse color of a Primitive for a vector of UUIDs
        /**
         * \param[in] UUIDs Vector of universal unique identifiers of primitives.
         * \param[in] color New color of primitive
         * \note A primitive with an automatic material moves to the automatic material of its new appearance, so primitives created later with the original appearance are unaffected. A named material is changed in place if this primitive is its only user, and otherwise copied for this primitive (a material renamed from an automatic one is always copied, since a plug-in may give it to the primitives it creates later); to change a named material for every primitive using it, use setMaterialColor(), setMaterialTexture() or setMaterialTextureColorOverride().
         */
        void setPrimitiveColor(const std::vector<uint> &UUIDs, const helios::RGBcolor &color) const;

        //! Method to set the diffuse color of a Primitive with transparency
        /**
         * \param[in] UUID Universal unique identifier of primitive.
         * \param[in] color New color of primitive
         * \note A primitive with an automatic material moves to the automatic material of its new appearance, so primitives created later with the original appearance are unaffected. A named material is changed in place if this primitive is its only user, and otherwise copied for this primitive (a material renamed from an automatic one is always copied, since a plug-in may give it to the primitives it creates later); to change a named material for every primitive using it, use setMaterialColor(), setMaterialTexture() or setMaterialTextureColorOverride().
         */
        void setPrimitiveColor(uint UUID, const helios::RGBAcolor &color) const;

        //! Method to set the diffuse color of a Primitive with transparency for a vector of UUIDs
        /**
         * \param[in] UUIDs Vector of universal unique identifiers of primitives.
         * \param[in] color New color of primitive
         * \note A primitive with an automatic material moves to the automatic material of its new appearance, so primitives created later with the original appearance are unaffected. A named material is changed in place if this primitive is its only user, and otherwise copied for this primitive (a material renamed from an automatic one is always copied, since a plug-in may give it to the primitives it creates later); to change a named material for every primitive using it, use setMaterialColor(), setMaterialTexture() or setMaterialTextureColorOverride().
         */
        void setPrimitiveColor(const std::vector<uint> &UUIDs, const helios::RGBAcolor &color) const;

        //! Get the path to texture map file for primitive. If primitive does not have a texture map, the result will be an empty string.
        /**
         * \param[in] UUID Unique universal identifier of primitive to be queried
         * @return Path to texture map file.
         */
        [[nodiscard]] std::string getPrimitiveTextureFile(uint UUID) const;

        //! Set the texture map file for a primitive
        /**
         * \param[in] UUID Unique universal identifier of primitive to be queried.
         * \param[in] texturefile Path to texture image file. An empty string removes the primitive's texture.
         * \note The texture is loaded if the Context has not already loaded it, and an error is raised if the file cannot be used. The primitive's solid fraction, and therefore its area, is recomputed from the new texture's transparency channel.
         * Facets of a leaf or other object that were discarded at creation because they were fully transparent in the previous texture are not restored. A different texture removes the primitive's color texture and spectral texture, which were
         * matched to the old one; the texture it already has changes nothing.
         * \note A primitive with an automatic material moves to the automatic material of its new appearance, so primitives created later with the original appearance are unaffected. A named material is changed in place if this primitive is its only user, and otherwise copied for this primitive (a material renamed from an automatic one is always copied, since a plug-in may give it to the primitives it creates later); to change a named material for every primitive using it, use setMaterialColor(), setMaterialTexture() or setMaterialTextureColorOverride().
         */
        void setPrimitiveTextureFile(uint UUID, const std::string &texturefile);

        //! Set an image that gives a primitive its color, while the texture of its material continues to give its shape
        /**
         * This changes how a primitive looks without changing its material, its area, or its transparency mask, so it can be used to change the appearance of many primitives repeatedly, such as leaves that yellow as they age. A radiation model does not rebuild its geometry as a result.
         * \param[in] UUID Unique universal identifier of the primitive.
         * \param[in] color_texture_file Path to the image, which must match the primitive's texture as described in \ref validateColorTexture(). An empty string removes the image, so that the primitive is colored by its texture again.
         * \note The image is removed if the primitive's texture later changes, since it was matched to the previous one.
         */
        void setPrimitiveColorTexture(uint UUID, const std::string &color_texture_file);

        //! Set an image that gives each of several primitives its color, while the texture of its material continues to give its shape
        /**
         * \param[in] UUIDs Vector of unique universal identifiers of the primitives.
         * \param[in] color_texture_file Path to the image. See \ref setPrimitiveColorTexture(uint, const std::string &).
         */
        void setPrimitiveColorTexture(const std::vector<uint> &UUIDs, const std::string &color_texture_file);

        //! Get the image that gives a primitive its color
        /**
         * \param[in] UUID Unique universal identifier of the primitive.
         * \return The image given by \ref setPrimitiveColorTexture(uint, const std::string &) if there is one, and otherwise the primitive's texture, which is empty if it has none.
         * \note Use \ref getPrimitiveTextureFile() for the image that gives the primitive its shape.
         */
        [[nodiscard]] std::string getPrimitiveColorTextureFile(uint UUID) const;

        //! Give a primitive a tangent-space normal map
        /**
         * The primitive's material is not edited if other primitives share it: like \ref setPrimitiveColor(uint, const helios::RGBcolor &) const, the primitive moves to (or gets a copy of) a material with the new
         * map, so a map set on one leaf does not spread to the others. A user-named material whose only user is this primitive is edited, as a color change edits it, so primitives given that material later also get the map. See \ref
         * setMaterialNormalMap() for the convention and the meaning of the arguments.
         * \param[in] UUID Unique universal identifier of the primitive, which must be a patch or a triangle with texture (u,v) coordinates
         * \param[in] normal_map_file Path to the normal map (PNG or JPEG)
         * \param[in] strength Factor on the tilt of the normals; 1 (default) keeps the map as authored
         * \param[in] flip_green True for a map made in the DirectX convention
         */
        void setPrimitiveNormalMap(uint UUID, const std::string &normal_map_file, float strength = 1.f, bool flip_green = false);

        //! Give primitives a tangent-space normal map
        /**
         * \param[in] UUIDs Unique universal identifiers of the primitives. All are checked before any is changed.
         * \param[in] normal_map_file Path to the normal map (PNG or JPEG)
         * \param[in] strength Factor on the tilt of the normals; 1 (default) keeps the map as authored
         * \param[in] flip_green True for a map made in the DirectX convention
         * \note See \ref setPrimitiveNormalMap(uint, const std::string &, float, bool).
         */
        void setPrimitiveNormalMap(const std::vector<uint> &UUIDs, const std::string &normal_map_file, float strength = 1.f, bool flip_green = false);

        //! Give a primitive a bump (height) map
        /**
         * See \ref setMaterialBumpMap() for the meaning of the arguments and \ref setPrimitiveNormalMap(uint, const std::string &, float, bool) for how the primitive's material changes.
         * \param[in] UUID Unique universal identifier of the primitive, which must be a patch or a triangle with texture (u,v) coordinates
         * \param[in] bump_map_file Path to the bump map
         * \param[in] strength Displacement, in texels, of the full height range
         */
        void setPrimitiveBumpMap(uint UUID, const std::string &bump_map_file, float strength);

        //! Give primitives a bump (height) map
        /**
         * \param[in] UUIDs Unique universal identifiers of the primitives. All are checked before any is changed.
         * \param[in] bump_map_file Path to the bump map
         * \param[in] strength Displacement, in texels, of the full height range
         */
        void setPrimitiveBumpMap(const std::vector<uint> &UUIDs, const std::string &bump_map_file, float strength);

        //! Remove the normal or bump map of a primitive
        /**
         * \param[in] UUID Unique universal identifier of the primitive. Nothing happens if it has no map.
         */
        void clearPrimitiveNormalMap(uint UUID);

        //! Remove the normal or bump map of primitives
        /**
         * \param[in] UUIDs Unique universal identifiers of the primitives
         */
        void clearPrimitiveNormalMap(const std::vector<uint> &UUIDs);

        //! Get the normal or bump map file of a primitive
        /**
         * \param[in] UUID Unique universal identifier of the primitive
         * \return The file of the primitive's material, or an empty string if it has none
         */
        [[nodiscard]] std::string getPrimitiveNormalMapFile(uint UUID) const;

        //! Get the kind of normal map a primitive has
        /**
         * \param[in] UUID Unique universal identifier of the primitive
         * \return NORMAL_MAP_TANGENT_SPACE, NORMAL_MAP_BUMP, or NORMAL_MAP_NONE
         */
        [[nodiscard]] NormalMapKind getPrimitiveNormalMapKind(uint UUID) const;

        //! Get the strength of a primitive's normal or bump map
        /**
         * \param[in] UUID Unique universal identifier of the primitive
         * \return The strength of its material's map, or 1 if it has none
         */
        [[nodiscard]] float getPrimitiveNormalMapStrength(uint UUID) const;

        //! Get the (u,v) coordinates with which a primitive samples its normal map
        /**
         * \param[in] UUID Unique universal identifier of the primitive
         * \return The primitive's texture (u,v) coordinates, or the corners of the whole image, (0,0), (1,0), (1,1), (0,1), for a patch without any. A triangle without (u,v) coordinates, or a voxel, raises an error.
         */
        [[nodiscard]] std::vector<vec2> getPrimitiveNormalMapUV(uint UUID) const;

        //! Check that an image can give color to primitives whose shape comes from a given texture, and raise an error explaining the mismatch if not
        /**
         * The two images must have the same resolution and identical transparency, pixel by pixel. Everything that uses the shape of a primitive reads it from its texture, so an image with a different outline would be drawn with a shape that disagrees with the primitive's area and with what other plug-ins see.
         * \param[in] shape_texture_file Path to the texture that gives the shape.
         * \param[in] color_texture_file Path to the image that gives the color.
         */
        void validateColorTexture(const std::string &shape_texture_file, const std::string &color_texture_file);

        //! Register a spectral palette, which lists the optical spectra of each class of a class map
        /**
         * Class \f$k\f$ of a class map takes the spectra of entry \f$k-1\f$ of the palette; class 0 marks transparent texels. The spectra are named by global data labels and are not looked up here, so a palette can name spectra that a plug-in loads
         * later (for example from a spectral library).
         * \param[in] label Name of the palette.
         * \param[in] classes Spectra of classes 1, 2, ... in order. Each needs a reflectivity spectrum label; the transmissivity label may be empty. At most 65535 classes.
         * \note Registering the same classes under a label that already exists does nothing, so a file can be loaded twice. Different classes under an existing label raise an error: register them under a new label, and use \ref
         * setPrimitiveSpectralPalette() to switch primitives to it.
         */
        void addSpectralPalette(const std::string &label, const std::vector<SpectralTextureClass> &classes);

        //! Check whether a spectral palette has been registered
        /**
         * \param[in] label Name of the palette.
         * \return True if \ref addSpectralPalette() has registered a palette with this label.
         */
        [[nodiscard]] bool doesSpectralPaletteExist(const std::string &label) const;

        //! Get the classes of a spectral palette
        /**
         * \param[in] label Name of the palette, which must exist.
         * \return Spectra of classes 1, 2, ... in order.
         */
        [[nodiscard]] const std::vector<SpectralTextureClass> &getSpectralPalette(const std::string &label) const;

        //! Give a primitive a spectral texture: a class map laid over it like its texture, and a palette giving the spectra of each class
        /**
         * The class map is a single-channel 8-bit or 16-bit grayscale PNG (see \ref helios::readPNGSingleChannel()) mapped onto the primitive with the same (u,v) coordinates as its texture. It must agree with the primitive's shape:
         * - With a texture that has a transparency channel, the class map has the texture's resolution, and class 0 marks exactly its transparent texels. As everywhere in Helios, a texel is opaque if its alpha is at least 250 (of 255) and
         * transparent otherwise, so partly transparent edge texels must be class 0.
         * - With a texture that has no transparency channel, the class map has the texture's resolution and contains no class 0.
         * - Without a texture, the primitive must be a patch, which maps the whole class map; any resolution is allowed and the class map contains no class 0.
         *
         * Each class must have an entry in the palette. Giving a primitive a different class map changes its shape as far as other plug-ins are concerned (for example, a radiation model rebuilds its geometry), but leaves its material, texture and
         * area unchanged.
         * \param[in] UUID Unique universal identifier of the primitive, which must be a patch or triangle.
         * \param[in] class_map_file Path to the class map.
         * \param[in] palette_label Name of a palette registered with \ref addSpectralPalette().
         * \note The spectral texture is removed if the primitive's texture later changes, since the class map was matched to the previous one. A tile without a texture whose sub-patches have spectral textures cannot be subdivided again with \ref
         * setTileObjectSubdivisionCount(), since each new sub-patch would repeat the whole class map.
         */
        void setPrimitiveSpectralTexture(uint UUID, const std::string &class_map_file, const std::string &palette_label);

        //! Give each of several primitives a spectral texture
        /**
         * \param[in] UUIDs Vector of unique universal identifiers of the primitives.
         * \param[in] class_map_file Path to the class map.
         * \param[in] palette_label Name of a palette registered with \ref addSpectralPalette().
         * \note Every primitive is checked before any is changed. See \ref setPrimitiveSpectralTexture(uint, const std::string &, const std::string &).
         */
        void setPrimitiveSpectralTexture(const std::vector<uint> &UUIDs, const std::string &class_map_file, const std::string &palette_label);

        //! Change the palette of a primitive that has a spectral texture, keeping its class map
        /**
         * This changes the spectra of each class without changing the primitive's shape, so it can be used to change the optical properties of many primitives repeatedly, such as leaves that senesce: the class map records where each change begins,
         * and each stage is a palette.
         * \param[in] UUID Unique universal identifier of the primitive, which must have a spectral texture.
         * \param[in] palette_label Name of a palette registered with \ref addSpectralPalette(), with an entry for every class in the primitive's class map.
         */
        void setPrimitiveSpectralPalette(uint UUID, const std::string &palette_label);

        //! Change the palette of each of several primitives that have a spectral texture
        /**
         * \param[in] UUIDs Vector of unique universal identifiers of the primitives.
         * \param[in] palette_label Name of a registered palette. See \ref setPrimitiveSpectralPalette(uint, const std::string &).
         */
        void setPrimitiveSpectralPalette(const std::vector<uint> &UUIDs, const std::string &palette_label);

        //! Remove the spectral texture of a primitive, if it has one
        /**
         * \param[in] UUID Unique universal identifier of the primitive.
         */
        void clearPrimitiveSpectralTexture(uint UUID);

        //! Remove the spectral textures of several primitives
        /**
         * \param[in] UUIDs Vector of unique universal identifiers of the primitives.
         */
        void clearPrimitiveSpectralTexture(const std::vector<uint> &UUIDs);

        //! Check whether a primitive has a spectral texture
        /**
         * \param[in] UUID Unique universal identifier of the primitive.
         * \return True if \ref setPrimitiveSpectralTexture() has given it one that has not since been removed.
         */
        [[nodiscard]] bool primitiveHasSpectralTexture(uint UUID) const;

        //! Get the class map of a primitive's spectral texture
        /**
         * \param[in] UUID Unique universal identifier of the primitive.
         * \return Path to the class map, or an empty string if the primitive has no spectral texture.
         */
        [[nodiscard]] std::string getPrimitiveSpectralTextureFile(uint UUID) const;

        //! Get the palette of a primitive's spectral texture
        /**
         * \param[in] UUID Unique universal identifier of the primitive.
         * \return Name of the palette, or an empty string if the primitive has no spectral texture.
         */
        [[nodiscard]] std::string getPrimitiveSpectralPalette(uint UUID) const;

        //! Get the classes of a class map that has been given to a primitive
        /**
         * \param[in] class_map_file Path to the class map, which must have been read by \ref setPrimitiveSpectralTexture() (a class map is read, and then kept, the first time it is passed to it).
         * \param[out] resolution Width and height of the class map in texels.
         * \return Class of each texel, row by row from the top of the image (index at [row*width+column]).
         */
        [[nodiscard]] const std::vector<uint16_t> &getSpectralTextureClassMap(const std::string &class_map_file, helios::int2 &resolution) const;

        //! Get the size (number of pixels) of primitive texture map image.
        /**
         * \param[in] UUID Unique universal identifier of primitive to be queried
         * @return Texture image resolution (columns x rows).
         */
        [[nodiscard]] helios::int2 getPrimitiveTextureSize(uint UUID) const;

        //! Get u-v texture coordinates at primitive vertices
        /**
         * \param[in] UUID Unique universal identifier of primitive to be queried
         */
        [[nodiscard]] std::vector<vec2> getPrimitiveTextureUV(uint UUID) const;

        //! Check if primitive texture map has a transparency channel
        /**
         * \param[in] UUID Unique universal identifier of primitive to be queried
         * \return True if transparency channel data exists, false otherwise
         */
        [[nodiscard]] bool primitiveTextureHasTransparencyChannel(uint UUID) const;

        //! Get the transparency channel pixel data from primitive texture map. If transparency channel does not exist, an error will be thrown.
        /**
         * \param[in] UUID Unique universal identifier of primitive to be queried
         * \return Transparency value (0 or 1) for each pixel in primitive texture map.
         */
        [[nodiscard]] const std::vector<std::vector<bool>> *getPrimitiveTextureTransparencyData(uint UUID) const;

        //! Override the color in the texture map for all primitives in the Compound Object, in which case the primitives will be colored by the constant RGB color, but will apply the transparency channel in the texture to determine its shape
        /**
         * \param[in] UUID Universal unique identifier of primitive.
         * \note A primitive with an automatic material moves to the automatic material of its new appearance, so primitives created later with the original appearance are unaffected. A named material is changed in place if this primitive is its only user, and otherwise copied for this primitive (a material renamed from an automatic one is always copied, since a plug-in may give it to the primitives it creates later); to change a named material for every primitive using it, use setMaterialColor(), setMaterialTexture() or setMaterialTextureColorOverride().
         */
        void overridePrimitiveTextureColor(uint UUID) const;

        //! Override the color in the texture map for multiple primitives, in which case the primitives will be colored by the constant RGB color, but will apply the transparency channel in the texture to determine its shape
        /**
         * \param[in] UUIDs Vector of universal unique identifier of primitives.
         * \note A primitive with an automatic material moves to the automatic material of its new appearance, so primitives created later with the original appearance are unaffected. A named material is changed in place if this primitive is its only user, and otherwise copied for this primitive (a material renamed from an automatic one is always copied, since a plug-in may give it to the primitives it creates later); to change a named material for every primitive using it, use setMaterialColor(), setMaterialTexture() or setMaterialTextureColorOverride().
         */
        void overridePrimitiveTextureColor(const std::vector<uint> &UUIDs) const;

        //! Use the texture map to color the primitive rather than the constant RGB color. This is function reverses a previous call to overrideTextureColor(). Note that using the texture color is the default behavior.
        /**
         * \param[in] UUID Universal unique identifier of primitive.
         * \note A primitive with an automatic material moves to the automatic material of its new appearance, so primitives created later with the original appearance are unaffected. A named material is changed in place if this primitive is its only user, and otherwise copied for this primitive (a material renamed from an automatic one is always copied, since a plug-in may give it to the primitives it creates later); to change a named material for every primitive using it, use setMaterialColor(), setMaterialTexture() or setMaterialTextureColorOverride().
         */
        void usePrimitiveTextureColor(uint UUID) const;

        //! Use the texture map to color the primitives rather than the constant RGB color. This is function reverses a previous call to overrideTextureColor(). Note that using the texture color is the default behavior.
        /**
         * \param[in] UUIDs Vector of universal unique identifier of primitives.
         * \note A primitive with an automatic material moves to the automatic material of its new appearance, so primitives created later with the original appearance are unaffected. A named material is changed in place if this primitive is its only user, and otherwise copied for this primitive (a material renamed from an automatic one is always copied, since a plug-in may give it to the primitives it creates later); to change a named material for every primitive using it, use setMaterialColor(), setMaterialTexture() or setMaterialTextureColorOverride().
         */
        void usePrimitiveTextureColor(const std::vector<uint> &UUIDs) const;

        //! Check if color of texture map is overridden by the diffuse R-G-B color of the primitive
        /**
         * \param[in] UUID Unique universal identifier of primitive to be queried
         */
        [[nodiscard]] bool isPrimitiveTextureColorOverridden(uint UUID) const;

        //! Prints primitive properties to console (useful for debugging purposes)
        /**
         * \param[in] UUID Universal unique identifier of primitive.
         */
        void printPrimitiveInfo(uint UUID) const;

        //! Report accumulated API design warnings and clear the aggregator
        /**
         * \brief Reports warnings about inefficient API usage (e.g., per-primitive materials).
         * \note These warnings aggregate across multiple calls and are reported once with counts.
         */
        void reportAPIWarnings() const;

        //-------- Material Management Methods ---------- //

        //! Add a new material with the given label
        /**
         * \param[in] material_label Unique string identifier for the material
         * \note Creates a material with default properties (black color, no texture).
         *       If a material with this label already exists, it will be overwritten with a warning: its properties are reset to the
         *       defaults, and any primitives assigned to the label remain assigned to it.
         */
        void addMaterial(const std::string &material_label);

        //! Rename a material's label
        /**
         * The material is then found only by its new label. Renaming an automatic material (one created for a primitive's color or texture) does not make it the
         * material of primitives created later with that appearance: they get an automatic material of their own, and the material is shared only by the
         * primitives it is assigned to (see assignMaterialToPrimitive()).
         * \param[in] old_label Current label of the material
         * \param[in] new_label New label to assign
         * \note The new label must not start with '__' (reserved prefix).
         */
        void renameMaterial(const std::string &old_label, const std::string &new_label);

        //! Check if a material with the given label exists
        /**
         * \param[in] material_label String identifier for the material
         * \return True if material exists, false otherwise
         */
        [[nodiscard]] bool doesMaterialExist(const std::string &material_label) const;

        //! Get list of all material labels
        /**
         * \return Vector of all user-defined material labels (excludes internal default material)
         */
        [[nodiscard]] std::vector<std::string> listMaterials() const;

        //! Get the color of a material
        /**
         * \param[in] material_label String identifier for the material
         * \return RGBA color of the material
         */
        [[nodiscard]] RGBAcolor getMaterialColor(const std::string &material_label) const;

        //! Get the texture file path of a material
        /**
         * \param[in] material_label String identifier for the material
         * \return Path to texture file (empty string if no texture)
         */
        [[nodiscard]] std::string getMaterialTexture(const std::string &material_label) const;

        //! Check if material texture color is overridden
        /**
         * \param[in] material_label String identifier for the material
         * \return True if texture color is overridden with solid color
         */
        [[nodiscard]] bool isMaterialTextureColorOverridden(const std::string &material_label) const;

        //! Set the color of a material
        /**
         * \param[in] material_label String identifier for the material
         * \param[in] color New RGBA color for the material
         * \note This will affect all primitives that reference this material, which are marked dirty. Finding them requires a scan of all primitives if the material is in use, so changing many materials on a large scene is best done before they are assigned.
         */
        void setMaterialColor(const std::string &material_label, const RGBAcolor &color);

        //! Set the texture of a material
        /**
         * \param[in] material_label String identifier for the material
         * \param[in] texture_file Path to texture image file. An empty string removes the material's texture.
         * \note This will affect all primitives that reference this material: they are marked dirty, and their solid fractions, and therefore their areas, are recomputed from the new texture's transparency channel.
         */
        void setMaterialTexture(const std::string &material_label, const std::string &texture_file);

        //! Set whether the material should override texture color with solid color
        /**
         * \param[in] material_label String identifier for the material
         * \param[in] override If true, use solid color even when texture is present
         * \note This will affect all primitives that reference this material
         */
        void setMaterialTextureColorOverride(const std::string &material_label, bool override);

        //! Get the twosided flag of a material
        /**
         * \param[in] material_label String identifier for the material
         * \return The twosided flag value (0=one-sided, 1=two-sided)
         */
        [[nodiscard]] uint getMaterialTwosidedFlag(const std::string &material_label) const;

        //! Set the twosided flag of a material
        /**
         * \param[in] material_label String identifier for the material
         * \param[in] twosided_flag 0=one-sided, 1=two-sided
         * \note This will affect all primitives that reference this material
         */
        void setMaterialTwosidedFlag(const std::string &material_label, uint twosided_flag);

        //! Give a material a tangent-space normal map
        /**
         * A normal map tilts the shading normal across a primitive's surface without changing its geometry, so that relief such as leaf veins or bark furrows shades as it would on the real surface.
         * The map is sampled with the primitive's texture (u,v) coordinates, with the tangent space of OpenGL, glTF and Blender: red is the tilt toward increasing u (right in the image), green toward
         * increasing v (up in the image), and blue the component along the primitive's normal (see \ref NormalMapTexels). Every primitive using the material needs a (u,v) frame: a patch, or a triangle
         * with texture coordinates. The image is decoded when this is called, so an unreadable image or a grayscale one (a height map, for \ref setMaterialBumpMap()) raises an error here.
         * \param[in] material_label String identifier for the material
         * \param[in] normal_map_file Path to the normal map (PNG or JPEG)
         * \param[in] strength Factor on the tilt of the normals; 1 (default) keeps the map as authored. Must be greater than zero.
         * \param[in] flip_green True for a map made in the DirectX convention, whose green channel points down the image
         * \note A material holds either a normal map or a bump map; setting one while the other is set raises an error, so call \ref clearMaterialNormalMap() first. Helios's own materials
         * (labels beginning with "__", which it shares among every primitive of the same appearance) cannot be edited here; use \ref setPrimitiveNormalMap(uint, const std::string &, float, bool) on the primitives instead.
         */
        void setMaterialNormalMap(const std::string &material_label, const std::string &normal_map_file, float strength = 1.f, bool flip_green = false);

        //! Give a material a bump (height) map
        /**
         * The heights are converted to tangent-space normals as described for \ref decodeNormalMapImage(), and from then on behave exactly as a normal map would (see \ref setMaterialNormalMap()).
         * \param[in] material_label String identifier for the material
         * \param[in] bump_map_file Path to the bump map: an 8- or 16-bit grayscale PNG (read at full precision), or an RGB PNG or JPEG (read as luminance)
         * \param[in] strength Displacement, in texels of the image, of the full height range from 0 (black) to 1 (white). Must be greater than zero.
         * \note A material holds either a normal map or a bump map; setting one while the other is set raises an error, so call \ref clearMaterialNormalMap() first.
         */
        void setMaterialBumpMap(const std::string &material_label, const std::string &bump_map_file, float strength);

        //! Change the strength of a material's normal or bump map
        /**
         * \param[in] material_label String identifier for the material, which must have a normal or bump map
         * \param[in] strength New strength (see \ref setMaterialNormalMap() and \ref setMaterialBumpMap()). Must be greater than zero.
         */
        void setMaterialNormalMapStrength(const std::string &material_label, float strength);

        //! Remove a material's normal or bump map
        /**
         * \param[in] material_label String identifier for the material. Nothing happens if it has no map.
         */
        void clearMaterialNormalMap(const std::string &material_label);

        //! Get the normal or bump map file of a material
        /**
         * \param[in] material_label String identifier for the material
         * \return The file as it was given, or an empty string if the material has none
         */
        [[nodiscard]] std::string getMaterialNormalMapFile(const std::string &material_label) const;

        //! Get the kind of map a material holds in its normal map slot
        /**
         * \param[in] material_label String identifier for the material
         * \return NORMAL_MAP_TANGENT_SPACE, NORMAL_MAP_BUMP, or NORMAL_MAP_NONE
         */
        [[nodiscard]] NormalMapKind getMaterialNormalMapKind(const std::string &material_label) const;

        //! Get the strength of a material's normal or bump map
        /**
         * \param[in] material_label String identifier for the material
         * \return The strength, which is 1 for a material without a map
         */
        [[nodiscard]] float getMaterialNormalMapStrength(const std::string &material_label) const;

        //! Check whether a material's normal map uses the DirectX convention (green pointing down the image)
        /**
         * \param[in] material_label String identifier for the material
         * \return True if the green channel is flipped when the map is decoded
         */
        [[nodiscard]] bool isMaterialNormalMapGreenFlipped(const std::string &material_label) const;

        //! Get the decoded normals of a material's normal or bump map
        /**
         * The normals are decoded once and shared with every later request for the same file, kind, strength and flip (see \ref clearNormalMapCache()).
         * \param[in] materialID Numeric identifier of the material (see \ref getPrimitiveMaterialID())
         * \return The decoded normals, or nullptr if the material has no map
         */
        [[nodiscard]] std::shared_ptr<const NormalMapTexels> getMaterialNormalMapTexels(uint materialID) const;

        //! Get decoded normals of a normal or bump map image
        /**
         * \param[in] file Path to the image
         * \param[in] kind NORMAL_MAP_TANGENT_SPACE or NORMAL_MAP_BUMP
         * \param[in] strength Strength of the map (see \ref decodeNormalMapImage())
         * \param[in] flip_green Whether the green channel of a tangent-space map is flipped
         * \return The decoded normals, decoded once and then shared with every later request with the same arguments
         */
        [[nodiscard]] std::shared_ptr<const NormalMapTexels> getNormalMapTexels(const std::string &file, NormalMapKind kind, float strength, bool flip_green) const;

        //! Release the decoded normal and bump maps held by the Context
        /**
         * Consumers that have copied the normals elsewhere (for example to a GPU) can free the Context's copy; any later request decodes the image again. Holders of a pointer returned earlier keep it valid.
         */
        void clearNormalMapCache();

        //! Get the twosided flag for a primitive, checking material first, then primitive data
        /**
         * \param[in] UUID Unique universal identifier of primitive
         * \param[in] default_value Default value if neither material nor primitive data exists (default: 1 = two-sided)
         * \return The twosided flag value (0=one-sided, 1=two-sided, 2=transparent, 3=special)
         * \note If the primitive has a user-assigned material (not __auto_ or __default__),
         *       the material's twosided_flag is used. Otherwise, primitive data is checked.
         */
        [[nodiscard]] uint getPrimitiveTwosidedFlag(uint UUID, uint default_value = 1) const;

        //! Assign a material to a primitive
        /**
         * \param[in] UUID Unique universal identifier of primitive
         * \param[in] material_label String identifier for the material to assign
         * \note Throws helios_runtime_error if material label does not exist
         * \note A primitive's texture comes from its material, so assigning a material with a different texture, or with none, replaces the primitive's texture and recomputes its solid fraction and area. A textured leaf assigned a material without a texture loses its shape and becomes a solid surface.
         */
        void assignMaterialToPrimitive(uint UUID, const std::string &material_label);

        //! Assign a material to multiple primitives
        /**
         * \param[in] UUIDs Vector of primitive unique universal identifiers
         * \param[in] material_label String identifier for the material to assign
         * \note Throws helios_runtime_error if material label does not exist
         */
        void assignMaterialToPrimitive(const std::vector<uint> &UUIDs, const std::string &material_label);

        //! Assign a material to all primitives in a compound object
        /**
         * \param[in] ObjID Unique identifier for the compound object
         * \param[in] material_label String identifier for the material to assign
         * \note Throws helios_runtime_error if material label does not exist
         */
        void assignMaterialToObject(uint ObjID, const std::string &material_label);

        //! Assign a material to all primitives in multiple compound objects
        /**
         * \param[in] ObjIDs Vector of compound object identifiers
         * \param[in] material_label String identifier for the material to assign
         * \note Throws helios_runtime_error if material label does not exist
         */
        void assignMaterialToObject(const std::vector<uint> &ObjIDs, const std::string &material_label);

        //! Get the material label assigned to a primitive
        /**
         * \param[in] UUID Unique universal identifier of primitive
         * \return Material label (empty string if primitive uses the default material)
         */
        [[nodiscard]] std::string getPrimitiveMaterialLabel(uint UUID) const;

        //! Get all primitives that use a given material
        /**
         * \param[in] material_label String identifier for the material
         * \return Vector of UUIDs for all primitives using this material
         */
        [[nodiscard]] std::vector<uint> getPrimitivesUsingMaterial(const std::string &material_label) const;

        //! Delete a material by label
        /**
         * \param[in] material_label String identifier for the material to delete
         * \note Primitives currently using this material will be reassigned to the default material.
         *       Emits a warning if the material is still in use.
         */
        void deleteMaterial(const std::string &material_label);

        //! Set scalar data value for a material
        /**
         * \tparam T Data type (int, uint, float, double, vec2, vec3, vec4, int2, int3, int4, string)
         * \param[in] material_label String identifier for the material
         * \param[in] data_label Name/label associated with data
         * \param[in] data Scalar data value
         * \note This will affect all primitives that reference this material
         */
        template<typename T>
        void setMaterialData(const std::string &material_label, const char *data_label, const T &data) {
            uint matID = getMaterialIDFromLabel(material_label);
            materials[matID].setMaterialData(data_label, data);
            material_revision.markModified();
        }

        //! Set vector data for a material
        /**
         * \tparam T Data type (int, uint, float, double, vec2, vec3, vec4, int2, int3, int4, string)
         * \param[in] material_label String identifier for the material
         * \param[in] data_label Name/label associated with data
         * \param[in] data Vector of data values
         * \note This will affect all primitives that reference this material
         */
        template<typename T>
        void setMaterialData(const std::string &material_label, const char *data_label, const std::vector<T> &data) {
            uint matID = getMaterialIDFromLabel(material_label);
            materials[matID].setMaterialData(data_label, data);
            material_revision.markModified();
        }

        //! Get scalar data value from a material
        /**
         * \tparam T Data type (int, uint, float, double, vec2, vec3, vec4, int2, int3, int4, string)
         * \param[in] material_label String identifier for the material
         * \param[in] data_label Name/label associated with data
         * \param[out] data Scalar data value
         */
        template<typename T>
        void getMaterialData(const std::string &material_label, const char *data_label, T &data) const {
            uint matID = getMaterialIDFromLabel(material_label);
            materials.at(matID).getMaterialData(data_label, data);
        }

        //! Get vector data from a material
        /**
         * \tparam T Data type (int, uint, float, double, vec2, vec3, vec4, int2, int3, int4, string)
         * \param[in] material_label String identifier for the material
         * \param[in] data_label Name/label associated with data
         * \param[out] data Vector of data values
         */
        template<typename T>
        void getMaterialData(const std::string &material_label, const char *data_label, std::vector<T> &data) const {
            uint matID = getMaterialIDFromLabel(material_label);
            materials.at(matID).getMaterialData(data_label, data);
        }

        //! Check if material data exists for a given label
        /**
         * \param[in] material_label String identifier for the material
         * \param[in] data_label Name/label associated with data
         * \return True if data exists, false otherwise
         */
        [[nodiscard]] bool doesMaterialDataExist(const std::string &material_label, const char *data_label) const;

        //! Get the data type of material data
        /**
         * \param[in] material_label String identifier for the material
         * \param[in] data_label Name/label associated with data
         * \return Helios data type of the material data
         */
        [[nodiscard]] HeliosDataType getMaterialDataType(const std::string &material_label, const char *data_label) const;

        //! Clear material data for a given label
        /**
         * \param[in] material_label String identifier for the material
         * \param[in] data_label Name/label associated with data
         */
        void clearMaterialData(const std::string &material_label, const char *data_label);

        //! Get data value with material fallback (checks material data first, then primitive data)
        /**
         * \tparam T Data type (int, uint, float, double, vec2, vec3, vec4, int2, int3, int4, string)
         * \param[in] UUID Unique universal identifier of primitive
         * \param[in] data_label Name/label associated with data
         * \param[out] data Data value
         * \note This method first checks if the primitive's material has data with the given label. If so, it retrieves
         *       the data from the material. Otherwise, it checks if the primitive itself has data with the given label.
         *       If neither the material nor primitive has the data, an error is thrown. This provides backward compatibility
         *       while allowing material-based data specification.
         */
        template<typename T>
        void getDataWithMaterialFallback(uint UUID, const char *data_label, T &data) const {
            Primitive *prim = getPrimitivePointer_private(UUID);
            uint materialID = prim->materialID;

            // First check if material has this data
            if (materials.find(materialID) != materials.end() && materials.at(materialID).doesMaterialDataExist(data_label)) {
                materials.at(materialID).getMaterialData(data_label, data);
            }
            // Otherwise check if primitive has this data
            else if (prim->doesPrimitiveDataExist(data_label)) {
                prim->getPrimitiveData(data_label, data);
            }
            // If neither has the data, throw error
            else {
                helios_runtime_error("ERROR (Context::getDataWithMaterialFallback): Data " + std::string(data_label) + " does not exist for primitive " + std::to_string(UUID) + " (neither in its material nor as primitive data).");
            }
        }

        //! Get the material ID of a primitive
        /**
         * \param[in] UUID Unique universal identifier of primitive
         * \return Material ID assigned to the primitive
         */
        [[nodiscard]] uint getPrimitiveMaterialID(uint UUID) const;

        //! Get material struct by material ID
        /**
         * \param[in] materialID Unique identifier of the material
         * \return Constant reference to the Material struct
         */
        [[nodiscard]] const Material &getMaterial(uint materialID) const;

        //! Get material ID from material label
        /**
         * \param[in] material_label String identifier for the material
         * \return Material ID corresponding to the label
         */
        [[nodiscard]] uint getMaterialIDFromLabel(const std::string &material_label) const;

        //! Get the total number of user-defined materials
        /**
         * \return Number of materials (excludes the internal default material)
         */
        [[nodiscard]] uint getMaterialCount() const;

        //-------- Compound Object Data Methods ---------- //

        //! Add data value associated with a compound object
        /**
         * \tparam T Object data type
         * \note If the label already holds data of another numeric type, the value is cast to that type with a warning.
         * \param[in] objID Unique identifier of compound object
         * \param[in] label Name/label associated with data
         * \param[in] data Object data value (scalar)
         */
        template<typename T>
        void setObjectData(uint objID, const char *label, const T &data) {
#ifdef HELIOS_DEBUG
            if (objects.find(objID) == objects.end()) {
                helios_runtime_error("ERROR (Context::setObjectData): Object ID of " + std::to_string(objID) + " does not exist in the Context.");
            }
#endif
            static_assert(std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, vec2> || std::is_same_v<T, vec3> || std::is_same_v<T, vec4> || std::is_same_v<T, int2> ||
                                  std::is_same_v<T, int3> || std::is_same_v<T, int4> || std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>,
                          "Context::setObjectData() was called with an unsupported type.");

            // Validate data type consistency and register/validate type
            HeliosDataType data_type;
            if constexpr (std::is_same_v<T, int>) {
                data_type = HELIOS_TYPE_INT;
            } else if constexpr (std::is_same_v<T, uint>) {
                data_type = HELIOS_TYPE_UINT;
            } else if constexpr (std::is_same_v<T, float>) {
                data_type = HELIOS_TYPE_FLOAT;
            } else if constexpr (std::is_same_v<T, double>) {
                data_type = HELIOS_TYPE_DOUBLE;
            } else if constexpr (std::is_same_v<T, vec2>) {
                data_type = HELIOS_TYPE_VEC2;
            } else if constexpr (std::is_same_v<T, vec3>) {
                data_type = HELIOS_TYPE_VEC3;
            } else if constexpr (std::is_same_v<T, vec4>) {
                data_type = HELIOS_TYPE_VEC4;
            } else if constexpr (std::is_same_v<T, int2>) {
                data_type = HELIOS_TYPE_INT2;
            } else if constexpr (std::is_same_v<T, int3>) {
                data_type = HELIOS_TYPE_INT3;
            } else if constexpr (std::is_same_v<T, int4>) {
                data_type = HELIOS_TYPE_INT4;
            } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                data_type = HELIOS_TYPE_STRING;
            }
            const HeliosDataType target_type = registerOrValidateObjectDataType(label, data_type);

            // Check if this object already has cached data for registry maintenance
            std::string label_str = std::string(label);
            bool had_cached_value = false;

            // Handle caching only for supported types, and avoid character arrays
            if constexpr (std::is_same_v<T, std::string> || std::is_same_v<T, int> || std::is_same_v<T, uint>) {
                if (isObjectDataValueCachingEnabled(label_str) && objects.at(objID)->doesObjectDataExist(label)) {
                    T old_cached_value{};
                    objects.at(objID)->getObjectData(label, old_cached_value);
                    decrementObjectValueRegistry(label_str, old_cached_value);
                    had_cached_value = true;
                }
            } else if constexpr (std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                if (isObjectDataValueCachingEnabled(label_str) && objects.at(objID)->doesObjectDataExist(label)) {
                    std::string old_cached_value;
                    objects.at(objID)->getObjectData(label, old_cached_value);
                    decrementObjectValueRegistry(label_str, old_cached_value);
                    had_cached_value = true;
                }
            }

            if (!objects.at(objID)->doesObjectDataExist(label)) {
                incrementObjectDataLabelCounter(label);
            }
            // Cast to the type already registered for this label, as Context::setPrimitiveData() does
            if (target_type != data_type && isTypeCastingSupported(data_type, target_type)) {
                storeObjectDataWithTypeCasting(objID, label, data, target_type);
            } else {
                objects.at(objID)->setObjectData(label, data);
            }

            // Update value registry if caching is enabled for this label (only for new data)
            if (isObjectDataValueCachingEnabled(label_str) && !had_cached_value) {
                if constexpr (std::is_same_v<T, std::string> || std::is_same_v<T, int> || std::is_same_v<T, uint>) {
                    incrementObjectValueRegistry(label_str, data);
                } else if constexpr (std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                    incrementObjectValueRegistry(label_str, std::string(data));
                }
            } else if (isObjectDataValueCachingEnabled(label_str) && had_cached_value) {
                // For updates, just add the new value (old value was already decremented)
                if constexpr (std::is_same_v<T, std::string> || std::is_same_v<T, int> || std::is_same_v<T, uint>) {
                    incrementObjectValueRegistry(label_str, data);
                } else if constexpr (std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                    incrementObjectValueRegistry(label_str, std::string(data));
                }
            }
        }

        //! Add scalar data to multiple compound objects
        /**
         * \tparam T Object data type
         * \note If the label already holds data of another numeric type, the value is cast to that type with a warning.
         * \param[in] objIDs Vector of unique identifiers of compound objects
         * \param[in] label Name/label associated with data
         * \param[in] data Object data value (scalar)
         */
        template<typename T>
        void setObjectData(const std::vector<uint> &objIDs, const char *label, const T &data) {
            static_assert(std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, vec2> || std::is_same_v<T, vec3> || std::is_same_v<T, vec4> || std::is_same_v<T, int2> ||
                                  std::is_same_v<T, int3> || std::is_same_v<T, int4> || std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>,
                          "Context::setObjectData() was called with an unsupported type.");

            // Validate data type consistency and register/validate type
            HeliosDataType data_type = HELIOS_TYPE_UNKNOWN;
            HeliosDataType target_type = HELIOS_TYPE_UNKNOWN;
            if (!objIDs.empty()) {
                if constexpr (std::is_same_v<T, int>) {
                    data_type = HELIOS_TYPE_INT;
                } else if constexpr (std::is_same_v<T, uint>) {
                    data_type = HELIOS_TYPE_UINT;
                } else if constexpr (std::is_same_v<T, float>) {
                    data_type = HELIOS_TYPE_FLOAT;
                } else if constexpr (std::is_same_v<T, double>) {
                    data_type = HELIOS_TYPE_DOUBLE;
                } else if constexpr (std::is_same_v<T, vec2>) {
                    data_type = HELIOS_TYPE_VEC2;
                } else if constexpr (std::is_same_v<T, vec3>) {
                    data_type = HELIOS_TYPE_VEC3;
                } else if constexpr (std::is_same_v<T, vec4>) {
                    data_type = HELIOS_TYPE_VEC4;
                } else if constexpr (std::is_same_v<T, int2>) {
                    data_type = HELIOS_TYPE_INT2;
                } else if constexpr (std::is_same_v<T, int3>) {
                    data_type = HELIOS_TYPE_INT3;
                } else if constexpr (std::is_same_v<T, int4>) {
                    data_type = HELIOS_TYPE_INT4;
                } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                    data_type = HELIOS_TYPE_STRING;
                }
                target_type = registerOrValidateObjectDataType(label, data_type);
            }

            // Check if caching is enabled for this label
            std::string label_str = std::string(label);
            bool caching_enabled = isObjectDataValueCachingEnabled(label_str);

            // For caching, we need to handle old values before setting new ones (cannot parallelize this part)
            if (caching_enabled) {
                // Handle caching only for supported types
                if constexpr (std::is_same_v<T, std::string> || std::is_same_v<T, int> || std::is_same_v<T, uint>) {
                    for (uint objID: objIDs) {
                        if (objects.at(objID)->doesObjectDataExist(label)) {
                            T old_cached_value{};
                            objects.at(objID)->getObjectData(label, old_cached_value);
                            decrementObjectValueRegistry(label_str, old_cached_value);
                        }
                    }
                } else if constexpr (std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                    for (uint objID: objIDs) {
                        if (objects.at(objID)->doesObjectDataExist(label)) {
                            std::string old_cached_value;
                            objects.at(objID)->getObjectData(label, old_cached_value);
                            decrementObjectValueRegistry(label_str, old_cached_value);
                        }
                    }
                }
            }

            // Count new data labels
            for (uint objID: objIDs) {
                if (!objects.at(objID)->doesObjectDataExist(label)) {
                    incrementObjectDataLabelCounter(label);
                }
            }

            // Cast to the type already registered for this label, as Context::setPrimitiveData() does
            const bool cast_to_registered_type = target_type != data_type && isTypeCastingSupported(data_type, target_type);

#ifdef USE_OPENMP
#pragma omp parallel for
#endif
            for (int i = 0; i < (int) objIDs.size(); ++i) {
                if (cast_to_registered_type) {
                    storeObjectDataWithTypeCasting(objIDs[i], label, data, target_type);
                } else {
                    objects.at(objIDs[i])->setObjectData(label, data);
                }
            }

            // Update value registry if caching is enabled (increment the new value for all objects)
            if (caching_enabled) {
                if constexpr (std::is_same_v<T, std::string> || std::is_same_v<T, int> || std::is_same_v<T, uint>) {
                    // Increment the new value once for each object that received it
                    for (size_t i = 0; i < objIDs.size(); ++i) {
                        incrementObjectValueRegistry(label_str, data);
                    }
                } else if constexpr (std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                    // Increment the new value once for each object that received it
                    for (size_t i = 0; i < objIDs.size(); ++i) {
                        incrementObjectValueRegistry(label_str, std::string(data));
                    }
                }
            }
        }

        //! Add scalar data to multiple compound objects
        /**
         * \tparam T Object data type
         * \note If the label already holds data of another numeric type, the value is cast to that type with a warning.
         * \param[in] objIDs Vector of unique identifiers of compound objects
         * \param[in] label Name/label associated with data
         * \param[in] data Object data value (scalar)
         */
        template<typename T>
        void setObjectData(const std::vector<std::vector<uint>> &objIDs, const char *label, const T &data) {
            static_assert(std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, vec2> || std::is_same_v<T, vec3> || std::is_same_v<T, vec4> || std::is_same_v<T, int2> ||
                                  std::is_same_v<T, int3> || std::is_same_v<T, int4> || std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>,
                          "Context::setObjectData() was called with an unsupported type.");

            // Validate data type consistency and register/validate type
            HeliosDataType data_type = HELIOS_TYPE_UNKNOWN;
            HeliosDataType target_type = HELIOS_TYPE_UNKNOWN;
            if (!objIDs.empty() && !objIDs[0].empty()) {
                if constexpr (std::is_same_v<T, int>) {
                    data_type = HELIOS_TYPE_INT;
                } else if constexpr (std::is_same_v<T, uint>) {
                    data_type = HELIOS_TYPE_UINT;
                } else if constexpr (std::is_same_v<T, float>) {
                    data_type = HELIOS_TYPE_FLOAT;
                } else if constexpr (std::is_same_v<T, double>) {
                    data_type = HELIOS_TYPE_DOUBLE;
                } else if constexpr (std::is_same_v<T, vec2>) {
                    data_type = HELIOS_TYPE_VEC2;
                } else if constexpr (std::is_same_v<T, vec3>) {
                    data_type = HELIOS_TYPE_VEC3;
                } else if constexpr (std::is_same_v<T, vec4>) {
                    data_type = HELIOS_TYPE_VEC4;
                } else if constexpr (std::is_same_v<T, int2>) {
                    data_type = HELIOS_TYPE_INT2;
                } else if constexpr (std::is_same_v<T, int3>) {
                    data_type = HELIOS_TYPE_INT3;
                } else if constexpr (std::is_same_v<T, int4>) {
                    data_type = HELIOS_TYPE_INT4;
                } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                    data_type = HELIOS_TYPE_STRING;
                }
                target_type = registerOrValidateObjectDataType(label, data_type);
            }

            // Check if caching is enabled for this label
            std::string label_str = std::string(label);
            bool caching_enabled = isObjectDataValueCachingEnabled(label_str);
            size_t total_objects = 0;

            // For caching, we need to handle old values before setting new ones (cannot parallelize this part)
            if (caching_enabled) {
                // Handle caching only for supported types
                if constexpr (std::is_same_v<T, std::string> || std::is_same_v<T, int> || std::is_same_v<T, uint>) {
                    for (const auto &j: objIDs) {
                        for (uint objID: j) {
                            total_objects++;
                            if (objects.at(objID)->doesObjectDataExist(label)) {
                                T old_cached_value{};
                                objects.at(objID)->getObjectData(label, old_cached_value);
                                decrementObjectValueRegistry(label_str, old_cached_value);
                            }
                        }
                    }
                } else if constexpr (std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                    for (const auto &j: objIDs) {
                        for (uint objID: j) {
                            total_objects++;
                            if (objects.at(objID)->doesObjectDataExist(label)) {
                                std::string old_cached_value;
                                objects.at(objID)->getObjectData(label, old_cached_value);
                                decrementObjectValueRegistry(label_str, old_cached_value);
                            }
                        }
                    }
                }
            } else {
                // Count total objects for later cache increment
                for (const auto &j: objIDs) {
                    total_objects += j.size();
                }
            }

            for (const auto &j: objIDs) {
                for (uint objID: j) {
                    if (!objects.at(objID)->doesObjectDataExist(label)) {
                        incrementObjectDataLabelCounter(label);
                    }
                }
            }

            // Cast to the type already registered for this label, as Context::setPrimitiveData() does
            const bool cast_to_registered_type = target_type != data_type && isTypeCastingSupported(data_type, target_type);

#ifdef USE_OPENMP
#pragma omp parallel for
#endif
            for (int j = 0; j < (int) objIDs.size(); ++j) {
                for (size_t i = 0; i < objIDs[j].size(); ++i) {
                    if (cast_to_registered_type) {
                        storeObjectDataWithTypeCasting(objIDs[j][i], label, data, target_type);
                    } else {
                        objects.at(objIDs[j][i])->setObjectData(label, data);
                    }
                }
            }

            // Update value registry if caching is enabled (increment the new value for all objects)
            if (caching_enabled) {
                if constexpr (std::is_same_v<T, std::string> || std::is_same_v<T, int> || std::is_same_v<T, uint>) {
                    // Increment the new value once for each object that received it
                    for (size_t i = 0; i < total_objects; ++i) {
                        incrementObjectValueRegistry(label_str, data);
                    }
                } else if constexpr (std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                    // Increment the new value once for each object that received it
                    for (size_t i = 0; i < total_objects; ++i) {
                        incrementObjectValueRegistry(label_str, std::string(data));
                    }
                }
            }
        }

        //! Add scalar data to multiple compound objects
        /**
         * \tparam T Object data type
         * \note If the label already holds data of another numeric type, the value is cast to that type with a warning.
         * \param[in] objIDs Vector of unique identifiers of compound objects
         * \param[in] label Name/label associated with data
         * \param[in] data Object data value (scalar)
         */
        template<typename T>
        void setObjectData(const std::vector<std::vector<std::vector<uint>>> &objIDs, const char *label, const T &data) {
            static_assert(std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, vec2> || std::is_same_v<T, vec3> || std::is_same_v<T, vec4> || std::is_same_v<T, int2> ||
                                  std::is_same_v<T, int3> || std::is_same_v<T, int4> || std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>,
                          "Context::setObjectData() was called with an unsupported type.");

            // Validate data type consistency and register/validate type
            HeliosDataType data_type = HELIOS_TYPE_UNKNOWN;
            HeliosDataType target_type = HELIOS_TYPE_UNKNOWN;
            if (!objIDs.empty() && !objIDs[0].empty() && !objIDs[0][0].empty()) {
                if constexpr (std::is_same_v<T, int>) {
                    data_type = HELIOS_TYPE_INT;
                } else if constexpr (std::is_same_v<T, uint>) {
                    data_type = HELIOS_TYPE_UINT;
                } else if constexpr (std::is_same_v<T, float>) {
                    data_type = HELIOS_TYPE_FLOAT;
                } else if constexpr (std::is_same_v<T, double>) {
                    data_type = HELIOS_TYPE_DOUBLE;
                } else if constexpr (std::is_same_v<T, vec2>) {
                    data_type = HELIOS_TYPE_VEC2;
                } else if constexpr (std::is_same_v<T, vec3>) {
                    data_type = HELIOS_TYPE_VEC3;
                } else if constexpr (std::is_same_v<T, vec4>) {
                    data_type = HELIOS_TYPE_VEC4;
                } else if constexpr (std::is_same_v<T, int2>) {
                    data_type = HELIOS_TYPE_INT2;
                } else if constexpr (std::is_same_v<T, int3>) {
                    data_type = HELIOS_TYPE_INT3;
                } else if constexpr (std::is_same_v<T, int4>) {
                    data_type = HELIOS_TYPE_INT4;
                } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                    data_type = HELIOS_TYPE_STRING;
                }
                target_type = registerOrValidateObjectDataType(label, data_type);
            }

            // Check if caching is enabled for this label
            std::string label_str = std::string(label);
            bool caching_enabled = isObjectDataValueCachingEnabled(label_str);
            size_t total_objects = 0;

            // For caching, we need to handle old values before setting new ones (cannot parallelize this part)
            if (caching_enabled) {
                // Handle caching only for supported types
                if constexpr (std::is_same_v<T, std::string> || std::is_same_v<T, int> || std::is_same_v<T, uint>) {
                    for (const auto &k: objIDs) {
                        for (const auto &j: k) {
                            for (uint objID: j) {
                                total_objects++;
                                if (objects.at(objID)->doesObjectDataExist(label)) {
                                    T old_cached_value{};
                                    objects.at(objID)->getObjectData(label, old_cached_value);
                                    decrementObjectValueRegistry(label_str, old_cached_value);
                                }
                            }
                        }
                    }
                } else if constexpr (std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                    for (const auto &k: objIDs) {
                        for (const auto &j: k) {
                            for (uint objID: j) {
                                total_objects++;
                                if (objects.at(objID)->doesObjectDataExist(label)) {
                                    std::string old_cached_value;
                                    objects.at(objID)->getObjectData(label, old_cached_value);
                                    decrementObjectValueRegistry(label_str, old_cached_value);
                                }
                            }
                        }
                    }
                }
            } else {
                // Count total objects for later cache increment
                for (const auto &k: objIDs) {
                    for (const auto &j: k) {
                        total_objects += j.size();
                    }
                }
            }

            for (const auto &k: objIDs) {
                for (const auto &j: k) {
                    for (uint objID: j) {
                        if (!objects.at(objID)->doesObjectDataExist(label)) {
                            incrementObjectDataLabelCounter(label);
                        }
                    }
                }
            }

            // Cast to the type already registered for this label, as Context::setPrimitiveData() does
            const bool cast_to_registered_type = target_type != data_type && isTypeCastingSupported(data_type, target_type);

#ifdef USE_OPENMP
#pragma omp parallel for
#endif
            for (int k = 0; k < (int) objIDs.size(); ++k) {
                for (size_t j = 0; j < objIDs[k].size(); ++j) {
                    for (size_t i = 0; i < objIDs[k][j].size(); ++i) {
                        uint objID = objIDs[k][j][i];
                        if (cast_to_registered_type) {
                            storeObjectDataWithTypeCasting(objID, label, data, target_type);
                        } else {
                            objects.at(objID)->setObjectData(label, data);
                        }
                    }
                }
            }

            // Update value registry if caching is enabled (increment the new value for all objects)
            if (caching_enabled) {
                if constexpr (std::is_same_v<T, std::string> || std::is_same_v<T, int> || std::is_same_v<T, uint>) {
                    // Increment the new value once for each object that received it
                    for (size_t i = 0; i < total_objects; ++i) {
                        incrementObjectValueRegistry(label_str, data);
                    }
                } else if constexpr (std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                    // Increment the new value once for each object that received it
                    for (size_t i = 0; i < total_objects; ++i) {
                        incrementObjectValueRegistry(label_str, std::string(data));
                    }
                }
            }
        }

        //! Add a vector of data for a compound object
        /**
         * \tparam T Object data type
         * \note If the label already holds data of another numeric type, the values are cast to that type with a warning.
         * \note the size of objIDs and data must match
         * \param[in] objID Unique identifier of compound object
         * \param[in] label Name/label associated with data
         * \param[in] data Object data value (vector)
         */
        template<typename T>
        void setObjectData(uint objID, const char *label, const std::vector<T> &data) {
#ifdef HELIOS_DEBUG
            if (objects.find(objID) == objects.end()) {
                helios_runtime_error("ERROR (Context::setObjectData): Object ID of " + std::to_string(objID) + " does not exist in the Context.");
            }
#endif
            static_assert(std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, vec2> || std::is_same_v<T, vec3> || std::is_same_v<T, vec4> || std::is_same_v<T, int2> ||
                                  std::is_same_v<T, int3> || std::is_same_v<T, int4> || std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>,
                          "Context::setObjectData() was called with an unsupported type.");

            // Validate data type consistency and register/validate type
            HeliosDataType data_type;
            if constexpr (std::is_same_v<T, int>) {
                data_type = HELIOS_TYPE_INT;
            } else if constexpr (std::is_same_v<T, uint>) {
                data_type = HELIOS_TYPE_UINT;
            } else if constexpr (std::is_same_v<T, float>) {
                data_type = HELIOS_TYPE_FLOAT;
            } else if constexpr (std::is_same_v<T, double>) {
                data_type = HELIOS_TYPE_DOUBLE;
            } else if constexpr (std::is_same_v<T, vec2>) {
                data_type = HELIOS_TYPE_VEC2;
            } else if constexpr (std::is_same_v<T, vec3>) {
                data_type = HELIOS_TYPE_VEC3;
            } else if constexpr (std::is_same_v<T, vec4>) {
                data_type = HELIOS_TYPE_VEC4;
            } else if constexpr (std::is_same_v<T, int2>) {
                data_type = HELIOS_TYPE_INT2;
            } else if constexpr (std::is_same_v<T, int3>) {
                data_type = HELIOS_TYPE_INT3;
            } else if constexpr (std::is_same_v<T, int4>) {
                data_type = HELIOS_TYPE_INT4;
            } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                data_type = HELIOS_TYPE_STRING;
            }
            const HeliosDataType target_type = registerOrValidateObjectDataType(label, data_type);

            if (!objects.at(objID)->doesObjectDataExist(label)) {
                incrementObjectDataLabelCounter(label);
            }

            // Cast to the type already registered for this label, as Context::setPrimitiveData() does
            if (target_type != data_type && isTypeCastingSupported(data_type, target_type)) {
                storeObjectDataVectorWithTypeCasting(objID, label, data, target_type);
            } else {
                objects.at(objID)->setObjectData(label, data);
            }
        }

        //! Add data value associated with a vector of compound objects. Each element in objIDs maps to each element in data.
        /**
         * \tparam T Object data type
         * \note If the label already holds data of another numeric type, the values are cast to that type with a warning.
         * \note the size of objIDs and data must match
         * \param[in] objIDs Unique identifiers of compound object
         * \param[in] label Name/label associated with data
         * \param[in] data Object data value (vector)
         */
        template<typename T>
        void setObjectData(const std::vector<uint> &objIDs, const char *label, const std::vector<T> &data) {
            if (objIDs.size() != data.size()) {
                helios_runtime_error("ERROR (Context::setObjectData): Object IDs and data vectors must be the same size, but " + std::to_string(objIDs.size()) + " object IDs and " + std::to_string(data.size()) +
                                     " values were given for object data '" + std::string(label) + "'.");
            }
            static_assert(std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, vec2> || std::is_same_v<T, vec3> || std::is_same_v<T, vec4> || std::is_same_v<T, int2> ||
                                  std::is_same_v<T, int3> || std::is_same_v<T, int4> || std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>,
                          "Context::setObjectData() was called with an unsupported type.");

            // Validate data type consistency and register/validate type
            HeliosDataType data_type = HELIOS_TYPE_UNKNOWN;
            HeliosDataType target_type = HELIOS_TYPE_UNKNOWN;
            if (!objIDs.empty()) {
                if constexpr (std::is_same_v<T, int>) {
                    data_type = HELIOS_TYPE_INT;
                } else if constexpr (std::is_same_v<T, uint>) {
                    data_type = HELIOS_TYPE_UINT;
                } else if constexpr (std::is_same_v<T, float>) {
                    data_type = HELIOS_TYPE_FLOAT;
                } else if constexpr (std::is_same_v<T, double>) {
                    data_type = HELIOS_TYPE_DOUBLE;
                } else if constexpr (std::is_same_v<T, vec2>) {
                    data_type = HELIOS_TYPE_VEC2;
                } else if constexpr (std::is_same_v<T, vec3>) {
                    data_type = HELIOS_TYPE_VEC3;
                } else if constexpr (std::is_same_v<T, vec4>) {
                    data_type = HELIOS_TYPE_VEC4;
                } else if constexpr (std::is_same_v<T, int2>) {
                    data_type = HELIOS_TYPE_INT2;
                } else if constexpr (std::is_same_v<T, int3>) {
                    data_type = HELIOS_TYPE_INT3;
                } else if constexpr (std::is_same_v<T, int4>) {
                    data_type = HELIOS_TYPE_INT4;
                } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                    data_type = HELIOS_TYPE_STRING;
                }
                target_type = registerOrValidateObjectDataType(label, data_type);
            }

            for (uint objID: objIDs) {
                if (!objects.at(objID)->doesObjectDataExist(label)) {
                    incrementObjectDataLabelCounter(label);
                }
            }

            // Cast to the type already registered for this label, as Context::setPrimitiveData() does
            const bool cast_to_registered_type = target_type != data_type && isTypeCastingSupported(data_type, target_type);

#ifdef USE_OPENMP
#pragma omp parallel for
#endif
            for (int i = 0; i < (int) objIDs.size(); ++i) {
                if (cast_to_registered_type) {
                    storeObjectDataWithTypeCasting(objIDs[i], label, data[i], target_type);
                } else {
                    objects.at(objIDs[i])->setObjectData(label, data[i]);
                }
            }
        }

        //! Set object data from mean of primitive data values for all child primitives
        /**
         * \param[in] objID Unique identifier of compound object
         * \param[in] label Name of primitive data to aggregate and resulting object data label
         * \note The data type is automatically detected from the primitive data (supports float, double, vec2, vec3, vec4)
         * \note Only primitives that have the specified primitive data are included in the calculation
         * \note Raises error if no primitives have the specified primitive data
         */
        void setObjectDataFromPrimitiveDataMean(uint objID, const std::string &label);

        //! Get data value associated with a compound object
        /**
         * \tparam T Object data type
         * \param[in] objID Unique identifier of compound object
         * \param[in] label Name/label associated with data
         * \param[in] data Object data value (scalar)
         */
        template<typename T>
        void getObjectData(uint objID, const char *label, T &data) const {
#ifdef HELIOS_DEBUG
            if (objects.find(objID) == objects.end()) {
                helios_runtime_error("ERROR (Context::getObjectData): Object ID of " + std::to_string(objID) + " does not exist in the Context.");
            }
#endif
            static_assert(std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, vec2> || std::is_same_v<T, vec3> || std::is_same_v<T, vec4> || std::is_same_v<T, int2> ||
                                  std::is_same_v<T, int3> || std::is_same_v<T, int4> || std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>,
                          "Context::getObjectData() was called with an unsupported type.");
            objects.at(objID)->getObjectData(label, data);
        }

        //! Get data value associated with a vector of compound objects
        /**
         * \tparam T Object data type
         * \note the size of objIDs and data must match
         * \param[in] objID Unique identifier of compound object
         * \param[in] label Name/label associated with data
         * \param[in] data Object data value (vector)
         */
        template<typename T>
        void getObjectData(uint objID, const char *label, std::vector<T> &data) const {
#ifdef HELIOS_DEBUG
            if (objects.find(objID) == objects.end()) {
                helios_runtime_error("ERROR (Context::getObjectData): Object ID of " + std::to_string(objID) + " does not exist in the Context.");
            }
#endif
            static_assert(std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, vec2> || std::is_same_v<T, vec3> || std::is_same_v<T, vec4> || std::is_same_v<T, int2> ||
                                  std::is_same_v<T, int3> || std::is_same_v<T, int4> || std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>,
                          "Context::getObjectData() was called with an unsupported type.");
            objects.at(objID)->getObjectData(label, data);
        }

        //! Get the Helios data type of primitive data
        /**
         * \param[in] objID Unique universal identifier of compound object
         * \param[in] label Name/label associated with data
         * \return Helios data type of primitive data
         * \sa HeliosDataType
         */
        [[deprecated]]
        HeliosDataType getObjectDataType(uint objID, const char *label) const;

        //! Get the expected data type for an object data label (cached lookup)
        /**
         * \param[in] label Name/label associated with object data
         * \return Helios data type that all objects with this label should have
         * \sa HeliosDataType
         * \note Returns HELIOS_TYPE_UNKNOWN if label doesn't exist in registry
         */
        HeliosDataType getObjectDataType(const char *label) const;

        //! Get the size/length of primitive data
        /**
         * \param[in] objID Unique universal identifier of compound object
         * \param[in] label Name/label associated with data
         * \return Size/length of primitive data array
         */
        uint getObjectDataSize(uint objID, const char *label) const;

        //! Check if primitive data 'label' exists
        /**
         * \param[in] objID Unique universal identifier of compound object
         * \param[in] label Name/label associated with data
         * \return True/false
         */
        bool doesObjectDataExist(uint objID, const char *label) const;

        //! Clear primitive data for a single primitive based on its objID
        /**
         * \param[in] objID Unique universal identifier of compound object
         * \param[in] label Name/label associated with data
         */
        void clearObjectData(uint objID, const char *label);

        //! Clear primitive data for multiple primitives based on a vector of objIDs
        /**
         * \param[in] objIDs Vector of unique universal identifiers for compound objects
         * \param[in] label Name/label associated with data
         */
        void clearObjectData(const std::vector<uint> &objIDs, const char *label);

        //! Clear object data with the given label from every compound object in the Context (including hidden objects), and release the registered data type for the label
        /**
         * \param[in] label Name/label associated with data
         * \note After this call, the label may be re-registered with a different type by a subsequent setObjectData() call.
         */
        void clearObjectData(const char *label);

        //! Lists all object data labels that exist in the Context.
        /**
         * \return A vector of strings containing the labels of all object data.
         */
        [[nodiscard]] std::vector<std::string> listAllObjectDataLabels() const;

        //! Method to query whether all object primitives are in tact
        /**
         * * \param[in] objID Object ID for object to be queried.
         * \return False if any primitives have been deleted from the object since creation; True otherwise.
         */
        [[nodiscard]] bool areObjectPrimitivesComplete(uint objID) const;

        //! Delete Object IDs from vector if objects no longer exist (1D vector)
        /**
         * \param[inout] objIDs Vector of object IDs. Object IDs for objects that do not exist will be deleted from the vector.
         */
        void cleanDeletedObjectIDs(std::vector<uint> &objIDs) const;

        //! Delete Object IDs from vector if objects no longer exist (2D vector)
        /**
         * \param[inout] objIDs Vector of object IDs. Object IDs for objects that do not exist will be deleted from the vector.
         */
        void cleanDeletedObjectIDs(std::vector<std::vector<uint>> &objIDs) const;

        //! Delete Object IDs from vector if objects no longer exist (3D vector)
        /**
         * \param[inout] objIDs Vector of object IDs. Object IDs for objects that do not exist will be deleted from the vector.
         */
        void cleanDeletedObjectIDs(std::vector<std::vector<std::vector<uint>>> &objIDs) const;

        //-------- Global Data Methods ---------- //

        //! Add global data value (scalar)
        /**
         * \param[in] label Name/label associated with data
         * \param[in] data Global data value (scalar)
         */
        template<typename T>
        void setGlobalData(const char *label, const T &data) {
            static_assert(std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, vec2> || std::is_same_v<T, vec3> || std::is_same_v<T, vec4> || std::is_same_v<T, int2> ||
                                  std::is_same_v<T, int3> || std::is_same_v<T, int4> || std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *> || std::is_same_v<T, bool>,
                          "Context::setGlobalData() was called with an unsupported type.");

            globaldata[label].size = 1;
            if constexpr (std::is_same_v<T, int>) {
                globaldata[label].global_data_int = {data};
                globaldata[label].type = HELIOS_TYPE_INT;
            } else if constexpr (std::is_same_v<T, uint>) {
                globaldata[label].global_data_uint = {data};
                globaldata[label].type = HELIOS_TYPE_UINT;
            } else if constexpr (std::is_same_v<T, float>) {
                globaldata[label].global_data_float = {data};
                globaldata[label].type = HELIOS_TYPE_FLOAT;
            } else if constexpr (std::is_same_v<T, double>) {
                globaldata[label].global_data_double = {data};
                globaldata[label].type = HELIOS_TYPE_DOUBLE;
            } else if constexpr (std::is_same_v<T, vec2>) {
                globaldata[label].global_data_vec2 = {data};
                globaldata[label].type = HELIOS_TYPE_VEC2;
            } else if constexpr (std::is_same_v<T, vec3>) {
                globaldata[label].global_data_vec3 = {data};
                globaldata[label].type = HELIOS_TYPE_VEC3;
            } else if constexpr (std::is_same_v<T, vec4>) {
                globaldata[label].global_data_vec4 = {data};
                globaldata[label].type = HELIOS_TYPE_VEC4;
            } else if constexpr (std::is_same_v<T, int2>) {
                globaldata[label].global_data_int2 = {data};
                globaldata[label].type = HELIOS_TYPE_INT2;
            } else if constexpr (std::is_same_v<T, int3>) {
                globaldata[label].global_data_int3 = {data};
                globaldata[label].type = HELIOS_TYPE_INT3;
            } else if constexpr (std::is_same_v<T, int4>) {
                globaldata[label].global_data_int4 = {data};
                globaldata[label].type = HELIOS_TYPE_INT4;
            } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                globaldata[label].global_data_string = {data};
                globaldata[label].type = HELIOS_TYPE_STRING;
            } else if constexpr (std::is_same_v<T, bool>) {
                globaldata[label].global_data_bool = {data};
                globaldata[label].type = HELIOS_TYPE_BOOL;
            }
            globaldata[label].version = ++global_data_version_counter;
        }

        //! Add global data value (vector)
        /**
         * \param[in] label Name/label associated with data
         * \param[in] data Global data value (vector)
         */
        template<typename T>
        void setGlobalData(const char *label, const std::vector<T> &data) {
            static_assert(std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, vec2> || std::is_same_v<T, vec3> || std::is_same_v<T, vec4> || std::is_same_v<T, int2> ||
                                  std::is_same_v<T, int3> || std::is_same_v<T, int4> || std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *> || std::is_same_v<T, bool>,
                          "Context::setGlobalData() was called with an unsupported type.");

            globaldata[label].size = data.size();
            if constexpr (std::is_same_v<T, int>) {
                globaldata[label].global_data_int = data;
                globaldata[label].type = HELIOS_TYPE_INT;
            } else if constexpr (std::is_same_v<T, uint>) {
                globaldata[label].global_data_uint = data;
                globaldata[label].type = HELIOS_TYPE_UINT;
            } else if constexpr (std::is_same_v<T, float>) {
                globaldata[label].global_data_float = data;
                globaldata[label].type = HELIOS_TYPE_FLOAT;
            } else if constexpr (std::is_same_v<T, double>) {
                globaldata[label].global_data_double = data;
                globaldata[label].type = HELIOS_TYPE_DOUBLE;
            } else if constexpr (std::is_same_v<T, vec2>) {
                globaldata[label].global_data_vec2 = data;
                globaldata[label].type = HELIOS_TYPE_VEC2;
            } else if constexpr (std::is_same_v<T, vec3>) {
                globaldata[label].global_data_vec3 = data;
                globaldata[label].type = HELIOS_TYPE_VEC3;
            } else if constexpr (std::is_same_v<T, vec4>) {
                globaldata[label].global_data_vec4 = data;
                globaldata[label].type = HELIOS_TYPE_VEC4;
            } else if constexpr (std::is_same_v<T, int2>) {
                globaldata[label].global_data_int2 = data;
                globaldata[label].type = HELIOS_TYPE_INT2;
            } else if constexpr (std::is_same_v<T, int3>) {
                globaldata[label].global_data_int3 = data;
                globaldata[label].type = HELIOS_TYPE_INT3;
            } else if constexpr (std::is_same_v<T, int4>) {
                globaldata[label].global_data_int4 = data;
                globaldata[label].type = HELIOS_TYPE_INT4;
            } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                globaldata[label].global_data_string = data;
                globaldata[label].type = HELIOS_TYPE_STRING;
            } else if constexpr (std::is_same_v<T, bool>) {
                globaldata[label].global_data_bool = data;
                globaldata[label].type = HELIOS_TYPE_BOOL;
            }
            globaldata[label].version = ++global_data_version_counter;
        }

        //! Get global data value (scalar or vector)
        /**
         * \param[in] label Name/label associated with data
         * \param[out] data Global data value (scalar or vector)
         */
        template<typename T>
        void getGlobalData(const char *label, T &data) const {
            // Use SFINAE to detect if T is std::vector<U> for some U
            if constexpr (std::is_same_v<T, std::vector<int>>) {
                // Vector case for int
                if (globaldata.at(label).type == HELIOS_TYPE_INT) {
                    data = globaldata.at(label).global_data_int;
                } else {
                    helios_runtime_error("ERROR (Context::getGlobalData): Attempted to get data for type int, but data " + std::string(label) + " does not have type int.");
                }
            } else if constexpr (std::is_same_v<T, std::vector<uint>>) {
                // Vector case for uint
                if (globaldata.at(label).type == HELIOS_TYPE_UINT) {
                    data = globaldata.at(label).global_data_uint;
                } else {
                    helios_runtime_error("ERROR (Context::getGlobalData): Attempted to get data for type uint, but data " + std::string(label) + " does not have type uint.");
                }
            } else if constexpr (std::is_same_v<T, std::vector<float>>) {
                // Vector case for float
                if (globaldata.at(label).type == HELIOS_TYPE_FLOAT) {
                    data = globaldata.at(label).global_data_float;
                } else {
                    helios_runtime_error("ERROR (Context::getGlobalData): Attempted to get data for type float, but data " + std::string(label) + " does not have type float.");
                }
            } else if constexpr (std::is_same_v<T, std::vector<double>>) {
                // Vector case for double
                if (globaldata.at(label).type == HELIOS_TYPE_DOUBLE) {
                    data = globaldata.at(label).global_data_double;
                } else {
                    helios_runtime_error("ERROR (Context::getGlobalData): Attempted to get data for type double, but data " + std::string(label) + " does not have type double.");
                }
            } else if constexpr (std::is_same_v<T, std::vector<vec2>>) {
                // Vector case for vec2
                if (globaldata.at(label).type == HELIOS_TYPE_VEC2) {
                    data = globaldata.at(label).global_data_vec2;
                } else {
                    helios_runtime_error("ERROR (Context::getGlobalData): Attempted to get data for type vec2, but data " + std::string(label) + " does not have type vec2.");
                }
            } else if constexpr (std::is_same_v<T, std::vector<vec3>>) {
                // Vector case for vec3
                if (globaldata.at(label).type == HELIOS_TYPE_VEC3) {
                    data = globaldata.at(label).global_data_vec3;
                } else {
                    helios_runtime_error("ERROR (Context::getGlobalData): Attempted to get data for type vec3, but data " + std::string(label) + " does not have type vec3.");
                }
            } else if constexpr (std::is_same_v<T, std::vector<vec4>>) {
                // Vector case for vec4
                if (globaldata.at(label).type == HELIOS_TYPE_VEC4) {
                    data = globaldata.at(label).global_data_vec4;
                } else {
                    helios_runtime_error("ERROR (Context::getGlobalData): Attempted to get data for type vec4, but data " + std::string(label) + " does not have type vec4.");
                }
            } else if constexpr (std::is_same_v<T, std::vector<int2>>) {
                // Vector case for int2
                if (globaldata.at(label).type == HELIOS_TYPE_INT2) {
                    data = globaldata.at(label).global_data_int2;
                } else {
                    helios_runtime_error("ERROR (Context::getGlobalData): Attempted to get data for type int2, but data " + std::string(label) + " does not have type int2.");
                }
            } else if constexpr (std::is_same_v<T, std::vector<int3>>) {
                // Vector case for int3
                if (globaldata.at(label).type == HELIOS_TYPE_INT3) {
                    data = globaldata.at(label).global_data_int3;
                } else {
                    helios_runtime_error("ERROR (Context::getGlobalData): Attempted to get data for type int3, but data " + std::string(label) + " does not have type int3.");
                }
            } else if constexpr (std::is_same_v<T, std::vector<int4>>) {
                // Vector case for int4
                if (globaldata.at(label).type == HELIOS_TYPE_INT4) {
                    data = globaldata.at(label).global_data_int4;
                } else {
                    helios_runtime_error("ERROR (Context::getGlobalData): Attempted to get data for type int4, but data " + std::string(label) + " does not have type int4.");
                }
            } else if constexpr (std::is_same_v<T, std::vector<std::string>>) {
                // Vector case for string
                if (globaldata.at(label).type == HELIOS_TYPE_STRING) {
                    data = globaldata.at(label).global_data_string;
                } else {
                    helios_runtime_error("ERROR (Context::getGlobalData): Attempted to get data for type string, but data " + std::string(label) + " does not have type string.");
                }
            } else if constexpr (std::is_same_v<T, int>) {
                // Scalar case for int
                if (globaldata.at(label).type == HELIOS_TYPE_INT) {
                    data = globaldata.at(label).global_data_int.front();
                } else {
                    helios_runtime_error("ERROR (Context::getGlobalData): Attempted to get data for type int, but data " + std::string(label) + " does not have type int.");
                }
            } else if constexpr (std::is_same_v<T, uint>) {
                // Scalar case for uint
                if (globaldata.at(label).type == HELIOS_TYPE_UINT) {
                    data = globaldata.at(label).global_data_uint.front();
                } else {
                    helios_runtime_error("ERROR (Context::getGlobalData): Attempted to get data for type uint, but data " + std::string(label) + " does not have type uint.");
                }
            } else if constexpr (std::is_same_v<T, float>) {
                // Scalar case for float
                if (globaldata.at(label).type == HELIOS_TYPE_FLOAT) {
                    data = globaldata.at(label).global_data_float.front();
                } else {
                    helios_runtime_error("ERROR (Context::getGlobalData): Attempted to get data for type float, but data " + std::string(label) + " does not have type float.");
                }
            } else if constexpr (std::is_same_v<T, double>) {
                // Scalar case for double
                if (globaldata.at(label).type == HELIOS_TYPE_DOUBLE) {
                    data = globaldata.at(label).global_data_double.front();
                } else {
                    helios_runtime_error("ERROR (Context::getGlobalData): Attempted to get data for type double, but data " + std::string(label) + " does not have type double.");
                }
            } else if constexpr (std::is_same_v<T, vec2>) {
                // Scalar case for vec2
                if (globaldata.at(label).type == HELIOS_TYPE_VEC2) {
                    data = globaldata.at(label).global_data_vec2.front();
                } else {
                    helios_runtime_error("ERROR (Context::getGlobalData): Attempted to get data for type vec2, but data " + std::string(label) + " does not have type vec2.");
                }
            } else if constexpr (std::is_same_v<T, vec3>) {
                // Scalar case for vec3
                if (globaldata.at(label).type == HELIOS_TYPE_VEC3) {
                    data = globaldata.at(label).global_data_vec3.front();
                } else {
                    helios_runtime_error("ERROR (Context::getGlobalData): Attempted to get data for type vec3, but data " + std::string(label) + " does not have type vec3.");
                }
            } else if constexpr (std::is_same_v<T, vec4>) {
                // Scalar case for vec4
                if (globaldata.at(label).type == HELIOS_TYPE_VEC4) {
                    data = globaldata.at(label).global_data_vec4.front();
                } else {
                    helios_runtime_error("ERROR (Context::getGlobalData): Attempted to get data for type vec4, but data " + std::string(label) + " does not have type vec4.");
                }
            } else if constexpr (std::is_same_v<T, int2>) {
                // Scalar case for int2
                if (globaldata.at(label).type == HELIOS_TYPE_INT2) {
                    data = globaldata.at(label).global_data_int2.front();
                } else {
                    helios_runtime_error("ERROR (Context::getGlobalData): Attempted to get data for type int2, but data " + std::string(label) + " does not have type int2.");
                }
            } else if constexpr (std::is_same_v<T, int3>) {
                // Scalar case for int3
                if (globaldata.at(label).type == HELIOS_TYPE_INT3) {
                    data = globaldata.at(label).global_data_int3.front();
                } else {
                    helios_runtime_error("ERROR (Context::getGlobalData): Attempted to get data for type int3, but data " + std::string(label) + " does not have type int3.");
                }
            } else if constexpr (std::is_same_v<T, int4>) {
                // Scalar case for int4
                if (globaldata.at(label).type == HELIOS_TYPE_INT4) {
                    data = globaldata.at(label).global_data_int4.front();
                } else {
                    helios_runtime_error("ERROR (Context::getGlobalData): Attempted to get data for type int4, but data " + std::string(label) + " does not have type int4.");
                }
            } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                // Scalar case for string
                if (globaldata.at(label).type == HELIOS_TYPE_STRING) {
                    data = globaldata.at(label).global_data_string.front();
                } else {
                    helios_runtime_error("ERROR (Context::getGlobalData): Attempted to get data for type string, but data " + std::string(label) + " does not have type string.");
                }
            } else if constexpr (std::is_same_v<T, bool>) {
                // Scalar case for bool
                if (globaldata.at(label).type == HELIOS_TYPE_BOOL) {
                    data = globaldata.at(label).global_data_bool.front();
                } else {
                    helios_runtime_error("ERROR (Context::getGlobalData): Attempted to get data for type bool, but data " + std::string(label) + " does not have type bool.");
                }
            } else {
                static_assert(std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, vec2> || std::is_same_v<T, vec3> || std::is_same_v<T, vec4> || std::is_same_v<T, int2> ||
                                      std::is_same_v<T, int3> || std::is_same_v<T, int4> || std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *> ||
                                      std::is_same_v<T, std::vector<int>> || std::is_same_v<T, std::vector<uint>> || std::is_same_v<T, std::vector<float>> || std::is_same_v<T, std::vector<double>> || std::is_same_v<T, std::vector<vec2>> ||
                                      std::is_same_v<T, std::vector<vec3>> || std::is_same_v<T, std::vector<vec4>> || std::is_same_v<T, std::vector<int2>> || std::is_same_v<T, std::vector<int3>> || std::is_same_v<T, std::vector<int4>> ||
                                      std::is_same_v<T, std::vector<std::string>> || std::is_same_v<T, std::vector<bool>>,
                              "CompoundObject::getGlobalData() was called with an unsupported type.");
            }
        }

        //! Rename global data
        /**
         * \param[in] old_label Old name/label associated with data
         * \param[in] new_label New name/label associated with data
         */
        void renameGlobalData(const char *old_label, const char *new_label);

        //! Make a copy of global data
        /**
         * \param[in] old_label Old name/label associated with data
         * \param[in] new_label New name/label associated with data
         */
        void duplicateGlobalData(const char *old_label, const char *new_label);

        //! Delete/clear global data
        /**
         * \param[in] label Name/label associated with data
         */
        void clearGlobalData(const char *label);

        //! Get the Helios data type of global data
        /**
         * \param[in] label Name/label associated with data
         * \return Helios data type of global data
         */
        HeliosDataType getGlobalDataType(const char *label) const;

        //! Get the size/length of global data
        /**
         * \param[in] label Name/label associated with data
         * \return Size/length of global data array
         */
        size_t getGlobalDataSize(const char *label) const;

        //! Get the version number of global data (for change detection)
        /**
         * The version changes whenever the data under the label changes: when it is set (setGlobalData(), and the data a
         * renameGlobalData() or duplicateGlobalData() puts under it) or incremented (incrementGlobalData()). Versions are taken
         * from one counter for the whole Context, so a label that is cleared or renamed and then set again never gets back a
         * version it had before, and a plug-in that recorded a version can tell that the data changed by comparing it.
         * \param[in] label Name/label associated with data
         * \return Version number of global data
         * \note Version is 0 if global data does not exist
         */
        uint64_t getGlobalDataVersion(const char *label) const;

        //! List the labels for all global data in the Context
        /**
         * \return Vector of labels for all global data
         */
        [[nodiscard]] std::vector<std::string> listGlobalData() const;

        //! Check if global data 'label' exists
        /**
         * \param[in] label Name/label associated with data
         * \return True/false
         */
        bool doesGlobalDataExist(const char *label) const;

        //! Increase value of global data (int) by some value
        /**
         * \param[in] label Global data label string
         * \param[in] increment Value to increment global data by
         * \note If global data is a vector, each value in the vector will be incremented by the same amount
         */
        void incrementGlobalData(const char *label, int increment);

        //! Increase value of global data (uint) by some value
        /**
         * \param[in] label Global data label string
         * \param[in] increment Value to increment global data by
         * \note If global data is a vector, each value in the vector will be incremented by the same amount
         */
        void incrementGlobalData(const char *label, uint increment);

        //! Increase value of global data (float) by some value
        /**
         * \param[in] label Global data label string
         * \param[in] increment Value to increment global data by
         * \note If global data is a vector, each value in the vector will be incremented by the same amount
         */
        void incrementGlobalData(const char *label, float increment);

        //! Increase value of global data (double) by some value
        /**
         * \param[in] label Global data label string
         * \param[in] increment Value to increment global data by
         \note If global data is a vector, each value in the vector will be incremented by the same amount
        */
        void incrementGlobalData(const char *label, double increment);

        //--------- Compound Objects Methods -------------//

        //! Get the total number of objects that have been created in the Context
        /**
         * \return Total number of objects that have been created in the Context
         */
        [[nodiscard]] uint getObjectCount() const;

        //! Check whether Compound Object exists in the Context
        /**
         * \param[in] ObjID Identifier for Compound Object.
         */
        [[nodiscard]] bool doesObjectExist(uint ObjID) const;

        //! Get the IDs for all Compound Objects in the Context
        /**
         * \return Vector of IDs for all objects.
         */
        [[nodiscard]] std::vector<uint> getAllObjectIDs() const;

        //! Delete a single Compound Object from the context
        /**
         * \param[in] ObjID Identifier for Compound Object.
         */
        void deleteObject(uint ObjID);

        //! Delete a group of Compound Objects from the context
        /**
         * \param[in] ObjIDs Identifier for Compound Object.
         */
        void deleteObject(const std::vector<uint> &ObjIDs);

        //! Make a copy of a Compound Objects from the context
        /**
         * \param[in] ObjID Identifier for Compound Object.
         * \return ID for copied object.
         */
        uint copyObject(uint ObjID);

        //! Make a copy of a group of Compound Objects from the context
        /**
         * \param[in] ObjIDs Identifier for Compound Object.
         * \return ID for copied object.
         */
        std::vector<uint> copyObject(const std::vector<uint> &ObjIDs);

        //! copy all object data from one compound object to another
        /**
         * \param[in] source_objID uint Object identifier for compound object that is the source of data for copying
         * \param[in] destination_objID uint Object identifier for compound object that is the destination for data copying
         */
        void copyObjectData(uint source_objID, uint destination_objID);

        //! Duplicate/copy existing object data
        /**
         * \param[in] objID Object ID for object to be queried.
         * \param[in] old_label Name/label associated with data
         * \param[in] new_label Name/label associated with data
         */
        void duplicateObjectData(uint objID, const char *old_label, const char *new_label);

        //! Rename existing object data
        /**
         * \param[in] objID Object ID for object to be queried.
         * \param[in] old_label Name/label associated with data
         * \param[in] new_label Name/label associated with data
         */
        void renameObjectData(uint objID, const char *old_label, const char *new_label);

        //! Get a vector of object IDs that meet filtering criteria based on object data
        /**
         * \param[in] ObjIDs Vector of object IDs to filter
         * \param[in] object_data object data field to use when filtering
         * \param[in] threshold Value for filter threshold
         * \param[in] comparator Points will be filtered if "object_data (comparator) threshold", where (comparator) is one of ">", "<", or "="
         */
        std::vector<uint> filterObjectsByData(const std::vector<uint> &ObjIDs, const char *object_data, float threshold, const char *comparator) const;

        //! Translate a single compound object
        /**
         * \param[in] ObjID Object ID to translate
         * \param[in] shift Distance to translate in the (x,y,z) directions
         */
        void translateObject(uint ObjID, const vec3 &shift) const;

        //! Translate multiple compound objects based on a vector of UUIDs
        /**
         * \param[in] ObjIDs Vector of object IDs to translate
         * \param[in] shift Distance to translate in the (x,y,z) directions
         */
        void translateObject(const std::vector<uint> &ObjIDs, const vec3 &shift) const;

        //! Rotate a single compound object about the x, y, or z axis
        /**
         * \param[in] ObjID Object ID to rotate
         * \param[in] rotation_radians Rotation angle in radians
         * \param[in] rotation_axis_xyz Axis about which to rotate (must be one of x, y, z)
         */
        void rotateObject(uint ObjID, float rotation_radians, const char *rotation_axis_xyz) const;

        //! Rotate multiple compound objects about the x, y, or z axis based on a vector of UUIDs
        /**
         * \param[in] ObjIDs Vector of object IDs to translate
         * \param[in] rotation_radians Rotation angle in radians
         * \param[in] rotation_axis_xyz Axis about which to rotate (must be one of x, y, z)
         */
        void rotateObject(const std::vector<uint> &ObjIDs, float rotation_radians, const char *rotation_axis_xyz) const;

        //! Rotate a single compound object about an arbitrary axis passing through the origin
        /**
         * \param[in] ObjID Object ID to rotate
         * \param[in] rotation_radians Rotation angle in radians
         * \param[in] rotation_axis_vector Vector describing axis about which to rotate
         */
        void rotateObject(uint ObjID, float rotation_radians, const vec3 &rotation_axis_vector) const;

        //! Rotate multiple compound objects about an arbitrary axis passing through the origin based on a vector of UUIDs
        /**
         * \param[in] ObjIDs Vector of object IDs to translate
         * \param[in] rotation_radians Rotation angle in radians
         * \param[in] rotation_axis_vector Vector describing axis about which to rotate
         */
        void rotateObject(const std::vector<uint> &ObjIDs, float rotation_radians, const vec3 &rotation_axis_vector) const;

        //! Rotate a single compound object about an arbitrary line (not necessarily passing through the origin)
        /**
         * \param[in] ObjID Object ID to rotate
         * \param[in] rotation_radians Rotation angle in radians
         * \param[in] rotation_origin Cartesian coordinate of the base/origin of rotation axis
         * \param[in] rotation_axis_vector Vector describing axis about which to rotate
         */
        void rotateObject(uint ObjID, float rotation_radians, const vec3 &rotation_origin, const vec3 &rotation_axis_vector) const;

        //! Rotate multiple compound objects about an arbitrary line (not necessarily passing through the origin) based on a vector of UUIDs
        /**
         * \param[in] ObjIDs Vector of object IDs to translate
         * \param[in] rotation_radians Rotation angle in radians
         * \param[in] rotation_origin Cartesian coordinate of the base/origin of rotation axis
         * \param[in] rotation_axis_vector Vector describing axis about which to rotate
         */
        void rotateObject(const std::vector<uint> &ObjIDs, float rotation_radians, const vec3 &rotation_origin, const vec3 &rotation_axis_vector) const;

        //! Rotate a single compound object about an arbitrary line passing through the objects origin point
        /**
         * \param[in] ObjID Object ID to rotate
         * \param[in] rotation_radians Rotation angle in radians
         * \param[in] rotation_axis_vector Vector describing axis about which to rotate
         */
        void rotateObjectAboutOrigin(uint ObjID, float rotation_radians, const vec3 &rotation_axis_vector) const;

        //! Rotate multiple compound objects about an arbitrary line passing through the objects origin point
        /**
         * \param[in] ObjIDs Vector of object IDs to translate
         * \param[in] rotation_radians Rotation angle in radians
         * \param[in] rotation_axis_vector Vector describing axis about which to rotate
         */
        void rotateObjectAboutOrigin(const std::vector<uint> &ObjIDs, float rotation_radians, const vec3 &rotation_axis_vector) const;

        //! Method to scale a compound object in the x-, y- and z-directions
        /**
         * \param[in] ObjID Object ID to scale
         * \param[in] scalefact Scaling factor to apply in the x-, y- and z-directions
         */
        void scaleObject(uint ObjID, const helios::vec3 &scalefact) const;

        //! Method to scale a compound object in the x-, y- and z-directions
        /**
         * \param[in] ObjIDs Vector of object IDs to scale
         * \param[in] scalefact Scaling factor to apply in the x-, y- and z-directions
         */
        void scaleObject(const std::vector<uint> &ObjIDs, const helios::vec3 &scalefact) const;

        //! Method to scale a compound object in the x-, y- and z-directions
        /**
         * \param[in] ObjID Object ID to scale
         * \param[in] scalefact Scaling factor to apply in the x-, y- and z-directions
         */
        void scaleObjectAboutCenter(uint ObjID, const helios::vec3 &scalefact) const;

        //! Method to scale a compound object in the x-, y- and z-directions
        /**
         * \param[in] ObjIDs Vector of object IDs to scale
         * \param[in] scalefact Scaling factor to apply in the x-, y- and z-directions
         */
        void scaleObjectAboutCenter(const std::vector<uint> &ObjIDs, const helios::vec3 &scalefact) const;

        //! Method to scale a compound object in the x-, y- and z-directions about an arbitrary point
        /**
         * \param[in] ObjID Object ID to scale
         * \param[in] scalefact Scaling factor to apply in the x-, y- and z-directions
         * \param[in] point Cartesian coordinate of the point about which to scale
         */
        void scaleObjectAboutPoint(uint ObjID, const helios::vec3 &scalefact, const helios::vec3 &point) const;

        //! Method to scale a compound object in the x-, y- and z-directions about an arbitrary point
        /**
         * \param[in] ObjIDs Vector of object IDs to scale
         * \param[in] scalefact Scaling factor to apply in the x-, y- and z-directions
         * \param[in] point Cartesian coordinate of the point about which to scale
         */
        void scaleObjectAboutPoint(const std::vector<uint> &ObjIDs, const helios::vec3 &scalefact, const helios::vec3 &point) const;

        //! Method to scale a compound object in the x-, y- and z-directions about its origin point
        /**
         * \param[in] ObjID Object ID to scale
         * \param[in] scalefact Scaling factor to apply in the x-, y- and z-directions
         * \note By default the object origin is its center. This can be changed by setting the object origin using the setObjectOrigin method
         */
        void scaleObjectAboutOrigin(uint ObjID, const helios::vec3 &scalefact) const;

        //! Method to scale a compound object in the x-, y- and z-directions about its origin point
        /**
         * \param[in] ObjIDs Vector of object IDs to scale
         * \param[in] scalefact Scaling factor to apply in the x-, y- and z-directions
         * \note By default the object origin is its center. This can be changed by setting the object origin using the setObjectOrigin method
         */
        void scaleObjectAboutOrigin(const std::vector<uint> &ObjIDs, const helios::vec3 &scalefact) const;

        //! Get primitive UUIDs associated with compound object (single object ID input)
        /**
         * \param[in] ObjID object ID to retrieve primitive UUIDs for
         */
        [[nodiscard]] std::vector<uint> getObjectPrimitiveUUIDs(uint ObjID) const;

        //! Get primitive UUIDs associated with compound objects (1D vector of object IDs input)
        /**
         * \param[in] ObjIDs vector of object IDs to retrieve primitive UUIDs for
         */
        [[nodiscard]] std::vector<uint> getObjectPrimitiveUUIDs(const std::vector<uint> &ObjIDs) const;

        //! Get primitive UUIDs associated with compound objects (2D vector of object IDs input)
        /**
         * \param[in] ObjIDs vector of object IDs to retrieve primitive UUIDs for
         */
        [[nodiscard]] std::vector<uint> getObjectPrimitiveUUIDs(const std::vector<std::vector<uint>> &ObjIDs) const;

        //! Get an enumeration specifying the type of the object
        /**
         * \param[in] ObjID Object ID for which object type will be retrieved
         */
        [[nodiscard]] helios::ObjectType getObjectType(uint ObjID) const;

        //! Get the area ratio of a tile object (total object area / sub-patch area)
        /**
         * \param[in] ObjID Identifier for Tile Compound Object.
         */
        [[nodiscard]] float getTileObjectAreaRatio(uint ObjID) const;

        //! Get the area ratio of a multiple tile objects (total object area / sub-patch area)
        /**
         * \param[in] ObjIDs Vector of identifiers for Tile Compound Object.
         */
        [[nodiscard]] std::vector<float> getTileObjectAreaRatio(const std::vector<uint> &ObjIDs) const;

        //! Change the subdivision count of a tile object
        /**
         * \param[in] ObjIDs object IDs of the tile objects to change
         * \param[in] new_subdiv the new subdivisions desired
         * \note The tile's position, size and orientation (including any in-plane rotation) are preserved.
         * \note For a textured tile, the texture repeat count specified when the tile was created is also retained and re-applied. It is reduced wherever it does not evenly divide the new subdivision count, in the same way
         * as a repeat count passed directly to \ref addTileObject; use \ref getTileObjectEffectiveTextureRepeat to query the value that was applied.
         */
        void setTileObjectSubdivisionCount(const std::vector<uint> &ObjIDs, const int2 &new_subdiv);

        //! change the subdivisions of a tile object
        /**
         * \param[in] ObjIDs object IDs of the tile objects to change
         * \param[in] area_ratio the approximate ratio between individual tile object area and individual subpatch area desired. Must be greater than or equal to 1.
         * \note The tile's position, size and orientation (including any in-plane rotation) are preserved.
         * \note For a textured tile, the texture repeat count specified when the tile was created is also retained and re-applied. It is reduced wherever it does not evenly divide the new subdivision count, in the same way
         * as a repeat count passed directly to \ref addTileObject; use \ref getTileObjectEffectiveTextureRepeat to query the value that was applied.
         */
        void setTileObjectSubdivisionCount(const std::vector<uint> &ObjIDs, float area_ratio);

        //! Get the Cartesian (x,y,z) center position of a tile object
        /**
         * \param[in] ObjID object ID of the tile object
         * \return Center position of a Tile Object.
         * \note If the ObjID passed to this method does not correspond to a Tile Object, an error will be thrown.
         */
        [[nodiscard]] helios::vec3 getTileObjectCenter(uint ObjID) const;

        //! get the size of a tile object from the context
        /**
         * \param[in] ObjID object ID of the tile object
         */
        [[nodiscard]] helios::vec2 getTileObjectSize(uint ObjID) const;

        //! get the subdivision count of a tile object from the context
        /**
         * \param[in] ObjID object ID of the tile object
         */
        [[nodiscard]] helios::int2 getTileObjectSubdivisionCount(uint ObjID) const;

        //! get the requested texture repeat count of a tile object from the context
        /**
         * \param[in] ObjID object ID of the tile object
         * \return Texture repeat count in the x- and y-directions, as specified when the tile object was created.
         * \note The repeat actually applied to the sub-patch texture coordinates is reduced whenever the requested count does not evenly divide the subdivision count; use \ref getTileObjectEffectiveTextureRepeat to query
         * that value.
         */
        [[nodiscard]] helios::int2 getTileObjectTextureRepeat(uint ObjID) const;

        //! get the texture repeat count actually applied to the sub-patches of a tile object
        /**
         * \param[in] ObjID object ID of the tile object
         * \return Requested texture repeat count, reduced so that it evenly divides the subdivision count.
         * \sa \ref getTileObjectTextureRepeat
         */
        [[nodiscard]] helios::int2 getTileObjectEffectiveTextureRepeat(uint ObjID) const;

        //! get the normal of a tile object from the context
        /**
         * \param[in] ObjID object ID of the tile object
         */
        [[nodiscard]] helios::vec3 getTileObjectNormal(uint ObjID) const;

        //! get the texture UV coordinates of a tile object from the context
        /**
         * \param[in] ObjID object ID of the tile object
         */
        [[nodiscard]] std::vector<helios::vec2> getTileObjectTextureUV(uint ObjID) const;

        //! get the vertices of a tile object from the context
        /**
         * \param[in] ObjID object ID of the tile object
         */
        [[nodiscard]] std::vector<helios::vec3> getTileObjectVertices(uint ObjID) const;

        //! get the center of an adaptive tile object from the context
        /**
         * \param[in] ObjID object ID of the adaptive tile object
         */
        [[nodiscard]] helios::vec3 getAdaptiveTileObjectCenter(uint ObjID) const;

        //! get the size of an adaptive tile object from the context
        /**
         * \param[in] ObjID object ID of the adaptive tile object
         */
        [[nodiscard]] helios::vec2 getAdaptiveTileObjectSize(uint ObjID) const;

        //! get the normal vector of an adaptive tile object from the context
        /**
         * \param[in] ObjID object ID of the adaptive tile object
         */
        [[nodiscard]] helios::vec3 getAdaptiveTileObjectNormal(uint ObjID) const;

        //! get the vertices of an adaptive tile object from the context
        /**
         * \param[in] ObjID object ID of the adaptive tile object
         */
        [[nodiscard]] std::vector<helios::vec3> getAdaptiveTileObjectVertices(uint ObjID) const;

        //! get the refinement parameters of an adaptive tile object from the context
        /**
         * \param[in] ObjID object ID of the adaptive tile object
         * \return Refinement parameters as they were requested when the object was created.
         */
        [[nodiscard]] AdaptiveTileRefinement getAdaptiveTileObjectRefinement(uint ObjID) const;

        //! get the base grid dimensions of an adaptive tile object from the context
        /**
         * \param[in] ObjID object ID of the adaptive tile object
         * \return Number of coarsest-level cells spanning the tile in the x- and y-directions.
         */
        [[nodiscard]] helios::int2 getAdaptiveTileObjectBaseSubdivisionCount(uint ObjID) const;

        //! get the maximum quadtree refinement level of an adaptive tile object from the context
        /**
         * \param[in] ObjID object ID of the adaptive tile object
         */
        [[nodiscard]] uint getAdaptiveTileObjectMaxRefinementLevel(uint ObjID) const;

        //! get the sub-patch edge lengths actually achieved by an adaptive tile object
        /**
         * \param[in] ObjID object ID of the adaptive tile object
         * \return Achieved minimum edge length in the x-component and achieved maximum edge length in the y-component.
         */
        [[nodiscard]] helios::vec2 getAdaptiveTileObjectSubpatchSizeRange(uint ObjID) const;

        //! get the texture repeat count of an adaptive tile object from the context
        /**
         * \param[in] ObjID object ID of the adaptive tile object
         */
        [[nodiscard]] helios::int2 getAdaptiveTileObjectTextureRepeat(uint ObjID) const;

        //! Determine how many sub-patches an adaptive tile object would contain, without building any geometry
        /**
         * Runs the same quadtree traversal as \ref addAdaptiveTileObject but counts cells instead of creating primitives. Useful for checking the cost of a set of refinement parameters before committing to it, since the
         * sub-patch count is highly sensitive to \ref AdaptiveTileRefinement::transition_exponent.
         * \param[in] size Size of the tile in the x- and y-directions
         * \param[in] refinement Parameters controlling the adaptive sub-patch resolution
         * \param[in] texture_repeat Number of times the texture image would be repeated in the x- and y-directions
         * \return Number of sub-patches that would be created.
         * \note Raises the same error as \ref addAdaptiveTileObject for a refinement that would generate too many sub-patches, rather than reporting a count, so that both answer the question the same way.
         */
        [[nodiscard]] size_t predictAdaptiveTileObjectSubpatchCount(const vec2 &size, const AdaptiveTileRefinement &refinement, const int2 &texture_repeat = helios::make_int2(1, 1)) const;

        //! get the center of a Sphere object from the context
        /**
         * \param[in] ObjID object ID of the Sphere object
         */
        [[nodiscard]] helios::vec3 getSphereObjectCenter(uint ObjID) const;

        //! get the radius of a Sphere object from the context
        /**
         * \param[in] ObjID object ID of the Sphere object
         */
        [[nodiscard]] helios::vec3 getSphereObjectRadius(uint ObjID) const;

        //! get the subdivision count of a Sphere object from the context
        /**
         * \param[in] ObjID object ID of the Sphere object
         */
        [[nodiscard]] uint getSphereObjectSubdivisionCount(uint ObjID) const;

        //! get the volume of a Sphere object from the context
        /**
         * \param[in] ObjID object ID of the Sphere object
         */
        [[nodiscard]] float getSphereObjectVolume(uint ObjID) const;

        //! get the subdivision count of a Tube object from the context
        /**
         * \param[in] ObjID object ID of the Tube object
         */
        [[nodiscard]] uint getTubeObjectSubdivisionCount(uint ObjID) const;

        //! get the nodes of a Tube object from the context
        /**
         * \param[in] ObjID object ID of the Tube object
         */
        [[nodiscard]] std::vector<helios::vec3> getTubeObjectNodes(uint ObjID) const;

        //! get the number of nodes of a Tube object from the context
        /**
         * \param[in] ObjID object ID of the Tube object
         */
        [[nodiscard]] uint getTubeObjectNodeCount(uint ObjID) const;

        //! get the node radii of a Tube object from the context
        /**
         * \param[in] ObjID object ID of the Tube object
         */
        [[nodiscard]] std::vector<float> getTubeObjectNodeRadii(uint ObjID) const;

        //! get the node colors of a Tube object from the context
        /**
         * \param[in] ObjID object ID of the Tube object
         */
        [[nodiscard]] std::vector<RGBcolor> getTubeObjectNodeColors(uint ObjID) const;

        //! get the volume of a Tube object from the context
        /**
         * \param[in] ObjID object ID of the Tube object
         */
        [[nodiscard]] float getTubeObjectVolume(uint ObjID) const;

        //! get the volume of a segment within a Tube object
        /**
         * \param[in] ObjID object ID of the Tube object
         * \param[in] segment_index Index of the segment within the Tube object
         */
        [[nodiscard]] float getTubeObjectSegmentVolume(uint ObjID, uint segment_index) const;

        //! Append a tube segment to an existing tube object
        /**
         * \param[in] ObjID object ID of the Tube object
         * \param[in] node_position Cartesian coordinates of the node
         * \param[in] radius Radius of the tube segment
         * \param[in] color RGB color of the tube segment
         */
        void appendTubeSegment(uint ObjID, const helios::vec3 &node_position, float radius, const RGBcolor &color);

        //! Append an additional segment to the existing tube object
        /**
         * \param[in] ObjID object ID of the Tube object
         * \param[in] node_position Cartesian coordinates of the new tube segment node
         * \param[in] node_radius Radius of the new tube segment node
         * \param[in] texturefile Name of image file for texture map
         * \param[in] textureuv_ufrac Fractional u-coordinate of texture map at the beginning (.x) and end (.y) of the segment
         */
        void appendTubeSegment(uint ObjID, const helios::vec3 &node_position, float node_radius, const char *texturefile, const helios::vec2 &textureuv_ufrac);

        //! Scale the girth for all nodes of a tube object
        /**
         * \param[in] ObjID object ID of the Tube object
         * \param[in] scale_factor Scaling factor to apply to the girth of the tube object
         */
        void scaleTubeGirth(uint ObjID, float scale_factor);

        //! Set tube radii at each segment node
        /**
         * \param[in] ObjID object ID of the Tube object
         * \param[in] node_radii Vector of radii at each tube segment node
         */
        void setTubeRadii(uint ObjID, const std::vector<float> &node_radii);

        //! Scale the length of a tube object by an arbitrary factor for all tube nodes
        /**
         * \param[in] ObjID object ID of the Tube object
         * \param[in] scale_factor Scaling factor to apply to the length of the tube object
         */
        void scaleTubeLength(uint ObjID, float scale_factor);

        //! Remove a portion of the tube downstream of a specified node
        /**
         * \param[in] ObjID object ID of the Tube object
         * \param[in] node_index Index of the tube segment node beyond which will be removed
         */
        void pruneTubeNodes(uint ObjID, uint node_index);

        //! Split a tube object into two tube objects at a specified node
        /**
         * The original object keeps nodes 0 through node_index-1, and a new tube object is created holding nodes node_index-1 through the last node, so the node at node_index-1 ends the first piece
         * and begins the second. The primitives of the upper segments are moved to the new object rather than re-created, so their geometry, colors, texture coordinates and primitive data are
         * unchanged. The new object receives a copy of the original's object data and transformation matrix.
         * \param[in] ObjID object ID of the Tube object to split
         * \param[in] node_index Index of the node at which to split. Must be at least 2 and less than the node count, so that each piece keeps at least one segment.
         * \return Object ID of the new tube object holding the upper segments.
         */
        uint splitTubeObject(uint ObjID, uint node_index);

        //! Set tube vertex coordinates at each segment node
        /**
         * \param[in] ObjID object ID of the Tube object
         * \param[in] node_xyz Vector of Cartesian coordinates at each tube segment node
         */
        void setTubeNodes(uint ObjID, const std::vector<helios::vec3> &node_xyz);

        //! get the center of a Box object from the context
        /**
         * \param[in] ObjID object ID of the Box object
         */
        [[nodiscard]] helios::vec3 getBoxObjectCenter(uint ObjID) const;

        //! get the size of a Box object from the context
        /**
         * \param[in] ObjID object ID of the Box object
         */
        [[nodiscard]] helios::vec3 getBoxObjectSize(uint ObjID) const;

        //! get the subdivision count of a Box object from the context
        /**
         * \param[in] ObjID object ID of the Box object
         */
        [[nodiscard]] helios::int3 getBoxObjectSubdivisionCount(uint ObjID) const;

        //! get the volume of a Box object from the context
        /**
         * \param[in] ObjID object ID of the Box object
         */
        [[nodiscard]] float getBoxObjectVolume(uint ObjID) const;

        //! get the center of a Disk object from the context
        /**
         * \param[in] ObjID object ID of the Disk object
         */
        [[nodiscard]] helios::vec3 getDiskObjectCenter(uint ObjID) const;

        //! get the size of a Disk object from the context
        /**
         * \param[in] ObjID object ID of the Disk object
         */
        [[nodiscard]] helios::vec2 getDiskObjectSize(uint ObjID) const;

        //! get the subdivision count of a Disk object from the context
        /**
         * \param[in] ObjID object ID of the Disk object
         */
        [[nodiscard]] uint getDiskObjectSubdivisionCount(uint ObjID) const;

        //! Get the volume of a Polygon Mesh object from the context
        /**
         * \param[in] ObjID object ID of the Polygon Mesh object
         */
        [[nodiscard]] float getPolymeshObjectVolume(uint ObjID) const;

        //! Replace some of the primitives of a Polygon Mesh object with new ones, keeping the object itself
        /**
         * Re-meshing an object by deleting it and grouping new primitives into a fresh one changes its object ID and discards its object data, which breaks anything that keys state on the object. This
         * instead swaps the primitives inside the existing object: its ID, object data and transformation matrix are kept. Each new primitive first receives a copy of the primitive data of its paired
         * source primitive, and then the old primitives are deleted.
         *
         * The face set no longer describes the object once its primitives change, so it is cleared; call \ref setPolymeshObjectTopology() afterwards if the object should carry one.
         * \param[in] ObjID Object ID of the Polygon Mesh object.
         * \param[in] old_UUIDs Primitives of the object to remove and delete. All must be members of the object, and at least one member must remain or be added.
         * \param[in] new_UUIDs Existing primitives, not yet members of any object, to add to the object.
         * \param[in] data_source_UUIDs Parallel to new_UUIDs: the existing primitive whose primitive data each new primitive receives (typically one of old_UUIDs).
         */
        void replacePolymeshObjectPrimitives(uint ObjID, const std::vector<uint> &old_UUIDs, const std::vector<uint> &new_UUIDs, const std::vector<uint> &data_source_UUIDs);

        //! Set the indexed face set of a Polygon Mesh object
        /**
         * Attaches vertex-facet connectivity to a polymesh object. The file loaders call this automatically, so it is only needed when building a mesh programmatically from primitives that were added
         * individually. Vertex normals are optional; pass an empty vector (and \ref NORMAL_SOURCE_NONE) for a mesh with no authored normals, and call \ref computePolymeshObjectVertexNormals() to generate
         * them explicitly.
         * \param[in] ObjID object ID of the Polygon Mesh object
         * \param[in] vertices Vertex positions in global Cartesian coordinates
         * \param[in] faces Vertex index triples defining each face
         * \param[in] face_UUIDs UUID of the primitive corresponding to each face (parallel to faces)
         * \param[in] vertex_normals Per-vertex normals in global coordinates, or an empty vector if the mesh has none
         * \param[in] vertex_uv Per-vertex texture coordinates, or an empty vector if the mesh has none
         * \param[in] normal_source Provenance of the supplied vertex normals
         */
        void setPolymeshObjectTopology(uint ObjID, const std::vector<helios::vec3> &vertices, const std::vector<helios::int3> &faces, const std::vector<uint> &face_UUIDs,
                                       const std::vector<helios::vec3> &vertex_normals, const std::vector<helios::vec2> &vertex_uv, helios::VertexNormalSource normal_source);

        //! Get the index of the face of a Polygon Mesh object corresponding to a member primitive
        /**
         * \param[in] ObjID object ID of the Polygon Mesh object
         * \param[in] UUID Universally unique identifier of a primitive belonging to the object
         * \return Index into the face table returned by \ref getPolymeshObjectFaces().
         */
        [[nodiscard]] size_t getPolymeshObjectFaceIndexForPrimitive(uint ObjID, uint UUID) const;

        //! Get the UUID of the primitive of a Polygon Mesh object corresponding to a face
        /**
         * \param[in] ObjID object ID of the Polygon Mesh object
         * \param[in] face_index Index into the face table returned by \ref getPolymeshObjectFaces()
         */
        [[nodiscard]] uint getPolymeshObjectPrimitiveUUIDForFace(uint ObjID, size_t face_index) const;

        //! Get the vertex positions of a Polygon Mesh object from the context
        /**
         * \param[in] ObjID object ID of the Polygon Mesh object
         * \return Vector of vertex coordinates in global Cartesian coordinates. Empty if the object carries no mesh topology.
         */
        [[nodiscard]] std::vector<helios::vec3> getPolymeshObjectVertices(uint ObjID) const;

        //! Move the vertices of a polymesh object, deforming the mesh
        /**
         * Writes every shared vertex of the mesh in one pass and pushes the new positions out to the member primitives, keeping faces that meet at a vertex welded together. This is the supported way to
         * deform a mesh: transforming the member primitives individually leaves each shared vertex wherever the last facet processed put it, and re-inverts the object transformation matrix per facet.
         *
         * The topology is unchanged, so the vertex count must match that of \ref getPolymeshObjectVertices(). Texture coordinates are not touched, and neither is the solid fraction of the member
         * primitives, which is a function of the (u,v) coordinates rather than of the vertex positions - deforming a textured mesh therefore does not re-rasterize its alpha mask.
         * \param[in] ObjID Object ID of the polymesh object
         * \param[in] vertices Vertex positions in global Cartesian coordinates, parallel to and the same length as the array returned by \ref getPolymeshObjectVertices().
         * \note Vertex normals are not recomputed and no longer describe the deformed surface; call \ref computePolymeshObjectVertexNormals() again if exact normals are needed.
         * \sa \ref getPolymeshObjectVertices(), \ref setPolymeshObjectTopology()
         */
        void setPolymeshObjectVertices(uint ObjID, const std::vector<helios::vec3> &vertices);

        //! Get the face table of a Polygon Mesh object from the context
        /**
         * \param[in] ObjID object ID of the Polygon Mesh object
         * \return Vector of vertex index triples referencing \ref getPolymeshObjectVertices(). Empty if the object carries no mesh topology.
         */
        [[nodiscard]] std::vector<helios::int3> getPolymeshObjectFaces(uint ObjID) const;

        //! Get the per-vertex normals of a Polygon Mesh object from the context
        /**
         * \param[in] ObjID object ID of the Polygon Mesh object
         * \return Vector of unit vertex normals. Empty if the mesh has no vertex normals, in which case the face normal should be used instead.
         */
        [[nodiscard]] std::vector<helios::vec3> getPolymeshObjectVertexNormals(uint ObjID) const;

        //! Get the per-vertex texture coordinates of a Polygon Mesh object from the context
        /**
         * \param[in] ObjID object ID of the Polygon Mesh object
         * \return Vector of texture coordinates. Empty if the mesh has no texture coordinates.
         */
        [[nodiscard]] std::vector<helios::vec2> getPolymeshObjectVertexUV(uint ObjID) const;

        //! Check whether a Polygon Mesh object carries per-vertex normals
        /**
         * \param[in] ObjID object ID of the Polygon Mesh object
         */
        [[nodiscard]] bool doesPolymeshObjectHaveVertexNormals(uint ObjID) const;

        //! Query where the vertex normals of a Polygon Mesh object came from
        /**
         * \param[in] ObjID object ID of the Polygon Mesh object
         * \return \ref NORMAL_SOURCE_AUTHORED if the normals came from the source file, \ref NORMAL_SOURCE_COMPUTED if they were generated, or \ref NORMAL_SOURCE_NONE if the mesh has no vertex normals.
         */
        [[nodiscard]] helios::VertexNormalSource getPolymeshObjectVertexNormalSource(uint ObjID) const;

        //! Get the number of vertices in a Polygon Mesh object
        /**
         * \param[in] ObjID object ID of the Polygon Mesh object
         */
        [[nodiscard]] size_t getPolymeshObjectVertexCount(uint ObjID) const;

        //! Get the number of faces in a Polygon Mesh object
        /**
         * \param[in] ObjID object ID of the Polygon Mesh object
         */
        [[nodiscard]] size_t getPolymeshObjectFaceCount(uint ObjID) const;

        //! Compute per-vertex normals for a Polygon Mesh object by area-weighted averaging of adjacent face normals
        /**
         * The file loaders call this automatically for a mesh whose source file supplied no normals, so it is only needed for a mesh assembled programmatically through \ref setPolymeshObjectTopology(), or to
         * regenerate normals at a different crease angle or after the mesh has been deformed.
         * \param[in] ObjID object ID of the Polygon Mesh object
         * \param[in] crease_angle_degrees Angle (in degrees) between adjacent face normals above which the shared edge is treated as a hard crease and the normals are not blended across it.
         */
        void computePolymeshObjectVertexNormals(uint ObjID, float crease_angle_degrees);

        //! Check whether the surface of a Polygon Mesh object is closed
        /**
         * \param[in] ObjID object ID of the Polygon Mesh object
         * \return True if every edge is shared by exactly two faces, false otherwise.
         */
        [[nodiscard]] bool isPolymeshObjectClosed(uint ObjID) const;

        //! Get the boundary edges of a Polygon Mesh object
        /**
         * \param[in] ObjID object ID of the Polygon Mesh object
         * \return Vector of vertex index pairs, each identifying an edge referenced by exactly one face.
         */
        [[nodiscard]] std::vector<helios::int2> getPolymeshObjectBoundaryEdges(uint ObjID) const;

        //! Get the connected components of a Polygon Mesh object
        /**
         * \param[in] ObjID object ID of the Polygon Mesh object
         * \return Vector of components, each a vector of face indices.
         */
        [[nodiscard]] std::vector<std::vector<size_t>> getPolymeshObjectConnectedComponents(uint ObjID) const;

        //! Get the total surface area of the faces of a Polygon Mesh object
        /**
         * \param[in] ObjID object ID of the Polygon Mesh object
         */
        [[nodiscard]] float getPolymeshObjectSurfaceArea(uint ObjID) const;

        //! get the subdivision count of a Cone object from the context
        /**
         * \param[in] ObjID object ID of the Cone object
         */
        [[nodiscard]] uint getConeObjectSubdivisionCount(uint ObjID) const;

        //! get the nodes of a Cone object from the context
        /**
         * \param[in] ObjID object ID of the Cone object
         */
        [[nodiscard]] std::vector<helios::vec3> getConeObjectNodes(uint ObjID) const;

        //! get the node radii of a Cone object from the context
        /**
         * Radii are reported for the cone as it is currently transformed, consistent with \ref getConeObjectNodes() and \ref getConeObjectLength().
         * \param[in] ObjID object ID of the Cone object
         */
        [[nodiscard]] std::vector<float> getConeObjectNodeRadii(uint ObjID) const;

        //! get a node of a Cone object from the context
        /**
         * \param[in] ObjID object ID of the Cone object
         * \param[in] number index of the node (0 = base, 1 = tip)
         */
        [[nodiscard]] helios::vec3 getConeObjectNode(uint ObjID, int number) const;

        //! get a node radius of a Cone object from the context
        /**
         * The radius is reported for the cone as it is currently transformed, consistent with \ref getConeObjectNode() and \ref getConeObjectLength().
         * \param[in] ObjID object ID of the Cone object
         * \param[in] number index of the node (0 = base, 1 = tip)
         */
        [[nodiscard]] float getConeObjectNodeRadius(uint ObjID, int number) const;

        //! get the axis unit vector of a Cone object from the context
        /**
         * \param[in] ObjID object ID of the Cone object
         */
        [[nodiscard]] helios::vec3 getConeObjectAxisUnitVector(uint ObjID) const;

        //! get the length of a Cone object from the context
        /**
         * \param[in] ObjID object ID of the Cone object
         * \return Dimension of cone object in the axial direction
         */
        [[nodiscard]] float getConeObjectLength(uint ObjID) const;

        //! get the volume of a Cone object from the context
        /**
         * \param[in] ObjID object ID of the Cone object
         */
        [[nodiscard]] float getConeObjectVolume(uint ObjID) const;

        //! Query whether a compound object's surface has an analytically-defined normal at every point
        /**
         * True for the curved object types - sphere, tube and cone - whose tessellation approximates a smooth surface whose true normal is known in closed form. False for types whose faces are genuinely flat,
         * such as a tile or a box, where the face normal is already correct everywhere on the face.
         * \param[in] ObjID Object ID of the compound object
         * \return True if \ref getObjectPrimitiveVertexNormals() returns normals for this object's primitives.
         */
        [[nodiscard]] bool doesObjectHaveAnalyticVertexNormals(uint ObjID) const;

        //! Get the analytic surface normals at each vertex of a primitive belonging to a compound object
        /**
         * Curved compound objects approximate a smooth surface with flat triangles. This returns the true normal of that underlying surface at each vertex of one of those triangles, which allows the
         * tessellation to be shaded as the smooth surface it approximates rather than as a set of flat panels. Normals are given in the same order as the vertices returned by \ref getPrimitiveVertices().
         * \param[in] ObjID Object ID of the compound object
         * \param[in] UUID Universally unique identifier of a primitive belonging to the object
         * \return Vector of unit vertex normals. Empty if the object type has no analytic normals, in which case the primitive's face normal should be used instead.
         */
        [[nodiscard]] std::vector<helios::vec3> getObjectPrimitiveVertexNormals(uint ObjID, uint UUID) const;

        //! Get the analytic surface normals for many primitives of a compound object at once
        /**
         * Equivalent to calling \ref getObjectPrimitiveVertexNormals(uint ObjID, uint UUID) const for each UUID, except that any per-object quantity needed to evaluate the normals is prepared once for the whole batch rather
         * than once per primitive. Prefer this overload when shading an entire object.
         * \param[in] ObjID Object ID of the compound object
         * \param[in] UUIDs Universally unique identifiers of primitives belonging to the object
         * \return Vector parallel to \p UUIDs, each entry holding one unit normal per vertex of the corresponding primitive.
         */
        [[nodiscard]] std::vector<std::vector<helios::vec3>> getObjectPrimitiveVertexNormals(uint ObjID, const std::vector<uint> &UUIDs) const;

        //! Query whether a compound object exposes which of its member primitives meet at each mesh vertex
        /**
         * \param[in] ObjID Object ID of the compound object.
         * \return True if \ref getObjectPrimitiveSharedVertexIndices() returns indices for this object's primitives.
         */
        [[nodiscard]] bool doesObjectHaveSharedVertexTopology(uint ObjID) const;

        //! Get the number of distinct shared vertices in a compound object's mesh
        /**
         * \param[in] ObjID Object ID of the compound object.
         * \param[in] weld_mode Granularity at which coincident vertices are treated as the same shared vertex.
         * \return Number of shared vertices, one greater than the largest index \ref getObjectPrimitiveSharedVertexIndices() can return. Zero if the object exposes no topology.
         */
        [[nodiscard]] size_t getObjectSharedVertexCount(uint ObjID, helios::VertexWeldMode weld_mode) const;

        //! Get the shared mesh vertex that each vertex of a primitive belongs to
        /**
         * Indices are in the same order as the vertices given by \ref getPrimitiveVertices(), and two primitives meeting at a corner report the same index there. This is what lets a per-face quantity be
         * averaged onto the vertices that neighbouring faces have in common.
         * \param[in] ObjID Object ID of the compound object the primitive belongs to.
         * \param[in] UUID Universally unique identifier of the primitive.
         * \param[in] weld_mode Granularity at which coincident vertices are treated as the same shared vertex.
         * \return Shared vertex indices, one per vertex of the primitive. Empty if the object exposes no topology.
         */
        [[nodiscard]] std::vector<int> getObjectPrimitiveSharedVertexIndices(uint ObjID, uint UUID, helios::VertexWeldMode weld_mode) const;

        //! Get the shared mesh vertices for many primitives of a compound object at once
        /**
         * Equivalent to calling \ref getObjectPrimitiveSharedVertexIndices(uint, uint, helios::VertexWeldMode) const for each UUID, except that any per-object quantity needed to locate the vertices is
         * prepared once for the whole batch. Prefer this overload when walking an entire object.
         * \param[in] ObjID Object ID of the compound object the primitives belong to.
         * \param[in] UUIDs Universally unique identifiers of the primitives.
         * \param[in] weld_mode Granularity at which coincident vertices are treated as the same shared vertex.
         * \return Vector parallel to \p UUIDs, each entry holding one shared vertex index per vertex of the corresponding primitive.
         */
        [[nodiscard]] std::vector<std::vector<int>> getObjectPrimitiveSharedVertexIndices(uint ObjID, const std::vector<uint> &UUIDs, helios::VertexWeldMode weld_mode) const;

        //! Get the shared mesh vertex that each vertex of a primitive belongs to, without naming its parent object
        /**
         * Resolves the primitive's parent object and forwards to it. A primitive that belongs to no object, or to one that exposes no topology, has no shared vertices to report.
         * \param[in] UUID Universally unique identifier of the primitive.
         * \param[in] weld_mode Granularity at which coincident vertices are treated as the same shared vertex.
         * \return Shared vertex indices, one per vertex of the primitive. Empty if the primitive has no parent object, or its parent exposes no topology.
         */
        [[nodiscard]] std::vector<int> getPrimitiveSharedVertexIndices(uint UUID, helios::VertexWeldMode weld_mode) const;

        //! Scale the length of a Cone object by scaling the distance between its nodes
        /**
         * \param[in] ObjID object ID of the Cone object
         * \param[in] scale_factor Scaling factor to apply to the length of the cone object
         */
        void scaleConeObjectLength(uint ObjID, float scale_factor);

        //! Scale the girth of a Cone object by scaling the radii at both nodes
        /**
         * \param[in] ObjID object ID of the Cone object
         * \param[in] scale_factor Scaling factor to apply to the girth (radii) of the cone object
         */
        void scaleConeObjectGirth(uint ObjID, float scale_factor);

        //! Add a patch that is subdivided into a regular grid of sub-patches (tiled)
        /**
         * \param[in] center 3D coordinates of box center
         * \param[in] size Size of the box in the x- and y-directions
         * \param[in] rotation Spherical rotation of tiled surface
         * \param[in] subdiv Number of subdivisions in x- and y-directions
         * \return Object ID of new tile object.
         * \note Assumes default color of green
         * \ingroup compoundobjects
         */
        uint addTileObject(const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const int2 &subdiv);

        //! Add a patch that is subdivided into a regular grid of sub-patches (tiled)
        /**
         * \param[in] center 3D coordinates of box center
         * \param[in] size Size of the box in the x- and y-directions
         * \param[in] rotation Spherical rotation of tiled surface
         * \param[in] subdiv Number of subdivisions in x- and y-directions
         * \param[in] color r-g-b color of tiled surface
         * \return Object ID of new tile object.
         * \ingroup compoundobjects
         */
        uint addTileObject(const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const int2 &subdiv, const RGBcolor &color);

        //! Add a patch that is subdivided into a regular grid of sub-patches (tiled)
        /**
         * \param[in] center 3D coordinates of box center
         * \param[in] size Size of the box in the x- and y-directions
         * \param[in] rotation Spherical rotation of tiled surface
         * \param[in] subdiv Number of subdivisions in x- and y-directions
         * \param[in] texturefile Name of image file for texture map
         * \return Object ID of new tile object.
         * \ingroup compoundobjects
         */
        uint addTileObject(const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const int2 &subdiv, const char *texturefile);

        //! Add a patch that is subdivided into a regular grid of sub-patches (tiled texture)
        /**
         * \param[in] center 3D coordinates of box center
         * \param[in] size Size of the box in the x- and y-directions
         * \param[in] rotation Spherical rotation of tiled surface
         * \param[in] subdiv Number of subdivisions in x- and y-directions
         * \param[in] texturefile Name of image file for texture map
         * \param[in] texture_repeat Number of times to repeat the texture image in the x- and y-directions
         * \return Object ID of new tile object.
         * \note The repeat count is silently reduced wherever it does not evenly divide the subdivision count, since each sub-patch must cover a whole number of them. Use \ref getTileObjectEffectiveTextureRepeat to query
         * the value that was applied.
         * \note The requested count is retained on the tile object and re-applied if the subdivision count is later changed via \ref setTileObjectSubdivisionCount, so it is the requested rather than the reduced value that
         * governs subsequent changes.
         * \ingroup compoundobjects
         */
        uint addTileObject(const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const int2 &subdiv, const char *texturefile, const int2 &texture_repeat);

        //! Add a patch that is subdivided into sub-patches whose size adapts with distance from a target point
        /**
         * Sub-patches are generated by recursive quadtree subdivision, so they are fine near \ref AdaptiveTileRefinement::target and progressively coarser away from it. This is intended for ground planes, where fine
         * resolution is needed to resolve shadows cast near an object of interest but the remainder of the domain only needs to occlude the horizon. The sub-patches exactly partition the tile with no gaps and no
         * overlaps, and the achieved sizes are typically within about 20% of those requested.
         * \param[in] center 3D coordinates of tile center
         * \param[in] size Size of the tile in the x- and y-directions
         * \param[in] rotation Spherical rotation of tiled surface
         * \param[in] refinement Parameters controlling the adaptive sub-patch resolution
         * \return Object ID of new adaptive tile object.
         * \note Sub-patches are ordered by quadtree traversal, not row-major, so they cannot be indexed by grid position.
         * \ingroup compoundobjects
         */
        uint addAdaptiveTileObject(const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const AdaptiveTileRefinement &refinement);

        //! Add a patch that is subdivided into sub-patches whose size adapts with distance from a target point, with a specified color
        /**
         * \param[in] center 3D coordinates of tile center
         * \param[in] size Size of the tile in the x- and y-directions
         * \param[in] rotation Spherical rotation of tiled surface
         * \param[in] refinement Parameters controlling the adaptive sub-patch resolution
         * \param[in] color diffuse R-G-B color of tile
         * \return Object ID of new adaptive tile object.
         * \ingroup compoundobjects
         */
        uint addAdaptiveTileObject(const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const AdaptiveTileRefinement &refinement, const RGBcolor &color);

        //! Add a patch that is subdivided into sub-patches whose size adapts with distance from a target point, with a texture map
        /**
         * \param[in] center 3D coordinates of tile center
         * \param[in] size Size of the tile in the x- and y-directions
         * \param[in] rotation Spherical rotation of tiled surface
         * \param[in] refinement Parameters controlling the adaptive sub-patch resolution
         * \param[in] texturefile Name of image file for texture map
         * \return Object ID of new adaptive tile object.
         * \ingroup compoundobjects
         */
        uint addAdaptiveTileObject(const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const AdaptiveTileRefinement &refinement, const char *texturefile);

        //! Add a patch that is subdivided into sub-patches whose size adapts with distance from a target point, with a tiled texture map
        /**
         * \param[in] center 3D coordinates of tile center
         * \param[in] size Size of the tile in the x- and y-directions
         * \param[in] rotation Spherical rotation of tiled surface
         * \param[in] refinement Parameters controlling the adaptive sub-patch resolution
         * \param[in] texturefile Name of image file for texture map
         * \param[in] texture_repeat Number of times to repeat the texture image in the x- and y-directions
         * \return Object ID of new adaptive tile object.
         * \note The repeat count is applied exactly. The base grid of coarsest cells is snapped to a multiple of the repeat count so that no sub-patch can straddle a boundary between texture repeats, which perturbs the
         * achieved sub-patch sizes slightly. This differs from \ref addTileObject, which instead reduces the repeat count.
         * \ingroup compoundobjects
         */
        uint addAdaptiveTileObject(const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const AdaptiveTileRefinement &refinement, const char *texturefile, const int2 &texture_repeat);

        //! Add a spherical compound object to the Context
        /**
         * \param[in] Ndivs Number of tessellations in zenithal and azimuthal directions
         * \param[in] center (x,y,z) coordinate of sphere center
         * \param[in] radius Radius of sphere
         * \return Object ID of new sphere object.
         * \note Assumes a default color of green
         * \ingroup compoundobjects
         */
        uint addSphereObject(uint Ndivs, const vec3 &center, float radius);

        //! Add a spherical compound object to the Context
        /**
         * \param[in] Ndivs Number of tessellations in zenithal and azimuthal directions
         * \param[in] center (x,y,z) coordinate of sphere center
         * \param[in] radius Radius of sphere
         * \param[in] color r-g-b color of sphere
         * \return Object ID of new sphere object.
         * \ingroup compoundobjects
         */
        uint addSphereObject(uint Ndivs, const vec3 &center, float radius, const RGBcolor &color);

        //! Add a spherical compound object to the Context colored by texture map
        /**
         * \param[in] Ndivs Number of tessellations in zenithal and azimuthal directions
         * \param[in] center (x,y,z) coordinate of sphere center
         * \param[in] radius Radius of sphere
         * \param[in] texturefile Name of image file for texture map
         * \return Object ID of new sphere object.
         * \ingroup compoundobjects
         */
        uint addSphereObject(uint Ndivs, const vec3 &center, float radius, const char *texturefile);

        //! Add a spherical/ellipsoidal compound object to the Context
        /**
         * \param[in] Ndivs Number of tessellations in zenithal and azimuthal directions
         * \param[in] center (x,y,z) coordinate of sphere center
         * \param[in] radius Radius of sphere in x-, y-, and z-directions
         * \return Object ID of new sphere object.
         * \note Assumes a default color of green
         * \ingroup compoundobjects
         */
        uint addSphereObject(uint Ndivs, const vec3 &center, const vec3 &radius);

        //! Add a spherical/ellipsoidal compound object to the Context
        /**
         * \param[in] Ndivs Number of tessellations in zenithal and azimuthal directions
         * \param[in] center (x,y,z) coordinate of sphere center
         * \param[in] radius Radius of sphere in x-, y-, and z-directions
         * \param[in] color r-g-b color of sphere
         * \return Object ID of new sphere object.
         * \ingroup compoundobjects
         */
        uint addSphereObject(uint Ndivs, const vec3 &center, const vec3 &radius, const RGBcolor &color);

        //! Add a spherical/ellipsoidal compound object to the Context colored by texture map
        /**
         * \param[in] Ndivs Number of tessellations in zenithal and azimuthal directions
         * \param[in] center (x,y,z) coordinate of sphere center
         * \param[in] radius Radius of sphere in x-, y-, and z-directions
         * \param[in] texturefile Name of image file for texture map
         * \return Object ID of new sphere object.
         * \ingroup compoundobjects
         */
        uint addSphereObject(uint Ndivs, const vec3 &center, const vec3 &radius, const char *texturefile);

        //! Add a 3D tube compound object to the Context
        /** A 'tube' or 'snake' compound object comprised of Triangle primitives
         * \image html doc/images/Tube.png "Sample image of a Tube compound object." width=0.1cm
         * \param[in] radial_subdivisions Number of radial divisions of the Tube. E.g., Ndivs = 3 would be a triangular prism, Ndivs = 4 would be a rectangular prism, etc.
         * \param[in] nodes Vector of (x,y,z) positions defining Tube segments.
         * \param[in] radius Radius of the tube at each node position.
         * \return Object ID of new tube object.
         * \note Ndivs must be greater than 2.
         * \note Each tube segment (between node i and node i+1) has 2*radial_subdivisions triangles. In the object's primitive UUID list (getObjectPrimitiveUUIDs()) the radial position varies
         * slowest and the segment fastest, so with S segments the triangle at index k belongs to segment (k/2) % S. appendTubeSegment(), pruneTubeNodes(), splitTubeObject() and copyObject()
         * preserve this ordering. The texture-mapped overloads omit any triangle of zero area, in which case the list is shorter and the rule does not apply.
         * \ingroup compoundobjects
         */
        uint addTubeObject(uint radial_subdivisions, const std::vector<vec3> &nodes, const std::vector<float> &radius);

        //! Add a 3D tube compound object to the Context and specify its diffuse color
        /** A 'tube' or 'snake' compound object comprised of Triangle primitives
         * \param[in] radial_subdivisions Number of radial divisions of the Tube. E.g., Ndivs = 3 would be a triangular prism, Ndivs = 4 would be a rectangular prism, etc.
         * \param[in] nodes Vector of (x,y,z) positions defining Tube segments.
         * \param[in] radius Radius of the tube at each node position.
         * \param[in] color Diffuse color of each tube segment.
         * \return Object ID of new tube object.
         * \note Ndivs must be greater than 2.
         * \ingroup compoundobjects
         */
        uint addTubeObject(uint radial_subdivisions, const std::vector<vec3> &nodes, const std::vector<float> &radius, const std::vector<RGBcolor> &color);

        //! Add a 3D tube compound object to the Context that is texture-mapped. Texture is mapped to span the entire tube.
        /** A 'tube' or 'snake' compound object comprised of Triangle primitives
         * \param[in] radial_subdivisions Number of radial divisions of the Tube. E.g., Ndivs = 3 would be a triangular prism, Ndivs = 4 would be a rectangular prism, etc.
         * \param[in] nodes Vector of (x,y,z) positions defining Tube segments.
         * \param[in] radius Radius of the tube at each node position.
         * \param[in] texturefile Name of image file for texture map
         * \return Object ID of new tube object.
         * \note Ndivs must be greater than 2.
         * \note The tube is textured such that the x/u direction of the image runs longitudinally along the tube.
         * \ingroup compoundobjects
         */
        uint addTubeObject(uint radial_subdivisions, const std::vector<vec3> &nodes, const std::vector<float> &radius, const char *texturefile);

        //! Add a 3D tube compound object to the Context that is texture-mapped
        /** A 'tube' or 'snake' compound object comprised of Triangle primitives
         * \param[in] radial_subdivisions Number of radial divisions of the Tube. E.g., Ndivs = 3 would be a triangular prism, Ndivs = 4 would be a rectangular prism, etc.
         * \param[in] nodes Vector of (x,y,z) positions defining Tube segments.
         * \param[in] radius Radius of the tube at each node position.
         * \param[in] texturefile Name of image file for texture map
         * \param[in] textureuv_ufrac Vector of texture coordinates (u/longitudinal-direction) for each node position.
         * \return Object ID of new tube object.
         * \note Ndivs must be greater than 2.
         * \note The tube is textured such that the x/u direction of the image runs longitudinally along the tube.
         * \ingroup compoundobjects
         */
        uint addTubeObject(uint radial_subdivisions, const std::vector<vec3> &nodes, const std::vector<float> &radius, const char *texturefile, const std::vector<float> &textureuv_ufrac);

        //! Add a rectangular prism tessellated with Patch primitives
        /**
         * \param[in] center 3D coordinates of box center
         * \param[in] size Size of the box in the x-, y-, and z-directions
         * \param[in] subdiv Number of subdivisions in x-, y-, and z-directions
         * \return Object ID of new box object
         * \note Assumes default color of green
         * \note This version of addBox assumes that all surface normal vectors point away from the box
         * \ingroup compoundobjects
         */
        uint addBoxObject(const vec3 &center, const vec3 &size, const int3 &subdiv);

        //! Add a rectangular prism tessellated with Patch primitives
        /**
         * \param[in] center 3D coordinates of box center
         * \param[in] size Size of the box in the x-, y-, and z-directions
         * \param[in] subdiv Number of subdivisions in x-, y-, and z-directions
         * \param[in] color r-g-b color of box
         * \return Object ID of new box object
         * \note This version of addBox assumes that all surface normal vectors point away from the box
         * \ingroup compoundobjects
         */
        uint addBoxObject(const vec3 &center, const vec3 &size, const int3 &subdiv, const RGBcolor &color);

        //! Add a rectangular prism tessellated with Patch primitives
        /**
         * \param[in] center 3D coordinates of box center
         * \param[in] size Size of the box in the x-, y-, and z-directions
         * \param[in] subdiv Number of subdivisions in x-, y-, and z-directions
         * \param[in] texturefile Name of image file for texture map
         * \return Object ID of new box object
         * \note This version of addBox assumes that all surface normal vectors point away from the box
         * \ingroup compoundobjects
         */
        uint addBoxObject(const vec3 &center, const vec3 &size, const int3 &subdiv, const char *texturefile);

        //! Add a rectangular prism tessellated with Patch primitives
        /**
         * \param[in] center 3D coordinates of box center
         * \param[in] size Size of the box in the x-, y-, and z-directions
         * \param[in] subdiv Number of subdivisions in x-, y-, and z-directions
         * \param[in] color r-g-b color of box
         * \param[in] reverse_normals Flip all surface normals so that patch normals point inside the box
         * \return Object ID of new box object
         * \note This version of addBox assumes that all surface normal vectors point away from the box
         * \ingroup compoundobjects
         */
        uint addBoxObject(const vec3 &center, const vec3 &size, const int3 &subdiv, const RGBcolor &color, bool reverse_normals);

        //! Add a rectangular prism tessellated with Patch primitives
        /**
         * \param[in] center 3D coordinates of box center
         * \param[in] size Size of the box in the x-, y-, and z-directions
         * \param[in] subdiv Number of subdivisions in x-, y-, and z-directions
         * \param[in] texturefile Name of image file for texture map
         * \param[in] reverse_normals Flip all surface normals so that patch normals point inside the box
         * \return Object ID of new box object
         * \note This version of addBox assumes that all surface normal vectors point away from the box
         * \ingroup compoundobjects
         */
        uint addBoxObject(vec3 center, const vec3 &size, const int3 &subdiv, const char *texturefile, bool reverse_normals);

        //! Add new Disk geometric primitive to the Context given its center, and size.
        /**
         * \param[in] Ndivs Number to triangles used to form disk
         * \param[in] center 3D coordinates of Disk center
         * \param[in] size length of Disk semi-major and semi-minor radii
         * \return Object ID of new disk object
         * \note Assumes that disk is horizontal.
         * \note Assumes a default color of black.
         * \ingroup compoundobjects
         */
        uint addDiskObject(uint Ndivs, const helios::vec3 &center, const helios::vec2 &size);

        //! Add new Disk Compound Object
        /** Method to add a new Disk to the Context given its center, size, and spherical rotation.
         * \param[in] Ndivs Number to triangles used to form disk
         * \param[in] center 3D coordinates of Disk center
         * \param[in] size length of Disk semi-major and semi-minor radii
         * \param[in] rotation spherical rotation angle (elevation,azimuth) in radians of Disk
         * \return Object ID of new disk object
         * \note Assumes a default color of black.
         * \ingroup compoundobjects
         */
        uint addDiskObject(uint Ndivs, const helios::vec3 &center, const helios::vec2 &size, const helios::SphericalCoord &rotation);

        //! Add new Disk Compound Object
        /** Method to add a new Disk to the Context given its center, size, spherical rotation, and diffuse RGBcolor.
         * \param[in] Ndivs Number to triangles used to form disk
         * \param[in] center 3D coordinates of Disk center
         * \param[in] size length of Disk semi-major and semi-minor radii
         * \param[in] rotation spherical rotation angle (elevation,azimuth) in radians of Disk
         * \param[in] color diffuse R-G-B color of Disk
         * \return Object ID of new disk object
         * \ingroup compoundobjects
         */
        uint addDiskObject(uint Ndivs, const helios::vec3 &center, const helios::vec2 &size, const helios::SphericalCoord &rotation, const helios::RGBcolor &color);

        //! Add new Disk Compound Object
        /** Method to add a new Disk to the Context given its center, size, spherical rotation, and diffuse RGBAcolor.
         * \param[in] Ndivs Number to triangles used to form disk
         * \param[in] center 3D coordinates of Disk center
         * \param[in] size length of Disk semi-major and semi-minor radii
         * \param[in] rotation spherical rotation angle (elevation,azimuth) in radians of Disk
         * \param[in] color diffuse R-G-B-A color of Disk
         * \return Object ID of new disk object
         * \ingroup compoundobjects
         */
        uint addDiskObject(uint Ndivs, const helios::vec3 &center, const helios::vec2 &size, const helios::SphericalCoord &rotation, const helios::RGBAcolor &color);

        //! Add new Disk Compound Object
        /** Method to add a new Disk to the Context given its center, size, spherical rotation, and a texture map handle.
         * \param[in] Ndivs Number to triangles used to form disk
         * \param[in] center 3D coordinates of Disk center
         * \param[in] size length of Disk semi-major and semi-minor radii
         * \param[in] rotation spherical rotation angle (elevation,azimuth) in radians of Disk
         * \param[in] texture_file path to JPEG file to be used as texture
         * \return Object ID of new disk object
         * \note Assumes a default color of black.
         * \ingroup compoundobjects
         */
        uint addDiskObject(uint Ndivs, const helios::vec3 &center, const helios::vec2 &size, const helios::SphericalCoord &rotation, const char *texture_file);

        //! Add new Disk Compound Object
        /** Method to add a new Disk to the Context given its center, size, spherical rotation, and diffuse RGBcolor.
         * \param[in] Ndivs Number of subdivisions for triangulation in the polar (.x) and radial (.y) directions
         * \param[in] center 3D coordinates of Disk center
         * \param[in] size length of Disk semi-major and semi-minor radii
         * \param[in] rotation spherical rotation angle (elevation,azimuth) in radians of Disk
         * \param[in] color diffuse R-G-B color of Disk
         * \return Object ID of new disk object
         * \ingroup compoundobjects
         */
        uint addDiskObject(const int2 &Ndivs, const helios::vec3 &center, const helios::vec2 &size, const helios::SphericalCoord &rotation, const helios::RGBcolor &color);

        //! Add new Disk Compound Object
        /** Method to add a new Disk to the Context given its center, size, spherical rotation, and diffuse RGBAcolor.
         * \param[in] Ndivs Number of subdivisions for triangulation in the polar (.x) and radial (.y) directions
         * \param[in] center 3D coordinates of Disk center
         * \param[in] size length of Disk semi-major and semi-minor radii
         * \param[in] rotation spherical rotation angle (elevation,azimuth) in radians of Disk
         * \param[in] color diffuse R-G-B-A color of Disk
         * \return Object ID of new disk object
         * \ingroup compoundobjects
         */
        uint addDiskObject(const int2 &Ndivs, const helios::vec3 &center, const helios::vec2 &size, const helios::SphericalCoord &rotation, const helios::RGBAcolor &color);

        //! Add new Disk Compound Object
        /** Method to add a new Disk to the Context given its center, size, spherical rotation, and a texture map handle.
         * \param[in] Ndivs Number of subdivisions for triangulation in the polar (.x) and radial (.y) directions
         * \param[in] center 3D coordinates of Disk center
         * \param[in] size length of Disk semi-major and semi-minor radii
         * \param[in] rotation spherical rotation angle (elevation,azimuth) in radians of Disk
         * \param[in] texturefile path to JPEG file to be used as texture
         * \return Object ID of new disk object
         * \note Assumes a default color of black.
         * \ingroup compoundobjects
         */
        uint addDiskObject(const int2 &Ndivs, const helios::vec3 &center, const helios::vec2 &size, const helios::SphericalCoord &rotation, const char *texturefile);

        //! Add new Polymesh Compound Object
        /** Method to add a new Polymesh to the Context given a vector of UUIDs
         * \param[in] UUIDs Unique universal identifiers of primitives to be added to polymesh object
         * \return Object ID of new Polymesh
         * \ingroup compoundobjects
         */
        uint addPolymeshObject(const std::vector<uint> &UUIDs);

        //! Add a 3D cone compound object to the Context
        /** A 'cone' or 'cone frustum' or 'cylinder' compound object comprised of Triangle primitives
         * \image html doc/images/Tube.png "Sample image of a Tube compound object." width=0.1cm
         * \param[in] Ndivs Number of radial divisions of the Cone. E.g., Ndivs = 3 would be a triangular prism, Ndivs = 4 would be a rectangular prism, etc.
         * \param[in] node0 (x,y,z) position defining the base of the cone
         * \param[in] node1 (x,y,z) position defining the end of the cone
         * \param[in] radius0 Radius of the cone at the base node.
         * \param[in] radius1 Radius of the cone at the base node.
         * \return Vector of UUIDs for each sub-triangle
         * \note Ndivs must be greater than 2.
         * \ingroup compoundobjects
         */
        uint addConeObject(uint Ndivs, const vec3 &node0, const vec3 &node1, float radius0, float radius1);

        //! Add a 3D cone compound object to the Context and specify its diffuse color
        /** A 'cone' or 'cone frustum' or 'cylinder' compound object comprised of Triangle primitives
         * \param[in] Ndivs Number of radial divisions of the Cone. E.g., Ndivs = 3 would be a triangular prism, Ndivs = 4 would be a rectangular prism, etc.
         * \param[in] node0 (x,y,z) position defining the base of the cone
         * \param[in] node1 (x,y,z) position defining the end of the cone
         * \param[in] radius0 Radius of the cone at the base node.
         * \param[in] radius1 Radius of the cone at the base node.
         * \param[in] color Diffuse color of each tube segment.
         * \return Vector of UUIDs for each sub-triangle
         * \note Ndivs must be greater than 2.
         * \ingroup compoundobjects
         */
        uint addConeObject(uint Ndivs, const vec3 &node0, const vec3 &node1, float radius0, float radius1, const RGBcolor &color);

        //! Add a 3D cone compound object to the Context that is texture-mapped
        /** A 'cone' or 'cone frustum' or 'cylinder' compound object comprised of Triangle primitives
         * \param[in] Ndivs Number of radial divisions of the Cone. E.g., Ndivs = 3 would be a triangular prism, Ndivs = 4 would be a rectangular prism, etc.
         * \param[in] node0 (x,y,z) position defining the base of the cone
         * \param[in] node1 (x,y,z) position defining the end of the cone
         * \param[in] radius0 Radius of the cone at the base node.
         * \param[in] radius1 Radius of the cone at the base node.
         * \param[in] texturefile Name of image file for texture map
         * \return Vector of UUIDs for each sub-triangle
         * \note Ndivs must be greater than 2.
         * \ingroup compoundobjects
         */
        uint addConeObject(uint Ndivs, const vec3 &node0, const vec3 &node1, float radius0, float radius1, const char *texturefile);

        //! Add a spherical compound object to the Context
        /**
         * \param[in] Ndivs Number of tessellations in zenithal and azimuthal directions
         * \param[in] center (x,y,z) coordinate of sphere center
         * \param[in] radius Radius of sphere
         * \return Vector of UUIDs for each sub-triangle
         * \note Assumes a default color of green
         * \ingroup compoundobjects
         */
        std::vector<uint> addSphere(uint Ndivs, const vec3 &center, float radius);

        //! Add a spherical compound object to the Context
        /**
         * \param[in] Ndivs Number of tessellations in zenithal and azimuthal directions
         * \param[in] center (x,y,z) coordinate of sphere center
         * \param[in] radius Radius of sphere
         * \param[in] color r-g-b color of sphere
         * \return Vector of UUIDs for each sub-triangle
         * \ingroup compoundobjects
         */
        std::vector<uint> addSphere(uint Ndivs, const vec3 &center, float radius, const RGBcolor &color);

        //! Add a spherical compound object to the Context colored by texture map
        /**
         * \param[in] Ndivs Number of tessellations in zenithal and azimuthal directions
         * \param[in] center (x,y,z) coordinate of sphere center
         * \param[in] radius Radius of sphere
         * \param[in] texturefile Name of image file for texture map
         * \return Vector of UUIDs for each sub-triangle
         * \ingroup compoundobjects
         */
        std::vector<uint> addSphere(uint Ndivs, const vec3 &center, float radius, const char *texturefile);

        //! Add a patch that is subdivided into a regular grid of sub-patches (tiled)
        /**
         * \param[in] center 3D coordinates of box center
         * \param[in] size Size of the box in the x- and y-directions
         * \param[in] rotation Spherical rotation of tiled surface
         * \param[in] subdiv Number of subdivisions in x- and y-directions
         * \return Vector of UUIDs for each sub-patch
         * \note Assumes default color of green
         * \ingroup compoundobjects
         */
        std::vector<uint> addTile(const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const int2 &subdiv);

        //! Add a patch that is subdivided into a regular grid of sub-patches (tiled)
        /**
         * \param[in] center 3D coordinates of box center
         * \param[in] size Size of the box in the x- and y-directions
         * \param[in] rotation Spherical rotation of tiled surface
         * \param[in] subdiv Number of subdivisions in x- and y-directions
         * \param[in] color r-g-b color of tiled surface
         * \return Vector of UUIDs for each sub-patch
         * \ingroup compoundobjects
         */
        std::vector<uint> addTile(const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const int2 &subdiv, const RGBcolor &color);

        //! Add a patch that is subdivided into a regular grid of sub-patches (tiled)
        /**
         * \param[in] center 3D coordinates of box center
         * \param[in] size Size of the box in the x- and y-directions
         * \param[in] rotation Spherical rotation of tiled surface
         * \param[in] subdiv Number of subdivisions in x- and y-directions
         * \param[in] texturefile Name of image file for texture map
         * \return Vector of UUIDs for each sub-patch
         * \ingroup compoundobjects
         */
        std::vector<uint> addTile(const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const int2 &subdiv, const char *texturefile);

        //! Add a patch that is subdivided into a regular grid of sub-patches (tiled texture)
        /**
         * \param[in] center 3D coordinates of box center
         * \param[in] size Size of the box in the x- and y-directions
         * \param[in] rotation Spherical rotation of tiled surface
         * \param[in] subdiv Number of subdivisions in x- and y-directions
         * \param[in] texturefile Name of image file for texture map
         * \param[in] texture_repeat Number of times to repeat the texture image in the x- and y-directions
         * \return Vector of UUIDs for each sub-patch
         * \ingroup compoundobjects
         */
        std::vector<uint> addTile(const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const int2 &subdiv, const char *texturefile, const int2 &texture_repeat);

        //! Add a 3D tube compound object to the Context
        /** A 'tube' or 'snake' compound object comprised of Triangle primitives
         * \image html doc/images/Tube.png "Sample image of a Tube compound object." width=0.1cm
         * \param[in] Ndivs Number of radial divisions of the Tube. E.g., Ndivs = 3 would be a triangular prism, Ndivs = 4 would be a rectangular prism, etc.
         * \param[in] nodes Vector of (x,y,z) positions defining Tube segments.
         * \param[in] radius Radius of the tube at each node position.
         * \return Vector of UUIDs for each sub-triangle
         * \note Ndivs must be greater than 2.
         * \ingroup compoundobjects
         */
        std::vector<uint> addTube(uint Ndivs, const std::vector<vec3> &nodes, const std::vector<float> &radius);

        //! Add a 3D tube compound object to the Context and specify its diffuse color
        /** A 'tube' or 'snake' compound object comprised of Triangle primitives
         * \param[in] radial_subdivisions Number of radial divisions of the Tube. E.g., Ndivs = 3 would be a triangular prism, Ndivs = 4 would be a rectangular prism, etc.
         * \param[in] nodes Vector of (x,y,z) positions defining Tube segments.
         * \param[in] radius Radius of the tube at each node position.
         * \param[in] color Diffuse color of each tube segment.
         * \return Vector of UUIDs for each sub-triangle
         * \note Ndivs must be greater than 2.
         * \ingroup compoundobjects
         */
        std::vector<uint> addTube(uint radial_subdivisions, const std::vector<vec3> &nodes, const std::vector<float> &radius, const std::vector<RGBcolor> &color);

        //! Add a 3D tube compound object to the Context that is texture-mapped
        /** A 'tube' or 'snake' compound object comprised of Triangle primitives
         * \param[in] radial_subdivisions Number of radial divisions of the Tube. E.g., Ndivs = 3 would be a triangular prism, Ndivs = 4 would be a rectangular prism, etc.
         * \param[in] nodes Vector of (x,y,z) positions defining Tube segments.
         * \param[in] radius Radius of the tube at each node position.
         * \param[in] texturefile Name of image file for texture map
         * \return Vector of UUIDs for each sub-triangle
         * \note Ndivs must be greater than 2.
         * \ingroup compoundobjects
         */
        std::vector<uint> addTube(uint radial_subdivisions, const std::vector<vec3> &nodes, const std::vector<float> &radius, const char *texturefile);

        //! Add a rectangular prism tessellated with Patch primitives
        /**
         * \param[in] center 3D coordinates of box center
         * \param[in] size Size of the box in the x-, y-, and z-directions
         * \param[in] subdiv Number of subdivisions in x-, y-, and z-directions
         * \return Vector of UUIDs for each sub-patch
         * \note Assumes default color of green
         * \note This version of addBox assumes that all surface normal vectors point away from the box
         * \ingroup compoundobjects
         */
        std::vector<uint> addBox(const vec3 &center, const vec3 &size, const int3 &subdiv);

        //! Add a rectangular prism tessellated with Patch primitives
        /**
         * \param[in] center 3D coordinates of box center
         * \param[in] size Size of the box in the x-, y-, and z-directions
         * \param[in] subdiv Number of subdivisions in x-, y-, and z-directions
         * \param[in] color r-g-b color of box
         * \return Vector of UUIDs for each sub-patch
         * \note This version of addBox assumes that all surface normal vectors point away from the box
         * \ingroup compoundobjects
         */
        std::vector<uint> addBox(const vec3 &center, const vec3 &size, const int3 &subdiv, const RGBcolor &color);

        //! Add a rectangular prism tessellated with Patch primitives
        /**
         * \param[in] center 3D coordinates of box center
         * \param[in] size Size of the box in the x-, y-, and z-directions
         * \param[in] subdiv Number of subdivisions in x-, y-, and z-directions
         * \param[in] texturefile Name of image file for texture map
         * \return Vector of UUIDs for each sub-patch
         * \note This version of addBox assumes that all surface normal vectors point away from the box
         * \ingroup compoundobjects
         */
        std::vector<uint> addBox(const vec3 &center, const vec3 &size, const int3 &subdiv, const char *texturefile);

        //! Add a rectangular prism tessellated with Patch primitives
        /**
         * \param[in] center 3D coordinates of box center
         * \param[in] size Size of the box in the x-, y-, and z-directions
         * \param[in] subdiv Number of subdivisions in x-, y-, and z-directions
         * \param[in] color r-g-b color of box
         * \param[in] reverse_normals Flip all surface normals so that patch normals point inside the box
         * \return Vector of UUIDs for each sub-patch
         * \note This version of addBox assumes that all surface normal vectors point away from the box
         * \ingroup compoundobjects
         */
        std::vector<uint> addBox(const vec3 &center, const vec3 &size, const int3 &subdiv, const RGBcolor &color, bool reverse_normals);

        //! Add a rectangular prism tessellated with Patch primitives
        /**
         * \param[in] center 3D coordinates of box center
         * \param[in] size Size of the box in the x-, y-, and z-directions
         * \param[in] subdiv Number of subdivisions in x-, y-, and z-directions
         * \param[in] texturefile Name of image file for texture map
         * \param[in] reverse_normals Flip all surface normals so that patch normals point inside the box
         * \return Vector of UUIDs for each sub-patch
         * \note This version of addBox assumes that all surface normal vectors point away from the box
         * \ingroup compoundobjects
         */
        std::vector<uint> addBox(const vec3 &center, const vec3 &size, const int3 &subdiv, const char *texturefile, bool reverse_normals);

        //! Add new Disk geometric primitive to the Context given its center, and size.
        /**
         * \param[in] Ndivs Number to triangles used to form disk
         * \param[in] center 3D coordinates of Disk center
         * \param[in] size length of Disk semi-major and semi-minor radii
         * \return Vector of UUIDs for each sub-triangle
         * \note Assumes that disk is horizontal.
         * \note Assumes a default color of black.
         * \ingroup compoundobjects
         */
        std::vector<uint> addDisk(uint Ndivs, const helios::vec3 &center, const helios::vec2 &size);

        //! Add new Disk geometric primitive
        /** Method to add a new Disk to the Context given its center, size, and spherical rotation.
         * \param[in] Ndivs Number to triangles used to form disk
         * \param[in] center 3D coordinates of Disk center
         * \param[in] size length of Disk semi-major and semi-minor radii
         * \param[in] rotation spherical rotation angle (elevation,azimuth) in radians of Disk
         * \return Vector of UUIDs for each sub-triangle
         * \note Assumes a default color of black.
         * \ingroup compoundobjects
         */
        std::vector<uint> addDisk(uint Ndivs, const helios::vec3 &center, const helios::vec2 &size, const helios::SphericalCoord &rotation);

        //! Add new Disk geometric primitive
        /** Method to add a new Disk to the Context given its center, size, spherical rotation, and diffuse RGBcolor.
         * \param[in] Ndivs Number to triangles used to form disk
         * \param[in] center 3D coordinates of Disk center
         * \param[in] size length of Disk semi-major and semi-minor radii
         * \param[in] rotation spherical rotation angle (elevation,azimuth) in radians of Disk
         * \param[in] color diffuse R-G-B color of Disk
         * \return Vector of UUIDs for each sub-triangle
         * \ingroup compoundobjects
         */
        std::vector<uint> addDisk(uint Ndivs, const helios::vec3 &center, const helios::vec2 &size, const helios::SphericalCoord &rotation, const helios::RGBcolor &color);

        //! Add new Disk geometric primitive
        /** Method to add a new Disk to the Context given its center, size, spherical rotation, and diffuse RGBAcolor.
         * \param[in] Ndivs Number to triangles used to form disk
         * \param[in] center 3D coordinates of Disk center
         * \param[in] size length of Disk semi-major and semi-minor radii
         * \param[in] rotation spherical rotation angle (elevation,azimuth) in radians of Disk
         * \param[in] color diffuse R-G-B-A color of Disk
         * \return Vector of UUIDs for each sub-triangle
         * \ingroup compoundobjects
         */
        std::vector<uint> addDisk(uint Ndivs, const helios::vec3 &center, const helios::vec2 &size, const helios::SphericalCoord &rotation, const helios::RGBAcolor &color);

        //! Add new Disk geometric primitive
        /** Method to add a new Disk to the Context given its center, size, spherical rotation, and a texture map handle.
         * \param[in] Ndivs Number to triangles used to form disk
         * \param[in] center 3D coordinates of Disk center
         * \param[in] size length of Disk semi-major and semi-minor radii
         * \param[in] rotation spherical rotation angle (elevation,azimuth) in radians of Disk
         * \param[in] texture_file path to JPEG file to be used as texture
         * \return Vector of UUIDs for each sub-triangle
         * \note Assumes a default color of black.
         * \ingroup compoundobjects
         */
        std::vector<uint> addDisk(uint Ndivs, const helios::vec3 &center, const helios::vec2 &size, const helios::SphericalCoord &rotation, const char *texture_file);

        //! Add new Disk geometric primitive
        /** Method to add a new Disk to the Context given its center, size, spherical rotation, and diffuse RGBcolor.
         * \param[in] Ndivs Number of subdivisions for triangulation in the polar (.x) and radial (.y) directions
         * \param[in] center 3D coordinates of Disk center
         * \param[in] size length of Disk semi-major and semi-minor radii
         * \param[in] rotation spherical rotation angle (elevation,azimuth) in radians of Disk
         * \param[in] color diffuse R-G-B color of Disk
         * \return Vector of UUIDs for each sub-triangle
         * \ingroup compoundobjects
         */
        std::vector<uint> addDisk(const int2 &Ndivs, const helios::vec3 &center, const helios::vec2 &size, const helios::SphericalCoord &rotation, const helios::RGBcolor &color);

        //! Add new Disk geometric primitive
        /** Method to add a new Disk to the Context given its center, size, spherical rotation, and diffuse RGBAcolor.
         * \param[in] Ndivs Number of subdivisions for triangulation in the polar (.x) and radial (.y) directions
         * \param[in] center 3D coordinates of Disk center
         * \param[in] size length of Disk semi-major and semi-minor radii
         * \param[in] rotation spherical rotation angle (elevation,azimuth) in radians of Disk
         * \param[in] color diffuse R-G-B-A color of Disk
         * \return Vector of UUIDs for each sub-triangle
         * \ingroup compoundobjects
         */
        std::vector<uint> addDisk(const int2 &Ndivs, const helios::vec3 &center, const helios::vec2 &size, const helios::SphericalCoord &rotation, const helios::RGBAcolor &color);

        //! Add new Disk geometric primitive
        /** Method to add a new Disk to the Context given its center, size, spherical rotation, and a texture map handle.
         * \param[in] Ndivs Number of subdivisions for triangulation in the polar (.x) and radial (.y) directions
         * \param[in] center 3D coordinates of Disk center
         * \param[in] size length of Disk semi-major and semi-minor radii
         * \param[in] rotation spherical rotation angle (elevation,azimuth) in radians of Disk
         * \param[in] texturefile path to JPEG file to be used as texture
         * \return Vector of UUIDs for each sub-triangle
         * \note Assumes a default color of black.
         * \ingroup compoundobjects
         */
        std::vector<uint> addDisk(const int2 &Ndivs, const helios::vec3 &center, const helios::vec2 &size, const helios::SphericalCoord &rotation, const char *texturefile);

        //! Add a 3D cone to the Context
        /** A 'cone' or 'cone frustum' or 'cylinder' compound object comprised of Triangle primitives
         * \image html doc/images/Tube.png "Sample image of a Tube compound object." width=0.1cm
         * \param[in] Ndivs Number of radial divisions of the Cone. E.g., Ndivs = 3 would be a triangular prism, Ndivs = 4 would be a rectangular prism, etc.
         * \param[in] node0 (x,y,z) position defining the base of the cone
         * \param[in] node1 (x,y,z) position defining the end of the cone
         * \param[in] radius0 Radius of the cone at the base node.
         * \param[in] radius1 Radius of the cone at the base node.
         * \note Ndivs must be greater than 2.
         * \ingroup compoundobjects
         */
        std::vector<uint> addCone(uint Ndivs, const vec3 &node0, const vec3 &node1, float radius0, float radius1);

        //! Add a 3D cone to the Context and specify its diffuse color
        /** A 'cone' or 'cone frustum' or 'cylinder' compound object comprised of Triangle primitives
         * \param[in] Ndivs Number of radial divisions of the Cone. E.g., Ndivs = 3 would be a triangular prism, Ndivs = 4 would be a rectangular prism, etc.
         * \param[in] node0 (x,y,z) position defining the base of the cone
         * \param[in] node1 (x,y,z) position defining the end of the cone
         * \param[in] radius0 Radius of the cone at the base node.
         * \param[in] radius1 Radius of the cone at the base node.
         * \param[in] color Diffuse color of the cone.
         * \note Ndivs must be greater than 2.
         * \ingroup compoundobjects
         */
        std::vector<uint> addCone(uint Ndivs, const vec3 &node0, const vec3 &node1, float radius0, float radius1, RGBcolor &color);

        //! Add a 3D cone to the Context that is texture-mapped
        /** A 'cone' or 'cone frustum' or 'cylinder' compound object comprised of Triangle primitives
         * \param[in] Ndivs Number of radial divisions of the Cone. E.g., Ndivs = 3 would be a triangular prism, Ndivs = 4 would be a rectangular prism, etc.
         * \param[in] node0 (x,y,z) position defining the base of the cone
         * \param[in] node1 (x,y,z) position defining the end of the cone
         * \param[in] radius0 Radius of the cone at the base node.
         * \param[in] radius1 Radius of the cone at the base node.
         * \param[in] texturefile Name of image file for texture map
         * \note Ndivs must be greater than 2.
         * \ingroup compoundobjects
         */
        std::vector<uint> addCone(uint Ndivs, const vec3 &node0, const vec3 &node1, float radius0, float radius1, const char *texturefile);

        //! Add a data point to timeseries of data
        /**
         * \param[in] label Name of timeseries variable (e.g., temperature)
         * \param[in] value Value of timeseries data point
         * \param[in] date Date vector corresponding to the time of 'value' (see \ref helios::Date "Date")
         * \param[in] time Time vector corresponding to the time of 'value' (see \ref helios::Time "Time")
         * \ingroup timeseries
         */
        void addTimeseriesData(const char *label, float value, const Date &date, const Time &time);

        //! Update the value of an existing timeseries data point
        /**
         * \param[in] label Name of timeseries variable (e.g., temperature)
         * \param[in] date Date vector of the point to update (must match an existing entry exactly, see \ref helios::Date "Date")
         * \param[in] time Time vector of the point to update (must match an existing entry exactly, see \ref helios::Time "Time")
         * \param[in] new_value Replacement value for the specified timeseries data point
         * \note Throws a runtime error if 'label' does not exist or if no point with the exact (date, time) is found. To append a new point, use \ref addTimeseriesData() instead.
         * \ingroup timeseries
         */
        void updateTimeseriesData(const char *label, const Date &date, const Time &time, float new_value);

        //! Set the Context date and time by providing the index of a timeseries data point
        /**
         * \param[in] label Name of timeseries variable (e.g., temperature)
         * \param[in] index Index of timeseries data point. The index starts at 0 for the earliest data point, and moves chronologically in time.
         * \ingroup timeseries
         */
        void setCurrentTimeseriesPoint(const char *label, uint index);

        //! Get a timeseries data point by specifying a date and time vector.
        /**This method interpolates the timeseries data to provide a value at exactly 'date' and 'time'.  Thus, 'date' and 'time' must be between the first and last timeseries values.
         * \param[in] label Name of timeseries variable (e.g., temperature)
         * \param[in] date Date vector corresponding to the time of 'value' (see \ref helios::Date "Date")
         * \param[in] time Time vector corresponding to the time of 'value' (see \ref helios::Time "Time")
         * \return Value of timeseries data point
         * \ingroup timeseries
         */
        float queryTimeseriesData(const char *label, const Date &date, const Time &time) const;

        //! Get a timeseries data point at the time currently set in the Context
        /**
         * \param[in] label Name of timeseries variable (e.g., temperature)
         * \return Value of timeseries data point
         * \ingroup timeseries
         */
        float queryTimeseriesData(const char *label) const;

        //! Get a timeseries data point by index in the timeseries
        /**This method returns timeseries data by index, and is typically used when looping over all data in the timeseries.  See \ref getTimeseriesLength() to get the total length of the timeseries data.
         * \param[in] label Name of timeseries variable (e.g., temperature)
         * \param[in] index Index of timeseries data point. The index starts at 0 for the earliest data point, and moves chronologically in time.
         * \return Value of timeseries data point
         * \ingroup timeseries
         */
        float queryTimeseriesData(const char *label, uint index) const;

        //! Get the time associated with a timeseries data point
        /**
         * \param[in] label Name of timeseries variable (e.g., temperature)
         * \param[in] index Index of timeseries data point. The index starts at 0 for the earliest data point, and moves chronologically in time.
         * \return Time of timeseries data point
         * \ingroup timeseries
         */
        Time queryTimeseriesTime(const char *label, uint index) const;

        //! Get the date associated with a timeseries data point
        /**
         * \param[in] label Name of timeseries variable (e.g., temperature)
         * \param[in] index Index of timeseries data point. The index starts at 0 for the earliest data point, and moves chronologically in time.
         * \return Date of timeseries data point
         * \ingroup timeseries
         */
        Date queryTimeseriesDate(const char *label, uint index) const;

        //! Get the length of timeseries data
        /**
         * \param[in] label Name of timeseries variable (e.g., temperature)
         * \ingroup timeseries
         */
        uint getTimeseriesLength(const char *label) const;

        //! Query whether a timeseries variable exists
        /**
         * \param[in] label Name of timeseries variable (e.g., temperature)
         * \ingroup timeseries
         */
        bool doesTimeseriesVariableExist(const char *label) const;

        //! List all existing timeseries variables
        [[nodiscard]] std::vector<std::string> listTimeseriesVariables() const;

        //! Clear all timeseries data
        /** Removes all timeseries variables and their associated date/time values. */
        void clearTimeseriesData();

        //! Delete an entire timeseries variable and all of its data points
        /**
         * \param[in] label Name of the timeseries variable to delete.
         * \note If the variable does not exist, a non-fatal warning is issued to stderr and the call is otherwise a no-op.
         * \ingroup timeseries
         */
        void deleteTimeseriesVariable(const char *label);

        //! Delete a single timeseries data point at the specified date and time for a given variable
        /**
         * \param[in] label Name of the timeseries variable.
         * \param[in] date Calendar date of the data point to delete.
         * \param[in] time Time of day of the data point to delete.
         * \note If the variable does not exist or no data point exists at the exact (date, time), a non-fatal warning is issued to stderr and the call is otherwise a no-op. Matching uses the same floating-point date/time encoding as \ref addTimeseriesData() and \ref updateTimeseriesData().
         * \ingroup timeseries
         */
        void deleteTimeseriesDataPoint(const char *label, const Date &date, const Time &time);

        //! Delete the timeseries data point at the specified date and time across all timeseries variables
        /**
         * \param[in] date Calendar date of the data point to delete.
         * \param[in] time Time of day of the data point to delete.
         * \note For each existing timeseries variable, any data point whose (date, time) matches is removed. Variables that have no matching point are left unchanged. If no variable contains a matching point, a non-fatal warning is issued to stderr.
         * \ingroup timeseries
         */
        void deleteTimeseriesDataPoint(const Date &date, const Time &time);

        //! Load tabular weather data from text file into timeseries
        /**
         * \param[in] data_file Path to the text file containing the tabular weather data.
         * \param[in] column_labels Vector of strings indicating which columns to extract. Special keywords:
         *   - "year", "DOY"/"Jul": Specify date via year + day-of-year columns.
         *   - "date": Date string column (requires date_string_format).
         *   - "datetime": Combined date+time column (e.g., ISO-8601). Cannot be used with "date" or "hour".
         *   - "hour": Integer hour column (supports 13 or 1300 formats; three or more digits are read as HHMM, so 0015 is 00:15).
         *   - "time": Time string column (auto-detects HH, HH:MM, or HH:MM:SS).
         *   - "minute", "second": Optional sub-hour precision with "hour" column.
         *   - Any other non-empty label: treated as a data variable.
         * \param[in] delimiter Character or string that separates values in each row.
         * \param[in] date_string_format [optional] Format of date strings. Supported formats:
         *   - Date-only (for "date" column): "YYYYMMDD", "DDMMYYYY", "MMDDYYYY", "YYYYDDMM"
         *     (also accepts delimiter-style synonyms: "YYYY-MM-DD", "DD/MM/YYYY", "MM-DD-YYYY", etc.)
         *     Compact 8-digit dates without delimiters (e.g., "20260203") are auto-detected.
         *   - Combined datetime (for "datetime" column):
         *     "ISO8601" — e.g., "2026-02-03T10:00:00Z" or "2026-02-03T02:00:00-08:00"
         *     "YYYYMMDDHH" — compact 10-digit, e.g., "2026020310"
         *     "YYYYMMDDHHMM" — compact 12-digit, e.g., "202602031000"
         *     "YYYY-MM-DD HH:MM", "YYYY-MM-DD HH:MM:SS" — space-separated date and time
         *     "DD/MM/YYYY HH:MM", "MM/DD/YYYY HH:MM" — with various date orderings
         *   For ISO-8601 with timezone offsets, the local time is used and the Context UTC_offset is set.
         *   Default: "YYYYMMDD".
         * \param[in] headerlines [optional] Number of lines to skip at the beginning. Default: 0.
         */
        void loadTabularTimeseriesData(const std::string &data_file, const std::vector<std::string> &column_labels, const std::string &delimiter, const std::string &date_string_format = "YYYYMMDD", uint headerlines = 0);

        //! Get a box that bounds all primitives in the domain
        /**
         * \param[out] xbounds Domain bounds in x-direction (xbounds.x=min bound, xbounds.y=max bound)
         * \param[out] ybounds Domain bounds in x-direction (ybounds.x=min bound, ybounds.y=max bound)
         * \param[out] zbounds Domain bounds in x-direction (zbounds.x=min bound, zbounds.y=max bound)
         */
        void getDomainBoundingBox(helios::vec2 &xbounds, helios::vec2 &ybounds, helios::vec2 &zbounds) const;

        //! Get a box that bounds a subset of primitives
        /** *
         * \param[in] UUIDs Subset of primitive UUIDs for bounding box calculation.
         * \param[out] xbounds Domain bounds in x-direction (xbounds.x=min bound, xbounds.y=max bound)
         * \param[out] ybounds Domain bounds in x-direction (ybounds.x=min bound, ybounds.y=max bound)
         * \param[out] zbounds Domain bounds in x-direction (zbounds.x=min bound, zbounds.y=max bound)
         */
        void getDomainBoundingBox(const std::vector<uint> &UUIDs, helios::vec2 &xbounds, helios::vec2 &ybounds, helios::vec2 &zbounds) const;

        //! Get the center and radius of a sphere that bounds all primitives in the domain
        /**
         * \param[out] center Center of domain bounding sphere.
         * \param[out] radius Radius of domain bounding sphere.
         */
        void getDomainBoundingSphere(helios::vec3 &center, float &radius) const;

        //! Get the center and radius of a sphere that bounds a subset of primitives
        /**
         * \param[in] UUIDs Subset of primitive UUIDs for bounding sphere calculation.
         * \param[out] center Center of primitive bounding sphere.
         * \param[out] radius Radius of primitive bounding sphere.
         */
        void getDomainBoundingSphere(const std::vector<uint> &UUIDs, helios::vec3 &center, float &radius) const;

        //! Crop the domain in the x-direction such that all primitives lie within some specified x interval.
        /**
         * \param[in] xbounds Minimum (xbounds.x) and maximum (xbounds.y) extent of cropped domain in x-direction.
         */
        void cropDomainX(const vec2 &xbounds);

        //! Crop the domain in the y-direction such that all primitives lie within some specified y interval.
        /**
         * \param[in] ybounds Minimum (ybounds.x) and maximum (ybounds.y) extent of cropped domain in y-direction.
         */
        void cropDomainY(const vec2 &ybounds);

        //! Crop the domain in the z-direction such that all primitives lie within some specified z interval.
        /**
         * \param[in] zbounds Minimum (zbounds.x) and maximum (zbounds.y) extent of cropped domain in z-direction.
         */
        void cropDomainZ(const vec2 &zbounds);

        //! Crop specified UUIDs such that they lie within some specified axis-aligned box
        /**
         * \param[inout] UUIDs vector of UUIDs to crop
         * \param[in] xbounds Minimum (xbounds.x) and maximum (xbounds.y) extent of cropped domain in x-direction.
         * \param[in] ybounds Minimum (ybounds.x) and maximum (ybounds.y) extent of cropped domain in y-direction.
         * \param[in] zbounds Minimum (zbounds.x) and maximum (zbounds.y) extent of cropped domain in z-direction.
         */
        void cropDomain(std::vector<uint> &UUIDs, const vec2 &xbounds, const vec2 &ybounds, const vec2 &zbounds);

        //! Crop the domain such that all primitives lie within some specified axis-aligned box
        /**
         * \param[in] xbounds Minimum (xbounds.x) and maximum (xbounds.y) extent of cropped domain in x-direction.
         * \param[in] ybounds Minimum (ybounds.x) and maximum (ybounds.y) extent of cropped domain in y-direction.
         * \param[in] zbounds Minimum (zbounds.x) and maximum (zbounds.y) extent of cropped domain in z-direction.
         */
        void cropDomain(const vec2 &xbounds, const vec2 &ybounds, const vec2 &zbounds);

        //! Overwrite primitive color based on a pseudocolor mapping of primitive data values
        /**
         * \param[in] UUIDs Primitives to apply psudocolor mapping
         * \param[in] primitive_data Label of primitive data for mapping
         * \param[in] colormap Label of a Helios colormap (see \ref Context::generateColormap(const std::string &, uint) for valid names)
         * \param[in] Ncolors Number of discrete colors in color mapping
         */
        void colorPrimitiveByDataPseudocolor(const std::vector<uint> &UUIDs, const std::string &primitive_data, const std::string &colormap, uint Ncolors);

        //! Overwrite primitive color based on a pseudocolor mapping of primitive data values. Clamp to specified data range.
        /**
         * \param[in] UUIDs Primitives to apply psudocolor mapping
         * \param[in] primitive_data Label of primitive data for mapping
         * \param[in] colormap Label of a Helios colormap (see \ref Context::generateColormap(const std::string &, uint) for valid names)
         * \param[in] Ncolors Number of discrete colors in color mapping
         * \param[in] data_min Minimum data value to clip colormap
         * \param[in] data_max Maximum data value to clip colormap
         */
        void colorPrimitiveByDataPseudocolor(const std::vector<uint> &UUIDs, const std::string &primitive_data, const std::string &colormap, uint Ncolors, float data_min, float data_max);

        //! Load inputs specified in an XML file.
        /**
         * \param[in] filename name of XML file.
         * \param[in] quiet [optional] If set to true, command line output will be disabled. Optional argument - default value is false.
         * \return Vector of UUIDs for each primitive loaded from the XML file
         * \note This method is based on the pugi xml parser.  See <a href="www.pugixml.org">pugixml.org</a>
         */
        std::vector<uint> loadXML(const char *filename, bool quiet = false);

        //! Get names of XML files that are currently loaded
        /**
         * \return Vector of XML files.
         */
        [[nodiscard]] std::vector<std::string> getLoadedXMLFiles();

        //! Scan a Helios XML file to check if a tag exists
        /**
         * \param[in] filename name of XML file, resolved with helios::resolveFilePath().
         * \param[in] tag Tag to search for in XML file.
         * \param[in] label [optional] Label to search for within the tag.
         * \return True if tag exists in XML file, false otherwise.
         */
        static bool scanXMLForTag(const std::string &filename, const std::string &tag, const std::string &label = "");

        //! Write Context geometry and data to XML file for all UUIDs in the context
        /**
         * \param[in] filename name of XML file.
         * \param[in] quiet [optional] output messages are disabled if quiet is set to 'true' (default is quiet='false')
         * \note Every material added with addMaterial() is written, including one that no primitive uses yet.
         */
        void writeXML(const char *filename, bool quiet = false) const;

        //! Write Context geometry and data to XML file for a subset of UUIDs in the context
        /**
         * \param[in] filename name of XML file.
         * \param[in] UUIDs Universal unique identifiers of primitives that should be written to XML file.
         * \param[in] quiet [optional] output messages are disabled if quiet is set to 'true' (default is quiet='false').
         * \note Only the materials used by the primitives being written are included.
         */
        void writeXML(const char *filename, const std::vector<uint> &UUIDs, bool quiet = false) const;

        //! Write Context geometry and data to XML file for a subset of compound object IDs in the context
        /**
         * \param[in] filename name of XML file.
         * \param[in] UUIDs Identifiers for compound objects that should be written to XML file.
         * \param[in] quiet [optional] output messages are disabled if quiet is set to 'true' (default is quiet='false').
         */
        void writeXML_byobject(const char *filename, const std::vector<uint> &UUIDs, bool quiet = false) const;

        //! Write primitive data to an ASCII text file for all primitives in the Context
        /**
         * \param[in] filename Path to file that will be written.
         * \param[in] column_format Vector of strings with primitive data labels - the order of the text file columns will be determined by the order of the labels in the vector. The label "UUID" writes the primitive UUID. If primitive data does not exist for a primitive, or is not a scalar type (int, uint, float, double, or string), 0 is written in its place and a single warning is printed for the call.
         * \param[in] print_header [optional] Flag specifying whether to print the name of the primitive data in the column header.
         * \note An error is raised if the file cannot be opened for writing.
         */
        void writePrimitiveData(const std::string &filename, const std::vector<std::string> &column_format, bool print_header = false) const;

        //! Write primitive data to an ASCII text file for selected primitives in the Context
        /**
         * \param[in] filename Path to file that will be written.
         * \param[in] column_format Vector of strings with primitive data labels - the order of the text file columns will be determined by the order of the labels in the vector. The label "UUID" writes the primitive UUID. If primitive data does not exist for a primitive, or is not a scalar type (int, uint, float, double, or string), 0 is written in its place and a single warning is printed for the call.
         * \param[in] UUIDs Unique universal identifiers for primitives to include when writing data to file.
         * \param[in] print_header [optional] Flag specifying whether to print the name of the primitive data in the column header.
         * \note An error is raised if the file cannot be opened for writing.
         */
        void writePrimitiveData(const std::string &filename, const std::vector<std::string> &column_format, const std::vector<uint> &UUIDs, bool print_header = false) const;

        //! Load geometry contained in a Stanford polygon file (.ply). Model will be placed at the origin with no scaling or rotation applied.
        /**
         * \param[in] filename name of ply file.
         * \param[in] silent [optional] If set to true, output messaged will be disabled.
         * \return Vector of UUIDs for each primitive generated from the PLY model
         * \note Assumes default color of blue if no colors are specified in the .ply file
         */
        std::vector<uint> loadPLY(const char *filename, bool silent = false);

        //! Load geometry contained in a Stanford polygon file (.ply)
        /**
         * \param[in] filename name of ply file.
         * \param[in] origin (x,y,z) coordinate of PLY object origin (i.e., coordinate shift)
         * \param[in] height Scaling factor to be applied to give model an overall height of "height" (setting height=0 applies no scaling)
         * \param[in] upaxis [optional] Axis defining upward direction used in the PLY file ("XUP", "YUP", or "ZUP"). Default is "YUP".
         * \param[in] silent [optional] If set to true, output messaged will be disabled.
         * \return Vector of UUIDs for each primitive generated from the PLY model
         * \note Assumes default color of blue if no colors are specified in the .ply file
         */
        std::vector<uint> loadPLY(const char *filename, const vec3 &origin, float height, const std::string &upaxis = "YUP", bool silent = false);

        //! Load geometry contained in a Stanford polygon file (.ply)
        /**
         * \param[in] filename name of ply file.
         * \param[in] origin (x,y,z) coordinate of PLY object origin (i.e., coordinate shift).
         * \param[in] height Scaling factor to be applied to give model an overall height of "height" (setting height=0 applies no scaling)
         * \param[in] rotation Spherical rotation of PLY object about origin
         * \param[in] upaxis [optional] Axis defining upward direction used in the PLY file ("XUP", "YUP", or "ZUP"). Default is "YUP".
         * \param[in] silent [optional] If set to true, output messaged will be disabled
         * \return Vector of UUIDs for each primitive generated from the PLY model
         * \note Assumes default color of blue if no colors are specified in the .ply file
         */
        std::vector<uint> loadPLY(const char *filename, const vec3 &origin, float height, const SphericalCoord &rotation, const std::string &upaxis = "YUP", bool silent = false);

        //! Load geometry contained in a Stanford polygon file (.ply)
        /**
         * \param[in] filename name of ply file.
         * \param[in] origin (x,y,z) coordinate of PLY object origin (i.e., coordinate shift)
         * \param[in] height Scaling factor to be applied to give model an overall height of "height" (setting height=0 applies no scaling)
         * \param[in] default_color Color to be used if no r-g-b color values are given for PLY nodes
         * \param[in] upaxis [optional] Axis defining upward direction used in the PLY file ("XUP", "YUP", or "ZUP"). Default is "YUP".
         * \param[in] silent [optional] If set to true, output messaged will be disabled
         * \return Vector of UUIDs for each primitive generated from the PLY model
         */
        std::vector<uint> loadPLY(const char *filename, const vec3 &origin, float height, const RGBcolor &default_color, const std::string &upaxis = "YUP", bool silent = false);

        //! Load geometry contained in a Stanford polygon file (.ply)
        /**
         * \param[in] filename name of ply file.
         * \param[in] origin (x,y,z) coordinate of PLY object origin (i.e., coordinate shift)
         * \param[in] height Scaling factor to be applied to give model an overall height of "height" (setting height=0 applies no scaling)
         * \param[in] rotation Spherical rotation of PLY object about origin
         * \param[in] default_color Color to be used if no r-g-b color values are given for PLY nodes
         * \param[in] upaxis [optional] Axis defining upward direction used in the PLY file ("XUP", "YUP", or "ZUP"). Default is "YUP".
         * \param[in] silent [optional] If set to true, output messaged will be disabled
         * \return Vector of UUIDs for each primitive generated from the PLY model
         */
        std::vector<uint> loadPLY(const char *filename, const vec3 &origin, float height, const SphericalCoord &rotation, const RGBcolor &default_color, const std::string &upaxis = "YUP", bool silent = false);

        //! Write geometry in the Context to a Stanford polygon file (.ply)
        /**
         * \param[in] filename name of ply file
         */
        void writePLY(const char *filename) const;

        //! Write a subset of geometry in the Context to a Stanford polygon file (.ply)
        /**
         * \param[in] filename name of ply file
         * \param[in] UUIDs Vector of UUIDs for which geometry should be written
         */
        void writePLY(const char *filename, const std::vector<uint> &UUIDs) const;

        //! Load geometry contained in a Wavefront OBJ file (.obj). Model will be placed at the origin without any scaling or rotation applied.
        /**
         * \param[in] filename name of OBJ file
         * \param[in] silent [optional] If set to true, output messaged will be disabled
         */
        std::vector<uint> loadOBJ(const char *filename, bool silent = false);

        //! Load geometry contained in a Wavefront OBJ file (.obj)
        /**
         * \param[in] filename name of OBJ file
         * \param[in] origin (x,y,z) coordinate of PLY object origin (i.e., coordinate shift)
         * \param[in] height A z-scaling factor is applied to make the model 'height' tall. If height=0, no scaling is applied
         * \param[in] rotation Spherical rotation of PLY object about origin
         * \param[in] default_color Color to be used if no r-g-b color values are given for PLY nodes
         * \param[in] silent [optional] If set to true, output messaged will be disabled
         * \return Vector of UUIDs for each primitive generated from the OBJ model
         */
        std::vector<uint> loadOBJ(const char *filename, const vec3 &origin, float height, const SphericalCoord &rotation, const RGBcolor &default_color, bool silent = false);

        //! Load geometry contained in a Wavefront OBJ file (.obj)
        /**
         * \param[in] filename name of OBJ file
         * \param[in] origin (x,y,z) coordinate of PLY object origin (i.e., coordinate shift)
         * \param[in] height A z-scaling factor is applied to make the model 'height' tall. If height=0, no scaling is applied
         * \param[in] rotation Spherical rotation of PLY object about origin
         * \param[in] default_color Color to be used if no r-g-b color values are given for PLY nodes
         * \param[in] upaxis Direction of "up" vector used when creating OBJ file (one of "XUP", "YUP", or "ZUP" - "ZUP" is default).
         * \param[in] silent [optional] If set to true, output messaged will be disabled
         * \return Vector of UUIDs for each primitive generated from the PLY model
         */
        std::vector<uint> loadOBJ(const char *filename, const vec3 &origin, float height, const SphericalCoord &rotation, const RGBcolor &default_color, const char *upaxis, bool silent = false);


        //! Load geometry contained in a Wavefront OBJ file (.obj)
        /**
         * \param[in] filename name of OBJ file
         * \param[in] origin (x,y,z) coordinate of PLY object origin (i.e., coordinate shift)
         * \param[in] scale (x,y,z) scaling factor to be applied to OBJ vertex coordinates (if scale.x=scale.y=scale.z=0, no scaling is applied).
         * \param[in] rotation Spherical rotation of PLY object about origin
         * \param[in] default_color Color to be used if no r-g-b color values are given for PLY nodes
         * \param[in] upaxis Direction of "up" vector used when creating OBJ file (one of "XUP", "YUP", or "ZUP" - "ZUP" is default).
         * \param[in] silent [optional] If set to true, output messaged will be disabled
         * \return Vector of UUIDs for each primitive generated from the PLY model
         * \note The "Ks", "Ns" and "illum" lines of the .mtl file are read as a specular surface layer ("specular_n" and "specular_roughness" material data), which the visualizer shades and the radiation plug-in
         * simulates; see the User Guide section on reading OBJ files.
         */
        std::vector<uint> loadOBJ(const char *filename, const vec3 &origin, const helios::vec3 &scale, const SphericalCoord &rotation, const RGBcolor &default_color, const char *upaxis, bool silent = false);

        //! Write geometry in the Context to a Wavefront file (.obj)
        /**
         * \param[in] filename Base filename of .obj and .mtl file
         * \param[in] write_normals [optional] true if we should write the normal vectors
         * \param[in] silent [optional] If set to true, output messaged will be disabled
         */
        void writeOBJ(const std::string &filename, bool write_normals = false, bool silent = false) const;

        //! Write geometry in the Context to a Wavefront file (.obj) for a subset of UUIDs
        /**
         * \param[in] filename Base filename of .obj and .mtl file
         * \param[in] UUIDs Vector of UUIDs for which geometry should be written
         * \param[in] write_normals [optional] true if we should write the normal vectors
         * \param[in] silent [optional] If set to true, output messaged will be disabled
         */
        void writeOBJ(const std::string &filename, const std::vector<uint> &UUIDs, bool write_normals = false, bool silent = false) const;

        //! Write geometry in the Context to a Wavefront file (.obj)
        /**
         * \param[in] filename Base filename of .obj and .mtl file
         * \param[in] UUIDs Vector of UUIDs for which geometry should be written
         * \param[in] primitive_dat_fields A .dat file will be written containing primitive data given in this vector (for Unity visualization)
         * \param[in] write_normals [optional] true if we should write the normal vectors
         * \param[in] silent [optional] If set to true, output messaged will be disabled
         * \note For each label in primitive_dat_fields, an ASCII file \<stem\>_\<label\>.dat is written next to the .obj file with one value per line. Line i holds the value for face i of the .obj file, counting faces in the
         * order they appear in the file. A patch is written as two triangular faces, so its value appears on two consecutive lines. If any primitive carries "object_label" primitive data, faces are grouped by object
         * label (in order of first appearance in UUIDs) and then by material within each group; otherwise they are grouped by material only.
         * \note Every primitive in UUIDs must have each requested label, with type int, uint, float, double, or string. Otherwise an error is raised before any file is written.
         */
        void writeOBJ(const std::string &filename, const std::vector<uint> &UUIDs, const std::vector<std::string> &primitive_dat_fields, bool write_normals = false, bool silent = false) const;

        //------------ FILE PATH RESOLUTION ----------------//

        //! Unified file path resolution for Context methods - resolves relative paths using build directory
        /**
         * \param[in] filename Relative or absolute file path to resolve
         * \return std::filesystem::path Resolved absolute file path
         * \note Uses HELIOS_BUILD environment variable or auto-detection to resolve relative paths
         */
        std::filesystem::path resolveFilePath(const std::string &filename) const;

        //! Set simulation date by day, month, year
        /**
         * \param[in] day Day of the month (1-31)
         * \param[in] month Month of year (1-12)
         * \param[in] year Year in YYYY format
         * \sa \ref getDate()
         */
        void setDate(int day, int month, int year);

        //! Set simulation date by Date vector
        /**
         * \param[in] date Date vector
         * \sa getDate()
         */
        void setDate(const Date &date);

        //! Set simulation date by Julian day
        /**
         * \param[in] Julian_day Julian day of year (1-366)
         * \param[in] year Year in YYYY format. Note: this is used to determine leap years.
         * \sa \ref getDate()
         */
        void setDate(int Julian_day, int year);

        //! Get simulation date
        /**
         * \return Date vector
         * \sa setDate(), getJulianDate()
         */
        [[nodiscard]] helios::Date getDate() const;

        //! Get a string corresponding to the month of the simulation date
        /**
         * \return Month string (e.g., Jan, Feb, Mar, etc)
         * \sa setDate(), \ref getJulianDate()
         */
        [[nodiscard]] const char *getMonthString() const;

        //! Get simulation date by Julian day
        /**
         * \return Julian day of year (1-366)
         * \sa setDate(), getDate()
         */
        [[nodiscard]] int getJulianDate() const;

        //! Set simulation time
        /**
         * \param[in] minute Minute of hour (0-59)
         * \param[in] hour Hour of day (0-23)
         * \sa getTime()
         * \sa setSunDirection()
         */
        void setTime(int minute, int hour);

        //! Set simulation time
        /**
         * \param[in] second Second of minute (0-59)
         * \param[in] minute Minute of hour (0-59)
         * \param[in] hour Hour of day (0-23)
         * \sa getTime()
         * \sa setSunDirection()
         */
        void setTime(int second, int minute, int hour);

        //! Set simulation time using Time vector
        /**
         * \param[in] time Time vector
         * \sa getTime()
         * \sa setSunDirection()
         */
        void setTime(const Time &time);

        //! Get the simulation time
        /**
         * \return Time vector
         * \sa setTime()
         */
        [[nodiscard]] helios::Time getTime() const;

        //! Set the latitude, longitude, UTC offset, and altitude of the simulation
        /**
         * \param[in] location Location vector. See \ref helios::Location for the longitude sign convention and altitude semantics.
         * \note The fields are re-validated here via \ref helios::Location::validate(), because they are public and so may have
         *       been assigned to directly after the Location was constructed. An out-of-range field raises an error and leaves
         *       the Context's location unchanged.
         * \sa getLocation()
         */
        void setLocation(const helios::Location &location);

        //! Get the latitude, longitude, UTC offset, and altitude of the simulation
        /**
         * \return Location vector
         * \sa setLocation()
         */
        [[nodiscard]] helios::Location getLocation() const;

        //! Draw a random number from a uniform distribution between 0 and 1
        /**
         * \return Random float between 0 and 1
         */
        float randu();

        //! Draw a random number from a uniform distribution with specified range
        /**
         * \param[in] min Minimum value of random uniform distribution (float)
         * \param[in] max Maximum value of random uniform distribution (float)
         * \return Random float between 'min' and 'max'
         */
        float randu(float min, float max);

        //! Draw a random number from a uniform distribution with specified range
        /**
         * \param[in] min Minimum value of random uniform distribution (integer)
         * \param[in] max Maximum value of random uniform distribution (integer)
         * \return Random integer between 'min' and 'max'
         */
        int randu(int min, int max);

        //! Draw a random number from a normal distribution with mean = 0, stddev = 1
        /**
         * \return Random float from normal distribution
         */
        float randn();

        //! Draw a random number from a normal distribution with specified mean and standard deviation
        /**
         * \param[in] mean Mean value of random distribution
         * \param[in] stddev Standard deviation of random normal distribution
         * \note If standard deviation is specified as negative, the absolute value is used.
         */
        float randn(float mean, float stddev);

        //! Duplicate primitive data to create a copy of the primitive data with a new name/label
        /**
         * \param[in] existing_data_label Name of existing primitive data to be duplicated
         * \param[in] copy_data_label Name of new primitive data copy
         */
        void duplicatePrimitiveData(const char *existing_data_label, const char *copy_data_label);

        //! Calculate mean of primitive data values (float) for a subset of primitives
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] label Primitive data label
         * \param[out] mean Mean of primitive data
         */
        void calculatePrimitiveDataMean(const std::vector<uint> &UUIDs, const std::string &label, float &mean) const;

        //! Calculate mean of primitive data values (double) for a subset of primitives
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] label Primitive data label
         * \param[out] mean Mean of primitive data
         */
        void calculatePrimitiveDataMean(const std::vector<uint> &UUIDs, const std::string &label, double &mean) const;

        //! Calculate mean of primitive data values (vec2) for a subset of primitives
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] label Primitive data label
         * \param[out] mean Mean of primitive data
         */
        void calculatePrimitiveDataMean(const std::vector<uint> &UUIDs, const std::string &label, helios::vec2 &mean) const;

        //! Calculate mean of primitive data values (vec3) for a subset of primitives
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] label Primitive data label
         * \param[out] mean Mean of primitive data
         */
        void calculatePrimitiveDataMean(const std::vector<uint> &UUIDs, const std::string &label, helios::vec3 &mean) const;

        //! Calculate mean of primitive data values (vec4) for a subset of primitives
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] label Primitive data label
         * \param[out] mean Mean of primitive data
         */
        void calculatePrimitiveDataMean(const std::vector<uint> &UUIDs, const std::string &label, helios::vec4 &mean) const;

        //! Calculate mean of primitive data values (float) for a subset of primitives, where each value in the mean calculation is weighted by the primitive's one-sided surface area
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] label Primitive data label
         * \param[out] awt_mean Area-weighted mean of primitive data
         */
        void calculatePrimitiveDataAreaWeightedMean(const std::vector<uint> &UUIDs, const std::string &label, float &awt_mean) const;

        //! Calculate mean of primitive data values (double) for a subset of primitives, where each value in the mean calculation is weighted by the primitive's one-sided surface area
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] label Primitive data label
         * \param[out] awt_mean Area-weighted mean of primitive data
         */
        void calculatePrimitiveDataAreaWeightedMean(const std::vector<uint> &UUIDs, const std::string &label, double &awt_mean) const;

        //! Calculate mean of primitive data values (vec2) for a subset of primitives, where each value in the mean calculation is weighted by the primitive's one-sided surface area
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] label Primitive data label
         * \param[out] awt_mean Area-weighted mean of primitive data
         */
        void calculatePrimitiveDataAreaWeightedMean(const std::vector<uint> &UUIDs, const std::string &label, helios::vec2 &awt_mean) const;

        //! Calculate mean of primitive data values (vec2) for a subset of primitives, where each value in the mean calculation is weighted by the primitive's one-sided surface area
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] label Primitive data label
         * \param[out] awt_mean Area-weighted mean of primitive data
         */
        void calculatePrimitiveDataAreaWeightedMean(const std::vector<uint> &UUIDs, const std::string &label, helios::vec3 &awt_mean) const;

        //! Calculate mean of primitive data values (vec2) for a subset of primitives, where each value in the mean calculation is weighted by the primitive's one-sided surface area
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] label Primitive data label
         * \param[out] awt_mean Area-weighted mean of primitive data
         */
        void calculatePrimitiveDataAreaWeightedMean(const std::vector<uint> &UUIDs, const std::string &label, helios::vec4 &awt_mean) const;

        //! Calculate sum of primitive data values (float) for a subset of primitives
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] label Primitive data label
         * \param[out] sum Sum of primitive data
         */
        void calculatePrimitiveDataSum(const std::vector<uint> &UUIDs, const std::string &label, float &sum) const;

        //! Calculate sum of primitive data values (double) for a subset of primitives
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] label Primitive data label
         * \param[out] sum Sum of primitive data
         */
        void calculatePrimitiveDataSum(const std::vector<uint> &UUIDs, const std::string &label, double &sum) const;

        //! Calculate sum of primitive data values (vec2) for a subset of primitives
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] label Primitive data label
         * \param[out] sum Sum of primitive data
         */
        void calculatePrimitiveDataSum(const std::vector<uint> &UUIDs, const std::string &label, helios::vec2 &sum) const;

        //! Calculate sum of primitive data values (vec3) for a subset of primitives
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] label Primitive data label
         * \param[out] sum Sum of primitive data
         */
        void calculatePrimitiveDataSum(const std::vector<uint> &UUIDs, const std::string &label, helios::vec3 &sum) const;

        //! Calculate sum of primitive data values (vec4) for a subset of primitives
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] label Primitive data label
         * \param[out] sum Sum of primitive data
         */
        void calculatePrimitiveDataSum(const std::vector<uint> &UUIDs, const std::string &label, helios::vec4 &sum) const;

        //! Calculate sum of primitive data values (float) for a subset of primitives, where each value in the sum calculation is weighted by the primitive's one-sided surface area
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] label Primitive data label
         * \param[out] awt_sum Sum of primitive data
         */
        void calculatePrimitiveDataAreaWeightedSum(const std::vector<uint> &UUIDs, const std::string &label, float &awt_sum) const;

        //! Calculate sum of primitive data values (double) for a subset of primitives, where each value in the sum calculation is weighted by the primitive's one-sided surface area
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] label Primitive data label
         * \param[out] sum Sum of primitive data
         */
        void calculatePrimitiveDataAreaWeightedSum(const std::vector<uint> &UUIDs, const std::string &label, double &sum) const;

        //! Calculate sum of primitive data values (vec2) for a subset of primitives, where each value in the sum calculation is weighted by the primitive's one-sided surface area
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] label Primitive data label
         * \param[out] sum Sum of primitive data
         */
        void calculatePrimitiveDataAreaWeightedSum(const std::vector<uint> &UUIDs, const std::string &label, helios::vec2 &sum) const;

        //! Calculate sum of primitive data values (vec3) for a subset of primitives, where each value in the sum calculation is weighted by the primitive's one-sided surface area
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] label Primitive data label
         * \param[out] sum Sum of primitive data
         */
        void calculatePrimitiveDataAreaWeightedSum(const std::vector<uint> &UUIDs, const std::string &label, helios::vec3 &sum) const;

        //! Calculate sum of primitive data values (vec4) for a subset of primitives, where each value in the sum calculation is weighted by the primitive's one-sided surface area
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] label Primitive data label
         * \param[out] sum Sum of primitive data
         */
        void calculatePrimitiveDataAreaWeightedSum(const std::vector<uint> &UUIDs, const std::string &label, helios::vec4 &sum) const;

        //! Multiply primitive data values by a constant scaling factor for a subset of primitives.
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] label Primitive data label
         * \param[in] scaling_factor Factor to scale primitive data
         * \note An error will be thrown for primitive data types of uint, int, int2, int3, int4, and string.
         */
        void scalePrimitiveData(const std::vector<uint> &UUIDs, const std::string &label, float scaling_factor);

        //! Multiply primitive data values by a constant scaling factor for all primitives.
        /**
         * \param[in] label Primitive data label
         * \param[in] scaling_factor Factor to scale primitive data
         * \note An error will be thrown for primitive data types of uint, int, int2, int3, int4, and string.
         */
        void scalePrimitiveData(const std::string &label, float scaling_factor);

        //! Increase value of primitive data (int) by some value
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] label primitive data label string
         * \param[in] increment Value to increment primitive data by
         * \note If primitive data is a vector, each value in the vector will be incremented by the same amount
         */
        void incrementPrimitiveData(const std::vector<uint> &UUIDs, const char *label, int increment);

        //! Increase value of primitive data (uint) by some value
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] label primitive data label string
         * \param[in] increment Value to increment primitive data by
         * \note If primitive data is a vector, each value in the vector will be incremented by the same amount
         */
        void incrementPrimitiveData(const std::vector<uint> &UUIDs, const char *label, uint increment);

        //! Increase value of primitive data (float) by some value
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] label primitive data label string
         * \param[in] increment Value to increment primitive data by
         * \note If primitive data is a vector, each value in the vector will be incremented by the same amount
         */
        void incrementPrimitiveData(const std::vector<uint> &UUIDs, const char *label, float increment);

        //! Increase value of primitive data (double) by some value
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] label primitive data label string
         * \param[in] increment Value to increment primitive data by
         * \note If primitive data is a vector, each value in the vector will be incremented by the same amount
         */
        void incrementPrimitiveData(const std::vector<uint> &UUIDs, const char *label, double increment);

        //! Sum multiple primitive data values for each primitive together and store result in new primitive data
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] primitive_data_labels Vector of primitive data labels, whose values for each primitive will be summed
         * \param[in] result_primitive_data_label New primitive data label where result will be stored
         * \note An error will be thrown for primitive data types of string.
         */
        void aggregatePrimitiveDataSum(const std::vector<uint> &UUIDs, const std::vector<std::string> &primitive_data_labels, const std::string &result_primitive_data_label);

        //! Multiply primitive data values for each primitive together and store result in new primitive data
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \param[in] primitive_data_labels Vector of primitive data labels, whose values for each primitive will be multiplied
         * \param[in] result_primitive_data_label New primitive data label where result will be stored
         * \note An error will be thrown for primitive data types of string.
         */
        void aggregatePrimitiveDataProduct(const std::vector<uint> &UUIDs, const std::vector<std::string> &primitive_data_labels, const std::string &result_primitive_data_label);

        //! Sum the one-sided surface area of a group of primitives
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives
         * \return Sum of primitive area
         */
        [[nodiscard]] float sumPrimitiveSurfaceArea(const std::vector<uint> &UUIDs) const;

        //! Calculate the one-sided area index of a group of leaf primitives on a ground-area basis
        /**
         * The area index is the total one-sided leaf area divided by the ground area over which it is distributed, which is the quantity appearing in Beer's law (exp(-G*L/cos(theta))).
         * \param[in] leaf_UUIDs Universal unique identifiers of leaf primitives.
         * \return One-sided leaf area index (m^2 leaf area per m^2 ground area).
         * \note The ground area basis is the horizontal (x-y) footprint of the bounding box of all primitives in the Context. Ground primitives should not be included in \p leaf_UUIDs; they are excluded from the numerator by omission. Note however that a ground primitive extending beyond the canopy will enlarge the area basis and thus reduce the reported index. Use \ref calculateAreaIndex( const std::vector<uint>&, float ) const to supply the ground area explicitly whenever the domain is not cropped tightly to the canopy.
         * \note Primitives of type \ref PRIMITIVE_TYPE_VOXEL are not permitted, because a voxel's area is its total enclosing surface area rather than a one-sided area.
         */
        [[nodiscard]] float calculateAreaIndex(const std::vector<uint> &leaf_UUIDs) const;

        //! Calculate the one-sided area index of a group of leaf primitives using a given ground area
        /**
         * \param[in] leaf_UUIDs Universal unique identifiers of leaf primitives.
         * \param[in] ground_area Ground area basis for the calculation (m^2). Must be positive.
         * \return One-sided leaf area index (m^2 leaf area per m^2 ground area).
         */
        [[nodiscard]] float calculateAreaIndex(const std::vector<uint> &leaf_UUIDs, float ground_area) const;

        //! Calculate the one-sided plant area index of leaf and woody primitives on a ground-area basis
        /**
         * \param[in] leaf_UUIDs Universal unique identifiers of leaf primitives.
         * \param[in] wood_UUIDs Universal unique identifiers of woody (branch, trunk, stem) primitives.
         * \return One-sided plant area index (m^2 plant area per m^2 ground area).
         * \note Woody area is taken as one half of the summed one-sided primitive area. A tube or cone object encloses the branch, so its primitives sum to the full surface of the cylinder (approximately 2*pi*r*L) rather than the projected area required by Beer's law. If woody elements are instead represented by non-enclosing planar primitives that are already one-sided silhouettes, this halving will underestimate their contribution by a factor of two.
         * \note The ground area basis is the horizontal (x-y) footprint of the bounding box of all primitives in the Context. See \ref calculateAreaIndex( const std::vector<uint>& ) const for the implications of this choice.
         */
        [[nodiscard]] float calculateAreaIndex(const std::vector<uint> &leaf_UUIDs, const std::vector<uint> &wood_UUIDs) const;

        //! Calculate the one-sided plant area index of leaf and woody primitives using a given ground area
        /**
         * \param[in] leaf_UUIDs Universal unique identifiers of leaf primitives.
         * \param[in] wood_UUIDs Universal unique identifiers of woody (branch, trunk, stem) primitives.
         * \param[in] ground_area Ground area basis for the calculation (m^2). Must be positive.
         * \return One-sided plant area index (m^2 plant area per m^2 ground area).
         * \note Woody area is taken as one half of the summed one-sided primitive area. See \ref calculateAreaIndex( const std::vector<uint>&, const std::vector<uint>& ) const for details.
         */
        [[nodiscard]] float calculateAreaIndex(const std::vector<uint> &leaf_UUIDs, const std::vector<uint> &wood_UUIDs, float ground_area) const;

        //! Filter a set of primitives based on their primitive data and a condition and float value
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives to be considered.
         * \param[in] primitive_data_label Name of primitive data.
         * \param[in] filter_value Value to use as filter.
         * \param[in] comparator Operator to use for filter comparison. Valid comparators are '==', '>', '\<', '>=','\<='.
         * \return Set of UUIDs for primitives with primitive data meeting the condition of 'primitive_data' 'comparator' 'filter_value'.
         * \note If primitive data does not exist, or primitive data does not have type of 'float', the primitive is excluded.
         */
        [[nodiscard]] std::vector<uint> filterPrimitivesByData(const std::vector<uint> &UUIDs, const std::string &primitive_data_label, float filter_value, const std::string &comparator) const;

        //! Filter a set of primitives based on their primitive data and a condition and double value
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives to be considered.
         * \param[in] primitive_data_label Name of primitive data.
         * \param[in] filter_value Value to use as filter.
         * \param[in] comparator Operator to use for filter comparison. Valid comparators are '==', '>', '\<', '>=','\<='.
         * \return Set of UUIDs for primitives with primitive data meeting the condition of 'primitive_data' 'comparator' 'filter_value'.
         * \note If primitive data does not exist, or primitive data does not have type of 'double', the primitive is excluded.
         */
        [[nodiscard]] std::vector<uint> filterPrimitivesByData(const std::vector<uint> &UUIDs, const std::string &primitive_data_label, double filter_value, const std::string &comparator) const;

        //! Filter a set of primitives based on their primitive data and a condition and int value
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives to be considered.
         * \param[in] primitive_data_label Name of primitive data.
         * \param[in] filter_value Value to use as filter.
         * \param[in] comparator Operator to use for filter comparison. Valid comparators are '==', '>', '\<', '>=','\<='.
         * \return Set of UUIDs for primitives with primitive data meeting the condition of 'primitive_data' 'comparator' 'filter_value'.
         * \note If primitive data does not exist, or primitive data does not have type of 'int', the primitive is excluded.
         */
        [[nodiscard]] std::vector<uint> filterPrimitivesByData(const std::vector<uint> &UUIDs, const std::string &primitive_data_label, int filter_value, const std::string &comparator) const;

        //! Filter a set of primitives based on their primitive data and a condition and uint value
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives to be considered.
         * \param[in] primitive_data_label Name of primitive data.
         * \param[in] filter_value Value to use as filter.
         * \param[in] comparator Operator to use for filter comparison. Valid comparators are '==', '>', '\<', '>=','\<='.
         * \return Set of UUIDs for primitives with primitive data meeting the condition of 'primitive_data' 'comparator' 'filter_value'.
         * \note If primitive data does not exist, or primitive data does not have type of 'uint', the primitive is excluded.
         */
        [[nodiscard]] std::vector<uint> filterPrimitivesByData(const std::vector<uint> &UUIDs, const std::string &primitive_data_label, uint filter_value, const std::string &comparator) const;

        //! Get set of primitives whose primitive data matches a given string
        /**
         * \param[in] UUIDs Universal unique identifiers of primitives to be considered.
         * \param[in] primitive_data_label Name of primitive data.
         * \param[in] filter_value String to use as filter.
         * \return Set of UUIDs for primitives with primitive data matching the string 'filter_value'.
         * \note If primitive data does not exist, or primitive data does not have type of 'std::string', the primitive is excluded.
         */
        [[nodiscard]] std::vector<uint> filterPrimitivesByData(const std::vector<uint> &UUIDs, const std::string &primitive_data_label, const std::string &filter_value) const;

        //! Filter a set of compound objects based on their object data and a condition and float value
        /**
         * \param[in] objIDs Universal unique identifiers of objects to be considered.
         * \param[in] object_data_label Name of object data.
         * \param[in] filter_value Value to use as filter.
         * \param[in] comparator Operator to use for filter comparison. Valid comparators are '==', '>', '\<', '>=','\<='.
         * \return Set of objIDs for objects with object data meeting the condition of 'object_data' 'comparator' 'filter_value'.
         * \note If object data does not exist, or object data does not have type of 'float', the object is excluded.
         */
        [[nodiscard]] std::vector<uint> filterObjectsByData(const std::vector<uint> &objIDs, const std::string &object_data_label, float filter_value, const std::string &comparator) const;

        //! Filter a set of compound objects based on their object data and a condition and double value
        /**
         * \param[in] objIDs Universal unique identifiers of objects to be considered.
         * \param[in] object_data_label Name of object data.
         * \param[in] filter_value Value to use as filter.
         * \param[in] comparator Operator to use for filter comparison. Valid comparators are '==', '>', '\<', '>=','\<='.
         * \return Set of objIDs for objects with object data meeting the condition of 'object_data' 'comparator' 'filter_value'.
         * \note If object data does not exist, or object data does not have type of 'double', the object is excluded.
         */
        [[nodiscard]] std::vector<uint> filterObjectsByData(const std::vector<uint> &objIDs, const std::string &object_data_label, double filter_value, const std::string &comparator) const;

        //! Filter a set of compound objects based on their object data and a condition and int value
        /**
         * \param[in] objIDs Universal unique identifiers of objects to be considered.
         * \param[in] object_data_label Name of object data.
         * \param[in] filter_value Value to use as filter.
         * \param[in] comparator Operator to use for filter comparison. Valid comparators are '==', '>', '\<', '>=','\<='.
         * \return Set of objIDs for objects with object data meeting the condition of 'object_data' 'comparator' 'filter_value'.
         * \note If object data does not exist, or object data does not have type of 'int', the object is excluded.
         */
        [[nodiscard]] std::vector<uint> filterObjectsByData(const std::vector<uint> &objIDs, const std::string &object_data_label, int filter_value, const std::string &comparator) const;

        //! Filter a set of compound objects based on their object data and a condition and uint value
        /**
         * \param[in] objIDs Universal unique identifiers of objects to be considered.
         * \param[in] object_data_label Name of object data.
         * \param[in] filter_value Value to use as filter.
         * \param[in] comparator Operator to use for filter comparison. Valid comparators are '==', '>', '\<', '>=','\<='.
         * \return Set of objIDs for objects with object data meeting the condition of 'object_data' 'comparator' 'filter_value'.
         * \note If object data does not exist, or object data does not have type of 'uint', the object is excluded.
         */
        [[nodiscard]] std::vector<uint> filterObjectsByData(const std::vector<uint> &objIDs, const std::string &object_data_label, uint filter_value, const std::string &comparator) const;

        //! Get set of compound objects whose object data matches a given string
        /**
         * \param[in] objIDs Universal unique identifiers of objects to be considered.
         * \param[in] object_data_label Name of object data.
         * \param[in] filter_value String to use as filter.
         * \return Set of objIDs for objects with object data matching the string 'filter_value'.
         * \note If object data does not exist, or object data does not have type of 'std::string', the object is excluded.
         */
        [[nodiscard]] std::vector<uint> filterObjectsByData(const std::vector<uint> &objIDs, const std::string &object_data_label, const std::string &filter_value) const;

        //! Generates texture files by applying a colormap to an input texture image.
        /**
         * This function reads an existing texture file and modifies its colors based
         * on a provided colormap. A new set of texture files is created, one for each
         * color in the colormap. Each texture file reflects the applied color from
         * the colormap while preserving the texture's original alpha values.
         *
         * \param[in] texturefile The path to the input texture file that will be used as the base for generating new textures.
         * \param[in] colormap_data A vector containing the RGB colors that will be applied to the texture file. Each color in the colormap results in the generation of one texture file.
         * \return A vector of strings, where each string is the filename of a newly generated texture file.
         */
        std::vector<std::string> generateTexturesFromColormap(const std::string &texturefile, const std::vector<RGBcolor> &colormap_data);

        //! Get the names of all predefined Helios colormaps
        /**
         * \return Colormap names accepted by \ref Context::generateColormap(const std::string &, uint) and \ref Context::getColormapControlPoints(): "hot", "cool", "lava", "rainbow", "parula", "gray", "green", "lines", and "algae".
         */
        [[nodiscard]] static std::vector<std::string> getColormapNames();

        //! Get the control points that define a predefined Helios colormap
        /**
         * A colormap is defined by a set of colors placed at normalized positions between 0 and 1, with colors linearly interpolated between them. These control points are the single definition of each named colormap, and are also used by the visualizer plugin.
         * \param[in] colormap Name of the colormap (see \ref Context::getColormapNames()).
         * \param[out] colors Colors of the control points.
         * \param[out] positions Normalized positions of the control points, in increasing order from 0 to 1.
         */
        static void getColormapControlPoints(const std::string &colormap, std::vector<RGBcolor> &colors, std::vector<float> &positions);

        //! Generates a colormap with a specified number of colors based on the selected colormap type
        /**
         * \param[in] colormap The name of the colormap to generate (see \ref Context::getColormapNames() for valid names).
         * \param[in] Ncolors The desired number of colors in the output colormap. Must be at least 2.
         * \return A vector of RGBcolor objects representing the generated colormap.
         */
        static std::vector<RGBcolor> generateColormap(const std::string &colormap, uint Ncolors);

        //! Generates a colormap of interpolated colors based on input color table and fractions.
        /**
         * \param[in] ctable A vector of RGB colors defining the input color points for interpolation.
         * \param[in] cfrac A vector of fractional values corresponding to each color in the color table, must match the size of ctable.
         * \param[in] Ncolors Desired number of output colors in the generated colormap. Must be at least 2.
         * \return A vector of RGB colors representing the generated colormap.
         * \note The input vectors ctable and cfrac must have the same size, and neither can be empty.
         */
        static std::vector<RGBcolor> generateColormap(const std::vector<helios::RGBcolor> &ctable, const std::vector<float> &cfrac, uint Ncolors);

        // ---------- Template method implementations for data type consistency ---------- //

        template<typename T>
        void storeDataWithTypeCasting(uint UUID, const char *label, const T &data, HeliosDataType target_type) {
            // Only cast between numeric scalar types
            if constexpr (std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double>) {
                if (target_type == HELIOS_TYPE_INT) {
                    primitives.at(UUID)->setPrimitiveData(label, static_cast<int>(data));
                } else if (target_type == HELIOS_TYPE_UINT) {
                    primitives.at(UUID)->setPrimitiveData(label, static_cast<uint>(data));
                } else if (target_type == HELIOS_TYPE_FLOAT) {
                    primitives.at(UUID)->setPrimitiveData(label, static_cast<float>(data));
                } else if (target_type == HELIOS_TYPE_DOUBLE) {
                    primitives.at(UUID)->setPrimitiveData(label, static_cast<double>(data));
                } else {
                    // Fallback: store as original type
                    primitives.at(UUID)->setPrimitiveData(label, data);
                }
            } else {
                // For non-numeric types, store as-is
                primitives.at(UUID)->setPrimitiveData(label, data);
            }
        }

        template<typename T>
        void storeObjectDataWithTypeCasting(uint objID, const char *label, const T &data, HeliosDataType target_type) {
            // Only cast between numeric scalar types
            if constexpr (std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double>) {
                if (target_type == HELIOS_TYPE_INT) {
                    objects.at(objID)->setObjectData(label, static_cast<int>(data));
                } else if (target_type == HELIOS_TYPE_UINT) {
                    objects.at(objID)->setObjectData(label, static_cast<uint>(data));
                } else if (target_type == HELIOS_TYPE_FLOAT) {
                    objects.at(objID)->setObjectData(label, static_cast<float>(data));
                } else if (target_type == HELIOS_TYPE_DOUBLE) {
                    objects.at(objID)->setObjectData(label, static_cast<double>(data));
                } else {
                    // Fallback: store as original type
                    objects.at(objID)->setObjectData(label, data);
                }
            } else {
                // For non-numeric types, store as-is
                objects.at(objID)->setObjectData(label, data);
            }
        }

        //! Convert each element of a vector to another numeric type
        template<typename TargetType, typename SourceType>
        static std::vector<TargetType> castVectorElements(const std::vector<SourceType> &data) {
            std::vector<TargetType> cast_data(data.size());
            std::transform(data.begin(), data.end(), cast_data.begin(), [](const SourceType &value) { return static_cast<TargetType>(value); });
            return cast_data;
        }

        //! Store a vector of primitive data on one primitive, casting each element to the type already registered for the label
        template<typename T>
        void storePrimitiveDataVectorWithTypeCasting(uint UUID, const char *label, const std::vector<T> &data, HeliosDataType target_type) {
            // Only cast between numeric scalar types
            if constexpr (std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double>) {
                if (target_type == HELIOS_TYPE_INT) {
                    primitives.at(UUID)->setPrimitiveData(label, castVectorElements<int>(data));
                } else if (target_type == HELIOS_TYPE_UINT) {
                    primitives.at(UUID)->setPrimitiveData(label, castVectorElements<uint>(data));
                } else if (target_type == HELIOS_TYPE_FLOAT) {
                    primitives.at(UUID)->setPrimitiveData(label, castVectorElements<float>(data));
                } else if (target_type == HELIOS_TYPE_DOUBLE) {
                    primitives.at(UUID)->setPrimitiveData(label, castVectorElements<double>(data));
                } else {
                    helios_runtime_error("ERROR (Context::setPrimitiveData): Cannot cast the values of data '" + std::string(label) + "' to its registered type " + dataTypeToString(target_type) + ".");
                }
            } else {
                helios_runtime_error("ERROR (Context::setPrimitiveData): Data '" + std::string(label) + "' is not of a numeric type, so it cannot be cast to its registered type " + dataTypeToString(target_type) + ".");
            }
        }

        //! Store a vector of object data on one object, casting each element to the type already registered for the label
        template<typename T>
        void storeObjectDataVectorWithTypeCasting(uint objID, const char *label, const std::vector<T> &data, HeliosDataType target_type) {
            // Only cast between numeric scalar types
            if constexpr (std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double>) {
                if (target_type == HELIOS_TYPE_INT) {
                    objects.at(objID)->setObjectData(label, castVectorElements<int>(data));
                } else if (target_type == HELIOS_TYPE_UINT) {
                    objects.at(objID)->setObjectData(label, castVectorElements<uint>(data));
                } else if (target_type == HELIOS_TYPE_FLOAT) {
                    objects.at(objID)->setObjectData(label, castVectorElements<float>(data));
                } else if (target_type == HELIOS_TYPE_DOUBLE) {
                    objects.at(objID)->setObjectData(label, castVectorElements<double>(data));
                } else {
                    helios_runtime_error("ERROR (Context::setObjectData): Cannot cast the values of data '" + std::string(label) + "' to its registered type " + dataTypeToString(target_type) + ".");
                }
            } else {
                helios_runtime_error("ERROR (Context::setObjectData): Data '" + std::string(label) + "' is not of a numeric type, so it cannot be cast to its registered type " + dataTypeToString(target_type) + ".");
            }
        }

        HeliosDataType registerOrValidatePrimitiveDataType(const std::string &label, HeliosDataType data_type) {
            auto it = primitive_data_type_registry.find(label);
            if (it == primitive_data_type_registry.end()) {
                // First time this label is used - register the type
                primitive_data_type_registry[label] = data_type;
                return data_type;
            } else {
                // Label exists - check for type consistency
                HeliosDataType expected_type = it->second;
                if (expected_type != data_type) {
                    // Types don't match - check if casting is possible
                    if (!isTypeCastingSupported(data_type, expected_type)) {
                        helios_runtime_error("ERROR (Context::setPrimitiveData): Primitive data '" + label + "' already exists with type '" + dataTypeToString(expected_type) + "', so it cannot be assigned a value with type '" +
                                             dataTypeToString(data_type) + "'. To assign a value of a different type, first remove the existing data from every primitive by calling Context::clearPrimitiveData(\"" + label + "\").");
                    } else {
                        std::cerr << "WARNING (Context::setPrimitiveData): Primitive data '" + label + "' already exists with type '" + dataTypeToString(expected_type) + "'; the assigned value of type '" + dataTypeToString(data_type) +
                                             "' will be cast to '" + dataTypeToString(expected_type) + "'. Consider using consistent types."
                                  << std::endl;
                    }
                }
                return expected_type;
            }
        }

        HeliosDataType registerOrValidateObjectDataType(const std::string &label, HeliosDataType data_type) {
            auto it = object_data_type_registry.find(label);
            if (it == object_data_type_registry.end()) {
                // First time this label is used - register the type
                object_data_type_registry[label] = data_type;
                return data_type;
            } else {
                // Label exists - check for type consistency
                HeliosDataType expected_type = it->second;
                if (expected_type != data_type) {
                    // Types don't match - check if casting is possible
                    if (!isTypeCastingSupported(data_type, expected_type)) {
                        helios_runtime_error("ERROR (Context::setObjectData): Object data '" + label + "' already exists with type '" + dataTypeToString(expected_type) + "', so it cannot be assigned a value with type '" +
                                             dataTypeToString(data_type) + "'. To assign a value of a different type, first remove the existing data from every object by calling Context::clearObjectData(\"" + label + "\").");
                    } else {
                        std::cerr << "WARNING (Context::setObjectData): Object data '" + label + "' already exists with type '" + dataTypeToString(expected_type) + "'; the assigned value of type '" + dataTypeToString(data_type) +
                                             "' will be cast to '" + dataTypeToString(expected_type) + "'. Consider using consistent types."
                                  << std::endl;
                    }
                }
                return expected_type;
            }
        }

        //----------- TEMPLATE METHOD IMPLEMENTATIONS FOR VALUE REGISTRY ----------//

        //! Template implementation for incrementing primitive value registry
        template<typename T>
        void incrementPrimitiveValueRegistry(const std::string &label, const T &value) {
            if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                std::string string_value = (std::is_same_v<T, std::string>) ? value : std::string(value);
                primitive_string_value_registry[label][string_value]++;
            } else if constexpr (std::is_same_v<T, int>) {
                primitive_int_value_registry[label][value]++;
            } else if constexpr (std::is_same_v<T, uint>) {
                primitive_uint_value_registry[label][value]++;
            }
        }

        //! Template implementation for decrementing primitive value registry
        template<typename T>
        void decrementPrimitiveValueRegistry(const std::string &label, const T &value) {
            if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                std::string string_value = (std::is_same_v<T, std::string>) ? value : std::string(value);
                auto label_it = primitive_string_value_registry.find(label);
                if (label_it != primitive_string_value_registry.end()) {
                    auto value_it = label_it->second.find(string_value);
                    if (value_it != label_it->second.end() && value_it->second > 0) {
                        value_it->second--;
                        if (value_it->second == 0) {
                            label_it->second.erase(value_it);
                            if (label_it->second.empty()) {
                                primitive_string_value_registry.erase(label_it);
                            }
                        }
                    }
                }
            } else if constexpr (std::is_same_v<T, int>) {
                auto label_it = primitive_int_value_registry.find(label);
                if (label_it != primitive_int_value_registry.end()) {
                    auto value_it = label_it->second.find(value);
                    if (value_it != label_it->second.end() && value_it->second > 0) {
                        value_it->second--;
                        if (value_it->second == 0) {
                            label_it->second.erase(value_it);
                            if (label_it->second.empty()) {
                                primitive_int_value_registry.erase(label_it);
                            }
                        }
                    }
                }
            } else if constexpr (std::is_same_v<T, uint>) {
                auto label_it = primitive_uint_value_registry.find(label);
                if (label_it != primitive_uint_value_registry.end()) {
                    auto value_it = label_it->second.find(value);
                    if (value_it != label_it->second.end() && value_it->second > 0) {
                        value_it->second--;
                        if (value_it->second == 0) {
                            label_it->second.erase(value_it);
                            if (label_it->second.empty()) {
                                primitive_uint_value_registry.erase(label_it);
                            }
                        }
                    }
                }
            }
        }

        //! Template implementation for incrementing object value registry
        template<typename T>
        void incrementObjectValueRegistry(const std::string &label, const T &value) {
            if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                std::string string_value = (std::is_same_v<T, std::string>) ? value : std::string(value);
                object_string_value_registry[label][string_value]++;
            } else if constexpr (std::is_same_v<T, int>) {
                object_int_value_registry[label][value]++;
            } else if constexpr (std::is_same_v<T, uint>) {
                object_uint_value_registry[label][value]++;
            }
        }

        //! Template implementation for decrementing object value registry
        template<typename T>
        void decrementObjectValueRegistry(const std::string &label, const T &value) {
            if constexpr (std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>) {
                std::string string_value = (std::is_same_v<T, std::string>) ? value : std::string(value);
                auto label_it = object_string_value_registry.find(label);
                if (label_it != object_string_value_registry.end()) {
                    auto value_it = label_it->second.find(string_value);
                    if (value_it != label_it->second.end() && value_it->second > 0) {
                        value_it->second--;
                        if (value_it->second == 0) {
                            label_it->second.erase(value_it);
                            if (label_it->second.empty()) {
                                object_string_value_registry.erase(label_it);
                            }
                        }
                    }
                }
            } else if constexpr (std::is_same_v<T, int>) {
                auto label_it = object_int_value_registry.find(label);
                if (label_it != object_int_value_registry.end()) {
                    auto value_it = label_it->second.find(value);
                    if (value_it != label_it->second.end() && value_it->second > 0) {
                        value_it->second--;
                        if (value_it->second == 0) {
                            label_it->second.erase(value_it);
                            if (label_it->second.empty()) {
                                object_int_value_registry.erase(label_it);
                            }
                        }
                    }
                }
            } else if constexpr (std::is_same_v<T, uint>) {
                auto label_it = object_uint_value_registry.find(label);
                if (label_it != object_uint_value_registry.end()) {
                    auto value_it = label_it->second.find(value);
                    if (value_it != label_it->second.end() && value_it->second > 0) {
                        value_it->second--;
                        if (value_it->second == 0) {
                            label_it->second.erase(value_it);
                            if (label_it->second.empty()) {
                                object_uint_value_registry.erase(label_it);
                            }
                        }
                    }
                }
            }
        }

        //----------- UNIQUE VALUE QUERY METHODS ----------//

        //! Get all unique values for a primitive data label (requires caching to be enabled)
        /**
         * \tparam T Data type (std::string, int, or uint)
         * \param[in] label The primitive data label to query.
         * \param[out] values Vector to store the unique values.
         * \note Throws helios_runtime_error if caching is not enabled for the label.
         */
        template<typename T>
        void getUniquePrimitiveDataValues(const std::string &label, std::vector<T> &values) const {
            static_assert(std::is_same_v<T, std::string> || std::is_same_v<T, int> || std::is_same_v<T, uint>, "getUniquePrimitiveDataValues() only supports std::string, int, and uint types.");

            if (!isPrimitiveDataValueCachingEnabled(label)) {
                helios_runtime_error("ERROR (Context::getUniquePrimitiveDataValues): Value-level caching is not enabled for primitive data label '" + label + "'. Use enablePrimitiveDataValueCaching() first.");
            }

            values.clear();

            if constexpr (std::is_same_v<T, std::string>) {
                auto it = primitive_string_value_registry.find(label);
                if (it != primitive_string_value_registry.end()) {
                    values.reserve(it->second.size());
                    for (const auto &[value, count]: it->second) {
                        if (count > 0) {
                            values.push_back(value);
                        }
                    }
                }
            } else if constexpr (std::is_same_v<T, int>) {
                auto it = primitive_int_value_registry.find(label);
                if (it != primitive_int_value_registry.end()) {
                    values.reserve(it->second.size());
                    for (const auto &[value, count]: it->second) {
                        if (count > 0) {
                            values.push_back(value);
                        }
                    }
                }
            } else if constexpr (std::is_same_v<T, uint>) {
                auto it = primitive_uint_value_registry.find(label);
                if (it != primitive_uint_value_registry.end()) {
                    values.reserve(it->second.size());
                    for (const auto &[value, count]: it->second) {
                        if (count > 0) {
                            values.push_back(value);
                        }
                    }
                }
            }
        }

        //! Get all unique values for an object data label (requires caching to be enabled)
        /**
         * \tparam T Data type (std::string, int, or uint)
         * \param[in] label The object data label to query.
         * \param[out] values Vector to store the unique values.
         * \note Throws helios_runtime_error if caching is not enabled for the label.
         */
        template<typename T>
        void getUniqueObjectDataValues(const std::string &label, std::vector<T> &values) const {
            static_assert(std::is_same_v<T, std::string> || std::is_same_v<T, int> || std::is_same_v<T, uint>, "getUniqueObjectDataValues() only supports std::string, int, and uint types.");

            if (!isObjectDataValueCachingEnabled(label)) {
                helios_runtime_error("ERROR (Context::getUniqueObjectDataValues): Value-level caching is not enabled for object data label '" + label + "'. Use enableObjectDataValueCaching() first.");
            }

            values.clear();

            if constexpr (std::is_same_v<T, std::string>) {
                auto it = object_string_value_registry.find(label);
                if (it != object_string_value_registry.end()) {
                    values.reserve(it->second.size());
                    for (const auto &[value, count]: it->second) {
                        if (count > 0) {
                            values.push_back(value);
                        }
                    }
                }
            } else if constexpr (std::is_same_v<T, int>) {
                auto it = object_int_value_registry.find(label);
                if (it != object_int_value_registry.end()) {
                    values.reserve(it->second.size());
                    for (const auto &[value, count]: it->second) {
                        if (count > 0) {
                            values.push_back(value);
                        }
                    }
                }
            } else if constexpr (std::is_same_v<T, uint>) {
                auto it = object_uint_value_registry.find(label);
                if (it != object_uint_value_registry.end()) {
                    values.reserve(it->second.size());
                    for (const auto &[value, count]: it->second) {
                        if (count > 0) {
                            values.push_back(value);
                        }
                    }
                }
            }
        }
    };

} // namespace helios


#endif
