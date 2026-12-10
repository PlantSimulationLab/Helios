/**
 * \file "MaterialFirstData.h" Reading a property that may be set on a primitive's material or on the primitive itself.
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

#ifndef HELIOS_MATERIAL_FIRST_DATA_H
#define HELIOS_MATERIAL_FIRST_DATA_H

#include <atomic>

#include "Context.h" // Context.h includes this header at its end, so either may be included first

namespace helios {

    //! Where a property read by MaterialFirstDataReader came from
    enum class MaterialFirstSource : uint8_t {
        //! Neither the primitive's material nor the primitive has the property
        NONE = 0,
        //! The property is material data of the primitive's material
        MATERIAL = 1,
        //! The property is primitive data of the primitive
        PRIMITIVE = 2
    };

    //! Reads a property that can be set once on a material, for every primitive using it, or on individual primitives
    /**
     * A value set on the primitive's material takes precedence over primitive data with the same label, as for "twosided_flag" (see Context::getPrimitiveTwosidedFlag()). The material values are read once,
     * when the reader is constructed, so construct a reader once per label for a pass over the primitives, and construct it again after materials change. Only the materials holding the label are stored,
     * with an index of 4 bytes per material ID, and none when no material holds it.
     *
     * Material data is not read from automatic materials (see Context::isMaterialAutomatic()): they are shared by every primitive with the same color and texture, so data set on them would apply to unrelated
     * primitives. Querying a primitive whose automatic material carries the label raises an error, as does one whose material holds a value of the wrong type. Materials that no queried
     * primitive uses are not checked.
     *
     * Reading is thread safe: get() only reads the Context and the table. The only state get() changes is a count of the primitives whose own value a material value took precedence over (see shadowedCount()).
     *
     * \tparam T Type of the value (one of the primitive data types)
     */
    template<typename T>
    class MaterialFirstDataReader {
    public:
        //! Read the material values of a label
        /**
         * \param[in] context Context holding the primitives and materials
         * \param[in] label Name/label of the material and primitive data
         * \param[in] caller Name of the calling function, used in error messages
         */
        MaterialFirstDataReader(const Context *context, std::string label, std::string caller) : context(context), label(std::move(label)), caller(std::move(caller)) {
            label_ID = DataLabelRegistry::find(this->label);
            on_primitives = context->getPrimitiveDataLabelCount(this->label.c_str()) > 0;
            if (on_primitives && context->getPrimitiveDataType(this->label.c_str()) != detail::DataTypeOf<T>::value) {
                helios_runtime_error("ERROR (" + this->caller + "): Primitive data '" + this->label + "' must be of type " + detail::dataTypeNameOf<T>() + ", but it has type " + detail::dataTypeName(context->getPrimitiveDataType(this->label.c_str())) +
                                     ".");
            }
            if (label_ID == INVALID_DATA_LABEL) {
                return; // the label has never been set on anything
            }
            const std::vector<uint> material_IDs = context->getAllMaterialIDs();
            for (uint materialID: material_IDs) {
                const Material &material = context->getMaterial(materialID);
                if (!material.material_data.exists(label_ID)) {
                    continue;
                }
                if (entry_index.empty()) {
                    entry_index.assign(size_t(material_IDs.back()) + 1, NO_ENTRY);
                }
                Entry entry;
                if (context->isMaterialAutomatic(materialID)) {
                    entry.state = STATE_AUTOMATIC;
                    has_automatic = true;
                } else {
                    const DataStore::Status status = material.material_data.get(label_ID, entry.value);
                    if (status == DataStore::Status::OK) {
                        entry.state = STATE_PRESENT;
                        on_materials = true;
                    } else {
                        entry.state = STATE_INVALID; // raised only if a primitive using the material is queried (see refuseInvalidMaterial())
                        entry.value = T{};
                    }
                }
                entry_index[materialID] = uint32_t(entries.size());
                entries.push_back(std::move(entry));
            }
        }

        MaterialFirstSource get(uint UUID, T &value) const {
            if (entry_index.empty() && !on_primitives) {
                return MaterialFirstSource::NONE;
            }
            return get(UUID, context->getPrimitiveMaterialID(UUID), value);
        }

        //! Read the property of a primitive whose material ID is already known
        /**
         * \param[in] UUID Unique universal identifier of the primitive
         * \param[in] materialID ID of the primitive's material (see Context::getPrimitiveMaterialID())
         * \param[out] value The property's value; left unchanged if the result is MaterialFirstSource::NONE
         * \return Where the value came from
         */
        MaterialFirstSource get(uint UUID, uint materialID, T &value) const {
            if (materialID < entry_index.size() && entry_index[materialID] != NO_ENTRY) {
                const Entry &entry = entries[entry_index[materialID]];
                if (entry.state == STATE_PRESENT) {
                    if (on_primitives && context->doesPrimitiveDataExist(UUID, label.c_str())) {
                        shadowed.fetch_add(1, std::memory_order_relaxed);
                    }
                    value = entry.value;
                    return MaterialFirstSource::MATERIAL;
                }
                if (entry.state == STATE_AUTOMATIC) {
                    refuseAutomaticMaterial(UUID, materialID);
                }
                if (entry.state == STATE_INVALID) {
                    refuseInvalidMaterial(materialID);
                }
            }
            if (on_primitives && context->doesPrimitiveDataExist(UUID, label.c_str())) {
                context->getPrimitiveData(UUID, label.c_str(), value);
                return MaterialFirstSource::PRIMITIVE;
            }
            return MaterialFirstSource::NONE;
        }

        //! Check whether a primitive has the property, on its material or as primitive data
        /**
         * \param[in] UUID Unique universal identifier of the primitive
         * \return True if get() would return a value
         */
        [[nodiscard]] bool exists(uint UUID) const {
            T value{};
            return get(UUID, value) != MaterialFirstSource::NONE;
        }

        //! Check whether any primitive could have the property: some named material or some primitive holds it
        [[nodiscard]] bool anywhere() const {
            return on_materials || on_primitives || has_automatic;
        }

        //! Check whether some named material holds the property
        [[nodiscard]] bool onAnyMaterial() const {
            return on_materials;
        }

        //! Check whether some primitive holds the property as primitive data
        [[nodiscard]] bool onAnyPrimitive() const {
            return on_primitives;
        }

        //! Number of reads so far in which a material value took precedence over the primitive's own value
        [[nodiscard]] size_t shadowedCount() const {
            return shadowed.load(std::memory_order_relaxed);
        }

        //! Name/label of the property
        [[nodiscard]] const std::string &getLabel() const {
            return label;
        }

    private:
        static constexpr uint8_t STATE_ABSENT = 0;
        static constexpr uint8_t STATE_PRESENT = 1;
        static constexpr uint8_t STATE_AUTOMATIC = 2;
        static constexpr uint8_t STATE_INVALID = 3; //!< A value of the wrong type, or none
        static constexpr uint32_t NO_ENTRY = UINT32_MAX;

        struct Entry {
            uint8_t state = STATE_ABSENT;
            T value{};
        };

        void refuseAutomaticMaterial(uint UUID, uint materialID) const {
            helios_runtime_error("ERROR (" + caller + "): Data '" + label + "' is set on the automatically generated material '" + context->getMaterial(materialID).label + "' of primitive #" + std::to_string(UUID) +
                                 ". Automatic and default materials are shared by every primitive with the same color and texture, so the data would apply to unrelated primitives. Assign a named material "
                                 "(Context::addMaterial() and Context::assignMaterialToPrimitive()) and set the data on it, or set it as primitive data.");
        }

        void refuseInvalidMaterial(uint materialID) const {
            const Material &material = context->getMaterial(materialID);
            if (material.material_data.type(label_ID) != detail::DataTypeOf<T>::value) {
                helios_runtime_error("ERROR (" + caller + "): Material data '" + label + "' of material '" + material.label + "' must be of type " + detail::dataTypeNameOf<T>() + ", but it has type " +
                                     detail::dataTypeName(material.material_data.type(label_ID)) + ".");
            }
            helios_runtime_error("ERROR (" + caller + "): Material data '" + label + "' of material '" + material.label + "' holds no value.");
        }
        const Context *context;
        std::string label;
        std::string caller;
        DataLabelID label_ID = INVALID_DATA_LABEL;
        bool on_primitives = false;
        bool on_materials = false;
        bool has_automatic = false;
        std::vector<uint32_t> entry_index; //!< Per material ID, its entry, or NO_ENTRY; empty when no material holds the label
        std::vector<Entry> entries; //!< Of the materials holding the label
        mutable std::atomic<size_t> shadowed{0};
    };

    //! Read one primitive's property that can be set on its material or on the primitive, with the precedence and checks of MaterialFirstDataReader
    /**
     * Suited to reading a few primitives. To read many, construct a MaterialFirstDataReader once instead.
     * \tparam T Type of the value (one of the primitive data types)
     * \param[in] context Context holding the primitive and its material
     * \param[in] UUID Unique universal identifier of the primitive
     * \param[in] label Name/label of the material and primitive data
     * \param[out] value The property's value; left unchanged if the result is MaterialFirstSource::NONE
     * \param[in] caller Name of the calling function, used in error messages
     * \return Where the value came from
     */
    template<typename T>
    MaterialFirstSource getMaterialFirstData(const Context *context, uint UUID, const char *label, T &value, const char *caller) {
        const uint materialID = context->getPrimitiveMaterialID(UUID);
        const Material &material = context->getMaterial(materialID);
        if (material.doesMaterialDataExist(label)) {
            if (context->isMaterialAutomatic(materialID)) {
                helios_runtime_error("ERROR (" + std::string(caller) + "): Data '" + label + "' is set on the automatically generated material '" + material.label + "' of primitive #" + std::to_string(UUID) +
                                     ". Automatic and default materials are shared by every primitive with the same color and texture, so the data would apply to unrelated primitives. Assign a named material "
                                     "(Context::addMaterial() and Context::assignMaterialToPrimitive()) and set the data on it, or set it as primitive data.");
            }
            if (material.getMaterialDataType(label) != detail::DataTypeOf<T>::value) {
                helios_runtime_error("ERROR (" + std::string(caller) + "): Material data '" + label + "' of material '" + material.label + "' must be of type " + detail::dataTypeNameOf<T>() + ".");
            }
            material.getMaterialData(label, value);
            return MaterialFirstSource::MATERIAL;
        }
        if (context->doesPrimitiveDataExist(UUID, label)) {
            context->getPrimitiveData(UUID, label, value);
            return MaterialFirstSource::PRIMITIVE;
        }
        return MaterialFirstSource::NONE;
    }

} // namespace helios

#endif
