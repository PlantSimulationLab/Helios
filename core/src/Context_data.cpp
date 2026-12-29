/**
 * \file "Context_data.cpp" Context primitive data, object data, and global data declarations.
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

#include "Context.h"

using namespace helios;

namespace {
    //! Running sum of up to four components, accumulated in double precision.
    /**
     * A single-precision running sum stops absorbing addends once it is about 2^24 times larger than them, which biases
     * sums, means and areas taken over millions of primitives. The scene-wide reductions accumulate here and convert to
     * single precision once at the end.
     */
    struct ComponentSum {
        double x = 0.0;
        double y = 0.0;
        double z = 0.0;
        double w = 0.0;

        void add(const vec2 &value, double weight = 1.0) {
            x += double(value.x) * weight;
            y += double(value.y) * weight;
        }
        void add(const vec3 &value, double weight = 1.0) {
            x += double(value.x) * weight;
            y += double(value.y) * weight;
            z += double(value.z) * weight;
        }
        void add(const vec4 &value, double weight = 1.0) {
            x += double(value.x) * weight;
            y += double(value.y) * weight;
            z += double(value.z) * weight;
            w += double(value.w) * weight;
        }

        [[nodiscard]] vec2 toVec2(double divisor = 1.0) const {
            return make_vec2(float(x / divisor), float(y / divisor));
        }
        [[nodiscard]] vec3 toVec3(double divisor = 1.0) const {
            return make_vec3(float(x / divisor), float(y / divisor), float(z / divisor));
        }
        [[nodiscard]] vec4 toVec4(double divisor = 1.0) const {
            return make_vec4(float(x / divisor), float(y / divisor), float(z / divisor), float(w / divisor));
        }
    };
} // namespace

void Context::incrementPrimitiveDataLabelCounter(const std::string &primitive_data_label) {
    primitive_data_label_counts[primitive_data_label]++;
}

std::vector<Primitive *> Context::findPrimitivesToSetData(const std::vector<uint> &UUIDs) const {
    std::vector<Primitive *> targets(UUIDs.size(), nullptr);
    bool primitive_missing = false;
#ifdef USE_OPENMP
#pragma omp parallel for reduction(|| : primitive_missing)
#endif
    for (int i = 0; i < (int) UUIDs.size(); ++i) {
        const auto primitive = primitives.find(UUIDs[i]);
        if (primitive == primitives.end()) {
            primitive_missing = true;
        } else {
            targets[i] = primitive->second;
        }
    }
    if (primitive_missing) {
        // An error cannot be raised from inside the parallel loop, and the first missing primitive in the order given is the one to name
        for (size_t i = 0; i < UUIDs.size(); i++) {
            if (targets[i] == nullptr) {
                helios_runtime_error("ERROR (Context::setPrimitiveData): UUID of " + std::to_string(UUIDs[i]) + " does not exist in the Context. No primitive data was set.");
            }
        }
    }
    return targets;
}

void Context::decrementPrimitiveDataLabelCounter(const std::string &primitive_data_label) {
    auto it = primitive_data_label_counts.find(primitive_data_label);
    if (it != primitive_data_label_counts.end() && it->second > 0) {
        it->second--;
        if (it->second == 0) {
            primitive_data_label_counts.erase(it);
            // No primitives hold this data anymore — release the type lock so a
            // subsequent setPrimitiveData() call may register a different type.
            primitive_data_type_registry.erase(primitive_data_label);
        }
    }
}

//----------- VALUE-LEVEL CACHING CONFIGURATION ----------//

void Context::enablePrimitiveDataValueCaching(const std::string &label) {
    cached_primitive_data_labels.insert(label);
}

void Context::disablePrimitiveDataValueCaching(const std::string &label) {
    cached_primitive_data_labels.erase(label);
    // Clear cached values for this label
    primitive_string_value_registry.erase(label);
    primitive_int_value_registry.erase(label);
    primitive_uint_value_registry.erase(label);
}

bool Context::isPrimitiveDataValueCachingEnabled(const std::string &label) const {
    return cached_primitive_data_labels.find(label) != cached_primitive_data_labels.end();
}

void Context::enableObjectDataValueCaching(const std::string &label) {
    cached_object_data_labels.insert(label);
}

void Context::disableObjectDataValueCaching(const std::string &label) {
    cached_object_data_labels.erase(label);
    // Clear cached values for this label
    object_string_value_registry.erase(label);
    object_int_value_registry.erase(label);
    object_uint_value_registry.erase(label);
}

bool Context::isObjectDataValueCachingEnabled(const std::string &label) const {
    return cached_object_data_labels.find(label) != cached_object_data_labels.end();
}


void Context::incrementObjectDataLabelCounter(const std::string &object_data_label) {
    object_data_label_counts[object_data_label]++;
}

void Context::decrementObjectDataLabelCounter(const std::string &object_data_label) {
    auto it = object_data_label_counts.find(object_data_label);
    if (it != object_data_label_counts.end() && it->second > 0) {
        it->second--;
        if (it->second == 0) {
            object_data_label_counts.erase(it);
            // No objects hold this data anymore — release the type lock so a
            // subsequent setObjectData() call may register a different type.
            object_data_type_registry.erase(object_data_label);
        }
    }
}

// ------ Primitive Data -------- //

HeliosDataType Primitive::getPrimitiveDataType(const char *label) const {
    const HeliosDataType type = data_store.type(DataLabelRegistry::find(label));
    if (type == HELIOS_TYPE_UNKNOWN) {
        helios_runtime_error("ERROR (Primitive::getPrimitiveDataType): Primitive data " + std::string(label) + " does not exist for primitive " + std::to_string(UUID));
    }
    return type;
}

HeliosDataType Context::getPrimitiveDataType(const char *label) const {
    const auto it = primitive_data_type_registry.find(label);
    if (it != primitive_data_type_registry.end()) {
        return it->second;
    }
    helios_runtime_error("ERROR (Context::getPrimitiveDataType): Primitive data " + std::string(label) + " does not exist.");
    return HELIOS_TYPE_UNKNOWN; // Should never reach here, but added to avoid compiler warning
}

uint Primitive::getPrimitiveDataSize(const char *label) const {
    const DataLabelID id = DataLabelRegistry::find(label);
    if (!data_store.exists(id)) {
        helios_runtime_error("ERROR (Primitive::getPrimitiveDataSize): Primitive data " + std::string(label) + " does not exist for primitive " + std::to_string(UUID));
    }
    return data_store.size(id);
}

void Primitive::clearPrimitiveData(const char *label) {
    if (data_store.erase(DataLabelRegistry::find(label))) {
        markDirty();
    }
}

bool Primitive::doesPrimitiveDataExist(const char *label) const {
    return data_store.exists(DataLabelRegistry::find(label));
}

std::vector<std::string> Primitive::listPrimitiveData() const {
    return data_store.sortedLabels();
}

void helios::throwDataReadError(const char *function, const char *owner, uint owner_id, const char *label, DataStore::Status status, const char *requested_type) {
    std::string owner_name(owner);
    if (!owner_name.empty()) {
        owner_name[0] = char(std::toupper(owner_name[0]));
    }
    if (status == DataStore::Status::MISSING) {
        helios_runtime_error("ERROR (" + std::string(function) + "): " + owner_name + " data " + std::string(label) + " does not exist for " + owner + " " + std::to_string(owner_id) + ".");
    } else if (status == DataStore::Status::TYPE_MISMATCH) {
        helios_runtime_error("ERROR (" + std::string(function) + "): Attempted to get data for type " + requested_type + ", but data " + std::string(label) + " for " + owner + " " + std::to_string(owner_id) + " does not have type " + requested_type +
                             ".");
    } else {
        helios_runtime_error("ERROR (" + std::string(function) + "): " + owner_name + " data " + std::string(label) + " for " + owner + " " + std::to_string(owner_id) + " holds no values, so a single value cannot be read from it.");
    }
    std::abort(); // not reached: helios_runtime_error() throws
}

HeliosDataType Context::getPrimitiveDataType(uint UUID, const char *label) const {
#ifdef HELIOS_DEBUG
    if (primitives.find(UUID) == primitives.end()) {
        helios_runtime_error("ERROR (Context::getPrimitiveDataType): UUID of " + std::to_string(UUID) + " does not exist in the Context.");
    }
#endif
    return primitives.at(UUID)->getPrimitiveDataType(label);
}

uint Context::getPrimitiveDataSize(uint UUID, const char *label) const {
#ifdef HELIOS_DEBUG
    if (primitives.find(UUID) == primitives.end()) {
        helios_runtime_error("ERROR (Context::getPrimitiveDataSize): UUID of " + std::to_string(UUID) + " does not exist in the Context.");
    }
#endif
    return primitives.at(UUID)->getPrimitiveDataSize(label);
}

bool Context::doesPrimitiveDataExist(uint UUID, const char *label) const {
#ifdef HELIOS_DEBUG
    if (primitives.find(UUID) == primitives.end()) {
        helios_runtime_error("ERROR (Context::doesPrimitiveDataExist): UUID of " + std::to_string(UUID) + " does not exist in the Context.");
    }
#endif
    return primitives.at(UUID)->doesPrimitiveDataExist(label);
}

void Context::clearPrimitiveData(uint UUID, const char *label) {
#ifdef HELIOS_DEBUG
    if (primitives.find(UUID) == primitives.end()) {
        helios_runtime_error("ERROR (Context::getPrimitiveData): UUID of " + std::to_string(UUID) + " does not exist in the Context.");
    }
#endif
    // Handle value registry before clearing if caching is enabled
    std::string label_str = std::string(label);
    if (isPrimitiveDataValueCachingEnabled(label_str) && primitives.at(UUID)->doesPrimitiveDataExist(label)) {
        HeliosDataType data_type = primitives.at(UUID)->getPrimitiveDataType(label);
        if (data_type == HELIOS_TYPE_STRING) {
            std::string cached_value;
            primitives.at(UUID)->getPrimitiveData(label, cached_value);
            decrementPrimitiveValueRegistry(label_str, cached_value);
        } else if (data_type == HELIOS_TYPE_INT) {
            int cached_value;
            primitives.at(UUID)->getPrimitiveData(label, cached_value);
            decrementPrimitiveValueRegistry(label_str, cached_value);
        } else if (data_type == HELIOS_TYPE_UINT) {
            uint cached_value;
            primitives.at(UUID)->getPrimitiveData(label, cached_value);
            decrementPrimitiveValueRegistry(label_str, cached_value);
        }
    }

    if (primitives.at(UUID)->doesPrimitiveDataExist(label)) {
        decrementPrimitiveDataLabelCounter(label);
        markPrimitiveDataModified(label_str);
    }
    primitives.at(UUID)->clearPrimitiveData(label);
}

void Context::clearPrimitiveData(const std::vector<uint> &UUIDs, const char *label) {
    for (unsigned int UUID: UUIDs) {
#ifdef HELIOS_DEBUG
        if (primitives.find(UUID) == primitives.end()) {
            helios_runtime_error("ERROR (Context::getPrimitiveData): UUID of " + std::to_string(UUID) + " does not exist in the Context.");
        }
#endif
        // Handle value registry before clearing if caching is enabled
        std::string label_str = std::string(label);
        if (isPrimitiveDataValueCachingEnabled(label_str) && primitives.at(UUID)->doesPrimitiveDataExist(label)) {
            HeliosDataType data_type = primitives.at(UUID)->getPrimitiveDataType(label);
            if (data_type == HELIOS_TYPE_STRING) {
                std::string cached_value;
                primitives.at(UUID)->getPrimitiveData(label, cached_value);
                decrementPrimitiveValueRegistry(label_str, cached_value);
            } else if (data_type == HELIOS_TYPE_INT) {
                int cached_value;
                primitives.at(UUID)->getPrimitiveData(label, cached_value);
                decrementPrimitiveValueRegistry(label_str, cached_value);
            } else if (data_type == HELIOS_TYPE_UINT) {
                uint cached_value;
                primitives.at(UUID)->getPrimitiveData(label, cached_value);
                decrementPrimitiveValueRegistry(label_str, cached_value);
            }
        }

        if (primitives.at(UUID)->doesPrimitiveDataExist(label)) {
            decrementPrimitiveDataLabelCounter(label);
            markPrimitiveDataModified(label_str);
        }
        primitives.at(UUID)->clearPrimitiveData(label);
    }
}

void Context::clearPrimitiveData(const char *label) {
    // Iterate over every primitive in the Context, including hidden ones, so the
    // label is fully removed and the type registry entry is released.
    std::string label_str(label);
    const bool caching_enabled = isPrimitiveDataValueCachingEnabled(label_str);
    for (const auto &[UUID, primitive]: primitives) {
        if (!primitive->doesPrimitiveDataExist(label)) {
            continue;
        }
        if (caching_enabled) {
            HeliosDataType data_type = primitive->getPrimitiveDataType(label);
            if (data_type == HELIOS_TYPE_STRING) {
                std::string cached_value;
                primitive->getPrimitiveData(label, cached_value);
                decrementPrimitiveValueRegistry(label_str, cached_value);
            } else if (data_type == HELIOS_TYPE_INT) {
                int cached_value;
                primitive->getPrimitiveData(label, cached_value);
                decrementPrimitiveValueRegistry(label_str, cached_value);
            } else if (data_type == HELIOS_TYPE_UINT) {
                uint cached_value;
                primitive->getPrimitiveData(label, cached_value);
                decrementPrimitiveValueRegistry(label_str, cached_value);
            }
        }
        decrementPrimitiveDataLabelCounter(label);
        markPrimitiveDataModified(label_str);
        primitive->clearPrimitiveData(label);
    }
    // Guard against any reference-count drift: the label is gone after this call,
    // so the registry entry must be released even if the counter never reached zero.
    primitive_data_label_counts.erase(label_str);
    primitive_data_type_registry.erase(label_str);
}

void Context::copyPrimitiveData(uint sourceUUID, uint destinationUUID) {

#ifdef HELIOS_DEBUG
    if (primitives.find(sourceUUID) == primitives.end()) {
        helios_runtime_error("ERROR (Context::copyPrimitiveData): Source UUID of " + std::to_string(sourceUUID) + " does not exist in the Context.");
    } else if (primitives.find(destinationUUID) == primitives.end()) {
        helios_runtime_error("ERROR (Context::copyPrimitiveData): Destination UUID of " + std::to_string(destinationUUID) + " does not exist in the Context.");
    }
#endif

    // Resolved once: plants are built by copying prototype primitives, so this runs once per primitive of every leaf in a canopy
    Primitive *source = primitives.at(sourceUUID);
    Primitive *destination = primitives.at(destinationUUID);

    destination->data_store.forEach([&](DataLabelID label, HeliosDataType) {
        const std::string &name = DataLabelRegistry::name(label);
        decrementPrimitiveDataLabelCounter(name);
        markPrimitiveDataModified(name);
    });

    // Copying the store shares its arrays and long strings with the source
    destination->data_store = source->data_store;

    destination->data_store.forEach([&](DataLabelID label, HeliosDataType) {
        const std::string &name = DataLabelRegistry::name(label);
        incrementPrimitiveDataLabelCounter(name);
        markPrimitiveDataModified(name);
    });

    destination->markDirty();
}

void Context::renamePrimitiveData(uint UUID, const char *old_label, const char *new_label) {

#ifdef HELIOS_DEBUG
    if (primitives.find(UUID) == primitives.end()) {
        helios_runtime_error("ERROR (Context::renamePrimitiveData): UUID of " + std::to_string(UUID) + " does not exist in the Context.");
    } else if (!primitives.at(UUID)->doesPrimitiveDataExist(old_label)) {
        helios_runtime_error("ERROR (Context::renamePrimitiveData): Primitive data of " + std::string(old_label) + " does not exist for primitive " + std::to_string(UUID) + ".");
    }
#endif

    duplicatePrimitiveData(UUID, old_label, new_label);
    clearPrimitiveData(UUID, old_label);
    primitives.at(UUID)->markDirty();
}

void Context::duplicatePrimitiveData(uint UUID, const char *old_label, const char *new_label) {

#ifdef HELIOS_DEBUG
    if (primitives.find(UUID) == primitives.end()) {
        helios_runtime_error("ERROR (Context::duplicatePrimitiveData): UUID of " + std::to_string(UUID) + " does not exist in the Context.");
    } else if (!primitives.at(UUID)->doesPrimitiveDataExist(old_label)) {
        helios_runtime_error("ERROR (Context::duplicatePrimitiveData): Primitive data of " + std::string(old_label) + " does not exist for primitive " + std::to_string(UUID) + ".");
    }
#endif

    Primitive *primitive = primitives.at(UUID);
    const DataLabelID old_id = DataLabelRegistry::find(old_label);
    const HeliosDataType type = primitive->data_store.type(old_id);
    if (type == HELIOS_TYPE_UNKNOWN) {
        helios_runtime_error("ERROR (Context::duplicatePrimitiveData): Primitive data of " + std::string(old_label) + " does not exist for primitive " + std::to_string(UUID) + ".");
    }

    if (!primitive->doesPrimitiveDataExist(new_label)) {
        incrementPrimitiveDataLabelCounter(new_label);
    }
    // The label-only Context::getPrimitiveDataType() answers from the Context-wide registry, not from the primitive, so a label introduced here has to be registered there too. Without it the data exists on
    // the primitive while the Context reports the label does not exist, which breaks every caller that resolves a type by label -- writeXML() among them.
    registerOrValidatePrimitiveDataType(new_label, type);
    markPrimitiveDataModified(new_label);
    primitive->data_store.duplicate(old_id, DataLabelRegistry::intern(new_label));
    primitive->markDirty();
}

std::vector<std::string> Context::listPrimitiveData(uint UUID) const {
    return getPrimitivePointer_private(UUID)->listPrimitiveData();
}

void Context::duplicatePrimitiveData(const char *existing_data_label, const char *copy_data_label) {
    const DataLabelID existing_id = DataLabelRegistry::find(existing_data_label);
    if (existing_id == INVALID_DATA_LABEL) {
        return;
    }
    const DataLabelID copy_id = DataLabelRegistry::intern(copy_data_label);
    for (auto &[UUID, primitive]: primitives) {
        const HeliosDataType type = primitive->data_store.type(existing_id);
        if (type == HELIOS_TYPE_UNKNOWN) {
            continue;
        }
        if (!primitive->data_store.exists(copy_id)) {
            incrementPrimitiveDataLabelCounter(copy_data_label);
        }
        registerOrValidatePrimitiveDataType(copy_data_label, type);
        markPrimitiveDataModified(copy_data_label);
        primitive->data_store.duplicate(existing_id, copy_id);
        primitive->markDirty();
    }
}

void Context::calculatePrimitiveDataMean(const std::vector<uint> &UUIDs, const std::string &label, float &mean) const {
    float value;
    double sum = 0.0; // double precision: a float running sum drops addends once it is ~2^24 times larger than them
    size_t count = 0;
    for (uint UUID: UUIDs) {

        if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str()) && getPrimitiveDataType(label.c_str()) == HELIOS_TYPE_FLOAT) {
            getPrimitiveData(UUID, label.c_str(), value);
            sum += value;
            count++;
        }
    }

    if (count == 0) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataMean): No primitives found with primitive data of '" << label << "'. Returning a value of 0." << std::endl;
        mean = 0;
    } else {
        mean = float(sum / double(count));
    }
}

void Context::calculatePrimitiveDataMean(const std::vector<uint> &UUIDs, const std::string &label, double &mean) const {
    double value;
    double sum = 0.f;
    size_t count = 0;
    for (uint UUID: UUIDs) {

        if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str()) && getPrimitiveDataType(label.c_str()) == HELIOS_TYPE_DOUBLE) {
            getPrimitiveData(UUID, label.c_str(), value);
            sum += value;
            count++;
        }
    }

    if (count == 0) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataMean): No primitives found with primitive data of '" << label << "'. Returning a value of 0." << std::endl;
        mean = 0;
    } else {
        mean = sum / float(count);
    }
}

void Context::calculatePrimitiveDataMean(const std::vector<uint> &UUIDs, const std::string &label, helios::vec2 &mean) const {
    vec2 value;
    ComponentSum sum;
    size_t count = 0;
    for (uint UUID: UUIDs) {

        if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str()) && getPrimitiveDataType(label.c_str()) == HELIOS_TYPE_VEC2) {
            getPrimitiveData(UUID, label.c_str(), value);
            sum.add(value);
            count++;
        }
    }

    if (count == 0) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataMean): No primitives found with primitive data of '" << label << "'. Returning a value of 0." << std::endl;
        mean = make_vec2(0, 0);
    } else {
        mean = sum.toVec2(double(count));
    }
}

void Context::calculatePrimitiveDataMean(const std::vector<uint> &UUIDs, const std::string &label, helios::vec3 &mean) const {
    vec3 value;
    ComponentSum sum;
    size_t count = 0;
    for (uint UUID: UUIDs) {

        if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str()) && getPrimitiveDataType(label.c_str()) == HELIOS_TYPE_VEC3) {
            getPrimitiveData(UUID, label.c_str(), value);
            sum.add(value);
            count++;
        }
    }

    if (count == 0) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataMean): No primitives found with primitive data of '" << label << "'. Returning a value of 0." << std::endl;
        mean = make_vec3(0, 0, 0);
    } else {
        mean = sum.toVec3(double(count));
    }
}

void Context::calculatePrimitiveDataMean(const std::vector<uint> &UUIDs, const std::string &label, helios::vec4 &mean) const {
    vec4 value;
    ComponentSum sum;
    size_t count = 0;
    for (uint UUID: UUIDs) {

        if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str()) && getPrimitiveDataType(label.c_str()) == HELIOS_TYPE_VEC4) {
            getPrimitiveData(UUID, label.c_str(), value);
            sum.add(value);
            count++;
        }
    }

    if (count == 0) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataMean): No primitives found with primitive data of '" << label << "'. Returning a value of 0." << std::endl;
        mean = make_vec4(0, 0, 0, 0);
    } else {
        mean = sum.toVec4(double(count));
    }
}

void Context::setObjectDataFromPrimitiveDataMean(uint objID, const std::string &label) {
#ifdef HELIOS_DEBUG
    if (!doesObjectExist(objID)) {
        helios_runtime_error("ERROR (Context::setObjectDataFromPrimitiveDataMean): Object ID of " + std::to_string(objID) + " does not exist in the Context.");
    }
#endif

    // Get primitive UUIDs for this object
    std::vector<uint> UUIDs = getObjectPrimitiveUUIDs(objID);

    if (UUIDs.empty()) {
        helios_runtime_error("ERROR (Context::setObjectDataFromPrimitiveDataMean): Object ID " + std::to_string(objID) + " has no primitive children.");
    }

    // Determine the data type by checking the first primitive that has this data
    HeliosDataType data_type = HELIOS_TYPE_UNKNOWN;
    for (uint UUID: UUIDs) {
        if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str())) {
            data_type = getPrimitiveDataType(label.c_str());
            break;
        }
    }

    if (data_type == HELIOS_TYPE_UNKNOWN) {
        helios_runtime_error("ERROR (Context::setObjectDataFromPrimitiveDataMean): Primitive data '" + label + "' does not exist for any primitives in object " + std::to_string(objID) + ".");
    }

    // Validate data type is supported for mean calculation
    if (data_type != HELIOS_TYPE_FLOAT && data_type != HELIOS_TYPE_DOUBLE && data_type != HELIOS_TYPE_VEC2 && data_type != HELIOS_TYPE_VEC3 && data_type != HELIOS_TYPE_VEC4) {
        helios_runtime_error("ERROR (Context::setObjectDataFromPrimitiveDataMean): Cannot calculate mean for primitive data type. Only float, double, vec2, vec3, and vec4 are supported.");
    }

    // Calculate mean based on data type
    if (data_type == HELIOS_TYPE_FLOAT) {
        float value;
        double sum = 0.0;
        size_t count = 0;
        for (uint UUID: UUIDs) {
            if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str())) {
                getPrimitiveData(UUID, label.c_str(), value);
                sum += value;
                count++;
            }
        }
        if (count == 0) {
            helios_runtime_error("ERROR (Context::setObjectDataFromPrimitiveDataMean): No primitives in object " + std::to_string(objID) + " have primitive data '" + label + "'.");
        }
        float mean = float(sum / double(count));
        setObjectData(objID, label.c_str(), mean);

    } else if (data_type == HELIOS_TYPE_DOUBLE) {
        double value;
        double sum = 0.0;
        size_t count = 0;
        for (uint UUID: UUIDs) {
            if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str())) {
                getPrimitiveData(UUID, label.c_str(), value);
                sum += value;
                count++;
            }
        }
        if (count == 0) {
            helios_runtime_error("ERROR (Context::setObjectDataFromPrimitiveDataMean): No primitives in object " + std::to_string(objID) + " have primitive data '" + label + "'.");
        }
        double mean = sum / double(count);
        setObjectData(objID, label.c_str(), mean);

    } else if (data_type == HELIOS_TYPE_VEC2) {
        vec2 value;
        ComponentSum sum;
        size_t count = 0;
        for (uint UUID: UUIDs) {
            if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str())) {
                getPrimitiveData(UUID, label.c_str(), value);
                sum.add(value);
                count++;
            }
        }
        if (count == 0) {
            helios_runtime_error("ERROR (Context::setObjectDataFromPrimitiveDataMean): No primitives in object " + std::to_string(objID) + " have primitive data '" + label + "'.");
        }
        vec2 mean = sum.toVec2(double(count));
        setObjectData(objID, label.c_str(), mean);

    } else if (data_type == HELIOS_TYPE_VEC3) {
        vec3 value;
        ComponentSum sum;
        size_t count = 0;
        for (uint UUID: UUIDs) {
            if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str())) {
                getPrimitiveData(UUID, label.c_str(), value);
                sum.add(value);
                count++;
            }
        }
        if (count == 0) {
            helios_runtime_error("ERROR (Context::setObjectDataFromPrimitiveDataMean): No primitives in object " + std::to_string(objID) + " have primitive data '" + label + "'.");
        }
        vec3 mean = sum.toVec3(double(count));
        setObjectData(objID, label.c_str(), mean);

    } else if (data_type == HELIOS_TYPE_VEC4) {
        vec4 value;
        ComponentSum sum;
        size_t count = 0;
        for (uint UUID: UUIDs) {
            if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str())) {
                getPrimitiveData(UUID, label.c_str(), value);
                sum.add(value);
                count++;
            }
        }
        if (count == 0) {
            helios_runtime_error("ERROR (Context::setObjectDataFromPrimitiveDataMean): No primitives in object " + std::to_string(objID) + " have primitive data '" + label + "'.");
        }
        vec4 mean = sum.toVec4(double(count));
        setObjectData(objID, label.c_str(), mean);
    }
}

void Context::calculatePrimitiveDataAreaWeightedMean(const std::vector<uint> &UUIDs, const std::string &label, float &awt_mean) const {
    float value, A;
    double sum = 0.0;
    double area = 0.0;
    bool nan_warning = false;
    for (uint UUID: UUIDs) {

        if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str()) && getPrimitiveDataType(label.c_str()) == HELIOS_TYPE_FLOAT) {
            getPrimitiveData(UUID, label.c_str(), value);
            A = getPrimitiveArea(UUID);
            if (std::isnan(A)) {
                nan_warning = true;
                continue;
            }
            sum += double(value) * double(A);
            area += A;
        }
    }

    if (nan_warning) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataAreaWeightedMean): At least one primitive has an area of NaN and was excluded from calculations" << std::endl;
    }
    if (area == 0) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataAreaWeightedMean): No primitives found with primitive data of '" << label << "'. Returning a value of 0." << std::endl;
        awt_mean = 0;
    } else {
        awt_mean = float(sum / area);
    }
}

void Context::calculatePrimitiveDataAreaWeightedMean(const std::vector<uint> &UUIDs, const std::string &label, double &awt_mean) const {
    double value;
    float A;
    double sum = 0.f;
    double area = 0;
    bool nan_warning = false;
    for (uint UUID: UUIDs) {

        if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str()) && getPrimitiveDataType(label.c_str()) == HELIOS_TYPE_DOUBLE) {
            getPrimitiveData(UUID, label.c_str(), value);
            A = getPrimitiveArea(UUID);
            if (std::isnan(A)) {
                nan_warning = true;
                continue;
            }
            sum += value * double(A);
            area += A;
        }
    }

    if (nan_warning) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataAreaWeightedMean): At least one primitive has an area of NaN and was excluded from calculations" << std::endl;
    }
    if (area == 0) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataAreaWeightedMean): No primitives found with primitive data of '" << label << "'. Returning a value of 0." << std::endl;
        awt_mean = 0;
    } else {
        awt_mean = sum / area;
    }
}

void Context::calculatePrimitiveDataAreaWeightedMean(const std::vector<uint> &UUIDs, const std::string &label, helios::vec2 &awt_mean) const {
    vec2 value;
    ComponentSum sum;
    double area = 0.0;
    bool nan_warning = false;
    for (uint UUID: UUIDs) {

        if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str()) && getPrimitiveDataType(label.c_str()) == HELIOS_TYPE_VEC2) {
            getPrimitiveData(UUID, label.c_str(), value);
            float A = getPrimitiveArea(UUID);
            if (std::isnan(A)) {
                nan_warning = true;
                continue;
            }
            sum.add(value, A);
            area += A;
        }
    }

    if (nan_warning) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataAreaWeightedMean): At least one primitive has an area of NaN and was excluded from calculations" << std::endl;
    }
    if (area == 0) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataAreaWeightedMean): No primitives found with primitive data of '" << label << "'. Returning a value of 0." << std::endl;
        awt_mean = make_vec2(0, 0);
    } else {
        awt_mean = sum.toVec2(area);
    }
}

void Context::calculatePrimitiveDataAreaWeightedMean(const std::vector<uint> &UUIDs, const std::string &label, helios::vec3 &awt_mean) const {
    vec3 value;
    ComponentSum sum;
    double area = 0.0;
    bool nan_warning = false;
    for (uint UUID: UUIDs) {

        if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str()) && getPrimitiveDataType(label.c_str()) == HELIOS_TYPE_VEC3) {
            getPrimitiveData(UUID, label.c_str(), value);
            float A = getPrimitiveArea(UUID);
            if (std::isnan(A)) {
                nan_warning = true;
                continue;
            }
            sum.add(value, A);
            area += A;
        }
    }

    if (nan_warning) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataAreaWeightedMean): At least one primitive has an area of NaN and was excluded from calculations" << std::endl;
    }
    if (area == 0) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataAreaWeightedMean): No primitives found with primitive data of '" << label << "'. Returning a value of 0." << std::endl;
        awt_mean = make_vec3(0, 0, 0);
    } else {
        awt_mean = sum.toVec3(area);
    }
}

void Context::calculatePrimitiveDataAreaWeightedMean(const std::vector<uint> &UUIDs, const std::string &label, helios::vec4 &awt_mean) const {
    vec4 value;
    ComponentSum sum;
    double area = 0.0;
    bool nan_warning = false;
    for (uint UUID: UUIDs) {

        if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str()) && getPrimitiveDataType(label.c_str()) == HELIOS_TYPE_VEC4) {
            getPrimitiveData(UUID, label.c_str(), value);
            float A = getPrimitiveArea(UUID);
            if (std::isnan(A)) {
                nan_warning = true;
                continue;
            }
            sum.add(value, A);
            area += A;
        }
    }

    if (nan_warning) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataAreaWeightedMean): At least one primitive has an area of NaN and was excluded from calculations" << std::endl;
    }
    if (area == 0) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataAreaWeightedMean): No primitives found with primitive data of '" << label << "'. Returning a value of 0." << std::endl;
        awt_mean = make_vec4(0, 0, 0, 0);
    } else {
        awt_mean = sum.toVec4(area);
    }
}

void Context::calculatePrimitiveDataSum(const std::vector<uint> &UUIDs, const std::string &label, float &sum) const {

    float value;
    double total = 0.0;
    bool added_to_sum = false;
    for (uint UUID: UUIDs) {

        if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str()) && getPrimitiveDataType(label.c_str()) == HELIOS_TYPE_FLOAT) {
            getPrimitiveData(UUID, label.c_str(), value);
            total += value;
            added_to_sum = true;
        }
    }

    sum = float(total);

    if (!added_to_sum) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataSum): No primitives found with primitive data of '" << label << "'. Returning a value of 0." << std::endl;
    }
}

void Context::calculatePrimitiveDataSum(const std::vector<uint> &UUIDs, const std::string &label, double &sum) const {

    double value;
    sum = 0.f;
    bool added_to_sum = false;
    for (uint UUID: UUIDs) {

        if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str()) && getPrimitiveDataType(label.c_str()) == HELIOS_TYPE_DOUBLE) {
            getPrimitiveData(UUID, label.c_str(), value);
            sum += value;
            added_to_sum = true;
        }
    }

    if (!added_to_sum) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataSum): No primitives found with primitive data of '" << label << "'. Returning a value of 0." << std::endl;
    }
}

void Context::calculatePrimitiveDataSum(const std::vector<uint> &UUIDs, const std::string &label, helios::vec2 &sum) const {

    vec2 value;
    ComponentSum total;
    bool added_to_sum = false;
    for (uint UUID: UUIDs) {

        if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str()) && getPrimitiveDataType(label.c_str()) == HELIOS_TYPE_VEC2) {
            getPrimitiveData(UUID, label.c_str(), value);
            total.add(value);
            added_to_sum = true;
        }
    }

    sum = total.toVec2();

    if (!added_to_sum) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataSum): No primitives found with primitive data of '" << label << "'. Returning a value of 0." << std::endl;
    }
}

void Context::calculatePrimitiveDataSum(const std::vector<uint> &UUIDs, const std::string &label, helios::vec3 &sum) const {

    vec3 value;
    ComponentSum total;
    bool added_to_sum = false;
    for (uint UUID: UUIDs) {

        if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str()) && getPrimitiveDataType(label.c_str()) == HELIOS_TYPE_VEC3) {
            getPrimitiveData(UUID, label.c_str(), value);
            total.add(value);
            added_to_sum = true;
        }
    }

    sum = total.toVec3();

    if (!added_to_sum) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataSum): No primitives found with primitive data of '" << label << "'. Returning a value of 0." << std::endl;
    }
}

void Context::calculatePrimitiveDataSum(const std::vector<uint> &UUIDs, const std::string &label, helios::vec4 &sum) const {

    vec4 value;
    ComponentSum total;
    bool added_to_sum = false;
    for (uint UUID: UUIDs) {

        if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str()) && getPrimitiveDataType(label.c_str()) == HELIOS_TYPE_VEC4) {
            getPrimitiveData(UUID, label.c_str(), value);
            total.add(value);
            added_to_sum = true;
        }
    }

    sum = total.toVec4();

    if (!added_to_sum) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataSum): No primitives found with primitive data of '" << label << "'. Returning a value of 0." << std::endl;
    }
}

void Context::calculatePrimitiveDataAreaWeightedSum(const std::vector<uint> &UUIDs, const std::string &label, float &awt_sum) const {

    float value;
    double total = 0.0;
    bool added_to_sum = false;
    bool nan_warning = false;
    for (uint UUID: UUIDs) {

        if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str()) && getPrimitiveDataType(label.c_str()) == HELIOS_TYPE_FLOAT) {
            float area = getPrimitiveArea(UUID);
            if (std::isnan(area)) {
                nan_warning = true;
                continue;
            }
            getPrimitiveData(UUID, label.c_str(), value);
            total += double(value) * double(area);
            added_to_sum = true;
        }
    }

    awt_sum = float(total);

    if (!added_to_sum) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataAreaWeightedSum): No primitives found with primitive data of '" << label << "'. Returning a value of 0." << std::endl;
    } else if (nan_warning) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataAreaWeightedSum): At least one primitive has an area of NaN and was excluded from calculations" << std::endl;
    }
}

void Context::calculatePrimitiveDataAreaWeightedSum(const std::vector<uint> &UUIDs, const std::string &label, double &awt_sum) const {

    double value;
    awt_sum = 0.f;
    bool added_to_sum = false;
    bool nan_warning = false;
    for (uint UUID: UUIDs) {

        if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str()) && getPrimitiveDataType(label.c_str()) == HELIOS_TYPE_DOUBLE) {
            float area = getPrimitiveArea(UUID);
            if (std::isnan(area)) {
                nan_warning = true;
                continue;
            }
            getPrimitiveData(UUID, label.c_str(), value);
            awt_sum += value * area;
            added_to_sum = true;
        }
    }

    if (!added_to_sum) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataAreaWeightedSum): No primitives found with primitive data of '" << label << "'. Returning a value of 0." << std::endl;
    } else if (nan_warning) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataAreaWeightedSum): At least one primitive has an area of NaN and was excluded from calculations" << std::endl;
    }
}

void Context::calculatePrimitiveDataAreaWeightedSum(const std::vector<uint> &UUIDs, const std::string &label, helios::vec2 &awt_sum) const {

    vec2 value;
    ComponentSum total;
    bool added_to_sum = false;
    bool nan_warning = false;
    for (uint UUID: UUIDs) {

        if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str()) && getPrimitiveDataType(label.c_str()) == HELIOS_TYPE_VEC2) {
            float area = getPrimitiveArea(UUID);
            if (std::isnan(area)) {
                nan_warning = true;
                continue;
            }
            getPrimitiveData(UUID, label.c_str(), value);
            total.add(value, area);
            added_to_sum = true;
        }
    }

    awt_sum = total.toVec2();

    if (!added_to_sum) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataAreaWeightedSum): No primitives found with primitive data of '" << label << "'. Returning a value of 0." << std::endl;
    } else if (nan_warning) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataAreaWeightedSum): At least one primitive has an area of NaN and was excluded from calculations" << std::endl;
    }
}

void Context::calculatePrimitiveDataAreaWeightedSum(const std::vector<uint> &UUIDs, const std::string &label, helios::vec3 &awt_sum) const {

    vec3 value;
    ComponentSum total;
    bool added_to_sum = false;
    bool nan_warning = false;
    for (uint UUID: UUIDs) {

        if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str()) && getPrimitiveDataType(label.c_str()) == HELIOS_TYPE_VEC3) {
            float area = getPrimitiveArea(UUID);
            if (std::isnan(area)) {
                nan_warning = true;
                continue;
            }
            getPrimitiveData(UUID, label.c_str(), value);
            total.add(value, area);
            added_to_sum = true;
        }
    }

    awt_sum = total.toVec3();

    if (!added_to_sum) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataAreaWeightedSum): No primitives found with primitive data of '" << label << "'. Returning a value of 0." << std::endl;
    } else if (nan_warning) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataAreaWeightedSum): At least one primitive has an area of NaN and was excluded from calculations" << std::endl;
    }
}

void Context::calculatePrimitiveDataAreaWeightedSum(const std::vector<uint> &UUIDs, const std::string &label, helios::vec4 &awt_sum) const {

    vec4 value;
    ComponentSum total;
    bool added_to_sum = false;
    bool nan_warning = false;
    for (uint UUID: UUIDs) {

        if (doesPrimitiveExist(UUID) && doesPrimitiveDataExist(UUID, label.c_str()) && getPrimitiveDataType(label.c_str()) == HELIOS_TYPE_VEC4) {
            float area = getPrimitiveArea(UUID);
            if (std::isnan(area)) {
                nan_warning = true;
                continue;
            }
            getPrimitiveData(UUID, label.c_str(), value);
            total.add(value, area);
            added_to_sum = true;
        }
    }

    awt_sum = total.toVec4();

    if (!added_to_sum) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataAreaWeightedSum): No primitives found with primitive data of '" << label << "'. Returning a value of 0." << std::endl;
    } else if (nan_warning) {
        std::cerr << "WARNING (Context::calculatePrimitiveDataAreaWeightedSum): At least one primitive has an area of NaN and was excluded from calculations" << std::endl;
    }
}

void Context::scalePrimitiveData(const std::vector<uint> &UUIDs, const std::string &label, float scaling_factor) {

    markPrimitiveDataModified(label);

    const DataLabelID label_id = DataLabelRegistry::find(label);
    uint primitives_not_exist = 0;
    uint primitive_data_not_exist = 0;
    for (uint UUID: UUIDs) {
        if (!doesPrimitiveExist(UUID)) {
            primitives_not_exist++;
            continue;
        }
        Primitive *primitive = primitives.at(UUID);
        const HeliosDataType data_type = primitive->data_store.type(label_id);
        if (data_type == HELIOS_TYPE_UNKNOWN) {
            primitive_data_not_exist++;
            continue;
        }
        uint32_t count = 0;
        if (data_type == HELIOS_TYPE_FLOAT) {
            float *values = primitive->data_store.mutableValues<float>(label_id, count);
            for (uint32_t i = 0; i < count; i++) {
                values[i] *= scaling_factor;
            }
        } else if (data_type == HELIOS_TYPE_DOUBLE) {
            double *values = primitive->data_store.mutableValues<double>(label_id, count);
            for (uint32_t i = 0; i < count; i++) {
                values[i] *= scaling_factor;
            }
        } else if (data_type == HELIOS_TYPE_VEC2) {
            vec2 *values = primitive->data_store.mutableValues<vec2>(label_id, count);
            for (uint32_t i = 0; i < count; i++) {
                values[i].x *= scaling_factor;
                values[i].y *= scaling_factor;
            }
        } else if (data_type == HELIOS_TYPE_VEC3) {
            vec3 *values = primitive->data_store.mutableValues<vec3>(label_id, count);
            for (uint32_t i = 0; i < count; i++) {
                values[i].x *= scaling_factor;
                values[i].y *= scaling_factor;
                values[i].z *= scaling_factor;
            }
        } else if (data_type == HELIOS_TYPE_VEC4) {
            vec4 *values = primitive->data_store.mutableValues<vec4>(label_id, count);
            for (uint32_t i = 0; i < count; i++) {
                values[i].x *= scaling_factor;
                values[i].y *= scaling_factor;
                values[i].z *= scaling_factor;
                values[i].w *= scaling_factor;
            }
        } else {
            helios_runtime_error("ERROR (Context::scalePrimitiveData): This operation only supports primitive data of type float, double, vec2, vec3, and vec4.");
        }
        primitive->markDirty();
    }

    if (primitives_not_exist > 0) {
        std::cerr << "WARNING (Context::scalePrimitiveData): " << primitives_not_exist << " of " << UUIDs.size() << " from the input UUID vector did not exist." << std::endl;
    }
    if (primitive_data_not_exist > 0) {
        std::cerr << "WARNING (Context::scalePrimitiveData): Primitive data did not exist for " << primitive_data_not_exist << " primitives, and thus no scaling was applied." << std::endl;
    }
}

void Context::scalePrimitiveData(const std::string &label, float scaling_factor) {
    scalePrimitiveData(getAllUUIDs(), label, scaling_factor);
}

template<typename T>
void Context::incrementPrimitiveDataValues(const std::vector<uint> &UUIDs, const char *label, T increment, const char *type_name) {

    markPrimitiveDataModified(label);

    WarningAggregator warnings;
    const DataLabelID label_id = DataLabelRegistry::find(label);

    for (uint UUID: UUIDs) {

        if (!doesPrimitiveDataExist(UUID, label)) {
            helios_runtime_error("ERROR (Context::incrementPrimitiveData): Primitive data " + std::string(label) + " does not exist in the Context for primitive " + std::to_string(UUID) + ".");
        }

        Primitive *primitive = primitives.at(UUID);
        if (primitive->data_store.type(label_id) == detail::DataTypeOf<T>::value) {
            uint32_t count = 0;
            T *values = primitive->data_store.mutableValues<T>(label_id, count);
            for (uint32_t i = 0; i < count; i++) {
                values[i] += increment;
            }
            primitive->markDirty();
        } else {
            warnings.addWarning("increment_type_mismatch", "Attempted to increment primitive data for type " + std::string(type_name) + ", but data '" + std::string(label) + "' does not have type " + type_name + ".");
        }
    }

    warnings.report(std::cerr);
}

void Context::incrementPrimitiveData(const std::vector<uint> &UUIDs, const char *label, int increment) {
    incrementPrimitiveDataValues(UUIDs, label, increment, "int");
}

void Context::incrementPrimitiveData(const std::vector<uint> &UUIDs, const char *label, uint increment) {
    incrementPrimitiveDataValues(UUIDs, label, increment, "uint");
}

void Context::incrementPrimitiveData(const std::vector<uint> &UUIDs, const char *label, float increment) {
    incrementPrimitiveDataValues(UUIDs, label, increment, "float");
}

void Context::incrementPrimitiveData(const std::vector<uint> &UUIDs, const char *label, double increment) {
    incrementPrimitiveDataValues(UUIDs, label, increment, "double");
}

void Context::aggregatePrimitiveDataSum(const std::vector<uint> &UUIDs, const std::vector<std::string> &primitive_data_labels, const std::string &result_primitive_data_label) {

    uint primitives_not_exist = 0;
    uint primitive_data_not_exist = 0;

    float data_float = 0;
    double data_double = 0;
    uint data_uint = 0;
    int data_int = 0;
    int2 data_int2;
    int3 data_int3;
    int4 data_int4;
    vec2 data_vec2;
    vec3 data_vec3;
    vec4 data_vec4;

    for (uint UUID: UUIDs) {
        if (!doesPrimitiveExist(UUID)) {
            primitives_not_exist++;
            continue;
        }

        HeliosDataType data_type;

        bool init_type = false;
        for (const auto &label: primitive_data_labels) {

            if (!doesPrimitiveDataExist(UUID, label.c_str())) {
                continue;
            }

            HeliosDataType data_type_current = getPrimitiveDataType(label.c_str());
            if (!init_type) {
                data_type = data_type_current;
                init_type = true;
            } else {
                if (data_type != data_type_current) {
                    helios_runtime_error("ERROR (Context::aggregatePrimitiveDataSum): Primitive data types are not consistent for UUID " + std::to_string(UUID));
                }
            }

            if (data_type_current == HELIOS_TYPE_FLOAT) {
                float data;
                primitives.at(UUID)->getPrimitiveData(label.c_str(), data);
                data_float += data;
            } else if (data_type_current == HELIOS_TYPE_DOUBLE) {
                double data;
                primitives.at(UUID)->getPrimitiveData(label.c_str(), data);
                data_double += data;
            } else if (data_type_current == HELIOS_TYPE_VEC2) {
                vec2 data;
                primitives.at(UUID)->getPrimitiveData(label.c_str(), data);
                data_vec2 = data_vec2 + data;
            } else if (data_type_current == HELIOS_TYPE_VEC3) {
                vec3 data;
                primitives.at(UUID)->getPrimitiveData(label.c_str(), data);
                data_vec3 = data_vec3 + data;
            } else if (data_type_current == HELIOS_TYPE_VEC4) {
                vec4 data;
                primitives.at(UUID)->getPrimitiveData(label.c_str(), data);
                data_vec4 = data_vec4 + data;
            } else if (data_type_current == HELIOS_TYPE_INT) {
                int data;
                primitives.at(UUID)->getPrimitiveData(label.c_str(), data);
                data_int = data_int + data;
            } else if (data_type_current == HELIOS_TYPE_UINT) {
                uint data;
                primitives.at(UUID)->getPrimitiveData(label.c_str(), data);
                data_uint = data_uint + data;
            } else if (data_type_current == HELIOS_TYPE_INT2) {
                int2 data;
                primitives.at(UUID)->getPrimitiveData(label.c_str(), data);
                data_int2 = data_int2 + data;
            } else if (data_type_current == HELIOS_TYPE_INT3) {
                int3 data;
                primitives.at(UUID)->getPrimitiveData(label.c_str(), data);
                data_int3 = data_int3 + data;
            } else if (data_type_current == HELIOS_TYPE_INT4) {
                int4 data;
                primitives.at(UUID)->getPrimitiveData(label.c_str(), data);
                data_int4 = data_int4 + data;
            } else {
                helios_runtime_error("ERROR (Context::aggregatePrimitiveDataSum): This operation is not supported for string primitive data types.");
            }
        }

        if (!init_type) {
            primitive_data_not_exist++;
            continue;
        } else if (data_type == HELIOS_TYPE_FLOAT) {
            setPrimitiveData(UUID, result_primitive_data_label.c_str(), data_float);
            data_float = 0;
        } else if (data_type == HELIOS_TYPE_DOUBLE) {
            setPrimitiveData(UUID, result_primitive_data_label.c_str(), data_double);
            data_double = 0;
        } else if (data_type == HELIOS_TYPE_VEC2) {
            setPrimitiveData(UUID, result_primitive_data_label.c_str(), data_vec2);
            data_vec2 = make_vec2(0, 0);
        } else if (data_type == HELIOS_TYPE_VEC3) {
            setPrimitiveData(UUID, result_primitive_data_label.c_str(), data_vec3);
            data_vec3 = make_vec3(0, 0, 0);
        } else if (data_type == HELIOS_TYPE_VEC4) {
            setPrimitiveData(UUID, result_primitive_data_label.c_str(), data_vec4);
            data_vec4 = make_vec4(0, 0, 0, 0);
        } else if (data_type == HELIOS_TYPE_INT) {
            setPrimitiveData(UUID, result_primitive_data_label.c_str(), data_int);
            data_int = 0;
        } else if (data_type == HELIOS_TYPE_UINT) {
            setPrimitiveData(UUID, result_primitive_data_label.c_str(), data_uint);
            data_uint = 0;
        } else if (data_type == HELIOS_TYPE_INT2) {
            setPrimitiveData(UUID, result_primitive_data_label.c_str(), data_int2);
            data_int2 = make_int2(0, 0);
        } else if (data_type == HELIOS_TYPE_INT3) {
            setPrimitiveData(UUID, result_primitive_data_label.c_str(), data_int3);
            data_int3 = make_int3(0, 0, 0);
        } else if (data_type == HELIOS_TYPE_INT4) {
            setPrimitiveData(UUID, result_primitive_data_label.c_str(), data_int4);
            data_int4 = make_int4(0, 0, 0, 0);
        }
    }

    if (primitives_not_exist > 0) {
        std::cerr << "WARNING (Context::aggregatePrimitiveDataSum): " << primitives_not_exist << " of " << UUIDs.size() << " from the input UUID vector did not exist." << std::endl;
    }
    if (primitive_data_not_exist > 0) {
        std::cerr << "WARNING (Context::aggregatePrimitiveDataSum): Primitive data did not exist for " << primitive_data_not_exist
                  << " primitives, and thus no scaling summation was performed and new primitive data was not created for this primitive." << std::endl;
    }
}

void Context::aggregatePrimitiveDataProduct(const std::vector<uint> &UUIDs, const std::vector<std::string> &primitive_data_labels, const std::string &result_primitive_data_label) {

    uint primitives_not_exist = 0;
    uint primitive_data_not_exist = 0;

    float data_float = 0;
    double data_double = 0;
    uint data_uint = 0;
    int data_int = 0;
    int2 data_int2;
    int3 data_int3;
    int4 data_int4;
    vec2 data_vec2;
    vec3 data_vec3;
    vec4 data_vec4;

    for (uint UUID: UUIDs) {
        if (!doesPrimitiveExist(UUID)) {
            primitives_not_exist++;
            continue;
        }

        HeliosDataType data_type;

        bool init_type = false;
        int i = 0;
        for (const auto &label: primitive_data_labels) {

            if (!doesPrimitiveDataExist(UUID, label.c_str())) {
                continue;
            }

            HeliosDataType data_type_current = getPrimitiveDataType(label.c_str());
            if (!init_type) {
                data_type = data_type_current;
                init_type = true;
            } else {
                if (data_type != data_type_current) {
                    helios_runtime_error("ERROR (Context::aggregatePrimitiveDataProduct): Primitive data types are not consistent for UUID " + std::to_string(UUID));
                }
            }

            if (data_type_current == HELIOS_TYPE_FLOAT) {
                float data;
                primitives.at(UUID)->getPrimitiveData(label.c_str(), data);
                if (i == 0) {
                    data_float = data;
                } else {
                    data_float *= data;
                }
            } else if (data_type_current == HELIOS_TYPE_DOUBLE) {
                double data;
                primitives.at(UUID)->getPrimitiveData(label.c_str(), data);
                if (i == 0) {
                    data_double = data;
                } else {
                    data_double *= data;
                }
            } else if (data_type_current == HELIOS_TYPE_VEC2) {
                vec2 data;
                primitives.at(UUID)->getPrimitiveData(label.c_str(), data);
                if (i == 0) {
                    data_vec2 = data;
                } else {
                    data_vec2.x *= data.x;
                    data_vec2.y *= data.y;
                }
            } else if (data_type_current == HELIOS_TYPE_VEC3) {
                vec3 data;
                primitives.at(UUID)->getPrimitiveData(label.c_str(), data);
                if (i == 0) {
                    data_vec3 = data;
                } else {
                    data_vec3.x *= data.x;
                    data_vec3.y *= data.y;
                    data_vec3.z *= data.z;
                }
            } else if (data_type_current == HELIOS_TYPE_VEC4) {
                vec4 data;
                primitives.at(UUID)->getPrimitiveData(label.c_str(), data);
                if (i == 0) {
                    data_vec4 = data;
                } else {
                    data_vec4.x *= data.x;
                    data_vec4.y *= data.y;
                    data_vec4.z *= data.z;
                    data_vec4.w *= data.w;
                }
            } else if (data_type_current == HELIOS_TYPE_INT) {
                int data;
                primitives.at(UUID)->getPrimitiveData(label.c_str(), data);
                if (i == 0) {
                    data_int = data;
                } else {
                    data_int = data_int * data;
                }
            } else if (data_type_current == HELIOS_TYPE_UINT) {
                uint data;
                primitives.at(UUID)->getPrimitiveData(label.c_str(), data);
                if (i == 0) {
                    data_uint = data;
                } else {
                    data_uint = data_uint * data;
                }
            } else if (data_type_current == HELIOS_TYPE_INT2) {
                int2 data;
                primitives.at(UUID)->getPrimitiveData(label.c_str(), data);
                if (i == 0) {
                    data_int2 = data;
                } else {
                    data_int2.x *= data.x;
                    data_int2.y *= data.y;
                }
            } else if (data_type_current == HELIOS_TYPE_INT3) {
                int3 data;
                primitives.at(UUID)->getPrimitiveData(label.c_str(), data);
                if (i == 0) {
                    data_int3 = data;
                } else {
                    data_int3.x *= data.x;
                    data_int3.y *= data.y;
                    data_int3.z *= data.z;
                }
            } else if (data_type_current == HELIOS_TYPE_INT4) {
                int4 data;
                primitives.at(UUID)->getPrimitiveData(label.c_str(), data);
                if (i == 0) {
                    data_int4 = data;
                } else {
                    data_int4.x *= data.x;
                    data_int4.y *= data.y;
                    data_int4.z *= data.z;
                    data_int4.w *= data.w;
                }
            } else {
                helios_runtime_error("ERROR (Context::aggregatePrimitiveDataProduct): This operation is not supported for string primitive data types.");
            }
            i++;
        }

        if (!init_type) {
            primitive_data_not_exist++;
            continue;
        } else if (data_type == HELIOS_TYPE_FLOAT) {
            setPrimitiveData(UUID, result_primitive_data_label.c_str(), data_float);
        } else if (data_type == HELIOS_TYPE_DOUBLE) {
            setPrimitiveData(UUID, result_primitive_data_label.c_str(), data_double);
        } else if (data_type == HELIOS_TYPE_VEC2) {
            setPrimitiveData(UUID, result_primitive_data_label.c_str(), data_vec2);
        } else if (data_type == HELIOS_TYPE_VEC3) {
            setPrimitiveData(UUID, result_primitive_data_label.c_str(), data_vec3);
        } else if (data_type == HELIOS_TYPE_VEC4) {
            setPrimitiveData(UUID, result_primitive_data_label.c_str(), data_vec4);
        } else if (data_type == HELIOS_TYPE_INT) {
            setPrimitiveData(UUID, result_primitive_data_label.c_str(), data_int);
        } else if (data_type == HELIOS_TYPE_UINT) {
            setPrimitiveData(UUID, result_primitive_data_label.c_str(), data_uint);
        } else if (data_type == HELIOS_TYPE_INT2) {
            setPrimitiveData(UUID, result_primitive_data_label.c_str(), data_int2);
        } else if (data_type == HELIOS_TYPE_INT3) {
            setPrimitiveData(UUID, result_primitive_data_label.c_str(), data_int3);
        } else if (data_type == HELIOS_TYPE_INT4) {
            setPrimitiveData(UUID, result_primitive_data_label.c_str(), data_int4);
        }
    }

    if (primitives_not_exist > 0) {
        std::cerr << "WARNING (Context::aggregatePrimitiveDataProduct): " << primitives_not_exist << " of " << UUIDs.size() << " from the input UUID vector did not exist." << std::endl;
    }
    if (primitive_data_not_exist > 0) {
        std::cerr << "WARNING (Context::aggregatePrimitiveDataProduct): Primitive data did not exist for " << primitive_data_not_exist
                  << " primitives, and thus no multiplication was performed and new primitive data was not created for this primitive." << std::endl;
    }
}


float Context::sumPrimitiveSurfaceArea(const std::vector<uint> &UUIDs) const {

    bool primitive_warning = false;
    bool nan_warning = false;
    double area = 0.0; // double precision so that small primitives are not lost beside a large running total
    for (uint UUID: UUIDs) {

        float A = getPrimitiveArea(UUID);

        if (std::isnan(A)) {
            nan_warning = true;
            continue;
        }

        if (doesPrimitiveExist(UUID)) {
            area += A;
        } else {
            primitive_warning = true;
        }
    }

    if (primitive_warning) {
        std::cerr << "WARNING (Context::sumPrimitiveSurfaceArea): One or more primitives reference in the UUID vector did not exist." << std::endl;
    } else if (nan_warning) {
        std::cerr << "WARNING (Context::sumPrimitiveSurfaceArea): One or more primitives had an area of NaN." << std::endl;
    }

    return float(area);
}

float Context::sumAreaIndexPrimitives_private(const std::vector<uint> &UUIDs, const std::string &argument_name) const {

    // Validate before summing. Context::sumPrimitiveSurfaceArea() queries the primitive area before checking that the
    // primitive exists, so a stale UUID must be rejected here rather than passed through to it.
    for (uint UUID: UUIDs) {
        if (!doesPrimitiveExist(UUID)) {
            helios_runtime_error("ERROR (Context::calculateAreaIndex): Primitive with UUID of " + std::to_string(UUID) + " given in '" + argument_name + "' does not exist in the Context.");
        }
        if (getPrimitiveType(UUID) == PRIMITIVE_TYPE_VOXEL) {
            helios_runtime_error("ERROR (Context::calculateAreaIndex): Primitive with UUID of " + std::to_string(UUID) + " given in '" + argument_name +
                                 "' is a voxel. The area of a voxel is its total enclosing surface area rather than a one-sided area, and cannot contribute to an area index.");
        }
    }

    return sumPrimitiveSurfaceArea(UUIDs);
}

float Context::calculateAreaIndex(const std::vector<uint> &leaf_UUIDs) const {
    // Note the explicit empty vector: a braced initializer here would resolve to the float (ground area) overload.
    return calculateAreaIndex(leaf_UUIDs, std::vector<uint>{});
}

float Context::calculateAreaIndex(const std::vector<uint> &leaf_UUIDs, float ground_area) const {
    return calculateAreaIndex(leaf_UUIDs, std::vector<uint>{}, ground_area);
}

float Context::calculateAreaIndex(const std::vector<uint> &leaf_UUIDs, const std::vector<uint> &wood_UUIDs) const {

    if (leaf_UUIDs.empty() && wood_UUIDs.empty()) {
        helios_runtime_error("ERROR (Context::calculateAreaIndex): No primitives were given. An area index is undefined without leaf or woody primitives.");
    }

    if (getPrimitiveCount() == 0) {
        helios_runtime_error("ERROR (Context::calculateAreaIndex): The Context contains no primitives, so the ground area basis is undefined.");
    }

    // The ground area basis is the horizontal footprint of the whole domain, which is the same extent the radiation
    // model derives when enforcing a periodic boundary.
    vec2 xbounds, ybounds, zbounds;
    getDomainBoundingBox(xbounds, ybounds, zbounds);

    float x_extent = xbounds.y - xbounds.x;
    float y_extent = ybounds.y - ybounds.x;

    // A scene lying in a single vertical plane has no horizontal extent in one direction. Rotating a
    // primitive into that plane leaves a small floating-point residue rather than an exactly zero
    // span, so compare against the scale of the domain rather than against zero.
    float extent_tolerance = 1e-6f * std::max(x_extent, y_extent);
    if (x_extent <= extent_tolerance || y_extent <= extent_tolerance) {
        helios_runtime_error("ERROR (Context::calculateAreaIndex): The domain bounding box has no horizontal extent in at least one direction (x extent of " + std::to_string(x_extent) + ", y extent of " + std::to_string(y_extent) +
                             "), so the ground area basis is undefined. This occurs when all primitives in the Context lie in a single vertical plane. Supply the ground area explicitly instead.");
    }

    float ground_area = x_extent * y_extent;

    return calculateAreaIndex(leaf_UUIDs, wood_UUIDs, ground_area);
}

float Context::calculateAreaIndex(const std::vector<uint> &leaf_UUIDs, const std::vector<uint> &wood_UUIDs, float ground_area) const {

    if (leaf_UUIDs.empty() && wood_UUIDs.empty()) {
        helios_runtime_error("ERROR (Context::calculateAreaIndex): No primitives were given. An area index is undefined without leaf or woody primitives.");
    }

    if (ground_area <= 0.f) {
        helios_runtime_error("ERROR (Context::calculateAreaIndex): The ground area basis must be positive, but a value of " + std::to_string(ground_area) + " was given.");
    }

    float leaf_area = sumAreaIndexPrimitives_private(leaf_UUIDs, "leaf_UUIDs");

    // A tube or cone encloses the branch it represents, so its primitives sum to the full surface of the cylinder.
    // Beer's law requires the projected area, which is one half of that.
    float wood_area = 0.5f * sumAreaIndexPrimitives_private(wood_UUIDs, "wood_UUIDs");

    return (leaf_area + wood_area) / ground_area;
}

std::vector<uint> Context::filterPrimitivesByData(const std::vector<uint> &UUIDs, const std::string &primitive_data_label, float filter_value, const std::string &comparator) const {

    if (comparator != "==" && comparator != ">" && comparator != "<" && comparator != ">=" && comparator != "<=") {
        helios_runtime_error("ERROR (Context::filterPrimitivesByData): Invalid comparator. Must be one of '==', '>', '<', '>=', or '<='.");
    }

    std::vector<uint> UUIDs_out = UUIDs;
    for (std::size_t p = UUIDs.size(); p-- > 0;) {
        uint UUID = UUIDs_out.at(p);
        if (doesPrimitiveDataExist(UUID, primitive_data_label.c_str()) && getPrimitiveDataType(primitive_data_label.c_str()) == HELIOS_TYPE_FLOAT) {
            float data;
            getPrimitiveData(UUID, primitive_data_label.c_str(), data);
            if (comparator == "==" && data == filter_value) {
                continue;
            }
            if (comparator == ">" && data > filter_value) {
                continue;
            }
            if (comparator == "<" && data < filter_value) {
                continue;
            }
            if (comparator == ">=" && data >= filter_value) {
                continue;
            }
            if (comparator == "<=" && data <= filter_value) {
                continue;
            }

            std::swap(UUIDs_out.at(p), UUIDs_out.back());
            UUIDs_out.pop_back();
        } else {
            std::swap(UUIDs_out.at(p), UUIDs_out.back());
            UUIDs_out.pop_back();
        }
    }

    return UUIDs_out;
}

std::vector<uint> Context::filterPrimitivesByData(const std::vector<uint> &UUIDs, const std::string &primitive_data_label, double filter_value, const std::string &comparator) const {

    if (comparator != "==" && comparator != ">" && comparator != "<" && comparator != ">=" && comparator != "<=") {
        helios_runtime_error("ERROR (Context::filterPrimitivesByData): Invalid comparator. Must be one of '==', '>', '<', '>=', or '<='.");
    }

    std::vector<uint> UUIDs_out = UUIDs;
    for (std::size_t p = UUIDs.size(); p-- > 0;) {
        uint UUID = UUIDs_out.at(p);
        if (doesPrimitiveDataExist(UUID, primitive_data_label.c_str()) && getPrimitiveDataType(primitive_data_label.c_str()) == HELIOS_TYPE_DOUBLE) {
            double data;
            getPrimitiveData(UUID, primitive_data_label.c_str(), data);
            if (comparator == "==" && data == filter_value) {
                continue;
            }
            if (comparator == ">" && data > filter_value) {
                continue;
            }
            if (comparator == "<" && data < filter_value) {
                continue;
            }
            if (comparator == ">=" && data >= filter_value) {
                continue;
            }
            if (comparator == "<=" && data <= filter_value) {
                continue;
            }

            std::swap(UUIDs_out.at(p), UUIDs_out.back());
            UUIDs_out.pop_back();
        } else {
            std::swap(UUIDs_out.at(p), UUIDs_out.back());
            UUIDs_out.pop_back();
        }
    }

    return UUIDs_out;
}

std::vector<uint> Context::filterPrimitivesByData(const std::vector<uint> &UUIDs, const std::string &primitive_data_label, int filter_value, const std::string &comparator) const {

    if (comparator != "==" && comparator != ">" && comparator != "<" && comparator != ">=" && comparator != "<=") {
        helios_runtime_error("ERROR (Context::filterPrimitivesByData): Invalid comparator. Must be one of '==', '>', '<', '>=', or '<='.");
    }

    std::vector<uint> UUIDs_out = UUIDs;
    for (std::size_t p = UUIDs.size(); p-- > 0;) {
        uint UUID = UUIDs_out.at(p);
        if (doesPrimitiveDataExist(UUID, primitive_data_label.c_str()) && getPrimitiveDataType(primitive_data_label.c_str()) == HELIOS_TYPE_INT) {
            int data;
            getPrimitiveData(UUID, primitive_data_label.c_str(), data);
            if (comparator == "==" && data == filter_value) {
                continue;
            }
            if (comparator == ">" && data > filter_value) {
                continue;
            }
            if (comparator == "<" && data < filter_value) {
                continue;
            }
            if (comparator == ">=" && data >= filter_value) {
                continue;
            }
            if (comparator == "<=" && data <= filter_value) {
                continue;
            }

            std::swap(UUIDs_out.at(p), UUIDs_out.back());
            UUIDs_out.pop_back();
        } else {
            std::swap(UUIDs_out.at(p), UUIDs_out.back());
            UUIDs_out.pop_back();
        }
    }

    return UUIDs_out;
}

std::vector<uint> Context::filterPrimitivesByData(const std::vector<uint> &UUIDs, const std::string &primitive_data_label, uint filter_value, const std::string &comparator) const {

    if (comparator != "==" && comparator != ">" && comparator != "<" && comparator != ">=" && comparator != "<=") {
        helios_runtime_error("ERROR (Context::filterPrimitivesByData): Invalid comparator. Must be one of '==', '>', '<', '>=', or '<='.");
    }

    std::vector<uint> UUIDs_out = UUIDs;
    for (std::size_t p = UUIDs.size(); p-- > 0;) {
        uint UUID = UUIDs_out.at(p);
        if (doesPrimitiveDataExist(UUID, primitive_data_label.c_str()) && getPrimitiveDataType(primitive_data_label.c_str()) == HELIOS_TYPE_UINT) {
            uint data;
            getPrimitiveData(UUID, primitive_data_label.c_str(), data);
            if (comparator == "==" && data == filter_value) {
                continue;
            }
            if (comparator == ">" && data > filter_value) {
                continue;
            }
            if (comparator == "<" && data < filter_value) {
                continue;
            }
            if (comparator == ">=" && data >= filter_value) {
                continue;
            }
            if (comparator == "<=" && data <= filter_value) {
                continue;
            }

            std::swap(UUIDs_out.at(p), UUIDs_out.back());
            UUIDs_out.pop_back();
        } else {
            std::swap(UUIDs_out.at(p), UUIDs_out.back());
            UUIDs_out.pop_back();
        }
    }

    return UUIDs_out;
}

std::vector<uint> Context::filterPrimitivesByData(const std::vector<uint> &UUIDs, const std::string &primitive_data_label, const std::string &filter_value) const {

    std::vector<uint> UUIDs_out = UUIDs;
    for (std::size_t p = UUIDs.size(); p-- > 0;) {
        uint UUID = UUIDs_out.at(p);
        if (doesPrimitiveDataExist(UUID, primitive_data_label.c_str()) && getPrimitiveDataType(primitive_data_label.c_str()) == HELIOS_TYPE_STRING) {
            std::string data;
            getPrimitiveData(UUID, primitive_data_label.c_str(), data);
            if (data != filter_value) {
                std::swap(UUIDs_out.at(p), UUIDs_out.back());
                UUIDs_out.pop_back();
            }
        } else {
            std::swap(UUIDs_out.at(p), UUIDs_out.back());
            UUIDs_out.pop_back();
        }
    }

    return UUIDs_out;
}

//------ Object Data ------- //

HeliosDataType Context::getObjectDataType(uint objID, const char *label) const {
#ifdef HELIOS_DEBUG
    if (objects.find(objID) == objects.end()) {
        helios_runtime_error("ERROR (Context::getObjectDataType): objID of " + std::to_string(objID) + " does not exist in the Context.");
    }
#endif
    return objects.at(objID)->getObjectDataType(label);
}

HeliosDataType Context::getObjectDataType(const char *label) const {
    const auto it = object_data_type_registry.find(label);
    if (it != object_data_type_registry.end()) {
        return it->second;
    }
    helios_runtime_error("ERROR (Context::getObjectDataType): Object data " + std::string(label) + " does not exist.");
    return HELIOS_TYPE_UNKNOWN; // This line will never be reached, but is needed to avoid compiler warnings.
}

uint Context::getObjectDataSize(uint objID, const char *label) const {
#ifdef HELIOS_DEBUG
    if (objects.find(objID) == objects.end()) {
        helios_runtime_error("ERROR (Context::getObjectDataSize): objID of " + std::to_string(objID) + " does not exist in the Context.");
    }
#endif
    return objects.at(objID)->getObjectDataSize(label);
}

bool Context::doesObjectDataExist(uint objID, const char *label) const {
#ifdef HELIOS_DEBUG
    if (objects.find(objID) == objects.end()) {
        helios_runtime_error("ERROR (Context::doesObjectDataExist): objID of " + std::to_string(objID) + " does not exist in the Context.");
    }
#endif
    return objects.at(objID)->doesObjectDataExist(label);
}

void Context::copyObjectData(uint source_objID, uint destination_objID) {

#ifdef HELIOS_DEBUG
    if (objects.find(source_objID) == objects.end()) {
        helios_runtime_error("ERROR (Context::copyObjectData): Source object ID of " + std::to_string(source_objID) + " does not exist in the Context.");
    } else if (objects.find(destination_objID) == objects.end()) {
        helios_runtime_error("ERROR (Context::copyObjectData): Destination object ID of " + std::to_string(destination_objID) + " does not exist in the Context.");
    }
#endif

    CompoundObject *source = objects.at(source_objID);
    CompoundObject *destination = objects.at(destination_objID);

    destination->object_data.forEach([&](DataLabelID label, HeliosDataType) {
        decrementObjectDataLabelCounter(DataLabelRegistry::name(label));
        markObjectDataModified(DataLabelRegistry::name(label));
    });

    // Copying the store shares its arrays and long strings with the source
    destination->object_data = source->object_data;

    destination->object_data.forEach([&](DataLabelID label, HeliosDataType) {
        incrementObjectDataLabelCounter(DataLabelRegistry::name(label));
        markObjectDataModified(DataLabelRegistry::name(label));
    });
}

void Context::duplicateObjectData(uint objID, const char *old_label, const char *new_label) {

#ifdef HELIOS_DEBUG
    if (objects.find(objID) == objects.end()) {
        helios_runtime_error("ERROR (Context::duplicateObjectData): Object ID of " + std::to_string(objID) + " does not exist in the Context.");
    } else if (!doesObjectDataExist(objID, old_label)) {
        helios_runtime_error("ERROR (Context::duplicateObjectData): Object ID of " + std::to_string(objID) + " does not have data with label " + std::string(old_label) + ".");
    }
#endif

    CompoundObject *object = objects.at(objID);
    const DataLabelID old_id = DataLabelRegistry::find(old_label);
    const HeliosDataType type = object->object_data.type(old_id);
    if (type == HELIOS_TYPE_UNKNOWN) {
        helios_runtime_error("ERROR (Context::duplicateObjectData): Object ID of " + std::to_string(objID) + " does not have data with label " + std::string(old_label) + ".");
    }

    if (!object->doesObjectDataExist(new_label)) {
        incrementObjectDataLabelCounter(new_label);
    }
    // The label-only Context::getObjectDataType() answers from the Context-wide registry, not from the object, so a label introduced here has to be registered there too, as duplicatePrimitiveData() does.
    // Without it the data exists on the object while the Context reports the label does not exist, and the label is free to take a value of another type on a different object.
    registerOrValidateObjectDataType(new_label, type);
    object->object_data.duplicate(old_id, DataLabelRegistry::intern(new_label));
}

void Context::renameObjectData(uint objID, const char *old_label, const char *new_label) {

#ifdef HELIOS_DEBUG
    if (objects.find(objID) == objects.end()) {
        helios_runtime_error("ERROR (Context::renameObjectData): Object ID of " + std::to_string(objID) + " does not exist in the Context.");
    } else if (!doesObjectDataExist(objID, old_label)) {
        helios_runtime_error("ERROR (Context::renameObjectData): Object ID of " + std::to_string(objID) + " does not have data with label " + std::string(old_label) + ".");
    }
#endif

    duplicateObjectData(objID, old_label, new_label);
    clearObjectData(objID, old_label);
}

void Context::clearObjectData(uint objID, const char *label) {
#ifdef HELIOS_DEBUG
    if (objects.find(objID) == objects.end()) {
        helios_runtime_error("ERROR (Context::clearObjectData): objID of " + std::to_string(objID) + " does not exist in the Context.");
    }
#endif
    // Handle value registry before clearing if caching is enabled
    std::string label_str = std::string(label);
    if (isObjectDataValueCachingEnabled(label_str) && objects.at(objID)->doesObjectDataExist(label)) {
        HeliosDataType data_type = objects.at(objID)->getObjectDataType(label);
        if (data_type == HELIOS_TYPE_STRING) {
            std::string cached_value;
            objects.at(objID)->getObjectData(label, cached_value);
            decrementObjectValueRegistry(label_str, cached_value);
        } else if (data_type == HELIOS_TYPE_INT) {
            int cached_value;
            objects.at(objID)->getObjectData(label, cached_value);
            decrementObjectValueRegistry(label_str, cached_value);
        } else if (data_type == HELIOS_TYPE_UINT) {
            uint cached_value;
            objects.at(objID)->getObjectData(label, cached_value);
            decrementObjectValueRegistry(label_str, cached_value);
        }
    }

    if (objects.at(objID)->doesObjectDataExist(label)) {
        decrementObjectDataLabelCounter(label);
        markObjectDataModified(label_str);
    }
    objects.at(objID)->clearObjectData(label);
}

void Context::clearObjectData(const std::vector<uint> &objIDs, const char *label) {
    std::string label_str = std::string(label);
    for (uint objID: objIDs) {
#ifdef HELIOS_DEBUG
        if (objects.find(objID) == objects.end()) {
            helios_runtime_error("ERROR (Context::clearObjectData): objID of " + std::to_string(objID) + " does not exist in the Context.");
        }
#endif
        // Handle value registry before clearing if caching is enabled
        if (isObjectDataValueCachingEnabled(label_str) && objects.at(objID)->doesObjectDataExist(label)) {
            HeliosDataType data_type = objects.at(objID)->getObjectDataType(label);
            if (data_type == HELIOS_TYPE_STRING) {
                std::string cached_value;
                objects.at(objID)->getObjectData(label, cached_value);
                decrementObjectValueRegistry(label_str, cached_value);
            } else if (data_type == HELIOS_TYPE_INT) {
                int cached_value;
                objects.at(objID)->getObjectData(label, cached_value);
                decrementObjectValueRegistry(label_str, cached_value);
            } else if (data_type == HELIOS_TYPE_UINT) {
                uint cached_value;
                objects.at(objID)->getObjectData(label, cached_value);
                decrementObjectValueRegistry(label_str, cached_value);
            }
        }

        if (objects.at(objID)->doesObjectDataExist(label)) {
            decrementObjectDataLabelCounter(label);
            markObjectDataModified(label_str);
        }
        objects.at(objID)->clearObjectData(label);
    }
}

void Context::clearObjectData(const char *label) {
    // Iterate over every object in the Context, including hidden ones, so the
    // label is fully removed and the type registry entry is released.
    std::string label_str(label);
    const bool caching_enabled = isObjectDataValueCachingEnabled(label_str);
    for (const auto &[objID, object]: objects) {
        if (!object->doesObjectDataExist(label)) {
            continue;
        }
        if (caching_enabled) {
            HeliosDataType data_type = object->getObjectDataType(label);
            if (data_type == HELIOS_TYPE_STRING) {
                std::string cached_value;
                object->getObjectData(label, cached_value);
                decrementObjectValueRegistry(label_str, cached_value);
            } else if (data_type == HELIOS_TYPE_INT) {
                int cached_value;
                object->getObjectData(label, cached_value);
                decrementObjectValueRegistry(label_str, cached_value);
            } else if (data_type == HELIOS_TYPE_UINT) {
                uint cached_value;
                object->getObjectData(label, cached_value);
                decrementObjectValueRegistry(label_str, cached_value);
            }
        }
        decrementObjectDataLabelCounter(label);
        markObjectDataModified(label_str);
        object->clearObjectData(label);
    }
    object_data_label_counts.erase(label_str);
    object_data_type_registry.erase(label_str);
}

std::vector<std::string> Context::listObjectData(uint ObjID) const {
    return getObjectPointer_private(ObjID)->listObjectData();
}

HeliosDataType CompoundObject::getObjectDataType(const char *label) const {
    const HeliosDataType type = object_data.type(DataLabelRegistry::find(label));
    if (type == HELIOS_TYPE_UNKNOWN) {
        helios_runtime_error("ERROR (CompoundObject::getObjectDataType): Object data " + std::string(label) + " does not exist for object " + std::to_string(OID));
    }
    return type;
}

uint CompoundObject::getObjectDataSize(const char *label) const {
    const DataLabelID id = DataLabelRegistry::find(label);
    if (!object_data.exists(id)) {
        helios_runtime_error("ERROR (CompoundObject::getObjectDataSize): Object data " + std::string(label) + " does not exist for object " + std::to_string(OID));
    }
    return object_data.size(id);
}

void CompoundObject::clearObjectData(const char *label) {
    object_data.erase(DataLabelRegistry::find(label));
}

bool CompoundObject::doesObjectDataExist(const char *label) const {
    return object_data.exists(DataLabelRegistry::find(label));
}

std::vector<std::string> CompoundObject::listObjectData() const {
    return object_data.sortedLabels();
}

std::vector<uint> Context::filterObjectsByData(const std::vector<uint> &objIDs, const std::string &object_data_label, float filter_value, const std::string &comparator) const {

    if (comparator != "==" && comparator != ">" && comparator != "<" && comparator != ">=" && comparator != "<=") {
        helios_runtime_error("ERROR (Context::filterObjectsByData): Invalid comparator. Must be one of '==', '>', '<', '>=', or '<='.");
    }

    std::vector<uint> objIDs_out = objIDs;
    for (std::size_t p = objIDs.size(); p-- > 0;) {
        uint objID = objIDs_out.at(p);
        if (doesObjectDataExist(objID, object_data_label.c_str()) && getObjectDataType(object_data_label.c_str()) == HELIOS_TYPE_FLOAT) {
            float data;
            getObjectData(objID, object_data_label.c_str(), data);
            if (comparator == "==" && data == filter_value) {
                continue;
            } else if (comparator == ">" && data > filter_value) {
                continue;
            } else if (comparator == "<" && data < filter_value) {
                continue;
            } else if (comparator == ">=" && data >= filter_value) {
                continue;
            } else if (comparator == "<=" && data <= filter_value) {
                continue;
            }

            std::swap(objIDs_out.at(p), objIDs_out.back());
            objIDs_out.pop_back();
        } else {
            std::swap(objIDs_out.at(p), objIDs_out.back());
            objIDs_out.pop_back();
        }
    }

    return objIDs_out;
}

std::vector<uint> Context::filterObjectsByData(const std::vector<uint> &objIDs, const std::string &object_data_label, double filter_value, const std::string &comparator) const {

    if (comparator != "==" && comparator != ">" && comparator != "<" && comparator != ">=" && comparator != "<=") {
        helios_runtime_error("ERROR (Context::filterObjectsByData): Invalid comparator. Must be one of '==', '>', '<', '>=', or '<='.");
    }

    std::vector<uint> objIDs_out = objIDs;
    for (std::size_t p = objIDs.size(); p-- > 0;) {
        uint objID = objIDs_out.at(p);
        if (doesObjectDataExist(objID, object_data_label.c_str()) && getObjectDataType(object_data_label.c_str()) == HELIOS_TYPE_DOUBLE) {
            double data;
            getObjectData(objID, object_data_label.c_str(), data);
            if (comparator == "==" && data == filter_value) {
                continue;
            } else if (comparator == ">" && data > filter_value) {
                continue;
            } else if (comparator == "<" && data < filter_value) {
                continue;
            } else if (comparator == ">=" && data >= filter_value) {
                continue;
            } else if (comparator == "<=" && data <= filter_value) {
                continue;
            }

            std::swap(objIDs_out.at(p), objIDs_out.back());
            objIDs_out.pop_back();
        } else {
            std::swap(objIDs_out.at(p), objIDs_out.back());
            objIDs_out.pop_back();
        }
    }

    return objIDs_out;
}

std::vector<uint> Context::filterObjectsByData(const std::vector<uint> &objIDs, const std::string &object_data_label, int filter_value, const std::string &comparator) const {

    if (comparator != "==" && comparator != ">" && comparator != "<" && comparator != ">=" && comparator != "<=") {
        helios_runtime_error("ERROR (Context::filterObjectsByData): Invalid comparator. Must be one of '==', '>', '<', '>=', or '<='.");
    }

    std::vector<uint> objIDs_out = objIDs;
    for (std::size_t p = objIDs.size(); p-- > 0;) {
        uint objID = objIDs_out.at(p);
        if (doesObjectDataExist(objID, object_data_label.c_str()) && getObjectDataType(object_data_label.c_str()) == HELIOS_TYPE_INT) {
            int data;
            getObjectData(objID, object_data_label.c_str(), data);
            if (comparator == "==" && data == filter_value) {
                continue;
            } else if (comparator == ">" && data > filter_value) {
                continue;
            } else if (comparator == "<" && data < filter_value) {
                continue;
            } else if (comparator == ">=" && data >= filter_value) {
                continue;
            } else if (comparator == "<=" && data <= filter_value) {
                continue;
            }

            std::swap(objIDs_out.at(p), objIDs_out.back());
            objIDs_out.pop_back();
        } else {
            std::swap(objIDs_out.at(p), objIDs_out.back());
            objIDs_out.pop_back();
        }
    }

    return objIDs_out;
}

std::vector<uint> Context::filterObjectsByData(const std::vector<uint> &objIDs, const std::string &object_data_label, uint filter_value, const std::string &comparator) const {

    if (comparator != "==" && comparator != ">" && comparator != "<" && comparator != ">=" && comparator != "<=") {
        helios_runtime_error("ERROR (Context::filterObjectsByData): Invalid comparator. Must be one of '==', '>', '<', '>=', or '<='.");
    }

    std::vector<uint> objIDs_out = objIDs;
    for (std::size_t p = objIDs.size(); p-- > 0;) {
        uint objID = objIDs_out.at(p);
        if (doesObjectDataExist(objID, object_data_label.c_str()) && getObjectDataType(object_data_label.c_str()) == HELIOS_TYPE_UINT) {
            uint data;
            getObjectData(objID, object_data_label.c_str(), data);
            if (comparator == "==" && data == filter_value) {
                continue;
            } else if (comparator == ">" && data > filter_value) {
                continue;
            } else if (comparator == "<" && data < filter_value) {
                continue;
            } else if (comparator == ">=" && data >= filter_value) {
                continue;
            } else if (comparator == "<=" && data <= filter_value) {
                continue;
            }

            std::swap(objIDs_out.at(p), objIDs_out.back());
            objIDs_out.pop_back();
        } else {
            std::swap(objIDs_out.at(p), objIDs_out.back());
            objIDs_out.pop_back();
        }
    }

    return objIDs_out;
}

std::vector<uint> Context::filterObjectsByData(const std::vector<uint> &objIDs, const std::string &object_data_label, const std::string &filter_value) const {

    std::vector<uint> objIDs_out = objIDs;
    for (std::size_t p = objIDs.size(); p-- > 0;) {
        uint objID = objIDs_out.at(p);
        if (doesObjectDataExist(objID, object_data_label.c_str()) && getObjectDataType(object_data_label.c_str()) == HELIOS_TYPE_STRING) {
            std::string data;
            getObjectData(objID, object_data_label.c_str(), data);
            if (data != filter_value) {
                std::swap(objIDs_out.at(p), objIDs_out.back());
                objIDs_out.pop_back();
            }
        } else {
            std::swap(objIDs_out.at(p), objIDs_out.back());
            objIDs_out.pop_back();
        }
    }

    return objIDs_out;
}

// -------- Global Data ---------- //

void Context::renameGlobalData(const char *old_label, const char *new_label) {

    if (!doesGlobalDataExist(old_label)) {
        helios_runtime_error("ERROR (Context::duplicateGlobalData): Global data " + std::string(old_label) + " does not exist in the Context.");
    }

    duplicateGlobalData(old_label, new_label);
    clearGlobalData(old_label);
}

void Context::duplicateGlobalData(const char *old_label, const char *new_label) {

    if (!doesGlobalDataExist(old_label)) {
        helios_runtime_error("ERROR (Context::duplicateGlobalData): Global data " + std::string(old_label) + " does not exist in the Context.");
    }

    HeliosDataType type = getGlobalDataType(old_label);

    if (type == HELIOS_TYPE_INT) {
        std::vector<int> gdata;
        getGlobalData(old_label, gdata);
        setGlobalData(new_label, gdata);
    } else if (type == HELIOS_TYPE_UINT) {
        std::vector<uint> gdata;
        getGlobalData(old_label, gdata);
        setGlobalData(new_label, gdata);
    } else if (type == HELIOS_TYPE_FLOAT) {
        std::vector<float> gdata;
        getGlobalData(old_label, gdata);
        setGlobalData(new_label, gdata);
    } else if (type == HELIOS_TYPE_DOUBLE) {
        std::vector<double> gdata;
        getGlobalData(old_label, gdata);
        setGlobalData(new_label, gdata);
    } else if (type == HELIOS_TYPE_VEC2) {
        std::vector<vec2> gdata;
        getGlobalData(old_label, gdata);
        setGlobalData(new_label, gdata);
    } else if (type == HELIOS_TYPE_VEC3) {
        std::vector<vec3> gdata;
        getGlobalData(old_label, gdata);
        setGlobalData(new_label, gdata);
    } else if (type == HELIOS_TYPE_VEC4) {
        std::vector<vec4> gdata;
        getGlobalData(old_label, gdata);
        setGlobalData(new_label, gdata);
    } else if (type == HELIOS_TYPE_INT2) {
        std::vector<int2> gdata;
        getGlobalData(old_label, gdata);
        setGlobalData(new_label, gdata);
    } else if (type == HELIOS_TYPE_INT3) {
        std::vector<int3> gdata;
        getGlobalData(old_label, gdata);
        setGlobalData(new_label, gdata);
    } else if (type == HELIOS_TYPE_INT4) {
        std::vector<int4> gdata;
        getGlobalData(old_label, gdata);
        setGlobalData(new_label, gdata);
    } else if (type == HELIOS_TYPE_STRING) {
        std::vector<std::string> gdata;
        getGlobalData(old_label, gdata);
        setGlobalData(new_label, gdata);
    } else {
        assert(false);
    }
}

void Context::clearGlobalData(const char *label) {

    if (doesGlobalDataExist(label)) {
        globaldata.erase(label);
    }
}

HeliosDataType Context::getGlobalDataType(const char *label) const {

    if (!doesGlobalDataExist(label)) {
        helios_runtime_error("ERROR (Context::getGlobalDataType): Global data " + std::string(label) + " does not exist in the Context.");
    }

    return globaldata.at(label).type;
}

size_t Context::getGlobalDataSize(const char *label) const {

    if (!doesGlobalDataExist(label)) {
        helios_runtime_error("ERROR (Context::getGlobalDataSize): Global data " + std::string(label) + " does not exist in the Context.");
    }

    return globaldata.at(label).size;
}

uint64_t Context::getGlobalDataVersion(const char *label) const {

    if (!doesGlobalDataExist(label)) {
        return 0; // Return 0 for non-existent data (consistent with version = 0 initialization)
    }

    return globaldata.at(label).version;
}

std::vector<std::string> Context::listGlobalData() const {

    std::vector<std::string> labels;
    labels.reserve(globaldata.size());
    for (const auto &[label, data]: globaldata) {
        labels.push_back(label);
    }

    return labels;
}

std::vector<std::string> Context::listAllPrimitiveDataLabels() const {
    std::vector<std::string> labels;
    labels.reserve(primitive_data_label_counts.size());
    for (const auto &[label, count]: primitive_data_label_counts) {
        if (count > 0) {
            labels.push_back(label);
        }
    }
    return labels;
}


std::vector<std::string> Context::listAllObjectDataLabels() const {
    std::vector<std::string> labels;
    labels.reserve(object_data_label_counts.size());
    for (const auto &[label, count]: object_data_label_counts) {
        if (count > 0) {
            labels.push_back(label);
        }
    }
    return labels;
}

bool Context::doesGlobalDataExist(const char *label) const {
    return globaldata.find(std::string(label)) != globaldata.end();
}

void Context::incrementGlobalData(const char *label, int increment) {

    if (!doesGlobalDataExist(label)) {
        helios_runtime_error("ERROR (Context::incrementGlobalData): Global data " + std::string(label) + " does not exist in the Context.");
    }

    uint size = getGlobalDataSize(label);

    if (globaldata.at(label).type == HELIOS_TYPE_INT) {
        for (uint i = 0; i < size; i++) {
            globaldata.at(label).global_data_int.at(i) += increment;
        }
        globaldata.at(label).version = ++global_data_version_counter;
    } else {
        std::cerr << "WARNING (Context::incrementGlobalData): Attempted to increment global data for type int, but data '" << label << "' does not have type int." << std::endl;
    }
}

void Context::incrementGlobalData(const char *label, uint increment) {

    if (!doesGlobalDataExist(label)) {
        helios_runtime_error("ERROR (Context::incrementGlobalData): Global data " + std::string(label) + " does not exist in the Context.");
    }

    uint size = getGlobalDataSize(label);

    if (globaldata.at(label).type == HELIOS_TYPE_UINT) {
        for (uint i = 0; i < size; i++) {
            globaldata.at(label).global_data_uint.at(i) += increment;
        }
        globaldata.at(label).version = ++global_data_version_counter;
    } else {
        std::cerr << "WARNING (Context::incrementGlobalData): Attempted to increment global data for type uint, but data '" << label << "' does not have type uint." << std::endl;
    }
}

void Context::incrementGlobalData(const char *label, float increment) {

    if (!doesGlobalDataExist(label)) {
        helios_runtime_error("ERROR (Context::incrementGlobalData): Global data " + std::string(label) + " does not exist in the Context.");
    }

    uint size = getGlobalDataSize(label);

    if (globaldata.at(label).type == HELIOS_TYPE_FLOAT) {
        for (uint i = 0; i < size; i++) {
            globaldata.at(label).global_data_float.at(i) += increment;
        }
        globaldata.at(label).version = ++global_data_version_counter;
    } else {
        std::cerr << "WARNING (Context::incrementGlobalData): Attempted to increment global data for type float, but data '" << label << "' does not have type float." << std::endl;
    }
}

void Context::incrementGlobalData(const char *label, double increment) {

    if (!doesGlobalDataExist(label)) {
        helios_runtime_error("ERROR (Context::incrementGlobalData): Global data " + std::string(label) + " does not exist in the Context.");
    }

    uint size = getGlobalDataSize(label);

    if (globaldata.at(label).type == HELIOS_TYPE_DOUBLE) {
        for (uint i = 0; i < size; i++) {
            globaldata.at(label).global_data_double.at(i) += increment;
        }
        globaldata.at(label).version = ++global_data_version_counter;
    } else {
        std::cerr << "WARNING (Context::incrementGlobalData): Attempted to increment global data for type double, but data '" << label << "' does not have type double." << std::endl;
    }
}

std::string Context::dataTypeToString(HeliosDataType type) const {
    switch (type) {
        case HELIOS_TYPE_INT:
            return "int";
        case HELIOS_TYPE_UINT:
            return "uint";
        case HELIOS_TYPE_FLOAT:
            return "float";
        case HELIOS_TYPE_DOUBLE:
            return "double";
        case HELIOS_TYPE_VEC2:
            return "vec2";
        case HELIOS_TYPE_VEC3:
            return "vec3";
        case HELIOS_TYPE_VEC4:
            return "vec4";
        case HELIOS_TYPE_INT2:
            return "int2";
        case HELIOS_TYPE_INT3:
            return "int3";
        case HELIOS_TYPE_INT4:
            return "int4";
        case HELIOS_TYPE_STRING:
            return "string";
        case HELIOS_TYPE_BOOL:
            return "bool";
        case HELIOS_TYPE_UNKNOWN:
            return "unknown";
        default:
            return "undefined";
    }
}

bool Context::isTypeCastingSupported(HeliosDataType from_type, HeliosDataType to_type) const {
    // Support casting between numeric types only
    const std::set<HeliosDataType> numeric_types = {HELIOS_TYPE_INT, HELIOS_TYPE_UINT, HELIOS_TYPE_FLOAT, HELIOS_TYPE_DOUBLE};

    return (numeric_types.count(from_type) > 0 && numeric_types.count(to_type) > 0);
}
