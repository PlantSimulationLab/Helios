/**
 * \file "Context.cpp" Context declarations.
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

Context::Context() {

    install_out_of_memory_handler();

    //---- ALL DEFAULT VALUES ARE SET HERE ----//

    sim_date = make_Date(1, 6, 2000);

    sim_time = make_Time(12, 0);

    sim_location = make_Location(38.55, 121.76, 8);

    // --- Initialize random number generator ---- //

    unsigned seed = std::chrono::system_clock::now().time_since_epoch().count();
    generator.seed(seed);

    // --- Set Geometry as `Clean' --- //

    currentUUID = 0;

    currentObjectID = 1; // object ID of 0 is reserved for default object

    // --- Initialize Material System --- //

    currentMaterialID = 0;

    // Create default material (ID = 0) with reserved label
    Material default_material(0, DEFAULT_MATERIAL_LABEL, make_RGBAcolor(0, 0, 0, 1), "", false);
    materials[0] = default_material;
    material_label_to_id[DEFAULT_MATERIAL_LABEL] = 0;
    currentMaterialID = 1; // Next material will be ID 1
}

void Context::seedRandomGenerator(uint seed) {
    generator.seed(seed);
    // The normal distribution keeps the second value of each pair it makes; drop one made before this seed
    unif_distribution.reset();
    norm_distribution.reset();
}

std::minstd_rand0 *Context::getRandomGenerator() {
    return &generator;
}

// Asset directory registration system removed - now using HELIOS_BUILD resolution

std::filesystem::path Context::resolveFilePath(const std::string &filename) const {
    // Use the global helios::resolveFilePath function which implements HELIOS_BUILD resolution
    return helios::resolveFilePath(filename);
}

void Context::addTexture(const char *texture_file) {
    if (textures.find(texture_file) == textures.end()) { // texture has not already been added

        // texture must have type PNG or JPEG
        const std::string &fn = texture_file;
        const std::string &ext = getFileExtension(fn);
        if (ext != ".png" && ext != ".PNG" && ext != ".jpg" && ext != ".jpeg" && ext != ".JPG" && ext != ".JPEG") {
            helios_runtime_error("ERROR (Context::addTexture): Texture file " + fn + " is not PNG or JPEG format.");
        } else if (!doesTextureFileExist(texture_file)) {
            helios_runtime_error("ERROR (Context::addTexture): Texture file " + std::string(texture_file) + " does not exist.");
        }

        // Use unified path resolution
        auto resolved_path = resolveFilePath(texture_file);
        textures.emplace(texture_file, Texture(resolved_path.string().c_str()));
    }
}

bool Context::doesTextureFileExist(const char *texture_file) const {
    try {
        auto resolved_path = resolveFilePath(texture_file);
        return std::filesystem::exists(resolved_path);
    } catch (const std::runtime_error &) {
        return false;
    }
}

bool Context::validateTextureFileExtenstion(const char *texture_file) const {
    const std::string &fn = texture_file;
    const std::string &ext = getFileExtension(fn);
    if (ext != ".png" && ext != ".PNG" && ext != ".jpg" && ext != ".jpeg" && ext != ".JPG" && ext != ".JPEG") {
        return false;
    } else {
        return true;
    }
}

Texture::Texture(const char *texture_file) {
    filename = texture_file;

    //------ determine if transparency channel exists ---------//

    // check if texture file has extension ".png". The extension is compared in lower case because texture file validation accepts ".PNG" as well; compared as given, an upper-case PNG was handed to the JPEG reader below.
    std::string ext = getFileExtension(filename);
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char character) { return std::tolower(character); });
    if (ext != ".png") {
        hastransparencychannel = false;
    } else {
        hastransparencychannel = PNGHasAlpha(filename.c_str());
    }

    //-------- load transparency channel (if exists) ------------//

    if (ext == ".png") {
        transparencydata = readPNGAlpha(filename);
        image_resolution = make_int2(int(transparencydata.front().size()), int(transparencydata.size()));
    } else {
        image_resolution = getImageResolutionJPEG(texture_file);
    }

    //-------- determine solid fraction --------------//

    if (hastransparencychannel) {
        size_t p = 0.f;
        for (auto &j: transparencydata) {
            for (bool transparency: j) {
                if (transparency) {
                    p += 1;
                }
            }
        }
        float sf = float(p) / float(transparencydata.size() * transparencydata.front().size());
        if (std::isnan(sf)) {
            sf = 0.f;
        }
        solidfraction = sf;
    } else {
        solidfraction = 1.f;
    }
}

std::string Texture::getTextureFile() const {
    return filename;
}

helios::int2 Texture::getImageResolution() const {
    return image_resolution;
}

bool Texture::hasTransparencyChannel() const {
    return hastransparencychannel;
}

const std::vector<std::vector<bool>> *Texture::getTransparencyData() const {
    return &transparencydata;
}

float Texture::getSolidFraction(const std::vector<helios::vec2> &uvs) {
    float solidfraction = 1;

    PixelUVKey key;
    key.coords.reserve(2 * uvs.size());
    for (auto &uvc: uvs) {
        key.coords.push_back(int(std::round(uvc.x * (image_resolution.x - 1))));
        key.coords.push_back(int(std::round(uvc.y * (image_resolution.y - 1))));
    }

    if (solidFracCache.find(key) != solidFracCache.end()) {
        return solidFracCache.at(key);
    }

    solidfraction = computeSolidFraction(uvs);
    solidFracCache.emplace(std::move(key), solidfraction);

    return solidfraction;
}

float Texture::computeSolidFraction(const std::vector<helios::vec2> &uvs) const {
    // Early out for opaque textures or degenerate UVs
    if (!hasTransparencyChannel() || uvs.size() < 3) {
        return 1.0f;
    }

    // Fetch alpha mask and dimensions
    const auto *alpha2D = getTransparencyData(); // vector<vector<bool>>
    int W = getImageResolution().x;
    int H = getImageResolution().y;

    // Flatten mask to contiguous array
    std::vector<uint8_t> mask(W * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            mask[y * W + x] = (*alpha2D)[H - 1 - y][x];

    // Compute pixel‐space bounding box from UVs
    float minU = uvs[0].x, maxU = uvs[0].x, minV = uvs[0].y, maxV = uvs[0].y;
    for (auto &p: uvs) {
        minU = std::min(minU, p.x);
        maxU = std::max(maxU, p.x);
        minV = std::min(minV, p.y);
        maxV = std::max(maxV, p.y);
    }
    int xmin = std::clamp(int(std::floor(minU * (W - 1))), 0, W - 1);
    int xmax = std::clamp(int(std::ceil(maxU * (W - 1))), 0, W - 1);
    int ymin = std::clamp(int(std::floor(minV * (H - 1))), 0, H - 1);
    int ymax = std::clamp(int(std::ceil(maxV * (H - 1))), 0, H - 1);

    if (xmin > xmax || ymin > ymax)
        return 0.0f;

    // Precompute half‐space coefficients for each edge i→i+1
    int N = int(uvs.size());
    std::vector<float> A(N), B(N), C(N);
    for (int i = 0; i < N; ++i) {
        int j = (i + 1) % N;
        const auto &a = uvs[i], &b = uvs[j];
        // L(x,y) = (b.x - a.x)*y  - (b.y - a.y)*x  + (a.x*b.y - a.y*b.x)
        A[i] = b.x - a.x;
        B[i] = -(b.y - a.y);
        C[i] = a.x * b.y - a.y * b.x;
    }

    // Check winding order using signed area (shoelace formula)
    // If area is negative, triangle has clockwise winding - flip all coefficients
    float signed_area = 0.0f;
    for (int i = 0; i < N; ++i) {
        int j = (i + 1) % N;
        signed_area += uvs[i].x * uvs[j].y - uvs[j].x * uvs[i].y;
    }
    if (signed_area < 0.0f) {
        // Clockwise winding - negate all half-space coefficients
        for (int i = 0; i < N; ++i) {
            A[i] = -A[i];
            B[i] = -B[i];
            C[i] = -C[i];
        }
    }

    // Raster‐scan, test each pixel center
    int64_t countTotal = 0, countOpaque = 0;
    float invWm1 = 1.0f / float(W - 1);
    float invHm1 = 1.0f / float(H - 1);

    for (int j = ymin; j <= ymax; ++j) {
        float yuv = (j + 0.5f) * invHm1;
        for (int i = xmin; i <= xmax; ++i) {
            float xuv = (i + 0.5f) * invWm1;
            bool inside = true;

            // all edges must satisfy L(xuv,yuv) >= 0
            for (int k = 0; k < N; ++k) {
                float L = A[k] * yuv + B[k] * xuv + C[k];
                if (L < 0.0f) {
                    inside = false;
                    break;
                }
            }

            if (!inside)
                continue;

            ++countTotal;
            countOpaque += mask[j * W + i];
        }
    }

    float result = countTotal == 0 ? 0.0f : float(countOpaque) / float(countTotal);
    return result;
}

void Context::markGeometryClean() {
    for (auto &[UUID, primitive]: primitives) {
        primitive->dirty_flag = false;
    }
    dirty_deleted_primitives.clear();
}

void Context::markGeometryDirty() {
    for (auto &[UUID, primitive]: primitives) {
        primitive->markDirty();
    }
    shape_revision.markModified();
}

uint64_t Context::getGeometryRevision() const {
    return geometry_revision.read();
}

uint64_t Context::getShapeRevision() const {
    return shape_revision.read();
}

uint64_t Context::getMaterialRevision() const {
    return material_revision.read();
}

uint64_t Context::getPrimitiveDataRevision(const char *label) const {
    const auto revision = primitive_data_revisions.find(label);
    if (revision == primitive_data_revisions.end()) {
        return 0;
    }
    return revision->second.read();
}

uint64_t Context::getSpectralTextureRevision() const {
    return spectral_texture_revision.read();
}

std::vector<uint> Context::getModifiedUUIDs(uint64_t &mark) const {
    const uint64_t previous_mark = mark;
    // The clock moves on before the scan, so a primitive modified during or after it is stamped later than the new mark and is
    // returned by the next call. One modified just before is stamped no later than the new mark and is returned by this one.
    mark = Primitive::modification_clock.fetch_add(1, std::memory_order_relaxed);
    std::vector<uint> modified_UUIDs;
    for (const auto &[UUID, primitive]: primitives) {
        if (primitive->modification_stamp > previous_mark) {
            modified_UUIDs.push_back(UUID);
        }
    }
    return modified_UUIDs;
}

bool Context::isGeometryDirty() const {
    if (!dirty_deleted_primitives.empty()) {
        return true;
    }
    for (auto &[UUID, primitive]: primitives) {
        if (primitive->dirty_flag) {
            return true;
        }
    }
    return false;
}

void Context::markPrimitiveDirty(uint UUID) const {
#ifdef HELIOS_DEBUG
    if (!doesPrimitiveExist(UUID)) {
        helios_runtime_error("ERROR (Context::markPrimitiveDirty): Primitive with UUID " + std::to_string(UUID) + " does not exist.");
    }
#endif
    primitives.at(UUID)->markDirty();
}

void Context::markPrimitiveDirty(const std::vector<uint> &UUIDs) const {
    for (uint UUID: UUIDs) {
        markPrimitiveDirty(UUID);
    }
}

void Context::markPrimitiveClean(uint UUID) const {
#ifdef HELIOS_DEBUG
    if (!doesPrimitiveExist(UUID)) {
        helios_runtime_error("ERROR (Context::markPrimitiveDirty): Primitive with UUID " + std::to_string(UUID) + " does not exist.");
    }
#endif
    primitives.at(UUID)->dirty_flag = false;
}

void Context::markPrimitiveClean(const std::vector<uint> &UUIDs) const {
    for (uint UUID: UUIDs) {
        markPrimitiveClean(UUID);
    }
}

[[nodiscard]] bool Context::isPrimitiveDirty(uint UUID) const {
#ifdef HELIOS_DEBUG
    if (!doesPrimitiveExist(UUID)) {
        helios_runtime_error("ERROR (Context::markPrimitiveDirty): Primitive with UUID " + std::to_string(UUID) + " does not exist.");
    }
#endif
    return primitives.at(UUID)->dirty_flag;
}


void Context::setDate(int day, int month, int year) {
    if (day < 1 || day > 31) {
        helios_runtime_error("ERROR (Context::setDate): Day of month is out of range (day of " + std::to_string(day) + " was given).");
    } else if (month < 1 || month > 12) {
        helios_runtime_error("ERROR (Context::setDate): Month of year is out of range (month of " + std::to_string(month) + " was given).");
    } else if (year < 1000) {
        helios_runtime_error("ERROR (Context::setDate): Year should be specified in YYYY format.");
    }

    sim_date = make_Date(day, month, year);
}

void Context::setDate(const Date &date) {
    if (date.day < 1 || date.day > 31) {
        helios_runtime_error("ERROR (Context::setDate): Day of month is out of range (day of " + std::to_string(date.day) + " was given).");
    } else if (date.month < 1 || date.month > 12) {
        helios_runtime_error("ERROR (Context::setDate): Month of year is out of range (month of " + std::to_string(date.month) + " was given).");
    } else if (date.year < 1000) {
        helios_runtime_error("ERROR (Context::setDate): Year should be specified in YYYY format.");
    }

    sim_date = date;
}

void Context::setDate(int Julian_day, int year) {
    if (Julian_day < 1 || Julian_day > 366) {
        helios_runtime_error("ERROR (Context::setDate): Julian day out of range.");
    } else if (year < 1000) {
        helios_runtime_error("ERROR (Context::setDate): Year should be specified in YYYY format.");
    }

    sim_date = CalendarDay(Julian_day, year);
}

Date Context::getDate() const {
    return sim_date;
}

const char *Context::getMonthString() const {
    if (sim_date.month == 1) {
        return "JAN";
    } else if (sim_date.month == 2) {
        return "FEB";
    } else if (sim_date.month == 3) {
        return "MAR";
    } else if (sim_date.month == 4) {
        return "APR";
    } else if (sim_date.month == 5) {
        return "MAY";
    } else if (sim_date.month == 6) {
        return "JUN";
    } else if (sim_date.month == 7) {
        return "JUL";
    } else if (sim_date.month == 8) {
        return "AUG";
    } else if (sim_date.month == 9) {
        return "SEP";
    } else if (sim_date.month == 10) {
        return "OCT";
    } else if (sim_date.month == 11) {
        return "NOV";
    } else {
        return "DEC";
    }
}

int Context::getJulianDate() const {
    return JulianDay(sim_date.day, sim_date.month, sim_date.year);
}

void Context::setTime(int minute, int hour) {
    setTime(0, minute, hour);
}

void Context::setTime(int second, int minute, int hour) {
    if (second < 0 || second > 59) {
        helios_runtime_error("ERROR (Context::setTime): Second out of range (0-59).");
    } else if (minute < 0 || minute > 59) {
        helios_runtime_error("ERROR (Context::setTime): Minute out of range (0-59).");
    } else if (hour < 0 || hour > 23) {
        helios_runtime_error("ERROR (Context::setTime): Hour out of range (0-23).");
    }

    sim_time = make_Time(hour, minute, second);
}

void Context::setTime(const Time &time) {
    if (time.minute < 0 || time.minute > 59) {
        helios_runtime_error("ERROR (Context::setTime): Minute out of range (0-59).");
    } else if (time.hour < 0 || time.hour > 23) {
        helios_runtime_error("ERROR (Context::setTime): Hour out of range (0-23).");
    }

    sim_time = time;
}

Time Context::getTime() const {
    return sim_time;
}

void Context::setLocation(const helios::Location &location) {
    // Re-validated here rather than trusted from construction: Location's fields are public, so a
    // caller can mutate a member of an already-valid Location and hand it straight back to us.
    location.validate("Context::setLocation");
    sim_location = location;
}

helios::Location Context::getLocation() const {
    return sim_location;
}

float Context::randu() {
    return unif_distribution(generator);
}

float Context::randu(float minrange, float maxrange) {
    if (maxrange < minrange) {
        helios_runtime_error("ERROR (Context::randu): Maximum value of range must be greater than minimum value of range.");
        return 0;
    } else if (maxrange == minrange) {
        return minrange;
    } else {
        return minrange + unif_distribution(generator) * (maxrange - minrange);
    }
}

int Context::randu(int minrange, int maxrange) {
    if (maxrange < minrange) {
        helios_runtime_error("ERROR (Context::randu): Maximum value of range must be greater than minimum value of range.");
        return 0;
    } else if (maxrange == minrange) {
        return minrange;
    } else {
        // uniform_int_distribution weights every value in [minrange,maxrange] equally. The previous
        // "minrange + lroundf(unif * range)" drew a continuous value from a half-open interval and
        // rounded it to nearest, so only half of the rounding window fell inside the range at each
        // end and the two endpoints came up about half as often as the interior values.
        helios::uniform_int_distribution<int> uniform_distribution(minrange, maxrange);
        return uniform_distribution(generator);
    }
}

float Context::randn() {
    return norm_distribution(generator);
}

float Context::randn(float mean, float stddev) {
    return mean + norm_distribution(generator) * fabs(stddev);
}


std::vector<uint> Context::getAllUUIDs() const {
    // Use cached result if valid
    if (all_uuids_cache_valid) {
        return cached_all_uuids;
    }

    // Rebuild cache
    cached_all_uuids.clear();
    cached_all_uuids.reserve(primitives.size());
    for (const auto &[UUID, primitive]: primitives) {
        if (primitive->ishidden) {
            continue;
        }
        cached_all_uuids.push_back(UUID);
    }

    all_uuids_cache_valid = true;
    return cached_all_uuids;
}

std::vector<uint> Context::getDirtyUUIDs(bool include_deleted_UUIDs) const {

    std::vector<uint> dirty_UUIDs;
    for (const auto &[UUID, primitive]: primitives) {
        if (!primitive->dirty_flag || primitive->ishidden) {
            continue;
        }
        dirty_UUIDs.push_back(UUID);
    }

    if (include_deleted_UUIDs) {
        dirty_UUIDs.insert(dirty_UUIDs.end(), dirty_deleted_primitives.begin(), dirty_deleted_primitives.end());
    }

    return dirty_UUIDs;
}

std::vector<uint> Context::getDeletedUUIDs() const {
    return dirty_deleted_primitives;
}

std::vector<uint> Context::getDeletedUUIDs(uint64_t mark) const {
    // The log is ordered by clock value, so the deletions after the mark are a tail of it. A deletion stamped with the mark's own value
    // happened before the call to getModifiedUUIDs() that set it, as for a modification.
    const auto first_after_mark = std::upper_bound(primitive_deletion_log.begin(), primitive_deletion_log.end(), mark, [](uint64_t mark_value, const std::pair<uint64_t, uint> &deletion) { return mark_value < deletion.first; });
    std::vector<uint> deleted_UUIDs;
    deleted_UUIDs.reserve(size_t(primitive_deletion_log.end() - first_after_mark));
    for (auto deletion = first_after_mark; deletion != primitive_deletion_log.end(); ++deletion) {
        deleted_UUIDs.push_back(deletion->second);
    }
    return deleted_UUIDs;
}

void Context::hidePrimitive(uint UUID) const {
#ifdef HELIOS_DEBUG
    if (!doesPrimitiveExist(UUID)) {
        helios_runtime_error("ERROR (Context::hidePrimitive): UUID of " + std::to_string(UUID) + " does not exist in the Context.");
    }
#endif
    primitives.at(UUID)->ishidden = true;
    primitives.at(UUID)->stampModification();
    invalidateAllUUIDsCache();
}

void Context::hidePrimitive(const std::vector<uint> &UUIDs) const {
    for (uint UUID: UUIDs) {
        hidePrimitive(UUID);
    }
}

void Context::showPrimitive(uint UUID) const {
#ifdef HELIOS_DEBUG
    if (!doesPrimitiveExist(UUID)) {
        helios_runtime_error("ERROR (Context::showPrimitive): UUID of " + std::to_string(UUID) + " does not exist in the Context.");
    }
#endif
    primitives.at(UUID)->ishidden = false;
    primitives.at(UUID)->stampModification();
    invalidateAllUUIDsCache();
}

void Context::showPrimitive(const std::vector<uint> &UUIDs) const {
    for (uint UUID: UUIDs) {
        showPrimitive(UUID);
    }
}

bool Context::isPrimitiveHidden(uint UUID) const {
    if (!doesPrimitiveExist(UUID)) {
        helios_runtime_error("ERROR (Context::isPrimitiveHidden): UUID of " + std::to_string(UUID) + " does not exist in the Context.");
    }
    return primitives.at(UUID)->ishidden;
}

void Context::cleanDeletedUUIDs(std::vector<uint> &UUIDs) const {
    // Single remove-erase pass. Erasing each stale entry individually shifts the whole tail of the vector every time,
    // which made cleaning a list of N UUIDs with k deleted cost O(N*k); this keeps the surviving order in O(N).
    UUIDs.erase(std::remove_if(UUIDs.begin(), UUIDs.end(), [this](uint UUID) { return !doesPrimitiveExist(UUID); }), UUIDs.end());
}

void Context::cleanDeletedUUIDs(std::vector<std::vector<uint>> &UUIDs) const {
    for (auto &vec: UUIDs) {
        cleanDeletedUUIDs(vec);
    }
}

void Context::cleanDeletedUUIDs(std::vector<std::vector<std::vector<uint>>> &UUIDs) const {
    for (auto &vec2D: UUIDs) {
        cleanDeletedUUIDs(vec2D);
    }
}

void Context::addTimeseriesData(const char *label, float value, const Date &date, const Time &time) {
    // floating point value corresponding to date and time
    double date_value = floor(date.year * 366.25) + date.JulianDay();
    date_value += double(time.hour) / 24. + double(time.minute) / 1440. + double(time.second) / 86400.;

    // The series is kept sorted by date/time, so the insertion point is found by bisection. (A linear scan here made loading a
    // long file quadratic in its number of rows.)
    std::vector<double> &datevalues = timeseries_datevalue[label];
    std::vector<float> &values = timeseries_data[label];

    const auto insertion_point = std::lower_bound(datevalues.begin(), datevalues.end(), date_value);
    if (insertion_point != datevalues.end() && *insertion_point == date_value) {
        std::cerr << "WARNING (Context::addTimeseriesData): Timeseries variable '" << label << "' already contains a data point at the specified date/time. Skipping duplicate timeseries date/time." << std::endl;
        return;
    }

    const auto index = insertion_point - datevalues.begin();
    datevalues.insert(insertion_point, date_value);
    values.insert(values.begin() + index, value);
}

void Context::updateTimeseriesData(const char *label, const Date &date, const Time &time, float new_value) {
    if (timeseries_data.find(label) == timeseries_data.end()) {
        helios_runtime_error("ERROR (Context::updateTimeseriesData): Timeseries variable `" + std::string(label) + "' does not exist.");
    }

    double date_value = floor(date.year * 366.25) + date.JulianDay();
    date_value += double(time.hour) / 24. + double(time.minute) / 1440. + double(time.second) / 86400.;

    const std::vector<double> &datevalues = timeseries_datevalue.at(label);
    for (uint i = 0; i < datevalues.size(); i++) {
        if (datevalues.at(i) == date_value) {
            timeseries_data.at(label).at(i) = new_value;
            return;
        }
    }

    helios_runtime_error("ERROR (Context::updateTimeseriesData): No timeseries data point exists at the specified date and time for variable `" + std::string(label) + "'.");
}

void Context::setCurrentTimeseriesPoint(const char *label, uint index) {
    if (timeseries_data.find(label) == timeseries_data.end()) { // does not exist
        helios_runtime_error("ERROR (setCurrentTimeseriesPoint): Timeseries variable `" + std::string(label) + "' does not exist.");
    }
    setDate(queryTimeseriesDate(label, index));
    setTime(queryTimeseriesTime(label, index));
}

float Context::queryTimeseriesData(const char *label, const Date &date, const Time &time) const {
    if (timeseries_data.find(label) == timeseries_data.end()) { // does not exist
        helios_runtime_error("ERROR (setCurrentTimeseriesData): Timeseries variable `" + std::string(label) + "' does not exist.");
    }

    double date_value = floor(date.year * 366.25) + date.JulianDay();
    date_value += double(time.hour) / 24. + double(time.minute) / 1440. + double(time.second) / 86400.;

    double tmin = timeseries_datevalue.at(label).front();
    double tmax = timeseries_datevalue.at(label).back();

    if (date_value < tmin) {
        std::cerr << "WARNING (queryTimeseriesData): Timeseries date and time is outside of the range of the data. Using the earliest data point in the timeseries." << std::endl;
        return timeseries_data.at(label).front();
    } else if (date_value > tmax) {
        std::cerr << "WARNING (queryTimeseriesData): Timeseries date and time is outside of the range of the data. Using the latest data point in the timeseries." << std::endl;
        return timeseries_data.at(label).back();
    }

    if (timeseries_datevalue.at(label).empty()) {
        std::cerr << "WARNING (queryTimeseriesData): timeseries " << label << " does not contain any data." << std::endl;
        return 0;
    } else if (timeseries_datevalue.at(label).size() == 1) {
        return timeseries_data.at(label).front();
    } else {
        int i;
        bool success = false;
        for (i = 0; i < timeseries_data.at(label).size() - 1; i++) {
            if (date_value >= timeseries_datevalue.at(label).at(i) && date_value <= timeseries_datevalue.at(label).at(i + 1)) {
                success = true;
                break;
            }
        }

        if (!success) {
            helios_runtime_error("ERROR (queryTimeseriesData): Failed to query timeseries data for unknown reason.");
        }

        double xminus = timeseries_data.at(label).at(i);
        double xplus = timeseries_data.at(label).at(i + 1);

        double tminus = timeseries_datevalue.at(label).at(i);
        double tplus = timeseries_datevalue.at(label).at(i + 1);

        // This form returns the stored value exactly at a sample time, and cannot go negative between non-negative samples
        double fraction = (date_value - tminus) / (tplus - tminus);
        return float((1.0 - fraction) * xminus + fraction * xplus);
    }
}

float Context::queryTimeseriesData(const char *label) const {
    return queryTimeseriesData(label, sim_date, sim_time);
}

float Context::queryTimeseriesData(const char *label, const uint index) const {
    if (timeseries_data.find(label) == timeseries_data.end()) { // does not exist
        helios_runtime_error("ERROR( Context::getTimeseriesData): Timeseries variable " + std::string(label) + " does not exist.");
    }

    return timeseries_data.at(label).at(index);
}

Time Context::queryTimeseriesTime(const char *label, const uint index) const {
    if (timeseries_data.find(label) == timeseries_data.end()) { // does not exist
        helios_runtime_error("ERROR( Context::getTimeseriesTime): Timeseries variable " + std::string(label) + " does not exist.");
    }

    double dateval = timeseries_datevalue.at(label).at(index);

    int year = floor(floor(dateval) / 366.25);
    assert(year > 1000 && year < 10000);

    int JD = floor(dateval - floor(double(year) * 366.25));
    assert(JD > 0 && JD < 367);

    int hour = floor((dateval - floor(dateval)) * 24.);
    int minute = floor(((dateval - floor(dateval)) * 24. - double(hour)) * 60.);
    int second = (int) lround((((dateval - floor(dateval)) * 24. - double(hour)) * 60. - double(minute)) * 60.);

    if (second == 60) {
        second = 0;
        minute++;
    }

    if (minute == 60) {
        minute = 0;
        hour++;
    }

    assert(second >= 0 && second < 60);
    assert(minute >= 0 && minute < 60);
    assert(hour >= 0 && hour < 24);

    return make_Time(hour, minute, second);
}

Date Context::queryTimeseriesDate(const char *label, const uint index) const {
    if (timeseries_data.find(label) == timeseries_data.end()) { // does not exist
        helios_runtime_error("ERROR( Context::getTimeseriesDate): Timeseries variable " + std::string(label) + " does not exist.");
    }

    double dateval = timeseries_datevalue.at(label).at(index);

    int year = floor(floor(dateval) / 366.25);
    assert(year > 1000 && year < 10000);

    int JD = floor(dateval - floor(double(year) * 366.25));
    assert(JD > 0 && JD < 367);

    return Julian2Calendar(JD, year);
}

uint Context::getTimeseriesLength(const char *label) const {
    uint size = 0;
    if (timeseries_data.find(label) == timeseries_data.end()) { // does not exist
        helios_runtime_error("ERROR (Context::getTimeseriesDate): Timeseries variable `" + std::string(label) + "' does not exist.");
    } else {
        size = timeseries_data.at(label).size();
    }

    return size;
}

bool Context::doesTimeseriesVariableExist(const char *label) const {
    if (timeseries_data.find(label) == timeseries_data.end()) { // does not exist
        return false;
    } else {
        return true;
    }
}

std::vector<std::string> Context::listTimeseriesVariables() const {
    std::vector<std::string> labels;
    labels.reserve(timeseries_data.size());
    for (const auto &[timeseries_label, timeseries_data]: timeseries_data) {
        labels.push_back(timeseries_label);
    }
    return labels;
}

void Context::clearTimeseriesData() {
    timeseries_data.clear();
    timeseries_datevalue.clear();
}

void Context::deleteTimeseriesVariable(const char *label) {
    auto it = timeseries_data.find(label);
    if (it == timeseries_data.end()) {
        std::cerr << "WARNING (Context::deleteTimeseriesVariable): Timeseries variable '" << label << "' does not exist. Nothing to delete." << std::endl;
        return;
    }
    timeseries_data.erase(it);
    timeseries_datevalue.erase(label);
}

void Context::deleteTimeseriesDataPoint(const char *label, const Date &date, const Time &time) {
    auto it_data = timeseries_data.find(label);
    auto it_datevalue = timeseries_datevalue.find(label);
    if (it_data == timeseries_data.end() || it_datevalue == timeseries_datevalue.end()) {
        std::cerr << "WARNING (Context::deleteTimeseriesDataPoint): Timeseries variable '" << label << "' does not exist. Nothing to delete." << std::endl;
        return;
    }

    double date_value = floor(date.year * 366.25) + date.JulianDay();
    date_value += double(time.hour) / 24. + double(time.minute) / 1440. + double(time.second) / 86400.;

    std::vector<double> &datevalues = it_datevalue->second;
    std::vector<float> &values = it_data->second;
    for (size_t i = 0; i < datevalues.size(); i++) {
        if (datevalues[i] == date_value) {
            datevalues.erase(datevalues.begin() + i);
            values.erase(values.begin() + i);
            return;
        }
    }

    std::cerr << "WARNING (Context::deleteTimeseriesDataPoint): No timeseries data point exists at the specified date and time for variable '" << label << "'. Nothing to delete." << std::endl;
}

void Context::deleteTimeseriesDataPoint(const Date &date, const Time &time) {
    double date_value = floor(date.year * 366.25) + date.JulianDay();
    date_value += double(time.hour) / 24. + double(time.minute) / 1440. + double(time.second) / 86400.;

    bool any_match = false;
    for (auto &[label, datevalues]: timeseries_datevalue) {
        std::vector<float> &values = timeseries_data.at(label);
        for (size_t i = 0; i < datevalues.size(); i++) {
            if (datevalues[i] == date_value) {
                datevalues.erase(datevalues.begin() + i);
                values.erase(values.begin() + i);
                any_match = true;
                break;
            }
        }
    }

    if (!any_match) {
        std::cerr << "WARNING (Context::deleteTimeseriesDataPoint): No timeseries variable contains a data point at the specified date and time. Nothing to delete." << std::endl;
    }
}

void Context::getDomainBoundingBox(vec2 &xbounds, vec2 &ybounds, vec2 &zbounds) const {
    getDomainBoundingBox(getAllUUIDs(), xbounds, ybounds, zbounds);
}

void Context::getDomainBoundingBox(const std::vector<uint> &UUIDs, vec2 &xbounds, vec2 &ybounds, vec2 &zbounds) const {
    // Global bounding box initialization
    xbounds.x = 1e8; // global min x
    xbounds.y = -1e8; // global max x
    ybounds.x = 1e8; // global min y
    ybounds.y = -1e8; // global max y
    zbounds.x = 1e8; // global min z
    zbounds.y = -1e8; // global max z

    // Parallel region over the primitives (UUIDs)
#ifdef USE_OPENMP
#pragma omp parallel
    {
        // Each thread creates its own local bounding box.
        float local_xmin = 1e8, local_xmax = -1e8;
        float local_ymin = 1e8, local_ymax = -1e8;
        float local_zmin = 1e8, local_zmax = -1e8;

// Parallelize the outer loop over primitives. Use "for" inside the parallel region.
#pragma omp for nowait
        for (int i = 0; i < (int) UUIDs.size(); i++) {
            // For each primitive:
            const std::vector<vec3> &verts = getPrimitivePointer_private(UUIDs[i])->getVertices();
            // Update local bounding box for each vertex in this primitive.
            for (const auto &vert: verts) {
                local_xmin = std::min(local_xmin, vert.x);
                local_xmax = std::max(local_xmax, vert.x);
                local_ymin = std::min(local_ymin, vert.y);
                local_ymax = std::max(local_ymax, vert.y);
                local_zmin = std::min(local_zmin, vert.z);
                local_zmax = std::max(local_zmax, vert.z);
            }
        }

// Merge the thread-local bounds into the global bounds.
#pragma omp critical
        {
            xbounds.x = std::min(xbounds.x, local_xmin);
            xbounds.y = std::max(xbounds.y, local_xmax);
            ybounds.x = std::min(ybounds.x, local_ymin);
            ybounds.y = std::max(ybounds.y, local_ymax);
            zbounds.x = std::min(zbounds.x, local_zmin);
            zbounds.y = std::max(zbounds.y, local_zmax);
        }
    } // end parallel region

#else

    for (uint UUID: UUIDs) {
        const std::vector<vec3> &verts = getPrimitivePointer_private(UUID)->getVertices();

        for (auto &vert: verts) {
            if (vert.x < xbounds.x) {
                xbounds.x = vert.x;
            }
            if (vert.x > xbounds.y) {
                xbounds.y = vert.x;
            }
            if (vert.y < ybounds.x) {
                ybounds.x = vert.y;
            }
            if (vert.y > ybounds.y) {
                ybounds.y = vert.y;
            }
            if (vert.z < zbounds.x) {
                zbounds.x = vert.z;
            }
            if (vert.z > zbounds.y) {
                zbounds.y = vert.z;
            }
        }
    }

#endif
}

void Context::getDomainBoundingSphere(vec3 &center, float &radius) const {
    vec2 xbounds, ybounds, zbounds;
    getDomainBoundingBox(xbounds, ybounds, zbounds);

    center.x = xbounds.x + 0.5f * (xbounds.y - xbounds.x);
    center.y = ybounds.x + 0.5f * (ybounds.y - ybounds.x);
    center.z = zbounds.x + 0.5f * (zbounds.y - zbounds.x);

    radius = 0.5f * sqrtf(powf(xbounds.y - xbounds.x, 2) + powf(ybounds.y - ybounds.x, 2) + powf((zbounds.y - zbounds.x), 2));
}

void Context::getDomainBoundingSphere(const std::vector<uint> &UUIDs, vec3 &center, float &radius) const {
    vec2 xbounds, ybounds, zbounds;
    getDomainBoundingBox(UUIDs, xbounds, ybounds, zbounds);

    center.x = xbounds.x + 0.5f * (xbounds.y - xbounds.x);
    center.y = ybounds.x + 0.5f * (ybounds.y - ybounds.x);
    center.z = zbounds.x + 0.5f * (zbounds.y - zbounds.x);

    radius = 0.5f * sqrtf(powf(xbounds.y - xbounds.x, 2) + powf(ybounds.y - ybounds.x, 2) + powf((zbounds.y - zbounds.x), 2));
}

void Context::cropDomainX(const vec2 &xbounds) {
    const std::vector<uint> &UUIDs_all = getAllUUIDs();

    // Collect the rejected primitives and delete them in one batch. Deleting them one at a time made each removal of an
    // object member a linear search-and-erase in the parent object's UUID list (and a full mesh repair for a Polymesh),
    // so cropping an object with N primitives cost O(N^2); the batch overload repairs each parent object once.
    std::vector<uint> UUIDs_to_delete;
    for (uint p: UUIDs_all) {
        const std::vector<vec3> &vertices = getPrimitivePointer_private(p)->getVertices();

        for (auto &vertex: vertices) {
            if (vertex.x < xbounds.x || vertex.x > xbounds.y) {
                UUIDs_to_delete.push_back(p);
                break;
            }
        }
    }
    deletePrimitive(UUIDs_to_delete);

    if (getPrimitiveCount() == 0) {
        std::cerr << "WARNING (Context::cropDomainX): No primitives were inside cropped area, and thus all primitives were deleted." << std::endl;
    }
}

void Context::cropDomainY(const vec2 &ybounds) {
    const std::vector<uint> &UUIDs_all = getAllUUIDs();

    // Collect the rejected primitives and delete them in one batch. Deleting them one at a time made each removal of an
    // object member a linear search-and-erase in the parent object's UUID list (and a full mesh repair for a Polymesh),
    // so cropping an object with N primitives cost O(N^2); the batch overload repairs each parent object once.
    std::vector<uint> UUIDs_to_delete;
    for (uint p: UUIDs_all) {
        const std::vector<vec3> &vertices = getPrimitivePointer_private(p)->getVertices();

        for (auto &vertex: vertices) {
            if (vertex.y < ybounds.x || vertex.y > ybounds.y) {
                UUIDs_to_delete.push_back(p);
                break;
            }
        }
    }
    deletePrimitive(UUIDs_to_delete);

    if (getPrimitiveCount() == 0) {
        std::cerr << "WARNING (Context::cropDomainY): No primitives were inside cropped area, and thus all primitives were deleted." << std::endl;
    }
}

void Context::cropDomainZ(const vec2 &zbounds) {
    const std::vector<uint> &UUIDs_all = getAllUUIDs();

    // Collect the rejected primitives and delete them in one batch. Deleting them one at a time made each removal of an
    // object member a linear search-and-erase in the parent object's UUID list (and a full mesh repair for a Polymesh),
    // so cropping an object with N primitives cost O(N^2); the batch overload repairs each parent object once.
    std::vector<uint> UUIDs_to_delete;
    for (uint p: UUIDs_all) {
        const std::vector<vec3> &vertices = getPrimitivePointer_private(p)->getVertices();

        for (auto &vertex: vertices) {
            if (vertex.z < zbounds.x || vertex.z > zbounds.y) {
                UUIDs_to_delete.push_back(p);
                break;
            }
        }
    }
    deletePrimitive(UUIDs_to_delete);

    if (getPrimitiveCount() == 0) {
        std::cerr << "WARNING (Context::cropDomainZ): No primitives were inside cropped area, and thus all primitives were deleted." << std::endl;
    }
}

void Context::cropDomain(std::vector<uint> &UUIDs, const vec2 &xbounds, const vec2 &ybounds, const vec2 &zbounds) {
    // Collect the rejected primitives and delete them in one batch (see cropDomainX() for why).
    std::vector<uint> UUIDs_to_delete;
    for (uint UUID: UUIDs) {
        const std::vector<vec3> &vertices = getPrimitivePointer_private(UUID)->getVertices();

        for (auto &vertex: vertices) {
            if (vertex.x < xbounds.x || vertex.x > xbounds.y || vertex.y < ybounds.x || vertex.y > ybounds.y || vertex.z < zbounds.x || vertex.z > zbounds.y) {
                UUIDs_to_delete.push_back(UUID);
                break;
            }
        }
    }
    deletePrimitive(UUIDs_to_delete);

    if (UUIDs_to_delete.size() == UUIDs.size()) {
        std::cerr << "WARNING (Context::cropDomain): No specified primitives were entirely inside cropped area, and thus all specified primitives were deleted." << std::endl;
    }

    cleanDeletedUUIDs(UUIDs);
}

void Context::cropDomain(const vec2 &xbounds, const vec2 &ybounds, const vec2 &zbounds) {
    std::vector<uint> UUIDs = getAllUUIDs();
    cropDomain(UUIDs, xbounds, ybounds, zbounds);
}


bool Context::areObjectPrimitivesComplete(uint objID) const {
#ifdef HELIOS_DEBUG
    if (!doesObjectExist(objID)) {
        helios_runtime_error("ERROR (Context::areObjectPrimitivesComplete): Object ID of " + std::to_string(objID) + " does not exist in the context.");
    }
#endif
    return getObjectPointer_private(objID)->arePrimitivesComplete();
}

void Context::cleanDeletedObjectIDs(std::vector<uint> &objIDs) const {
    // Single remove-erase pass, for the same reason as cleanDeletedUUIDs(): per-entry erase is O(N*k).
    objIDs.erase(std::remove_if(objIDs.begin(), objIDs.end(), [this](uint objID) { return !doesObjectExist(objID); }), objIDs.end());
}

void Context::cleanDeletedObjectIDs(std::vector<std::vector<uint>> &objIDs) const {
    for (auto &vec: objIDs) {
        cleanDeletedObjectIDs(vec);
    }
}

void Context::cleanDeletedObjectIDs(std::vector<std::vector<std::vector<uint>>> &objIDs) const {
    for (auto &vec2D: objIDs) {
        cleanDeletedObjectIDs(vec2D);
    }
}

uint Context::getObjectCount() const {
    return objects.size();
}

bool Context::doesObjectExist(const uint ObjID) const {
    return objects.find(ObjID) != objects.end();
}

std::vector<uint> Context::getAllObjectIDs() const {
    std::vector<uint> objIDs;
    objIDs.reserve(objects.size());
    size_t i = 0;
    for (auto [objID, object]: objects) {
        if (object->ishidden) {
            continue;
        }
        objIDs.push_back(objID);
        i++;
    }
    return objIDs;
}

void Context::deleteObject(const std::vector<uint> &ObjIDs) {
    for (const uint ObjID: ObjIDs) {
        deleteObject(ObjID);
    }
}

void Context::deleteObject(uint ObjID) {
    if (objects.find(ObjID) == objects.end()) {
        helios_runtime_error("ERROR (Context::deleteObject): Object ID of " + std::to_string(ObjID) + " not found in the context.");
    }

    CompoundObject *obj = objects.at(ObjID);

    obj->object_data.forEach([&](DataLabelID label, HeliosDataType) { decrementObjectDataLabelCounter(DataLabelRegistry::name(label)); });

    const std::vector<uint> &UUIDs = obj->getPrimitiveUUIDs();


    delete obj;
    objects.erase(ObjID);

    deletePrimitive(UUIDs);
}

std::vector<uint> Context::copyObject(const std::vector<uint> &ObjIDs) {
    std::vector<uint> ObjIDs_copy(ObjIDs.size());
    size_t i = 0;
    for (uint ObjID: ObjIDs) {
        ObjIDs_copy.at(i) = copyObject(ObjID);
        i++;
    }

    return ObjIDs_copy;
}

uint Context::copyObject(uint ObjID) {
    if (objects.find(ObjID) == objects.end()) {
        helios_runtime_error("ERROR (Context::copyObject): Object ID of " + std::to_string(ObjID) + " not found in the context.");
    }

    ObjectType type = objects.at(ObjID)->getObjectType();

    const std::vector<uint> &UUIDs = getObjectPointer_private(ObjID)->getPrimitiveUUIDs();

    const std::vector<uint> &UUIDs_copy = copyPrimitive(UUIDs);
    for (uint p: UUIDs_copy) {
        getPrimitivePointer_private(p)->setParentObjectID(currentObjectID);
    }

    const std::string &texturefile = objects.at(ObjID)->getTextureFile();

    if (type == OBJECT_TYPE_TILE) {
        Tile *o = getTileObjectPointer_private(ObjID);

        const int2 &subdiv = o->getSubdivisionCount();
        const int2 &texture_repeat = o->getTextureRepeat();

        auto *tile_new = (new Tile(currentObjectID, UUIDs_copy, subdiv, texturefile.c_str(), texture_repeat, this));

        objects[currentObjectID] = tile_new;
    } else if (type == OBJECT_TYPE_ADAPTIVE_TILE) {
        AdaptiveTile *o = getAdaptiveTileObjectPointer_private(ObjID);

        // The sub-patch geometry has already been duplicated by copyPrimitive() above, so the adaptive layout is reproduced exactly and only the object's own parameters need to be carried across.
        auto *tile_new = (new AdaptiveTile(currentObjectID, UUIDs_copy, o->getRefinement(), o->getBaseSubdivisionCount(), o->getMaxRefinementLevel(), o->getSubpatchSizeRange(), texturefile.c_str(),
                                           o->getTextureRepeat(), this));

        objects[currentObjectID] = tile_new;
    } else if (type == OBJECT_TYPE_SPHERE) {
        Sphere *o = getSphereObjectPointer_private(ObjID);

        uint subdiv = o->getSubdivisionCount();

        auto *sphere_new = (new Sphere(currentObjectID, UUIDs_copy, subdiv, texturefile.c_str(), this));

        objects[currentObjectID] = sphere_new;
    } else if (type == OBJECT_TYPE_TUBE) {
        Tube *o = getTubeObjectPointer_private(ObjID);

        // Copy the nodes and radii from the source object's local-frame storage, as for the ring vertices. getNodes() and getNodeRadii() have the source transform applied, and the transformation matrix is
        // assigned to the new object further below, so going through them would apply the transform twice.
        auto *tube_new = (new Tube(currentObjectID, UUIDs_copy, o->nodes, o->radius, o->colors, o->triangle_vertices, o->subdiv, texturefile.c_str(), this));

        objects[currentObjectID] = tube_new;
    } else if (type == OBJECT_TYPE_BOX) {
        Box *o = getBoxObjectPointer_private(ObjID);

        const int3 &subdiv = o->getSubdivisionCount();

        auto *box_new = (new Box(currentObjectID, UUIDs_copy, subdiv, texturefile.c_str(), this));

        objects[currentObjectID] = box_new;
    } else if (type == OBJECT_TYPE_DISK) {
        Disk *o = getDiskObjectPointer_private(ObjID);

        const int2 &subdiv = o->getSubdivisionCount();

        auto *disk_new = (new Disk(currentObjectID, UUIDs_copy, subdiv, texturefile.c_str(), this));

        objects[currentObjectID] = disk_new;
    } else if (type == OBJECT_TYPE_POLYMESH) {
        Polymesh *o = getPolymeshObjectPointer_private(ObjID);

        auto *polymesh_new = (new Polymesh(currentObjectID, UUIDs_copy, texturefile.c_str(), this));

        // Copy the mesh topology directly from the source object's local-frame storage. Going through the world-space accessors instead would re-apply the source transform on top of the copy, because the
        // transformation matrix is assigned to the new object further below.
        polymesh_new->vertices = o->vertices;
        polymesh_new->vertex_normals = o->vertex_normals;
        polymesh_new->vertex_uv = o->vertex_uv;
        polymesh_new->faces = o->faces;
        polymesh_new->normal_source = o->normal_source;

        // The face table is keyed by primitive UUID, so remap it onto the copied primitives. copyPrimitive() preserves order, giving a positional correspondence between UUIDs and UUIDs_copy.
        std::unordered_map<uint, uint> UUID_source_to_copy;
        for (size_t p = 0; p < UUIDs.size(); p++) {
            UUID_source_to_copy[UUIDs.at(p)] = UUIDs_copy.at(p);
        }
        polymesh_new->face_UUIDs.resize(o->face_UUIDs.size());
        for (size_t f = 0; f < o->face_UUIDs.size(); f++) {
            polymesh_new->face_UUIDs.at(f) = UUID_source_to_copy.at(o->face_UUIDs.at(f));
        }
        polymesh_new->rebuildFaceLookup();

        objects[currentObjectID] = polymesh_new;
    } else if (type == OBJECT_TYPE_CONE) {
        Cone *o = getConeObjectPointer_private(ObjID);

        // Copy the nodes and radii from the source object's local-frame storage. getNodeCoordinates() and getNodeRadii() have the source transform applied, and the transformation matrix is assigned to the new
        // object further below, so going through them would apply the transform twice.
        auto *cone_new = (new Cone(currentObjectID, UUIDs_copy, o->nodes.at(0), o->nodes.at(1), o->radii.at(0), o->radii.at(1), o->subdiv, texturefile.c_str(), this));

        objects[currentObjectID] = cone_new;
    }

    copyObjectData(ObjID, currentObjectID);

    float T[16];
    getObjectPointer_private(ObjID)->getTransformationMatrix(T);

    getObjectPointer_private(currentObjectID)->setTransformationMatrix(T);

    currentObjectID++;
    return currentObjectID - 1;
}

std::vector<uint> Context::filterObjectsByData(const std::vector<uint> &IDs, const char *object_data, float threshold, const char *comparator) const {
    std::vector<uint> output_object_IDs;
    output_object_IDs.resize(IDs.size());
    uint passed_count = 0;

    WarningAggregator warnings;

    for (uint i = 0; i < IDs.size(); i++) {
        if (doesObjectDataExist(IDs.at(i), object_data)) {
            HeliosDataType type = getObjectDataType(object_data);
            if (type == HELIOS_TYPE_UINT) {
                uint R;
                getObjectData(IDs.at(i), object_data, R);
                if (strcmp(comparator, "<") == 0) {
                    if (float(R) < threshold) {
                        output_object_IDs.at(passed_count) = IDs.at(i);
                        passed_count++;
                    }
                } else if (strcmp(comparator, ">") == 0) {
                    if (float(R) > threshold) {
                        output_object_IDs.at(passed_count) = IDs.at(i);
                        passed_count++;
                    }
                } else if (strcmp(comparator, "=") == 0) {
                    if (float(R) == threshold) {
                        output_object_IDs.at(passed_count) = IDs.at(i);
                        passed_count++;
                    }
                }
            } else if (type == HELIOS_TYPE_FLOAT) {
                float R;
                getObjectData(IDs.at(i), object_data, R);

                if (strcmp(comparator, "<") == 0) {
                    if (R < threshold) {
                        output_object_IDs.at(passed_count) = IDs.at(i);
                        passed_count++;
                    }
                } else if (strcmp(comparator, ">") == 0) {
                    if (R > threshold) {
                        output_object_IDs.at(passed_count) = IDs.at(i);
                        passed_count++;
                    }
                } else if (strcmp(comparator, "=") == 0) {
                    if (R == threshold) {
                        output_object_IDs.at(passed_count) = IDs.at(i);
                        passed_count++;
                    }
                }
            } else if (type == HELIOS_TYPE_INT) {
                int R;
                getObjectData(IDs.at(i), object_data, R);

                if (strcmp(comparator, "<") == 0) {
                    if (float(R) < threshold) {
                        output_object_IDs.at(passed_count) = IDs.at(i);
                        passed_count++;
                    }
                } else if (strcmp(comparator, ">") == 0) {
                    if (float(R) > threshold) {
                        output_object_IDs.at(passed_count) = IDs.at(i);
                        passed_count++;
                    }
                } else if (strcmp(comparator, "=") == 0) {
                    if (float(R) == threshold) {
                        output_object_IDs.at(passed_count) = IDs.at(i);
                        passed_count++;
                    }
                }
            } else {
                warnings.addWarning("object_data_wrong_type", "Object data not of type UINT, INT, or FLOAT. Filtering for other types not yet supported.");
            }
        }
    }

    warnings.report(std::cerr);

    output_object_IDs.resize(passed_count);

    return output_object_IDs;
}

void Context::translateObject(uint ObjID, const vec3 &shift) const {
#ifdef HELIOS_DEBUG
    if (!doesObjectExist(ObjID)) {
        helios_runtime_error("ERROR (Context::translateObject): Object ID of " + std::to_string(ObjID) + " not found in the context.");
    }
#endif
    getObjectPointer_private(ObjID)->translate(shift);
}

void Context::translateObject(const std::vector<uint> &ObjIDs, const vec3 &shift) const {
    for (uint ID: ObjIDs) {
        translateObject(ID, shift);
    }
}

void Context::rotateObject(uint ObjID, float rotation_radians, const char *rotation_axis_xyz) const {
#ifdef HELIOS_DEBUG
    if (!doesObjectExist(ObjID)) {
        helios_runtime_error("ERROR (Context::rotateObject): Object ID of " + std::to_string(ObjID) + " not found in the context.");
    }
#endif
    getObjectPointer_private(ObjID)->rotate(rotation_radians, rotation_axis_xyz);
}

void Context::rotateObject(const std::vector<uint> &ObjIDs, float rotation_radians, const char *rotation_axis_xyz) const {
    for (uint ID: ObjIDs) {
        rotateObject(ID, rotation_radians, rotation_axis_xyz);
    }
}

void Context::rotateObject(uint ObjID, float rotation_radians, const vec3 &rotation_axis_vector) const {
#ifdef HELIOS_DEBUG
    if (!doesObjectExist(ObjID)) {
        helios_runtime_error("ERROR (Context::rotateObject): Object ID of " + std::to_string(ObjID) + " not found in the context.");
    }
#endif
    getObjectPointer_private(ObjID)->rotate(rotation_radians, rotation_axis_vector);
}

void Context::rotateObject(const std::vector<uint> &ObjIDs, float rotation_radians, const vec3 &rotation_axis_vector) const {
    for (uint ID: ObjIDs) {
        rotateObject(ID, rotation_radians, rotation_axis_vector);
    }
}

void Context::rotateObject(uint ObjID, float rotation_radians, const vec3 &rotation_origin, const vec3 &rotation_axis_vector) const {
#ifdef HELIOS_DEBUG
    if (!doesObjectExist(ObjID)) {
        helios_runtime_error("ERROR (Context::rotateObject): Object ID of " + std::to_string(ObjID) + " not found in the context.");
    }
#endif
    getObjectPointer_private(ObjID)->rotate(rotation_radians, rotation_origin, rotation_axis_vector);
}

void Context::rotateObject(const std::vector<uint> &ObjIDs, float rotation_radians, const vec3 &rotation_origin, const vec3 &rotation_axis_vector) const {
    for (uint ID: ObjIDs) {
        rotateObject(ID, rotation_radians, rotation_origin, rotation_axis_vector);
    }
}

void Context::rotateObjectAboutOrigin(uint ObjID, float rotation_radians, const vec3 &rotation_axis_vector) const {
#ifdef HELIOS_DEBUG
    if (!doesObjectExist(ObjID)) {
        helios_runtime_error("ERROR (Context::rotateObjectAboutOrigin): Object ID of " + std::to_string(ObjID) + " not found in the context.");
    }
#endif
    getObjectPointer_private(ObjID)->rotate(rotation_radians, objects.at(ObjID)->object_origin, rotation_axis_vector);
}

void Context::rotateObjectAboutOrigin(const std::vector<uint> &ObjIDs, float rotation_radians, const vec3 &rotation_axis_vector) const {
    for (uint ID: ObjIDs) {
        rotateObject(ID, rotation_radians, objects.at(ID)->object_origin, rotation_axis_vector);
    }
}

void Context::scaleObject(uint ObjID, const helios::vec3 &scalefact) const {
#ifdef HELIOS_DEBUG
    if (!doesObjectExist(ObjID)) {
        helios_runtime_error("ERROR (Context::scaleObject): Object ID of " + std::to_string(ObjID) + " not found in the context.");
    }
#endif
    getObjectPointer_private(ObjID)->scale(scalefact);
}

void Context::scaleObject(const std::vector<uint> &ObjIDs, const helios::vec3 &scalefact) const {
    for (uint ID: ObjIDs) {
        scaleObject(ID, scalefact);
    }
}

void Context::scaleObjectAboutCenter(uint ObjID, const helios::vec3 &scalefact) const {
#ifdef HELIOS_DEBUG
    if (!doesObjectExist(ObjID)) {
        helios_runtime_error("ERROR (Context::scaleObjectAboutCenter): Object ID of " + std::to_string(ObjID) + " not found in the context.");
    }
#endif
    getObjectPointer_private(ObjID)->scaleAboutCenter(scalefact);
}

void Context::scaleObjectAboutCenter(const std::vector<uint> &ObjIDs, const helios::vec3 &scalefact) const {
    for (uint ID: ObjIDs) {
        scaleObjectAboutCenter(ID, scalefact);
    }
}

void Context::scaleObjectAboutPoint(uint ObjID, const helios::vec3 &scalefact, const helios::vec3 &point) const {
#ifdef HELIOS_DEBUG
    if (!doesObjectExist(ObjID)) {
        helios_runtime_error("ERROR (Context::scaleObjectAboutPoint): Object ID of " + std::to_string(ObjID) + " not found in the context.");
    }
#endif
    getObjectPointer_private(ObjID)->scaleAboutPoint(scalefact, point);
}

void Context::scaleObjectAboutPoint(const std::vector<uint> &ObjIDs, const helios::vec3 &scalefact, const helios::vec3 &point) const {
    for (uint ID: ObjIDs) {
        scaleObjectAboutPoint(ID, scalefact, point);
    }
}

void Context::scaleObjectAboutOrigin(uint ObjID, const helios::vec3 &scalefact) const {
#ifdef HELIOS_DEBUG
    if (!doesObjectExist(ObjID)) {
        helios_runtime_error("ERROR (Context::scaleObjectAboutOrigin): Object ID of " + std::to_string(ObjID) + " not found in the context.");
    }
#endif
    getObjectPointer_private(ObjID)->scaleAboutPoint(scalefact, objects.at(ObjID)->object_origin);
}

void Context::scaleObjectAboutOrigin(const std::vector<uint> &ObjIDs, const helios::vec3 &scalefact) const {
    for (uint ID: ObjIDs) {
        scaleObjectAboutPoint(ID, scalefact, objects.at(ID)->object_origin);
    }
}

std::vector<uint> Context::getObjectPrimitiveUUIDs(uint ObjID) const {
#ifdef HELIOS_DEBUG
    if (!doesObjectExist(ObjID) && ObjID != 0) {
        helios_runtime_error("ERROR (Context::getObjectPrimitiveUUIDs): Object ID of " + std::to_string(ObjID) + " not found in the context.");
    }
#endif

    if (ObjID == 0) {
        // \todo This is inefficient and should be improved by storing the UUIDs for all objID = 0 primitives in the Context.
        std::vector<uint> UUIDs;
        UUIDs.reserve(getPrimitiveCount());
        for (uint UUID: getAllUUIDs()) {
            if (getPrimitiveParentObjectID(UUID) == 0) {
                UUIDs.push_back(UUID);
            }
        }
        return UUIDs;
    }

    return getObjectPointer_private(ObjID)->getPrimitiveUUIDs();
}

std::vector<uint> Context::getObjectPrimitiveUUIDs(const std::vector<uint> &ObjIDs) const {
    std::vector<uint> output_UUIDs;

    for (uint ObjID: ObjIDs) {
#ifdef HELIOS_DEBUG
        if (!doesObjectExist(ObjID)) {
            helios_runtime_error("ERROR (Context::getObjectPrimitiveUUIDs): Object ID of " + std::to_string(ObjID) + " not found in the context.");
        }
#endif
        const std::vector<uint> &current_UUIDs = getObjectPrimitiveUUIDs(ObjID);
        output_UUIDs.insert(output_UUIDs.end(), current_UUIDs.begin(), current_UUIDs.end());
    }
    return output_UUIDs;
}

std::vector<uint> Context::getObjectPrimitiveUUIDs(const std::vector<std::vector<uint>> &ObjIDs) const {
    std::vector<uint> output_UUIDs;

    for (uint j = 0; j < ObjIDs.size(); j++) {
        for (uint i = 0; i < ObjIDs.at(j).size(); i++) {
#ifdef HELIOS_DEBUG
            if (!doesObjectExist(ObjIDs.at(j).at(i))) {
                helios_runtime_error("ERROR (Context::getObjectPrimitiveUUIDs): Object ID of " + std::to_string(ObjIDs.at(j).at(i)) + " not found in the context.");
            }
#endif

            const std::vector<uint> &current_UUIDs = getObjectPointer_private(ObjIDs.at(j).at(i))->getPrimitiveUUIDs();
            output_UUIDs.insert(output_UUIDs.end(), current_UUIDs.begin(), current_UUIDs.end());
        }
    }
    return output_UUIDs;
}

helios::ObjectType Context::getObjectType(uint ObjID) const {
    if (ObjID == 0) {
        return OBJECT_TYPE_NONE;
    }
#ifdef HELIOS_DEBUG
    if (!doesObjectExist(ObjID)) {
        helios_runtime_error("ERROR (Context::getObjectType): Object ID of " + std::to_string(ObjID) + " not found in the context.");
    }
#endif
    return getObjectPointer_private(ObjID)->getObjectType();
}

float Context::getTileObjectAreaRatio(uint ObjID) const {
#ifdef HELIOS_DEBUG
    if (!doesObjectExist(ObjID)) {
        helios_runtime_error("ERROR (Context::getTileObjectAreaRatio): Object ID of " + std::to_string(ObjID) + " not found in the context.");
    }
#endif
    if (getObjectPointer_private(ObjID)->getObjectType() != OBJECT_TYPE_TILE) {
        std::cerr << "WARNING (Context::getTileObjectAreaRatio): ObjectID " << ObjID << " is not a tile object. Skipping..." << std::endl;
        return 0.0;
    }

    if (!(getObjectPointer_private(ObjID)->arePrimitivesComplete())) {
        std::cerr << "WARNING (Context::getTileObjectAreaRatio): ObjectID " << ObjID << " is missing primitives. Area ratio calculated is area of non-missing subpatches divided by the area of an individual subpatch." << std::endl;
    }

    const int2 &subdiv = getTileObjectPointer_private(ObjID)->getSubdivisionCount();
    if (subdiv.x == 1 && subdiv.y == 1) {
        return 1.0;
    }

    float area = getTileObjectPointer_private(ObjID)->getArea();
    const vec2 size = getTileObjectPointer_private(ObjID)->getSize();

    float subpatch_area = size.x * size.y / scast<float>(subdiv.x * subdiv.y);
    return area / subpatch_area;
}

std::vector<float> Context::getTileObjectAreaRatio(const std::vector<uint> &ObjIDs) const {
    std::vector<float> AreaRatios(ObjIDs.size());
    for (uint i = 0; i < ObjIDs.size(); i++) {
        AreaRatios.at(i) = getTileObjectAreaRatio(ObjIDs.at(i));
    }

    return AreaRatios;
}

void Context::regenerateTileObjectSubpatches(uint ObjID, const int2 &new_subdiv) {
    Tile *tile = getTileObjectPointer_private(ObjID);
    const std::vector<uint> UUIDs_old = tile->getPrimitiveUUIDs();
    const int2 old_subdiv = tile->getSubdivisionCount();

    // The tile's transformation matrix maps the canonical unit tile (1x1, centered at the origin in the
    // x-y plane) to world space, and so fully captures its size, orientation and position. Reconstructing
    // this mapping from the tile normal alone is lossy (it discards in-plane rotation and is ambiguous for
    // horizontal tiles), so instead we build the new sub-patches in canonical space and reapply the
    // existing transform.
    float M[16];
    tile->getTransformationMatrix(M);

    Patch *first_patch = getPatchPointer_private(UUIDs_old.front());
    const bool textured = first_patch->hasTexture();

    // An untextured sub-patch maps its whole class map, so copying it to more (or fewer) sub-patches would repeat it a different number of times
    if (!textured) {
        for (uint UUID: UUIDs_old) {
            if (doesPrimitiveExist(UUID) && getPrimitivePointer_private(UUID)->spectral_class_map_ID != 0) {
                helios_runtime_error(
                        "ERROR (Context::setTileObjectSubdivisionCount): Tile object " + std::to_string(ObjID) + " has no texture and its sub-patch " + std::to_string(UUID) +
                        " has a spectral texture, which each sub-patch maps whole. Subdividing it again would repeat the class map on every new sub-patch. Remove the spectral textures with Context::clearPrimitiveSpectralTexture() first and assign them again afterwards, or give the tile a texture.");
            }
        }
    }

    // Build a canonical unit-tile template with the requested subdivision count. The tile's texture repeat
    // count must be carried through, otherwise the template is built with the default repeat of 1x1 and a
    // single copy of the texture ends up stretched across the whole tile. The requested (uncorrected)
    // repeat is passed so that addTileObject() re-derives the correction against the new subdivision count.
    uint template_ObjID;
    if (textured) {
        template_ObjID = addTileObject(make_vec3(0, 0, 0), make_vec2(1, 1), nullrotation, new_subdiv, tile->getTextureFile().c_str(), tile->getTextureRepeat());
    } else {
        RGBcolor color = getPrimitiveColor(UUIDs_old.front());
        template_ObjID = addTileObject(make_vec3(0, 0, 0), make_vec2(1, 1), nullrotation, new_subdiv, color);
    }

    // addTileObject() constructs the tile with the subdivision count it is given, but read it back from the
    // template rather than assuming new_subdiv so that this stays correct if that ever changes. Note that it
    // is the texture *repeat* passed above that may legitimately be down-corrected, to a divisor of the new
    // subdivision count (see Context::addTileObject).
    const std::vector<uint> template_UUIDs = getTileObjectPointer_private(template_ObjID)->getPrimitiveUUIDs();
    const int2 corrected_subdiv = getTileObjectPointer_private(template_ObjID)->getSubdivisionCount();
    std::vector<uint> UUIDs_new = copyPrimitive(template_UUIDs); // index-aligned with template_UUIDs

    // Map each new sub-patch from canonical unit space into the original tile's frame.
    transformObjectPrimitives_private(UUIDs_new, M);
    for (uint UUID: UUIDs_new) {
        getPrimitivePointer_private(UUID)->setParentObjectID(ObjID);
    }

    // Preserve per-sub-patch primitive data. Because the subdivision count may change, there is no 1:1
    // mapping between old and new sub-patches, so each new sub-patch inherits all data from the old
    // sub-patch whose grid cell contains the new sub-patch's center (an exact index-for-index copy when
    // the count is unchanged). The template patches live in canonical [-0.5,0.5] space, so their centers
    // map directly to a cell of the old subdivision grid without inverting the transform.
    bool any_old_has_data = false;
    for (uint UUID: UUIDs_old) {
        if (!listPrimitiveData(UUID).empty()) {
            any_old_has_data = true;
            break;
        }
    }
    // A tile that has lost a sub-patch no longer lines up with its grid, so its first sub-patch's material is used for all of the new ones
    const bool old_grid_is_complete = UUIDs_old.size() == scast<size_t>(old_subdiv.x) * scast<size_t>(old_subdiv.y);
    for (size_t k = 0; k < UUIDs_new.size(); k++) {
        const vec3 canonical_center = getPatchCenter(template_UUIDs.at(k)); // canonical space (z=0)
        const float u = canonical_center.x + 0.5f; // -> [0,1)
        const float v = canonical_center.y + 0.5f;
        int old_i = static_cast<int>(std::floor(u * scast<float>(old_subdiv.x)));
        int old_j = static_cast<int>(std::floor(v * scast<float>(old_subdiv.y)));
        old_i = std::max(0, std::min(old_subdiv.x - 1, old_i));
        old_j = std::max(0, std::min(old_subdiv.y - 1, old_j));
        const size_t old_index = scast<size_t>(old_j) * scast<size_t>(old_subdiv.x) + scast<size_t>(old_i); // row-major, matches addTileObject
        if (any_old_has_data && old_index < UUIDs_old.size() && doesPrimitiveExist(UUIDs_old.at(old_index))) {
            copyPrimitiveData(UUIDs_old.at(old_index), UUIDs_new.at(k));
        }
        // The template was built with an automatic material, which would lose a material given to the tile after it was created, along with the data and texture color override it carries
        const uint old_material_source = old_grid_is_complete ? UUIDs_old.at(old_index) : UUIDs_old.front();
        setPrimitiveMaterial(getPrimitivePointer_private(UUIDs_new.at(k)), getPrimitivePointer_private(old_material_source)->materialID);
        getPrimitivePointer_private(UUIDs_new.at(k))->color_texture_ID = getPrimitivePointer_private(old_material_source)->color_texture_ID;
        getPrimitivePointer_private(UUIDs_new.at(k))->spectral_class_map_ID = getPrimitivePointer_private(old_material_source)->spectral_class_map_ID;
        getPrimitivePointer_private(UUIDs_new.at(k))->spectral_palette_ID = getPrimitivePointer_private(old_material_source)->spectral_palette_ID;
        if (getPrimitivePointer_private(UUIDs_new.at(k))->spectral_class_map_ID != 0) {
            spectral_texture_revision.markModified(); // a primitive given a spectral texture (see getSpectralTextureRevision())
        }
    }

    tile->setPrimitiveUUIDs(UUIDs_new);
    tile->setSubdivisionCount(corrected_subdiv);
    tile->setTransformationMatrix(M);

    deleteObject(template_ObjID);
    deletePrimitive(UUIDs_old);
}

void Context::setTileObjectSubdivisionCount(const std::vector<uint> &ObjIDs, const int2 &new_subdiv) {
    // collect the valid tile objects to regenerate
    std::vector<uint> tile_ObjectIDs;
    WarningAggregator warnings;

    for (uint ObjID: ObjIDs) {
#ifdef HELIOS_DEBUG
        if (!doesObjectExist(ObjID)) {
            helios_runtime_error("ERROR (Context::setTileObjectSubdivisionCount): Object ID of " + std::to_string(ObjID) + " not found in the context.");
        }
#endif

        if (getObjectPointer_private(ObjID)->getObjectType() != OBJECT_TYPE_TILE) {
            warnings.addWarning("not_a_tile_object", "ObjectID " + std::to_string(ObjID) + " is not a tile object. Skipping...");
        } else if (!(getObjectPointer_private(ObjID)->arePrimitivesComplete())) {
            warnings.addWarning("tile_object_missing_primitives", "ObjectID " + std::to_string(ObjID) + " is missing primitives. Skipping...");
        } else {
            tile_ObjectIDs.push_back(ObjID);
        }
    }

    warnings.report(std::cerr);

    // Regenerate the sub-patches preserving each tile's orientation (texture handled per-tile in the helper).
    for (uint tile_ObjectID: tile_ObjectIDs) {
        regenerateTileObjectSubpatches(tile_ObjectID, new_subdiv);
    }
}

void Context::setTileObjectSubdivisionCount(const std::vector<uint> &ObjIDs, float area_ratio) {
    // The area ratio is (total tile area / individual sub-patch area), which cannot be less than 1.
    if (area_ratio < 1.f) {
        helios_runtime_error("ERROR (Context::setTileObjectSubdivisionCount): Area ratio must be greater than or equal to 1 (it is the ratio of the whole tile area to an individual sub-patch area). Received " + std::to_string(area_ratio) + ".");
    }

    // collect the valid tile objects to regenerate
    std::vector<uint> tile_ObjectIDs;
    WarningAggregator warnings;
    for (uint ObjID: ObjIDs) {
#ifdef HELIOS_DEBUG
        if (!doesObjectExist(ObjID)) {
            helios_runtime_error("ERROR (Context::setTileObjectSubdivisionCount): Object ID of " + std::to_string(ObjID) + " not found in the context.");
        }
#endif

        if (getObjectPointer_private(ObjID)->getObjectType() != OBJECT_TYPE_TILE) {
            warnings.addWarning("not_a_tile_object", "ObjectID " + std::to_string(ObjID) + " is not a tile object. Skipping...");
        } else if (!(getObjectPointer_private(ObjID)->arePrimitivesComplete())) {
            warnings.addWarning("tile_object_missing_primitives", "ObjectID " + std::to_string(ObjID) + " is missing primitives. Skipping...");
        } else {
            tile_ObjectIDs.push_back(ObjID);
        }
    }

    warnings.report(std::cerr);

    // Regenerate the sub-patches for every tile object, choosing per-tile a subdivision count that yields
    // the requested area ratio (total tile area / individual sub-patch area), while preserving orientation.
    for (uint tile_ObjectID: tile_ObjectIDs) {
        Tile *current_object_pointer = getTileObjectPointer_private(tile_ObjectID);

        vec2 size = current_object_pointer->getSize();
        float tile_area = current_object_pointer->getArea();

        // subpatch dimensions needed to keep the correct ratio and have the solid fraction area = the input area
        float subpatch_dimension = sqrtf(tile_area / area_ratio);
        float subpatch_per_x = size.x / subpatch_dimension;
        float subpatch_per_y = size.y / subpatch_dimension;

        float option_1_AR = (tile_area / (size.x / ceil(subpatch_per_x) * size.y / floor(subpatch_per_y))) - area_ratio;
        float option_2_AR = (tile_area / (size.x / floor(subpatch_per_x) * size.y / ceil(subpatch_per_y))) - area_ratio;

        int2 new_subdiv;
        if ((int) area_ratio == 1) {
            new_subdiv = make_int2(1, 1);
        } else if (option_1_AR >= option_2_AR) {
            new_subdiv = make_int2(ceil(subpatch_per_x), floor(subpatch_per_y));
        } else {
            new_subdiv = make_int2(floor(subpatch_per_x), ceil(subpatch_per_y));
        }

        regenerateTileObjectSubpatches(tile_ObjectID, new_subdiv);
    }
}


std::vector<uint> Context::addSphere(uint Ndivs, const vec3 &center, float radius) {
    RGBcolor color = make_RGBcolor(0.f, 0.75f, 0.f); // Default color is green

    return addSphere(Ndivs, center, radius, color);
}

std::vector<uint> Context::addSphere(uint Ndivs, const vec3 &center, float radius, const RGBcolor &color) {
    std::vector<uint> UUID;

    float dtheta = PI_F / float(Ndivs);
    float dphi = 2.0f * PI_F / float(Ndivs);

    // bottom cap
    for (int j = 0; j < Ndivs; j++) {
        vec3 v0 = center + sphere2cart(make_SphericalCoord(radius, -0.5f * PI_F, 0));
        vec3 v1 = center + sphere2cart(make_SphericalCoord(radius, -0.5f * PI_F + dtheta, float(j) * dphi));
        vec3 v2 = center + sphere2cart(make_SphericalCoord(radius, -0.5f * PI_F + dtheta, float(j + 1) * dphi));

        UUID.push_back(addTriangle(v0, v1, v2, color));
    }

    // top cap
    for (int j = 0; j < Ndivs; j++) {
        vec3 v0 = center + sphere2cart(make_SphericalCoord(radius, 0.5f * PI_F, 0));
        vec3 v1 = center + sphere2cart(make_SphericalCoord(radius, 0.5f * PI_F - dtheta, float(j) * dphi));
        vec3 v2 = center + sphere2cart(make_SphericalCoord(radius, 0.5f * PI_F - dtheta, float(j + 1) * dphi));

        UUID.push_back(addTriangle(v2, v1, v0, color));
    }

    // middle
    for (int j = 0; j < Ndivs; j++) {
        for (int i = 1; i < Ndivs - 1; i++) {
            vec3 v0 = center + sphere2cart(make_SphericalCoord(radius, -0.5f * PI_F + float(i) * dtheta, float(j) * dphi));
            vec3 v1 = center + sphere2cart(make_SphericalCoord(radius, -0.5f * PI_F + float(i + 1) * dtheta, float(j) * dphi));
            vec3 v2 = center + sphere2cart(make_SphericalCoord(radius, -0.5f * PI_F + float(i + 1) * dtheta, float(j + 1) * dphi));
            vec3 v3 = center + sphere2cart(make_SphericalCoord(radius, -0.5f * PI_F + float(i) * dtheta, float(j + 1) * dphi));

            UUID.push_back(addTriangle(v0, v1, v2, color));
            UUID.push_back(addTriangle(v0, v2, v3, color));
        }
    }

    return UUID;
}

std::vector<uint> Context::addSphere(uint Ndivs, const vec3 &center, float radius, const char *texturefile) {
    if (!validateTextureFileExtenstion(texturefile)) {
        helios_runtime_error("ERROR (Context::addSphere): Texture file " + std::string(texturefile) + " is not PNG or JPEG format.");
    } else if (!doesTextureFileExist(texturefile)) {
        helios_runtime_error("ERROR (Context::addSphere): Texture file " + std::string(texturefile) + " does not exist.");
    }

    std::vector<uint> UUID;

    float dtheta = PI_F / float(Ndivs);
    float dphi = 2.0f * PI_F / float(Ndivs);

    // bottom cap
    for (int j = 0; j < Ndivs; j++) {
        vec3 v0 = center + sphere2cart(make_SphericalCoord(radius, -0.5f * PI_F, 0));
        vec3 v1 = center + sphere2cart(make_SphericalCoord(radius, -0.5f * PI_F + dtheta, float(j) * dphi));
        vec3 v2 = center + sphere2cart(make_SphericalCoord(radius, -0.5f * PI_F + dtheta, float(j + 1) * dphi));

        vec3 n0 = v0 - center;
        n0.normalize();
        vec3 n1 = v1 - center;
        n1.normalize();
        vec3 n2 = v2 - center;
        n2.normalize();

        vec2 uv0 = make_vec2(1.f - atan2f(sin((float(j) + 0.5f) * dphi), -cos((float(j) + 0.5f) * dphi)) / (2.f * PI_F) - 0.5f, 1.f - n0.z * 0.5f - 0.5f);
        vec2 uv1 = make_vec2(1.f - atan2f(n1.x, -n1.y) / (2.f * PI_F) - 0.5f, 1.f - n1.z * 0.5f - 0.5f);
        vec2 uv2 = make_vec2(1.f - atan2f(n2.x, -n2.y) / (2.f * PI_F) - 0.5f, 1.f - n2.z * 0.5f - 0.5f);

        if (j == Ndivs - 1) {
            uv2.x = 1;
        }

        uint triangle_uuid = addTriangle(v0, v1, v2, texturefile, uv0, uv1, uv2);
        if (getPrimitiveArea(triangle_uuid) > 0) {
            UUID.push_back(triangle_uuid);
        } else {
            deletePrimitive(triangle_uuid);
        }
    }

    // top cap
    for (int j = 0; j < Ndivs; j++) {
        vec3 v0 = center + sphere2cart(make_SphericalCoord(radius, 0.5f * PI_F, 0));
        vec3 v1 = center + sphere2cart(make_SphericalCoord(radius, 0.5f * PI_F - dtheta, float(j + 1) * dphi));
        vec3 v2 = center + sphere2cart(make_SphericalCoord(radius, 0.5f * PI_F - dtheta, float(j) * dphi));

        vec3 n0 = v0 - center;
        n0.normalize();
        vec3 n1 = v1 - center;
        n1.normalize();
        vec3 n2 = v2 - center;
        n2.normalize();

        vec2 uv0 = make_vec2(1.f - atan2f(sinf((float(j) + 0.5f) * dphi), -cosf((float(j) + 0.5f) * dphi)) / (2.f * PI_F) - 0.5f, 1.f - n0.z * 0.5f - 0.5f);
        vec2 uv1 = make_vec2(1.f - atan2f(n1.x, -n1.y) / (2.f * PI_F) - 0.5f, 1.f - n1.z * 0.5f - 0.5f);
        vec2 uv2 = make_vec2(1.f - atan2f(n2.x, -n2.y) / (2.f * PI_F) - 0.5f, 1.f - n2.z * 0.5f - 0.5f);

        if (j == Ndivs - 1) {
            uv2.x = 1;
        }

        uint triangle_uuid = addTriangle(v0, v1, v2, texturefile, uv0, uv1, uv2);
        if (getPrimitiveArea(triangle_uuid) > 0) {
            UUID.push_back(triangle_uuid);
        } else {
            deletePrimitive(triangle_uuid);
        }
    }

    // middle
    for (int j = 0; j < Ndivs; j++) {
        for (int i = 1; i < Ndivs - 1; i++) {
            vec3 v0 = center + sphere2cart(make_SphericalCoord(radius, -0.5f * PI_F + float(i) * dtheta, float(j) * dphi));
            vec3 v1 = center + sphere2cart(make_SphericalCoord(radius, -0.5f * PI_F + float(i + 1) * dtheta, float(j) * dphi));
            vec3 v2 = center + sphere2cart(make_SphericalCoord(radius, -0.5f * PI_F + float(i + 1) * dtheta, float(j + 1) * dphi));
            vec3 v3 = center + sphere2cart(make_SphericalCoord(radius, -0.5f * PI_F + float(i) * dtheta, float(j + 1) * dphi));

            vec3 n0 = v0 - center;
            n0.normalize();
            vec3 n1 = v1 - center;
            n1.normalize();
            vec3 n2 = v2 - center;
            n2.normalize();
            vec3 n3 = v3 - center;
            n3.normalize();

            vec2 uv0 = make_vec2(1.f - atan2f(n0.x, -n0.y) / (2.f * PI_F) - 0.5f, 1.f - n0.z * 0.5f - 0.5f);
            vec2 uv1 = make_vec2(1.f - atan2f(n1.x, -n1.y) / (2.f * PI_F) - 0.5f, 1.f - n1.z * 0.5f - 0.5f);
            vec2 uv2 = make_vec2(1.f - atan2f(n2.x, -n2.y) / (2.f * PI_F) - 0.5f, 1.f - n2.z * 0.5f - 0.5f);
            vec2 uv3 = make_vec2(1.f - atan2f(n3.x, -n3.y) / (2.f * PI_F) - 0.5f, 1.f - n3.z * 0.5f - 0.5f);

            if (j == Ndivs - 1) {
                uv2.x = 1;
                uv3.x = 1;
            }

            uint triangle_uuid1 = addTriangle(v0, v1, v2, texturefile, uv0, uv1, uv2);
            if (getPrimitiveArea(triangle_uuid1) > 0) {
                UUID.push_back(triangle_uuid1);
            } else {
                deletePrimitive(triangle_uuid1);
            }
            uint triangle_uuid2 = addTriangle(v0, v2, v3, texturefile, uv0, uv2, uv3);
            if (getPrimitiveArea(triangle_uuid2) > 0) {
                UUID.push_back(triangle_uuid2);
            } else {
                deletePrimitive(triangle_uuid2);
            }
        }
    }

    return UUID;
}

std::vector<uint> Context::addTile(const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const int2 &subdiv) {
    RGBcolor color(0.f, 0.75f, 0.f); // Default color is green

    return addTile(center, size, rotation, subdiv, color);
}

std::vector<uint> Context::addTile(const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const int2 &subdiv, const RGBcolor &color) {
    vec2 subsize;
    subsize.x = size.x / float(subdiv.x);
    subsize.y = size.y / float(subdiv.y);

    std::vector<uint> UUID(subdiv.x * subdiv.y);

    size_t t = 0;
    for (uint j = 0; j < subdiv.y; j++) {
        for (uint i = 0; i < subdiv.x; i++) {
            vec3 subcenter = make_vec3(-0.5f * size.x + (float(i) + 0.5f) * subsize.x, -0.5f * size.y + (float(j) + 0.5f) * subsize.y, 0);

            UUID[t] = addPatch(subcenter, subsize, make_SphericalCoord(0, 0), color);

            if (rotation.elevation != 0.f) {
                getPrimitivePointer_private(UUID[t])->rotate(-rotation.elevation, "x");
            }
            if (rotation.azimuth != 0.f) {
                getPrimitivePointer_private(UUID[t])->rotate(-rotation.azimuth, "z");
            }
            getPrimitivePointer_private(UUID[t])->translate(center);

            t++;
        }
    }

    return UUID;
}

std::vector<uint> Context::addTile(const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const int2 &subdiv, const char *texturefile) {
    return addTile(center, size, rotation, subdiv, texturefile, make_int2(1, 1));
}

std::vector<uint> Context::addTile(const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const int2 &subdiv, const char *texturefile, const int2 &texture_repeat) {
    if (!validateTextureFileExtenstion(texturefile)) {
        helios_runtime_error("ERROR (Context::addTile): Texture file " + std::string(texturefile) + " is not PNG or JPEG format.");
    } else if (!doesTextureFileExist(texturefile)) {
        helios_runtime_error("ERROR (Context::addTile): Texture file " + std::string(texturefile) + " does not exist.");
    } else if (texture_repeat.x < 1 || texture_repeat.y < 1) {
        helios_runtime_error("ERROR (Context::addTile): Number of texture repeats must be greater than 0.");
    }

    // Automatically resize the repeat count so that it evenly divides the subdivisions.
    int2 repeat = texture_repeat;
    repeat.x = std::min(subdiv.x, repeat.x);
    repeat.y = std::min(subdiv.y, repeat.y);
    while (subdiv.x % repeat.x != 0) {
        repeat.x--;
    }
    while (subdiv.y % repeat.y != 0) {
        repeat.y--;
    }

    std::vector<uint> UUID;

    vec2 subsize;
    subsize.x = size.x / float(subdiv.x);
    subsize.y = size.y / float(subdiv.y);

    std::vector<helios::vec2> uv(4);
    int2 sub_per_repeat;
    sub_per_repeat.x = subdiv.x / repeat.x;
    sub_per_repeat.y = subdiv.y / repeat.y;
    vec2 uv_sub;
    uv_sub.x = 1.f / float(sub_per_repeat.x);
    uv_sub.y = 1.f / float(sub_per_repeat.y);

    addTexture(texturefile);

    const int2 &sz = textures.at(texturefile).getImageResolution();
    if (subdiv.x >= repeat.x * sz.x || subdiv.y >= repeat.y * sz.y) {
        helios_runtime_error("ERROR (Context::addTile): The resolution of the texture image '" + std::string(texturefile) + "' is lower than the number of tile subdivisions. Increase resolution of the texture image.");
    }

    for (uint j = 0; j < subdiv.y; j++) {
        for (uint i = 0; i < subdiv.x; i++) {
            vec3 subcenter = make_vec3(-0.5f * size.x + (float(i) + 0.5f) * subsize.x, -0.5f * size.y + (float(j) + 0.5f) * subsize.y, 0.f);

            uint i_local = i % sub_per_repeat.x;
            uint j_local = j % sub_per_repeat.y;
            uv.at(0) = make_vec2(float(i_local) * uv_sub.x, float(j_local) * uv_sub.y);
            uv.at(1) = make_vec2(float(i_local + 1) * uv_sub.x, float(j_local) * uv_sub.y);
            uv.at(2) = make_vec2(float(i_local + 1) * uv_sub.x, float(j_local + 1) * uv_sub.y);
            uv.at(3) = make_vec2(float(i_local) * uv_sub.x, float(j_local + 1) * uv_sub.y);

            auto *patch_new = (new Patch(texturefile, uv, textures, 0, currentUUID));

            if (patch_new->getSolidFraction() == 0) {
                delete patch_new;
                continue;
            }

            assert(size.x > 0.f && size.y > 0.f);
            patch_new->scale(make_vec3(subsize.x, subsize.y, 1));

            patch_new->translate(subcenter);

            if (rotation.elevation != 0) {
                patch_new->rotate(-rotation.elevation, "x");
            }
            if (rotation.azimuth != 0) {
                patch_new->rotate(-rotation.azimuth, "z");
            }

            patch_new->translate(center);

            primitives[currentUUID] = patch_new;

            // Set context pointer
            patch_new->context_ptr = this;

            // Create or reuse material with de-duplication
            std::string mat_label = generateMaterialLabel(make_RGBAcolor(0, 0, 0, 1), texturefile, false);
            if (!doesMaterialExist(mat_label)) {
                patch_new->materialID = addMaterial_internal(mat_label, make_RGBAcolor(0, 0, 0, 1), texturefile);
            } else {
                patch_new->materialID = getMaterialIDFromLabel(mat_label);
            }
            // Increment material reference count
            materials[patch_new->materialID].reference_count++;

            currentUUID++;
            UUID.push_back(currentUUID - 1);
        }
    }

    // Sub-patches are constructed directly rather than through addPatch(), so the cache is invalidated here.
    invalidateAllUUIDsCache();

    return UUID;
}

std::vector<uint> Context::addTube(uint Ndivs, const std::vector<vec3> &nodes, const std::vector<float> &radius) {
    std::vector<RGBcolor> color(nodes.size(), make_RGBcolor(0.f, 0.75f, 0.f));

    return addTube(Ndivs, nodes, radius, color);
}

std::vector<uint> Context::addTube(uint radial_subdivisions, const std::vector<vec3> &nodes, const std::vector<float> &radius, const std::vector<RGBcolor> &color) {
    const uint node_count = nodes.size();

    if (node_count == 0) {
        helios_runtime_error("ERROR (Context::addTube): Node and radius arrays are empty.");
    } else if (node_count != radius.size()) {
        helios_runtime_error("ERROR (Context::addTube): Size of `nodes' and `radius' arguments must agree.");
    } else if (node_count != color.size()) {
        helios_runtime_error("ERROR (Context::addTube): Size of `nodes' and `color' arguments must agree.");
    }

    vec3 vec, convec;
    std::vector<float> cfact(radial_subdivisions + 1);
    std::vector<float> sfact(radial_subdivisions + 1);
    std::vector<std::vector<vec3>> xyz;
    resize_vector(xyz, node_count, radial_subdivisions + 1);

    vec3 nvec(0.1817f, 0.6198f, 0.7634f); // random vector to get things going

    for (int j = 0; j < radial_subdivisions + 1; j++) {
        cfact[j] = cosf(2.f * PI_F * float(j) / float(radial_subdivisions));
        sfact[j] = sinf(2.f * PI_F * float(j) / float(radial_subdivisions));
    }

    for (int i = 0; i < node_count; i++) { // looping over tube segments

        if (radius.at(i) < 0) {
            helios_runtime_error("ERROR (Context::addTube): Radius of tube must be positive.");
        }

        if (i == 0) {
            vec.x = nodes[i + 1].x - nodes[i].x;
            vec.y = nodes[i + 1].y - nodes[i].y;
            vec.z = nodes[i + 1].z - nodes[i].z;
        } else if (i == node_count - 1) {
            vec.x = nodes[i].x - nodes[i - 1].x;
            vec.y = nodes[i].y - nodes[i - 1].y;
            vec.z = nodes[i].z - nodes[i - 1].z;
        } else {
            vec.x = 0.5f * ((nodes[i].x - nodes[i - 1].x) + (nodes[i + 1].x - nodes[i].x));
            vec.y = 0.5f * ((nodes[i].y - nodes[i - 1].y) + (nodes[i + 1].y - nodes[i].y));
            vec.z = 0.5f * ((nodes[i].z - nodes[i - 1].z) + (nodes[i + 1].z - nodes[i].z));
        }

        // Ensure nvec is not parallel to vec to avoid degenerate cross products
        vec.normalize();
        if (fabs(nvec * vec) > 0.95f) {
            nvec = vec3(0.1817f, 0.6198f, 0.7634f); // Reset to original random vector
            if (fabs(nvec * vec) > 0.95f) {
                nvec = vec3(1.0f, 0.0f, 0.0f); // Use x-axis if still parallel
            }
        }
        // Also handle nearly vertical axes
        if (fabs(vec.z) > 0.95f) {
            nvec = vec3(1.0f, 0.0f, 0.0f); // Use horizontal direction for vertical axes
        }

        convec = cross(nvec, vec);
        convec.normalize();
        nvec = cross(vec, convec);
        nvec.normalize();

        for (int j = 0; j < radial_subdivisions + 1; j++) {
            vec3 normal;
            normal.x = cfact[j] * radius[i] * nvec.x + sfact[j] * radius[i] * convec.x;
            normal.y = cfact[j] * radius[i] * nvec.y + sfact[j] * radius[i] * convec.y;
            normal.z = cfact[j] * radius[i] * nvec.z + sfact[j] * radius[i] * convec.z;

            xyz[j][i].x = nodes[i].x + normal.x;
            xyz[j][i].y = nodes[i].y + normal.y;
            xyz[j][i].z = nodes[i].z + normal.z;
        }
    }

    vec3 v0, v1, v2;
    std::vector<uint> UUIDs(2 * (node_count - 1) * radial_subdivisions);

    int ii = 0;
    for (int i = 0; i < node_count - 1; i++) {
        for (int j = 0; j < radial_subdivisions; j++) {
            v0 = xyz[j][i];
            v1 = xyz[j + 1][i + 1];
            v2 = xyz[j + 1][i];

            UUIDs.at(ii) = addTriangle(v0, v1, v2, color.at(i));

            v0 = xyz[j][i];
            v1 = xyz[j][i + 1];
            v2 = xyz[j + 1][i + 1];

            UUIDs.at(ii + 1) = addTriangle(v0, v1, v2, color.at(i));

            ii += 2;
        }
    }

    return UUIDs;
}

std::vector<uint> Context::addTube(uint radial_subdivisions, const std::vector<vec3> &nodes, const std::vector<float> &radius, const char *texturefile) {
    if (!validateTextureFileExtenstion(texturefile)) {
        helios_runtime_error("ERROR (Context::addTube): Texture file " + std::string(texturefile) + " is not PNG or JPEG format.");
    } else if (!doesTextureFileExist(texturefile)) {
        helios_runtime_error("ERROR (Context::addTube): Texture file " + std::string(texturefile) + " does not exist.");
    }

    const uint node_count = nodes.size();

    if (node_count == 0) {
        helios_runtime_error("ERROR (Context::addTube): Node and radius arrays are empty.");
    } else if (node_count != radius.size()) {
        helios_runtime_error("ERROR (Context::addTube): Size of `nodes' and `radius' arguments must agree.");
    }

    vec3 vec, convec;
    std::vector<float> cfact(radial_subdivisions + 1);
    std::vector<float> sfact(radial_subdivisions + 1);
    std::vector<std::vector<vec3>> xyz, normal;
    std::vector<std::vector<vec2>> uv;
    resize_vector(xyz, node_count, radial_subdivisions + 1);
    resize_vector(normal, node_count, radial_subdivisions + 1);
    resize_vector(uv, node_count, radial_subdivisions + 1);

    vec3 nvec(0.1817f, 0.6198f, 0.7634f); // random vector to get things going

    for (int j = 0; j < radial_subdivisions + 1; j++) {
        cfact[j] = cosf(2.f * PI_F * float(j) / float(radial_subdivisions));
        sfact[j] = sinf(2.f * PI_F * float(j) / float(radial_subdivisions));
    }

    for (int i = 0; i < node_count; i++) { // looping over tube segments

        if (radius.at(i) < 0) {
            helios_runtime_error("ERROR (Context::addTube): Radius of tube must be positive.");
        }

        if (i == 0) {
            vec.x = nodes[i + 1].x - nodes[i].x;
            vec.y = nodes[i + 1].y - nodes[i].y;
            vec.z = nodes[i + 1].z - nodes[i].z;
        } else if (i == node_count - 1) {
            vec.x = nodes[i].x - nodes[i - 1].x;
            vec.y = nodes[i].y - nodes[i - 1].y;
            vec.z = nodes[i].z - nodes[i - 1].z;
        } else {
            vec.x = 0.5f * ((nodes[i].x - nodes[i - 1].x) + (nodes[i + 1].x - nodes[i].x));
            vec.y = 0.5f * ((nodes[i].y - nodes[i - 1].y) + (nodes[i + 1].y - nodes[i].y));
            vec.z = 0.5f * ((nodes[i].z - nodes[i - 1].z) + (nodes[i + 1].z - nodes[i].z));
        }

        // Ensure nvec is not parallel to vec to avoid degenerate cross products
        vec.normalize();
        if (fabs(nvec * vec) > 0.95f) {
            nvec = vec3(0.1817f, 0.6198f, 0.7634f); // Reset to original random vector
            if (fabs(nvec * vec) > 0.95f) {
                nvec = vec3(1.0f, 0.0f, 0.0f); // Use x-axis if still parallel
            }
        }
        // Also handle nearly vertical axes
        if (fabs(vec.z) > 0.95f) {
            nvec = vec3(1.0f, 0.0f, 0.0f); // Use horizontal direction for vertical axes
        }

        convec = cross(nvec, vec);
        convec.normalize();
        nvec = cross(vec, convec);
        nvec.normalize();

        for (int j = 0; j < radial_subdivisions + 1; j++) {
            normal[j][i].x = cfact[j] * radius[i] * nvec.x + sfact[j] * radius[i] * convec.x;
            normal[j][i].y = cfact[j] * radius[i] * nvec.y + sfact[j] * radius[i] * convec.y;
            normal[j][i].z = cfact[j] * radius[i] * nvec.z + sfact[j] * radius[i] * convec.z;

            xyz[j][i].x = nodes[i].x + normal[j][i].x;
            xyz[j][i].y = nodes[i].y + normal[j][i].y;
            xyz[j][i].z = nodes[i].z + normal[j][i].z;

            uv[j][i].x = float(i) / float(node_count - 1);
            uv[j][i].y = float(j) / float(radial_subdivisions);

            normal[j][i] = normal[j][i] / radius[i];
        }
    }

    vec3 v0, v1, v2;
    vec2 uv0, uv1, uv2;
    std::vector<uint> UUIDs(2 * (node_count - 1) * radial_subdivisions);

    int ii = 0;
    for (int i = 0; i < node_count - 1; i++) {
        for (int j = 0; j < radial_subdivisions; j++) {
            v0 = xyz[j][i];
            v1 = xyz[j + 1][i + 1];
            v2 = xyz[j + 1][i];

            uv0 = uv[j][i];
            uv1 = uv[j + 1][i + 1];
            uv2 = uv[j + 1][i];

            uint triangle_uuid = addTriangle(v0, v1, v2, texturefile, uv0, uv1, uv2);
            if (getPrimitiveArea(triangle_uuid) > 0) {
                UUIDs.at(ii) = triangle_uuid;
            } else {
                deletePrimitive(triangle_uuid);
                UUIDs.at(ii) = 0; // Mark as invalid
            }

            v0 = xyz[j][i];
            v1 = xyz[j][i + 1];
            v2 = xyz[j + 1][i + 1];

            uv0 = uv[j][i];
            uv1 = uv[j][i + 1];
            uv2 = uv[j + 1][i + 1];

            uint triangle_uuid2 = addTriangle(v0, v1, v2, texturefile, uv0, uv1, uv2);
            if (getPrimitiveArea(triangle_uuid2) > 0) {
                UUIDs.at(ii + 1) = triangle_uuid2;
            } else {
                deletePrimitive(triangle_uuid2);
                UUIDs.at(ii + 1) = 0; // Mark as invalid
            }

            ii += 2;
        }
    }

    // Remove invalid UUIDs (zeros) from the vector
    UUIDs.erase(std::remove(UUIDs.begin(), UUIDs.end(), 0), UUIDs.end());

    return UUIDs;
}

std::vector<uint> Context::addBox(const vec3 &center, const vec3 &size, const int3 &subdiv) {
    RGBcolor color = make_RGBcolor(0.f, 0.75f, 0.f); // Default color is green

    return addBox(center, size, subdiv, color, false);
}

std::vector<uint> Context::addBox(const vec3 &center, const vec3 &size, const int3 &subdiv, const RGBcolor &color) {
    return addBox(center, size, subdiv, color, false);
}

std::vector<uint> Context::addBox(const vec3 &center, const vec3 &size, const int3 &subdiv, const char *texturefile) {
    return addBox(center, size, subdiv, texturefile, false);
}

std::vector<uint> Context::addBox(const vec3 &center, const vec3 &size, const int3 &subdiv, const RGBcolor &color, bool reverse_normals) {
    std::vector<uint> UUID;

    vec3 subsize;
    subsize.x = size.x / float(subdiv.x);
    subsize.y = size.y / float(subdiv.y);
    subsize.z = size.z / float(subdiv.z);

    vec3 subcenter;
    std::vector<uint> U;

    if (reverse_normals) { // normals point inward

        // x-z faces (vertical)

        // right
        subcenter = center + make_vec3(0, 0.5f * size.y, 0);
        U = addTile(subcenter, make_vec2(size.x, size.z), make_SphericalCoord(0.5 * PI_F, PI_F), make_int2(subdiv.x, subdiv.z), color);
        UUID.insert(UUID.end(), U.begin(), U.end());

        // left
        subcenter = center - make_vec3(0, 0.5f * size.y, 0);
        U = addTile(subcenter, make_vec2(size.x, size.z), make_SphericalCoord(0.5 * PI_F, 0), make_int2(subdiv.x, subdiv.z), color);
        UUID.insert(UUID.end(), U.begin(), U.end());

        // y-z faces (vertical)

        // front
        subcenter = center + make_vec3(0.5f * size.x, 0, 0);
        U = addTile(subcenter, make_vec2(size.y, size.z), make_SphericalCoord(0.5 * PI_F, 1.5 * PI_F), make_int2(subdiv.y, subdiv.z), color);
        UUID.insert(UUID.end(), U.begin(), U.end());

        // back
        subcenter = center - make_vec3(0.5f * size.x, 0, 0);
        U = addTile(subcenter, make_vec2(size.y, size.z), make_SphericalCoord(0.5 * PI_F, 0.5 * PI_F), make_int2(subdiv.y, subdiv.z), color);
        UUID.insert(UUID.end(), U.begin(), U.end());

        // x-y faces (horizontal)

        // top
        subcenter = center + make_vec3(0, 0, 0.5f * size.z);
        U = addTile(subcenter, make_vec2(size.x, size.y), make_SphericalCoord(PI_F, 0), make_int2(subdiv.x, subdiv.y), color);
        UUID.insert(UUID.end(), U.begin(), U.end());

        // bottom
        subcenter = center - make_vec3(0, 0, 0.5f * size.z);
        U = addTile(subcenter, make_vec2(size.x, size.y), make_SphericalCoord(0, 0), make_int2(subdiv.x, subdiv.y), color);
        UUID.insert(UUID.end(), U.begin(), U.end());
    } else { // normals point outward

        // x-z faces (vertical)

        // right
        subcenter = center + make_vec3(0, 0.5f * size.y, 0);
        U = addTile(subcenter, make_vec2(size.x, size.z), make_SphericalCoord(0.5 * PI_F, 0), make_int2(subdiv.x, subdiv.z), color);
        UUID.insert(UUID.end(), U.begin(), U.end());

        // left
        subcenter = center - make_vec3(0, 0.5f * size.y, 0);
        U = addTile(subcenter, make_vec2(size.x, size.z), make_SphericalCoord(0.5 * PI_F, PI_F), make_int2(subdiv.x, subdiv.z), color);
        UUID.insert(UUID.end(), U.begin(), U.end());

        // y-z faces (vertical)

        // front
        subcenter = center + make_vec3(0.5f * size.x, 0, 0);
        U = addTile(subcenter, make_vec2(size.y, size.z), make_SphericalCoord(0.5 * PI_F, 0.5 * PI_F), make_int2(subdiv.y, subdiv.z), color);
        UUID.insert(UUID.end(), U.begin(), U.end());

        // back
        subcenter = center - make_vec3(0.5f * size.x, 0, 0);
        U = addTile(subcenter, make_vec2(size.y, size.z), make_SphericalCoord(0.5 * PI_F, 1.5 * PI_F), make_int2(subdiv.y, subdiv.z), color);
        UUID.insert(UUID.end(), U.begin(), U.end());

        // x-y faces (horizontal)

        // top
        subcenter = center + make_vec3(0, 0, 0.5f * size.z);
        U = addTile(subcenter, make_vec2(size.x, size.y), make_SphericalCoord(0, 0), make_int2(subdiv.x, subdiv.y), color);
        UUID.insert(UUID.end(), U.begin(), U.end());

        // bottom
        subcenter = center - make_vec3(0, 0, 0.5f * size.z);
        U = addTile(subcenter, make_vec2(size.x, size.y), make_SphericalCoord(PI_F, 0), make_int2(subdiv.x, subdiv.y), color);
        UUID.insert(UUID.end(), U.begin(), U.end());
    }

    return UUID;
}

std::vector<uint> Context::addBox(const vec3 &center, const vec3 &size, const int3 &subdiv, const char *texturefile, bool reverse_normals) {
    if (!validateTextureFileExtenstion(texturefile)) {
        helios_runtime_error("ERROR (Context::addBox): Texture file " + std::string(texturefile) + " is not PNG or JPEG format.");
    } else if (!doesTextureFileExist(texturefile)) {
        helios_runtime_error("ERROR (Context::addBox): Texture file " + std::string(texturefile) + " does not exist.");
    }

    std::vector<uint> UUID;

    vec3 subsize;
    subsize.x = size.x / float(subdiv.x);
    subsize.y = size.y / float(subdiv.y);
    subsize.z = size.z / float(subdiv.z);

    vec3 subcenter;
    std::vector<uint> U;

    if (reverse_normals) { // normals point inward

        // x-z faces (vertical)

        // right
        subcenter = center + make_vec3(0, 0.5f * size.y, 0);
        U = addTile(subcenter, make_vec2(size.x, size.z), make_SphericalCoord(0.5 * PI_F, PI_F), make_int2(subdiv.x, subdiv.z), texturefile);
        UUID.insert(UUID.end(), U.begin(), U.end());

        // left
        subcenter = center - make_vec3(0, 0.5f * size.y, 0);
        U = addTile(subcenter, make_vec2(size.x, size.z), make_SphericalCoord(0.5 * PI_F, 0), make_int2(subdiv.x, subdiv.z), texturefile);
        UUID.insert(UUID.end(), U.begin(), U.end());

        // y-z faces (vertical)

        // front
        subcenter = center + make_vec3(0.5f * size.x, 0, 0);
        U = addTile(subcenter, make_vec2(size.y, size.z), make_SphericalCoord(0.5 * PI_F, 1.5 * PI_F), make_int2(subdiv.y, subdiv.z), texturefile);
        UUID.insert(UUID.end(), U.begin(), U.end());

        // back
        subcenter = center - make_vec3(0.5f * size.x, 0, 0);
        U = addTile(subcenter, make_vec2(size.y, size.z), make_SphericalCoord(0.5 * PI_F, 0.5 * PI_F), make_int2(subdiv.y, subdiv.z), texturefile);
        UUID.insert(UUID.end(), U.begin(), U.end());

        // x-y faces (horizontal)

        // top
        subcenter = center + make_vec3(0, 0, 0.5f * size.z);
        U = addTile(subcenter, make_vec2(size.x, size.y), make_SphericalCoord(PI_F, 0), make_int2(subdiv.x, subdiv.y), texturefile);
        UUID.insert(UUID.end(), U.begin(), U.end());

        // bottom
        subcenter = center - make_vec3(0, 0, 0.5f * size.z);
        U = addTile(subcenter, make_vec2(size.x, size.y), make_SphericalCoord(0, 0), make_int2(subdiv.x, subdiv.y), texturefile);
        UUID.insert(UUID.end(), U.begin(), U.end());
    } else { // normals point outward

        // x-z faces (vertical)

        // right
        subcenter = center + make_vec3(0, 0.5f * size.y, 0);
        U = addTile(subcenter, make_vec2(size.x, size.z), make_SphericalCoord(0.5 * PI_F, 0), make_int2(subdiv.x, subdiv.z), texturefile);
        UUID.insert(UUID.end(), U.begin(), U.end());

        // left
        subcenter = center - make_vec3(0, 0.5f * size.y, 0);
        U = addTile(subcenter, make_vec2(size.x, size.z), make_SphericalCoord(0.5 * PI_F, PI_F), make_int2(subdiv.x, subdiv.z), texturefile);
        UUID.insert(UUID.end(), U.begin(), U.end());

        // y-z faces (vertical)

        // front
        subcenter = center + make_vec3(0.5f * size.x, 0, 0);
        U = addTile(subcenter, make_vec2(size.y, size.z), make_SphericalCoord(0.5 * PI_F, 0.5 * PI_F), make_int2(subdiv.y, subdiv.z), texturefile);
        UUID.insert(UUID.end(), U.begin(), U.end());

        // back
        subcenter = center - make_vec3(0.5f * size.x, 0, 0);
        U = addTile(subcenter, make_vec2(size.y, size.z), make_SphericalCoord(0.5 * PI_F, 1.5 * PI_F), make_int2(subdiv.y, subdiv.z), texturefile);
        UUID.insert(UUID.end(), U.begin(), U.end());

        // x-y faces (horizontal)

        // top
        subcenter = center + make_vec3(0, 0, 0.5f * size.z);
        U = addTile(subcenter, make_vec2(size.x, size.y), make_SphericalCoord(0, 0), make_int2(subdiv.x, subdiv.y), texturefile);
        UUID.insert(UUID.end(), U.begin(), U.end());

        // bottom
        subcenter = center - make_vec3(0, 0, 0.5f * size.z);
        U = addTile(subcenter, make_vec2(size.x, size.y), make_SphericalCoord(PI_F, 0), make_int2(subdiv.x, subdiv.y), texturefile);
        UUID.insert(UUID.end(), U.begin(), U.end());
    }

    return UUID;
}

std::vector<uint> Context::addDisk(uint Ndivs, const vec3 &center, const vec2 &size) {
    return addDisk(make_int2(Ndivs, 1), center, size, make_SphericalCoord(0, 0), make_RGBAcolor(1, 0, 0, 1));
}

std::vector<uint> Context::addDisk(uint Ndivs, const vec3 &center, const vec2 &size, const SphericalCoord &rotation) {
    return addDisk(make_int2(Ndivs, 1), center, size, rotation, make_RGBAcolor(1, 0, 0, 1));
}

std::vector<uint> Context::addDisk(uint Ndivs, const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const RGBcolor &color) {
    return addDisk(make_int2(Ndivs, 1), center, size, rotation, make_RGBAcolor(color, 1));
}

std::vector<uint> Context::addDisk(uint Ndivs, const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const RGBAcolor &color) {
    return addDisk(make_int2(Ndivs, 1), center, size, rotation, color);
}

std::vector<uint> Context::addDisk(uint Ndivs, const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const char *texture_file) {
    return addDisk(make_int2(Ndivs, 1), center, size, rotation, texture_file);
}

std::vector<uint> Context::addDisk(const int2 &Ndivs, const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const RGBcolor &color) {
    return addDisk(Ndivs, center, size, rotation, make_RGBAcolor(color, 1));
}

std::vector<uint> Context::addDisk(const int2 &Ndivs, const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const RGBAcolor &color) {
    std::vector<uint> UUID(Ndivs.x + Ndivs.x * (Ndivs.y - 1) * 2);
    int i = 0;
    for (int r = 0; r < Ndivs.y; r++) {
        for (int t = 0; t < Ndivs.x; t++) {
            float dtheta = 2.f * PI_F / float(Ndivs.x);
            float theta = dtheta * float(t);
            float theta_plus = dtheta * float(t + 1);

            float rx = size.x / float(Ndivs.y) * float(r);
            float ry = size.y / float(Ndivs.y) * float(r);

            float rx_plus = size.x / float(Ndivs.y) * float(r + 1);
            float ry_plus = size.y / float(Ndivs.y) * float(r + 1);

            if (r == 0) {
                UUID.at(i) = addTriangle(make_vec3(0, 0, 0), make_vec3(rx_plus * cosf(theta), ry_plus * sinf(theta), 0), make_vec3(rx_plus * cosf(theta_plus), ry_plus * sinf(theta_plus), 0), color);
            } else {
                UUID.at(i) = addTriangle(make_vec3(rx * cosf(theta_plus), ry * sinf(theta_plus), 0), make_vec3(rx * cosf(theta), ry * sinf(theta), 0), make_vec3(rx_plus * cosf(theta), ry_plus * sinf(theta), 0), color);
                i++;
                UUID.at(i) = addTriangle(make_vec3(rx * cosf(theta_plus), ry * sinf(theta_plus), 0), make_vec3(rx_plus * cosf(theta), ry_plus * sinf(theta), 0), make_vec3(rx_plus * cosf(theta_plus), ry_plus * sinf(theta_plus), 0), color);
            }
            // Apply transformations to all triangles added in this iteration (one for the center ring, two for outer rings)
            int start_idx = (r == 0) ? i : i - 1;
            for (int tri_idx = start_idx; tri_idx <= i; tri_idx++) {
                getPrimitivePointer_private(UUID.at(tri_idx))->rotate(rotation.elevation, "y");
                getPrimitivePointer_private(UUID.at(tri_idx))->rotate(rotation.azimuth, "z");
                getPrimitivePointer_private(UUID.at(tri_idx))->translate(center);
            }

            i++;
        }
    }

    return UUID;
}

std::vector<uint> Context::addDisk(const int2 &Ndivs, const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const char *texturefile) {
    if (!validateTextureFileExtenstion(texturefile)) {
        helios_runtime_error("ERROR (Context::addDisk): Texture file " + std::string(texturefile) + " is not PNG or JPEG format.");
    } else if (!doesTextureFileExist(texturefile)) {
        helios_runtime_error("ERROR (Context::addDisk): Texture file " + std::string(texturefile) + " does not exist.");
    }

    std::vector<uint> UUID;
    UUID.reserve(Ndivs.x + Ndivs.x * (Ndivs.y - 1) * 2); // Reserve expected capacity
    for (int r = 0; r < Ndivs.y; r++) {
        for (int t = 0; t < Ndivs.x; t++) {
            float dtheta = 2.f * PI_F / float(Ndivs.x);
            float theta = dtheta * float(t);
            float theta_plus = dtheta * float(t + 1);

            float rx = size.x / float(Ndivs.y) * float(r);
            float ry = size.y / float(Ndivs.y) * float(r);
            float rx_plus = size.x / float(Ndivs.y) * float(r + 1);
            float ry_plus = size.y / float(Ndivs.y) * float(r + 1);

            if (r == 0) {
                uint triangle_uuid = addTriangle(make_vec3(0, 0, 0), make_vec3(rx_plus * cosf(theta), ry_plus * sinf(theta), 0), make_vec3(rx_plus * cosf(theta_plus), ry_plus * sinf(theta_plus), 0), texturefile, make_vec2(0.5, 0.5),
                                                 make_vec2(0.5f * (1.f + cosf(theta) * rx_plus / size.x), 0.5f * (1.f + sinf(theta) * ry_plus / size.y)),
                                                 make_vec2(0.5f * (1.f + cosf(theta_plus) * rx_plus / size.x), 0.5f * (1.f + sinf(theta_plus) * ry_plus / size.y)));
                if (getPrimitiveArea(triangle_uuid) > 0) {
                    UUID.push_back(triangle_uuid);
                } else {
                    deletePrimitive(triangle_uuid);
                    continue;
                }
            } else {
                uint triangle_uuid1 = addTriangle(make_vec3(rx * cosf(theta_plus), ry * sinf(theta_plus), 0), make_vec3(rx * cosf(theta), ry * sinf(theta), 0), make_vec3(rx_plus * cosf(theta), ry_plus * sinf(theta), 0), texturefile,
                                                  make_vec2(0.5f * (1.f + cosf(theta_plus) * rx / size.x), 0.5f * (1.f + sinf(theta_plus) * ry / size.y)), make_vec2(0.5f * (1.f + cosf(theta) * rx / size.x), 0.5f * (1.f + sinf(theta) * ry / size.y)),
                                                  make_vec2(0.5f * (1.f + cosf(theta) * rx_plus / size.x), 0.5f * (1.f + sinf(theta) * ry_plus / size.y)));
                if (getPrimitiveArea(triangle_uuid1) > 0) {
                    UUID.push_back(triangle_uuid1);
                } else {
                    deletePrimitive(triangle_uuid1);
                }

                uint triangle_uuid2 =
                        addTriangle(make_vec3(rx * cosf(theta_plus), ry * sinf(theta_plus), 0), make_vec3(rx_plus * cosf(theta), ry_plus * sinf(theta), 0), make_vec3(rx_plus * cosf(theta_plus), ry_plus * sinf(theta_plus), 0), texturefile,
                                    make_vec2(0.5f * (1.f + cosf(theta_plus) * rx / size.x), 0.5f * (1.f + sinf(theta_plus) * ry / size.y)), make_vec2(0.5f * (1.f + cosf(theta) * rx_plus / size.x), 0.5f * (1.f + sinf(theta) * ry_plus / size.y)),
                                    make_vec2(0.5f * (1.f + cosf(theta_plus) * rx_plus / size.x), 0.5f * (1.f + sinf(theta_plus) * ry_plus / size.y)));
                if (getPrimitiveArea(triangle_uuid2) > 0) {
                    UUID.push_back(triangle_uuid2);
                } else {
                    deletePrimitive(triangle_uuid2);
                    continue;
                }
            }
            // Apply transformations to all valid triangles added in this iteration
            size_t start_idx = UUID.size() - (r == 0 ? 1 : 2);
            for (size_t uuid_idx = start_idx; uuid_idx < UUID.size(); uuid_idx++) {
                getPrimitivePointer_private(UUID.at(uuid_idx))->rotate(rotation.elevation, "y");
                getPrimitivePointer_private(UUID.at(uuid_idx))->rotate(rotation.azimuth, "z");
                getPrimitivePointer_private(UUID.at(uuid_idx))->translate(center);
            }
        }
    }

    return UUID;
}

std::vector<uint> Context::addCone(uint Ndivs, const vec3 &node0, const vec3 &node1, float radius0, float radius1) {
    RGBcolor color;
    color = make_RGBcolor(0.f, 0.75f, 0.f); // Default color is green

    return addCone(Ndivs, node0, node1, radius0, radius1, color);
}

std::vector<uint> Context::addCone(uint Ndivs, const vec3 &node0, const vec3 &node1, float radius0, float radius1, RGBcolor &color) {
    std::vector<helios::vec3> nodes{node0, node1};
    std::vector<float> radii{radius0, radius1};

    vec3 vec, convec;
    std::vector<float> cfact(Ndivs + 1);
    std::vector<float> sfact(Ndivs + 1);
    std::vector<std::vector<vec3>> xyz, normal;
    xyz.resize(Ndivs + 1);
    normal.resize(Ndivs + 1);
    for (uint j = 0; j < Ndivs + 1; j++) {
        xyz.at(j).resize(2);
        normal.at(j).resize(2);
    }
    vec3 nvec(0.1817f, 0.6198f, 0.7634f); // random vector to get things going

    for (int j = 0; j < Ndivs + 1; j++) {
        cfact[j] = cosf(2.f * PI_F * float(j) / float(Ndivs));
        sfact[j] = sinf(2.f * PI_F * float(j) / float(Ndivs));
    }

    for (int i = 0; i < 2; i++) { // looping over cone segments

        if (i == 0) {
            vec.x = nodes[i + 1].x - nodes[i].x;
            vec.y = nodes[i + 1].y - nodes[i].y;
            vec.z = nodes[i + 1].z - nodes[i].z;
        } else if (i == 1) {
            vec.x = nodes[i].x - nodes[i - 1].x;
            vec.y = nodes[i].y - nodes[i - 1].y;
            vec.z = nodes[i].z - nodes[i - 1].z;
        }

        float norm;
        convec = cross(nvec, vec);
        norm = convec.magnitude();
        convec.x = convec.x / norm;
        convec.y = convec.y / norm;
        convec.z = convec.z / norm;
        nvec = cross(vec, convec);
        norm = nvec.magnitude();
        nvec.x = nvec.x / norm;
        nvec.y = nvec.y / norm;
        nvec.z = nvec.z / norm;


        for (int j = 0; j < Ndivs + 1; j++) {
            normal[j][i].x = cfact[j] * radii[i] * nvec.x + sfact[j] * radii[i] * convec.x;
            normal[j][i].y = cfact[j] * radii[i] * nvec.y + sfact[j] * radii[i] * convec.y;
            normal[j][i].z = cfact[j] * radii[i] * nvec.z + sfact[j] * radii[i] * convec.z;

            xyz[j][i].x = nodes[i].x + normal[j][i].x;
            xyz[j][i].y = nodes[i].y + normal[j][i].y;
            xyz[j][i].z = nodes[i].z + normal[j][i].z;

            normal[j][i] = normal[j][i] / radii[i];
        }
    }

    vec3 v0, v1, v2;
    std::vector<uint> UUID;

    for (int i = 0; i < 2 - 1; i++) {
        for (int j = 0; j < Ndivs; j++) {
            v0 = xyz[j][i];
            v1 = xyz[j + 1][i + 1];
            v2 = xyz[j + 1][i];

            UUID.push_back(addTriangle(v0, v1, v2, color));

            v0 = xyz[j][i];
            v1 = xyz[j][i + 1];
            v2 = xyz[j + 1][i + 1];

            UUID.push_back(addTriangle(v0, v1, v2, color));
        }
    }

    return UUID;
}

std::vector<uint> Context::addCone(uint Ndivs, const vec3 &node0, const vec3 &node1, float radius0, float radius1, const char *texturefile) {
    if (!validateTextureFileExtenstion(texturefile)) {
        helios_runtime_error("ERROR (Context::addCone): Texture file " + std::string(texturefile) + " is not PNG or JPEG format.");
    } else if (!doesTextureFileExist(texturefile)) {
        helios_runtime_error("ERROR (Context::addCone): Texture file " + std::string(texturefile) + " does not exist.");
    }

    std::vector<helios::vec3> nodes{node0, node1};
    std::vector<float> radii{radius0, radius1};

    vec3 vec, convec;
    std::vector<float> cfact(Ndivs + 1);
    std::vector<float> sfact(Ndivs + 1);
    std::vector<std::vector<vec3>> xyz, normal;
    std::vector<std::vector<vec2>> uv;
    xyz.resize(Ndivs + 1);
    normal.resize(Ndivs + 1);
    uv.resize(Ndivs + 1);
    for (uint j = 0; j < Ndivs + 1; j++) {
        xyz.at(j).resize(2);
        normal.at(j).resize(2);
        uv.at(j).resize(2);
    }
    vec3 nvec(0.f, 1.f, 0.f);

    for (int j = 0; j < Ndivs + 1; j++) {
        cfact[j] = cosf(2.f * PI_F * float(j) / float(Ndivs));
        sfact[j] = sinf(2.f * PI_F * float(j) / float(Ndivs));
    }

    for (int i = 0; i < 2; i++) { // looping over cone segments

        if (i == 0) {
            vec.x = nodes[i + 1].x - nodes[i].x;
            vec.y = nodes[i + 1].y - nodes[i].y;
            vec.z = nodes[i + 1].z - nodes[i].z;
        } else if (i == 1) {
            vec.x = nodes[i].x - nodes[i - 1].x;
            vec.y = nodes[i].y - nodes[i - 1].y;
            vec.z = nodes[i].z - nodes[i - 1].z;
        }

        float norm;
        convec = cross(nvec, vec);
        norm = convec.magnitude();
        convec.x = convec.x / norm;
        convec.y = convec.y / norm;
        convec.z = convec.z / norm;
        nvec = cross(vec, convec);
        norm = nvec.magnitude();
        nvec.x = nvec.x / norm;
        nvec.y = nvec.y / norm;
        nvec.z = nvec.z / norm;

        for (int j = 0; j < Ndivs + 1; j++) {
            normal[j][i].x = cfact[j] * radii[i] * nvec.x + sfact[j] * radii[i] * convec.x;
            normal[j][i].y = cfact[j] * radii[i] * nvec.y + sfact[j] * radii[i] * convec.y;
            normal[j][i].z = cfact[j] * radii[i] * nvec.z + sfact[j] * radii[i] * convec.z;

            xyz[j][i].x = nodes[i].x + normal[j][i].x;
            xyz[j][i].y = nodes[i].y + normal[j][i].y;
            xyz[j][i].z = nodes[i].z + normal[j][i].z;

            uv[j][i].x = float(i) / float(2 - 1);
            uv[j][i].y = float(j) / float(Ndivs);

            normal[j][i] = normal[j][i] / radii[i];
        }
    }

    vec3 v0, v1, v2;
    vec2 uv0, uv1, uv2;
    std::vector<uint> UUID;

    for (int i = 0; i < 2 - 1; i++) {
        for (int j = 0; j < Ndivs; j++) {
            v0 = xyz[j][i];
            v1 = xyz[j + 1][i + 1];
            v2 = xyz[j + 1][i];

            uv0 = uv[j][i];
            uv1 = uv[j + 1][i + 1];
            uv2 = uv[j + 1][i];

            if ((v1 - v0).magnitude() > 1e-6 && (v2 - v0).magnitude() > 1e-6 && (v2 - v1).magnitude() > 1e-6) {
                uint triangle_uuid = addTriangle(v0, v1, v2, texturefile, uv0, uv1, uv2);
                if (getPrimitiveArea(triangle_uuid) > 0) {
                    UUID.push_back(triangle_uuid);
                } else {
                    deletePrimitive(triangle_uuid);
                }
            }

            v0 = xyz[j][i];
            v1 = xyz[j][i + 1];
            v2 = xyz[j + 1][i + 1];

            uv0 = uv[j][i];
            uv1 = uv[j][i + 1];
            uv2 = uv[j + 1][i + 1];

            if ((v1 - v0).magnitude() > 1e-6 && (v2 - v0).magnitude() > 1e-6 && (v2 - v1).magnitude() > 1e-6) {
                uint triangle_uuid = addTriangle(v0, v1, v2, texturefile, uv0, uv1, uv2);
                if (getPrimitiveArea(triangle_uuid) > 0) {
                    UUID.push_back(triangle_uuid);
                } else {
                    deletePrimitive(triangle_uuid);
                }
            }
        }
    }

    return UUID;
}

void Context::colorPrimitiveByDataPseudocolor(const std::vector<uint> &UUIDs, const std::string &primitive_data, const std::string &colormap, uint Ncolors) {
    colorPrimitiveByDataPseudocolor(UUIDs, primitive_data, colormap, Ncolors, 9999999, -9999999);
}

void Context::colorPrimitiveByDataPseudocolor(const std::vector<uint> &UUIDs, const std::string &primitive_data, const std::string &colormap, uint Ncolors, float data_min, float data_max) {
    std::map<uint, float> pcolor_data;

    helios::WarningAggregator warnings;
    float data_min_new = 9999999;
    float data_max_new = -9999999;
    for (uint UUID: UUIDs) {
        if (!doesPrimitiveExist(UUID)) {
            warnings.addWarning("primitive_does_not_exist", "Primitive for UUID " + std::to_string(UUID) + " does not exist. Skipping this primitive.");
            continue;
        }

        float dataf = 0;
        if (doesPrimitiveDataExist(UUID, primitive_data.c_str())) {
            if (getPrimitiveDataType(primitive_data.c_str()) != HELIOS_TYPE_FLOAT && getPrimitiveDataType(primitive_data.c_str()) != HELIOS_TYPE_INT && getPrimitiveDataType(primitive_data.c_str()) != HELIOS_TYPE_UINT &&
                getPrimitiveDataType(primitive_data.c_str()) != HELIOS_TYPE_DOUBLE) {
                warnings.addWarning("unsupported_data_type", "Only primitive data types of int, uint, float, and double are supported for this function. Skipping this primitive.");
                continue;
            }

            if (getPrimitiveDataType(primitive_data.c_str()) == HELIOS_TYPE_FLOAT) {
                float data;
                getPrimitiveData(UUID, primitive_data.c_str(), data);
                dataf = data;
            } else if (getPrimitiveDataType(primitive_data.c_str()) == HELIOS_TYPE_DOUBLE) {
                double data;
                getPrimitiveData(UUID, primitive_data.c_str(), data);
                dataf = float(data);
            } else if (getPrimitiveDataType(primitive_data.c_str()) == HELIOS_TYPE_INT) {
                int data;
                getPrimitiveData(UUID, primitive_data.c_str(), data);
                dataf = float(data);
            } else if (getPrimitiveDataType(primitive_data.c_str()) == HELIOS_TYPE_UINT) {
                uint data;
                getPrimitiveData(UUID, primitive_data.c_str(), data);
                dataf = float(data);
            }
        }

        if (data_min == 9999999 && data_max == -9999999) {
            if (dataf < data_min_new) {
                data_min_new = dataf;
            }
            if (dataf > data_max_new) {
                data_max_new = dataf;
            }
        }

        pcolor_data[UUID] = dataf;
    }

    if (data_min == 9999999 && data_max == -9999999) {
        data_min = data_min_new;
        data_max = data_max_new;
    }

    std::vector<RGBcolor> colormap_data = generateColormap(colormap, Ncolors);

    std::map<std::string, std::vector<std::string>> cmap_texture_filenames;

    for (auto &[UUID, pdata]: pcolor_data) {
        std::string texturefile = getPrimitiveTextureFile(UUID);

        // A zero-width data range maps every value to the first color, rather than dividing by zero
        int cmap_ind = 0;
        if (data_max != data_min) {
            cmap_ind = std::round((pdata - data_min) / (data_max - data_min) * float(Ncolors - 1));
        }

        if (cmap_ind < 0) {
            cmap_ind = 0;
        } else if (cmap_ind >= Ncolors) {
            cmap_ind = Ncolors - 1;
        }

        if (!texturefile.empty() && primitiveTextureHasTransparencyChannel(UUID)) { // primitive has texture with transparency channel

            overridePrimitiveTextureColor(UUID);
            setPrimitiveColor(UUID, colormap_data.at(cmap_ind));
        } else { // primitive does not have texture with transparency channel - assign constant color

            if (!getPrimitiveTextureFile(UUID).empty()) {
                overridePrimitiveTextureColor(UUID);
            }

            setPrimitiveColor(UUID, colormap_data.at(cmap_ind));
        }
    }

    warnings.report(std::cerr);
}

std::vector<RGBcolor> Context::generateColormap(const std::vector<helios::RGBcolor> &ctable, const std::vector<float> &cfrac, uint Ncolors) {
    if (Ncolors < 2) {
        helios_runtime_error("ERROR (Context::generateColormap): A colormap must have at least 2 colors, but " + std::to_string(Ncolors) + " were requested.");
    }
    if (ctable.size() != cfrac.size()) {
        helios_runtime_error("ERROR (Context::generateColormap): The length of arguments 'ctable' and 'cfrac' must match.");
    }
    if (ctable.empty()) {
        helios_runtime_error("ERROR (Context::generateColormap): 'ctable' and 'cfrac' arguments contain empty vectors.");
    }

    std::vector<RGBcolor> color_table(Ncolors);

    for (int i = 0; i < Ncolors; i++) {
        float frac = float(i) / float(Ncolors - 1) * cfrac.back();

        int j;
        for (j = 0; j < cfrac.size() - 1; j++) {
            if (frac >= cfrac.at(j) && frac <= cfrac.at(j + 1)) {
                break;
            }
        }

        float cminus = std::fmaxf(0.f, cfrac.at(j));
        float cplus = std::fminf(1.f, cfrac.at(j + 1));

        float jfrac = (frac - cminus) / (cplus - cminus);

        RGBcolor color;
        color.r = ctable.at(j).r + jfrac * (ctable.at(j + 1).r - ctable.at(j).r);
        color.g = ctable.at(j).g + jfrac * (ctable.at(j + 1).g - ctable.at(j).g);
        color.b = ctable.at(j).b + jfrac * (ctable.at(j + 1).b - ctable.at(j).b);

        color_table.at(i) = color;
    }

    return color_table;
}

//! Colors and normalized positions of the control points that define a named colormap
struct ColormapControlPoints {
    std::vector<RGBcolor> colors;
    std::vector<float> positions;
};

//! Control points of every named colormap, in the order reported by Context::getColormapNames()
/**
 * This is the single definition of the named Helios colormaps. The visualizer plugin builds its colormaps from these control points as well, so a colormap added or changed here takes effect everywhere.
 */
static const std::vector<std::pair<std::string, ColormapControlPoints>> &namedColormaps() {
    static const std::vector<std::pair<std::string, ColormapControlPoints>> colormaps{
            {"hot", {{{0.f, 0.f, 0.f}, {0.5f, 0.f, 0.5f}, {1.f, 0.f, 0.f}, {1.f, 0.5f, 0.f}, {1.f, 1.f, 0.f}}, {0.f, 0.25f, 0.5f, 0.75f, 1.f}}},
            {"cool", {{RGB::cyan, RGB::magenta}, {0.f, 1.f}}},
            {"lava", {{{0.f, 0.05f, 0.05f}, {0.f, 0.6f, 0.6f}, {1.f, 1.f, 1.f}, {1.f, 0.f, 0.f}, {0.5f, 0.f, 0.f}}, {0.f, 0.4f, 0.5f, 0.6f, 1.f}}},
            {"rainbow", {{RGB::navy, RGB::cyan, RGB::yellow, {0.75f, 0.f, 0.f}}, {0.f, 0.3f, 0.7f, 1.f}}},
            {"parula", {{RGB::navy, {0.f, 0.6f, 0.6f}, RGB::goldenrod, RGB::yellow}, {0.f, 0.4f, 0.7f, 1.f}}},
            {"gray", {{RGB::black, RGB::white}, {0.f, 1.f}}},
            {"green", {{RGB::black, RGB::green}, {0.f, 1.f}}},
            // MATLAB-style distinct colors: blue, orange, yellow, purple, green, cyan, dark red
            {"lines",
             {{{0.f, 0.4470f, 0.7410f}, {0.8500f, 0.3250f, 0.0980f}, {0.9290f, 0.6940f, 0.1250f}, {0.4940f, 0.1840f, 0.5560f}, {0.4660f, 0.6740f, 0.1880f}, {0.3010f, 0.7450f, 0.9330f}, {0.6350f, 0.0780f, 0.1840f}},
              {0.f, 1.f / 6.f, 2.f / 6.f, 3.f / 6.f, 4.f / 6.f, 5.f / 6.f, 1.f}}},
            // cmocean 'algae' (Thyng et al. 2016), sampled at 17 evenly spaced points of the 256-entry cmocean table
            {"algae",
             {{{0.8429f, 0.9769f, 0.8146f}, {0.7646f, 0.9200f, 0.7239f}, {0.6855f, 0.8664f, 0.6373f}, {0.6044f, 0.8156f, 0.5552f}, {0.5193f, 0.7675f, 0.4784f}, {0.4263f, 0.7218f, 0.4087f},
               {0.3169f, 0.6781f, 0.3515f}, {0.1834f, 0.6333f, 0.3219f}, {0.0721f, 0.5813f, 0.3137f}, {0.0265f, 0.5256f, 0.3025f}, {0.0485f, 0.4692f, 0.2847f}, {0.0774f, 0.4130f, 0.2608f},
               {0.0950f, 0.3575f, 0.2317f}, {0.1016f, 0.3030f, 0.1985f}, {0.0986f, 0.2491f, 0.1617f}, {0.0874f, 0.1957f, 0.1219f}, {0.0689f, 0.1421f, 0.0790f}},
              {0.f, 0.0625f, 0.125f, 0.1875f, 0.25f, 0.3125f, 0.375f, 0.4375f, 0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f, 1.f}}}};
    return colormaps;
}

std::vector<std::string> Context::getColormapNames() {
    std::vector<std::string> names;
    names.reserve(namedColormaps().size());
    for (const auto &[name, control_points]: namedColormaps()) {
        names.push_back(name);
    }
    return names;
}

void Context::getColormapControlPoints(const std::string &colormap, std::vector<RGBcolor> &colors, std::vector<float> &positions) {
    for (const auto &[name, control_points]: namedColormaps()) {
        if (name == colormap) {
            colors = control_points.colors;
            positions = control_points.positions;
            return;
        }
    }

    std::string valid_names;
    for (const std::string &name: getColormapNames()) {
        valid_names += (valid_names.empty() ? "" : ", ") + name;
    }
    helios_runtime_error("ERROR (Context::getColormapControlPoints): Unknown colormap '" + colormap + "'. Valid colormaps are: " + valid_names + ".");
}

std::vector<RGBcolor> Context::generateColormap(const std::string &colormap, uint Ncolors) {
    std::vector<RGBcolor> colors;
    std::vector<float> positions;
    getColormapControlPoints(colormap, colors, positions);

    return generateColormap(colors, positions, Ncolors);
}

std::vector<std::string> Context::generateTexturesFromColormap(const std::string &texturefile, const std::vector<RGBcolor> &colormap_data) {
    uint Ncolors = colormap_data.size();

    // check that texture file exists
    if (tryResolveFilePath(texturefile).empty()) {
        helios_runtime_error("ERROR (Context::generateTexturesFromColormap): Texture file " + texturefile + " does not exist relative to the working directory or the HELIOS_BUILD directory.");
    }

    // get file extension
    std::string file_ext = getFileExtension(texturefile);

    // get file base/stem
    std::string file_base = getFileStem(texturefile);

    std::vector<RGBcolor> color_table(Ncolors);

    std::vector<std::string> texture_filenames(Ncolors);

    if (file_ext == "png" || file_ext == "PNG") {
        std::vector<RGBAcolor> pixel_data;
        uint width, height;
        readPNG(texturefile, width, height, pixel_data);

        for (int i = 0; i < Ncolors; i++) {
            std::ostringstream filename;
            filename << "lib/images/colormap_" << file_base << "_" << std::setw(4) << std::setfill('0') << std::to_string(i) << ".png";

            texture_filenames.at(i) = filename.str();

            RGBcolor color = colormap_data.at(i);

            for (int row = 0; row < height; row++) {
                for (int col = 0; col < width; col++) {
                    pixel_data.at(row * width + col) = make_RGBAcolor(color, pixel_data.at(row * width + col).a);
                }
            }

            writePNG(filename.str(), width, height, pixel_data);
        }
    }

    return texture_filenames;
}

void Context::out_of_memory_handler() {
    helios_runtime_error("ERROR: Out of host memory. The program has run out of memory and cannot continue.");
}

void Context::install_out_of_memory_handler() {
    std::set_new_handler(out_of_memory_handler);
}

Context::~Context() {
    for (auto &[UUID, primitive]: primitives) {
        delete getPrimitivePointer_private(UUID);
    }

    for (auto &[UUID, object]: objects) {
        delete getObjectPointer_private(UUID);
    }
}

PrimitiveType Context::getPrimitiveType(uint UUID) const {
#ifdef HELIOS_DEBUG
    if (!doesPrimitiveExist(UUID)) {
        helios_runtime_error("ERROR (Context::getPrimitiveType): Primitive with UUID of " + std::to_string(UUID) + " does not exist in the Context.");
    }
#endif
    return getPrimitivePointer_private(UUID)->getType();
}

void Context::setPrimitiveParentObjectID(uint UUID, uint objID) {
#ifdef HELIOS_DEBUG
    if (!doesPrimitiveExist(UUID)) {
        helios_runtime_error("ERROR (Context::setPrimitiveParentObjectID): Primitive with UUID of " + std::to_string(UUID) + " does not exist in the Context.");
    }
#endif

    uint current_objID = getPrimitivePointer_private(UUID)->getParentObjectID();
    getPrimitivePointer_private(UUID)->setParentObjectID(objID);

    if (current_objID != 0u && current_objID != objID) {
        if (doesObjectExist(current_objID)) {
            objects.at(current_objID)->deleteChildPrimitive(UUID);

            if (getObjectPointer_private(current_objID)->getPrimitiveUUIDs().empty()) {
                CompoundObject *obj = objects.at(current_objID);
                delete obj;
                objects.erase(current_objID);
            }
        }
    }
}

void Context::setPrimitiveParentObjectID(const std::vector<uint> &UUIDs, uint objID) {
    for (uint UUID: UUIDs) {
        setPrimitiveParentObjectID(UUID, objID);
    }
}

void Context::addPrimitivesToObject(const std::vector<uint> &UUIDs, uint objID) {
    // Everything is checked before anything is changed, so that an error leaves the Context as it was
    if (!doesObjectExist(objID)) {
        helios_runtime_error("ERROR (Context::addPrimitivesToObject): Object ID " + std::to_string(objID) + " does not exist in the Context.");
    }
    const ObjectType type = getObjectType(objID);
    if (type == OBJECT_TYPE_TILE || type == OBJECT_TYPE_ADAPTIVE_TILE) {
        helios_runtime_error("ERROR (Context::addPrimitivesToObject): Object " + std::to_string(objID) + " is a tile, whose members are the patches of a grid. Primitives cannot be added to it.");
    }
    for (uint UUID: UUIDs) {
        if (!doesPrimitiveExist(UUID)) {
            helios_runtime_error("ERROR (Context::addPrimitivesToObject): Primitive with UUID of " + std::to_string(UUID) + " does not exist in the Context.");
        }
    }

    CompoundObject *object = objects.at(objID);
    std::vector<uint> members = object->getPrimitiveUUIDs();
    const std::unordered_set<uint> member_set(members.begin(), members.end());

    std::vector<uint> added;
    added.reserve(UUIDs.size());
    for (uint UUID: UUIDs) {
        if (member_set.find(UUID) == member_set.end()) {
            added.push_back(UUID);
        }
    }
    std::sort(added.begin(), added.end());
    added.erase(std::unique(added.begin(), added.end()), added.end());
    if (added.empty()) {
        return;
    }

    // writeXML() relies on the members being listed in ascending order, so a list that is stays so
    const size_t previous_count = members.size();
    const bool ascending = std::is_sorted(members.begin(), members.end());
    members.insert(members.end(), added.begin(), added.end());
    if (ascending) {
        std::inplace_merge(members.begin(), members.begin() + static_cast<std::ptrdiff_t>(previous_count), members.end());
    }
    object->setPrimitiveUUIDs(members);
    setPrimitiveParentObjectID(added, objID);
}

uint Context::getPrimitiveParentObjectID(uint UUID) const {
#ifdef HELIOS_DEBUG
    if (!doesPrimitiveExist(UUID)) {
        helios_runtime_error("ERROR (Context::getPrimitiveParentObjectID): Primitive with UUID of " + std::to_string(UUID) + " does not exist in the Context.");
    }
#endif
    return getPrimitivePointer_private(UUID)->getParentObjectID();
}

std::vector<uint> Context::getPrimitiveParentObjectID(const std::vector<uint> &UUIDs) const {
    std::vector<uint> objIDs(UUIDs.size());
    for (uint i = 0; i < UUIDs.size(); i++) {
#ifdef HELIOS_DEBUG
        if (!doesPrimitiveExist(UUIDs[i])) {
            helios_runtime_error("ERROR (Context::getPrimitiveParentObjectID): Primitive with UUID of " + std::to_string(UUIDs[i]) + " does not exist in the Context.");
        }
#endif
        objIDs[i] = getPrimitivePointer_private(UUIDs[i])->getParentObjectID();
    }
    return objIDs;
}


std::vector<uint> Context::getUniquePrimitiveParentObjectIDs(const std::vector<uint> &UUIDs) const {
    return getUniquePrimitiveParentObjectIDs(UUIDs, false);
}


std::vector<uint> Context::getUniquePrimitiveParentObjectIDs(const std::vector<uint> &UUIDs, bool include_ObjID_zero) const {
    std::vector<uint> primitiveObjIDs;
    if (UUIDs.empty()) {
        return primitiveObjIDs;
    }

    // vector of parent object ID for each primitive
    primitiveObjIDs.resize(UUIDs.size());
    for (uint i = 0; i < UUIDs.size(); i++) {
#ifdef HELIOS_DEBUG
        if (!doesPrimitiveExist(UUIDs.at(i))) {
            helios_runtime_error("ERROR (Context::getUniquePrimitiveParentObjectIDs): Primitive with UUID of " + std::to_string(UUIDs.at(i)) + " does not exist in the Context.");
        }
#endif
        primitiveObjIDs.at(i) = getPrimitivePointer_private(UUIDs.at(i))->getParentObjectID();
    }

    // sort
    std::sort(primitiveObjIDs.begin(), primitiveObjIDs.end());

    // unique
    auto it = unique(primitiveObjIDs.begin(), primitiveObjIDs.end());
    primitiveObjIDs.resize(distance(primitiveObjIDs.begin(), it));

    // remove object ID = 0 from the output if desired and it exists
    if (include_ObjID_zero == false & primitiveObjIDs.front() == uint(0)) {
        primitiveObjIDs.erase(primitiveObjIDs.begin());
    }

    return primitiveObjIDs;
}

float Context::getPrimitiveArea(uint UUID) const {
#ifdef HELIOS_DEBUG
    if (!doesPrimitiveExist(UUID)) {
        helios_runtime_error("ERROR (Context::getPrimitiveArea): Primitive with UUID of " + std::to_string(UUID) + " does not exist in the Context.");
    }
#endif
    return getPrimitivePointer_private(UUID)->getArea();
}

void Context::getPrimitiveBoundingBox(uint UUID, vec3 &min_corner, vec3 &max_corner) const {
    const std::vector UUIDs = {UUID};
    getPrimitiveBoundingBox(UUIDs, min_corner, max_corner);
}

void Context::getPrimitiveBoundingBox(const std::vector<uint> &UUIDs, vec3 &min_corner, vec3 &max_corner) const {
    uint p = 0;
    for (uint UUID: UUIDs) {
        if (!doesPrimitiveExist(UUID)) {
            helios_runtime_error("ERROR (Context::getPrimitiveBoundingBox): Primitive with UUID of " + std::to_string(UUID) + " does not exist in the Context.");
        }

        const std::vector<vec3> &vertices = getPrimitiveVertices(UUID);

        if (p == 0) {
            min_corner = vertices.front();
            max_corner = min_corner;
        }

        for (const vec3 &vert: vertices) {
            if (vert.x < min_corner.x) {
                min_corner.x = vert.x;
            }
            if (vert.y < min_corner.y) {
                min_corner.y = vert.y;
            }
            if (vert.z < min_corner.z) {
                min_corner.z = vert.z;
            }
            if (vert.x > max_corner.x) {
                max_corner.x = vert.x;
            }
            if (vert.y > max_corner.y) {
                max_corner.y = vert.y;
            }
            if (vert.z > max_corner.z) {
                max_corner.z = vert.z;
            }
        }

        p++;
    }
}

helios::vec3 Context::getPrimitiveNormal(uint UUID) const {
    return getPrimitivePointer_private(UUID)->getNormal();
}

void Context::getPrimitiveTransformationMatrix(uint UUID, float (&T)[16]) const {
    getPrimitivePointer_private(UUID)->getTransformationMatrix(T);
}

void Context::setPrimitiveTransformationMatrix(uint UUID, float (&T)[16]) {
    getPrimitivePointer_private(UUID)->setTransformationMatrix(T);
}

void Context::setPrimitiveTransformationMatrix(const std::vector<uint> &UUIDs, float (&T)[16]) {
    for (uint UUID: UUIDs) {
        getPrimitivePointer_private(UUID)->setTransformationMatrix(T);
    }
}

std::vector<helios::vec3> Context::getPrimitiveVertices(uint UUID) const {
    return getPrimitivePointer_private(UUID)->getVertices();
}


helios::RGBcolor Context::getPrimitiveColor(uint UUID) const {
    return getPrimitivePointer_private(UUID)->getColor();
}

helios::RGBcolor Context::getPrimitiveColorRGB(uint UUID) const {
    return getPrimitivePointer_private(UUID)->getColorRGB();
}

helios::RGBAcolor Context::getPrimitiveColorRGBA(uint UUID) const {
    return getPrimitivePointer_private(UUID)->getColorRGBA();
}

void Context::setPrimitiveColor(uint UUID, const RGBcolor &color) const {
    api_warnings.addWarning("setPrimitiveColor_inefficient_api", "This method creates per-primitive materials. For better memory efficiency, use addMaterial() + assignMaterialToPrimitive().");
    getPrimitivePointer_private(UUID)->setColor(color);
}

void Context::setPrimitiveColor(const std::vector<uint> &UUIDs, const RGBcolor &color) const {
    api_warnings.addWarning("setPrimitiveColor_inefficient_api", "This method creates per-primitive materials. For better memory efficiency, use addMaterial() + assignMaterialToPrimitive().");
    for (uint UUID: UUIDs) {
        getPrimitivePointer_private(UUID)->setColor(color);
    }
}

void Context::setPrimitiveColor(uint UUID, const RGBAcolor &color) const {
    api_warnings.addWarning("setPrimitiveColor_inefficient_api", "This method creates per-primitive materials. For better memory efficiency, use addMaterial() + assignMaterialToPrimitive().");
    getPrimitivePointer_private(UUID)->setColor(color);
}

void Context::setPrimitiveColor(const std::vector<uint> &UUIDs, const RGBAcolor &color) const {
    api_warnings.addWarning("setPrimitiveColor_inefficient_api", "This method creates per-primitive materials. For better memory efficiency, use addMaterial() + assignMaterialToPrimitive().");
    for (uint UUID: UUIDs) {
        getPrimitivePointer_private(UUID)->setColor(color);
    }
}

std::string Context::getPrimitiveTextureFile(uint UUID) const {
    return getPrimitivePointer_private(UUID)->getTextureFile();
}

void Context::setPrimitiveTextureFile(uint UUID, const std::string &texturefile) {
    api_warnings.addWarning("setPrimitiveTextureFile_inefficient_api", "This method creates per-primitive materials. For better memory efficiency, use addMaterial() + assignMaterialToPrimitive().");
    // Registered before the primitive is touched, so that a file that cannot be used leaves the primitive as it was. The texture's transparency data, which the solid fraction and the radiation model's mask come from, is only available once it is registered.
    if (!texturefile.empty()) {
        addTexture(texturefile.c_str());
    }
    Primitive *primitive = getPrimitivePointer_private(UUID);
    // The texture it already has is not a change: its color texture and spectral texture, which were matched to it, are kept
    if (getPrimitiveTextureFile(UUID) == texturefile) {
        return;
    }
    // Recomputes the solid fraction when the texture changes
    primitive->setTextureFile(texturefile.c_str());
}

void Context::validateColorTexture(const std::string &shape_texture_file, const std::string &color_texture_file) {
    if (validated_color_textures.find({shape_texture_file, color_texture_file}) != validated_color_textures.end()) {
        return;
    }

    addTexture(shape_texture_file.c_str());
    addTexture(color_texture_file.c_str());
    const Texture &shape_texture = textures.at(shape_texture_file);
    const Texture &color_texture = textures.at(color_texture_file);

    const std::string prefix = "ERROR (Context::validateColorTexture): The image '" + color_texture_file + "' cannot give color to primitives whose shape comes from the texture '" + shape_texture_file + "' because ";
    const int2 shape_size = shape_texture.getImageResolution();
    const int2 color_size = color_texture.getImageResolution();
    if (shape_size.x != color_size.x || shape_size.y != color_size.y) {
        helios_runtime_error(prefix + "their resolutions differ (" + std::to_string(color_size.x) + "x" + std::to_string(color_size.y) + " and " + std::to_string(shape_size.x) + "x" + std::to_string(shape_size.y) + "). Give it the same resolution.");
    }
    if (shape_texture.hasTransparencyChannel() != color_texture.hasTransparencyChannel()) {
        helios_runtime_error(prefix + "only one of them has a transparency channel. Save both in a format with the same transparency, for example PNG.");
    }
    if (shape_texture.hasTransparencyChannel() && *shape_texture.getTransparencyData() != *color_texture.getTransparencyData()) {
        helios_runtime_error(prefix + "their transparency differs, so they have different outlines. Give it exactly the same transparency channel. To change a primitive's shape, change its texture instead.");
    }

    validated_color_textures.emplace(shape_texture_file, color_texture_file);
}

void Context::setPrimitiveColorTexture(uint UUID, const std::string &color_texture_file) {
    setPrimitiveColorTexture(std::vector<uint>{UUID}, color_texture_file);
}

void Context::setPrimitiveColorTexture(const std::vector<uint> &UUIDs, const std::string &color_texture_file) {
    uint color_texture_ID = 0;
    if (!color_texture_file.empty()) {
        const auto existing_ID = color_texture_IDs.find(color_texture_file);
        if (existing_ID != color_texture_IDs.end()) {
            color_texture_ID = existing_ID->second;
        } else {
            color_texture_ID = uint(color_texture_files.size());
        }
    }

    // Everything is checked before anything is changed, so that a rejected image leaves all of the primitives as they were
    for (uint UUID: UUIDs) {
        if (color_texture_file.empty()) {
            break;
        }
        const std::string shape_texture_file = getPrimitivePointer_private(UUID)->getTextureFile();
        if (shape_texture_file.empty()) {
            helios_runtime_error("ERROR (Context::setPrimitiveColorTexture): Primitive " + std::to_string(UUID) + " has no texture, so there is no shape for the image '" + color_texture_file + "' to match. Give the primitive a texture, or use Context::setPrimitiveTextureFile() or a material to give it this image as its texture.");
        }
        validateColorTexture(shape_texture_file, color_texture_file);
    }

    if (color_texture_ID == color_texture_files.size()) {
        color_texture_files.push_back(color_texture_file);
        color_texture_IDs[color_texture_file] = color_texture_ID;
    }
    for (uint UUID: UUIDs) {
        Primitive *primitive = getPrimitivePointer_private(UUID);
        if (primitive->color_texture_ID != color_texture_ID) {
            primitive->color_texture_ID = color_texture_ID;
            primitive->markDirty();
        }
    }
}

std::string Context::getPrimitiveColorTextureFile(uint UUID) const {
    const Primitive *primitive = getPrimitivePointer_private(UUID);
    if (primitive->color_texture_ID != 0) {
        return color_texture_files.at(primitive->color_texture_ID);
    }
    return primitive->getTextureFile();
}

namespace {
    //! Raise an error for a normal or bump map strength that is not finite and positive
    void checkNormalMapStrength(float strength, const std::string &caller) {
        if (!std::isfinite(strength) || strength <= 0.f) {
            helios_runtime_error("ERROR (Context::" + caller + "): The strength must be a finite value greater than zero, but " + std::to_string(strength) + " was given. To remove a map, clear it instead.");
        }
    }
} // namespace

void Context::setPrimitiveNormalMap(uint UUID, const std::string &normal_map_file, float strength, bool flip_green) {
    setPrimitiveNormalMap(std::vector<uint>{UUID}, normal_map_file, strength, flip_green);
}

void Context::setPrimitiveNormalMap(const std::vector<uint> &UUIDs, const std::string &normal_map_file, float strength, bool flip_green) {
    checkNormalMapStrength(strength, "setPrimitiveNormalMap");
    // Everything is checked before anything is changed, so that a rejected image or primitive leaves all of the primitives as they were
    (void) getNormalMapTexels(normal_map_file, NORMAL_MAP_TANGENT_SPACE, strength, flip_green);
    for (uint UUID: UUIDs) {
        validateNormalMapFrame(getPrimitivePointer_private(UUID), "setPrimitiveNormalMap", normal_map_file);
    }
    for (uint UUID: UUIDs) {
        Primitive *primitive = getPrimitivePointer_private(UUID);
        MaterialAppearance appearance = getMaterialAppearance(materials.at(primitive->materialID));
        appearance.normal_map_file = normal_map_file;
        appearance.normal_map_kind = NORMAL_MAP_TANGENT_SPACE;
        appearance.normal_map_strength = strength;
        appearance.normal_map_flip_green = flip_green;
        setPrimitiveAppearance(primitive, appearance);
    }
    pruneNormalMapCache();
}

void Context::setPrimitiveBumpMap(uint UUID, const std::string &bump_map_file, float strength) {
    setPrimitiveBumpMap(std::vector<uint>{UUID}, bump_map_file, strength);
}

void Context::setPrimitiveBumpMap(const std::vector<uint> &UUIDs, const std::string &bump_map_file, float strength) {
    checkNormalMapStrength(strength, "setPrimitiveBumpMap");
    (void) getNormalMapTexels(bump_map_file, NORMAL_MAP_BUMP, strength, false);
    for (uint UUID: UUIDs) {
        validateNormalMapFrame(getPrimitivePointer_private(UUID), "setPrimitiveBumpMap", bump_map_file);
    }
    for (uint UUID: UUIDs) {
        Primitive *primitive = getPrimitivePointer_private(UUID);
        MaterialAppearance appearance = getMaterialAppearance(materials.at(primitive->materialID));
        appearance.normal_map_file = bump_map_file;
        appearance.normal_map_kind = NORMAL_MAP_BUMP;
        appearance.normal_map_strength = strength;
        appearance.normal_map_flip_green = false;
        setPrimitiveAppearance(primitive, appearance);
    }
    pruneNormalMapCache();
}

void Context::clearPrimitiveNormalMap(uint UUID) {
    clearPrimitiveNormalMap(std::vector<uint>{UUID});
}

void Context::clearPrimitiveNormalMap(const std::vector<uint> &UUIDs) {
    for (uint UUID: UUIDs) {
        Primitive *primitive = getPrimitivePointer_private(UUID);
        MaterialAppearance appearance = getMaterialAppearance(materials.at(primitive->materialID));
        if (appearance.normal_map_kind == NORMAL_MAP_NONE) {
            continue;
        }
        appearance.normal_map_file.clear();
        appearance.normal_map_kind = NORMAL_MAP_NONE;
        appearance.normal_map_strength = 1.f;
        appearance.normal_map_flip_green = false;
        setPrimitiveAppearance(primitive, appearance);
    }
}

std::string Context::getPrimitiveNormalMapFile(uint UUID) const {
    return materials.at(getPrimitivePointer_private(UUID)->materialID).normal_map_file;
}

NormalMapKind Context::getPrimitiveNormalMapKind(uint UUID) const {
    return materials.at(getPrimitivePointer_private(UUID)->materialID).normal_map_kind;
}

float Context::getPrimitiveNormalMapStrength(uint UUID) const {
    return materials.at(getPrimitivePointer_private(UUID)->materialID).normal_map_strength;
}

std::vector<vec2> Context::getPrimitiveNormalMapUV(uint UUID) const {
    const Primitive *primitive = getPrimitivePointer_private(UUID);
    validateNormalMapFrame(primitive, "getPrimitiveNormalMapUV", materials.at(primitive->materialID).normal_map_file);
    std::vector<vec2> uv = primitive->getTextureUV();
    if (uv.empty()) {
        return {make_vec2(0, 0), make_vec2(1, 0), make_vec2(1, 1), make_vec2(0, 1)};
    }
    return uv;
}

void Context::addSpectralPalette(const std::string &label, const std::vector<SpectralTextureClass> &classes) {
    const std::string prefix = "ERROR (Context::addSpectralPalette): ";
    if (label.empty()) {
        helios_runtime_error(prefix + "A spectral palette needs a label.");
    }
    if (classes.empty()) {
        helios_runtime_error(prefix + "Spectral palette '" + label + "' has no classes. Give it the spectra of at least one class.");
    }
    if (classes.size() > std::numeric_limits<uint16_t>::max()) {
        helios_runtime_error(prefix + "Spectral palette '" + label + "' has " + std::to_string(classes.size()) + " classes, but a class map can hold at most " + std::to_string(std::numeric_limits<uint16_t>::max()) + ".");
    }
    for (size_t i = 0; i < classes.size(); i++) {
        if (classes.at(i).reflectivity_spectrum.empty()) {
            helios_runtime_error(prefix + "Class " + std::to_string(i + 1) + " of spectral palette '" + label + "' has no reflectivity spectrum label. Name the global data that holds its reflectivity spectrum.");
        }
    }

    const auto existing_ID = spectral_palette_IDs.find(label);
    if (existing_ID != spectral_palette_IDs.end()) {
        if (spectral_palettes.at(existing_ID->second).classes != classes) {
            helios_runtime_error(prefix + "A spectral palette named '" + label + "' already exists with different classes. Register these classes under a new label, and use Context::setPrimitiveSpectralPalette() to switch primitives to it.");
        }
        return;
    }
    spectral_palette_IDs[label] = uint(spectral_palettes.size());
    spectral_palettes.push_back({label, classes});
}

bool Context::doesSpectralPaletteExist(const std::string &label) const {
    return spectral_palette_IDs.find(label) != spectral_palette_IDs.end();
}

const std::vector<SpectralTextureClass> &Context::getSpectralPalette(const std::string &label) const {
    const auto existing_ID = spectral_palette_IDs.find(label);
    if (existing_ID == spectral_palette_IDs.end()) {
        helios_runtime_error("ERROR (Context::getSpectralPalette): No spectral palette named '" + label + "' has been registered. Register it with Context::addSpectralPalette().");
    }
    return spectral_palettes.at(existing_ID->second).classes;
}

uint Context::addSpectralClassMap(const std::string &class_map_file) {
    const auto existing_ID = spectral_class_map_IDs.find(class_map_file);
    if (existing_ID != spectral_class_map_IDs.end()) {
        return existing_ID->second;
    }

    SpectralClassMap class_map;
    class_map.file = class_map_file;
    uint width = 0;
    uint height = 0;
    readPNGSingleChannel(resolveFilePath(class_map_file).string(), width, height, class_map.classes);
    class_map.resolution = make_int2(int(width), int(height));
    for (uint16_t texel_class: class_map.classes) {
        class_map.largest_class = std::max(class_map.largest_class, texel_class);
        class_map.has_class_zero = class_map.has_class_zero || texel_class == 0;
    }

    const uint class_map_ID = uint(spectral_texture_class_maps.size());
    spectral_texture_class_maps.push_back(std::move(class_map));
    spectral_class_map_IDs[class_map_file] = class_map_ID;
    return class_map_ID;
}

void Context::validateSpectralClassMap(uint UUID, uint class_map_ID) {
    const SpectralClassMap &class_map = spectral_texture_class_maps.at(class_map_ID);
    const Primitive *primitive = getPrimitivePointer_private(UUID);
    const std::string prefix = "ERROR (Context::setPrimitiveSpectralTexture): The class map '" + class_map.file + "' cannot be given to primitive " + std::to_string(UUID) + " because ";

    const PrimitiveType type = primitive->getType();
    if (type != PRIMITIVE_TYPE_PATCH && type != PRIMITIVE_TYPE_TRIANGLE) {
        helios_runtime_error(prefix + "it is not a patch or a triangle. Only patches and triangles can have a spectral texture.");
    }

    const std::string &texture_file = primitive->getTextureFile();
    if (texture_file.empty()) {
        if (type == PRIMITIVE_TYPE_TRIANGLE) {
            helios_runtime_error(prefix + "it is a triangle without a texture, so it has no (u,v) coordinates to lay the class map over. Give it a texture with (u,v) coordinates.");
        }
        if (class_map.has_class_zero) {
            helios_runtime_error(
                    prefix +
                    "the primitive has no texture and so is opaque everywhere, but the class map contains class 0, which marks transparent texels. Give the primitive a texture whose transparency matches the class map, or remove class 0 from the class map.");
        }
        return;
    }

    if (validated_spectral_class_maps.find({texture_file, class_map.file}) != validated_spectral_class_maps.end()) {
        return;
    }

    addTexture(texture_file.c_str());
    const Texture &texture = textures.at(texture_file);
    const std::string texture_prefix = "ERROR (Context::setPrimitiveSpectralTexture): The class map '" + class_map.file + "' cannot be laid over primitives whose shape comes from the texture '" + texture_file + "' because ";
    const int2 texture_size = texture.getImageResolution();
    if (texture_size.x != class_map.resolution.x || texture_size.y != class_map.resolution.y) {
        helios_runtime_error(texture_prefix + "their resolutions differ (" + std::to_string(class_map.resolution.x) + "x" + std::to_string(class_map.resolution.y) + " and " + std::to_string(texture_size.x) + "x" + std::to_string(texture_size.y) +
                             "). Give the class map the resolution of the texture.");
    }
    if (!texture.hasTransparencyChannel()) {
        if (class_map.has_class_zero) {
            helios_runtime_error(texture_prefix + "the texture has no transparency channel and so is opaque everywhere, but the class map contains class 0, which marks transparent texels. Give every texel of the class map a class of 1 or more.");
        }
    } else {
        // Both are stored row by row from the top of the image
        const std::vector<std::vector<bool>> &opaque = *texture.getTransparencyData();
        for (int row = 0; row < class_map.resolution.y; row++) {
            for (int column = 0; column < class_map.resolution.x; column++) {
                const uint16_t texel_class = class_map.classes.at(size_t(row) * class_map.resolution.x + column);
                const bool texel_is_opaque = opaque.at(row).at(column);
                if (texel_is_opaque == (texel_class == 0)) {
                    const std::string texel = "the texel in column " + std::to_string(column) + " and row " + std::to_string(row) + " (counted from the top left, starting at 0)";
                    if (texel_is_opaque) {
                        helios_runtime_error(texture_prefix + texel + " is opaque in the texture but has class 0, which marks transparent texels. Class 0 must mark exactly the transparent texels of the texture.");
                    }
                    helios_runtime_error(texture_prefix + texel + " is transparent in the texture but has class " + std::to_string(texel_class) + ". Class 0 must mark exactly the transparent texels of the texture.");
                }
            }
        }
    }

    validated_spectral_class_maps.emplace(texture_file, class_map.file);
}

void Context::setPrimitiveSpectralTexture(uint UUID, const std::string &class_map_file, const std::string &palette_label) {
    setPrimitiveSpectralTexture(std::vector<uint>{UUID}, class_map_file, palette_label);
}

void Context::setPrimitiveSpectralTexture(const std::vector<uint> &UUIDs, const std::string &class_map_file, const std::string &palette_label) {
    const std::string prefix = "ERROR (Context::setPrimitiveSpectralTexture): ";
    if (class_map_file.empty()) {
        helios_runtime_error(prefix + "No class map was given. To remove a spectral texture, use Context::clearPrimitiveSpectralTexture().");
    }
    const auto palette_ID = spectral_palette_IDs.find(palette_label);
    if (palette_ID == spectral_palette_IDs.end()) {
        helios_runtime_error(prefix + "No spectral palette named '" + palette_label + "' has been registered. Register it with Context::addSpectralPalette().");
    }

    // Everything is checked before anything is changed, so that a rejected class map leaves all of the primitives as they were
    const uint class_map_ID = addSpectralClassMap(class_map_file);
    const SpectralClassMap &class_map = spectral_texture_class_maps.at(class_map_ID);
    const size_t palette_size = spectral_palettes.at(palette_ID->second).classes.size();
    if (class_map.largest_class > palette_size) {
        helios_runtime_error(prefix + "The class map '" + class_map_file + "' contains class " + std::to_string(class_map.largest_class) + ", but spectral palette '" + palette_label + "' has only " + std::to_string(palette_size) +
                             " classes. Give the palette an entry for every class in the class map.");
    }
    for (uint UUID: UUIDs) {
        validateSpectralClassMap(UUID, class_map_ID);
    }

    for (uint UUID: UUIDs) {
        Primitive *primitive = getPrimitivePointer_private(UUID);
        if (primitive->spectral_class_map_ID != class_map_ID) {
            primitive->spectral_class_map_ID = class_map_ID;
            primitive->spectral_palette_ID = palette_ID->second;
            primitive->markShapeModified();
            spectral_texture_revision.markModified();
        } else if (primitive->spectral_palette_ID != palette_ID->second) {
            primitive->spectral_palette_ID = palette_ID->second;
            primitive->markDirty();
            spectral_texture_revision.markModified();
        }
    }
}

void Context::setPrimitiveSpectralPalette(uint UUID, const std::string &palette_label) {
    setPrimitiveSpectralPalette(std::vector<uint>{UUID}, palette_label);
}

void Context::setPrimitiveSpectralPalette(const std::vector<uint> &UUIDs, const std::string &palette_label) {
    const std::string prefix = "ERROR (Context::setPrimitiveSpectralPalette): ";
    const auto palette_ID = spectral_palette_IDs.find(palette_label);
    if (palette_ID == spectral_palette_IDs.end()) {
        helios_runtime_error(prefix + "No spectral palette named '" + palette_label + "' has been registered. Register it with Context::addSpectralPalette().");
    }
    const size_t palette_size = spectral_palettes.at(palette_ID->second).classes.size();

    // Everything is checked before anything is changed
    for (uint UUID: UUIDs) {
        const Primitive *primitive = getPrimitivePointer_private(UUID);
        if (primitive->spectral_class_map_ID == 0) {
            helios_runtime_error(prefix + "Primitive " + std::to_string(UUID) + " has no spectral texture, so there is no class map for the palette to apply to. Give it one with Context::setPrimitiveSpectralTexture().");
        }
        const SpectralClassMap &class_map = spectral_texture_class_maps.at(primitive->spectral_class_map_ID);
        if (class_map.largest_class > palette_size) {
            helios_runtime_error(prefix + "The class map '" + class_map.file + "' of primitive " + std::to_string(UUID) + " contains class " + std::to_string(class_map.largest_class) + ", but spectral palette '" + palette_label + "' has only " +
                                 std::to_string(palette_size) + " classes. Give the palette an entry for every class in the class map.");
        }
    }

    for (uint UUID: UUIDs) {
        Primitive *primitive = getPrimitivePointer_private(UUID);
        if (primitive->spectral_palette_ID != palette_ID->second) {
            primitive->spectral_palette_ID = palette_ID->second;
            primitive->markDirty();
            spectral_texture_revision.markModified();
        }
    }
}

void Context::clearPrimitiveSpectralTexture(uint UUID) {
    clearPrimitiveSpectralTexture(std::vector<uint>{UUID});
}

void Context::clearPrimitiveSpectralTexture(const std::vector<uint> &UUIDs) {
    for (uint UUID: UUIDs) {
        if (!doesPrimitiveExist(UUID)) {
            helios_runtime_error("ERROR (Context::clearPrimitiveSpectralTexture): Primitive " + std::to_string(UUID) + " does not exist. No spectral textures were removed.");
        }
    }
    for (uint UUID: UUIDs) {
        Primitive *primitive = getPrimitivePointer_private(UUID);
        if (primitive->spectral_class_map_ID != 0) {
            primitive->spectral_class_map_ID = 0;
            primitive->spectral_palette_ID = 0;
            primitive->markShapeModified();
            spectral_texture_revision.markModified();
        }
    }
}

bool Context::primitiveHasSpectralTexture(uint UUID) const {
    return getPrimitivePointer_private(UUID)->spectral_class_map_ID != 0;
}

std::string Context::getPrimitiveSpectralTextureFile(uint UUID) const {
    return spectral_texture_class_maps.at(getPrimitivePointer_private(UUID)->spectral_class_map_ID).file;
}

std::string Context::getPrimitiveSpectralPalette(uint UUID) const {
    return spectral_palettes.at(getPrimitivePointer_private(UUID)->spectral_palette_ID).label;
}

const std::vector<uint16_t> &Context::getSpectralTextureClassMap(const std::string &class_map_file, helios::int2 &resolution) const {
    const auto class_map_ID = spectral_class_map_IDs.find(class_map_file);
    if (class_map_ID == spectral_class_map_IDs.end()) {
        helios_runtime_error("ERROR (Context::getSpectralTextureClassMap): The class map '" + class_map_file + "' has not been read. Give it to a primitive with Context::setPrimitiveSpectralTexture() first.");
    }
    const SpectralClassMap &class_map = spectral_texture_class_maps.at(class_map_ID->second);
    resolution = class_map.resolution;
    return class_map.classes;
}

helios::int2 Context::getPrimitiveTextureSize(uint UUID) const {
    std::string texturefile = getPrimitivePointer_private(UUID)->getTextureFile();
    if (!texturefile.empty() && textures.find(texturefile) != textures.end()) {
        return textures.at(texturefile).getImageResolution();
    }
    return {0, 0};
}

std::vector<helios::vec2> Context::getPrimitiveTextureUV(uint UUID) const {
    return getPrimitivePointer_private(UUID)->getTextureUV();
}

bool Context::primitiveTextureHasTransparencyChannel(uint UUID) const {
    std::string texturefile = getPrimitivePointer_private(UUID)->getTextureFile();
    if (!texturefile.empty() && textures.find(texturefile) != textures.end()) {
        return textures.at(texturefile).hasTransparencyChannel();
    }
    return false;
}

const std::vector<std::vector<bool>> *Context::getPrimitiveTextureTransparencyData(uint UUID) const {
    if (primitiveTextureHasTransparencyChannel(UUID)) {
        const std::vector<std::vector<bool>> *data = textures.at(getPrimitivePointer_private(UUID)->getTextureFile()).getTransparencyData();
        return data;
    }

    helios_runtime_error("ERROR (Context::getPrimitiveTransparencyData): Texture transparency data does not exist for primitive " + std::to_string(UUID) + ".");
    return nullptr;
}

void Context::overridePrimitiveTextureColor(uint UUID) const {
    api_warnings.addWarning("overridePrimitiveTextureColor_inefficient_api", "This method creates per-primitive materials. For better memory efficiency, use addMaterial() + assignMaterialToPrimitive().");
    getPrimitivePointer_private(UUID)->overrideTextureColor();
}

void Context::overridePrimitiveTextureColor(const std::vector<uint> &UUIDs) const {
    api_warnings.addWarning("overridePrimitiveTextureColor_inefficient_api", "This method creates per-primitive materials. For better memory efficiency, use addMaterial() + assignMaterialToPrimitive().");
    for (uint UUID: UUIDs) {
        getPrimitivePointer_private(UUID)->overrideTextureColor();
    }
}

void Context::usePrimitiveTextureColor(uint UUID) const {
    api_warnings.addWarning("usePrimitiveTextureColor_inefficient_api", "This method creates per-primitive materials. For better memory efficiency, use addMaterial() + assignMaterialToPrimitive().");
    getPrimitivePointer_private(UUID)->useTextureColor();
}

void Context::usePrimitiveTextureColor(const std::vector<uint> &UUIDs) const {
    api_warnings.addWarning("usePrimitiveTextureColor_inefficient_api", "This method creates per-primitive materials. For better memory efficiency, use addMaterial() + assignMaterialToPrimitive().");
    for (uint UUID: UUIDs) {
        getPrimitivePointer_private(UUID)->useTextureColor();
    }
}

bool Context::isPrimitiveTextureColorOverridden(uint UUID) const {
    return getPrimitivePointer_private(UUID)->isTextureColorOverridden();
}

float Context::getPrimitiveSolidFraction(uint UUID) const {
    return getPrimitivePointer_private(UUID)->getSolidFraction();
}

void Context::printPrimitiveInfo(uint UUID) const {
    std::cout << "-------------------------------------------" << std::endl;
    std::cout << "Info for UUID " << UUID << std::endl;
    std::cout << "-------------------------------------------" << std::endl;

    PrimitiveType type = getPrimitiveType(UUID);
    std::string stype;
    if (type == 0) {
        stype = "PRIMITIVE_TYPE_PATCH";
    } else if (type == 1) {
        stype = "PRIMITIVE_TYPE_TRIANGLE";
    } else if (type == 2) {
        stype = "PRIMITIVE_TYPE_VOXEL";
    }

    std::cout << "Type: " << stype << std::endl;
    std::cout << "Parent ObjID: " << getPrimitiveParentObjectID(UUID) << std::endl;
    std::cout << "Surface Area: " << getPrimitiveArea(UUID) << std::endl;
    std::cout << "Normal Vector: " << getPrimitiveNormal(UUID) << std::endl;

    if (type == PRIMITIVE_TYPE_PATCH) {
        std::cout << "Patch Center: " << getPatchCenter(UUID) << std::endl;
        std::cout << "Patch Size: " << getPatchSize(UUID) << std::endl;
    } else if (type == PRIMITIVE_TYPE_VOXEL) {
        std::cout << "Voxel Center: " << getVoxelCenter(UUID) << std::endl;
        std::cout << "Voxel Size: " << getVoxelSize(UUID) << std::endl;
    }

    std::vector<vec3> primitive_vertices = getPrimitiveVertices(UUID);
    std::cout << "Vertices: " << std::endl;
    for (uint i = 0; i < primitive_vertices.size(); i++) {
        std::cout << "   " << primitive_vertices.at(i) << std::endl;
    }

    float T[16];
    getPrimitiveTransformationMatrix(UUID, T);
    std::cout << "Transform: " << std::endl;
    std::cout << "   " << T[0] << "      " << T[1] << "      " << T[2] << "      " << T[3] << std::endl;
    std::cout << "   " << T[4] << "      " << T[5] << "      " << T[6] << "      " << T[7] << std::endl;
    std::cout << "   " << T[8] << "      " << T[9] << "      " << T[10] << "      " << T[11] << std::endl;
    std::cout << "   " << T[12] << "      " << T[13] << "      " << T[14] << "      " << T[15] << std::endl;

    std::cout << "Color: " << getPrimitiveColor(UUID) << std::endl;
    std::cout << "Texture File: " << getPrimitiveTextureFile(UUID) << std::endl;
    std::cout << "Texture Size: " << getPrimitiveTextureSize(UUID) << std::endl;
    std::cout << "Texture UV: " << std::endl;
    std::vector<vec2> uv = getPrimitiveTextureUV(UUID);
    for (uint i = 0; i < uv.size(); i++) {
        std::cout << "   " << uv.at(i) << std::endl;
    }

    std::cout << "Texture Transparency: " << primitiveTextureHasTransparencyChannel(UUID) << std::endl;
    std::cout << "Color Overridden: " << isPrimitiveTextureColorOverridden(UUID) << std::endl;
    std::cout << "Solid Fraction: " << getPrimitiveSolidFraction(UUID) << std::endl;


    std::cout << "Primitive Data: " << std::endl;
    // Primitive* pointer = getPrimitivePointer_private(UUID);
    std::vector<std::string> pd = listPrimitiveData(UUID);
    for (uint i = 0; i < pd.size(); i++) {
        uint dsize = getPrimitiveDataSize(UUID, pd.at(i).c_str());
        HeliosDataType dtype = getPrimitiveDataType(pd.at(i).c_str());
        std::string dstype;

        if (dtype == HELIOS_TYPE_INT) {
            dstype = "HELIOS_TYPE_INT";
        } else if (dtype == HELIOS_TYPE_UINT) {
            dstype = "HELIOS_TYPE_UINT";
        } else if (dtype == HELIOS_TYPE_FLOAT) {
            dstype = "HELIOS_TYPE_FLOAT";
        } else if (dtype == HELIOS_TYPE_DOUBLE) {
            dstype = "HELIOS_TYPE_DOUBLE";
        } else if (dtype == HELIOS_TYPE_VEC2) {
            dstype = "HELIOS_TYPE_VEC2";
        } else if (dtype == HELIOS_TYPE_VEC3) {
            dstype = "HELIOS_TYPE_VEC3";
        } else if (dtype == HELIOS_TYPE_VEC4) {
            dstype = "HELIOS_TYPE_VEC4";
        } else if (dtype == HELIOS_TYPE_INT2) {
            dstype = "HELIOS_TYPE_INT2";
        } else if (dtype == HELIOS_TYPE_INT3) {
            dstype = "HELIOS_TYPE_INT3";
        } else if (dtype == HELIOS_TYPE_INT4) {
            dstype = "HELIOS_TYPE_INT4";
        } else if (dtype == HELIOS_TYPE_STRING) {
            dstype = "HELIOS_TYPE_STRING";
        } else {
            assert(false);
        }


        std::cout << "   " << "[name: " << pd.at(i) << ", type: " << dstype << ", size: " << dsize << "]:" << std::endl;


        if (dtype == HELIOS_TYPE_INT) {
            std::vector<int> pdata;
            getPrimitiveData(UUID, pd.at(i).c_str(), pdata);
            for (uint j = 0; j < dsize; j++) {
                if (j < 10) {
                    std::cout << "      " << pdata.at(j) << std::endl;
                } else {
                    std::cout << "      ..." << std::endl;
                    std::cout << "      " << pdata.at(dsize - 2) << std::endl;
                    std::cout << "      " << pdata.at(dsize - 1) << std::endl;
                    break;
                }
            }
        } else if (dtype == HELIOS_TYPE_UINT) {
            std::vector<uint> pdata;
            getPrimitiveData(UUID, pd.at(i).c_str(), pdata);
            for (uint j = 0; j < dsize; j++) {
                if (j < 10) {
                    std::cout << "      " << pdata.at(j) << std::endl;
                } else {
                    std::cout << "      ..." << std::endl;
                    std::cout << "      " << pdata.at(dsize - 2) << std::endl;
                    std::cout << "      " << pdata.at(dsize - 1) << std::endl;
                    break;
                }
            }
        } else if (dtype == HELIOS_TYPE_FLOAT) {
            std::vector<float> pdata;
            getPrimitiveData(UUID, pd.at(i).c_str(), pdata);
            for (uint j = 0; j < dsize; j++) {
                if (j < 10) {
                    std::cout << "      " << pdata.at(j) << std::endl;
                } else {
                    std::cout << "      ..." << std::endl;
                    std::cout << "      " << pdata.at(dsize - 2) << std::endl;
                    std::cout << "      " << pdata.at(dsize - 1) << std::endl;
                    break;
                }
            }
        } else if (dtype == HELIOS_TYPE_DOUBLE) {
            std::vector<double> pdata;
            getPrimitiveData(UUID, pd.at(i).c_str(), pdata);
            for (uint j = 0; j < dsize; j++) {
                if (j < 10) {
                    std::cout << "      " << pdata.at(j) << std::endl;
                } else {
                    std::cout << "      ..." << std::endl;
                    std::cout << "      " << pdata.at(dsize - 2) << std::endl;
                    std::cout << "      " << pdata.at(dsize - 1) << std::endl;
                    break;
                }
            }
        } else if (dtype == HELIOS_TYPE_VEC2) {
            std::vector<vec2> pdata;
            getPrimitiveData(UUID, pd.at(i).c_str(), pdata);
            for (uint j = 0; j < dsize; j++) {
                if (j < 10) {
                    std::cout << "      " << pdata.at(j) << std::endl;
                } else {
                    std::cout << "      ..." << std::endl;
                    std::cout << "      " << pdata.at(dsize - 2) << std::endl;
                    std::cout << "      " << pdata.at(dsize - 1) << std::endl;
                    break;
                }
            }
        } else if (dtype == HELIOS_TYPE_VEC3) {
            std::vector<vec3> pdata;
            getPrimitiveData(UUID, pd.at(i).c_str(), pdata);
            for (uint j = 0; j < dsize; j++) {
                if (j < 10) {
                    std::cout << "      " << pdata.at(j) << std::endl;
                } else {
                    std::cout << "      ..." << std::endl;
                    std::cout << "      " << pdata.at(dsize - 2) << std::endl;
                    std::cout << "      " << pdata.at(dsize - 1) << std::endl;
                    break;
                }
            }
        } else if (dtype == HELIOS_TYPE_VEC4) {
            std::vector<vec4> pdata;
            getPrimitiveData(UUID, pd.at(i).c_str(), pdata);
            for (uint j = 0; j < dsize; j++) {
                if (j < 10) {
                    std::cout << "      " << pdata.at(j) << std::endl;
                } else {
                    std::cout << "      ..." << std::endl;
                    std::cout << "      " << pdata.at(dsize - 2) << std::endl;
                    std::cout << "      " << pdata.at(dsize - 1) << std::endl;
                    break;
                }
            }
        } else if (dtype == HELIOS_TYPE_INT2) {
            std::vector<int2> pdata;
            getPrimitiveData(UUID, pd.at(i).c_str(), pdata);
            for (uint j = 0; j < dsize; j++) {
                if (j < 10) {
                    std::cout << "      " << pdata.at(j) << std::endl;
                } else {
                    std::cout << "      ..." << std::endl;
                    std::cout << "      " << pdata.at(dsize - 2) << std::endl;
                    std::cout << "      " << pdata.at(dsize - 1) << std::endl;
                    break;
                }
            }
        } else if (dtype == HELIOS_TYPE_INT3) {
            std::vector<int3> pdata;
            getPrimitiveData(UUID, pd.at(i).c_str(), pdata);
            for (uint j = 0; j < dsize; j++) {
                if (j < 10) {
                    std::cout << "      " << pdata.at(j) << std::endl;
                } else {
                    std::cout << "      ..." << std::endl;
                    std::cout << "      " << pdata.at(dsize - 2) << std::endl;
                    std::cout << "      " << pdata.at(dsize - 1) << std::endl;
                    break;
                }
            }
        } else if (dtype == HELIOS_TYPE_INT4) {
            std::vector<int4> pdata;
            getPrimitiveData(UUID, pd.at(i).c_str(), pdata);
            for (uint j = 0; j < dsize; j++) {
                if (j < 10) {
                    std::cout << "      " << pdata.at(j) << std::endl;
                } else {
                    std::cout << "      ..." << std::endl;
                    std::cout << "      " << pdata.at(dsize - 2) << std::endl;
                    std::cout << "      " << pdata.at(dsize - 1) << std::endl;
                    break;
                }
            }
        } else if (dtype == HELIOS_TYPE_STRING) {
            std::vector<std::string> pdata;
            getPrimitiveData(UUID, pd.at(i).c_str(), pdata);
            for (uint j = 0; j < dsize; j++) {
                if (j < 10) {
                    std::cout << "      " << pdata.at(j) << std::endl;
                } else {
                    std::cout << "      ..." << std::endl;
                    std::cout << "      " << pdata.at(dsize - 2) << std::endl;
                    std::cout << "      " << pdata.at(dsize - 1) << std::endl;
                    break;
                }
            }
        } else {
            assert(false);
        }
    }
    std::cout << "-------------------------------------------" << std::endl;
}

//========== MATERIAL MANAGEMENT METHODS ==========//

uint Context::getMaterialIDFromLabel(const std::string &material_label) const {
    auto it = material_label_to_id.find(material_label);
    if (it == material_label_to_id.end()) {
        helios_runtime_error("ERROR (Context::getMaterialIDFromLabel): Material with label '" + material_label + "' does not exist.");
    }
    return it->second;
}

void Context::addMaterial(const std::string &material_label) {
    material_revision.markModified();
    if (material_label.empty()) {
        helios_runtime_error("ERROR (Context::addMaterial): Material label cannot be empty.");
    }

    // Check for reserved label prefix
    if (material_label.substr(0, 2) == "__" && material_label != DEFAULT_MATERIAL_LABEL) {
        helios_runtime_error("ERROR (Context::addMaterial): Material labels starting with '__' are reserved for internal use.");
    }

    // Check if label already exists - overwrite with warning
    auto existing = material_label_to_id.find(material_label);
    if (existing != material_label_to_id.end()) {
        std::cerr << "WARNING (Context::addMaterial): Material with label '" << material_label << "' already exists. Overwriting." << std::endl;
        // Replace the material in place, keeping its ID and reference count. Primitives hold the material ID, so any primitive assigned
        // to this label stays assigned to it and sees the new material; erasing the ID instead would leave them referencing nothing.
        const uint existingID = existing->second;
        const uint reference_count = materials.at(existingID).reference_count;
        const bool texture_changed = !materials.at(existingID).texture_file.empty();
        materials.at(existingID) = Material(existingID, material_label, make_RGBAcolor(0, 0, 0, 1), "", false);
        materials.at(existingID).reference_count = reference_count;
        markMaterialPrimitivesModified(existingID, texture_changed);
        return;
    }

    // Create new material with default properties
    uint newID = currentMaterialID++;
    Material newMaterial(newID, material_label, make_RGBAcolor(0, 0, 0, 1), "", false);
    materials[newID] = newMaterial;
    material_label_to_id[material_label] = newID;
}

uint Context::addMaterial_internal(const std::string &label, const RGBAcolor &color, const std::string &texture) {
    material_revision.markModified();
    // Internal method - no check for __ prefix reservation
    if (label.empty()) {
        helios_runtime_error("ERROR (Context::addMaterial_internal): Material label cannot be empty.");
    }

    // Check if label already exists - silently overwrite for internal use
    auto existing = material_label_to_id.find(label);
    if (existing != material_label_to_id.end()) {
        // Replace in place, keeping the ID and reference count, so primitives already assigned to the label are not left referencing an erased ID
        const uint existingID = existing->second;
        const uint reference_count = materials.at(existingID).reference_count;
        materials.at(existingID) = Material(existingID, label, color, texture, false);
        materials.at(existingID).reference_count = reference_count;
        return existingID;
    }

    // Create new material with specified properties
    uint newID = currentMaterialID++;
    Material newMaterial(newID, label, color, texture, false);
    materials[newID] = newMaterial;
    material_label_to_id[label] = newID;
    return newID;
}

std::string Context::generateMaterialLabel(const RGBAcolor &color, const std::string &texture, bool texture_override) const {
    MaterialAppearance appearance;
    appearance.color = color;
    appearance.texture_file = texture;
    appearance.texture_color_overridden = texture_override;
    return generateMaterialLabel(appearance);
}

std::string Context::generateMaterialLabel(const MaterialAppearance &appearance) const {
    // Generate hash from all material properties for de-duplication
    size_t hash = 0;
    hash ^= std::hash<float>{}(appearance.color.r) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
    hash ^= std::hash<float>{}(appearance.color.g) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
    hash ^= std::hash<float>{}(appearance.color.b) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
    hash ^= std::hash<float>{}(appearance.color.a) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
    hash ^= std::hash<std::string>{}(appearance.texture_file) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
    hash ^= std::hash<bool>{}(appearance.texture_color_overridden) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
    // Only a material with a normal map hashes it, so the labels of materials without one (which may be saved in XML files) are unchanged
    if (appearance.normal_map_kind != NORMAL_MAP_NONE) {
        hash ^= std::hash<std::string>{}(appearance.normal_map_file) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        hash ^= std::hash<int>{}(int(appearance.normal_map_kind)) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        hash ^= std::hash<float>{}(appearance.normal_map_strength) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        hash ^= std::hash<bool>{}(appearance.normal_map_flip_green) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
    }
    return "__auto_" + std::to_string(hash);
}

Context::MaterialAppearance Context::getMaterialAppearance(const Material &material) {
    MaterialAppearance appearance;
    appearance.color = material.color;
    appearance.texture_file = material.texture_file;
    appearance.texture_color_overridden = material.texture_color_overridden;
    appearance.normal_map_file = material.normal_map_file;
    appearance.normal_map_kind = material.normal_map_kind;
    appearance.normal_map_strength = material.normal_map_strength;
    appearance.normal_map_flip_green = material.normal_map_flip_green;
    return appearance;
}

void Context::validateNormalMapFrame(const Primitive *primitive, const std::string &caller, const std::string &map_file) const {
    if (primitive->prim_type == PRIMITIVE_TYPE_PATCH) {
        return;
    }
    if (primitive->prim_type == PRIMITIVE_TYPE_TRIANGLE && static_cast<const Triangle *>(primitive)->has_uv) {
        return;
    }
    const std::string kind = primitive->prim_type == PRIMITIVE_TYPE_VOXEL ? "a voxel" : "a triangle without texture (u,v) coordinates";
    helios_runtime_error("ERROR (Context::" + caller + "): Primitive " + std::to_string(primitive->UUID) + " is " + kind + ", so it has no (u,v) frame on which to apply the normal or bump map '" + map_file +
                         "'. Normal and bump maps need a patch, or a triangle with texture coordinates: give the primitive a texture (for example with Context::addTriangle(..., texture_file, uv0, uv1, uv2)).");
}

bool Context::isMaterialShared(uint materialID) const {
    if (materials.find(materialID) == materials.end()) {
        return false;
    }
    // Use reference count for O(1) lookup instead of O(n) scan
    return materials.at(materialID).reference_count > 1;
}

void Context::updatePrimitiveSolidFraction(Primitive *primitive) {
    // An image giving the primitive its color, and a class map giving its spectra, were matched to the texture this primitive no longer has
    primitive->color_texture_ID = 0;
    if (primitive->spectral_class_map_ID != 0) {
        spectral_texture_revision.markModified();
    }
    primitive->spectral_class_map_ID = 0;
    primitive->spectral_palette_ID = 0;

    const std::string &texture_file = materials.at(primitive->materialID).texture_file;
    if (texture_file.empty()) {
        primitive->setSolidFraction(1.f);
        return;
    }

    addTexture(texture_file.c_str());
    std::vector<vec2> uv = primitive->getTextureUV();
    if (uv.empty() && primitive->prim_type == PRIMITIVE_TYPE_PATCH) {
        // A patch given no (u,v) coordinates maps the whole image
        uv = {make_vec2(0, 0), make_vec2(1, 0), make_vec2(1, 1), make_vec2(0, 1)};
    }
    primitive->setSolidFraction(textures.at(texture_file).getSolidFraction(uv));
}

namespace {
    //! Whether a primitive moved from one material to the other is given different material properties: a two-sided flag, normal map or material data
    /**
     * Color and texture are left out: they change how the primitive looks, which marks it dirty. A plug-in that reads the others from the
     * primitive's material learns of the move from Context::getMaterialRevision(). Material data is compared only by its presence, so two
     * materials that both carry data count as different.
     */
    bool materialPropertiesDiffer(const Material &old_material, const Material &new_material) {
        return old_material.twosided_flag != new_material.twosided_flag || old_material.normal_map_kind != new_material.normal_map_kind || old_material.normal_map_file != new_material.normal_map_file ||
               old_material.normal_map_strength != new_material.normal_map_strength || old_material.normal_map_flip_green != new_material.normal_map_flip_green || !old_material.material_data.empty() ||
               !new_material.material_data.empty();
    }
} // namespace

void Context::setPrimitiveMaterial(Primitive *primitive, uint materialID) {
    const uint oldMaterialID = primitive->materialID;
    if (oldMaterialID == materialID) {
        return;
    }
    if (materials.at(materialID).normal_map_kind != NORMAL_MAP_NONE) {
        validateNormalMapFrame(primitive, "setPrimitiveMaterial", materials.at(materialID).normal_map_file);
    }

    if (materialPropertiesDiffer(materials.at(oldMaterialID), materials.at(materialID))) {
        material_revision.markModified();
    }
    materials[oldMaterialID].reference_count--;
    materials[materialID].reference_count++;
    primitive->materialID = materialID;

    // The opaque area and the transparency mask only depend on the texture, so a material that shares it is not a change of shape
    if (materials.at(oldMaterialID).texture_file != materials.at(materialID).texture_file) {
        updatePrimitiveSolidFraction(primitive);
    } else {
        primitive->markDirty();
    }
}

void Context::markMaterialPrimitivesModified(uint materialID, bool texture_changed) {
    // Materials are commonly configured before anything is assigned to them, and nothing maps a material to its primitives, so the scan of every primitive is only done when there is something to find
    if (materials.at(materialID).reference_count == 0) {
        return;
    }
    for (const auto &[UUID, primitive]: primitives) {
        if (primitive->materialID != materialID) {
            continue;
        }
        if (texture_changed) {
            updatePrimitiveSolidFraction(primitive);
        } else {
            primitive->markDirty();
        }
    }
}

uint Context::copyMaterialForPrimitive(uint primitiveUUID) {
    Primitive *prim = getPrimitivePointer_private(primitiveUUID);
    uint oldMaterialID = prim->materialID;
    const Material &oldMaterial = materials.at(oldMaterialID);

    // Generate unique label using primitive UUID. A copy of an automatic material stays automatic (see isMaterialAutomatic()), and a copy of a named material carries its data.
    const std::string prefix = isMaterialAutomatic(oldMaterialID) ? "__auto_copy_" : "__copy_";
    std::string newLabel = prefix + std::to_string(currentMaterialID) + "_" + std::to_string(primitiveUUID);

    // Create new material with same base properties
    uint newMaterialID = addMaterial_internal(newLabel, oldMaterial.color, oldMaterial.texture_file);

    // Copy all material properties
    materials[newMaterialID].texture_color_overridden = oldMaterial.texture_color_overridden;
    materials[newMaterialID].twosided_flag = oldMaterial.twosided_flag;
    materials[newMaterialID].normal_map_file = oldMaterial.normal_map_file;
    materials[newMaterialID].normal_map_kind = oldMaterial.normal_map_kind;
    materials[newMaterialID].normal_map_strength = oldMaterial.normal_map_strength;
    materials[newMaterialID].normal_map_flip_green = oldMaterial.normal_map_flip_green;

    // Copy all material data (shares its arrays and long strings with the old material)
    materials[newMaterialID].material_data = oldMaterial.material_data;

    // Update material reference counts
    materials[oldMaterialID].reference_count--; // Decrement old material
    materials[newMaterialID].reference_count = 1; // New material has one user (this primitive)

    // Update primitive to use new material
    prim->materialID = newMaterialID;

    return newMaterialID;
}

void Context::setPrimitiveAppearance(Primitive *primitive, const MaterialAppearance &appearance) {
    const Material &current_material = materials.at(primitive->materialID);
    const bool is_automatic = current_material.label.rfind("__auto_", 0) == 0 || current_material.label == DEFAULT_MATERIAL_LABEL;

    // An automatic material is found again by the label that hashes its appearance, so it is never edited: the primitive moves to the automatic material of its new
    // appearance. One carrying material data is copied instead, so that the data stays with the primitive.
    if (is_automatic && current_material.material_data.empty()) {
        const std::string label = generateMaterialLabel(appearance);
        uint materialID;
        if (doesMaterialExist(label)) {
            materialID = getMaterialIDFromLabel(label);
        } else {
            materialID = addMaterial_internal(label, appearance.color, appearance.texture_file);
            Material &material = materials.at(materialID);
            material.texture_color_overridden = appearance.texture_color_overridden;
            material.normal_map_file = appearance.normal_map_file;
            material.normal_map_kind = appearance.normal_map_kind;
            material.normal_map_strength = appearance.normal_map_strength;
            material.normal_map_flip_green = appearance.normal_map_flip_green;
        }
        setPrimitiveMaterial(primitive, materialID);
        return;
    }

    // A named material belongs to its label, so it is edited when this primitive is its only user, and copied when other primitives share it. A material renamed
    // from an automatic one is the material a plug-in gives the organs it creates later (PlantArchitecture names its organ materials this way), so it is copied
    // as an automatic material is, and the organs created afterward do not take on the edit.
    const bool renamed_from_automatic = materials_renamed_from_automatic.count(primitive->materialID) > 0;
    if (is_automatic || renamed_from_automatic || isMaterialShared(primitive->materialID)) {
        copyMaterialForPrimitive(primitive->UUID);
    }
    Material &material = materials.at(primitive->materialID);
    const bool texture_changed = material.texture_file != appearance.texture_file;
    material.color = appearance.color;
    material.texture_file = appearance.texture_file;
    material.texture_color_overridden = appearance.texture_color_overridden;
    material.normal_map_file = appearance.normal_map_file;
    material.normal_map_kind = appearance.normal_map_kind;
    material.normal_map_strength = appearance.normal_map_strength;
    material.normal_map_flip_green = appearance.normal_map_flip_green;
    material_revision.markModified();
    if (texture_changed) {
        updatePrimitiveSolidFraction(primitive);
    } else {
        primitive->markDirty();
    }
}

void Context::renameMaterial(const std::string &old_label, const std::string &new_label) {
    material_revision.markModified();
    if (material_label_to_id.find(old_label) == material_label_to_id.end()) {
        helios_runtime_error("ERROR (Context::renameMaterial): Material with label '" + old_label + "' does not exist.");
    }
    if (new_label.empty()) {
        helios_runtime_error("ERROR (Context::renameMaterial): New material label cannot be empty.");
    }
    if (new_label.substr(0, 2) == "__") {
        helios_runtime_error("ERROR (Context::renameMaterial): Material labels starting with '__' are reserved for internal use.");
    }
    if (material_label_to_id.find(new_label) != material_label_to_id.end()) {
        helios_runtime_error("ERROR (Context::renameMaterial): Material with label '" + new_label + "' already exists.");
    }

    uint materialID = material_label_to_id.at(old_label);
    materials.at(materialID).label = new_label;
    // The material now belongs to its new label only. An automatic material is found by the label that hashes its appearance, so keeping that label would give
    // the renamed material to every primitive created later with the same appearance, whoever creates it; a primitive created later gets an automatic material of
    // its own, and the caller that named the material assigns it to the primitives it wants to share it.
    material_label_to_id.erase(old_label);
    if (old_label.substr(0, 7) == "__auto_") {
        materials_renamed_from_automatic.insert(materialID);
    }
    material_label_to_id[new_label] = materialID;
}

bool Context::doesMaterialExist(const std::string &material_label) const {
    return material_label_to_id.find(material_label) != material_label_to_id.end();
}

std::vector<std::string> Context::listMaterials() const {
    std::vector<std::string> labels;
    labels.reserve(material_label_to_id.size());
    for (const auto &pair: material_label_to_id) {
        // Don't include the default material or auto-generated materials in the list
        if (pair.first != DEFAULT_MATERIAL_LABEL && pair.first.substr(0, 7) != "__auto_") {
            labels.push_back(pair.first);
        }
    }
    return labels;
}

RGBAcolor Context::getMaterialColor(const std::string &material_label) const {
    uint matID = getMaterialIDFromLabel(material_label);
    return materials.at(matID).color;
}

std::string Context::getMaterialTexture(const std::string &material_label) const {
    uint matID = getMaterialIDFromLabel(material_label);
    return materials.at(matID).texture_file;
}

bool Context::isMaterialTextureColorOverridden(const std::string &material_label) const {
    uint matID = getMaterialIDFromLabel(material_label);
    return materials.at(matID).texture_color_overridden;
}

void Context::setMaterialColor(const std::string &material_label, const RGBAcolor &color) {
    material_revision.markModified();
    uint matID = getMaterialIDFromLabel(material_label);
    if (materials.at(matID).color == color) {
        return;
    }
    materials[matID].color = color;
    markMaterialPrimitivesModified(matID, false);
}

void Context::setMaterialTexture(const std::string &material_label, const std::string &texture_file) {
    material_revision.markModified();
    uint matID = getMaterialIDFromLabel(material_label);
    // Add texture to context if it has a file
    if (!texture_file.empty()) {
        addTexture(texture_file.c_str());
    }
    if (materials.at(matID).texture_file == texture_file) {
        return;
    }
    materials[matID].texture_file = texture_file;
    markMaterialPrimitivesModified(matID, true);
}

void Context::setMaterialTextureColorOverride(const std::string &material_label, bool override) {
    material_revision.markModified();
    uint matID = getMaterialIDFromLabel(material_label);
    if (materials.at(matID).texture_color_overridden == override) {
        return;
    }
    materials[matID].texture_color_overridden = override;
    markMaterialPrimitivesModified(matID, false);
}

uint Context::getMaterialTwosidedFlag(const std::string &material_label) const {
    uint matID = getMaterialIDFromLabel(material_label);
    return materials.at(matID).twosided_flag;
}

void Context::setMaterialTwosidedFlag(const std::string &material_label, uint twosided_flag) {
    material_revision.markModified();
    uint matID = getMaterialIDFromLabel(material_label);
    materials[matID].twosided_flag = twosided_flag;
}

namespace {
    //! Raise an error for a material label that belongs to Helios (automatic, copied and default materials), whose normal map is set through the primitives that use it
    void rejectReservedMaterialLabel(const std::string &material_label, const std::string &caller) {
        if (material_label.rfind("__", 0) == 0) {
            helios_runtime_error("ERROR (Context::" + caller + "): Material '" + material_label +
                                 "' is created and shared by Helios for every primitive with the same appearance, so editing it would also change primitives created later. Use Context::setPrimitiveNormalMap() or "
                                 "Context::setPrimitiveBumpMap() on the primitives, or give them a named material (Context::addMaterial()).");
        }
    }
} // namespace

void Context::setMaterialNormalMap(const std::string &material_label, const std::string &normal_map_file, float strength, bool flip_green) {
    rejectReservedMaterialLabel(material_label, "setMaterialNormalMap");
    setMaterialNormalMap_internal(material_label, NORMAL_MAP_TANGENT_SPACE, normal_map_file, strength, flip_green);
}

void Context::setMaterialBumpMap(const std::string &material_label, const std::string &bump_map_file, float strength) {
    rejectReservedMaterialLabel(material_label, "setMaterialBumpMap");
    setMaterialNormalMap_internal(material_label, NORMAL_MAP_BUMP, bump_map_file, strength, false);
}

void Context::setMaterialNormalMap_internal(const std::string &material_label, NormalMapKind kind, const std::string &map_file, float strength, bool flip_green) {
    const std::string caller = kind == NORMAL_MAP_BUMP ? "setMaterialBumpMap" : "setMaterialNormalMap";
    const uint materialID = getMaterialIDFromLabel(material_label);
    Material &material = materials.at(materialID);
    if (material.normal_map_kind != NORMAL_MAP_NONE && material.normal_map_kind != kind) {
        helios_runtime_error("ERROR (Context::" + caller + "): Material '" + material_label + "' already has the " + (material.normal_map_kind == NORMAL_MAP_BUMP ? "bump" : "normal") + " map '" + material.normal_map_file +
                             "'. A material can have a normal map or a bump map, not both; call Context::clearMaterialNormalMap() first.");
    }
    checkNormalMapStrength(strength, caller);
    (void) getNormalMapTexels(map_file, kind, strength, flip_green);
    if (material.reference_count > 0) {
        for (const auto &[UUID, primitive]: primitives) {
            if (primitive->materialID == materialID) {
                validateNormalMapFrame(primitive, caller, map_file);
            }
        }
    }
    material.normal_map_file = map_file;
    material.normal_map_kind = kind;
    material.normal_map_strength = strength;
    material.normal_map_flip_green = flip_green;
    material_revision.markModified();
    markMaterialPrimitivesModified(materialID, false);
    pruneNormalMapCache();
}

void Context::setMaterialNormalMapStrength(const std::string &material_label, float strength) {
    rejectReservedMaterialLabel(material_label, "setMaterialNormalMapStrength");
    const uint materialID = getMaterialIDFromLabel(material_label);
    Material &material = materials.at(materialID);
    if (material.normal_map_kind == NORMAL_MAP_NONE) {
        helios_runtime_error("ERROR (Context::setMaterialNormalMapStrength): Material '" + material_label +
                             "' has no normal or bump map whose strength could be set. Give it one with Context::setMaterialNormalMap() or Context::setMaterialBumpMap().");
    }
    checkNormalMapStrength(strength, "setMaterialNormalMapStrength");
    (void) getNormalMapTexels(material.normal_map_file, material.normal_map_kind, strength, material.normal_map_flip_green);
    material.normal_map_strength = strength;
    material_revision.markModified();
    markMaterialPrimitivesModified(materialID, false);
    pruneNormalMapCache();
}

void Context::clearMaterialNormalMap(const std::string &material_label) {
    rejectReservedMaterialLabel(material_label, "clearMaterialNormalMap");
    clearMaterialNormalMap_internal(material_label);
}

void Context::clearMaterialNormalMap_internal(const std::string &material_label) {
    const uint materialID = getMaterialIDFromLabel(material_label);
    Material &material = materials.at(materialID);
    if (material.normal_map_kind == NORMAL_MAP_NONE) {
        return;
    }
    material.normal_map_file.clear();
    material.normal_map_kind = NORMAL_MAP_NONE;
    material.normal_map_strength = 1.f;
    material.normal_map_flip_green = false;
    material_revision.markModified();
    markMaterialPrimitivesModified(materialID, false);
    pruneNormalMapCache();
}

std::string Context::getMaterialNormalMapFile(const std::string &material_label) const {
    return materials.at(getMaterialIDFromLabel(material_label)).normal_map_file;
}

NormalMapKind Context::getMaterialNormalMapKind(const std::string &material_label) const {
    return materials.at(getMaterialIDFromLabel(material_label)).normal_map_kind;
}

float Context::getMaterialNormalMapStrength(const std::string &material_label) const {
    return materials.at(getMaterialIDFromLabel(material_label)).normal_map_strength;
}

bool Context::isMaterialNormalMapGreenFlipped(const std::string &material_label) const {
    return materials.at(getMaterialIDFromLabel(material_label)).normal_map_flip_green;
}

std::shared_ptr<const NormalMapTexels> Context::getMaterialNormalMapTexels(uint materialID) const {
    const auto material = materials.find(materialID);
    if (material == materials.end()) {
        helios_runtime_error("ERROR (Context::getMaterialNormalMapTexels): Material ID " + std::to_string(materialID) + " does not exist.");
    }
    if (material->second.normal_map_kind == NORMAL_MAP_NONE) {
        return nullptr;
    }
    return getNormalMapTexels(material->second.normal_map_file, material->second.normal_map_kind, material->second.normal_map_strength, material->second.normal_map_flip_green);
}

std::shared_ptr<const NormalMapTexels> Context::getNormalMapTexels(const std::string &file, NormalMapKind kind, float strength, bool flip_green) const {
    const auto key = std::make_tuple(file, uint8_t(kind), strength, flip_green);
    std::lock_guard<std::mutex> lock(normal_map_cache_mutex);
    const auto cached = normal_map_cache.find(key);
    if (cached != normal_map_cache.end()) {
        return cached->second;
    }
    auto texels = std::make_shared<const NormalMapTexels>(decodeNormalMapImage(file, kind, strength, flip_green));
    normal_map_cache.emplace(key, texels);
    return texels;
}

void Context::clearNormalMapCache() {
    std::lock_guard<std::mutex> lock(normal_map_cache_mutex);
    normal_map_cache.clear();
}

void Context::pruneNormalMapCache() {
    // A map that no material names and that nobody else holds would otherwise stay decoded for the Context's lifetime, e.g. every strength tried while tuning one
    std::set<std::tuple<std::string, uint8_t, float, bool>> in_use;
    for (const auto &[ID, material]: materials) {
        if (material.normal_map_kind != NORMAL_MAP_NONE) {
            in_use.emplace(material.normal_map_file, uint8_t(material.normal_map_kind), material.normal_map_strength, material.normal_map_flip_green);
        }
    }
    std::lock_guard<std::mutex> lock(normal_map_cache_mutex);
    for (auto it = normal_map_cache.begin(); it != normal_map_cache.end();) {
        if (it->second.use_count() == 1 && in_use.count(it->first) == 0) {
            it = normal_map_cache.erase(it);
        } else {
            ++it;
        }
    }
}

void Context::copyMaterialData(const std::string &source_label, const std::string &destination_label) {
    const uint source = getMaterialIDFromLabel(source_label);
    const uint destination = getMaterialIDFromLabel(destination_label);
    if (source == destination) {
        return;
    }
    materials.at(destination).material_data = materials.at(source).material_data;
    material_revision.markModified();
}

bool Context::doMaterialsHaveSameData(const std::string &material_label_1, const std::string &material_label_2) const {
    return materials.at(getMaterialIDFromLabel(material_label_1)).material_data == materials.at(getMaterialIDFromLabel(material_label_2)).material_data;
}

std::vector<uint> Context::getAllMaterialIDs() const {
    std::vector<uint> IDs;
    IDs.reserve(materials.size());
    for (const auto &material: materials) {
        IDs.push_back(material.first);
    }
    return IDs;
}

bool Context::isMaterialAutomatic(uint materialID) const {
    const auto material = materials.find(materialID);
    if (material == materials.end()) {
        helios_runtime_error("ERROR (Context::isMaterialAutomatic): Material ID " + std::to_string(materialID) + " does not exist.");
    }
    const std::string &label = material->second.label;
    return label == DEFAULT_MATERIAL_LABEL || label.rfind("__auto_", 0) == 0;
}

size_t Context::getPrimitiveDataLabelCount(const char *label) const {
    const auto count = primitive_data_label_counts.find(label);
    return count == primitive_data_label_counts.end() ? 0 : count->second;
}

uint Context::getPrimitiveTwosidedFlag(uint UUID, uint default_value) const {
    const uint materialID = getPrimitivePointer_private(UUID)->materialID;
    if (!isMaterialAutomatic(materialID)) {
        return materials.at(materialID).twosided_flag;
    }

    if (doesPrimitiveDataExist(UUID, "twosided_flag")) {
        uint flag;
        getPrimitiveData(UUID, "twosided_flag", flag);
        return flag;
    }

    return default_value;
}

void Context::assignMaterialToPrimitive(uint UUID, const std::string &material_label) {
    setPrimitiveMaterial(getPrimitivePointer_private(UUID), getMaterialIDFromLabel(material_label));
}

void Context::assignMaterialToPrimitive(const std::vector<uint> &UUIDs, const std::string &material_label) {
    uint materialID = getMaterialIDFromLabel(material_label);
    // Every primitive is checked before any is changed, so that an error leaves all of them as they were
    std::vector<Primitive *> primitives_to_assign;
    primitives_to_assign.reserve(UUIDs.size());
    const Material &material = materials.at(materialID);
    for (uint UUID: UUIDs) {
        Primitive *primitive = getPrimitivePointer_private(UUID);
        if (material.normal_map_kind != NORMAL_MAP_NONE) {
            validateNormalMapFrame(primitive, "assignMaterialToPrimitive", material.normal_map_file);
        }
        primitives_to_assign.push_back(primitive);
    }
    for (Primitive *primitive: primitives_to_assign) {
        setPrimitiveMaterial(primitive, materialID);
    }
}

void Context::assignMaterialToObject(uint ObjID, const std::string &material_label) {
    std::vector<uint> UUIDs = getObjectPrimitiveUUIDs(ObjID);
    assignMaterialToPrimitive(UUIDs, material_label);
}

void Context::assignMaterialToObject(const std::vector<uint> &ObjIDs, const std::string &material_label) {
    for (uint ObjID: ObjIDs) {
        assignMaterialToObject(ObjID, material_label);
    }
}

std::string Context::getPrimitiveMaterialLabel(uint UUID) const {
    Primitive *prim = getPrimitivePointer_private(UUID);
    uint materialID = prim->materialID;
    // Find the label for this material ID
    if (materials.find(materialID) != materials.end()) {
        return materials.at(materialID).label;
    }
    return DEFAULT_MATERIAL_LABEL;
}

std::vector<uint> Context::getPrimitivesUsingMaterial(const std::string &material_label) const {
    uint materialID = getMaterialIDFromLabel(material_label);
    std::vector<uint> result;
    for (const auto &pair: primitives) {
        if (pair.second->materialID == materialID) {
            result.push_back(pair.first);
        }
    }
    return result;
}

void Context::deleteMaterial(const std::string &material_label) {
    material_revision.markModified();
    if (material_label == DEFAULT_MATERIAL_LABEL) {
        helios_runtime_error("ERROR (Context::deleteMaterial): Cannot delete the default material.");
    }

    auto it = material_label_to_id.find(material_label);
    if (it == material_label_to_id.end()) {
        helios_runtime_error("ERROR (Context::deleteMaterial): Material with label '" + material_label + "' does not exist.");
    }

    uint materialID = it->second;

    // Check if any primitives are using this material
    std::vector<uint> users = getPrimitivesUsingMaterial(material_label);
    if (!users.empty()) {
        std::cerr << "WARNING (Context::deleteMaterial): Material '" << material_label << "' is in use by " << users.size() << " primitives. They will be reassigned to the default material." << std::endl;
        // Reassign primitives to default material
        for (uint UUID: users) {
            setPrimitiveMaterial(getPrimitivePointer_private(UUID), 0); // Default material ID
        }
    }

    // Remove the material
    materials.erase(materialID);
    material_label_to_id.erase(material_label);
    materials_renamed_from_automatic.erase(materialID);
}

bool Context::doesMaterialDataExist(const std::string &material_label, const char *data_label) const {
    uint matID = getMaterialIDFromLabel(material_label);
    return materials.at(matID).doesMaterialDataExist(data_label);
}

HeliosDataType Context::getMaterialDataType(const std::string &material_label, const char *data_label) const {
    uint matID = getMaterialIDFromLabel(material_label);
    return materials.at(matID).getMaterialDataType(data_label);
}

void Context::clearMaterialData(const std::string &material_label, const char *data_label) {
    material_revision.markModified();
    uint matID = getMaterialIDFromLabel(material_label);
    materials[matID].clearMaterialData(data_label);
}

uint Context::getPrimitiveMaterialID(uint UUID) const {
    Primitive *prim = getPrimitivePointer_private(UUID);
    return prim->materialID;
}

void Context::getPrimitiveMaterialIDs(const std::vector<uint> &UUIDs, std::vector<uint> &materialIDs) const {
    for (uint UUID: UUIDs) {
        if (!doesPrimitiveExist(UUID)) {
            helios_runtime_error("ERROR (Context::getPrimitiveMaterialIDs): UUID of " + std::to_string(UUID) + " does not exist in the Context.");
        }
    }
    materialIDs.resize(UUIDs.size());
    const int count = static_cast<int>(UUIDs.size());
#ifdef USE_OPENMP
#pragma omp parallel for if (count > 10000)
#endif
    for (int i = 0; i < count; i++) {
        materialIDs[i] = primitives.at(UUIDs[i])->materialID;
    }
}

const Material &Context::getMaterial(uint materialID) const {
    if (materials.find(materialID) == materials.end()) {
        helios_runtime_error("ERROR (Context::getMaterial): Material ID " + std::to_string(materialID) + " does not exist.");
    }
    return materials.at(materialID);
}

uint Context::getMaterialCount() const {
    // Don't count the default material or auto-generated primitive materials
    uint count = 0;
    for (const auto &pair: material_label_to_id) {
        // Skip default and auto-generated materials
        if (pair.first != DEFAULT_MATERIAL_LABEL && pair.first.substr(0, 7) != "__auto_") {
            count++;
        }
    }
    return count;
}

void Context::printObjectInfo(uint ObjID) const {
    std::cout << "-------------------------------------------" << std::endl;
    std::cout << "Info for ObjID " << ObjID << std::endl;
    std::cout << "-------------------------------------------" << std::endl;

    ObjectType otype = getObjectType(ObjID);
    std::string ostype;
    if (otype == 0) {
        ostype = "OBJECT_TYPE_TILE";
    } else if (otype == 1) {
        ostype = "OBJECT_TYPE_SPHERE";
    } else if (otype == 2) {
        ostype = "OBJECT_TYPE_TUBE";
    } else if (otype == 3) {
        ostype = "OBJECT_TYPE_BOX";
    } else if (otype == 4) {
        ostype = "OBJECT_TYPE_DISK";
    } else if (otype == 5) {
        ostype = "OBJECT_TYPE_POLYMESH";
    } else if (otype == 6) {
        ostype = "OBJECT_TYPE_CONE";
    } else if (otype == 7) {
        ostype = "OBJECT_TYPE_ADAPTIVE_TILE";
    }

    std::cout << "Type: " << ostype << std::endl;
    std::cout << "Object Bounding Box Center: " << getObjectCenter(ObjID) << std::endl;
    std::cout << "One-sided Surface Area: " << getObjectArea(ObjID) << std::endl;

    std::cout << "Primitive Count: " << getObjectPrimitiveCount(ObjID) << std::endl;

    if (areObjectPrimitivesComplete(ObjID)) {
        std::cout << "Object Primitives Complete" << std::endl;
    } else {
        std::cout << "Object Primitives Incomplete" << std::endl;
    }

    std::cout << "Primitive UUIDs: " << std::endl;
    std::vector<uint> primitive_UUIDs = getObjectPrimitiveUUIDs(ObjID);
    for (uint i = 0; i < primitive_UUIDs.size(); i++) {
        if (i < 5) {
            PrimitiveType ptype = getPrimitiveType(primitive_UUIDs.at(i));
            std::string pstype;
            if (ptype == 0) {
                pstype = "PRIMITIVE_TYPE_PATCH";
            } else if (ptype == 1) {
                pstype = "PRIMITIVE_TYPE_TRIANGLE";
            }
            std::cout << "   " << primitive_UUIDs.at(i) << " (" << pstype << ")" << std::endl;
        } else {
            std::cout << "   ..." << std::endl;
            PrimitiveType ptype = getPrimitiveType(primitive_UUIDs.at(primitive_UUIDs.size() - 2));
            std::string pstype;
            if (ptype == 0) {
                pstype = "PRIMITIVE_TYPE_PATCH";
            } else if (ptype == 1) {
                pstype = "PRIMITIVE_TYPE_TRIANGLE";
            }
            std::cout << "   " << primitive_UUIDs.at(primitive_UUIDs.size() - 2) << " (" << pstype << ")" << std::endl;
            ptype = getPrimitiveType(primitive_UUIDs.at(primitive_UUIDs.size() - 1));
            if (ptype == 0) {
                pstype = "PRIMITIVE_TYPE_PATCH";
            } else if (ptype == 1) {
                pstype = "PRIMITIVE_TYPE_TRIANGLE";
            }
            std::cout << "   " << primitive_UUIDs.at(primitive_UUIDs.size() - 1) << " (" << pstype << ")" << std::endl;
            break;
        }
    }

    if (otype == OBJECT_TYPE_TILE) {
        std::cout << "Tile Center: " << getTileObjectCenter(ObjID) << std::endl;
        std::cout << "Tile Size: " << getTileObjectSize(ObjID) << std::endl;
        std::cout << "Tile Subdivision Count: " << getTileObjectSubdivisionCount(ObjID) << std::endl;
        std::cout << "Tile Normal: " << getTileObjectNormal(ObjID) << std::endl;

        std::cout << "Tile Texture UV: " << std::endl;
        std::vector<vec2> uv = getTileObjectTextureUV(ObjID);
        for (uint i = 0; i < uv.size(); i++) {
            std::cout << "   " << uv.at(i) << std::endl;
        }

        std::cout << "Tile Vertices: " << std::endl;
        std::vector<vec3> primitive_vertices = getTileObjectVertices(ObjID);
        for (uint i = 0; i < primitive_vertices.size(); i++) {
            std::cout << "   " << primitive_vertices.at(i) << std::endl;
        }
    } else if (otype == OBJECT_TYPE_ADAPTIVE_TILE) {
        const AdaptiveTileRefinement refinement = getAdaptiveTileObjectRefinement(ObjID);
        const vec2 size_range = getAdaptiveTileObjectSubpatchSizeRange(ObjID);

        std::cout << "Adaptive Tile Center: " << getAdaptiveTileObjectCenter(ObjID) << std::endl;
        std::cout << "Adaptive Tile Size: " << getAdaptiveTileObjectSize(ObjID) << std::endl;
        std::cout << "Adaptive Tile Refinement Target: " << refinement.target << std::endl;
        std::cout << "Adaptive Tile Requested Sub-patch Size Range: " << refinement.subpatch_size_min << " to " << refinement.subpatch_size_max << std::endl;
        std::cout << "Adaptive Tile Achieved Sub-patch Size Range: " << size_range.x << " to " << size_range.y << std::endl;
        std::cout << "Adaptive Tile Transition Exponent: " << refinement.transition_exponent << std::endl;
        std::cout << "Adaptive Tile Base Subdivision Count: " << getAdaptiveTileObjectBaseSubdivisionCount(ObjID) << std::endl;
        std::cout << "Adaptive Tile Maximum Refinement Level: " << getAdaptiveTileObjectMaxRefinementLevel(ObjID) << std::endl;
        std::cout << "Adaptive Tile Texture Repeat: " << getAdaptiveTileObjectTextureRepeat(ObjID) << std::endl;
        std::cout << "Adaptive Tile Normal: " << getAdaptiveTileObjectNormal(ObjID) << std::endl;

        std::cout << "Adaptive Tile Vertices: " << std::endl;
        std::vector<vec3> primitive_vertices = getAdaptiveTileObjectVertices(ObjID);
        for (uint i = 0; i < primitive_vertices.size(); i++) {
            std::cout << "   " << primitive_vertices.at(i) << std::endl;
        }
    } else if (otype == OBJECT_TYPE_SPHERE) {
        std::cout << "Sphere Center: " << getSphereObjectCenter(ObjID) << std::endl;
        std::cout << "Sphere Radius: " << getSphereObjectRadius(ObjID) << std::endl;
        std::cout << "Sphere Subdivision Count: " << getSphereObjectSubdivisionCount(ObjID) << std::endl;
    } else if (otype == OBJECT_TYPE_TUBE) {
        std::cout << "Tube Subdivision Count: " << getTubeObjectSubdivisionCount(ObjID) << std::endl;
        std::cout << "Tube Nodes: " << std::endl;
        std::vector<vec3> nodes = getTubeObjectNodes(ObjID);
        for (uint i = 0; i < nodes.size(); i++) {
            if (i < 10) {
                std::cout << "   " << nodes.at(i) << std::endl;
            } else {
                std::cout << "      ..." << std::endl;
                std::cout << "   " << nodes.at(nodes.size() - 2) << std::endl;
                std::cout << "   " << nodes.at(nodes.size() - 1) << std::endl;
                break;
            }
        }
        std::cout << "Tube Node Radii: " << std::endl;
        std::vector<float> noderadii = getTubeObjectNodeRadii(ObjID);
        for (uint i = 0; i < noderadii.size(); i++) {
            if (i < 10) {
                std::cout << "   " << noderadii.at(i) << std::endl;
            } else {
                std::cout << "      ..." << std::endl;
                std::cout << "   " << noderadii.at(noderadii.size() - 2) << std::endl;
                std::cout << "   " << noderadii.at(noderadii.size() - 1) << std::endl;
                break;
            }
        }
        std::cout << "Tube Node Colors: " << std::endl;
        std::vector<helios::RGBcolor> nodecolors = getTubeObjectNodeColors(ObjID);
        for (uint i = 0; i < nodecolors.size(); i++) {
            if (i < 10) {
                std::cout << "   " << nodecolors.at(i) << std::endl;
            } else {
                std::cout << "      ..." << std::endl;
                std::cout << "      " << nodecolors.at(nodecolors.size() - 2) << std::endl;
                std::cout << "      " << nodecolors.at(nodecolors.size() - 1) << std::endl;
                break;
            }
        }
    } else if (otype == OBJECT_TYPE_BOX) {
        std::cout << "Box Center: " << getBoxObjectCenter(ObjID) << std::endl;
        std::cout << "Box Size: " << getBoxObjectSize(ObjID) << std::endl;
        std::cout << "Box Subdivision Count: " << getBoxObjectSubdivisionCount(ObjID) << std::endl;
    } else if (otype == OBJECT_TYPE_DISK) {
        std::cout << "Disk Center: " << getDiskObjectCenter(ObjID) << std::endl;
        std::cout << "Disk Size: " << getDiskObjectSize(ObjID) << std::endl;
        std::cout << "Disk Subdivision Count: " << getDiskObjectSubdivisionCount(ObjID) << std::endl;

        // }else if(type == OBJECT_TYPE_POLYMESH){
        // nothing for now
    } else if (otype == OBJECT_TYPE_CONE) {
        std::cout << "Cone Length: " << getConeObjectLength(ObjID) << std::endl;
        std::cout << "Cone Axis Unit Vector: " << getConeObjectAxisUnitVector(ObjID) << std::endl;
        std::cout << "Cone Subdivision Count: " << getConeObjectSubdivisionCount(ObjID) << std::endl;
        std::cout << "Cone Nodes: " << std::endl;
        std::vector<vec3> nodes = getConeObjectNodes(ObjID);
        for (uint i = 0; i < nodes.size(); i++) {
            std::cout << "   " << nodes.at(i) << std::endl;
        }
        std::cout << "Cone Node Radii: " << std::endl;
        std::vector<float> noderadii = getConeObjectNodeRadii(ObjID);
        for (uint i = 0; i < noderadii.size(); i++) {
            std::cout << "   " << noderadii.at(i) << std::endl;
        }
    }


    float T[16];
    getObjectTransformationMatrix(ObjID, T);
    std::cout << "Transform: " << std::endl;
    std::cout << "   " << T[0] << "      " << T[1] << "      " << T[2] << "      " << T[3] << std::endl;
    std::cout << "   " << T[4] << "      " << T[5] << "      " << T[6] << "      " << T[7] << std::endl;
    std::cout << "   " << T[8] << "      " << T[9] << "      " << T[10] << "      " << T[11] << std::endl;
    std::cout << "   " << T[12] << "      " << T[13] << "      " << T[14] << "      " << T[15] << std::endl;

    std::cout << "Texture File: " << getObjectTextureFile(ObjID) << std::endl;

    std::cout << "Object Data: " << std::endl;
    // Primitive* pointer = getPrimitivePointer_private(ObjID);
    std::vector<std::string> pd = listObjectData(ObjID);
    for (uint i = 0; i < pd.size(); i++) {
        uint dsize = getObjectDataSize(ObjID, pd.at(i).c_str());
        HeliosDataType dtype = getObjectDataType(pd.at(i).c_str());
        std::string dstype;

        if (dtype == HELIOS_TYPE_INT) {
            dstype = "HELIOS_TYPE_INT";
        } else if (dtype == HELIOS_TYPE_UINT) {
            dstype = "HELIOS_TYPE_UINT";
        } else if (dtype == HELIOS_TYPE_FLOAT) {
            dstype = "HELIOS_TYPE_FLOAT";
        } else if (dtype == HELIOS_TYPE_DOUBLE) {
            dstype = "HELIOS_TYPE_DOUBLE";
        } else if (dtype == HELIOS_TYPE_VEC2) {
            dstype = "HELIOS_TYPE_VEC2";
        } else if (dtype == HELIOS_TYPE_VEC3) {
            dstype = "HELIOS_TYPE_VEC3";
        } else if (dtype == HELIOS_TYPE_VEC4) {
            dstype = "HELIOS_TYPE_VEC4";
        } else if (dtype == HELIOS_TYPE_INT2) {
            dstype = "HELIOS_TYPE_INT2";
        } else if (dtype == HELIOS_TYPE_INT3) {
            dstype = "HELIOS_TYPE_INT3";
        } else if (dtype == HELIOS_TYPE_INT4) {
            dstype = "HELIOS_TYPE_INT4";
        } else if (dtype == HELIOS_TYPE_STRING) {
            dstype = "HELIOS_TYPE_STRING";
        } else {
            assert(false);
        }


        std::cout << "   " << "[name: " << pd.at(i) << ", type: " << dstype << ", size: " << dsize << "]:" << std::endl;


        if (dtype == HELIOS_TYPE_INT) {
            std::vector<int> pdata;
            getObjectData(ObjID, pd.at(i).c_str(), pdata);
            for (uint j = 0; j < dsize; j++) {
                if (j < 10) {
                    std::cout << "      " << pdata.at(j) << std::endl;
                } else {
                    std::cout << "      ..." << std::endl;
                    std::cout << "      " << pdata.at(dsize - 2) << std::endl;
                    std::cout << "      " << pdata.at(dsize - 1) << std::endl;
                    break;
                }
            }
        } else if (dtype == HELIOS_TYPE_UINT) {
            std::vector<uint> pdata;
            getObjectData(ObjID, pd.at(i).c_str(), pdata);
            for (uint j = 0; j < dsize; j++) {
                if (j < 10) {
                    std::cout << "      " << pdata.at(j) << std::endl;
                } else {
                    std::cout << "      ..." << std::endl;
                    std::cout << "      " << pdata.at(dsize - 2) << std::endl;
                    std::cout << "      " << pdata.at(dsize - 1) << std::endl;
                    break;
                }
            }
        } else if (dtype == HELIOS_TYPE_FLOAT) {
            std::vector<float> pdata;
            getObjectData(ObjID, pd.at(i).c_str(), pdata);
            for (uint j = 0; j < dsize; j++) {
                if (j < 10) {
                    std::cout << "      " << pdata.at(j) << std::endl;
                } else {
                    std::cout << "      ..." << std::endl;
                    std::cout << "      " << pdata.at(dsize - 2) << std::endl;
                    std::cout << "      " << pdata.at(dsize - 1) << std::endl;
                    break;
                }
            }
        } else if (dtype == HELIOS_TYPE_DOUBLE) {
            std::vector<double> pdata;
            getObjectData(ObjID, pd.at(i).c_str(), pdata);
            for (uint j = 0; j < dsize; j++) {
                if (j < 10) {
                    std::cout << "      " << pdata.at(j) << std::endl;
                } else {
                    std::cout << "      ..." << std::endl;
                    std::cout << "      " << pdata.at(dsize - 2) << std::endl;
                    std::cout << "      " << pdata.at(dsize - 1) << std::endl;
                    break;
                }
            }
        } else if (dtype == HELIOS_TYPE_VEC2) {
            std::vector<vec2> pdata;
            getObjectData(ObjID, pd.at(i).c_str(), pdata);
            for (uint j = 0; j < dsize; j++) {
                if (j < 10) {
                    std::cout << "      " << pdata.at(j) << std::endl;
                } else {
                    std::cout << "      ..." << std::endl;
                    std::cout << "      " << pdata.at(dsize - 2) << std::endl;
                    std::cout << "      " << pdata.at(dsize - 1) << std::endl;
                    break;
                }
            }
        } else if (dtype == HELIOS_TYPE_VEC3) {
            std::vector<vec3> pdata;
            getObjectData(ObjID, pd.at(i).c_str(), pdata);
            for (uint j = 0; j < dsize; j++) {
                if (j < 10) {
                    std::cout << "      " << pdata.at(j) << std::endl;
                } else {
                    std::cout << "      ..." << std::endl;
                    std::cout << "      " << pdata.at(dsize - 2) << std::endl;
                    std::cout << "      " << pdata.at(dsize - 1) << std::endl;
                    break;
                }
            }
        } else if (dtype == HELIOS_TYPE_VEC4) {
            std::vector<vec4> pdata;
            getObjectData(ObjID, pd.at(i).c_str(), pdata);
            for (uint j = 0; j < dsize; j++) {
                if (j < 10) {
                    std::cout << "      " << pdata.at(j) << std::endl;
                } else {
                    std::cout << "      ..." << std::endl;
                    std::cout << "      " << pdata.at(dsize - 2) << std::endl;
                    std::cout << "      " << pdata.at(dsize - 1) << std::endl;
                    break;
                }
            }
        } else if (dtype == HELIOS_TYPE_INT2) {
            std::vector<int2> pdata;
            getObjectData(ObjID, pd.at(i).c_str(), pdata);
            for (uint j = 0; j < dsize; j++) {
                if (j < 10) {
                    std::cout << "      " << pdata.at(j) << std::endl;
                } else {
                    std::cout << "      ..." << std::endl;
                    std::cout << "      " << pdata.at(dsize - 2) << std::endl;
                    std::cout << "      " << pdata.at(dsize - 1) << std::endl;
                    break;
                }
            }
        } else if (dtype == HELIOS_TYPE_INT3) {
            std::vector<int3> pdata;
            getObjectData(ObjID, pd.at(i).c_str(), pdata);
            for (uint j = 0; j < dsize; j++) {
                if (j < 10) {
                    std::cout << "      " << pdata.at(j) << std::endl;
                } else {
                    std::cout << "      ..." << std::endl;
                    std::cout << "      " << pdata.at(dsize - 2) << std::endl;
                    std::cout << "      " << pdata.at(dsize - 1) << std::endl;
                    break;
                }
            }
        } else if (dtype == HELIOS_TYPE_INT4) {
            std::vector<int4> pdata;
            getObjectData(ObjID, pd.at(i).c_str(), pdata);
            for (uint j = 0; j < dsize; j++) {
                if (j < 10) {
                    std::cout << "      " << pdata.at(j) << std::endl;
                } else {
                    std::cout << "      ..." << std::endl;
                    break;
                }
            }
        } else if (dtype == HELIOS_TYPE_STRING) {
            std::vector<std::string> pdata;
            getObjectData(ObjID, pd.at(i).c_str(), pdata);
            for (uint j = 0; j < dsize; j++) {
                if (j < 10) {
                    std::cout << "      " << pdata.at(j) << std::endl;
                } else {
                    std::cout << "      ..." << std::endl;
                    break;
                }
            }
        } else {
            assert(false);
        }
    }
    std::cout << "-------------------------------------------" << std::endl;
}

CompoundObject *Context::getObjectPointer_private(uint ObjID) const {
#ifdef HELIOS_DEBUG
    if (objects.find(ObjID) == objects.end()) {
        helios_runtime_error("ERROR (Context::getObjectPointer): ObjectID of " + std::to_string(ObjID) + " does not exist in the Context.");
    }
#endif
    return objects.at(ObjID);
}

void Context::hideObject(uint ObjID) {
#ifdef HELIOS_DEBUG
    if (!doesObjectExist(ObjID)) {
        helios_runtime_error("ERROR (Context::hideObject): Object ID of " + std::to_string(ObjID) + " does not exist in the Context.");
    }
#endif
    objects.at(ObjID)->ishidden = true;
    for (uint UUID: objects.at(ObjID)->getPrimitiveUUIDs()) {
#ifdef HELIOS_DEBUG
        if (!doesPrimitiveExist(UUID)) {
            helios_runtime_error("ERROR (Context::hideObject): Primitive UUID of " + std::to_string(UUID) + " does not exist in the Context.");
        }
#endif
        primitives.at(UUID)->ishidden = true;
        primitives.at(UUID)->stampModification();
    }
    invalidateAllUUIDsCache(); // hidden primitives are not returned by getAllUUIDs()
}

void Context::hideObject(const std::vector<uint> &ObjIDs) {
    for (uint ObjID: ObjIDs) {
        hideObject(ObjID);
    }
}

void Context::showObject(uint ObjID) {
#ifdef HELIOS_DEBUG
    if (!doesObjectExist(ObjID)) {
        helios_runtime_error("ERROR (Context::showObject): Object ID of " + std::to_string(ObjID) + " does not exist in the Context.");
    }
#endif
    objects.at(ObjID)->ishidden = false;
    for (uint UUID: objects.at(ObjID)->getPrimitiveUUIDs()) {
#ifdef HELIOS_DEBUG
        if (!doesPrimitiveExist(UUID)) {
            helios_runtime_error("ERROR (Context::showObject): Primitive UUID of " + std::to_string(UUID) + " does not exist in the Context.");
        }
#endif
        primitives.at(UUID)->ishidden = false;
        primitives.at(UUID)->stampModification();
    }
    invalidateAllUUIDsCache(); // shown primitives are returned by getAllUUIDs() again
}

void Context::showObject(const std::vector<uint> &ObjIDs) {
    for (uint ObjID: ObjIDs) {
        showObject(ObjID);
    }
}

bool Context::isObjectHidden(uint ObjID) const {
    if (!doesObjectExist(ObjID)) {
        helios_runtime_error("ERROR (Context::isObjectHidden): Object ID of " + std::to_string(ObjID) + " does not exist in the Context.");
    }
    return objects.at(ObjID)->ishidden;
}

float Context::getObjectArea(uint ObjID) const {
    return getObjectPointer_private(ObjID)->getArea();
}

helios::vec3 Context::getObjectAverageNormal(uint ObjID) const {
#ifdef HELIOS_DEBUG
    if (objects.find(ObjID) == objects.end()) {
        helios_runtime_error("ERROR (Context::getObjectAverageNormal): ObjectID of " + std::to_string(ObjID) + " does not exist in the Context.");
    }
#endif

    const std::vector<uint> &UUIDs = objects.at(ObjID)->getPrimitiveUUIDs();

    vec3 norm_avg;
    for (uint UUID: UUIDs) {
        norm_avg += getPrimitiveNormal(UUID);
    }
    norm_avg.normalize();

    return norm_avg;
}

uint Context::getObjectPrimitiveCount(uint ObjID) const {
    return getObjectPointer_private(ObjID)->getPrimitiveCount();
}

helios::vec3 Context::getObjectCenter(uint ObjID) const {
    return getObjectPointer_private(ObjID)->getObjectCenter();
}

std::string Context::getObjectTextureFile(uint ObjID) const {
    return getObjectPointer_private(ObjID)->getTextureFile();
}

void Context::getObjectTransformationMatrix(uint ObjID, float (&T)[16]) const {
    getObjectPointer_private(ObjID)->getTransformationMatrix(T);
}

void Context::setObjectTransformationMatrix(uint ObjID, float (&T)[16]) const {
    getObjectPointer_private(ObjID)->setTransformationMatrix(T);
}

void Context::setObjectTransformationMatrix(const std::vector<uint> &ObjIDs, float (&T)[16]) const {
    for (uint ObjID: ObjIDs) {
        getObjectPointer_private(ObjID)->setTransformationMatrix(T);
    }
}

void Context::setObjectAverageNormal(uint ObjID, const vec3 &origin, const vec3 &new_normal) const {
#ifdef HELIOS_DEBUG
    if (!doesObjectExist(ObjID)) {
        helios_runtime_error("setObjectAverageNormal: invalid objectID");
    }
#endif

    // 1) Compute unit old & new normals
    vec3 oldN = normalize(getObjectAverageNormal(ObjID));
    vec3 newN = normalize(new_normal);

    // 2) Minimal‐angle axis & angle
    float d = std::clamp(oldN * newN, -1.f, 1.f);
    float angle = acosf(d);
    vec3 axis = cross(oldN, newN);
    if (axis.magnitude() < 1e-6f) {
        // pick any vector ⟂ oldN
        axis = (std::abs(oldN.x) < std::abs(oldN.z)) ? cross(oldN, {1, 0, 0}) : cross(oldN, {0, 0, 1});
    }
    axis = axis.normalize();

    // 3) Apply that minimal‐angle rotation to the compound (no pizza‐spin yet)
    //    NOTE: correct argument order is (objectID, angle, origin, axis)
    rotateObject(ObjID, angle, origin, axis);

    // 4) Fetch the updated transform and extract the world‐space “forward” (local +X)
    float M_mid[16];
    getObjectPointer_private(ObjID)->getTransformationMatrix(M_mid);

    // The local +X AXIS, not the point (1,0,0): a direction is carried by the rotation block alone. Using
    // helios::vecmult() here was wrong, because it multiplies by the full 4x4 with w=1 and so adds the
    // object's translation - which for an object far from the origin dominates the axis entirely and made
    // the twist below depend on where the object happened to sit rather than on how it was oriented.
    vec3 t1 = normalize(make_vec3(M_mid[0], M_mid[4], M_mid[8]));

    // 5) Compute desired forward = world‐X projected into the new plane
    vec3 worldX{1, 0, 0};
    vec3 targ = worldX - newN * (newN * worldX);
    targ = normalize(targ);

    // 6) Compute signed twist about newN that carries t1→targ
    float twist = atan2f(newN * cross(t1, targ), // dot(newN, t1×targ)
                         t1 * targ // dot(t1, targ)
    );

    // 7) Apply that compensating twist about the same origin
    rotateObject(ObjID, twist, origin, newN);
}

void Context::setObjectOrigin(uint ObjID, const vec3 &origin) const {
#ifdef HELIOS_DEBUG
    if (!doesObjectExist(ObjID)) {
        helios_runtime_error("ERROR (Context::setObjectOrigin): invalid objectID");
    }
#endif
    objects.at(ObjID)->object_origin = origin;
}

bool Context::objectHasTexture(uint ObjID) const {
    return getObjectPointer_private(ObjID)->hasTexture();
}

void Context::setObjectColor(uint ObjID, const RGBcolor &color) const {
    getObjectPointer_private(ObjID)->setColor(color);
}

void Context::setObjectColor(const std::vector<uint> &ObjIDs, const RGBcolor &color) const {
    for (const uint ObjID: ObjIDs) {
        getObjectPointer_private(ObjID)->setColor(color);
    }
}

void Context::setObjectColor(uint ObjID, const RGBAcolor &color) const {
    getObjectPointer_private(ObjID)->setColor(color);
}

void Context::setObjectColor(const std::vector<uint> &ObjIDs, const RGBAcolor &color) const {
    for (const uint ObjID: ObjIDs) {
        getObjectPointer_private(ObjID)->setColor(color);
    }
}

bool Context::doesObjectContainPrimitive(uint ObjID, uint UUID) const {
    return getObjectPointer_private(ObjID)->doesObjectContainPrimitive(UUID);
}

void Context::overrideObjectTextureColor(uint ObjID) const {
    getObjectPointer_private(ObjID)->overrideTextureColor();
}

void Context::overrideObjectTextureColor(const std::vector<uint> &ObjIDs) const {
    for (uint ObjID: ObjIDs) {
        getObjectPointer_private(ObjID)->overrideTextureColor();
    }
}

void Context::useObjectTextureColor(uint ObjID) const {
    getObjectPointer_private(ObjID)->useTextureColor();
}

void Context::useObjectTextureColor(const std::vector<uint> &ObjIDs) {
    for (uint ObjID: ObjIDs) {
        getObjectPointer_private(ObjID)->useTextureColor();
    }
}

void Context::getObjectBoundingBox(uint ObjID, vec3 &min_corner, vec3 &max_corner) const {
    const std::vector ObjIDs{ObjID};
    getObjectBoundingBox(ObjIDs, min_corner, max_corner);
}

void Context::getObjectBoundingBox(const std::vector<uint> &ObjIDs, vec3 &min_corner, vec3 &max_corner) const {
    bool seeded = false;
    for (uint ObjID: ObjIDs) {
        if (objects.find(ObjID) == objects.end()) {
            helios_runtime_error("ERROR (Context::getObjectBoundingBox): ObjectID of " + std::to_string(ObjID) + " does not exist in the Context.");
        }

        const std::vector<uint> &UUIDs = objects.at(ObjID)->getPrimitiveUUIDs();

        for (const uint UUID: UUIDs) {
            const std::vector<vec3> &vertices = getPrimitiveVertices(UUID);

            if (vertices.empty()) {
                continue;
            }

            // Seed the box from the first vertex encountered anywhere in the set, then fall
            // through so that vertex's siblings are still compared against it. Seeding must not
            // skip the rest of its own primitive: doing so left a single-primitive object
            // reporting min == max == its first vertex.
            if (!seeded) {
                min_corner = vertices.front();
                max_corner = min_corner;
                seeded = true;
            }

            for (const vec3 &vert: vertices) {
                if (vert.x < min_corner.x) {
                    min_corner.x = vert.x;
                }
                if (vert.y < min_corner.y) {
                    min_corner.y = vert.y;
                }
                if (vert.z < min_corner.z) {
                    min_corner.z = vert.z;
                }
                if (vert.x > max_corner.x) {
                    max_corner.x = vert.x;
                }
                if (vert.y > max_corner.y) {
                    max_corner.y = vert.y;
                }
                if (vert.z > max_corner.z) {
                    max_corner.z = vert.z;
                }
            }
        }
    }

    if (!seeded) {
        helios_runtime_error("ERROR (Context::getObjectBoundingBox): None of the given objects contain any primitives, so a bounding box is undefined.");
    }
}

namespace {
    //! Look up an object by ID and confirm it is of the expected type before casting to that type
    /**
     * Both checks are made in every build type. They used to be made only in Debug builds, so a Release build given the ID of an object of another type went on to dereference the null result of a failed
     * dynamic_cast. The lookup is made once and its result reused, so the checks add no hash lookup to the one the cast already needed.
     *
     * \param[in] objects Objects of the Context, keyed by object ID.
     * \param[in] ObjID ID of the object.
     * \param[in] expected_type Type the object must have.
     * \param[in] method_name Name of the Context method to report in an error message.
     * \param[in] type_description Description of the expected type with its article (e.g. "a Tile Object"), for the error message.
     * \return Pointer to the object as its concrete type.
     */
    template<typename ObjectClass>
    ObjectClass *getTypedObjectPointer(const std::unordered_map<uint, CompoundObject *> &objects, uint ObjID, ObjectType expected_type, const char *method_name, const char *type_description) {
        const auto object_iterator = objects.find(ObjID);
        if (object_iterator == objects.end()) {
            helios_runtime_error("ERROR (Context::" + std::string(method_name) + "): ObjectID of " + std::to_string(ObjID) + " does not exist in the Context.");
        }
        if (object_iterator->second->getObjectType() != expected_type) {
            helios_runtime_error("ERROR (Context::" + std::string(method_name) + "): ObjectID of " + std::to_string(ObjID) + " is not " + std::string(type_description) + ".");
        }
        return dynamic_cast<ObjectClass *>(object_iterator->second);
    }
} // namespace

Tile *Context::getTileObjectPointer_private(uint ObjID) const {
    return getTypedObjectPointer<Tile>(objects, ObjID, OBJECT_TYPE_TILE, "getTileObjectPointer", "a Tile Object");
}

AdaptiveTile *Context::getAdaptiveTileObjectPointer_private(uint ObjID) const {
    return getTypedObjectPointer<AdaptiveTile>(objects, ObjID, OBJECT_TYPE_ADAPTIVE_TILE, "getAdaptiveTileObjectPointer", "an Adaptive Tile Object");
}

Sphere *Context::getSphereObjectPointer_private(uint ObjID) const {
    return getTypedObjectPointer<Sphere>(objects, ObjID, OBJECT_TYPE_SPHERE, "getSphereObjectPointer", "a Sphere Object");
}

Tube *Context::getTubeObjectPointer_private(uint ObjID) const {
    return getTypedObjectPointer<Tube>(objects, ObjID, OBJECT_TYPE_TUBE, "getTubeObjectPointer", "a Tube Object");
}

Box *Context::getBoxObjectPointer_private(uint ObjID) const {
    return getTypedObjectPointer<Box>(objects, ObjID, OBJECT_TYPE_BOX, "getBoxObjectPointer", "a Box Object");
}

Disk *Context::getDiskObjectPointer_private(uint ObjID) const {
    return getTypedObjectPointer<Disk>(objects, ObjID, OBJECT_TYPE_DISK, "getDiskObjectPointer", "a Disk Object");
}

Polymesh *Context::getPolymeshObjectPointer_private(uint ObjID) const {
    return getTypedObjectPointer<Polymesh>(objects, ObjID, OBJECT_TYPE_POLYMESH, "getPolymeshObjectPointer", "a Polymesh Object");
}

Cone *Context::getConeObjectPointer_private(uint ObjID) const {
    return getTypedObjectPointer<Cone>(objects, ObjID, OBJECT_TYPE_CONE, "getConeObjectPointer", "a Cone Object");
}

helios::vec3 Context::getTileObjectCenter(uint ObjID) const {
    return getTileObjectPointer_private(ObjID)->getCenter();
}

helios::vec2 Context::getTileObjectSize(uint ObjID) const {
    return getTileObjectPointer_private(ObjID)->getSize();
}

helios::int2 Context::getTileObjectSubdivisionCount(uint ObjID) const {
    return getTileObjectPointer_private(ObjID)->getSubdivisionCount();
}

helios::int2 Context::getTileObjectTextureRepeat(uint ObjID) const {
    return getTileObjectPointer_private(ObjID)->getTextureRepeat();
}

helios::int2 Context::getTileObjectEffectiveTextureRepeat(uint ObjID) const {
    return getTileObjectPointer_private(ObjID)->getEffectiveTextureRepeat();
}

helios::vec3 Context::getTileObjectNormal(uint ObjID) const {
    return getTileObjectPointer_private(ObjID)->getNormal();
}

std::vector<helios::vec2> Context::getTileObjectTextureUV(uint ObjID) const {
    return getTileObjectPointer_private(ObjID)->getTextureUV();
}

std::vector<helios::vec3> Context::getTileObjectVertices(uint ObjID) const {
    return getTileObjectPointer_private(ObjID)->getVertices();
}

helios::vec3 Context::getAdaptiveTileObjectCenter(uint ObjID) const {
    return getAdaptiveTileObjectPointer_private(ObjID)->getCenter();
}

helios::vec2 Context::getAdaptiveTileObjectSize(uint ObjID) const {
    return getAdaptiveTileObjectPointer_private(ObjID)->getSize();
}

helios::vec3 Context::getAdaptiveTileObjectNormal(uint ObjID) const {
    return getAdaptiveTileObjectPointer_private(ObjID)->getNormal();
}

std::vector<helios::vec3> Context::getAdaptiveTileObjectVertices(uint ObjID) const {
    return getAdaptiveTileObjectPointer_private(ObjID)->getVertices();
}

AdaptiveTileRefinement Context::getAdaptiveTileObjectRefinement(uint ObjID) const {
    return getAdaptiveTileObjectPointer_private(ObjID)->getRefinement();
}

helios::int2 Context::getAdaptiveTileObjectBaseSubdivisionCount(uint ObjID) const {
    return getAdaptiveTileObjectPointer_private(ObjID)->getBaseSubdivisionCount();
}

uint Context::getAdaptiveTileObjectMaxRefinementLevel(uint ObjID) const {
    return getAdaptiveTileObjectPointer_private(ObjID)->getMaxRefinementLevel();
}

helios::vec2 Context::getAdaptiveTileObjectSubpatchSizeRange(uint ObjID) const {
    return getAdaptiveTileObjectPointer_private(ObjID)->getSubpatchSizeRange();
}

helios::int2 Context::getAdaptiveTileObjectTextureRepeat(uint ObjID) const {
    return getAdaptiveTileObjectPointer_private(ObjID)->getTextureRepeat();
}

helios::vec3 Context::getSphereObjectCenter(uint ObjID) const {
    return getSphereObjectPointer_private(ObjID)->getCenter();
}

helios::vec3 Context::getSphereObjectRadius(uint ObjID) const {
    return getSphereObjectPointer_private(ObjID)->getRadius();
}

uint Context::getSphereObjectSubdivisionCount(uint ObjID) const {
    return getSphereObjectPointer_private(ObjID)->getSubdivisionCount();
}

float Context::getSphereObjectVolume(uint ObjID) const {
    return getSphereObjectPointer_private(ObjID)->getVolume();
}

uint Context::getTubeObjectSubdivisionCount(uint ObjID) const {
    return getTubeObjectPointer_private(ObjID)->getSubdivisionCount();
}

std::vector<helios::vec3> Context::getTubeObjectNodes(uint ObjID) const {
    return getTubeObjectPointer_private(ObjID)->getNodes();
}

uint Context::getTubeObjectNodeCount(uint ObjID) const {
    return getTubeObjectPointer_private(ObjID)->getNodeCount();
}

std::vector<float> Context::getTubeObjectNodeRadii(uint ObjID) const {
    return getTubeObjectPointer_private(ObjID)->getNodeRadii();
}

std::vector<RGBcolor> Context::getTubeObjectNodeColors(uint ObjID) const {
    return getTubeObjectPointer_private(ObjID)->getNodeColors();
}

float Context::getTubeObjectVolume(uint ObjID) const {
    return getTubeObjectPointer_private(ObjID)->getVolume();
}

float Context::getTubeObjectSegmentVolume(uint ObjID, uint segment_index) const {
    return getTubeObjectPointer_private(ObjID)->getSegmentVolume(segment_index);
}

void Context::appendTubeSegment(uint ObjID, const helios::vec3 &node_position, float node_radius, const RGBcolor &node_color) {
    getTubeObjectPointer_private(ObjID)->appendTubeSegment(node_position, node_radius, node_color);
}

void Context::appendTubeSegment(uint ObjID, const helios::vec3 &node_position, float node_radius, const char *texturefile, const helios::vec2 &textureuv_ufrac) {
    getTubeObjectPointer_private(ObjID)->appendTubeSegment(node_position, node_radius, texturefile, textureuv_ufrac);
}

void Context::scaleTubeGirth(uint ObjID, float scale_factor) {
    getTubeObjectPointer_private(ObjID)->scaleTubeGirth(scale_factor);
}

void Context::setTubeRadii(uint ObjID, const std::vector<float> &node_radii) {
    getTubeObjectPointer_private(ObjID)->setTubeRadii(node_radii);
}

void Context::scaleTubeLength(uint ObjID, float scale_factor) {
    getTubeObjectPointer_private(ObjID)->scaleTubeLength(scale_factor);
}

void Context::pruneTubeNodes(uint ObjID, uint node_index) {
    getTubeObjectPointer_private(ObjID)->pruneTubeNodes(node_index);
}

uint Context::splitTubeObject(uint ObjID, uint node_index) {
    if (!doesObjectExist(ObjID)) {
        helios_runtime_error("ERROR (Context::splitTubeObject): ObjectID of " + std::to_string(ObjID) + " does not exist in the Context.");
    } else if (objects.at(ObjID)->getObjectType() != OBJECT_TYPE_TUBE) {
        helios_runtime_error("ERROR (Context::splitTubeObject): ObjectID of " + std::to_string(ObjID) + " is not a Tube object.");
    }

    Tube *tube = getTubeObjectPointer_private(ObjID);
    const uint node_count = tube->nodes.size();
    if (node_index < 2 || node_index >= node_count) {
        helios_runtime_error("ERROR (Context::splitTubeObject): Node index of " + std::to_string(node_index) + " is out of range for a tube with " + std::to_string(node_count) +
                             " nodes. It must be at least 2 and less than the node count so that each piece keeps at least one segment.");
    }

    // Partition the primitives into those of the segments that stay and those that move. UUIDs are stored in j-outer, i-inner order (see Tube::pruneTubeNodes()), and keeping that order within each
    // partition leaves both lists in the layout a tube with the reduced segment count expects.
    const uint original_segment_count = node_count - 1;
    const uint segments_to_keep = node_index - 1;
    std::vector<uint> kept_UUIDs;
    std::vector<uint> moved_UUIDs;
    kept_UUIDs.reserve(2 * segments_to_keep * tube->subdiv);
    moved_UUIDs.reserve(2 * (original_segment_count - segments_to_keep) * tube->subdiv);
    size_t ii = 0;
    for (uint j = 0; j < tube->subdiv; j++) {
        for (uint i = 0; i < original_segment_count; i++) {
            std::vector<uint> &destination = (i < segments_to_keep) ? kept_UUIDs : moved_UUIDs;
            destination.push_back(tube->UUIDs.at(ii));
            destination.push_back(tube->UUIDs.at(ii + 1));
            ii += 2;
        }
    }

    // The node, radius, color and ring vectors are in the object's local frame. The transformation matrix is copied to the new object below, so the moved ring stays where it is drawn.
    const size_t first_moved_node = node_index - 1;
    std::vector<vec3> upper_nodes(tube->nodes.begin() + first_moved_node, tube->nodes.end());
    std::vector<float> upper_radius(tube->radius.begin() + first_moved_node, tube->radius.end());
    std::vector<RGBcolor> upper_colors(tube->colors.begin() + first_moved_node, tube->colors.end());
    std::vector<std::vector<vec3>> upper_triangle_vertices(tube->triangle_vertices.begin() + first_moved_node, tube->triangle_vertices.end());

    const uint new_objID = currentObjectID;
    auto *tube_new = new Tube(new_objID, moved_UUIDs, upper_nodes, upper_radius, upper_colors, upper_triangle_vertices, tube->subdiv, tube->texturefile.c_str(), this);
    objects[new_objID] = tube_new;
    currentObjectID++;

    for (uint UUID: moved_UUIDs) {
        Primitive *primitive = getPrimitivePointer_private(UUID);
        primitive->setParentObjectID(new_objID);
        primitive->markDirty();
    }

    float T[16];
    tube->getTransformationMatrix(T);
    tube_new->setTransformationMatrix(T);
    tube_new->ishidden = tube->ishidden;
    copyObjectData(ObjID, new_objID);
    tube_new->object_origin = getObjectCenter(new_objID);

    tube->nodes.erase(tube->nodes.begin() + node_index, tube->nodes.end());
    tube->radius.erase(tube->radius.begin() + node_index, tube->radius.end());
    tube->colors.erase(tube->colors.begin() + node_index, tube->colors.end());
    tube->triangle_vertices.erase(tube->triangle_vertices.begin() + node_index, tube->triangle_vertices.end());
    tube->UUIDs = kept_UUIDs;

    return new_objID;
}

void Context::setTubeNodes(uint ObjID, const std::vector<helios::vec3> &node_xyz) {
    getTubeObjectPointer_private(ObjID)->setTubeNodes(node_xyz);
}

helios::vec3 Context::getBoxObjectCenter(uint ObjID) const {
    return getBoxObjectPointer_private(ObjID)->getCenter();
}

helios::vec3 Context::getBoxObjectSize(uint ObjID) const {
    return getBoxObjectPointer_private(ObjID)->getSize();
}

helios::int3 Context::getBoxObjectSubdivisionCount(uint ObjID) const {
    return getBoxObjectPointer_private(ObjID)->getSubdivisionCount();
}

float Context::getBoxObjectVolume(uint ObjID) const {
    return getBoxObjectPointer_private(ObjID)->getVolume();
}

helios::vec3 Context::getDiskObjectCenter(uint ObjID) const {
    return getDiskObjectPointer_private(ObjID)->getCenter();
}

helios::vec2 Context::getDiskObjectSize(uint ObjID) const {
    return getDiskObjectPointer_private(ObjID)->getSize();
}

uint Context::getDiskObjectSubdivisionCount(uint ObjID) const {
    return getDiskObjectPointer_private(ObjID)->getSubdivisionCount().x;
}

uint Context::getConeObjectSubdivisionCount(uint ObjID) const {
    return getConeObjectPointer_private(ObjID)->getSubdivisionCount();
}

std::vector<helios::vec3> Context::getConeObjectNodes(uint ObjID) const {
    return getConeObjectPointer_private(ObjID)->getNodeCoordinates();
}

std::vector<float> Context::getConeObjectNodeRadii(uint ObjID) const {
    return getConeObjectPointer_private(ObjID)->getNodeRadii();
}

helios::vec3 Context::getConeObjectNode(uint ObjID, int number) const {
    return getConeObjectPointer_private(ObjID)->getNodeCoordinate(number);
}

float Context::getConeObjectNodeRadius(uint ObjID, int number) const {
    return getConeObjectPointer_private(ObjID)->getNodeRadius(number);
}

helios::vec3 Context::getConeObjectAxisUnitVector(uint ObjID) const {
    return getConeObjectPointer_private(ObjID)->getAxisUnitVector();
}

float Context::getConeObjectLength(uint ObjID) const {
    return getConeObjectPointer_private(ObjID)->getLength();
}

float Context::getConeObjectVolume(uint ObjID) const {
    return getConeObjectPointer_private(ObjID)->getVolume();
}

bool Context::doesObjectHaveAnalyticVertexNormals(uint ObjID) const {
    return getObjectPointer_private(ObjID)->hasAnalyticVertexNormals();
}

std::vector<helios::vec3> Context::getObjectPrimitiveVertexNormals(uint ObjID, uint UUID) const {
    return getObjectPointer_private(ObjID)->getPrimitiveVertexNormals(UUID);
}

std::vector<std::vector<helios::vec3>> Context::getObjectPrimitiveVertexNormals(uint ObjID, const std::vector<uint> &UUIDs) const {
    return getObjectPointer_private(ObjID)->getPrimitiveVertexNormals(UUIDs);
}

bool Context::doesObjectHaveSharedVertexTopology(uint ObjID) const {
    return getObjectPointer_private(ObjID)->hasSharedVertexTopology();
}

size_t Context::getObjectSharedVertexCount(uint ObjID, helios::VertexWeldMode weld_mode) const {
    return getObjectPointer_private(ObjID)->getSharedVertexCount(weld_mode);
}

std::vector<int> Context::getObjectPrimitiveSharedVertexIndices(uint ObjID, uint UUID, helios::VertexWeldMode weld_mode) const {
    return getObjectPointer_private(ObjID)->getPrimitiveSharedVertexIndices(UUID, weld_mode);
}

std::vector<std::vector<int>> Context::getObjectPrimitiveSharedVertexIndices(uint ObjID, const std::vector<uint> &UUIDs, helios::VertexWeldMode weld_mode) const {
    return getObjectPointer_private(ObjID)->getPrimitiveSharedVertexIndices(UUIDs, weld_mode);
}

std::vector<int> Context::getPrimitiveSharedVertexIndices(uint UUID, helios::VertexWeldMode weld_mode) const {
    const uint parent_ObjID = getPrimitiveParentObjectID(UUID);
    if (parent_ObjID == 0 || !doesObjectExist(parent_ObjID)) {
        return {};
    }
    return getObjectPointer_private(parent_ObjID)->getPrimitiveSharedVertexIndices(UUID, weld_mode);
}

void Context::scaleConeObjectLength(uint ObjID, float scale_factor) {
    getConeObjectPointer_private(ObjID)->scaleLength(scale_factor);
}

void Context::scaleConeObjectGirth(uint ObjID, float scale_factor) {
    getConeObjectPointer_private(ObjID)->scaleGirth(scale_factor);
}

float Context::getPolymeshObjectVolume(uint ObjID) const {
    return getPolymeshObjectPointer_private(ObjID)->getVolume();
}

void Context::setPolymeshObjectTopology(uint ObjID, const std::vector<helios::vec3> &vertices, const std::vector<helios::int3> &faces, const std::vector<uint> &face_UUIDs,
                                        const std::vector<helios::vec3> &vertex_normals, const std::vector<helios::vec2> &vertex_uv, helios::VertexNormalSource normal_source) {
    for (uint UUID: face_UUIDs) {
        if (!doesPrimitiveExist(UUID)) {
            helios_runtime_error("ERROR (Context::setPolymeshObjectTopology): Primitive UUID " + std::to_string(UUID) + " does not exist in the Context. Every face must correspond to an existing primitive.");
        }
        if (getPrimitiveParentObjectID(UUID) != ObjID) {
            helios_runtime_error("ERROR (Context::setPolymeshObjectTopology): Primitive UUID " + std::to_string(UUID) + " does not belong to object " + std::to_string(ObjID) +
                                 ". Every face must correspond to a primitive that is a member of the object.");
        }
    }
    getPolymeshObjectPointer_private(ObjID)->setTopology(vertices, faces, face_UUIDs, vertex_normals, vertex_uv, normal_source);
}

void Context::replacePolymeshObjectPrimitives(uint ObjID, const std::vector<uint> &old_UUIDs, const std::vector<uint> &new_UUIDs, const std::vector<uint> &data_source_UUIDs) {
    if (!doesObjectExist(ObjID)) {
        helios_runtime_error("ERROR (Context::replacePolymeshObjectPrimitives): Object ID " + std::to_string(ObjID) + " does not exist in the Context.");
    }
    if (getObjectType(ObjID) != OBJECT_TYPE_POLYMESH) {
        helios_runtime_error("ERROR (Context::replacePolymeshObjectPrimitives): Object " + std::to_string(ObjID) + " is not a Polymesh object.");
    }
    if (data_source_UUIDs.size() != new_UUIDs.size()) {
        helios_runtime_error("ERROR (Context::replacePolymeshObjectPrimitives): " + std::to_string(new_UUIDs.size()) + " new primitives were given but " + std::to_string(data_source_UUIDs.size()) +
                             " data source primitives. Give one data source per new primitive.");
    }

    Polymesh *polymesh = getPolymeshObjectPointer_private(ObjID);
    const std::vector<uint> members = polymesh->getPrimitiveUUIDs();
    const std::unordered_set<uint> member_set(members.begin(), members.end());

    const std::unordered_set<uint> old_set(old_UUIDs.begin(), old_UUIDs.end());
    if (old_set.size() != old_UUIDs.size()) {
        helios_runtime_error("ERROR (Context::replacePolymeshObjectPrimitives): The primitives to remove from object " + std::to_string(ObjID) + " contain duplicates.");
    }
    for (uint UUID: old_UUIDs) {
        if (member_set.find(UUID) == member_set.end()) {
            helios_runtime_error("ERROR (Context::replacePolymeshObjectPrimitives): Primitive " + std::to_string(UUID) + " is not a member of object " + std::to_string(ObjID) + ", so it cannot be removed from it.");
        }
    }
    const std::unordered_set<uint> new_set(new_UUIDs.begin(), new_UUIDs.end());
    if (new_set.size() != new_UUIDs.size()) {
        helios_runtime_error("ERROR (Context::replacePolymeshObjectPrimitives): The primitives to add to object " + std::to_string(ObjID) + " contain duplicates.");
    }
    for (uint UUID: new_UUIDs) {
        if (!doesPrimitiveExist(UUID)) {
            helios_runtime_error("ERROR (Context::replacePolymeshObjectPrimitives): Primitive " + std::to_string(UUID) + " does not exist in the Context.");
        }
        if (getPrimitiveParentObjectID(UUID) != 0) {
            helios_runtime_error("ERROR (Context::replacePolymeshObjectPrimitives): Primitive " + std::to_string(UUID) + " already belongs to object " + std::to_string(getPrimitiveParentObjectID(UUID)) +
                                 ". Only primitives that belong to no object can be added.");
        }
    }
    for (uint UUID: data_source_UUIDs) {
        if (!doesPrimitiveExist(UUID)) {
            helios_runtime_error("ERROR (Context::replacePolymeshObjectPrimitives): Data source primitive " + std::to_string(UUID) + " does not exist in the Context.");
        }
    }
    if (members.size() - old_UUIDs.size() + new_UUIDs.size() == 0) {
        helios_runtime_error("ERROR (Context::replacePolymeshObjectPrimitives): Removing " + std::to_string(old_UUIDs.size()) + " primitives and adding none would leave object " + std::to_string(ObjID) +
                             " empty. Delete the object instead.");
    }

    // The data is copied while the old primitives, which are usually the sources, still exist.
    for (size_t k = 0; k < new_UUIDs.size(); k++) {
        if (!listPrimitiveData(data_source_UUIDs.at(k)).empty()) {
            copyPrimitiveData(data_source_UUIDs.at(k), new_UUIDs.at(k));
        }
    }

    // The face set refers to the primitives being removed, so it is cleared before anything else touches the membership.
    polymesh->setTopology({}, {}, {}, {}, {}, NORMAL_SOURCE_NONE);

    // The new members are added before the old ones are deleted, so the object is never momentarily empty, which would delete it.
    std::vector<uint> updated_members = members;
    updated_members.insert(updated_members.end(), new_UUIDs.begin(), new_UUIDs.end());
    polymesh->setPrimitiveUUIDs(updated_members);
    for (uint UUID: new_UUIDs) {
        getPrimitivePointer_private(UUID)->setParentObjectID(ObjID);
    }

    deletePrimitive(old_UUIDs);
}

size_t Context::getPolymeshObjectFaceIndexForPrimitive(uint ObjID, uint UUID) const {
    return getPolymeshObjectPointer_private(ObjID)->getFaceIndexForPrimitive(UUID);
}

uint Context::getPolymeshObjectPrimitiveUUIDForFace(uint ObjID, size_t face_index) const {
    return getPolymeshObjectPointer_private(ObjID)->getPrimitiveUUIDForFace(face_index);
}

std::vector<helios::vec3> Context::getPolymeshObjectVertices(uint ObjID) const {
    return getPolymeshObjectPointer_private(ObjID)->getVertices();
}

void Context::setPolymeshObjectVertices(uint ObjID, const std::vector<helios::vec3> &vertices) {
    getPolymeshObjectPointer_private(ObjID)->setVertices(vertices);
}

std::vector<helios::int3> Context::getPolymeshObjectFaces(uint ObjID) const {
    return getPolymeshObjectPointer_private(ObjID)->getFaces();
}

std::vector<helios::vec3> Context::getPolymeshObjectVertexNormals(uint ObjID) const {
    return getPolymeshObjectPointer_private(ObjID)->getVertexNormals();
}

std::vector<helios::vec2> Context::getPolymeshObjectVertexUV(uint ObjID) const {
    return getPolymeshObjectPointer_private(ObjID)->getVertexUV();
}

bool Context::doesPolymeshObjectHaveVertexNormals(uint ObjID) const {
    return getPolymeshObjectPointer_private(ObjID)->hasVertexNormals();
}

helios::VertexNormalSource Context::getPolymeshObjectVertexNormalSource(uint ObjID) const {
    return getPolymeshObjectPointer_private(ObjID)->getVertexNormalSource();
}

size_t Context::getPolymeshObjectVertexCount(uint ObjID) const {
    return getPolymeshObjectPointer_private(ObjID)->getVertexCount();
}

size_t Context::getPolymeshObjectFaceCount(uint ObjID) const {
    return getPolymeshObjectPointer_private(ObjID)->getFaceCount();
}

void Context::computePolymeshObjectVertexNormals(uint ObjID, float crease_angle_degrees) {
    getPolymeshObjectPointer_private(ObjID)->computeVertexNormals(crease_angle_degrees);
}

bool Context::isPolymeshObjectClosed(uint ObjID) const {
    return getPolymeshObjectPointer_private(ObjID)->isClosed();
}

std::vector<helios::int2> Context::getPolymeshObjectBoundaryEdges(uint ObjID) const {
    return getPolymeshObjectPointer_private(ObjID)->getBoundaryEdges();
}

std::vector<std::vector<size_t>> Context::getPolymeshObjectConnectedComponents(uint ObjID) const {
    return getPolymeshObjectPointer_private(ObjID)->getConnectedComponents();
}

float Context::getPolymeshObjectSurfaceArea(uint ObjID) const {
    return getPolymeshObjectPointer_private(ObjID)->getSurfaceArea();
}

void Context::reportAPIWarnings() const {
    api_warnings.report(std::cerr);
}
