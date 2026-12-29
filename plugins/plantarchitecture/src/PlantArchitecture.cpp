/** \file "PlantArchitecture.cpp" Primary source file for plant architecture plug-in.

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

#include "PlantArchitecture.h"
#include "CollisionDetection.h"
#include "PlantArchitectureInternal.h"

#include <cstdint>
#include <unordered_set>
#include <utility>

using namespace helios;

// Minimum thresholds for creating tube geometry to avoid malformed triangles
static const float MIN_TUBE_RADIUS_FOR_GEOMETRY = 1e-5f;

// A petiole's radius follows how far it has elongated, and a leaf is created at a small fraction of its size - a hundredth, in the library's plants - so
// with nothing under it a new leaf sat on a petiole a hundredth of its full radius, a few microns across. A petiole is never thinner than this fraction of
// its full radius; past it the radius follows the elongation as before and reaches the full radius at maturity.
static const float PETIOLE_MIN_RADIUS_FRACTION = 0.3f;

//! The fraction of its full radius a petiole has once it has elongated to the given fraction of its full length.
static float petioleRadiusFraction(float petiole_scale_factor_fraction) {
    return std::max(petiole_scale_factor_fraction, PETIOLE_MIN_RADIUS_FRACTION);
}
static const float MIN_TUBE_LENGTH_FOR_GEOMETRY = 1e-4f;

//! Give the closed surfaces of a fruit one-sided materials.
/**
 * A fruit is mostly a closed surface (a berry, an apple), but a material is two-sided by default, and a material's
 * two-sided flag takes precedence over "twosided_flag" primitive data. As two-sided primitives, the inner faces of a
 * closed surface see each other: the radiation model adds their exchange to the absorbed flux, and the energy balance
 * counts heat exchange on both faces. The object is split into connected parts (primitives sharing vertices, within a
 * tolerance, since each primitive's vertices come from its own transform), and the primitives of every part that is
 * closed (each edge shared by exactly two faces), consistently oriented and facing outward (positive enclosed volume)
 * are given a one-sided copy of their material, labelled "<material>_closed" (or "<fruit_material_name>_closed" for an
 * internal material, whose label starts with "__"), with a numeric suffix if a different material already has that
 * label. The copy of a named material takes its data too (such as reflectivity spectra), so the fruit's optical properties are unchanged. The copy of an automatic material
 * (Context::isMaterialAutomatic()) takes none: data on an automatic material is refused by the models that read it (it would apply to every primitive of the same
 * appearance), and copying it to a named material would turn it into accepted data. Open parts, such as a calyx, a stem or a flat pod, keep their two-sided material.
 */
static void makeClosedFruitSurfacesOneSided(helios::Context *context_ptr, uint objID, const std::string &fruit_material_name) {
    const std::vector<uint> UUIDs = context_ptr->getObjectPrimitiveUUIDs(objID);
    if (UUIDs.empty()) {
        return;
    }
    vec3 object_min, object_max;
    context_ptr->getObjectBoundingBox(objID, object_min, object_max);
    const float tolerance = std::max(1e-9f, 1e-4f * (object_max - object_min).magnitude());

    // Weld vertices within the tolerance; each face is its list of welded vertex indices.
    std::vector<vec3> welded;
    std::map<std::array<int64_t, 3>, std::vector<int>> vertex_cells;
    auto weld = [&](const vec3 &vertex) {
        const std::array<int64_t, 3> cell{int64_t(std::floor(vertex.x / tolerance)), int64_t(std::floor(vertex.y / tolerance)), int64_t(std::floor(vertex.z / tolerance))};
        for (int64_t dx = -1; dx <= 1; ++dx) {
            for (int64_t dy = -1; dy <= 1; ++dy) {
                for (int64_t dz = -1; dz <= 1; ++dz) {
                    auto it = vertex_cells.find({cell[0] + dx, cell[1] + dy, cell[2] + dz});
                    if (it == vertex_cells.end()) continue;
                    for (int index : it->second) {
                        if ((welded[index] - vertex).magnitude() <= tolerance) {
                            return index;
                        }
                    }
                }
            }
        }
        welded.push_back(vertex);
        vertex_cells[cell].push_back(int(welded.size()) - 1);
        return int(welded.size()) - 1;
    };
    std::vector<std::vector<int>> faces(UUIDs.size());
    for (size_t i = 0; i < UUIDs.size(); ++i) {
        for (const vec3 &vertex : context_ptr->getPrimitiveVertices(UUIDs[i])) {
            faces[i].push_back(weld(vertex));
        }
    }

    // Connected parts: faces sharing a vertex.
    std::vector<int> parent(faces.size());
    for (size_t i = 0; i < parent.size(); ++i) {
        parent[i] = int(i);
    }
    auto root = [&](int i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    std::map<int, int> face_of_vertex;
    for (size_t i = 0; i < faces.size(); ++i) {
        for (int vertex : faces[i]) {
            auto inserted = face_of_vertex.emplace(vertex, int(i));
            if (!inserted.second) {
                parent[root(int(i))] = root(inserted.first->second);
            }
        }
    }
    std::map<int, std::vector<int>> parts;
    for (size_t i = 0; i < faces.size(); ++i) {
        parts[root(int(i))].push_back(int(i));
    }

    for (const auto &part : parts) {
        // Each directed edge of a closed, consistently oriented surface appears once, and its reverse once.
        std::map<std::pair<int, int>, int> directed_edges;
        double volume = 0.0;
        for (int face : part.second) {
            const std::vector<int> &f = faces[face];
            for (size_t k = 0; k < f.size(); ++k) {
                directed_edges[{f[k], f[(k + 1) % f.size()]}]++;
            }
            for (size_t k = 1; k + 1 < f.size(); ++k) {
                volume += double(welded[f[0]] * cross(welded[f[k]], welded[f[k + 1]])) / 6.0;
            }
        }
        bool closed_and_oriented = true;
        for (const auto &edge : directed_edges) {
            auto reverse = directed_edges.find({edge.first.second, edge.first.first});
            if (edge.second != 1 || reverse == directed_edges.end() || reverse->second != 1) {
                closed_and_oriented = false;
                break;
            }
        }
        if (!closed_and_oriented || volume <= 0.0) {
            continue;
        }
        for (int face : part.second) {
            const uint UUID = UUIDs[face];
            const std::string material = context_ptr->getPrimitiveMaterialLabel(UUID);
            if (context_ptr->getMaterialTwosidedFlag(material) == 0) {
                continue;
            }
            // The one-sided copy: an existing material of the same appearance under the label, or a new one.
            const std::string base_label = ((material.substr(0, 2) == "__") ? fruit_material_name : material) + "_closed";
            const bool copies_data = !context_ptr->isMaterialAutomatic(context_ptr->getPrimitiveMaterialID(UUID));
            auto sameData = [&](const std::string &label) {
                return copies_data ? context_ptr->doMaterialsHaveSameData(label, material) : context_ptr->getMaterial(context_ptr->getMaterialIDFromLabel(label)).listMaterialData().empty();
            };
            auto sameAppearance = [&](const std::string &label) {
                return context_ptr->getMaterialTwosidedFlag(label) == 0 && context_ptr->getMaterialColor(label) == context_ptr->getMaterialColor(material) && context_ptr->getMaterialTexture(label) == context_ptr->getMaterialTexture(material) &&
                       context_ptr->isMaterialTextureColorOverridden(label) == context_ptr->isMaterialTextureColorOverridden(material) && context_ptr->getMaterialNormalMapKind(label) == context_ptr->getMaterialNormalMapKind(material) &&
                       context_ptr->getMaterialNormalMapFile(label) == context_ptr->getMaterialNormalMapFile(material) && context_ptr->getMaterialNormalMapStrength(label) == context_ptr->getMaterialNormalMapStrength(material) &&
                       context_ptr->isMaterialNormalMapGreenFlipped(label) == context_ptr->isMaterialNormalMapGreenFlipped(material) && sameData(label);
            };
            std::string closed_material = base_label;
            for (int suffix = 1; context_ptr->doesMaterialExist(closed_material) && !sameAppearance(closed_material); ++suffix) {
                closed_material = base_label + "_" + std::to_string(suffix);
            }
            if (!context_ptr->doesMaterialExist(closed_material)) {
                context_ptr->addMaterial(closed_material);
                context_ptr->setMaterialColor(closed_material, context_ptr->getMaterialColor(material));
                const std::string texture = context_ptr->getMaterialTexture(material);
                if (!texture.empty()) {
                    context_ptr->setMaterialTexture(closed_material, texture);
                }
                context_ptr->setMaterialTextureColorOverride(closed_material, context_ptr->isMaterialTextureColorOverridden(material));
                const NormalMapKind map_kind = context_ptr->getMaterialNormalMapKind(material);
                if (map_kind == NORMAL_MAP_TANGENT_SPACE) {
                    context_ptr->setMaterialNormalMap(closed_material, context_ptr->getMaterialNormalMapFile(material), context_ptr->getMaterialNormalMapStrength(material), context_ptr->isMaterialNormalMapGreenFlipped(material));
                } else if (map_kind == NORMAL_MAP_BUMP) {
                    context_ptr->setMaterialBumpMap(closed_material, context_ptr->getMaterialNormalMapFile(material), context_ptr->getMaterialNormalMapStrength(material));
                }
                context_ptr->setMaterialTwosidedFlag(closed_material, 0);
                // A named material's data (such as reflectivity and transmissivity spectra) go with it, so that the fruit's optical properties do not change
                if (copies_data) {
                    context_ptr->copyMaterialData(material, closed_material);
                }
            }
            context_ptr->assignMaterialToPrimitive(UUID, closed_material);
        }
    }
}

void PlantArchitecture::nameOrganMaterials(uint objID, const std::string &desired_base_name) {
    // An organ is created with automatic materials (one per color or texture), which Context::listMaterials() omits, so the user could not find them to edit.
    // Each is given a descriptive label. Organs of the same kind and appearance created later share the material named for the first one, so that an edit of
    // that material (Context::setMaterialColor() and so on) applies to them as well: the material named for each automatic label and base name is recorded and
    // assigned to them. An object may carry more than one automatic material - a leaf built from an upper and a lower texture has one per surface - and every
    // one is named.
    const std::vector<uint> UUIDs = context_ptr->getObjectPrimitiveUUIDs(objID);
    std::map<std::string, std::vector<uint>> primitives_of_automatic_material;
    for (uint UUID : UUIDs) {
        const std::string label = context_ptr->getPrimitiveMaterialLabel(UUID);
        if (label.substr(0, 7) == "__auto_") {
            primitives_of_automatic_material[label].push_back(UUID);
        }
    }

    for (const auto &[automatic_label, primitives] : primitives_of_automatic_material) {
        const auto key = std::make_pair(automatic_label, desired_base_name);
        auto named = organ_material_labels.find(key);
        if (named != organ_material_labels.end() && context_ptr->doesMaterialExist(named->second.label)) {
            context_ptr->assignMaterialToPrimitive(primitives, named->second.label);
            continue;
        }
        const uint automatic_ID = context_ptr->getPrimitiveMaterialID(primitives.front());
        const helios::Material &automatic = context_ptr->getMaterial(automatic_ID);

        // Organ colors are computed, so the same color can differ in its last bits, which gives a different automatic label. A material already named for this
        // kind of organ from an automatic material of the same texture and, to within rounding, the same color is the organ's material.
        const OrganMaterial *same_appearance = nullptr;
        for (const auto &[other_key, other] : organ_material_labels) {
            if (other_key.second != desired_base_name || !context_ptr->doesMaterialExist(other.label) || other.texture_file != automatic.texture_file || other.texture_color_overridden != automatic.texture_color_overridden ||
                other.normal_map_file != automatic.normal_map_file || other.normal_map_kind != automatic.normal_map_kind || other.normal_map_strength != automatic.normal_map_strength ||
                other.normal_map_flip_green != automatic.normal_map_flip_green) {
                continue;
            }
            if (std::fabs(other.color.r - automatic.color.r) < 1e-4f && std::fabs(other.color.g - automatic.color.g) < 1e-4f && std::fabs(other.color.b - automatic.color.b) < 1e-4f
                && std::fabs(other.color.a - automatic.color.a) < 1e-4f) {
                same_appearance = &other;
                break;
            }
        }
        if (same_appearance != nullptr) {
            const OrganMaterial record = *same_appearance;
            context_ptr->assignMaterialToPrimitive(primitives, record.label);
            organ_material_labels[key] = record;
            continue;
        }

        const OrganMaterial record{"", automatic.color, automatic.texture_file, automatic.texture_color_overridden, automatic.normal_map_file, automatic.normal_map_kind, automatic.normal_map_strength, automatic.normal_map_flip_green};
        std::string label = desired_base_name;
        for (int suffix = 1; context_ptr->doesMaterialExist(label); ++suffix) {
            label = desired_base_name + "_" + std::to_string(suffix);
        }
        if (automatic.reference_count == primitives.size()) {
            // Only this organ uses the automatic material, so it becomes the organ's material.
            context_ptr->renameMaterial(automatic_label, label);
        } else {
            // Other primitives (not necessarily of a plant) use it too: the organ gets a named copy, and theirs is left alone.
            if (!automatic.listMaterialData().empty()) {
                helios_runtime_error("ERROR (PlantArchitecture): the automatic material '" + automatic_label + "' of a new organ carries material data and is shared with other primitives, "
                                     "so it cannot be copied for the organ. Do not set material data on automatic materials.");
            }
            context_ptr->addMaterial(label);
            context_ptr->setMaterialColor(label, automatic.color);
            if (!automatic.texture_file.empty()) {
                context_ptr->setMaterialTexture(label, automatic.texture_file);
            }
            context_ptr->setMaterialTextureColorOverride(label, automatic.texture_color_overridden);
            context_ptr->setMaterialTwosidedFlag(label, automatic.twosided_flag);
            if (automatic.normal_map_kind == NORMAL_MAP_TANGENT_SPACE) {
                context_ptr->setMaterialNormalMap(label, automatic.normal_map_file, automatic.normal_map_strength, automatic.normal_map_flip_green);
            } else if (automatic.normal_map_kind == NORMAL_MAP_BUMP) {
                context_ptr->setMaterialBumpMap(label, automatic.normal_map_file, automatic.normal_map_strength);
            }
            context_ptr->assignMaterialToPrimitive(primitives, label);
        }
        organ_material_labels[key] = OrganMaterial{label, record.color, record.texture_file, record.texture_color_overridden, record.normal_map_file, record.normal_map_kind, record.normal_map_strength, record.normal_map_flip_green};
    }
}

void PlantArchitecture::nameOrganMaterials(const std::vector<uint> &objIDs, const std::string &desired_base_name) {
    for (uint objID : objIDs) {
        nameOrganMaterials(objID, desired_base_name);
    }
}

void PlantArchitecture::setLeafRenderingDefaults(uint objID) {
    // Material data read by the Visualizer's path tracer (see the Visualizer documentation). Only named materials are given data: automatic
    // materials are shared by every primitive of the same appearance, plant or not.
    std::set<std::string> labels;
    for (uint UUID : context_ptr->getObjectPrimitiveUUIDs(objID)) {
        labels.insert(context_ptr->getPrimitiveMaterialLabel(UUID));
    }
    for (const std::string &label : labels) {
        if (label.substr(0, 2) == "__") {
            continue;
        }
        if (!context_ptr->doesMaterialDataExist(label, "render_transmission")) {
            context_ptr->setMaterialData(label, "render_transmission", 0.4f);
        }
        if (!context_ptr->doesMaterialDataExist(label, "render_roughness")) {
            context_ptr->setMaterialData(label, "render_roughness", 0.4f);
        }
    }
}

static float clampOffset(int count_per_axis, float offset) {
    if (count_per_axis > 2) {
        float denom = 0.5f * float(count_per_axis) - 1.f;
        if (offset * denom > 1.f) {
            offset = 1.f / denom;
        }
    }
    return offset;
}

//! Point on a polyline nearest to a given point. A point beyond either end reports that end, so its offset from the
//! returned point carries the overhang.
static vec3 nearestPointOnPolyline(const std::vector<vec3> &line, const vec3 &point) {
    vec3 nearest = line.front();
    float best_distance = (point - nearest).magnitude();
    for (size_t i = 0; i + 1 < line.size(); i++) {
        const vec3 segment = line.at(i + 1) - line.at(i);
        const float segment_length_squared = segment * segment;
        float t = (segment_length_squared > 0.f) ? ((point - line.at(i)) * segment) / segment_length_squared : 0.f;
        t = std::clamp(t, 0.f, 1.f);
        const vec3 candidate = line.at(i) + t * segment;
        const float distance = (point - candidate).magnitude();
        if (distance < best_distance) {
            best_distance = distance;
            nearest = candidate;
        }
    }
    return nearest;
}

//! Maximum size of one leaflet of a compound leaf, before the phytomer's own scale fraction is applied.
/**
 * Two morphologies share this one rule. A simply pinnate leaf - the default, when intercalary_leaflet_scale is zero -
 * steps leaflet_scale once per slot out from the tip, so leaflet size falls monotonically. An interruptedly pinnate
 * leaf - tomato, potato, much of the Rosaceae - carries small intercalary leaflets between its major pairs, so the
 * odd-numbered pairs out from the tip are the major ones and step leaflet_scale once per MAJOR pair, while the
 * even-numbered pairs are intercalary and take intercalary_leaflet_scale of the major pair just distal to them.
 *
 * \param[in] ind_from_tip Signed leaflet index measured from the terminal leaflet, as used throughout Phytomer.
 * \param[in] leaflet_scale Multiplier stepped along the rachis; see LeafParameters::leaflet_scale.
 * \param[in] intercalary_leaflet_scale Relative size of the intercalary leaflets; zero gives a simply pinnate leaf.
 * \param[in] prototype_scale Size of the terminal leaflet.
 */
static float leafletSizeMax(float ind_from_tip, float leaflet_scale, float intercalary_leaflet_scale, float prototype_scale) {
    const float slot = std::fabs(ind_from_tip);
    if (slot == 0.f || leaflet_scale == 1.f) {
        return prototype_scale;
    }
    if (intercalary_leaflet_scale <= 0.f) {
        return powf(leaflet_scale, slot) * prototype_scale;
    }
    // Pairs counted out from the tip. ceil() so that a paripinnate leaf, whose slots are half-integral because it has
    // no terminal leaflet, numbers its pairs 1, 2, 3 just as an imparipinnate one does.
    const int pair_index = int(std::ceil(slot));
    const float size = powf(leaflet_scale, float((pair_index + 1) / 2)) * prototype_scale;
    const bool is_intercalary = (pair_index % 2 == 0);
    return is_intercalary ? intercalary_leaflet_scale * size : size;
}

float PlantArchitecture::interpolateTube(const std::vector<float> &P, const float frac) {
    assert(frac >= 0 && frac <= 1);
    assert(!P.empty());

    float dl = 1.f / float(P.size() - 1);

    float f = 0;
    for (int i = 0; i < P.size() - 1; i++) {
        float fplus = f + dl;

        if (fplus >= 1.f) {
            fplus = 1.f + 1e-3;
        }

        if (frac >= f && (frac <= fplus || std::abs(frac - fplus) < 0.0001)) {
            float V = P.at(i) + (frac - f) / (fplus - f) * (P.at(i + 1) - P.at(i));

            return V;
        }

        f = fplus;
    }

    return P.front();
}

vec3 PlantArchitecture::interpolateTube(const std::vector<vec3> &P, const float frac) {
    assert(frac >= 0 && frac <= 1);
    assert(!P.empty());

    float dl = 0.f;
    for (int i = 0; i < P.size() - 1; i++) {
        dl += (P.at(i + 1) - P.at(i)).magnitude();
    }

    float f = 0;
    for (int i = 0; i < P.size() - 1; i++) {
        float dseg = (P.at(i + 1) - P.at(i)).magnitude();

        float fplus = f + dseg / dl;

        if (fplus >= 1.f) {
            fplus = 1.f + 1e-3;
        }

        if (frac >= f && (frac <= fplus || fabs(frac - fplus) < 0.0001)) {
            vec3 V = P.at(i) + (frac - f) / (fplus - f) * (P.at(i + 1) - P.at(i));

            return V;
        }

        f = fplus;
    }

    return P.front();
}

PlantArchitecture::PlantArchitecture(helios::Context *context_ptr) : context_ptr(context_ptr) {
    generator = context_ptr->getRandomGenerator();


    // Initialize plant model registrations
    initializePlantModelRegistrations();

    output_object_data["age"] = false;
    output_object_data["rank"] = false;
    output_object_data["plantID"] = false;
    output_object_data["plant_name"] = false;
    output_object_data["plant_height"] = false;
    output_object_data["plant_type"] = false;
    output_object_data["phenology_stage"] = false;
    output_object_data["leafID"] = false;
    output_object_data["peduncleID"] = false;
    output_object_data["closedflowerID"] = false;
    output_object_data["openflowerID"] = false;
    output_object_data["fruitID"] = false;
    output_object_data["carbohydrate_concentration"] = false;
    output_object_data["leaf_texture_stage"] = false;
}

void PlantArchitecture::setProgressCallback(std::function<void(float, const std::string&)> callback) {
    progress_callback = std::move(callback);
}

void PlantArchitecture::setCancelFlag(volatile int *flag) {
    cancel_flag = flag;
}

PlantArchitecture::~PlantArchitecture() {
    // Clean up owned CollisionDetection instance
    if (collision_detection_ptr != nullptr && owns_collision_detection) {
        delete collision_detection_ptr;
        collision_detection_ptr = nullptr;
        owns_collision_detection = false;
    }
}

namespace {

    //! Read a PNG or JPEG image. A JPEG image has no transparency, so all of its pixels are opaque.
    std::vector<RGBAcolor> readImagePixels(const std::string &filename, uint &width, uint &height) {
        std::vector<RGBAcolor> pixels;
        if (getFileExtension(filename) == ".png" || getFileExtension(filename) == ".PNG") {
            readPNG(filename, width, height, pixels);
            return pixels;
        }
        std::vector<RGBcolor> opaque_pixels;
        readJPEG(filename, width, height, opaque_pixels);
        pixels.reserve(opaque_pixels.size());
        for (const RGBcolor &pixel: opaque_pixels) {
            pixels.push_back(make_RGBAcolor(pixel, 1.f));
        }
        return pixels;
    }

    float pixelLuminance(const RGBAcolor &pixel) {
        return 0.299f * pixel.r + 0.587f * pixel.g + 0.114f * pixel.b;
    }

    //! Random value in [0,1] at a point of the noise lattice. Computed directly rather than with a standard library distribution, so that a given seed gives the same patches on every platform.
    float noiseLatticeValue(int column, int row, uint seed) {
        uint hash = uint(column) * 73856093u ^ uint(row) * 19349663u ^ (seed + 1u) * 83492791u;
        hash ^= hash >> 13;
        hash *= 0x5bd1e995u;
        hash ^= hash >> 15;
        return float(hash & 0xffffu) / 65535.f;
    }

    //! Order in which the pixels of a leaf turn, from 0 for the first to 1 for the last: from the margin of the leaf inward, broken up by patches.
    std::vector<float> computeDefaultOnset(const std::vector<RGBAcolor> &pixels, uint width, uint height, float patchiness, uint noise_seed) {
        const int columns = int(width);
        const int rows = int(height);
        const float diagonal_step = std::sqrt(2.f);

        // Chamfer distance to the nearest transparent pixel, where the outside of the image counts as transparent so that an opaque image still has a margin
        std::vector<float> distance(pixels.size(), 0.f);
        for (size_t pixel = 0; pixel < pixels.size(); pixel++) {
            distance.at(pixel) = pixels.at(pixel).a >= 0.5f ? 1e9f : 0.f;
        }
        const auto distance_at = [&](int row, int column) -> float {
            if (row < 0 || row >= rows || column < 0 || column >= columns) {
                return 0.f;
            }
            return distance[size_t(row) * width + size_t(column)];
        };
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < columns; column++) {
                float &value = distance[size_t(row) * width + size_t(column)];
                value = std::min({value, distance_at(row - 1, column) + 1.f, distance_at(row, column - 1) + 1.f, distance_at(row - 1, column - 1) + diagonal_step, distance_at(row - 1, column + 1) + diagonal_step});
            }
        }
        float maximum_distance = 0.f;
        for (int row = rows - 1; row >= 0; row--) {
            for (int column = columns - 1; column >= 0; column--) {
                float &value = distance[size_t(row) * width + size_t(column)];
                value = std::min({value, distance_at(row + 1, column) + 1.f, distance_at(row, column + 1) + 1.f, distance_at(row + 1, column + 1) + diagonal_step, distance_at(row + 1, column - 1) + diagonal_step});
                maximum_distance = std::max(maximum_distance, value);
            }
        }

        // Smooth noise with patches of about an eighth of the leaf
        const float cell_size = std::max(1.f, float(std::max(width, height)) / 8.f);
        std::vector<float> onset(pixels.size(), 0.f);
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < columns; column++) {
                const float cell_x = float(column) / cell_size;
                const float cell_y = float(row) / cell_size;
                const int cell_column = int(std::floor(cell_x));
                const int cell_row = int(std::floor(cell_y));
                float fraction_x = cell_x - float(cell_column);
                float fraction_y = cell_y - float(cell_row);
                fraction_x = fraction_x * fraction_x * (3.f - 2.f * fraction_x);
                fraction_y = fraction_y * fraction_y * (3.f - 2.f * fraction_y);
                const float lower = (1.f - fraction_x) * noiseLatticeValue(cell_column, cell_row, noise_seed) + fraction_x * noiseLatticeValue(cell_column + 1, cell_row, noise_seed);
                const float upper = (1.f - fraction_x) * noiseLatticeValue(cell_column, cell_row + 1, noise_seed) + fraction_x * noiseLatticeValue(cell_column + 1, cell_row + 1, noise_seed);
                const float noise = (1.f - fraction_y) * lower + fraction_y * upper;
                const size_t pixel = size_t(row) * width + size_t(column);
                onset.at(pixel) = (1.f - patchiness) * distance.at(pixel) / maximum_distance + patchiness * noise;
            }
        }

        // Most of a thin leaf is close to its margin, so the values are spread evenly over the range. Otherwise most of the leaf would turn in a short part of its aging.
        constexpr int bin_count = 4096;
        std::vector<size_t> histogram(bin_count, 0);
        size_t opaque_count = 0;
        for (size_t pixel = 0; pixel < pixels.size(); pixel++) {
            if (pixels.at(pixel).a >= 0.5f) {
                histogram.at(std::min(bin_count - 1, int(onset.at(pixel) * float(bin_count)))) += 1;
                opaque_count++;
            }
        }
        std::vector<float> cumulative(bin_count, 0.f);
        size_t running_count = 0;
        for (int bin = 0; bin < bin_count; bin++) {
            running_count += histogram.at(bin);
            cumulative.at(bin) = float(running_count) / float(std::max(size_t(1), opaque_count));
        }
        for (float &value: onset) {
            value = cumulative.at(std::min(bin_count - 1, int(value * float(bin_count))));
        }
        return onset;
    }

} // namespace

std::vector<std::string> PlantArchitecture::generateLeafTextureStages(const std::string &leaf_texture, const std::string &output_directory, uint stage_count, const LeafTextureStageOptions &options) {
    const std::string prefix = "ERROR (PlantArchitecture::generateLeafTextureStages): ";
    if (stage_count < 2) {
        helios_runtime_error(prefix + "stage_count is " + std::to_string(stage_count) + ", but it must be at least 2, since the first stage is the leaf texture itself.");
    }
    if (output_directory.empty()) {
        helios_runtime_error(prefix + "output_directory is empty. Give the directory to write the images to.");
    }
    if (options.patchiness < 0.f || options.patchiness > 1.f) {
        helios_runtime_error(prefix + "patchiness is " + std::to_string(options.patchiness) + ", but it must be between 0 and 1.");
    }
    if (options.transition_width <= 0.f || options.transition_width > 1.f) {
        helios_runtime_error(prefix + "transition_width is " + std::to_string(options.transition_width) + ", but it must be greater than 0 and at most 1.");
    }
    if (options.senesced_textures.empty() && options.senescence_colors.empty()) {
        helios_runtime_error(prefix + "senescence_colors and senesced_textures are both empty, so there is nothing for the leaf to change into. Give at least one color or image.");
    }

    const std::string source_file = resolveTextureFile(leaf_texture);
    uint width = 0;
    uint height = 0;
    const std::vector<RGBAcolor> source_pixels = readImagePixels(source_file, width, height);
    const Texture source_texture(source_file.c_str());

    float luminance_sum = 0.f;
    size_t opaque_count = 0;
    for (const RGBAcolor &pixel: source_pixels) {
        if (pixel.a >= 0.5f) {
            luminance_sum += pixelLuminance(pixel);
            opaque_count++;
        }
    }
    if (opaque_count == 0) {
        helios_runtime_error(prefix + "The leaf texture '" + source_file + "' is fully transparent, so it has no leaf to age.");
    }
    const float mean_luminance = std::max(1e-3f, luminance_sum / float(opaque_count));

    // What each pixel changes into, in order
    std::vector<std::vector<RGBcolor>> targets;
    if (!options.senesced_textures.empty()) {
        for (const std::string &senesced_texture: options.senesced_textures) {
            const std::string senesced_file = resolveTextureFile(senesced_texture);
            uint senesced_width = 0;
            uint senesced_height = 0;
            const std::vector<RGBAcolor> senesced_pixels = readImagePixels(senesced_file, senesced_width, senesced_height);
            if (senesced_width != width || senesced_height != height) {
                helios_runtime_error(prefix + "The senesced texture '" + senesced_file + "' is " + std::to_string(senesced_width) + "x" + std::to_string(senesced_height) + ", but the leaf texture is " + std::to_string(width) + "x" + std::to_string(height) + ". Give it the same resolution.");
            }
            std::vector<RGBcolor> target;
            target.reserve(senesced_pixels.size());
            for (const RGBAcolor &pixel: senesced_pixels) {
                target.push_back(make_RGBcolor(pixel.r, pixel.g, pixel.b));
            }
            targets.push_back(std::move(target));
        }
    } else {
        for (const RGBcolor &color: options.senescence_colors) {
            // Scaling by the pixel's brightness relative to the leaf's keeps the veins and shading of the leaf in the new color
            std::vector<RGBcolor> target;
            target.reserve(source_pixels.size());
            for (const RGBAcolor &pixel: source_pixels) {
                const float brightness = pixelLuminance(pixel) / mean_luminance;
                target.push_back(make_RGBcolor(std::min(1.f, color.r * brightness), std::min(1.f, color.g * brightness), std::min(1.f, color.b * brightness)));
            }
            targets.push_back(std::move(target));
        }
    }

    std::vector<float> onset;
    if (!options.onset_map.empty()) {
        const std::string onset_file = resolveTextureFile(options.onset_map);
        uint onset_width = 0;
        uint onset_height = 0;
        const std::vector<RGBAcolor> onset_pixels = readImagePixels(onset_file, onset_width, onset_height);
        if (onset_width != width || onset_height != height) {
            helios_runtime_error(prefix + "The onset map '" + onset_file + "' is " + std::to_string(onset_width) + "x" + std::to_string(onset_height) + ", but the leaf texture is " + std::to_string(width) + "x" + std::to_string(height) + ". Give it the same resolution.");
        }
        onset.reserve(onset_pixels.size());
        for (const RGBAcolor &pixel: onset_pixels) {
            onset.push_back(std::clamp(pixelLuminance(pixel), 0.f, 1.f));
        }
    } else {
        onset = computeDefaultOnset(source_pixels, width, height, options.patchiness, options.noise_seed);
    }

    std::filesystem::create_directories(output_directory);

    std::vector<std::string> stage_files = {source_file};
    const std::string stem = std::filesystem::path(source_file).stem().string();
    const float target_count = float(targets.size());
    for (uint stage = 1; stage < stage_count; stage++) {
        const float progress = float(stage) / float(stage_count - 1);

        std::vector<RGBAcolor> stage_pixels = source_pixels;
        for (size_t pixel = 0; pixel < stage_pixels.size(); pixel++) {
            // Onsets are compressed by the width of the transition, so that the last pixels to turn have finished by the end of the aging
            const float pixel_start = onset.at(pixel) * (1.f - options.transition_width);
            const float transition = std::clamp((progress - pixel_start) / options.transition_width, 0.f, 1.f);
            const float position = transition * transition * (3.f - 2.f * transition) * target_count;
            const size_t segment = std::min(size_t(position), targets.size() - 1);
            const float fraction = position - float(segment);

            const RGBcolor from = segment == 0 ? make_RGBcolor(source_pixels.at(pixel).r, source_pixels.at(pixel).g, source_pixels.at(pixel).b) : targets.at(segment - 1).at(pixel);
            const RGBcolor &to = targets.at(segment).at(pixel);
            stage_pixels.at(pixel).r = (1.f - fraction) * from.r + fraction * to.r;
            stage_pixels.at(pixel).g = (1.f - fraction) * from.g + fraction * to.g;
            stage_pixels.at(pixel).b = (1.f - fraction) * from.b + fraction * to.b;
        }

        const std::string base_name = (std::filesystem::path(output_directory) / (stem + "_stage" + std::to_string(stage))).string();
        std::string stage_file;
        if (source_texture.hasTransparencyChannel()) {
            stage_file = base_name + ".png";
            writePNG(stage_file, width, height, stage_pixels);
        } else {
            // A PNG file would count as having a transparency channel, and so would not match
            stage_file = base_name + ".jpeg";
            // writeJPEG() takes its rows from the bottom of the image up, unlike readJPEG(), so they are reversed to keep the image the right way up
            std::vector<RGBcolor> opaque_pixels;
            opaque_pixels.reserve(stage_pixels.size());
            for (size_t row = height; row-- > 0;) {
                for (size_t column = 0; column < width; column++) {
                    const RGBAcolor &pixel = stage_pixels.at(row * width + column);
                    opaque_pixels.push_back(make_RGBcolor(pixel.r, pixel.g, pixel.b));
                }
            }
            writeJPEG(stage_file, width, height, opaque_pixels);
        }

        const Texture stage_texture(stage_file.c_str());
        if (stage_texture.hasTransparencyChannel() != source_texture.hasTransparencyChannel() || (source_texture.hasTransparencyChannel() && *stage_texture.getTransparencyData() != *source_texture.getTransparencyData())) {
            helios_runtime_error(prefix + "The image '" + stage_file + "' was written with different transparency than the leaf texture '" + source_file + "', so it could not be used with it.");
        }
        stage_files.push_back(stage_file);
    }

    return stage_files;
}

//! Resolved path of a texture or model file, or an empty string if it is not found. See PlantArchitecture::resolveTextureFile().
static std::string tryResolveTextureFile(const std::string &texture_file) {

    std::filesystem::path filepath(texture_file);

    // Absolute paths that exist are returned as-is
    if (filepath.is_absolute() && std::filesystem::exists(filepath)) {
        return texture_file;
    }

    // Try resolving as a general file path (handles already-resolved paths and paths relative to cwd)
    std::filesystem::path resolved_path = helios::tryResolveFilePath(texture_file);
    if (!resolved_path.empty()) {
        return resolved_path.string();
    }

    // Try resolving as a plugin asset path
    resolved_path = helios::tryResolvePluginAsset("plantarchitecture", texture_file);
    if (!resolved_path.empty()) {
        return resolved_path.string();
    }

    // If path doesn't have "assets/" prefix, try appropriate asset subdirectory based on file extension
    if (texture_file.find("assets/") != 0) {
        std::string filename = std::filesystem::path(texture_file).filename().string();
        std::string extension = std::filesystem::path(texture_file).extension().string();

        // Determine correct asset subdirectory based on file extension
        std::string subdirectory = (extension == ".obj" || extension == ".mtl") ? "assets/obj/" : "assets/textures/";
        std::string assets_path = subdirectory + filename;

        resolved_path = helios::tryResolvePluginAsset("plantarchitecture", assets_path);
        if (!resolved_path.empty()) {
            return resolved_path.string();
        }
    }

    return "";
}

std::string PlantArchitecture::resolveTextureFile(const std::string &texture_file) {
    // Empty path returns empty string
    if (texture_file.empty()) {
        return "";
    }
    const std::string resolved_file = tryResolveTextureFile(texture_file);
    if (resolved_file.empty()) {
        helios_runtime_error("ERROR (PlantArchitecture): Could not resolve asset file: " + texture_file + ". Tried: direct path, plugin asset path, and assets/ subdirectory prefix.");
    }
    return resolved_file;
}

//! Whether a class map has the resolution of a texture, and class 0 on exactly its transparent texels, as PlantArchitecture::recordSpectralClassMap() requires
static bool classMapFitsTexture(const std::string &class_map, const std::string &texture_file) {
    uint width, height;
    std::vector<uint16_t> classes;
    helios::readPNGSingleChannel(class_map, width, height, classes);
    const helios::Texture texture(texture_file.c_str());
    const helios::int2 resolution = texture.getImageResolution();
    if (resolution.x != int(width) || resolution.y != int(height)) {
        return false;
    }
    if (!texture.hasTransparencyChannel()) {
        return std::find(classes.begin(), classes.end(), 0) == classes.end();
    }
    const std::vector<std::vector<bool>> *opaque = texture.getTransparencyData();
    for (size_t texel = 0; texel < classes.size(); texel++) {
        if (opaque->at(texel / width).at(texel % width) == (classes.at(texel) == 0)) {
            return false;
        }
    }
    return true;
}

void PlantArchitecture::recordLibraryClassMaps() {
    library_class_maps.clear();
    for (const auto &[shoot_type_label, parameters]: shoot_types) {
        const LeafPrototype &prototype = parameters.phytomer_parameters.leaf.prototype;
        for (const auto &[compound_leaf_index, class_map]: prototype.leaf_class_map_file) {
            const auto texture = prototype.leaf_texture_file.find(compound_leaf_index);
            if (!class_map.empty() && texture != prototype.leaf_texture_file.end()) {
                library_class_maps[class_map] = texture->second;
            }
        }
        const PhytomerParameters::InternodeParameters &internode = parameters.phytomer_parameters.internode;
        if (!internode.image_class_map_file.empty()) {
            library_class_maps[internode.image_class_map_file] = internode.image_texture;
        }
    }
}

void PlantArchitecture::dropReplacedLibraryClassMaps(const std::string &shoot_type_label) {
    PhytomerParameters &parameters = shoot_types.at(shoot_type_label).phytomer_parameters;

    // A class map the user has set is not touched, so that a wrong one raises an error when it is used. An image that is not found is left for the build to report.
    const auto isReplaced = [&](const std::string &class_map, const std::string &texture_file) {
        const auto library_class_map = library_class_maps.find(class_map);
        if (library_class_map == library_class_maps.end() || texture_file == library_class_map->second) {
            return false;
        }
        const std::string texture = tryResolveTextureFile(texture_file);
        return !texture.empty() && !classMapFitsTexture(resolveTextureFile(class_map), texture);
    };
    const auto warn = [&](const std::string &organ, const std::string &class_map, const std::string &reason, const std::string &parameter) {
        if (printmessages) {
            std::cerr << "WARNING (PlantArchitecture): The " << organ << " class map " << class_map << " of the library model was made for " << library_class_maps.at(class_map) << " and does not fit shoot type \"" << shoot_type_label << "\", which " << reason
                      << ". It is dropped, so the " << organ << " has one spectrum. To give its parts their own spectra, set " << parameter << " to a class map made for the new image (see utilities/leaf_class_maps); to avoid this warning, clear it." << std::endl;
        }
    };

    LeafPrototype &prototype = parameters.leaf.prototype;
    bool has_leaf_class_map = false;
    for (auto &[compound_leaf_index, class_map]: prototype.leaf_class_map_file) {
        std::string reason;
        if (!prototype.leaf_texture_series.empty()) {
            if (library_class_maps.count(class_map) > 0) {
                reason = "has a texture series";
            }
        } else {
            // A single entry of either map is for every leaflet
            for (const auto &[texture_index, texture_file]: prototype.leaf_texture_file) {
                const bool worn_together = prototype.leaf_class_map_file.size() == 1 || prototype.leaf_texture_file.size() == 1 || texture_index == compound_leaf_index;
                if (worn_together && isReplaced(class_map, texture_file)) {
                    reason = "has the texture " + texture_file;
                    break;
                }
            }
        }
        if (!reason.empty()) {
            warn("leaf", class_map, reason, "LeafPrototype::leaf_class_map_file");
            class_map.clear(); // not erased, since a single entry that remained would be taken for every leaflet
        }
        has_leaf_class_map = has_leaf_class_map || !class_map.empty();
    }
    if (!has_leaf_class_map) {
        prototype.leaf_class_map_file.clear();
    }

    PhytomerParameters::InternodeParameters &internode = parameters.internode;
    if (!internode.image_texture.empty() && isReplaced(internode.image_class_map_file, internode.image_texture)) {
        warn("internode", internode.image_class_map_file, "has the texture " + internode.image_texture, "InternodeParameters::image_class_map_file");
        internode.image_class_map_file.clear();
    }
}

void PlantArchitecture::recordSpectralClassMap(helios::Context *context, const std::vector<uint> &UUIDs, const std::string &texture_file, const std::string &class_map_file, const std::string &organ, const std::string &remedy) {
    const std::string class_map = resolveTextureFile(class_map_file);

    // A class map is read once: this is called for every leaf and every internode created, and reading the image each time cost ten times the growth.
    struct ClassMapImage {
        int2 size;
        std::vector<uint16_t> classes;
    };
    static std::map<std::string, ClassMapImage> class_map_cache;
    auto cached = class_map_cache.find(class_map);
    if (cached == class_map_cache.end()) {
        uint map_width, map_height;
        ClassMapImage image;
        helios::readPNGSingleChannel(class_map, map_width, map_height, image.classes);
        image.size = make_int2(int(map_width), int(map_height));
        cached = class_map_cache.emplace(class_map, std::move(image)).first;
    }
    const int2 map_size = cached->second.size;
    const std::vector<uint16_t> &classes = cached->second.classes;

    std::vector<uint> textured_UUIDs;
    for (uint UUID: UUIDs) {
        const std::string &file = context->getPrimitiveTextureFile(UUID);
        if (file.empty() || (!texture_file.empty() && file != texture_file)) {
            continue;
        }
        textured_UUIDs.push_back(UUID);
    }
    if (textured_UUIDs.empty()) {
        return;
    }

    // Checked here, so that a class map not made for this texture is reported as such rather than when the spectral texture is assigned
    const std::string texture = context->getPrimitiveTextureFile(textured_UUIDs.front());
    const int2 texture_size = context->getPrimitiveTextureSize(textured_UUIDs.front());
    if (texture_size.x != map_size.x || texture_size.y != map_size.y) {
        helios_runtime_error("ERROR (PlantArchitecture): The " + organ + " class map " + class_map + " is " + std::to_string(map_size.x) + " x " + std::to_string(map_size.y) + " texels, but the " + organ + " texture " + texture + " is " +
                             std::to_string(texture_size.x) + " x " + std::to_string(texture_size.y) + "." + remedy);
    }
    const bool has_transparency = context->primitiveTextureHasTransparencyChannel(textured_UUIDs.front());
    if (has_transparency) {
        const std::vector<std::vector<bool>> *opaque = context->getPrimitiveTextureTransparencyData(textured_UUIDs.front());
        for (int row = 0; row < map_size.y; row++) {
            for (int column = 0; column < map_size.x; column++) {
                if (opaque->at(row).at(column) == (classes.at(size_t(row) * map_size.x + column) == 0)) {
                    helios_runtime_error("ERROR (PlantArchitecture): The " + organ + " class map " + class_map + " does not match the transparency of the " + organ + " texture " + texture + " (at column " + std::to_string(column) + ", row " +
                                         std::to_string(row) + "): class 0 must mark exactly its transparent texels." + remedy);
                }
            }
        }
    } else {
        for (size_t texel = 0; texel < classes.size(); texel++) {
            if (classes.at(texel) == 0) {
                helios_runtime_error("ERROR (PlantArchitecture): The " + organ + " class map " + class_map + " has a texel of class 0 (at column " + std::to_string(texel % map_size.x) + ", row " + std::to_string(texel / map_size.x) +
                                     "), but the " + organ + " texture " + texture + " has no transparency: every texel must have a class." + remedy);
            }
        }
    }

    for (uint UUID: textured_UUIDs) {
        if (context->doesPrimitiveDataExist(UUID, "spectral_class_map")) {
            continue;
        }
        if (context->getPrimitiveTextureFile(UUID) != texture) {
            helios_runtime_error("ERROR (PlantArchitecture): The " + organ + " class map " + class_map + " was made for the texture " + texture + ", but the " + organ + " is also mapped with " + context->getPrimitiveTextureFile(UUID) + "." + remedy);
        }
        // Every texel of a texture without transparency has a class, so every triangle covers one; only a triangle of a texture with
        // transparency can lie wholly on transparent texels, and the test (which clips every texel cell under the triangle) is costly on
        // the thousands of triangles of a tube.
        if (!has_transparency || helios::coversClassMap(classes, map_size, context->getPrimitiveTextureUV(UUID))) {
            context->setPrimitiveData(UUID, "spectral_class_map", class_map);
        }
    }
}

//! Record the fruit prototype's class map (InflorescenceParameters::fruit_class_map_file) on its textured triangles; every fruit copied from the prototype then carries it.
static void recordFruitClassMap(helios::Context *context, uint objID_fruit, const PhytomerParameters &params) {
    if (params.inflorescence.fruit_class_map_file.empty()) {
        return;
    }
    PlantArchitecture::recordSpectralClassMap(context, context->getObjectPrimitiveUUIDs(objID_fruit), "", params.inflorescence.fruit_class_map_file, "fruit",
                                              " A class map is made for one texture (see utilities/leaf_class_maps). If the fruit prototype or its texture was changed, clear InflorescenceParameters::fruit_class_map_file, or set it to a class map made for the new texture.");
}

LeafPrototype::LeafPrototype(std::minstd_rand0 *generator) : generator(generator) {
    leaf_aspect_ratio.initialize(1.f, generator);
    midrib_fold_fraction.initialize(0.f, generator);
    longitudinal_curvature.initialize(0.f, generator);
    // Defaults to the quartic the leaf prototype has always used, so a species that does not set it keeps its existing blade shape exactly.
    longitudinal_curvature_exponent.initialize(4.f, generator);
    lateral_curvature.initialize(0.f, generator);
    roll_fraction.initialize(0.f, generator);
    sweep_curvature.initialize(0.f, generator);
    petiole_roll.initialize(0.f, generator);
    wave_period.initialize(0.f, generator);
    wave_amplitude.initialize(0.f, generator);
    flexibility.initialize(0.f, generator);
    // Defaults to a blade of uniform stiffness, which is what the deflection assumed before this parameter existed.
    flexibility_taper.initialize(1.f, generator);
    // Defaults to no ageing at all: droop then follows from leaf size alone, as it did before these parameters existed.
    flexibility_aging.initialize(0.f, generator);
    flexibility_aging_max.initialize(4.f, generator);
    HELIOS_PUSH_IGNORE_DEPRECATED
    leaf_buckle_length.initialize(0.f, generator);
    leaf_buckle_angle.initialize(0.f, generator);
    HELIOS_POP_IGNORE_DEPRECATED
    subdivisions = 1;
    unique_prototypes = 1;
    leaf_offset = make_vec3(0, 0, 0);
    prototype_function = GenericLeafPrototype;
    build_petiolule = false;
    if (generator != nullptr) {
        sampleIdentifier();
    }
}

void LeafPrototype::validateTextureSeries(const std::string &shoot_type_label) const {
    if (leaf_texture_series.empty()) {
        if (!leaf_texture_stage_ages.empty()) {
            helios_runtime_error("ERROR (LeafPrototype::validateTextureSeries): The leaf prototype of shoot type '" + shoot_type_label + "' sets leaf_texture_stage_ages but not leaf_texture_series, so there are no images for the ages to apply to. Set leaf_texture_series.");
        }
        return;
    }

    const std::string prefix = "ERROR (LeafPrototype::validateTextureSeries): The leaf prototype of shoot type '" + shoot_type_label + "' sets leaf_texture_series, ";
    const size_t stage_count = leaf_texture_series.begin()->second.empty() ? 0 : leaf_texture_series.begin()->second.front().size();
    if (prototype_function != GenericLeafPrototype || !OBJ_model_file.empty()) {
        helios_runtime_error(prefix + "which is only available with the default prototype function and without an OBJ model, since a custom prototype or OBJ model chooses its own textures. Remove leaf_texture_series, or use the default prototype function.");
    }
    if (unique_prototypes == 0) {
        helios_runtime_error(prefix + "but unique_prototypes is 0. Variants are assigned to the unique prototypes, so set unique_prototypes to at least the number of variants.");
    }

    for (const auto &[compound_leaf_index, variants]: leaf_texture_series) {
        const std::string leaflet = "leaflet " + std::to_string(compound_leaf_index);
        if (variants.empty()) {
            helios_runtime_error(prefix + "but " + leaflet + " has no variants. Give it at least one image, or remove its entry.");
        }
        if (variants.size() > unique_prototypes) {
            helios_runtime_error(prefix + "but " + leaflet + " has " + std::to_string(variants.size()) + " variants and unique_prototypes is only " + std::to_string(unique_prototypes) + ", so some would never be used. Set unique_prototypes to at least the number of variants.");
        }
        for (const std::vector<std::string> &variant: variants) {
            if (variant.empty()) {
                helios_runtime_error(prefix + "but a variant of " + leaflet + " has no images. Give each variant one image.");
            }
            if (variant.size() != stage_count) {
                helios_runtime_error(prefix + "but a variant of " + leaflet + " has " + std::to_string(variant.size()) + " images and another has " + std::to_string(stage_count) + ". Give every variant the same number of images. An image can be listed by more than one variant.");
            }
        }
    }

    if (stage_count > 1 && leaf_texture_stage_ages.size() != stage_count) {
        helios_runtime_error(prefix + "with " + std::to_string(stage_count) + " images per variant, but leaf_texture_stage_ages has " + std::to_string(leaf_texture_stage_ages.size()) + " values. Give the age in days at which each image begins.");
    }
    if (stage_count == 1 && leaf_texture_stage_ages.size() > 1) {
        helios_runtime_error(prefix + "with one image per variant, but leaf_texture_stage_ages has " + std::to_string(leaf_texture_stage_ages.size()) + " values. Give one age per image, or remove them.");
    }
    if (!leaf_texture_stage_ages.empty() && leaf_texture_stage_ages.front() != 0.f) {
        helios_runtime_error(prefix + "but the first value of leaf_texture_stage_ages is " + std::to_string(leaf_texture_stage_ages.front()) + ". A new leaf uses the first image, so it must be 0.");
    }
    for (size_t stage = 1; stage < leaf_texture_stage_ages.size(); stage++) {
        if (leaf_texture_stage_ages.at(stage) <= leaf_texture_stage_ages.at(stage - 1)) {
            helios_runtime_error(prefix + "but leaf_texture_stage_ages is not strictly increasing at index " + std::to_string(stage) + ". Give the ages at which the images begin in order.");
        }
    }
}

const std::vector<std::string> &LeafPrototype::getTextureSeriesVariant(int compound_leaf_index, uint prototype_index) const {
    auto leaflet_series = leaf_texture_series.begin();
    if (leaf_texture_series.size() > 1) {
        leaflet_series = leaf_texture_series.find(compound_leaf_index);
        if (leaflet_series == leaf_texture_series.end()) {
            helios_runtime_error("ERROR (LeafPrototype::getTextureSeriesVariant): Leaf prototype texture series for compound leaf index " + std::to_string(compound_leaf_index) + " was not found.");
        }
    }
    const std::vector<std::vector<std::string>> &variants = leaflet_series->second;
    return variants.at(prototype_index % variants.size());
}

uint LeafPrototype::getTextureStageAtAge(float age) const {
    uint stage = 0;
    for (size_t candidate = 1; candidate < leaf_texture_stage_ages.size(); candidate++) {
        if (age >= leaf_texture_stage_ages.at(candidate)) {
            stage = uint(candidate);
        }
    }
    return stage;
}

std::minstd_rand0 *LeafPrototype::setRandomGenerator(std::minstd_rand0 *rand_generator) {
    std::minstd_rand0 *previous_generator = generator;
    generator = rand_generator;
    leaf_aspect_ratio.setRandomGenerator(rand_generator);
    midrib_fold_fraction.setRandomGenerator(rand_generator);
    longitudinal_curvature.setRandomGenerator(rand_generator);
    longitudinal_curvature_exponent.setRandomGenerator(rand_generator);
    lateral_curvature.setRandomGenerator(rand_generator);
    roll_fraction.setRandomGenerator(rand_generator);
    sweep_curvature.setRandomGenerator(rand_generator);
    petiole_roll.setRandomGenerator(rand_generator);
    wave_period.setRandomGenerator(rand_generator);
    wave_amplitude.setRandomGenerator(rand_generator);
    flexibility.setRandomGenerator(rand_generator);
    flexibility_taper.setRandomGenerator(rand_generator);
    flexibility_aging.setRandomGenerator(rand_generator);
    flexibility_aging_max.setRandomGenerator(rand_generator);
    HELIOS_PUSH_IGNORE_DEPRECATED
    leaf_buckle_length.setRandomGenerator(rand_generator);
    leaf_buckle_angle.setRandomGenerator(rand_generator);
    HELIOS_POP_IGNORE_DEPRECATED
    return previous_generator;
}

std::string LeafPrototype::getBladeDefinition() const {
    std::ostringstream definition;
    definition << std::hexfloat; // so that values that differ at all give different text
    const auto addParameter = [&definition](const RandomParameter_float &parameter) {
        definition << parameter.distribution;
        if (parameter.distribution == "constant") {
            definition << ' ' << parameter.val();
        } else { // its value is only the last sample
            for (float distribution_parameter: parameter.distribution_parameters) {
                definition << ' ' << distribution_parameter;
            }
        }
        definition << '\n';
    };
    const auto addTextures = [&definition](const std::map<int, std::string> &files) {
        for (const auto &[compound_leaf_index, file]: files) {
            definition << compound_leaf_index << ' ' << std::quoted(file) << ' ';
        }
        definition << '\n';
    };

    definition << reinterpret_cast<std::uintptr_t>(prototype_function) << ' ' << std::quoted(OBJ_model_file) << ' ' << leaf_offset.x << ' ' << leaf_offset.y << ' ' << leaf_offset.z << ' ' << subdivisions << ' ' << unique_prototypes << ' '
               << build_petiolule << '\n';
    addTextures(leaf_texture_file);
    addTextures(leaf_class_map_file);
    for (const auto &[compound_leaf_index, variants]: leaf_texture_series) {
        definition << compound_leaf_index << ' ';
        for (const std::vector<std::string> &variant: variants) {
            definition << "( ";
            for (const std::string &file: variant) {
                definition << std::quoted(file) << ' ';
            }
            definition << ") ";
        }
    }
    definition << '\n';
    for (const auto &[compound_leaf_index, length]: petiolule_length) {
        definition << compound_leaf_index << ' ' << length << ' ';
    }
    definition << '\n';
    for (const RandomParameter_float *parameter: {&leaf_aspect_ratio, &midrib_fold_fraction, &longitudinal_curvature, &longitudinal_curvature_exponent, &lateral_curvature, &roll_fraction, &sweep_curvature, &petiole_roll, &wave_period,
                                                  &wave_amplitude, &flexibility, &flexibility_taper, &flexibility_aging, &flexibility_aging_max}) {
        addParameter(*parameter);
    }
    HELIOS_PUSH_IGNORE_DEPRECATED
    addParameter(leaf_buckle_length);
    addParameter(leaf_buckle_angle);
    HELIOS_POP_IGNORE_DEPRECATED
    return definition.str();
}

float LeafPrototype::resolveFlexibility() const {

    const float flexibility_value = flexibility.val();

    HELIOS_PUSH_IGNORE_DEPRECATED
    const float buckle_angle_degrees = leaf_buckle_angle.val();
    const float buckle_length_fraction = leaf_buckle_length.val();
    HELIOS_POP_IGNORE_DEPRECATED

    // An explicitly-set flexibility always wins, so code that has migrated is unaffected by a stale buckle value sitting beside it, and a caller that deliberately wants a rigid leaf is not overridden by one.
    if (flexibility_value > 0.f || buckle_angle_degrees <= 0.f) {
        return flexibility_value;
    }

    // Convert the retired kink into the flexibility that reproduces it. Bending the blade through an angle A at a fraction f along its length dropped the tip by (1-f)*sin(A) of the leaf length; a leaf of a
    // given flexibility droops its tip by aspect*flexibility/8 of its length once fully grown, which is the standard uniformly-loaded cantilever result with the length dependence divided out. Equating the
    // two gives the expression below. Checked against the three grass models this replaced, it lands within about ten percent of the values obtained by numerically matching their old shapes.
    const float aspect_ratio = std::max(leaf_aspect_ratio.val(), 1e-3f);
    const float hinge_tip_droop_fraction = (1.f - clamp(buckle_length_fraction, 0.f, 1.f)) * sinf(deg2rad(buckle_angle_degrees));

    return std::max(8.f * hinge_tip_droop_fraction / aspect_ratio, 0.f);
}

PhytomerParameters::PhytomerParameters() : PhytomerParameters(nullptr) {
}

PhytomerParameters::PhytomerParameters(std::minstd_rand0 *generator) {
    //--- internode ---//
    internode.pitch.initialize(20, generator);
    internode.phyllotactic_angle.initialize(137.5, generator);
    internode.radius_initial.initialize(0.001, generator);
    internode.color = RGB::forestgreen;
    internode.length_segments = 1;
    internode.radial_subdivisions = 7;

    //--- petiole ---//
    petiole.petioles_per_internode = 1;
    petiole.pitch.initialize(90, generator);
    petiole.radius.initialize(0.001, generator);
    petiole.length.initialize(0.05, generator);
    petiole.curvature.initialize(0, generator);
    petiole.taper.initialize(0, generator);
    petiole.color = RGB::forestgreen;
    petiole.length_segments = 1;
    petiole.radial_subdivisions = 7;
    // Defaults to a rigid petiole that keeps the pitch it was created with, as every petiole did before these parameters existed.
    petiole.flexibility.initialize(0, generator);
    petiole.flexibility_aging.initialize(0, generator);

    //--- leaf ---//
    leaf.leaves_per_petiole.initialize(1, generator);
    leaf.pitch.initialize(0, generator);
    leaf.yaw.initialize(0, generator);
    leaf.roll.initialize(0, generator);
    leaf.leaflet_offset.initialize(0, generator);
    leaf.leaflet_scale = 1;
    leaf.intercalary_leaflet_scale = 0;
    leaf.prototype_scale.initialize(0.05, generator);
    leaf.prototype = LeafPrototype(generator);

    //--- peduncle ---//
    peduncle.length.initialize(0.05, generator);
    peduncle.radius.initialize(0.001, generator);
    peduncle.pitch.initialize(0, generator);
    peduncle.roll.initialize(0, generator);
    peduncle.yaw.initialize(0, generator);
    peduncle.curvature.initialize(0, generator);
    peduncle.color = RGB::forestgreen;
    peduncle.length_segments = 3;
    peduncle.radial_subdivisions = 7;

    //--- inflorescence ---//
    inflorescence.flowers_per_peduncle.initialize(1, generator);
    inflorescence.flower_offset.initialize(0, generator);
    inflorescence.pitch.initialize(0, generator);
    inflorescence.roll.initialize(0, generator);
    inflorescence.flower_prototype_scale.initialize(0.0075, generator);
    inflorescence.fruit_prototype_scale.initialize(0.0075, generator);
    inflorescence.fruit_gravity_factor_fraction.initialize(0, generator);
    // Non-positive means "defer to the plant-level fruit-maturity threshold", which is the historical behavior for every species that does not set it.
    inflorescence.inflorescence_maturity_period.initialize(-1, generator);
    inflorescence.unique_prototypes = 1;
}

void PhytomerParameters::resample() {
    // Resamples a parameter only if it has a distribution, so that a constant parameter consumes no random draws.
    auto resampleIfDistributed = [](auto &parameter) {
        if (parameter.distribution != "constant") {
            parameter.resample();
        }
    };

    //--- internode ---//
    resampleIfDistributed(internode.pitch);
    resampleIfDistributed(internode.phyllotactic_angle);
    resampleIfDistributed(internode.radius_initial);
    resampleIfDistributed(internode.max_vegetative_buds_per_petiole);
    resampleIfDistributed(internode.max_floral_buds_per_petiole);

    //--- petiole ---//
    resampleIfDistributed(petiole.pitch);
    resampleIfDistributed(petiole.radius);
    resampleIfDistributed(petiole.length);
    resampleIfDistributed(petiole.curvature);
    resampleIfDistributed(petiole.taper);
    resampleIfDistributed(petiole.flexibility);
    resampleIfDistributed(petiole.flexibility_aging);

    //--- leaf ---//
    resampleIfDistributed(leaf.leaves_per_petiole);
    resampleIfDistributed(leaf.pitch);
    resampleIfDistributed(leaf.yaw);
    resampleIfDistributed(leaf.roll);
    resampleIfDistributed(leaf.leaflet_offset);
    resampleIfDistributed(leaf.leaflet_scale);
    resampleIfDistributed(leaf.intercalary_leaflet_scale);
    resampleIfDistributed(leaf.prototype_scale);

    //--- leaf prototype ---//
    resampleIfDistributed(leaf.prototype.leaf_aspect_ratio);
    resampleIfDistributed(leaf.prototype.midrib_fold_fraction);
    resampleIfDistributed(leaf.prototype.longitudinal_curvature_exponent);
    resampleIfDistributed(leaf.prototype.longitudinal_curvature);
    resampleIfDistributed(leaf.prototype.lateral_curvature);
    resampleIfDistributed(leaf.prototype.roll_fraction);
    resampleIfDistributed(leaf.prototype.petiole_roll);
    resampleIfDistributed(leaf.prototype.wave_period);
    resampleIfDistributed(leaf.prototype.wave_amplitude);
    resampleIfDistributed(leaf.prototype.flexibility);
    resampleIfDistributed(leaf.prototype.flexibility_taper);
    resampleIfDistributed(leaf.prototype.flexibility_aging);
    resampleIfDistributed(leaf.prototype.flexibility_aging_max);
    HELIOS_PUSH_IGNORE_DEPRECATED
    resampleIfDistributed(leaf.prototype.leaf_buckle_length);
    resampleIfDistributed(leaf.prototype.leaf_buckle_angle);
    HELIOS_POP_IGNORE_DEPRECATED

    //--- peduncle ---//
    resampleIfDistributed(peduncle.length);
    resampleIfDistributed(peduncle.radius);
    resampleIfDistributed(peduncle.pitch);
    resampleIfDistributed(peduncle.roll);
    resampleIfDistributed(peduncle.yaw);
    resampleIfDistributed(peduncle.curvature);

    //--- inflorescence ---//
    resampleIfDistributed(inflorescence.flowers_per_peduncle);
    resampleIfDistributed(inflorescence.flower_offset);
    resampleIfDistributed(inflorescence.pitch);
    resampleIfDistributed(inflorescence.roll);
    resampleIfDistributed(inflorescence.flower_prototype_scale);
    resampleIfDistributed(inflorescence.inflorescence_maturity_period);
    resampleIfDistributed(inflorescence.fruit_prototype_scale);
    resampleIfDistributed(inflorescence.fruit_gravity_factor_fraction);

    // Drawn last of all, so that giving the leaf sweep a distribution does not shift the draws of any parameter that existed before it
    resampleIfDistributed(leaf.prototype.sweep_curvature);
}

ShootParameters::ShootParameters() : ShootParameters(nullptr) {
}

ShootParameters::ShootParameters(std::minstd_rand0 *generator) {
    // ---- Geometric Parameters ---- //

    max_nodes.initialize(10, generator);

    max_nodes_per_season.initialize(9999, generator);

    insertion_angle_tip.initialize(20, generator);
    insertion_angle_decay_rate.initialize(0, generator);

    internode_length_max.initialize(0.02, generator);
    internode_length_min.initialize(0.002, generator);
    internode_length_decay_rate.initialize(0, generator);

    base_roll.initialize(0, generator);
    base_yaw.initialize(0, generator);

    gravitropic_curvature.initialize(0, generator);
    tortuosity.initialize(0, generator);
    tortuosity_persistence_length.initialize(0.5, generator);

    // ---- Growth Parameters ---- //

    phyllochron_min.initialize(2, generator);

    elongation_rate_max.initialize(0.2, generator);
    // Negative means "not set": leaves expand at elongation_rate_max, which is what every shoot type did before
    // the leaf rate could be separated from the internode rate. A constant-valued RandomParameter draws nothing
    // from the generator, so introducing this parameter does not perturb the random sequence of existing models.
    leaf_expansion_rate_max.initialize(ShootParameters::leaf_expansion_rate_unset, generator);
    girth_area_factor.initialize(0, generator);

    vegetative_bud_break_time.initialize(5, generator);
    vegetative_bud_break_probability_min.initialize(0, generator);
    vegetative_bud_break_probability_max.initialize(1.0, generator);
    vegetative_bud_break_probability_decay_rate.initialize(-0.5, generator);
    max_terminal_floral_buds.initialize(0, generator);
    flower_bud_break_probability.initialize(0, generator);
    fruit_set_probability.initialize(0, generator);

    flowers_require_dormancy = false;
    growth_requires_dormancy = false;

    determinate_shoot_growth = true;
    terminal_inflorescence_follows_phenology = false;
}

void ShootParameters::defineChildShootTypes(const std::vector<std::string> &a_child_shoot_type_labels, const std::vector<float> &a_child_shoot_type_probabilities) {
    if (a_child_shoot_type_labels.size() != a_child_shoot_type_probabilities.size()) {
        helios_runtime_error("ERROR (ShootParameters::defineChildShootTypes): Child shoot type labels and probabilities must be the same size.");
    } else if (a_child_shoot_type_labels.empty()) {
        helios_runtime_error("ERROR (ShootParameters::defineChildShootTypes): Input argument vectors were empty.");
    } else if (sum(a_child_shoot_type_probabilities) != 1.f) {
        helios_runtime_error("ERROR (ShootParameters::defineChildShootTypes): Child shoot type probabilities must sum to 1.");
    }

    this->child_shoot_type_labels = a_child_shoot_type_labels;
    this->child_shoot_type_probabilities = a_child_shoot_type_probabilities;
}

std::vector<std::string> ShootParameters::getChildShootTypeLabels() const {
    return child_shoot_type_labels;
}

std::vector<float> ShootParameters::getChildShootTypeProbabilities() const {
    return child_shoot_type_probabilities;
}

void ShootParameters::inheritCustomFunctionsFrom(const ShootParameters &source) {
    if (this == &source) {
        return;
    }

    // A null pointer is a valid value here -- some shoot types deliberately have no creation
    // function -- so these are unconditional assignments rather than a merge that skips nulls.
    this->phytomer_parameters.phytomer_creation_function = source.phytomer_parameters.phytomer_creation_function;
    this->phytomer_parameters.phytomer_callback_function = source.phytomer_parameters.phytomer_callback_function;
    this->phytomer_parameters.leaf.prototype.prototype_function = source.phytomer_parameters.leaf.prototype.prototype_function;
    this->phytomer_parameters.inflorescence.flower_prototype_function = source.phytomer_parameters.inflorescence.flower_prototype_function;
    this->phytomer_parameters.inflorescence.fruit_prototype_function = source.phytomer_parameters.inflorescence.fruit_prototype_function;
}

std::vector<uint> PlantArchitecture::buildPlantCanopyFromLibrary(const helios::vec3 &canopy_center_position, const helios::vec2 &plant_spacing_xy, const helios::int2 &plant_count_xy, const float age, const float germination_rate,
                                                                 const std::map<std::string, float> &build_parameters) {
    return buildPlantCanopyFromLibrary(canopy_center_position, plant_spacing_xy, plant_count_xy, age, germination_rate, constantBuildParameterDistributions(build_parameters));
}

std::vector<uint> PlantArchitecture::buildPlantCanopyFromLibrary(const helios::vec3 &canopy_center_position, const helios::vec2 &plant_spacing_xy, const helios::int2 &plant_count_xy, const float age, const float germination_rate,
                                                                 const std::map<std::string, BuildParameterDistribution> &build_parameters) {
    rejectStructuralOperationInCallback("buildPlantCanopyFromLibrary");
    StructuralOperationScope structural_operation_scope(this);
    if (plant_count_xy.x <= 0 || plant_count_xy.y <= 0) {
        helios_runtime_error("ERROR (PlantArchitecture::buildPlantCanopyFromLibrary): Plant count must be greater than zero.");
    }

    vec2 canopy_extent(plant_spacing_xy.x * float(plant_count_xy.x - 1), plant_spacing_xy.y * float(plant_count_xy.y - 1));

    std::vector<uint> plantIDs;
    plantIDs.reserve(plant_count_xy.x * plant_count_xy.y);
    for (int j = 0; j < plant_count_xy.y; j++) {
        // Cancellation checkpoint between plants: a cancelled canopy build stops
        // here (per-plant build is monolithic) and returns what was built so far.
        if (cancel_flag != nullptr && *cancel_flag != 0) {
            return plantIDs;
        }
        for (int i = 0; i < plant_count_xy.x; i++) {
            if (context_ptr->randu() < germination_rate) {
                plantIDs.push_back(buildPlantInstanceFromLibrary(canopy_center_position + make_vec3(-0.5f * canopy_extent.x + float(i) * plant_spacing_xy.x, -0.5f * canopy_extent.y + float(j) * plant_spacing_xy.y, 0), 0, build_parameters));
            }
        }
    }

    if (age > 0) {
        advanceTime(plantIDs, age);
    }

    return plantIDs;
}

std::vector<uint> PlantArchitecture::buildPlantCanopyFromLibrary(const helios::vec3 &canopy_center_position, const helios::vec2 &canopy_extent_xy, const uint plant_count, const float age, const std::map<std::string, float> &build_parameters) {
    return buildPlantCanopyFromLibrary(canopy_center_position, canopy_extent_xy, plant_count, age, constantBuildParameterDistributions(build_parameters));
}

std::vector<uint> PlantArchitecture::buildPlantCanopyFromLibrary(const helios::vec3 &canopy_center_position, const helios::vec2 &canopy_extent_xy, const uint plant_count, const float age,
                                                                 const std::map<std::string, BuildParameterDistribution> &build_parameters) {
    rejectStructuralOperationInCallback("buildPlantCanopyFromLibrary");
    StructuralOperationScope structural_operation_scope(this);
    std::vector<uint> plantIDs;
    plantIDs.reserve(plant_count);
    for (int i = 0; i < plant_count; i++) {
        // Cancellation checkpoint between plants (see the spacing-based overload).
        if (cancel_flag != nullptr && *cancel_flag != 0) {
            return plantIDs;
        }
        vec3 plant_origin = canopy_center_position + make_vec3((-0.5f + context_ptr->randu()) * canopy_extent_xy.x, (-0.5f + context_ptr->randu()) * canopy_extent_xy.y, 0);
        plantIDs.push_back(buildPlantInstanceFromLibrary(plant_origin, age, build_parameters));
    }

    return plantIDs;
}


void PlantArchitecture::defineShootType(const std::string &shoot_type_label, const ShootParameters &shoot_params) {
    if (this->shoot_types.find(shoot_type_label) != this->shoot_types.end()) {
        // shoot type already exists
        this->shoot_types.at(shoot_type_label) = shoot_params;
    } else {
        this->shoot_types.emplace(shoot_type_label, shoot_params);
    }
    dropReplacedLibraryClassMaps(shoot_type_label);
    assignLeafPrototypeRevision(shoot_type_label);
}

std::vector<helios::vec3> Phytomer::getInternodeNodePositions() const {
    std::vector<vec3> nodes = parent_shoot_ptr->shoot_internode_vertices.at(shoot_index.x);
    if (shoot_index.x > 0) {
        int p_minus = shoot_index.x - 1;
        int s_minus = parent_shoot_ptr->shoot_internode_vertices.at(p_minus).size() - 1;
        nodes.insert(nodes.begin(), parent_shoot_ptr->shoot_internode_vertices.at(p_minus).at(s_minus));
    }
    return nodes;
}

std::vector<float> Phytomer::getInternodeNodeRadii() const {
    std::vector<float> node_radii = parent_shoot_ptr->shoot_internode_radii.at(shoot_index.x);
    if (shoot_index.x > 0) {
        int p_minus = shoot_index.x - 1;
        int s_minus = parent_shoot_ptr->shoot_internode_radii.at(p_minus).size() - 1;
        node_radii.insert(node_radii.begin(), parent_shoot_ptr->shoot_internode_radii.at(p_minus).at(s_minus));
    }
    return node_radii;
}

helios::vec3 Phytomer::getInternodeAxisVector(const float stem_fraction) const {
    return getAxisVector(stem_fraction, getInternodeNodePositions());
}

helios::vec3 Phytomer::getPetioleAxisVector(const float stem_fraction, const uint petiole_index) const {
    if (petiole_index >= this->petiole_vertices.size()) {
        helios_runtime_error("ERROR (Phytomer::getPetioleAxisVector): Petiole index out of range.");
    }
    return getAxisVector(stem_fraction, this->petiole_vertices.at(petiole_index));
}

helios::vec3 Phytomer::getPetioleAxisVectorOrGhost(const uint petiole_index, const helios::vec3 &internode_axis, const uint phytomer_index) const {
    if (!this->petiole_vertices.empty()) {
        return getPetioleAxisVector(0.f, petiole_index);
    }

    // No petiole exists, so construct the axis one would have had: perpendicular to the internode, then
    // rotated by the phyllotactic angle accumulated up to this phytomer so that petiole-free phytomers are
    // spaced around the stem the same way petiole-bearing ones are.
    vec3 ghost_petiole_axis = cross(internode_axis, make_vec3(0, 0, 1));
    if (ghost_petiole_axis.magnitude() < 0.01f) {
        // Internode is nearly vertical, so the cross product above is degenerate and gives no direction.
        ghost_petiole_axis = make_vec3(0, 1, 0);
    }
    ghost_petiole_axis.normalize();
    // The accumulated azimuth, not phytomer_index times this phytomer's own draw: the product agrees with the sum only when
    // every phytomer drew the same angle.
    static_cast<void>(phytomer_index);
    return rotatePointAboutLine(ghost_petiole_axis, make_vec3(0, 0, 0), internode_axis, this->internode_phyllotactic_azimuth);
}

helios::vec3 Phytomer::getPeduncleAxisVector(const float stem_fraction, const uint petiole_index, const uint bud_index) const {
    if (petiole_index >= this->peduncle_vertices.size()) {
        helios_runtime_error("ERROR (Phytomer::getPeduncleAxisVector): Petiole index out of range.");
    }
    if (bud_index >= this->peduncle_vertices.at(petiole_index).size()) {
        helios_runtime_error("ERROR (Phytomer::getPeduncleAxisVector): Floral bud index out of range.");
    }
    return getAxisVector(stem_fraction, this->peduncle_vertices.at(petiole_index).at(bud_index));
}

helios::uint2 Phytomer::getFloralBudStorageIndex(const FloralBud &fbud) const {
    for (uint entry = 0; entry < floral_buds.size(); entry++) {
        for (uint position = 0; position < floral_buds.at(entry).size(); position++) {
            if (&floral_buds.at(entry).at(position) == &fbud) {
                return make_uint2(entry, position);
            }
        }
    }
    helios_runtime_error("ERROR (Phytomer::getFloralBudStorageIndex): The floral bud given is not one of this phytomer's floral buds.");
    return make_uint2(0, 0);
}

helios::vec3 Phytomer::getAxisVector(const float stem_fraction, const std::vector<helios::vec3> &axis_vertices) {
    assert(stem_fraction >= 0 && stem_fraction <= 1);

    float df = 0.1f;
    float frac_plus, frac_minus;
    if (stem_fraction + df <= 1) {
        frac_minus = stem_fraction;
        frac_plus = stem_fraction + df;
    } else {
        frac_minus = stem_fraction - df;
        frac_plus = stem_fraction;
    }

    const vec3 node_minus = PlantArchitecture::interpolateTube(axis_vertices, frac_minus);
    const vec3 node_plus = PlantArchitecture::interpolateTube(axis_vertices, frac_plus);

    vec3 norm = node_plus - node_minus;
    norm.normalize();

    return norm;
}

float Phytomer::getInternodeRadius() const {
    return parent_shoot_ptr->shoot_internode_radii.at(shoot_index.x).front();
}

float Phytomer::getInternodeLength() const {
    std::vector<vec3> node_vertices = this->getInternodeNodePositions();
    float length = 0;
    for (int i = 0; i < node_vertices.size() - 1; i++) {
        length += (node_vertices.at(i + 1) - node_vertices.at(i)).magnitude();
    }
    return length;
}

float Phytomer::getPetioleLength() const {
    // Petioles borne at the same node are parallel structures rather than segments in series, so their lengths
    // are not additive the way the leaf areas summed by getLeafArea() are; the mean is what represents the
    // phytomer. Every petiole on a phytomer is built from the same draw of petiole.length -- the Phytomer
    // constructor resamples that parameter only after its per-petiole loop -- so the mean equals each petiole's
    // own length unless a caller has prescribed or rescaled them individually.
    if (petiole_length.empty()) {
        // No petioles on this phytomer, which is the normal case for a leafless woody skeleton
        // (petioles_per_internode = 0) and for a phytomer whose leaf has been shed by removeLeaf().
        return 0;
    }
    float total_length = 0;
    for (const float length: petiole_length) {
        total_length += length;
    }
    return total_length / float(petiole_length.size());
}

float Phytomer::getPetioleLength(const uint petiole_index) const {
    if (petiole_index >= petiole_length.size()) {
        helios_runtime_error("ERROR (Phytomer::getPetioleLength): Petiole index of " + std::to_string(petiole_index) + " was given, but this phytomer has " + std::to_string(petiole_length.size()) + " petioles.");
    }
    // Read from the stored scalar rather than re-summing petiole_vertices. The two agree by construction: the
    // generated centerline is laid out in segments of exactly petiole_length/length_segments, setLeafScaleFraction()
    // scales the scalar and the vertices about the base by the same factor, scalePetioleGeometry() does likewise,
    // setPetioleNodePositions() assigns the scalar the measured arclength of the path it was given, and
    // bendPetioleUnderLeafWeight() is inextensible (bendPetioleCenterline() rotates segments but never changes their
    // lengths), so it moves the vertices without touching either. The scalar is also the only one of the two that
    // removeLeaf() clears, so it -- and not the centerline, which removeLeaf() deliberately leaves in place -- is what
    // reports that a shed leaf's petiole is gone.
    return petiole_length.at(petiole_index);
}

float Phytomer::getInternodeRadius(const float stem_fraction) const {
    return PlantArchitecture::interpolateTube(parent_shoot_ptr->shoot_internode_radii.at(shoot_index.x), stem_fraction);
}

float Phytomer::getLeafArea() const {
    float leaf_area = 0;
    uint p = 0;
    for (auto &petiole: leaf_objIDs) {
        for (auto &leaf_objID: petiole) {
            if (context_ptr->doesObjectExist(leaf_objID)) {
                float obj_area = plantarchitecture_ptr->getLeafBladeArea(leaf_objID);
                float scale_factor = current_leaf_scale_factor.at(p);
                float scaled_area = obj_area / powi(scale_factor, 2);
                leaf_area += scaled_area;
            }
        }
        p++;
    }
    return leaf_area;
}

float Phytomer::getInflorescenceArea() const {
    float inflorescence_area = 0;
    for (const auto &petiole: floral_buds) {
        for (const auto &fbud: petiole) {
            for (uint objID: fbud.inflorescence_objIDs) {
                if (context_ptr->doesObjectExist(objID)) {
                    // Reported at full size, matching getLeafArea(): the area is divided out by the current scale factor so that a structure part-way through its growth still reports the area it is growing
                    // toward. The girth it demands of the stem should not shrink back as it expands.
                    const float scale_factor = fbud.current_fruit_scale_factor;
                    if (scale_factor > 0.f) {
                        inflorescence_area += context_ptr->getObjectArea(objID) / powi(scale_factor, 2);
                    }
                }
            }
        }
    }
    return inflorescence_area;
}

bool Phytomer::inflorescenceLoadsStem() const {
    // The pipe model sizes an internode from the area it supports, and an inflorescence counts toward that only when it is borne on the stem's own axis. A grass panicle or tassel sits on the culm apex and
    // continues the stem, so the culm has to carry it and taper into it; a lateral flower cluster hangs off a branch that the leaves above it already size, and adding its area to theirs inflates the branch.
    //
    // That mattered because the radius is ratcheted -- see PlantArchitecture::incrementPhytomerInternodeGirth(), where it only ever increases. A heavy, short-lived bloom on a woody plant is a transient load
    // that the stem would then keep forever: on a QSM-reconstructed redbud, which is cauliflorous and flowers on old wood, the bloom was 99% of the trunk's supported area for about two weeks and left the
    // trunk 87% thicker for good.
    //
    // Both halves of the condition are needed. peduncleShouldMatchCulm() alone is a shoot-apex test that does not know which bud is terminal, and isterminal alone is not enough either: almond, apple
    // and walnut all set a non-zero max_terminal_floral_buds, so gating on it by itself would still load a woody trunk.
    if (!peduncleShouldMatchCulm()) {
        return false;
    }
    for (const auto &petiole: floral_buds) {
        for (const auto &fbud: petiole) {
            if (fbud.isterminal) {
                return true;
            }
        }
    }
    return false;
}

helios::vec3 Phytomer::getLeafBasePosition(const uint petiole_index, const uint leaf_index) const {
#ifdef HELIOS_DEBUG
    if (petiole_index >= leaf_bases.size()) {
        helios_runtime_error("ERROR (Phytomer::getLeafBasePosition): Petiole index out of range.");
    } else if (leaf_index >= leaf_bases.at(petiole_index).size()) {
        helios_runtime_error("ERROR (Phytomer::getLeafBasePosition): Leaf index out of range.");
    }
#endif
    return leaf_bases.at(petiole_index).at(leaf_index);
}

void Phytomer::setVegetativeBudState(BudState state) {
    for (auto &petiole: axillary_vegetative_buds) {
        for (auto &bud: petiole) {
            setVegetativeBudState(state, bud);
        }
    }
}

void Phytomer::setVegetativeBudState(BudState state, uint petiole_index, uint bud_index) {
    if (petiole_index >= axillary_vegetative_buds.size()) {
        helios_runtime_error("ERROR (Phytomer::setVegetativeBudState): Petiole index out of range.");
    }
    if (bud_index >= axillary_vegetative_buds.at(petiole_index).size()) {
        helios_runtime_error("ERROR (Phytomer::setVegetativeBudState): Bud index out of range.");
    }
    setVegetativeBudState(state, axillary_vegetative_buds.at(petiole_index).at(bud_index));
}

void Phytomer::setVegetativeBudState(BudState state, VegetativeBud &vbud) {
    if (state == BUD_ACTIVE && vbud.state != BUD_ACTIVE) {
        // The bud's clock toward breaking into a shoot starts now, whether the bud was just created or has just been woken from dormancy, and it gets a break time of its own when the clock is next read
        vbud.time_counter = 0;
        vbud.break_time_drawn = false;
    }
    vbud.state = state;
}

void Phytomer::setFloralBudState(BudState state) {
    for (auto &petiole: floral_buds) {
        for (auto &fbud: petiole) {
            if (!fbud.isterminal) {
                setFloralBudState(state, fbud);
            }
        }
    }
}

void Phytomer::setFloralBudState(BudState state, uint petiole_index, uint bud_index) {
    if (petiole_index >= floral_buds.size()) {
        helios_runtime_error("ERROR (Phytomer::setFloralBudState): Petiole index out of range.");
    }
    if (bud_index >= floral_buds.at(petiole_index).size()) {
        helios_runtime_error("ERROR (Phytomer::setFloralBudState): Bud index out of range.");
    }
    setFloralBudState(state, floral_buds.at(petiole_index).at(bud_index));
}

void Phytomer::setFloralBudState(BudState state, FloralBud &fbud) {
    plantarchitecture_ptr->invalidateOrganIndex();
    // If state is already at the desired state, do nothing
    if (fbud.state == state) {
        return;
    } else if (state == BUD_DORMANT || state == BUD_ACTIVE) {
        fbud.state = state;
        if (state == BUD_ACTIVE) {
            // The bud's clock toward its first reproductive stage starts now, so this is where its place in the plant's flowering window is decided
            fbud.flowering_delay = plantarchitecture_ptr->samplePhenologicalDelay(plantarchitecture_ptr->plant_instances.at(this->plantID).flowering_duration);
        }
        return;
    }

    // Calculate carbon cost
    if (plantarchitecture_ptr->carbon_model_enabled) {
        if (state == BUD_FLOWER_CLOSED || (fbud.state == BUD_ACTIVE && state == BUD_FLOWER_OPEN)) {
            // state went from active to closed flower or open flower
            float flower_cost = calculateFlowerConstructionCosts(fbud);
            plantarchitecture_ptr->plant_instances.at(this->plantID).shoot_tree.at(this->parent_shoot_ID)->sugar_pool_molC -= flower_cost;
        } else if (state == BUD_FRUITING) {
            // adding a fruit
            float fruit_cost = calculateFruitConstructionCosts(fbud);
            fbud.previous_fruit_scale_factor = fbud.current_fruit_scale_factor;
            if (plantarchitecture_ptr->plant_instances.at(this->plantID).shoot_tree.at(this->parent_shoot_ID)->sugar_pool_molC > fruit_cost) {
                plantarchitecture_ptr->plant_instances.at(this->plantID).shoot_tree.at(this->parent_shoot_ID)->sugar_pool_molC -= fruit_cost;
            } else {
                setFloralBudState(BUD_DEAD, fbud);
            }
        }
    }

    // A peduncle, or flowers or fruit, posed on a plant whose pose has not been made permanent are held as a permanent pose would hold them
    plantarchitecture_ptr->holdFloralBudPosedOnPlant(*this, fbud);

    // What the bud keeps of its geometry, recorded before that geometry is deleted. A bud that dies keeps nothing.
    std::unique_ptr<FloralBudHold> hold;
    if (fbud.peduncle_placement != FloralPlacement::GROWN && state != BUD_DEAD) {
        hold = std::make_unique<FloralBudHold>(captureFloralBudHold(fbud));
    }

    // Delete geometry from previous reproductive state (if present)
    context_ptr->deleteObject(fbud.inflorescence_objIDs);
    fbud.inflorescence_objIDs.resize(0);
    fbud.inflorescence_bases.resize(0);
    fbud.inflorescence_rotation.resize(0);
    fbud.inflorescence_base_scales.resize(0);

    if (plantarchitecture_ptr->build_context_geometry_peduncle) {
        context_ptr->deleteObject(fbud.peduncle_objIDs);
        fbud.peduncle_objIDs.resize(0);
    }
    // The peduncle that had been swung out of a branch is gone; a dead bud keeps no swing and a rebuilt one starts unswung (see applyPeduncleSwing())
    fbud.contact_swing_axis = make_vec3(0, 0, 1);
    fbud.contact_swing_angle = 0.f;

    fbud.state = state;
    if (state == BUD_DEAD) {
        fbud.peduncle_placement = FloralPlacement::GROWN;
        fbud.prescribed_flower_count = 0;
    }
    // Prescribed sizes are those of flowers; a flower that becomes a fruit takes the fruit's size and grows
    if (state == BUD_FRUITING || state == BUD_DEAD) {
        fbud.flower_sizes_prescribed = false;
    }

    if (state != BUD_DEAD) {
        // add new reproductive organs

        updateInflorescence(fbud, hold.get());
        fbud.time_counter = 0;
        if (fbud.state == BUD_FRUITING) {
            fbud.fruit_maturity_delay = plantarchitecture_ptr->samplePhenologicalDelay(plantarchitecture_ptr->plant_instances.at(this->plantID).fruit_maturity_duration);
            // Taken from this phytomer at fruit set rather than when the bud was made, so that axillary and terminal buds alike follow it, and so that the phytomer creation function, which runs after
            // the phytomer's axillary buds exist, can set it for the phytomer (the maize ear opts out of the tassel's period this way).
            fbud.dd_to_inflorescence_maturity = phytomer_parameters.inflorescence.inflorescence_maturity_period.val();
        }
        // A maturity period of zero is an inflorescence that is already full size when it forms.
        if (fbud.state == BUD_FRUITING && fbud.dd_to_inflorescence_maturity != 0.f) {
            setInflorescenceScaleFraction(fbud, 0.25);
        }
    }
}

helios::vec3 Phytomer::calculateCollisionAvoidanceDirection(const helios::vec3 &origin, const helios::vec3 &proposed_axis, bool &collision_detection_active) const {
    collision_detection_active = false;

    if (!plantarchitecture_ptr->collision_detection_enabled || plantarchitecture_ptr->collision_detection_ptr == nullptr) {
        return {};
    }

    // The BVH is built once per timestep (see PlantArchitecture::rebuildBVHForTimestep()), and is missing if there is nothing to avoid
    if (!plantarchitecture_ptr->bvh_cached_for_current_growth) {
        return {};
    }

    // An organ with nothing around it keeps the direction it would have grown in. The buffer allows for what has moved since the BVH was built.
    const float look_ahead_distance = plantarchitecture_ptr->collision_cone_height;
    if (!plantarchitecture_ptr->collision_detection_ptr->isGeometryWithinDistance(origin, 1.1f * look_ahead_distance)) {
        return {};
    }

    // Find the way through the widest gap in the cone (inertia blending is handled by the caller)
    vec3 central_axis = proposed_axis;
    central_axis.normalize();
    const auto optimal_result = plantarchitecture_ptr->collision_detection_ptr->findOptimalConePath(origin, central_axis, plantarchitecture_ptr->collision_cone_half_angle_rad, look_ahead_distance, plantarchitecture_ptr->collision_sample_count);
    if (optimal_result.confidence <= 0.0f) {
        return {};
    }
    vec3 collision_optimal_direction = optimal_result.direction;
    collision_optimal_direction.normalize();
    collision_detection_active = true;
    return collision_optimal_direction;
}

bool Phytomer::applySolidObstacleAvoidance(const helios::vec3 &current_position, helios::vec3 &internode_axis) const {
    if (!plantarchitecture_ptr->solid_obstacle_avoidance_enabled || plantarchitecture_ptr->solid_obstacle_UUIDs.empty()) {
        return false;
    }

    // Ignore solid obstacles for the first several nodes of the base stem to prevent U-turn growth
    // when plants start slightly below ground surface
    if (rank == 0 && (shoot_index.x < 3 || parent_shoot_ptr->calculateShootLength() < 0.05f)) {
        return false; // Skip solid obstacle avoidance for first 3 nodes OR if shoot length < 5cm
    }

    vec3 growth_direction = internode_axis;
    growth_direction.normalize();

    // Check for obstacles using cone-based detection
    float nearest_obstacle_distance;
    vec3 nearest_obstacle_direction;

    // Use smaller cone angle for hard obstacle detection
    float hard_detection_cone_angle = deg2rad(20.0f);
    float detection_distance = plantarchitecture_ptr->solid_obstacle_avoidance_distance;

    if (plantarchitecture_ptr->collision_detection_ptr != nullptr && plantarchitecture_ptr->collision_detection_ptr->findNearestSolidObstacleInCone(current_position, growth_direction, hard_detection_cone_angle, detection_distance,
                                                                                                                                                    plantarchitecture_ptr->solid_obstacle_UUIDs, nearest_obstacle_distance, nearest_obstacle_direction)) {

        // Define buffer distance as 5% of detection distance (cone length)
        float buffer_distance = detection_distance * 0.05f;

        // Normalize distance by detection distance for smooth calculations
        float normalized_distance = nearest_obstacle_distance / detection_distance;
        float buffer_threshold = buffer_distance / detection_distance; // Normalized buffer threshold

        vec3 avoidance_direction;
        float rotation_fraction;

        if (nearest_obstacle_distance <= buffer_distance) {
            // CRITICAL: Within buffer zone - use strong directional avoidance
            // Calculate direction that points directly away from the obstacle surface
            avoidance_direction = current_position - (current_position + nearest_obstacle_direction * nearest_obstacle_distance);
            if (avoidance_direction.magnitude() < 0.001f) {
                // Fallback if we can't determine clear avoidance direction
                avoidance_direction = cross(growth_direction, nearest_obstacle_direction);
                if (avoidance_direction.magnitude() < 0.001f) {
                    avoidance_direction = make_vec3(0, 0, 1); // Fallback to upward growth
                }
            }
            avoidance_direction.normalize();

            // Strong avoidance when in buffer zone
            rotation_fraction = 1.0f;

            // Blend growth direction away from obstacle to maintain buffer
            float buffer_blend_factor = 0.8f; // Strong influence to get out of buffer
            internode_axis = (1.0f - buffer_blend_factor) * growth_direction + buffer_blend_factor * avoidance_direction;
            internode_axis.normalize();

        } else {
            // NORMAL: Outside buffer zone - use smooth rotational avoidance

            // Calculate the angle between growth direction and obstacle direction
            float dot_with_obstacle = normalize(growth_direction) * normalize(nearest_obstacle_direction);
            float angle_deficit = asin_safe(fabs(dot_with_obstacle));

            // Calculate perpendicular direction to avoid obstacle
            vec3 rotation_axis = cross(growth_direction, -nearest_obstacle_direction);

            if (rotation_axis.magnitude() > 0.001f) {
                rotation_axis.normalize();
            } else {
                angle_deficit = 0.f;
            }

            if (rotation_axis.magnitude() > 0.001f) {

                // Use smooth, normalized distance-based approach
                // Use increasing function that reaches 1.0 at 20% of the surface distance
                float surface_threshold_fraction = 0.2f; // Function reaches max strength at 20% of detection distance

                if (normalized_distance <= surface_threshold_fraction) {
                    // Maximum avoidance strength (1.0) when very close to surface
                    rotation_fraction = 1.0f;
                } else {
                    // Smooth decay from 1.0 to minimum strength as distance increases
                    float remaining_distance = normalized_distance - surface_threshold_fraction;
                    float max_remaining_distance = 1.0f - surface_threshold_fraction;

                    // Exponential decay for smoother transitions
                    float distance_factor = remaining_distance / max_remaining_distance; // 0.0 to 1.0
                    float min_rotation_fraction = 0.05f; // Minimum background avoidance strength

                    // Exponential decay: strong avoidance close to threshold, gentle far away
                    rotation_fraction = min_rotation_fraction + (1.0f - min_rotation_fraction) * exp(-3.0f * distance_factor);
                }

                // Apply fraction of the total angle deficit
                float rotation_this_step = angle_deficit * rotation_fraction;

                // Apply the rotation
                internode_axis = rotatePointAboutLine(internode_axis, nullorigin, rotation_axis, rotation_this_step);
                internode_axis.normalize();
            }
        }

        return true; // Obstacle found and avoidance applied
    }

    return false; // No obstacle found
}

helios::vec3 Phytomer::calculateAttractionPointDirection(const helios::vec3 &internode_base_origin, const helios::vec3 &internode_axis, bool &attraction_active) const {
    vec3 attraction_direction;
    attraction_active = false;

    // First check if this plant has plant-specific attraction points enabled
    if (plantarchitecture_ptr->plant_instances.find(plantID) != plantarchitecture_ptr->plant_instances.end()) {
        const auto &plant = plantarchitecture_ptr->plant_instances.at(plantID);
        if (plant.attraction_points_enabled && !plant.attraction_points.empty()) {
            // Use plant-specific attraction points
            vec3 look_direction = internode_axis;
            look_direction.normalize();
            float half_angle_degrees = rad2deg(plant.attraction_cone_half_angle_rad);
            float look_ahead_distance = plant.attraction_cone_height;

            vec3 direction_to_closest;
            if (plantarchitecture_ptr->detectAttractionPointsInCone(plant.attraction_points, internode_base_origin, look_direction, look_ahead_distance, half_angle_degrees, direction_to_closest)) {
                attraction_direction = direction_to_closest;
                attraction_direction.normalize();
                attraction_active = true;
            }
            return attraction_direction;
        }
    }

    // Fall back to global attraction points for backward compatibility
    if (!plantarchitecture_ptr->attraction_points_enabled || plantarchitecture_ptr->attraction_points.empty()) {
        return attraction_direction;
    }

    // Use the native attraction points detection method from PlantArchitecture (no collision detection required)
    vec3 look_direction = internode_axis;
    look_direction.normalize();
    float half_angle_degrees = rad2deg(plantarchitecture_ptr->attraction_cone_half_angle_rad);
    float look_ahead_distance = plantarchitecture_ptr->attraction_cone_height;

    vec3 direction_to_closest;
    if (plantarchitecture_ptr->detectAttractionPointsInCone(plantarchitecture_ptr->attraction_points, internode_base_origin, look_direction, look_ahead_distance, half_angle_degrees, direction_to_closest)) {
        attraction_direction = direction_to_closest;
        attraction_direction.normalize();
        attraction_active = true;
    }

    return attraction_direction;
}

bool PlantArchitecture::detectAttractionPointsInCone(const helios::vec3 &vertex, const helios::vec3 &look_direction, float look_ahead_distance, float half_angle_degrees, helios::vec3 &direction_to_closest) const {

    // Validate input parameters
    if (attraction_points.empty()) {
        return false;
    }

    if (look_ahead_distance <= 0.0f) {
        if (printmessages) {
        }
        return false;
    }

    if (half_angle_degrees <= 0.0f || half_angle_degrees >= 180.0f) {
        if (printmessages) {
        }
        return false;
    }

    // Convert half-angle to radians
    float half_angle_rad = half_angle_degrees * M_PI / 180.0f;

    // Normalize look direction
    vec3 axis = look_direction;
    axis.normalize();

    // Variables to track the closest attraction point
    bool found_any = false;
    float min_angular_distance = std::numeric_limits<float>::max();
    vec3 closest_point;

    // Check each attraction point
    for (const vec3 &point: attraction_points) {
        // Calculate vector from vertex to attraction point
        vec3 to_point = point - vertex;
        float distance_to_point = to_point.magnitude();

        // Skip if point is at the vertex or beyond look-ahead distance
        if (distance_to_point < 1e-6f || distance_to_point > look_ahead_distance) {
            continue;
        }

        // Normalize the direction to the point
        vec3 direction_to_point = to_point;
        direction_to_point.normalize();

        // Calculate angle between look direction and direction to point
        float cos_angle = axis * direction_to_point;

        // Clamp to handle numerical precision issues
        cos_angle = std::max(-1.0f, std::min(1.0f, cos_angle));

        float angle = std::acos(cos_angle);

        // Check if point is within the perception cone
        if (angle <= half_angle_rad) {
            found_any = true;

            // Check if this is the closest to the centerline
            if (angle < min_angular_distance) {
                min_angular_distance = angle;
                closest_point = point;
            }
        }
    }

    // If we found any attraction points, calculate the direction to the closest one
    if (found_any) {
        direction_to_closest = closest_point - vertex;
        direction_to_closest.normalize();
        return true;
    }

    return false;
}

bool PlantArchitecture::detectAttractionPointsInCone(const std::vector<helios::vec3> &attraction_points_input, const helios::vec3 &vertex, const helios::vec3 &look_direction, float look_ahead_distance, float half_angle_degrees,
                                                     helios::vec3 &direction_to_closest) const {

    // Validate input parameters
    if (attraction_points_input.empty()) {
        return false;
    }

    if (look_ahead_distance <= 0.0f) {
        if (printmessages) {
        }
        return false;
    }

    if (half_angle_degrees <= 0.0f || half_angle_degrees >= 180.0f) {
        if (printmessages) {
        }
        return false;
    }

    // Convert half-angle to radians
    float half_angle_rad = half_angle_degrees * M_PI / 180.0f;

    // Normalize look direction
    vec3 axis = look_direction;
    axis.normalize();

    // Variables to track the closest attraction point
    bool found_any = false;
    float min_angular_distance = std::numeric_limits<float>::max();
    vec3 closest_point;

    // Check each attraction point
    for (const vec3 &point: attraction_points_input) {
        // Calculate vector from vertex to attraction point
        vec3 to_point = point - vertex;
        float distance_to_point = to_point.magnitude();

        // Skip if point is at the vertex or beyond look-ahead distance
        if (distance_to_point <= 1e-6 || distance_to_point > look_ahead_distance) {
            continue;
        }

        // Normalize the direction to the point
        vec3 direction_to_point = to_point;
        direction_to_point.normalize();

        // Calculate angle between look direction and direction to point
        float cos_angle = axis * direction_to_point;

        // Clamp to handle numerical precision issues
        cos_angle = std::max(-1.0f, std::min(1.0f, cos_angle));

        float angle = std::acos(cos_angle);

        // Check if point is within the perception cone
        if (angle <= half_angle_rad) {
            found_any = true;

            // Check if this is the closest to the centerline
            if (angle < min_angular_distance) {
                min_angular_distance = angle;
                closest_point = point;
            }
        }
    }

    // If we found any attraction points, calculate the direction to the closest one
    if (found_any) {
        direction_to_closest = closest_point - vertex;
        direction_to_closest.normalize();
        return true;
    }

    return false;
}

int Shoot::appendPhytomer(float internode_radius, float internode_length_max, float internode_length_scale_factor_fraction, float leaf_scale_factor_fraction, const PhytomerParameters &phytomer_parameters) {
    return appendPhytomerInternal(internode_radius, internode_length_max, internode_length_scale_factor_fraction, leaf_scale_factor_fraction, phytomer_parameters, nullptr);
}

int Shoot::appendPhytomerFromNodePositions(const PrescribedInternode &prescribed_internode, const PhytomerParameters &phytomer_parameters) {
    // The radius and length arguments are carried by the prescribed internode itself; the values passed
    // here are placeholders that the Phytomer constructor overwrites from it.
    return appendPhytomerInternal(prescribed_internode.base_radius, (prescribed_internode.tip_node - prescribed_internode.base_node).magnitude(), 1.f, 1.f, phytomer_parameters, &prescribed_internode);
}

int Shoot::appendPhytomerInternal(float internode_radius, float internode_length_max, float internode_length_scale_factor_fraction, float leaf_scale_factor_fraction, const PhytomerParameters &phytomer_parameters,
                                  const PrescribedInternode *prescribed_internode) {
    plantarchitecture_ptr->rejectStructuralOperationInCallback("Shoot::appendPhytomer");
    // Shoot::appendPhytomer() is public and runs the creation callback itself, so it needs its own scope for a cut that callback defers
    // to be applied before it returns. Scopes nest, so inside advanceTime() or a build call this changes nothing.
    PlantArchitecture::StructuralOperationScope structural_operation_scope(plantarchitecture_ptr);
    auto shoot_tree_ptr = &plantarchitecture_ptr->plant_instances.at(plantID).shoot_tree;

    // Determine the parent internode and petiole axes for rotation of the new phytomer
    vec3 parent_internode_axis;
    vec3 parent_petiole_axis;
    vec3 internode_base_position;
    if (phytomers.empty()) {
        // very first phytomer on shoot
        if (parent_shoot_ID == -1) {
            // very first shoot of the plant
            parent_internode_axis = make_vec3(0, 0, 1);
            parent_petiole_axis = make_vec3(0, -1, 0);
        } else {
            // first phytomer of a new shoot
            assert(parent_shoot_ID < shoot_tree_ptr->size() && parent_node_index < shoot_tree_ptr->at(parent_shoot_ID)->phytomers.size());
            parent_internode_axis = shoot_tree_ptr->at(parent_shoot_ID)->phytomers.at(parent_node_index)->getInternodeAxisVector(1.f);
            // If the parent phytomer has no petioles, create a ghost petiole perpendicular to the internode
            if (shoot_tree_ptr->at(parent_shoot_ID)->phytomers.at(parent_node_index)->petiole_vertices.empty()) {
                parent_petiole_axis = cross(parent_internode_axis, make_vec3(0, 0, 1));
                if (parent_petiole_axis.magnitude() < 0.01f) {
                    // Internode is nearly vertical
                    parent_petiole_axis = make_vec3(0, 1, 0);
                }
                parent_petiole_axis.normalize();
                // Rotate ghost petiole by cumulative phyllotactic angle to match phyllotactic patterning
                const float cumulative_rotation = shoot_tree_ptr->at(parent_shoot_ID)->phytomers.at(parent_node_index)->internode_phyllotactic_azimuth;
                parent_petiole_axis = rotatePointAboutLine(parent_petiole_axis, make_vec3(0, 0, 0), parent_internode_axis, cumulative_rotation);
            } else {
                parent_petiole_axis = shoot_tree_ptr->at(parent_shoot_ID)->phytomers.at(parent_node_index)->getPetioleAxisVector(0.f, parent_petiole_index);
            }
        }
        internode_base_position = base_position;
    } else {
        // additional phytomer being added to an existing shoot
        parent_internode_axis = phytomers.back()->getInternodeAxisVector(1.f);
        // If the parent phytomer has no petioles, create a ghost petiole perpendicular to the internode
        if (phytomers.back()->petiole_vertices.empty()) {
            parent_petiole_axis = cross(parent_internode_axis, make_vec3(0, 0, 1));
            if (parent_petiole_axis.magnitude() < 0.01f) {
                // Internode is nearly vertical
                parent_petiole_axis = make_vec3(0, 1, 0);
            }
            parent_petiole_axis.normalize();
            // Rotate ghost petiole by cumulative phyllotactic angle to match phyllotactic patterning
            const float cumulative_rotation = phytomers.back()->internode_phyllotactic_azimuth;
            parent_petiole_axis = rotatePointAboutLine(parent_petiole_axis, make_vec3(0, 0, 0), parent_internode_axis, cumulative_rotation);
        } else {
            parent_petiole_axis = phytomers.back()->getPetioleAxisVector(0.f, 0);
        }
        internode_base_position = shoot_internode_vertices.back().back();
    }

    std::shared_ptr<Phytomer> phytomer = std::make_shared<Phytomer>(phytomer_parameters, this, static_cast<uint>(phytomers.size()), parent_internode_axis, parent_petiole_axis, internode_base_position, this->base_rotation, internode_radius,
                                                                    internode_length_max, internode_length_scale_factor_fraction, leaf_scale_factor_fraction, rank, plantarchitecture_ptr, context_ptr, prescribed_internode);
    shoot_tree_ptr->at(ID)->phytomers.push_back(phytomer);
    phytomer = shoot_tree_ptr->at(ID)->phytomers.back(); // change to point to phytomer stored in shoot

    // Initialize phytomer vegetative bud types and state
    for (auto &petiole: phytomer->axillary_vegetative_buds) {
        // sample the bud shoot type
        std::string child_shoot_type_label = sampleChildShootType();
        for (auto &vbud: petiole) {
            phytomer->setVegetativeBudState(BUD_DORMANT, vbud);
            vbud.shoot_type_label = child_shoot_type_label;

            // if the shoot type does not require dormancy, bud should be set to active
            if (!shoot_parameters.growth_requires_dormancy) {
                if (plantarchitecture_ptr->carbon_model_enabled) {
                    if (sampleVegetativeBudBreak_carb(phytomer->shoot_index.x)) {
                        // randomly sample bud
                        phytomer->setVegetativeBudState(BUD_ACTIVE, vbud);
                    } else {
                        phytomer->setVegetativeBudState(BUD_DEAD, vbud);
                    }
                } else {
                    if (sampleVegetativeBudBreak(phytomer->shoot_index.x)) {
                        // randomly sample bud
                        phytomer->setVegetativeBudState(BUD_ACTIVE, vbud);
                    } else {
                        phytomer->setVegetativeBudState(BUD_DEAD, vbud);
                    }
                }
            }
        }
    }

    // Initialize phytomer floral bud types and state
    uint petiole_index = 0;
    for (auto &petiole: phytomer->floral_buds) {
        uint bud_index = 0;
        for (auto &fbud: petiole) {
            // Set state of phytomer buds
            phytomer->setFloralBudState(BUD_DORMANT, fbud);

            // if the shoot type does not require dormancy, bud should be set to active
            if (!shoot_parameters.flowers_require_dormancy && fbud.state != BUD_DEAD) {
                phytomer->setFloralBudState(BUD_ACTIVE, fbud);
            }

            fbud.parent_index = petiole_index;
            fbud.bud_index = bud_index;

            bud_index++;
        }
        petiole_index++;
    }

    // Update the downstream leaf area for all upstream phytomers
    propagateDownstreamLeafArea(this, phytomer->shoot_index.x, phytomer->getLeafArea());

    // Set output object data 'age'
    phytomer->age = 0;
    if (plantarchitecture_ptr->build_context_geometry_internode && context_ptr->doesObjectExist(internode_tube_objID)) {
        //\todo This really only needs to be done once when the shoot is first created.
        if (plantarchitecture_ptr->output_object_data.at("age")) {
            context_ptr->setObjectData(internode_tube_objID, "age", phytomer->age);
        }
        if (plantarchitecture_ptr->output_object_data.at("rank")) {
            context_ptr->setObjectData(internode_tube_objID, "rank", rank);
        }
        if (plantarchitecture_ptr->output_object_data.at("plantID")) {
            context_ptr->setObjectData(internode_tube_objID, "plantID", (int) plantID);
        }
        if (plantarchitecture_ptr->output_object_data.at("plant_name")) {
            context_ptr->setObjectData(internode_tube_objID, "plant_name", plantarchitecture_ptr->plant_instances.at(plantID).plant_name);
        }
    }
    if (plantarchitecture_ptr->build_context_geometry_petiole) {
        const std::vector<uint> petiole_objIDs_existing = phytomer->getExistingPetioleObjIDs();
        if (plantarchitecture_ptr->output_object_data.at("age")) {
            context_ptr->setObjectData(petiole_objIDs_existing, "age", phytomer->age);
        }
        if (plantarchitecture_ptr->output_object_data.at("rank")) {
            context_ptr->setObjectData(petiole_objIDs_existing, "rank", phytomer->rank);
        }
        if (plantarchitecture_ptr->output_object_data.at("plantID")) {
            context_ptr->setObjectData(petiole_objIDs_existing, "plantID", (int) plantID);
        }
        if (plantarchitecture_ptr->output_object_data.at("plant_name")) {
            context_ptr->setObjectData(petiole_objIDs_existing, "plant_name", plantarchitecture_ptr->plant_instances.at(plantID).plant_name);
        }
    }
    if (plantarchitecture_ptr->output_object_data.at("age")) {
        context_ptr->setObjectData(phytomer->leaf_objIDs, "age", phytomer->age);
    }
    if (plantarchitecture_ptr->output_object_data.at("rank")) {
        context_ptr->setObjectData(phytomer->leaf_objIDs, "rank", phytomer->rank);
    }
    phytomer->updateLeafTextureStage();
    if (plantarchitecture_ptr->output_object_data.at("plantID")) {
        context_ptr->setObjectData(phytomer->leaf_objIDs, "plantID", (int) plantID);
    }
    if (plantarchitecture_ptr->output_object_data.at("plant_name")) {
        context_ptr->setObjectData(phytomer->leaf_objIDs, "plant_name", plantarchitecture_ptr->plant_instances.at(plantID).plant_name);
    }

    if (plantarchitecture_ptr->output_object_data.at("leafID")) {
        for (auto &petiole: phytomer->leaf_objIDs) {
            for (uint objID: petiole) {
                context_ptr->setObjectData(objID, "leafID", (int) objID);
            }
        }
    }

    // A prescribed internode describes wood that already exists, so the phytomer creation function does not
    // get to resize it. The function still runs -- species use it to set leaf scale, flowering and more -- but
    // whatever it does to the measured internode's length is undone below. Library creation functions rescale
    // the internode target length by node position or plant age, which either shrank reconstructed wood below
    // the geometry it was measured from, or left its elongation fraction under 1 so that measured wood quietly
    // started elongating on the next timestep.
    const size_t prescribed_phytomer_index = shoot_tree_ptr->at(ID)->phytomers.size() - 1;
    std::vector<vec3> measured_internode_vertices;
    std::vector<float> measured_internode_radii;
    float measured_internode_length_max = 0;
    if (prescribed_internode != nullptr) {
        measured_internode_vertices = shoot_tree_ptr->at(ID)->shoot_internode_vertices.at(prescribed_phytomer_index);
        measured_internode_radii = shoot_tree_ptr->at(ID)->shoot_internode_radii.at(prescribed_phytomer_index);
        measured_internode_length_max = phytomer->internode_length_max;
    }

    if (phytomer_parameters.phytomer_creation_function != nullptr) {
        PlantArchitecture::PhytomerCallbackScope callback_scope(plantarchitecture_ptr);
        // The phytomer's own position along the shoot. current_node_number is not: when a shoot is created with its phytomers already built, it holds the final node count for every one of them.
        phytomer_parameters.phytomer_creation_function(phytomer, uint(phytomer->shoot_index.x), this->parent_node_index, shoot_parameters.max_nodes.val(), plantarchitecture_ptr->plant_instances.at(plantID).current_age);
    }

    if (prescribed_internode != nullptr && (phytomer->internode_length_max != measured_internode_length_max || phytomer->current_internode_scale_factor != 1.f)) {
        auto &prescribed_shoot = shoot_tree_ptr->at(ID);
        prescribed_shoot->shoot_internode_vertices.at(prescribed_phytomer_index) = measured_internode_vertices;
        prescribed_shoot->shoot_internode_radii.at(prescribed_phytomer_index) = measured_internode_radii;
        phytomer->internode_length_max = measured_internode_length_max;
        phytomer->current_internode_scale_factor = 1.f;
        prescribed_shoot->updateShootNodes(true);
    }

    return (int) phytomers.size() - 1;
}

void Shoot::wakeFloralBuds() {
    for (auto &phytomer: phytomers) {
        for (auto &petiole: phytomer->floral_buds) {
            for (auto &fbud: petiole) {
                // A dead bud stays dead, terminal or not. The terminal cluster of this spring was added dormant when the shoot went dormant,
                // so it is woken here with the rest; a dead terminal bud is either a past season's spent cluster, left behind on the shoot as
                // it grew on, or one that was deliberately removed, and neither may flower again.
                if (fbud.state != BUD_DEAD) {
                    phytomer->setFloralBudState(BUD_ACTIVE, fbud);
                }
                fbud.time_counter = 0;
            }
        }
    }
    floral_buds_awake = true;
}

void Shoot::breakDormancy() {
    // advanceTime() wakes the floral buds when the plant's dormancy breaks, which can be before this shoot breaks vegetative dormancy. Waking them a second time would restart the clocks of buds already on
    // their way to flowering.
    if (!isdormant || !floral_buds_awake) {
        wakeFloralBuds();
    }
    isdormant = false;

    int phytomer_ind = 0;
    for (auto &phytomer: phytomers) {
        for (auto &petiole: phytomer->axillary_vegetative_buds) {
            for (auto &vbud: petiole) {
                if (vbud.state != BUD_DEAD) {
                    if (plantarchitecture_ptr->carbon_model_enabled) {
                        if (sampleVegetativeBudBreak_carb(phytomer_ind)) {
                            // randomly sample bud
                            phytomer->setVegetativeBudState(BUD_ACTIVE, vbud);
                        } else {
                            phytomer->setVegetativeBudState(BUD_DEAD, vbud);
                        }
                    } else {
                        if (sampleVegetativeBudBreak(phytomer_ind)) {
                            // randomly sample bud
                            phytomer->setVegetativeBudState(BUD_ACTIVE, vbud);
                        } else {
                            phytomer->setVegetativeBudState(BUD_DEAD, vbud);
                        }
                    }
                }
            }
        }

        phytomer->isdormant = false;
        phytomer_ind++;
    }
}

void Shoot::makeDormant() {
    isdormant = true;
    floral_buds_awake = false;
    budbreak_delay = 0;
    dormancy_cycles++;
    nodes_this_season = 0;

    for (auto &phytomer: phytomers) {
        for (auto &petiole: phytomer->floral_buds) {
            // all currently active lateral buds die at dormancy
            for (auto &fbud: petiole) {
                if (fbud.state != BUD_DORMANT) {
                    phytomer->setFloralBudState(BUD_DEAD, fbud);
                }
            }
        }
        for (auto &petiole: phytomer->axillary_vegetative_buds) {
            for (auto &vbud: petiole) {
                if (vbud.state != BUD_DORMANT) {
                    phytomer->setVegetativeBudState(BUD_DEAD, vbud);
                }
            }
        }
        if (!plantarchitecture_ptr->plant_instances.at(plantID).is_evergreen) {
            phytomer->removeLeaf();
        }
        phytomer->isdormant = true;
    }

    if (meristem_is_alive && shoot_parameters.flowers_require_dormancy && shoot_parameters.max_terminal_floral_buds.val() > 0) {
        addTerminalFloralBud();
    }
}

void Shoot::terminateApicalBud() {
    this->meristem_is_alive = false;
    this->phyllochron_counter = 0;
}

void Shoot::terminateAxillaryVegetativeBuds() {
    for (auto &phytomer: phytomers) {
        for (auto &petiole: phytomer->axillary_vegetative_buds) {
            for (auto &vbud: petiole) {
                phytomer->setVegetativeBudState(BUD_DEAD, vbud);
            }
        }
    }
}

void Shoot::addTerminalFloralBud() {
    int Nbuds = shoot_parameters.max_terminal_floral_buds.val();
    for (int bud = 0; bud < Nbuds; bud++) {
        FloralBud bud_new;
        bud_new.isterminal = true;
        bud_new.parent_index = 0;
        bud_new.bud_index = bud;
        bud_new.base_position = shoot_internode_vertices.back().back();
        float pitch_adjustment = 0;
        if (Nbuds > 1) {
            pitch_adjustment = deg2rad(30);
        }
        float yaw_adjustment = static_cast<float>(bud_new.bud_index) * 2.f * PI_F / float(Nbuds);
        //-0.25f * PI_F + bud_new.bud_index * 0.5f * PI_F / float(Nbuds);
        bud_new.base_rotation = make_AxisRotation(pitch_adjustment, yaw_adjustment, 0);
        bud_new.bending_axis = make_vec3(1, 0, 0);

        phytomers.back()->floral_buds.push_back({bud_new});
    }

    shoot_parameters.max_terminal_floral_buds.resample();
}

float Shoot::calculateShootInternodeVolume() const {
    float shoot_volume = 0;

    for (int p = 0; p < phytomers.size(); p++) {
        float phytomer_volume = phytomers.at(p)->calculatePhytomerVolume(p);
        shoot_volume += phytomer_volume;
    }
    return shoot_volume;
}

float Shoot::calculateShootLength() const {
    float shoot_length = 0;
    for (const auto &phytomer: phytomers) {
        shoot_length += phytomer->getInternodeLength();
    }
    return shoot_length;
}

//! Direction in which a child shoot's base is displaced off its parent's axis.
/**
 * A child shoot is seated one parent radius off the parent's axis so that it emerges from the parent's
 * surface rather than from inside it. The side of the parent to displace toward is taken from the parent's
 * petiole where there is one, and otherwise from the child's own base rotation. In both cases only the
 * component perpendicular to the parent's axis is kept: the offset has to clear the parent's surface, and
 * a petiole or a child axis that leans along the stem would otherwise displace the base up the stem
 * instead of out of it.
 *
 * Both addChildShoot(), which establishes the offset, and Shoot::updateShootNodes(), which has to
 * re-apply it whenever the parent's nodes are rebuilt, resolve the direction through here so the two
 * cannot disagree.
 *
 * \param[in] parent_shoot Shoot the child is attached to.
 * \param[in] parent_node_index Node of the parent the child is attached to.
 * \param[in] petiole_index Index of the petiole within that node the child is attached to.
 * \param[in] parent_internode_axis Axis of the parent internode at the attachment node.
 * \param[in] shoot_base_rotation Base rotation of the child shoot.
 * \return Unit vector pointing away from the parent's axis.
 */
static helios::vec3 childShootOutwardAxis(const std::shared_ptr<Shoot> &parent_shoot, uint parent_node_index, uint petiole_index, const helios::vec3 &parent_internode_axis, const AxisRotation &shoot_base_rotation) {

    const vec3 nullorigin = make_vec3(0, 0, 0);

    // The "ghost petiole" a petiole-free phytomer would have, matching what Shoot::appendPhytomer()
    // constructs. It also serves as the reference frame the base rotation's pitch is measured against.
    vec3 parent_petiole_axis = cross(parent_internode_axis, make_vec3(0, 0, 1));
    if (parent_petiole_axis.magnitude() < 0.01f) {
        // parent internode is nearly vertical
        parent_petiole_axis = make_vec3(0, 1, 0);
    }
    parent_petiole_axis.normalize();
    parent_petiole_axis = rotatePointAboutLine(parent_petiole_axis, nullorigin, parent_internode_axis, parent_shoot->phytomers.at(parent_node_index)->internode_phyllotactic_azimuth);

    if (!parent_shoot->phytomers.at(parent_node_index)->petiole_vertices.empty()) {
        // The petiole gives the side of the parent the child grows out of, but not a radial direction: a
        // petiole leaves the stem at its own pitch, which for many species is far from perpendicular (a
        // soybean petiole sits about 22 degrees off the stem). Displacing along the raw petiole axis would
        // therefore push the child mostly UP the parent rather than out of its surface, lifting it clear of
        // the node it attaches to and leaving the petiole exposed through the gap. Keep only the component
        // perpendicular to the parent, which is where the child actually crosses the parent's surface.
        const vec3 petiole_axis = parent_shoot->phytomers.at(parent_node_index)->getPetioleAxisVector(0, petiole_index);
        vec3 petiole_outward_axis = petiole_axis - (petiole_axis * parent_internode_axis) * parent_internode_axis;
        if (petiole_outward_axis.magnitude() < 1e-6f) {
            // The petiole runs straight along the parent axis, so it indicates no side. Fall back to the
            // ghost-petiole reference frame, which is perpendicular to the parent by construction.
            return parent_petiole_axis;
        }
        petiole_outward_axis.normalize();
        return petiole_outward_axis;
    }

    // No petiole to displace along, so reproduce the rotation applied to the child's first internode
    // (roll, then pitch about the base pitch axis, then yaw) and keep the part perpendicular to the
    // parent, which is where the child crosses the parent's surface.
    vec3 child_axis = parent_internode_axis;
    if (shoot_base_rotation.roll != 0.f) {
        child_axis = rotatePointAboutLine(child_axis, nullorigin, parent_internode_axis, shoot_base_rotation.roll);
    }
    if (shoot_base_rotation.pitch != 0.f) {
        const vec3 base_pitch_axis = -1.f * cross(parent_internode_axis, parent_petiole_axis);
        child_axis = rotatePointAboutLine(child_axis, nullorigin, base_pitch_axis, -shoot_base_rotation.pitch);
    }
    if (shoot_base_rotation.yaw != 0.f) {
        child_axis = rotatePointAboutLine(child_axis, nullorigin, parent_internode_axis, shoot_base_rotation.yaw);
    }

    vec3 outward_axis = child_axis - (child_axis * parent_internode_axis) * parent_internode_axis;
    if (outward_axis.magnitude() < 1e-6f) {
        // The child leaves straight along the parent axis, so it has no preferred side.
        return parent_petiole_axis;
    }
    outward_axis.normalize();
    return outward_axis;
}

void Shoot::updateShootNodes(bool update_context_geometry) {
    // A pruned shoot is left in the shoot_tree as an empty shell: its phytomers and internode vertices
    // were cleared (see Phytomer::deletePhytomer). It is still reachable here through the parent's childIDs
    // recursion below, so bail out before dereferencing the now-empty shoot_internode_vertices. All
    // descendants of a pruned shoot are likewise empty, so skipping the child recursion loses nothing.
    // Note: test phytomers rather than internode_tube_objID existence, since the tube object is legitimately
    // absent when internode context geometry is disabled (build_context_geometry_internode == false).
    if (phytomers.empty()) {
        return;
    }

    // make shoot origin consistent with parent shoot node position
    if (parent_shoot_ID >= 0) {
        // only if not the base shoot

        auto parent_shoot = plantarchitecture_ptr->plant_instances.at(plantID).shoot_tree.at(parent_shoot_ID);

        const vec3 current_origin = shoot_internode_vertices.front().front();
        const vec3 parent_node_position = parent_shoot->shoot_internode_vertices.at(this->parent_node_index).back();

        // Re-apply the outward offset addChildShoot() gave this shoot when it was created, so that the
        // branch keeps emerging from the surface of its parent rather than from the parent's axis.
        // Without this the offset is discarded the first time the parent's nodes are rebuilt, which
        // happens on every timestep, and the correction cascades to every descendant.
        //
        // Recovering the offset direction means reproducing the child's base rotation, which costs far
        // more than the node loop it feeds, and the direction only changes when the parent's own axis
        // turns. Cache the offset and re-derive it only when the parent internode has moved, turned or
        // thickened; on a timestep where this part of the plant is static, the cached value reproduces
        // the current origin exactly and nothing is written at all.
        //
        // The offset applies only to a lateral branch, which has to clear the parent's surface. A shoot
        // created by appendShoot() continues the parent's axis from its tip, so it belongs on the axis
        // and gets no offset at all; displacing it would shunt the continuation sideways by nearly a
        // stem radius, growing as the stem thickens. addChildShoot() and addShootFromNodePositions()
        // both seat their bases through childShootOutwardAxis() precisely so that this call reproduces
        // what they built and nothing moves.
        const float parent_radius = parent_shoot->phytomers.at(this->parent_node_index)->getInternodeRadius(1.f);
        const vec3 parent_internode_axis = parent_shoot->phytomers.at(this->parent_node_index)->getInternodeAxisVector(1.f);

        if (this->is_axis_continuation) {
            cached_base_offset = make_vec3(0, 0, 0);
        } else if ((parent_internode_axis - last_parent_internode_axis).magnitude() > 1e-7f || std::fabs(parent_radius - last_parent_node_radius) > 1e-9f) {
            vec3 outward_axis;
            bool outward_axis_carried = false;
            if (base_offset_pinned && cached_base_offset.magnitude() > 0.f && last_parent_internode_axis.magnitude() < 2.f) {
                // The shoot keeps the side of the parent it is on (see base_offset_pinned). The offset is turned with the parent, by the rotation that carries the parent's old direction onto its new
                // one, and what is left of it along the parent is taken out so that it still points straight out of the parent's surface.
                outward_axis = cached_base_offset;
                const vec3 turn_axis = cross(last_parent_internode_axis, parent_internode_axis);
                const float turn_angle = std::atan2(turn_axis.magnitude(), last_parent_internode_axis * parent_internode_axis);
                if (turn_angle > 1e-7f && turn_axis.magnitude() > 0.f) {
                    outward_axis = rotatePointAboutLine(outward_axis, make_vec3(0, 0, 0), normalize(turn_axis), turn_angle);
                }
                outward_axis = outward_axis - (outward_axis * parent_internode_axis) * parent_internode_axis;
                if (outward_axis.magnitude() > 1e-9f) {
                    outward_axis.normalize();
                    outward_axis_carried = true;
                }
            }
            if (!outward_axis_carried) {
                outward_axis = childShootOutwardAxis(parent_shoot, this->parent_node_index, this->parent_petiole_index, parent_internode_axis, this->base_rotation);
            }
            cached_base_offset = 0.9f * outward_axis * parent_radius;
            last_parent_internode_axis = parent_internode_axis;
            last_parent_node_radius = parent_radius;
        }

        const vec3 updated_origin = parent_node_position + cached_base_offset;

        // Compare against a tolerance rather than exactly zero. The origin is now the sum of a node
        // position and a rotated offset, so re-deriving it reproduces float rounding rather than the
        // identical value, and an exact test would rewrite every child's nodes on every call. A micron
        // is far below any length the model works in.
        const vec3 shift = updated_origin - current_origin;
        if (shift.magnitude() > 1e-6f) {
            for (auto &phytomer: shoot_internode_vertices) {
                for (vec3 &node: phytomer) {
                    node += shift;
                }
            }
        }
    }

    if (update_context_geometry && plantarchitecture_ptr->build_context_geometry_internode && context_ptr->doesObjectExist(internode_tube_objID)) {
        context_ptr->setTubeRadii(internode_tube_objID, flatten(shoot_internode_radii));
        context_ptr->setTubeNodes(internode_tube_objID, flatten(shoot_internode_vertices));
    }

    // update petiole/leaf positions
    for (int p = 0; p < phytomers.size(); p++) {
        vec3 petiole_base = shoot_internode_vertices.at(p).back();
        if (parent_shoot_ID >= 0) {
            // shift petiole base outward by the parent internode radius
            auto parent_shoot = plantarchitecture_ptr->plant_instances.at(plantID).shoot_tree.at(parent_shoot_ID);
            //            petiole_base += radial_outward_axis * parent_shoot->shoot_internode_radii.at(this->parent_node_index).back();
        }
        phytomers.at(p)->setPetioleBase(petiole_base);
    }

    // update child shoot origins
    for (const auto &node: childIDs) {
        for (int child_shoot_ID: node.second) {
            plantarchitecture_ptr->plant_instances.at(plantID).shoot_tree.at(child_shoot_ID)->updateShootNodes(update_context_geometry);
        }
    }
}

helios::vec3 Shoot::getShootAxisVector(float shoot_fraction) const {
    uint phytomer_count = this->phytomers.size();

    uint phytomer_index = 0;
    if (shoot_fraction > 0) {
        phytomer_index = std::ceil(shoot_fraction * float(phytomer_count)) - 1;
    }

    assert(phytomer_index < phytomer_count);

    return this->phytomers.at(phytomer_index)->getInternodeAxisVector(0.5);
}

void Shoot::propagateDownstreamLeafArea(const Shoot *shoot, uint node_index, float leaf_area) {
    for (int i = node_index; i >= 0; i--) {
        shoot->phytomers.at(i)->downstream_leaf_area += leaf_area;
        shoot->phytomers.at(i)->downstream_leaf_area = std::max(0.f, shoot->phytomers.at(i)->downstream_leaf_area);
    }

    if (shoot->parent_shoot_ID >= 0) {
        Shoot *parent_shoot = plantarchitecture_ptr->plant_instances.at(shoot->plantID).shoot_tree.at(shoot->parent_shoot_ID).get();
        propagateDownstreamLeafArea(parent_shoot, shoot->parent_node_index, leaf_area);
    }
}


float Shoot::sumShootLeafArea(uint start_node_index) const {
    // A pruned shoot has no phytomers and so no leaf area. Without this the range check below
    // rejects start_node_index 0 (0 >= 0) and reports it as a caller error.
    if (isPruned()) {
        return 0.f;
    }
    if (start_node_index >= phytomers.size()) {
        helios_runtime_error("ERROR (Shoot::sumShootLeafArea): Start node index out of range.");
    }

    float area = 0;

    for (uint p = start_node_index; p < phytomers.size(); p++) {
        // sum up leaves directly connected to this shoot
        auto phytomer = phytomers.at(p);
        for (auto &petiole: phytomer->leaf_objIDs) {
            for (uint objID: petiole) {
                if (context_ptr->doesObjectExist(objID)) {
                    area += plantarchitecture_ptr->getLeafBladeArea(objID);
                }
            }
        }

        // call recursively for child shoots
        if (childIDs.find(p) != childIDs.end()) {
            for (int child_shoot_ID: childIDs.at(p)) {
                area += plantarchitecture_ptr->plant_instances.at(plantID).shoot_tree.at(child_shoot_ID)->sumShootLeafArea(0);
            }
        }
    }

    return area;
}


float Shoot::refreshDownstreamInflorescenceArea() {
    // Inflorescence area cannot be accumulated the way downstream_leaf_area is, because a fruit or panicle keeps growing after it is created -- it starts at a quarter scale and expands -- so a value
    // banked once when the floral bud opened would describe a structure the plant no longer has. It is therefore recomputed, but once per shoot per time step rather than once per node.
    //
    // The sums are built by a single sweep from the shoot tip downward, so that the running total is carried from one node to the next: the value at node p is this phytomer's own inflorescence area plus
    // the value already computed at node p+1. Summing the suffix independently at every node instead -- which is what the original on-demand form did, once per node from the girth loop -- re-walks the
    // whole shoot and every subtree hanging off it for each node in turn, making the cost quadratic in phytomer count and re-visiting a deep subtree once per ancestor node. On a mature branched fruiting
    // plant that dominated the entire growth step.
    if (isPruned()) {
        return 0.f;
    }

    float running_total = 0;

    for (int p = static_cast<int>(phytomers.size()) - 1; p >= 0; p--) {
        // Only an inflorescence borne on the stem's own axis is a load the stem is sized by -- see Phytomer::inflorescenceLoadsStem(). The area of a lateral flower cluster is real, and getInflorescenceArea()
        // still reports it; it just is not what sets the girth of the branch it hangs from.
        if (phytomers.at(p)->inflorescenceLoadsStem()) {
            running_total += phytomers.at(p)->getInflorescenceArea();
        }

        // Inflorescences borne on child shoots load this shoot too, so they are counted the same way sumShootLeafArea() counts their leaves. Each child subtree is visited exactly once here, and its own
        // cached total is refreshed by the same recursion.
        if (childIDs.find(p) != childIDs.end()) {
            for (int child_shoot_ID: childIDs.at(p)) {
                running_total += plantarchitecture_ptr->plant_instances.at(plantID).shoot_tree.at(child_shoot_ID)->refreshDownstreamInflorescenceArea();
            }
        }

        phytomers.at(p)->downstream_inflorescence_area = running_total;
    }

    return running_total;
}

float Shoot::sumDownstreamInflorescenceArea(uint start_node_index) const {
    if (isPruned() || start_node_index >= phytomers.size()) {
        return 0.f;
    }

    return phytomers.at(start_node_index)->downstream_inflorescence_area;
}


float Shoot::sumChildVolume(uint start_node_index) const {
    // A pruned shoot has no phytomers and so no child shoots. See the note in sumShootLeafArea().
    if (isPruned()) {
        return 0.f;
    }
    if (start_node_index >= phytomers.size()) {
        helios_runtime_error("ERROR (Shoot::sumChildVolume): Start node index out of range.");
    }

    float volume = 0;

    for (uint p = start_node_index; p < phytomers.size(); p++) {
        // call recursively for child shoots
        if (childIDs.find(p) != childIDs.end()) {
            for (int child_shoot_ID: childIDs.at(p)) {
                volume += plantarchitecture_ptr->plant_instances.at(plantID).shoot_tree.at(child_shoot_ID)->calculateShootInternodeVolume();
            }
        }
    }

    return volume;
}

namespace {
    //! Create the floral buds of one petiole of a phytomer, or of the node of a phytomer without petioles, all sitting at the tip of its internode
    /**
     * \param[in,out] max_floral_buds_per_petiole Number of buds to create; it is resampled for the next petiole.
     * \param[in] parent_index Index of the petiole the buds are filed under.
     * \param[in] petiole_count Number of petioles whose vegetative buds have been created so far, this one included.
     * \param[in] base_position Position of the buds (the tip of the internode).
     * \param[in] bending_axis Axis about which the shoot bends.
     * \return The new floral buds.
     */
    std::vector<FloralBud> createPetioleFloralBuds(RandomParameter_int &max_floral_buds_per_petiole, uint parent_index, size_t petiole_count, const vec3 &base_position, const vec3 &bending_axis) {
        std::vector<FloralBud> floral_buds;
        floral_buds.resize(max_floral_buds_per_petiole.val());
        max_floral_buds_per_petiole.resample();

        for (uint bud_index = 0; bud_index < floral_buds.size(); bud_index++) {
            FloralBud &fbud = floral_buds.at(bud_index);
            fbud.bud_index = bud_index;
            fbud.parent_index = parent_index;
            const float pitch_adjustment = float(bud_index) * 0.1f * PI_F / float(petiole_count);
            const float yaw_adjustment = -0.25f * PI_F + float(bud_index) * 0.5f * PI_F / float(petiole_count);
            fbud.base_rotation = make_AxisRotation(pitch_adjustment, yaw_adjustment, 0);
            fbud.base_position = base_position;
            fbud.bending_axis = bending_axis;
        }
        return floral_buds;
    }
} // namespace

Phytomer::Phytomer(const PhytomerParameters &params, Shoot *parent_shoot, uint phytomer_index, const helios::vec3 &parent_internode_axis, const helios::vec3 &parent_petiole_axis, helios::vec3 internode_base_origin,
                   const AxisRotation &shoot_base_rotation, float internode_radius, float internode_length_max, float internode_length_scale_factor_fraction, float leaf_scale_factor_fraction, uint rank, PlantArchitecture *plantarchitecture_ptr,
                   helios::Context *context_ptr, const PrescribedInternode *prescribed_internode) : rank(rank), context_ptr(context_ptr), plantarchitecture_ptr(plantarchitecture_ptr) {
    plantarchitecture_ptr->invalidateOrganIndex();
    this->phytomer_parameters = params;
    // Assignment copies without resampling, so the per-phytomer draw of every distributed parameter happens explicitly here.
    this->phytomer_parameters.resample();

    ShootParameters parent_shoot_parameters = parent_shoot->shoot_parameters;

    this->internode_radius_initial = internode_radius;
    this->internode_length_max = internode_length_max;
    this->shoot_index = make_int3(phytomer_index, parent_shoot->current_node_number, parent_shoot_parameters.max_nodes.val());
    //.x is the index of the phytomer along the shoot, .y is the current number of phytomers on the parent shoot, .z is the maximum number of phytomers on the parent shoot.
    this->rank = parent_shoot->rank;
    this->plantID = parent_shoot->plantID;
    this->parent_shoot_ID = parent_shoot->ID;
    this->parent_shoot_ptr = parent_shoot;

    // Note: build_context_geometry_petiole and build_context_geometry_peduncle are Phytomer members
    // (not locals), so that the decision made here at construction is the same one consulted later
    // when the geometry is deleted or transformed. Declaring locals of the same name here would
    // shadow the members and leave them permanently at their default of true.
    bool build_context_geometry_internode = plantarchitecture_ptr->build_context_geometry_internode;
    this->build_context_geometry_petiole = plantarchitecture_ptr->build_context_geometry_petiole;
    this->build_context_geometry_peduncle = plantarchitecture_ptr->build_context_geometry_peduncle;

    // Number of longitudinal segments for internode and petiole
    // if Ndiv=0, use Ndiv=1 (but don't add any primitives to Context)
    uint Ndiv_internode_length = std::max(uint(1), phytomer_parameters.internode.length_segments);
    uint Ndiv_internode_radius = std::max(uint(3), phytomer_parameters.internode.radial_subdivisions);
    uint Ndiv_petiole_length = std::max(uint(1), phytomer_parameters.petiole.length_segments);
    uint Ndiv_petiole_radius = std::max(uint(3), phytomer_parameters.petiole.radial_subdivisions);

    // Flags to determine whether internode geometry should be built in the Context. Not building all geometry can save memory and computation time.
    if (phytomer_parameters.internode.length_segments == 0 || phytomer_parameters.internode.radial_subdivisions < 3) {
        build_context_geometry_internode = false;
    }
    if (phytomer_parameters.petiole.length_segments == 0 || phytomer_parameters.petiole.radial_subdivisions < 3) {
        build_context_geometry_petiole = false;
    }

    if (phytomer_parameters.petiole.petioles_per_internode == 0) {
        // Allow 0 petioles per internode, but ensure no leaves are created
        build_context_geometry_petiole = false;
        phytomer_parameters.leaf.leaves_per_petiole = 0;
    }

    if (phytomer_parameters.petiole.petioles_per_internode < 0) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer): Number of petioles per internode cannot be negative.");
    }

    current_internode_scale_factor = internode_length_scale_factor_fraction;
    current_leaf_scale_factor.resize(phytomer_parameters.petiole.petioles_per_internode);
    std::fill(current_leaf_scale_factor.begin(), current_leaf_scale_factor.end(), leaf_scale_factor_fraction);
    // The petiole starts at the same fraction as the leaf it carries; the two only separate as the phytomer grows, and
    // only for a shoot type that gives its leaves an expansion rate of their own.
    current_petiole_scale_factor.resize(phytomer_parameters.petiole.petioles_per_internode);
    std::fill(current_petiole_scale_factor.begin(), current_petiole_scale_factor.end(), leaf_scale_factor_fraction);

    if (internode_radius == 0.f) {
        internode_radius = MIN_TUBE_RADIUS_FOR_GEOMETRY;
    }

    // A prescribed internode describes wood that already exists, so it is built at its measured length
    // rather than at a fraction of a target length. Overriding these here (rather than at the call site)
    // keeps the two lengths consistent with current_internode_scale_factor below, which is what exempts
    // the internode from further elongation in advanceTime().
    if (prescribed_internode != nullptr) {
        internode_length_max = (prescribed_internode->tip_node - prescribed_internode->base_node).magnitude();
        this->internode_length_max = internode_length_max;
        internode_length_scale_factor_fraction = 1.f;
        current_internode_scale_factor = 1.f;
        internode_base_origin = prescribed_internode->base_node;
        internode_radius = prescribed_internode->base_radius;
        this->internode_radius_initial = internode_radius;
    }

    // Initialize internode variables
    float internode_length = internode_length_scale_factor_fraction * internode_length_max;
    float dr_internode = internode_length / float(phytomer_parameters.internode.length_segments);
    float dr_internode_max = internode_length_max / float(phytomer_parameters.internode.length_segments);
    std::vector<vec3> phytomer_internode_vertices;
    std::vector<float> phytomer_internode_radii;
    phytomer_internode_vertices.resize(Ndiv_internode_length + 1);
    phytomer_internode_vertices.at(0) = internode_base_origin;
    phytomer_internode_radii.resize(Ndiv_internode_length + 1);
    phytomer_internode_radii.at(0) = internode_radius;
    internode_pitch = deg2rad(phytomer_parameters.internode.pitch.val());
    internode_phyllotactic_angle = deg2rad(phytomer_parameters.internode.phyllotactic_angle.val());
    // The first phytomer of a shoot is not rotated (the petiole-bearing path below rotates only when phytomer_index != 0),
    // so it sits at zero and every later phytomer adds its own angle to the one before it.
    internode_phyllotactic_azimuth = (phytomer_index == 0 || parent_shoot->phytomers.empty()) ? 0.f : parent_shoot->phytomers.back()->internode_phyllotactic_azimuth + internode_phyllotactic_angle;

    // initialize petiole variables
    petiole_length.resize(phytomer_parameters.petiole.petioles_per_internode);
    petiole_length_max.resize(phytomer_parameters.petiole.petioles_per_internode);
    petiole_vertices.resize(phytomer_parameters.petiole.petioles_per_internode);
    petiole_radii.resize(phytomer_parameters.petiole.petioles_per_internode);

    // initialize peduncle vertices and radii storage (will be resized when floral buds are added)
    peduncle_vertices.resize(phytomer_parameters.petiole.petioles_per_internode);
    peduncle_radii.resize(phytomer_parameters.petiole.petioles_per_internode);
    peduncle_length.resize(phytomer_parameters.petiole.petioles_per_internode);
    peduncle_radius.resize(phytomer_parameters.petiole.petioles_per_internode);
    peduncle_pitch.resize(phytomer_parameters.petiole.petioles_per_internode);
    peduncle_curvature.resize(phytomer_parameters.petiole.petioles_per_internode);
    peduncle_roll.resize(phytomer_parameters.petiole.petioles_per_internode);
    peduncle_yaw.resize(phytomer_parameters.petiole.petioles_per_internode);
    petiole_pitch.resize(phytomer_parameters.petiole.petioles_per_internode);
    petiole_curvature.resize(phytomer_parameters.petiole.petioles_per_internode);
    petiole_taper.resize(phytomer_parameters.petiole.petioles_per_internode);
    petiole_axis_initial.resize(phytomer_parameters.petiole.petioles_per_internode);
    petiole_rotation_axis.resize(phytomer_parameters.petiole.petioles_per_internode);
    std::vector<float> dr_petiole(phytomer_parameters.petiole.petioles_per_internode);
    std::vector<float> dr_petiole_max(phytomer_parameters.petiole.petioles_per_internode);
    // Per-petiole flag: if either radius or length is zero, suppress the petiole tube geometry but still compute vertices for leaf orientation
    std::vector<bool> suppress_petiole_geometry(phytomer_parameters.petiole.petioles_per_internode, false);
    // A length of exactly zero means there is no petiole: the leaf sits on the stem and is posed from the leaf parameters alone.
    leaf_is_sessile = phytomer_parameters.petiole.length.val() == 0.f;
    for (int p = 0; p < phytomer_parameters.petiole.petioles_per_internode; p++) {
        petiole_vertices.at(p).resize(Ndiv_petiole_length + 1);
        petiole_radii.at(p).resize(Ndiv_petiole_length + 1);

        suppress_petiole_geometry.at(p) = (phytomer_parameters.petiole.radius.val() <= 0.f || phytomer_parameters.petiole.length.val() <= 0.f);

        // Recorded rather than read back from the parameter later: the draw is resampled once every petiole on this
        // phytomer has been built, so consulting petiole.length again would give the length of some other phytomer's
        // petiole. PlantArchitecture::advanceTime() measures each elongation step against this.
        petiole_length_max.at(p) = phytomer_parameters.petiole.length.val();
        petiole_length.at(p) = leaf_scale_factor_fraction * petiole_length_max.at(p);
        if (petiole_length.at(p) <= 0.f) {
            // A petiole whose length parameter is zero or negative still needs a centerline, because that is what its
            // leaves are oriented from, so it is given the shortest length the tube builder will accept. It is treated
            // as already fully elongated: there is no target length for it to grow into.
            petiole_length.at(p) = MIN_TUBE_LENGTH_FOR_GEOMETRY;
            petiole_length_max.at(p) = MIN_TUBE_LENGTH_FOR_GEOMETRY;
            current_petiole_scale_factor.at(p) = 1.f;
        }
        dr_petiole.at(p) = petiole_length.at(p) / float(phytomer_parameters.petiole.length_segments);
        dr_petiole_max.at(p) = phytomer_parameters.petiole.length.val() / float(phytomer_parameters.petiole.length_segments);

        petiole_radii.at(p).at(0) = petioleRadiusFraction(leaf_scale_factor_fraction) * phytomer_parameters.petiole.radius.val();
        if (petiole_radii.at(p).at(0) <= 0.f) {
            petiole_radii.at(p).at(0) = MIN_TUBE_RADIUS_FOR_GEOMETRY;
        }
    }
    // Always initialize petiole_objIDs vector for potential lazy creation later. Filled with the
    // sentinel rather than default-constructed, since 0 is a valid object ID.
    petiole_objIDs.assign(phytomer_parameters.petiole.petioles_per_internode, no_petiole_objID);

    // initialize leaf variables
    leaf_bases.resize(phytomer_parameters.petiole.petioles_per_internode);
    leaf_objIDs.resize(phytomer_parameters.petiole.petioles_per_internode);
    leaf_prototype_index.resize(phytomer_parameters.petiole.petioles_per_internode);
    leaf_pose_prescribed.resize(phytomer_parameters.petiole.petioles_per_internode);
    leaflet_angle_offsets.resize(phytomer_parameters.petiole.petioles_per_internode);
    leaf_angle_steering.resize(phytomer_parameters.petiole.petioles_per_internode);
    leaf_last_deformed_scale.resize(phytomer_parameters.petiole.petioles_per_internode);
    petiole_path_prescribed.assign(phytomer_parameters.petiole.petioles_per_internode, false);

    // Resolved once here and held for the life of the phytomer. This also honours the retired leaf_buckle_* parameters when the flexibility itself was never set, so that code written against them still
    // produces a drooping leaf rather than a rigid one.
    leaf_flexibility = phytomer_parameters.leaf.prototype.resolveFlexibility();
    // A leaf without a petiole has nothing to bend at its base.
    petiole_flexibility = leaf_is_sessile ? 0.f : std::max(0.f, phytomer_parameters.petiole.flexibility.val());
    petiole_rest_offsets.resize(phytomer_parameters.petiole.petioles_per_internode);
    petiole_bend_state.assign(phytomer_parameters.petiole.petioles_per_internode, make_vec3(-1, 0, 0));
    leaf_size_max.resize(phytomer_parameters.petiole.petioles_per_internode);
    leaf_rotation.resize(phytomer_parameters.petiole.petioles_per_internode);
    int leaves_per_petiole = phytomer_parameters.leaf.leaves_per_petiole.val();
    if (leaf_is_sessile && leaves_per_petiole > 1) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer): Shoot type " + parent_shoot->shoot_type_label + " has a petiole length of 0, meaning its leaves have no petiole, but " + std::to_string(leaves_per_petiole) +
                             " leaves per petiole. A compound leaf needs a petiole to carry its leaflets: give the petiole a positive length, or set leaves_per_petiole to 1.");
    }
    float leaflet_offset_val = clampOffset(leaves_per_petiole, phytomer_parameters.leaf.leaflet_offset.val());
    for (uint petiole = 0; petiole < phytomer_parameters.petiole.petioles_per_internode; petiole++) {
        leaf_size_max.at(petiole).resize(leaves_per_petiole);
        leaf_rotation.at(petiole).resize(leaves_per_petiole);
    }

    internode_colors.resize(Ndiv_internode_length + 1);
    internode_colors.at(0) = phytomer_parameters.internode.color;
    petiole_colors.resize(Ndiv_petiole_length + 1);
    petiole_colors.at(0) = phytomer_parameters.petiole.color;

    vec3 internode_axis = parent_internode_axis;

    vec3 petiole_rotation_axis = cross(parent_internode_axis, parent_petiole_axis);
    if (petiole_rotation_axis == make_vec3(0, 0, 0)) {
        petiole_rotation_axis = make_vec3(1, 0, 0);
    }

    // Debug output for first phytomer construction
    if (phytomer_index == 0) {
    }

    if (phytomer_index == 0) { // if this is the first phytomer along a shoot, apply the origin rotation about the parent axis

        // internode pitch rotation for phytomer base
        if (internode_pitch != 0.f) {
            if (phytomer_index == 0) {
            }
            internode_axis = rotatePointAboutLine(internode_axis, nullorigin, petiole_rotation_axis, 0.5f * internode_pitch);
            if (phytomer_index == 0) {
            }
        }

        float roll_nudge = 0.f;
        //\todo Not clear if this is still needed. It causes problems when you want to plant base roll to be exactly 0.
        //        if( shoot_base_rotation.roll/180.f == floor(shoot_base_rotation.roll/180.f) ) {
        //            roll_nudge = 0.2;
        //        }

        if (phytomer_index == 0) {
        }

        if (shoot_base_rotation.roll != 0.f || roll_nudge != 0.f) {
            if (phytomer_index == 0) {
            }
            petiole_rotation_axis = rotatePointAboutLine(petiole_rotation_axis, nullorigin, parent_internode_axis, shoot_base_rotation.roll + roll_nudge);
            // small additional rotation is to make sure the petiole is not exactly vertical
            internode_axis = rotatePointAboutLine(internode_axis, nullorigin, parent_internode_axis, shoot_base_rotation.roll + roll_nudge);
            if (phytomer_index == 0) {
            }
        }

        vec3 base_pitch_axis = -1 * cross(parent_internode_axis, parent_petiole_axis);

        // internode pitch rotation for shoot base rotation
        if (shoot_base_rotation.pitch != 0.f) {
            if (phytomer_index == 0) {
            }
            petiole_rotation_axis = rotatePointAboutLine(petiole_rotation_axis, nullorigin, base_pitch_axis, -shoot_base_rotation.pitch);
            internode_axis = rotatePointAboutLine(internode_axis, nullorigin, base_pitch_axis, -shoot_base_rotation.pitch);
            if (phytomer_index == 0) {
            }
        }

        // internode yaw rotation for shoot base rotation
        if (shoot_base_rotation.yaw != 0) {
            if (phytomer_index == 0) {
            }
            petiole_rotation_axis = rotatePointAboutLine(petiole_rotation_axis, nullorigin, parent_internode_axis, shoot_base_rotation.yaw);
            internode_axis = rotatePointAboutLine(internode_axis, nullorigin, parent_internode_axis, shoot_base_rotation.yaw);
            if (phytomer_index == 0) {
            }
        }

        parent_shoot->radial_outward_axis = rotatePointAboutLine(internode_axis, nullorigin, petiole_rotation_axis, 0.5f * PI_F);

        //        if( parent_shoot->parent_shoot_ID>=0 ) { //if this is not the first shoot on the plant (i.e. it has a parent shoot
        //            auto parent_of_parent_shoot = plantarchitecture_ptr->plant_instances.at(plantID).shoot_tree.at(parent_shoot->parent_shoot_ID);
        //            phytomer_internode_vertices.at(0) += parent_shoot->radial_outward_axis * parent_of_parent_shoot->shoot_internode_radii.at(parent_shoot->parent_node_index).back();
        //        }
    } else {
        // internode pitch rotation for phytomer base
        if (internode_pitch != 0) {
            internode_axis = rotatePointAboutLine(internode_axis, nullorigin, petiole_rotation_axis, -1.25f * internode_pitch);
        }
    }

    // Record the heading the shoot set out on, the first time it has a well-defined horizontal direction.
    // This is the target the azimuthal restoring force below pulls back toward.
    if (parent_shoot->initial_heading_horizontal.magnitude() < 1e-6f) {
        vec3 heading = make_vec3(internode_axis.x, internode_axis.y, 0.f);
        if (heading.magnitude() > 1e-4f) {
            parent_shoot->initial_heading_horizontal = heading.normalize();
        }
    }

    vec3 shoot_bending_axis = cross(internode_axis, make_vec3(0, 0, 1));

    internode_axis.normalize();
    if (internode_axis == make_vec3(0, 0, 1)) {
        shoot_bending_axis = make_vec3(0, 1, 0);
    }

    // Store collision detection and attraction points parameters for later use (after all natural rotations)
    vec3 collision_optimal_direction;
    bool collision_detection_active = false;
    vec3 attraction_direction;
    bool attraction_active = false;
    bool obstacle_found = false;

    // Calculate collision avoidance direction if collision detection is enabled
    collision_optimal_direction = calculateCollisionAvoidanceDirection(internode_base_origin, internode_axis, collision_detection_active);

    // Calculate attraction point direction if attraction points are enabled
    attraction_direction = calculateAttractionPointDirection(internode_base_origin, internode_axis, attraction_active);

    // Solid obstacle avoidance is now handled inside the segment creation loop

    // Resize perturbation vectors to capture stochastic state for XML reconstruction
    internode_curvature_perturbations.resize(Ndiv_internode_length);
    internode_yaw_perturbations.resize(Ndiv_internode_length);
    internode_azimuthal_restoring_angles.resize(Ndiv_internode_length);
    internode_gravitropic_angles.resize(Ndiv_internode_length);

    // A prescribed internode has both of its endpoints given, so there is nothing to integrate forward:
    // the axis is read from the endpoints and the segment nodes are placed by interpolating between them.
    // Curvature, tortuosity, obstacle avoidance and attraction are all deliberately skipped -- they exist
    // to invent a path, and here the path is the input. The petiole frame still has to be re-derived,
    // because everything downstream (petiole pitch, phyllotaxy, leaf orientation) is built from
    // internode_axis and petiole_rotation_axis, which the rotations above computed for a different axis.
    if (prescribed_internode != nullptr) {
        internode_axis = prescribed_internode->tip_node - prescribed_internode->base_node;
        internode_axis.normalize();

        // Keep the petiole rotation axis perpendicular to the new internode axis. Removing the component
        // along the axis preserves as much of the phyllotactic frame as the prescribed direction allows;
        // if the two were parallel there is no such component to keep and any perpendicular will do.
        petiole_rotation_axis = petiole_rotation_axis - (petiole_rotation_axis * internode_axis) * internode_axis;
        if (petiole_rotation_axis.magnitude() < 1e-6f) {
            petiole_rotation_axis = cross(internode_axis, make_vec3(0, 0, 1));
            if (petiole_rotation_axis.magnitude() < 1e-6f) {
                petiole_rotation_axis = make_vec3(1, 0, 0);
            }
        }
        petiole_rotation_axis.normalize();

        shoot_bending_axis = cross(internode_axis, make_vec3(0, 0, 1));
        if (shoot_bending_axis.magnitude() < 1e-6f) {
            shoot_bending_axis = make_vec3(0, 1, 0);
        }

        if (phytomer_index == 0) {
            parent_shoot->radial_outward_axis = rotatePointAboutLine(internode_axis, nullorigin, petiole_rotation_axis, 0.5f * PI_F);
        }

        for (int inode_segment = 0; inode_segment <= Ndiv_internode_length; inode_segment++) {
            const float segment_fraction = float(inode_segment) / float(Ndiv_internode_length);
            phytomer_internode_vertices.at(inode_segment) = prescribed_internode->base_node + segment_fraction * (prescribed_internode->tip_node - prescribed_internode->base_node);
            phytomer_internode_radii.at(inode_segment) = prescribed_internode->base_radius + segment_fraction * (prescribed_internode->tip_radius - prescribed_internode->base_radius);
            internode_colors.at(inode_segment) = phytomer_parameters.internode.color;
        }
    }

    // create internode tube
    for (int inode_segment = 1; prescribed_internode == nullptr && inode_segment <= Ndiv_internode_length; inode_segment++) {
        // apply curvature and tortuosity
        if ((fabs(parent_shoot->gravitropic_curvature) > 0 || parent_shoot_parameters.tortuosity.val() > 0) && shoot_index.x > 0) {
            // note: curvature is not applied to the first phytomer because if scaling is performed in the phytomer creation function it messes things up

            // Arc length increment of this segment. Both the gravitropic response and the tortuosity random walk are integrated
            // with respect to arc length, so that the resulting shape is independent of the internode discretization. Note that
            // dr_internode_max is already the length of one SEGMENT, not of the whole internode.
            float ds = dr_internode_max;
            internode_curvature_arc_length_step = ds;

            // --- Gravitropic response --- //
            // The gravitropic term is a closed loop on DIRECTION: the inclination factor is recomputed from the current shoot axis
            // at every segment, so whenever the tortuosity noise pushes the shoot off course this term immediately pushes back.
            // That feedback is what keeps a branch tracking its overall intended trajectory instead of random-walking away from it.
            //
            // The factor is deliberately asymmetric about horizontal: it is 0 pointing straight up, 0.5 at horizontal, and grows to
            // 2 pointing straight down, so the further a branch droops the harder it is pushed back up. A symmetric factor such as
            // sin(A) vanishes pointing straight down and therefore leaves a drooping branch with no corrective push at all, which
            // lets noise drive branches into the ground.
            float current_curvature_fact = 0.5f - internode_axis.z / 2.f;
            if (internode_axis.z < 0) {
                current_curvature_fact *= 2.f;
            }
            float gravitropic_angle = parent_shoot->gravitropic_curvature * current_curvature_fact * ds;

            // --- Tortuosity: Ornstein-Uhlenbeck process on curvature --- //
            // The noise drives the CURVATURE rather than the direction. Curvature noise is integrated twice into position and yields
            // a trajectory with finite curvature everywhere; perturbing the direction instead integrates only once and converges to
            // a nowhere-differentiable Brownian path, which reads visually as jitter rather than as branch sinuosity.
            //
            // The perturbation is a curvature (deg/m) that mean-reverts over an explicit persistence length, and each segment is
            // rotated by that curvature times its arc length ds, like the gravitropic term above. Both the decay (ds/persistence
            // length) and the rotation (curvature*ds) scale with ds, which is what makes the amount of wiggle independent of the
            // internode discretization; applying the perturbation as an angle per SEGMENT would instead add a full-size random turn
            // for every subdivision. The sqrt(2*ds/persistence_length) factor is the standard OU normalization that holds the
            // stationary standard deviation of the curvature at the tortuosity parameter itself.
            float persistence_length = parent_shoot_parameters.tortuosity_persistence_length.val();
            if (persistence_length <= 0.f) {
                persistence_length = 0.5f;
            }
            float tortuosity_amplitude = parent_shoot_parameters.tortuosity.val();
            float ou_decay = ds / persistence_length;
            float ou_drive = tortuosity_amplitude * sqrtf(2.f * ou_decay);

            parent_shoot->curvature_perturbation += -parent_shoot->curvature_perturbation * ou_decay + ou_drive * context_ptr->randn();
            parent_shoot->yaw_perturbation += -parent_shoot->yaw_perturbation * ou_decay + ou_drive * context_ptr->randn();

            // --- Azimuthal restoring force --- //
            // The gravitropic term above is a closed loop on inclination only: it acts about the axis formed by crossing the shoot
            // with the vertical, so it corrects a shoot that noise has tipped up or down and does nothing about one that noise has
            // turned left or right. Without a counterpart the azimuthal walk is unanchored, and because its turns accumulate rather
            // than cancel, some shoots hold their line while others wander far off course from identical parameters.
            //
            // Measured against QSM references this shows up as the wrong combination of tortuosity metrics: the references are
            // nearly straight end to end (chord over path length 0.95-0.97) while turning a great deal locally (sum of angles
            // 220-390 deg/m), i.e. lots of jitter that cancels. Unanchored, the model produced LESS straightness (0.93) with far
            // LESS local turning (62 deg/m), which is the signature of correlated drift rather than jitter.
            //
            // The correction is proportional to the angular deviation from the heading the shoot set out on, and is applied over
            // the same persistence length as the noise, so a shoot returns to its trajectory over the same distance scale on which
            // it is pushed off it.
            float azimuthal_restoring_angle = 0.f;
            if (parent_shoot->initial_heading_horizontal.magnitude() > 1e-6f) {
                vec3 current_heading = make_vec3(internode_axis.x, internode_axis.y, 0.f);
                if (current_heading.magnitude() > 1e-4f) {
                    current_heading.normalize();
                    const vec3 &target = parent_shoot->initial_heading_horizontal;
                    float cos_deviation = std::clamp(current_heading * target, -1.f, 1.f);
                    float deviation = std::acos(cos_deviation) * 180.f / float(M_PI);
                    // Sign from the vertical component of the cross product: positive means the shoot has turned one way, so the
                    // correction must turn it back the other.
                    float sense = (current_heading.x * target.y - current_heading.y * target.x) >= 0.f ? 1.f : -1.f;
                    azimuthal_restoring_angle = sense * deviation * std::min(1.f, ds / persistence_length);
                }
            }

            // Rotation angles (deg) the tortuosity applies to this segment. These, not the curvature state, are what is recorded
            // for the XML writer, which replays them segment by segment.
            float curvature_perturbation_angle = parent_shoot->curvature_perturbation * ds;
            float yaw_perturbation_angle = parent_shoot->yaw_perturbation * ds;

            internode_curvature_perturbations[inode_segment - 1] = curvature_perturbation_angle;
            internode_yaw_perturbations[inode_segment - 1] = yaw_perturbation_angle;
            internode_azimuthal_restoring_angles[inode_segment - 1] = azimuthal_restoring_angle;
            internode_gravitropic_angles[inode_segment - 1] = gravitropic_angle;

            // Rotate the shoot axis by the gravitropic deflection plus the in-plane noise component, about the bending axis.
            // The bending axis is the cross product of the shoot axis with the vertical, so its length falls to zero as the shoot
            // approaches vertical; it must be normalized before being used to build the orthogonal transverse axis below.
            vec3 bending_axis_normalized = shoot_bending_axis;
            if (bending_axis_normalized.magnitude() > 1e-4f) {
                bending_axis_normalized.normalize();

                float bending_angle = deg2rad(gravitropic_angle + curvature_perturbation_angle);
                internode_axis = rotatePointAboutLine(internode_axis, nullorigin, bending_axis_normalized, bending_angle);

                // Apply the orthogonal noise component about the axis perpendicular to both the shoot axis and the bending axis,
                // which completes the isotropic perturbation of the shoot direction.
                vec3 transverse_axis = cross(internode_axis, bending_axis_normalized);
                if (transverse_axis.magnitude() > 1e-4f) {
                    transverse_axis.normalize();
                    float transverse_angle = deg2rad(yaw_perturbation_angle);
                    internode_axis = rotatePointAboutLine(internode_axis, nullorigin, transverse_axis, transverse_angle);
                }

                // Apply the azimuthal correction about the VERTICAL axis, which is what actually rotates the shoot's compass
                // heading. The transverse axis used above is cross(shoot, bending axis), which for an inclined shoot points
                // largely downward rather than horizontally, so a correction applied there would change inclination as much as
                // heading.
                if (std::fabs(azimuthal_restoring_angle) > 1e-6f) {
                    internode_axis = rotatePointAboutLine(internode_axis, nullorigin, make_vec3(0, 0, 1), deg2rad(azimuthal_restoring_angle));
                }

                // Guard against drift away from unit length accumulating over many segments, which would otherwise produce
                // degenerate internode tube geometry.
                internode_axis.normalize();
            }
        }

        // Apply solid obstacle avoidance after natural rotations but before soft collision avoidance
        vec3 current_position = phytomer_internode_vertices.at(inode_segment - 1);
        obstacle_found = applySolidObstacleAvoidance(current_position, internode_axis);

        // Apply direction guidance after all natural rotations are complete
        // New approach: Blend hard obstacle avoidance with attraction to maintain surface attraction

        vec3 final_direction = internode_axis; // Start with current direction (includes hard obstacle avoidance if applied)

        if (attraction_active) {
            // Always apply attraction points if they're found.
            //
            // Read the weight from this plant when it has attraction points of its own, matching where the
            // points themselves were read from in calculateAttractionPointDirection(). Taking it from the
            // global setting instead meant the weight passed to setPlantAttractionPoints() was silently
            // discarded: the plant followed its own trellis, but always with whatever strength the global
            // default happened to carry.
            float attraction_weight = plantarchitecture_ptr->attraction_weight;
            float obstacle_reduction_factor = plantarchitecture_ptr->attraction_obstacle_reduction_factor;
            const auto plant_it = plantarchitecture_ptr->plant_instances.find(plantID);
            if (plant_it != plantarchitecture_ptr->plant_instances.end() && plant_it->second.attraction_points_enabled && !plant_it->second.attraction_points.empty()) {
                attraction_weight = plant_it->second.attraction_weight;
                obstacle_reduction_factor = plant_it->second.attraction_obstacle_reduction_factor;
            }

            if (obstacle_found) {
                // When hard obstacles are present, reduce attraction influence to allow obstacle avoidance
                // but maintain some attraction to keep plant near surface
                attraction_weight *= obstacle_reduction_factor; // Reduce attraction when avoiding hard obstacles
            }

            // Blend current direction (which may include obstacle avoidance) with attraction direction
            final_direction = (1.0f - attraction_weight) * final_direction + attraction_weight * attraction_direction;
            final_direction.normalize();

            // Mark that attraction guidance was applied
            plantarchitecture_ptr->collision_avoidance_applied = true;

        } else if (collision_detection_active && !obstacle_found) {
            // No attraction points found and no hard obstacles - fall back to soft collision avoidance
            float inertia_weight = plantarchitecture_ptr->collision_inertia_weight;

            // Blend natural direction with optimal collision avoidance direction
            final_direction = inertia_weight * final_direction + (1.0f - inertia_weight) * collision_optimal_direction;
            final_direction.normalize();

            // Mark that collision avoidance was applied this timestep
            plantarchitecture_ptr->collision_avoidance_applied = true;
        }

        if (obstacle_found) {
            // Mark that hard obstacle avoidance was applied
            plantarchitecture_ptr->collision_avoidance_applied = true;
        }

        // Update the internode axis with the final blended direction
        internode_axis = final_direction;

        // vec3 displacement = dr_internode * internode_axis;
        // // Ensure minimum coordinate-wise displacement to avoid floating-point precision issues
        // if (fabs(displacement.x) < 1e-5f && fabs(displacement.y) < 1e-5f) {
        //     // If both x and y displacements are tiny, add small perturbation to avoid degenerate geometry
        //     if (fabs(internode_axis.z) > 0.9f) {
        //         // Nearly vertical - add horizontal perturbation
        //         displacement.x = (internode_axis.x >= 0) ? 1e-5f : -1e-5f;
        //     } else {
        //         // Not vertical - add z perturbation
        //         displacement.z = (internode_axis.z >= 0) ? 1e-5f : -1e-5f;
        //     }
        // }
        // phytomer_internode_vertices.at(inode_segment) = phytomer_internode_vertices.at(inode_segment - 1) + displacement;

        phytomer_internode_vertices.at(inode_segment) = phytomer_internode_vertices.at(inode_segment - 1) + dr_internode * internode_axis;

        phytomer_internode_radii.at(inode_segment) = internode_radius;
        internode_colors.at(inode_segment) = phytomer_parameters.internode.color;
    }

    if (shoot_index.x == 0) {
        // first phytomer on shoot
        parent_shoot_ptr->shoot_internode_vertices.push_back(phytomer_internode_vertices);
        parent_shoot_ptr->shoot_internode_radii.push_back(phytomer_internode_radii);
    } else {
        // if not the first phytomer on shoot, don't insert the first node because it's already defined on the previous phytomer
        parent_shoot_ptr->shoot_internode_vertices.emplace_back(phytomer_internode_vertices.begin() + 1, phytomer_internode_vertices.end());
        parent_shoot_ptr->shoot_internode_radii.emplace_back(phytomer_internode_radii.begin() + 1, phytomer_internode_radii.end());
    }

    // build internode context geometry
    if (build_context_geometry_internode) {
        // calculate texture coordinates
        float texture_repeat_length = 0.25f; // meters
        float length = 0; // shoot length prior to this phytomer
        for (auto &phytomer: parent_shoot_ptr->phytomers) {
            length += phytomer->internode_length_max;
        }
        std::vector<float> uv_y(phytomer_internode_vertices.size());
        float dy = internode_length_max / float(uv_y.size() - 1);
        for (int j = 0; j < uv_y.size(); j++) {
            uv_y.at(j) = (length + j * dy) / texture_repeat_length - std::floor((length + j * dy) / texture_repeat_length);
        }

        // Resolve internode texture path (allows users to specify simple paths like "OliveBark.jpg")
        std::string resolved_internode_texture = PlantArchitecture::resolveTextureFile(phytomer_parameters.internode.image_texture);

        // The class map of the bark texture, recorded on the tube's new triangles (those added earlier already carry it) for the radiation model to give the bark's parts their own spectra.
        auto recordInternodeClassMap = [&](const std::string &texture) {
            if (texture.empty() || phytomer_parameters.internode.image_class_map_file.empty()) {
                return;
            }
            PlantArchitecture::recordSpectralClassMap(context_ptr, context_ptr->getObjectPrimitiveUUIDs(parent_shoot->internode_tube_objID), texture, phytomer_parameters.internode.image_class_map_file, "internode",
                                                      " A class map is made for one texture (see utilities/leaf_class_maps). If the internode texture was changed, clear InternodeParameters::image_class_map_file, or set it to a class map made for the new texture.");
        };

        if (!context_ptr->doesObjectExist(parent_shoot->internode_tube_objID)) {
            // first internode on shoot
            if (!resolved_internode_texture.empty()) {
                parent_shoot->internode_tube_objID = context_ptr->addTubeObject(Ndiv_internode_radius, phytomer_internode_vertices, phytomer_internode_radii, resolved_internode_texture.c_str(), uv_y);
            } else {
                parent_shoot->internode_tube_objID = context_ptr->addTubeObject(Ndiv_internode_radius, phytomer_internode_vertices, phytomer_internode_radii, internode_colors);
            }
            context_ptr->setPrimitiveData(context_ptr->getObjectPrimitiveUUIDs(parent_shoot->internode_tube_objID), "object_label", "shoot");
            std::string stem_material_name = plantarchitecture_ptr->plant_instances.at(plantID).plant_name + "_" + parent_shoot->shoot_type_label + "_stem";
            plantarchitecture_ptr->nameOrganMaterials(parent_shoot->internode_tube_objID, stem_material_name);
            recordInternodeClassMap(resolved_internode_texture);
        } else {
            // appending internode to shoot
            for (int inode_segment = 1; inode_segment <= Ndiv_internode_length; inode_segment++) {
                if (!resolved_internode_texture.empty()) {
                    context_ptr->appendTubeSegment(parent_shoot->internode_tube_objID, phytomer_internode_vertices.at(inode_segment), phytomer_internode_radii.at(inode_segment), resolved_internode_texture.c_str(),
                                                   {uv_y.at(inode_segment - 1), uv_y.at(inode_segment)});
                } else {
                    context_ptr->appendTubeSegment(parent_shoot->internode_tube_objID, phytomer_internode_vertices.at(inode_segment), phytomer_internode_radii.at(inode_segment), internode_colors.at(inode_segment));
                }
            }
            context_ptr->setPrimitiveData(context_ptr->getObjectPrimitiveUUIDs(parent_shoot->internode_tube_objID), "object_label", "shoot");
            // The appended segments are created with automatic materials; they take the shoot's stem material.
            std::string stem_material_name = plantarchitecture_ptr->plant_instances.at(plantID).plant_name + "_" + parent_shoot->shoot_type_label + "_stem";
            plantarchitecture_ptr->nameOrganMaterials(parent_shoot->internode_tube_objID, stem_material_name);
            recordInternodeClassMap(resolved_internode_texture);
        }
    }

    //--- create petiole ---//

    for (int petiole = 0; petiole < phytomer_parameters.petiole.petioles_per_internode; petiole++) {
        // looping over petioles

        vec3 petiole_axis = internode_axis;

        // petiole pitch rotation
        if (leaf_is_sessile) {
            // A leaf without a petiole leaves the stem at its own pitch, taken relative to the internode axis. A positive pitch would turn the blade into and across the stem.
            const float leaf_pitch_degrees = phytomer_parameters.leaf.pitch.val();
            phytomer_parameters.leaf.pitch.resample();
            if (leaf_pitch_degrees > 0.f) {
                helios_runtime_error("ERROR (PlantArchitecture::Phytomer): Shoot type " + parent_shoot->shoot_type_label + " has leaves without a petiole (petiole length of 0) and a leaf pitch of " + std::to_string(leaf_pitch_degrees) +
                                     " degrees. The pitch of such a leaf is its angle off the internode and must be zero or negative; for example, -20 gives a blade leaving the stem at 20 degrees.");
            }
            petiole_pitch.at(petiole) = -deg2rad(leaf_pitch_degrees);
        } else if (shoot_index.y + 1 == shoot_index.z) {
            // Last phytomer on shoot - apply a small near-zero pitch so the petiole
            // appears nearly parallel to the internode (e.g. the flag leaf in grasses)
            // without leaving the petiole axis fully degenerate with the internode.
            petiole_pitch.at(petiole) = deg2rad(5.f);
        } else {
            // Normal phytomer - use standard pitch calculation
            petiole_pitch.at(petiole) = deg2rad(phytomer_parameters.petiole.pitch.val());
            phytomer_parameters.petiole.pitch.resample();
            if (fabs(petiole_pitch.at(petiole)) < deg2rad(5.f)) {
                petiole_pitch.at(petiole) = deg2rad(5.f);
            }
        }
        petiole_axis = rotatePointAboutLine(petiole_axis, nullorigin, petiole_rotation_axis, std::abs(petiole_pitch.at(petiole)));

        // petiole yaw rotation
        if (phytomer_index != 0 && internode_phyllotactic_angle != 0) {
            // not first phytomer along shoot
            petiole_axis = rotatePointAboutLine(petiole_axis, nullorigin, internode_axis, internode_phyllotactic_angle);
            petiole_rotation_axis = rotatePointAboutLine(petiole_rotation_axis, nullorigin, internode_axis, internode_phyllotactic_angle);
        }

        // petiole curvature
        if (leaf_is_sessile) {
            petiole_curvature.at(petiole) = 0.f;
        } else {
            petiole_curvature.at(petiole) = phytomer_parameters.petiole.curvature.val();
            phytomer_parameters.petiole.curvature.resample();
        }

        vec3 petiole_rotation_axis_actual = petiole_rotation_axis;
        vec3 petiole_axis_actual = petiole_axis;

        if (petiole > 0) {
            float budrot = float(petiole) * 2.f * PI_F / float(phytomer_parameters.petiole.petioles_per_internode);
            petiole_axis_actual = rotatePointAboutLine(petiole_axis_actual, nullorigin, internode_axis, budrot);
            petiole_rotation_axis_actual = rotatePointAboutLine(petiole_rotation_axis_actual, nullorigin, internode_axis, budrot);
        }

        // Store true initial vectors before collision avoidance and curvature application
        this->petiole_axis_initial.at(petiole) = petiole_axis_actual;
        this->petiole_rotation_axis.at(petiole) = petiole_rotation_axis_actual;

        // Apply collision avoidance for petiole direction (if enabled)
        vec3 collision_optimal_petiole_direction;
        bool petiole_collision_active = false;

        if (plantarchitecture_ptr->petiole_collision_detection_enabled) {
            collision_optimal_petiole_direction = calculateCollisionAvoidanceDirection(phytomer_internode_vertices.back(), // petiole base position
                                                                                       petiole_axis_actual, petiole_collision_active);
        }

        if (petiole_collision_active) {
            float inertia_weight = plantarchitecture_ptr->collision_inertia_weight;
            vec3 natural_petiole_direction = petiole_axis_actual;

            // Blend natural petiole direction with optimal direction
            // inertia = 1.0: use natural direction (no collision avoidance)
            // inertia = 0.0: use optimal direction (full collision avoidance)
            petiole_axis_actual = inertia_weight * natural_petiole_direction + (1.0f - inertia_weight) * collision_optimal_petiole_direction;
            petiole_axis_actual.normalize();

            // Adjust petiole curvature to bend toward optimal direction
            // Calculate desired bending direction perpendicular to natural petiole axis
            vec3 bending_direction = collision_optimal_petiole_direction - (collision_optimal_petiole_direction * natural_petiole_direction) * natural_petiole_direction;

            if (bending_direction.magnitude() > 1e-6f) {
                bending_direction.normalize();

                // Project bending direction onto petiole rotation plane to determine curvature adjustment
                // The rotation axis is perpendicular to both natural direction and bending direction
                vec3 curvature_axis = cross(natural_petiole_direction, bending_direction);

                if (curvature_axis.magnitude() > 1e-6f) {
                    curvature_axis.normalize();

                    // Calculate desired curvature angle based on angular deviation
                    float angular_deviation = acosf(std::max(-1.0f, std::min(1.0f, collision_optimal_petiole_direction * natural_petiole_direction)));

                    // Convert to degrees and scale by collision strength
                    float desired_curvature_deg = rad2deg(angular_deviation) * (1.0f - inertia_weight);

                    // Determine if curvature should be positive or negative based on rotation axis alignment
                    float curvature_sign = (curvature_axis * petiole_rotation_axis_actual > 0) ? 1.0f : -1.0f;

                    // Apply additional curvature for collision avoidance
                    petiole_curvature.at(petiole) += curvature_sign * desired_curvature_deg * 0.5f; // scale factor to prevent excessive bending
                }
            }
        }

        // Sample taper once and store (avoids resampling each iteration which was a bug)
        petiole_taper.at(petiole) = phytomer_parameters.petiole.taper.val();
        phytomer_parameters.petiole.taper.resample();

        petiole_vertices.at(petiole).at(0) = phytomer_internode_vertices.back();

        for (int j = 1; j <= Ndiv_petiole_length; j++) {
            if (fabs(petiole_curvature.at(petiole)) > 0) {
                petiole_axis_actual = rotatePointAboutLine(petiole_axis_actual, nullorigin, petiole_rotation_axis_actual, -deg2rad(petiole_curvature.at(petiole) * dr_petiole_max.at(petiole)));
            }

            petiole_vertices.at(petiole).at(j) = petiole_vertices.at(petiole).at(j - 1) + dr_petiole.at(petiole) * petiole_axis_actual;

            petiole_radii.at(petiole).at(j) = petioleRadiusFraction(leaf_scale_factor_fraction) * phytomer_parameters.petiole.radius.val() * (1.f - petiole_taper.at(petiole) / float(Ndiv_petiole_length) * float(j));
            petiole_colors.at(j) = phytomer_parameters.petiole.color;

            assert(!std::isnan(petiole_vertices.at(petiole).at(j).x) && std::isfinite(petiole_vertices.at(petiole).at(j).x));
            assert(!std::isnan(petiole_radii.at(petiole).at(j)) && std::isfinite(petiole_radii.at(petiole).at(j)));
        }
        // The generated centerline is the undeformed shape the petiole bends from under its leaf's weight.
        recordPetioleRestShape(petiole);

        if (build_context_geometry_petiole && !suppress_petiole_geometry.at(petiole)) {
            petiole_objIDs.at(petiole) = makePetioleTube(Ndiv_petiole_radius, petiole_vertices.at(petiole), petiole_radii.at(petiole), petiole_colors, context_ptr);
            if (context_ptr->doesObjectExist(petiole_objIDs.at(petiole))) {
                context_ptr->setPrimitiveData(context_ptr->getObjectPrimitiveUUIDs(petiole_objIDs.at(petiole)), "object_label", "petiole");
                std::string petiole_material_name = plantarchitecture_ptr->plant_instances.at(plantID).plant_name + "_" + parent_shoot->shoot_type_label + "_petiole";
                plantarchitecture_ptr->nameOrganMaterials(petiole_objIDs.at(petiole), petiole_material_name);
            }
        }

        //--- create buds ---//

        std::vector<VegetativeBud> vegetative_buds_new;
        vegetative_buds_new.resize(phytomer_parameters.internode.max_vegetative_buds_per_petiole.val());
        phytomer_parameters.internode.max_vegetative_buds_per_petiole.resample();

        axillary_vegetative_buds.push_back(vegetative_buds_new);

        floral_buds.push_back(createPetioleFloralBuds(phytomer_parameters.internode.max_floral_buds_per_petiole, petiole, axillary_vegetative_buds.size(), phytomer_internode_vertices.back(), shoot_bending_axis));

        //--- create leaves ---//

        if (phytomer_parameters.leaf.prototype.prototype_function == nullptr) {
            helios_runtime_error("ERROR (PlantArchitecture::Phytomer): Leaf prototype function was not defined for shoot type " + parent_shoot->shoot_type_label + ".");
        }

        vec3 petiole_tip_axis = getPetioleAxisVector(1.f, petiole);

        // Create unique leaf prototypes for each shoot type so we can simply copy them for each leaf
        assert(phytomer_parameters.leaf.prototype.unique_prototype_identifier != 0);
        // Each leaflet count gets its own set of blades: a blade is built from its position along the compound leaf,
        // which is measured from the count, so the set built for one count cannot serve a petiole carrying a different
        // number of leaflets. Keying on the identifier alone let a one-leaflet cotyledon type sharing a compound type's
        // prototype -- or a single shoot type whose leaflet count is a random parameter -- read past the end of the set.
        const PlantArchitecture::LeafPrototypeCacheKey leaf_prototype_cache_key = PlantArchitecture::leafPrototypeCacheKey(phytomer_parameters.leaf.prototype, uint(std::max(leaves_per_petiole, 0)));
        if (phytomer_parameters.leaf.prototype.unique_prototypes > 0 && plantarchitecture_ptr->unique_leaf_prototype_objIDs.find(leaf_prototype_cache_key) == plantarchitecture_ptr->unique_leaf_prototype_objIDs.end()) {
            plantarchitecture_ptr->unique_leaf_prototype_objIDs[leaf_prototype_cache_key].resize(phytomer_parameters.leaf.prototype.unique_prototypes);
            plantarchitecture_ptr->unique_leaf_prototype_rest_geometry[leaf_prototype_cache_key].resize(phytomer_parameters.leaf.prototype.unique_prototypes);

            // The set of unique blade shapes is drawn from a private stream keyed on the prototype identifier
            // rather than from the Context's generator. The set is built lazily, at the first phytomer that needs
            // it, and PlantArchitecture::readPlantStructureXML() builds it at a different point in the plant's
            // sequence of random draws than growing the plant does -- so drawing from the shared stream gave a
            // reloaded plant a different set of blade shapes than the one that was saved. See the matching block
            // in readPlantStructureXML().
            //
            // The seed is the prototype identifier alone and not the leaflet count as well: every set is built from a
            // stream seeded the same way and drawn from only by that set's own blades, so a given (identifier, count)
            // always produces the same blades however many other counts were built before it, and a species with a
            // single leaflet count draws exactly the shapes it drew before the count entered the key.
            std::minstd_rand0 prototype_generator(phytomer_parameters.leaf.prototype.unique_prototype_identifier);
            std::minstd_rand0 *context_generator = phytomer_parameters.leaf.prototype.setRandomGenerator(&prototype_generator);

            for (int prototype = 0; prototype < phytomer_parameters.leaf.prototype.unique_prototypes; prototype++) {
                for (int leaf = 0; leaf < leaves_per_petiole; leaf++) {
                    float ind_from_tip = float(leaf) - float(leaves_per_petiole - 1) / 2.f;
                    uint objID_leaf = buildLeafPrototype(leaves_per_petiole, ind_from_tip, uint(prototype));
                    labelLeafPrototype(objID_leaf);
                    plantarchitecture_ptr->unique_leaf_prototype_objIDs.at(leaf_prototype_cache_key).at(prototype).push_back(objID_leaf);

                    plantarchitecture_ptr->recordLeafPrototypeRestGeometry(phytomer_parameters.leaf.prototype, leaves_per_petiole, prototype, objID_leaf, leaf_flexibility);
                    std::string material_base_name = plantarchitecture_ptr->plant_instances.at(plantID).plant_name + "_" + parent_shoot->shoot_type_label + "_leaf";
                    plantarchitecture_ptr->nameOrganMaterials(objID_leaf, material_base_name);
                    plantarchitecture_ptr->setLeafRenderingDefaults(objID_leaf);
                    context_ptr->hideObject(objID_leaf);
                }
            }

            phytomer_parameters.leaf.prototype.setRandomGenerator(context_generator);
        }

        for (int leaf = 0; leaf < leaves_per_petiole; leaf++) {
            float ind_from_tip = float(leaf) - float(leaves_per_petiole - 1) / 2.f;

            uint objID_leaf;
            // Which cached prototype this leaf is a copy of, so its rest shape can be found again when it is deflected. A leaf built fresh rather than copied has no cached rest shape and stays rigid.
            int leaf_prototype_source = -1;
            if (phytomer_parameters.leaf.prototype.unique_prototypes > 0) {
                // copy the existing prototype
                int prototype = context_ptr->randu(0, phytomer_parameters.leaf.prototype.unique_prototypes - 1);
                leaf_prototype_source = prototype;
                objID_leaf = context_ptr->copyObject(
                        plantarchitecture_ptr->getCachedLeafPrototypeObjID(phytomer_parameters.leaf.prototype, uint(leaves_per_petiole), uint(prototype), uint(leaf), "PlantArchitecture::Phytomer"));
            } else {
                // load a new prototype
                objID_leaf = buildLeafPrototype(leaves_per_petiole, ind_from_tip);
                recordBuiltLeafShape(objID_leaf);
                std::string material_base_name = plantarchitecture_ptr->plant_instances.at(plantID).plant_name + "_" + parent_shoot->shoot_type_label + "_leaf";
                plantarchitecture_ptr->nameOrganMaterials(objID_leaf, material_base_name);
                plantarchitecture_ptr->setLeafRenderingDefaults(objID_leaf);
            }

            // -- leaf scaling -- //

            if (leaves_per_petiole > 0) {
                leaf_size_max.at(petiole).at(leaf) = leafletSizeMax(ind_from_tip, phytomer_parameters.leaf.leaflet_scale.val(), phytomer_parameters.leaf.intercalary_leaflet_scale.val(), phytomer_parameters.leaf.prototype_scale.val());
            } else {
                leaf_size_max.at(petiole).at(leaf) = phytomer_parameters.leaf.prototype_scale.val();
            }
            vec3 leaf_scale = leaf_scale_factor_fraction * leaf_size_max.at(petiole).at(leaf) * make_vec3(1, 1, 1);

            context_ptr->scaleObject(objID_leaf, leaf_scale);

            float compound_rotation = compoundLeafRotation(leaves_per_petiole, leaf, leaflet_offset_val);

            // -- leaf rotations -- //

            // Sampled here rather than inside orientLeaf() so that the order of the random draws, and
            // therefore every subsequent draw for the plant, is unchanged. orientLeaf() samples nothing.
            const float leaf_roll_angle = deg2rad(phytomer_parameters.leaf.roll.val());
            phytomer_parameters.leaf.roll.resample();
            // A leaf without a petiole was given its pitch with the petiole axis it leaves the stem along, so it starts with no pitch of its own on top of that.
            float leaf_pitch_angle = 0.f;
            if (!leaf_is_sessile) {
                leaf_pitch_angle = deg2rad(phytomer_parameters.leaf.pitch.val());
                phytomer_parameters.leaf.pitch.resample();
            }
            float leaf_yaw_angle = 0;
            if (ind_from_tip != 0) {
                const float yaw_sign = -compound_rotation / fabs(compound_rotation);
                leaf_yaw_angle = yaw_sign * deg2rad(phytomer_parameters.leaf.yaw.val());
                phytomer_parameters.leaf.yaw.resample();
            }

            orientLeaf(objID_leaf, petiole, leaf, leaves_per_petiole, ind_from_tip, compound_rotation, petiole_tip_axis, leaf_roll_angle, leaf_pitch_angle, leaf_yaw_angle);


            // -- leaf translation -- //

            vec3 leaf_base = petiole_vertices.at(petiole).back();
            if (leaves_per_petiole > 1 && leaflet_offset_val > 0) {
                if (ind_from_tip != 0) {
                    float offset = (fabs(ind_from_tip) - 0.5f) * leaflet_offset_val * phytomer_parameters.petiole.length.val();
                    leaf_base = PlantArchitecture::interpolateTube(petiole_vertices.at(petiole), 1.f - offset / phytomer_parameters.petiole.length.val());
                }
            }

            context_ptr->translateObject(objID_leaf, leaf_base);

            leaf_objIDs.at(petiole).push_back(objID_leaf);
            leaf_bases.at(petiole).push_back(leaf_base);
            leaf_prototype_index.at(petiole).push_back(leaf_prototype_source);
            leaf_pose_prescribed.at(petiole).push_back(false);
            leaf_angle_steering.at(petiole).push_back(LeafAngleSteering());
            // Nothing has been deflected yet, so record a scale that no leaf can already be at; the first growth step then always deforms.
            leaf_last_deformed_scale.at(petiole).push_back(-1.f);
        }
        // A new petiole already carries a (small) leaf, so it starts at the bend that leaf's weight gives it rather than waiting for the next growth step.
        bendPetioleUnderLeafWeight(petiole);
        phytomer_parameters.leaf.prototype_scale.resample();

        inflorescence_bending_axis = cross(parent_internode_axis, petiole_axis_actual);
        if (inflorescence_bending_axis == make_vec3(0, 0, 0)) {
            inflorescence_bending_axis = make_vec3(1, 0, 0);
        }
    }

    // Special case: if there are no petioles, still create the buds directly on the internode
    if (phytomer_parameters.petiole.petioles_per_internode == 0) {
        std::vector<VegetativeBud> vegetative_buds_new;
        vegetative_buds_new.resize(phytomer_parameters.internode.max_vegetative_buds_per_petiole.val());
        phytomer_parameters.internode.max_vegetative_buds_per_petiole.resample();
        axillary_vegetative_buds.push_back(vegetative_buds_new);

        // The axis a peduncle is pitched away from the stem about. With a petiole it is perpendicular to the internode and the petiole; without one, the petiole the phytomer would have had stands in,
        // which also spaces the flowers of successive leafless nodes around the stem by the phyllotactic angle. Left unset, a peduncle could not be pitched at all and ran straight up the stem.
        inflorescence_bending_axis = cross(parent_internode_axis, getPetioleAxisVectorOrGhost(0, internode_axis, phytomer_index));
        if (inflorescence_bending_axis.magnitude() < 1e-6f) {
            inflorescence_bending_axis = make_vec3(1, 0, 0);
        }

        // The floral buds sit on the node, as those in the axil of a petiole do, and are set up the same way. Left as default-constructed, they sat at the origin of the scene, where their flowers and
        // fruit were then built, all on top of one another.
        floral_buds.push_back(createPetioleFloralBuds(phytomer_parameters.internode.max_floral_buds_per_petiole, 0, axillary_vegetative_buds.size(), phytomer_internode_vertices.back(), shoot_bending_axis));
    }

    // The organs just built sit on the tip of the internode
    seated_node_position = phytomer_internode_vertices.back();
}

float Phytomer::calculatePhytomerVolume(uint node_number) const {
    // Get the radii of this phytomer from the parent shoot
    const auto &segment = parent_shoot_ptr->shoot_internode_radii.at(node_number);

    // Find the average radius
    float avg_radius = 0.0f;
    for (float radius: segment) {
        avg_radius += radius;
    }
    avg_radius /= scast<float>(segment.size());

    // Get the length of the phytomer
    float length = getInternodeLength();

    // Calculate the volume of the cylinder
    float volume = PI_F * avg_radius * avg_radius * length;

    return volume;
}

uint Phytomer::makeInflorescenceObject(const FloralBud &fbud, bool is_open_flower) {
    const std::map<std::string, BuildParameterDistribution> &build_parameters = plantarchitecture_ptr->plant_instances.at(plantID).organ_build_parameters;
    uint objID_fruit;
    if (fbud.state == BUD_FRUITING) {
        if (phytomer_parameters.inflorescence.unique_prototypes > 0) {
            // Copy existing prototype
            int prototype = context_ptr->randu(0, int(phytomer_parameters.inflorescence.unique_prototypes - 1));
            objID_fruit = context_ptr->copyObject(plantarchitecture_ptr->unique_fruit_prototype_objIDs.at({phytomer_parameters.inflorescence.fruit_prototype_function, build_parameters, phytomer_parameters.inflorescence.fruit_class_map_file}).at(prototype));
        } else {
            // Load new prototype
            objID_fruit = phytomer_parameters.inflorescence.fruit_prototype_function(context_ptr, 1, plantarchitecture_ptr->sampleOrganBuildParameters(build_parameters));
            std::string fruit_material_name = plantarchitecture_ptr->plant_instances.at(plantID).plant_name + "_fruit";
            plantarchitecture_ptr->nameOrganMaterials(objID_fruit, fruit_material_name);
            makeClosedFruitSurfacesOneSided(context_ptr, objID_fruit, fruit_material_name);
            recordFruitClassMap(context_ptr, objID_fruit, phytomer_parameters);
        }
    } else {
        // Flower (open or closed)
        if (phytomer_parameters.inflorescence.unique_prototypes > 0) {
            // Copy existing prototype
            int prototype = context_ptr->randu(0, int(phytomer_parameters.inflorescence.unique_prototypes - 1));
            if (is_open_flower) {
                objID_fruit = context_ptr->copyObject(plantarchitecture_ptr->unique_open_flower_prototype_objIDs.at({phytomer_parameters.inflorescence.flower_prototype_function, build_parameters}).at(prototype));
            } else {
                objID_fruit = context_ptr->copyObject(plantarchitecture_ptr->unique_closed_flower_prototype_objIDs.at({phytomer_parameters.inflorescence.flower_prototype_function, build_parameters}).at(prototype));
            }
        } else {
            // Load new prototype
            objID_fruit = phytomer_parameters.inflorescence.flower_prototype_function(context_ptr, 1, is_open_flower, plantarchitecture_ptr->sampleOrganBuildParameters(build_parameters));
            std::string flower_material_name = plantarchitecture_ptr->plant_instances.at(plantID).plant_name + (is_open_flower ? "_flower_open" : "_flower_closed");
            plantarchitecture_ptr->nameOrganMaterials(objID_fruit, flower_material_name);
        }
    }

    return objID_fruit;
}

void Phytomer::createInflorescenceGeometry(FloralBud &fbud, const helios::vec3 &fruit_base, const helios::vec3 &peduncle_axis, float pitch, float roll, float azimuth, float yaw_compound, float scale_factor, bool is_open_flower, float gravity_fraction) {
    plantarchitecture_ptr->invalidateOrganIndex();

    // Step 1: Create flower/fruit prototype based on current bud state
    const uint objID_fruit = makeInflorescenceObject(fbud, is_open_flower);

    // Step 2: Scale the flower/fruit
    vec3 fruit_scale = scale_factor * make_vec3(1, 1, 1);
    context_ptr->scaleObject(objID_fruit, fruit_scale);

    // Step 3: Apply rotations at origin in correct order (roll, pitch, azimuth)
    if (std::abs(roll) > 1e-6) {
        context_ptr->rotateObject(objID_fruit, roll, "x");
    }
    if (std::abs(pitch) > 1e-6) {
        context_ptr->rotateObject(objID_fruit, pitch, "y");
    }
    if (std::abs(azimuth) > 1e-6) {
        context_ptr->rotateObject(objID_fruit, azimuth, "z");
    }

    // Step 4: Translate to position on peduncle
    context_ptr->translateObject(objID_fruit, fruit_base);

    // Step 5: Apply compound rotation about peduncle axis
    if (std::abs(yaw_compound) > 1e-6) {
        context_ptr->rotateObject(objID_fruit, yaw_compound, fruit_base, peduncle_axis);
    }

    // The prototype's axis is +x and its up direction +z. Both are followed through the rotations above, so that the flower or fruit's orientation is recorded (AxisRotation::organ_axis and
    // organ_normal) and so that step 6 knows where the fruit points. (Rotations below the thresholds above are followed but not applied; they differ by less than a microradian.)
    float rotation_matrix[16];
    vec3 fruit_axis = make_vec3(1, 0, 0);
    vec3 fruit_normal = make_vec3(0, 0, 1);
    auto followRotation = [&fruit_axis, &fruit_normal, &rotation_matrix]() {
        vecmult(rotation_matrix, vec3(fruit_axis), fruit_axis);
        vecmult(rotation_matrix, vec3(fruit_normal), fruit_normal);
    };
    makeRotationMatrix(roll, "x", rotation_matrix);
    followRotation();
    makeRotationMatrix(pitch, "y", rotation_matrix);
    followRotation();
    makeRotationMatrix(azimuth, "z", rotation_matrix);
    followRotation();
    if (std::abs(yaw_compound) > 1e-6) {
        makeRotationMatrix(yaw_compound, peduncle_axis, rotation_matrix);
        followRotation();
    }
    fruit_axis.normalize();

    // Step 6: Turn the fruit toward hanging, about the horizontal line through its base. This comes last so that no rotation about the
    // peduncle can undo it: applied before the compound rotation, a quarter turn about a horizontal peduncle swung a hanging fruit back
    // out to the horizontal.
    if (gravity_fraction > 0.f) {
        const vec3 down = make_vec3(0, 0, -1);
        const float angle_from_down = acos_safe(fruit_axis * down);
        vec3 hinge = cross(fruit_axis, down);
        if (hinge.magnitude() < 1e-6f) {
            // Pointing straight up or down: any horizontal line serves, so take the one across the peduncle's azimuth.
            hinge = make_vec3(-std::sin(azimuth), std::cos(azimuth), 0);
        }
        hinge.normalize();
        if (angle_from_down > 1e-6f) {
            context_ptr->rotateObject(objID_fruit, gravity_fraction * angle_from_down, fruit_base, hinge);
            fruit_axis = rotatePointAboutLine(fruit_axis, nullorigin, hinge, gravity_fraction * angle_from_down);
            fruit_normal = rotatePointAboutLine(fruit_normal, nullorigin, hinge, gravity_fraction * angle_from_down);
        }
    }
    fruit_axis.normalize();
    fruit_normal.normalize();

    // Step 7: Store in floral bud data structures
    fbud.inflorescence_objIDs.push_back(objID_fruit);
    fbud.inflorescence_bases.push_back(fruit_base);

    AxisRotation flower_rotation;
    flower_rotation.pitch = pitch;
    flower_rotation.yaw = yaw_compound;
    flower_rotation.roll = roll;
    flower_rotation.azimuth = azimuth;
    flower_rotation.peduncle_axis = peduncle_axis;
    flower_rotation.gravity_fraction = gravity_fraction;
    flower_rotation.organ_axis = fruit_axis;
    flower_rotation.organ_normal = fruit_normal;
    fbud.inflorescence_rotation.push_back(flower_rotation);

    fbud.inflorescence_base_scales.push_back(scale_factor);

    assert(fbud.inflorescence_objIDs.size() == fbud.inflorescence_bases.size());
    assert(fbud.inflorescence_bases.size() == fbud.inflorescence_rotation.size());
    assert(fbud.inflorescence_rotation.size() == fbud.inflorescence_base_scales.size());
}

void Phytomer::placeInflorescenceAtFrame(FloralBud &fbud, const helios::vec3 &organ_base, const helios::vec3 &organ_axis, const helios::vec3 &organ_normal, float scale_factor, bool is_open_flower, FloralPlacement placement) {
    plantarchitecture_ptr->invalidateOrganIndex();
    if (organ_axis.magnitude() < 1e-6f || organ_normal.magnitude() < 1e-6f || std::fabs(normalize(organ_axis) * normalize(organ_normal)) > 1e-3f) {
        helios_runtime_error("ERROR (Phytomer::placeInflorescenceAtFrame): The orientation given for a flower or fruit is not a pair of perpendicular directions. This is a bug in the plant architecture plug-in.");
    }
    const vec3 axis = normalize(organ_axis);
    const uint2 storage_index = getFloralBudStorageIndex(fbud);
    if (storage_index.x >= peduncle_vertices.size() || storage_index.y >= peduncle_vertices.at(storage_index.x).size() || peduncle_vertices.at(storage_index.x).at(storage_index.y).size() < 2) {
        helios_runtime_error("ERROR (Phytomer::placeInflorescenceAtFrame): The floral bud has no stored peduncle centerline to attach a flower or fruit to. This is a bug in the plant architecture plug-in.");
    }

    const uint objID_organ = makeInflorescenceObject(fbud, is_open_flower);
    context_ptr->scaleObject(objID_organ, scale_factor * make_vec3(1, 1, 1));

    // The prototype's +x is turned onto the axis by the smallest turn, and the organ is then rolled about the axis until its +z is on the normal
    vec3 turned_normal = make_vec3(0, 0, 1);
    const vec3 x_axis = make_vec3(1, 0, 0);
    vec3 turn_axis = cross(x_axis, axis);
    const float turn_angle = acos_safe(std::clamp(x_axis * axis, -1.f, 1.f));
    if (turn_axis.magnitude() < 1e-6f) {
        // Along +x already, or straight against it, for which any line perpendicular to +x serves
        turn_axis = make_vec3(0, 0, 1);
    }
    turn_axis.normalize();
    if (turn_angle > 1e-7f) {
        context_ptr->rotateObject(objID_organ, turn_angle, nullorigin, turn_axis);
        turned_normal = rotatePointAboutLine(turned_normal, nullorigin, turn_axis, turn_angle);
    }
    vec3 normal = organ_normal - (organ_normal * axis) * axis;
    normal.normalize();
    const float roll_angle = std::atan2(cross(turned_normal, normal) * axis, turned_normal * normal);
    if (std::fabs(roll_angle) > 1e-7f) {
        context_ptr->rotateObject(objID_organ, roll_angle, nullorigin, axis);
        turned_normal = rotatePointAboutLine(turned_normal, nullorigin, axis, roll_angle);
    }
    context_ptr->translateObject(objID_organ, organ_base);

    // The direction of the peduncle where the organ is attached, at the point of the stored centerline nearest the attachment point
    const vec3 peduncle_axis = polylineTangentAtClosestPoint(peduncle_vertices.at(storage_index.x).at(storage_index.y), organ_base);

    AxisRotation organ_rotation;
    organ_rotation.peduncle_axis = peduncle_axis;
    organ_rotation.gravity_fraction = 0;
    organ_rotation.organ_axis = axis;
    organ_rotation.organ_normal = normalize(turned_normal);
    organ_rotation.organ_placement = placement;

    fbud.inflorescence_objIDs.push_back(objID_organ);
    fbud.inflorescence_bases.push_back(organ_base);
    fbud.inflorescence_rotation.push_back(organ_rotation);
    fbud.inflorescence_base_scales.push_back(scale_factor);
}

FloralBudHold Phytomer::captureFloralBudHold(const FloralBud &fbud) const {
    const uint2 storage_index = getFloralBudStorageIndex(fbud);
    if (storage_index.x >= peduncle_vertices.size() || storage_index.y >= peduncle_vertices.at(storage_index.x).size() || peduncle_vertices.at(storage_index.x).at(storage_index.y).size() < 2) {
        helios_runtime_error("ERROR (Phytomer::captureFloralBudHold): A floral bud whose peduncle is to be kept has no stored peduncle centerline. This is a bug in the plant architecture plug-in.");
    }
    FloralBudHold hold;
    hold.peduncle_placement = fbud.peduncle_placement;
    hold.previous_state = fbud.state;
    hold.centerline = peduncle_vertices.at(storage_index.x).at(storage_index.y);
    if (storage_index.x < peduncle_radii.size() && storage_index.y < peduncle_radii.at(storage_index.x).size()) {
        hold.radii = peduncle_radii.at(storage_index.x).at(storage_index.y);
    }
    for (size_t organ = 0; organ < fbud.inflorescence_objIDs.size() && organ < fbud.inflorescence_bases.size() && organ < fbud.inflorescence_rotation.size(); organ++) {
        const AxisRotation &rotation = fbud.inflorescence_rotation.at(organ);
        vec3 axis = rotation.organ_axis;
        vec3 normal = rotation.organ_normal;
        // Every turn given by collision avoidance, fruit-branch tilts and solid-obstacle adjustment together, is about the organ's attachment point as it now stands
        if (rotation.collision_turn_angle != 0.f) {
            axis = rotatePointAboutLine(axis, nullorigin, rotation.collision_turn_axis, -rotation.collision_turn_angle);
            normal = rotatePointAboutLine(normal, nullorigin, rotation.collision_turn_axis, -rotation.collision_turn_angle);
        }
        hold.organ_bases.push_back(fbud.inflorescence_bases.at(organ));
        hold.organ_axes.push_back(axis);
        hold.organ_normals.push_back(normal);
        hold.organ_placements.push_back(rotation.organ_placement);
        hold.organ_base_scales.push_back(organ < fbud.inflorescence_base_scales.size() ? fbud.inflorescence_base_scales.at(organ) : 1.f);
    }
    // A swing given by fruit-branch collision avoidance is about the bud's base, and carried the axes of the collision turns with it, so it is taken out after them
    if (fbud.contact_swing_angle != 0.f) {
        for (vec3 &node: hold.centerline) {
            node = rotatePointAboutLine(node, fbud.base_position, fbud.contact_swing_axis, -fbud.contact_swing_angle);
        }
        for (size_t organ = 0; organ < hold.organ_bases.size(); organ++) {
            hold.organ_bases.at(organ) = rotatePointAboutLine(hold.organ_bases.at(organ), fbud.base_position, fbud.contact_swing_axis, -fbud.contact_swing_angle);
            hold.organ_axes.at(organ) = rotatePointAboutLine(hold.organ_axes.at(organ), nullorigin, fbud.contact_swing_axis, -fbud.contact_swing_angle);
            hold.organ_normals.at(organ) = rotatePointAboutLine(hold.organ_normals.at(organ), nullorigin, fbud.contact_swing_axis, -fbud.contact_swing_angle);
        }
    }
    return hold;
}

void PlantArchitecture::ensureInflorescencePrototypesInitialized(const PhytomerParameters &params, uint plantID) {
    if (params.inflorescence.unique_prototypes > 0) {
        const std::string &plant_name = plant_instances.at(plantID).plant_name;
        // Each prototype of a set is built from its own sample of the plant's organ parameters, so that a set shared by every plant with the same distributions spans them. A set is added to when a plant asks
        // for more prototypes than those before it, and one that asks for fewer draws from the first of them.
        const std::map<std::string, BuildParameterDistribution> &build_parameters = plant_instances.at(plantID).organ_build_parameters;
        // Initialize closed flower prototypes
        const auto flower_key = std::make_pair(params.inflorescence.flower_prototype_function, build_parameters);
        if (params.inflorescence.flower_prototype_function != nullptr) {
            std::vector<uint> &prototypes = unique_closed_flower_prototype_objIDs[flower_key];
            while (prototypes.size() < params.inflorescence.unique_prototypes) {
                const uint objID_flower = params.inflorescence.flower_prototype_function(context_ptr, 1, false, sampleOrganBuildParameters(build_parameters));
                nameOrganMaterials(objID_flower, plant_name + "_flower_closed");
                context_ptr->hideObject(objID_flower);
                prototypes.push_back(objID_flower);
            }
        }
        // Initialize open flower prototypes
        if (params.inflorescence.flower_prototype_function != nullptr) {
            std::vector<uint> &prototypes = unique_open_flower_prototype_objIDs[flower_key];
            while (prototypes.size() < params.inflorescence.unique_prototypes) {
                const uint objID_flower = params.inflorescence.flower_prototype_function(context_ptr, 1, true, sampleOrganBuildParameters(build_parameters));
                nameOrganMaterials(objID_flower, plant_name + "_flower_open");
                context_ptr->hideObject(objID_flower);
                prototypes.push_back(objID_flower);
            }
        }
        // Initialize fruit prototypes
        const auto fruit_key = std::make_tuple(params.inflorescence.fruit_prototype_function, build_parameters, params.inflorescence.fruit_class_map_file);
        if (params.inflorescence.fruit_prototype_function != nullptr) {
            std::vector<uint> &prototypes = unique_fruit_prototype_objIDs[fruit_key];
            while (prototypes.size() < params.inflorescence.unique_prototypes) {
                const uint objID_fruit = params.inflorescence.fruit_prototype_function(context_ptr, 1, sampleOrganBuildParameters(build_parameters));
                nameOrganMaterials(objID_fruit, plant_name + "_fruit");
                makeClosedFruitSurfacesOneSided(context_ptr, objID_fruit, plant_name + "_fruit");
                recordFruitClassMap(context_ptr, objID_fruit, params);
                context_ptr->hideObject(objID_fruit);
                prototypes.push_back(objID_fruit);
            }
        }
    }
}

std::map<std::string, float> PlantArchitecture::sampleOrganBuildParameters(const std::map<std::string, BuildParameterDistribution> &organ_build_parameters) const {
    std::map<std::string, float> sampled_parameters;
    for (const auto &[parameter_name, distribution]: organ_build_parameters) {
        sampled_parameters.emplace(parameter_name, distribution.sample(*generator));
    }
    return sampled_parameters;
}

float Phytomer::getReconciledPeduncleRadius() {
    // The peduncle attaches to the culm at a single point -- Shoot::addTerminalFloralBud puts its base on the last internode vertex -- so if the two tubes disagree in radius the join is a visible step
    // rather than a taper. They were free to disagree: the peduncle radius is an independent constant, while the internode radius comes from the pipe model, which sizes each internode from the leaf area
    // above it. The terminal internode carries the inflorescence rather than leaves, so the pipe model gives it almost nothing and it ends up far thinner than the structure it has to support.
    //
    // Reconciling against the culm rather than clamping in one direction matters because the error runs both ways: sorghum's peduncle was about 2.7x wider than its culm tip, maize's about 1.9x narrower.
    const float culm_tip_radius = getInternodeRadius(1.f);
    if (culm_tip_radius <= 0.f || !peduncleShouldMatchCulm()) {
        // Nothing to match against, or a lateral peduncle whose configured radius is meaningful in its own right.
        return phytomer_parameters.peduncle.radius.val();
    }

    // A peduncle is slightly narrower than the culm bearing it, continuing the stem's taper rather than stepping down. No measured peduncle diameter was found in the literature for either species, so this
    // ratio is a calibration.
    //
    // The reconciled radius is used directly rather than being bounded by the configured one, because the mismatch runs in both directions: sorghum's peduncle was about 2.7x too wide, maize's about 1.9x
    // too narrow, and a one-sided bound would correct only one of them.
    constexpr float peduncle_to_culm_radius_ratio = 0.9f;
    return peduncle_to_culm_radius_ratio * culm_tip_radius;
}

std::vector<RGBcolor> Phytomer::getPeduncleNodeColors(size_t node_count) const {
    std::vector<RGBcolor> colors(node_count, phytomer_parameters.peduncle.color);
    if (node_count < 3 || !peduncleShouldMatchCulm()) {
        // With a single segment there is no room for a blend, and a lateral peduncle does not continue the stem.
        return colors;
    }
    const RGBcolor &culm_color = phytomer_parameters.internode.color;
    const RGBcolor &peduncle_color = phytomer_parameters.peduncle.color;
    for (size_t node = 0; node + 1 < node_count; node++) {
        const float blend = float(node) / float(node_count - 2);
        colors.at(node) = make_RGBcolor(culm_color.r + (peduncle_color.r - culm_color.r) * blend, culm_color.g + (peduncle_color.g - culm_color.g) * blend,
                                        culm_color.b + (peduncle_color.b - culm_color.b) * blend);
    }
    return colors;
}

vec3 Phytomer::bendPeduncleAxis(const vec3 &peduncle_axis, float curvature_degrees_per_meter, float segment_length) {
    if (curvature_degrees_per_meter == 0.f) {
        return peduncle_axis;
    }
    const vec3 target = curvature_degrees_per_meter > 0.f ? make_vec3(0, 0, 1) : make_vec3(0, 0, -1);

    // The bend is about the horizontal axis across the peduncle, so that it turns purely up or down.
    vec3 horizontal_bending_axis = cross(peduncle_axis, make_vec3(0, 0, 1));
    const float axis_magnitude = horizontal_bending_axis.magnitude();
    if (axis_magnitude < 1e-6f) {
        // Along the vertical there is no horizontal axis to bend about. A peduncle pointing straight up with a negative curvature used to be snapped to hang straight down here, and with a threshold of 1e-3
        // that caught any peduncle within 0.06 degrees of vertical: a head meant to nod a few degrees was turned upside down in one segment. With no direction to bend in, it is left as it is.
        return peduncle_axis * target > 0.f ? target : peduncle_axis;
    }
    horizontal_bending_axis = horizontal_bending_axis / axis_magnitude;

    // Clamped so as not to overshoot the vertical the peduncle is being turned toward
    const float theta_curvature = deg2rad(curvature_degrees_per_meter * segment_length);
    const float theta_from_target = std::acos(std::clamp(peduncle_axis * target, -1.f, 1.f));
    if (std::fabs(theta_curvature) >= theta_from_target) {
        return target;
    }
    vec3 bent_axis = rotatePointAboutLine(peduncle_axis, nullorigin, horizontal_bending_axis, theta_curvature);
    bent_axis.normalize();
    return bent_axis;
}

bool Phytomer::peduncleShouldMatchCulm() const {
    // Only a peduncle that continues the stem's own axis should be sized from it. That is the case for a terminal inflorescence on an unbranched herbaceous culm -- a grass panicle or tassel sits directly on
    // the stem apex, is the same organ continued, and looks wrong at any radius the stem does not lead into.
    //
    // A lateral peduncle is a different structure: the flower stalks of almond, apple, walnut and the other woody species in the library are deliberately slender (0.5-1 mm) and hang off branches that
    // thicken to centimeters, so matching them to their parent would replace a flower stalk with a stub. Those keep their configured radius.
    if (!parent_shoot_ptr->shoot_parameters.phytomer_parameters.internode.image_texture.empty()) {
        // A bark texture marks a woody stem.
        return false;
    }
    return shoot_index.x + 1 == shoot_index.z;
}

void Phytomer::updatePeduncleRadii() {
    // Most phytomers on most plants carry no peduncle geometry at all, and this runs for every phytomer on every time step from the girth loop. Establishing that there is nothing to update costs a walk
    // over the bud lists; computing the radius first does not, since getReconciledPeduncleRadius() measures the internode. Check first, so the common case exits before doing any of that work.
    bool has_peduncle_geometry = false;
    for (const auto &petiole: floral_buds) {
        for (const auto &fbud: petiole) {
            if (!fbud.peduncle_objIDs.empty()) {
                has_peduncle_geometry = true;
                break;
            }
        }
        if (has_peduncle_geometry) {
            break;
        }
    }
    if (!has_peduncle_geometry) {
        return;
    }

    const float radius = getReconciledPeduncleRadius();

    for (uint petiole_idx = 0; petiole_idx < floral_buds.size(); petiole_idx++) {
        for (auto &fbud: floral_buds.at(petiole_idx)) {
            for (uint objID: fbud.peduncle_objIDs) {
                if (!context_ptr->doesObjectExist(objID)) {
                    continue;
                }
                const std::vector<float> existing_radii = context_ptr->getTubeObjectNodeRadii(objID);
                if (existing_radii.empty()) {
                    continue;
                }
                // setTubeRadii() regenerates the tube's primitives, so it is worth confirming there is actually a change to apply. The radius converges as the culm stops thickening, after which every
                // remaining time step would otherwise rebuild the same geometry to the same dimensions. A prescribed peduncle keeps the radii it was given.
                bool radii_differ = false;
                for (float existing_radius: existing_radii) {
                    if (std::abs(existing_radius - radius) > 1e-9f) {
                        radii_differ = true;
                        break;
                    }
                }
                if (radii_differ && fbud.peduncle_placement != FloralPlacement::PRESCRIBED) {
                    context_ptr->setTubeRadii(objID, std::vector<float>(existing_radii.size(), radius));
                }

                // The peduncle tube is built once, at the height the culm had that day, and nothing carries it upward as the internode beneath it goes on elongating: Shoot::updateShootNodes() rebuilds the
                // internode tube and repositions petioles and leaves, but never peduncles. Re-anchoring it to the floral bud's base -- which does track the internode tip -- keeps the two joined; without
                // this a mature sorghum culm ends nearly half a metre below its own panicle, with the head left floating.
                //
                // The anchor is measured from the rendered geometry, which is what has to be placed correctly. Phytomer::setPetioleBase() and Phytomer::setLeafScaleFraction() both translate peduncle
                // objects by a shift derived from the PETIOLE base -- correct for an axillary bud, which sits there, and wrong for a terminal bud, which is anchored to the internode tip.
                //
                // The attachment is the tube's first node, whatever direction the peduncle leaves in. Taking the bottom of the bounding box instead assumed the peduncle rises from its lowest point,
                // which a tilted or drooping pedicel, or one swung out of a branch (see applyPeduncleSwing()), does not; such tubes were then rebuilt on every time step.
                std::vector<vec3> nodes = context_ptr->getTubeObjectNodes(objID);
                if (!nodes.empty()) {
                    const vec3 node_base = nodes.front();
                    const vec3 anchor_shift = fbud.base_position - node_base;
                    if (anchor_shift.magnitude() > 1e-6f) {
                        // Rewritten through the node list, which Context::setTubeNodes() takes in world coordinates and rebuilds the primitives from.
                        for (vec3 &node: nodes) {
                            node = fbud.base_position + (node - node_base);
                        }
                        context_ptr->setTubeNodes(objID, nodes);
                    }
                }
            }
            // Keep the stored radius in step with the geometry, since it is what gets written out when the plant structure is saved to XML.
            if (petiole_idx < peduncle_radius.size() && fbud.bud_index < peduncle_radius.at(petiole_idx).size()) {
                peduncle_radius.at(petiole_idx).at(fbud.bud_index) = radius;
            }
        }
    }
}

void Phytomer::updateInflorescence(FloralBud &fbud, const FloralBudHold *hold) {
    plantarchitecture_ptr->invalidateOrganIndex();
    // The peduncle is rebuilt here from the bud's base, so any swing it had been given out of a branch (see applyPeduncleSwing()) goes with it.
    fbud.contact_swing_axis = make_vec3(0, 0, 1);
    fbud.contact_swing_angle = 0.f;
    // Assign the member rather than a local of the same name, so that whether peduncle geometry was
    // actually built here is the same flag consulted later when that geometry is deleted.
    this->build_context_geometry_peduncle = plantarchitecture_ptr->build_context_geometry_peduncle;

    uint Ndiv_peduncle_length = std::max(uint(1), phytomer_parameters.peduncle.length_segments);
    uint Ndiv_peduncle_radius = std::max(uint(3), phytomer_parameters.peduncle.radial_subdivisions);
    if (phytomer_parameters.peduncle.length_segments == 0 || phytomer_parameters.peduncle.radial_subdivisions < 3) {
        this->build_context_geometry_peduncle = false;
    }

    // Sample length once before calculating dr (same fix as petioles - don't resample until after geometry is created)
    float peduncle_length = phytomer_parameters.peduncle.length.val();
    float dr_peduncle = peduncle_length / float(Ndiv_peduncle_length);

    std::vector<vec3> peduncle_vertices(phytomer_parameters.peduncle.length_segments + 1);
    peduncle_vertices.at(0) = fbud.base_position;
    std::vector<float> peduncle_radii(phytomer_parameters.peduncle.length_segments + 1);
    peduncle_radii.at(0) = getReconciledPeduncleRadius();
    std::vector<RGBcolor> peduncle_colors = getPeduncleNodeColors(phytomer_parameters.peduncle.length_segments + 1);

    vec3 peduncle_axis = getAxisVector(1.f, getInternodeNodePositions());

    // Create local copy of inflorescence_bending_axis that will be rotated with the peduncle
    vec3 inflorescence_bending_axis_actual = inflorescence_bending_axis;

    // peduncle pitch rotation
    if (phytomer_parameters.peduncle.pitch.val() != 0.f || fbud.base_rotation.pitch != 0.f) {
        peduncle_axis = rotatePointAboutLine(peduncle_axis, nullorigin, inflorescence_bending_axis_actual, deg2rad(phytomer_parameters.peduncle.pitch.val()) + fbud.base_rotation.pitch);
    }

    // rotate peduncle to azimuth of petiole and apply peduncle base yaw rotation
    vec3 internode_axis = getAxisVector(1.f, getInternodeNodePositions());
    vec3 parent_petiole_base_axis;
    if (petiole_vertices.empty()) {
        // No petioles - use internode axis instead
        parent_petiole_base_axis = internode_axis;
    } else {
        parent_petiole_base_axis = getPetioleAxisVector(0.f, fbud.parent_index);
    }
    float parent_petiole_azimuth = -std::atan2(parent_petiole_base_axis.y, parent_petiole_base_axis.x);
    float current_peduncle_azimuth = -std::atan2(peduncle_axis.y, peduncle_axis.x);
    float azimuthal_rotation = current_peduncle_azimuth - parent_petiole_azimuth;
    peduncle_axis = rotatePointAboutLine(peduncle_axis, nullorigin, internode_axis, azimuthal_rotation);
    // Rotate the bending axis by the same azimuthal angle to keep it perpendicular to the peduncle
    inflorescence_bending_axis_actual = rotatePointAboutLine(inflorescence_bending_axis_actual, nullorigin, internode_axis, azimuthal_rotation);

    // Turn the peduncle about the internode away from the side of the node the leaf is on. It is read here and resampled once at the end of this function, like the roll.
    const float peduncle_yaw = phytomer_parameters.peduncle.yaw.val();
    if (peduncle_yaw != 0.f) {
        peduncle_axis = rotatePointAboutLine(peduncle_axis, nullorigin, internode_axis, deg2rad(peduncle_yaw));
        inflorescence_bending_axis_actual = rotatePointAboutLine(inflorescence_bending_axis_actual, nullorigin, internode_axis, deg2rad(peduncle_yaw));
    }

    float theta_base = fabs(cart2sphere(peduncle_axis).zenith);

    // Apply collision avoidance for peduncle direction (if enabled) - following petiole pattern
    vec3 collision_optimal_peduncle_direction;
    bool peduncle_collision_active = false;

    if (plantarchitecture_ptr->fruit_collision_detection_enabled) {
        collision_optimal_peduncle_direction = calculateCollisionAvoidanceDirection(fbud.base_position, peduncle_axis, peduncle_collision_active);
    }

    if (peduncle_collision_active) {
        float inertia_weight = plantarchitecture_ptr->collision_inertia_weight;
        vec3 natural_peduncle_direction = peduncle_axis;

        // Blend natural peduncle direction with optimal direction
        // inertia = 1.0: use natural direction (no collision avoidance)
        // inertia = 0.0: use optimal direction (full collision avoidance)
        peduncle_axis = inertia_weight * natural_peduncle_direction + (1.0f - inertia_weight) * collision_optimal_peduncle_direction;
        peduncle_axis.normalize();
    }

    // Sample curvature once and store (avoids resampling each iteration which was a bug - same fix as petioles)
    float peduncle_curvature = phytomer_parameters.peduncle.curvature.val();
    phytomer_parameters.peduncle.curvature.resample();

    // Read the roll here so that the value stored below is the same one the inflorescence yaw is
    // built from further down. It must NOT be resampled here: peduncle.roll is resampled once at
    // the end of this function, and drawing a second sample would both shift every subsequent
    // random draw for the plant and store a roll that was never applied to any geometry.
    float peduncle_roll = phytomer_parameters.peduncle.roll.val();

    // Store actual sampled peduncle parameters for XML reconstruction. They are stored where the bud is held in floral_buds, not at
    // (parent_index, bud_index): a terminal bud has a parent_index of 0, so it would have taken the slot of an axillary bud on petiole 0.
    const uint2 storage_index = getFloralBudStorageIndex(fbud);
    const uint petiole_idx = storage_index.x;
    const uint bud_idx = storage_index.y;
    if (petiole_idx >= this->peduncle_length.size()) {
        // Terminal buds are held after the per-petiole entries, which is past the storage sized for the petioles.
        this->peduncle_vertices.resize(petiole_idx + 1);
        this->peduncle_radii.resize(petiole_idx + 1);
        this->peduncle_length.resize(petiole_idx + 1);
        this->peduncle_radius.resize(petiole_idx + 1);
        this->peduncle_pitch.resize(petiole_idx + 1);
        this->peduncle_curvature.resize(petiole_idx + 1);
        this->peduncle_roll.resize(petiole_idx + 1);
        this->peduncle_yaw.resize(petiole_idx + 1);
    }
    if (this->peduncle_length.at(petiole_idx).size() <= bud_idx) {
        this->peduncle_length.at(petiole_idx).resize(bud_idx + 1);
        this->peduncle_radius.at(petiole_idx).resize(bud_idx + 1);
        this->peduncle_pitch.at(petiole_idx).resize(bud_idx + 1);
        this->peduncle_curvature.at(petiole_idx).resize(bud_idx + 1);
        this->peduncle_roll.at(petiole_idx).resize(bud_idx + 1);
        this->peduncle_yaw.at(petiole_idx).resize(bud_idx + 1);
    }
    this->peduncle_length.at(petiole_idx).at(bud_idx) = peduncle_length;
    if (hold != nullptr) {
        float kept_length = 0;
        for (size_t node = 1; node < hold->centerline.size(); node++) {
            kept_length += (hold->centerline.at(node) - hold->centerline.at(node - 1)).magnitude();
        }
        this->peduncle_length.at(petiole_idx).at(bud_idx) = kept_length;
    }
    this->peduncle_radius.at(petiole_idx).at(bud_idx) = phytomer_parameters.peduncle.radius.val();
    this->peduncle_pitch.at(petiole_idx).at(bud_idx) = phytomer_parameters.peduncle.pitch.val();
    this->peduncle_curvature.at(petiole_idx).at(bud_idx) = peduncle_curvature;
    this->peduncle_roll.at(petiole_idx).at(bud_idx) = peduncle_roll;
    this->peduncle_yaw.at(petiole_idx).at(bud_idx) = peduncle_yaw;

    for (int i = 1; i <= phytomer_parameters.peduncle.length_segments; i++) {
        peduncle_axis = bendPeduncleAxis(peduncle_axis, peduncle_curvature, dr_peduncle);

        peduncle_vertices.at(i) = peduncle_vertices.at(i - 1) + dr_peduncle * peduncle_axis;

        peduncle_radii.at(i) = peduncle_radii.at(0);
    }

    // A peduncle that was posed or prescribed keeps its centerline in place of the one just generated. The generated one is still worked out above, so that the same random draws are made.
    vec3 hold_shift = nullorigin;
    if (hold != nullptr) {
        if (hold->centerline.size() < 2) {
            helios_runtime_error("ERROR (Phytomer::updateInflorescence): A floral bud that keeps its peduncle has no centerline to keep. This is a bug in the plant architecture plug-in.");
        }
        const vec3 base_offset = fbud.base_position - hold->centerline.front();
        if (base_offset.magnitude() > 1e-4f) {
            helios_runtime_error("ERROR (Phytomer::updateInflorescence): The peduncle a floral bud keeps starts " + std::to_string(base_offset.magnitude()) + " m from the bud. This is a bug in the plant architecture plug-in.");
        }
        const float reconciled_radius = peduncle_radii.at(0);
        hold_shift = base_offset;
        peduncle_vertices = hold->centerline;
        for (vec3 &node: peduncle_vertices) {
            node = node + base_offset;
        }
        if (hold->peduncle_placement == FloralPlacement::PRESCRIBED && hold->radii.size() == peduncle_vertices.size()) {
            peduncle_radii = hold->radii;
        } else {
            peduncle_radii.assign(peduncle_vertices.size(), reconciled_radius);
        }
        peduncle_colors = getPeduncleNodeColors(peduncle_vertices.size());
        fbud.peduncle_placement = hold->peduncle_placement;
    }

    if (build_context_geometry_peduncle) {
        fbud.peduncle_objIDs.push_back(context_ptr->addTubeObject(Ndiv_peduncle_radius, peduncle_vertices, peduncle_radii, peduncle_colors));
        context_ptr->setPrimitiveData(context_ptr->getObjectPrimitiveUUIDs(fbud.peduncle_objIDs.back()), "object_label", "peduncle");
        std::string peduncle_material_name = plantarchitecture_ptr->plant_instances.at(plantID).plant_name + "_" + parent_shoot_ptr->shoot_type_label + "_peduncle";
        plantarchitecture_ptr->nameOrganMaterials(fbud.peduncle_objIDs.back(), peduncle_material_name);
    }

    // Store peduncle vertices for later axis vector calculations
    // Use the parent_index to determine which petiole this floral bud belongs to (petiole_idx already defined above)

    // Ensure the peduncle_vertices storage has the right size for this floral bud
    if (this->peduncle_vertices.at(petiole_idx).size() <= bud_idx) {
        this->peduncle_vertices.at(petiole_idx).resize(bud_idx + 1);
    }
    this->peduncle_vertices.at(petiole_idx).at(bud_idx) = peduncle_vertices;

    // Store peduncle radii alongside vertices for exact geometry reconstruction
    if (this->peduncle_radii.at(petiole_idx).size() <= bud_idx) {
        this->peduncle_radii.at(petiole_idx).resize(bud_idx + 1);
    }
    this->peduncle_radii.at(petiole_idx).at(bud_idx) = peduncle_radii;

    // Resample parameters after geometry is created (same pattern as petioles - avoids mismatch between saved values and geometry)
    phytomer_parameters.peduncle.length.resample();
    phytomer_parameters.peduncle.radius.resample();
    phytomer_parameters.peduncle.pitch.resample();
    phytomer_parameters.peduncle.yaw.resample();

    // Create unique inflorescence prototypes for each shoot type so we can simply copy them for each leaf
    plantarchitecture_ptr->ensureInflorescencePrototypesInitialized(phytomer_parameters, plantID);

    int flowers_per_peduncle = phytomer_parameters.inflorescence.flowers_per_peduncle.val();
    // A bud with flowers or fruit that were posed or prescribed keeps its number of them, so that each of those keeps where it was attached and how it was turned; the drawn number is not used. The
    // other organs of such a bud are placed by the model along the peduncle the bud has kept.
    const bool hold_has_placed_organs =
            hold != nullptr && std::any_of(hold->organ_placements.begin(), hold->organ_placements.end(), [](FloralPlacement placement) { return placement != FloralPlacement::GROWN; });
    if (fbud.prescribed_flower_count > 0) {
        flowers_per_peduncle = static_cast<int>(fbud.prescribed_flower_count);
    } else if (hold_has_placed_organs) {
        flowers_per_peduncle = static_cast<int>(hold->organ_bases.size());
    }
    const bool holds_organs = hold_has_placed_organs && hold->organ_bases.size() == static_cast<size_t>(flowers_per_peduncle);
    const bool was_flower = hold != nullptr && (hold->previous_state == BUD_FLOWER_CLOSED || hold->previous_state == BUD_FLOWER_OPEN);
    const bool is_flower = fbud.state == BUD_FLOWER_CLOSED || fbud.state == BUD_FLOWER_OPEN;
    float flower_offset_val = clampFlowerOffset(flowers_per_peduncle, phytomer_parameters.petiole.petioles_per_internode, phytomer_parameters.inflorescence.flower_offset.val());
    for (int fruit = 0; fruit < flowers_per_peduncle; fruit++) {
        // Determine scale factor based on bud state
        float scale_factor;
        if (fbud.state == BUD_FRUITING) {
            scale_factor = phytomer_parameters.inflorescence.fruit_prototype_scale.val();
            phytomer_parameters.inflorescence.fruit_prototype_scale.resample();
        } else {
            scale_factor = phytomer_parameters.inflorescence.flower_prototype_scale.val();
            phytomer_parameters.inflorescence.flower_prototype_scale.resample();
        }

        float ind_from_tip = inflorescencePositionFromTip(fruit, flowers_per_peduncle, phytomer_parameters.petiole.petioles_per_internode);

        // Calculate position on peduncle
        vec3 fruit_base = peduncle_vertices.back();
        float frac = 1;
        if (flowers_per_peduncle > 1 && flower_offset_val > 0) {
            if (ind_from_tip != 0) {
                float offset = (ind_from_tip - 0.5f) * flower_offset_val * phytomer_parameters.peduncle.length.val();
                if (phytomer_parameters.peduncle.length.val() > 0) {
                    frac = 1.f - offset / phytomer_parameters.peduncle.length.val();
                }
                fruit_base = PlantArchitecture::interpolateTube(peduncle_vertices, frac);
            }
        }

        // Calculate compound rotation about the peduncle
        float compound_rotation = 0;
        if (flowers_per_peduncle > 1) {
            if (flower_offset_val == 0) {
                // flowers/fruit are all at the tip, so just equally distribute them about the azimuth
                float dphi = PI_F / (floor(0.5 * float(flowers_per_peduncle - 1)) + 1);
                compound_rotation = -float(PI_F) + dphi * (fruit + 0.5f);
            } else {
                compound_rotation = deg2rad(phytomer_parameters.internode.phyllotactic_angle.val()) * float(ind_from_tip) + 2.f * PI_F / float(phytomer_parameters.petiole.petioles_per_internode) * float(fruit);
                phytomer_parameters.internode.phyllotactic_angle.resample();
            }
        }

        vec3 peduncle_axis = getAxisVector(frac, peduncle_vertices);

        // Calculate rotation parameters (sample BEFORE resampling for XML storage)
        float applied_roll = deg2rad(phytomer_parameters.inflorescence.roll.val());
        phytomer_parameters.inflorescence.roll.resample();

        float applied_pitch_param = deg2rad(phytomer_parameters.inflorescence.pitch.val());
        phytomer_parameters.inflorescence.pitch.resample();

        // Calculate pitch with peduncle alignment. Gravity turns a fruit toward hanging after all other rotations (see createInflorescenceGeometry()).
        float pitch_inflorescence = -asin_safe(peduncle_axis.z) + applied_pitch_param;
        float gravity_fraction = 0.f;
        if (fbud.state == BUD_FRUITING) {
            gravity_fraction = phytomer_parameters.inflorescence.fruit_gravity_factor_fraction.val();
        }
        phytomer_parameters.inflorescence.fruit_gravity_factor_fraction.resample();

        // Calculate azimuth to align with peduncle orientation. The prototype is built along +x and pitched about y, so it stays in the xz-plane until this rotation swings it into the peduncle's own
        // azimuthal plane -- which is +atan2, not -atan2. Negating it mirrors the flower across the xz-plane, leaving the peduncle's elevation in an angle that is meant to be measured from the peduncle.
        float azimuth = std::atan2(peduncle_axis.y, peduncle_axis.x);

        // Calculate compound yaw (peduncle roll + compound rotation)
        float yaw_compound = deg2rad(peduncle_roll) + compound_rotation;

        // Determine if flower is open
        bool is_open_flower = (fbud.state == BUD_FLOWER_OPEN);

        if (holds_organs && hold->organ_placements.at(fruit) != FloralPlacement::GROWN) {
            // A prescribed organ keeps its size while it stays the same kind of organ; a flower that becomes a fruit takes the fruit's size
            float organ_scale = scale_factor;
            if (hold->organ_placements.at(fruit) == FloralPlacement::PRESCRIBED && was_flower == is_flower) {
                organ_scale = hold->organ_base_scales.at(fruit);
            }
            placeInflorescenceAtFrame(fbud, hold->organ_bases.at(fruit) + hold_shift, hold->organ_axes.at(fruit), hold->organ_normals.at(fruit), organ_scale, is_open_flower, hold->organ_placements.at(fruit));
        } else {
            // Call unified creation function
            createInflorescenceGeometry(fbud, fruit_base, peduncle_axis, pitch_inflorescence, applied_roll, azimuth, yaw_compound, scale_factor, is_open_flower, gravity_fraction);
        }
    }
    phytomer_parameters.inflorescence.flowers_per_peduncle.resample();
    phytomer_parameters.peduncle.roll.resample();

    if (plantarchitecture_ptr->output_object_data.at("age")) {
        context_ptr->setObjectData(fbud.inflorescence_objIDs, "age", fbud.age);
        context_ptr->setObjectData(fbud.peduncle_objIDs, "age", fbud.age);
    }

    if (plantarchitecture_ptr->output_object_data.at("rank")) {
        context_ptr->setObjectData(fbud.peduncle_objIDs, "rank", rank);
        context_ptr->setObjectData(fbud.inflorescence_objIDs, "rank", rank);
    }

    if (plantarchitecture_ptr->output_object_data.at("plant_name")) {
        context_ptr->setObjectData(fbud.peduncle_objIDs, "plant_name", plantarchitecture_ptr->plant_instances.at(plantID).plant_name);
        context_ptr->setObjectData(fbud.inflorescence_objIDs, "plant_name", plantarchitecture_ptr->plant_instances.at(plantID).plant_name);
    }

    if (plantarchitecture_ptr->output_object_data.at("peduncleID")) {
        for (uint objID: fbud.peduncle_objIDs) {
            context_ptr->setObjectData(objID, "peduncleID", (int) objID);
        }
    }
    for (uint objID: fbud.inflorescence_objIDs) {
        if (fbud.state == BUD_FLOWER_CLOSED && plantarchitecture_ptr->output_object_data.at("closedflowerID")) {
            context_ptr->setObjectData(objID, "closedflowerID", (int) objID);
        } else if (fbud.state == BUD_FLOWER_OPEN && plantarchitecture_ptr->output_object_data.at("openflowerID")) {
            context_ptr->clearObjectData(objID, "closedflowerID");
            context_ptr->setObjectData(objID, "openflowerID", (int) objID);
        } else if (plantarchitecture_ptr->output_object_data.at("fruitID")) {
            context_ptr->setObjectData(objID, "fruitID", (int) objID);
        }
    }
}

void Phytomer::setPetioleBase(const helios::vec3 &base_position) {
    // Where the organs were last seated. A phytomer with petioles has that in the base of its first petiole. One without petioles still has floral buds to move -- a leafless shoot can end in a
    // terminal flower -- and keeps the position for that purpose.
    const vec3 old_base = petiole_vertices.empty() ? seated_node_position : petiole_vertices.front().front();
    const vec3 shift = base_position - old_base;
    seated_node_position = base_position;

    for (auto &petiole_vertice: petiole_vertices) {
        for (auto &vertex: petiole_vertice) {
            vertex += shift;
        }
    }

    if (build_context_geometry_petiole) {
        context_ptr->translateObject(getExistingPetioleObjIDs(), shift);
    }
    context_ptr->translateObject(flatten(leaf_objIDs), shift);

    for (auto &petiole: leaf_bases) {
        for (auto &leaf_base: petiole) {
            leaf_base += shift;
        }
    }
    // Where the stalk of a placed leaf leaves its petiole is a stored position too, and is written to the plant's file
    for (auto &placed_stalk_base: leaf_stalk_base_placed) {
        placed_stalk_base.second += shift;
    }
    // Update peduncle vertices when the phytomer is translated
    for (auto &petiole_peduncles: peduncle_vertices) {
        for (auto &bud_peduncle_vertices: petiole_peduncles) {
            for (auto &vertex: bud_peduncle_vertices) {
                vertex += shift;
            }
        }
    }

    for (auto &floral_bud: floral_buds) {
        for (auto &fbud: floral_bud) {
            // Translated by the same shift as everything else above, rather than reassigned to the petiole base. An axillary bud does sit at the petiole base and so was unaffected, but a terminal bud is
            // anchored to the internode tip (see Shoot::addTerminalFloralBud), and snapping it to the petiole put it a whole internode too low. That was invisible while the last internode was the same
            // length as its neighbours, and became a visible break between the culm and its panicle once the flag-leaf internode was allowed to elongate.
            fbud.base_position += shift;
            context_ptr->translateObject(fbud.inflorescence_objIDs, shift);
            for (auto &base: fbud.inflorescence_bases) {
                base += shift;
            }
            if (build_context_geometry_peduncle) {
                context_ptr->translateObject(fbud.peduncle_objIDs, shift);
            }
        }
    }
}

void Phytomer::rotateLeaf(uint petiole_index, uint leaf_index, const AxisRotation &rotation) {
    if (petiole_index >= leaf_objIDs.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer): Invalid petiole index.");
    } else if (leaf_index >= leaf_objIDs.at(petiole_index).size()) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer): Invalid leaf index.");
    }

    vec3 petiole_axis = getPetioleAxisVector(1.f, petiole_index);
    // note: this is not exactly correct because it should get the axis at the leaf position and not the tip

    vec3 internode_axis = getInternodeAxisVector(1.f);

    vec3 pitch_axis = -1 * cross(internode_axis, petiole_axis);

    int leaves_per_petiole = leaf_rotation.at(petiole_index).size();
    float yaw;
    float roll;
    float compound_rotation = 0;
    if (leaves_per_petiole > 1 && leaf_index == float(leaves_per_petiole - 1) / 2.f) {
        // tip leaflet of compound leaf
        roll = 0;
        yaw = 0;
        compound_rotation = 0;
    } else if (leaves_per_petiole > 1 && leaf_index < float(leaves_per_petiole - 1) / 2.f) {
        // lateral leaflet of compound leaf
        yaw = -rotation.yaw;
        roll = -rotation.roll;
        compound_rotation = -0.5 * PI_F;
    } else {
        // not a compound leaf
        yaw = -rotation.yaw;
        roll = rotation.roll;
        compound_rotation = 0;
    }

    // roll
    if (roll != 0.f) {
        vec3 roll_axis = rotatePointAboutLine({petiole_axis.x, petiole_axis.y, 0}, nullorigin, {0, 0, 1}, leaf_rotation.at(petiole_index).at(leaf_index).yaw + compound_rotation);
        context_ptr->rotateObject(leaf_objIDs.at(petiole_index).at(leaf_index), roll, leaf_bases.at(petiole_index).at(leaf_index), roll_axis);
        leaf_rotation.at(petiole_index).at(leaf_index).roll += roll;
    }

    // pitch
    if (rotation.pitch != 0) {
        pitch_axis = rotatePointAboutLine(pitch_axis, nullorigin, {0, 0, 1}, -compound_rotation);
        context_ptr->rotateObject(leaf_objIDs.at(petiole_index).at(leaf_index), rotation.pitch, leaf_bases.at(petiole_index).at(leaf_index), pitch_axis);
        leaf_rotation.at(petiole_index).at(leaf_index).pitch += rotation.pitch;
    }

    // yaw
    if (yaw != 0.f) {
        context_ptr->rotateObject(leaf_objIDs.at(petiole_index).at(leaf_index), yaw, leaf_bases.at(petiole_index).at(leaf_index), {0, 0, 1});
        leaf_rotation.at(petiole_index).at(leaf_index).yaw += yaw;
    }
}

void Phytomer::setInternodeLengthScaleFraction(const float internode_scale_factor_fraction, const bool update_context_geometry) {
    assert(internode_scale_factor_fraction >= 0 && internode_scale_factor_fraction <= 1);

    if (internode_scale_factor_fraction == current_internode_scale_factor) {
        return;
    }

    float delta_scale = internode_scale_factor_fraction / current_internode_scale_factor;

    current_internode_scale_factor = internode_scale_factor_fraction;

    int p = shoot_index.x;
    int s_start = (p == 0) ? 1 : 0; // skip the first node at the base of the shoot

    for (int s = s_start; s < parent_shoot_ptr->shoot_internode_vertices.at(p).size(); s++) {
        // looping over all segments within this phytomer internode

        int p_minus = p;
        int s_minus = s - 1;
        if (s_minus < 0) {
            p_minus--;
            s_minus = static_cast<int>(parent_shoot_ptr->shoot_internode_vertices.at(p_minus).size() - 1);
        }

        vec3 central_axis = (parent_shoot_ptr->shoot_internode_vertices.at(p).at(s) - parent_shoot_ptr->shoot_internode_vertices.at(p_minus).at(s_minus));
        float current_length = central_axis.magnitude();
        central_axis = central_axis / current_length;
        vec3 dL = central_axis * current_length * (delta_scale - 1);

        // apply shift to all downstream nodes
        for (int p_downstream = p; p_downstream < parent_shoot_ptr->shoot_internode_vertices.size(); p_downstream++) {
            int sd_start = (p_downstream == p) ? s : 0;
            for (int s_downstream = sd_start; s_downstream < parent_shoot_ptr->shoot_internode_vertices.at(p_downstream).size(); s_downstream++) {
                parent_shoot_ptr->shoot_internode_vertices.at(p_downstream).at(s_downstream) += dL;
            }
        }
    }

    parent_shoot_ptr->updateShootNodes(update_context_geometry);
}

void Phytomer::scaleInternodeMaxLength(const float scale_factor) {
    this->internode_length_max *= scale_factor;

    current_internode_scale_factor = current_internode_scale_factor / scale_factor;

    if (current_internode_scale_factor >= 1.f) {
        setInternodeLengthScaleFraction(1.f, true);
        current_internode_scale_factor = 1.f;
    }
}

void Phytomer::setInternodeMaxLength(const float internode_length_max_new) {
    float scale_factor = internode_length_max_new / this->internode_length_max;
    scaleInternodeMaxLength(scale_factor);
}

void Phytomer::scalePetioleMaxLength(const float scale_factor) {
    if (scale_factor <= 0.f) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer::scalePetioleMaxLength): Scale factor must be positive, but " + std::to_string(scale_factor) + " was given.");
    }

    for (uint petiole_index = 0; petiole_index < petiole_length_max.size(); petiole_index++) {
        petiole_length_max.at(petiole_index) *= scale_factor;

        // The elongated fraction moves the other way so that the petiole's present length is unchanged; only the length
        // it is growing toward moves. Mirrors scaleInternodeMaxLength().
        if (petiole_index < current_petiole_scale_factor.size()) {
            current_petiole_scale_factor.at(petiole_index) = current_petiole_scale_factor.at(petiole_index) / scale_factor;
            if (current_petiole_scale_factor.at(petiole_index) >= 1.f) {
                setPetioleScaleFraction(petiole_index, 1.f);
                current_petiole_scale_factor.at(petiole_index) = 1.f;
            }
        }
    }
}


void Phytomer::setLeafScaleFraction(uint petiole_index, float leaf_scale_factor_fraction) {
    if (current_petiole_scale_factor.size() <= petiole_index) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer::setLeafScaleFraction): Invalid petiole index for leaf scale factor.");
    }
    // The petiole is carried to the same fraction, which is the behaviour every caller outside the growth model wants:
    // a leaf and the petiole it sits on being posed together.
    setPetioleAndLeafScaleFraction(petiole_index, leaf_scale_factor_fraction, leaf_scale_factor_fraction);
}

void Phytomer::setPetioleScaleFraction(uint petiole_index, float petiole_scale_factor_fraction) {
    if (current_leaf_scale_factor.size() <= petiole_index) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer::setPetioleScaleFraction): Invalid petiole index for petiole scale factor.");
    }
    setPetioleAndLeafScaleFraction(petiole_index, petiole_scale_factor_fraction, current_leaf_scale_factor.at(petiole_index));
}

void Phytomer::setPetioleAndLeafScaleFraction(uint petiole_index, float petiole_scale_factor_fraction, float leaf_scale_factor_fraction) {
    plantarchitecture_ptr->invalidateOrganIndex();
    assert(leaf_scale_factor_fraction >= 0 && leaf_scale_factor_fraction <= 1);
    assert(petiole_scale_factor_fraction >= 0 && petiole_scale_factor_fraction <= 1);

    if (current_leaf_scale_factor.size() <= petiole_index || current_petiole_scale_factor.size() <= petiole_index) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer): Invalid petiole index for leaf scale factor.");
    }

    // If neither the petiole nor the leaf has changed size, or there are no petioles/leaves, nothing to do.
    if ((petiole_scale_factor_fraction == current_petiole_scale_factor.at(petiole_index) && leaf_scale_factor_fraction == current_leaf_scale_factor.at(petiole_index)) ||
        (leaf_objIDs.at(petiole_index).empty() && !context_ptr->doesObjectExist(petiole_objIDs.at(petiole_index)))) {
        // Nothing has changed size, so none of the scaling below has anything to do. The deflection is still applied: a leaf reaches its full length before it reaches its final droop, and this is the
        // path every mature leaf takes on every timestep from then on, so returning outright here would freeze each leaf at whatever droop it happened to have while it was still expanding.
        // The same holds for the petiole, which goes on bending as it ages.
        bendPetioleUnderLeafWeight(petiole_index);
        for (uint leaf = 0; leaf < leaf_objIDs.at(petiole_index).size(); leaf++) {
            deformLeafUnderSelfWeight(petiole_index, leaf);
        }
        return;
    }

    // The petiole and the blade have separate deltas because they grow on separate rates: the petiole on its shoot's internode elongation rate, the blade on the leaf expansion rate. For a shoot type that
    // does not distinguish the two the fractions are equal at every step, and the two deltas are then the same number.
    const float petiole_delta_scale = petiole_scale_factor_fraction / current_petiole_scale_factor.at(petiole_index);
    // The radius has a floor the length does not (see PETIOLE_MIN_RADIUS_FRACTION), so it moves by the ratio of the floored fractions: not at all while
    // the petiole is below the floor, and by the same factor as the length above it.
    const float petiole_radius_delta_scale = petioleRadiusFraction(petiole_scale_factor_fraction) / petioleRadiusFraction(current_petiole_scale_factor.at(petiole_index));
    float delta_scale = leaf_scale_factor_fraction / current_leaf_scale_factor.at(petiole_index);

    petiole_length.at(petiole_index) *= petiole_delta_scale;

    current_petiole_scale_factor.at(petiole_index) = petiole_scale_factor_fraction;
    current_leaf_scale_factor.at(petiole_index) = leaf_scale_factor_fraction;

    assert(leaf_objIDs.size() == leaf_bases.size());

    // scale the petiole geometry if it exists, or create it if it doesn't but should now

    // Scale the stored centerline about the petiole base, and the radii uniformly by their own factor. The geometry is
    // then driven from these arrays, so both the existing-geometry and create-geometry cases below
    // work from the same scaled state.
    const vec3 base = petiole_vertices.at(petiole_index).at(0);
    for (uint node = 0; node < petiole_radii.at(petiole_index).size(); node++) {
        petiole_radii.at(petiole_index).at(node) *= petiole_radius_delta_scale;
    }
    for (uint node = 1; node < petiole_vertices.at(petiole_index).size(); node++) {
        vec3 offset = petiole_vertices.at(petiole_index).at(node) - base;
        petiole_vertices.at(petiole_index).at(node) = base + offset * petiole_delta_scale;
    }
    // The rest shape grows with the petiole. Scaling the bent shape about the same base leaves it a similar figure with the same tangents, so the leaves placed on it below keep their orientation, and
    // bendPetioleUnderLeafWeight() then carries them onto the shape the heavier leaf bends the scaled rest shape to.
    if (petiole_index < petiole_rest_offsets.size()) {
        for (vec3 &offset: petiole_rest_offsets.at(petiole_index)) {
            offset = offset * petiole_delta_scale;
        }
    }
    // A petiole that lengthened has to be bent again for its new length, and the load that decides whether bending is
    // needed does not change when only the petiole grows. Bending is skipped unless it is told the shape moved.
    if (petiole_delta_scale != 1.f && petiole_index < petiole_bend_state.size()) {
        petiole_bend_state.at(petiole_index) = make_vec3(-1, 0, 0);
    }

    if (context_ptr->doesObjectExist(petiole_objIDs.at(petiole_index))) {
        context_ptr->setTubeNodes(petiole_objIDs.at(petiole_index), petiole_vertices.at(petiole_index));
        context_ptr->setTubeRadii(petiole_objIDs.at(petiole_index), petiole_radii.at(petiole_index));
    } else if (build_context_geometry_petiole) {
        // Petiole geometry doesn't exist - try to create it now that it has been scaled up
        uint Ndiv_petiole_radius = std::max(uint(3), phytomer_parameters.petiole.radial_subdivisions);
        petiole_objIDs.at(petiole_index) = makePetioleTube(Ndiv_petiole_radius, petiole_vertices.at(petiole_index), petiole_radii.at(petiole_index), petiole_colors, context_ptr);
        if (context_ptr->doesObjectExist(petiole_objIDs.at(petiole_index))) {
            context_ptr->setPrimitiveData(context_ptr->getObjectPrimitiveUUIDs(petiole_objIDs.at(petiole_index)), "object_label", "petiole");
            std::string petiole_material_name = plantarchitecture_ptr->plant_instances.at(plantID).plant_name + "_" + parent_shoot_ptr->shoot_type_label + "_petiole";
            plantarchitecture_ptr->nameOrganMaterials(petiole_objIDs.at(petiole_index), petiole_material_name);
        }
    }

    // scale and translate leaves
    assert(leaf_objIDs.at(petiole_index).size() == leaf_bases.at(petiole_index).size());
    for (int leaf = 0; leaf < leaf_objIDs.at(petiole_index).size(); leaf++) {
        float ind_from_tip = float(leaf) - float(leaf_objIDs.at(petiole_index).size() - 1) / 2.f;

        float leaflet_offset_val = clampOffset(int(leaf_objIDs.at(petiole_index).size()), phytomer_parameters.leaf.leaflet_offset.val());

        const bool pose_prescribed = petiole_index < leaf_pose_prescribed.size() && leaf < leaf_pose_prescribed.at(petiole_index).size() && leaf_pose_prescribed.at(petiole_index).at(leaf);

        context_ptr->translateObject(leaf_objIDs.at(petiole_index).at(leaf), -1 * leaf_bases.at(petiole_index).at(leaf));
        context_ptr->scaleObject(leaf_objIDs.at(petiole_index).at(leaf), delta_scale * make_vec3(1, 1, 1));
        if (pose_prescribed) {
            // A leaf placed from measurement keeps the place it was given. The procedural placement below derives a base
            // from leaflet_offset and the petiole PARAMETER length, neither of which describes a measured leaf, so applying
            // it would discard the measurement the moment the blade starts expanding.
            //
            // What the procedural rule does get right is that it re-derives the leaf FROM the petiole, so a leaf cannot
            // come away from it. The prescribed leaf is re-derived the same way: its nearest point on the centerline as it
            // stood before this step is carried to the rescaled centerline, and the leaf keeps its offset from that point.
            // The centerline was scaled about its base by petiole_delta_scale above, so carrying the nearest point by the
            // same map lands it on the corresponding point exactly -- no arclength round trip, which would drift a
            // fraction of a millimetre per step. The offset is NOT scaled: a measured leaflet is rarely exactly on the
            // fitted centerline, held off it by a petiolule or lying past a rachis the scan stopped short, and scaling
            // the whole base about the petiole base multiplied that gap by the growth factor until the leaflets hung in
            // mid-air beside a petiole that had grown past them.
            const vec3 petiole_base = petiole_vertices.at(petiole_index).front();
            std::vector<vec3> previous_centerline = petiole_vertices.at(petiole_index);
            for (vec3 &vertex: previous_centerline) {
                vertex = petiole_base + (vertex - petiole_base) / petiole_delta_scale;
            }
            const vec3 previous_nearest = nearestPointOnPolyline(previous_centerline, leaf_bases.at(petiole_index).at(leaf));
            const vec3 offset_from_centerline = leaf_bases.at(petiole_index).at(leaf) - previous_nearest;
            const vec3 prescribed_base = petiole_base + (previous_nearest - petiole_base) * petiole_delta_scale + offset_from_centerline;
            context_ptr->translateObject(leaf_objIDs.at(petiole_index).at(leaf), prescribed_base);
            leaf_bases.at(petiole_index).at(leaf) = prescribed_base;
        } else if (ind_from_tip == 0) {
            context_ptr->translateObject(leaf_objIDs.at(petiole_index).at(leaf), petiole_vertices.at(petiole_index).back());
            leaf_bases.at(petiole_index).at(leaf) = petiole_vertices.at(petiole_index).back();
        } else {
            float offset = (fabs(ind_from_tip) - 0.5f) * leaflet_offset_val * phytomer_parameters.petiole.length.val();
            vec3 leaf_base = PlantArchitecture::interpolateTube(petiole_vertices.at(petiole_index), 1.f - offset / phytomer_parameters.petiole.length.val());
            context_ptr->translateObject(leaf_objIDs.at(petiole_index).at(leaf), leaf_base);
            leaf_bases.at(petiole_index).at(leaf) = leaf_base;
        }

        deformLeafUnderSelfWeight(petiole_index, leaf);
    }

    // The heavier leaf now bends the petiole further, and a petiole that lengthened is bent again from its rescaled rest shape. Bending is dimensionless -- it works in arclength fractions, radius ratios and
    // a load relative to the full-grown load -- so a petiole rescaled about its base comes back with the same arch, larger; the bend is neither undone by the rescaling nor applied a second time on top of it.
    bendPetioleUnderLeafWeight(petiole_index);
}

PlantArchitecture::LeafPrototypeCacheKey PlantArchitecture::leafPrototypeCacheKey(const LeafPrototype &prototype, uint leaves_per_petiole) {
    return {prototype.unique_prototype_identifier, prototype.unique_prototype_revision, leaves_per_petiole};
}

uint PlantArchitecture::getCachedLeafPrototypeObjID(const LeafPrototype &prototype_params, uint leaves_per_petiole, uint prototype_index, uint leaf_index, const std::string &calling_function) const {

    const auto cached_prototypes = unique_leaf_prototype_objIDs.find(leafPrototypeCacheKey(prototype_params, leaves_per_petiole));
    if (cached_prototypes == unique_leaf_prototype_objIDs.end()) {
        helios_runtime_error("ERROR (" + calling_function + "): No leaf blade prototypes have been cached for a petiole of " + std::to_string(leaves_per_petiole) +
                             " leaflets. The cached blades of a leaf prototype are built for one leaflet count at a time, and this count was never built.");
    } else if (cached_prototypes->second.size() <= prototype_index) {
        helios_runtime_error("ERROR (" + calling_function + "): Leaf prototype " + std::to_string(prototype_index) + " was requested, but only " + std::to_string(cached_prototypes->second.size()) +
                             " unique leaf prototypes were cached for a petiole of " + std::to_string(leaves_per_petiole) + " leaflets.");
    } else if (cached_prototypes->second.at(prototype_index).size() <= leaf_index) {
        helios_runtime_error("ERROR (" + calling_function + "): Leaflet " + std::to_string(leaf_index) + " was requested, but the cached leaf prototype holds blades for only " +
                             std::to_string(cached_prototypes->second.at(prototype_index).size()) + " leaflet positions of a petiole of " + std::to_string(leaves_per_petiole) + " leaflets.");
    }
    return cached_prototypes->second.at(prototype_index).at(leaf_index);
}

void PlantArchitecture::recordLeafPrototypeRestGeometry(const LeafPrototype &prototype_params, int leaves_per_petiole, int prototype_index, uint objID_leaf, float leaf_flexibility) {

    // Keep the prototype's undeformed blade so that a drooping leaf can be re-deflected from its rest shape as it grows, instead of being bent further from wherever it already is. Stored once
    // per prototype and shared by every leaf copied from it, so this costs a handful of meshes per plant type rather than one per leaf. Only leaves that actually droop are recorded.
    LeafRestGeometry rest_geometry;
    // The shape is kept for every blade, drooping or not, so that its copies can be reshaped in place later.
    rest_geometry.has_shape = prototype_params.last_built_shape_valid;
    if (rest_geometry.has_shape) {
        rest_geometry.shape = prototype_params.last_built_shape;
    }
    // The prototype is built about the lattice origin and only translated, but its object's own frame has its origin at its first vertex (Context::addPolymeshObject()), so the two frames differ by the
    // translation in its matrix. Kept for every blade, so that reshapeLeaf() can carry a lattice it builds into the frame its copies share.
    float prototype_transform[16];
    context_ptr->getObjectTransformationMatrix(objID_leaf, prototype_transform);
    const vec3 prototype_origin = make_vec3(prototype_transform[3], prototype_transform[7], prototype_transform[11]);
    rest_geometry.lattice_frame_offset = prototype_origin;
    if (leaf_flexibility > 0.f) {
        // Recorded in the prototype's own local frame, not the world frame that getPolymeshObjectVertices() returns. A leaf is a copyObject() of this prototype, and copyObject preserves the
        // local vertices while giving the copy its own transform; the deflected lattice is later carried through that transform. Storing world-space vertices would bake the prototype's own
        // transform into them and then apply the leaf's on top, displacing every leaf from its petiole by a constant offset.
        //
        // The prototype is built at the origin and is only ever translated, never rotated or scaled, so its frame is removed by subtracting that translation rather than by inverting the
        // matrix. The translation is read from the matrix itself so that a prototype placed somewhere else still resolves correctly.
        rest_geometry.vertices = context_ptr->getPolymeshObjectVertices(objID_leaf);
        for (vec3 &vertex: rest_geometry.vertices) {
            vertex = vertex - prototype_origin;
        }
        // A petiolule's vertices follow the blade's in the mesh. They are set aside here so that what is left is the lattice alone: taking the whole mesh for a lattice finds none in a leaf that carries a
        // petiolule, which left every such leaf rigid whatever its flexibility.
        if (prototype_params.build_petiolule && rest_geometry.vertices.size() > petioluleVertexCount()) {
            const auto first_appended = rest_geometry.vertices.end() - petioluleVertexCount();
            rest_geometry.appended_vertices.assign(first_appended, rest_geometry.vertices.end());
            rest_geometry.vertices.erase(first_appended, rest_geometry.vertices.end());
        }
        // The blade is a regular lattice, so its dimensions can be recovered from the mesh itself. Deriving them here rather than recomputing them from the prototype parameters is what keeps
        // this correct for a prototype whose lateral subdivision count came from a resampled random aspect ratio, which the caller cannot reproduce.
        rest_geometry.subdivisions_x = prototype_params.subdivisions;
        if (rest_geometry.subdivisions_x > 0 && rest_geometry.vertices.size() % (rest_geometry.subdivisions_x + 1) == 0) {
            rest_geometry.subdivisions_y = uint(rest_geometry.vertices.size() / (rest_geometry.subdivisions_x + 1)) - 1;
        } else {
            // The mesh is not the plain lattice this deformation understands - an OBJ-loaded leaf, say - so it is left rigid rather than deformed by an index mapping that does not describe it.
            rest_geometry.vertices.clear();
            rest_geometry.appended_vertices.clear();
            rest_geometry.subdivisions_x = 0;
        }
    }
    unique_leaf_prototype_rest_geometry[leafPrototypeCacheKey(prototype_params, uint(std::max(leaves_per_petiole, 0)))].at(prototype_index).push_back(rest_geometry);
}

float Phytomer::compoundLeafRotation(int leaves_per_petiole, int leaf_index, float leaflet_offset_val) {
    float compound_rotation = 0;
    if (leaves_per_petiole > 1) {
        if (leaflet_offset_val == 0) {
            float dphi = PI_F / (floor(0.5 * float(leaves_per_petiole - 1)) + 1);
            compound_rotation = -float(PI_F) + dphi * (leaf_index + 0.5f);
        } else {
            if (leaf_index == float(leaves_per_petiole - 1) / 2.f) {
                // tip leaf
                compound_rotation = 0;
            } else if (leaf_index < float(leaves_per_petiole - 1) / 2.f) {
                compound_rotation = -0.5 * PI_F;
            } else {
                compound_rotation = 0.5 * PI_F;
            }
        }
    }
    return compound_rotation;
}

// fallback axis if v×u is (near) zero:
static vec3 orthonormal_axis(const vec3 &v) {
    // try X axis
    vec3 ax = cross(v, vec3(1.f, 0.f, 0.f));
    if (ax.magnitude() < 1e-6f)
        ax = cross(v, vec3(0.f, 1.f, 0.f));
    return ax.normalize();
}

// Rodrigues formula: rotate v about unit‐axis k by angle α
static vec3 rodrigues(const vec3 &v, const vec3 &k, float a) {
    float c = std::cos(a);
    float s = std::sin(a);
    // dot = k·v
    float kv = k * v;
    return v * c + cross(k, v) * s + k * (kv * (1.f - c));
}

// Rotation carrying vector v onto vector u by the minimal angle, as an axis and an angle. Returns false when
// the two already agree, in which case there is nothing to apply.
static bool minimalRotationBetween(const vec3 &v, const vec3 &u, vec3 &axis, float &angle) {
    const float dot = std::clamp(v * u, -1.f, 1.f);
    angle = acos_safe(dot);
    if (angle < 1e-6f) {
        return false;
    }

    axis = cross(v, u);
    if (axis.magnitude() < 1e-6f) {
        // Exactly antiparallel: every perpendicular axis turns v onto u, so any one of them will do.
        axis = orthonormal_axis(v);
    } else {
        axis = axis.normalize();
    }
    return true;
}

//! A facet's area and normal, if it has both. A facet whose vertices are collinear -- a sliver a bent or folded leaf mesh
//! can come to hold -- has zero area and no defined normal (getPrimitiveNormal() returns NaN). It carries no leaf area,
//! so leaving it out changes no area-weighted quantity, whereas using it turns every area-weighted sum it touches into
//! NaN (0 * NaN) and every angle bin computed from it into an undefined float-to-integer conversion.
static bool facetAreaAndNormal(const helios::Context *context_ptr, uint UUID, float &area, vec3 &normal) {
    area = context_ptr->getPrimitiveArea(UUID);
    if (!std::isfinite(area) || area <= 0.f) {
        return false;
    }
    normal = context_ptr->getPrimitiveNormal(UUID);
    return std::isfinite(normal.x) && std::isfinite(normal.y) && std::isfinite(normal.z);
}

// The direction a leaf's blade faces: the area-weighted mean normal over the primitives labelled "leaf".
//
// Deliberately not Context::getObjectAverageNormal(), which averages every primitive in the object without
// weighting them. A leaf object also carries its petiolule, a stalk whose facets point every which way and
// which is a fraction of the blade's area but a comparable fraction of its primitive COUNT, so an unweighted
// mean over the whole object sits about eight degrees off the blade on a bean. Phytomer::setLeafNormal() aims
// this quantity, so the leaf angle distribution code has to measure it the same way when it decides how far
// a leaf still has to turn.
//
// Note that this is NOT what PlantArchitecture::getPlantLeafInclinationAngleDistribution() reports: that bins
// every blade facet separately, and a folded or curved blade spreads its facets over a range of inclinations
// about the single direction returned here. The two coincide only for a planar blade. The tracker aims this
// mean normal but scores itself over facets, via depositLeafFacets(), precisely so that steering and the
// reported distribution are judged in the same space.
//
// Returns false for a leaf with no blade geometry, or one whose facet normals cancel.
static bool leafBladeNormal(const helios::Context *context_ptr, uint objID_leaf, vec3 &normal, float &area) {
    if (!context_ptr->doesObjectExist(objID_leaf)) {
        return false;
    }

    const std::vector<uint> object_UUIDs = context_ptr->getObjectPrimitiveUUIDs(objID_leaf);
    std::vector<uint> blade_UUIDs = context_ptr->filterPrimitivesByData(object_UUIDs, "object_label", "leaf");
    if (blade_UUIDs.empty()) {
        blade_UUIDs = object_UUIDs;
    }

    normal = make_vec3(0, 0, 0);
    area = 0;
    for (const uint UUID: blade_UUIDs) {
        float primitive_area;
        vec3 facet_normal;
        if (!facetAreaAndNormal(context_ptr, UUID, primitive_area, facet_normal)) {
            continue;
        }
        normal = normal + primitive_area * facet_normal;
        area += primitive_area;
    }

    // The accumulator is area-weighted, so its length scales with the leaf's area rather than sitting near
    // one: a leaf newly emerged at a hundredth of full size has an area of order 1e-7 and a sum of the same
    // order. The test for "this blade faces no single direction" therefore has to be relative to the area
    // that went into it -- an absolute floor rejects every young leaf, which silently turned the whole
    // distribution tracker into a no-op because targets are assigned exactly when a leaf emerges.
    if (area <= 0.f || normal.magnitude() < 1e-4f * area) {
        return false;
    }
    normal = normal.normalize();
    return true;
}

void Phytomer::setLeafNormal(uint petiole_index, uint leaf_index, const helios::vec3 &target_normal, const helios::vec3 *current_normal) {
    if (petiole_index >= leaf_objIDs.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer::setLeafNormal): Invalid petiole index " + std::to_string(petiole_index) + ".");
    } else if (leaf_index >= leaf_objIDs.at(petiole_index).size()) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer::setLeafNormal): Invalid leaf index " + std::to_string(leaf_index) + ".");
    }

    const uint objID_leaf = leaf_objIDs.at(petiole_index).at(leaf_index);
    if (!context_ptr->doesObjectExist(objID_leaf)) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer::setLeafNormal): Leaf " + std::to_string(leaf_index) + " on petiole " + std::to_string(petiole_index) + " has no geometry in the Context.");
    }

    vec3 target = target_normal;
    if (target.magnitude() < 1e-6f) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer::setLeafNormal): Target normal has zero length.");
    }
    target = target.normalize();

    // ---- current orientation, as a rotation matrix ----
    // The leaf transform is a translation, a rotation and a uniform scale, so normalizing the columns of the
    // 3x3 block recovers the rotation on its own.
    float T[16];
    context_ptr->getObjectTransformationMatrix(objID_leaf, T);
    if (make_vec3(T[0], T[4], T[8]).magnitude() < 1e-9f || make_vec3(T[1], T[5], T[9]).magnitude() < 1e-9f || make_vec3(T[2], T[6], T[10]).magnitude() < 1e-9f) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer::setLeafNormal): Leaf " + std::to_string(leaf_index) + " on petiole " + std::to_string(petiole_index) + " has a degenerate transformation matrix.");
    }

    // ---- the direction the blade currently faces ----
    // Through the shared helper, which is also what the leaf angle distribution code measures with. This was
    // a second copy of that calculation, and it kept an absolute floor on the length of the area-weighted sum
    // that the helper has since been corrected away from: because the sum scales with the leaf's area, that
    // floor rejected any leaf much below full size, so aiming a young or small leaf failed outright.
    vec3 world_normal;
    float area_total = 0;
    if (current_normal != nullptr && current_normal->magnitude() > 1e-6f) {
        // Supplied by a caller that has already measured this blade this step (the leaf angle distribution
        // tracker does, through its cached blade list). Re-deriving it here means re-filtering the object's
        // primitives by their "object_label" string, which is the single most expensive thing the tracker
        // does per leaf.
        world_normal = normalize(*current_normal);
    } else if (!leafBladeNormal(context_ptr, objID_leaf, world_normal, area_total)) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer::setLeafNormal): Leaf " + std::to_string(leaf_index) + " on petiole " + std::to_string(petiole_index) +
                             " has no single direction it faces; its facet normals cancel. It cannot be aimed at a target normal.");
    }

    const int leaves_per_petiole = int(leaf_objIDs.at(petiole_index).size());

    auto rotateAboutY = [](float angle, const vec3 &v) { return make_vec3(v.x * std::cos(angle) + v.z * std::sin(angle), v.y, -v.x * std::sin(angle) + v.z * std::cos(angle)); };
    auto rotateAboutZ = [](float angle, const vec3 &v) { return make_vec3(v.x * std::cos(angle) - v.y * std::sin(angle), v.x * std::sin(angle) + v.y * std::cos(angle), v.z); };

    // ---- turn the leaf onto the target ----
    // Applied as the single minimal rotation carrying the blade's measured normal onto the target, about the
    // leaf's own base so it stays attached to its petiole.
    //
    // Turning the leaf and recording the result are kept separate on purpose. Solving for a (roll, pitch)
    // pair on the procedural chain and rebuilding from those cannot work: orientLeaf() does not end with
    // roll and pitch innermost, because a unifoliate leaf also receives the curvature-aware blade-up
    // correction, itself a roll about the petiole axis applied AFTER the pitch and azimuth. The two angles
    // therefore span a surface rather than the full space of orientations, and fitting an arbitrary turn
    // onto it reproduced the blade normal while leaving the pose several degrees out on reload.
    vec3 delta_axis;
    float delta_angle;
    if (minimalRotationBetween(world_normal, target, delta_axis, delta_angle)) {
        context_ptr->rotateObject(objID_leaf, delta_angle, leaf_bases.at(petiole_index).at(leaf_index), delta_axis);
    }

    // ---- record the pose that was just built ----
    // readPlantStructureXML() rebuilds every leaf by replaying orientLeaf() from the stored angles, so the
    // record has to describe the leaf exactly as it now stands.
    //
    // The angles are recorded against the PRESCRIBED branch of orientLeaf(), and the leaf is marked as
    // prescribed, because only that branch can represent an arbitrary orientation. The procedural branch
    // applies the curvature-aware blade-up correction after the pitch and azimuth, so its roll and pitch
    // span a two-parameter surface while a leaf aimed at a freely chosen normal needs all three angles;
    // fitting the turn onto that surface reproduced the blade normal but not the full pose, and leaves came
    // back from a reload several degrees out. The prescribed branch has no blade-up correction, no side
    // signs and no petiole-elevation offsets, so the three angles below invert it exactly.
    //
    // The prescribed chain is R_z(azimuth) * R_y(-elevation) * R_z(compound) * R_z(yaw) * R_y(-pitch) * R_x(roll),
    // so the angles are recovered by undoing the petiole frame and reading the remainder as an intrinsic
    // z-y-x triple.
    {
        float T_new[16];
        context_ptr->getObjectTransformationMatrix(objID_leaf, T_new);
        vec3 axis_x = normalize(make_vec3(T_new[0], T_new[4], T_new[8]));
        vec3 axis_y = normalize(make_vec3(T_new[1], T_new[5], T_new[9]));
        vec3 axis_z = normalize(make_vec3(T_new[2], T_new[6], T_new[10]));

        vec3 tip_axis = getPetioleAxisVector(1.f, petiole_index);
        tip_axis.normalize();
        const float elevation = asin_safe(tip_axis.z);
        const float horizontal = std::sqrt(tip_axis.x * tip_axis.x + tip_axis.y * tip_axis.y);
        const float azimuth = (horizontal < 1e-6f) ? 0.f : std::atan2(tip_axis.y, tip_axis.x);
        const float compound_rotation = (leaves_per_petiole > 1) ? compoundLeafRotation(leaves_per_petiole, int(leaf_index), clampOffset(leaves_per_petiole, phytomer_parameters.leaf.leaflet_offset.val())) : 0.f;

        // Strip the petiole's own placement, leaving R_z(yaw) * R_y(-pitch) * R_x(roll).
        auto undoPetioleFrame = [&](const vec3 &v) {
            vec3 result = rotateAboutZ(-azimuth, v);
            result = rotateAboutY(elevation, result);
            return rotateAboutZ(-compound_rotation, result);
        };
        axis_x = undoPetioleFrame(axis_x);
        axis_y = undoPetioleFrame(axis_y);
        axis_z = undoPetioleFrame(axis_z);

        // Read the intrinsic z-y-x angles off the remaining rotation, whose columns are axis_x/y/z.
        const float recorded_yaw = std::atan2(axis_x.y, axis_x.x);
        const float recorded_pitch_angle = std::atan2(axis_x.z, std::sqrt(axis_x.x * axis_x.x + axis_x.y * axis_x.y));
        // Sign note: the roll is read with a positive numerator. Taking it as atan2(-y.z, z.z) inverts it,
        // and the leaf is then rebuilt rolled the opposite way about its own midrib -- a residual of exactly
        // twice the recorded angle, which is what a reloaded plant showed.
        const float recorded_roll_angle = std::atan2(axis_y.z, axis_z.z);

        leaf_rotation.at(petiole_index).at(leaf_index).yaw = recorded_yaw;
        leaf_rotation.at(petiole_index).at(leaf_index).pitch = recorded_pitch_angle;
        leaf_rotation.at(petiole_index).at(leaf_index).roll = recorded_roll_angle;

        // From here on this leaf is posed, not generated: its recorded angles are intrinsic, so orientLeaf()
        // must take the prescribed branch when the leaf is rebuilt.
        if (petiole_index < leaf_pose_prescribed.size() && leaf_index < leaf_pose_prescribed.at(petiole_index).size()) {
            leaf_pose_prescribed.at(petiole_index).at(leaf_index) = true;
        }
    }
}

// Mean of the distribution a parameter is drawn from, for quantities that have to be fixed before any particular draw is known.
static float distributionMean(const RandomParameter_float &parameter) {
    if (parameter.distribution == "uniform") {
        return 0.5f * (parameter.distribution_parameters.at(0) + parameter.distribution_parameters.at(1));
    } else if (parameter.distribution == "normal") {
        return parameter.distribution_parameters.at(0);
    } else if (parameter.distribution == "weibull") {
        return parameter.distribution_parameters.at(1) * std::tgamma(1.f + 1.f / parameter.distribution_parameters.at(0));
    }
    return parameter.val();
}

void Phytomer::updateLeafTextureStage() {
    const LeafPrototype &prototype = phytomer_parameters.leaf.prototype;
    const bool has_stages = prototype.leaf_texture_stage_ages.size() >= 2;

    uint stage = 0;
    if (has_stages) {
        const uint last_stage = uint(prototype.leaf_texture_stage_ages.size()) - 1;
        stage = std::max(prototype.getTextureStageAtAge(age), std::min(plantarchitecture_ptr->plant_instances.at(plantID).minimum_leaf_texture_stage, last_stage));
    }
    if (stage == leaf_texture_stage) {
        return;
    }
    leaf_texture_stage = stage;

    const bool output_stage = plantarchitecture_ptr->output_object_data.at("leaf_texture_stage");
    if (!has_stages && !output_stage) {
        return;
    }

    for (size_t petiole = 0; petiole < leaf_objIDs.size(); petiole++) {
        const size_t leaf_count = leaf_objIDs.at(petiole).size();
        for (size_t leaf = 0; leaf < leaf_count; leaf++) {
            const uint objID_leaf = leaf_objIDs.at(petiole).at(leaf);
            if (!context_ptr->doesObjectExist(objID_leaf)) {
                continue;
            }
            if (output_stage) {
                context_ptr->setObjectData(objID_leaf, "leaf_texture_stage", stage);
            }
            if (!has_stages) {
                continue;
            }
            const float ind_from_tip = float(leaf) - float(leaf_count - 1) / 2.f;
            const int prototype_index = leaf_prototype_index.at(petiole).at(leaf);
            const std::vector<std::string> &variant = prototype.getTextureSeriesVariant(int(ind_from_tip), prototype_index >= 0 ? uint(prototype_index) : 0);

            // A leaf object can include a petiolule, whose material gives it a different texture or none
            const std::string blade_texture = PlantArchitecture::resolveTextureFile(variant.front());
            std::vector<uint> blade_UUIDs;
            for (uint UUID: context_ptr->getObjectPrimitiveUUIDs(objID_leaf)) {
                if (context_ptr->getPrimitiveTextureFile(UUID) == blade_texture) {
                    blade_UUIDs.push_back(UUID);
                }
            }
            context_ptr->setPrimitiveColorTexture(blade_UUIDs, stage == 0 ? "" : PlantArchitecture::resolveTextureFile(variant.at(stage)));
        }
    }
}

void PlantArchitecture::assignLeafPrototypeRevision(const std::string &shoot_type_label) {
    PhytomerParameters &parameters = shoot_types.at(shoot_type_label).phytomer_parameters;
    LeafPrototype &prototype = parameters.leaf.prototype;

    std::string definition = prototype.getBladeDefinition();
    if (prototype.build_petiolule) {
        // The petiolule's radius is worked out from these (Phytomer::buildLeafPrototype())
        std::ostringstream petiolule_definition;
        petiolule_definition << std::hexfloat;
        for (const RandomParameter_float *parameter: {&parameters.petiole.radius, &parameters.petiole.taper, &parameters.leaf.leaflet_offset, &parameters.leaf.leaflet_scale, &parameters.leaf.intercalary_leaflet_scale,
                                                      &parameters.leaf.prototype_scale}) {
            petiolule_definition << distributionMean(*parameter) << ' ';
        }
        definition += petiolule_definition.str();
    }

    std::map<std::string, uint> &revisions = leaf_prototype_revisions[prototype.unique_prototype_identifier];
    prototype.unique_prototype_revision = revisions.emplace(definition, uint(revisions.size())).first->second;
}

uint Phytomer::buildLeafPrototype(int leaves_per_petiole, float ind_from_tip, uint prototype_index, float leaflet_size_own, float petiole_radius_own, float petiolule_length_own) {
    LeafPrototype &prototype = phytomer_parameters.leaf.prototype;

    prototype.validateTextureSeries(parent_shoot_ptr->shoot_type_label);
    prototype.texture_series_selector = prototype_index;

    if (prototype.build_petiolule && leaflet_size_own > 0.f && petiole_radius_own > 0.f) {
        // A leaflet rebuilt on one phytomer is not a copy of the shared prototypes: it has its own size and sits on this phytomer's own petiole, so its stalk is
        // sized from those. Sized from the shoot type's instead, a phytomer whose leaflets kept their size where the type's shrank toward the base gave its
        // outer pairs stalks several times the petiole's thickness.
        prototype.petiolule_radius_fraction = petiole_radius_own / leaflet_size_own;
    } else if (prototype.build_petiolule) {
        // The radius is worked out from the shoot type's definition rather than from this phytomer's own parameters. The prototypes are built once and
        // shared by every phytomer of the type, so the stalk must not depend on which phytomer happened to build them; and readPlantStructureXML()
        // rebuilds them from parameters it has overwritten with the saved plant's (a unit leaf scale among them), which would otherwise give a reloaded
        // plant different stalks from the one that was saved.
        const std::string &shoot_type_label = parent_shoot_ptr->shoot_type_label;
        if (plantarchitecture_ptr->shoot_types.find(shoot_type_label) == plantarchitecture_ptr->shoot_types.end()) {
            helios_runtime_error("ERROR (PlantArchitecture::Phytomer::buildLeafPrototype): Shoot type '" + shoot_type_label +
                                 "' is not defined, but its leaf prototype builds a petiolule whose radius is taken from the shoot type's petiole.");
        }
        const PhytomerParameters &type_parameters = plantarchitecture_ptr->shoot_types.at(shoot_type_label).phytomer_parameters;

        // The stalk continues the petiole, so its radius is the petiole's where the leaflet attaches: the tip for the terminal leaflet, and for a lateral the
        // same point along the petiole that the leaflet is placed at. The petiole's radius falls linearly from base to tip by its taper.
        float attachment_fraction = 1.f;
        const float leaflet_offset_val = clampOffset(leaves_per_petiole, distributionMean(type_parameters.leaf.leaflet_offset));
        if (leaves_per_petiole > 1 && leaflet_offset_val > 0.f && ind_from_tip != 0.f) {
            attachment_fraction = 1.f - (std::fabs(ind_from_tip) - 0.5f) * leaflet_offset_val;
        }
        const float petiole_radius = distributionMean(type_parameters.petiole.radius) * (1.f - distributionMean(type_parameters.petiole.taper) * attachment_fraction);

        // The prototype is built at unit blade length and scaled to the leaflet's size afterwards, so the radius is stored relative to that size. Both are mature
        // values: petiole girth and leaflet size grow by the same fraction, so their ratio holds while the leaf expands.
        const float leaflet_size = leafletSizeMax(ind_from_tip, distributionMean(type_parameters.leaf.leaflet_scale), distributionMean(type_parameters.leaf.intercalary_leaflet_scale),
                                                  distributionMean(type_parameters.leaf.prototype_scale));
        if (petiole_radius <= 0.f || leaflet_size <= 0.f) {
            helios_runtime_error("ERROR (PlantArchitecture::Phytomer::buildLeafPrototype): The leaf prototype of shoot type '" + shoot_type_label + "' builds a petiolule, whose radius is taken from the petiole, but the petiole radius (" +
                                 std::to_string(petiole_radius) + " m) or leaflet size (" + std::to_string(leaflet_size) + " m) is not positive. Give the petiole a radius or set build_petiolule to false.");
        }
        prototype.petiolule_radius_fraction = petiole_radius / leaflet_size;
    }

    // A leaflet placed from a measurement has the stalk it was measured with (setPetioleLeafGeometry()), not the species' share of its blade's length. The prototype is built at unit blade length, so the
    // length is given as that share; the species' own lengths are put back once the leaflet is built.
    const std::map<int, float> petiolule_length_species = prototype.petiolule_length;
    const bool own_stalk = prototype.build_petiolule && petiolule_length_own > 0.f && leaflet_size_own > 0.f;
    if (own_stalk) {
        prototype.petiolule_length = {{0, petiolule_length_own / leaflet_size_own}};
    }

    // GenericLeafPrototype() records the shape it built; anything else leaves the record invalid, and a leaf built that way cannot be reshaped.
    prototype.last_built_shape_valid = false;
    const uint objID_leaf = prototype.prototype_function(context_ptr, &prototype, int(ind_from_tip));
    if (own_stalk) {
        prototype.petiolule_length = petiolule_length_species;
    }
    last_built_leaf_shape_valid = prototype.last_built_shape_valid;
    if (last_built_leaf_shape_valid) {
        last_built_leaf_shape = prototype.last_built_shape;
    }
    return objID_leaf;
}

void Phytomer::labelLeafPrototype(uint objID_leaf) {
    if (phytomer_parameters.leaf.prototype.prototype_function == GenericLeafPrototype) {
        // A petiolule arrives already labelled "petiolule". Labelling the whole object "leaf" would overwrite that, and the filter below - which gives the petiolule the petiole's material, and which
        // downstream code uses to give it the petiole's optical properties rather than the blade's - would then match nothing.
        const std::vector<uint> object_UUIDs = context_ptr->getObjectPrimitiveUUIDs(objID_leaf);
        const std::vector<uint> labelled_UUIDs = context_ptr->filterPrimitivesByData(object_UUIDs, "object_label", "petiolule");
        const std::set<uint> keep_label(labelled_UUIDs.begin(), labelled_UUIDs.end());
        std::vector<uint> blade_UUIDs;
        blade_UUIDs.reserve(object_UUIDs.size());
        for (const uint UUID: object_UUIDs) {
            if (keep_label.find(UUID) == keep_label.end()) {
                blade_UUIDs.push_back(UUID);
            }
        }
        context_ptr->setPrimitiveData(blade_UUIDs, "object_label", "leaf");
    }
    assignPetioluleMaterial(objID_leaf);
}

void Phytomer::assignPetioluleMaterial(uint objID_leaf) {
    const std::vector<uint> petiolule_UUIDs = context_ptr->filterPrimitivesByData(context_ptr->getObjectPrimitiveUUIDs(objID_leaf), "object_label", "petiolule");
    if (petiolule_UUIDs.empty()) {
        return;
    }

    // The stalk continues the petiole, so it is drawn with the petiole's own material: identical by construction, and an edit to the petiole material carries
    // over. Colouring the stalk primitives directly instead gave each of them a private copy of the material, since colouring a primitive whose material is
    // shared copies it, and those anonymous copies multiplied with every leaflet copied from the prototype.
    std::string material_label;
    for (const uint objID_petiole: petiole_objIDs) {
        if (context_ptr->doesObjectExist(objID_petiole) && !context_ptr->getObjectPrimitiveUUIDs(objID_petiole).empty()) {
            material_label = context_ptr->getPrimitiveMaterialLabel(context_ptr->getObjectPrimitiveUUIDs(objID_petiole).front());
            break;
        }
    }
    if (material_label.empty()) {
        // No petiole geometry has been built to share a material with, so the stalk gets a material of the name the petiole's would have, in the petiole's colour.
        material_label = plantarchitecture_ptr->plant_instances.at(plantID).plant_name + "_" + parent_shoot_ptr->shoot_type_label + "_petiole";
        if (!context_ptr->doesMaterialExist(material_label)) {
            context_ptr->addMaterial(material_label);
            context_ptr->setMaterialColor(material_label, make_RGBAcolor(phytomer_parameters.petiole.color, 1.f));
            // Recorded as an organ material of that appearance, so the petiole built afterward is given it (see PlantArchitecture::nameOrganMaterials()).
            plantarchitecture_ptr->organ_material_labels[{"", material_label}] = {material_label, make_RGBAcolor(phytomer_parameters.petiole.color, 1.f), "", false};
        }
    }
    context_ptr->assignMaterialToPrimitive(petiolule_UUIDs, material_label);
}

void Phytomer::orientLeaf(uint objID_leaf, uint petiole_index, uint leaf_index, int leaves_per_petiole, float ind_from_tip, float compound_rotation, const helios::vec3 &petiole_tip_axis, float leaf_roll_angle, float leaf_pitch_angle,
                          float leaf_yaw_angle, bool prescribed, float terminal_roll_angle) {

    if (prescribed) {
        // A prescribed leaf's angles are intrinsic rotations in the leaf's rest frame on the petiole, identical for every leaf whatever its position along the petiole or the parity of its node, so that
        // measured angles reproduce the measured blade. In the rest frame the midrib is the petiole tip axis turned about the petiole-plane normal by the compound rotation, and the blade normal is that
        // normal. Yaw turns the leaf about the normal, pitch raises its tip toward the normal, and roll turns the blade about its own midrib. None of the procedural chain below applies: no side signs,
        // no petiole-elevation offsets and no blade-up correction. Rotations about the fixed axes at the origin compose in reverse, so roll is applied first and the petiole's own orientation last.
        leaf_rotation.at(petiole_index).at(leaf_index).roll = leaf_roll_angle;
        leaf_rotation.at(petiole_index).at(leaf_index).pitch = leaf_pitch_angle;
        leaf_rotation.at(petiole_index).at(leaf_index).yaw = leaf_yaw_angle;

        vec3 tip_axis = petiole_tip_axis;
        tip_axis.normalize();
        const float elevation = asin_safe(tip_axis.z);
        // A vertical petiole has no azimuth; the horizontal reference direction of the frame is then world +y.
        const float horizontal = std::sqrt(tip_axis.x * tip_axis.x + tip_axis.y * tip_axis.y);
        const float azimuth = (horizontal < 1e-6f) ? 0.f : std::atan2(tip_axis.y, tip_axis.x);

        context_ptr->rotateObject(objID_leaf, leaf_roll_angle, "x");
        context_ptr->rotateObject(objID_leaf, -leaf_pitch_angle, "y");
        context_ptr->rotateObject(objID_leaf, leaf_yaw_angle, "z");
        context_ptr->rotateObject(objID_leaf, compound_rotation, "z");
        context_ptr->rotateObject(objID_leaf, -elevation, "y");
        context_ptr->rotateObject(objID_leaf, azimuth, "z");
        return;
    }

    if (leaf_is_sessile) {
        // A leaf without a petiole sits on the stem, so it is posed in the stem's frame rather than the sky's: it runs along the axis it leaves the stem by, with its upper face turned toward the stem,
        // whatever the stem's tilt. Its roll and any pitch added later (rotateLeaf()) are applied about the blade's own axes first, as for a leaf on a petiole.
        int sign = (shoot_index.x % 2 == 0) ? 1 : -1;
        leaf_rotation.at(petiole_index).at(leaf_index).roll = leaf_roll_angle;
        leaf_rotation.at(petiole_index).at(leaf_index).pitch = leaf_pitch_angle;
        leaf_rotation.at(petiole_index).at(leaf_index).yaw = 0;
        context_ptr->rotateObject(objID_leaf, -leaf_roll_angle * float(sign), "x");
        context_ptr->rotateObject(objID_leaf, -leaf_pitch_angle, "y");

        // The blade is built along +x with its upper face toward +z. Its axis is turned onto the leaf's axis, and the blade then turned about that axis until its upper face points at the stem.
        vec3 leaf_axis = petiole_tip_axis;
        leaf_axis.normalize();
        vec3 stem_axis = getInternodeAxisVector(1.f);
        stem_axis.normalize();
        vec3 toward_stem = stem_axis - (stem_axis * leaf_axis) * leaf_axis;
        if (toward_stem.magnitude() < 1e-4f) {
            // The leaf runs straight along the stem, so the stem gives no direction. The side the leaf grows on still does, through the axis it was pitched off the stem about.
            toward_stem = rotatePointAboutLine(leaf_axis, nullorigin, petiole_rotation_axis.at(petiole_index), -0.5f * PI_F);
        }
        toward_stem.normalize();

        const vec3 blade_axis = make_vec3(1, 0, 0);
        vec3 blade_upper_face = make_vec3(0, 0, 1);
        vec3 alignment_axis = cross(blade_axis, leaf_axis);
        float alignment_angle = acos_safe(blade_axis * leaf_axis);
        if (alignment_axis.magnitude() < 1e-6f) {
            // The leaf runs along +x or -x; a half turn about the upper-face direction takes +x to -x.
            alignment_axis = blade_upper_face;
        }
        alignment_axis.normalize();
        if (alignment_angle != 0.f) {
            context_ptr->rotateObject(objID_leaf, alignment_angle, alignment_axis);
            blade_upper_face = rotatePointAboutLine(blade_upper_face, nullorigin, alignment_axis, alignment_angle);
        }
        const float face_angle = std::atan2(cross(blade_upper_face, toward_stem) * leaf_axis, blade_upper_face * toward_stem);
        if (face_angle != 0.f) {
            context_ptr->rotateObject(objID_leaf, face_angle, leaf_axis);
        }
        return;
    }

    // The leaf is posed from the elevation and world azimuth of its petiole, with its upper face toward the sky. On a stem tilted by more than the petiole's angle off it, a leaf on the uphill side has a
    // petiole that still leans downhill, past vertical as seen from the side of the stem the leaf grows on. Its world azimuth then points to the opposite side, and the leaf came out turned over, curling
    // back toward the stem. On a stem within 45 degrees of vertical such a leaf is instead posed from its own side, with its elevation carried on past vertical, which is the same pose its petiole
    // gives it just before vertical. A stem closer to horizontal is left as it is, since its upper leaves are meant to face the sky rather than the stem.
    float petiole_elevation = asin_safe(petiole_tip_axis.z);
    float petiole_azimuth = std::atan2(petiole_tip_axis.y, petiole_tip_axis.x);
    bool posed_past_vertical = false;
    vec3 stem_axis = getInternodeAxisVector(1.f);
    stem_axis.normalize();
    if (stem_axis.z > cosf(0.25f * PI_F)) {
        const vec3 leaf_side = petiole_tip_axis - (petiole_tip_axis * stem_axis) * stem_axis;
        const vec3 leaf_side_horizontal = make_vec3(leaf_side.x, leaf_side.y, 0.f);
        const vec3 petiole_horizontal = make_vec3(petiole_tip_axis.x, petiole_tip_axis.y, 0.f);
        if (leaf_side_horizontal.magnitude() > 1e-6f && petiole_horizontal * leaf_side_horizontal < 0.f) {
            posed_past_vertical = true;
            petiole_elevation = PI_F - petiole_elevation;
            petiole_azimuth += PI_F;
        }
    }

    // leaf roll rotation
    // Roll-X here only applies the user-configured `leaf.roll` parameter; the
    // curvature-driven blade-up correction is done after the pitch+yaw chain
    // (see "blade-up correction" block below) so that it can roll about the
    // leaf's actual length axis rather than about world X.
    float roll_rot = 0;
    if (leaves_per_petiole == 1) {
        int sign = (shoot_index.x % 2 == 0) ? 1 : -1;
        roll_rot = -leaf_roll_angle * sign;
    } else if (ind_from_tip != 0) {
        // A lateral leaflet is turned 90 degrees to stand out sideways, so its blade has to be rolled about its own midrib
        // to lie in the plane of a leaf whose petiole rises at elevation e. The compensation must roll it back down by e;
        // it was added with the same sign as the elevation instead, which left every lateral blade tilted 2e out of the
        // leaf plane and fully edge-on at 45 degrees. The user-set roll keeps its existing sign, so a species with
        // horizontal petioles (e = 0) is unchanged.
        roll_rot = (leaf_roll_angle - petiole_elevation) * compound_rotation / std::fabs(compound_rotation);
    } else {
        // The terminal leaflet of a compound leaf takes no roll from leaf.roll, and never has: a species' roll tilts its laterals about their midribs, and the terminal lies in the leaf's plane. Its own
        // roll, set per leaflet by setPetioleLeafletAngleOffsets(), turns it about its midrib. It is passed apart from leaf_roll_angle, which is recorded for the terminal as it always was but not
        // applied, so that a plant with no such offset - and a file written before there were any - is posed exactly as before.
        roll_rot = terminal_roll_angle;
    }
    leaf_rotation.at(petiole_index).at(leaf_index).roll = leaf_roll_angle;
    context_ptr->rotateObject(objID_leaf, roll_rot, "x");

    // leaf pitch rotation
    leaf_rotation.at(petiole_index).at(leaf_index).pitch = leaf_pitch_angle;
    float pitch_rot = leaf_pitch_angle;
    if (ind_from_tip == 0) {
        pitch_rot += petiole_elevation;
    }
    context_ptr->rotateObject(objID_leaf, -pitch_rot, "y");

    // leaf yaw rotation
    // The terminal leaflet has no yaw from leaf.yaw, which swings the laterals toward or away from the tip, so every caller passes it zero unless the leaflet was given a yaw of its own
    // (setPetioleLeafletAngleOffsets()). That yaw used to be dropped here: the terminal's was recorded as zero and never applied, so a terminal could only ever point along its petiole's tip, where
    // scanned terminals leave it by 7 to 46 degrees to one side.
    leaf_rotation.at(petiole_index).at(leaf_index).yaw = leaf_yaw_angle;
    if (leaf_yaw_angle != 0.f) {
        context_ptr->rotateObject(objID_leaf, leaf_yaw_angle, "z");
    }

    // rotate leaf to azimuth of petiole
    context_ptr->rotateObject(objID_leaf, petiole_azimuth + compound_rotation, "z");

    // Curvature-aware blade-up correction: after the pitch-Y / yaw-Z chain, the
    // leaf's blade normal lies in the vertical plane containing the petiole's
    // length, but tilted from world-up by the angle between the petiole and
    // world-up (= asin(petiole_tip.z)). Roll the leaf around its own length axis
    // (= petiole_tip_axis in world space) to bring the blade normal back toward
    // vertical. The amount of correction is scaled by petiole_length / leaf_size:
    //   - long petioles (leaf held far from stem) → full correction (the leaf
    //     can hang at its natural angle independent of stem curvature)
    //   - short petioles (leaf hugs the stem) → little to no correction (the
    //     leaf orientation is dictated by the stem)
    // The total correction is also clamped to <90° to avoid extreme rolls when
    // the stem is heavily curved.
    if (leaves_per_petiole == 1) {
        int sign = (shoot_index.x % 2 == 0) ? 1 : -1;
        const float r_h = sqrtf(petiole_tip_axis.x * petiole_tip_axis.x + petiole_tip_axis.y * petiole_tip_axis.y);
        if (r_h > 1e-4f) {
            float blade_correction = std::atan2(petiole_tip_axis.z * r_h, r_h * r_h);
            if (posed_past_vertical) {
                blade_correction = PI_F - blade_correction;
            }
            const float petiole_len = petiole_length.at(petiole_index);
            const float leaf_size_ref = std::max(leaf_size_max.at(petiole_index).at(leaf_index), 1e-6f);
            const float length_ratio = std::min(petiole_len / leaf_size_ref, 1.f);
            blade_correction *= length_ratio;
            const float max_correction = 0.5f * PI_F - deg2rad(1.f);
            if (blade_correction > max_correction)
                blade_correction = max_correction;
            if (blade_correction < -max_correction)
                blade_correction = -max_correction;
            context_ptr->rotateObject(objID_leaf, blade_correction * static_cast<float>(sign), petiole_tip_axis);
        }
    }
}

//! How far through its ageing a leaf blade is
/**
 * \param[in] age Age of the phytomer in days.
 * \param[in] aging_days Timescale of the softening in days; must be positive.
 * \return Progress from exactly zero at emergence, rising sigmoidally to one: flat for about twice aging_days, then rising over a window of similar length.
 */
static float flexibilityAgingProgress(float age, float aging_days) {
    // Sigmoidal rather than exponential: a blade holds its shape while its tissue is still maturing, then softens over a relatively short window once maturation completes, and stops changing again.
    // A plain exponential instead starts softening the moment the leaf appears, so it drooped the still-erect leaves of the middle canopy long before their turn.
    // Normalised so the progress is exactly 0 on an organ that has just appeared, rather than starting part-way up the curve: a newly emerged organ must be as stiff as its species' base parameters say,
    // or the ageing term silently changes the behaviour of every organ including the youngest.
    const float t = age / aging_days;
    const float sigmoid = 1.f / (1.f + expf(-2.f * (t - 2.f)));
    const float sigmoid_at_emergence = 1.f / (1.f + expf(4.f));
    return std::clamp((sigmoid - sigmoid_at_emergence) / (1.f - sigmoid_at_emergence), 0.f, 1.f);
}

//! Factor by which a leaf blade's compliance has grown through ageing
/**
 * \param[in] age Age of the phytomer in days.
 * \param[in] aging_days Timescale of the softening in days; must be positive.
 * \param[in] aging_max Largest multiple of the base compliance that ageing can reach. Values below one are treated as one.
 * \return Multiplier on the base compliance, exactly one at emergence and rising sigmoidally to aging_max.
 */
static float flexibilityAgingMultiplier(float age, float aging_days, float aging_max) {
    const float aging_ceiling = std::max(1.f, aging_max);
    return 1.f + (aging_ceiling - 1.f) * flexibilityAgingProgress(age, aging_days);
}

void Phytomer::deformLeafUnderSelfWeight(uint petiole_index, uint leaf_index) {

    if (leaf_flexibility <= 0.f) {
        // The species does not droop. This is the common case and must cost nothing beyond the check.
        return;
    }

    // The blade goes on bending after it has stopped growing: it loses the straightening that comes with growth while its tissue keeps stiffening and shrinking irreversibly. That is expressed here as the
    // leaf becoming steadily more compliant over its lifetime, so a leaf that has finished expanding continues to arch over instead of freezing at whatever shape its size alone dictates. Without this the
    // oldest leaves on a plant are also its straightest, which is backwards.
    float flexibility = leaf_flexibility;
    const float aging_doubling_days = phytomer_parameters.leaf.prototype.flexibility_aging.val();
    if (aging_doubling_days > 0.f) {
        flexibility *= flexibilityAgingMultiplier(age, aging_doubling_days, phytomer_parameters.leaf.prototype.flexibility_aging_max.val());
    }

    if (petiole_index >= leaf_prototype_index.size() || leaf_index >= leaf_prototype_index.at(petiole_index).size()) {
        return;
    }

    // A leaf reshaped in place (reshapeLeaf()) has its own rest shape on the phytomer, which takes the place of the one shared by every copy of its prototype.
    PlantArchitecture::LeafRestGeometry own_rest;
    const PlantArchitecture::LeafRestGeometry *rest_ptr = nullptr;
    const auto own_state = leaf_shape_state.find(leaf_objIDs.at(petiole_index).at(leaf_index));
    if (own_state != leaf_shape_state.end()) {
        if (!own_state->second.deformable) {
            return;
        }
        own_rest.vertices = own_state->second.rest_vertices;
        own_rest.appended_vertices = own_state->second.rest_appended_vertices;
        own_rest.subdivisions_x = own_state->second.shape.subdivisions_x;
        own_rest.subdivisions_y = own_state->second.shape.subdivisions_y;
        own_rest.lattice_frame_offset = own_state->second.lattice_frame_offset;
        rest_ptr = &own_rest;
    } else {
        const int prototype = leaf_prototype_index.at(petiole_index).at(leaf_index);
        if (prototype < 0) {
            return;
        }

        // The rest shapes are cached per leaflet count alongside the blades themselves, so the lookup is keyed on the number of leaflets this petiole carries.
        const PlantArchitecture::LeafPrototypeCacheKey rest_cache_key = PlantArchitecture::leafPrototypeCacheKey(phytomer_parameters.leaf.prototype, uint(leaf_prototype_index.at(petiole_index).size()));
        auto rest_cache = plantarchitecture_ptr->unique_leaf_prototype_rest_geometry.find(rest_cache_key);
        if (rest_cache == plantarchitecture_ptr->unique_leaf_prototype_rest_geometry.end() || rest_cache->second.size() <= uint(prototype) || rest_cache->second.at(prototype).size() <= leaf_index) {
            return;
        }
        rest_ptr = &rest_cache->second.at(prototype).at(leaf_index);
    }
    const PlantArchitecture::LeafRestGeometry &rest = *rest_ptr;
    if (rest.vertices.empty() || rest.subdivisions_x == 0) {
        // No usable rest lattice was recorded for this prototype, so there is nothing to deflect from.
        return;
    }

    const float current_scale = current_leaf_scale_factor.at(petiole_index) * leaf_size_max.at(petiole_index).at(leaf_index);
    const float mature_scale = leaf_size_max.at(petiole_index).at(leaf_index);
    if (mature_scale <= 0.f) {
        return;
    }

    // A leaf that has not measurably grown since it was last deflected already has the right shape, so the vertex write is skipped. Once a leaf matures its scale stops changing and it costs nothing per
    // timestep from then on, which is what keeps this affordable on a canopy where most leaves are full-grown.
    float &last_scale = leaf_last_deformed_scale.at(petiole_index).at(leaf_index);
    // Keyed on the deflection the leaf would take, which is its size and its current compliance together: an ageing leaf that has stopped growing still needs redeforming, and a key based on size alone would
    // freeze it at the shape it had when it finished expanding. The tolerance is relative to the key itself rather than to a fixed scale, so it stays meaningful as ageing carries the compliance upward.
    const float deflection_state = current_scale * flexibility;
    if (last_scale >= 0.f && std::fabs(deflection_state - last_scale) < 1e-3f * std::max(deflection_state, last_scale)) {
        return;
    }

    const uint objID_leaf = leaf_objIDs.at(petiole_index).at(leaf_index);
    if (!context_ptr->doesObjectExist(objID_leaf)) {
        return;
    }

    // The rest lattice is the prototype's own geometry, which was recorded before the leaf was scaled, rotated into the canopy and translated onto its petiole. Rather than trying to reconstruct that chain
    // of placements from the phytomer's stored angles, it is read back from the leaf object's own transformation matrix, which already holds exactly the composition that was applied to it. The blade is
    // deflected in the prototype frame and then carried through that transform, so the leaf droops about its own base and keeps the orientation the rest of the model gave it.
    //
    // How far the blade bends depends on how long it physically is, so the mechanics are run at the leaf's true current and mature lengths. That also scales the returned lattice up to that physical size,
    // which must then be divided back out: setLeafScaleFraction() has already accumulated the leaf's growth into the object transform through scaleObject(), so leaving the size in here would apply it twice
    // and shrink every leaf by its own growth fraction - pulling the blade in toward its base and leaving it visibly detached from the stem.
    //
    // Dividing by the size the mechanics applied, rather than deflecting a unit lattice directly, keeps the amount of bend and the size of the leaf independent: the shape is the one belonging to a blade of
    // this physical length, expressed at unit length for the transform to scale.
    float transform[16];
    context_ptr->getObjectTransformationMatrix(objID_leaf, transform);

    // The blade bends under the world's gravity, not under the prototype frame's -z. The two agree only for a blade whose base leaves the stem horizontally; one pitched upward - a grass leaf emerging from
    // the whorl - was otherwise bent as if gravity pulled across it, and could droop at most to perpendicular from where it started, never arching over to hang. Gravity is carried into the prototype frame
    // through the inverse of the transform's linear part, whose rows are the cross products of its columns over its determinant.
    const vec3 column_x = make_vec3(transform[0], transform[4], transform[8]);
    const vec3 column_y = make_vec3(transform[1], transform[5], transform[9]);
    const vec3 column_z = make_vec3(transform[2], transform[6], transform[10]);
    const float determinant = column_x * cross(column_y, column_z);
    if (!(std::fabs(determinant) > 0.f)) {
        helios_runtime_error("ERROR (Phytomer::deformLeafUnderSelfWeight): The transformation of leaf object " + std::to_string(objID_leaf) + " is singular, so gravity cannot be expressed in its frame.");
    }
    const vec3 world_gravity = make_vec3(0.f, 0.f, -1.f);
    const vec3 prototype_gravity = make_vec3(cross(column_y, column_z) * world_gravity, cross(column_z, column_x) * world_gravity, cross(column_x, column_y) * world_gravity) / determinant;

    // The blade is held where its petiole meets it, the origin it was built about, which in the leaf object's own frame is minus the frame offset (see LeafRestGeometry::lattice_frame_offset).
    std::vector<vec3> deformed_prototype_frame =
            deformLeafLattice(rest.vertices, rest.subdivisions_x, rest.subdivisions_y, current_scale, mature_scale, flexibility, phytomer_parameters.leaf.prototype.flexibility_taper.val(), prototype_gravity, -rest.lattice_frame_offset);
    for (vec3 &vertex: deformed_prototype_frame) {
        vertex = vertex / current_scale;
    }

    // A petiolule does not bend: the blade is clamped where the stalk's cylinder ends, so the cylinder keeps its rest shape. The join beyond it lies under the base of the blade, though, and has to go with
    // it or the blade would lift away and leave the join standing clear. Each of its vertices is carried by however far the midrib has moved at the same distance along the leaflet.
    if (!rest.appended_vertices.empty()) {
        const uint j_mid = rest.subdivisions_y / 2;
        auto midribIndex = [&rest, j_mid](uint i) { return size_t(j_mid) * (size_t(rest.subdivisions_x) + 1) + size_t(i); };
        for (const vec3 &rest_vertex: rest.appended_vertices) {
            vec3 displacement = nullorigin;
            if (rest_vertex.x > rest.vertices.at(midribIndex(0)).x) {
                uint station = 1;
                while (station < rest.subdivisions_x && rest.vertices.at(midribIndex(station)).x < rest_vertex.x) {
                    station++;
                }
                const float x_inner = rest.vertices.at(midribIndex(station - 1)).x;
                const float x_outer = rest.vertices.at(midribIndex(station)).x;
                const float t = x_outer > x_inner ? std::clamp((rest_vertex.x - x_inner) / (x_outer - x_inner), 0.f, 1.f) : 0.f;
                const vec3 displacement_inner = deformed_prototype_frame.at(midribIndex(station - 1)) - rest.vertices.at(midribIndex(station - 1));
                const vec3 displacement_outer = deformed_prototype_frame.at(midribIndex(station)) - rest.vertices.at(midribIndex(station));
                displacement = displacement_inner + t * (displacement_outer - displacement_inner);
            }
            deformed_prototype_frame.push_back(rest_vertex + displacement);
        }
    }

    std::vector<vec3> deformed_global(deformed_prototype_frame.size());
    for (size_t v = 0; v < deformed_prototype_frame.size(); v++) {
        const vec3 &p = deformed_prototype_frame.at(v);
        deformed_global.at(v) = make_vec3(transform[0] * p.x + transform[1] * p.y + transform[2] * p.z + transform[3], transform[4] * p.x + transform[5] * p.y + transform[6] * p.z + transform[7],
                                          transform[8] * p.x + transform[9] * p.y + transform[10] * p.z + transform[11]);
    }

    context_ptr->setPolymeshObjectVertices(objID_leaf, deformed_global);
    last_scale = deflection_state;
}

void Phytomer::recordPetioleRestShape(uint petiole_index) {
    if (petiole_index >= petiole_vertices.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer::recordPetioleRestShape): Petiole index of " + std::to_string(petiole_index) + " was given, but this phytomer has " +
                             std::to_string(petiole_vertices.size()) + " petioles.");
    }
    if (petiole_rest_offsets.size() < petiole_vertices.size()) {
        petiole_rest_offsets.resize(petiole_vertices.size());
    }
    if (petiole_bend_state.size() < petiole_vertices.size()) {
        petiole_bend_state.resize(petiole_vertices.size(), make_vec3(-1, 0, 0));
    }
    const std::vector<vec3> &nodes = petiole_vertices.at(petiole_index);
    std::vector<vec3> &rest = petiole_rest_offsets.at(petiole_index);
    rest.resize(nodes.size());
    for (size_t node = 0; node < nodes.size(); node++) {
        rest.at(node) = nodes.at(node) - nodes.front();
    }
    petiole_bend_state.at(petiole_index) = make_vec3(-1, 0, 0);
}

void Phytomer::carryLeavesAlongPetiole(uint petiole_index, const std::vector<helios::vec3> &previous_nodes, const std::vector<float> &previous_arclength, const std::vector<helios::vec3> &new_nodes,
                                       const std::vector<float> &new_arclength, const std::vector<float> &leaf_arclength_fraction) {
    // Every leaf stays attached at its arclength along the centerline and turns with the centerline there: the rotation carrying the old tangent at that point onto the new one is applied about the leaf's base,
    // and the leaf is then moved to the new position of that point. Leaflets near the tip, where the centerline has turned furthest, tilt more than those near the base. Rotating and translating the object,
    // rather than rebuilding it, carries the change into its transformation matrix, which is what deformLeafUnderSelfWeight() deflects the blade through.
    const float previous_length = previous_arclength.back();
    for (size_t leaf = 0; leaf < leaf_arclength_fraction.size(); leaf++) {
        const float previous_leaf_arclength = leaf_arclength_fraction.at(leaf) * previous_length;
        const float new_leaf_arclength = leaf_arclength_fraction.at(leaf) * new_arclength.back();
        const vec3 previous_tangent = polylineTangentAtArclength(previous_nodes, previous_arclength, previous_leaf_arclength);
        const vec3 new_tangent = polylineTangentAtArclength(new_nodes, new_arclength, new_leaf_arclength);
        const vec3 previous_base = leaf_bases.at(petiole_index).at(leaf);
        const vec3 new_base = polylinePointAtArclength(new_nodes, new_arclength, new_leaf_arclength);

        const vec3 turn_axis = cross(previous_tangent, new_tangent);
        const float turn_angle = std::atan2(turn_axis.magnitude(), previous_tangent * new_tangent);
        const bool leaf_turns = turn_angle > 1e-7f && turn_axis.magnitude() > 0.f;

        const uint objID_leaf = leaf < leaf_objIDs.at(petiole_index).size() ? leaf_objIDs.at(petiole_index).at(leaf) : 0;
        if (leaf < leaf_objIDs.at(petiole_index).size() && context_ptr->doesObjectExist(objID_leaf)) {
            if (leaf_turns) {
                context_ptr->rotateObject(objID_leaf, turn_angle, previous_base, normalize(turn_axis));
            }
            context_ptr->translateObject(objID_leaf, new_base - previous_base);

            // Where the stalk of a placed leaf leaves the petiole goes with the leaf
            const auto placed_stalk_base = leaf_stalk_base_placed.find(objID_leaf);
            if (placed_stalk_base != leaf_stalk_base_placed.end()) {
                if (leaf_turns) {
                    placed_stalk_base->second = rotatePointAboutLine(placed_stalk_base->second, previous_base, normalize(turn_axis), turn_angle);
                }
                placed_stalk_base->second += new_base - previous_base;
            }
        }
        leaf_bases.at(petiole_index).at(leaf) = new_base;
    }
}

void Phytomer::bendPetioleUnderLeafWeight(uint petiole_index) {

    if (petiole_flexibility <= 0.f) {
        // The species' petioles are rigid. This is the common case and must cost nothing beyond the check.
        return;
    }
    if (petiole_index >= petiole_vertices.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer::bendPetioleUnderLeafWeight): Petiole index of " + std::to_string(petiole_index) + " was given, but this phytomer has " +
                             std::to_string(petiole_vertices.size()) + " petioles.");
    }
    if (petiole_index >= leaf_objIDs.size() || petiole_index >= petiole_radii.size() || petiole_index >= leaf_size_max.size()) {
        // The leaves have been removed from this phytomer (see removeLeaf()), taking the petiole with them, so there is nothing to bend.
        return;
    }

    // Measured geometry is never moved: neither a prescribed centerline nor a petiole whose leaves were placed from measurements, which would be pulled away from the positions they were given.
    if (petiole_index < petiole_path_prescribed.size() && petiole_path_prescribed.at(petiole_index)) {
        return;
    }
    if (petiole_index < leaf_pose_prescribed.size()) {
        for (const bool prescribed: leaf_pose_prescribed.at(petiole_index)) {
            if (prescribed) {
                return;
            }
        }
    }

    std::vector<vec3> &nodes = petiole_vertices.at(petiole_index);
    if (nodes.size() < 2) {
        return;
    }
    if (petiole_index >= petiole_rest_offsets.size() || petiole_rest_offsets.at(petiole_index).size() != nodes.size() || petiole_index >= petiole_bend_state.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer::bendPetioleUnderLeafWeight): Petiole " + std::to_string(petiole_index) +
                             " has no rest shape matching its centerline. Any code that replaces a petiole centerline must call Phytomer::recordPetioleRestShape() afterward.");
    }
    if (petiole_radii.at(petiole_index).size() != nodes.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer::bendPetioleUnderLeafWeight): Petiole " + std::to_string(petiole_index) + " has " + std::to_string(nodes.size()) + " centerline nodes but " +
                             std::to_string(petiole_radii.at(petiole_index).size()) + " radii.");
    }

    // The compliance grows linearly with age and has no ceiling: a petiole goes on lowering after its leaf has stopped growing, and the bound comes from the geometry, since no segment can be turned past hanging
    // straight down.
    float compliance = petiole_flexibility;
    const float aging_days = phytomer_parameters.petiole.flexibility_aging.val();
    if (aging_days > 0.f) {
        compliance *= 1.f + age / aging_days;
    }
    const float growth_fraction = petiole_index < current_leaf_scale_factor.size() ? std::clamp(current_leaf_scale_factor.at(petiole_index), 0.f, 1.f) : 1.f;

    // Each leaflet weighs in proportion to its area, the square of its mature size, times how far the leaf has expanded. The reference that the dimensionless flexibility is measured against is the full-grown
    // load, so a growing leaf bends its petiole progressively further. The petiole's own weight is not included: it has no density relative to the blades to be expressed in, and being spread along the
    // petiole it loads it much as the leaflets along the rachis already do, so its effect is absorbed into the flexibility.
    const std::vector<vec3> &leaf_base_positions = leaf_bases.at(petiole_index);
    const size_t leaf_count = std::min(leaf_base_positions.size(), leaf_size_max.at(petiole_index).size());
    float reference_load = 0.f;
    for (size_t leaf = 0; leaf < leaf_count; leaf++) {
        const float size = leaf_size_max.at(petiole_index).at(leaf);
        reference_load += size * size;
    }

    // Skip the whole computation when nothing that sets the shape has changed. Anything that replaces or rescales the rest shape resets this state, and the leaflet count and reference load catch leaves being
    // rebuilt or rescaled.
    const vec3 bend_state = make_vec3(compliance * growth_fraction, reference_load, float(leaf_count));
    if (petiole_bend_state.at(petiole_index) == bend_state) {
        return;
    }

    const std::vector<float> previous_arclength = polylineNodeArclengths(nodes);
    const float previous_length = previous_arclength.back();
    if (previous_length <= 0.f) {
        return;
    }

    std::vector<float> leaf_arclength_fraction(leaf_count);
    std::vector<float> leaf_weight(leaf_count);
    for (size_t leaf = 0; leaf < leaf_count; leaf++) {
        leaf_arclength_fraction.at(leaf) = std::clamp(polylineArclengthOfClosestPoint(nodes, previous_arclength, leaf_base_positions.at(leaf)) / previous_length, 0.f, 1.f);
        const float size = leaf_size_max.at(petiole_index).at(leaf);
        leaf_weight.at(leaf) = size * size * growth_fraction;
    }

    const std::vector<vec3> bent_offsets = bendPetioleCenterline(petiole_rest_offsets.at(petiole_index), petiole_radii.at(petiole_index), leaf_arclength_fraction, leaf_weight, reference_load, compliance);

    const vec3 base = nodes.front();
    std::vector<vec3> bent_nodes(nodes.size());
    float largest_displacement = 0.f;
    for (size_t node = 0; node < nodes.size(); node++) {
        bent_nodes.at(node) = base + bent_offsets.at(node);
        largest_displacement = std::max(largest_displacement, (bent_nodes.at(node) - nodes.at(node)).magnitude());
    }
    petiole_bend_state.at(petiole_index) = bend_state;
    if (largest_displacement < 1e-6f) {
        // Below what single-precision positions resolve, so the geometry is left untouched. The shape stored is still the one the leaves were last carried along, so nothing is lost by skipping.
        return;
    }

    const std::vector<float> bent_arclength = polylineNodeArclengths(bent_nodes);

    carryLeavesAlongPetiole(petiole_index, nodes, previous_arclength, bent_nodes, bent_arclength, leaf_arclength_fraction);

    nodes = bent_nodes;
    if (petiole_index < petiole_objIDs.size() && context_ptr->doesObjectExist(petiole_objIDs.at(petiole_index))) {
        context_ptr->setTubeNodes(petiole_objIDs.at(petiole_index), nodes);
    }
}

void Phytomer::setLeafScaleFraction(float leaf_scale_factor_fraction) {
    for (uint petiole_index = 0; petiole_index < leaf_objIDs.size(); petiole_index++) {
        setLeafScaleFraction(petiole_index, leaf_scale_factor_fraction);
    }
}

void Phytomer::setPetioleLeafGeometry(uint petiole_index, const std::vector<helios::vec3> &leaf_bases_new, const std::vector<AxisRotation> &leaf_rotations_new, const std::vector<float> &leaf_sizes_new,
                                      const std::vector<float> &leaf_stalk_lengths_new, const std::vector<helios::vec3> &leaf_stalk_bases_new) {
    plantarchitecture_ptr->invalidateOrganIndex();
    if (petiole_index >= leaf_objIDs.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafGeometry): Petiole index of " + std::to_string(petiole_index) + " was given, but this phytomer has " + std::to_string(leaf_objIDs.size()) +
                             " petioles.");
    }

    const size_t leaves_per_petiole = leaf_objIDs.at(petiole_index).size();

    // The number of leaves on a petiole is fixed when the phytomer is built: the cached blade prototypes and their rest geometry are stored per leaflet position, and a leaflet's roll and yaw signs follow from
    // where it sits along the petiole. A different count is a shoot type definition error rather than something to accommodate by inventing or discarding leaves.
    if (leaf_bases_new.size() != leaves_per_petiole) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafGeometry): " + std::to_string(leaf_bases_new.size()) + " leaf positions were given, but petiole " + std::to_string(petiole_index) +
                             " carries " + std::to_string(leaves_per_petiole) +
                             " leaves. Change the number of leaves on the petiole with setPetioleLeafCount() first.");
    } else if (leaf_rotations_new.size() != leaves_per_petiole) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafGeometry): Number of leaf rotations (" + std::to_string(leaf_rotations_new.size()) + ") must equal the number of leaves on the petiole (" +
                             std::to_string(leaves_per_petiole) + ").");
    } else if (leaf_sizes_new.size() != leaves_per_petiole) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafGeometry): Number of leaf sizes (" + std::to_string(leaf_sizes_new.size()) + ") must equal the number of leaves on the petiole (" +
                             std::to_string(leaves_per_petiole) + ").");
    }

    for (size_t leaf = 0; leaf < leaf_sizes_new.size(); leaf++) {
        if (leaf_sizes_new.at(leaf) <= 0.f) {
            helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafGeometry): Size of leaf " + std::to_string(leaf) + " is " + std::to_string(leaf_sizes_new.at(leaf)) +
                                 ", but all leaf sizes must be greater than zero.");
        }
    }
    if (!leaf_stalk_lengths_new.empty() && leaf_stalk_lengths_new.size() != leaves_per_petiole) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafGeometry): Number of leaf stalk lengths (" + std::to_string(leaf_stalk_lengths_new.size()) + ") must equal the number of leaves on the petiole (" +
                             std::to_string(leaves_per_petiole) + "), or none be given.");
    }
    if (!leaf_stalk_bases_new.empty() && leaf_stalk_bases_new.size() != leaves_per_petiole) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafGeometry): Number of leaf stalk bases (" + std::to_string(leaf_stalk_bases_new.size()) + ") must equal the number of leaves on the petiole (" +
                             std::to_string(leaves_per_petiole) + "), or none be given.");
    }
    if (!leaf_stalk_bases_new.empty() && !phytomer_parameters.leaf.prototype.build_petiolule) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafGeometry): Leaf stalk bases were given, but the leaf prototype of this shoot type builds no stalk (LeafPrototype::build_petiolule is false).");
    }
    for (size_t leaf = 0; leaf < leaf_stalk_lengths_new.size(); leaf++) {
        if (!std::isfinite(leaf_stalk_lengths_new.at(leaf)) || leaf_stalk_lengths_new.at(leaf) <= 0.f) {
            helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafGeometry): Stalk length of leaf " + std::to_string(leaf) + " is " + std::to_string(leaf_stalk_lengths_new.at(leaf)) +
                                 ", but all stalk lengths must be greater than zero.");
        }
    }

    if (petiole_vertices.at(petiole_index).size() < 2) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafGeometry): Petiole " + std::to_string(petiole_index) + " has no centerline, so there is no axis to orient its leaves from.");
    }

    // Pin the growth fraction before writing any size, so that leaf_size_max means the same thing before and after: the leaf's fully-elongated size, with the fraction at one.
    lockPetioleScale(petiole_index);

    const vec3 petiole_tip_axis = getPetioleAxisVector(1.f, petiole_index);
    const float leaflet_offset_val = clampOffset(int(leaves_per_petiole), phytomer_parameters.leaf.leaflet_offset.val());

    for (size_t leaf = 0; leaf < leaves_per_petiole; leaf++) {
        const float ind_from_tip = float(leaf) - float(leaves_per_petiole - 1) / 2.f;

        // orientLeaf() rotates a leaf that is still in its rest orientation at the origin, and its rotations compose with whatever the object already carries. Re-posing the existing leaf would therefore add to
        // the rotations it was built with rather than replace them, leaving leaf_rotation and the geometry disagreeing. Rebuilding from the prototype is how readPlantStructureXML() re-poses a leaf, and is the
        // only way to reach an absolute orientation.
        uint objID_leaf_new;
        const int prototype = leaf_prototype_index.at(petiole_index).at(leaf);
        if (prototype >= 0 && phytomer_parameters.leaf.prototype.unique_prototypes > 0 && leaf_stalk_lengths_new.empty() && leaf_stalk_bases_new.empty()) {
            // A leaf that still carries a prototype index was copied from the set cached for this petiole's own leaflet count: setPetioleLeafCount() clears the index of every leaf it rebuilds.
            objID_leaf_new = context_ptr->copyObject(plantarchitecture_ptr->getCachedLeafPrototypeObjID(phytomer_parameters.leaf.prototype, uint(leaves_per_petiole), uint(prototype),
                                                                                                       uint(leaf), "PlantArchitecture::setPetioleLeafGeometry"));
            // The prototype index is cleared below, so the shape the copy has is recorded on the phytomer while it can still be looked up.
            const PlantArchitecture::LeafPrototypeCacheKey cache_key = PlantArchitecture::leafPrototypeCacheKey(phytomer_parameters.leaf.prototype, uint(leaves_per_petiole));
            const auto cache = plantarchitecture_ptr->unique_leaf_prototype_rest_geometry.find(cache_key);
            if (cache != plantarchitecture_ptr->unique_leaf_prototype_rest_geometry.end() && cache->second.size() > uint(prototype) && cache->second.at(prototype).size() > leaf &&
                cache->second.at(prototype).at(leaf).has_shape) {
                LeafShapeState state;
                state.shape = cache->second.at(prototype).at(leaf).shape;
                state.lattice_frame_offset = cache->second.at(prototype).at(leaf).lattice_frame_offset;
                leaf_shape_state[objID_leaf_new] = state;
            }
        } else {
            // A stalk continues the petiole, so it is as thick as the petiole is where this leaf's base is, and it is sized for the leaf being placed. Built for the shoot type's own leaflet at this
            // position and then scaled with the leaf, a large leaflet placed where the type has a small one was given a stalk several times the petiole's thickness. With leaf_stalk_lengths_new it is
            // also as long as the caller measured it, rather than the species' share of the blade's length.
            const std::vector<vec3> &path = petiole_vertices.at(petiole_index);
            float along = 0.f, nearest = std::numeric_limits<float>::max(), total = 0.f;
            for (size_t node = 0; node + 1 < path.size(); node++) {
                const vec3 segment = path.at(node + 1) - path.at(node);
                const float length = segment.magnitude();
                const float t = length > 0.f ? std::clamp(((leaf_bases_new.at(leaf) - path.at(node)) * segment) / (length * length), 0.f, 1.f) : 0.f;
                const float distance = (path.at(node) + t * segment - leaf_bases_new.at(leaf)).magnitude();
                if (distance < nearest) {
                    nearest = distance;
                    along = total + t * length;
                }
                total += length;
            }
            // ... and no thicker than a stalk of a leaf this size is: a small leaflet placed on a thick rachis was given a stalk the rachis's thickness, nearly the size of its own blade.
            const float radius_here = std::min(PlantArchitecture::interpolateTube(petiole_radii.at(petiole_index), total > 0.f ? along / total : 1.f), placedStalkRadiusMax(leaf_sizes_new.at(leaf)));
            const float stalk_length = leaf_stalk_lengths_new.empty() ? -1.f : leaf_stalk_lengths_new.at(leaf);
            objID_leaf_new = buildLeafPrototype(int(leaves_per_petiole), ind_from_tip, 0, leaf_sizes_new.at(leaf), radius_here, stalk_length);
            recordBuiltLeafShape(objID_leaf_new);
            // Built fresh rather than copied from the cache, so it carries none of the cache's labelling.
            labelLeafPrototype(objID_leaf_new);
        }

        context_ptr->scaleObject(objID_leaf_new, leaf_sizes_new.at(leaf) * make_vec3(1, 1, 1));

        // Written before orienting rather than after: the blade-up correction inside orientLeaf() is scaled by the ratio of petiole length to leaf size, so it has to read the size the leaf is being given.
        leaf_size_max.at(petiole_index).at(leaf) = leaf_sizes_new.at(leaf);

        const float compound_rotation = compoundLeafRotation(int(leaves_per_petiole), int(leaf), leaflet_offset_val);
        orientLeaf(objID_leaf_new, petiole_index, leaf, int(leaves_per_petiole), ind_from_tip, compound_rotation, petiole_tip_axis, leaf_rotations_new.at(leaf).roll, leaf_rotations_new.at(leaf).pitch,
                   leaf_rotations_new.at(leaf).yaw, true);

        context_ptr->translateObject(objID_leaf_new, leaf_bases_new.at(leaf));

        // The stalk as it was measured: from where it leaves the petiole to the blade it carries, rather than back along the blade's own line
        if (!leaf_stalk_bases_new.empty()) {
            try {
                placeLeafStalk(objID_leaf_new, petiole_index, leaf_stalk_bases_new.at(leaf), leaf_sizes_new.at(leaf));
            } catch (...) {
                // The leaf just built belongs to no phytomer yet, so a stalk refused here would leave it in the Context for good: a blade in the air beside the leaf the caller goes on to build
                // in its place. The leaves before it are already placed and stay; this one is as it was.
                context_ptr->deleteObject(objID_leaf_new);
                leaf_shape_state.erase(objID_leaf_new);
                throw;
            }
        }

        const std::string material_base_name = plantarchitecture_ptr->plant_instances.at(plantID).plant_name + "_" + parent_shoot_ptr->shoot_type_label + "_leaf";
        plantarchitecture_ptr->nameOrganMaterials(objID_leaf_new, material_base_name);
        plantarchitecture_ptr->setLeafRenderingDefaults(objID_leaf_new);

        if (context_ptr->doesObjectExist(leaf_objIDs.at(petiole_index).at(leaf))) {
            context_ptr->deleteObject(leaf_objIDs.at(petiole_index).at(leaf));
        }
        leaf_stalk_base_placed.erase(leaf_objIDs.at(petiole_index).at(leaf));
        leaf_shape_state.erase(leaf_objIDs.at(petiole_index).at(leaf));
        leaf_objIDs.at(petiole_index).at(leaf) = objID_leaf_new;
        leaf_bases.at(petiole_index).at(leaf) = leaf_bases_new.at(leaf);

        // A prescribed leaf keeps the prototype's rest shape rather than going on bending as it ages. Clearing the prototype index is what exempts it: deformLeafUnderSelfWeight() returns immediately for a leaf
        // with no cached rest geometry to deflect from.
        leaf_prototype_index.at(petiole_index).at(leaf) = -1;
        leaf_last_deformed_scale.at(petiole_index).at(leaf) = -1.f;
        leaf_pose_prescribed.at(petiole_index).at(leaf) = true;
        // The leaf has been replaced, so anything it was being steered toward no longer applies to it.
        if (petiole_index < leaf_angle_steering.size() && leaf < leaf_angle_steering.at(petiole_index).size()) {
            leaf_angle_steering.at(petiole_index).at(leaf) = LeafAngleSteering();
        }
    }

    // The new leaves were built with the first image, so the current one has to be applied to them again
    leaf_texture_stage = std::numeric_limits<uint>::max();
    updateLeafTextureStage();
}

void Phytomer::placeLeafStalk(uint objID_leaf, uint petiole_index, const helios::vec3 &stalk_base, float leaf_size) {
    // A stalk's vertices follow the blade lattice's in the leaf's mesh, ring by ring: the ring at the leaflet's base, the ring where the blade begins, and then the join that flattens onto the blade's
    // underside. Only the first two rings are moved, so the join - and with it how the stalk meets the blade - is exactly as it was built, and the mesh keeps the layout the rest of the plug-in reads.
    const uint ring_size = petioluleRadialSubdivisions();
    const uint stalk_count = petioluleVertexCount();
    std::vector<vec3> vertices = context_ptr->getPolymeshObjectVertices(objID_leaf);
    if (vertices.size() <= stalk_count) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafGeometry): Leaf object " + std::to_string(objID_leaf) + " carries no stalk to place: its prototype must be the generic leaf with build_petiolule set.");
    }
    const size_t first = vertices.size() - stalk_count;
    vec3 centre_base = make_vec3(0, 0, 0), centre_blade = make_vec3(0, 0, 0);
    for (uint k = 0; k < ring_size; k++) {
        centre_base = centre_base + vertices.at(first + k) / float(ring_size);
        centre_blade = centre_blade + vertices.at(first + ring_size + k) / float(ring_size);
    }
    vec3 leaf_axis = centre_blade - centre_base; // the blade's own line, which the stalk was built along
    const float inline_length = leaf_axis.magnitude();
    vec3 stalk_axis = centre_blade - stalk_base;
    const float stalk_length = stalk_axis.magnitude();
    if (!(inline_length > 0.f) || !std::isfinite(stalk_length) || !(stalk_length > 0.f)) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafGeometry): A leaf's stalk base is where its blade begins, so the stalk has no length.");
    }
    leaf_axis = leaf_axis / inline_length;
    stalk_axis = stalk_axis / stalk_length;
    // A stalk is free to leave the petiole where it was measured to, within what a stalk can be: no longer than the blade it carries, and reaching the blade from behind its base rather than from ahead
    // of it. Its thickness is not the caller's to give: it is the petiole's where it leaves it.
    if (stalk_length > leaf_size) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafGeometry): A leaf's stalk would be " + std::to_string(stalk_length) + " m long, longer than its blade (" + std::to_string(leaf_size) +
                             " m). Give a stalk base nearer where the blade begins.");
    }
    // A stalk may rise to its blade from beneath as well as run up to it from behind: a leaflet held just over its petiole, its blade running off across it, sits on a short stalk that meets the
    // blade square on or a little past it. Past placedStalkTurnMax() the stalk would run back along the blade, and the mitre where the two meet, which is cut halfway between their lines, would be
    // drawn out to a point.
    if (stalk_axis * leaf_axis <= std::cos(placedStalkTurnMax())) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafGeometry): A leaf's stalk base lies ahead of where its blade begins, so the stalk would run back along the blade: it would turn " +
                             std::to_string(rad2deg(acos_safe(stalk_axis * leaf_axis))) + " degrees to meet it, and a stalk turns at most " + std::to_string(rad2deg(placedStalkTurnMax())) +
                             ". A stalk reaches its blade from behind or beneath the blade's base.");
    }

    const std::vector<vec3> &path = petiole_vertices.at(petiole_index);
    float along = 0.f, nearest = std::numeric_limits<float>::max(), total = 0.f;
    for (size_t node = 0; node + 1 < path.size(); node++) {
        const vec3 segment = path.at(node + 1) - path.at(node);
        const float length = segment.magnitude();
        const float t = length > 0.f ? std::clamp(((stalk_base - path.at(node)) * segment) / (length * length), 0.f, 1.f) : 0.f;
        const float distance = (path.at(node) + t * segment - stalk_base).magnitude();
        if (distance < nearest) {
            nearest = distance;
            along = total + t * length;
        }
        total += length;
    }
    const float radius_base = std::min(PlantArchitecture::interpolateTube(petiole_radii.at(petiole_index), total > 0.f ? along / total : 1.f), placedStalkRadiusMax(leaf_size));
    const float radius_blade = (vertices.at(first + ring_size) - centre_blade).magnitude();

    // Each ring keeps the vertex it was built with nearest the blade's own side-to-side direction, so the tube does not twist between the petiole and the blade.
    vec3 across = vertices.at(first + ring_size) - centre_blade;
    across = across - (across * stalk_axis) * stalk_axis;
    if (across.magnitude() < 1e-9f) {
        across = cross(stalk_axis, leaf_axis);
    }
    across.normalize();
    const vec3 upward = cross(stalk_axis, across);
    // The ring where the blade begins is cut on the plane halfway between the stalk's line and the blade's, as a mitre, so the tube keeps its thickness through the bend into the join.
    vec3 mitre = stalk_axis + leaf_axis;
    mitre.normalize();
    for (uint k = 0; k < ring_size; k++) {
        const float theta = 2.f * PI_F * float(k) / float(ring_size);
        const vec3 spoke = cosf(theta) * across + sinf(theta) * upward;
        vertices.at(first + k) = stalk_base + radius_base * spoke;
        const vec3 rim = radius_blade * spoke;
        vertices.at(first + ring_size + k) = centre_blade + rim - ((rim * mitre) / (stalk_axis * mitre)) * stalk_axis;
    }
    context_ptr->setPolymeshObjectVertices(objID_leaf, vertices);
    leaf_stalk_base_placed[objID_leaf] = stalk_base;
}

void Phytomer::setLeafPrototypeScale(uint petiole_index, float leaf_prototype_scale) {
    if (leaf_objIDs.size() <= petiole_index) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer): Invalid petiole index for leaf prototype scale.");
    }
    if (leaf_prototype_scale < 0.f) {
        leaf_prototype_scale = 0;
    }

    float tip_ind = ceil(scast<float>(leaf_size_max.at(petiole_index).size() - 1) / 2.f);
    float scale_factor = leaf_prototype_scale / leaf_size_max.at(petiole_index).at(tip_ind);

    // Only the mature size changes here. How far through its expansion the leaf is - current_leaf_scale_factor
    // - is a separate quantity and must not move, or the invariant that a leaf's rendered size is
    // leaf_size_max * current_leaf_scale_factor is broken. See scaleLeafPrototypeScale() for what that cost.
    for (int leaf = 0; leaf < leaf_objIDs.at(petiole_index).size(); leaf++) {
        leaf_size_max.at(petiole_index).at(leaf) *= scale_factor;
        context_ptr->scaleObjectAboutPoint(leaf_objIDs.at(petiole_index).at(leaf), scale_factor * make_vec3(1, 1, 1), leaf_bases.at(petiole_index).at(leaf));
    }
}

void Phytomer::setLeafPrototypeScale(float leaf_prototype_scale) {
    for (uint petiole_index = 0; petiole_index < leaf_objIDs.size(); petiole_index++) {
        setLeafPrototypeScale(petiole_index, leaf_prototype_scale);
    }
}

void Phytomer::scaleLeafPrototypeScale(uint petiole_index, float scale_factor) {
    if (leaf_objIDs.size() <= petiole_index) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer): Invalid petiole index for leaf prototype scale.");
    }
    if (scale_factor < 0.f) {
        scale_factor = 0;
    }

    // Scale the mature leaf size and the geometry that follows from it, and leave the growth fraction alone.
    // current_leaf_scale_factor used to be divided by scale_factor here, which broke the invariant that a
    // leaf's rendered size is leaf_size_max * current_leaf_scale_factor: the geometry was scaled once but the
    // product was left unchanged, so the bookkeeping overstated every leaf by scale_factor. Everything that
    // reads that product was wrong by the same amount - writePlantStructureXML(), which then wrote a leaf
    // scale that no geometry ever had, and deformLeafUnderSelfWeight(), which bent the blade as though it
    // were longer than it is. Worse, dividing pushed the fraction toward one: a species calling this with 0.5
    // on a half-grown leaf drove the fraction to exactly one, and the clamp that used to sit at the end of
    // this function then marked the leaf fully grown at half its intended size, where it stayed for the rest
    // of the simulation.
    for (int leaf = 0; leaf < leaf_objIDs.at(petiole_index).size(); leaf++) {
        leaf_size_max.at(petiole_index).at(leaf) *= scale_factor;
        context_ptr->scaleObjectAboutPoint(leaf_objIDs.at(petiole_index).at(leaf), scale_factor * make_vec3(1, 1, 1), leaf_bases.at(petiole_index).at(leaf));
    }
}

void Phytomer::scaleLeafPrototypeScale(float scale_factor) {
    for (uint petiole_index = 0; petiole_index < leaf_objIDs.size(); petiole_index++) {
        scaleLeafPrototypeScale(petiole_index, scale_factor);
    }
}

void Phytomer::scaleLeafSizeMax(const float scale_factor) {
    if (scale_factor <= 0.f) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer::scaleLeafSizeMax): Scale factor must be positive, but " + std::to_string(scale_factor) + " was given.");
    }

    for (uint petiole_index = 0; petiole_index < leaf_size_max.size(); petiole_index++) {
        for (float &size: leaf_size_max.at(petiole_index)) {
            size *= scale_factor;
        }

        // The expanded fraction moves the other way so that the blade's present size is unchanged; only the size it is
        // growing toward moves. Mirrors scaleInternodeMaxLength() and scalePetioleMaxLength().
        if (petiole_index < current_leaf_scale_factor.size()) {
            current_leaf_scale_factor.at(petiole_index) = current_leaf_scale_factor.at(petiole_index) / scale_factor;

            // Lowering the target below the size the leaf already has would leave it more than fully expanded, which
            // no growth step can undo. The leaf is taken down to the new target instead, as the internode and petiole
            // are: the blade does move here, and only here. The fraction left above is exactly what makes that call
            // scale the blade by the right amount. The petiole is passed its own current fraction rather than going
            // through setLeafScaleFraction(), which would carry it to full length alongside the leaf.
            if (current_leaf_scale_factor.at(petiole_index) >= 1.f) {
                setPetioleAndLeafScaleFraction(petiole_index, current_petiole_scale_factor.at(petiole_index), 1.f);
            }
        }
    }
}

void Phytomer::matchOrganSizes(const Phytomer &source) {

    // Internode
    const float present_length = internode_length_max * current_internode_scale_factor;
    const float source_length = source.internode_length_max * source.current_internode_scale_factor;
    if (present_length > 0.f && source_length > 0.f) {
        internode_length_max = source.internode_length_max;
        if (std::fabs(present_length / source_length - 1.f) > 1e-5f) {
            // Expressed as a fraction of the new full length, the present length is what the geometry is scaled from
            current_internode_scale_factor = present_length / internode_length_max;
            setInternodeLengthScaleFraction(source.current_internode_scale_factor, true);
        }
        current_internode_scale_factor = source.current_internode_scale_factor;
    }

    // The petiole vectors are emptied when a phytomer loses its leaves (see removeLeaf())
    for (uint petiole = 0; petiole < std::min(petiole_length.size(), source.petiole_length.size()); petiole++) {

        // Leaves, about the point where they are attached
        const size_t source_leaf_count = source.leaf_objIDs.at(petiole).size();
        if (source_leaf_count > 0 && leaf_objIDs.at(petiole).size() != source_leaf_count) {
            setPetioleLeafCount(petiole, uint(source_leaf_count));
        }
        for (size_t leaf = 0; leaf < std::min(leaf_objIDs.at(petiole).size(), source_leaf_count); leaf++) {
            const float source_size = source.leaf_size_max.at(petiole).at(leaf);
            float &size = leaf_size_max.at(petiole).at(leaf);
            if (size > 0.f && source_size > 0.f && size != source_size) {
                context_ptr->scaleObjectAboutPoint(leaf_objIDs.at(petiole).at(leaf), source_size / size * make_vec3(1, 1, 1), leaf_bases.at(petiole).at(leaf));
                size = source_size;
            }
        }

        // Petiole, at the fraction of its full length that it has now
        const float source_radius_fraction = petioleRadiusFraction(source.current_petiole_scale_factor.at(petiole));
        const float radius_fraction = petioleRadiusFraction(current_petiole_scale_factor.at(petiole));
        if (petiole_radii.at(petiole).size() == source.petiole_radii.at(petiole).size()) {
            for (size_t node = 0; node < petiole_radii.at(petiole).size(); node++) {
                petiole_radii.at(petiole).at(node) = source.petiole_radii.at(petiole).at(node) / source_radius_fraction * radius_fraction;
            }
            petiole_taper.at(petiole) = source.petiole_taper.at(petiole);
        }
        const float target_length = source.petiole_length_max.at(petiole) * current_petiole_scale_factor.at(petiole);
        const float target_radius = source.petiole_radii.at(petiole).front() / source_radius_fraction * radius_fraction;
        if (target_length > 0.f && target_radius > 0.f) {
            scalePetioleGeometry(petiole, target_length, target_radius);
        }

        // How far each has grown toward its full size. On a shoot type whose leaves expand at a rate of their own, a petiole outlives its blade's expansion, so the two fractions are taken separately.
        setPetioleAndLeafScaleFraction(petiole, source.current_petiole_scale_factor.at(petiole), source.current_leaf_scale_factor.at(petiole));
    }
}

void Phytomer::scalePetioleGeometry(uint petiole_index, float target_length, float target_base_radius) {
    if (petiole_index >= petiole_length.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer::scalePetioleGeometry): Invalid petiole index " + std::to_string(petiole_index) + ".");
    }
    if (target_length <= 0.f || target_base_radius <= 0.f) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer::scalePetioleGeometry): Target length and radius must be positive.");
    }

    // Calculate scale factors from current to target dimensions
    float current_length = petiole_length.at(petiole_index);
    float current_base_radius = petiole_radii.at(petiole_index).at(0);

    // The caller is setting the petiole's length *now*, not the length it is growing toward, so the fully-elongated
    // length moves with it and the fraction the petiole has elongated to is left where it was. Leaving petiole_length_max
    // behind would have PlantArchitecture::advanceTime() measure the next growth step against the length the petiole had
    // before it was rescaled.
    auto rescaleFullyElongatedLength = [this, petiole_index](float new_length) {
        if (petiole_index >= petiole_length_max.size() || petiole_index >= current_petiole_scale_factor.size()) {
            return;
        }
        const float fraction = current_petiole_scale_factor.at(petiole_index);
        petiole_length_max.at(petiole_index) = (fraction > 0.f) ? new_length / fraction : new_length;
    };

    if (current_length <= 0.f || current_base_radius <= 0.f) {
        // Petiole wasn't properly initialized, just update the stored values
        petiole_length.at(petiole_index) = target_length;
        rescaleFullyElongatedLength(target_length);
        if (!petiole_radii.at(petiole_index).empty()) {
            petiole_radii.at(petiole_index).at(0) = target_base_radius;
        }
        return;
    }

    float length_scale = target_length / current_length;
    float radius_scale = target_base_radius / current_base_radius;

    // Get the petiole base position for scaling reference
    vec3 petiole_base = petiole_vertices.at(petiole_index).at(0);

    // Update stored vertices: scale positions relative to base
    for (size_t j = 0; j < petiole_vertices.at(petiole_index).size(); j++) {
        vec3 offset = petiole_vertices.at(petiole_index).at(j) - petiole_base;
        petiole_vertices.at(petiole_index).at(j) = petiole_base + offset * length_scale;
    }
    // The rest shape the petiole bends from scales with it, and the bend has to be recomputed for the new length and radii.
    if (petiole_index < petiole_rest_offsets.size()) {
        for (vec3 &offset: petiole_rest_offsets.at(petiole_index)) {
            offset = offset * length_scale;
        }
    }
    if (petiole_index < petiole_bend_state.size()) {
        petiole_bend_state.at(petiole_index) = make_vec3(-1, 0, 0);
    }

    // Update stored radii: scale by radius factor
    for (size_t j = 0; j < petiole_radii.at(petiole_index).size(); j++) {
        petiole_radii.at(petiole_index).at(j) *= radius_scale;
    }

    // Update scalar length
    petiole_length.at(petiole_index) = target_length;
    rescaleFullyElongatedLength(target_length);

    // Update the Context geometry in place if it exists. The tube keeps its object ID, its
    // primitive data and its material, so none of those need to be reapplied.
    if (context_ptr->doesObjectExist(petiole_objIDs.at(petiole_index))) {
        context_ptr->setTubeNodes(petiole_objIDs.at(petiole_index), petiole_vertices.at(petiole_index));
        context_ptr->setTubeRadii(petiole_objIDs.at(petiole_index), petiole_radii.at(petiole_index));
    }

    // Translate leaf bases to maintain their relative positions along the scaled petiole
    if (petiole_index < leaf_bases.size()) {
        for (size_t leaf = 0; leaf < leaf_bases.at(petiole_index).size(); leaf++) {
            vec3 offset = leaf_bases.at(petiole_index).at(leaf) - petiole_base;
            leaf_bases.at(petiole_index).at(leaf) = petiole_base + offset * length_scale;

            // Translate the actual leaf geometry in Context
            if (petiole_index < leaf_objIDs.size() && leaf < leaf_objIDs.at(petiole_index).size()) {
                vec3 translation = offset * length_scale - offset;
                context_ptr->translateObject(leaf_objIDs.at(petiole_index).at(leaf), translation);
            }
        }
    }

    // Translate floral buds to maintain their relative positions along the scaled petiole
    if (petiole_index < floral_buds.size()) {
        for (auto &fbud: floral_buds.at(petiole_index)) {
            vec3 offset = fbud.base_position - petiole_base;
            vec3 translation = offset * length_scale - offset;
            fbud.base_position = petiole_base + offset * length_scale;

            // Translate inflorescence bases
            for (size_t i = 0; i < fbud.inflorescence_bases.size(); i++) {
                fbud.inflorescence_bases.at(i) += translation;
            }

            // Translate the actual floral geometry in Context
            for (size_t i = 0; i < fbud.inflorescence_objIDs.size(); i++) {
                context_ptr->translateObject(fbud.inflorescence_objIDs.at(i), translation);
            }
            for (size_t i = 0; i < fbud.peduncle_objIDs.size(); i++) {
                context_ptr->translateObject(fbud.peduncle_objIDs.at(i), translation);
            }
        }
    }
}

void Phytomer::setPetioleLeafCount(uint petiole_index, uint leaf_count) {
    plantarchitecture_ptr->invalidateOrganIndex();
    if (petiole_index >= leaf_objIDs.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafCount): Petiole index of " + std::to_string(petiole_index) + " was given, but this phytomer has " + std::to_string(leaf_objIDs.size()) + " petioles.");
    }
    if (leaf_count == 0) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafCount): A petiole must carry at least one leaf.");
    }
    if (petiole_vertices.at(petiole_index).size() < 2) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafCount): Petiole " + std::to_string(petiole_index) + " has no centerline, so there is no axis to place its leaves along.");
    }
    if (leaf_count == leaf_objIDs.at(petiole_index).size()) {
        return;
    }
    rebuildPetioleLeaves(petiole_index, leaf_count);
}

void Phytomer::setPetioleShape(uint petiole_index, const helios::vec3 &outward_direction, float pitch_degrees, float curvature, float length) {
    if (petiole_index >= petiole_vertices.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleShape): Petiole index of " + std::to_string(petiole_index) + " was given, but this phytomer has " + std::to_string(petiole_vertices.size()) + " petioles.");
    }
    if (!std::isfinite(length) || length <= 0.f) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleShape): The petiole length must be greater than zero, but " + std::to_string(length) + " was given.");
    }
    if (!std::isfinite(pitch_degrees) || !std::isfinite(curvature)) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleShape): The pitch (" + std::to_string(pitch_degrees) + ") and curvature (" + std::to_string(curvature) + ") must both be finite.");
    }
    if (leaf_objIDs.at(petiole_index).empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleShape): Petiole " + std::to_string(petiole_index) + " carries no leaves, so there is nothing to rebuild on it.");
    }

    const vec3 internode_axis = getInternodeAxisVector(1.f);
    vec3 outward = outward_direction - (outward_direction * internode_axis) * internode_axis;
    if (outward.magnitude() < 1e-6f * std::fmax(1.f, outward_direction.magnitude())) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleShape): The outward direction is parallel to the internode axis, so it does not say which way the petiole leans.");
    }
    outward.normalize();

    // The axis the pitch is taken about, in the sense the constructor uses it: a positive rotation carries the internode axis toward the outward direction. Curvature turns the petiole about the same axis.
    vec3 rotation_axis = cross(internode_axis, outward);
    rotation_axis.normalize();
    if (rotatePointAboutLine(internode_axis, nullorigin, rotation_axis, 0.1f) * outward < 0.f) {
        rotation_axis = -1.f * rotation_axis;
    }
    vec3 petiole_axis = rotatePointAboutLine(internode_axis, nullorigin, rotation_axis, deg2rad(pitch_degrees));

    const uint segments = std::max(1u, phytomer_parameters.petiole.length_segments);
    const float segment_length = length / float(segments);
    const float base_radius = phytomer_parameters.petiole.radius.val();
    const float taper = petiole_index < petiole_taper.size() ? petiole_taper.at(petiole_index) : 0.f;

    std::vector<vec3> vertices(segments + 1);
    std::vector<float> radii(segments + 1);
    vertices.front() = parent_shoot_ptr->shoot_internode_vertices.at(shoot_index.x).back();
    radii.front() = base_radius;
    for (uint segment = 1; segment <= segments; segment++) {
        if (curvature != 0.f) {
            petiole_axis = rotatePointAboutLine(petiole_axis, nullorigin, rotation_axis, -deg2rad(curvature * segment_length));
        }
        vertices.at(segment) = vertices.at(segment - 1) + segment_length * petiole_axis;
        // A taper of one closes the tube to a point at the tip, which a prescribed petiole cannot have; its last node keeps a hundredth of the base radius.
        radii.at(segment) = base_radius * std::fmax(0.01f, 1.f - taper / float(segments) * float(segment));
    }

    setPetioleNodePositions(petiole_index, vertices, radii);
    // The record of how this petiole was generated, which setPetioleNodePositions() does not touch.
    petiole_pitch.at(petiole_index) = deg2rad(pitch_degrees);
    petiole_curvature.at(petiole_index) = curvature;
    petiole_rotation_axis.at(petiole_index) = rotation_axis;
    petiole_axis_initial.at(petiole_index) = rotatePointAboutLine(internode_axis, nullorigin, rotation_axis, deg2rad(pitch_degrees));

    rebuildPetioleLeaves(petiole_index, uint(leaf_objIDs.at(petiole_index).size()));
}

void Phytomer::setPetioleLeaflets(uint petiole_index, uint leaf_count, float leaflet_offset, float leaflet_scale, float prototype_scale, float intercalary_leaflet_scale) {
    if (petiole_index >= leaf_objIDs.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeaflets): Petiole index of " + std::to_string(petiole_index) + " was given, but this phytomer has " + std::to_string(leaf_objIDs.size()) + " petioles.");
    }
    if (leaf_count == 0) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeaflets): A petiole must carry at least one leaf.");
    }
    if (petiole_vertices.at(petiole_index).size() < 2) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeaflets): Petiole " + std::to_string(petiole_index) + " has no centerline, so there is no axis to place its leaves along.");
    }
    if (!std::isfinite(leaflet_offset) || leaflet_offset < 0.f) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeaflets): The leaflet offset must be zero or greater, but " + std::to_string(leaflet_offset) + " was given.");
    }
    if (!std::isfinite(leaflet_scale) || leaflet_scale <= 0.f || !std::isfinite(prototype_scale) || prototype_scale <= 0.f) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeaflets): The leaflet scale (" + std::to_string(leaflet_scale) + ") and prototype scale (" + std::to_string(prototype_scale) +
                             ") must both be greater than zero.");
    }
    if (clampOffset(int(leaf_count), leaflet_offset) != leaflet_offset) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeaflets): A leaflet offset of " + std::to_string(leaflet_offset) + " would place the outermost of " + std::to_string(leaf_count) +
                             " leaflets beyond the base of the petiole. The most this count allows is " + std::to_string(clampOffset(int(leaf_count), leaflet_offset)) + ".");
    }

    if (std::isnan(intercalary_leaflet_scale)) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeaflets): The intercalary leaflet scale must be a number; give a negative value to keep the phytomer's own.");
    }

    phytomer_parameters.leaf.leaflet_offset = leaflet_offset;
    phytomer_parameters.leaf.leaflet_scale = leaflet_scale;
    phytomer_parameters.leaf.prototype_scale = prototype_scale;
    if (intercalary_leaflet_scale >= 0.f) {
        phytomer_parameters.leaf.intercalary_leaflet_scale = intercalary_leaflet_scale;
    }
    rebuildPetioleLeaves(petiole_index, leaf_count);
}

void Phytomer::setPetioleLeafletAngles(uint petiole_index, float pitch_degrees, float yaw_degrees, float roll_degrees) {
    if (petiole_index >= leaf_objIDs.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafletAngles): Petiole index of " + std::to_string(petiole_index) + " was given, but this phytomer has " + std::to_string(leaf_objIDs.size()) + " petioles.");
    }
    if (!std::isfinite(pitch_degrees) || !std::isfinite(yaw_degrees) || !std::isfinite(roll_degrees)) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafletAngles): The pitch (" + std::to_string(pitch_degrees) + "), yaw (" + std::to_string(yaw_degrees) + ") and roll (" + std::to_string(roll_degrees) +
                             ") must all be finite.");
    }
    if (leaf_objIDs.at(petiole_index).empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafletAngles): Petiole " + std::to_string(petiole_index) + " carries no leaves, so there is nothing to turn.");
    }
    phytomer_parameters.leaf.pitch = pitch_degrees;
    phytomer_parameters.leaf.yaw = yaw_degrees;
    phytomer_parameters.leaf.roll = roll_degrees;
    rebuildPetioleLeaves(petiole_index, uint(leaf_objIDs.at(petiole_index).size()));
}

void Phytomer::setPetioleLeafShape(uint petiole_index, float aspect_ratio, float longitudinal_curvature, float lateral_curvature, float midrib_fold_fraction) {
    if (petiole_index >= leaf_objIDs.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafShape): Petiole index of " + std::to_string(petiole_index) + " was given, but this phytomer has " + std::to_string(leaf_objIDs.size()) + " petioles.");
    }
    if (!std::isfinite(aspect_ratio) || aspect_ratio <= 0.f) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafShape): The aspect ratio must be greater than zero, but " + std::to_string(aspect_ratio) + " was given.");
    }
    if (!std::isfinite(longitudinal_curvature) || !std::isfinite(lateral_curvature)) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafShape): The longitudinal (" + std::to_string(longitudinal_curvature) + ") and lateral (" + std::to_string(lateral_curvature) +
                             ") curvatures must both be finite.");
    }
    if (!std::isfinite(midrib_fold_fraction) || midrib_fold_fraction < -1.f || midrib_fold_fraction > 1.f) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafShape): The midrib fold fraction must be between -1 (halves folded down) and 1 (folded up), but " + std::to_string(midrib_fold_fraction) +
                             " was given.");
    }
    if (leaf_objIDs.at(petiole_index).empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafShape): Petiole " + std::to_string(petiole_index) + " carries no leaves, so there is nothing to reshape.");
    }
    // Every leaf is checked before any is changed, so that a shape one of them cannot take - such as a width at which a swept blade would fold its inner edge over - leaves the phytomer's values and all of
    // its leaves as they were
    std::vector<LeafShapeValues> shapes;
    for (uint leaf = 0; leaf < leaf_objIDs.at(petiole_index).size(); leaf++) {
        LeafShapeValues shape = getLeafShape(petiole_index, leaf);
        if (hasLeafMidrib(petiole_index, leaf) && shape.longitudinal_curvature != longitudinal_curvature) {
            helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafShape): The blade of leaf object " + std::to_string(leaf_objIDs.at(petiole_index).at(leaf)) +
                                 " is laid along a prescribed midrib, which takes the place of its longitudinal curvature, so the curvature cannot be changed. Call clearLeafMidrib() first.");
        }
        shape.aspect_ratio = aspect_ratio;
        shape.longitudinal_curvature = longitudinal_curvature;
        shape.lateral_curvature = lateral_curvature;
        shape.midrib_fold_fraction = midrib_fold_fraction;
        static_cast<void>(buildLeafBladeLattice(shape));
        shapes.push_back(shape);
    }
    LeafPrototype &prototype = phytomer_parameters.leaf.prototype;
    prototype.leaf_aspect_ratio = aspect_ratio;
    prototype.longitudinal_curvature = longitudinal_curvature;
    prototype.lateral_curvature = lateral_curvature;
    prototype.midrib_fold_fraction = midrib_fold_fraction;
    // Reshaped in place rather than rebuilt: rebuilding gave every leaf a new object, which discarded its object data (the nitrogen model's state among it) along with its ID.
    for (uint leaf = 0; leaf < shapes.size(); leaf++) {
        reshapeLeaf(petiole_index, leaf, shapes.at(leaf));
    }
}

void Phytomer::setPetioleLeafRoll(uint petiole_index, float roll_fraction) {
    if (petiole_index >= leaf_objIDs.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafRoll): Petiole index of " + std::to_string(petiole_index) + " was given, but this phytomer has " + std::to_string(leaf_objIDs.size()) + " petioles.");
    }
    if (!std::isfinite(roll_fraction) || roll_fraction < 0.f || roll_fraction > 1.f) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafRoll): The roll fraction must be between 0 (flat) and 1 (rolled into a closed tube), but " + std::to_string(roll_fraction) + " was given.");
    }
    if (leaf_objIDs.at(petiole_index).empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafRoll): Petiole " + std::to_string(petiole_index) + " carries no leaves, so there is nothing to roll.");
    }
    phytomer_parameters.leaf.prototype.roll_fraction = roll_fraction;
    for (uint leaf = 0; leaf < leaf_objIDs.at(petiole_index).size(); leaf++) {
        LeafShapeValues shape = getLeafShape(petiole_index, leaf);
        shape.roll_fraction = roll_fraction;
        reshapeLeaf(petiole_index, leaf, shape);
    }
}

void Phytomer::setPetioleLeafSweep(uint petiole_index, float sweep_curvature) {
    if (petiole_index >= leaf_objIDs.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafSweep): Petiole index of " + std::to_string(petiole_index) + " was given, but this phytomer has " + std::to_string(leaf_objIDs.size()) + " petioles.");
    }
    if (!std::isfinite(sweep_curvature)) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafSweep): The sweep curvature must be a finite angle in radians, but " + std::to_string(sweep_curvature) + " was given.");
    }
    if (leaf_objIDs.at(petiole_index).empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafSweep): Petiole " + std::to_string(petiole_index) + " carries no leaves, so there is nothing to sweep.");
    }
    // Every leaf is checked before any is changed, so that a sweep one of them cannot take leaves the phytomer's value and all of its leaves as they were
    std::vector<LeafShapeValues> shapes;
    for (uint leaf = 0; leaf < leaf_objIDs.at(petiole_index).size(); leaf++) {
        LeafShapeValues shape = getLeafShape(petiole_index, leaf);
        if (hasLeafMidrib(petiole_index, leaf) && shape.sweep_curvature != sweep_curvature) {
            helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafSweep): The blade of leaf object " + std::to_string(leaf_objIDs.at(petiole_index).at(leaf)) +
                                 " is laid along a prescribed midrib, which takes the place of its sweep, so the sweep cannot be changed. Call clearLeafMidrib() first.");
        }
        shape.sweep_curvature = sweep_curvature;
        // Raises the lattice builder's error for a sweep the blade cannot take, such as one that would fold its inner edge over
        static_cast<void>(buildLeafBladeLattice(shape));
        shapes.push_back(shape);
    }
    phytomer_parameters.leaf.prototype.sweep_curvature = sweep_curvature;
    for (uint leaf = 0; leaf < shapes.size(); leaf++) {
        reshapeLeaf(petiole_index, leaf, shapes.at(leaf));
    }
}

void Phytomer::recordBuiltLeafShape(uint objID_leaf) {
    if (last_built_leaf_shape_valid) {
        LeafShapeState state;
        state.shape = last_built_leaf_shape;
        // The leaf has not been placed yet, so its matrix is the translation from its lattice frame to its own (see PlantArchitecture::recordLeafPrototypeRestGeometry()).
        float transform[16];
        context_ptr->getObjectTransformationMatrix(objID_leaf, transform);
        state.lattice_frame_offset = make_vec3(transform[3], transform[7], transform[11]);
        leaf_shape_state[objID_leaf] = state;
    }
}

vec3 Phytomer::leafLatticeFrameOffset(uint petiole_index, uint leaf_index) const {
    if (petiole_index >= leaf_objIDs.size() || leaf_index >= leaf_objIDs.at(petiole_index).size()) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer::leafLatticeFrameOffset): Leaf " + std::to_string(leaf_index) + " of petiole " + std::to_string(petiole_index) + " does not exist on this phytomer.");
    }
    const uint objID_leaf = leaf_objIDs.at(petiole_index).at(leaf_index);
    const auto state = leaf_shape_state.find(objID_leaf);
    if (state != leaf_shape_state.end()) {
        return state->second.lattice_frame_offset;
    }
    if (petiole_index < leaf_prototype_index.size() && leaf_index < leaf_prototype_index.at(petiole_index).size()) {
        const int prototype = leaf_prototype_index.at(petiole_index).at(leaf_index);
        if (prototype >= 0) {
            const PlantArchitecture::LeafPrototypeCacheKey cache_key = PlantArchitecture::leafPrototypeCacheKey(phytomer_parameters.leaf.prototype, uint(leaf_prototype_index.at(petiole_index).size()));
            const auto cache = plantarchitecture_ptr->unique_leaf_prototype_rest_geometry.find(cache_key);
            if (cache != plantarchitecture_ptr->unique_leaf_prototype_rest_geometry.end() && cache->second.size() > uint(prototype) && cache->second.at(prototype).size() > leaf_index &&
                cache->second.at(prototype).at(leaf_index).has_shape) {
                return cache->second.at(prototype).at(leaf_index).lattice_frame_offset;
            }
        }
    }
    helios_runtime_error("ERROR (PlantArchitecture::Phytomer::leafLatticeFrameOffset): The blade of leaf object " + std::to_string(objID_leaf) + " was not recorded, so its frame is not known.");
    return {};
}

LeafShapeValues Phytomer::getLeafShape(uint petiole_index, uint leaf_index) const {
    if (petiole_index >= leaf_objIDs.size() || leaf_index >= leaf_objIDs.at(petiole_index).size()) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer::getLeafShape): Leaf " + std::to_string(leaf_index) + " of petiole " + std::to_string(petiole_index) + " does not exist on this phytomer.");
    }
    const uint objID_leaf = leaf_objIDs.at(petiole_index).at(leaf_index);
    const auto state = leaf_shape_state.find(objID_leaf);
    if (state != leaf_shape_state.end()) {
        return state->second.shape;
    }
    // Otherwise the leaf is still a plain copy of a cached prototype, whose shape was recorded when the prototype was built.
    if (petiole_index < leaf_prototype_index.size() && leaf_index < leaf_prototype_index.at(petiole_index).size()) {
        const int prototype = leaf_prototype_index.at(petiole_index).at(leaf_index);
        if (prototype >= 0) {
            const PlantArchitecture::LeafPrototypeCacheKey cache_key = PlantArchitecture::leafPrototypeCacheKey(phytomer_parameters.leaf.prototype, uint(leaf_prototype_index.at(petiole_index).size()));
            const auto cache = plantarchitecture_ptr->unique_leaf_prototype_rest_geometry.find(cache_key);
            if (cache != plantarchitecture_ptr->unique_leaf_prototype_rest_geometry.end() && cache->second.size() > uint(prototype) && cache->second.at(prototype).size() > leaf_index &&
                cache->second.at(prototype).at(leaf_index).has_shape) {
                return cache->second.at(prototype).at(leaf_index).shape;
            }
        }
    }
    helios_runtime_error("ERROR (PlantArchitecture::Phytomer::getLeafShape): The blade shape of leaf object " + std::to_string(objID_leaf) +
                         " was not recorded, so it cannot be reshaped. Only leaves built by the generic leaf prototype (GenericLeafPrototype) can be reshaped; a leaf loaded from an OBJ model or built by a custom "
                         "prototype function cannot.");
    return {};
}

uint Phytomer::reshapedLeafSubdivisionsY(uint petiole_index, uint leaf_index, const LeafShapeValues &shape_requested, const char *caller) const {
    const LeafShapeValues current = getLeafShape(petiole_index, leaf_index);
    const uint objID_leaf = leaf_objIDs.at(petiole_index).at(leaf_index);
    if (!context_ptr->doesObjectExist(objID_leaf)) {
        helios_runtime_error("ERROR (" + std::string(caller) + "): Leaf object " + std::to_string(objID_leaf) + " no longer exists in the Context, so it cannot be reshaped.");
    }
    if (shape_requested.subdivisions_x != current.subdivisions_x || !(shape_requested.lattice_offset == current.lattice_offset)) {
        helios_runtime_error("ERROR (" + std::string(caller) + "): The new shape of leaf object " + std::to_string(objID_leaf) +
                             " has a different number of subdivisions along the blade or a different lattice offset from the leaf's own. Start from Phytomer::getLeafShape() and change only the shape terms.");
    }

    // A roll needs enough cells across the blade to form its arc. Each cell is held to turning through at most pi/16, which keeps the chords' projected area within a fraction of a percent of the arc's.
    const uint cells_for_roll = 2 * uint(std::ceil(16.f * shape_requested.roll_fraction));
    uint subdivisions_y = std::max({current.subdivisions_y, shape_requested.subdivisions_y, cells_for_roll});
    if (subdivisions_y % 2 != 0) {
        subdivisions_y++;
    }
    return subdivisions_y;
}

bool Phytomer::canReshapeLeafInPlace(uint petiole_index, uint leaf_index, const LeafShapeValues &shape) const {
    return reshapedLeafSubdivisionsY(petiole_index, leaf_index, shape, "PlantArchitecture::Phytomer::canReshapeLeafInPlace") == getLeafShape(petiole_index, leaf_index).subdivisions_y;
}

void Phytomer::reshapeLeaf(uint petiole_index, uint leaf_index, const LeafShapeValues &shape_requested) {
    const LeafShapeValues current = getLeafShape(petiole_index, leaf_index);
    const uint objID_leaf = leaf_objIDs.at(petiole_index).at(leaf_index);

    // A blade laid along a prescribed midrib takes its new cross-section along that midrib. Its stations are laid out in the proportions of the rest midrib's segments, which the longitudinal curvature sets,
    // so that cannot change under it. The midrib takes the place of the blade's sweep in the same way, so a new sweep would change nothing but the record of it.
    const bool has_midrib = hasLeafMidrib(petiole_index, leaf_index);
    if (has_midrib &&
        (shape_requested.longitudinal_curvature != current.longitudinal_curvature || shape_requested.longitudinal_curvature_exponent != current.longitudinal_curvature_exponent || shape_requested.sweep_curvature != current.sweep_curvature)) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer::reshapeLeaf): The blade of leaf object " + std::to_string(objID_leaf) +
                             " is laid along a prescribed midrib, which takes the place of its longitudinal curvature and its sweep, so neither can be changed. Call clearLeafMidrib() first, or keep the "
                             "longitudinal_curvature, longitudinal_curvature_exponent and sweep_curvature the leaf has.");
    }

    LeafShapeValues shape = shape_requested;
    shape.subdivisions_y = reshapedLeafSubdivisionsY(petiole_index, leaf_index, shape_requested, "PlantArchitecture::Phytomer::reshapeLeaf");

    const uint Nx = current.subdivisions_x;
    const size_t lattice_count_old = size_t(Nx + 1) * size_t(current.subdivisions_y + 1);
    const size_t lattice_count_new = size_t(Nx + 1) * size_t(shape.subdivisions_y + 1);
    const std::vector<vec3> vertices_old = context_ptr->getPolymeshObjectVertices(objID_leaf);
    if (context_ptr->getPolymeshObjectFaceCount(objID_leaf) == 0 || vertices_old.size() < lattice_count_old) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer::reshapeLeaf): Leaf object " + std::to_string(objID_leaf) + " does not carry the " + std::to_string(Nx) + " x " + std::to_string(current.subdivisions_y) +
                             " blade lattice it was built with, so it cannot be reshaped.");
    }
    const size_t appended_count = vertices_old.size() - lattice_count_old;
    if (appended_count != 0 && appended_count != petioluleVertexCount()) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer::reshapeLeaf): Leaf object " + std::to_string(objID_leaf) + " has " + std::to_string(appended_count) +
                             " vertices beyond its blade lattice, which is neither none nor a petiolule, so it cannot be reshaped.");
    }

    // The lattice is built in the leaf's own frame, which is the frame of the prototype it was built from, and carried into the canopy by the leaf's transformation matrix.
    float transform[16];
    context_ptr->getObjectTransformationMatrix(objID_leaf, transform);
    auto toGlobal = [&transform](const vec3 &p) {
        return make_vec3(transform[0] * p.x + transform[1] * p.y + transform[2] * p.z + transform[3], transform[4] * p.x + transform[5] * p.y + transform[6] * p.z + transform[7],
                         transform[8] * p.x + transform[9] * p.y + transform[10] * p.z + transform[11]);
    };

    // A leaf that droops is deflected from its rest shape, so the new rest shape takes the place of the old one and the deflection is applied to it. It droops if its shape was already recorded as drooping,
    // or if it is a copy of a cached prototype that has a rest shape to droop from.
    bool deformable = false;
    std::vector<vec3> rest_appended_vertices;
    const auto state_existing = leaf_shape_state.find(objID_leaf);
    if (state_existing != leaf_shape_state.end()) {
        if (state_existing->second.deformable) {
            deformable = true;
            rest_appended_vertices = state_existing->second.rest_appended_vertices;
        }
    } else if (leaf_flexibility > 0.f && leaf_prototype_index.at(petiole_index).at(leaf_index) >= 0) {
        const PlantArchitecture::LeafPrototypeCacheKey cache_key = PlantArchitecture::leafPrototypeCacheKey(phytomer_parameters.leaf.prototype, uint(leaf_prototype_index.at(petiole_index).size()));
        const auto cache = plantarchitecture_ptr->unique_leaf_prototype_rest_geometry.find(cache_key);
        const int prototype = leaf_prototype_index.at(petiole_index).at(leaf_index);
        if (cache != plantarchitecture_ptr->unique_leaf_prototype_rest_geometry.end() && cache->second.size() > uint(prototype) && cache->second.at(prototype).size() > leaf_index &&
            !cache->second.at(prototype).at(leaf_index).vertices.empty()) {
            deformable = true;
            rest_appended_vertices = cache->second.at(prototype).at(leaf_index).appended_vertices;
        }
    }

    // buildLeafBladeLattice() builds about the blade's own origin, but the leaf object's frame has its origin elsewhere (see PlantArchitecture::LeafRestGeometry::lattice_frame_offset), so the lattice is moved into
    // that frame before the leaf's matrix carries it into the canopy. Without this a reshaped leaf was displaced by the offset scaled to the leaf's size, even when reshaped to the shape it already had.
    const vec3 lattice_frame_offset = leafLatticeFrameOffset(petiole_index, leaf_index);
    std::vector<vec3> lattice = buildLeafBladeLattice(shape);
    for (vec3 &vertex: lattice) {
        vertex = vertex - lattice_frame_offset;
    }
    std::vector<vec3> vertices_new;
    vertices_new.reserve(lattice_count_new + appended_count);
    for (const vec3 &vertex: lattice) {
        vertices_new.push_back(toGlobal(vertex));
    }
    // The petiolule does not change shape; a drooping leaf's is placed again below along with its blade.
    vertices_new.insert(vertices_new.end(), vertices_old.begin() + long(lattice_count_old), vertices_old.end());

    if (shape.subdivisions_y == current.subdivisions_y) {
        // The lattice keeps its topology, so only its vertices move and every primitive, with its data, is kept.
        context_ptr->setPolymeshObjectVertices(objID_leaf, vertices_new);
    } else {
        // Too few cells across the blade for the new shape: the blade is re-meshed inside the leaf's object, keeping the object and its data.
        const uint Ny_old = current.subdivisions_y;
        const uint Ny_new = shape.subdivisions_y;
        const std::vector<uint> members = context_ptr->getObjectPrimitiveUUIDs(objID_leaf);
        const std::vector<uint> petiolule_UUIDs = context_ptr->filterPrimitivesByData(members, "object_label", "petiolule");
        const std::set<uint> petiolule_set(petiolule_UUIDs.begin(), petiolule_UUIDs.end());
        std::vector<uint> blade_UUIDs_old;
        for (const uint UUID: members) {
            if (petiolule_set.find(UUID) == petiolule_set.end()) {
                blade_UUIDs_old.push_back(UUID);
            }
        }
        if (blade_UUIDs_old.empty()) {
            helios_runtime_error("ERROR (PlantArchitecture::Phytomer::reshapeLeaf): Leaf object " + std::to_string(objID_leaf) + " has no blade primitives to re-mesh.");
        }

        // The petiolule's faces are kept, renumbered past the larger lattice.
        const std::vector<int3> faces_old = context_ptr->getPolymeshObjectFaces(objID_leaf);
        const std::vector<vec2> vertex_uv_old = context_ptr->getPolymeshObjectVertexUV(objID_leaf);
        std::vector<int3> faces_new;
        std::vector<uint> face_UUIDs_new;
        const int index_shift = int(lattice_count_new) - int(lattice_count_old);
        for (size_t face = 0; face < faces_old.size(); face++) {
            const uint UUID = context_ptr->getPolymeshObjectPrimitiveUUIDForFace(objID_leaf, face);
            if (petiolule_set.find(UUID) == petiolule_set.end()) {
                continue;
            }
            const int3 &f = faces_old.at(face);
            if (f.x < int(lattice_count_old) || f.y < int(lattice_count_old) || f.z < int(lattice_count_old)) {
                helios_runtime_error("ERROR (PlantArchitecture::Phytomer::reshapeLeaf): A petiolule face of leaf object " + std::to_string(objID_leaf) + " shares vertices with the blade lattice, so the blade cannot be re-meshed.");
            }
            faces_new.push_back(make_int3(f.x + index_shift, f.y + index_shift, f.z + index_shift));
            face_UUIDs_new.push_back(UUID);
        }

        // Each new facet takes the primitive data of the old facet whose texture cell contains it, the same correspondence the texture itself has.
        auto cellOf = [](const std::vector<vec2> &uv, uint cells_u, uint cells_v) {
            const vec2 centroid = (uv.at(0) + uv.at(1) + uv.at(2)) / 3.f;
            const int i = std::clamp(int(std::floor(centroid.x * float(cells_u))), 0, int(cells_u) - 1);
            const int j = std::clamp(int(std::floor(centroid.y * float(cells_v))), 0, int(cells_v) - 1);
            return std::make_pair(i, j);
        };
        std::map<std::pair<int, int>, uint> old_facet_in_cell;
        for (const uint UUID: blade_UUIDs_old) {
            old_facet_in_cell.emplace(cellOf(context_ptr->getPrimitiveTextureUV(UUID), Nx, Ny_old), UUID);
        }
        const std::string texture_file = context_ptr->getPrimitiveTextureFile(blade_UUIDs_old.front());
        if (texture_file.empty()) {
            helios_runtime_error("ERROR (PlantArchitecture::Phytomer::reshapeLeaf): The blade of leaf object " + std::to_string(objID_leaf) + " has no texture, which a generic leaf blade always has, so it cannot be re-meshed.");
        }
        const std::string material_label = context_ptr->getPrimitiveMaterialLabel(blade_UUIDs_old.front());

        const float du = 1.f / float(Nx);
        const float dv = 1.f / float(Ny_new);
        auto latticeIndex = [Nx](uint i, uint j) { return int(j * (Nx + 1) + i); };
        std::vector<uint> blade_UUIDs_new;
        std::vector<uint> data_sources;
        auto addFacet = [&](uint i0, uint j0, uint i1, uint j1, uint i2, uint j2) {
            const std::vector<vec2> uv = {make_vec2(float(i0) * du, float(j0) * dv), make_vec2(float(i1) * du, float(j1) * dv), make_vec2(float(i2) * du, float(j2) * dv)};
            const int a = latticeIndex(i0, j0);
            const int b = latticeIndex(i1, j1);
            const int c = latticeIndex(i2, j2);
            const uint UUID = context_ptr->addTriangle(vertices_new.at(a), vertices_new.at(b), vertices_new.at(c), texture_file.c_str(), uv.at(0), uv.at(1), uv.at(2));
            if (context_ptr->getPrimitiveArea(UUID) <= 0.f) {
                // Wholly on transparent texels, as when the blade was first built.
                context_ptr->deletePrimitive(UUID);
                return;
            }
            const std::pair<int, int> cell = cellOf(uv, Nx, Ny_old);
            auto source = old_facet_in_cell.find(cell);
            uint source_UUID = blade_UUIDs_old.front();
            if (source != old_facet_in_cell.end()) {
                source_UUID = source->second;
            } else {
                // The old cell had no facet left, so the nearest old facet across the blade at the same station is used.
                int best_distance = std::numeric_limits<int>::max();
                for (const auto &[old_cell, old_UUID]: old_facet_in_cell) {
                    const int distance = std::abs(old_cell.first - cell.first) * int(Ny_old + 1) + std::abs(old_cell.second - cell.second);
                    if (distance < best_distance) {
                        best_distance = distance;
                        source_UUID = old_UUID;
                    }
                }
            }
            blade_UUIDs_new.push_back(UUID);
            data_sources.push_back(source_UUID);
            faces_new.push_back(make_int3(a, b, c));
            face_UUIDs_new.push_back(UUID);
        };
        for (uint j = 0; j < Ny_new; j++) {
            for (uint i = 0; i < Nx; i++) {
                addFacet(i, j, i + 1, j, i + 1, j + 1);
                addFacet(i, j, i + 1, j + 1, i, j + 1);
            }
        }
        if (blade_UUIDs_new.empty()) {
            helios_runtime_error("ERROR (PlantArchitecture::Phytomer::reshapeLeaf): Re-meshing leaf object " + std::to_string(objID_leaf) + " left no visible facets, so its texture " + texture_file + " is entirely transparent.");
        }

        context_ptr->replacePolymeshObjectPrimitives(objID_leaf, blade_UUIDs_old, blade_UUIDs_new, data_sources);
        context_ptr->assignMaterialToPrimitive(blade_UUIDs_new, material_label);

        std::vector<vec2> vertex_uv_new;
        if (!vertex_uv_old.empty()) {
            vertex_uv_new.reserve(vertices_new.size());
            for (uint j = 0; j <= Ny_new; j++) {
                for (uint i = 0; i <= Nx; i++) {
                    vertex_uv_new.push_back(make_vec2(float(i) * du, float(j) * dv));
                }
            }
            vertex_uv_new.insert(vertex_uv_new.end(), vertex_uv_old.begin() + long(lattice_count_old), vertex_uv_old.end());
        }
        context_ptr->setPolymeshObjectTopology(objID_leaf, vertices_new, faces_new, face_UUIDs_new, {}, vertex_uv_new, helios::NORMAL_SOURCE_NONE);
    }

    LeafShapeState &state = leaf_shape_state[objID_leaf];
    state.shape = shape;
    state.reshaped = true;
    state.lattice_frame_offset = lattice_frame_offset;
    state.deformable = deformable;
    if (has_midrib) {
        // The petiolule's rest shape and the midrib are the leaf's own and are kept; the blade is laid along the midrib again from its new rest shape
        state.rest_vertices = lattice;
        layLeafAlongRecordedMidrib(petiole_index, leaf_index);
    } else if (deformable) {
        state.rest_vertices = lattice;
        state.rest_appended_vertices = rest_appended_vertices;
        leaf_last_deformed_scale.at(petiole_index).at(leaf_index) = -1.f;
        deformLeafUnderSelfWeight(petiole_index, leaf_index);
    } else {
        state.rest_vertices.clear();
        state.rest_appended_vertices.clear();
    }

    context_ptr->computePolymeshObjectVertexNormals(objID_leaf, 180.f);
    plantarchitecture_ptr->invalidateOrganIndex();
}

namespace {

    //! A leaf object's transformation from its own frame to world coordinates, with the inverse of its linear part
    /**
     * A leaf is only ever scaled uniformly, rotated and translated, so its transformation is a similarity with a positive determinant, and directions and right-handed angles keep their sense through it.
     */
    struct LeafObjectFrame {
        float matrix[16];
        float inverse_linear[9];

        LeafObjectFrame(helios::Context *context_ptr, uint objID_leaf, const char *caller) {
            context_ptr->getObjectTransformationMatrix(objID_leaf, matrix);
            const vec3 column_x = make_vec3(matrix[0], matrix[4], matrix[8]);
            const vec3 column_y = make_vec3(matrix[1], matrix[5], matrix[9]);
            const vec3 column_z = make_vec3(matrix[2], matrix[6], matrix[10]);
            const float determinant = column_x * cross(column_y, column_z);
            if (!(determinant > 0.f)) {
                helios_runtime_error(std::string("ERROR (") + caller + "): The transformation of leaf object " + std::to_string(objID_leaf) +
                                     " is singular or mirrored, so its blade cannot be laid along a midrib.");
            }
            // Rows of the inverse are the cross products of the columns over the determinant
            const vec3 row_x = cross(column_y, column_z) / determinant;
            const vec3 row_y = cross(column_z, column_x) / determinant;
            const vec3 row_z = cross(column_x, column_y) / determinant;
            const vec3 rows[3] = {row_x, row_y, row_z};
            for (int r = 0; r < 3; r++) {
                inverse_linear[r * 3] = rows[r].x;
                inverse_linear[r * 3 + 1] = rows[r].y;
                inverse_linear[r * 3 + 2] = rows[r].z;
            }
        }

        [[nodiscard]] vec3 toWorld(const vec3 &p) const {
            return make_vec3(matrix[0] * p.x + matrix[1] * p.y + matrix[2] * p.z + matrix[3], matrix[4] * p.x + matrix[5] * p.y + matrix[6] * p.z + matrix[7],
                             matrix[8] * p.x + matrix[9] * p.y + matrix[10] * p.z + matrix[11]);
        }

        [[nodiscard]] vec3 directionToWorld(const vec3 &d) const {
            return make_vec3(matrix[0] * d.x + matrix[1] * d.y + matrix[2] * d.z, matrix[4] * d.x + matrix[5] * d.y + matrix[6] * d.z, matrix[8] * d.x + matrix[9] * d.y + matrix[10] * d.z);
        }

        [[nodiscard]] vec3 directionToLocal(const vec3 &d) const {
            return make_vec3(inverse_linear[0] * d.x + inverse_linear[1] * d.y + inverse_linear[2] * d.z, inverse_linear[3] * d.x + inverse_linear[4] * d.y + inverse_linear[5] * d.z,
                             inverse_linear[6] * d.x + inverse_linear[7] * d.y + inverse_linear[8] * d.z);
        }

        [[nodiscard]] vec3 toLocal(const vec3 &p) const {
            return directionToLocal(p - make_vec3(matrix[3], matrix[7], matrix[11]));
        }
    };

} // namespace

std::vector<vec3> Phytomer::leafRestLatticeLocal(uint petiole_index, uint leaf_index, const char *caller, size_t &appended_count) const {
    if (petiole_index >= leaf_objIDs.size() || leaf_index >= leaf_objIDs.at(petiole_index).size()) {
        helios_runtime_error(std::string("ERROR (") + caller + "): Leaf " + std::to_string(leaf_index) + " of petiole " + std::to_string(petiole_index) + " does not exist on this phytomer.");
    }
    const uint objID_leaf = leaf_objIDs.at(petiole_index).at(leaf_index);
    const LeafShapeValues shape = getLeafShape(petiole_index, leaf_index);
    if (!context_ptr->doesObjectExist(objID_leaf)) {
        helios_runtime_error(std::string("ERROR (") + caller + "): Leaf object " + std::to_string(objID_leaf) + " no longer exists in the Context.");
    }
    const size_t lattice_count = size_t(shape.subdivisions_x + 1) * size_t(shape.subdivisions_y + 1);
    const size_t vertex_count = context_ptr->getPolymeshObjectVertices(objID_leaf).size();
    if (vertex_count < lattice_count || (vertex_count - lattice_count != 0 && vertex_count - lattice_count != petioluleVertexCount())) {
        helios_runtime_error(std::string("ERROR (") + caller + "): Leaf object " + std::to_string(objID_leaf) + " does not carry the " + std::to_string(shape.subdivisions_x) + " x " +
                             std::to_string(shape.subdivisions_y) + " blade lattice it was built with.");
    }
    appended_count = vertex_count - lattice_count;

    // The rest shape the leaf droops from, where it has one, so that the blade is laid out from exactly the shape its droop starts from
    const auto state = leaf_shape_state.find(objID_leaf);
    if (state != leaf_shape_state.end()) {
        if (state->second.rest_vertices.size() == lattice_count) {
            return state->second.rest_vertices;
        }
    } else if (petiole_index < leaf_prototype_index.size() && leaf_index < leaf_prototype_index.at(petiole_index).size() && leaf_prototype_index.at(petiole_index).at(leaf_index) >= 0) {
        const int prototype = leaf_prototype_index.at(petiole_index).at(leaf_index);
        const PlantArchitecture::LeafPrototypeCacheKey cache_key = PlantArchitecture::leafPrototypeCacheKey(phytomer_parameters.leaf.prototype, uint(leaf_prototype_index.at(petiole_index).size()));
        const auto cache = plantarchitecture_ptr->unique_leaf_prototype_rest_geometry.find(cache_key);
        if (cache != plantarchitecture_ptr->unique_leaf_prototype_rest_geometry.end() && cache->second.size() > uint(prototype) && cache->second.at(prototype).size() > leaf_index &&
            cache->second.at(prototype).at(leaf_index).vertices.size() == lattice_count) {
            return cache->second.at(prototype).at(leaf_index).vertices;
        }
    }

    // Otherwise the lattice is built from the leaf's shape and moved into its object's frame, as reshapeLeaf() builds it
    const vec3 lattice_frame_offset = leafLatticeFrameOffset(petiole_index, leaf_index);
    std::vector<vec3> lattice = buildLeafBladeLattice(shape);
    for (vec3 &vertex: lattice) {
        vertex = vertex - lattice_frame_offset;
    }
    return lattice;
}

std::vector<vec3> Phytomer::leafRestAppendedVerticesLocal(uint petiole_index, uint leaf_index, size_t appended_count) const {
    if (appended_count == 0) {
        return {};
    }
    const uint objID_leaf = leaf_objIDs.at(petiole_index).at(leaf_index);
    const auto state = leaf_shape_state.find(objID_leaf);
    if (state != leaf_shape_state.end()) {
        if (state->second.rest_appended_vertices.size() == appended_count) {
            return state->second.rest_appended_vertices;
        }
        if (state->second.deformable || state->second.has_midrib) {
            helios_runtime_error("ERROR (PlantArchitecture::Phytomer::leafRestAppendedVerticesLocal): The rest shape of the petiolule of leaf object " + std::to_string(objID_leaf) +
                                 " was not recorded. This is a bug in the plant architecture plug-in.");
        }
    } else if (petiole_index < leaf_prototype_index.size() && leaf_index < leaf_prototype_index.at(petiole_index).size() && leaf_prototype_index.at(petiole_index).at(leaf_index) >= 0) {
        const int prototype = leaf_prototype_index.at(petiole_index).at(leaf_index);
        const PlantArchitecture::LeafPrototypeCacheKey cache_key = PlantArchitecture::leafPrototypeCacheKey(phytomer_parameters.leaf.prototype, uint(leaf_prototype_index.at(petiole_index).size()));
        const auto cache = plantarchitecture_ptr->unique_leaf_prototype_rest_geometry.find(cache_key);
        if (cache != plantarchitecture_ptr->unique_leaf_prototype_rest_geometry.end() && cache->second.size() > uint(prototype) && cache->second.at(prototype).size() > leaf_index &&
            cache->second.at(prototype).at(leaf_index).appended_vertices.size() == appended_count) {
            return cache->second.at(prototype).at(leaf_index).appended_vertices;
        }
    }
    if (state == leaf_shape_state.end() && doesLeafDroop(petiole_index, leaf_index)) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer::leafRestAppendedVerticesLocal): Leaf object " + std::to_string(objID_leaf) +
                             " droops, but the rest shape of its petiolule was not recorded with its prototype, so it cannot be read back from the drooped leaf. This is a bug in the plant architecture plug-in.");
    }
    // A leaf that neither droops nor follows a midrib has its petiolule at rest, so it is read back from the object
    const LeafObjectFrame frame(context_ptr, objID_leaf, "PlantArchitecture::Phytomer::leafRestAppendedVerticesLocal");
    const std::vector<vec3> vertices = context_ptr->getPolymeshObjectVertices(objID_leaf);
    std::vector<vec3> appended;
    appended.reserve(appended_count);
    for (size_t v = vertices.size() - appended_count; v < vertices.size(); v++) {
        appended.push_back(frame.toLocal(vertices.at(v)));
    }
    return appended;
}

bool Phytomer::doesLeafDroop(uint petiole_index, uint leaf_index) const {
    if (petiole_index >= leaf_objIDs.size() || leaf_index >= leaf_objIDs.at(petiole_index).size()) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer::doesLeafDroop): Leaf " + std::to_string(leaf_index) + " of petiole " + std::to_string(petiole_index) + " does not exist on this phytomer.");
    }
    if (leaf_flexibility <= 0.f) {
        return false;
    }
    const uint objID_leaf = leaf_objIDs.at(petiole_index).at(leaf_index);
    const auto state = leaf_shape_state.find(objID_leaf);
    if (state != leaf_shape_state.end()) {
        return state->second.deformable;
    }
    // A plain copy of a cached prototype droops from the prototype's rest shape if one was recorded (see deformLeafUnderSelfWeight())
    if (petiole_index >= leaf_prototype_index.size() || leaf_index >= leaf_prototype_index.at(petiole_index).size() || leaf_prototype_index.at(petiole_index).at(leaf_index) < 0) {
        return false;
    }
    const int prototype = leaf_prototype_index.at(petiole_index).at(leaf_index);
    const PlantArchitecture::LeafPrototypeCacheKey cache_key = PlantArchitecture::leafPrototypeCacheKey(phytomer_parameters.leaf.prototype, uint(leaf_prototype_index.at(petiole_index).size()));
    const auto cache = plantarchitecture_ptr->unique_leaf_prototype_rest_geometry.find(cache_key);
    return cache != plantarchitecture_ptr->unique_leaf_prototype_rest_geometry.end() && cache->second.size() > uint(prototype) && cache->second.at(prototype).size() > leaf_index &&
           !cache->second.at(prototype).at(leaf_index).vertices.empty() && cache->second.at(prototype).at(leaf_index).subdivisions_x > 0;
}

void Phytomer::setLeafDroop(uint petiole_index, uint leaf_index, bool droops) {
    constexpr const char *caller = "PlantArchitecture::setLeafDroop";
    size_t appended_count = 0;
    const std::vector<vec3> rest_lattice = leafRestLatticeLocal(petiole_index, leaf_index, caller, appended_count);
    const uint objID_leaf = leaf_objIDs.at(petiole_index).at(leaf_index);

    const auto state_existing = leaf_shape_state.find(objID_leaf);
    if (droops && state_existing != leaf_shape_state.end() && state_existing->second.has_midrib) {
        helios_runtime_error("ERROR (PlantArchitecture::setLeafDroop): The blade of leaf object " + std::to_string(objID_leaf) +
                             " is laid along a prescribed midrib, which is its final shape, so it cannot also droop. Call clearLeafMidrib() first.");
    }
    if (droops && leaf_flexibility <= 0.f) {
        helios_runtime_error("ERROR (PlantArchitecture::setLeafDroop): The leaves of this phytomer have a flexibility of zero (LeafPrototype::flexibility), so leaf object " + std::to_string(objID_leaf) +
                             " has no droop to take.");
    }
    // A blade laid along a midrib does not droop while it is; turning droop off decides only that it will not droop again once its midrib is cleared
    if (!droops && state_existing != leaf_shape_state.end() && state_existing->second.has_midrib) {
        state_existing->second.deformable_before_midrib = false;
        return;
    }
    if (doesLeafDroop(petiole_index, leaf_index) == droops) {
        return;
    }

    // The rest shape is gathered before the leaf's state is touched, since it is looked up from that state
    const std::vector<vec3> rest_appended = leafRestAppendedVerticesLocal(petiole_index, leaf_index, appended_count);
    if (state_existing == leaf_shape_state.end()) {
        LeafShapeState state;
        state.shape = getLeafShape(petiole_index, leaf_index);
        state.lattice_frame_offset = leafLatticeFrameOffset(petiole_index, leaf_index);
        leaf_shape_state[objID_leaf] = state;
    }
    LeafShapeState &state = leaf_shape_state.at(objID_leaf);
    // The rest shape is kept when droop is turned off as well, so that turning it on again bends exactly the blade that was bent before
    state.rest_vertices = rest_lattice;
    state.rest_appended_vertices = rest_appended;
    state.deformable = droops;
    leaf_last_deformed_scale.at(petiole_index).at(leaf_index) = -1.f;

    if (droops) {
        deformLeafUnderSelfWeight(petiole_index, leaf_index);
    } else {
        const LeafObjectFrame frame(context_ptr, objID_leaf, caller);
        std::vector<vec3> vertices;
        vertices.reserve(rest_lattice.size() + rest_appended.size());
        for (const vec3 &vertex: rest_lattice) {
            vertices.push_back(frame.toWorld(vertex));
        }
        for (const vec3 &vertex: rest_appended) {
            vertices.push_back(frame.toWorld(vertex));
        }
        context_ptr->setPolymeshObjectVertices(objID_leaf, vertices);
    }
    plantarchitecture_ptr->invalidateOrganIndex();
}

void Phytomer::layLeafAlongRecordedMidrib(uint petiole_index, uint leaf_index) {
    const uint objID_leaf = leaf_objIDs.at(petiole_index).at(leaf_index);
    const LeafShapeState &state = leaf_shape_state.at(objID_leaf);
    const uint Nx = state.shape.subdivisions_x;
    const uint Ny = state.shape.subdivisions_y;

    const std::vector<vec3> lattice = layLeafLatticeAlongMidrib(state.rest_vertices, Nx, Ny, state.midrib_stations, state.midrib_rolls, state.midrib_length_scale);
    const std::vector<vec3> appended = carryPointsAlongMidrib(state.rest_vertices, Nx, Ny, state.midrib_stations, state.midrib_rolls, state.midrib_length_scale, state.rest_appended_vertices);

    const LeafObjectFrame frame(context_ptr, objID_leaf, "PlantArchitecture::setLeafMidrib");
    std::vector<vec3> vertices;
    vertices.reserve(lattice.size() + appended.size());
    for (const vec3 &vertex: lattice) {
        vertices.push_back(frame.toWorld(vertex));
    }
    for (const vec3 &vertex: appended) {
        vertices.push_back(frame.toWorld(vertex));
    }
    context_ptr->setPolymeshObjectVertices(objID_leaf, vertices);
    context_ptr->computePolymeshObjectVertexNormals(objID_leaf, 180.f);
}

void Phytomer::setLeafMidribFromPolyline(uint petiole_index, uint leaf_index, const std::vector<vec3> &midrib, const std::vector<float> *rolls, const std::vector<vec3> *normals) {
    constexpr const char *caller = "PlantArchitecture::setLeafMidrib";
    size_t appended_count = 0;
    const std::vector<vec3> rest_lattice = leafRestLatticeLocal(petiole_index, leaf_index, caller, appended_count);
    const uint objID_leaf = leaf_objIDs.at(petiole_index).at(leaf_index);
    const LeafShapeValues shape = getLeafShape(petiole_index, leaf_index);
    const uint Nx = shape.subdivisions_x;
    const uint Ny = shape.subdivisions_y;

    if (midrib.size() < 2) {
        helios_runtime_error("ERROR (PlantArchitecture::setLeafMidrib): A midrib needs at least two points, but " + std::to_string(midrib.size()) + " were given for leaf object " + std::to_string(objID_leaf) + ".");
    }
    for (const vec3 &point: midrib) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z)) {
            helios_runtime_error("ERROR (PlantArchitecture::setLeafMidrib): The midrib given for leaf object " + std::to_string(objID_leaf) + " has a point that is not finite.");
        }
    }
    for (size_t point = 1; point < midrib.size(); point++) {
        if ((midrib.at(point) - midrib.at(point - 1)).magnitude() == 0.f) {
            helios_runtime_error("ERROR (PlantArchitecture::setLeafMidrib): Points " + std::to_string(point - 1) + " and " + std::to_string(point) + " of the midrib given for leaf object " + std::to_string(objID_leaf) +
                                 " coincide.");
        }
    }
    if (rolls != nullptr) {
        if (!rolls->empty() && rolls->size() != midrib.size()) {
            helios_runtime_error("ERROR (PlantArchitecture::setLeafMidrib): Expected one roll per midrib point (" + std::to_string(midrib.size()) + ") or none, but " + std::to_string(rolls->size()) +
                                 " were given for leaf object " + std::to_string(objID_leaf) + ".");
        }
        for (const float roll: *rolls) {
            if (!std::isfinite(roll)) {
                helios_runtime_error("ERROR (PlantArchitecture::setLeafMidrib): The rolls given for leaf object " + std::to_string(objID_leaf) + " must be finite.");
            }
        }
    }
    if (normals != nullptr && normals->size() != midrib.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::setLeafMidrib): Expected one normal per midrib point (" + std::to_string(midrib.size()) + "), but " + std::to_string(normals->size()) +
                             " were given for leaf object " + std::to_string(objID_leaf) + ".");
    }

    const LeafObjectFrame frame(context_ptr, objID_leaf, caller);

    // The first point is the base of the blade, which does not move: it is where the blade leaves its stalk or its petiole, and every way the blade can be bent (droop, a midrib) holds it there.
    const std::vector<vec3> rest_midrib = [&]() {
        std::vector<vec3> row(Nx + 1);
        for (uint i = 0; i <= Nx; i++) {
            row.at(i) = rest_lattice.at(size_t(Ny / 2) * (Nx + 1) + i);
        }
        return row;
    }();
    const vec3 blade_base = frame.toWorld(rest_midrib.front());
    float polyline_length = 0.f;
    for (size_t point = 1; point < midrib.size(); point++) {
        polyline_length += (midrib.at(point) - midrib.at(point - 1)).magnitude();
    }
    const vec3 shift = blade_base - midrib.front();
    const float base_tolerance = std::max(1e-3f, 0.02f * polyline_length);
    if (shift.magnitude() > base_tolerance) {
        helios_runtime_error("ERROR (PlantArchitecture::setLeafMidrib): The midrib given for leaf object " + std::to_string(objID_leaf) + " starts " + std::to_string(shift.magnitude() * 1000.f) +
                             " mm from the base of its blade, further than the " + std::to_string(base_tolerance * 1000.f) +
                             " mm it may be moved onto it. A midrib starts where the blade begins: the leaf's base, or the end of its stalk for a leaf that has one. Place the leaf first (setPetioleLeafGeometry()).");
    }

    // Laid out in the leaf's own frame, where the rest lattice is, so that the midrib is carried by anything that later moves the leaf object
    std::vector<vec3> polyline_local(midrib.size());
    for (size_t point = 0; point < midrib.size(); point++) {
        polyline_local.at(point) = frame.toLocal(midrib.at(point) + shift);
    }
    std::vector<float> rest_segment_lengths(Nx);
    for (uint i = 1; i <= Nx; i++) {
        rest_segment_lengths.at(i - 1) = (rest_midrib.at(i) - rest_midrib.at(i - 1)).magnitude();
    }
    float length_scale = 1.f;
    std::vector<float> station_fractions;
    std::vector<vec3> stations = placeMidribStationsAlongPolyline(polyline_local, rest_segment_lengths, length_scale, &station_fractions);
    // The base station is the blade's base itself, exactly, so that the blade stays seated where it was
    stations.front() = rest_midrib.front();

    std::vector<float> station_rolls;
    if (rolls != nullptr && !rolls->empty()) {
        station_rolls = resamplePolylineValuesAtFractions(polyline_local, *rolls, station_fractions);
    } else if (normals != nullptr) {
        std::vector<vec3> station_normals(Nx + 1, nullorigin);
        std::vector<float> component(midrib.size());
        for (int axis = 0; axis < 3; axis++) {
            for (size_t point = 0; point < midrib.size(); point++) {
                const vec3 local_normal = frame.directionToLocal(normals->at(point));
                component.at(point) = axis == 0 ? local_normal.x : (axis == 1 ? local_normal.y : local_normal.z);
            }
            const std::vector<float> resampled = resamplePolylineValuesAtFractions(polyline_local, component, station_fractions);
            for (uint i = 0; i <= Nx; i++) {
                (axis == 0 ? station_normals.at(i).x : (axis == 1 ? station_normals.at(i).y : station_normals.at(i).z)) = resampled.at(i);
            }
        }
        station_rolls = leafMidribRollsFromNormals(rest_lattice, Nx, Ny, stations, station_normals);
    }

    // Checked before anything is changed, so that a midrib the blade cannot be laid along leaves the leaf as it was
    static_cast<void>(layLeafLatticeAlongMidrib(rest_lattice, Nx, Ny, stations, station_rolls, length_scale));

    const bool droops_now = doesLeafDroop(petiole_index, leaf_index);
    const auto state_existing = leaf_shape_state.find(objID_leaf);
    const bool had_midrib = state_existing != leaf_shape_state.end() && state_existing->second.has_midrib;
    const std::vector<vec3> rest_appended = leafRestAppendedVerticesLocal(petiole_index, leaf_index, appended_count);

    // The blade's size is now the midrib's, so growth must not rescale it
    lockPetioleScale(petiole_index);

    if (state_existing == leaf_shape_state.end()) {
        LeafShapeState state;
        state.shape = shape;
        state.lattice_frame_offset = leafLatticeFrameOffset(petiole_index, leaf_index);
        leaf_shape_state[objID_leaf] = state;
    }
    LeafShapeState &state = leaf_shape_state.at(objID_leaf);
    if (!had_midrib) {
        state.deformable_before_midrib = droops_now;
    }
    state.rest_vertices = rest_lattice;
    state.rest_appended_vertices = rest_appended;
    state.deformable = false;
    state.has_midrib = true;
    state.midrib_stations = stations;
    state.midrib_rolls = station_rolls;
    state.midrib_length_scale = length_scale;
    leaf_last_deformed_scale.at(petiole_index).at(leaf_index) = -1.f;

    layLeafAlongRecordedMidrib(petiole_index, leaf_index);
    plantarchitecture_ptr->invalidateOrganIndex();
}

void Phytomer::setLeafMidrib(uint petiole_index, uint leaf_index, const std::vector<vec3> &midrib, const std::vector<float> &rolls) {
    setLeafMidribFromPolyline(petiole_index, leaf_index, midrib, &rolls, nullptr);
}

void Phytomer::setLeafMidrib(uint petiole_index, uint leaf_index, const std::vector<vec3> &midrib, const std::vector<vec3> &normals) {
    setLeafMidribFromPolyline(petiole_index, leaf_index, midrib, nullptr, &normals);
}

LeafMidrib Phytomer::getLeafMidrib(uint petiole_index, uint leaf_index) const {
    constexpr const char *caller = "PlantArchitecture::getLeafMidrib";
    size_t appended_count = 0;
    const std::vector<vec3> rest_lattice = leafRestLatticeLocal(petiole_index, leaf_index, caller, appended_count);
    const uint objID_leaf = leaf_objIDs.at(petiole_index).at(leaf_index);
    const LeafShapeValues shape = getLeafShape(petiole_index, leaf_index);
    const uint Nx = shape.subdivisions_x;
    const uint Ny = shape.subdivisions_y;
    const LeafObjectFrame frame(context_ptr, objID_leaf, caller);

    std::vector<vec3> stations;
    std::vector<float> rolls;
    std::vector<vec3> rest_for_normals = rest_lattice;
    const auto state = leaf_shape_state.find(objID_leaf);
    if (state != leaf_shape_state.end() && state->second.has_midrib) {
        stations = state->second.midrib_stations;
        rolls = state->second.midrib_rolls;
    } else {
        // Read from the blade as it is, in the leaf's own frame
        const std::vector<vec3> vertices = context_ptr->getPolymeshObjectVertices(objID_leaf);
        std::vector<vec3> current_lattice(rest_lattice.size());
        for (size_t v = 0; v < rest_lattice.size(); v++) {
            current_lattice.at(v) = frame.toLocal(vertices.at(v));
        }
        stations.resize(Nx + 1);
        for (uint i = 0; i <= Nx; i++) {
            stations.at(i) = current_lattice.at(size_t(Ny / 2) * (Nx + 1) + i);
        }
        rolls = measureLeafMidribRolls(rest_lattice, current_lattice, Nx, Ny);
    }
    if (rolls.empty()) {
        rolls.assign(Nx + 1, 0.f);
    }
    const std::vector<vec3> normals_local = leafMidribStationNormals(rest_for_normals, Nx, Ny, stations, rolls);

    LeafMidrib result;
    result.positions.reserve(Nx + 1);
    result.normals.reserve(Nx + 1);
    for (uint i = 0; i <= Nx; i++) {
        result.positions.push_back(frame.toWorld(stations.at(i)));
        result.normals.push_back(normalize(frame.directionToWorld(normals_local.at(i))));
    }
    result.rolls = rolls;
    return result;
}

void Phytomer::clearLeafMidrib(uint petiole_index, uint leaf_index) {
    if (!hasLeafMidrib(petiole_index, leaf_index)) {
        return;
    }
    const uint objID_leaf = leaf_objIDs.at(petiole_index).at(leaf_index);
    LeafShapeState &state = leaf_shape_state.at(objID_leaf);
    state.has_midrib = false;
    state.midrib_stations.clear();
    state.midrib_rolls.clear();
    state.midrib_length_scale = 1.f;
    state.deformable = state.deformable_before_midrib;
    leaf_last_deformed_scale.at(petiole_index).at(leaf_index) = -1.f;

    const LeafObjectFrame frame(context_ptr, objID_leaf, "PlantArchitecture::clearLeafMidrib");
    std::vector<vec3> vertices;
    vertices.reserve(state.rest_vertices.size() + state.rest_appended_vertices.size());
    for (const vec3 &vertex: state.rest_vertices) {
        vertices.push_back(frame.toWorld(vertex));
    }
    for (const vec3 &vertex: state.rest_appended_vertices) {
        vertices.push_back(frame.toWorld(vertex));
    }
    context_ptr->setPolymeshObjectVertices(objID_leaf, vertices);
    if (state.deformable) {
        deformLeafUnderSelfWeight(petiole_index, leaf_index);
    }
    context_ptr->computePolymeshObjectVertexNormals(objID_leaf, 180.f);
    plantarchitecture_ptr->invalidateOrganIndex();
}

bool Phytomer::hasLeafMidrib(uint petiole_index, uint leaf_index) const {
    if (petiole_index >= leaf_objIDs.size() || leaf_index >= leaf_objIDs.at(petiole_index).size()) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer::hasLeafMidrib): Leaf " + std::to_string(leaf_index) + " of petiole " + std::to_string(petiole_index) + " does not exist on this phytomer.");
    }
    const auto state = leaf_shape_state.find(leaf_objIDs.at(petiole_index).at(leaf_index));
    return state != leaf_shape_state.end() && state->second.has_midrib;
}

void Phytomer::rebuildPetioleLeaves(uint petiole_index, uint leaf_count) {
    plantarchitecture_ptr->invalidateOrganIndex();
    if (petiole_index >= leaf_objIDs.size() || leaf_count == 0 || petiole_vertices.at(petiole_index).size() < 2) {
        helios_runtime_error("ERROR (PlantArchitecture::rebuildPetioleLeaves): Petiole " + std::to_string(petiole_index) + " cannot carry " + std::to_string(leaf_count) + " leaves.");
    }

    // A leaf still expanding on a phytomer whose geometry nobody prescribed keeps growing: its leaflets are built at their mature size times how far it has expanded, leaf_size_max stays the mature size, and
    // its petiole keeps elongating. A phytomer creation function that lays out each new leaf with its own leaflets calls this on a phytomer a moment old, and pinning it there froze the leaf at full size on
    // the day it appeared and its petiole at the length it had then. Anything else -- a prescribed leaf, a petiole placed by setPetioleNodePositions(), a leaf already fully expanded -- is pinned so that
    // leaf_size_max is the fully-elongated size and advanceTime() leaves the geometry where it was put.
    bool prescribed = false;
    if (petiole_index < leaf_pose_prescribed.size()) {
        for (const bool p: leaf_pose_prescribed.at(petiole_index)) {
            prescribed = prescribed || p;
        }
    }
    const bool still_growing = !prescribed && current_leaf_scale_factor.size() > petiole_index && current_leaf_scale_factor.at(petiole_index) < 1.f;
    if (!still_growing) {
        lockPetioleScale(petiole_index);
    }
    const float expansion = still_growing ? current_leaf_scale_factor.at(petiole_index) : 1.f;

    for (const uint objID: leaf_objIDs.at(petiole_index)) {
        if (context_ptr->doesObjectExist(objID)) {
            context_ptr->deleteObject(objID);
        }
        leaf_shape_state.erase(objID);
    }
    leaf_objIDs.at(petiole_index).assign(leaf_count, 0);
    leaf_bases.at(petiole_index).assign(leaf_count, make_vec3(0, 0, 0));
    leaf_size_max.at(petiole_index).assign(leaf_count, 0.f);
    leaf_rotation.at(petiole_index).assign(leaf_count, make_AxisRotation(0, 0, 0));
    leaf_prototype_index.at(petiole_index).assign(leaf_count, -1);
    leaf_pose_prescribed.at(petiole_index).assign(leaf_count, false);
    // Offsets belong to particular leaflets, so a different number of leaflets has none.
    if (leaflet_angle_offsets.size() <= petiole_index) {
        leaflet_angle_offsets.resize(petiole_index + 1);
    }
    if (leaflet_angle_offsets.at(petiole_index).size() != leaf_count) {
        leaflet_angle_offsets.at(petiole_index).clear();
    }
    leaf_angle_steering.at(petiole_index).assign(leaf_count, LeafAngleSteering());
    leaf_last_deformed_scale.at(petiole_index).assign(leaf_count, -1.f);
    // The phytomer's own copy of the parameters is what the rest of its code reads the count from.
    phytomer_parameters.leaf.leaves_per_petiole = int(leaf_count);

    const vec3 petiole_tip_axis = getPetioleAxisVector(1.f, petiole_index);
    const float leaflet_offset_val = clampOffset(int(leaf_count), phytomer_parameters.leaf.leaflet_offset.val());
    const float petiole_length_val = petiole_length.at(petiole_index);
    const std::string material_base_name = plantarchitecture_ptr->plant_instances.at(plantID).plant_name + "_" + parent_shoot_ptr->shoot_type_label + "_leaf";

    for (uint leaf = 0; leaf < leaf_count; leaf++) {
        const float ind_from_tip = float(leaf) - float(leaf_count - 1) / 2.f;

        float size = phytomer_parameters.leaf.prototype_scale.val();
        if (leaf_count > 1) {
            size = leafletSizeMax(ind_from_tip, phytomer_parameters.leaf.leaflet_scale.val(), phytomer_parameters.leaf.intercalary_leaflet_scale.val(), phytomer_parameters.leaf.prototype_scale.val());
        }
        // Where along the petiole this leaflet attaches, and the petiole's own radius there, which its stalk continues.
        float attachment_fraction = 1.f;
        if (leaf_count > 1 && leaflet_offset_val > 0.f && ind_from_tip != 0.f && petiole_length_val > 0.f) {
            attachment_fraction = 1.f - (fabs(ind_from_tip) - 0.5f) * leaflet_offset_val;
        }
        const float petiole_radius_here = PlantArchitecture::interpolateTube(petiole_radii.at(petiole_index), attachment_fraction);

        // Built fresh rather than copied: the cached prototypes are stored per leaflet position for the shoot type's own count, and a different count has different positions.
        const uint objID_leaf = buildLeafPrototype(int(leaf_count), ind_from_tip, 0, size, petiole_radius_here);
        recordBuiltLeafShape(objID_leaf);
        labelLeafPrototype(objID_leaf);
        plantarchitecture_ptr->nameOrganMaterials(objID_leaf, material_base_name);
        plantarchitecture_ptr->setLeafRenderingDefaults(objID_leaf);
        leaf_size_max.at(petiole_index).at(leaf) = size;
        context_ptr->scaleObject(objID_leaf, size * expansion * make_vec3(1, 1, 1));

        const float compound_rotation = compoundLeafRotation(int(leaf_count), int(leaf), leaflet_offset_val);
        // This leaflet's own offset from the leaf's angles, if it has one (setPetioleLeafletAngleOffsets())
        const std::vector<vec3> &offsets = leaflet_angle_offsets.at(petiole_index);
        const vec3 own = offsets.size() == leaf_count ? offsets.at(leaf) : make_vec3(0, 0, 0);
        const float leaf_roll_angle = deg2rad(phytomer_parameters.leaf.roll.val() + own.z);
        const float leaf_pitch_angle = deg2rad(phytomer_parameters.leaf.pitch.val() + own.x);
        float leaf_yaw_angle = deg2rad(own.y);
        if (ind_from_tip != 0.f) {
            leaf_yaw_angle = -compound_rotation / fabs(compound_rotation) * deg2rad(phytomer_parameters.leaf.yaw.val() + own.y);
        }
        // The terminal's own roll is passed apart from the leaf's (see orientLeaf())
        const float terminal_roll_angle = (leaf_count > 1 && ind_from_tip == 0.f) ? deg2rad(own.z) : 0.f;
        orientLeaf(objID_leaf, petiole_index, leaf, int(leaf_count), ind_from_tip, compound_rotation, petiole_tip_axis, leaf_roll_angle, leaf_pitch_angle, leaf_yaw_angle, false, terminal_roll_angle);

        vec3 leaf_base = petiole_vertices.at(petiole_index).back();
        if (leaf_count > 1 && leaflet_offset_val > 0.f && ind_from_tip != 0.f && petiole_length_val > 0.f) {
            const float offset = (fabs(ind_from_tip) - 0.5f) * leaflet_offset_val * petiole_length_val;
            leaf_base = PlantArchitecture::interpolateTube(petiole_vertices.at(petiole_index), 1.f - offset / petiole_length_val);
        }
        context_ptr->translateObject(objID_leaf, leaf_base);

        leaf_objIDs.at(petiole_index).at(leaf) = objID_leaf;
        leaf_bases.at(petiole_index).at(leaf) = leaf_base;
    }

    // The new leaves were built with the first image, so the current one has to be applied to them again
    leaf_texture_stage = std::numeric_limits<uint>::max();
    updateLeafTextureStage();
}

void Phytomer::setPetioleLeafletAngleOffsets(uint petiole_index, const std::vector<float> &pitch_offsets_degrees, const std::vector<float> &yaw_offsets_degrees, const std::vector<float> &roll_offsets_degrees) {
    if (petiole_index >= leaf_objIDs.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafletAngleOffsets): Petiole index of " + std::to_string(petiole_index) + " was given, but this phytomer has " + std::to_string(leaf_objIDs.size()) +
                             " petioles.");
    }
    const size_t count = leaf_objIDs.at(petiole_index).size();
    if (count == 0) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafletAngleOffsets): Petiole " + std::to_string(petiole_index) + " carries no leaves, so there is nothing to turn.");
    }
    if (pitch_offsets_degrees.size() != count || yaw_offsets_degrees.size() != count || roll_offsets_degrees.size() != count) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafletAngleOffsets): Petiole " + std::to_string(petiole_index) + " carries " + std::to_string(count) + " leaves, but " +
                             std::to_string(pitch_offsets_degrees.size()) + " pitch, " + std::to_string(yaw_offsets_degrees.size()) + " yaw and " + std::to_string(roll_offsets_degrees.size()) +
                             " roll offsets were given. Give one of each per leaf, or change the count first with setPetioleLeaflets().");
    }
    std::vector<vec3> offsets(count);
    for (size_t leaf = 0; leaf < count; leaf++) {
        if (!std::isfinite(pitch_offsets_degrees.at(leaf)) || !std::isfinite(yaw_offsets_degrees.at(leaf)) || !std::isfinite(roll_offsets_degrees.at(leaf))) {
            helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafletAngleOffsets): The offsets of leaf " + std::to_string(leaf) + " must be finite.");
        }
        offsets.at(leaf) = make_vec3(pitch_offsets_degrees.at(leaf), yaw_offsets_degrees.at(leaf), roll_offsets_degrees.at(leaf));
    }
    if (leaflet_angle_offsets.size() <= petiole_index) {
        leaflet_angle_offsets.resize(petiole_index + 1);
    }
    leaflet_angle_offsets.at(petiole_index) = offsets;
    rebuildPetioleLeaves(petiole_index, uint(count));
}

void Phytomer::lockPetioleScale(uint petiole_index) {
    if (current_leaf_scale_factor.size() <= petiole_index) {
        helios_runtime_error("ERROR (PlantArchitecture::Phytomer::lockPetioleScale): Invalid petiole index " + std::to_string(petiole_index) + ".");
    }

    // The petiole's own elongation fraction is pinned the same way the leaf's is below: its present length becomes the length it counts as fully elongated at, so the geometry does not move and
    // PlantArchitecture::advanceTime() has nothing left to elongate. Both fractions have to be pinned -- either one still below 1 leaves the measured geometry being rescaled on every timestep. The length is
    // adopted even when the fraction is already 1, because setPetioleNodePositions() replaces the length outright with the arclength it measured, which is not the length the petiole was built toward.
    if (petiole_index < current_petiole_scale_factor.size()) {
        if (petiole_index < petiole_length_max.size() && petiole_index < petiole_length.size()) {
            petiole_length_max.at(petiole_index) = petiole_length.at(petiole_index);
        }
        current_petiole_scale_factor.at(petiole_index) = 1.f;
    }

    const float old_scale_factor = current_leaf_scale_factor.at(petiole_index);
    if (old_scale_factor == 1.f) {
        return;
    }

    // Fold the fraction being retired into the mature size, so that the product leaf_size_max*current_leaf_scale_factor -- which is the leaf's rendered size -- is unchanged by pinning the fraction. Without this
    // the geometry stays where it is while the bookkeeping claims every leaf on the petiole is larger, which is what writePlantStructureXML() and deformLeafUnderSelfWeight() would then read.
    if (petiole_index < leaf_size_max.size()) {
        for (float &leaf_size: leaf_size_max.at(petiole_index)) {
            leaf_size *= old_scale_factor;
        }
    }

    current_leaf_scale_factor.at(petiole_index) = 1.f;
}

void Phytomer::setPetioleNodePositions(uint petiole_index, const std::vector<helios::vec3> &petiole_node_positions, const std::vector<float> &petiole_node_radii) {
    plantarchitecture_ptr->invalidateOrganIndex();
    if (petiole_index >= petiole_vertices.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleNodePositions): Petiole index of " + std::to_string(petiole_index) + " was given, but this phytomer has " + std::to_string(petiole_vertices.size()) +
                             " petioles.");
    }

    if (petiole_node_positions.size() < 2) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleNodePositions): At least 2 node positions are required to define a petiole, but " + std::to_string(petiole_node_positions.size()) + " were given.");
    } else if (petiole_node_radii.size() != petiole_node_positions.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleNodePositions): Number of radii (" + std::to_string(petiole_node_radii.size()) + ") must equal the number of node positions (" +
                             std::to_string(petiole_node_positions.size()) + ").");
    }

    for (size_t node = 0; node < petiole_node_radii.size(); node++) {
        if (petiole_node_radii.at(node) <= 0.f) {
            helios_runtime_error("ERROR (PlantArchitecture::setPetioleNodePositions): Petiole radius at node " + std::to_string(node) + " is " + std::to_string(petiole_node_radii.at(node)) +
                                 ", but all radii must be greater than zero.");
        }
    }

    // Coincident nodes leave the petiole axis undefined, and every leaf on the petiole is oriented from that axis.
    for (size_t node = 0; node + 1 < petiole_node_positions.size(); node++) {
        const float segment_length = (petiole_node_positions.at(node + 1) - petiole_node_positions.at(node)).magnitude();
        if (segment_length < 1e-9f) {
            helios_runtime_error("ERROR (PlantArchitecture::setPetioleNodePositions): Node positions " + std::to_string(node) + " and " + std::to_string(node + 1) + " are coincident (separation of " +
                                 std::to_string(segment_length) + " m), which does not define a petiole axis.");
        }
    }

    const vec3 internode_tip = parent_shoot_ptr->shoot_internode_vertices.at(shoot_index.x).back();

    // A petiole is attached to the tip of its internode, so a first node far from that tip is a topology error rather than a placement preference. The tolerance is scaled to the internode radius, matching the
    // attachment check in PlantArchitecture::addShootFromNodePositions().
    const float attachment_distance = (petiole_node_positions.front() - internode_tip).magnitude();
    const float attachment_tolerance = std::fmax(1e-3f, 2.f * getInternodeRadius(1.f));
    if (attachment_distance > attachment_tolerance) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleNodePositions): The first petiole node is " + std::to_string(attachment_distance) + " m from the tip of its internode, which exceeds the attachment "
                             "tolerance of " + std::to_string(attachment_tolerance) + " m. The petiole would not be attached to the stem.");
    }

    // Seat the base on the internode tip exactly, and carry the rest of the measured path with it. Shoot::updateShootNodes() re-derives this base on every timestep and translates the whole phytomer by the
    // difference; making node 0 bit-identical to the tip is what makes that translation exactly zero, and so is what keeps the prescribed path from drifting one timestep at a time.
    const vec3 base_shift = internode_tip - petiole_node_positions.front();
    std::vector<vec3> seated_positions = petiole_node_positions;
    for (vec3 &position: seated_positions) {
        position += base_shift;
    }
    seated_positions.front() = internode_tip;

    // The leaves hang from the petiole, so they go with it: each stays at the fraction of the petiole's length it was attached at, and turns as the petiole's direction there has turned. A petiole that had no
    // length (that of a sessile leaf, or one not yet elongated) gives its leaves no position along it to keep, so they are left where they are, to be placed with setPetioleLeafGeometry().
    const std::vector<vec3> previous_positions = petiole_vertices.at(petiole_index);
    if (previous_positions.size() >= 2 && petiole_index < leaf_bases.size() && petiole_index < leaf_objIDs.size() && !leaf_bases.at(petiole_index).empty()) {
        const std::vector<float> previous_arclength = polylineNodeArclengths(previous_positions);
        if (previous_arclength.back() > 0.f) {
            std::vector<float> leaf_arclength_fraction(leaf_bases.at(petiole_index).size());
            for (size_t leaf = 0; leaf < leaf_arclength_fraction.size(); leaf++) {
                leaf_arclength_fraction.at(leaf) = std::clamp(polylineArclengthOfClosestPoint(previous_positions, previous_arclength, leaf_bases.at(petiole_index).at(leaf)) / previous_arclength.back(), 0.f, 1.f);
            }
            carryLeavesAlongPetiole(petiole_index, previous_positions, previous_arclength, seated_positions, polylineNodeArclengths(seated_positions), leaf_arclength_fraction);
        }
    }

    petiole_vertices.at(petiole_index) = seated_positions;
    petiole_radii.at(petiole_index) = petiole_node_radii;
    // The measured path replaces any bend the generated petiole had accrued, and is exempt from bending from here on.
    recordPetioleRestShape(petiole_index);

    float total_length = 0.f;
    for (size_t node = 0; node + 1 < seated_positions.size(); node++) {
        total_length += (seated_positions.at(node + 1) - seated_positions.at(node)).magnitude();
    }
    petiole_length.at(petiole_index) = total_length;

    if (build_context_geometry_petiole) {
        if (context_ptr->doesObjectExist(petiole_objIDs.at(petiole_index))) {
            context_ptr->deleteObject(petiole_objIDs.at(petiole_index));
        }
        // Reset to the sentinel before rebuilding, so that a petiole too small to be given geometry below leaves a consistent state rather than a dangling object ID.
        petiole_objIDs.at(petiole_index) = no_petiole_objID;

        // petiole_colors is one vector shared by every petiole on the phytomer and sized to the shoot type's length_segments, whereas the prescribed node count is whatever the caller measured. Build a matching
        // colour vector rather than resizing the shared one, which would corrupt the sibling petioles.
        const std::vector<RGBcolor> node_colors(seated_positions.size(), phytomer_parameters.petiole.color);

        const uint Ndiv_petiole_radius = std::max(uint(3), phytomer_parameters.petiole.radial_subdivisions);
        petiole_objIDs.at(petiole_index) = makePetioleTube(Ndiv_petiole_radius, petiole_vertices.at(petiole_index), petiole_radii.at(petiole_index), node_colors, context_ptr);

        // makePetioleTube() declines to build a tube thinner or shorter than the minimum renderable size. That is not a silent fallback: the stored vertices and radii are still the prescribed ones, and remain the
        // source of truth for orienting the leaves. Only the rendered tube is absent, exactly as it is for a petiole the constructor found too small.
        if (context_ptr->doesObjectExist(petiole_objIDs.at(petiole_index))) {
            context_ptr->setPrimitiveData(context_ptr->getObjectPrimitiveUUIDs(petiole_objIDs.at(petiole_index)), "object_label", "petiole");
            const std::string petiole_material_name = plantarchitecture_ptr->plant_instances.at(plantID).plant_name + "_" + parent_shoot_ptr->shoot_type_label + "_petiole";
            plantarchitecture_ptr->nameOrganMaterials(petiole_objIDs.at(petiole_index), petiole_material_name);
        }
    }

    petiole_path_prescribed.at(petiole_index) = true;
    lockPetioleScale(petiole_index);
}

void Phytomer::replacePeduncleCenterline(FloralBud &fbud, const std::vector<helios::vec3> &peduncle_node_positions, const std::vector<float> &peduncle_node_radii) {
    plantarchitecture_ptr->invalidateOrganIndex();
    const uint2 storage_index = getFloralBudStorageIndex(fbud);
    if (storage_index.x >= peduncle_vertices.size() || storage_index.y >= peduncle_vertices.at(storage_index.x).size()) {
        helios_runtime_error("ERROR (Phytomer::replacePeduncleCenterline): The floral bud has no stored peduncle centerline. This is a bug in the plant architecture plug-in.");
    }
    if (peduncle_node_positions.size() < 2 || peduncle_node_radii.size() != peduncle_node_positions.size()) {
        helios_runtime_error("ERROR (Phytomer::replacePeduncleCenterline): A peduncle centerline needs at least two nodes and one radius for each. This is a bug in the plant architecture plug-in.");
    }
    std::vector<vec3> &centerline = peduncle_vertices.at(storage_index.x).at(storage_index.y);
    const std::vector<vec3> previous_nodes = centerline;

    // Each flower or fruit stays at the fraction of the peduncle's length it was attached at, and turns as the peduncle's direction there has turned, as a petiole's leaves do in carryLeavesAlongPetiole()
    if (previous_nodes.size() >= 2) {
        const std::vector<float> previous_arclength = polylineNodeArclengths(previous_nodes);
        const std::vector<float> new_arclength = polylineNodeArclengths(peduncle_node_positions);
        if (previous_arclength.back() > 0.f) {
            for (size_t organ = 0; organ < fbud.inflorescence_bases.size() && organ < fbud.inflorescence_rotation.size() && organ < fbud.inflorescence_objIDs.size(); organ++) {
                const vec3 previous_base = fbud.inflorescence_bases.at(organ);
                const float fraction = std::clamp(polylineArclengthOfClosestPoint(previous_nodes, previous_arclength, previous_base) / previous_arclength.back(), 0.f, 1.f);
                const vec3 previous_tangent = polylineTangentAtArclength(previous_nodes, previous_arclength, fraction * previous_arclength.back());
                const vec3 new_tangent = polylineTangentAtArclength(peduncle_node_positions, new_arclength, fraction * new_arclength.back());
                const vec3 new_base = polylinePointAtArclength(peduncle_node_positions, new_arclength, fraction * new_arclength.back());
                const vec3 turn_axis = cross(previous_tangent, new_tangent);
                const float turn_angle = std::atan2(turn_axis.magnitude(), previous_tangent * new_tangent);
                const bool organ_turns = turn_angle > 1e-7f && turn_axis.magnitude() > 0.f;

                const uint objID_organ = fbud.inflorescence_objIDs.at(organ);
                AxisRotation &organ_rotation = fbud.inflorescence_rotation.at(organ);
                if (organ_turns) {
                    const vec3 unit_turn_axis = normalize(turn_axis);
                    if (context_ptr->doesObjectExist(objID_organ)) {
                        context_ptr->rotateObject(objID_organ, turn_angle, previous_base, unit_turn_axis);
                    }
                    organ_rotation.organ_axis = rotatePointAboutLine(organ_rotation.organ_axis, nullorigin, unit_turn_axis, turn_angle);
                    organ_rotation.organ_normal = rotatePointAboutLine(organ_rotation.organ_normal, nullorigin, unit_turn_axis, turn_angle);
                    organ_rotation.contact_tilt_axis = rotatePointAboutLine(organ_rotation.contact_tilt_axis, nullorigin, unit_turn_axis, turn_angle);
                    organ_rotation.collision_turn_axis = rotatePointAboutLine(organ_rotation.collision_turn_axis, nullorigin, unit_turn_axis, turn_angle);
                }
                if (context_ptr->doesObjectExist(objID_organ)) {
                    context_ptr->translateObject(objID_organ, new_base - previous_base);
                }
                organ_rotation.peduncle_axis = new_tangent;
                fbud.inflorescence_bases.at(organ) = new_base;
                plantarchitecture_ptr->fruit_contact_proxies.erase(objID_organ);
            }
        }
    }

    centerline = peduncle_node_positions;
    if (storage_index.x >= peduncle_radii.size()) {
        peduncle_radii.resize(storage_index.x + 1);
    }
    if (storage_index.y >= peduncle_radii.at(storage_index.x).size()) {
        peduncle_radii.at(storage_index.x).resize(storage_index.y + 1);
    }
    peduncle_radii.at(storage_index.x).at(storage_index.y) = peduncle_node_radii;
    if (storage_index.x < peduncle_length.size() && storage_index.y < peduncle_length.at(storage_index.x).size()) {
        peduncle_length.at(storage_index.x).at(storage_index.y) = polylineNodeArclengths(peduncle_node_positions).back();
    }

    if (build_context_geometry_peduncle) {
        context_ptr->deleteObject(fbud.peduncle_objIDs);
        fbud.peduncle_objIDs.clear();
        const uint Ndiv_peduncle_radius = std::max(uint(3), phytomer_parameters.peduncle.radial_subdivisions);
        const uint objID_peduncle = context_ptr->addTubeObject(Ndiv_peduncle_radius, peduncle_node_positions, peduncle_node_radii, getPeduncleNodeColors(peduncle_node_positions.size()));
        fbud.peduncle_objIDs.push_back(objID_peduncle);
        context_ptr->setPrimitiveData(context_ptr->getObjectPrimitiveUUIDs(objID_peduncle), "object_label", "peduncle");
        plantarchitecture_ptr->nameOrganMaterials(objID_peduncle, plantarchitecture_ptr->plant_instances.at(plantID).plant_name + "_" + parent_shoot_ptr->shoot_type_label + "_peduncle");
        if (plantarchitecture_ptr->output_object_data.at("age")) {
            context_ptr->setObjectData(objID_peduncle, "age", fbud.age);
        }
        if (plantarchitecture_ptr->output_object_data.at("rank")) {
            context_ptr->setObjectData(objID_peduncle, "rank", rank);
        }
        if (plantarchitecture_ptr->output_object_data.at("plant_name")) {
            context_ptr->setObjectData(objID_peduncle, "plant_name", plantarchitecture_ptr->plant_instances.at(plantID).plant_name);
        }
        if (plantarchitecture_ptr->output_object_data.at("peduncleID")) {
            context_ptr->setObjectData(objID_peduncle, "peduncleID", (int) objID_peduncle);
        }
    }
}

void Phytomer::moveFloralOrganToFrame(FloralBud &fbud, size_t flower_index, const helios::vec3 &organ_base, const helios::vec3 &organ_axis, const helios::vec3 &organ_normal, float scale_change) {
    plantarchitecture_ptr->invalidateOrganIndex();
    if (flower_index >= fbud.inflorescence_objIDs.size() || flower_index >= fbud.inflorescence_bases.size() || flower_index >= fbud.inflorescence_rotation.size()) {
        helios_runtime_error("ERROR (Phytomer::moveFloralOrganToFrame): Flower index " + std::to_string(flower_index) + " is out of range for a floral bud with " + std::to_string(fbud.inflorescence_objIDs.size()) + " flowers or fruit.");
    }
    const uint objID_organ = fbud.inflorescence_objIDs.at(flower_index);
    AxisRotation &organ_rotation = fbud.inflorescence_rotation.at(flower_index);
    const vec3 previous_base = fbud.inflorescence_bases.at(flower_index);
    const vec3 axis = normalize(organ_axis);
    vec3 normal = organ_normal - (organ_normal * axis) * axis;
    normal.normalize();

    // The organ's own axis is turned onto the new one by the smallest turn, and the organ is then rolled about it until its +z is on the new normal
    const vec3 previous_axis = normalize(organ_rotation.organ_axis);
    vec3 turned_normal = normalize(organ_rotation.organ_normal);
    vec3 turn_axis = cross(previous_axis, axis);
    const float turn_angle = std::atan2(turn_axis.magnitude(), previous_axis * axis);
    if (turn_axis.magnitude() < 1e-7f) {
        // In line with the new axis already, or straight against it, for which the organ's own +z is a line perpendicular to its axis to turn about
        turn_axis = turned_normal;
    }
    turn_axis.normalize();
    const bool exists = context_ptr->doesObjectExist(objID_organ);
    if (turn_angle > 1e-7f) {
        if (exists) {
            context_ptr->rotateObject(objID_organ, turn_angle, previous_base, turn_axis);
        }
        turned_normal = rotatePointAboutLine(turned_normal, nullorigin, turn_axis, turn_angle);
    }
    const float roll_angle = std::atan2(cross(turned_normal, normal) * axis, turned_normal * normal);
    if (std::fabs(roll_angle) > 1e-7f && exists) {
        context_ptr->rotateObject(objID_organ, roll_angle, previous_base, axis);
    }
    if (exists) {
        context_ptr->translateObject(objID_organ, organ_base - previous_base);
        if (scale_change != 1.f) {
            context_ptr->scaleObjectAboutPoint(objID_organ, scale_change * make_vec3(1, 1, 1), organ_base);
        }
    }
    organ_rotation.organ_axis = axis;
    organ_rotation.organ_normal = normal;
    organ_rotation.contact_tilt_axis = make_vec3(0, 0, 1);
    organ_rotation.contact_tilt_angle = 0;
    organ_rotation.collision_turn_axis = make_vec3(0, 0, 1);
    organ_rotation.collision_turn_angle = 0;
    fbud.inflorescence_bases.at(flower_index) = organ_base;
    plantarchitecture_ptr->fruit_contact_proxies.erase(objID_organ);
}

void Phytomer::setPeduncleNodePositions(uint petiole_index, uint bud_index, const std::vector<helios::vec3> &peduncle_node_positions, const std::vector<float> &peduncle_node_radii) {
    if (!peduncleHasJoint(petiole_index, bud_index)) {
        helios_runtime_error("ERROR (PlantArchitecture::setPeduncleNodePositions): Floral bud " + std::to_string(bud_index) + " of petiole " + std::to_string(petiole_index) +
                             " has no peduncle. Only a bud that is flowering or fruiting has a peduncle to prescribe.");
    }
    if (peduncle_node_positions.size() < 2) {
        helios_runtime_error("ERROR (PlantArchitecture::setPeduncleNodePositions): At least 2 node positions are required to define a peduncle, but " + std::to_string(peduncle_node_positions.size()) + " were given.");
    }
    if (peduncle_node_radii.size() != peduncle_node_positions.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPeduncleNodePositions): Number of radii (" + std::to_string(peduncle_node_radii.size()) + ") must equal the number of node positions (" +
                             std::to_string(peduncle_node_positions.size()) + ").");
    }
    for (size_t node = 0; node < peduncle_node_positions.size(); node++) {
        const vec3 &position = peduncle_node_positions.at(node);
        if (!std::isfinite(position.x) || !std::isfinite(position.y) || !std::isfinite(position.z)) {
            helios_runtime_error("ERROR (PlantArchitecture::setPeduncleNodePositions): Node position " + std::to_string(node) + " is not finite.");
        }
        if (!(peduncle_node_radii.at(node) > 0.f) || !std::isfinite(peduncle_node_radii.at(node))) {
            helios_runtime_error("ERROR (PlantArchitecture::setPeduncleNodePositions): Peduncle radius at node " + std::to_string(node) + " is " + std::to_string(peduncle_node_radii.at(node)) + ", but all radii must be greater than zero.");
        }
        if (node + 1 < peduncle_node_positions.size() && (peduncle_node_positions.at(node + 1) - position).magnitude() < 1e-9f) {
            helios_runtime_error("ERROR (PlantArchitecture::setPeduncleNodePositions): Node positions " + std::to_string(node) + " and " + std::to_string(node + 1) + " are coincident, which does not define a peduncle axis.");
        }
    }

    FloralBud &fbud = floral_buds.at(petiole_index).at(bud_index);
    // A peduncle is attached to its bud, so a first node far from the bud is a topology error rather than a placement preference
    const float attachment_distance = (peduncle_node_positions.front() - fbud.base_position).magnitude();
    const float attachment_tolerance = std::fmax(1e-3f, 2.f * getInternodeRadius(1.f));
    if (attachment_distance > attachment_tolerance) {
        helios_runtime_error("ERROR (PlantArchitecture::setPeduncleNodePositions): The first peduncle node is " + std::to_string(attachment_distance) + " m from the base of its floral bud, which exceeds the attachment tolerance of " +
                             std::to_string(attachment_tolerance) + " m. The peduncle would not be attached to the plant.");
    }
    // Seated on the bud's base exactly, with the rest of the measured path carried along
    const vec3 base_shift = fbud.base_position - peduncle_node_positions.front();
    std::vector<vec3> seated_positions = peduncle_node_positions;
    for (vec3 &position: seated_positions) {
        position += base_shift;
    }
    seated_positions.front() = fbud.base_position;

    // A swing given by fruit-branch collision avoidance is replaced by the measured path, and the tilts of the organs become part of where they are
    fbud.contact_swing_axis = make_vec3(0, 0, 1);
    fbud.contact_swing_angle = 0;
    replacePeduncleCenterline(fbud, seated_positions, peduncle_node_radii);
    for (AxisRotation &organ_rotation: fbud.inflorescence_rotation) {
        organ_rotation.contact_tilt_axis = make_vec3(0, 0, 1);
        organ_rotation.contact_tilt_angle = 0;
        organ_rotation.collision_turn_axis = make_vec3(0, 0, 1);
        organ_rotation.collision_turn_angle = 0;
    }
    fbud.peduncle_placement = FloralPlacement::PRESCRIBED;
}

void Phytomer::setPeduncleFlowerGeometry(uint petiole_index, uint bud_index, const std::vector<helios::vec3> &flower_bases, const std::vector<AxisRotation> &flower_rotations, const std::vector<float> &flower_sizes) {
    if (!peduncleHasJoint(petiole_index, bud_index)) {
        helios_runtime_error("ERROR (PlantArchitecture::setPeduncleFlowerGeometry): Floral bud " + std::to_string(bud_index) + " of petiole " + std::to_string(petiole_index) +
                             " has no peduncle. Only a bud that is flowering or fruiting has flowers or fruit to place.");
    }
    FloralBud &fbud = floral_buds.at(petiole_index).at(bud_index);
    const size_t organ_count = fbud.inflorescence_objIDs.size();
    if (flower_bases.size() != organ_count || flower_rotations.size() != organ_count || flower_sizes.size() != organ_count) {
        helios_runtime_error("ERROR (PlantArchitecture::setPeduncleFlowerGeometry): The floral bud carries " + std::to_string(organ_count) + " flowers or fruit, but " + std::to_string(flower_bases.size()) + " bases, " +
                             std::to_string(flower_rotations.size()) + " rotations and " + std::to_string(flower_sizes.size()) + " sizes were given. One of each is needed for every flower or fruit; change the number with "
                             "setPeduncleFlowerCount() first.");
    }
    const std::vector<vec3> &centerline = peduncle_vertices.at(petiole_index).at(bud_index);
    float peduncle_radius = getReconciledPeduncleRadius();
    if (petiole_index < peduncle_radii.size() && bud_index < peduncle_radii.at(petiole_index).size()) {
        for (const float radius: peduncle_radii.at(petiole_index).at(bud_index)) {
            peduncle_radius = std::max(peduncle_radius, radius);
        }
    }
    const float attachment_tolerance = std::fmax(1e-3f, 2.f * peduncle_radius);
    const std::vector<float> node_arclength = polylineNodeArclengths(centerline);
    for (size_t organ = 0; organ < organ_count; organ++) {
        const vec3 &base = flower_bases.at(organ);
        const AxisRotation &rotation = flower_rotations.at(organ);
        if (!std::isfinite(base.x) || !std::isfinite(base.y) || !std::isfinite(base.z) || !std::isfinite(rotation.pitch) || !std::isfinite(rotation.yaw) || !std::isfinite(rotation.roll)) {
            helios_runtime_error("ERROR (PlantArchitecture::setPeduncleFlowerGeometry): The base or rotation given for flower or fruit " + std::to_string(organ) + " is not finite.");
        }
        if (!(flower_sizes.at(organ) > 0.f) || !std::isfinite(flower_sizes.at(organ))) {
            helios_runtime_error("ERROR (PlantArchitecture::setPeduncleFlowerGeometry): The size given for flower or fruit " + std::to_string(organ) + " is " + std::to_string(flower_sizes.at(organ)) + ", but it must be greater than zero.");
        }
        const float s = polylineArclengthOfClosestPoint(centerline, node_arclength, base);
        const float distance = (polylinePointAtArclength(centerline, node_arclength, s) - base).magnitude();
        if (distance > attachment_tolerance) {
            helios_runtime_error("ERROR (PlantArchitecture::setPeduncleFlowerGeometry): The base given for flower or fruit " + std::to_string(organ) + " is " + std::to_string(distance) + " m from the peduncle, which exceeds the attachment tolerance of " +
                                 std::to_string(attachment_tolerance) + " m. Prescribe the peduncle's centerline first with setPeduncleNodePositions().");
        }
    }

    fbud.contact_swing_axis = make_vec3(0, 0, 1);
    fbud.contact_swing_angle = 0;
    const bool is_fruit = fbud.state == BUD_FRUITING;
    for (size_t organ = 0; organ < organ_count; organ++) {
        const vec3 &base = flower_bases.at(organ);
        const AxisRotation &rotation = flower_rotations.at(organ);
        // The rest frame: the direction t of the peduncle where the organ is attached, the horizontal h perpendicular to it, and n = t x h, built as Rz(azimuth) Ry(-elevation) acting on x, y and z
        const vec3 tangent = polylineTangentAtClosestPoint(centerline, base);
        const float horizontal = std::sqrt(tangent.x * tangent.x + tangent.y * tangent.y);
        const float azimuth = horizontal > 1e-6f ? std::atan2(tangent.y, tangent.x) : 0.f;
        const float elevation = std::atan2(tangent.z, horizontal);
        // R = Rz(azimuth) Ry(-elevation) Rz(yaw) Ry(-pitch) Rx(roll), applied to the prototype's +x and +z
        auto turn = [&](vec3 v) {
            v = rotatePointAboutLine(v, nullorigin, make_vec3(1, 0, 0), rotation.roll);
            v = rotatePointAboutLine(v, nullorigin, make_vec3(0, 1, 0), -rotation.pitch);
            v = rotatePointAboutLine(v, nullorigin, make_vec3(0, 0, 1), rotation.yaw);
            v = rotatePointAboutLine(v, nullorigin, make_vec3(0, 1, 0), -elevation);
            return rotatePointAboutLine(v, nullorigin, make_vec3(0, 0, 1), azimuth);
        };
        const vec3 organ_axis = turn(make_vec3(1, 0, 0));
        const vec3 organ_normal = turn(make_vec3(0, 0, 1));
        const float present_scale = fbud.inflorescence_base_scales.at(organ) * (is_fruit ? fbud.current_fruit_scale_factor : 1.f);
        if (!(present_scale > 0.f)) {
            helios_runtime_error("ERROR (PlantArchitecture::setPeduncleFlowerGeometry): Flower or fruit " + std::to_string(organ) + " has no size to scale from. This is a bug in the plant architecture plug-in.");
        }
        moveFloralOrganToFrame(fbud, organ, base, organ_axis, organ_normal, flower_sizes.at(organ) / present_scale);
        AxisRotation &organ_rotation = fbud.inflorescence_rotation.at(organ);
        organ_rotation.peduncle_axis = tangent;
        organ_rotation.gravity_fraction = 0;
        organ_rotation.organ_placement = FloralPlacement::PRESCRIBED;
        fbud.inflorescence_base_scales.at(organ) = flower_sizes.at(organ);
    }
    // The sizes now stand for the organs' present sizes, which are held
    if (is_fruit) {
        fbud.current_fruit_scale_factor = 1.f;
        fbud.previous_fruit_scale_factor = 1.f;
    }
    fbud.flower_sizes_prescribed = true;
    if (fbud.peduncle_placement == FloralPlacement::GROWN) {
        fbud.peduncle_placement = FloralPlacement::KEPT;
    }
}

void Phytomer::setPeduncleFlowerCount(uint petiole_index, uint bud_index, uint flower_count) {
    if (!peduncleHasJoint(petiole_index, bud_index)) {
        helios_runtime_error("ERROR (PlantArchitecture::setPeduncleFlowerCount): Floral bud " + std::to_string(bud_index) + " of petiole " + std::to_string(petiole_index) +
                             " has no peduncle. Only a bud that is flowering or fruiting has flowers or fruit to count.");
    }
    if (flower_count == 0) {
        helios_runtime_error("ERROR (PlantArchitecture::setPeduncleFlowerCount): A floral bud must carry at least one flower or fruit; to remove them, use removeFloralBud or let the bud die.");
    }
    FloralBud &fbud = floral_buds.at(petiole_index).at(bud_index);
    plantarchitecture_ptr->invalidateOrganIndex();

    // The peduncle is kept; the organs are rebuilt along it as the model places them
    FloralBudHold hold = captureFloralBudHold(fbud);
    hold.organ_bases.clear();
    hold.organ_axes.clear();
    hold.organ_normals.clear();
    hold.organ_placements.clear();
    hold.organ_base_scales.clear();
    if (hold.peduncle_placement == FloralPlacement::GROWN) {
        hold.peduncle_placement = FloralPlacement::KEPT;
    }
    for (const uint objID: fbud.inflorescence_objIDs) {
        plantarchitecture_ptr->fruit_contact_proxies.erase(objID);
    }
    context_ptr->deleteObject(fbud.inflorescence_objIDs);
    fbud.inflorescence_objIDs.clear();
    fbud.inflorescence_bases.clear();
    fbud.inflorescence_rotation.clear();
    fbud.inflorescence_base_scales.clear();
    if (build_context_geometry_peduncle) {
        context_ptr->deleteObject(fbud.peduncle_objIDs);
        fbud.peduncle_objIDs.clear();
    }
    fbud.prescribed_flower_count = flower_count;
    fbud.flower_sizes_prescribed = false;
    const float fruit_scale = fbud.current_fruit_scale_factor;
    updateInflorescence(fbud, &hold);
    // Fruit are built at full size, then scaled to the stage of growth the bud's fruit had reached
    if (fbud.state == BUD_FRUITING) {
        fbud.current_fruit_scale_factor = 1.f;
        setInflorescenceScaleFraction(fbud, fruit_scale);
    }
}


void Phytomer::setInflorescenceScaleFraction(FloralBud &fbud, float inflorescence_scale_factor_fraction) const {
    assert(inflorescence_scale_factor_fraction >= 0 && inflorescence_scale_factor_fraction <= 1);

    if (inflorescence_scale_factor_fraction == fbud.current_fruit_scale_factor) {
        return;
    }

    float delta_scale = inflorescence_scale_factor_fraction / fbud.current_fruit_scale_factor;

    fbud.current_fruit_scale_factor = inflorescence_scale_factor_fraction;

    // scale and translate flowers/fruit
    for (int inflorescence = 0; inflorescence < fbud.inflorescence_objIDs.size(); inflorescence++) {
        context_ptr->scaleObjectAboutPoint(fbud.inflorescence_objIDs.at(inflorescence), delta_scale * make_vec3(1, 1, 1), fbud.inflorescence_bases.at(inflorescence));
    }
}

void Phytomer::removeLeaf() {
    removeLeaf(nullptr);
}

void Phytomer::removeLeaf(std::vector<uint> *detached_objIDs) {
    plantarchitecture_ptr->invalidateOrganIndex();
    // parent_shoot_ptr->propagateDownstreamLeafArea( parent_shoot_ptr, this->shoot_index.x, -1.f*getLeafArea());

    this->petiole_radii.resize(0);
    //    this->petiole_vertices.resize(0);
    this->petiole_colors.resize(0);
    this->petiole_length.resize(0);
    this->petiole_length_max.resize(0);
    this->leaf_size_max.resize(0);
    this->leaf_rotation.resize(0);
    this->leaf_bases.resize(0);

    if (detached_objIDs != nullptr) {
        for (const auto &petiole_leaf_objIDs: leaf_objIDs) {
            detached_objIDs->insert(detached_objIDs->end(), petiole_leaf_objIDs.begin(), petiole_leaf_objIDs.end());
        }
    } else {
        context_ptr->deleteObject(flatten(leaf_objIDs));
    }
    leaf_objIDs.clear();
    leaf_bases.clear();
    // These are indexed in lockstep with leaf_objIDs, so they have to be cleared with it or a later leaf would be deflected against a stale prototype.
    leaf_prototype_index.clear();
    leaf_pose_prescribed.clear();
    leaf_angle_steering.clear();
    leaf_last_deformed_scale.clear();
    petiole_path_prescribed.clear();

    if (build_context_geometry_petiole) {
        const std::vector<uint> existing_petiole_objIDs = getExistingPetioleObjIDs();
        if (detached_objIDs != nullptr) {
            detached_objIDs->insert(detached_objIDs->end(), existing_petiole_objIDs.begin(), existing_petiole_objIDs.end());
        } else {
            context_ptr->deleteObject(existing_petiole_objIDs);
        }
        petiole_objIDs.clear();
    }
}

void Phytomer::deletePhytomer() {
    deletePhytomer(nullptr);
}

void Phytomer::deletePhytomer(std::vector<uint> *detached_objIDs) {
    plantarchitecture_ptr->invalidateOrganIndex();
    if (parent_shoot_ptr->plantarchitecture_ptr->skipStructuralOperationInCallback("Phytomer::deletePhytomer")) {
        return;
    }

    // Everything needed after the resize below has to be read out of *this* first: resizing
    // parent_shoot_ptr->phytomers destroys the shared_ptr that owns this Phytomer, so from that
    // point on *this* is a dangling pointer and any member read through it is a use-after-free.
    Shoot *shoot = parent_shoot_ptr;
    const int first_deleted_node = this->shoot_index.x;
    const int node_count = this->shoot_index.y;

    // prune the internode tube in the Context
    if (context_ptr->doesObjectExist(shoot->internode_tube_objID)) {
        uint tube_nodes = context_ptr->getTubeObjectNodeCount(shoot->internode_tube_objID);
        uint tube_segments = shoot->shoot_parameters.phytomer_parameters.internode.length_segments;
        uint tube_prune_index;
        if (first_deleted_node == 0) {
            tube_prune_index = 0;
        } else {
            tube_prune_index = first_deleted_node * tube_segments + 1; // note that first segment has an extra vertex
        }
        if (detached_objIDs != nullptr) {
            // Hand the removed part of the tube over instead of deleting it. Splitting moves the existing primitives into a
            // new object, so the detached piece is exactly the geometry that was drawn, and the shoot keeps the lower part.
            if (tube_prune_index == 0) {
                detached_objIDs->push_back(shoot->internode_tube_objID);
                shoot->internode_tube_objID = Shoot::no_internode_tube_objID;
            } else if (tube_prune_index < tube_nodes) {
                detached_objIDs->push_back(context_ptr->splitTubeObject(shoot->internode_tube_objID, tube_prune_index));
            }
        } else if (tube_prune_index < tube_nodes) {
            context_ptr->pruneTubeNodes(shoot->internode_tube_objID, tube_prune_index);
        }
        shoot->terminateApicalBud();
    }

    for (int node = first_deleted_node; node < node_count; node++) {
        auto &phytomer = shoot->phytomers.at(node);

        // leaves
        phytomer->removeLeaf(detached_objIDs);

        // inflorescence
        for (auto &petiole: phytomer->floral_buds) {
            for (auto &fbud: petiole) {
                if (detached_objIDs != nullptr) {
                    detached_objIDs->insert(detached_objIDs->end(), fbud.peduncle_objIDs.begin(), fbud.peduncle_objIDs.end());
                    detached_objIDs->insert(detached_objIDs->end(), fbud.inflorescence_objIDs.begin(), fbud.inflorescence_objIDs.end());
                    fbud.peduncle_objIDs.clear();
                    fbud.inflorescence_objIDs.clear();
                    fbud.inflorescence_bases.clear();
                    fbud.inflorescence_rotation.clear();
                    fbud.inflorescence_base_scales.clear();
                    continue;
                }
                for (int p = fbud.inflorescence_objIDs.size() - 1; p >= 0; p--) {
                    uint objID = fbud.inflorescence_objIDs.at(p);
                    context_ptr->deleteObject(objID);
                    fbud.inflorescence_objIDs.erase(fbud.inflorescence_objIDs.begin() + p);
                    fbud.inflorescence_bases.erase(fbud.inflorescence_bases.begin() + p);
                    // The per-fruit records run in parallel with the objects, so they go with them
                    if (p < int(fbud.inflorescence_rotation.size())) {
                        fbud.inflorescence_rotation.erase(fbud.inflorescence_rotation.begin() + p);
                    }
                    if (p < int(fbud.inflorescence_base_scales.size())) {
                        fbud.inflorescence_base_scales.erase(fbud.inflorescence_base_scales.begin() + p);
                    }
                }
                for (int p = fbud.peduncle_objIDs.size() - 1; p >= 0; p--) {
                    context_ptr->deleteObject(fbud.peduncle_objIDs);
                    context_ptr->deleteObject(fbud.inflorescence_objIDs);
                    fbud.peduncle_objIDs.clear();
                    fbud.inflorescence_objIDs.clear();
                    fbud.inflorescence_bases.clear();
                    fbud.inflorescence_rotation.clear();
                    fbud.inflorescence_base_scales.clear();
                    break;
                }
            }
        }

        // delete any child shoots
        if (shoot->childIDs.find(node) != shoot->childIDs.end()) {
            for (auto childID: shoot->childIDs.at(node)) {
                auto child_shoot = plantarchitecture_ptr->plant_instances.at(plantID).shoot_tree.at(childID);
                if (!child_shoot->isPruned()) {
                    child_shoot->phytomers.front()->deletePhytomer(detached_objIDs);
                }
            }
        }
    }

    // delete shoot arrays
    shoot->shoot_internode_radii.resize(first_deleted_node);
    shoot->shoot_internode_vertices.resize(first_deleted_node);
    shoot->phytomers.resize(first_deleted_node); // *this* is destroyed here; use 'shoot' from now on

    // The child shoots attached at the deleted nodes were just emptied by the loop above, so drop
    // them from this shoot's child list. Without this, every recursive traversal over childIDs
    // (leaf area, child volume, node updates, XML output, carbohydrate transfer) still descends
    // into shoots that have no phytomers left. The erase happens after the loop rather than inside
    // it so the map is not mutated while it is being iterated.
    for (auto it = shoot->childIDs.begin(); it != shoot->childIDs.end();) {
        if (it->first >= first_deleted_node) {
            it = shoot->childIDs.erase(it);
        } else {
            ++it;
        }
    }

    // Pruning at node 0 deletes the internode tube object outright (Tube::pruneTubeNodes() deletes
    // the object when fewer than two nodes remain). Reset the field to the sentinel rather than
    // leaving a freed object ID behind, matching pruneGroundCollisions().
    if (!shoot->context_ptr->doesObjectExist(shoot->internode_tube_objID)) {
        shoot->internode_tube_objID = Shoot::no_internode_tube_objID;
    }

    // A shoot with no phytomers left cannot grow, so its apical meristem must be dead. The
    // terminateApicalBud() call at the top of this function runs only when the internode tube
    // object exists, which it never does when internode context geometry is disabled; advanceTime()
    // would then treat the emptied shoot as growable and dereference phytomers.back() on it.
    if (shoot->phytomers.empty()) {
        shoot->terminateApicalBud();
    }

    // set the correct node index for phytomers on this shoot
    for (const auto &phytomer: shoot->phytomers) {
        phytomer->shoot_index.y = scast<int>(shoot->phytomers.size());
    }
    shoot->current_node_number = scast<int>(shoot->phytomers.size());
}

bool Phytomer::hasLeaf() const {
    return (!leaf_bases.empty() && !leaf_bases.front().empty());
}

float Phytomer::calculateDownstreamLeafArea() const {
    return parent_shoot_ptr->sumShootLeafArea(shoot_index.x);
}

Shoot::Shoot(uint plant_ID, int shoot_ID, int parent_shoot_ID, uint parent_node, uint parent_petiole_index, uint rank, const helios::vec3 &shoot_base_position, const AxisRotation &shoot_base_rotation, uint current_node_number,
             float internode_length_shoot_initial, ShootParameters &shoot_params, std::string shoot_type_label, PlantArchitecture *plant_architecture_ptr) :
    current_node_number(current_node_number), base_position(shoot_base_position), base_rotation(shoot_base_rotation), ID(shoot_ID), parent_shoot_ID(parent_shoot_ID), plantID(plant_ID), parent_node_index(parent_node), rank(rank),
    parent_petiole_index(parent_petiole_index), internode_length_max_shoot_initial(internode_length_shoot_initial), shoot_parameters(shoot_params), shoot_type_label(std::move(shoot_type_label)), plantarchitecture_ptr(plant_architecture_ptr) {
    sugar_pool_molC = 0;
    phyllochron_counter = 0;
    isdormant = true;
    gravitropic_curvature = shoot_params.gravitropic_curvature.val();


    context_ptr = plant_architecture_ptr->context_ptr;
    phyllochron_instantaneous = shoot_parameters.phyllochron_min.val();
    elongation_rate_instantaneous = shoot_parameters.elongation_rate_max.val();
    // A shoot type that does not specify a leaf expansion rate leaves it negative, meaning its leaves expand at the
    // rate its internodes elongate. Resolved here, once per shoot, so that the leaf rate is a per-shoot quantity in
    // the same way the elongation rate is, and so that a distributed leaf rate is drawn once rather than per timestep.
    const float leaf_expansion_rate_sampled = shoot_parameters.leaf_expansion_rate_max.val();
    leaf_expansion_rate_instantaneous = (leaf_expansion_rate_sampled < 0.f) ? elongation_rate_instantaneous : leaf_expansion_rate_sampled;

    if (parent_shoot_ID >= 0) {
        plant_architecture_ptr->plant_instances.at(plantID).shoot_tree.at(parent_shoot_ID)->childIDs[(int) parent_node_index].push_back(shoot_ID);
    }
}

void Shoot::buildShootPhytomers(float internode_radius, float internode_length, float internode_length_scale_factor_fraction, float leaf_scale_factor_fraction, float radius_taper) {
    if (plantarchitecture_ptr->skipStructuralOperationInCallback("Shoot::buildShootPhytomers")) {
        return;
    }
    for (int i = 0; i < current_node_number; i++) {
        // loop over phytomers to build up the shoot

        float taper = 1.f;
        if (current_node_number > 1) {
            taper = 1.f - radius_taper * float(i) / float(current_node_number - 1);
        }

        // Adding the phytomer(s) to the shoot
        appendPhytomer(internode_radius * taper, internode_length, internode_length_scale_factor_fraction, leaf_scale_factor_fraction, shoot_parameters.phytomer_parameters);
    }

    // A tapered shoot can end thinner than its type's radius_initial (the library apple scaffolds end at 2.5 mm under a 4 mm type), and the
    // phytomers it later grows at its apex are sized from that radius_initial, so the first of them stepped back up in width and girth growth
    // never removed the step. The tip it was built with therefore bounds its apical growth, together with any bound it already carries from
    // the axis it continues (appendShoot()). An untapered shoot is deliberately left unbounded: library plants build seedling stems thinner
    // than their shoot type and rely on later growth returning to radius_initial. A tip of zero, as library trunks are given, is no bound.
    const float built_tip_radius = phytomers.empty() ? 0.f : phytomers.back()->internode_radius_initial;
    if (current_node_number > 1 && radius_taper > 0.f && built_tip_radius > 0.f) {
        float &radius_cap = growth_state.internode_radius_cap;
        radius_cap = radius_cap > 0.f ? std::fmin(radius_cap, built_tip_radius) : built_tip_radius;
    }
}

int Shoot::getGrowthNodeCap() {
    if (growth_state.max_nodes_growth_cap >= 0) {
        return growth_state.max_nodes_growth_cap;
    }
    return shoot_parameters.max_nodes.val();
}

int Shoot::getGrowthNodeCapPerSeason() {
    if (growth_state.max_nodes_per_season_growth_cap >= 0) {
        return growth_state.max_nodes_per_season_growth_cap;
    }
    return shoot_parameters.max_nodes_per_season.val();
}

const std::string &Shoot::getGrowthTypeLabel() const {
    if (!growth_state.growth_type_label.empty()) {
        return growth_state.growth_type_label;
    }
    return shoot_type_label;
}

std::string Shoot::sampleChildShootType() const {
    auto shoot_ptr = this;

    // Which type a bud becomes is decided here, when the phytomer carrying it is created, and is then
    // frozen on the bud as VegetativeBud::shoot_type_label. So this is the point at which a shoot whose
    // geometry was measured has to hand over to the type governing its future growth: the parameters its
    // own wood was built with describe a measurement, and are the wrong thing for a new shoot to inherit.
    const std::string &growth_type_label = shoot_ptr->getGrowthTypeLabel();
    const ShootParameters *growth_parameters = &shoot_ptr->shoot_parameters;
    if (growth_type_label != shoot_ptr->shoot_type_label) {
        const auto &shoot_types_snapshot = plantarchitecture_ptr->plant_instances.at(plantID).shoot_types_snapshot;
        // The label was validated when the override was set, so a miss here means the shoot type was
        // removed from the plant afterwards rather than that the caller mistyped it.
        if (shoot_types_snapshot.find(growth_type_label) == shoot_types_snapshot.end()) {
            helios_runtime_error("ERROR (Shoot::sampleChildShootType): Shoot " + std::to_string(shoot_ptr->ID) + " grows as shoot type " + growth_type_label + ", which no longer exists for this plant.");
        }
        growth_parameters = &shoot_types_snapshot.at(growth_type_label);
    }

    assert(growth_parameters->child_shoot_type_labels.size() == growth_parameters->child_shoot_type_probabilities.size());

    std::string child_shoot_type_label;

    if (growth_parameters->child_shoot_type_labels.empty()) {
        // if user doesn't specify child shoot types, generate the same type by default
        child_shoot_type_label = growth_type_label;
    } else if (growth_parameters->child_shoot_type_labels.size() == 1) {
        // if only one child shoot types was specified, use it
        child_shoot_type_label = growth_parameters->child_shoot_type_labels.at(0);
    } else {
        float randf = context_ptr->randu();
        int shoot_type_index = -1;
        float cumulative_probability = 0;
        for (int s = 0; s < growth_parameters->child_shoot_type_labels.size(); s++) {
            cumulative_probability += growth_parameters->child_shoot_type_probabilities.at(s);
            if (randf < cumulative_probability) {
                shoot_type_index = s;
                break;
            }
        }
        if (shoot_type_index < 0) {
            shoot_type_index = growth_parameters->child_shoot_type_labels.size() - 1;
        }
        child_shoot_type_label = growth_type_label;
        if (shoot_type_index >= 0) {
            child_shoot_type_label = growth_parameters->child_shoot_type_labels.at(shoot_type_index);
        }
    }

    return child_shoot_type_label;
}

bool Shoot::sampleVegetativeBudBreak(uint node_index) {
    if (node_index >= phytomers.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::sampleVegetativeBudBreak): Invalid node index. Node index must be less than the number of phytomers on the shoot.");
    }

    // Read from this shoot's own parameters rather than the per-type snapshot. Every shoot is copy-constructed
    // from the snapshot when it is created and nothing writes these three fields anywhere else, so this is
    // identical in behaviour until updateGrowthPriority() diverges an individual shoot -- which is what lets a
    // dominant lateral recruit more children than its siblings and compound into a limb.
    float probability_min = shoot_parameters.vegetative_bud_break_probability_min.val();
    float probability_max = shoot_parameters.vegetative_bud_break_probability_max.val();
    float probability_decay = shoot_parameters.vegetative_bud_break_probability_decay_rate.val();

    float bud_break_probability;
    if (!shoot_parameters.growth_requires_dormancy && probability_decay < 0) {
        bud_break_probability = probability_min;
    } else if (probability_decay > 0) {
        // probability maximum at apex
        bud_break_probability = std::fmax(probability_min, probability_max - probability_decay * float(this->current_node_number - node_index - 1));
    } else if (probability_decay < 0) {
        // probability maximum at base
        bud_break_probability = std::fmax(probability_min, probability_max - fabs(probability_decay) * float(node_index));
    } else {
        if (probability_decay == 0.f) {
            bud_break_probability = probability_min;
        } else {
            bud_break_probability = probability_max;
        }
    }

    bool bud_break = true;
    if (context_ptr->randu() > bud_break_probability) {
        bud_break = false;
    }

    return bud_break;
}

uint Shoot::sampleEpicormicShoot(float dt, std::vector<float> &epicormic_positions_fraction) const {
    std::string epicormic_shoot_label = plantarchitecture_ptr->plant_instances.at(this->plantID).epicormic_shoot_probability_perlength_per_day.first;

    if (epicormic_shoot_label.empty()) {
        return 0;
    }

    float epicormic_probability = plantarchitecture_ptr->plant_instances.at(this->plantID).epicormic_shoot_probability_perlength_per_day.second;

    if (epicormic_probability == 0) {
        return 0;
    }

    uint Nshoots = 0;

    epicormic_positions_fraction.clear();

    float shoot_length = this->calculateShootLength();

    float time = dt;
    while (time > 0) {
        float dta = std::min(time, 1.f);

        float shoot_fraction = context_ptr->randu();

        float elevation = fabs(getShootAxisVector(shoot_fraction).z);

        bool new_shoot = uint((epicormic_probability * shoot_length * dta * elevation > context_ptr->randu()));

        Nshoots += uint(new_shoot);

        if (new_shoot) {
            epicormic_positions_fraction.push_back(shoot_fraction);
        }

        time -= dta;
    }

    assert(epicormic_positions_fraction.size() == Nshoots);

    return Nshoots;
}

uint PlantArchitecture::addBaseStemShoot(uint plantID, uint current_node_number, const AxisRotation &base_rotation, float internode_radius, float internode_length_max, float internode_length_scale_factor_fraction, float leaf_scale_factor_fraction,
                                         float radius_taper, const std::string &shoot_type_label) {
    rejectStructuralOperationInCallback("addBaseStemShoot");
    StructuralOperationScope structural_operation_scope(this);
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::addBaseStemShoot): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    } else if (plant_instances.at(plantID).shoot_types_snapshot.find(shoot_type_label) == plant_instances.at(plantID).shoot_types_snapshot.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::addBaseStemShoot): Shoot type with label of " + shoot_type_label + " does not exist.");
    }

    auto shoot_tree_ptr = &plant_instances.at(plantID).shoot_tree;

    auto shoot_parameters = plant_instances.at(plantID).shoot_types_snapshot.at(shoot_type_label);
    validateShootTypes(shoot_parameters, plant_instances.at(plantID).shoot_types_snapshot);

    if (current_node_number > shoot_parameters.max_nodes.val()) {
        helios_runtime_error("ERROR (PlantArchitecture::addBaseStemShoot): Cannot add shoot with " + std::to_string(current_node_number) + " nodes since the specified max node number is " + std::to_string(shoot_parameters.max_nodes.val()) + ".");
    }

    uint shootID = shoot_tree_ptr->size();
    vec3 base_position = plant_instances.at(plantID).base_position;

    // Create the new shoot
    auto *shoot_new = (new Shoot(plantID, shootID, -1, 0, 0, 0, base_position, base_rotation, current_node_number, internode_length_max, shoot_parameters, shoot_type_label, this));
    shoot_tree_ptr->emplace_back(shoot_new);

    // Build phytomer geometry
    shoot_new->buildShootPhytomers(internode_radius, internode_length_max, internode_length_scale_factor_fraction, leaf_scale_factor_fraction, radius_taper);

    return shootID;
}

uint PlantArchitecture::appendShoot(uint plantID, int parent_shoot_ID, uint current_node_number, const AxisRotation &base_rotation, float internode_radius, float internode_length_max, float internode_length_scale_factor_fraction,
                                    float leaf_scale_factor_fraction, float radius_taper, const std::string &shoot_type_label) {
    rejectStructuralOperationInCallback("appendShoot");
    StructuralOperationScope structural_operation_scope(this);
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::appendShoot): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    } else if (plant_instances.at(plantID).shoot_types_snapshot.find(shoot_type_label) == plant_instances.at(plantID).shoot_types_snapshot.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::appendShoot): Shoot type with label of " + shoot_type_label + " does not exist.");
    }

    auto shoot_tree_ptr = &plant_instances.at(plantID).shoot_tree;

    auto shoot_parameters = plant_instances.at(plantID).shoot_types_snapshot.at(shoot_type_label);
    validateShootTypes(shoot_parameters, plant_instances.at(plantID).shoot_types_snapshot);

    if (shoot_tree_ptr->empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::appendShoot): Cannot append shoot to empty shoot. You must call addBaseStemShoot() first for each plant.");
    } else if (parent_shoot_ID >= int(shoot_tree_ptr->size())) {
        helios_runtime_error("ERROR (PlantArchitecture::appendShoot): Parent with ID of " + std::to_string(parent_shoot_ID) + " does not exist.");
    } else if (current_node_number > shoot_parameters.max_nodes.val()) {
        helios_runtime_error("ERROR (PlantArchitecture::appendShoot): Cannot add shoot with " + std::to_string(current_node_number) + " nodes since the specified max node number is " + std::to_string(shoot_parameters.max_nodes.val()) + ".");
    } else if (shoot_tree_ptr->at(parent_shoot_ID)->phytomers.empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::appendShoot): Parent shoot with ID of " + std::to_string(parent_shoot_ID) +
                             " has no phytomers, so there is no node to append to. A shoot pruned at node 0 is left in this state.");
    }

    // stop parent shoot from producing new phytomers at the apex
    // Record the truncation as this shoot's growth cap, which is what the growth model reads. The
    // parameter is still written as well: it also feeds the shoot_max_nodes argument of
    // phytomer_creation_function and Phytomer::shoot_index.z, and several library species (maize,
    // sorghum, butter lettuce) size organs from that value, so silently changing what they see would be
    // a cross-species behaviour change for no benefit here.
    shoot_tree_ptr->at(parent_shoot_ID)->growth_state.max_nodes_growth_cap = static_cast<int>(shoot_tree_ptr->at(parent_shoot_ID)->current_node_number);
    shoot_tree_ptr->at(parent_shoot_ID)->shoot_parameters.max_nodes = shoot_tree_ptr->at(parent_shoot_ID)->current_node_number;
    shoot_tree_ptr->at(parent_shoot_ID)->terminateApicalBud(); // meristem should not keep growing after appending shoot

    // accumulate all the values that will be passed to Shoot constructor
    int appended_shootID = int(shoot_tree_ptr->size());
    uint parent_node = shoot_tree_ptr->at(parent_shoot_ID)->current_node_number - 1;
    uint rank = shoot_tree_ptr->at(parent_shoot_ID)->rank;
    // Seat the base on the parent's node tip, which is exactly where Shoot::updateShootNodes() re-derives
    // it for an axis continuation. Seating it short of the tip instead means the first timestep of growth
    // rigidly shifts the shoot: the shape survives but the whole continuation visibly jumps.
    vec3 base_position = shoot_tree_ptr->at(parent_shoot_ID)->shoot_internode_vertices.back().back();

    // Create the new shoot
    auto *shoot_new = (new Shoot(plantID, appended_shootID, parent_shoot_ID, parent_node, 0, rank, base_position, base_rotation, current_node_number, internode_length_max, shoot_parameters, shoot_type_label, this));
    // This shoot continues the parent's axis rather than branching off its side, so Shoot::updateShootNodes()
    // must seat its base on the axis rather than displacing it outward the way it does a lateral branch.
    shoot_new->is_axis_continuation = true;
    // A continuation is the same axis carried on, so a bound on how thick the parent may grow at its apex carries on with it. Without this the shoot's later phytomers
    // returned to the shoot type's radius_initial, and the axis stepped up in width at the join.
    shoot_new->growth_state.internode_radius_cap = shoot_tree_ptr->at(parent_shoot_ID)->growth_state.internode_radius_cap;
    shoot_tree_ptr->emplace_back(shoot_new);

    // Build phytomer geometry
    shoot_new->buildShootPhytomers(internode_radius, internode_length_max, internode_length_scale_factor_fraction, leaf_scale_factor_fraction, radius_taper);

    return appended_shootID;
}

uint PlantArchitecture::addChildShoot(uint plantID, int parent_shoot_ID, uint parent_node_index, uint current_node_number, const AxisRotation &shoot_base_rotation, float internode_radius, float internode_length_max,
                                      float internode_length_scale_factor_fraction, float leaf_scale_factor_fraction, float radius_taper, const std::string &shoot_type_label, uint petiole_index) {
    rejectStructuralOperationInCallback("addChildShoot");
    StructuralOperationScope structural_operation_scope(this);
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::addChildShoot): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    } else if (plant_instances.at(plantID).shoot_types_snapshot.find(shoot_type_label) == plant_instances.at(plantID).shoot_types_snapshot.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::addChildShoot): Shoot type with label of " + shoot_type_label + " does not exist.");
    }

    auto shoot_tree_ptr = &plant_instances.at(plantID).shoot_tree;

    if (parent_shoot_ID <= -1 || parent_shoot_ID >= shoot_tree_ptr->size()) {
        helios_runtime_error("ERROR (PlantArchitecture::addChildShoot): Parent with ID of " + std::to_string(parent_shoot_ID) + " does not exist.");
    } else if (shoot_tree_ptr->at(parent_shoot_ID)->phytomers.size() <= parent_node_index) {
        helios_runtime_error("ERROR (PlantArchitecture::addChildShoot): Parent shoot does not have a node " + std::to_string(parent_node_index) + ".");
    }

    // accumulate all the values that will be passed to Shoot constructor
    auto shoot_parameters = plant_instances.at(plantID).shoot_types_snapshot.at(shoot_type_label);
    validateShootTypes(shoot_parameters, plant_instances.at(plantID).shoot_types_snapshot);
    uint parent_rank = (int) shoot_tree_ptr->at(parent_shoot_ID)->rank;
    int childID = int(shoot_tree_ptr->size());

    // Calculate the position of the shoot base
    const auto parent_shoot_ptr = shoot_tree_ptr->at(parent_shoot_ID);

    vec3 shoot_base_position = parent_shoot_ptr->shoot_internode_vertices.at(parent_node_index).back();

    // Shift the shoot base position outward by the parent internode radius, so the child emerges from
    // the surface of the parent rather than from inside it. Shoot::updateShootNodes() re-applies this
    // same offset whenever the parent's nodes are rebuilt, and resolves the direction through the same
    // helper so the two cannot drift apart.
    const vec3 parent_internode_axis = parent_shoot_ptr->phytomers.at(parent_node_index)->getInternodeAxisVector(1.f);
    const vec3 axis_vector = childShootOutwardAxis(parent_shoot_ptr, parent_node_index, petiole_index, parent_internode_axis, shoot_base_rotation);
    shoot_base_position += 0.9f * axis_vector * parent_shoot_ptr->phytomers.at(parent_node_index)->getInternodeRadius(1.f);

    // Create the new shoot
    auto *shoot_new = (new Shoot(plantID, childID, parent_shoot_ID, parent_node_index, petiole_index, parent_rank + 1, shoot_base_position, shoot_base_rotation, current_node_number, internode_length_max, shoot_parameters, shoot_type_label, this));
    shoot_tree_ptr->emplace_back(shoot_new);

    // Build phytomer geometry
    shoot_new->buildShootPhytomers(internode_radius, internode_length_max, internode_length_scale_factor_fraction, leaf_scale_factor_fraction, radius_taper);

    return childID;
}

uint PlantArchitecture::addShootFromNodePositions(uint plantID, int parent_shoot_ID, uint parent_node_index, const std::vector<helios::vec3> &internode_node_positions, const std::vector<float> &internode_radii,
                                                  const std::string &shoot_type_label, uint petiole_index) {
    // Building and growing with the same type is the historical behavior, and remains correct whenever
    // the measured geometry and the growth model agree about the shoot.
    return addShootFromNodePositions(plantID, parent_shoot_ID, parent_node_index, internode_node_positions, internode_radii, shoot_type_label, shoot_type_label, petiole_index);
}

uint PlantArchitecture::addShootFromNodePositions(uint plantID, int parent_shoot_ID, uint parent_node_index, const std::vector<helios::vec3> &internode_node_positions, const std::vector<float> &internode_radii,
                                                  const std::string &shoot_type_label, const std::string &growth_shoot_type_label, uint petiole_index) {
    return prescribedShoot(plantID, parent_shoot_ID, parent_node_index, internode_node_positions, internode_radii, shoot_type_label, growth_shoot_type_label, petiole_index, false, "addShootFromNodePositions");
}

uint PlantArchitecture::appendShootFromNodePositions(uint plantID, int parent_shoot_ID, const std::vector<helios::vec3> &internode_node_positions, const std::vector<float> &internode_radii, const std::string &shoot_type_label) {
    return prescribedShoot(plantID, parent_shoot_ID, 0, internode_node_positions, internode_radii, shoot_type_label, shoot_type_label, 0, true, "appendShootFromNodePositions");
}

uint PlantArchitecture::appendShootFromNodePositions(uint plantID, int parent_shoot_ID, const std::vector<helios::vec3> &internode_node_positions, const std::vector<float> &internode_radii, const std::string &shoot_type_label,
                                                     const std::string &growth_shoot_type_label) {
    return prescribedShoot(plantID, parent_shoot_ID, 0, internode_node_positions, internode_radii, shoot_type_label, growth_shoot_type_label, 0, true, "appendShootFromNodePositions");
}

uint PlantArchitecture::prescribedShoot(uint plantID, int parent_shoot_ID, uint parent_node_index, const std::vector<helios::vec3> &internode_node_positions, const std::vector<float> &internode_radii,
                                        const std::string &shoot_type_label, const std::string &growth_shoot_type_label, uint petiole_index, bool continues_parent_axis, const std::string &caller) {
    rejectStructuralOperationInCallback(caller);
    StructuralOperationScope structural_operation_scope(this);
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::" + caller + "): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    } else if (plant_instances.at(plantID).shoot_types_snapshot.find(shoot_type_label) == plant_instances.at(plantID).shoot_types_snapshot.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::" + caller + "): Shoot type with label of " + shoot_type_label + " does not exist.");
    } else if (plant_instances.at(plantID).shoot_types_snapshot.find(growth_shoot_type_label) == plant_instances.at(plantID).shoot_types_snapshot.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::" + caller + "): Growth shoot type with label of " + growth_shoot_type_label + " does not exist.");
    }

    if (internode_node_positions.size() < 2) {
        helios_runtime_error("ERROR (PlantArchitecture::" + caller + "): At least 2 node positions are required to define a shoot, but " + std::to_string(internode_node_positions.size()) + " were given.");
    } else if (internode_radii.size() != internode_node_positions.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::" + caller + "): Number of radii (" + std::to_string(internode_radii.size()) + ") must equal the number of node positions (" + std::to_string(internode_node_positions.size()) +
                             ").");
    }

    for (size_t node = 0; node < internode_radii.size(); node++) {
        if (internode_radii.at(node) <= 0.f) {
            helios_runtime_error("ERROR (PlantArchitecture::" + caller + "): Internode radius at node " + std::to_string(node) + " is " + std::to_string(internode_radii.at(node)) +
                                 ", but all radii must be greater than zero.");
        }
    }

    // Coincident nodes would give an internode with no direction, leaving the axis -- and every petiole and
    // leaf oriented from it -- undefined.
    for (size_t node = 0; node + 1 < internode_node_positions.size(); node++) {
        const float internode_length = (internode_node_positions.at(node + 1) - internode_node_positions.at(node)).magnitude();
        if (internode_length < 1e-9f) {
            helios_runtime_error("ERROR (PlantArchitecture::" + caller + "): Node positions " + std::to_string(node) + " and " + std::to_string(node + 1) +
                                 " are coincident (separation of " + std::to_string(internode_length) + " m), which does not define an internode axis.");
        }
    }

    auto shoot_tree_ptr = &plant_instances.at(plantID).shoot_tree;

    auto shoot_parameters = plant_instances.at(plantID).shoot_types_snapshot.at(shoot_type_label);
    validateShootTypes(shoot_parameters, plant_instances.at(plantID).shoot_types_snapshot);

    const uint node_count = internode_node_positions.size() - 1;
    if (node_count > shoot_parameters.max_nodes.val()) {
        helios_runtime_error("ERROR (PlantArchitecture::" + caller + "): Cannot add shoot with " + std::to_string(node_count) + " nodes since the specified max node number is " +
                             std::to_string(shoot_parameters.max_nodes.val()) + ".");
    }

    uint rank = 0;
    vec3 shoot_base_position = internode_node_positions.front();

    if (parent_shoot_ID >= 0) {
        if (parent_shoot_ID >= int(shoot_tree_ptr->size())) {
            helios_runtime_error("ERROR (PlantArchitecture::" + caller + "): Parent with ID of " + std::to_string(parent_shoot_ID) + " does not exist.");
        } else if (shoot_tree_ptr->at(parent_shoot_ID)->phytomers.size() <= parent_node_index) {
            helios_runtime_error("ERROR (PlantArchitecture::" + caller + "): Parent shoot does not have a node " + std::to_string(parent_node_index) + ".");
        }

        const auto parent_shoot_ptr = shoot_tree_ptr->at(parent_shoot_ID);
        if (continues_parent_axis) {
            if (parent_shoot_ptr->phytomers.empty()) {
                helios_runtime_error("ERROR (PlantArchitecture::" + caller + "): Parent shoot with ID of " + std::to_string(parent_shoot_ID) + " has no phytomers, so there is no node to append to.");
            }
            // A continuation carries on from the parent's last node, whichever node the caller named
            parent_node_index = parent_shoot_ptr->current_node_number - 1;
        }
        const vec3 attachment_node = parent_shoot_ptr->shoot_internode_vertices.at(parent_node_index).back();
        const float parent_radius = parent_shoot_ptr->phytomers.at(parent_node_index)->getInternodeRadius(1.f);

        // The base is seated on the parent below, so a caller whose first node is far from the attachment
        // point has a topology error rather than a placement preference. Accept either the parent's axis
        // point or a point on its surface, and reject anything that would silently become a detached branch.
        const float attachment_distance = (internode_node_positions.front() - attachment_node).magnitude();
        const float attachment_tolerance = std::fmax(1e-3f, 2.f * parent_radius);
        if (attachment_distance > attachment_tolerance) {
            helios_runtime_error("ERROR (PlantArchitecture::" + caller + "): The first node position is " + std::to_string(attachment_distance) + " m from node " + std::to_string(parent_node_index) + " of shoot " +
                                 std::to_string(parent_shoot_ID) + ", which exceeds the attachment tolerance of " + std::to_string(attachment_tolerance) + " m. The shoot would not be connected to its parent.");
        }

        rank = continues_parent_axis ? parent_shoot_ptr->rank : parent_shoot_ptr->rank + 1;

        // Seat the base exactly where Shoot::updateShootNodes() will re-derive it, resolving the direction
        // through the same helper addChildShoot() uses. Computing it any other way means the first timestep
        // moves the shoot; the prescribed shape is preserved either way, since that correction is a rigid
        // translation, but the branch would visibly shift the moment the plant grows.
        const vec3 parent_internode_axis = parent_shoot_ptr->phytomers.at(parent_node_index)->getInternodeAxisVector(1.f);
        const vec3 axis_vector = childShootOutwardAxis(parent_shoot_ptr, parent_node_index, petiole_index, parent_internode_axis, make_AxisRotation(0, 0, 0));
        shoot_base_position = attachment_node + 0.9f * axis_vector * parent_radius;

        if (continues_parent_axis) {
            // The same axis carried on, as appendShoot() builds one: the base is the parent's own tip, on its axis, which is where Shoot::updateShootNodes() re-derives it for a continuation. Seated on
            // the parent's surface as a lateral is, a measured stem built on from a measured hypocotyl stood nearly a stem radius beside it, with a step in the tube where the two met.
            shoot_base_position = attachment_node;
            // The parent's apex is what the new shoot grows from, so the parent stops there, as in appendShoot()
            parent_shoot_ptr->growth_state.max_nodes_growth_cap = static_cast<int>(parent_shoot_ptr->current_node_number);
            parent_shoot_ptr->shoot_parameters.max_nodes = parent_shoot_ptr->current_node_number;
            parent_shoot_ptr->terminateApicalBud();
        }
    } else if (continues_parent_axis) {
        helios_runtime_error("ERROR (PlantArchitecture::" + caller + "): A parent shoot is required: there is no axis to continue. Use addShootFromNodePositions() with a parent of -1 for a base stem.");
    }

    // The whole polyline is translated onto the seated base, so relative geometry -- directions, internode
    // lengths, curvature -- is preserved exactly and only the absolute position changes.
    const vec3 base_shift = shoot_base_position - internode_node_positions.front();

    // Growth adds new phytomers at the tip using the length the shoot was created with, so derive it from
    // the measured internodes rather than leaving it at zero.
    float total_length = 0.f;
    for (uint node = 0; node < node_count; node++) {
        total_length += (internode_node_positions.at(node + 1) - internode_node_positions.at(node)).magnitude();
    }
    const float mean_internode_length = total_length / float(node_count);

    const uint shootID = shoot_tree_ptr->size();

    auto *shoot_new = (new Shoot(plantID, shootID, parent_shoot_ID, parent_node_index, petiole_index, rank, shoot_base_position, make_AxisRotation(0, 0, 0), node_count, mean_internode_length, shoot_parameters, shoot_type_label, this));
    shoot_new->is_axis_continuation = continues_parent_axis;
    if (continues_parent_axis) {
        // As in appendShoot(): the bound on the parent's apical growth carries on along the continued axis.
        shoot_new->growth_state.internode_radius_cap = shoot_tree_ptr->at(parent_shoot_ID)->growth_state.internode_radius_cap;
    }
    shoot_tree_ptr->emplace_back(shoot_new);

    // Record what governs this shoot's future BEFORE the phytomers are appended below. That loop creates
    // the axillary vegetative buds, and Shoot::sampleChildShootType() stamps each one with the type it
    // will become at that moment -- so a growth type recorded afterwards would leave every bud on the
    // measured wood carrying the build type, and new growth would follow the measurement's parameters
    // with nothing to indicate anything was wrong.
    shoot_new->growth_state.geometry_is_prescribed = true;
    if (growth_shoot_type_label != shoot_type_label) {
        auto growth_parameters = plant_instances.at(plantID).shoot_types_snapshot.at(growth_shoot_type_label);
        validateShootTypes(growth_parameters, plant_instances.at(plantID).shoot_types_snapshot);

        shoot_new->growth_state.growth_type_label = growth_shoot_type_label;

        // The measured wood is as long as it was measured to be, so a branch already longer than the
        // growth type's maximum is a fact about the plant rather than a caller error: it simply stops
        // extending instead of being rejected.
        shoot_new->growth_state.max_nodes_growth_cap = std::max(static_cast<int>(node_count), growth_parameters.max_nodes.val());
        shoot_new->growth_state.max_nodes_per_season_growth_cap = growth_parameters.max_nodes_per_season.val();

        // The Shoot constructor latches gravitropic curvature from the type it was built with, which for
        // a reconstruction is zero so the measured path is not fought. New phytomers at the tip are bent
        // by this value, so leaving it at the build type's zero is what made grown wood come out straight.
        shoot_new->gravitropic_curvature = growth_parameters.gravitropic_curvature.val();
    }

    for (uint node = 0; node < node_count; node++) {
        PrescribedInternode prescribed_internode;
        prescribed_internode.base_node = internode_node_positions.at(node) + base_shift;
        prescribed_internode.tip_node = internode_node_positions.at(node + 1) + base_shift;
        prescribed_internode.base_radius = internode_radii.at(node);
        prescribed_internode.tip_radius = internode_radii.at(node + 1);

        shoot_new->appendPhytomerFromNodePositions(prescribed_internode, shoot_parameters.phytomer_parameters);
    }

    return shootID;
}

uint PlantArchitecture::addEpicormicShoot(uint plantID, int parent_shoot_ID, float parent_position_fraction, uint current_node_number, float zenith_perturbation_degrees, float internode_radius, float internode_length_max,
                                          float internode_length_scale_factor_fraction, float leaf_scale_factor_fraction, float radius_taper, const std::string &shoot_type_label) {
    rejectStructuralOperationInCallback("addEpicormicShoot");
    StructuralOperationScope structural_operation_scope(this);
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::addEpicormicShoot): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    } else if (plant_instances.at(plantID).shoot_types_snapshot.find(shoot_type_label) == plant_instances.at(plantID).shoot_types_snapshot.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::addEpicormicShoot): Shoot type with label of " + shoot_type_label + " does not exist.");
    }

    auto &parent_shoot = plant_instances.at(plantID).shoot_tree.at(parent_shoot_ID);

    uint parent_node_index = 0;
    if (parent_position_fraction > 0) {
        parent_node_index = std::ceil(parent_position_fraction * float(parent_shoot->phytomers.size())) - 1;
    }

    vec3 axis_vector;
    if (plant_instances.at(plantID).shoot_tree.at(parent_shoot_ID)->phytomers.at(parent_node_index)->petiole_vertices.empty()) {
        // No petioles - use internode axis instead
        axis_vector = plant_instances.at(plantID).shoot_tree.at(parent_shoot_ID)->phytomers.at(parent_node_index)->getInternodeAxisVector(1.f);
    } else {
        axis_vector = plant_instances.at(plantID).shoot_tree.at(parent_shoot_ID)->phytomers.at(parent_node_index)->getPetioleAxisVector(0, 0);
    }

    //\todo Figuring out how to set this correctly to make the shoot vertical, which avoids having to write a child shoot function.
    AxisRotation base_rotation = make_AxisRotation(0, acos_safe(axis_vector.z), 0);

    // An epicormic shoot is never thicker than the internode it emerges from, neither at birth nor at any phytomer it grows later. The bearing internode's current radius is
    // used rather than the radius it was created at, since epicormic shoots break from old wood that has thickened since. Read before addChildShoot(), which can grow the
    // shoot tree and invalidate the parent_shoot reference.
    const float bearing_internode_radius = parent_shoot->shoot_internode_radii.at(parent_node_index).back();
    const bool bearing_radius_is_bound = bearing_internode_radius > 0.f;
    if (bearing_radius_is_bound) {
        internode_radius = std::fmin(internode_radius, bearing_internode_radius);
    }

    const uint childID = addChildShoot(plantID, parent_shoot_ID, parent_node_index, current_node_number, base_rotation, internode_radius, internode_length_max, internode_length_scale_factor_fraction, leaf_scale_factor_fraction, radius_taper,
                                       shoot_type_label, 0);
    // Shoot::buildShootPhytomers() has already bounded a tapered epicormic shoot at its built tip; the tighter of that and the bearing internode applies.
    if (bearing_radius_is_bound) {
        float &radius_cap = plant_instances.at(plantID).shoot_tree.at(childID)->growth_state.internode_radius_cap;
        radius_cap = radius_cap > 0.f ? std::fmin(radius_cap, bearing_internode_radius) : bearing_internode_radius;
    }
    return childID;
}

void PlantArchitecture::validateShootTypes(ShootParameters &shoot_parameters, const std::map<std::string, ShootParameters> &shoot_types_ref) const {
    assert(shoot_parameters.child_shoot_type_probabilities.size() == shoot_parameters.child_shoot_type_labels.size());

    for (int ind = shoot_parameters.child_shoot_type_labels.size() - 1; ind >= 0; ind--) {
        if (shoot_types_ref.find(shoot_parameters.child_shoot_type_labels.at(ind)) == shoot_types_ref.end()) {
            shoot_parameters.child_shoot_type_labels.erase(shoot_parameters.child_shoot_type_labels.begin() + ind);
            shoot_parameters.child_shoot_type_probabilities.erase(shoot_parameters.child_shoot_type_probabilities.begin() + ind);
        }
    }
}

int PlantArchitecture::appendPhytomerToShoot(uint plantID, uint shootID, const PhytomerParameters &phytomer_parameters, float internode_radius, float internode_length_max, float internode_length_scale_factor_fraction,
                                             float leaf_scale_factor_fraction) {
    rejectStructuralOperationInCallback("appendPhytomerToShoot");
    StructuralOperationScope structural_operation_scope(this);
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::appendPhytomerToShoot): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    auto shoot_tree_ptr = &plant_instances.at(plantID).shoot_tree;

    if (shootID >= shoot_tree_ptr->size()) {
        helios_runtime_error("ERROR (PlantArchitecture::appendPhytomerToShoot): Parent with ID of " + std::to_string(shootID) + " does not exist.");
    }

    auto current_shoot_ptr = plant_instances.at(plantID).shoot_tree.at(shootID);

    int pID = current_shoot_ptr->appendPhytomer(internode_radius, internode_length_max, internode_length_scale_factor_fraction, leaf_scale_factor_fraction, phytomer_parameters);

    current_shoot_ptr->current_node_number++;
    current_shoot_ptr->nodes_this_season++;

    for (auto &phytomers: current_shoot_ptr->phytomers) {
        phytomers->shoot_index.y = current_shoot_ptr->current_node_number;
    }

    // If this shoot reached max nodes, add a terminal floral bud if max_terminal_floral_buds > 0
    if (current_shoot_ptr->current_node_number == current_shoot_ptr->getGrowthNodeCap()) {
        if (!current_shoot_ptr->shoot_parameters.flowers_require_dormancy && current_shoot_ptr->shoot_parameters.max_terminal_floral_buds.val() > 0) {
            const PhytomerParameters::InflorescenceParameters &inflorescence_parameters = current_shoot_ptr->shoot_parameters.phytomer_parameters.inflorescence;

            if (current_shoot_ptr->shoot_parameters.terminal_inflorescence_follows_phenology) {
                // The bud is left active, so advanceTime() takes it through the enabled reproductive stages as it does an axillary bud, and the inflorescence emerges only once the first of them is reached.
                // That has to be reachable: an active bud whose every first stage is disabled never leaves BUD_ACTIVE, and the shoot would end without an inflorescence and without any sign of why.
                const PlantInstance &plant_instance = plant_instances.at(plantID);
                const bool has_flower = inflorescence_parameters.flower_prototype_function != nullptr;
                const bool has_fruit = inflorescence_parameters.fruit_prototype_function != nullptr;
                const bool reaches_flower = has_flower && (plant_instance.dd_to_flower_initiation >= 0.f || plant_instance.dd_to_flower_opening >= 0.f);
                const bool reaches_fruit = has_fruit && plant_instance.dd_to_flower_initiation < 0.f && (plant_instance.dd_to_flower_opening < 0.f || !has_flower) && plant_instance.dd_to_fruit_set >= 0.f;
                if (!reaches_flower && !reaches_fruit) {
                    helios_runtime_error("ERROR (PlantArchitecture::appendPhytomerToShoot): Shoot " + std::to_string(shootID) + " of plant " + std::to_string(plantID) +
                                         " reached its last node, and its shoot type sets ShootParameters::terminal_inflorescence_follows_phenology, but no phenological stage that its terminal floral bud could "
                                         "pass to is enabled, so its inflorescence would never form. Enable time_to_flower_initiation or time_to_flower_opening (shoot types with a flower prototype) or "
                                         "time_to_fruit_set (with the earlier stages skipped) in setPlantPhenologicalThresholds() before the plant reaches its last node, or set "
                                         "terminal_inflorescence_follows_phenology to false.");
                }
                current_shoot_ptr->addTerminalFloralBud();
                for (auto &fbuds: current_shoot_ptr->phytomers.back()->floral_buds) {
                    for (auto &fbud: fbuds) {
                        if (fbud.isterminal) {
                            // Through setFloralBudState() so that the bud draws its flowering delay
                            current_shoot_ptr->phytomers.back()->setFloralBudState(BUD_ACTIVE, fbud);
                        }
                    }
                }
                return pID;
            }

            current_shoot_ptr->addTerminalFloralBud();
            BudState state;
            if (current_shoot_ptr->shoot_parameters.phytomer_parameters.inflorescence.flower_prototype_function != nullptr) {
                state = BUD_FLOWER_CLOSED;
            } else if (current_shoot_ptr->shoot_parameters.phytomer_parameters.inflorescence.fruit_prototype_function != nullptr) {
                state = BUD_FRUITING;
            } else {
                return pID;
            }
            for (auto &fbuds: current_shoot_ptr->phytomers.back()->floral_buds) {
                for (auto &fbud: fbuds) {
                    if (fbud.isterminal) {
                        fbud.state = state;
                        current_shoot_ptr->phytomers.back()->updateInflorescence(fbud);
                        if (state == BUD_FRUITING) {
                            // Set here directly rather than through Phytomer::setFloralBudState(), so the draw that function makes at fruit set is made here
                            fbud.fruit_maturity_delay = samplePhenologicalDelay(plant_instances.at(plantID).fruit_maturity_duration);
                            // Likewise the bud's inflorescence maturity period, from the phytomer that carries it
                            fbud.dd_to_inflorescence_maturity = current_shoot_ptr->phytomers.back()->phytomer_parameters.inflorescence.inflorescence_maturity_period.val();
                        }
                        if (state == BUD_FRUITING && fbud.dd_to_inflorescence_maturity != 0.f) {
                            // Initialize the fruit at 25% scale so it grows in gradually, matching the behavior of
                            // setFloralBudState(). Without this, current_fruit_scale_factor remains at its default of 1.0
                            // and the fruit/panicle is created at full size, then abruptly snaps down to 25% on the first
                            // fruit-growth step before regrowing.
                            current_shoot_ptr->phytomers.back()->setInflorescenceScaleFraction(fbud, 0.25f);
                        }
                    }
                }
            }
        }
    }

    // If this shoot reached the max nodes for the season, add a dormant floral bud and make terminal vegetative bud dormant
    else if (current_shoot_ptr->nodes_this_season >= current_shoot_ptr->getGrowthNodeCapPerSeason()) {
        if (!current_shoot_ptr->shoot_parameters.flowers_require_dormancy && current_shoot_ptr->shoot_parameters.max_terminal_floral_buds.val() > 0) {
            current_shoot_ptr->addTerminalFloralBud();
            for (auto &fbuds: current_shoot_ptr->phytomers.back()->floral_buds) {
                for (auto &fbud: fbuds) {
                    if (fbud.isterminal) {
                        fbud.state = BUD_DORMANT;
                        current_shoot_ptr->phytomers.back()->updateInflorescence(fbud);
                    }
                }
            }
        }
        current_shoot_ptr->phytomers.at(pID)->isdormant = true;
    }

    return pID;
}

void PlantArchitecture::enableEpicormicChildShoots(uint plantID, const std::string &epicormic_shoot_type_label, float epicormic_probability_perlength_perday) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::enableEpicormicChildShoots): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    } else if (plant_instances.at(plantID).shoot_types_snapshot.find(epicormic_shoot_type_label) == plant_instances.at(plantID).shoot_types_snapshot.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::enableEpicormicChildShoots): Shoot type with label of " + epicormic_shoot_type_label + " does not exist.");
    } else if (epicormic_probability_perlength_perday < 0) {
        helios_runtime_error("ERROR (PlantArchitecture::enableEpicormicChildShoots): Epicormic probability must be greater than or equal to zero.");
    }

    plant_instances.at(plantID).epicormic_shoot_probability_perlength_per_day = std::make_pair(epicormic_shoot_type_label, epicormic_probability_perlength_perday);
}

void PlantArchitecture::disableInternodeContextBuild() {
    build_context_geometry_internode = false;
}

void PlantArchitecture::disablePetioleContextBuild() {
    build_context_geometry_petiole = false;
}

void PlantArchitecture::disablePeduncleContextBuild() {
    build_context_geometry_peduncle = false;
}

void PlantArchitecture::enableGroundClipping(float ground_height) {
    ground_clipping_height = ground_height;
}

void PlantArchitecture::incrementPhytomerInternodeGirth(uint plantID, uint shootID, uint node_number, float dt, bool update_context_geometry) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::incrementPhytomerInternodeGirth): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    auto shoot = plant_instances.at(plantID).shoot_tree.at(shootID);

    if (shootID >= plant_instances.at(plantID).shoot_tree.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::incrementPhytomerInternodeGirth): Shoot with ID of " + std::to_string(shootID) + " does not exist.");
    } else if (node_number >= shoot->current_node_number) {
        helios_runtime_error("ERROR (PlantArchitecture::incrementPhytomerInternodeGirth): Cannot scale internode " + std::to_string(node_number) + " because there are only " + std::to_string(shoot->current_node_number) + " nodes in this shoot.");
    }

    auto phytomer = shoot->phytomers.at(node_number);

    float leaf_area = phytomer->downstream_leaf_area;

    if (context_ptr->doesObjectExist(shoot->internode_tube_objID)) {
        context_ptr->setObjectData(shoot->internode_tube_objID, "leaf_area", leaf_area);
    }
    // downstream_leaf_area is cumulative: it counts every leaf ever produced above this node and is never decremented when
    // leaves drop or branches are shed. Area proportional to it is the pipe model with disused pipes retained -- the pipes of
    // shed leaves and branches stay in the stem as wood (Shinozaki et al., Jpn. J. Ecol. 14:97, 1964; Lehnebach et al., Ann.
    // Bot. 121:773, 2018) -- which is also why old basal wood is thicker than the live canopy above it alone would require.
    //
    // Do not divide the factor by each phytomer's own age to turn this into an annual average. That was tried: leaf area
    // arrives in an annual flush, and at each flush the per-node divisor shrank old basal wood by sqrt(365/age) while wood
    // about a year old kept nearly the full value. The ratchet below then locked it in, stepping radius up by age cohort
    // and leaving limbs that barely taper.
    float girth_area_factor = shoot->shoot_parameters.girth_area_factor.val();

    // The pipe model sizes an internode from the leaf area it supports, which leaves a terminal inflorescence out of the account entirely: a sorghum panicle is borne above every node on the culm but adds
    // nothing to the leaf area, so the upper culm tapered to a point far thinner than the head it carries. Counting the inflorescence alongside the leaves restores the taper the panicle's own load implies.
    //
    // Only inflorescences borne on the stem's own axis are counted here -- Shoot::refreshDownstreamInflorescenceArea() gates the sum on Phytomer::inflorescenceLoadsStem(). A lateral flower cluster is not a
    // load the stem is sized by, and because the radius below only ever increases, letting a bloom in would leave a woody plant permanently thickened by flowers it has since dropped.
    const float supported_area = leaf_area + shoot->sumDownstreamInflorescenceArea(node_number);

    float internode_area = girth_area_factor * supported_area * 1e-4;
    float phytomer_radius = sqrtf(internode_area / PI_F);

    auto &segment = shoot->shoot_internode_radii.at(node_number);
    for (float &radius: segment) {
        if (phytomer_radius > radius) {
            // radius should only increase
            radius = radius + 0.5 * (phytomer_radius - radius);
        }
    }

    if (update_context_geometry && context_ptr->doesObjectExist(shoot->internode_tube_objID)) {
        context_ptr->setTubeRadii(shoot->internode_tube_objID, flatten(shoot->shoot_internode_radii));
    }

    // The peduncle is built once, when the terminal floral bud appears, which is the moment the culm is thinnest -- it then keeps thickening for the rest of the season while the peduncle stays as it was.
    // Re-matching it here keeps the junction continuous for the whole growth period rather than only on the day it was created.
    //
    // Deliberately not gated on update_context_geometry: the growth loop passes false there and flushes the internode tube separately through Shoot::updateShootNodes(), which does not touch peduncles. The
    // peduncle is its own Context object, so if this were skipped whenever that flag is false it would never be updated during ordinary growth at all.
    phytomer->updatePeduncleRadii();
}

void PlantArchitecture::pruneGroundCollisions(uint plantID) {
    invalidateOrganIndex();
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::pruneGroundCollisions): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    for (auto &shoot: plant_instances.at(plantID).shoot_tree) {
        // A shoot pruned earlier in this loop, or by an earlier call, has nothing left to clip.
        if (shoot->isPruned()) {
            continue;
        }

        // internode
        if (shoot->rank > 0 && context_ptr->doesObjectExist(shoot->internode_tube_objID) && detectGroundCollision(shoot->internode_tube_objID)) {
            // Delete the whole shoot rather than just its internode tube. Deleting the tube on its own
            // left the shoot's phytomers in shoot_tree with no geometry behind them, so leaf area,
            // carbohydrate transfer and writePlantStructureXML() all still counted organs the Context no
            // longer had. deletePhytomer() at node 0 removes the tube, the phytomers and any child shoots
            // together, and terminates the apical bud, leaving the two views consistent.
            shoot->phytomers.front()->deletePhytomer();
            continue;
        }

        for (auto &phytomer: shoot->phytomers) {
            // leaves
            for (uint petiole = 0; petiole < phytomer->leaf_objIDs.size(); petiole++) {
                if (detectGroundCollision(phytomer->leaf_objIDs.at(petiole))) {
                    phytomer->removeLeaf();
                }
            }

            // inflorescence
            for (auto &petiole: phytomer->floral_buds) {
                for (auto &fbud: petiole) {
                    for (int p = fbud.inflorescence_objIDs.size() - 1; p >= 0; p--) {
                        uint objID = fbud.inflorescence_objIDs.at(p);
                        if (detectGroundCollision(objID)) {
                            context_ptr->deleteObject(objID);
                            fbud.inflorescence_objIDs.erase(fbud.inflorescence_objIDs.begin() + p);
                            fbud.inflorescence_bases.erase(fbud.inflorescence_bases.begin() + p);
                            // The per-fruit records run in parallel with the objects, so they go with them
                            if (p < int(fbud.inflorescence_rotation.size())) {
                                fbud.inflorescence_rotation.erase(fbud.inflorescence_rotation.begin() + p);
                            }
                            if (p < int(fbud.inflorescence_base_scales.size())) {
                                fbud.inflorescence_base_scales.erase(fbud.inflorescence_base_scales.begin() + p);
                            }
                        }
                    }
                    for (int p = fbud.peduncle_objIDs.size() - 1; p >= 0; p--) {
                        uint objID = fbud.peduncle_objIDs.at(p);
                        if (detectGroundCollision(objID)) {
                            context_ptr->deleteObject(fbud.peduncle_objIDs);
                            context_ptr->deleteObject(fbud.inflorescence_objIDs);
                            fbud.peduncle_objIDs.clear();
                            fbud.inflorescence_objIDs.clear();
                            fbud.inflorescence_bases.clear();
                            fbud.inflorescence_rotation.clear();
                            fbud.inflorescence_base_scales.clear();
                            break;
                        }
                    }
                }
            }
        }
    }

    // prune the shoots if all downstream leaves have been removed
    // for (auto &shoot: plant_instances.at(plantID).shoot_tree) {
    //     int node = -1;
    //     for ( node = shoot->phytomers.size() - 2; node >= 0; node--) {
    //         if ( shoot->phytomers.size() > node && shoot->phytomers.at(node)->hasLeaf() ) {
    //             break;
    //         }else {
    //         }
    //     }
    //     if ( node>=0 && node+1 < shoot-> phytomers.size()-1 ) {
    //         pruneBranch(plantID, shoot->ID, node+1);
    //     }
    // }
}

void PlantArchitecture::setPhytomerLeafScale(uint plantID, uint shootID, uint node_number, float leaf_scale_factor_fraction) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPhytomerLeafScale): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    auto parent_shoot = plant_instances.at(plantID).shoot_tree.at(shootID);

    if (shootID >= plant_instances.at(plantID).shoot_tree.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPhytomerLeafScale): Shoot with ID of " + std::to_string(shootID) + " does not exist.");
    } else if (node_number >= parent_shoot->current_node_number) {
        helios_runtime_error("ERROR (PlantArchitecture::setPhytomerLeafScale): Cannot scale leaf " + std::to_string(node_number) + " because there are only " + std::to_string(parent_shoot->current_node_number) + " nodes in this shoot.");
    }
    if (leaf_scale_factor_fraction < 0 || leaf_scale_factor_fraction > 1) {
        return;
    }

    parent_shoot->phytomers.at(node_number)->setLeafScaleFraction(leaf_scale_factor_fraction);
}

void PlantArchitecture::setShootInternodeLengthMax(uint plantID, uint shootID, float internode_length_max) {
    validateShootID(plantID, shootID, "setShootInternodeLengthMax");
    if (!(internode_length_max > 0.f)) {
        helios_runtime_error("ERROR (PlantArchitecture::setShootInternodeLengthMax): The internode length must be greater than zero, but " + std::to_string(internode_length_max) + " was given.");
    }
    plant_instances.at(plantID).shoot_tree.at(shootID)->internode_length_max_shoot_initial = internode_length_max;
}

void PlantArchitecture::setPetioleNodePositions(uint plantID, uint shootID, uint node_index, uint petiole_index, const std::vector<helios::vec3> &petiole_node_positions, const std::vector<float> &petiole_node_radii) {
    validateShootID(plantID, shootID, "setPetioleNodePositions");

    const auto &parent_shoot = plant_instances.at(plantID).shoot_tree.at(shootID);
    if (node_index >= parent_shoot->phytomers.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleNodePositions): Shoot " + std::to_string(shootID) + " does not have a node " + std::to_string(node_index) + "; it has " +
                             std::to_string(parent_shoot->phytomers.size()) + " nodes.");
    }

    parent_shoot->phytomers.at(node_index)->setPetioleNodePositions(petiole_index, petiole_node_positions, petiole_node_radii);
}

void PlantArchitecture::setPetioleLeafGeometry(uint plantID, uint shootID, uint node_index, uint petiole_index, const std::vector<helios::vec3> &leaf_bases, const std::vector<AxisRotation> &leaf_rotations,
                                               const std::vector<float> &leaf_sizes, const std::vector<float> &leaf_stalk_lengths, const std::vector<helios::vec3> &leaf_stalk_bases) {
    validateShootID(plantID, shootID, "setPetioleLeafGeometry");

    const auto &parent_shoot = plant_instances.at(plantID).shoot_tree.at(shootID);
    if (node_index >= parent_shoot->phytomers.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafGeometry): Shoot " + std::to_string(shootID) + " does not have a node " + std::to_string(node_index) + "; it has " +
                             std::to_string(parent_shoot->phytomers.size()) + " nodes.");
    }

    parent_shoot->phytomers.at(node_index)->setPetioleLeafGeometry(petiole_index, leaf_bases, leaf_rotations, leaf_sizes, leaf_stalk_lengths, leaf_stalk_bases);
}

void PlantArchitecture::setPetioleLeafCount(uint plantID, uint shootID, uint node_index, uint petiole_index, uint leaf_count) {
    validateShootID(plantID, shootID, "setPetioleLeafCount");

    const auto &parent_shoot = plant_instances.at(plantID).shoot_tree.at(shootID);
    if (node_index >= parent_shoot->phytomers.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafCount): Shoot " + std::to_string(shootID) + " does not have a node " + std::to_string(node_index) + "; it has " + std::to_string(parent_shoot->phytomers.size()) + " nodes.");
    }

    parent_shoot->phytomers.at(node_index)->setPetioleLeafCount(petiole_index, leaf_count);
}

void PlantArchitecture::setPeduncleNodePositions(uint plantID, uint shootID, uint node_index, uint petiole_index, uint bud_index, const std::vector<helios::vec3> &peduncle_node_positions, const std::vector<float> &peduncle_node_radii) {
    PlantJointID joint;
    joint.type = PLANT_JOINT_PEDUNCLE;
    joint.shootID = shootID;
    joint.node_index = node_index;
    joint.petiole_index = petiole_index;
    joint.bud_index = bud_index;
    validatePlantJoint(plantID, joint, "setPeduncleNodePositions")->setPeduncleNodePositions(petiole_index, bud_index, peduncle_node_positions, peduncle_node_radii);
}

void PlantArchitecture::setPeduncleFlowerGeometry(uint plantID, uint shootID, uint node_index, uint petiole_index, uint bud_index, const std::vector<helios::vec3> &flower_bases, const std::vector<AxisRotation> &flower_rotations,
                                                  const std::vector<float> &flower_sizes) {
    PlantJointID joint;
    joint.type = PLANT_JOINT_PEDUNCLE;
    joint.shootID = shootID;
    joint.node_index = node_index;
    joint.petiole_index = petiole_index;
    joint.bud_index = bud_index;
    validatePlantJoint(plantID, joint, "setPeduncleFlowerGeometry")->setPeduncleFlowerGeometry(petiole_index, bud_index, flower_bases, flower_rotations, flower_sizes);
}

void PlantArchitecture::setPeduncleFlowerCount(uint plantID, uint shootID, uint node_index, uint petiole_index, uint bud_index, uint flower_count) {
    PlantJointID joint;
    joint.type = PLANT_JOINT_PEDUNCLE;
    joint.shootID = shootID;
    joint.node_index = node_index;
    joint.petiole_index = petiole_index;
    joint.bud_index = bud_index;
    validatePlantJoint(plantID, joint, "setPeduncleFlowerCount")->setPeduncleFlowerCount(petiole_index, bud_index, flower_count);
}

void PlantArchitecture::setPetioleShape(uint plantID, uint shootID, uint node_index, uint petiole_index, const helios::vec3 &outward_direction, float pitch_degrees, float curvature, float length) {
    validateShootID(plantID, shootID, "setPetioleShape");

    const auto &parent_shoot = plant_instances.at(plantID).shoot_tree.at(shootID);
    if (node_index >= parent_shoot->phytomers.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleShape): Shoot " + std::to_string(shootID) + " does not have a node " + std::to_string(node_index) + "; it has " + std::to_string(parent_shoot->phytomers.size()) + " nodes.");
    }

    parent_shoot->phytomers.at(node_index)->setPetioleShape(petiole_index, outward_direction, pitch_degrees, curvature, length);
}

void PlantArchitecture::setPetioleLeafletAngles(uint plantID, uint shootID, uint node_index, uint petiole_index, float pitch_degrees, float yaw_degrees, float roll_degrees) {
    validateShootID(plantID, shootID, "setPetioleLeafletAngles");

    const auto &parent_shoot = plant_instances.at(plantID).shoot_tree.at(shootID);
    if (node_index >= parent_shoot->phytomers.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafletAngles): Shoot " + std::to_string(shootID) + " does not have a node " + std::to_string(node_index) + "; it has " + std::to_string(parent_shoot->phytomers.size()) + " nodes.");
    }

    parent_shoot->phytomers.at(node_index)->setPetioleLeafletAngles(petiole_index, pitch_degrees, yaw_degrees, roll_degrees);
}

void PlantArchitecture::setPetioleLeafletAngleOffsets(uint plantID, uint shootID, uint node_index, uint petiole_index, const std::vector<float> &pitch_offsets_degrees, const std::vector<float> &yaw_offsets_degrees,
                                                     const std::vector<float> &roll_offsets_degrees) {
    validateShootID(plantID, shootID, "setPetioleLeafletAngleOffsets");

    const auto &parent_shoot = plant_instances.at(plantID).shoot_tree.at(shootID);
    if (node_index >= parent_shoot->phytomers.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafletAngleOffsets): Shoot " + std::to_string(shootID) + " does not have a node " + std::to_string(node_index) + "; it has " +
                             std::to_string(parent_shoot->phytomers.size()) + " nodes.");
    }

    parent_shoot->phytomers.at(node_index)->setPetioleLeafletAngleOffsets(petiole_index, pitch_offsets_degrees, yaw_offsets_degrees, roll_offsets_degrees);
}

void PlantArchitecture::setPetioleLeafShape(uint plantID, uint shootID, uint node_index, uint petiole_index, float aspect_ratio, float longitudinal_curvature, float lateral_curvature, float midrib_fold_fraction) {
    validateShootID(plantID, shootID, "setPetioleLeafShape");

    const auto &parent_shoot = plant_instances.at(plantID).shoot_tree.at(shootID);
    if (node_index >= parent_shoot->phytomers.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafShape): Shoot " + std::to_string(shootID) + " does not have a node " + std::to_string(node_index) + "; it has " + std::to_string(parent_shoot->phytomers.size()) + " nodes.");
    }

    parent_shoot->phytomers.at(node_index)->setPetioleLeafShape(petiole_index, aspect_ratio, longitudinal_curvature, lateral_curvature, midrib_fold_fraction);
}

void PlantArchitecture::setPetioleLeafRoll(uint plantID, uint shootID, uint node_index, uint petiole_index, float roll_fraction) {
    validateShootID(plantID, shootID, "setPetioleLeafRoll");

    const auto &parent_shoot = plant_instances.at(plantID).shoot_tree.at(shootID);
    if (node_index >= parent_shoot->phytomers.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafRoll): Shoot " + std::to_string(shootID) + " does not have a node " + std::to_string(node_index) + "; it has " + std::to_string(parent_shoot->phytomers.size()) + " nodes.");
    }

    parent_shoot->phytomers.at(node_index)->setPetioleLeafRoll(petiole_index, roll_fraction);
}

void PlantArchitecture::setPetioleLeafSweep(uint plantID, uint shootID, uint node_index, uint petiole_index, float sweep_curvature) {
    validateShootID(plantID, shootID, "setPetioleLeafSweep");

    const auto &parent_shoot = plant_instances.at(plantID).shoot_tree.at(shootID);
    if (node_index >= parent_shoot->phytomers.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeafSweep): Shoot " + std::to_string(shootID) + " does not have a node " + std::to_string(node_index) + "; it has " + std::to_string(parent_shoot->phytomers.size()) + " nodes.");
    }

    parent_shoot->phytomers.at(node_index)->setPetioleLeafSweep(petiole_index, sweep_curvature);
}

void PlantArchitecture::setPlantLeafRoll(uint plantID, float roll_fraction) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantLeafRoll): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }
    // Checked here as well as per petiole, so that a plant with no leaves still rejects a bad value.
    if (!std::isfinite(roll_fraction) || roll_fraction < 0.f || roll_fraction > 1.f) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantLeafRoll): The roll fraction must be between 0 (flat) and 1 (rolled into a closed tube), but " + std::to_string(roll_fraction) + " was given.");
    }
    for (const auto &shoot: plant_instances.at(plantID).shoot_tree) {
        for (const auto &phytomer: shoot->phytomers) {
            for (uint petiole = 0; petiole < phytomer->leaf_objIDs.size(); petiole++) {
                if (!phytomer->leaf_objIDs.at(petiole).empty()) {
                    phytomer->setPetioleLeafRoll(petiole, roll_fraction);
                }
            }
        }
    }
}

namespace {
    //! Phytomer at a node of a shoot, with the shoot and node checked
    std::shared_ptr<Phytomer> phytomerAtNode(const std::vector<std::shared_ptr<Shoot>> &shoot_tree, uint shootID, uint node_index, const char *caller) {
        const auto &shoot = shoot_tree.at(shootID);
        if (node_index >= shoot->phytomers.size()) {
            helios_runtime_error(std::string("ERROR (PlantArchitecture::") + caller + "): Shoot " + std::to_string(shootID) + " does not have a node " + std::to_string(node_index) + "; it has " +
                                 std::to_string(shoot->phytomers.size()) + " nodes.");
        }
        return shoot->phytomers.at(node_index);
    }
} // namespace

void PlantArchitecture::setLeafDroop(uint plantID, uint shootID, uint node_index, uint petiole_index, uint leaf_index, bool droops) {
    validateShootID(plantID, shootID, "setLeafDroop");
    phytomerAtNode(plant_instances.at(plantID).shoot_tree, shootID, node_index, "setLeafDroop")->setLeafDroop(petiole_index, leaf_index, droops);
}

bool PlantArchitecture::doesLeafDroop(uint plantID, uint shootID, uint node_index, uint petiole_index, uint leaf_index) const {
    validateShootID(plantID, shootID, "doesLeafDroop");
    return phytomerAtNode(plant_instances.at(plantID).shoot_tree, shootID, node_index, "doesLeafDroop")->doesLeafDroop(petiole_index, leaf_index);
}

void PlantArchitecture::setLeafMidrib(uint plantID, uint shootID, uint node_index, uint petiole_index, uint leaf_index, const std::vector<helios::vec3> &midrib, const std::vector<float> &rolls) {
    validateShootID(plantID, shootID, "setLeafMidrib");
    phytomerAtNode(plant_instances.at(plantID).shoot_tree, shootID, node_index, "setLeafMidrib")->setLeafMidrib(petiole_index, leaf_index, midrib, rolls);
}

void PlantArchitecture::setLeafMidrib(uint plantID, uint shootID, uint node_index, uint petiole_index, uint leaf_index, const std::vector<helios::vec3> &midrib, const std::vector<helios::vec3> &normals) {
    validateShootID(plantID, shootID, "setLeafMidrib");
    phytomerAtNode(plant_instances.at(plantID).shoot_tree, shootID, node_index, "setLeafMidrib")->setLeafMidrib(petiole_index, leaf_index, midrib, normals);
}

LeafMidrib PlantArchitecture::getLeafMidrib(uint plantID, uint shootID, uint node_index, uint petiole_index, uint leaf_index) const {
    validateShootID(plantID, shootID, "getLeafMidrib");
    return phytomerAtNode(plant_instances.at(plantID).shoot_tree, shootID, node_index, "getLeafMidrib")->getLeafMidrib(petiole_index, leaf_index);
}

void PlantArchitecture::clearLeafMidrib(uint plantID, uint shootID, uint node_index, uint petiole_index, uint leaf_index) {
    validateShootID(plantID, shootID, "clearLeafMidrib");
    phytomerAtNode(plant_instances.at(plantID).shoot_tree, shootID, node_index, "clearLeafMidrib")->clearLeafMidrib(petiole_index, leaf_index);
}

bool PlantArchitecture::hasLeafMidrib(uint plantID, uint shootID, uint node_index, uint petiole_index, uint leaf_index) const {
    validateShootID(plantID, shootID, "hasLeafMidrib");
    return phytomerAtNode(plant_instances.at(plantID).shoot_tree, shootID, node_index, "hasLeafMidrib")->hasLeafMidrib(petiole_index, leaf_index);
}

void PlantArchitecture::setPetioleLeaflets(uint plantID, uint shootID, uint node_index, uint petiole_index, uint leaf_count, float leaflet_offset, float leaflet_scale, float prototype_scale,
                                           float intercalary_leaflet_scale) {
    validateShootID(plantID, shootID, "setPetioleLeaflets");

    const auto &parent_shoot = plant_instances.at(plantID).shoot_tree.at(shootID);
    if (node_index >= parent_shoot->phytomers.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPetioleLeaflets): Shoot " + std::to_string(shootID) + " does not have a node " + std::to_string(node_index) + "; it has " + std::to_string(parent_shoot->phytomers.size()) + " nodes.");
    }

    parent_shoot->phytomers.at(node_index)->setPetioleLeaflets(petiole_index, leaf_count, leaflet_offset, leaflet_scale, prototype_scale, intercalary_leaflet_scale);
}

void PlantArchitecture::setPlantBasePosition(uint plantID, const helios::vec3 &base_position) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantBasePosition): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }
    if (isInsidePhytomerCallback()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantBasePosition): A plant cannot be moved inside a phytomer callback (PhytomerParameters::phytomer_creation_function or phytomer_callback_function), because the shoot being grown "
                             "holds positions that would not be moved with it. Call it from outside the callback, for example between calls to advanceTime().");
    }

    PlantInstance &plant_instance = plant_instances.at(plantID);

    // A posed plant is measured from the plant as it grew, which has to move with it. Whatever else was done to the plant since it was posed is folded in first, so that the only change left to account for
    // afterward is this translation; if the plant's structure has changed, its pose is made permanent instead.
    if (plant_instance.pose_state != nullptr && !rebindPlantRestPose(plant_instance)) {
        bakePlantPose(plantID);
    }

    const vec3 shift = base_position - plant_instance.base_position;
    plant_instance.base_position = base_position;

    // A plant with no shoots has no geometry yet; its first shoot is placed at the stored base position.
    if (plant_instance.shoot_tree.empty()) {
        return;
    }

    // Context geometry of every organ
    std::vector<uint> objIDs_existing;
    for (uint objID: getAllPlantObjectIDs(plantID)) {
        if (context_ptr->doesObjectExist(objID)) {
            objIDs_existing.push_back(objID);
        }
    }
    context_ptr->translateObject(objIDs_existing, shift);

    // Positions stored by the shoots and phytomers, which later growth builds on. Directions and offsets are unaffected by a translation.
    for (const auto &shoot: plant_instance.shoot_tree) {
        shoot->base_position += shift;
        for (auto &phytomer_vertices: shoot->shoot_internode_vertices) {
            for (vec3 &vertex: phytomer_vertices) {
                vertex += shift;
            }
        }

        for (const auto &phytomer: shoot->phytomers) {
            for (auto &petiole: phytomer->petiole_vertices) {
                for (vec3 &vertex: petiole) {
                    vertex += shift;
                }
            }
            for (auto &petiole: phytomer->leaf_bases) {
                for (vec3 &leaf_base: petiole) {
                    leaf_base += shift;
                }
            }
            for (auto &placed_stalk_base: phytomer->leaf_stalk_base_placed) {
                placed_stalk_base.second += shift;
            }
            phytomer->seated_node_position += shift;
            for (auto &petiole_peduncles: phytomer->peduncle_vertices) {
                for (auto &peduncle: petiole_peduncles) {
                    for (vec3 &vertex: peduncle) {
                        vertex += shift;
                    }
                }
            }
            for (auto &petiole_buds: phytomer->floral_buds) {
                for (FloralBud &fbud: petiole_buds) {
                    fbud.base_position += shift;
                    for (vec3 &inflorescence_base: fbud.inflorescence_bases) {
                        inflorescence_base += shift;
                    }
                }
            }
        }
    }

    // Per-plant attraction points are anchored to the plant's base (see duplicatePlantInstance()), so they move with it.
    for (vec3 &point: plant_instance.attraction_points) {
        point += shift;
    }

    // Cached state used by branch shedding and growth priority
    for (vec3 &leaf_position: plant_instance.season_peak_leaf_positions) {
        leaf_position += shift;
    }
    plant_instance.shadow_grid_origin += shift;

    if (plant_instance.pose_state != nullptr) {
        translatePlantRestPose(plant_instance, shift);
    }

    // Collision geometry cached for the current growth step no longer matches the moved plant
    clearBVHCache();
}

void PlantArchitecture::setPlantMinimumLeafTextureStage(uint plantID, uint stage) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantMinimumLeafTextureStage): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }
    plant_instances.at(plantID).minimum_leaf_texture_stage = stage;
    updatePlantLeafTextureStages(plantID);
}

uint PlantArchitecture::getPlantMinimumLeafTextureStage(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantMinimumLeafTextureStage): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }
    return plant_instances.at(plantID).minimum_leaf_texture_stage;
}

void PlantArchitecture::updatePlantLeafTextureStages(uint plantID, bool reapply) {
    for (const std::shared_ptr<Shoot> &shoot: plant_instances.at(plantID).shoot_tree) {
        for (const std::shared_ptr<Phytomer> &phytomer: shoot->phytomers) {
            if (reapply) {
                phytomer->leaf_texture_stage = std::numeric_limits<uint>::max();
            }
            phytomer->updateLeafTextureStage();
        }
    }
}

void PlantArchitecture::setPlantLeafElevationAngleDistribution(uint plantID, float Beta_mu_inclination, float Beta_nu_inclination) const {
    if (Beta_mu_inclination <= 0.f) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantLeafElevationAngleDistribution): Beta_mu_inclination must be greater than or equal to zero.");
    } else if (Beta_nu_inclination <= 0.f) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantLeafElevationAngleDistribution): Beta_nu_inclination must be greater than or equal to zero.");
    }

    setPlantLeafAngleDistribution_private({plantID}, Beta_mu_inclination, Beta_nu_inclination, 0.f, 0.f, true, false);
}

void PlantArchitecture::setPlantLeafElevationAngleDistribution(const std::vector<uint> &plantIDs, float Beta_mu_inclination, float Beta_nu_inclination) const {
    if (Beta_mu_inclination <= 0.f) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantLeafElevationAngleDistribution): Beta_mu_inclination must be greater than or equal to zero.");
    } else if (Beta_nu_inclination <= 0.f) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantLeafElevationAngleDistribution): Beta_nu_inclination must be greater than or equal to zero.");
    }

    setPlantLeafAngleDistribution_private(plantIDs, Beta_mu_inclination, Beta_nu_inclination, 0.f, 0.f, true, false);
}

void PlantArchitecture::setPlantLeafAzimuthAngleDistribution(uint plantID, float eccentricity, float ellipse_rotation_degrees) const {
    if (eccentricity < 0.f || eccentricity > 1.f) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantLeafAzimuthAngleDistribution): Eccentricity must be between 0 and 1.");
    }

    setPlantLeafAngleDistribution_private({plantID}, 0.f, 0.f, eccentricity, ellipse_rotation_degrees, false, true);
}

void PlantArchitecture::setPlantLeafAzimuthAngleDistribution(const std::vector<uint> &plantIDs, float eccentricity, float ellipse_rotation_degrees) const {
    if (eccentricity < 0.f || eccentricity > 1.f) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantLeafAzimuthAngleDistribution): Eccentricity must be between 0 and 1.");
    }

    setPlantLeafAngleDistribution_private(plantIDs, 0.f, 0.f, eccentricity, ellipse_rotation_degrees, false, true);
}

void PlantArchitecture::setPlantLeafAngleDistribution(uint plantID, float Beta_mu_inclination, float Beta_nu_inclination, float eccentricity, float ellipse_rotation_degrees) const {
    if (Beta_mu_inclination <= 0.f) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantLeafAngleDistribution): Beta_mu_inclination must be greater than or equal to zero.");
    } else if (Beta_nu_inclination <= 0.f) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantLeafAngleDistribution): Beta_nu_inclination must be greater than or equal to zero.");
    } else if (eccentricity < 0.f || eccentricity > 1.f) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantLeafAngleDistribution): Eccentricity must be between 0 and 1.");
    }

    setPlantLeafAngleDistribution_private({plantID}, Beta_mu_inclination, Beta_nu_inclination, eccentricity, ellipse_rotation_degrees, true, true);
}

// Angle bins the tracker sorts leaves into. Inclination is folded into [0,pi/2] and azimuth spans the full
// circle, so these divide each into bands of five and fifteen degrees respectively.
static constexpr int leaf_angle_inclination_bin_count = 18;
static constexpr int leaf_angle_azimuth_bin_count = 24;

void PlantArchitecture::enablePlantLeafAngleDistributionTracking(uint plantID, float Beta_mu_inclination, float Beta_nu_inclination, float eccentricity, float ellipse_rotation_degrees, float lambda_degrees) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::enablePlantLeafAngleDistributionTracking): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }
    enablePlantLeafAngleDistributionTracking_private(plantID, Beta_mu_inclination, Beta_nu_inclination, eccentricity, ellipse_rotation_degrees, lambda_degrees, true, true);
}

void PlantArchitecture::enablePlantLeafAngleDistributionTracking(const std::vector<uint> &plantIDs, float Beta_mu_inclination, float Beta_nu_inclination, float eccentricity, float ellipse_rotation_degrees, float lambda_degrees) {
    for (const uint plantID: plantIDs) {
        enablePlantLeafAngleDistributionTracking(plantID, Beta_mu_inclination, Beta_nu_inclination, eccentricity, ellipse_rotation_degrees, lambda_degrees);
    }
}

void PlantArchitecture::enablePlantLeafElevationAngleDistributionTracking(const std::vector<uint> &plantIDs, float Beta_mu_inclination, float Beta_nu_inclination, float lambda_degrees) {
    for (const uint plantID: plantIDs) {
        enablePlantLeafElevationAngleDistributionTracking(plantID, Beta_mu_inclination, Beta_nu_inclination, lambda_degrees);
    }
}

void PlantArchitecture::enablePlantLeafElevationAngleDistributionTracking(uint plantID, float Beta_mu_inclination, float Beta_nu_inclination, float lambda_degrees) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::enablePlantLeafElevationAngleDistributionTracking): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }
    enablePlantLeafAngleDistributionTracking_private(plantID, Beta_mu_inclination, Beta_nu_inclination, 0.f, 0.f, lambda_degrees, true, false);
}

void PlantArchitecture::enablePlantLeafAzimuthAngleDistributionTracking(uint plantID, float eccentricity, float ellipse_rotation_degrees, float lambda_degrees) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::enablePlantLeafAzimuthAngleDistributionTracking): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }
    enablePlantLeafAngleDistributionTracking_private(plantID, 1.f, 1.f, eccentricity, ellipse_rotation_degrees, lambda_degrees, false, true);
}

void PlantArchitecture::enablePlantLeafAngleDistributionTracking_private(uint plantID, float Beta_mu_inclination, float Beta_nu_inclination, float eccentricity, float ellipse_rotation_degrees, float lambda_degrees, bool track_elevation,
                                                                         bool track_azimuth) {
    if (track_elevation && (Beta_mu_inclination <= 0.f || Beta_nu_inclination <= 0.f)) {
        helios_runtime_error("ERROR (PlantArchitecture::enablePlantLeafAngleDistributionTracking): Beta distribution parameters must be positive.");
    }
    if (track_azimuth && (eccentricity < 0.f || eccentricity > 1.f)) {
        helios_runtime_error("ERROR (PlantArchitecture::enablePlantLeafAngleDistributionTracking): Eccentricity must be in [0,1].");
    }
    if (lambda_degrees < 0.f) {
        helios_runtime_error("ERROR (PlantArchitecture::enablePlantLeafAngleDistributionTracking): lambda must not be negative. Zero leaves the plant's own leaf angles unchanged; larger values pull the population onto the target.");
    }

    PlantInstance &plant_instance = plant_instances.at(plantID);
    PlantInstance::LeafAngleDistributionTracker &tracker = plant_instance.leaf_angle_tracker;

    tracker.track_elevation = track_elevation;
    tracker.track_azimuth = track_azimuth;
    tracker.Beta_mu_inclination = Beta_mu_inclination;
    tracker.Beta_nu_inclination = Beta_nu_inclination;
    tracker.eccentricity_azimuth = eccentricity;
    tracker.ellipse_rotation_azimuth_degrees = ellipse_rotation_degrees;
    tracker.lambda = deg2rad(lambda_degrees);

    // Seeded from the plant's own identity and the requested distribution, and deliberately NOT by drawing
    // from the Context generator. Steering runs inside advanceTime(), so any draw it takes -- including a
    // single one taken here to seed itself -- shifts the stream the plant's own random parameters come from,
    // and the plant grows into a different plant than it would have. That defeats the whole point: with
    // lambda at zero, switching tracking on has to leave the plant exactly as it was, and it cannot do that
    // if enabling it has already moved the random stream along.
    const uint tracker_seed = plantID * 2654435761u + uint(std::llround(1000.0 * double(Beta_mu_inclination))) * 40503u + uint(std::llround(1000.0 * double(Beta_nu_inclination))) * 2246822519u +
                              uint(std::llround(1000.0 * double(eccentricity))) * 3266489917u + uint(std::llround(1000.0 * double(ellipse_rotation_degrees))) * 668265263u;
    tracker.generator.seed(tracker_seed);

    // Share of the leaf area the target puts in each bin, from the analytic CDFs. Held as fractions so the
    // comparison against what the plant actually has is scale-free and works from the first leaf onward.
    const int bin_count = (track_elevation ? leaf_angle_inclination_bin_count : 1) * (track_azimuth ? leaf_angle_azimuth_bin_count : 1);
    tracker.bin_target_fraction.assign(bin_count, 0.f);
    tracker.bin_weight.assign(bin_count, 0.f);

    for (int bin = 0; bin < bin_count; bin++) {
        const int inclination_bin = track_elevation ? (track_azimuth ? bin / leaf_angle_azimuth_bin_count : bin) : 0;
        const int azimuth_bin = track_azimuth ? (track_elevation ? bin % leaf_angle_azimuth_bin_count : bin) : 0;

        float fraction = 1.f;
        if (track_elevation) {
            const float lower = 0.5f * PI_F * float(inclination_bin) / float(leaf_angle_inclination_bin_count);
            const float upper = 0.5f * PI_F * float(inclination_bin + 1) / float(leaf_angle_inclination_bin_count);
            fraction *= std::max(0.f, evaluate_Beta_distribution_CDF(upper, Beta_mu_inclination, Beta_nu_inclination) - evaluate_Beta_distribution_CDF(lower, Beta_mu_inclination, Beta_nu_inclination));
        }
        if (track_azimuth) {
            // Share of the distribution falling in this azimuth bin, measured from the ellipse's own rotation
            // so that the bins line up with the distribution rather than with the world axes. This used to be
            // a flat 1/Nbins, which silently made every azimuth target uniform and discarded the requested
            // eccentricity altogether.
            const float lower = 2.f * PI_F * float(azimuth_bin) / float(leaf_angle_azimuth_bin_count);
            const float upper = 2.f * PI_F * float(azimuth_bin + 1) / float(leaf_angle_azimuth_bin_count);
            const float ellipse_rotation = deg2rad(ellipse_rotation_degrees);
            const float upper_cdf = (azimuth_bin + 1 == leaf_angle_azimuth_bin_count) ? 1.f : evaluate_ellipsoidal_azimuth_CDF(ellipse_rotation + upper, eccentricity, ellipse_rotation_degrees);
            fraction *= std::max(0.f, upper_cdf - evaluate_ellipsoidal_azimuth_CDF(ellipse_rotation + lower, eccentricity, ellipse_rotation_degrees));
        }
        tracker.bin_target_fraction.at(bin) = fraction;
    }

    // Normalize, so that rounding in the CDF cannot leave the target fractions summing to something other
    // than one and quietly bias every shortfall in the same direction.
    float fraction_total = 0.f;
    for (const float fraction: tracker.bin_target_fraction) {
        fraction_total += fraction;
    }
    if (fraction_total <= 0.f) {
        helios_runtime_error("ERROR (PlantArchitecture::enablePlantLeafAngleDistributionTracking): The requested distribution puts no leaf area in any angle bin. Check the Beta parameters.");
    }
    for (float &fraction: tracker.bin_target_fraction) {
        fraction /= fraction_total;
    }

    tracker.pending_cohort.clear();
    plant_instance.leaf_angle_tracking_enabled = true;
}

// As leafBladeNormal(), but reusing a remembered list of the leaf's blade primitives.
//
// The uncached form filters the object's primitives by their "object_label" on every call, which is a string
// comparison per primitive; the tracker calls it for every leaf on the plant on every growth sub-step, so on
// a canopy that is hundreds of thousands of string comparisons per sub-step and it dominated the cost of
// tracking. Blade membership only changes when a leaf's geometry is rebuilt, so the list is remembered and
// re-derived only when the primitive count no longer matches -- which is what a rebuilt, pruned or replaced
// leaf looks like from here.
static bool leafBladeNormalCached(const helios::Context *context_ptr, uint objID_leaf, std::map<uint, PlantInstance::LeafAngleDistributionTracker::BladeCacheEntry> &cache, vec3 &normal, float &area,
                                  PlantInstance::LeafAngleDistributionTracker::BladeCacheEntry **entry_out = nullptr) {
    if (!context_ptr->doesObjectExist(objID_leaf)) {
        cache.erase(objID_leaf);
        return false;
    }

    const std::vector<uint> object_UUIDs = context_ptr->getObjectPrimitiveUUIDs(objID_leaf);

    auto entry = cache.find(objID_leaf);
    if (entry == cache.end() || entry->second.primitive_count != object_UUIDs.size()) {
        PlantInstance::LeafAngleDistributionTracker::BladeCacheEntry fresh;
        fresh.primitive_count = object_UUIDs.size();
        fresh.blade_UUIDs = context_ptr->filterPrimitivesByData(object_UUIDs, "object_label", "leaf");
        if (fresh.blade_UUIDs.empty()) {
            fresh.blade_UUIDs = object_UUIDs;
        }
        entry = cache.insert_or_assign(objID_leaf, std::move(fresh)).first;
    }

    // The per-facet areas and normals are read once here and the facet spread is rebuilt from them, rather
    // than cached across sub-steps: a leaf that is still expanding changes shape every step, and a stale
    // spread would describe the leaf as it was rather than as it is. The facets have to be visited anyway to
    // form the mean normal, so recording the spread costs no additional Context calls.
    PlantInstance::LeafAngleDistributionTracker::BladeCacheEntry &blade = entry->second;
    const size_t facet_count = blade.blade_UUIDs.size();
    blade.facet_inclination_offset.resize(facet_count);
    blade.facet_area.resize(facet_count);

    normal = make_vec3(0, 0, 0);
    area = 0;
    for (size_t facet = 0; facet < facet_count; facet++) {
        float primitive_area;
        vec3 facet_normal;
        if (!facetAreaAndNormal(context_ptr, blade.blade_UUIDs.at(facet), primitive_area, facet_normal)) {
            // No area to contribute, and an offset of zero keeps it inside the kernel's bin range.
            blade.facet_area.at(facet) = 0.f;
            blade.facet_inclination_offset.at(facet) = 0.f;
            continue;
        }
        normal = normal + primitive_area * facet_normal;
        area += primitive_area;
        blade.facet_area.at(facet) = primitive_area;
        // Stored as an absolute inclination for now and converted to an offset once the mean is known.
        blade.facet_inclination_offset.at(facet) = acos_safe(std::fabs(facet_normal.z));
    }

    if (area <= 0.f || normal.magnitude() < 1e-4f * area) {
        return false;
    }
    normal = normal.normalize();

    const float mean_inclination = acos_safe(std::fabs(normal.z));
    for (float &offset: blade.facet_inclination_offset) {
        offset -= mean_inclination;
    }

    // Reduce the spread to the kernel the target chooser scores with, here rather than there: this walk over
    // the blade is already happening, whereas chooseLeafAngleTarget() runs once per candidate target and
    // would rebuild the same kernel from the same facets every time.
    const float bin_width = 0.5f * PI_F / float(leaf_angle_inclination_bin_count);
    int lowest_offset = 0;
    int highest_offset = 0;
    for (const float offset: blade.facet_inclination_offset) {
        const int offset_bin = int(std::floor(offset / bin_width + 0.5f));
        lowest_offset = std::min(lowest_offset, offset_bin);
        highest_offset = std::max(highest_offset, offset_bin);
    }
    blade.facet_bin_kernel_origin = -lowest_offset;
    blade.facet_bin_kernel.assign(size_t(highest_offset - lowest_offset + 1), 0.f);
    for (size_t facet = 0; facet < facet_count; facet++) {
        const int offset_bin = int(std::floor(blade.facet_inclination_offset[facet] / bin_width + 0.5f));
        blade.facet_bin_kernel[size_t(offset_bin + blade.facet_bin_kernel_origin)] += blade.facet_area[facet];
    }
    for (float &weight: blade.facet_bin_kernel) {
        weight /= area;
    }

    if (entry_out != nullptr) {
        *entry_out = &blade;
    }
    return true;
}

// Which angle bin a blade normal falls in, for the bins the given tracker was set up with.
static int leafAngleBinIndex(const PlantInstance::LeafAngleDistributionTracker &tracker, float inclination, float azimuth) {
    int inclination_bin = 0;
    if (tracker.track_elevation) {
        inclination_bin = int(float(leaf_angle_inclination_bin_count) * inclination / (0.5f * PI_F));
        inclination_bin = std::clamp(inclination_bin, 0, leaf_angle_inclination_bin_count - 1);
    }

    int azimuth_bin = 0;
    if (tracker.track_azimuth) {
        float offset = azimuth - deg2rad(tracker.ellipse_rotation_azimuth_degrees);
        offset = std::fmod(offset, 2.f * PI_F);
        if (offset < 0.f) {
            offset += 2.f * PI_F;
        }
        azimuth_bin = int(float(leaf_angle_azimuth_bin_count) * offset / (2.f * PI_F));
        azimuth_bin = std::clamp(azimuth_bin, 0, leaf_angle_azimuth_bin_count - 1);
    }

    if (tracker.track_elevation && tracker.track_azimuth) {
        return inclination_bin * leaf_angle_azimuth_bin_count + azimuth_bin;
    }
    return tracker.track_elevation ? inclination_bin : azimuth_bin;
}

// Add (or, with a negative sign, remove) a leaf's facet area to the running histogram, placed as though the
// blade's mean normal sat at the given inclination.
//
// The distribution being matched is over blade facets, because that is what a LiDAR-derived leaf angle
// distribution measures: it fits planes to patches of leaf surface, so a folded blade contributes its steep
// edges and its flat middle as separate observations. Steering can only aim a blade as a whole, so what the
// tracker must reason about is where a leaf's whole facet spread lands when its mean is aimed somewhere --
// not where its mean lands. Depositing the spread rather than a point mass is what puts the controller's
// feedback in the same space as the target and as
// PlantArchitecture::getPlantLeafInclinationAngleDistribution().
static void depositLeafFacets(PlantInstance::LeafAngleDistributionTracker &tracker, const PlantInstance::LeafAngleDistributionTracker::BladeCacheEntry &blade, float mean_inclination, float azimuth, float sign) {
    const size_t facet_count = blade.facet_area.size();

    // Elevation-only tracking is the common case and its bin index is pure arithmetic on the inclination, so
    // the azimuth half of leafAngleBinIndex() -- an fmod and a pair of branches -- is skipped entirely. This
    // loop runs over every facet of every leaf on every sub-step, so the saving is worth the special case.
    if (tracker.track_elevation && !tracker.track_azimuth) {
        const float bins_per_radian = float(leaf_angle_inclination_bin_count) / (0.5f * PI_F);
        for (size_t facet = 0; facet < facet_count; facet++) {
            // Folded back into [0,pi/2], exactly as the reporter folds a normal that tips past vertical or
            // below horizontal, so that area is never lost off either end of the histogram.
            float facet_inclination = mean_inclination + blade.facet_inclination_offset[facet];
            if (facet_inclination < 0.f) {
                facet_inclination = -facet_inclination;
            }
            if (facet_inclination > 0.5f * PI_F) {
                facet_inclination = PI_F - facet_inclination;
            }
            const int bin = std::clamp(int(bins_per_radian * facet_inclination), 0, leaf_angle_inclination_bin_count - 1);
            tracker.bin_weight[size_t(bin)] += sign * blade.facet_area[facet];
        }
        return;
    }

    for (size_t facet = 0; facet < facet_count; facet++) {
        float facet_inclination = mean_inclination + blade.facet_inclination_offset[facet];
        if (facet_inclination < 0.f) {
            facet_inclination = -facet_inclination;
        }
        if (facet_inclination > 0.5f * PI_F) {
            facet_inclination = PI_F - facet_inclination;
        }
        tracker.bin_weight[size_t(leafAngleBinIndex(tracker, facet_inclination, azimuth))] += sign * blade.facet_area[facet];
    }
}

// A representative direction for a bin: its centre in whichever angles are being tracked, and the leaf's own
// angle in whichever are not, so that an untracked angle is left exactly as the model set it.
static vec3 leafAngleBinDirection(const PlantInstance::LeafAngleDistributionTracker &tracker, int bin, float leaf_inclination, float leaf_azimuth) {
    float inclination = leaf_inclination;
    float azimuth = leaf_azimuth;

    if (tracker.track_elevation) {
        const int inclination_bin = tracker.track_azimuth ? bin / leaf_angle_azimuth_bin_count : bin;
        inclination = 0.5f * PI_F * (float(inclination_bin) + 0.5f) / float(leaf_angle_inclination_bin_count);
    }
    if (tracker.track_azimuth) {
        const int azimuth_bin = tracker.track_elevation ? bin % leaf_angle_azimuth_bin_count : bin;
        azimuth = deg2rad(tracker.ellipse_rotation_azimuth_degrees) + 2.f * PI_F * (float(azimuth_bin) + 0.5f) / float(leaf_angle_azimuth_bin_count);
    }

    return sphere2cart(SphericalCoord(1.f, 0.5f * PI_F - inclination, azimuth));
}

// Choose the angle bin a leaf should be aimed at, and a target direction inside it.
//
// The choice trades staying near the orientation the model gave the leaf against filling whichever bins the
// population is short of, and it is deliberately re-made on every growth step for as long as the leaf is
// still expanding. Assigning a target once, when the leaf emerges, ties it to the deficits of the moment the
// plant was at its smallest and its statistics least reliable, and nothing afterward can revise it; the
// errors of those early assignments then accumulate over the plant's whole life, and the harder lambda
// weights the deficit the further the population ends up from the target. Re-choosing closes the loop.
//
// Returns false when there is nothing to aim at.
static bool chooseLeafAngleTarget(PlantInstance::LeafAngleDistributionTracker &tracker, float inclination, float azimuth, float total_weight, vec3 &target_normal,
                                  const PlantInstance::LeafAngleDistributionTracker::BladeCacheEntry *blade = nullptr) {
    if (tracker.lambda <= 0.f || tracker.bin_target_fraction.empty()) {
        return false;
    }

    // How this leaf's own facet area is spread over inclination bins, relative to the bin its mean normal
    // lands in. Aiming the blade at a bin does not put all of its area in that bin: a folded leaf straddles
    // several, so the deficit the aim actually relieves is the spread-weighted average of the deficits of the
    // bins it covers, not the deficit of the one bin it is pointed at. Scoring the single bin instead sends
    // every leaf at whichever bin is emptiest while its area lands mostly elsewhere, and the emptiest bin
    // stays empty however hard lambda pulls.
    const std::vector<float> *facet_kernel = nullptr;
    int kernel_origin = 0;
    if (blade != nullptr && tracker.track_elevation && !blade->facet_bin_kernel.empty()) {
        facet_kernel = &blade->facet_bin_kernel;
        kernel_origin = blade->facet_bin_kernel_origin;
    }

    const vec3 proposed_normal = sphere2cart(SphericalCoord(1.f, 0.5f * PI_F - inclination, azimuth));

    // The bin directions are rebuilt once per call rather than once per bin-visit. Only the tracked angles
    // vary from bin to bin, and an untracked angle takes the same value -- this leaf's own -- in every bin,
    // so the whole set is the outer product of at most 18 inclinations and 24 azimuths. Evaluating
    // leafAngleBinDirection() inside the loop instead cost a sin/cos pair for each of the 432 bins on every
    // leaf on every sub-step, which the profile showed dominating the choice.
    const size_t bin_count = tracker.bin_target_fraction.size();
    const int inclination_steps = tracker.track_elevation ? leaf_angle_inclination_bin_count : 1;
    const int azimuth_steps = tracker.track_azimuth ? leaf_angle_azimuth_bin_count : 1;

    static thread_local std::vector<float> sin_inclination, cos_inclination, sin_azimuth, cos_azimuth;
    sin_inclination.resize(inclination_steps);
    cos_inclination.resize(inclination_steps);
    sin_azimuth.resize(azimuth_steps);
    cos_azimuth.resize(azimuth_steps);

    for (int i = 0; i < inclination_steps; i++) {
        // sphere2cart() takes an elevation, so the polar angle carried here is pi/2 minus the inclination.
        const float bin_inclination = tracker.track_elevation ? 0.5f * PI_F * (float(i) + 0.5f) / float(leaf_angle_inclination_bin_count) : inclination;
        const float elevation = 0.5f * PI_F - bin_inclination;
        sin_inclination.at(i) = std::sin(elevation);
        cos_inclination.at(i) = std::cos(elevation);
    }
    for (int j = 0; j < azimuth_steps; j++) {
        const float bin_azimuth = tracker.track_azimuth ? deg2rad(tracker.ellipse_rotation_azimuth_degrees) + 2.f * PI_F * (float(j) + 0.5f) / float(leaf_angle_azimuth_bin_count) : azimuth;
        sin_azimuth.at(j) = std::sin(bin_azimuth);
        cos_azimuth.at(j) = std::cos(bin_azimuth);
    }

    int best_bin = -1;
    float best_cost = 0.f;
    for (size_t bin = 0; bin < bin_count; bin++) {
        // Shortfall as a fraction of what a bin is owed, clamped so that a wildly overfull or empty bin
        // cannot dominate the whole cost. Averaged over the bins this leaf's facets would actually land in.
        float shortfall = 0.f;
        if (facet_kernel == nullptr) {
            const float target_weight = tracker.bin_target_fraction.at(bin) * std::max(total_weight, 1e-9f);
            shortfall = std::clamp((target_weight - tracker.bin_weight.at(bin)) / std::max(target_weight, 1e-9f), -1.f, 1.f);
        } else {
            const int aimed_inclination_bin = tracker.track_elevation ? (tracker.track_azimuth ? int(bin) / leaf_angle_azimuth_bin_count : int(bin)) : 0;
            const int azimuth_offset = int(bin) - (tracker.track_azimuth && tracker.track_elevation ? aimed_inclination_bin * leaf_angle_azimuth_bin_count : 0);
            for (size_t kernel_index = 0; kernel_index < facet_kernel->size(); kernel_index++) {
                if ((*facet_kernel)[kernel_index] <= 0.f) {
                    continue;
                }
                // Reflected at both ends, matching the fold that depositLeafFacets() applies when the area
                // actually lands, so the score anticipates where the area goes rather than where it would go
                // if inclination could run past vertical or below horizontal.
                int landed_bin = aimed_inclination_bin + int(kernel_index) - kernel_origin;
                if (landed_bin < 0) {
                    landed_bin = -landed_bin - 1;
                }
                if (landed_bin >= leaf_angle_inclination_bin_count) {
                    landed_bin = 2 * leaf_angle_inclination_bin_count - landed_bin - 1;
                }
                landed_bin = std::clamp(landed_bin, 0, leaf_angle_inclination_bin_count - 1);

                const size_t landed_index = size_t(tracker.track_azimuth && tracker.track_elevation ? landed_bin * leaf_angle_azimuth_bin_count + azimuth_offset : landed_bin);
                const float target_weight = tracker.bin_target_fraction.at(landed_index) * std::max(total_weight, 1e-9f);
                shortfall += (*facet_kernel)[kernel_index] * std::clamp((target_weight - tracker.bin_weight.at(landed_index)) / std::max(target_weight, 1e-9f), -1.f, 1.f);
            }
        }

        const int inclination_index = tracker.track_elevation ? (tracker.track_azimuth ? int(bin) / leaf_angle_azimuth_bin_count : int(bin)) : 0;
        const int azimuth_index = tracker.track_azimuth ? (tracker.track_elevation ? int(bin) % leaf_angle_azimuth_bin_count : int(bin)) : 0;
        const float cos_elevation = cos_inclination.at(inclination_index);
        const vec3 bin_direction = make_vec3(cos_elevation * sin_azimuth.at(azimuth_index), cos_elevation * cos_azimuth.at(azimuth_index), sin_inclination.at(inclination_index));

        // Comparing bins by the cosine of the angle is monotonic in the angle itself, but the cost below
        // mixes the angle with the shortfall, so the arccos has to stay.
        const float angular_distance = acos_safe(std::clamp(proposed_normal * bin_direction, -1.f, 1.f));

        // Angular distance spans [0,pi] and the shortfall is clamped to [-1,1], so lambda is measured on the
        // same scale as the distance it is trading against.
        const float cost = angular_distance - tracker.lambda * shortfall;
        if (best_bin < 0 || cost < best_cost) {
            best_cost = cost;
            best_bin = int(bin);
        }
    }
    if (best_bin < 0) {
        return false;
    }

    // Somewhere inside the chosen bin rather than at its centre, so that the leaves filling one bin do not
    // all end up at exactly the same angle.
    helios::uniform_real_distribution<float> within_bin(0.f, 1.f);
    float target_inclination = inclination;
    float target_azimuth = azimuth;
    if (tracker.track_elevation) {
        const int inclination_bin = tracker.track_azimuth ? best_bin / leaf_angle_azimuth_bin_count : best_bin;
        const float lower = 0.5f * PI_F * float(inclination_bin) / float(leaf_angle_inclination_bin_count);
        const float upper = 0.5f * PI_F * float(inclination_bin + 1) / float(leaf_angle_inclination_bin_count);
        target_inclination = lower + within_bin(tracker.generator) * (upper - lower);
    }
    if (tracker.track_azimuth) {
        // Drawn from the distribution restricted to the chosen bin, by inverting its CDF between the bin's
        // two boundaries, so that an eccentric distribution is reproduced within a bin as well as across
        // bins. Drawing uniformly here would leave the azimuths flat inside every bin.
        const int azimuth_bin = tracker.track_elevation ? best_bin % leaf_angle_azimuth_bin_count : best_bin;
        const float ellipse_rotation = deg2rad(tracker.ellipse_rotation_azimuth_degrees);
        const float lower = 2.f * PI_F * float(azimuth_bin) / float(leaf_angle_azimuth_bin_count);
        const float upper = 2.f * PI_F * float(azimuth_bin + 1) / float(leaf_angle_azimuth_bin_count);
        const float lower_cdf = evaluate_ellipsoidal_azimuth_CDF(ellipse_rotation + lower, tracker.eccentricity_azimuth, tracker.ellipse_rotation_azimuth_degrees);
        const float upper_cdf = (azimuth_bin + 1 == leaf_angle_azimuth_bin_count) ? 1.f : evaluate_ellipsoidal_azimuth_CDF(ellipse_rotation + upper, tracker.eccentricity_azimuth, tracker.ellipse_rotation_azimuth_degrees);
        if (upper_cdf > lower_cdf) {
            target_azimuth = invert_ellipsoidal_azimuth_CDF(lower_cdf + within_bin(tracker.generator) * (upper_cdf - lower_cdf), tracker.eccentricity_azimuth, tracker.ellipse_rotation_azimuth_degrees);
        } else {
            target_azimuth = ellipse_rotation + lower + within_bin(tracker.generator) * (upper - lower);
        }
    }

    target_normal = sphere2cart(SphericalCoord(1.f, 0.5f * PI_F - target_inclination, target_azimuth));
    return true;
}

void PlantArchitecture::updatePlantLeafAngleDistributionTracking(uint plantID) {
    PlantInstance &plant_instance = plant_instances.at(plantID);
    if (!plant_instance.leaf_angle_tracking_enabled) {
        return;
    }
    PlantInstance::LeafAngleDistributionTracker &tracker = plant_instance.leaf_angle_tracker;

    // Reads a leaf's blade direction as an inclination folded into [0,pi/2] and an azimuth, or reports that
    // the blade faces no single direction.
    PlantInstance::LeafAngleDistributionTracker::BladeCacheEntry *blade_entry = nullptr;
    auto leafAngles = [&](uint objID, float &inclination, float &azimuth, float &area) {
        vec3 normal;
        if (!leafBladeNormalCached(context_ptr, objID, tracker.blade_primitive_cache, normal, area, &blade_entry)) {
            return false;
        }
        normal.z = std::fabs(normal.z);
        const SphericalCoord spherical = cart2sphere(normal);
        inclination = spherical.zenith;
        azimuth = spherical.azimuth;
        return true;
    };

    // ---- what the plant has now ----
    // Rebuilt every sub-step rather than carried forward, so that leaves lost to senescence, pruning or
    // harvest stop counting toward the distribution the moment they go, and so that a leaf still growing into
    // its target is counted where it currently is rather than where it is headed.
    std::fill(tracker.bin_weight.begin(), tracker.bin_weight.end(), 0.f);
    float total_weight = 0.f;

    for (const auto &shoot: plant_instance.shoot_tree) {
        for (const auto &phytomer: shoot->phytomers) {
            for (uint petiole_index = 0; petiole_index < phytomer->leaf_objIDs.size(); petiole_index++) {
                for (uint leaf_index = 0; leaf_index < phytomer->leaf_objIDs.at(petiole_index).size(); leaf_index++) {
                    float inclination = 0;
                    float azimuth = 0;
                    float area = 0;
                    if (!leafAngles(phytomer->leaf_objIDs.at(petiole_index).at(leaf_index), inclination, azimuth, area)) {
                        continue;
                    }
                    // Every facet of the blade, not the blade's mean direction: the histogram has to be in
                    // the same space as the target it is scored against.
                    depositLeafFacets(tracker, *blade_entry, inclination, azimuth, 1.f);
                    total_weight += area;
                }
            }
        }
    }

    // ---- give this sub-step's new leaves a target ----
    for (const std::pair<int, uint> &cohort_entry: tracker.pending_cohort) {
        const int shootID = cohort_entry.first;
        const uint node_index = cohort_entry.second;
        if (shootID < 0 || shootID >= int(plant_instance.shoot_tree.size())) {
            continue;
        }
        const std::shared_ptr<Shoot> &shoot = plant_instance.shoot_tree.at(shootID);
        if (node_index >= shoot->phytomers.size()) {
            continue;
        }
        const std::shared_ptr<Phytomer> &phytomer = shoot->phytomers.at(node_index);
        // A creation function may have stripped the leaves off this phytomer before it was ever visited.
        if (!phytomer->hasLeaf()) {
            continue;
        }

        for (uint petiole_index = 0; petiole_index < phytomer->leaf_objIDs.size(); petiole_index++) {
            for (uint leaf_index = 0; leaf_index < phytomer->leaf_objIDs.at(petiole_index).size(); leaf_index++) {
                if (petiole_index >= phytomer->leaf_angle_steering.size() || leaf_index >= phytomer->leaf_angle_steering.at(petiole_index).size()) {
                    continue;
                }
                Phytomer::LeafAngleSteering &steering = phytomer->leaf_angle_steering.at(petiole_index).at(leaf_index);
                if (steering.steered) {
                    continue;
                }

                float inclination = 0;
                float azimuth = 0;
                float area = 0;
                if (!leafAngles(phytomer->leaf_objIDs.at(petiole_index).at(leaf_index), inclination, azimuth, area)) {
                    continue;
                }
                const vec3 proposed_normal = sphere2cart(SphericalCoord(1.f, 0.5f * PI_F - inclination, azimuth));

                // With lambda at zero there is nothing to trade against staying put, so the leaf keeps the
                // orientation the model gave it and is simply counted where it already is.
                vec3 chosen_target;
                if (!chooseLeafAngleTarget(tracker, inclination, azimuth, total_weight, chosen_target, blade_entry)) {
                    steering.steered = false;
                    continue;
                }

                // Move the leaf's area from the bin it currently occupies to the bin it has just been aimed
                // at, so the rest of this cohort sees the bin it took and the leaves of one sub-step spread
                // out instead of all piling into the same empty bin.
                //
                // Moved rather than added. The histogram above has already counted this leaf where it
                // presently sits -- it exists by the time the cohort is solved -- so crediting its target bin
                // as well counted it twice and inflated the running total with it. Every bin's share of that
                // total then shifted, so a single new leaf corrupted the shortfall of bins it had nothing to
                // do with.
                depositLeafFacets(tracker, *blade_entry, inclination, azimuth, -1.f);
                {
                    vec3 folded = chosen_target;
                    folded.z = std::fabs(folded.z);
                    const SphericalCoord target_spherical = cart2sphere(folded);
                    depositLeafFacets(tracker, *blade_entry, target_spherical.zenith, target_spherical.azimuth, 1.f);
                }

                steering.steered = true;
                steering.target_normal = chosen_target;
                steering.scale_at_last_step = (petiole_index < phytomer->current_leaf_scale_factor.size()) ? phytomer->current_leaf_scale_factor.at(petiole_index) : 0.f;
            }
        }
    }
    tracker.pending_cohort.clear();

    // ---- turn the expanding leaves a little further toward their targets ----
    // A leaf covers the fraction of its remaining turn that matches the fraction of its remaining growth it
    // just completed, so it arrives exactly as it reaches full size and moves monotonically on the way. A
    // leaf that has finished expanding is never touched again, which is what keeps a grown plant still.
    for (const auto &shoot: plant_instance.shoot_tree) {
        for (const auto &phytomer: shoot->phytomers) {
            for (uint petiole_index = 0; petiole_index < phytomer->leaf_angle_steering.size(); petiole_index++) {
                if (petiole_index >= phytomer->current_leaf_scale_factor.size()) {
                    continue;
                }
                const float scale = phytomer->current_leaf_scale_factor.at(petiole_index);

                for (uint leaf_index = 0; leaf_index < phytomer->leaf_angle_steering.at(petiole_index).size(); leaf_index++) {
                    Phytomer::LeafAngleSteering &steering = phytomer->leaf_angle_steering.at(petiole_index).at(leaf_index);
                    if (!steering.steered) {
                        continue;
                    }
                    if (leaf_index >= phytomer->leaf_objIDs.at(petiole_index).size() || !context_ptr->doesObjectExist(phytomer->leaf_objIDs.at(petiole_index).at(leaf_index))) {
                        continue;
                    }

                    const float previous_scale = steering.scale_at_last_step;
                    const float remaining = 1.f - previous_scale;
                    // Either the leaf is done growing, or it covers its share of what is left of the turn.
                    const float step_fraction = (scale >= 1.f || remaining <= 1e-4f) ? 1.f : std::clamp((scale - previous_scale) / remaining, 0.f, 1.f);
                    if (step_fraction <= 0.f) {
                        continue;
                    }

                    vec3 current_normal;
                    float current_area = 0;
                    PlantInstance::LeafAngleDistributionTracker::BladeCacheEntry *current_blade = nullptr;
                    if (!leafBladeNormalCached(context_ptr, phytomer->leaf_objIDs.at(petiole_index).at(leaf_index), tracker.blade_primitive_cache, current_normal, current_area, &current_blade)) {
                        continue;
                    }
                    // The blade's true direction, before the fold below. setLeafNormal() turns the leaf from
                    // where it actually faces, so it must be given the unfolded normal; the folded copy is
                    // only for deciding which angle bin the leaf belongs to.
                    const vec3 measured_normal = current_normal;
                    current_normal.z = std::fabs(current_normal.z);

                    // Re-choose where this leaf is headed, against the deficits as they stand now. A leaf is
                    // only committed to a target once it stops growing: while it is still expanding the
                    // population around it is changing under it, and the bins that were short when it emerged
                    // may be the fullest by the time it finishes. Holding it to that first choice makes the
                    // controller open-loop, so each leaf carries the error of one early, noisy snapshot for
                    // the rest of its life.
                    if (scale < 1.f) {
                        const SphericalCoord current_spherical = cart2sphere(current_normal);
                        vec3 rechosen_target;
                        if (chooseLeafAngleTarget(tracker, current_spherical.zenith, current_spherical.azimuth, total_weight, rechosen_target, current_blade)) {
                            // Keep the running histogram consistent with where this leaf is now headed: take
                            // its area out of the bin it was aimed at and put it in the new one.
                            vec3 previous_folded = steering.target_normal;
                            previous_folded.z = std::fabs(previous_folded.z);
                            const SphericalCoord previous_spherical = cart2sphere(previous_folded);
                            depositLeafFacets(tracker, *current_blade, previous_spherical.zenith, previous_spherical.azimuth, -1.f);

                            vec3 new_folded = rechosen_target;
                            new_folded.z = std::fabs(new_folded.z);
                            const SphericalCoord new_spherical = cart2sphere(new_folded);
                            depositLeafFacets(tracker, *current_blade, new_spherical.zenith, new_spherical.azimuth, 1.f);

                            steering.target_normal = rechosen_target;
                        }
                    }

                    // Interpolate along the great circle between where the blade faces and where it is going.
                    const float separation = acos_safe(std::clamp(current_normal * steering.target_normal, -1.f, 1.f));
                    vec3 step_normal = steering.target_normal;
                    if (separation > 1e-4f && step_fraction < 1.f) {
                        vec3 axis = cross(current_normal, steering.target_normal);
                        if (axis.magnitude() > 1e-6f) {
                            step_normal = rodrigues(current_normal, axis.normalize(), separation * step_fraction);
                        }
                    }

                    phytomer->setLeafNormal(petiole_index, leaf_index, step_normal, &measured_normal);
                    steering.scale_at_last_step = scale;

                    // Once the leaf is fully grown it has arrived, and must never be moved again.
                    if (scale >= 1.f) {
                        steering.steered = false;
                    }
                }
            }
        }
    }
}

void PlantArchitecture::disablePlantLeafAngleDistributionTracking(uint plantID) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::disablePlantLeafAngleDistributionTracking): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }
    PlantInstance &plant_instance = plant_instances.at(plantID);
    plant_instance.leaf_angle_tracking_enabled = false;
    plant_instance.leaf_angle_tracker.pending_cohort.clear();
}

bool PlantArchitecture::isPlantLeafAngleDistributionTrackingEnabled(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::isPlantLeafAngleDistributionTrackingEnabled): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }
    return plant_instances.at(plantID).leaf_angle_tracking_enabled;
}

void PlantArchitecture::setPlantLeafAngleDistribution(const std::vector<uint> &plantIDs, float Beta_mu_inclination, float Beta_nu_inclination, float eccentricity, float ellipse_rotation_degrees) const {
    if (Beta_mu_inclination <= 0.f) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantLeafAngleDistribution): Beta_mu_inclination must be greater than or equal to zero.");
    } else if (Beta_nu_inclination <= 0.f) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantLeafAngleDistribution): Beta_nu_inclination must be greater than or equal to zero.");
    } else if (eccentricity < 0.f || eccentricity > 1.f) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantLeafAngleDistribution): Eccentricity must be between 0 and 1.");
    }

    setPlantLeafAngleDistribution_private(plantIDs, Beta_mu_inclination, Beta_nu_inclination, eccentricity, ellipse_rotation_degrees, true, true);
}


helios::vec3 PlantArchitecture::getPlantBasePosition(const uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantBasePosition): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }
    return plant_instances.at(plantID).base_position;
}

std::vector<helios::vec3> PlantArchitecture::getPlantBasePosition(const std::vector<uint> &plantIDs) const {
    std::vector<vec3> positions;
    positions.reserve(plantIDs.size());
    for (uint plantID: plantIDs) {
        positions.push_back(getPlantBasePosition(plantID));
    }
    return positions;
}

float PlantArchitecture::sumPlantLeafArea(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::sumPlantLeafArea): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    std::vector<uint> leaf_objIDs = getPlantLeafObjectIDs(plantID);

    float area = 0;
    for (uint objID: leaf_objIDs) {
        area += getLeafBladeArea(objID);
    }

    return area;
}

float PlantArchitecture::getLeafBladeArea(uint leaf_objID) const {
    if (!context_ptr->doesObjectExist(leaf_objID)) {
        helios_runtime_error("ERROR (PlantArchitecture::getLeafBladeArea): Leaf object with ID of " + std::to_string(leaf_objID) + " does not exist.");
    }

    float area = context_ptr->getObjectArea(leaf_objID);
    const std::vector<uint> petiolule_UUIDs = context_ptr->filterPrimitivesByData(context_ptr->getObjectPrimitiveUUIDs(leaf_objID), "object_label", "petiolule");
    for (const uint UUID: petiolule_UUIDs) {
        area -= context_ptr->getPrimitiveArea(UUID);
    }
    return area;
}

// Shadow-propagation model constants (Palubicki et al. 2009, "Self-organizing tree models for image synthesis", ACM ToG 28(3)).
namespace {
    //! Shadow deposited by a leaf into the voxel directly beneath it. Also the self-shading correction added back in when
    //! evaluating exposure, so that an organ does not shade itself.
    constexpr float shadow_strength_a = 0.018f;
    //! Base of the geometric decay of shadow with vertical distance below the source. Must be > 1.
    constexpr float shadow_decay_b = 2.f;
    //! Number of voxel layers the shadow pyramid propagates downward.
    /** Raising this to 8 was tried, to give the upper canopy enough vertical reach to shade the lower canopy: at the
        grid's ~0.3 m voxels, 3 layers reaches less than a metre, so on a 6 m tree the height gradient in the light
        field is weak and the lateral crown-depth term (which is purely radial) dominates. It does produce the
        intended gradient -- the lower canopy goes from being BRIGHTER than the middle to being the darkest part of
        the crown.

        It also makes the tree denser, which is the opposite of what the gradient was wanted for. Measured on the
        Aldrich reference at qmax 8 against qmax 3: 661 branches and 484.5 m of wood against 562 and 408.1 m, with
        almost all of the excess in the 1-3 m band (1-2 m origins 186 -> 215, 2-3 m wood 126.0 -> 159.6 m) against a
        reference of 509 branches and 403.6 m. Darkening the crown lowers light exposure, and exposure gated bud
        break as well as shedding at the time, so the net effect ran through recruitment rather than mortality.

        Note that the calibration objective PREFERS qmax 8 (6.149 against 6.644), because more upper-crown wood pulls
        widest_height_fraction down (2.08 -> 1.73) and the objective has no term that sees the lower-crown
        thickening. The renders disagree with it. Left at 3.
    */
    constexpr int shadow_depth_qmax = 3;
    //! Light exposure of a completely unshaded organ.
    constexpr float shadow_full_exposure_C = 1.f;
    //! Extinction coefficient of the exponential attenuation of light exposure with accumulated shadow.
    constexpr float shadow_extinction_k = 1.f;
    //! Shadow contributed per voxel of depth beneath the crown surface, representing occlusion of diffuse side light. This is
    //! what separates a low branch on the OUTSIDE of the crown (depth 0, well lit) from one buried in the middle.
    constexpr float shadow_lateral_weight = 0.55f;
    //! Rate at which a leaf's shadow falls off with horizontal offset within the pyramid, per voxel of offset.
    constexpr float shadow_horizontal_falloff = 1.2f;

    //! Light reaching the foliage a fine branch supports, as a fraction of the mean over the whole plant, below which the branch
    //! becomes a candidate for shedding.
    /** Self-pruning: a real tree abscises shaded, unproductive branches continuously, and the model previously had no
        branch mortality at all in parameter-based growth mode -- every twig ever produced survived indefinitely. That
        left the branching hierarchy with far too fat a tail (measured against a Phytograph QSM reference almond: 272 branches
        at order 5 against the reference's 40, and only 24% of woody length in orders 1-2 against the reference's 45%).

        Shedding is the right mechanism rather than suppressing bud break, because suppression compounds along the
        parent chain -- a branch only reaches high order if every ancestor also broke bud -- so it removes branches
        before they ever photosynthesise and starves the girth of the wood that remains. Shedding removes them only
        after they have built and supported the structure below them.

        A branch is judged by the leaf-area-weighted mean light over every leaf it supports -- its own, and those of all the
        shoots it carries -- and by that mean relative to the whole plant's. Judging the light at the branch's tip instead assumed
        its foliage sits there: on a limb clothed in short leafy shoots, with its own laterals grown past its end, the tip is only
        a point inside the crown, and the limb was shed together with a well-lit crown it carried. Judging against a fixed light
        level instead made the rule a function of how much foliage the species carries: a crown with three times the leaf area
        is darker throughout, and the same threshold then sheds most of it. Relative to its own plant, a branch is shed when it
        is doing worse than its neighbours, whatever the leaf size, leaf count or shoot types of the species.
    */
    constexpr float branch_shedding_relative_light_threshold = 0.85f;
    //! Share of the plant's leaf area carried by a branch at which its probability of being shed has fallen by a factor of e.
    constexpr float branch_shedding_foliage_share_scale = 0.02f;
    //! Edge length (m) of the voxels of the leaf area density field the light for branch shedding is computed in.
    constexpr float branch_shedding_voxel_size = 0.25f;
    //! Fraction of leaf area projected toward a beam, for the attenuation of light through foliage (spherical leaf angle distribution).
    constexpr float branch_shedding_projection_G = 0.5f;
    //! Per-season probability of shedding a branch at zero light exposure, falling linearly to zero at the threshold.
    constexpr float branch_shedding_probability_max = 0.95f;

    //! Per-season probability of shedding a non-structural branch sitting at the very bottom of the crown.
    /** Independent of the light field, and deliberately so. Every mechanism tried that acts THROUGH the light field
        extinguishes itself: removing a branch removes the foliage whose shadow justified removing it, so the rule
        switches off as it acts. Measured while exposure also gated bud break, raising the light threshold
        from 0.65 to 0.88 moved the shed count only from 6 to 20 out of ~500 shoots while the lower canopy got
        BRIGHTER (0.704 -> 0.845), and deepening the shadow pyramid added 99 branches rather than removing any.

        The references carry their wood high: across 1 m bands from the ground the Aldrich QSM trees run
        28.7/58.1/86.0/119.7/74.8/32.7 m of wood, peaking at 3-4 m, while the model runs
        9.3/117.7/126.0/95.1/51.2/8.6 m, peaking at 2-3 m and nearly empty above 5 m. Total wood is right (408 m
        against 404 m); its vertical placement is not. This term removes low wood directly so that the crown's mass
        can move upward, and is applied on its own path rather than as a multiplier on the light test, which only
        reaches branches that are already shed candidates.

        Set to 0 to disable.
    */
    constexpr float branch_shedding_low_crown_probability = 0.f;
    //! Height, as a fraction of crown height, above which the low-crown term does not act at all.
    constexpr float branch_shedding_low_crown_span = 0.5f;
    //! Radial position, as a fraction of crown radius, beyond which the low-crown term does not act at all.
    /** The lower crown's outer shell is thin -- measured on a grown Aldrich model, the outer radial third of the
        lower crown holds 42-64 shoots against 96-156 in the middle third -- so a rule that is uniform in radius
        takes proportionally from the population least able to absorb it, and each loss opens a visible gap at a
        scaffold base. That reads as bare wood at the head of each limb and a hard V-shaped crown. Real trees keep
        these branches: they sit on the crown surface with open sky beside them and are the best-lit wood in the
        lower canopy, which is exactly why in-row light supports outer branching low down.
    */
    constexpr float branch_shedding_low_crown_outer_exempt = 0.65f;

    //! Number of completed dormancy cycles a branch must survive before it can be shed.
    constexpr uint branch_shedding_min_dormancy_cycles = 1;

    //! Pack an integer voxel coordinate into a single key. The offset keeps negative coordinates positive, and the plant-local
    //! grids are far smaller than the +-1e5 range this supports.
    inline long long packVoxelKey(int i, int j, int k) {
        constexpr long long offset = 100000;
        constexpr long long span = 2 * offset;
        return (static_cast<long long>(i) + offset) * span * span + (static_cast<long long>(j) + offset) * span + (static_cast<long long>(k) + offset);
    }
} // namespace

namespace {
    //! Fraction of a parent's laterals promoted each season. The rest are left at their current priority.
    constexpr float growth_priority_promoted_fraction = 0.25f;
    //! Multiplier applied to a promoted shoot's priority each season it leads its siblings.
    constexpr float growth_priority_gain = 1.6f;
    //! Ceiling on the accumulated priority, so a persistently dominant limb cannot run away without bound.
    constexpr float growth_priority_max = 4.f;
    //! Floor on a suppressed shoot's priority, so a shaded sibling is stunted rather than eliminated.
    constexpr float growth_priority_min = 0.5f;
    //! Minimum number of siblings before promotion applies. Below this there is no meaningful competition.
    constexpr uint growth_priority_min_siblings = 3;
} // namespace

bool PlantArchitecture::isStructuralShoot(uint plantID, uint shootID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::isStructuralShoot): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }
    const PlantInstance &plant_instance = plant_instances.at(plantID);
    if (shootID >= plant_instance.shoot_tree.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::isStructuralShoot): Shoot with ID of " + std::to_string(shootID) + " does not exist on plant " + std::to_string(plantID) + ".");
    }
    const std::string &label = plant_instance.shoot_tree.at(shootID)->shoot_type_label;
    // Fine distal wood is what the model grows freely and what self-pruning acts on; everything else -- the
    // base stem, the trunk, the scaffolds -- is structure laid down by training and is retained.
    return label != "proleptic" && label != "sylleptic";
}

void PlantArchitecture::updateGrowthPriority(uint plantID) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::updateGrowthPriority): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    PlantInstance &plant_instance = plant_instances.at(plantID);
    const std::vector<std::shared_ptr<Shoot>> &shoot_tree = plant_instance.shoot_tree;

    // Light is read from the grid captured at the season's peak canopy, the same signal the shedding rule uses:
    // priority is decided at the dormancy boundary, when the live canopy is empty and the live grid with it.
    const std::unordered_map<long long, float> &grid = plant_instance.season_peak_shadow_grid;
    const std::unordered_map<long long, int> &depth_grid = plant_instance.season_peak_crown_depth_grid;
    const float voxel_size = plant_instance.season_peak_shadow_grid_voxel_size;

    if (grid.empty() || voxel_size <= 0.f) {
        return;
    }

    // Group the live shoots by their parent, so that siblings compete only against each other.
    //
    // Structural axes are excluded, on the same branching-order test the shedding rule uses. A tree carries
    // three to five scaffolds under one trunk, so without this they compete as siblings and one of them wins
    // the draw every season until it hits the priority cap -- a single scaffold twice the height of the rest,
    // shooting clear out of the crown. The scaffolds are set by the training of the tree, not by competition
    // between them, so they are not candidates for promotion or suppression.
    std::map<int, std::vector<uint>> siblings_by_parent;
    for (const auto &shoot: shoot_tree) {
        if (shoot->parent_shoot_ID < 0 || shoot->phytomers.empty() || shoot->shoot_internode_vertices.empty()) {
            continue;
        }
        if (isStructuralShoot(plantID, shoot->ID)) {
            continue;
        }
        siblings_by_parent[shoot->parent_shoot_ID].push_back(shoot->ID);
    }

    for (auto &entry: siblings_by_parent) {
        std::vector<uint> &siblings = entry.second;
        if (siblings.size() < growth_priority_min_siblings) {
            continue;
        }

        // Rank by the light reaching each shoot's tip, which is where its own foliage sits.
        std::vector<std::pair<float, uint>> ranked;
        ranked.reserve(siblings.size());
        for (uint shootID: siblings) {
            const vec3 &tip = shoot_tree.at(shootID)->shoot_internode_vertices.back().back();
            ranked.emplace_back(shadowGridLightExposure(grid, depth_grid, voxel_size, plant_instance.shadow_grid_origin, tip), shootID);
        }
        std::sort(ranked.begin(), ranked.end(), [](const std::pair<float, uint> &a, const std::pair<float, uint> &b) { return a.first > b.first; });

        // Promote the best-lit fraction, always at least one, never all of them: the point is divergence
        // between siblings, so a promotion that included every sibling would express nothing.
        auto promoted_count = size_t(std::ceil(growth_priority_promoted_fraction * float(ranked.size())));
        promoted_count = std::max(size_t(1), std::min(promoted_count, ranked.size() - 1));

        // Suppression of the losers, paired with promotion of the winners. Adding growth to the leaders alone
        // couples differentiation to tree size: priority buys length, length is what makes the tree tall, and
        // so the settings that produced a realistic gradient also produced trees more than half again too
        // tall. Taking the same growth away from the shaded siblings lets the gradient steepen at roughly
        // fixed total length.
        for (size_t i = promoted_count; i < ranked.size(); i++) {
            std::shared_ptr<Shoot> &shoot = plant_instance.shoot_tree.at(ranked.at(i).second);
            if (!shoot->growth_priority_baseline_set) {
                shoot->growth_priority_base_max_nodes = shoot->shoot_parameters.max_nodes.val();
                shoot->growth_priority_base_max_nodes_per_season = shoot->shoot_parameters.max_nodes_per_season.val();
                shoot->growth_priority_base_internode_length_max = shoot->shoot_parameters.internode_length_max.val();
                shoot->growth_priority_base_bud_break_max = shoot->shoot_parameters.vegetative_bud_break_probability_max.val();
                shoot->growth_priority_baseline_set = true;
            }
            shoot->growth_priority = std::fmax(growth_priority_min, shoot->growth_priority / growth_priority_gain);

            const float suppressed_per_factor = std::sqrt(shoot->growth_priority);
            shoot->shoot_parameters.max_nodes = std::max(1u, uint(std::round(float(shoot->growth_priority_base_max_nodes) * suppressed_per_factor)));
            shoot->shoot_parameters.max_nodes_per_season = std::max(1u, uint(std::round(float(shoot->growth_priority_base_max_nodes_per_season) * suppressed_per_factor)));
            shoot->shoot_parameters.internode_length_max = shoot->growth_priority_base_internode_length_max * suppressed_per_factor;
            shoot->shoot_parameters.vegetative_bud_break_probability_max = std::clamp(shoot->growth_priority_base_bud_break_max * shoot->growth_priority, 0.f, 1.f);
        }

        for (size_t i = 0; i < promoted_count; i++) {
            std::shared_ptr<Shoot> &shoot = plant_instance.shoot_tree.at(ranked.at(i).second);

            // Capture the shoot-type baseline once. Everything below is computed from it, never from the
            // live values: re-multiplying those each season compounds geometrically and capping
            // growth_priority does not prevent it, since the parameters are what actually grow. A shoot
            // promoted seven seasons running reached 1.6^7 = 27x its node count that way, and the trees came
            // out 29 m tall against a 6.5 m reference.
            if (!shoot->growth_priority_baseline_set) {
                shoot->growth_priority_base_max_nodes = shoot->shoot_parameters.max_nodes.val();
                shoot->growth_priority_base_max_nodes_per_season = shoot->shoot_parameters.max_nodes_per_season.val();
                shoot->growth_priority_base_internode_length_max = shoot->shoot_parameters.internode_length_max.val();
                shoot->growth_priority_base_bud_break_max = shoot->shoot_parameters.vegetative_bud_break_probability_max.val();
                shoot->growth_priority_baseline_set = true;
            }

            shoot->growth_priority = std::fmin(growth_priority_max, shoot->growth_priority * growth_priority_gain);

            // Priority buys length, and length in this model is nodes multiplied by internode length. Note
            // that elongation_rate_instantaneous is deliberately NOT the lever here: dL_internode is clamped
            // by fmin(1, ...) against the internode's own target length, so a faster rate only reaches the
            // same target sooner and cannot make a shoot longer.
            //
            // All three caps have to move together. max_nodes is the lifetime ceiling, so without it a
            // promoted shoot stops where its siblings do; max_nodes_per_season is what a shoot may add in one
            // year, so without it the extra ceiling takes decades the tree does not have; and internode
            // length is what makes a limb's nodes longer than a twig's rather than merely more numerous.
            // Priority is split between node count and internode length rather than applied to both in full.
            // Applied to both, a priority of p lengthens the shoot by p^2 -- at the cap of 4 that is 16x, and
            // the trees came out nearly three times too tall. The square root of the priority in each factor
            // makes the shoot's length scale as the priority itself.
            const float priority_per_factor = std::sqrt(shoot->growth_priority);
            shoot->shoot_parameters.max_nodes = uint(std::round(float(shoot->growth_priority_base_max_nodes) * priority_per_factor));
            shoot->shoot_parameters.max_nodes_per_season = uint(std::round(float(shoot->growth_priority_base_max_nodes_per_season) * priority_per_factor));
            shoot->shoot_parameters.internode_length_max = shoot->growth_priority_base_internode_length_max * priority_per_factor;

            // The compounding term, and the reason this mechanism exists. Length and girth parameters rescale
            // every branch together and so cannot make one lateral structurally bigger than another: girth
            // follows downstream leaf area through a square root, and the model's laterals span only about 10x
            // in leaf area against the several-hundred-fold subtree concentration measured in the references
            // (top-to-median downstream subtree volume 1319x on tree 7, 547x on tree 3). Concentration has to
            // come from a branch's share of NEW children depending on how established it already is: a lateral
            // that wins the light ranking breaks more of its buds, carries a larger subtree, and wins again.
            // Applied at full priority rather than its square root, since this is the term meant to compound.
            shoot->shoot_parameters.vegetative_bud_break_probability_max = std::clamp(shoot->growth_priority_base_bud_break_max * shoot->growth_priority, 0.f, 1.f);
        }
    }
}

void PlantArchitecture::updateShadowGrid(uint plantID) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::updateShadowGrid): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    PlantInstance &plant_instance = plant_instances.at(plantID);

    std::vector<vec3> leaf_bases = getPlantLeafBases(plantID);
    if (leaf_bases.empty()) {
        plant_instance.shadow_grid.clear();
        plant_instance.crown_depth_grid.clear();
        plant_instance.shadow_grid_voxel_size = 0.f;
        plant_instance.shadow_grid_leaf_count = 0;
        return;
    }

    // Rebuilding the grid stamps a pyramid of voxels for every leaf, so on a mature crown it is by far the most expensive thing
    // in the timestep. The grid only feeds branch shedding and growth priority, which respond to how full the crown is rather
    // than to exact leaf geometry, so it is rebuilt when the leaf count changes and reused otherwise.
    if (leaf_bases.size() == plant_instance.shadow_grid_leaf_count) {
        return;
    }
    plant_instance.shadow_grid_leaf_count = leaf_bases.size();
    plant_instance.shadow_grid.clear();

    // Size the voxels from the crown extent so the grid resolution tracks the plant as it grows. A target of ~20 voxels across
    // the widest crown dimension keeps the grid coarse enough to be cheap and fine enough to resolve interior from surface.
    vec3 crown_min = leaf_bases.front();
    vec3 crown_max = leaf_bases.front();
    for (const vec3 &base: leaf_bases) {
        crown_min = make_vec3(std::min(crown_min.x, base.x), std::min(crown_min.y, base.y), std::min(crown_min.z, base.z));
        crown_max = make_vec3(std::max(crown_max.x, base.x), std::max(crown_max.y, base.y), std::max(crown_max.z, base.z));
    }
    float crown_extent = std::max(std::max(crown_max.x - crown_min.x, crown_max.y - crown_min.y), crown_max.z - crown_min.z);
    constexpr int target_voxels_across_crown = 20;
    constexpr float min_voxel_size = 0.02f;
    float voxel_size = std::max(min_voxel_size, crown_extent / float(target_voxels_across_crown));
    plant_instance.shadow_grid_voxel_size = voxel_size;

    // Voxels actually containing foliage. These define the crown volume that the depth flood below operates on; the shadow
    // pyramid extends beyond them, but a voxel with no foliage is not part of the crown.
    std::set<long long> occupied_voxels;

    // Each leaf casts a square pyramid of shadow into the voxels below it: voxels (I+-p, J-q, K+-p) receive a*b^(-q), for
    // q in [0, q_max] and p in [0, q], so the footprint widens by one voxel per layer of descent.
    for (const vec3 &leaf_base: leaf_bases) {
        const vec3 base = leaf_base - plant_instance.shadow_grid_origin;
        int leaf_i = int(std::floor(base.x / voxel_size));
        int leaf_j = int(std::floor(base.z / voxel_size)); // z is the vertical axis in Helios
        int leaf_k = int(std::floor(base.y / voxel_size));

        occupied_voxels.insert(packVoxelKey(leaf_i, leaf_j, leaf_k));

        for (int q = 0; q <= shadow_depth_qmax; q++) {
            float shadow_increment = shadow_strength_a * powf(shadow_decay_b, -float(q));
            for (int di = -q; di <= q; di++) {
                for (int dk = -q; dk <= q; dk++) {
                    // Attenuate across the pyramid as well as down it. Palubicki et al. deposit the same value everywhere in a
                    // layer, so a leaf shades a voxel far off to the side exactly as strongly as the one directly beneath it.
                    // On a vase-shaped crown that is badly wrong: the narrow lower canopy sits under the full width of the upper
                    // crown, so every leaf up there shades it at full strength and the lower canopy is pruned away even where it
                    // is on the crown surface with open sky beside it. Falling off with horizontal offset keeps a leaf's shadow
                    // concentrated beneath it, which is both more physical and what stops the lower canopy being over-pruned.
                    float horizontal_offset = sqrtf(float(di * di + dk * dk));
                    float lateral_falloff = 1.f / (1.f + shadow_horizontal_falloff * horizontal_offset);
                    plant_instance.shadow_grid[packVoxelKey(leaf_i + di, leaf_j - q, leaf_k + dk)] += shadow_increment * lateral_falloff;
                }
            }
        }
    }

    // Crown depth: flood inward from the crown surface so that each occupied voxel knows how far it sits from open air in ANY
    // direction, not just how much canopy is stacked above it. A surface voxel (one with at least one empty 6-neighbour) is at
    // depth 0, its occupied neighbours at depth 1, and so on. This is a breadth-first sweep over occupied voxels only, so it
    // costs O(number of foliage voxels) and never touches the empty space around the plant.
    plant_instance.crown_depth_grid.clear();

    // Unpack helper matching packVoxelKey().
    constexpr long long key_offset = 100000;
    constexpr long long key_span = 2 * key_offset;
    auto neighbour_key = [&](long long key, int di, int dj, int dk) {
        long long k_component = key % key_span;
        long long j_component = (key / key_span) % key_span;
        long long i_component = key / (key_span * key_span);
        return packVoxelKey(int(i_component - key_offset) + di, int(j_component - key_offset) + dj, int(k_component - key_offset) + dk);
    };

    const int neighbour_offsets[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};

    // A vector used as a FIFO (index-advanced rather than pop_front) avoids pulling in <deque>, which global.h does not include.
    std::vector<long long> flood_queue;
    for (long long key: occupied_voxels) {
        bool on_surface = false;
        for (const auto &offset: neighbour_offsets) {
            if (occupied_voxels.find(neighbour_key(key, offset[0], offset[1], offset[2])) == occupied_voxels.end()) {
                on_surface = true;
                break;
            }
        }
        if (on_surface) {
            plant_instance.crown_depth_grid[key] = 0;
            flood_queue.push_back(key);
        }
    }

    for (size_t queue_index = 0; queue_index < flood_queue.size(); queue_index++) {
        long long key = flood_queue[queue_index];
        int depth = plant_instance.crown_depth_grid.at(key);
        for (const auto &offset: neighbour_offsets) {
            long long neighbour = neighbour_key(key, offset[0], offset[1], offset[2]);
            if (occupied_voxels.find(neighbour) != occupied_voxels.end() && plant_instance.crown_depth_grid.find(neighbour) == plant_instance.crown_depth_grid.end()) {
                plant_instance.crown_depth_grid[neighbour] = depth + 1;
                flood_queue.push_back(neighbour);
            }
        }
    }
}

float PlantArchitecture::shadowGridLightExposure(const std::unordered_map<long long, float> &grid, const std::unordered_map<long long, int> &depth_grid, float voxel_size, const helios::vec3 &grid_origin, const helios::vec3 &position) const {
    if (grid.empty() || voxel_size <= 0.f) {
        // No canopy to shade with -> fully exposed.
        return shadow_full_exposure_C;
    }

    const vec3 grid_position = position - grid_origin;
    int i = int(std::floor(grid_position.x / voxel_size));
    int j = int(std::floor(grid_position.z / voxel_size));
    int k = int(std::floor(grid_position.y / voxel_size));
    long long key = packVoxelKey(i, j, k);

    // Vertical component: how much canopy sits above this point. On its own this penalizes any low branch, including one on
    // the outside of the crown with open sky beside it, because it only ever looks upward.
    auto it = grid.find(key);
    float shadow = (it == grid.end()) ? 0.f : it->second;

    // Lateral component: how deep this point sits beneath the crown surface, in any direction. A point on the crown surface has
    // depth 0 and receives full side light regardless of how much canopy is above it; a point buried in the middle of the crown
    // is enclosed from every side. Points outside the foliage volume entirely are treated as surface points.
    auto depth_it = depth_grid.find(key);
    int crown_depth = (depth_it == depth_grid.end()) ? 0 : depth_it->second;
    float lateral_shadow = shadow_lateral_weight * float(crown_depth);
    shadow += lateral_shadow;

    // The self-shading correction removes the querying organ's own deposit into this voxel, so it does not shade itself.
    float shadow_from_others = std::max(shadow - shadow_strength_a, 0.f);

    // Exponential (Beer-Lambert) attenuation rather than the linear Q = C - s of Palubicki et al. Their trees are grown
    // incrementally with the shadow feeding back at every step, so the accumulated shadow never gets far past the point where a
    // linear law reaches zero. Evaluating the same linear law on an already-dense mature crown saturates it: shadow accumulates
    // in proportion to the number of leaves overhead, so beyond a few dozen leaves every interior voxel clamps to exactly zero
    // exposure and shade-based shedding can no longer distinguish "dense" from "very dense". The exponential form is monotonic
    // over the full range and never saturates.
    return shadow_full_exposure_C * expf(-shadow_extinction_k * shadow_from_others);
}

float PlantArchitecture::getShadowLightExposureAtPoint(uint plantID, const helios::vec3 &position) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getShadowLightExposureAtPoint): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }
    const PlantInstance &plant_instance = plant_instances.at(plantID);
    return shadowGridLightExposure(plant_instance.shadow_grid, plant_instance.crown_depth_grid, plant_instance.shadow_grid_voxel_size, plant_instance.shadow_grid_origin, position);
}

float PlantArchitecture::getSeasonPeakLightExposureAtPoint(uint plantID, const helios::vec3 &position) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getSeasonPeakLightExposureAtPoint): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }
    const PlantInstance &plant_instance = plant_instances.at(plantID);
    return shadowGridLightExposure(plant_instance.season_peak_shadow_grid, plant_instance.season_peak_crown_depth_grid, plant_instance.season_peak_shadow_grid_voxel_size, plant_instance.shadow_grid_origin, position);
}

void PlantArchitecture::captureSeasonPeakLeaves(uint plantID) {

    PlantInstance &plant_instance = plant_instances.at(plantID);
    plant_instance.season_peak_leaf_positions.clear();
    plant_instance.season_peak_leaf_areas.clear();
    plant_instance.season_peak_leaf_shootIDs.clear();

    for (const auto &shoot: plant_instance.shoot_tree) {
        for (const auto &phytomer: shoot->phytomers) {
            for (size_t petiole = 0; petiole < phytomer->leaf_objIDs.size() && petiole < phytomer->leaf_bases.size(); petiole++) {
                for (size_t leaf = 0; leaf < phytomer->leaf_objIDs.at(petiole).size() && leaf < phytomer->leaf_bases.at(petiole).size(); leaf++) {
                    const uint leaf_objID = phytomer->leaf_objIDs.at(petiole).at(leaf);
                    if (!context_ptr->doesObjectExist(leaf_objID)) {
                        continue;
                    }
                    plant_instance.season_peak_leaf_positions.push_back(phytomer->leaf_bases.at(petiole).at(leaf));
                    plant_instance.season_peak_leaf_areas.push_back(context_ptr->getObjectArea(leaf_objID));
                    plant_instance.season_peak_leaf_shootIDs.push_back(uint(shoot->ID));
                }
            }
        }
    }
}

void PlantArchitecture::shedShadedBranches(uint plantID) {

    PlantInstance &plant_instance = plant_instances.at(plantID);
    auto &shoot_tree = plant_instance.shoot_tree;

    // The leaves of this season's peak canopy: the record of what each branch carried, and stood in, while in leaf.
    const std::vector<vec3> &leaf_positions = plant_instance.season_peak_leaf_positions;
    const std::vector<float> &leaf_areas = plant_instance.season_peak_leaf_areas;
    const std::vector<uint> &leaf_shootIDs = plant_instance.season_peak_leaf_shootIDs;

    if (leaf_positions.empty()) {
        return;
    }

    // ---- Light field ---- //
    // Leaf area density on a regular grid over the crown, and from it the light reaching each voxel that holds foliage: light from a
    // uniformly bright sky, attenuated through the foliage along each direction by Beer's law. Being built from leaf area per unit
    // volume, the field does not depend on the voxel size, on whether a leaf is simple or compound, or on how large its leaves are.
    const float voxel = branch_shedding_voxel_size;
    vec3 crown_min = leaf_positions.front();
    vec3 crown_max = leaf_positions.front();
    for (const vec3 &position: leaf_positions) {
        crown_min = make_vec3(std::min(crown_min.x, position.x), std::min(crown_min.y, position.y), std::min(crown_min.z, position.z));
        crown_max = make_vec3(std::max(crown_max.x, position.x), std::max(crown_max.y, position.y), std::max(crown_max.z, position.z));
    }
    const int3 grid_size = make_int3(int((crown_max.x - crown_min.x) / voxel) + 1, int((crown_max.y - crown_min.y) / voxel) + 1, int((crown_max.z - crown_min.z) / voxel) + 1);
    auto voxel_index = [&](int i, int j, int k) { return (size_t(k) * size_t(grid_size.y) + size_t(j)) * size_t(grid_size.x) + size_t(i); };
    auto voxel_of = [&](const vec3 &position) {
        return make_int3(std::clamp(int((position.x - crown_min.x) / voxel), 0, grid_size.x - 1), std::clamp(int((position.y - crown_min.y) / voxel), 0, grid_size.y - 1), std::clamp(int((position.z - crown_min.z) / voxel), 0, grid_size.z - 1));
    };

    std::vector<float> leaf_area_density(size_t(grid_size.x) * size_t(grid_size.y) * size_t(grid_size.z), 0.f);
    for (size_t leaf = 0; leaf < leaf_positions.size(); leaf++) {
        const int3 cell = voxel_of(leaf_positions.at(leaf));
        leaf_area_density.at(voxel_index(cell.x, cell.y, cell.z)) += leaf_areas.at(leaf) / (voxel * voxel * voxel);
    }

    // Sky directions: three rings of zenith angle, weighted as a uniformly bright sky lights a horizontal surface.
    std::vector<vec3> sky_directions;
    std::vector<float> sky_weights;
    {
        const float ring_zenith_deg[3] = {15.f, 45.f, 75.f};
        const int ring_azimuths[3] = {4, 8, 8};
        const float ring_weight[3] = {0.25f, 0.5f, 0.25f};
        for (int ring = 0; ring < 3; ring++) {
            for (int azimuth_index = 0; azimuth_index < ring_azimuths[ring]; azimuth_index++) {
                const float zenith = deg2rad(ring_zenith_deg[ring]);
                const float azimuth = 2.f * PI_F * (float(azimuth_index) + 0.5f * float(ring)) / float(ring_azimuths[ring]);
                sky_directions.push_back(make_vec3(sinf(zenith) * cosf(azimuth), sinf(zenith) * sinf(azimuth), cosf(zenith)));
                sky_weights.push_back(ring_weight[ring] / float(ring_azimuths[ring]));
            }
        }
    }

    // Light at the centre of each voxel holding foliage; -1 marks a voxel not yet evaluated.
    std::vector<float> voxel_light(leaf_area_density.size(), -1.f);
    auto light_at_voxel = [&](const int3 &cell) {
        float &light = voxel_light.at(voxel_index(cell.x, cell.y, cell.z));
        if (light >= 0.f) {
            return light;
        }
        const vec3 centre = crown_min + voxel * make_vec3(float(cell.x) + 0.5f, float(cell.y) + 0.5f, float(cell.z) + 0.5f);
        const float step = 0.5f * voxel;
        light = 0.f;
        for (size_t direction = 0; direction < sky_directions.size(); direction++) {
            float optical_depth = 0.f;
            for (float distance = 0.5f * step;; distance += step) {
                const vec3 point = centre + distance * sky_directions.at(direction);
                const int i = int(std::floor((point.x - crown_min.x) / voxel));
                const int j = int(std::floor((point.y - crown_min.y) / voxel));
                const int k = int(std::floor((point.z - crown_min.z) / voxel));
                if (i < 0 || j < 0 || i >= grid_size.x || j >= grid_size.y || k >= grid_size.z) {
                    break;
                }
                optical_depth += branch_shedding_projection_G * leaf_area_density.at(voxel_index(i, j, k)) * step;
            }
            light += sky_weights.at(direction) * expf(-optical_depth);
        }
        return light;
    };

    // ---- Light captured by each shoot's subtree ---- //
    // Summed first over each shoot's own leaves, then accumulated toward the base. A shoot is created after its parent, so its ID is
    // the larger and a single sweep from the last shoot to the first carries every subtree's total to its root.
    std::vector<float> subtree_leaf_area(shoot_tree.size(), 0.f);
    std::vector<float> subtree_light(shoot_tree.size(), 0.f);
    for (size_t leaf = 0; leaf < leaf_positions.size(); leaf++) {
        const uint shootID = leaf_shootIDs.at(leaf);
        subtree_leaf_area.at(shootID) += leaf_areas.at(leaf);
        subtree_light.at(shootID) += leaf_areas.at(leaf) * light_at_voxel(voxel_of(leaf_positions.at(leaf)));
    }
    float plant_leaf_area = 0.f;
    float plant_light = 0.f;
    for (size_t shootID = 0; shootID < shoot_tree.size(); shootID++) {
        plant_leaf_area += subtree_leaf_area.at(shootID);
        plant_light += subtree_light.at(shootID);
    }
    if (plant_leaf_area <= 0.f || plant_light <= 0.f) {
        return;
    }
    const float plant_mean_light = plant_light / plant_leaf_area;
    for (int shootID = int(shoot_tree.size()) - 1; shootID > 0; shootID--) {
        const int parentID = shoot_tree.at(shootID)->parent_shoot_ID;
        if (parentID < 0) {
            continue;
        }
        if (parentID >= shootID) {
            helios_runtime_error("ERROR (PlantArchitecture::shedShadedBranches): Shoot " + std::to_string(shootID) + " has parent shoot " + std::to_string(parentID) + ", which was created after it. Subtree light cannot be accumulated.");
        }
        subtree_leaf_area.at(parentID) += subtree_leaf_area.at(shootID);
        subtree_light.at(parentID) += subtree_light.at(shootID);
    }

    // Collect the shoots to shed before removing any of them. deletePhytomer() recursively deletes child shoots and
    // resizes the parent's phytomer arrays, so evaluating and mutating in the same pass would read freed state.
    std::vector<uint> shed_list;

    // Crown extent, for the low-crown term's radial exemption below. Taken as the 90th percentile of shoot-tip
    // distance from the trunk axis rather than the maximum, so a few stray branches do not define the envelope.
    float crown_radius = 0.f;
    // Crown height, for the low-crown shedding term below. Measured from the plant base to the highest wood.
    float crown_height = 0.f;
    {
        const vec3 &plant_base = shoot_tree.front()->shoot_internode_vertices.front().front();
        for (const auto &shoot: shoot_tree) {
            for (const auto &segment: shoot->shoot_internode_vertices) {
                for (const vec3 &vertex: segment) {
                    crown_height = std::fmax(crown_height, vertex.z - plant_base.z);
                }
            }
        }
    }
    {
        const vec3 &base = shoot_tree.front()->shoot_internode_vertices.front().front();
        std::vector<float> tip_radii;
        tip_radii.reserve(shoot_tree.size());
        for (const auto &shoot: shoot_tree) {
            if (shoot->phytomers.empty() || shoot->shoot_internode_vertices.empty()) {
                continue;
            }
            const vec3 &tip = shoot->shoot_internode_vertices.back().back();
            tip_radii.push_back(std::sqrt((tip.x - base.x) * (tip.x - base.x) + (tip.y - base.y) * (tip.y - base.y)));
        }
        if (!tip_radii.empty()) {
            std::sort(tip_radii.begin(), tip_radii.end());
            crown_radius = tip_radii.at(size_t(0.90f * float(tip_radii.size() - 1)));
        }
    }

    for (const auto &shoot: shoot_tree) {

        // The base stem is the plant. Never shed it, whatever its light environment.
        if (shoot->parent_shoot_ID < 0 || shoot->phytomers.empty()) {
            continue;
        }

        // Structural wood is not shed. A branch that has been retained long enough to thicken is committed
        // regardless of its current light environment, which is what keeps the trunk and scaffolds intact and
        // confines shedding to the fine distal wood where real self-pruning occurs.
        //
        // The distinction is made by shoot type (see isStructuralShoot()), not by Shoot::rank. rank is topological
        // depth from the base stem, and a single axis walks through every rank as it extends, so gating on it
        // protected whichever shoots sat within a few nodes of the base -- the low twiggy growth real trees
        // self-prune -- while leaving the fine upper wood they keep eligible.
        if (isStructuralShoot(plantID, shoot->ID)) {
            continue;
        }

        // A branch is only a candidate once it has stood through a full season in leaf, so that it has had the
        // chance to pay for itself before being judged.
        if (shoot->dormancy_cycles < branch_shedding_min_dormancy_cycles) {
            continue;
        }

        // Judge the branch by the light reaching all the foliage it supports, relative to the plant's mean. A branch that
        // supported no foliage at all through a full season has no income, and is judged as fully shaded.
        const uint shootID = uint(shoot->ID);
        float relative_light = 0.f;
        if (subtree_leaf_area.at(shootID) > 0.f) {
            relative_light = subtree_light.at(shootID) / subtree_leaf_area.at(shootID) / plant_mean_light;
        }

        // Low-crown thinning, on its own path. Placed ahead of the light test because that test is a hard
        // rejection: a term applied after it could only ever act on branches already judged too dark, and those
        // are a handful per season. Probability falls linearly from the full rate at the crown base to zero at
        // branch_shedding_low_crown_span of crown height, so the upper crown is untouched.
        if (branch_shedding_low_crown_probability > 0.f && crown_height > 0.f) {
            const vec3 &plant_base = shoot_tree.front()->shoot_internode_vertices.front().front();
            float shoot_height = shoot->shoot_internode_vertices.front().front().z - plant_base.z;
            float height_fraction = shoot_height / crown_height;
            if (height_fraction < branch_shedding_low_crown_span) {
                // Radial exemption. Judged at the tip, where the branch's own foliage sits, against the crown radius
                // computed above. Beyond the exemption fraction the branch is on the crown
                // surface and is kept regardless of height; inside it the weight ramps to full at the axis, so the
                // term removes interior wood and leaves the lit outer shell standing.
                const vec3 &tip = shoot->shoot_internode_vertices.back().back();
                float tip_radius = std::sqrt((tip.x - plant_base.x) * (tip.x - plant_base.x) + (tip.y - plant_base.y) * (tip.y - plant_base.y));
                float radial_fraction = (crown_radius > 0.f) ? tip_radius / crown_radius : 0.f;

                if (radial_fraction < branch_shedding_low_crown_outer_exempt) {
                    float radial_weight = 1.f - radial_fraction / branch_shedding_low_crown_outer_exempt;
                    float low_crown_weight = 1.f - height_fraction / branch_shedding_low_crown_span;
                    if (context_ptr->randu() < branch_shedding_low_crown_probability * low_crown_weight * radial_weight) {
                        shed_list.push_back(shoot->ID);
                        continue;
                    }
                }
            }
        }

        if (relative_light >= branch_shedding_relative_light_threshold) {
            continue;
        }

        // Below the threshold the branch is shed stochastically rather than deterministically, so that a marginal
        // cohort thins over several seasons instead of vanishing at once the moment it crosses the line.
        float shortfall = (branch_shedding_relative_light_threshold - relative_light) / branch_shedding_relative_light_threshold;

        // A branch is the less likely to be shed the larger the share of the plant's foliage it carries. Shedding is something a
        // tree does to its small subordinate branches: a limb carrying a twentieth of the crown is not abscised for standing in
        // somewhat less light than the rest. Without this the rule took whole framework limbs, a few per tree and at random, and
        // left the crown lopsided.
        const float foliage_share = subtree_leaf_area.at(shootID) / plant_leaf_area;
        const float size_weight = expf(-foliage_share / branch_shedding_foliage_share_scale);

        if (context_ptr->randu() < branch_shedding_probability_max * shortfall * size_weight) {
            shed_list.push_back(shoot->ID);
        }
    }

    // Shed deepest-first. A shoot already removed as part of an ancestor's subtree has an empty phytomer list by the
    // time its own turn comes, and is skipped.
    std::sort(shed_list.begin(), shed_list.end(), [&](uint a, uint b) { return shoot_tree.at(a)->rank > shoot_tree.at(b)->rank; });

    for (uint shootID: shed_list) {
        if (!shoot_tree.at(shootID)->phytomers.empty()) {
            pruneBranch(plantID, shootID, 0);
        }
    }
}

float PlantArchitecture::getPlantStemHeight(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantStemHeight): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    auto base_shoot_ptr = plant_instances.at(plantID).shoot_tree.front();

    std::vector<uint> stem_objID{base_shoot_ptr->internode_tube_objID};

    if (!context_ptr->doesObjectExist(stem_objID.front())) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantStemHeight): The plant does not contain any geometry.");
    }

    // check if there was an appended shoot on this same shoot
    if (base_shoot_ptr->childIDs.find(base_shoot_ptr->current_node_number - 1) != base_shoot_ptr->childIDs.end()) {
        auto terminal_children = base_shoot_ptr->childIDs.at(base_shoot_ptr->current_node_number - 1);
        for (uint childID: terminal_children) {
            auto child_shoot_ptr = plant_instances.at(plantID).shoot_tree.at(childID);
            if (child_shoot_ptr->rank == base_shoot_ptr->rank) {
                if (context_ptr->doesObjectExist(child_shoot_ptr->internode_tube_objID)) {
                    stem_objID.push_back(child_shoot_ptr->internode_tube_objID);
                }
            }
        }
    }

    vec3 min_box;
    vec3 max_box;
    context_ptr->getObjectBoundingBox(stem_objID, min_box, max_box);

    return max_box.z - min_box.z;
}


float PlantArchitecture::getPlantHeight(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantHeight): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    vec3 min_box;
    vec3 max_box;
    context_ptr->getObjectBoundingBox(getAllPlantObjectIDs(plantID), min_box, max_box);

    return max_box.z - min_box.z;
}

std::vector<float> PlantArchitecture::getPlantLeafInclinationAngleDistribution(uint plantID, uint Nbins, bool normalize) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantLeafInclinationAngleDistribution): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    const std::vector<uint> leaf_objIDs = getPlantLeafObjectIDs(plantID);
    // Blade facets only. A leaf object also carries its petiolule, the short stalk joining the leaflet to its
    // petiole, whose facets wrap a roughly cylindrical stem and so point in every direction -- including
    // straight up it. Counting them reports leaf area at inclinations where the plant has no lamina at all,
    // and because the stalk is closer to vertical than the blade the error is not evenly spread: on a bean it
    // is a fiftieth of the reported area and nearly nine times heavier in the steepest bin than the flattest.
    const std::vector<uint> leaf_UUIDs = context_ptr->filterPrimitivesByData(context_ptr->getObjectPrimitiveUUIDs(leaf_objIDs), "object_label", "leaf");

    std::vector<float> leaf_inclination_angles(Nbins, 0.f);
    const float dtheta = 0.5f * PI_F / float(Nbins);
    for (const uint UUID: leaf_UUIDs) {
        float area;
        vec3 normal;
        if (!facetAreaAndNormal(context_ptr, UUID, area, normal)) {
            continue;
        }
        const float theta = acos_safe(fabs(normal.z));
        uint bin = static_cast<uint>(std::floor(theta / dtheta));
        if (bin >= Nbins) {
            bin = Nbins - 1; // Ensure bin index is within range
        }
        leaf_inclination_angles.at(bin) += area;
    }

    if (normalize) {
        const float sum = helios::sum(leaf_inclination_angles);
        if (sum > 0.f) {
            for (float &angle: leaf_inclination_angles) {
                angle /= sum;
            }
        }
    }

    return leaf_inclination_angles;
}

std::vector<float> PlantArchitecture::getPlantLeafInclinationAngleDistribution(const std::vector<uint> &plantIDs, uint Nbins, bool normalize) const {
    std::vector<float> leaf_inclination_angles(Nbins, 0.f);
    for (const uint plantID: plantIDs) {
        leaf_inclination_angles += getPlantLeafInclinationAngleDistribution(plantID, Nbins, false);
    }

    if (normalize) {
        const float sum = helios::sum(leaf_inclination_angles);
        if (sum > 0.f) {
            for (float &angle: leaf_inclination_angles) {
                angle /= sum;
            }
        }
    }

    return leaf_inclination_angles;
}

std::vector<float> PlantArchitecture::getPlantLeafAzimuthAngleDistribution(uint plantID, uint Nbins, bool normalize) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantLeafAzimuthAngleDistribution): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    const std::vector<uint> leaf_objIDs = getPlantLeafObjectIDs(plantID);
    // Blade facets only, for the same reason as the inclination distribution above: the petiolule shares the
    // leaf object but is not lamina.
    const std::vector<uint> leaf_UUIDs = context_ptr->filterPrimitivesByData(context_ptr->getObjectPrimitiveUUIDs(leaf_objIDs), "object_label", "leaf");

    std::vector<float> leaf_azimuth_angles(Nbins, 0.f);
    const float dtheta = 2.f * PI_F / static_cast<float>(Nbins);
    for (const uint UUID: leaf_UUIDs) {
        float area;
        vec3 normal;
        if (!facetAreaAndNormal(context_ptr, UUID, area, normal)) {
            continue;
        }
        const float phi = cart2sphere(normal).azimuth;
        uint bin = static_cast<uint>(std::floor(phi / dtheta));
        if (bin >= Nbins) {
            bin = Nbins - 1; // Ensure bin index is within range
        }
        leaf_azimuth_angles.at(bin) += area;
    }

    if (normalize) {
        const float sum = helios::sum(leaf_azimuth_angles);
        if (sum > 0.f) {
            for (float &angle: leaf_azimuth_angles) {
                angle /= sum;
            }
        }
    }

    return leaf_azimuth_angles;
}

std::vector<float> PlantArchitecture::getPlantLeafAzimuthAngleDistribution(const std::vector<uint> &plantIDs, uint Nbins, bool normalize) const {
    std::vector<float> leaf_azimuth_angles(Nbins, 0.f);
    for (const uint plantID: plantIDs) {
        leaf_azimuth_angles += getPlantLeafAzimuthAngleDistribution(plantID, Nbins, false);
    }

    if (normalize) {
        const float sum = helios::sum(leaf_azimuth_angles);
        if (sum > 0.f) {
            for (float &angle: leaf_azimuth_angles) {
                angle /= sum;
            }
        }
    }

    return leaf_azimuth_angles;
}


uint PlantArchitecture::getPlantLeafCount(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantLeafCount): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    return getPlantLeafObjectIDs(plantID).size();
}

std::vector<helios::vec3> PlantArchitecture::getPlantLeafBases(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantLeafBases): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    std::vector<vec3> leaf_bases;

    // First calculate total size needed to avoid reallocations. leaf_bases is emptied when a leaf is
    // removed (see Phytomer::removeLeaf), so front() must not be called without checking for that.
    size_t total_size = 0;
    for (const auto &shoot: plant_instances.at(plantID).shoot_tree) {
        for (const auto &phytomer: shoot->phytomers) {
            if (!phytomer->leaf_bases.empty()) {
                total_size += phytomer->leaf_bases.size() * phytomer->leaf_bases.front().size();
            }
        }
    }
    leaf_bases.reserve(total_size);

    // Now collect all leaf bases by appending at the end
    for (const auto &shoot: plant_instances.at(plantID).shoot_tree) {
        for (const auto &phytomer: shoot->phytomers) {
            std::vector<vec3> bases_flat = flatten(phytomer->leaf_bases);
            leaf_bases.insert(leaf_bases.end(), bases_flat.begin(), bases_flat.end());
        }
    }

    return leaf_bases;
}

std::vector<float> PlantArchitecture::getPlantLeafAreas(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantLeafAreas): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    std::vector<float> leaf_areas;

    for (const auto &shoot: plant_instances.at(plantID).shoot_tree) {
        for (const auto &phytomer: shoot->phytomers) {
            for (const auto &petiole_leaf_objIDs: phytomer->leaf_objIDs) {
                for (const uint leaf_objID: petiole_leaf_objIDs) {
                    // A leaf that has been removed or has not been built leaves its ID behind; it has no
                    // area to report, so it is skipped rather than contributing a zero that would drag
                    // down any statistic computed from this.
                    if (context_ptr->doesObjectExist(leaf_objID)) {
                        leaf_areas.push_back(getLeafBladeArea(leaf_objID));
                    }
                }
            }
        }
    }

    return leaf_areas;
}

std::vector<float> PlantArchitecture::getPlantInternodeLengths(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantInternodeLengths): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    std::vector<float> internode_lengths;

    for (const auto &shoot: plant_instances.at(plantID).shoot_tree) {
        for (const auto &phytomer: shoot->phytomers) {
            internode_lengths.push_back(phytomer->getInternodeLength());
        }
    }

    return internode_lengths;
}

std::vector<float> PlantArchitecture::getPlantLeafInclinations(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantLeafInclinations): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    std::vector<float> inclinations;

    for (const auto &shoot: plant_instances.at(plantID).shoot_tree) {
        for (const auto &phytomer: shoot->phytomers) {
            for (const auto &petiole_leaf_objIDs: phytomer->leaf_objIDs) {
                for (const uint leaf_objID: petiole_leaf_objIDs) {
                    if (!context_ptr->doesObjectExist(leaf_objID)) {
                        continue;
                    }

                    // Area-weighted, so a curved or folded blade is summarized by the direction it mostly
                    // faces rather than by whichever facet happens to be first in the object.
                    vec3 normal = make_vec3(0, 0, 0);
                    float area_total = 0;
                    for (const uint UUID: context_ptr->getObjectPrimitiveUUIDs(leaf_objID)) {
                        float area;
                        vec3 facet_normal;
                        if (!facetAreaAndNormal(context_ptr, UUID, area, facet_normal)) {
                            continue;
                        }
                        normal = normal + area * facet_normal;
                        area_total += area;
                    }
                    if (area_total == 0.f) {
                        continue;
                    }
                    normal = normal / area_total;

                    const float normal_magnitude = normal.magnitude();
                    if (normal_magnitude == 0.f) {
                        // The facet normals cancelled, which happens for a blade folded back on itself.
                        // There is no single direction such a leaf faces, so it is left out rather than
                        // reported as horizontal.
                        continue;
                    }

                    // Fold about the horizontal: a blade is a surface, so a normal pointing down describes
                    // the same inclination as its opposite pointing up. 0 degrees is horizontal (normal
                    // vertical), 90 degrees is vertical (normal horizontal).
                    const float cos_zenith = std::fabs(normal.z) / normal_magnitude;
                    inclinations.push_back(rad2deg(acos_safe(cos_zenith)));
                }
            }
        }
    }

    return inclinations;
}

void PlantArchitecture::getPlantLeafObjectIDsAndBases(const std::vector<uint> &plantIDs, std::vector<uint> &leaf_objIDs, std::vector<vec3> &leaf_bases) const {
    leaf_objIDs.clear();
    leaf_bases.clear();

    for (const uint plantID: plantIDs) {
        if (plant_instances.find(plantID) == plant_instances.end()) {
            helios_runtime_error("ERROR (PlantArchitecture::getPlantLeafObjectIDsAndBases): Plant with ID of " + std::to_string(plantID) + " does not exist.");
        }

        for (const auto &shoot: plant_instances.at(plantID).shoot_tree) {
            for (const auto &phytomer: shoot->phytomers) {
                // leaf_objIDs and leaf_bases are maintained in lockstep (see Phytomer::removeLeaf),
                // so walking them together keeps each object ID paired with its own base position.
                assert(phytomer->leaf_objIDs.size() == phytomer->leaf_bases.size());
                for (uint petiole_index = 0; petiole_index < phytomer->leaf_objIDs.size(); petiole_index++) {
                    const std::vector<uint> &petiole_leaf_objIDs = phytomer->leaf_objIDs.at(petiole_index);
                    const std::vector<vec3> &petiole_leaf_bases = phytomer->leaf_bases.at(petiole_index);
                    assert(petiole_leaf_objIDs.size() == petiole_leaf_bases.size());
                    for (uint leaf_index = 0; leaf_index < petiole_leaf_objIDs.size(); leaf_index++) {
                        leaf_objIDs.push_back(petiole_leaf_objIDs.at(leaf_index));
                        leaf_bases.push_back(petiole_leaf_bases.at(leaf_index));
                    }
                }
            }
        }
    }
}

std::vector<helios::vec3> PlantArchitecture::getPlantLeafBases(const std::vector<uint> &plantIDs) const {
    std::vector<helios::vec3> leaf_bases;
    for (const uint plantID: plantIDs) {
        auto bases = getPlantLeafBases(plantID);
        leaf_bases.insert(leaf_bases.end(), bases.begin(), bases.end());
    }
    return leaf_bases;
}

bool PlantArchitecture::isPlantDormant(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::isPlantDormant): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    for (const auto &shoot: plant_instances.at(plantID).shoot_tree) {
        if (!shoot->isdormant) {
            return false;
        }
    }

    return true;
}

std::string PlantArchitecture::determinePhenologyStage(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::determinePhenologyStage): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    // Check if plant has flowers or fruits (reproductive stage). Checked before dormancy because flowers can open before any shoot breaks vegetative dormancy (see setPlantPhenologicalSpread()), and a plant
    // in flower is not dormant. A plant made dormant carries no flowers or fruit, since going dormant kills every bud that is not itself dormant.
    std::vector<uint> flowers = getPlantFlowerObjectIDs(plantID);
    std::vector<uint> fruits = getPlantFruitObjectIDs(plantID);
    if (!flowers.empty() || !fruits.empty()) {
        return "reproductive";
    }

    // Check if plant is dormant
    if (isPlantDormant(plantID)) {
        return "dormant";
    }

    // Check if plant is approaching senescence
    const auto &plant_instance = plant_instances.at(plantID);
    if (plant_instance.dd_to_dormancy > 0) {
        float senescence_threshold = plant_instance.dd_to_dormancy_break + plant_instance.dd_to_dormancy * 0.9f;
        if (plant_instance.time_since_dormancy > senescence_threshold) {
            return "senescent";
        }
    }

    // Default to vegetative stage
    return "vegetative";
}

void PlantArchitecture::writePlantMeshVertices(uint plantID, const std::string &filename) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::writePlantMeshVertices): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    std::vector<uint> plant_UUIDs = getAllPlantUUIDs(plantID);

    std::ofstream file;
    file.open(filename);

    if (!file.is_open()) {
        helios_runtime_error("ERROR (PlantArchitecture::writePlantMeshVertices): Could not open file " + filename + " for writing.");
    }

    for (uint UUID: plant_UUIDs) {
        std::vector<vec3> vertex = context_ptr->getPrimitiveVertices(UUID);
        for (vec3 &v: vertex) {
            file << v.x << " " << v.y << " " << v.z << std::endl;
        }
    }

    file.close();
}

void PlantArchitecture::setPlantMaxAge(uint plantID, float max_age) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantMaxAge): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    } else if (max_age < 0) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantMaxAge): Maximum age must be greater than or equal to zero.");
    }

    plant_instances.at(plantID).max_age = max_age;

    // Clear the one-shot mature-geometry latch. It is set when a plant first reaches max_age and is
    // never otherwise reset, so a plant that already froze under the old cap would skip the geometry
    // sync on reaching the new one and be left stale in the Context.
    plant_instances.at(plantID).mature_geometry_synced = false;
}

std::string PlantArchitecture::getPlantName(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantName): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }
    return plant_instances.at(plantID).plant_name;
}

const std::map<std::string, float> &PlantArchitecture::getPlantBuildParameters(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantBuildParameters): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }
    return plant_instances.at(plantID).build_parameters;
}

const std::map<std::string, BuildParameterDistribution> &PlantArchitecture::getPlantOrganBuildParameters(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantOrganBuildParameters): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }
    return plant_instances.at(plantID).organ_build_parameters;
}

float PlantArchitecture::getPlantAge(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantAge): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    } else if (plant_instances.at(plantID).shoot_tree.empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantAge): Plant with ID of " + std::to_string(plantID) + " has no shoots.");
    }
    return plant_instances.at(plantID).current_age;
}

float PlantArchitecture::getPlantMaxAge(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantMaxAge): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }
    return plant_instances.at(plantID).max_age;
}

std::vector<std::string> PlantArchitecture::listShootTypeLabels(uint plantID) const {
    // Validate plant instance exists
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::listShootTypeLabels): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    // Get reference to shoot types snapshot
    const auto &shoot_types_snap = plant_instances.at(plantID).shoot_types_snapshot;

    // Extract shoot type labels
    std::vector<std::string> labels;
    labels.reserve(shoot_types_snap.size());
    for (const auto &pair: shoot_types_snap) {
        labels.push_back(pair.first);
    }

    return labels;
}

void PlantArchitecture::harvestPlant(uint plantID) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::harvestPlant): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    for (auto &shoot: plant_instances.at(plantID).shoot_tree) {
        for (auto &phytomer: shoot->phytomers) {
            for (auto &petiole: phytomer->floral_buds) {
                for (auto &fbud: petiole) {
                    if (fbud.state != BUD_DORMANT) {
                        phytomer->setFloralBudState(BUD_DEAD, fbud);
                    }
                }
            }
        }
    }
}

void PlantArchitecture::removeShootLeaves(uint plantID, uint shootID) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::removePlantLeaves): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    if (shootID >= plant_instances.at(plantID).shoot_tree.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::removeShootLeaves): Shoot with ID of " + std::to_string(shootID) + " does not exist.");
    }

    auto &shoot = plant_instances.at(plantID).shoot_tree.at(shootID);

    for (auto &phytomer: shoot->phytomers) {
        phytomer->removeLeaf();
    }
}

void PlantArchitecture::removeShootVegetativeBuds(uint plantID, uint shootID) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::removeShootVegetativeBuds): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    if (shootID >= plant_instances.at(plantID).shoot_tree.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::removeShootVegetativeBuds): Shoot with ID of " + std::to_string(shootID) + " does not exist.");
    }

    auto &shoot = plant_instances.at(plantID).shoot_tree.at(shootID);

    for (auto &phytomer: shoot->phytomers) {
        phytomer->setVegetativeBudState(BUD_DEAD);
    }
}

void PlantArchitecture::removeShootFloralBuds(uint plantID, uint shootID) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::removeShootFloralBuds): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    if (shootID >= plant_instances.at(plantID).shoot_tree.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::removeShootFloralBuds): Shoot with ID of " + std::to_string(shootID) + " does not exist.");
    }

    auto &shoot = plant_instances.at(plantID).shoot_tree.at(shootID);

    for (auto &phytomer: shoot->phytomers) {
        phytomer->setFloralBudState(BUD_DEAD);
    }
}

void PlantArchitecture::removePlantLeaves(uint plantID) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::removePlantLeaves): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    for (auto &shoot: plant_instances.at(plantID).shoot_tree) {
        for (auto &phytomer: shoot->phytomers) {
            phytomer->removeLeaf();
        }
    }
}

void PlantArchitecture::makePlantDormant(uint plantID) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::makePlantDormant): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    for (auto &shoot: plant_instances.at(plantID).shoot_tree) {
        shoot->makeDormant();
    }
    plant_instances.at(plantID).time_since_dormancy = 0;
}

void PlantArchitecture::breakPlantDormancy(uint plantID) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::breakPlantDormancy): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    for (auto &shoot: plant_instances.at(plantID).shoot_tree) {
        shoot->breakDormancy();
        if (carbon_model_enabled)
        {
            shoot->mobilizeStarch();
        }
    }
}

PlantArchitecture::PhytomerCallbackScope::PhytomerCallbackScope(PlantArchitecture *plantarchitecture_ptr) : plantarchitecture_ptr(plantarchitecture_ptr) {
    plantarchitecture_ptr->phytomer_callback_depth++;
}

PlantArchitecture::PhytomerCallbackScope::~PhytomerCallbackScope() {
    plantarchitecture_ptr->phytomer_callback_depth--;
}

PlantArchitecture::StructuralOperationScope::StructuralOperationScope(PlantArchitecture *plantarchitecture_ptr) : plantarchitecture_ptr(plantarchitecture_ptr), uncaught_exceptions_at_entry(std::uncaught_exceptions()) {
    plantarchitecture_ptr->structural_operation_depth++;
}

PlantArchitecture::StructuralOperationScope::~StructuralOperationScope() noexcept(false) {
    plantarchitecture_ptr->invalidateOrganIndex();
    plantarchitecture_ptr->structural_operation_depth--;
    if (plantarchitecture_ptr->structural_operation_depth > 0) {
        return;
    }

    // The operation is being abandoned by an exception, which already reports the failure. Applying the queued cuts now could throw a
    // second exception during unwinding, so they are dropped with the rest of the half-finished operation.
    if (std::uncaught_exceptions() > uncaught_exceptions_at_entry) {
        plantarchitecture_ptr->deferred_prunes.clear();
        plantarchitecture_ptr->callback_warnings.clear();
        return;
    }

    plantarchitecture_ptr->flushDeferredPrunes();

    if (plantarchitecture_ptr->printmessages) {
        plantarchitecture_ptr->callback_warnings.report(std::cerr);
    } else {
        plantarchitecture_ptr->callback_warnings.clear();
    }
}

bool PlantArchitecture::isInsidePhytomerCallback() const {
    return phytomer_callback_depth > 0;
}

bool PlantArchitecture::skipStructuralOperationInCallback(const std::string &operation) {
    if (!isInsidePhytomerCallback()) {
        return false;
    }
    const size_t scope_separator = operation.rfind("::");
    const std::string operation_name = (scope_separator == std::string::npos) ? operation : operation.substr(scope_separator + 2);
    callback_warnings.addWarning("callback_" + operation_name + "_skipped", operation + "() was called from inside a phytomer callback and was skipped, because it cannot run while the plant is being grown. pruneBranch() is the only structural edit a callback can make; it is deferred automatically to the end of the time step.");
    return true;
}

void PlantArchitecture::rejectStructuralOperationInCallback(const std::string &operation) const {
    if (isInsidePhytomerCallback()) {
        helios_runtime_error("ERROR (PlantArchitecture::" + operation + "): This operation cannot be used inside a phytomer callback (PhytomerParameters::phytomer_creation_function or phytomer_callback_function), because it adds plant structure while the plant is being grown. Call it from outside the callback, for example between calls to advanceTime(). To remove structure from a callback, use pruneBranch(), which is deferred to the end of the current time step.");
    }
}

void PlantArchitecture::flushDeferredPrunes() {
    if (isInsidePhytomerCallback()) {
        helios_runtime_error("ERROR (PlantArchitecture::flushDeferredPrunes): Deferred cuts cannot be applied while a phytomer callback is running. This is an internal error in the PlantArchitecture plug-in.");
    }

    // Applying a cut never runs a phytomer callback, so nothing can be queued while these are applied.
    std::vector<DeferredPrune> pending_prunes;
    pending_prunes.swap(deferred_prunes);

    for (const DeferredPrune &cut: pending_prunes) {
        const std::shared_ptr<Shoot> &shoot = plant_instances.at(cut.plantID).shoot_tree.at(cut.shootID);
        // Cuts are applied in the order they were requested. A shoot already removed by an earlier cut needs nothing more, and neither
        // does a node that an earlier cut lower down the same shoot has already taken off.
        if (shoot->isPruned() || cut.node_index >= shoot->phytomers.size()) {
            continue;
        }
        applyPruneBranch(cut.plantID, cut.shootID, cut.node_index);
    }
}

std::vector<uint> PlantArchitecture::pruneBranch(uint plantID, uint shootID, uint node_index, bool keep_trimmed_material) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::pruneBranch): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    } else if (shootID >= plant_instances.at(plantID).shoot_tree.size()) {
        helios_runtime_error("ERROR (PlantArchitecture::pruneBranch): Shoot with ID of " + std::to_string(shootID) + " does not exist on plant " + std::to_string(plantID) + ".");
    }

    const std::shared_ptr<Shoot> &shoot = plant_instances.at(plantID).shoot_tree.at(shootID);

    // Pruning a shoot that has already been pruned away is a no-op. This is reached routinely when
    // pruning a whole branch system: removing a shoot also empties all of its descendants, and a
    // loop over shoot IDs then arrives at those descendants a second time. Rejecting them aborted
    // the loop partway through and left the plant half-pruned.
    if (shoot->isPruned()) {
        return {};
    }

    // Called from inside a phytomer callback, the cut cannot be made now: the callback runs while the shoot's phytomers are being
    // iterated (or while a phytomer is still being appended), and removing phytomers would invalidate that loop. The arguments are
    // checked here, so errors surface at the call site, and the cut is queued to be applied once nothing is iterating the plant
    // structure -- at the end of the current time step during growth, or before the build call returns. The bound is the phytomer
    // count rather than current_node_number, which a creation callback sees before it has been advanced to include the new node.
    if (isInsidePhytomerCallback()) {
        if (keep_trimmed_material) {
            helios_runtime_error("ERROR (PlantArchitecture::pruneBranch): The trimmed material cannot be kept when pruneBranch() is called from inside a phytomer callback, because the cut is deferred to the end of the time step and its material does not exist yet when the call returns. Call pruneBranch() with keep_trimmed_material from outside the callback, for example between calls to advanceTime().");
        }
        if (node_index >= shoot->phytomers.size()) {
            helios_runtime_error("ERROR (PlantArchitecture::pruneBranch): Node index " + std::to_string(node_index) + " is out of range for shoot " + std::to_string(shootID) + ".");
        }
        deferred_prunes.push_back({plantID, shootID, node_index});
        return {};
    }

    if (node_index >= shoot->current_node_number) {
        helios_runtime_error("ERROR (PlantArchitecture::pruneBranch): Node index " + std::to_string(node_index) + " is out of range for shoot " + std::to_string(shootID) + ".");
    }

    std::vector<uint> detached_objIDs;
    applyPruneBranch(plantID, shootID, node_index, keep_trimmed_material ? &detached_objIDs : nullptr);
    return detached_objIDs;
}

std::vector<uint> PlantArchitecture::pruneBranchAtPrimitive(uint UUID, bool keep_trimmed_material) {
    ensureOrganIndexCurrent();
    uint node_index;
    const PlantOrganLocation *organ = findPrimitiveOrganLocation(UUID, node_index);
    if (organ == nullptr) {
        helios_runtime_error("ERROR (PlantArchitecture::pruneBranchAtPrimitive): Primitive " + std::to_string(UUID) + " is not part of a plant. Use isPlantPrimitive() to check a primitive before pruning at it.");
    } else if (organ->organ_type != PlantOrganType::INTERNODE) {
        helios_runtime_error("ERROR (PlantArchitecture::pruneBranchAtPrimitive): Primitive " + std::to_string(UUID) + " is not part of an internode, so it does not identify a node to prune the branch at. Use getPrimitiveOrganLocation() to find the organ of a primitive.");
    }
    return pruneBranch(organ->plantID, organ->shootID, node_index, keep_trimmed_material);
}

void PlantArchitecture::applyPruneBranch(uint plantID, uint shootID, uint node_index, std::vector<uint> *detached_objIDs) {
    const std::shared_ptr<Shoot> &shoot = plant_instances.at(plantID).shoot_tree.at(shootID);

    invalidateOrganIndex();
    shoot->phytomers.at(node_index)->deletePhytomer(detached_objIDs);

    // A shoot pruned at its base is gone entirely, so unlink it from its parent's child list. It
    // keeps its slot in the shoot_tree (and therefore its ID stays a valid index, so IDs held by
    // the caller do not shift), but nothing must be able to reach it as part of the plant anymore.
    if (shoot->isPruned() && shoot->parent_shoot_ID >= 0) {
        std::map<int, std::vector<int>> &parent_childIDs = plant_instances.at(plantID).shoot_tree.at(shoot->parent_shoot_ID)->childIDs;
        for (auto it = parent_childIDs.begin(); it != parent_childIDs.end();) {
            std::vector<int> &siblings = it->second;
            siblings.erase(std::remove(siblings.begin(), siblings.end(), scast<int>(shootID)), siblings.end());
            if (siblings.empty()) {
                it = parent_childIDs.erase(it);
            } else {
                ++it;
            }
        }
    }

    if (printmessages && shoot->parent_shoot_ID < 0 && shoot->isPruned()) {
        std::cout << "WARNING (PlantArchitecture::pruneBranch): Plant " << plantID << " base shoot was pruned." << std::endl;
    }
}

std::vector<std::vector<uint>> PlantArchitecture::prunePlantsByPlane(uint plantID, const vec3 &plane_point, const vec3 &plane_normal, bool keep_trimmed_material) {
    return prunePlantsByPlane(std::vector<uint>{plantID}, plane_point, plane_normal, keep_trimmed_material);
}

std::vector<std::vector<uint>> PlantArchitecture::prunePlantsByPlane(const std::vector<uint> &plantIDs, const vec3 &plane_point, const vec3 &plane_normal, bool keep_trimmed_material) {
    if (isInsidePhytomerCallback()) {
        helios_runtime_error("ERROR (PlantArchitecture::prunePlantsByPlane): This operation cannot be used inside a phytomer callback (PhytomerParameters::phytomer_creation_function or phytomer_callback_function), because it removes plant structure while the plant is being grown. Call it from outside the callback, for example between calls to advanceTime().");
    }
    const float normal_magnitude = plane_normal.magnitude();
    if (!(normal_magnitude > 0.f) || std::isinf(normal_magnitude)) {
        helios_runtime_error("ERROR (PlantArchitecture::prunePlantsByPlane): The plane normal must be a finite, non-zero vector.");
    }
    // Validate every plant before cutting any, so an invalid ID does not leave the canopy partly cut.
    for (uint plantID: plantIDs) {
        if (plant_instances.find(plantID) == plant_instances.end()) {
            helios_runtime_error("ERROR (PlantArchitecture::prunePlantsByPlane): Plant with ID of " + std::to_string(plantID) + " does not exist.");
        }
    }

    const vec3 unit_normal = plane_normal / normal_magnitude;
    const float plane_offset = unit_normal * plane_point;

    // Every test below is made against centerlines the plant already holds (internode and petiole vertices) or the few nodes of a peduncle tube, never
    // against primitive geometry, so the cost of the cut is proportional to the number of centerline vertices.
    auto crossesPlane = [&](const std::vector<vec3> &centerline) {
        for (const vec3 &vertex: centerline) {
            if (unit_normal * vertex > plane_offset) {
                return true;
            }
        }
        return false;
    };

    std::vector<std::vector<uint>> fragments;

    for (uint plantID: plantIDs) {
        std::vector<std::shared_ptr<Shoot>> &shoot_tree = plant_instances.at(plantID).shoot_tree;

        // A child shoot always has a larger ID than its parent, so a shoot removed by a cut lower down the plant is already pruned by the time it is reached.
        for (uint shootID = 0; shootID < shoot_tree.size(); shootID++) {
            const std::shared_ptr<Shoot> &shoot = shoot_tree.at(shootID);
            if (shoot->isPruned()) {
                continue;
            }

            // internodes
            for (uint node = 0; node < shoot->phytomers.size(); node++) {
                if (crossesPlane(shoot->shoot_internode_vertices.at(node))) {
                    std::vector<uint> fragment;
                    applyPruneBranch(plantID, shootID, node, keep_trimmed_material ? &fragment : nullptr);
                    if (!fragment.empty()) {
                        fragments.push_back(std::move(fragment));
                    }
                    break;
                }
            }

            for (const std::shared_ptr<Phytomer> &phytomer: shoot->phytomers) {
                // petioles
                const std::vector<uint> existing_petiole_objIDs = phytomer->getExistingPetioleObjIDs();
                if (!phytomer->leaf_objIDs.empty() || !existing_petiole_objIDs.empty()) {
                    bool petiole_cut = false;
                    for (const std::vector<vec3> &petiole_centerline: phytomer->petiole_vertices) {
                        if (crossesPlane(petiole_centerline)) {
                            petiole_cut = true;
                            break;
                        }
                    }
                    if (petiole_cut) {
                        if (keep_trimmed_material) {
                            // removeLeaf() takes every petiole on the phytomer, but each petiole with its leaves is a separate piece, so they are returned as separate fragments.
                            size_t grouped_object_count = 0;
                            const size_t petiole_count = std::max(phytomer->petiole_objIDs.size(), phytomer->leaf_objIDs.size());
                            for (size_t petiole = 0; petiole < petiole_count; petiole++) {
                                std::vector<uint> fragment;
                                if (petiole < phytomer->petiole_objIDs.size() && context_ptr->doesObjectExist(phytomer->petiole_objIDs.at(petiole))) {
                                    fragment.push_back(phytomer->petiole_objIDs.at(petiole));
                                }
                                if (petiole < phytomer->leaf_objIDs.size()) {
                                    fragment.insert(fragment.end(), phytomer->leaf_objIDs.at(petiole).begin(), phytomer->leaf_objIDs.at(petiole).end());
                                }
                                grouped_object_count += fragment.size();
                                if (!fragment.empty()) {
                                    fragments.push_back(std::move(fragment));
                                }
                            }
                            std::vector<uint> detached_objIDs;
                            phytomer->removeLeaf(&detached_objIDs);
                            if (detached_objIDs.size() != grouped_object_count) {
                                helios_runtime_error("ERROR (PlantArchitecture::prunePlantsByPlane): Detached " + std::to_string(detached_objIDs.size()) + " leaf and petiole objects but grouped " + std::to_string(grouped_object_count) +
                                                     " into fragments. This is an internal error in the PlantArchitecture plug-in.");
                            }
                        } else {
                            phytomer->removeLeaf();
                        }
                    }
                }

                // peduncles
                for (auto &petiole_floral_buds: phytomer->floral_buds) {
                    for (FloralBud &fbud: petiole_floral_buds) {
                        bool peduncle_cut = false;
                        for (uint peduncle_objID: fbud.peduncle_objIDs) {
                            if (crossesPlane(context_ptr->getTubeObjectNodes(peduncle_objID))) {
                                peduncle_cut = true;
                                break;
                            }
                        }
                        if (!peduncle_cut) {
                            continue;
                        }
                        if (keep_trimmed_material) {
                            std::vector<uint> fragment = fbud.peduncle_objIDs;
                            fragment.insert(fragment.end(), fbud.inflorescence_objIDs.begin(), fbud.inflorescence_objIDs.end());
                            fragments.push_back(std::move(fragment));
                            // Clear the bud's object lists so that setting it dead below has nothing left to delete.
                            fbud.peduncle_objIDs.clear();
                            fbud.inflorescence_objIDs.clear();
                        }
                        phytomer->setFloralBudState(BUD_DEAD, fbud);
                    }
                }
            }
        }
    }

    invalidateOrganIndex();
    return fragments;
}

void PlantArchitecture::invalidateOrganIndex() const {
    organ_index_current = false;
}

void PlantArchitecture::ensureOrganIndexCurrent() const {
    if (organ_index_current) {
        return;
    }
    organ_index_by_objID.clear();
    internode_node_by_UUID.clear();
    const uint none = PlantOrganLocation::not_applicable;

    for (const auto &[plantID, plant]: plant_instances) {
        for (uint shootID = 0; shootID < plant.shoot_tree.size(); shootID++) {
            const std::shared_ptr<Shoot> &shoot = plant.shoot_tree.at(shootID);
            if (shoot->isPruned()) {
                continue;
            }

            // internode tube: one object spanning every phytomer of the shoot
            const uint tube_objID = shoot->internode_tube_objID;
            if (context_ptr->doesObjectExist(tube_objID)) {
                organ_index_by_objID[tube_objID] = {plantID, shootID, none, PlantOrganType::INTERNODE, none, none, none, tube_objID};

                std::vector<uint> node_of_segment;
                for (uint node = 0; node < shoot->phytomers.size(); node++) {
                    node_of_segment.insert(node_of_segment.end(), shoot->phytomers.at(node)->getInternodeNodePositions().size() - 1, node);
                }
                const std::vector<uint> tube_UUIDs = context_ptr->getObjectPrimitiveUUIDs(tube_objID);
                const size_t segment_count = context_ptr->getTubeObjectNodeCount(tube_objID) - 1;
                const size_t radial_subdivisions = context_ptr->getTubeObjectSubdivisionCount(tube_objID);
                if (node_of_segment.size() == segment_count && tube_UUIDs.size() == 2 * segment_count * radial_subdivisions) {
                    // Triangle k of a tube belongs to segment (k/2) % segment_count (see Context::addTubeObject())
                    for (size_t k = 0; k < tube_UUIDs.size(); k++) {
                        internode_node_by_UUID[tube_UUIDs.at(k)] = node_of_segment.at((k / 2) % segment_count);
                    }
                } else {
                    // The tube's triangles do not follow the index layout, e.g. because a texture-mapped tube omitted zero-area triangles. Assign each triangle
                    // to the internode centerline segment nearest its centroid, searching only this shoot.
                    for (uint UUID: tube_UUIDs) {
                        const std::vector<vec3> vertices = context_ptr->getPrimitiveVertices(UUID);
                        vec3 centroid = make_vec3(0, 0, 0);
                        for (const vec3 &vertex: vertices) {
                            centroid = centroid + vertex;
                        }
                        centroid = centroid / float(vertices.size());
                        uint nearest_node = 0;
                        float nearest_distance_squared = std::numeric_limits<float>::max();
                        for (uint node = 0; node < shoot->phytomers.size(); node++) {
                            const std::vector<vec3> centerline = shoot->phytomers.at(node)->getInternodeNodePositions();
                            for (size_t s = 0; s + 1 < centerline.size(); s++) {
                                const vec3 segment = centerline.at(s + 1) - centerline.at(s);
                                const float length_squared = segment * segment;
                                const float t = length_squared > 0.f ? clamp(((centroid - centerline.at(s)) * segment) / length_squared, 0.f, 1.f) : 0.f;
                                const vec3 offset = centroid - (centerline.at(s) + t * segment);
                                if (offset * offset < nearest_distance_squared) {
                                    nearest_distance_squared = offset * offset;
                                    nearest_node = node;
                                }
                            }
                        }
                        internode_node_by_UUID[UUID] = nearest_node;
                    }
                }
            }

            for (uint node = 0; node < shoot->phytomers.size(); node++) {
                const std::shared_ptr<Phytomer> &phytomer = shoot->phytomers.at(node);
                for (uint petiole = 0; petiole < phytomer->petiole_objIDs.size(); petiole++) {
                    const uint objID = phytomer->petiole_objIDs.at(petiole);
                    if (objID != Phytomer::no_petiole_objID && context_ptr->doesObjectExist(objID)) {
                        organ_index_by_objID[objID] = {plantID, shootID, node, PlantOrganType::PETIOLE, petiole, none, none, objID};
                    }
                }
                for (uint petiole = 0; petiole < phytomer->leaf_objIDs.size(); petiole++) {
                    for (uint leaf = 0; leaf < phytomer->leaf_objIDs.at(petiole).size(); leaf++) {
                        const uint objID = phytomer->leaf_objIDs.at(petiole).at(leaf);
                        organ_index_by_objID[objID] = {plantID, shootID, node, PlantOrganType::LEAF, petiole, leaf, none, objID};
                    }
                }
                for (uint petiole = 0; petiole < phytomer->floral_buds.size(); petiole++) {
                    for (uint bud = 0; bud < phytomer->floral_buds.at(petiole).size(); bud++) {
                        const FloralBud &fbud = phytomer->floral_buds.at(petiole).at(bud);
                        for (uint objID: fbud.peduncle_objIDs) {
                            organ_index_by_objID[objID] = {plantID, shootID, node, PlantOrganType::PEDUNCLE, petiole, none, bud, objID};
                        }
                        if (fbud.inflorescence_objIDs.empty()) {
                            continue;
                        }
                        PlantOrganType inflorescence_type;
                        if (fbud.state == BUD_FLOWER_OPEN || fbud.state == BUD_FLOWER_CLOSED) {
                            inflorescence_type = PlantOrganType::FLOWER;
                        } else if (fbud.state == BUD_FRUITING) {
                            inflorescence_type = PlantOrganType::FRUIT;
                        } else {
                            helios_runtime_error("ERROR (PlantArchitecture::getPrimitiveOrganLocation): A floral bud on plant " + std::to_string(plantID) + ", shoot " + std::to_string(shootID) + ", node " + std::to_string(node) +
                                                 " has flower or fruit objects but is in neither a flower nor a fruiting state (state " + std::to_string(int(fbud.state)) + "). This is an internal error in the PlantArchitecture plug-in.");
                        }
                        for (uint objID: fbud.inflorescence_objIDs) {
                            organ_index_by_objID[objID] = {plantID, shootID, node, inflorescence_type, petiole, none, bud, objID};
                        }
                    }
                }
            }
        }
    }

    organ_index_current = true;
}

const PlantOrganLocation *PlantArchitecture::findPrimitiveOrganLocation(uint UUID, uint &node_index) const {
    if (!context_ptr->doesPrimitiveExist(UUID)) {
        return nullptr;
    }
    const auto organ_entry = organ_index_by_objID.find(context_ptr->getPrimitiveParentObjectID(UUID));
    if (organ_entry == organ_index_by_objID.end()) {
        return nullptr;
    }
    if (organ_entry->second.organ_type == PlantOrganType::INTERNODE) {
        const auto node_entry = internode_node_by_UUID.find(UUID);
        if (node_entry == internode_node_by_UUID.end()) {
            helios_runtime_error("ERROR (PlantArchitecture::getPrimitiveOrganLocation): Primitive " + std::to_string(UUID) + " belongs to the internode tube of shoot " + std::to_string(organ_entry->second.shootID) + " of plant " +
                                 std::to_string(organ_entry->second.plantID) + " but is missing from the organ index, which is out of date. This is an internal error in the PlantArchitecture plug-in.");
        }
        node_index = node_entry->second;
    } else {
        node_index = organ_entry->second.node_index;
    }
    return &organ_entry->second;
}

PlantOrganLocation PlantArchitecture::getPrimitiveOrganLocation(uint UUID) const {
    ensureOrganIndexCurrent();
    uint node_index;
    const PlantOrganLocation *organ = findPrimitiveOrganLocation(UUID, node_index);
    if (organ == nullptr) {
        helios_runtime_error("ERROR (PlantArchitecture::getPrimitiveOrganLocation): Primitive " + std::to_string(UUID) +
                             " is not part of a plant: it does not exist, or it is not part of an organ of a plant of this PlantArchitecture instance (material detached by pruning is not). Use isPlantPrimitive() to filter primitives first.");
    }
    PlantOrganLocation location = *organ;
    location.node_index = node_index;
    return location;
}

std::vector<PlantOrganLocation> PlantArchitecture::getPrimitiveOrganLocations(const std::vector<uint> &UUIDs) const {
    ensureOrganIndexCurrent();
    std::vector<PlantOrganLocation> locations;
    locations.reserve(UUIDs.size());
    for (uint UUID: UUIDs) {
        uint node_index;
        const PlantOrganLocation *organ = findPrimitiveOrganLocation(UUID, node_index);
        if (organ == nullptr) {
            helios_runtime_error("ERROR (PlantArchitecture::getPrimitiveOrganLocations): Primitive " + std::to_string(UUID) +
                                 " is not part of a plant: it does not exist, or it is not part of an organ of a plant of this PlantArchitecture instance (material detached by pruning is not). Use isPlantPrimitive() to filter primitives first.");
        }
        locations.push_back(*organ);
        locations.back().node_index = node_index;
    }
    return locations;
}

PlantOrganLocation PlantArchitecture::getObjectOrganLocation(uint objID) const {
    ensureOrganIndexCurrent();
    const auto organ_entry = organ_index_by_objID.find(objID);
    if (organ_entry == organ_index_by_objID.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getObjectOrganLocation): Object " + std::to_string(objID) +
                             " is not an organ of a plant: it does not exist, or it is not an organ of a plant of this PlantArchitecture instance (material detached by pruning is not).");
    }
    return organ_entry->second;
}

bool PlantArchitecture::isPlantPrimitive(uint UUID) const {
    ensureOrganIndexCurrent();
    uint node_index;
    return findPrimitiveOrganLocation(UUID, node_index) != nullptr;
}

std::vector<PlantSkeletonSegment> PlantArchitecture::getPlantSkeletonSegments(uint plantID, const std::vector<PlantOrganType> &organ_types) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantSkeletonSegments): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }
    bool include_internodes = false;
    bool include_petioles = false;
    bool include_peduncles = false;
    for (PlantOrganType organ_type: organ_types) {
        if (organ_type == PlantOrganType::INTERNODE) {
            include_internodes = true;
        } else if (organ_type == PlantOrganType::PETIOLE) {
            include_petioles = true;
        } else if (organ_type == PlantOrganType::PEDUNCLE) {
            include_peduncles = true;
        } else {
            helios_runtime_error("ERROR (PlantArchitecture::getPlantSkeletonSegments): Only internodes, petioles and peduncles have centerline segments. Leaves, flowers and fruit cannot be requested.");
        }
    }
    const uint none = PlantOrganLocation::not_applicable;

    // Petioles and peduncles are taken from their tube objects, i.e. the geometry that is drawn
    auto appendTubeSegments = [&](std::vector<PlantSkeletonSegment> &segments, const PlantOrganLocation &organ) {
        const std::vector<vec3> nodes = context_ptr->getTubeObjectNodes(organ.objID);
        const std::vector<float> radii = context_ptr->getTubeObjectNodeRadii(organ.objID);
        for (size_t s = 0; s + 1 < nodes.size(); s++) {
            segments.push_back({nodes.at(s), nodes.at(s + 1), radii.at(s), radii.at(s + 1), organ});
        }
    };

    std::vector<PlantSkeletonSegment> segments;
    const std::vector<std::shared_ptr<Shoot>> &shoot_tree = plant_instances.at(plantID).shoot_tree;
    for (uint shootID = 0; shootID < shoot_tree.size(); shootID++) {
        const std::shared_ptr<Shoot> &shoot = shoot_tree.at(shootID);
        for (uint node = 0; node < shoot->phytomers.size(); node++) {
            const std::shared_ptr<Phytomer> &phytomer = shoot->phytomers.at(node);
            if (include_internodes) {
                const uint tube_objID = context_ptr->doesObjectExist(shoot->internode_tube_objID) ? shoot->internode_tube_objID : none;
                const PlantOrganLocation organ = {plantID, shootID, node, PlantOrganType::INTERNODE, none, none, none, tube_objID};
                const std::vector<vec3> centerline = phytomer->getInternodeNodePositions();
                const std::vector<float> radii = phytomer->getInternodeNodeRadii();
                for (size_t s = 0; s + 1 < centerline.size(); s++) {
                    segments.push_back({centerline.at(s), centerline.at(s + 1), radii.at(s), radii.at(s + 1), organ});
                }
            }
            if (include_petioles) {
                for (uint petiole = 0; petiole < phytomer->petiole_objIDs.size(); petiole++) {
                    const uint objID = phytomer->petiole_objIDs.at(petiole);
                    if (objID != Phytomer::no_petiole_objID && context_ptr->doesObjectExist(objID)) {
                        appendTubeSegments(segments, {plantID, shootID, node, PlantOrganType::PETIOLE, petiole, none, none, objID});
                    }
                }
            }
            if (include_peduncles) {
                for (uint petiole = 0; petiole < phytomer->floral_buds.size(); petiole++) {
                    for (uint bud = 0; bud < phytomer->floral_buds.at(petiole).size(); bud++) {
                        for (uint objID: phytomer->floral_buds.at(petiole).at(bud).peduncle_objIDs) {
                            appendTubeSegments(segments, {plantID, shootID, node, PlantOrganType::PEDUNCLE, petiole, none, bud, objID});
                        }
                    }
                }
            }
        }
    }
    return segments;
}

void PlantArchitecture::setPlantLeafAngleDistribution_private(const std::vector<uint> &plantIDs, float Beta_mu_inclination, float Beta_nu_inclination, float eccentricity_azimuth, float ellipse_rotation_azimuth_degrees, bool set_elevation,
                                                              bool set_azimuth) const {
    for (uint plantID: plantIDs) {
        if (plant_instances.find(plantID) == plant_instances.end()) {
            helios_runtime_error("ERROR (PlantArchitecture::setPlantLeafAngleDistribution): Plant with ID of " + std::to_string(plantID) + " does not exist.");
        }
    }
    if (!set_elevation && !set_azimuth) {
        return;
    }

    // ---- gather the leaves ----
    // Each leaf is re-aimed through Phytomer::setLeafNormal(), which needs the phytomer it belongs to and its
    // position on the petiole, so the tree is walked directly rather than through getPlantLeafObjectIDs().
    // That call also keeps Phytomer::leaf_rotation in step with the geometry, which is what carries the
    // imposed distribution through writePlantStructureXML(); rotating the objects in the Context instead
    // leaves the record describing the pose the plant was grown with, and a reloaded plant loses the
    // distribution entirely.
    struct LeafEntry {
        std::shared_ptr<Phytomer> phytomer;
        uint petiole_index;
        uint leaf_index;
        float inclination; // zenith angle of the blade normal, folded into [0, pi/2]
        float azimuth;
        float weight; // leaf area, so that the distribution describes area rather than leaf count
    };
    std::vector<LeafEntry> leaves;

    for (const uint plantID: plantIDs) {
        for (const auto &shoot: plant_instances.at(plantID).shoot_tree) {
            for (const auto &phytomer: shoot->phytomers) {
                for (uint petiole_index = 0; petiole_index < phytomer->leaf_objIDs.size(); petiole_index++) {
                    for (uint leaf_index = 0; leaf_index < phytomer->leaf_objIDs.at(petiole_index).size(); leaf_index++) {
                        const uint objID = phytomer->leaf_objIDs.at(petiole_index).at(leaf_index);
                        if (!context_ptr->doesObjectExist(objID)) {
                            continue;
                        }

                        vec3 normal;
                        float area = 0;
                        if (!leafBladeNormal(context_ptr, objID, normal, area)) {
                            continue;
                        }
                        // A blade is a surface, so a normal pointing down describes the same inclination as
                        // its opposite pointing up.
                        normal.z = std::fabs(normal.z);
                        const SphericalCoord spherical = cart2sphere(normal);

                        leaves.push_back({phytomer, petiole_index, leaf_index, spherical.zenith, spherical.azimuth, area});
                    }
                }
            }
        }
    }

    const size_t leaf_count = leaves.size();
    if (leaf_count == 0) {
        return;
    }

    float total_weight = 0;
    for (const LeafEntry &leaf: leaves) {
        total_weight += leaf.weight;
    }

    // Assigns each leaf a cumulative-probability slot by where its own angle falls in the current ordering,
    // then reads the target angle off the inverse CDF at that slot. Ordering the assignment this way is what
    // keeps the plant recognizable: it is the pairing that moves the leaves the least, and a leaf held
    // steeper than its neighbour stays steeper than it. Drawing an independent sample per leaf reproduces
    // the same histogram while scrambling that order, which is the difference between imposing a
    // distribution on a plant and replacing the plant's leaf angles with noise.
    auto assignByQuantile = [&](std::vector<size_t> &order, const std::function<float(size_t)> &angle_of, const std::function<float(float)> &inverse_cdf, std::vector<float> &targets) {
        std::sort(order.begin(), order.end(), [&](size_t left, size_t right) { return angle_of(left) < angle_of(right); });
        float cumulative_weight = 0;
        for (const size_t index: order) {
            const float weight = leaves.at(index).weight;
            // The midpoint of this leaf's own share of the total area, so that a large leaf is placed at the
            // centre of the band it occupies rather than at its edge.
            const float quantile = (cumulative_weight + 0.5f * weight) / total_weight;
            targets.at(index) = inverse_cdf(std::clamp(quantile, 0.f, 1.f));
            cumulative_weight += weight;
        }
    };

    std::vector<float> target_inclination(leaf_count);
    std::vector<float> target_azimuth(leaf_count);
    for (size_t i = 0; i < leaf_count; i++) {
        target_inclination.at(i) = leaves.at(i).inclination;
        target_azimuth.at(i) = leaves.at(i).azimuth;
    }

    if (set_elevation) {
        std::vector<size_t> order(leaf_count);
        for (size_t i = 0; i < leaf_count; i++) {
            order.at(i) = i;
        }
        assignByQuantile(order, [&](size_t index) { return leaves.at(index).inclination; }, [&](float quantile) { return invert_Beta_distribution_CDF(quantile, Beta_mu_inclination, Beta_nu_inclination); }, target_inclination);
    }

    if (set_azimuth) {
        // Azimuth is periodic, so the ordering is taken from the ellipse's own rotation: the leaf nearest
        // that direction is the first in the sequence, which puts the cut of the circle where the
        // distribution itself starts rather than at an arbitrary world axis.
        const float ellipse_rotation = deg2rad(ellipse_rotation_azimuth_degrees);
        auto offsetAzimuth = [&](size_t index) {
            float offset = leaves.at(index).azimuth - ellipse_rotation;
            offset = std::fmod(offset, 2.f * PI_F);
            if (offset < 0.f) {
                offset += 2.f * PI_F;
            }
            return offset;
        };

        std::vector<size_t> order(leaf_count);
        for (size_t i = 0; i < leaf_count; i++) {
            order.at(i) = i;
        }
        assignByQuantile(order, offsetAzimuth, [&](float quantile) { return invert_ellipsoidal_azimuth_CDF(quantile, eccentricity_azimuth, ellipse_rotation_azimuth_degrees); }, target_azimuth);
    }

    // ---- aim the leaves ----
    for (size_t i = 0; i < leaf_count; i++) {
        const LeafEntry &leaf = leaves.at(i);
        const float elevation = 0.5f * PI_F - target_inclination.at(i);
        const vec3 target_normal = sphere2cart(SphericalCoord(1.f, elevation, target_azimuth.at(i)));
        leaf.phytomer->setLeafNormal(leaf.petiole_index, leaf.leaf_index, target_normal);
    }
}
uint PlantArchitecture::getShootNodeCount(uint plantID, uint shootID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getShootNodeCount): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    } else if (plant_instances.at(plantID).shoot_tree.size() <= shootID) {
        helios_runtime_error("ERROR (PlantArchitecture::getShootNodeCount): Shoot ID is out of range.");
    }
    return plant_instances.at(plantID).shoot_tree.at(shootID)->current_node_number;
}

bool PlantArchitecture::isShootGeometryPrescribed(uint plantID, uint shootID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::isShootGeometryPrescribed): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    } else if (plant_instances.at(plantID).shoot_tree.size() <= shootID) {
        helios_runtime_error("ERROR (PlantArchitecture::isShootGeometryPrescribed): Shoot ID is out of range.");
    }
    return plant_instances.at(plantID).shoot_tree.at(shootID)->growth_state.geometry_is_prescribed;
}

std::vector<uint> PlantArchitecture::getAllShootIDs(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getAllShootIDs): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    std::vector<uint> shootIDs;
    shootIDs.reserve(plant_instances.at(plantID).shoot_tree.size());
    for (uint shootID = 0; shootID < plant_instances.at(plantID).shoot_tree.size(); shootID++) {
        shootIDs.push_back(shootID);
    }
    return shootIDs;
}

//! Validates a plant/shoot ID pair for the shoot topology accessors
/**
 * \param[in] plantID Plant to validate.
 * \param[in] shootID Shoot to validate within that plant.
 * \param[in] function_name Name of the calling function, used in the error message.
 */
void PlantArchitecture::validateShootID(uint plantID, uint shootID, const std::string &function_name) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::" + function_name + "): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    } else if (plant_instances.at(plantID).shoot_tree.size() <= shootID) {
        helios_runtime_error("ERROR (PlantArchitecture::" + function_name + "): Shoot with ID of " + std::to_string(shootID) + " does not exist on plant " + std::to_string(plantID) + ".");
    }
}

int PlantArchitecture::getParentShootID(uint plantID, uint shootID) const {
    validateShootID(plantID, shootID, "getParentShootID");
    return plant_instances.at(plantID).shoot_tree.at(shootID)->parent_shoot_ID;
}

uint PlantArchitecture::getShootRank(uint plantID, uint shootID) const {
    validateShootID(plantID, shootID, "getShootRank");
    return plant_instances.at(plantID).shoot_tree.at(shootID)->rank;
}

uint PlantArchitecture::getShootDepth(uint plantID, uint shootID) const {
    validateShootID(plantID, shootID, "getShootDepth");

    const std::vector<std::shared_ptr<Shoot>> &shoot_tree = plant_instances.at(plantID).shoot_tree;

    uint depth = 0;
    int current_shoot_ID = shoot_tree.at(shootID)->parent_shoot_ID;
    while (current_shoot_ID >= 0) {
        depth++;
        current_shoot_ID = shoot_tree.at(current_shoot_ID)->parent_shoot_ID;
    }
    return depth;
}

std::vector<uint> PlantArchitecture::getPathToRoot(uint plantID, uint shootID) const {
    validateShootID(plantID, shootID, "getPathToRoot");

    const std::vector<std::shared_ptr<Shoot>> &shoot_tree = plant_instances.at(plantID).shoot_tree;

    std::vector<uint> path;
    int current_shoot_ID = scast<int>(shootID);
    while (current_shoot_ID >= 0) {
        path.push_back(scast<uint>(current_shoot_ID));
        current_shoot_ID = shoot_tree.at(current_shoot_ID)->parent_shoot_ID;
    }
    return path;
}

std::vector<uint> PlantArchitecture::getChildShootIDs(uint plantID, uint shootID) const {
    validateShootID(plantID, shootID, "getChildShootIDs");

    const std::vector<std::shared_ptr<Shoot>> &shoot_tree = plant_instances.at(plantID).shoot_tree;

    std::vector<uint> childIDs;
    // childIDs is keyed by the node the child attaches to, so iterating the map orders the result by
    // attachment node. pruneBranch() unlinks a pruned shoot from its parent, so pruned shoots are
    // normally absent already; the check keeps this correct regardless of how the shell arose.
    for (const auto &[node_index, node_childIDs]: shoot_tree.at(shootID)->childIDs) {
        for (const int childID: node_childIDs) {
            if (!shoot_tree.at(childID)->isPruned()) {
                childIDs.push_back(scast<uint>(childID));
            }
        }
    }
    return childIDs;
}

std::vector<uint> PlantArchitecture::getAllDescendantShootIDs(uint plantID, uint shootID) const {
    validateShootID(plantID, shootID, "getAllDescendantShootIDs");

    std::vector<uint> descendantIDs;

    // Depth-first, so each shoot is listed before its own descendants. The shoot tree is a tree rather
    // than a general graph, so no visited-set is needed to terminate.
    std::vector<uint> pending = getChildShootIDs(plantID, shootID);
    while (!pending.empty()) {
        const uint current_shoot_ID = pending.back();
        pending.pop_back();
        descendantIDs.push_back(current_shoot_ID);

        const std::vector<uint> children = getChildShootIDs(plantID, current_shoot_ID);
        for (auto child = children.rbegin(); child != children.rend(); ++child) {
            pending.push_back(*child);
        }
    }
    return descendantIDs;
}

std::vector<std::vector<uint>> PlantArchitecture::getShootIDsByRank(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getShootIDsByRank): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    std::vector<std::vector<uint>> shootIDs_by_rank;

    for (const std::shared_ptr<Shoot> &shoot: plant_instances.at(plantID).shoot_tree) {
        if (shoot->isPruned()) {
            continue;
        }
        // A rank with no live shoots is kept as an empty entry so that the index into the outer vector
        // is always the rank itself.
        if (shoot->rank >= shootIDs_by_rank.size()) {
            shootIDs_by_rank.resize(shoot->rank + 1);
        }
        shootIDs_by_rank.at(shoot->rank).push_back(scast<uint>(shoot->ID));
    }
    return shootIDs_by_rank;
}

std::map<uint, std::vector<uint>> PlantArchitecture::getShootHierarchyMap(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getShootHierarchyMap): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    std::map<uint, std::vector<uint>> hierarchy;

    for (const std::shared_ptr<Shoot> &shoot: plant_instances.at(plantID).shoot_tree) {
        if (shoot->isPruned()) {
            continue;
        }
        std::vector<uint> childIDs = getChildShootIDs(plantID, scast<uint>(shoot->ID));
        if (!childIDs.empty()) {
            hierarchy[scast<uint>(shoot->ID)] = std::move(childIDs);
        }
    }
    return hierarchy;
}

std::vector<uint> PlantArchitecture::getTerminalShootIDs(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getTerminalShootIDs): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    std::vector<uint> terminalIDs;

    for (const std::shared_ptr<Shoot> &shoot: plant_instances.at(plantID).shoot_tree) {
        // A pruned shell has no children but is not a tip of the plant -- it is not part of the plant at all.
        if (shoot->isPruned()) {
            continue;
        }
        if (getChildShootIDs(plantID, scast<uint>(shoot->ID)).empty()) {
            terminalIDs.push_back(scast<uint>(shoot->ID));
        }
    }
    return terminalIDs;
}

bool PlantArchitecture::isShootPruned(uint plantID, uint shootID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::isShootPruned): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    } else if (plant_instances.at(plantID).shoot_tree.size() <= shootID) {
        helios_runtime_error("ERROR (PlantArchitecture::isShootPruned): Shoot ID is out of range.");
    }
    return plant_instances.at(plantID).shoot_tree.at(shootID)->isPruned();
}

const std::shared_ptr<Shoot> &PlantArchitecture::getPlantShoot(uint plantID, uint shootID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantShoot): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    } else if (plant_instances.at(plantID).shoot_tree.size() <= shootID) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantShoot): Shoot ID is out of range.");
    }
    return plant_instances.at(plantID).shoot_tree.at(shootID);
}

float PlantArchitecture::getShootTaper(uint plantID, uint shootID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getShootTaper): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    } else if (plant_instances.at(plantID).shoot_tree.size() <= shootID) {
        helios_runtime_error("ERROR (PlantArchitecture::getShootTaper): Shoot ID is out of range.");
    }

    const std::shared_ptr<Shoot> &shoot = plant_instances.at(plantID).shoot_tree.at(shootID);

    if (shoot->shoot_internode_radii.empty() || shoot->shoot_internode_radii.front().empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::getShootTaper): Shoot " + std::to_string(shootID) + " of plant " + std::to_string(plantID) +
                             " has no internodes, so its taper is undefined. This shoot was pruned away - check PlantArchitecture::isShootPruned() before querying shoot geometry.");
    }

    float r0 = shoot->shoot_internode_radii.front().front();
    float r1 = shoot->shoot_internode_radii.back().back();

    float taper = (r0 - r1) / r0;
    if (taper < 0) {
        taper = 0;
    } else if (taper > 1) {
        taper = 1;
    }

    return taper;
}

std::vector<uint> PlantArchitecture::getAllPlantIDs() const {
    std::vector<uint> objIDs;
    objIDs.reserve(plant_instances.size());

    for (const auto &plant: plant_instances) {
        objIDs.push_back(plant.first);
    }

    return objIDs;
}

std::vector<uint> PlantArchitecture::getAllPlantObjectIDs(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getAllPlantObjectIDs): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    std::vector<uint> objIDs;

    for (const auto &shoot: plant_instances.at(plantID).shoot_tree) {
        if (context_ptr->doesObjectExist(shoot->internode_tube_objID)) {
            objIDs.push_back(shoot->internode_tube_objID);
        }
        for (const auto &phytomer: shoot->phytomers) {
            std::vector<uint> petiole_objIDs_existing = phytomer->getExistingPetioleObjIDs();
            objIDs.insert(objIDs.end(), petiole_objIDs_existing.begin(), petiole_objIDs_existing.end());
            std::vector<uint> leaf_objIDs_flat = flatten(phytomer->leaf_objIDs);
            objIDs.insert(objIDs.end(), leaf_objIDs_flat.begin(), leaf_objIDs_flat.end());
            for (auto &petiole: phytomer->floral_buds) {
                for (auto &fbud: petiole) {
                    std::vector<uint> inflorescence_objIDs_flat = fbud.inflorescence_objIDs;
                    objIDs.insert(objIDs.end(), inflorescence_objIDs_flat.begin(), inflorescence_objIDs_flat.end());
                    std::vector<uint> peduncle_objIDs_flat = fbud.peduncle_objIDs;
                    objIDs.insert(objIDs.end(), peduncle_objIDs_flat.begin(), peduncle_objIDs_flat.end());
                }
            }
        }
    }

    return objIDs;
}

std::vector<uint> PlantArchitecture::getAllPrototypeObjectIDs() const {
    std::vector<uint> objIDs;
    for (const auto &[key, prototype_vec] : unique_leaf_prototype_objIDs) {
        for (const auto &leaflet_vec : prototype_vec) {
            for (uint objID : leaflet_vec) {
                if (context_ptr->doesObjectExist(objID)) {
                    objIDs.push_back(objID);
                }
            }
        }
    }
    for (const auto &[key, prototype_vec] : unique_closed_flower_prototype_objIDs) {
        for (uint objID : prototype_vec) {
            if (context_ptr->doesObjectExist(objID)) {
                objIDs.push_back(objID);
            }
        }
    }
    for (const auto &[key, prototype_vec] : unique_open_flower_prototype_objIDs) {
        for (uint objID : prototype_vec) {
            if (context_ptr->doesObjectExist(objID)) {
                objIDs.push_back(objID);
            }
        }
    }
    for (const auto &[key, prototype_vec] : unique_fruit_prototype_objIDs) {
        for (uint objID : prototype_vec) {
            if (context_ptr->doesObjectExist(objID)) {
                objIDs.push_back(objID);
            }
        }
    }
    return objIDs;
}

void PlantArchitecture::deleteAllPrototypes() {
    std::vector<uint> prototype_objIDs = getAllPrototypeObjectIDs();
    for (uint objID : prototype_objIDs) {
        context_ptr->deleteObject(objID);
    }
    unique_leaf_prototype_objIDs.clear();
    // Cleared alongside the blades it describes: the two are indexed together, so leaving the rest shapes behind would have a rebuilt cache append to them and every leaf deflect from the wrong entry.
    unique_leaf_prototype_rest_geometry.clear();
    unique_open_flower_prototype_objIDs.clear();
    unique_closed_flower_prototype_objIDs.clear();
    unique_fruit_prototype_objIDs.clear();
}

std::vector<uint> PlantArchitecture::getAllPlantUUIDs(uint plantID, bool include_hidden) const {
    std::vector<uint> objIDs = getAllPlantObjectIDs(plantID);
    if (include_hidden) {
        std::vector<uint> prototype_objIDs = getAllPrototypeObjectIDs();
        objIDs.insert(objIDs.end(), prototype_objIDs.begin(), prototype_objIDs.end());
    }
    return context_ptr->getObjectPrimitiveUUIDs(objIDs);
}

std::vector<uint> PlantArchitecture::getPlantInternodeObjectIDs(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantInternodeObjectIDs): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    std::vector<uint> objIDs;

    auto &shoot_tree = plant_instances.at(plantID).shoot_tree;

    for (auto &shoot: shoot_tree) {
        if (context_ptr->doesObjectExist(shoot->internode_tube_objID)) {
            objIDs.push_back(shoot->internode_tube_objID);
        }
    }

    return objIDs;
}

std::vector<uint> PlantArchitecture::getPlantInternodeObjectIDs(uint plantID, const std::string &shoot_type_label) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantInternodeObjectIDs): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    std::vector<uint> objIDs;

    auto &shoot_tree = plant_instances.at(plantID).shoot_tree;

    bool shoot_type_found = false;
    for (auto &shoot: shoot_tree) {
        if (shoot->shoot_type_label == shoot_type_label) {
            shoot_type_found = true;
            if (context_ptr->doesObjectExist(shoot->internode_tube_objID)) {
                objIDs.push_back(shoot->internode_tube_objID);
            }
        }
    }

    if (!shoot_type_found) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantInternodeObjectIDs): No shoots with shoot type label '" + shoot_type_label + "' exist for plant with ID " + std::to_string(plantID) + ".");
    }

    return objIDs;
}

std::vector<uint> PlantArchitecture::getPlantPetioleObjectIDs(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantPetioleObjectIDs): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    std::vector<uint> objIDs;

    auto &shoot_tree = plant_instances.at(plantID).shoot_tree;

    for (auto &shoot: shoot_tree) {
        for (auto &phytomer: shoot->phytomers) {
            std::vector<uint> petiole_objIDs_existing = phytomer->getExistingPetioleObjIDs();
            objIDs.insert(objIDs.end(), petiole_objIDs_existing.begin(), petiole_objIDs_existing.end());
        }
    }

    return objIDs;
}

std::vector<uint> PlantArchitecture::getPlantLeafObjectIDs(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantLeafObjectIDs): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    std::vector<uint> objIDs;

    auto &shoot_tree = plant_instances.at(plantID).shoot_tree;

    for (auto &shoot: shoot_tree) {
        for (auto &phytomer: shoot->phytomers) {
            for (auto &leaf_objID: phytomer->leaf_objIDs) {
                objIDs.insert(objIDs.end(), leaf_objID.begin(), leaf_objID.end());
            }
        }
    }

    return objIDs;
}

std::vector<uint> PlantArchitecture::getPlantLeafObjectIDs(const std::vector<uint> &plantIDs) const {
    std::vector<uint> objIDs;
    objIDs.reserve(50 * plantIDs.size()); // assume we have at least 50 leaves/plant
    for (const uint plantID: plantIDs) {
        std::vector<uint> leaf_objIDs = getPlantLeafObjectIDs(plantID);
        objIDs.insert(objIDs.end(), leaf_objIDs.begin(), leaf_objIDs.end());
    }
    return objIDs;
}

std::vector<uint> PlantArchitecture::getPlantPeduncleObjectIDs(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantPeduncleObjectIDs): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    std::vector<uint> objIDs;

    auto &shoot_tree = plant_instances.at(plantID).shoot_tree;

    for (auto &shoot: shoot_tree) {
        for (auto &phytomer: shoot->phytomers) {
            for (auto &petiole: phytomer->floral_buds) {
                for (auto &fbud: petiole) {
                    objIDs.insert(objIDs.end(), fbud.peduncle_objIDs.begin(), fbud.peduncle_objIDs.end());
                }
            }
        }
    }

    return objIDs;
}

std::vector<uint> PlantArchitecture::getPlantFlowerObjectIDs(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantFlowerObjectIDs): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    std::vector<uint> objIDs;

    auto &shoot_tree = plant_instances.at(plantID).shoot_tree;

    for (auto &shoot: shoot_tree) {
        for (auto &phytomer: shoot->phytomers) {
            for (int petiole = 0; petiole < phytomer->floral_buds.size(); petiole++) {
                for (int bud = 0; bud < phytomer->floral_buds.at(petiole).size(); bud++) {
                    if (phytomer->floral_buds.at(petiole).at(bud).state == BUD_FLOWER_OPEN || phytomer->floral_buds.at(petiole).at(bud).state == BUD_FLOWER_CLOSED) {
                        objIDs.insert(objIDs.end(), phytomer->floral_buds.at(petiole).at(bud).inflorescence_objIDs.begin(), phytomer->floral_buds.at(petiole).at(bud).inflorescence_objIDs.end());
                    }
                }
            }
        }
    }

    return objIDs;
}

std::vector<uint> PlantArchitecture::getPlantFruitObjectIDs(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantFruitObjectIDs): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    std::vector<uint> objIDs;

    auto &shoot_tree = plant_instances.at(plantID).shoot_tree;

    for (auto &shoot: shoot_tree) {
        for (auto &phytomer: shoot->phytomers) {
            for (int petiole = 0; petiole < phytomer->floral_buds.size(); petiole++) {
                for (int bud = 0; bud < phytomer->floral_buds.at(petiole).size(); bud++) {
                    if (phytomer->floral_buds.at(petiole).at(bud).state == BUD_FRUITING) {
                        objIDs.insert(objIDs.end(), phytomer->floral_buds.at(petiole).at(bud).inflorescence_objIDs.begin(), phytomer->floral_buds.at(petiole).at(bud).inflorescence_objIDs.end());
                    }
                }
            }
        }
    }

    return objIDs;
}

std::vector<uint> PlantArchitecture::getPlantLeafObjectIDsNearFruit(uint plantID, float distance) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantLeafObjectIDsNearFruit): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }
    if (!(distance >= 0.f)) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantLeafObjectIDsNearFruit): The distance must not be negative, but " + std::to_string(distance) + " was given.");
    }

    // Vertices of an object, and a sphere around them to pass over the pairs that are far apart
    struct Surface {
        std::vector<vec3> vertices;
        vec3 center = nullorigin;
        float radius = 0.f;
    };
    auto surfaceOf = [this](uint objID) {
        Surface surface;
        for (const uint UUID: context_ptr->getObjectPrimitiveUUIDs(objID)) {
            for (const vec3 &vertex: context_ptr->getPrimitiveVertices(UUID)) {
                surface.vertices.push_back(vertex);
                surface.center = surface.center + vertex;
            }
        }
        if (!surface.vertices.empty()) {
            surface.center = surface.center / float(surface.vertices.size());
        }
        for (const vec3 &vertex: surface.vertices) {
            surface.radius = std::max(surface.radius, (vertex - surface.center).magnitude());
        }
        return surface;
    };

    std::vector<Surface> fruits;
    for (const uint objID: getPlantFruitObjectIDs(plantID)) {
        if (context_ptr->doesObjectExist(objID)) {
            fruits.push_back(surfaceOf(objID));
        }
    }

    std::vector<uint> near_objIDs;
    if (fruits.empty()) {
        return near_objIDs;
    }
    for (const uint objID: getPlantLeafObjectIDs(plantID)) {
        const Surface leaf = surfaceOf(objID);
        const bool is_near = std::any_of(fruits.begin(), fruits.end(), [&](const Surface &fruit) {
            if ((leaf.center - fruit.center).magnitude() > leaf.radius + fruit.radius + distance) {
                return false;
            }
            return std::any_of(leaf.vertices.begin(), leaf.vertices.end(), [&](const vec3 &leaf_vertex) {
                return std::any_of(fruit.vertices.begin(), fruit.vertices.end(), [&](const vec3 &fruit_vertex) { return (leaf_vertex - fruit_vertex).magnitude() <= distance; });
            });
        });
        if (is_near) {
            near_objIDs.push_back(objID);
        }
    }
    return near_objIDs;
}

void PlantArchitecture::updateShootFruitCounts(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::updateShootFruitCounts): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    auto &shoot_tree = plant_instances.at(plantID).shoot_tree;

    for (const auto& shoot : shoot_tree) {

        int fruit_count = 0;

        for (const auto& phytomer : shoot->phytomers) {
            for (int petiole = 0; petiole < phytomer->floral_buds.size(); petiole++) {
                for (int bud = 0; bud < phytomer->floral_buds.at(petiole).size(); bud++) {
                    if (phytomer->floral_buds.at(petiole).at(bud).state == BUD_FRUITING) {
                        fruit_count++;
                    }
                }
            }
        }

        if (context_ptr->doesObjectExist(shoot->internode_tube_objID)) {
            context_ptr->setObjectData(shoot->internode_tube_objID, "fruit_count", fruit_count);
        }
    }
}



std::vector<uint> PlantArchitecture::getShootInternodeObjectIDs(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getShootInternodeObjectIDs): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    std::vector<uint> objIDs;

    auto &shoot_tree = plant_instances.at(plantID).shoot_tree;

    for (auto &shoot: shoot_tree) {
        // Skip pruned shoots (whose internode tube object was deleted, leaving a dangling ID) and shoots
        // whose internode geometry was never built (sentinel ID). Returning those would hand the caller
        // object IDs that don't exist in the Context.
        if (context_ptr->doesObjectExist(shoot->internode_tube_objID)) {
            objIDs.push_back(shoot->internode_tube_objID);
        }
    }

    return objIDs;
}



std::vector<uint> PlantArchitecture::getPlantCollisionRelevantObjectIDs(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantCollisionRelevantObjectIDs): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    std::vector<uint> collision_relevant_objects;

    // Collect collision-relevant geometry for this plant based on current settings

    // Internodes - always include if enabled
    if (collision_include_internodes) {
        std::vector<uint> internodes = getPlantInternodeObjectIDs(plantID);
        collision_relevant_objects.insert(collision_relevant_objects.end(), internodes.begin(), internodes.end());
    }

    // Leaves - include if enabled
    if (collision_include_leaves) {
        std::vector<uint> leaves = getPlantLeafObjectIDs(plantID);
        collision_relevant_objects.insert(collision_relevant_objects.end(), leaves.begin(), leaves.end());
    }

    // Petioles - include if enabled (typically disabled for trees)
    if (collision_include_petioles) {
        std::vector<uint> petioles = getPlantPetioleObjectIDs(plantID);
        collision_relevant_objects.insert(collision_relevant_objects.end(), petioles.begin(), petioles.end());
    }

    // Flowers - include if enabled (typically disabled)
    if (collision_include_flowers) {
        std::vector<uint> flowers = getPlantFlowerObjectIDs(plantID);
        collision_relevant_objects.insert(collision_relevant_objects.end(), flowers.begin(), flowers.end());
    }

    // Fruit - include if enabled (typically disabled)
    if (collision_include_fruit) {
        std::vector<uint> fruit = getPlantFruitObjectIDs(plantID);
        collision_relevant_objects.insert(collision_relevant_objects.end(), fruit.begin(), fruit.end());
    }

    return collision_relevant_objects;
}

std::vector<uint> PlantArchitecture::getAllUUIDs() const {
    std::vector<uint> UUIDs_all;
    for (const auto &instance: plant_instances) {
        std::vector<uint> UUIDs = getAllPlantUUIDs(instance.first);
        UUIDs_all.insert(UUIDs_all.end(), UUIDs.begin(), UUIDs.end());
    }
    return UUIDs_all;
}

std::vector<uint> PlantArchitecture::getAllLeafUUIDs() const {
    std::vector<uint> UUIDs_all;
    for (const auto &instance: plant_instances) {
        std::vector<uint> objIDs = getPlantLeafObjectIDs(instance.first);
        std::vector<uint> UUIDs = context_ptr->getObjectPrimitiveUUIDs(objIDs);
        UUIDs_all.insert(UUIDs_all.end(), UUIDs.begin(), UUIDs.end());
    }
    return UUIDs_all;
}

std::vector<uint> PlantArchitecture::getAllInternodeUUIDs() const {
    std::vector<uint> UUIDs_all;
    for (const auto &instance: plant_instances) {
        std::vector<uint> objIDs = getPlantInternodeObjectIDs(instance.first);
        std::vector<uint> UUIDs = context_ptr->getObjectPrimitiveUUIDs(objIDs);
        UUIDs_all.insert(UUIDs_all.end(), UUIDs.begin(), UUIDs.end());
    }
    return UUIDs_all;
}

std::vector<uint> PlantArchitecture::getAllPetioleUUIDs() const {
    std::vector<uint> UUIDs_all;
    for (const auto &instance: plant_instances) {
        std::vector<uint> objIDs = getPlantPetioleObjectIDs(instance.first);
        std::vector<uint> UUIDs = context_ptr->getObjectPrimitiveUUIDs(objIDs);
        UUIDs_all.insert(UUIDs_all.end(), UUIDs.begin(), UUIDs.end());
    }
    return UUIDs_all;
}

std::vector<uint> PlantArchitecture::getAllPeduncleUUIDs() const {
    std::vector<uint> UUIDs_all;
    for (const auto &instance: plant_instances) {
        std::vector<uint> objIDs = getPlantPeduncleObjectIDs(instance.first);
        std::vector<uint> UUIDs = context_ptr->getObjectPrimitiveUUIDs(objIDs);
        UUIDs_all.insert(UUIDs_all.end(), UUIDs.begin(), UUIDs.end());
    }
    return UUIDs_all;
}

std::vector<uint> PlantArchitecture::getAllFlowerUUIDs() const {
    std::vector<uint> UUIDs_all;
    for (const auto &instance: plant_instances) {
        std::vector<uint> objIDs = getPlantFlowerObjectIDs(instance.first);
        std::vector<uint> UUIDs = context_ptr->getObjectPrimitiveUUIDs(objIDs);
        UUIDs_all.insert(UUIDs_all.end(), UUIDs.begin(), UUIDs.end());
    }
    return UUIDs_all;
}

std::vector<uint> PlantArchitecture::getAllFruitUUIDs() const {
    std::vector<uint> UUIDs_all;
    for (const auto &instance: plant_instances) {
        std::vector<uint> objIDs = getPlantFruitObjectIDs(instance.first);
        std::vector<uint> UUIDs = context_ptr->getObjectPrimitiveUUIDs(objIDs);
        UUIDs_all.insert(UUIDs_all.end(), UUIDs.begin(), UUIDs.end());
    }
    return UUIDs_all;
}

std::vector<uint> PlantArchitecture::getAllObjectIDs() const {
    std::vector<uint> objIDs_all;
    for (const auto &instance: plant_instances) {
        std::vector<uint> objIDs = getAllPlantObjectIDs(instance.first);
        objIDs_all.insert(objIDs_all.end(), objIDs.begin(), objIDs.end());
    }
    return objIDs_all;
}

void PlantArchitecture::enableCarbohydrateModel() {
    carbon_model_enabled = true;
}

void PlantArchitecture::disableCarbohydrateModel() {
    carbon_model_enabled = false;
}

uint PlantArchitecture::addPlantInstance(const helios::vec3 &base_position, float current_age) {
    if (current_age < 0) {
        helios_runtime_error("ERROR (PlantArchitecture::addPlantInstance): Current age must be greater than or equal to zero.");
    }

    PlantInstance instance(base_position, current_age, current_build_plant_name.empty() ? "custom" : current_build_plant_name, context_ptr);

    plant_instances.emplace(plant_count, instance);

    // Capture current shoot parameters to prevent contamination between plant types
    plant_instances.at(plant_count).shoot_types_snapshot = shoot_types;

    // A plant created by a library builder keeps the build parameters it was given (empty otherwise). They are attached here rather than after the builder returns, because some builders grow the plant
    // themselves, and both its phytomers and its flower and fruit prototypes may read these parameters as it grows.
    plant_instances.at(plant_count).build_parameters = current_build_parameters;
    plant_instances.at(plant_count).organ_build_parameters = current_organ_build_parameters;

    plant_count++;

    return plant_count - 1;
}

uint PlantArchitecture::duplicatePlantInstance(uint plantID, const helios::vec3 &base_position, const AxisRotation &base_rotation, float current_age) {
    rejectStructuralOperationInCallback("duplicatePlantInstance");
    StructuralOperationScope structural_operation_scope(this);
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::duplicatePlantInstance): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    rejectPosedPlant(plantID, "duplicatePlantInstance");
    // A copy rebuilds its flowers and fruit from the growth parameters, which do not describe a prescription, so a plant with prescribed flowers or fruit is refused rather than copied without them
    for (const std::shared_ptr<Shoot> &shoot: plant_instances.at(plantID).shoot_tree) {
        for (const std::shared_ptr<Phytomer> &phytomer: shoot->phytomers) {
            for (const std::vector<FloralBud> &petiole_buds: phytomer->floral_buds) {
                for (const FloralBud &fbud: petiole_buds) {
                    if (fbud.peduncle_placement != FloralPlacement::GROWN || fbud.prescribed_flower_count > 0) {
                        helios_runtime_error("ERROR (PlantArchitecture::duplicatePlantInstance): Plant " + std::to_string(plantID) + " has a floral bud on node " + std::to_string(phytomer->shoot_index.x) + " of shoot " +
                                             std::to_string(shoot->ID) + " whose peduncle, flowers or fruit were prescribed (setPeduncleNodePositions(), setPeduncleFlowerGeometry() or setPeduncleFlowerCount()). A copy is "
                                             "rebuilt from the plant's growth parameters, which do not describe a prescription, so it cannot be copied. Write the plant with writePlantStructureXML() and read it back instead.");
                    }
                }
            }
        }
    }

    auto plant_shoot_tree = &plant_instances.at(plantID).shoot_tree;

    uint plantID_new = addPlantInstance(base_position, current_age);

    // Carry over the per-plant configuration that is not recoverable from the shoot structure rebuilt
    // below. addPlantInstance() gives the copy the PlantInstance defaults, so without this the duplicate
    // of a library plant silently reverted to a 999-day maximum age, the "no phenology scheduled"
    // thresholds, a "custom" name, and default carbon/nitrogen parameters -- growing quite differently
    // from the plant it was copied from. Fields deliberately excluded are handled separately: the base
    // position and current age are function arguments, the shoot tree is rebuilt below, and the
    // attraction points need translating rather than copying.
    {
        const PlantInstance &source = plant_instances.at(plantID);
        PlantInstance &copy = plant_instances.at(plantID_new);

        copy.plant_name = source.plant_name;
        copy.build_parameters = source.build_parameters;
        copy.organ_build_parameters = source.organ_build_parameters;
        copy.shoot_types_snapshot = source.shoot_types_snapshot;
        copy.epicormic_shoot_probability_perlength_per_day = source.epicormic_shoot_probability_perlength_per_day;

        // Phenological thresholds.
        copy.dd_to_dormancy_break = source.dd_to_dormancy_break;
        copy.dd_to_flower_initiation = source.dd_to_flower_initiation;
        copy.dd_to_flower_opening = source.dd_to_flower_opening;
        copy.dd_to_fruit_set = source.dd_to_fruit_set;
        copy.dd_to_fruit_maturity = source.dd_to_fruit_maturity;
        copy.dd_to_dormancy = source.dd_to_dormancy;
        copy.max_leaf_lifespan = source.max_leaf_lifespan;
        copy.is_evergreen = source.is_evergreen;
        copy.budbreak_duration = source.budbreak_duration;
        copy.flowering_duration = source.flowering_duration;
        copy.fruit_maturity_duration = source.fruit_maturity_duration;
        copy.minimum_leaf_texture_stage = source.minimum_leaf_texture_stage;

        copy.max_age = source.max_age;

        // Carbohydrate and nitrogen model configuration. The pools themselves are state rather than
        // configuration and are left at their initial values, since the copy starts at current_age.
        // Leaf angle distribution tracking, if the source was being steered. Only the configuration is
        // carried: the cache is keyed by the SOURCE's leaf object IDs and would describe geometry the copy
        // does not own, and the generator is re-seeded so the two plants do not draw an identical sequence of
        // targets. Without this the duplicate silently grew untracked.
        copy.leaf_angle_tracking_enabled = source.leaf_angle_tracking_enabled;
        if (source.leaf_angle_tracking_enabled) {
            copy.leaf_angle_tracker = source.leaf_angle_tracker;
            copy.leaf_angle_tracker.blade_primitive_cache.clear();
            copy.leaf_angle_tracker.pending_cohort.clear();
            copy.leaf_angle_tracker.generator.seed(plantID_new * 2654435761u + 1u);
        }

        copy.carb_parameters = source.carb_parameters;
        copy.stem_maintenance_respiration_rate = source.stem_maintenance_respiration_rate;
        copy.root_maintenance_respiration_rate = source.root_maintenance_respiration_rate;
        copy.nitrogen_parameters = source.nitrogen_parameters;

        // Attraction points are absolute world coordinates anchored to the plant's base (the library
        // builders add base_position to each one), so they are translated onto the new base rather than
        // copied verbatim -- otherwise the duplicate would be steered toward the original's trellis.
        copy.attraction_points_enabled = source.attraction_points_enabled;
        copy.attraction_points.clear();
        copy.attraction_points.reserve(source.attraction_points.size());
        const vec3 base_position_shift = base_position - source.base_position;
        for (const vec3 &point: source.attraction_points) {
            copy.attraction_points.push_back(point + base_position_shift);
        }
        copy.attraction_cone_half_angle_rad = source.attraction_cone_half_angle_rad;
        copy.attraction_cone_height = source.attraction_cone_height;
        copy.attraction_weight = source.attraction_weight;
        copy.attraction_obstacle_reduction_factor = source.attraction_obstacle_reduction_factor;
    }

    if (plant_shoot_tree->empty()) {
        // no shoots to add
        return plantID_new;
    }
    if (plant_shoot_tree->front()->phytomers.empty()) {
        // no phytomers to add
        return plantID_new;
    }

    // ID in the copy of each shoot of the source, or -1 for a source shoot the copy does not have. A pruned shoot stays in the
    // source's tree as an empty shell, so the copy has fewer shoots and its IDs do not line up with the source's.
    std::vector<int> copy_shootID_of_source(plant_shoot_tree->size(), -1);

    for (size_t source_shootID = 0; source_shootID < plant_shoot_tree->size(); source_shootID++) {
        const auto &shoot = plant_shoot_tree->at(source_shootID);
        uint shootID_new = 0; // ID of the new shoot; will be set once the shoot is created on the first loop iteration
        for (int node = 0; node < shoot->current_node_number; node++) {
            auto phytomer = shoot->phytomers.at(node);
            float internode_radius = phytomer->internode_radius_initial;
            float internode_length_max = phytomer->internode_length_max;
            float internode_scale_factor_fraction = phytomer->current_internode_scale_factor;
            float leaf_scale_factor_fraction = 1.f; // phytomer->current_leaf_scale_factor;

            // The phytomer creation function is given the age of the plant, which a species may size or arrange its organs by, so it is replayed at the age the source had when it grew this phytomer
            plant_instances.at(plantID_new).current_age = std::max(0.f, plant_instances.at(plantID).current_age - phytomer->age);

            if (node == 0) {
                // first phytomer on shoot
                AxisRotation original_base_rotation = shoot->base_rotation;
                if (shoot->parent_shoot_ID == -1) {
                    // first shoot on plant
                    shootID_new = addBaseStemShoot(plantID_new, 1, original_base_rotation + base_rotation, internode_radius, internode_length_max, internode_scale_factor_fraction, leaf_scale_factor_fraction, 0, shoot->shoot_type_label);
                    copy_shootID_of_source.at(source_shootID) = int(shootID_new);
                } else {
                    // child shoot
                    // The node at which THIS shoot attaches to its parent -- not the parent's own
                    // attachment node on the grandparent, which is what this used to read. With the
                    // latter, every branch on a plant whose shoots leave the trunk at different heights
                    // was relocated onto a single wrong node, so the copy's architecture did not match
                    // the original's.
                    uint parent_node = shoot->parent_node_index;
                    // One shoot, on the petiole of the parent node that the source shoot grows from. (This used to add a shoot
                    // for every petiole of the copied shoot's own first phytomer, which doubled each lateral of a plant with
                    // two petioles per node and put them on the wrong petioles.)
                    const int parent_shootID_copy = copy_shootID_of_source.at(shoot->parent_shoot_ID);
                    if (parent_shootID_copy < 0) {
                        helios_runtime_error("ERROR (PlantArchitecture::duplicatePlantInstance): Shoot " + std::to_string(source_shootID) + " of plant " + std::to_string(plantID) + " grows from shoot " + std::to_string(shoot->parent_shoot_ID) +
                                             ", which has been pruned away. The plant's shoot tree is inconsistent.");
                    }
                    shootID_new = addChildShoot(plantID_new, parent_shootID_copy, parent_node, 1, original_base_rotation, internode_radius, internode_length_max, internode_scale_factor_fraction, leaf_scale_factor_fraction, 0,
                                                shoot->shoot_type_label, shoot->parent_petiole_index);
                    copy_shootID_of_source.at(source_shootID) = int(shootID_new);
                    // The tree is replayed through addChildShoot() regardless of how the source shoot was
                    // created, so an axis continuation has to be re-marked here. Left unset, the copy is
                    // treated as a lateral branch and Shoot::updateShootNodes() displaces it off the
                    // parent's axis, so the duplicate would not match the plant it was copied from.
                    if (shoot->is_axis_continuation && shootID_new < plant_instances.at(plantID_new).shoot_tree.size()) {
                        plant_instances.at(plantID_new).shoot_tree.at(shootID_new)->is_axis_continuation = true;
                    }
                }
            } else {
                // each phytomer needs to be added one-by-one to account for possible internodes/leaves that are not fully elongated
                // Take the phytomer parameters from the phytomer being copied, which holds the values it
                // was actually built with. Reading the shoot type here rebuilt the duplicate from the
                // type instead, silently dropping anything set on the individual shoot; reading the
                // shoot's current parameters would be wrong in the other direction, since a shoot whose
                // parameters were edited part-way through its life would have its older phytomers
                // rebuilt with the newer values. A duplicate has to reproduce this plant as it stands.
                appendPhytomerToShoot(plantID_new, shootID_new, phytomer->phytomer_parameters, internode_radius, internode_length_max, internode_scale_factor_fraction,
                                      leaf_scale_factor_fraction);
            }
            // The sizes just drawn, or set by the creation function, are not those of the source
            plant_instances.at(plantID_new).shoot_tree.at(shootID_new)->phytomers.back()->matchOrganSizes(*phytomer);
        }
    }
    plant_instances.at(plantID_new).current_age = current_age;

    // The tree above is rebuilt by replaying shoot creation, which reproduces the architecture but not where each shoot, phytomer
    // and bud is in its season, nor the girth the wood has put on. Without this the copy of a plant in flower came back with every
    // floral bud at the start of its clock, the copy of a dormant leafless tree came back in leaf, and the copy of an old tree came
    // back with the trunk it was planted with. The state is assigned directly rather than through Shoot::breakDormancy() or
    // Shoot::makeDormant(), which draw random numbers and change the buds, both of which are copied here instead.
    plant_instances.at(plantID_new).time_since_dormancy = plant_instances.at(plantID).time_since_dormancy;
    const std::vector<std::shared_ptr<Shoot>> &source_shoot_tree = plant_instances.at(plantID).shoot_tree;
    std::vector<std::shared_ptr<Shoot>> &new_shoot_tree = plant_instances.at(plantID_new).shoot_tree;
    const std::string caller = "PlantArchitecture::duplicatePlantInstance";
    for (uint source_shootID = 0; source_shootID < source_shoot_tree.size(); source_shootID++) {
        if (copy_shootID_of_source.at(source_shootID) < 0) {
            continue; // a pruned shell, which the copy does not have
        }
        const Shoot &source_shoot = *source_shoot_tree.at(source_shootID);
        Shoot &new_shoot = *new_shoot_tree.at(uint(copy_shootID_of_source.at(source_shootID)));
        if (new_shoot.phytomers.size() != source_shoot.phytomers.size() || new_shoot.shoot_internode_radii.size() != source_shoot.shoot_internode_radii.size()) {
            helios_runtime_error("ERROR (" + caller + "): Shoot " + std::to_string(source_shootID) + " of plant " + std::to_string(plantID) + " has " + std::to_string(source_shoot.phytomers.size()) +
                                 " phytomers, but its copy was rebuilt with " + std::to_string(new_shoot.phytomers.size()) + ". The plant's shoot tree is inconsistent.");
        }

        // Where the shoot is in its season
        new_shoot.isdormant = source_shoot.isdormant;
        new_shoot.floral_buds_awake = source_shoot.floral_buds_awake;
        new_shoot.budbreak_delay = source_shoot.budbreak_delay;
        new_shoot.dormancy_cycles = source_shoot.dormancy_cycles;
        new_shoot.nodes_this_season = source_shoot.nodes_this_season;
        new_shoot.meristem_is_alive = source_shoot.meristem_is_alive;
        new_shoot.phyllochron_counter = source_shoot.phyllochron_counter;

        // How the shoot grows. Its own parameters may have been edited since it was created, or reassigned by the growth priority, and
        // a reconstructed shoot is governed by its growth type rather than the type its wood was built with. The rates and the
        // gravitropic curvature were drawn for this shoot when it was created, and the curvature perturbations are the state of its
        // tortuosity process.
        new_shoot.shoot_parameters = source_shoot.shoot_parameters;
        new_shoot.growth_state = source_shoot.growth_state;
        new_shoot.phyllochron_instantaneous = source_shoot.phyllochron_instantaneous;
        new_shoot.elongation_rate_instantaneous = source_shoot.elongation_rate_instantaneous;
        new_shoot.leaf_expansion_rate_instantaneous = source_shoot.leaf_expansion_rate_instantaneous;
        new_shoot.internode_length_max_shoot_initial = source_shoot.internode_length_max_shoot_initial;
        new_shoot.gravitropic_curvature = source_shoot.gravitropic_curvature;
        new_shoot.curvature_perturbation = source_shoot.curvature_perturbation;
        new_shoot.yaw_perturbation = source_shoot.yaw_perturbation;
        new_shoot.growth_priority = source_shoot.growth_priority;
        new_shoot.growth_priority_baseline_set = source_shoot.growth_priority_baseline_set;
        new_shoot.growth_priority_base_max_nodes = source_shoot.growth_priority_base_max_nodes;
        new_shoot.growth_priority_base_max_nodes_per_season = source_shoot.growth_priority_base_max_nodes_per_season;
        new_shoot.growth_priority_base_internode_length_max = source_shoot.growth_priority_base_internode_length_max;
        new_shoot.growth_priority_base_bud_break_max = source_shoot.growth_priority_base_bud_break_max;

        // The girth the wood has put on, which only ever grows
        for (size_t node = 0; node < source_shoot.shoot_internode_radii.size(); node++) {
            if (new_shoot.shoot_internode_radii.at(node).size() != source_shoot.shoot_internode_radii.at(node).size()) {
                helios_runtime_error("ERROR (" + caller + "): Internode " + std::to_string(node) + " of shoot " + std::to_string(source_shootID) + " of plant " + std::to_string(plantID) + " has " +
                                     std::to_string(source_shoot.shoot_internode_radii.at(node).size()) + " segments, but its copy was rebuilt with " + std::to_string(new_shoot.shoot_internode_radii.at(node).size()) + ".");
            }
        }
        new_shoot.shoot_internode_radii = source_shoot.shoot_internode_radii;

        for (size_t node = 0; node < source_shoot.phytomers.size(); node++) {
            const Phytomer &source_phytomer = *source_shoot.phytomers.at(node);
            Phytomer &new_phytomer = *new_shoot.phytomers.at(node);
            new_phytomer.age = source_phytomer.age;
            new_phytomer.isdormant = source_phytomer.isdormant;
            // The leaf area the node supports counts the leaves that have fallen, and sets the girth the internode goes on growing to
            new_phytomer.downstream_leaf_area = source_phytomer.downstream_leaf_area;
            // Leaves that have fallen, to dormancy or to age, are not regrown on the copy
            if (!source_phytomer.hasLeaf() && new_phytomer.hasLeaf()) {
                new_phytomer.removeLeaf();
            }
            // Vegetative buds carry no geometry, so they are copied whole: state, the shoot type they would grow, and their clocks. A
            // bud that has grown a shoot refers to it by its ID, which differs in the copy when the source has pruned shells.
            new_phytomer.axillary_vegetative_buds = source_phytomer.axillary_vegetative_buds;
            for (auto &petiole: new_phytomer.axillary_vegetative_buds) {
                for (auto &vbud: petiole) {
                    if (vbud.shoot_ID != uint(-1)) {
                        vbud.shoot_ID = (vbud.shoot_ID < copy_shootID_of_source.size() && copy_shootID_of_source.at(vbud.shoot_ID) >= 0) ? uint(copy_shootID_of_source.at(vbud.shoot_ID)) : VegetativeBud::pruned_shoot_ID;
                    }
                }
            }
        }
    }

    // Rebuild the internode tubes with the copied girth before the floral buds are placed on them
    if (!new_shoot_tree.empty()) {
        new_shoot_tree.front()->updateShootNodes(true);
    }

    // Floral buds: the copy is given the source's buds, with their states, clocks, delays and fruit sizes, and their flowers and fruit are
    // built anew on the copy's own phytomers. The copy's phytomers drew their own buds when they were created, which may not even be as
    // many as the source has, so they are removed first.
    for (uint source_shootID = 0; source_shootID < source_shoot_tree.size(); source_shootID++) {
        if (copy_shootID_of_source.at(source_shootID) < 0) {
            continue;
        }
        const Shoot &source_shoot = *source_shoot_tree.at(source_shootID);
        Shoot &new_shoot = *new_shoot_tree.at(uint(copy_shootID_of_source.at(source_shootID)));
        for (size_t node = 0; node < source_shoot.phytomers.size(); node++) {
            const Phytomer &source_phytomer = *source_shoot.phytomers.at(node);
            Phytomer &new_phytomer = *new_shoot.phytomers.at(node);
            for (auto &petiole: new_phytomer.floral_buds) {
                for (auto &fbud: petiole) {
                    context_ptr->deleteObject(fbud.inflorescence_objIDs);
                    context_ptr->deleteObject(fbud.peduncle_objIDs);
                }
            }
            new_phytomer.floral_buds = source_phytomer.floral_buds;
            // Peduncle storage is indexed like the floral buds, and was sized only for the petioles when the phytomer was built
            if (new_phytomer.peduncle_length.size() < new_phytomer.floral_buds.size()) {
                const size_t bud_entries = new_phytomer.floral_buds.size();
                new_phytomer.peduncle_vertices.resize(bud_entries);
                new_phytomer.peduncle_radii.resize(bud_entries);
                new_phytomer.peduncle_length.resize(bud_entries);
                new_phytomer.peduncle_radius.resize(bud_entries);
                new_phytomer.peduncle_pitch.resize(bud_entries);
                new_phytomer.peduncle_curvature.resize(bud_entries);
                new_phytomer.peduncle_roll.resize(bud_entries);
                new_phytomer.peduncle_yaw.resize(bud_entries);
            }
            for (size_t petiole = 0; petiole < new_phytomer.floral_buds.size(); petiole++) {
                for (FloralBud &fbud: new_phytomer.floral_buds.at(petiole)) {
                    // The source's geometry belongs to the source; the bud is placed on the copy as Phytomer construction and the XML reader place it
                    fbud.inflorescence_objIDs.clear();
                    fbud.inflorescence_bases.clear();
                    fbud.inflorescence_rotation.clear();
                    fbud.inflorescence_base_scales.clear();
                    fbud.peduncle_objIDs.clear();
                    if (fbud.isterminal || petiole >= new_phytomer.petiole_vertices.size()) {
                        fbud.base_position = new_shoot.shoot_internode_vertices.at(node).back();
                    } else {
                        fbud.base_position = new_phytomer.petiole_vertices.at(petiole).front();
                    }
                    if (fbud.state == BUD_FLOWER_CLOSED || fbud.state == BUD_FLOWER_OPEN || fbud.state == BUD_FRUITING) {
                        // Built at full size, then scaled to the size the source's fruit had reached
                        const float fruit_scale = fbud.current_fruit_scale_factor;
                        new_phytomer.updateInflorescence(fbud);
                        fbud.current_fruit_scale_factor = 1.f;
                        new_phytomer.setInflorescenceScaleFraction(fbud, fruit_scale);
                    }
                }
            }
        }
    }
    invalidateOrganIndex();

    // The copy's leaves were built with the first image of their series, after its phytomers had recorded a stage
    updatePlantLeafTextureStages(plantID_new, true);

    return plantID_new;
}

void PlantArchitecture::deletePlantInstance(uint plantID) {
    invalidateOrganIndex();
    if (skipStructuralOperationInCallback("deletePlantInstance")) {
        return;
    }
    if (plant_instances.find(plantID) == plant_instances.end()) {
        return;
    }

    context_ptr->deleteObject(getAllPlantObjectIDs(plantID));

    plant_instances.erase(plantID);

    if (plant_instances.empty()) {
        deleteAllPrototypes();
    }
}

void PlantArchitecture::deletePlantInstance(const std::vector<uint> &plantIDs) {
    if (skipStructuralOperationInCallback("deletePlantInstance")) {
        return;
    }
    for (uint ID: plantIDs) {
        deletePlantInstance(ID);
    }
}

namespace {
    //! Check that a budbreak spread leaves every shoot time to break before the season it breaks in ends
    void validatePhenologicalSpread(const std::string &caller, float budbreak_duration, float time_to_dormancy) {
        // A non-positive time_to_dormancy schedules no dormancy cycle, so there is no season end to overrun
        if (budbreak_duration > 0.f && time_to_dormancy > 0.f && budbreak_duration >= time_to_dormancy) {
            helios_runtime_error("ERROR (PlantArchitecture::" + caller + "): The budbreak duration (" + std::to_string(budbreak_duration) + " days) must be less than the time from dormancy break to dormancy (" +
                                 std::to_string(time_to_dormancy) + " days), or shoots would break dormancy after the season had ended. Shorten the budbreak duration given to setPlantPhenologicalSpread(), or "
                                 "lengthen time_to_dormancy given to setPlantPhenologicalThresholds().");
        }
    }
} // namespace

void PlantArchitecture::setPlantPhenologicalThresholds(uint plantID, float time_to_dormancy_break, float time_to_flower_initiation, float time_to_flower_opening, float time_to_fruit_set, float time_to_fruit_maturity, float time_to_dormancy,
                                                       float max_leaf_lifespan, bool is_evergreen) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantPhenologicalThresholds): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    validatePhenologicalSpread("setPlantPhenologicalThresholds", plant_instances.at(plantID).budbreak_duration, time_to_dormancy);

    plant_instances.at(plantID).dd_to_dormancy_break = time_to_dormancy_break;
    plant_instances.at(plantID).dd_to_flower_initiation = time_to_flower_initiation;
    plant_instances.at(plantID).dd_to_flower_opening = time_to_flower_opening;
    plant_instances.at(plantID).dd_to_fruit_set = time_to_fruit_set;
    plant_instances.at(plantID).dd_to_fruit_maturity = time_to_fruit_maturity;
    plant_instances.at(plantID).dd_to_dormancy = time_to_dormancy;
    if (max_leaf_lifespan == 0) {
        plant_instances.at(plantID).max_leaf_lifespan = 1e6;
    } else {
        plant_instances.at(plantID).max_leaf_lifespan = max_leaf_lifespan;
    }
    plant_instances.at(plantID).is_evergreen = is_evergreen;
}

void PlantArchitecture::setPlantPhenologicalSpread(uint plantID, float budbreak_duration, float flowering_duration, float fruit_maturity_duration) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantPhenologicalSpread): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }
    const std::pair<const char *, float> durations[] = {{"budbreak_duration", budbreak_duration}, {"flowering_duration", flowering_duration}, {"fruit_maturity_duration", fruit_maturity_duration}};
    for (const auto &[name, value]: durations) {
        if (!std::isfinite(value) || value < 0.f) {
            helios_runtime_error("ERROR (PlantArchitecture::setPlantPhenologicalSpread): " + std::string(name) + " was " + std::to_string(value) + ", but must be a finite, non-negative number of days. Use 0 for no spread.");
        }
    }

    PlantInstance &plant_instance = plant_instances.at(plantID);
    validatePhenologicalSpread("setPlantPhenologicalSpread", budbreak_duration, plant_instance.dd_to_dormancy);

    plant_instance.budbreak_duration = budbreak_duration;
    plant_instance.flowering_duration = flowering_duration;
    plant_instance.fruit_maturity_duration = fruit_maturity_duration;
}

float PlantArchitecture::samplePhenologicalDelay(float duration) const {
    if (duration <= 0.f) {
        return 0.f;
    }
    // Truncated at two standard deviations either side of the mean, so the window holds about 95% of the untruncated distribution and its interquartile range is about a third of its width, as measured
    // for the opening dates of individual apple flowers (Tang, Zhai & Xu 2025, Front. Agron. 7:1545070).
    return BuildParameterDistribution::normal(0.5f * duration, 0.25f * duration, 0.f, duration).sample(*context_ptr->getRandomGenerator());
}

void PlantArchitecture::setPlantCarbohydrateModelParameters(uint plantID, const CarbohydrateParameters &carb_parameters) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantCarbohydrateModelParameters): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }

    plant_instances.at(plantID).carb_parameters = carb_parameters;
}

void PlantArchitecture::setPlantCarbohydrateModelParameters(const std::vector<uint> &plantIDs, const CarbohydrateParameters &carb_parameters) {
    for (uint plantID: plantIDs) {
        setPlantCarbohydrateModelParameters(plantID, carb_parameters);
    }
}

void PlantArchitecture::disablePlantPhenology(uint plantID) {
    plant_instances.at(plantID).dd_to_dormancy_break = 0;
    plant_instances.at(plantID).dd_to_flower_initiation = -1;
    plant_instances.at(plantID).dd_to_flower_opening = -1;
    plant_instances.at(plantID).dd_to_fruit_set = -1;
    // Not -1, despite the symmetry with the three stages above: dd_to_fruit_maturity is not gated on
    // ">= 0.f" anywhere, it is only used as a divisor during fruit growth. See the PlantInstance
    // declaration for the full rationale. 1e6 makes the fruit simply never mature.
    plant_instances.at(plantID).dd_to_fruit_maturity = 1e6;
    plant_instances.at(plantID).dd_to_dormancy = 1e6;
    plant_instances.at(plantID).budbreak_duration = 0;
    plant_instances.at(plantID).flowering_duration = 0;
    plant_instances.at(plantID).fruit_maturity_duration = 0;
}

void PlantArchitecture::advanceTime(float time_step_days) {
    advanceTime(this->getAllPlantIDs(), time_step_days);
}

void PlantArchitecture::advanceTime(int time_step_years, float time_step_days) {
    advanceTime(this->getAllPlantIDs(), float(time_step_years) * 365.f + time_step_days);
}

void PlantArchitecture::advanceTime(uint plantID, float time_step_days) {
    std::vector<uint> plantIDs = {plantID};
    advanceTime(plantIDs, time_step_days);
}

void PlantArchitecture::advanceTime(const std::vector<uint> &plantIDs, float time_step_days) {
    if (skipStructuralOperationInCallback("advanceTime")) {
        return;
    }
    StructuralOperationScope structural_operation_scope(this);

    for (uint plantID: plantIDs) {
        if (plant_instances.find(plantID) == plant_instances.end()) {
            helios_runtime_error("ERROR (PlantArchitecture::advanceTime): Plant with ID of " + std::to_string(plantID) + " does not exist.");
        }
    }

    // Growth continues from a plant as it is posed: the pose becomes a permanent part of the plant, and stops being something that can be reset
    for (uint plantID: plantIDs) {
        bakePlantPose(plantID);
    }

    // Clear BVH cache at start of plant growth operation
    clearBVHCache();

    // accounting for case of time_step_days>phyllochron_min
    //
    // The sub-step is the shortest phyllochron the plants can exhibit during this call, taken over the shoots that
    // already exist AND over every shoot type the plants can still produce. Using only the existing shoots let a
    // child shoot type with a shorter phyllochron than its parent (bindweed primary shoots, grapevine main shoots)
    // appear mid-call and then be advanced on its parent's coarser sub-step, so it produced fewer phytomers than
    // its phyllochron calls for and the result depended on whether the caller advanced a season in one call or a
    // day at a time.
    float phyllochron_min = 9999;
    for (uint plantID: plantIDs) {
        PlantInstance &plant_instance = plant_instances.at(plantID);
        auto shoot_tree = &plant_instance.shoot_tree;
        if (shoot_tree->empty()) {
            continue;
        }
        for (const auto &shoot: *shoot_tree) {
            phyllochron_min = std::min(phyllochron_min, shoot->shoot_parameters.phyllochron_min.val());
        }
        for (auto &[shoot_type_label, shoot_type_parameters]: plant_instance.shoot_types_snapshot) {
            phyllochron_min = std::min(phyllochron_min, shoot_type_parameters.phyllochron_min.val());
        }
    }
    if (phyllochron_min == 9999) {
        return;
    }

    // **** accumulate photosynthate **** //
    if (carbon_model_enabled) {
        for (uint plantID: plantIDs) {
            accumulateShootPhotosynthesis(plantID);
        }
    }

    // **** absorbed PAR collected since the last advance, for light-dependent leaf nitrogen **** //
    if (nitrogen_model_enabled) {
        updateLeafLightHistory(plantIDs, time_step_days);
    }

    float dt_max_days;
    int Nsteps;

    if (time_step_days <= phyllochron_min) {
        Nsteps = time_step_days;
        dt_max_days = 1;
    } else {
        Nsteps = std::floor(time_step_days / phyllochron_min);
        dt_max_days = phyllochron_min;
    }

    float remainder_time = time_step_days - dt_max_days * float(Nsteps);
    if (remainder_time > 0.f) {
        Nsteps++;
    }

    // Initialize progress bar for timesteps
    helios::ProgressBar progress_bar(Nsteps, 50, Nsteps > 1 && printmessages, "Advancing time");
    if (progress_callback) {
        progress_bar.setCallback(progress_callback);
    }

    for (int timestep = 0; timestep < Nsteps; timestep++) {

        // Cancellation checkpoint between timesteps: a cancelled build stops the
        // growth simulation here (each timestep is self-contained — the plants are
        // simply aged less far) and falls through to progress_bar.finish() below.
        if (cancel_flag != nullptr && *cancel_flag != 0) {
            break;
        }

        // Rebuild BVH periodically - less frequent for per-tree BVH since trees are isolated
        bool should_rebuild_bvh = false;
        if (collision_detection_enabled && collision_detection_ptr != nullptr) {
            // For per-tree BVH, rebuild less frequently (every 25 timesteps) since spatial isolation reduces need
            // For unified BVH, keep original frequency (every 10 timesteps) for better accuracy
            if (collision_detection_ptr->isTreeBasedBVHEnabled()) {
                should_rebuild_bvh = (timestep % 25 == 0);
            } else {
                should_rebuild_bvh = (timestep % 10 == 0);
            }
        }

        if (should_rebuild_bvh) {
            rebuildBVHForTimestep();

            // Re-register plants with per-tree BVH to update primitive counts as plants grow
            if (collision_detection_ptr->isTreeBasedBVHEnabled()) {
                for (uint plantID: plantIDs) {
                    std::vector<uint> plant_primitives = context_ptr->getObjectPrimitiveUUIDs(getPlantCollisionRelevantObjectIDs(plantID));
                    if (!plant_primitives.empty()) {
                        collision_detection_ptr->registerTree(plantID, plant_primitives);
                    }
                }
            }
        }

        if (timestep == Nsteps - 1 && remainder_time != 0.f) {
            dt_max_days = remainder_time;
        }

        for (uint plantID: plantIDs) {
            PlantInstance &plant_instance = plant_instances.at(plantID);

            auto shoot_tree = &plant_instance.shoot_tree;

            if (shoot_tree->empty()) {
                continue;
            }

            if (plant_instance.current_age <= plant_instance.max_age && plant_instance.current_age + dt_max_days > plant_instance.max_age) {
            } else if (plant_instance.current_age >= plant_instance.max_age) {
                // The plant is static once it has reached max_age, so its geometry only needs to be
                // pushed to the Context once rather than rebuilt on every subsequent timestep. Rebuilding
                // it every step was an O(timesteps) waste that dominated runtime for plants advanced well
                // past max_age (e.g. a 5000-day almond whose max_age is 1825).
                if (!plant_instance.mature_geometry_synced) {
                    shoot_tree->front()->updateShootNodes(true);
                    plant_instance.mature_geometry_synced = true;
                }
                continue;
            }

            plant_instance.current_age += dt_max_days;
            plant_instance.time_since_dormancy += dt_max_days;

            // Shadow-propagation grid (Palubicki et al. 2009), recomputed once per sweep. It drives shade-based branch shedding at the
            // season boundary, which reads the grid captured at the season's peak canopy: the point at which every branch has stood a
            // full season in leaf. The carbon model handles branch mortality itself, so none of this is needed when it is active.
            if (!carbon_model_enabled) {
                updateShadowGrid(plantID);

                float current_leaf_area = sumPlantLeafArea(plantID);
                if (current_leaf_area > plant_instance.season_peak_leaf_area) {
                    plant_instance.season_peak_leaf_area = current_leaf_area;
                    plant_instance.season_peak_shadow_grid = plant_instance.shadow_grid;
                    plant_instance.season_peak_crown_depth_grid = plant_instance.crown_depth_grid;
                    plant_instance.season_peak_shadow_grid_voxel_size = plant_instance.shadow_grid_voxel_size;
                    captureSeasonPeakLeaves(plantID);
                }
            }

            // A non-positive dormancy period means no dormancy cycle is scheduled. Without this guard the
            // predicate is satisfied on the first timestep and -- because time_since_dormancy is reset to 0
            // just below -- on every step thereafter, repeatedly stripping leaves and killing buds via
            // makeDormant(). Every library plant supplies a positive dd_to_dormancy, so this is inert for them.
            // The comparison is >=, matching the dormancy-break test below: time_since_dormancy has already been advanced for this
            // step, so a strict > fired one step late and stretched every cycle to dormancy_period + 1 days (a 366-day year).
            const float dormancy_period = plant_instance.dd_to_dormancy_break + plant_instance.dd_to_dormancy;
            if (dormancy_period > 0.f && plant_instance.time_since_dormancy >= dormancy_period) {
                plant_instance.time_since_dormancy = 0;

                // Self-pruning. Evaluated here, at the season boundary, because this is the point at which a branch has
                // completed a full season in leaf and the peak shadow grid still records the canopy it stood in. Under the
                // carbon model, branch mortality is already handled by carbon starvation in CarbohydrateModel.
                if (!carbon_model_enabled) {
                    shedShadedBranches(plantID);

                    // Growth priority among the survivors. Ordered after shedding so that priority is only ever
                    // awarded to branches that have actually been retained, and so that a shed branch does not
                    // take a promotion with it.
                    updateGrowthPriority(plantID);
                }

                plant_instance.season_peak_leaf_area = 0.f;
                for (const auto &shoot: *shoot_tree) {
                    shoot->makeDormant();
                    shoot->phyllochron_counter = 0;
                }
                harvestPlant(plantID);
                continue;
            }

            // Refresh the cached downstream inflorescence areas that the girth calculation reads below. This is done once per plant per time step, from the root shoots only: the refresh recurses into
            // child shoots, so running it on every shoot in the tree would re-walk each subtree once per ancestor and reintroduce the very cost the cache exists to remove.
            for (const auto &shoot: *shoot_tree) {
                if (shoot->parent_shoot_ID < 0) {
                    shoot->refreshDownstreamInflorescenceArea();
                }
            }

            size_t shoot_count = shoot_tree->size();
            for (int i = 0; i < shoot_count; i++) {
                auto shoot = shoot_tree->at(i);

                for (auto &phytomer: shoot->phytomers) {
                    phytomer->age += dt_max_days;
                    // Advanced alongside the phytomer's age, so that a bud active since its node was created keeps a clock equal to the node's age
                    for (auto &petiole: phytomer->axillary_vegetative_buds) {
                        for (auto &vbud: petiole) {
                            if (vbud.state == BUD_ACTIVE) {
                                vbud.time_counter += dt_max_days;
                            }
                        }
                    }
                    phytomer->updateLeafTextureStage();

                    if (phytomer->phytomer_parameters.phytomer_callback_function != nullptr) {
                        PhytomerCallbackScope callback_scope(this);
                        phytomer->phytomer_parameters.phytomer_callback_function(phytomer);
                    }
                }

                // ****** PHENOLOGICAL TRANSITIONS ****** //

                // breaking dormancy
                //
                // The floral buds of every shoot wake when the plant's dormancy breaks, and the starch reserves the flowers draw on are mobilized with them. Each shoot then breaks vegetative dormancy once
                // its own budbreak delay has passed, which is the same step when the plant has no budbreak spread. Starch is mobilized before the vegetative buds are sampled, which does not affect that
                // sampling: mobilizing moves carbon between the shoot's pools without changing the total it reads.
                if (shoot->isdormant && !shoot->floral_buds_awake && plant_instance.time_since_dormancy >= plant_instance.dd_to_dormancy_break) {
                    shoot->wakeFloralBuds();
                    shoot->budbreak_delay = samplePhenologicalDelay(plant_instance.budbreak_duration);
                    if (carbon_model_enabled) {
                        shoot->mobilizeStarch();
                    }
                }
                if (shoot->isdormant && shoot->floral_buds_awake && plant_instance.time_since_dormancy >= plant_instance.dd_to_dormancy_break + shoot->budbreak_delay) {
                    // The shoot tip is a vegetative bud like its laterals, so after a dormancy it waits its vegetative_bud_break_time before it grows its first new node (the counter starts that far
                    // below zero). A shoot that has never been dormant, such as the stem of a plant just built, starts at once.
                    shoot->phyllochron_counter = shoot->dormancy_cycles > 0 ? -std::max(0.f, shoot->shoot_parameters.vegetative_bud_break_time.resample()) : 0.f;
                    shoot->breakDormancy();
                }

                if (shoot->isdormant && !shoot->floral_buds_awake) {
                    // dormant, don't do anything
                    continue;
                }

                // A shoot that is still dormant here has woken floral buds but has not yet broken vegetative dormancy: its flowers and fruit develop, but its leaves and stem do not grow.
                const bool shoot_growing = !shoot->isdormant;

                for (auto &phytomer: shoot->phytomers) {
                    if (shoot_growing && phytomer->age > plant_instance.max_leaf_lifespan) {
                        // delete old leaves that exceed maximum lifespan, resorbing their nitrogen first
                        if (nitrogen_model_enabled && !phytomer->leaf_objIDs.empty()) {
                            resorbLeafNitrogen(plant_instance, *shoot, *phytomer);
                        }
                        phytomer->removeLeaf();
                    }

                    if (phytomer->floral_buds.empty()) {
                        // no floral buds - skip this phytomer
                        continue;
                    }

                    for (auto &petiole: phytomer->floral_buds) {
                        for (auto &fbud: petiole) {
                            if (fbud.state != BUD_DORMANT && fbud.state != BUD_DEAD) {
                                fbud.time_counter += dt_max_days;
                                // Accumulate age for any bud that has broken (past dormant/active state)
                                if (fbud.state != BUD_ACTIVE) {
                                    fbud.age += dt_max_days;
                                }
                            }

                            // -- Flowering -- //
                            if (shoot->shoot_parameters.phytomer_parameters.inflorescence.flower_prototype_function != nullptr) {
                                // user defined a flower prototype function
                                // -- Flower initiation (closed flowers) -- //
                                if (fbud.state == BUD_ACTIVE && plant_instance.dd_to_flower_initiation >= 0.f) {
                                    // bud is active and flower initiation is enabled
                                    // Leaving BUD_ACTIVE is the bud's first reproductive transition, so its flowering delay applies (see setPlantPhenologicalSpread())
                                    if (fbud.time_counter >= plant_instance.dd_to_flower_initiation + fbud.flowering_delay) {
                                        fbud.time_counter = 0;
                                        if (context_ptr->randu() < shoot->shoot_parameters.flower_bud_break_probability.val()) {
                                            phytomer->setFloralBudState(BUD_FLOWER_CLOSED, fbud);
                                        } else {
                                            phytomer->setFloralBudState(BUD_DEAD, fbud);
                                        }
                                        if (shoot->shoot_parameters.determinate_shoot_growth) {
                                            shoot->terminateApicalBud();
                                            shoot->terminateAxillaryVegetativeBuds();
                                        }
                                    }

                                    // -- Flower opening -- //
                                } else if ((fbud.state == BUD_FLOWER_CLOSED && plant_instance.dd_to_flower_opening >= 0.f) || (fbud.state == BUD_ACTIVE && plant_instance.dd_to_flower_initiation < 0.f && plant_instance.dd_to_flower_opening >= 0.f)) {
                                    // A bud opening straight from BUD_ACTIVE is making its first reproductive transition, so its flowering delay applies
                                    const float opening_delay = fbud.state == BUD_ACTIVE ? fbud.flowering_delay : 0.f;
                                    if (fbud.time_counter >= plant_instance.dd_to_flower_opening + opening_delay) {
                                        fbud.time_counter = 0;
                                        if (fbud.state == BUD_FLOWER_CLOSED) {
                                            phytomer->setFloralBudState(BUD_FLOWER_OPEN, fbud);
                                        } else {
                                            if (context_ptr->randu() < shoot->shoot_parameters.flower_bud_break_probability.val()) {
                                                phytomer->setFloralBudState(BUD_FLOWER_OPEN, fbud);
                                            } else {
                                                phytomer->setFloralBudState(BUD_DEAD, fbud);
                                            }
                                        }
                                        if (shoot->shoot_parameters.determinate_shoot_growth) {
                                            shoot->terminateApicalBud();
                                            shoot->terminateAxillaryVegetativeBuds();
                                        }
                                    }
                                }
                            }

                            // -- Fruit Set -- //
                            // If the flower bud is in a 'flowering' state, the fruit set occurs after a certain amount of time
                            if (shoot->shoot_parameters.phytomer_parameters.inflorescence.fruit_prototype_function != nullptr) {
                                if ((fbud.state == BUD_FLOWER_OPEN && plant_instance.dd_to_fruit_set >= 0.f) ||
                                    // flower opened and fruit set is enabled
                                    (fbud.state == BUD_ACTIVE && plant_instance.dd_to_flower_initiation < 0.f &&
                                     (plant_instance.dd_to_flower_opening < 0.f || shoot->shoot_parameters.phytomer_parameters.inflorescence.flower_prototype_function == nullptr) && plant_instance.dd_to_fruit_set >= 0.f) ||
                                    // jumped straight to fruit set with no flowering (either flower opening disabled OR no flower prototype defined)
                                    (fbud.state == BUD_FLOWER_CLOSED && plant_instance.dd_to_flower_opening < 0.f && plant_instance.dd_to_fruit_set >= 0.f)) {
                                    // jumped from closed flower to fruit set with no flower opening
                                    // A bud setting fruit straight from BUD_ACTIVE is making its first reproductive transition, so its flowering delay applies
                                    const float fruit_set_delay = fbud.state == BUD_ACTIVE ? fbud.flowering_delay : 0.f;
                                    if (fbud.time_counter >= plant_instance.dd_to_fruit_set + fruit_set_delay) {
                                        fbud.time_counter = 0;
                                        // When skipping flowering entirely (BUD_ACTIVE -> BUD_FRUITING), apply compound probability
                                        float fruit_set_prob = shoot->shoot_parameters.fruit_set_probability.val();
                                        if (fbud.state == BUD_ACTIVE) {
                                            // Apply compound probability: flower_bud_break_probability * fruit_set_probability
                                            fruit_set_prob *= shoot->shoot_parameters.flower_bud_break_probability.val();
                                        }
                                        if (context_ptr->randu() < fruit_set_prob) {
                                            phytomer->setFloralBudState(BUD_FRUITING, fbud);
                                        } else {
                                            phytomer->setFloralBudState(BUD_DEAD, fbud);
                                        }
                                        if (shoot->shoot_parameters.determinate_shoot_growth) {
                                            shoot->terminateApicalBud();
                                            shoot->terminateAxillaryVegetativeBuds();
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // ****** GROWTH/SCALING OF CURRENT PHYTOMERS/FRUIT ****** //

                auto growFruit = [&plant_instance](Phytomer &phytomer) {
                    for (auto &petiole: phytomer.floral_buds) {
                        for (auto &fbud: petiole) {
                            // If the floral bud it in a 'fruiting' state, the fruit grows with time.
                            // dd_to_fruit_maturity is a divisor here, so a non-positive value would give an
                            // infinite or negative scale factor; guard rather than trust the call sites, since
                            // setPlantPhenologicalThresholds() accepts any value and readPlantStructureXML()
                            // feeds it whatever the file contains.
                            // A bud may override the plant-level period with one of its own. An inflorescence that finishes
                            // elongating long before the fruit it subtends ripens -- a maize tassel is fully expanded at VT, about
                            // two months ahead of the ear -- cannot share the ear's clock without spending its whole life
                            // undersized. The fruit maturity spread varies only the plant-level period.
                            // The delay is added only to a positive plant-level period, so it cannot turn a disabled one into a usable one.
                            float dd_to_maturity = plant_instance.dd_to_fruit_maturity > 0 ? plant_instance.dd_to_fruit_maturity + fbud.fruit_maturity_delay : plant_instance.dd_to_fruit_maturity;
                            if (fbud.dd_to_inflorescence_maturity > 0) {
                                dd_to_maturity = fbud.dd_to_inflorescence_maturity;
                            }
                            // A fruit whose size was prescribed keeps it (see setPeduncleFlowerGeometry())
                            if (fbud.state == BUD_FRUITING && fbud.time_counter > 0 && dd_to_maturity > 0 && fbud.dd_to_inflorescence_maturity != 0.f && !fbud.flower_sizes_prescribed) {
                                // Save current scale for nitrogen model growth tracking
                                fbud.previous_fruit_scale_factor = fbud.current_fruit_scale_factor;
                                float scale = fmin(1, 0.25f + 0.75f * fbud.time_counter / dd_to_maturity);
                                phytomer.setInflorescenceScaleFraction(fbud, scale);
                            }
                        }
                    }
                };

                if (!shoot_growing) {
                    // Woken floral buds on a shoot still waiting to break vegetative dormancy: only its fruit grows
                    for (auto &phytomer: shoot->phytomers) {
                        growFruit(*phytomer);
                    }
                    continue;
                }

                int node_index = 0;
                for (auto &phytomer: shoot->phytomers) {
                    // scale internode length
                    if (phytomer->current_internode_scale_factor < 1) {
                        float dL_internode = dt_max_days * shoot->elongation_rate_instantaneous * phytomer->internode_length_max;
                        float length_scale = fmin(1.f, (phytomer->getInternodeLength() + dL_internode) / phytomer->internode_length_max);
                        phytomer->setInternodeLengthScaleFraction(length_scale, false);
                    }

                    // scale internode girth
                    if (shoot->shoot_parameters.girth_area_factor.val() > 0.f) {
                        if (carbon_model_enabled) {
                            incrementPhytomerInternodeGirth_carb(plantID, shoot->ID, node_index, dt_max_days, false);
                        } else {
                            incrementPhytomerInternodeGirth(plantID, shoot->ID, node_index, dt_max_days, false);
                        }
                    }

                    node_index++;
                }

                node_index = 0;
                for (auto &phytomer: shoot->phytomers) {
                    // scale petiole/leaves
                    if (phytomer->hasLeaf()) {
                        for (uint petiole_index = 0; petiole_index < phytomer->current_leaf_scale_factor.size(); petiole_index++) {
                            const bool leaf_still_expanding = phytomer->current_leaf_scale_factor.at(petiole_index) < 1.f;
                            const bool petiole_still_elongating = petiole_index < phytomer->current_petiole_scale_factor.size() && phytomer->current_petiole_scale_factor.at(petiole_index) < 1.f;
                            if (!leaf_still_expanding && !petiole_still_elongating) {
                                // Neither has any growing left to do - but their shape is not necessarily finished. A blade goes on bending as it ages, so it is still handed to the
                                // deflection, which returns immediately for a species whose leaves are rigid or whose shape has settled. Skipping the phytomer outright froze every mature leaf at the shape it
                                // happened to have on the step it reached full size. The petiole likewise keeps bending as it ages.
                                phytomer->bendPetioleUnderLeafWeight(petiole_index);
                                for (uint leaf = 0; leaf < phytomer->leaf_objIDs.at(petiole_index).size(); leaf++) {
                                    phytomer->deformLeafUnderSelfWeight(petiole_index, leaf);
                                }
                                continue;
                            }

                            // The petiole elongates on the shoot's internode rate, not on the leaf's. It is a stem segment, and measured petioles go on extending long after the blade they carry has reached
                            // full size -- a tomato petiole is still lengthening at two weeks, by which time its blade has stopped. Growing it with the blade, which is what scaling the petiole by the leaf's
                            // growth fraction amounted to, capped it at the blade's timescale and left every mature petiole short.
                            //
                            // ShootParameters::elongation_rate_max is a relative rate -- a fraction of the organ's fully-elongated length per day, which is why the internode step above multiplies it by
                            // internode_length_max -- so the petiole's growth fraction advances by dt times the rate directly. A shoot type that does not set a leaf expansion rate has one rate for both, and
                            // the petiole then advances in lockstep with the blade exactly as it did when the blade carried it.
                            float petiole_scale = (petiole_index < phytomer->current_petiole_scale_factor.size()) ? phytomer->current_petiole_scale_factor.at(petiole_index) : 1.f;
                            if (petiole_still_elongating) {
                                petiole_scale = fmin(1.f, phytomer->current_petiole_scale_factor.at(petiole_index) + dt_max_days * shoot->elongation_rate_instantaneous);
                            }

                            if (!leaf_still_expanding) {
                                // The blade is done; only the petiole is still growing. Its size must be left exactly where it is, and in particular the leaf size parameter must not be resampled, which would
                                // advance the random sequence for every plant whose petioles outlive their blades.
                                phytomer->setPetioleScaleFraction(petiole_index, petiole_scale);
                                continue;
                            }

                            // Also calculate leaf growth for proper leaf scaling
                            float tip_ind = ceil(float(phytomer->leaf_size_max.at(petiole_index).size() - 1) / 2.f);
                            float leaf_length = phytomer->current_leaf_scale_factor.at(petiole_index) * phytomer->leaf_size_max.at(petiole_index).at(tip_ind);
                            // The leaf expands at its own rate, which is the shoot's elongation rate unless the shoot type set
                            // ShootParameters::leaf_expansion_rate_max. A species whose leaves finish expanding well before its
                            // internodes stop elongating cannot be represented by a single rate: fitting one to the leaves leaves
                            // every mature internode at its maximum length, and fitting it to the internodes leaves the leaves small.
                            float dL_leaf = dt_max_days * shoot->leaf_expansion_rate_instantaneous * phytomer->leaf_size_max.at(petiole_index).at(tip_ind);
                            float leaf_scale = fmin(1.f, (leaf_length + dL_leaf) / phytomer->phytomer_parameters.leaf.prototype_scale.val());

                            // Expressed as a fraction of THIS leaf's own full size rather than of the shoot type's prototype_scale. current_leaf_scale_factor means "how far this leaf has grown toward its
                            // own maximum", and leaf_size_max is that maximum -- which a phytomer creation function is free to set per rank. Dividing by prototype_scale instead capped a leaf whose target
                            // is smaller than the species maximum at target/prototype_scale, so it could never finish expanding and its size was multiplied by that shortfall a second time: a blade set to
                            // 62% of the maximum came out at 62% of 62%. Every species whose leaf size is uniform along the shoot is unaffected, since there the two divisors are equal.
                            const float leaf_size_full = phytomer->leaf_size_max.at(petiole_index).at(tip_ind);
                            float scale = (leaf_size_full > 0.f) ? fmin(1.f, (leaf_length + dL_leaf) / leaf_size_full) : 1.f;
                            phytomer->phytomer_parameters.leaf.prototype_scale.resample();
                            // Applied in one call so that the leaves are scaled, re-seated along the rescaled petiole and bent under their new weight once rather than twice.
                            phytomer->setPetioleAndLeafScaleFraction(petiole_index, petiole_scale, scale);
                        }
                    }

                    growFruit(*phytomer);

                    // ****** NEW CHILD SHOOTS FROM VEGETATIVE BUDS ****** //
                    uint parent_petiole_index = 0;
                    for (auto &petiole: phytomer->axillary_vegetative_buds) {
                        for (auto &vbud: petiole) {
                            // Each bud draws its own break time, from the shoot bearing it, and counts it from when it became active: on new growth that is when its node formed, and on older wood the
                            // dormancy break that woke it. A constant break time draws no random number.
                            if (vbud.state == BUD_ACTIVE && !vbud.break_time_drawn) {
                                vbud.break_time = shoot->shoot_parameters.vegetative_bud_break_time.resample();
                                vbud.break_time_drawn = true;
                            }
                            if (vbud.state == BUD_ACTIVE && vbud.time_counter + dt_max_days > vbud.break_time) {
                                ShootParameters *new_shoot_parameters = &plant_instance.shoot_types_snapshot.at(vbud.shoot_type_label);
                                int parent_node_count = shoot->current_node_number;

                                float insertion_angle_adjustment = fmin(new_shoot_parameters->insertion_angle_tip.val() + new_shoot_parameters->insertion_angle_decay_rate.val() * float(parent_node_count - phytomer->shoot_index.x - 1), 90.f);
                                // NOTE: No additional rotation offset needed here because the child shoot orientation
                                // is already determined by the parent_petiole_axis in appendPhytomer() (line 995),
                                // which correctly uses parent_petiole_index to get the specific petiole's axis vector
                                AxisRotation base_rotation = make_AxisRotation(deg2rad(insertion_angle_adjustment), deg2rad(new_shoot_parameters->base_yaw.val()), deg2rad(new_shoot_parameters->base_roll.val()));
                                new_shoot_parameters->base_yaw.resample();
                                // base_roll sets where the new shoot's first petiole, and so its phyllotactic sequence, points around the
                                // parent. Given as a distribution it must be drawn for each shoot like base_yaw; drawn once, every shoot
                                // started its phyllotaxy at the same orientation relative to its parent. A constant draws nothing.
                                new_shoot_parameters->base_roll.resample();
                                // Drawn for each shoot whatever the decay rate: resampled only when the decay rate was zero, every shoot of
                                // a type with a nonzero decay shared one tip angle.
                                new_shoot_parameters->insertion_angle_tip.resample();
                                new_shoot_parameters->insertion_angle_decay_rate.resample();

                                // scale the shoot internode length based on proximity from the tip
                                float internode_length_max;
                                if (new_shoot_parameters->growth_requires_dormancy) {
                                    internode_length_max = fmax(new_shoot_parameters->internode_length_max.val() - new_shoot_parameters->internode_length_decay_rate.val() * float(parent_node_count - phytomer->shoot_index.x - 1),
                                                                new_shoot_parameters->internode_length_min.val());
                                } else {
                                    internode_length_max = new_shoot_parameters->internode_length_max.val();
                                }
                                // The snapshot is shared by every shoot of this type, so draw fresh values for the next lateral, as the epicormic path below does. Without this every lateral grown in a run
                                // shares one internode length however wide the distribution on the shoot type.
                                new_shoot_parameters->internode_length_max.resample();
                                new_shoot_parameters->internode_length_decay_rate.resample();
                                new_shoot_parameters->internode_length_min.resample();

                                // Size the new lateral from its OWN shoot type, not from the phytomer it breaks out of. Inheriting the parent's initial radius made a bud on a thick woody axis produce a shoot
                                // whose first internode matched the trunk: on the grapevine VSP trunk (radius_initial 0.05 m) a 5 cm-radius twig that collapsed to 3 mm at the very next node. The pipe-model
                                // update in incrementPhytomerInternodeGirth() only ever increases a radius, so the bulge could never shrink back out.
                                //
                                // Clamped to the parent internode radius so a lateral can never be born thicker than the axis bearing it -- which is what the old expression was reaching for in the case where
                                // the parent is the thinner of the two.
                                float internode_radius = std::fmin(new_shoot_parameters->phytomer_parameters.internode.radius_initial.val(), phytomer->internode_radius_initial);
                                new_shoot_parameters->phytomer_parameters.internode.radius_initial.resample();

                                uint childID = addChildShoot(plantID, shoot->ID, node_index, 1, base_rotation, internode_radius, internode_length_max, 0.01, 0.01, 0, vbud.shoot_type_label, parent_petiole_index);
                                // The same bound holds for every phytomer the lateral grows later, which are otherwise sized from the shoot type's radius_initial alone. Without it a lateral
                                // clamped at birth stepped up in width at its second node, and girth growth never removes a step.
                                //
                                // The bound is the bearing phytomer's radius at its creation, matching the birth clamp above, deliberately not its current radius (which addEpicormicShoot()
                                // uses because epicormic shoots break from old, thickened wood). A phytomer built with radius 0 -- as some library plants append at a trunk tip -- records 0
                                // here, and a bound of 0 would build every later phytomer of the lateral at the minimum tube radius, so no bound is set from it.
                                if (phytomer->internode_radius_initial > 0.f) {
                                    shoot_tree->at(childID)->growth_state.internode_radius_cap = phytomer->internode_radius_initial;
                                }

                                if (plant_instance.leaf_angle_tracking_enabled) {
                                    plant_instance.leaf_angle_tracker.pending_cohort.emplace_back(int(childID), 0u);
                                }

                                phytomer->setVegetativeBudState(BUD_DEAD, vbud);
                                vbud.shoot_ID = childID;
                                shoot_tree->at(childID)->isdormant = false;
                            }
                        }
                        parent_petiole_index++;
                    }

                    node_index++;
                }

                // if shoot has reached max_nodes, stop apical growth
                if (shoot->current_node_number >= shoot->getGrowthNodeCap()) {
                    shoot->terminateApicalBud();
                }

                // If the apical bud is dead, don't do anything more with the shoot
                if (!shoot->meristem_is_alive) {
                    continue;
                }

                // ****** PHYLLOCHRON - NEW PHYTOMERS ****** //
                //
                // A sub-step can be longer than this shoot's phyllochron: the sub-step is chosen from the sampled
                // phyllochron_min of the shoot types at the start of the call, while each shoot draws its own value
                // from that distribution. Append every phytomer the accumulated counter has earned rather than at
                // most one, so the node production rate is the phyllochron and not the sub-step length. The node cap
                // is re-checked each time because reaching it terminates apical growth.
                shoot->phyllochron_counter += dt_max_days;
                while (shoot->phyllochron_instantaneous > 0.f && shoot->phyllochron_counter >= shoot->phyllochron_instantaneous && !shoot->phytomers.back()->isdormant && shoot->current_node_number < shoot->getGrowthNodeCap()) {
                    float internode_radius = shoot->shoot_parameters.phytomer_parameters.internode.radius_initial.val();
                    shoot->shoot_parameters.phytomer_parameters.internode.radius_initial.resample();
                    if (shoot->growth_state.internode_radius_cap > 0.f) {
                        internode_radius = std::fmin(internode_radius, shoot->growth_state.internode_radius_cap);
                    }
                    float internode_length_max = shoot->internode_length_max_shoot_initial;
                    // Take the phytomer parameters from the shoot rather than from its type, matching the
                    // internode radius read two lines above. The shoot holds its own copy, so reading the
                    // type here meant every field except radius_initial -- petiole, leaf, inflorescence --
                    // ignored anything set on the individual shoot.
                    appendPhytomerToShoot(plantID, shoot->ID, shoot->shoot_parameters.phytomer_parameters, internode_radius, internode_length_max, 0.01,
                                          0.01); //\todo These factors should be set to be consistent with the shoot

                    if (plant_instance.leaf_angle_tracking_enabled && !shoot->phytomers.empty()) {
                        plant_instance.leaf_angle_tracker.pending_cohort.emplace_back(shoot->ID, uint(shoot->phytomers.size() - 1));
                    }
                    shoot->phyllochron_counter = shoot->phyllochron_counter - shoot->phyllochron_instantaneous;
                }

                // ****** EPICORMIC SHOOTS ****** //
                std::string epicormic_shoot_label = plant_instance.epicormic_shoot_probability_perlength_per_day.first;
                if (!epicormic_shoot_label.empty()) {
                    std::vector<float> epicormic_fraction;
                    // Sample the sub-step, not the whole call: the sampler runs one Bernoulli trial per day of the
                    // interval it is given, and this block runs once per sub-step.
                    uint Nepicormic = shoot->sampleEpicormicShoot(dt_max_days, epicormic_fraction);
                    for (int s = 0; s < Nepicormic; s++) {
                        float internode_radius = plant_instance.shoot_types_snapshot.at(epicormic_shoot_label).phytomer_parameters.internode.radius_initial.val();
                        plant_instance.shoot_types_snapshot.at(epicormic_shoot_label).phytomer_parameters.internode.radius_initial.resample();
                        float internode_length_max = plant_instance.shoot_types_snapshot.at(epicormic_shoot_label).internode_length_max.val();
                        plant_instance.shoot_types_snapshot.at(epicormic_shoot_label).internode_length_max.resample();
                        const uint epicormic_shootID = addEpicormicShoot(plantID, shoot->ID, epicormic_fraction.at(s), 1, 0, internode_radius, internode_length_max, 0.01, 0.01, 0, epicormic_shoot_label);

                        if (plant_instance.leaf_angle_tracking_enabled) {
                            plant_instance.leaf_angle_tracker.pending_cohort.emplace_back(int(epicormic_shootID), 0u);
                        }
                    }
                }
                if (carbon_model_enabled) {
                    if (output_object_data.find("carbohydrate_concentration") != output_object_data.end() && context_ptr->doesObjectExist(shoot->internode_tube_objID)) {
                        float shoot_volume = shoot->calculateShootInternodeVolume();
                        context_ptr->setObjectData(shoot->internode_tube_objID, "carbohydrate_concentration", shoot->total_carbohydrate_pool_molC / shoot_volume);
                    }
                }
            }

            // Cuts requested by this sub-step's phytomer callbacks were held while the loop above was iterating the shoots and their
            // phytomers. Nothing is iterating the plant structure now, so they take effect here, at the end of the time step. advanceTime()
            // is never entered from inside a callback (it is skipped there), and its only internal callers invoke it outside any loop
            // over shoots, so this point is safe whether or not an enclosing build operation is still open.
            flushDeferredPrunes();


            // Update Context geometry based on scheduling configuration
            // Every phytomer this sub-step was going to create has been created, so the leaves that emerged
            // can be given their targets and the ones still expanding can be turned a little further toward
            // theirs. Placed before the geometry flush below so that a leaf is moved before its shoot's nodes
            // are pushed to the Context, not after.
            updatePlantLeafAngleDistributionTracking(plantID);

            bool should_update_context = collision_detection_enabled && (geometry_update_counter >= geometry_update_frequency);

            // Force Context update if collision avoidance was applied and force_update_on_collision is enabled
            bool force_update = collision_avoidance_applied && force_update_on_collision;

            if (should_update_context || force_update) {
                shoot_tree->front()->updateShootNodes(true);
                // Note: geometry_update_counter reset moved outside plant loop
            } else {
                // Update plant structure but not Context geometry
                shoot_tree->front()->updateShootNodes(false);
            }

            // Reset collision avoidance flag for next timestep
            collision_avoidance_applied = false;

            // *** fruit-branch collision avoidance *** //
            // After the node update, so that the internode skeleton and the fruit positions are those of this time step.
            if (fruit_branch_collision_enabled) {
                resolveFruitBranchCollisions(plantID, dt_max_days);
            }

            // *** ground collision detection *** //
            if (ground_clipping_height != -99999) {
                pruneGroundCollisions(plantID);
            }

            // **** subtract maintenance carbon costs **** //
            if (carbon_model_enabled) {
                subtractShootMaintenanceCarbon(plantID, dt_max_days);
                subtractShootGrowthCarbon(plantID);
                checkCarbonPool_transferCarbon(plantID, dt_max_days);
                checkCarbonPool_adjustPhyllochron(plantID, dt_max_days);
                checkCarbonPool_abortOrgans(plantID, dt_max_days);
            }

            // Assign current volume as old volume for your next timestep
            for (auto &shoot: *shoot_tree) {
                // Pruned shoots are left in the shoot_tree as empty shells with a deleted internode tube
                // object. Skip them: they have no geometry to update and their internode_tube_objID is dangling.
                if (!context_ptr->doesObjectExist(shoot->internode_tube_objID)) {
                    continue;
                }
                float shoot_volume = plant_instances.at(plantID).shoot_tree.at(shoot->ID)->calculateShootInternodeVolume();
                // Find current volume for each shoot in the plant
                float volume_ratio = shoot->old_shoot_volume / shoot_volume;
                // A shoot has no internode tube object when internode geometry is not being built in the Context (e.g. after
                // disableInternodeContextBuild(), or when the internode has no length segments), in which case
                // internode_tube_objID is left at its sentinel value. Every other site that touches it guards the same way.
                if (context_ptr->doesObjectExist(shoot->internode_tube_objID)) {
                    context_ptr->setObjectData(shoot->internode_tube_objID, "volume_ratio", volume_ratio);
                    context_ptr->setObjectData(shoot->internode_tube_objID, "old_shoot_volume", shoot_volume);
                }
                shoot->old_shoot_volume = shoot_volume; // Set old volume to the current volume for the next timestep
            }

            // Update plant-level dynamic object data
            std::vector<uint> plant_primitives = getAllPlantObjectIDs(plantID);
            if (!plant_primitives.empty()) {
                if (output_object_data.at("plant_height")) {
                    context_ptr->setObjectData(plant_primitives, "plant_height", getPlantHeight(plantID));
                }
                if (output_object_data.at("phenology_stage")) {
                    context_ptr->setObjectData(plant_primitives, "phenology_stage", determinePhenologyStage(plantID));
                }
            }
        }

        // **** nitrogen model operations **** //
        // Only for the plants being advanced: the other plants have not aged, so they must not take up or move nitrogen
        if (nitrogen_model_enabled) {
            senesceLeafNitrogen(plantIDs, dt_max_days); // Senescing leaves → available pool
            exportShadedLeafNitrogen(plantIDs, dt_max_days); // Leaves above their light-dependent target → available pool (light-dependent leaf nitrogen only)
            accumulateLeafNitrogen(plantIDs, dt_max_days); // Available pool → expanding leaves, then mature leaves (rate-limited)
            removeFruitNitrogen(plantIDs); // Available pool → fruit growth; the remainder is recorded as unmet demand
            remobilizeNitrogen(plantIDs, dt_max_days); // Mature leaves → unmet demand of expanding leaves and fruit, then of younger mature leaves (first-order)
            updateNitrogenStressFactor(plantIDs); // Calculate and write stress factor to object data
        }

        // Reset geometry counter if updates occurred this timestep
        if (geometry_update_counter >= geometry_update_frequency) {
            geometry_update_counter = 0;
        } else {
            geometry_update_counter++;
        }

        // Update progress bar
        progress_bar.update();
    }

    // Adjust fruit positions to avoid solid obstacle collisions
    adjustFruitForObstacleCollision();

    // Drop the fruit-branch contact caches of fruit that no longer exist (harvested, dropped or pruned during this call)
    if (fruit_branch_collision_enabled) {
        pruneFruitContactCaches();
    }

    // Fallback collision detection: prune any objects that still intersect solid boundaries
    if (solid_obstacle_pruning_enabled) {
        pruneSolidBoundaryCollisions();
    }

    // When collision detection is disabled, update all plant geometry once at the end
    // This is more efficient than periodic updates and ensures correct visualization
    if (!collision_detection_enabled) {
        for (uint plantID: plantIDs) {
            if (plant_instances.find(plantID) != plant_instances.end()) {
                plant_instances.at(plantID).shoot_tree.front()->updateShootNodes(true);
            }
        }
    }

    // Update age object data once at the end for performance
    // This avoids updating age data every timestep (which would be ~100x more calls)
    if (output_object_data.at("age")) {
        for (uint plantID: plantIDs) {
            if (plant_instances.find(plantID) == plant_instances.end()) {
                continue;
            }

            auto shoot_tree = &plant_instances.at(plantID).shoot_tree;
            for (auto &shoot: *shoot_tree) {
                // Update internode age once per shoot (fixes redundancy noted in previous TODO)
                // All phytomers in a shoot share the same internode tube object
                if (shoot->build_context_geometry_internode && !shoot->phytomers.empty()) {
                    if (context_ptr->doesObjectExist(shoot->internode_tube_objID)) {
                        // Use the age of the youngest (last) phytomer as the shoot age
                        float shoot_age = shoot->phytomers.back()->age;
                        context_ptr->setObjectData(shoot->internode_tube_objID, "age", shoot_age);
                    }
                }

                // Update each phytomer's petiole, leaf, and floral bud age
                for (auto &phytomer: shoot->phytomers) {
                    if (phytomer->build_context_geometry_petiole) {
                        context_ptr->setObjectData(phytomer->getExistingPetioleObjIDs(), "age", phytomer->age);
                    }
                    context_ptr->setObjectData(phytomer->leaf_objIDs, "age", phytomer->age);
                    for (auto &petiole: phytomer->floral_buds) {
                        for (auto &fbud: petiole) {
                            if (fbud.state != BUD_DORMANT && fbud.state != BUD_ACTIVE && fbud.state != BUD_DEAD) {
                                context_ptr->setObjectData(fbud.inflorescence_objIDs, "age", fbud.age);
                                context_ptr->setObjectData(fbud.peduncle_objIDs, "age", fbud.age);
                            }
                        }
                    }
                }
            }
        }
    }

    // Ensure progress bar shows 100% completion
    progress_bar.finish();

    // The organs that appeared
    for (uint plantID: plantIDs) {
        assignDefaultOrganSpectra(plantID);
    }
}

void PlantArchitecture::adjustFruitForObstacleCollision() {
    invalidateOrganIndex();
    if (!solid_obstacle_avoidance_enabled || solid_obstacle_UUIDs.empty() || !solid_obstacle_fruit_adjustment_enabled) {
        return; // No obstacles to check or fruit adjustment disabled
    }

    if (collision_detection_ptr == nullptr) {
        return; // No collision detection available
    }

    // Debug counter to limit output
    int debug_failures_shown = 0;
    const int max_debug_failures = 0; // Disable debugging for performance

    // Initialize progress bar for processing plants
    helios::ProgressBar progress_bar(plant_instances.size(), 50, plant_instances.size() > 1 && printmessages, "Adjusting fruit collisions");
    if (progress_callback) {
        progress_bar.setCallback(progress_callback);
    }

    // Process each plant instance
    for (const auto &plant_instance: plant_instances) {
        uint plantID = plant_instance.first;

        // Get all fruit object IDs for this plant
        std::vector<uint> fruit_objIDs = getPlantFruitObjectIDs(plantID);

        if (fruit_objIDs.empty()) {
            continue; // No fruit to process
        }

        // Check each fruit for collision
        for (uint fruit_objID: fruit_objIDs) {
            // Get fruit primitives
            std::vector<uint> fruit_UUIDs = context_ptr->getObjectPrimitiveUUIDs(fruit_objID);

            if (fruit_UUIDs.empty()) {
                continue;
            }

            // Check if fruit collides with any solid obstacle
            std::vector<uint> collisions = collision_detection_ptr->findCollisions(fruit_UUIDs, {}, solid_obstacle_UUIDs, {}, false);

            if (!collisions.empty()) {
                // Fruit is colliding - need to rotate it up

                // Get fruit bounding box to estimate rotation needed
                vec3 bbox_min, bbox_max;
                context_ptr->getObjectBoundingBox(fruit_objID, bbox_min, bbox_max);

                // Find the fruit base position and peduncle info from the shoot tree
                vec3 fruit_base;
                vec3 peduncle_axis;
                const Phytomer *fruit_phytomer = nullptr;
                // The fruit's floral bud and its index there, whose recorded orientation the rotations below turn with it
                FloralBud *fruit_bud = nullptr;
                size_t fruit_index_in_bud = 0;
                uint fruit_petiole_index = 0;
                uint fruit_bud_index = 0;
                bool found_base = false;

                // Search through shoot tree to find this fruit's base position
                for (const auto &shoot: plant_instance.second.shoot_tree) {
                    for (const auto &phytomer: shoot->phytomers) {
                        uint petiole_idx = 0;
                        for (auto &petiole: phytomer->floral_buds) {
                            for (auto &fbud: petiole) {
                                // Check if this floral bud contains our fruit
                                for (size_t idx = 0; idx < fbud.inflorescence_objIDs.size(); idx++) {
                                    if (fbud.inflorescence_objIDs[idx] == fruit_objID && idx < fbud.inflorescence_bases.size()) {
                                        // Found it! Use the correct index to get the base position
                                        fruit_base = fbud.inflorescence_bases[idx];
                                        fruit_phytomer = phytomer.get();
                                        if (idx < fbud.inflorescence_rotation.size()) {
                                            fruit_bud = &fbud;
                                            fruit_index_in_bud = idx;
                                        }
                                        fruit_petiole_index = petiole_idx;
                                        fruit_bud_index = fbud.bud_index;

                                        // Get actual peduncle axis using stored vertices
                                        try {
                                            const uint2 storage_index = phytomer->getFloralBudStorageIndex(fbud);
                                            peduncle_axis = phytomer->getPeduncleAxisVector(1.0f, storage_index.x, storage_index.y);
                                        } catch (const std::exception &e) {
                                            // Fallback if peduncle vertices not available
                                            peduncle_axis = make_vec3(0, 0, 1);
                                        }

                                        found_base = true;
                                        break;
                                    }
                                }
                                if (found_base)
                                    break;
                            }
                            if (found_base)
                                break;
                            petiole_idx++;
                        }
                        if (found_base)
                            break;
                    }
                    if (found_base)
                        break;
                }

                if (!found_base) {
                    continue; // Couldn't find fruit base position
                }
                // A fruit placed from measurements stays where it was put (see setPeduncleFlowerGeometry())
                if (fruit_bud != nullptr && fruit_bud->inflorescence_rotation.at(fruit_index_in_bud).organ_placement == FloralPlacement::PRESCRIBED) {
                    continue;
                }

                // Calculate initial rotation estimate
                // Estimate fruit "radius" as distance from base to furthest point
                float fruit_radius = 0;
                fruit_radius = std::max(fruit_radius, (bbox_max - fruit_base).magnitude());
                fruit_radius = std::max(fruit_radius, (bbox_min - fruit_base).magnitude());
                fruit_radius = std::max(fruit_radius, (make_vec3(bbox_min.x, bbox_min.y, bbox_max.z) - fruit_base).magnitude());
                fruit_radius = std::max(fruit_radius, (make_vec3(bbox_min.x, bbox_max.y, bbox_min.z) - fruit_base).magnitude());
                fruit_radius = std::max(fruit_radius, (make_vec3(bbox_max.x, bbox_min.y, bbox_min.z) - fruit_base).magnitude());
                fruit_radius = std::max(fruit_radius, (make_vec3(bbox_min.x, bbox_max.y, bbox_max.z) - fruit_base).magnitude());
                fruit_radius = std::max(fruit_radius, (make_vec3(bbox_max.x, bbox_min.y, bbox_max.z) - fruit_base).magnitude());
                fruit_radius = std::max(fruit_radius, (make_vec3(bbox_max.x, bbox_max.y, bbox_min.z) - fruit_base).magnitude());

                // Calculate penetration depth more accurately
                // Use the lowest point of the fruit bounding box vs ground level (z=0)
                float penetration_depth = std::max(0.0f, -bbox_min.z);

                // Calculate initial rotation guess
                float initial_rotation = 0;
                if (fruit_radius > 0 && penetration_depth > 0) {
                    // Use arc sine to estimate rotation needed
                    float angle_estimate = std::asin(std::min(1.0f, penetration_depth / fruit_radius));
                    // Multiply by 1.5 to account for fruit shape complexity (less aggressive than before)
                    initial_rotation = std::min(deg2rad(35.0f), angle_estimate * 1.5f);
                } else {
                    // Default rotation for partially submerged cases
                    initial_rotation = deg2rad(10.0f);
                }

                // Ensure minimum rotation for any collision case
                initial_rotation = std::max(initial_rotation, deg2rad(8.0f)); // Slightly smaller minimum

                // Calculate the proper rotation axis based on peduncle orientation
                vec3 rotation_axis;

                // Ensure peduncle axis is normalized
                if (peduncle_axis.magnitude() < 1e-6f) {
                    // Fallback if peduncle axis is not available
                    peduncle_axis = make_vec3(0, 0, 1);
                } else {
                    peduncle_axis.normalize();
                }

                // Get vector from fruit base to fruit center
                vec3 bbox_center = 0.5f * (bbox_min + bbox_max);
                vec3 to_fruit_center = bbox_center - fruit_base;
                if (to_fruit_center.magnitude() > 1e-6f) {
                    to_fruit_center.normalize();
                } else {
                    // If fruit center is at base, use peduncle direction
                    to_fruit_center = peduncle_axis;
                }

                // Rotation axis is perpendicular to both peduncle axis and to_fruit_center
                // This gives us the pitch rotation axis used for the original fruit positioning
                rotation_axis = cross(peduncle_axis, to_fruit_center);
                if (rotation_axis.magnitude() < 1e-6f) {
                    // Peduncle and fruit are aligned, use perpendicular to peduncle
                    if (std::abs(peduncle_axis.z) < 0.9f) {
                        rotation_axis = cross(peduncle_axis, make_vec3(0, 0, 1));
                    } else {
                        rotation_axis = cross(peduncle_axis, make_vec3(1, 0, 0));
                    }
                }
                rotation_axis.normalize();

                // Iteratively rotate fruit until no collision
                float rotation_step = initial_rotation;
                float total_rotation = 0;
                // Net turn given to the fruit about rotation_axis, in the sense of Context::rotateObject()
                float net_rotation = 0;
                const float max_rotation = deg2rad(120.0f); // Allow more rotation
                const int max_iterations = 25; // More iterations

                // Debug info for this fruit (only show first few)
                bool debug_this_fruit = (debug_failures_shown < max_debug_failures);
                if (debug_this_fruit && printmessages) {
                    std::cout << "\n=== DEBUG: Fruit " << fruit_objID << " collision adjustment ===" << std::endl;
                    std::cout << "Fruit base: " << fruit_base << std::endl;
                    std::cout << "Fruit bbox: " << bbox_min << " to " << bbox_max << std::endl;
                    std::cout << "Fruit radius: " << fruit_radius << std::endl;
                    std::cout << "Penetration depth: " << penetration_depth << std::endl;
                    std::cout << "Peduncle axis: " << peduncle_axis << std::endl;
                    std::cout << "Rotation axis: " << rotation_axis << std::endl;
                    std::cout << "Initial rotation: " << rad2deg(initial_rotation) << " degrees" << std::endl;
                    std::cout << "Initial collisions: " << collisions.size() << std::endl;
                }

                for (int iter = 0; iter < max_iterations && total_rotation < max_rotation; iter++) {
                    // Apply rotation about fruit base
                    // Negative rotation to lift fruit up (opposite of gravity)
                    context_ptr->rotateObject(fruit_objID, -rotation_step, fruit_base, rotation_axis);
                    net_rotation -= rotation_step;
                    total_rotation += rotation_step;

                    // Check if still colliding
                    fruit_UUIDs = context_ptr->getObjectPrimitiveUUIDs(fruit_objID);
                    collisions = collision_detection_ptr->findCollisions(fruit_UUIDs, {}, solid_obstacle_UUIDs, {}, false);

                    if (debug_this_fruit && printmessages) {
                        std::cout << "Iter " << iter << ": rotated " << rad2deg(rotation_step) << " deg (total " << rad2deg(total_rotation) << "), collisions: " << collisions.size() << std::endl;
                    }

                    if (collisions.empty()) {
                        // No longer colliding - now try to fine-tune by rotating back down slightly
                        // to get as close to the ground as possible
                        float fine_tune_step = deg2rad(3.0f); // Slightly larger steps for efficiency
                        float fine_tune_attempts = 5;
                        float original_total = total_rotation;

                        if (debug_this_fruit && printmessages) {
                            std::cout << "Fine-tuning: trying to rotate back down from " << rad2deg(total_rotation) << " degrees" << std::endl;
                        }

                        for (int fine_iter = 0; fine_iter < fine_tune_attempts; fine_iter++) {
                            // Try rotating back towards ground (positive rotation)
                            context_ptr->rotateObject(fruit_objID, fine_tune_step, fruit_base, rotation_axis);
                            net_rotation += fine_tune_step;

                            // Check if still collision-free
                            fruit_UUIDs = context_ptr->getObjectPrimitiveUUIDs(fruit_objID);
                            std::vector<uint> test_collisions = collision_detection_ptr->findCollisions(fruit_UUIDs, {}, solid_obstacle_UUIDs, {}, false);

                            if (!test_collisions.empty()) {
                                // Collision detected - rotate back up and stop fine-tuning
                                context_ptr->rotateObject(fruit_objID, -fine_tune_step, fruit_base, rotation_axis);
                                net_rotation -= fine_tune_step;
                                break;
                            } else {
                                // Still collision-free, reduce total rotation count
                                total_rotation -= fine_tune_step;
                            }
                        }

                        break;
                    }

                    // Adaptive step size - reduce for fine tuning, but not too aggressively
                    if (iter > 8) {
                        rotation_step *= 0.7f; // Less aggressive reduction
                    }
                }

                if (fruit_bud != nullptr && net_rotation != 0.f) {
                    Phytomer::recordFloralOrganCollisionTurn(*fruit_bud, fruit_index_in_bud, rotation_axis, net_rotation);
                }

                if (!collisions.empty()) {
                    if (debug_this_fruit && printmessages) {
                        std::cout << "FAILED: Fruit " << fruit_objID << " still colliding after " << rad2deg(total_rotation) << " degrees rotation (" << max_iterations << " iterations)" << std::endl;

                        // Get final bounding box to see where it ended up
                        vec3 final_bbox_min, final_bbox_max;
                        context_ptr->getObjectBoundingBox(fruit_objID, final_bbox_min, final_bbox_max);
                        std::cout << "Final bbox: " << final_bbox_min << " to " << final_bbox_max << std::endl;
                        std::cout << "Lowest point: " << final_bbox_min.z << std::endl;

                        debug_failures_shown++;
                    }
                }
            }
        }

        // Update progress bar
        progress_bar.update();
    }

    // The rotations above are recorded in the floral buds only as each fruit's orientation and combined collision turn (see Phytomer::recordFloralOrganCollisionTurn()), not as fruit-branch tilts, so
    // any fruit-branch contact proxies describe poses the fruit no longer have. Dropped here, they are rebuilt from the meshes at the next check.
    fruit_contact_proxies.clear();

    // Ensure progress bar shows 100% completion
    progress_bar.finish();
}

void PlantArchitecture::pruneSolidBoundaryCollisions() {
    invalidateOrganIndex();
    if (!solid_obstacle_avoidance_enabled || solid_obstacle_UUIDs.empty()) {
        return; // No solid boundaries defined
    }

    if (collision_detection_ptr == nullptr) {
        return; // No collision detection available
    }

    if (printmessages) {
        std::cout << "Performing solid boundary collision detection..." << std::endl;
    }

    // The BVH should already be current from advanceTime() - we're called at the very end
    // Collect all plant primitives and do one batch collision detection call for efficiency
    std::vector<uint> all_plant_primitives;

    all_plant_primitives = getAllUUIDs();

    std::vector<uint> intersecting_primitives = collision_detection_ptr->findCollisions(solid_obstacle_UUIDs, {}, all_plant_primitives, {}, false);

    std::vector<uint> intersecting_objIDs = context_ptr->getUniquePrimitiveParentObjectIDs(intersecting_primitives);


    if (intersecting_primitives.empty()) {
        if (printmessages) {
            std::cout << "No collisions detected - this is unexpected given visible fruit penetration" << std::endl;
        }
        return; // No collisions detected
    }

    if (printmessages) {
        std::cout << "Intersecting primitives found: " << intersecting_primitives.size() << std::endl;
    }

    // Create lookup set for O(1) collision checking
    std::unordered_set<uint> collision_set(intersecting_objIDs.begin(), intersecting_objIDs.end());

    // Traverse plant topology and prune intersected organs and all downstream organs
    for (auto &[plantID, plant]: plant_instances) {
        for (uint shootID = 0; shootID < plant.shoot_tree.size(); shootID++) {
            auto &shoot = plant.shoot_tree.at(shootID);
            bool shoot_was_deleted = false;

            // Check if entire shoot's internode tube is colliding
            if (context_ptr->doesObjectExist(shoot->internode_tube_objID)) {
                if (collision_set.count(shoot->internode_tube_objID)) {
                    // Protect the entire main stem (rank 0 shoots)
                    if (shoot->rank != 0) {
                        // Delete the entire branch shoot
                        pruneBranch(plantID, shootID, 0); // Prune from the beginning of the shoot
                        shoot_was_deleted = true;
                    }
                }
            }

            // If the shoot was deleted due to internode collision, skip checking individual organs
            if (shoot_was_deleted) {
                continue;
            }

            for (uint node = 0; node < shoot->current_node_number; node++) {
                auto &phytomer = shoot->phytomers.at(node);

                // Check leaves for collision
                for (uint petiole = 0; petiole < phytomer->leaf_objIDs.size(); petiole++) {
                    for (uint leaflet = 0; leaflet < phytomer->leaf_objIDs.at(petiole).size(); leaflet++) {
                        uint leaf_objID = phytomer->leaf_objIDs.at(petiole).at(leaflet);
                        if (collision_set.count(leaf_objID)) {
                            phytomer->removeLeaf();
                            break; // removeLeaf() removes all leaflets on this petiole
                        }
                    }
                }

                // Check petiole objects for collision
                for (uint petiole_objID: phytomer->petiole_objIDs) {
                    if (collision_set.count(petiole_objID)) {
                        phytomer->removeLeaf();
                        break; // removeLeaf() removes petiole and all leaflets
                    }
                }

                // Check inflorescence for collision
                for (auto &petiole: phytomer->floral_buds) {
                    for (auto &fbud: petiole) {
                        // Check inflorescence objects
                        for (int p = fbud.inflorescence_objIDs.size() - 1; p >= 0; p--) {
                            uint objID = fbud.inflorescence_objIDs.at(p);
                            if (collision_set.count(objID)) {
                                context_ptr->deleteObject(objID);
                                fbud.inflorescence_objIDs.erase(fbud.inflorescence_objIDs.begin() + p);
                                fbud.inflorescence_bases.erase(fbud.inflorescence_bases.begin() + p);
                                // The per-fruit records run in parallel with the objects, so they go with them
                                if (p < int(fbud.inflorescence_rotation.size())) {
                                    fbud.inflorescence_rotation.erase(fbud.inflorescence_rotation.begin() + p);
                                }
                                if (p < int(fbud.inflorescence_base_scales.size())) {
                                    fbud.inflorescence_base_scales.erase(fbud.inflorescence_base_scales.begin() + p);
                                }
                            }
                        }
                        // Check peduncle objects
                        for (int p = fbud.peduncle_objIDs.size() - 1; p >= 0; p--) {
                            uint objID = fbud.peduncle_objIDs.at(p);
                            if (collision_set.count(objID)) {
                                // Delete all peduncle and inflorescence objects for this floral bud
                                context_ptr->deleteObject(fbud.peduncle_objIDs);
                                context_ptr->deleteObject(fbud.inflorescence_objIDs);
                                fbud.peduncle_objIDs.clear();
                                fbud.inflorescence_objIDs.clear();
                                fbud.inflorescence_bases.clear();
                                fbud.inflorescence_rotation.clear();
                                fbud.inflorescence_base_scales.clear();
                                break;
                            }
                        }
                    }
                }
            }

            if (shoot_was_deleted) {
                break; // This shoot was pruned, no need to check more nodes
            }
        }
    }

    if (printmessages) {
        std::cout << "Solid boundary collision pruning completed" << std::endl;
    }
}

std::vector<uint> Phytomer::getExistingPetioleObjIDs() const {
    std::vector<uint> objIDs;
    objIDs.reserve(petiole_objIDs.size());
    for (uint objID: petiole_objIDs) {
        if (context_ptr->doesObjectExist(objID)) {
            objIDs.push_back(objID);
        }
    }
    return objIDs;
}

uint makePetioleTube(uint radial_subdivisions, const std::vector<helios::vec3> &vertices, const std::vector<float> &radii, const std::vector<helios::RGBcolor> &colors, helios::Context *context_ptr) {
    uint Nverts = vertices.size();

    if (radii.size() != Nverts || colors.size() != Nverts) {
        helios_runtime_error("ERROR (makePetioleTube): Length of vertex vectors is not consistent.");
    }

    // A tube needs at least two nodes to have any extent.
    if (Nverts < 2) {
        return Phytomer::no_petiole_objID;
    }

    // Check if tube is too small to create geometry - check both radii and total length
    bool all_radii_too_small = true;
    for (float radius: radii) {
        if (radius >= MIN_TUBE_RADIUS_FOR_GEOMETRY) {
            all_radii_too_small = false;
            break;
        }
    }

    // Calculate total tube length
    float total_length = 0.0f;
    for (uint v = 0; v < Nverts - 1; v++) {
        total_length += (vertices.at(v + 1) - vertices.at(v)).magnitude();
    }

    if (all_radii_too_small || total_length < MIN_TUBE_LENGTH_FOR_GEOMETRY) {
        return Phytomer::no_petiole_objID;
    }

    // Drop nodes that coincide with their predecessor. Zero-length segments would produce
    // degenerate triangles, and addTubeObject does not skip them the way the previous
    // cone-by-cone construction did.
    std::vector<helios::vec3> tube_vertices;
    std::vector<float> tube_radii;
    std::vector<helios::RGBcolor> tube_colors;
    tube_vertices.reserve(Nverts);
    tube_radii.reserve(Nverts);
    tube_colors.reserve(Nverts);

    tube_vertices.push_back(vertices.front());
    tube_radii.push_back(std::max(radii.front(), MIN_TUBE_RADIUS_FOR_GEOMETRY));
    tube_colors.push_back(colors.front());

    for (uint v = 1; v < Nverts; v++) {
        if ((vertices.at(v) - tube_vertices.back()).magnitude() < 1e-6f) {
            continue;
        }
        tube_vertices.push_back(vertices.at(v));
        tube_radii.push_back(std::max(radii.at(v), MIN_TUBE_RADIUS_FOR_GEOMETRY));
        tube_colors.push_back(colors.at(v));
    }

    if (tube_vertices.size() < 2) {
        return Phytomer::no_petiole_objID;
    }

    return context_ptr->addTubeObject(radial_subdivisions, tube_vertices, tube_radii, tube_colors);
}

bool PlantArchitecture::detectGroundCollision(uint objID) {
    std::vector<uint> objIDs = {objID};
    return detectGroundCollision(objIDs);
}

bool PlantArchitecture::detectGroundCollision(const std::vector<uint> &objID) const {
    for (uint ID: objID) {
        if (context_ptr->doesObjectExist(ID)) {
            const std::vector<uint> &UUIDs = context_ptr->getObjectPrimitiveUUIDs(ID);
            for (uint UUID: UUIDs) {
                const std::vector<vec3> &vertices = context_ptr->getPrimitiveVertices(UUID);
                for (const vec3 &v: vertices) {
                    if (v.z < ground_clipping_height) {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

void PlantArchitecture::optionalOutputObjectData(const std::string &object_data_label) {
    // Convert label to lowercase for case-insensitive comparison
    std::string label_lower = object_data_label;
    std::transform(label_lower.begin(), label_lower.end(), label_lower.begin(), ::tolower);

    // Check if "all" was requested
    if (label_lower == "all") {
        // Enable all optional output object data
        for (auto &item: output_object_data) {
            item.second = true;
        }
        refreshLeafTextureStageOutput();
        return;
    }

    // Check if the label is valid
    if (output_object_data.find(object_data_label) == output_object_data.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::optionalOutputObjectData): Output object data of '" + object_data_label + "' is not a valid option.");
    }

    output_object_data.at(object_data_label) = true;
    if (object_data_label == "leaf_texture_stage") {
        refreshLeafTextureStageOutput();
    }
}

void PlantArchitecture::refreshLeafTextureStageOutput() {
    // Leaves that already exist were given a stage before the object data was enabled, so the stage is applied to them again
    for (const auto &[plantID, plant]: plant_instances) {
        updatePlantLeafTextureStages(plantID, true);
    }
}

void PlantArchitecture::optionalOutputObjectData(const std::vector<std::string> &object_data_labels) {
    for (const auto &label: object_data_labels) {
        // Call the single-string overload which handles "all" and error checking
        optionalOutputObjectData(label);
    }
}

void PlantArchitecture::enableSoftCollisionAvoidance(const std::vector<uint> &target_object_UUIDs, const std::vector<uint> &target_object_IDs, bool enable_petiole_collision, bool enable_fruit_collision) {
    // Clean up any existing collision detection instance
    if (collision_detection_ptr != nullptr && owns_collision_detection) {
        delete collision_detection_ptr;
        collision_detection_ptr = nullptr;
        owns_collision_detection = false;
    }

    // Create new CollisionDetection instance
    try {
        collision_detection_ptr = new CollisionDetection(context_ptr);
        // Inherit this instance's message setting. CollisionDetection enables messages in its own
        // constructor, so a plant with disableMessages() in effect would otherwise start printing
        // collision output the moment avoidance was switched on.
        if (printmessages) {
            collision_detection_ptr->enableMessages();
        } else {
            collision_detection_ptr->disableMessages();
        }
        owns_collision_detection = true;
        collision_detection_enabled = true;
        collision_target_UUIDs = target_object_UUIDs;
        collision_target_object_IDs = target_object_IDs;

        // Set organ-specific collision detection flags
        petiole_collision_detection_enabled = enable_petiole_collision;
        fruit_collision_detection_enabled = enable_fruit_collision;

        // Disable automatic BVH rebuilds - PlantArchitecture will control rebuilds manually
        collision_detection_ptr->disableAutomaticBVHRebuilds();

        // Enable per-tree BVH for linear scaling with multiple trees
        collision_detection_ptr->enableTreeBasedBVH(collision_cone_height); // Use collision cone height as isolation distance

        // Set static obstacles (non-plant geometry that affects all trees)
        std::vector<uint> static_obstacles;
        static_obstacles.insert(static_obstacles.end(), target_object_UUIDs.begin(), target_object_UUIDs.end());
        // setStaticObstacles() takes primitive UUIDs, so expand the target objects (skipping any deleted since)
        for (uint objID: target_object_IDs) {
            if (objID != 0 && context_ptr->doesObjectExist(objID)) {
                std::vector<uint> object_primitives = context_ptr->getObjectPrimitiveUUIDs(objID);
                static_obstacles.insert(static_obstacles.end(), object_primitives.begin(), object_primitives.end());
            }
        }

        // Build initial BVH cache to prevent warnings during early collision detection calls
        rebuildBVHForTimestep();

        // Also include solid obstacle avoidance primitives if enabled
        if (solid_obstacle_avoidance_enabled) {
            static_obstacles.insert(static_obstacles.end(), solid_obstacle_UUIDs.begin(), solid_obstacle_UUIDs.end());
        }

        collision_detection_ptr->setStaticObstacles(static_obstacles);

        // Register existing plants as separate trees for per-tree BVH
        // This allows each plant to have its own collision BVH for linear scaling
        std::vector<uint> plant_ids = getAllPlantIDs();
        for (uint plant_id: plant_ids) {
            std::vector<uint> plant_primitives = context_ptr->getObjectPrimitiveUUIDs(getPlantCollisionRelevantObjectIDs(plant_id));
            if (!plant_primitives.empty()) {
                collision_detection_ptr->registerTree(plant_id, plant_primitives);
            }
        }

        setGeometryUpdateScheduling(3, true); // Update every 3 timesteps, force on collision

    } catch (const std::exception &e) {
        helios_runtime_error("ERROR (PlantArchitecture::enableSoftCollisionAvoidance): Failed to create CollisionDetection instance: " + std::string(e.what()));
    }
}

void PlantArchitecture::disableCollisionDetection() {
    collision_detection_enabled = false;

    // Clean up owned CollisionDetection instance
    if (collision_detection_ptr != nullptr && owns_collision_detection) {
        delete collision_detection_ptr;
        owns_collision_detection = false;
    }

    collision_detection_ptr = nullptr;
    collision_target_UUIDs.clear();
    collision_target_object_IDs.clear();

    if (printmessages) {
        std::cout << "Collision detection disabled for plant growth and internal instance cleaned up" << std::endl;
    }
}

void PlantArchitecture::setSoftCollisionAvoidanceParameters(float view_half_angle_deg, float look_ahead_distance, int sample_count, float inertia_weight) {
    if (view_half_angle_deg <= 0.0f || view_half_angle_deg > 180.f) {
        helios_runtime_error("ERROR (PlantArchitecture::setSoftCollisionAvoidanceParameters): cone_half_angle_deg must be between 0 and 180 degrees.");
    }
    if (look_ahead_distance <= 0.0f) {
        helios_runtime_error("ERROR (PlantArchitecture::setSoftCollisionAvoidanceParameters): look_ahead_distance must be positive.");
    }
    if (sample_count <= 0) {
        helios_runtime_error("ERROR (PlantArchitecture::setSoftCollisionAvoidanceParameters): sample_count must be positive.");
    }
    if (inertia_weight < 0.0f || inertia_weight > 1.0f) {
        helios_runtime_error("ERROR (PlantArchitecture::setSoftCollisionAvoidanceParameters): inertia_weight must be between 0.0 and 1.0.");
    }

    collision_cone_half_angle_rad = deg2rad(view_half_angle_deg);
    collision_cone_height = look_ahead_distance;
    collision_sample_count = sample_count;
    collision_inertia_weight = inertia_weight;
}

void PlantArchitecture::setStaticObstacles(const std::vector<uint> &target_UUIDs) {
    if (collision_detection_ptr == nullptr) {
        helios_runtime_error("ERROR (PlantArchitecture::setStaticObstacles): Collision detection must be enabled before setting static obstacles.");
    }

    collision_detection_ptr->setStaticGeometry(target_UUIDs);

    if (printmessages) {
        std::cout << "Marked " << target_UUIDs.size() << " primitives as static obstacles for collision detection" << std::endl;
    }
}

CollisionDetection *PlantArchitecture::getCollisionDetection() const {
    return collision_detection_ptr;
}

void PlantArchitecture::setCollisionRelevantOrgans(bool include_internodes, bool include_leaves, bool include_petioles, bool include_flowers, bool include_fruit) {
    collision_include_internodes = include_internodes;
    collision_include_leaves = include_leaves;
    collision_include_petioles = include_petioles;
    collision_include_flowers = include_flowers;
    collision_include_fruit = include_fruit;

    // Clear BVH cache to force rebuild with new organ filtering
    clearBVHCache();

    if (printmessages) {
        std::cout << "Set collision-relevant organs: internodes=" << (include_internodes ? "yes" : "no") << ", leaves=" << (include_leaves ? "yes" : "no") << ", petioles=" << (include_petioles ? "yes" : "no")
                  << ", flowers=" << (include_flowers ? "yes" : "no") << ", fruit=" << (include_fruit ? "yes" : "no") << std::endl;
    }
}


void PlantArchitecture::enableSolidObstacleAvoidance(const std::vector<uint> &obstacle_UUIDs, float avoidance_distance, bool enable_fruit_adjustment, bool enable_obstacle_pruning) {
    if (!(avoidance_distance > 0.0f)) {
        helios_runtime_error("ERROR (PlantArchitecture::enableSolidObstacleAvoidance): avoidance_distance must be positive.");
    }
    solid_obstacle_avoidance_enabled = true;
    solid_obstacle_UUIDs = obstacle_UUIDs;
    solid_obstacle_avoidance_distance = avoidance_distance;
    solid_obstacle_fruit_adjustment_enabled = enable_fruit_adjustment;
    solid_obstacle_pruning_enabled = enable_obstacle_pruning;

    // Create CollisionDetection instance if needed for solid obstacle avoidance
    if (collision_detection_ptr == nullptr) {
        try {
            collision_detection_ptr = new CollisionDetection(context_ptr);
            // Inherit this instance's message setting -- see the note in enableSoftCollisionAvoidance().
            if (printmessages) {
                collision_detection_ptr->enableMessages();
            } else {
                collision_detection_ptr->disableMessages();
            }
            owns_collision_detection = true;
            collision_detection_enabled = true;

            // Disable automatic BVH rebuilds - PlantArchitecture will control rebuilds manually
            collision_detection_ptr->disableAutomaticBVHRebuilds();
            // Enable per-tree BVH for linear scaling with multiple trees
            collision_detection_ptr->enableTreeBasedBVH(collision_cone_height); // Use collision cone height as isolation distance

            // Build initial BVH cache to prevent warnings during early collision detection calls
            rebuildBVHForTimestep();
        } catch (std::exception &e) {
            helios_runtime_error("ERROR (PlantArchitecture::enableSolidObstacleAvoidance): Failed to create CollisionDetection instance: " + std::string(e.what()));
        }
    }

    // Update CollisionDetection static obstacles if per-tree BVH is enabled
    if (collision_detection_enabled && collision_detection_ptr != nullptr && collision_detection_ptr->isTreeBasedBVHEnabled()) {
        std::vector<uint> static_obstacles;
        static_obstacles.insert(static_obstacles.end(), collision_target_UUIDs.begin(), collision_target_UUIDs.end());
        // setStaticObstacles() takes primitive UUIDs, so expand the target objects (skipping any deleted since)
        for (uint objID: collision_target_object_IDs) {
            if (objID != 0 && context_ptr->doesObjectExist(objID)) {
                std::vector<uint> object_primitives = context_ptr->getObjectPrimitiveUUIDs(objID);
                static_obstacles.insert(static_obstacles.end(), object_primitives.begin(), object_primitives.end());
            }
        }
        static_obstacles.insert(static_obstacles.end(), solid_obstacle_UUIDs.begin(), solid_obstacle_UUIDs.end());

        collision_detection_ptr->setStaticObstacles(static_obstacles);
    }
}

void PlantArchitecture::clearBVHCache() const {
    bvh_cached_for_current_growth = false;
}


void PlantArchitecture::rebuildBVHForTimestep() {
    if (!collision_detection_enabled || collision_detection_ptr == nullptr) {
        return;
    }


    // All plant geometry, to tell it apart from the obstacles around it
    std::unordered_set<uint> plant_geometry;
    {
        const std::vector<uint> plant_UUIDs = getAllUUIDs();
        plant_geometry.reserve(plant_UUIDs.size());
        plant_geometry.insert(plant_UUIDs.begin(), plant_UUIDs.end());
    }

    // Determine target geometry for BVH
    std::vector<uint> target_geometry;

    // Always include solid obstacles if enabled
    if (solid_obstacle_avoidance_enabled && !solid_obstacle_UUIDs.empty()) {
        target_geometry.insert(target_geometry.end(), solid_obstacle_UUIDs.begin(), solid_obstacle_UUIDs.end());
    }

    if (!collision_target_UUIDs.empty()) {
        // Validate that all target UUIDs still exist
        std::vector<uint> valid_targets;
        for (uint uuid: collision_target_UUIDs) {
            if (context_ptr->doesPrimitiveExist(uuid)) {
                valid_targets.push_back(uuid);
            }
        }
        // Add valid collision targets to existing target_geometry (which may include solid obstacles)
        target_geometry.insert(target_geometry.end(), valid_targets.begin(), valid_targets.end());
    } else if (!collision_target_object_IDs.empty()) {
        // Add object primitives to existing target_geometry (which may include solid obstacles)
        for (uint objID: collision_target_object_IDs) {
            if (context_ptr->doesObjectExist(objID)) {
                std::vector<uint> obj_primitives = context_ptr->getObjectPrimitiveUUIDs(objID);
                target_geometry.insert(target_geometry.end(), obj_primitives.begin(), obj_primitives.end());
            }
        }
    } else {
        // Use filtered plant geometry based on organ settings + external obstacles
        // Preserve solid obstacles that were already added
        std::vector<uint> preserved_solid_obstacles = target_geometry;
        target_geometry.clear();

        // Add collision-relevant plant organs based on filtering settings (with safety checks)
        try {
            if (collision_include_internodes) {
                std::vector<uint> internode_uuids = getAllInternodeUUIDs();
                target_geometry.insert(target_geometry.end(), internode_uuids.begin(), internode_uuids.end());
            }
            if (collision_include_leaves) {
                std::vector<uint> leaf_uuids = getAllLeafUUIDs();
                target_geometry.insert(target_geometry.end(), leaf_uuids.begin(), leaf_uuids.end());
            }
            if (collision_include_petioles) {
                std::vector<uint> petiole_uuids = getAllPetioleUUIDs();
                target_geometry.insert(target_geometry.end(), petiole_uuids.begin(), petiole_uuids.end());
            }
            if (collision_include_flowers) {
                std::vector<uint> flower_uuids = getAllFlowerUUIDs();
                target_geometry.insert(target_geometry.end(), flower_uuids.begin(), flower_uuids.end());
            }
            if (collision_include_fruit) {
                std::vector<uint> fruit_uuids = getAllFruitUUIDs();
                target_geometry.insert(target_geometry.end(), fruit_uuids.begin(), fruit_uuids.end());
            }
        } catch (const std::exception &e) {
            if (printmessages) {
                std::cout << "Warning: Exception in organ filtering, falling back to all geometry: " << e.what() << std::endl;
            }
            target_geometry = context_ptr->getAllUUIDs();
        }

        // Re-add the preserved solid obstacles
        target_geometry.insert(target_geometry.end(), preserved_solid_obstacles.begin(), preserved_solid_obstacles.end());

        // Add any external obstacles from Context (non-plant geometry)
        for (uint uuid: context_ptr->getAllUUIDs()) {
            if (plant_geometry.find(uuid) == plant_geometry.end()) {
                target_geometry.push_back(uuid); // Add external obstacles
            }
        }
    }

    if (!target_geometry.empty()) {
        // Separate static obstacles from plant geometry for hierarchical BVH
        std::vector<uint> static_obstacles;
        for (uint uuid: target_geometry) {
            if (plant_geometry.find(uuid) == plant_geometry.end()) {
                static_obstacles.push_back(uuid); // Not plant geometry = static obstacle
            }
        }

        collision_detection_ptr->setStaticGeometry(static_obstacles);

        // Build BVH once per timestep
        collision_detection_ptr->updateBVH(target_geometry, true); // Force rebuild


        bvh_cached_for_current_growth = true;
    }
}

void PlantArchitecture::setGeometryUpdateScheduling(int update_frequency, bool force_update_on_collision) {
    if (update_frequency < 1) {
        helios_runtime_error("ERROR (PlantArchitecture::setGeometryUpdateScheduling): update_frequency must be at least 1.");
    }

    geometry_update_frequency = update_frequency;
    this->force_update_on_collision = force_update_on_collision;
    geometry_update_counter = 0; // Reset counter
}

// ----- Attraction Points Methods ----- //

void PlantArchitecture::enableAttractionPoints(const std::vector<helios::vec3> &attraction_points_input, float view_half_angle_deg, float look_ahead_distance, float attraction_weight_input) {
    if (view_half_angle_deg <= 0.0f || view_half_angle_deg > 180.f) {
        helios_runtime_error("ERROR (PlantArchitecture::enableAttractionPoints): view_half_angle_deg must be between 0 and 180 degrees.");
    }
    if (look_ahead_distance <= 0.0f) {
        helios_runtime_error("ERROR (PlantArchitecture::enableAttractionPoints): look_ahead_distance must be positive.");
    }
    if (attraction_weight_input < 0.0f || attraction_weight_input > 1.0f) {
        helios_runtime_error("ERROR (PlantArchitecture::enableAttractionPoints): attraction_weight must be between 0.0 and 1.0.");
    }

    // Set global attraction points for backward compatibility
    attraction_points_enabled = true;
    attraction_points = attraction_points_input;
    attraction_cone_half_angle_rad = deg2rad(view_half_angle_deg);
    attraction_cone_height = look_ahead_distance;
    attraction_weight = attraction_weight_input;

    // Also apply to all existing plants for backward compatibility
    for (auto &[plantID, plant]: plant_instances) {
        plant.attraction_points_enabled = true;
        plant.attraction_points = attraction_points_input;
        plant.attraction_cone_half_angle_rad = deg2rad(view_half_angle_deg);
        plant.attraction_cone_height = look_ahead_distance;
        plant.attraction_weight = attraction_weight_input;
    }
}

void PlantArchitecture::disableAttractionPoints() {
    // Disable global attraction points for backward compatibility
    attraction_points_enabled = false;
    attraction_points.clear();

    // Also disable for all existing plants for backward compatibility
    for (auto &[plantID, plant]: plant_instances) {
        plant.attraction_points_enabled = false;
        plant.attraction_points.clear();
    }
}

void PlantArchitecture::updateAttractionPoints(const std::vector<helios::vec3> &attraction_points_input) {
    if (!attraction_points_enabled) {
        helios_runtime_error("ERROR (PlantArchitecture::updateAttractionPoints): Attraction points must be enabled before updating positions.");
    }
    if (attraction_points_input.empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::updateAttractionPoints): attraction_points cannot be empty.");
    }

    // Update global attraction points for backward compatibility
    attraction_points = attraction_points_input;

    // Also update for all existing plants for backward compatibility
    for (auto &[plantID, plant]: plant_instances) {
        if (plant.attraction_points_enabled) {
            plant.attraction_points = attraction_points_input;
        }
    }
}

void PlantArchitecture::appendAttractionPoints(const std::vector<helios::vec3> &attraction_points_input) {
    if (!attraction_points_enabled) {
        helios_runtime_error("ERROR (PlantArchitecture::appendAttractionPoints): Attraction points must be enabled before updating positions.");
    }
    if (attraction_points_input.empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::appendAttractionPoints): attraction_points cannot be empty.");
    }

    // Append to global attraction points for backward compatibility
    attraction_points.insert(attraction_points.end(), attraction_points_input.begin(), attraction_points_input.end());

    // Also append for all existing plants for backward compatibility
    for (auto &[plantID, plant]: plant_instances) {
        if (plant.attraction_points_enabled) {
            plant.attraction_points.insert(plant.attraction_points.end(), attraction_points_input.begin(), attraction_points_input.end());
        }
    }
}

void PlantArchitecture::setAttractionParameters(float view_half_angle_deg, float look_ahead_distance, float attraction_weight_input, float obstacle_reduction_factor) {
    if (view_half_angle_deg <= 0.0f || view_half_angle_deg > 180.f) {
        helios_runtime_error("ERROR (PlantArchitecture::setAttractionParameters): view_half_angle_deg must be between 0 and 180 degrees.");
    }
    if (look_ahead_distance <= 0.0f) {
        helios_runtime_error("ERROR (PlantArchitecture::setAttractionParameters): look_ahead_distance must be positive.");
    }
    if (attraction_weight_input < 0.0f || attraction_weight_input > 1.0f) {
        helios_runtime_error("ERROR (PlantArchitecture::setAttractionParameters): attraction_weight must be between 0.0 and 1.0.");
    }
    if (obstacle_reduction_factor < 0.0f || obstacle_reduction_factor > 1.0f) {
        helios_runtime_error("ERROR (PlantArchitecture::setAttractionParameters): obstacle_reduction_factor must be between 0.0 and 1.0.");
    }

    // Update global attraction parameters for backward compatibility
    attraction_cone_half_angle_rad = deg2rad(view_half_angle_deg);
    attraction_cone_height = look_ahead_distance;
    attraction_weight = attraction_weight_input;
    attraction_obstacle_reduction_factor = obstacle_reduction_factor;

    // Also update for all existing plants for backward compatibility
    for (auto &[plantID, plant]: plant_instances) {
        if (plant.attraction_points_enabled) {
            plant.attraction_cone_half_angle_rad = deg2rad(view_half_angle_deg);
            plant.attraction_cone_height = look_ahead_distance;
            plant.attraction_weight = attraction_weight_input;
            plant.attraction_obstacle_reduction_factor = obstacle_reduction_factor;
        }
    }

    if (printmessages) {
        std::cout << "Updated attraction parameters: cone_angle=" << view_half_angle_deg << "°, look_ahead=" << look_ahead_distance << "m, weight=" << attraction_weight_input << ", obstacle_reduction=" << obstacle_reduction_factor << std::endl;
        if (!plant_instances.empty()) {
            std::cout << "Applied to " << plant_instances.size() << " existing plants with attraction points enabled" << std::endl;
        }
    }
}

// Plant-specific attraction point methods

void PlantArchitecture::enableAttractionPoints(uint plantID, const std::vector<helios::vec3> &attraction_points_input, float view_half_angle_deg, float look_ahead_distance, float attraction_weight_input) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::enableAttractionPoints): Plant with ID " + std::to_string(plantID) + " does not exist.");
    }

    if (view_half_angle_deg <= 0.0f || view_half_angle_deg > 180.f) {
        helios_runtime_error("ERROR (PlantArchitecture::enableAttractionPoints): view_half_angle_deg must be between 0 and 180 degrees.");
    }
    if (look_ahead_distance <= 0.0f) {
        helios_runtime_error("ERROR (PlantArchitecture::enableAttractionPoints): look_ahead_distance must be greater than 0.");
    }
    if (attraction_points_input.empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::enableAttractionPoints): attraction_points cannot be empty.");
    }

    auto &plant = plant_instances.at(plantID);
    plant.attraction_points_enabled = true;
    plant.attraction_points = attraction_points_input;
    plant.attraction_cone_half_angle_rad = deg2rad(view_half_angle_deg);
    plant.attraction_cone_height = look_ahead_distance;
    plant.attraction_weight = attraction_weight_input;

    if (printmessages) {
        std::cout << "Enabled attraction points for plant " << plantID << " with " << attraction_points_input.size() << " target positions" << std::endl;
        std::cout << "Plant " << plantID << " attraction parameters: cone_angle=" << view_half_angle_deg << "°, look_ahead=" << look_ahead_distance << "m, weight=" << attraction_weight_input << std::endl;
    }
}

void PlantArchitecture::disableAttractionPoints(uint plantID) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::disableAttractionPoints): Plant with ID " + std::to_string(plantID) + " does not exist.");
    }

    auto &plant = plant_instances.at(plantID);
    plant.attraction_points_enabled = false;
    plant.attraction_points.clear();

    if (printmessages) {
        std::cout << "Disabled attraction points for plant " << plantID << " - will use natural growth patterns" << std::endl;
    }
}

void PlantArchitecture::updateAttractionPoints(uint plantID, const std::vector<helios::vec3> &attraction_points_input) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::updateAttractionPoints): Plant with ID " + std::to_string(plantID) + " does not exist.");
    }

    auto &plant = plant_instances.at(plantID);
    if (!plant.attraction_points_enabled) {
        helios_runtime_error("ERROR (PlantArchitecture::updateAttractionPoints): Attraction points must be enabled for plant " + std::to_string(plantID) + " before updating positions.");
    }
    if (attraction_points_input.empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::updateAttractionPoints): attraction_points cannot be empty.");
    }

    plant.attraction_points = attraction_points_input;
}

void PlantArchitecture::appendAttractionPoints(uint plantID, const std::vector<helios::vec3> &attraction_points_input) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::appendAttractionPoints): Plant with ID " + std::to_string(plantID) + " does not exist.");
    }

    auto &plant = plant_instances.at(plantID);
    if (!plant.attraction_points_enabled) {
        helios_runtime_error("ERROR (PlantArchitecture::appendAttractionPoints): Attraction points must be enabled for plant " + std::to_string(plantID) + " before updating positions.");
    }
    if (attraction_points_input.empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::appendAttractionPoints): attraction_points cannot be empty.");
    }

    plant.attraction_points.insert(plant.attraction_points.end(), attraction_points_input.begin(), attraction_points_input.end());
}

void PlantArchitecture::setAttractionParameters(uint plantID, float view_half_angle_deg, float look_ahead_distance, float attraction_weight_input, float obstacle_reduction_factor) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::setAttractionParameters): Plant with ID " + std::to_string(plantID) + " does not exist.");
    }

    if (view_half_angle_deg <= 0.0f || view_half_angle_deg > 180.f) {
        helios_runtime_error("ERROR (PlantArchitecture::setAttractionParameters): view_half_angle_deg must be between 0 and 180 degrees.");
    }
    if (look_ahead_distance <= 0.0f) {
        helios_runtime_error("ERROR (PlantArchitecture::setAttractionParameters): look_ahead_distance must be greater than 0.");
    }
    if (obstacle_reduction_factor < 0.0f || obstacle_reduction_factor > 1.0f) {
        helios_runtime_error("ERROR (PlantArchitecture::setAttractionParameters): obstacle_reduction_factor must be between 0 and 1.");
    }

    auto &plant = plant_instances.at(plantID);
    plant.attraction_cone_half_angle_rad = deg2rad(view_half_angle_deg);
    plant.attraction_cone_height = look_ahead_distance;
    plant.attraction_weight = attraction_weight_input;
    plant.attraction_obstacle_reduction_factor = obstacle_reduction_factor;

    if (printmessages) {
        std::cout << "Updated attraction parameters for plant " << plantID << ": cone_angle=" << view_half_angle_deg << "°, look_ahead=" << look_ahead_distance << "m, weight=" << attraction_weight_input
                  << ", obstacle_reduction=" << obstacle_reduction_factor << std::endl;
    }
}

void PlantArchitecture::setPlantAttractionPoints(uint plantID, const std::vector<helios::vec3> &attraction_points_input, float view_half_angle_deg, float look_ahead_distance, float attraction_weight_input, float obstacle_reduction_factor) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantAttractionPoints): Plant with ID " + std::to_string(plantID) + " does not exist.");
    }

    if (view_half_angle_deg <= 0.0f || view_half_angle_deg > 180.f) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantAttractionPoints): view_half_angle_deg must be between 0 and 180 degrees.");
    }
    if (look_ahead_distance <= 0.0f) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantAttractionPoints): look_ahead_distance must be greater than 0.");
    }
    if (attraction_points_input.empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantAttractionPoints): attraction_points cannot be empty.");
    }
    if (obstacle_reduction_factor < 0.0f || obstacle_reduction_factor > 1.0f) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantAttractionPoints): obstacle_reduction_factor must be between 0 and 1.");
    }

    auto &plant = plant_instances.at(plantID);
    plant.attraction_points_enabled = true;
    plant.attraction_points = attraction_points_input;
    plant.attraction_cone_half_angle_rad = deg2rad(view_half_angle_deg);
    plant.attraction_cone_height = look_ahead_distance;
    plant.attraction_weight = attraction_weight_input;
    plant.attraction_obstacle_reduction_factor = obstacle_reduction_factor;
}

void PlantArchitecture::disableMessages() {
    printmessages = false;
    if (collision_detection_ptr != nullptr) {
        collision_detection_ptr->disableMessages();
    }
}

void PlantArchitecture::enableMessages() {
    printmessages = true;
    if (collision_detection_ptr != nullptr) {
        collision_detection_ptr->enableMessages();
    }
}
