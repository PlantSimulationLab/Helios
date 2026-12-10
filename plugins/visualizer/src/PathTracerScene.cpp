/** \file "PathTracerScene.cpp" Flat, device-ready description of the scene the path tracer renders.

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

#include "PathTracerScene.h"
#include "ContextVertexNormals.h"
#include "PathTracer.h"

using namespace helios;

namespace {
    //! Source of geometry generations, shared by every builder, so that a generation identifies one geometry whichever builder made it
    std::atomic<uint64_t> next_geometry_generation{1};

    std::string lowerCaseExtension(const std::string &file) {
        std::string extension = getFileExtension(file);
        std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char character) { return static_cast<char>(std::tolower(character)); });
        return extension;
    }

    //! Index of a value appended to a 32-bit-indexed array, or an error if the array outgrew 32-bit indices
    uint32_t checkedOffset(size_t value, const char *what) {
        if (value > size_t(UINT32_MAX)) {
            helios_runtime_error(std::string("ERROR (PathTracerSceneBuilder::build): The scene has more ") + what + " than 32-bit indices can address. Render fewer primitives at a time.");
        }
        return static_cast<uint32_t>(value);
    }

    //! The vertex normals of a triangle as the path tracer shades with them: unit vectors on the side of the facet normal
    /**
     * \param[in] given Normals of the three vertices as the Context gives them (any length; a mesh's may point to either side of a facet).
     * \param[in] facet_normal Unit normal of the triangle.
     * \param[in,out] unusable_count Raised by one for each normal that is zero or not finite, for which the facet normal stands in.
     * \return Unit normals at a cosine of at least PATH_TRACER_MINIMUM_VERTEX_NORMAL_COSINE to the facet normal.
     */
    std::array<vec3, 3> conditionedVertexNormals(const std::array<vec3, 3> &given, const vec3 &facet_normal, size_t &unusable_count) {
        std::array<vec3, 3> normals;
        std::array<bool, 3> usable{};
        vec3 sum = make_vec3(0, 0, 0);
        for (size_t corner = 0; corner < 3; corner++) {
            const float length = given[corner].magnitude();
            usable[corner] = std::isfinite(length) && length > 0.f;
            if (usable[corner]) {
                normals[corner] = given[corner] / length;
                sum = sum + normals[corner];
            } else {
                unusable_count++;
            }
        }
        // The triangle's normals are turned to the facet's side together, not one by one: a mesh wound against its normals is then
        // reversed as a whole, and a normal shared with a neighbour across a sharp fold is not thrown to the opposite direction
        const float side = (sum * facet_normal < 0.f) ? -1.f : 1.f;
        for (size_t corner = 0; corner < 3; corner++) {
            if (!usable[corner]) {
                normals[corner] = facet_normal;
                continue;
            }
            vec3 normal = side * normals[corner];
            const float cosine = normal * facet_normal;
            if (cosine < PATH_TRACER_MINIMUM_VERTEX_NORMAL_COSINE) {
                // One still at or past a right angle to the facet is turned toward the facet normal, in the plane of the two, as far as the least cosine
                const vec3 along_facet = normal - cosine * facet_normal;
                const float along_length = along_facet.magnitude();
                if (along_length > 0.f) {
                    normal = PATH_TRACER_MINIMUM_VERTEX_NORMAL_COSINE * facet_normal + (std::sqrt(1.f - PATH_TRACER_MINIMUM_VERTEX_NORMAL_COSINE * PATH_TRACER_MINIMUM_VERTEX_NORMAL_COSINE) / along_length) * along_facet;
                } else {
                    normal = facet_normal; // exactly opposite the facet normal
                }
            }
            normals[corner] = normal;
        }
        return normals;
    }
} // namespace

PathTracerMaterial helios::pathTracerMaterialOf(const PathTracerSceneMaterial &material) {
    PathTracerMaterial result;
    result.roughness = material.roughness;
    result.specular = material.specular;
    result.transmission = material.transmission;
    result.transmission_color_set = material.transmission_color_set != 0;
    result.transmission_color = make_vec3(material.transmission_color[0], material.transmission_color[1], material.transmission_color[2]);
    return result;
}

PathTracerSceneBuilder::PathTracerSceneBuilder(Context *context_ptr) : context(context_ptr) {
    if (context == nullptr) {
        helios_runtime_error("ERROR (PathTracerSceneBuilder): The Context pointer is null.");
    }
}

int PathTracerSceneBuilder::textureIndex(const std::string &texture_file, PathTracerSceneData &scene, std::map<std::string, int> &index_of_file) {
    const auto listed = index_of_file.find(texture_file);
    if (listed != index_of_file.end()) {
        return listed->second;
    }
    auto decoded = decoded_textures.find(texture_file);
    if (decoded == decoded_textures.end()) {
        auto texture = std::make_shared<PathTracerSceneTexture>();
        const std::string extension = lowerCaseExtension(texture_file);
        if (extension == ".png") {
            std::vector<RGBAcolor> pixels;
            readPNG(texture_file, texture->width, texture->height, pixels);
            texture->texels.resize(pixels.size());
            for (size_t i = 0; i < pixels.size(); i++) {
                texture->texels[i] = make_RGBcolor(srgbToLinear(pixels[i].r), srgbToLinear(pixels[i].g), srgbToLinear(pixels[i].b));
            }
        } else if (extension == ".jpg" || extension == ".jpeg") {
            std::vector<RGBcolor> pixels;
            readJPEG(texture_file, texture->width, texture->height, pixels);
            texture->texels.resize(pixels.size());
            for (size_t i = 0; i < pixels.size(); i++) {
                texture->texels[i] = make_RGBcolor(srgbToLinear(pixels[i].r), srgbToLinear(pixels[i].g), srgbToLinear(pixels[i].b));
            }
        } else {
            helios_runtime_error("ERROR (PathTracer::loadTexture): Texture file '" + texture_file + "' is not a PNG or JPEG image.");
        }
        if (texture->width == 0 || texture->height == 0 || texture->texels.size() != size_t(texture->width) * texture->height) {
            helios_runtime_error("ERROR (PathTracer::loadTexture): Texture file '" + texture_file + "' holds no image data.");
        }
        decoded = decoded_textures.emplace(texture_file, std::move(texture)).first;
    }
    scene.textures.push_back(decoded->second);
    const int index = static_cast<int>(scene.textures.size()) - 1;
    index_of_file[texture_file] = index;
    return index;
}

int PathTracerSceneBuilder::maskIndex(uint UUID, PathTracerSceneData &scene, std::map<std::string, int> &index_of_file) {
    const std::string texture_file = context->getPrimitiveTextureFile(UUID);
    const auto listed = index_of_file.find(texture_file);
    if (listed != index_of_file.end()) {
        return listed->second;
    }
    auto packed = packed_masks.find(texture_file);
    if (packed == packed_masks.end()) {
        // The Context's transparency data, which the collision detection plug-in cuts primitives with, row 0 at the top of the image
        const std::vector<std::vector<bool>> *transparency = context->getPrimitiveTextureTransparencyData(UUID);
        const int2 size = context->getPrimitiveTextureSize(UUID);
        if (transparency == nullptr || size.x <= 0 || size.y <= 0) {
            helios_runtime_error("ERROR (PathTracer::setScene): The transparency mask of texture '" + texture_file + "' of primitive " + std::to_string(UUID) + " holds no data.");
        }
        auto mask = std::make_shared<PathTracerSceneMask>();
        mask->width = uint(size.x);
        mask->height = uint(size.y);
        mask->bits.assign((size_t(mask->width) * mask->height + 31) / 32, 0u);
        for (uint row = 0; row < mask->height; row++) {
            for (uint column = 0; column < mask->width; column++) {
                const bool opaque = row < transparency->size() && column < (*transparency)[row].size() && (*transparency)[row][column];
                if (opaque) {
                    const size_t bit = size_t(row) * mask->width + column;
                    mask->bits[bit / 32] |= 1u << (bit % 32);
                }
            }
        }
        packed = packed_masks.emplace(texture_file, std::move(mask)).first;
    }
    scene.masks.push_back(packed->second);
    const int index = static_cast<int>(scene.masks.size()) - 1;
    index_of_file[texture_file] = index;
    return index;
}

void helios::validatePathTracerSceneData(const PathTracerSceneData &data, const std::string &caller) {
    for (const PathTracerSceneRecord &record: data.records) {
        const bool vertices_ok = size_t(record.vertex_offset) + record.vertex_count <= data.vertices.size() / 3;
        const bool uvs_ok = size_t(record.uv_offset) + record.uv_count <= data.uvs.size() / 2;
        const bool material_ok = record.material < data.materials.size();
        const bool texture_ok = record.color_texture < 0 || size_t(record.color_texture) < data.textures.size();
        const bool normal_map_ok = record.normal_map < 0 || size_t(record.normal_map) < data.normal_maps.size();
        const bool mask_ok = record.mask < 0 || size_t(record.mask) < data.masks.size();
        const bool vertex_normals_ok = record.vertex_normal_offset < 0 || (record.type == uint32_t(PRIMITIVE_TYPE_TRIANGLE) && size_t(record.vertex_normal_offset) + 3 <= data.vertex_normals.size() / 3);
        if (!vertices_ok || !uvs_ok || !material_ok || !texture_ok || !normal_map_ok || !mask_ok || !vertex_normals_ok) {
            helios_runtime_error("ERROR (" + caller + "): The record of primitive " + std::to_string(record.UUID) + " refers outside the scene data's arrays. Build scene data with PathTracerSceneBuilder.");
        }
    }
}

PathTracerSceneData PathTracerSceneBuilder::build(const std::vector<PathTracerPrimitive> &primitives) {
    PathTracerSceneData scene;
    scene.records.reserve(primitives.size());
    std::vector<uint8_t> listed;
    std::vector<uint> scene_UUIDs;
    scene_UUIDs.reserve(primitives.size());
    std::map<std::string, int> texture_of_file;
    std::map<std::string, int> mask_of_file;
    std::map<const NormalMapTexels *, int> index_of_normal_map;
    std::map<std::array<uint32_t, 8>, uint32_t> index_of_material;
    // Triangles to shade smoothly, by the parent object that supplies their vertex normals: the index of each one's record and its UUID.
    // The triangles of an object usually follow one another, so the object's entry is looked up only when the parent changes.
    struct SmoothTriangles {
        std::vector<size_t> records;
        std::vector<uint> UUIDs;
    };
    std::map<uint, SmoothTriangles> smooth_triangles_of_object;
    bool parent_known = false;
    uint known_parent_ObjID = 0;
    SmoothTriangles *known_parent_triangles = nullptr;
    size_t smooth_triangle_count = 0;

    // The primitives are taken in the order of their UUIDs, whatever the order of the list, which need not be the same from one run of a
    // program to the next (the Visualizer lists its primitives in the order of a hash table). The records, the tables that their first
    // users fill, and so the acceleration structure a backend builds from them are then the same for the same primitives: a ray that
    // meets two surfaces at one distance is given to whichever a backend comes to first, which must not depend on the list.
    std::vector<size_t> listing_order(primitives.size());
    for (size_t index = 0; index < listing_order.size(); index++) {
        listing_order[index] = index;
    }
    std::sort(listing_order.begin(), listing_order.end(), [&](size_t a, size_t b) { return primitives[a].UUID < primitives[b].UUID; });

    for (const size_t listed_index: listing_order) {
        const PathTracerPrimitive &primitive = primitives[listed_index];
        const uint UUID = primitive.UUID;
        if (!context->doesPrimitiveExist(UUID)) {
            helios_runtime_error("ERROR (PathTracer::setScene): Primitive " + std::to_string(UUID) + " does not exist in the Context.");
        }
        if (UUID >= listed.size()) {
            listed.resize(size_t(UUID) + 1, 0);
        }
        if (listed[UUID] != 0) {
            helios_runtime_error("ERROR (PathTracer::setScene): Primitive " + std::to_string(UUID) + " is listed more than once. List each primitive once with its appearance.");
        }
        listed[UUID] = 1;

        PathTracerSceneRecord record;
        record.UUID = UUID;
        const PrimitiveType type = context->getPrimitiveType(UUID);
        record.type = static_cast<uint32_t>(type);
        const std::vector<vec3> vertices = context->getPrimitiveVertices(UUID);
        record.vertex_offset = checkedOffset(scene.vertices.size() / 3, "vertices");
        record.vertex_count = static_cast<uint32_t>(vertices.size());
        for (const vec3 &vertex: vertices) {
            scene.vertices.insert(scene.vertices.end(), {vertex.x, vertex.y, vertex.z});
        }
        record.color[0] = srgbToLinear(primitive.color.r);
        record.color[1] = srgbToLinear(primitive.color.g);
        record.color[2] = srgbToLinear(primitive.color.b);

        const PathTracerMaterial &material = primitive.material;
        for (const float value: {material.roughness, material.specular, material.transmission, material.transmission_color.x, material.transmission_color.y, material.transmission_color.z}) {
            if (!(value >= 0.f && value <= 1.f)) {
                helios_runtime_error("ERROR (PathTracer::setScene): The material of primitive " + std::to_string(UUID) + " has a roughness, specular, transmission or transmission color component of " + std::to_string(value) +
                                     "; each must lie between 0 and 1.");
            }
        }
        if (type == PRIMITIVE_TYPE_VOXEL && material.transmission > 0.f) {
            helios_runtime_error("ERROR (PathTracer::setScene): Primitive " + std::to_string(UUID) + " is a voxel with transmission above 0. Transmission is through thin sheets (patches and triangles); a voxel is a closed box.");
        }
        PathTracerSceneMaterial scene_material;
        scene_material.roughness = material.roughness;
        scene_material.specular = material.specular;
        scene_material.transmission = material.transmission;
        scene_material.transmission_color_set = material.transmission_color_set ? 1u : 0u;
        scene_material.transmission_color[0] = material.transmission_color.x;
        scene_material.transmission_color[1] = material.transmission_color.y;
        scene_material.transmission_color[2] = material.transmission_color.z;
        std::array<uint32_t, 8> material_key{};
        std::memcpy(material_key.data(), &scene_material, sizeof(scene_material));
        auto found_material = index_of_material.find(material_key);
        if (found_material == index_of_material.end()) {
            found_material = index_of_material.emplace(material_key, static_cast<uint32_t>(scene.materials.size())).first;
            scene.materials.push_back(scene_material);
        }
        record.material = found_material->second;

        std::shared_ptr<const NormalMapTexels> normal_map;
        if (primitive.use_normal_map) {
            normal_map = context->getMaterialNormalMapTexels(context->getPrimitiveMaterialID(UUID));
        }
        if (normal_map != nullptr && type == PRIMITIVE_TYPE_VOXEL) {
            helios_runtime_error("ERROR (PathTracer::setScene): Primitive " + std::to_string(UUID) + " is a voxel with a normal map, which the path tracer does not support. Clear the voxel's normal map.");
        }
        // A texture's transparency mask cuts the primitive's shape whether or not the texture colors it (voxels are not cut, as in the
        // collision detection plug-in)
        const bool has_mask = type != PRIMITIVE_TYPE_VOXEL && context->primitiveTextureHasTransparencyChannel(UUID);
        std::vector<vec2> uvs;
        if (primitive.use_texture_color || normal_map != nullptr || has_mask) {
            const std::string what = primitive.use_texture_color ? "to be colored by its texture" : (normal_map != nullptr ? "normal mapped" : "cut out by its texture's transparency");
            if (primitive.use_texture_color && context->getPrimitiveColorTextureFile(UUID).empty()) {
                helios_runtime_error("ERROR (PathTracer::setScene): Primitive " + std::to_string(UUID) + " is to be colored by its texture, but it has none. Set use_texture_color to false for it.");
            }
            if (type == PRIMITIVE_TYPE_VOXEL) {
                helios_runtime_error("ERROR (PathTracer::setScene): Primitive " + std::to_string(UUID) + " is a voxel colored by a texture, which the path tracer does not support yet. Set use_texture_color to false for it.");
            }
            uvs = context->getPrimitiveTextureUV(UUID);
            if (uvs.empty() && type == PRIMITIVE_TYPE_PATCH) {
                // A patch without (u,v) coordinates maps the whole image, as the Visualizer and the transparency test draw it
                uvs = {make_vec2(0, 0), make_vec2(1, 0), make_vec2(1, 1), make_vec2(0, 1)};
            }
            const size_t expected_uv_count = (type == PRIMITIVE_TYPE_PATCH) ? 4 : 3;
            if (uvs.size() != expected_uv_count) {
                helios_runtime_error("ERROR (PathTracer::setScene): Primitive " + std::to_string(UUID) + " is " + what + " but has " + std::to_string(uvs.size()) + " texture (u,v) coordinates instead of " + std::to_string(expected_uv_count) + ".");
            }
            record.uv_offset = checkedOffset(scene.uvs.size() / 2, "texture coordinates");
            record.uv_count = static_cast<uint32_t>(uvs.size());
            for (const vec2 &uv: uvs) {
                scene.uvs.insert(scene.uvs.end(), {uv.x, uv.y});
            }
            if (primitive.use_texture_color) {
                record.color_texture = textureIndex(context->getPrimitiveColorTextureFile(UUID), scene, texture_of_file);
            }
            if (has_mask) {
                record.mask = maskIndex(UUID, scene, mask_of_file);
            }
        }
        if (normal_map != nullptr) {
            auto found = index_of_normal_map.find(normal_map.get());
            if (found == index_of_normal_map.end()) {
                found = index_of_normal_map.emplace(normal_map.get(), static_cast<int>(scene.normal_maps.size())).first;
                scene.normal_maps.push_back(normal_map);
            }
            record.normal_map = found->second;
        }

        if (type == PRIMITIVE_TYPE_PATCH || type == PRIMITIVE_TYPE_TRIANGLE) {
            // The orientation of the Context and of the radiation model: cross(v1 - v0, v3 - v0) for a patch (BL, BR, TR, TL), cross(v1 - v0, v2 - v0) for a triangle
            const std::vector<vec3> &v = vertices;
            const vec3 normal = cross(v[1] - v[0], (type == PRIMITIVE_TYPE_PATCH ? v[3] : v[2]) - v[0]);
            const float length = normal.magnitude();
            const vec3 facet_normal = (length > 0.f) ? normal / length : make_vec3(0, 0, 1);
            record.facet_normal[0] = facet_normal.x;
            record.facet_normal[1] = facet_normal.y;
            record.facet_normal[2] = facet_normal.z;
            if (type == PRIMITIVE_TYPE_TRIANGLE && primitive.use_smooth_normals && length > 0.f) {
                // The same triangles as the Visualizer's OpenGL view shades smoothly (Visualizer::buildContextGeometry()). A triangle
                // without area is never hit, and has no facet normal to tell its vertex normals' side by.
                const uint parent_ObjID = context->getPrimitiveParentObjectID(UUID);
                if (!parent_known || parent_ObjID != known_parent_ObjID) {
                    parent_known = true;
                    known_parent_ObjID = parent_ObjID;
                    const auto found = smooth_triangles_of_object.find(parent_ObjID);
                    if (found != smooth_triangles_of_object.end()) {
                        known_parent_triangles = &found->second;
                    } else {
                        known_parent_triangles = contextObjectSuppliesVertexNormals(context, parent_ObjID) ? &smooth_triangles_of_object[parent_ObjID] : nullptr;
                    }
                }
                if (known_parent_triangles != nullptr) {
                    // The triangle's place among the vertex normals, which are stored in the order of the records
                    if (3 * (smooth_triangle_count + 1) > size_t(INT32_MAX)) {
                        helios_runtime_error("ERROR (PathTracerSceneBuilder::build): The scene has more vertex normals than a signed 32-bit index can address. Render fewer primitives at a time, or disable smooth shading.");
                    }
                    record.vertex_normal_offset = static_cast<int32_t>(3 * smooth_triangle_count);
                    smooth_triangle_count++;
                    known_parent_triangles->records.push_back(scene.records.size());
                    known_parent_triangles->UUIDs.push_back(UUID);
                }
            }
            if (normal_map != nullptr) {
                // The tangent frame of the Visualizer's OpenGL view and the radiation model (any three corners of a patch give the same affine frame)
                vec3 dPdu, dPdv;
                record.has_tangent_frame = computeTangentFrame(v[0], v[1], v[2], uvs[0], uvs[1], uvs[2], dPdu, dPdv) ? 1u : 0u;
                record.dPdu[0] = dPdu.x;
                record.dPdu[1] = dPdu.y;
                record.dPdu[2] = dPdu.z;
                record.dPdv[0] = dPdv.x;
                record.dPdv[1] = dPdv.y;
                record.dPdv[2] = dPdv.z;
            }
        }

        scene.records.push_back(record);
        scene_UUIDs.push_back(UUID);
    }
    checkedOffset(scene.records.size(), "primitives");

    // The geometry generation changes when the primitives listed differ from the previous build's or one of them changed in the Context
    // since; appearance alone (colors, materials, textures) is in the records and needs no rebuild of an acceleration structure
    const uint64_t previous_mark = context_modification_mark;
    const std::vector<uint> modified_UUIDs = context->getModifiedUUIDs(context_modification_mark);
    std::sort(scene_UUIDs.begin(), scene_UUIDs.end());
    bool changed = !built || scene_UUIDs != previous_UUIDs;
    for (size_t i = 0; i < modified_UUIDs.size() && !changed; i++) {
        changed = std::binary_search(scene_UUIDs.begin(), scene_UUIDs.end(), modified_UUIDs[i]);
    }
    if (!changed) {
        // A deleted scene primitive could not have been listed again, so this only guards a UUID reused after deletion
        const std::vector<uint> deleted_UUIDs = context->getDeletedUUIDs(previous_mark);
        for (size_t i = 0; i < deleted_UUIDs.size() && !changed; i++) {
            changed = std::binary_search(scene_UUIDs.begin(), scene_UUIDs.end(), deleted_UUIDs[i]);
        }
    }
    if (changed) {
        generation = next_geometry_generation.fetch_add(1);
        previous_UUIDs = std::move(scene_UUIDs);
        analytic_vertex_normals.clear();
    }
    built = true;
    scene.geometry_generation = generation;

    // Vertex normals are fetched once per parent object (what is costly about them is per object) and written to each triangle's place,
    // so that the scene data does not depend on the order the objects are taken in. A mesh's normals are read from the Context at every
    // build, since they can be set or computed anew without the geometry changing; those of a sphere, tube or cone follow from its
    // geometry and cost the most to evaluate, so they are kept from one build to the next while the geometry is unchanged.
    scene.vertex_normals.assign(9 * smooth_triangle_count, 0.f);
    std::vector<vec3> mesh_normals;
    std::vector<uint8_t> mesh_supplied;
    size_t first_unusable_record = scene.records.size();
    bool any_not_supplied = false;
    for (const auto &[parent_ObjID, object_triangles]: smooth_triangles_of_object) {
        const std::vector<vec3> *object_normals = &mesh_normals;
        const std::vector<uint8_t> *supplied = &mesh_supplied;
        if (context->getObjectType(parent_ObjID) == OBJECT_TYPE_POLYMESH) {
            contextObjectVertexNormals(context, parent_ObjID, object_triangles.UUIDs, mesh_normals, mesh_supplied);
        } else {
            ObjectVertexNormals &kept = analytic_vertex_normals[parent_ObjID];
            if (kept.UUIDs != object_triangles.UUIDs) {
                contextObjectVertexNormals(context, parent_ObjID, object_triangles.UUIDs, kept.normals, kept.supplied);
                kept.UUIDs = object_triangles.UUIDs;
            }
            object_normals = &kept.normals;
            supplied = &kept.supplied;
        }
        for (size_t k = 0; k < object_triangles.UUIDs.size(); k++) {
            PathTracerSceneRecord &record = scene.records[object_triangles.records[k]];
            if ((*supplied)[k] == 0) {
                record.vertex_normal_offset = -1;
                any_not_supplied = true;
                continue;
            }
            const vec3 facet_normal = make_vec3(record.facet_normal[0], record.facet_normal[1], record.facet_normal[2]);
            const size_t unusable_before = scene.unusable_vertex_normal_count;
            const std::array<vec3, 3> normals = conditionedVertexNormals({(*object_normals)[3 * k], (*object_normals)[3 * k + 1], (*object_normals)[3 * k + 2]}, facet_normal, scene.unusable_vertex_normal_count);
            if (scene.unusable_vertex_normal_count > unusable_before) {
                first_unusable_record = std::min(first_unusable_record, object_triangles.records[k]);
            }
            float *stored = &scene.vertex_normals[3 * size_t(record.vertex_normal_offset)];
            for (size_t corner = 0; corner < 3; corner++) {
                stored[3 * corner] = normals[corner].x;
                stored[3 * corner + 1] = normals[corner].y;
                stored[3 * corner + 2] = normals[corner].z;
            }
        }
    }
    if (scene.unusable_vertex_normal_count > 0) {
        scene.first_unusable_vertex_normal_UUID = scene.records[first_unusable_record].UUID;
    }
    if (any_not_supplied) {
        // Rare (an object with a degenerate transformation): close the places left empty, keeping the order of the records
        size_t kept_count = 0;
        for (PathTracerSceneRecord &record: scene.records) {
            if (record.vertex_normal_offset < 0) {
                continue;
            }
            if (size_t(record.vertex_normal_offset) != 3 * kept_count) {
                std::memmove(&scene.vertex_normals[9 * kept_count], &scene.vertex_normals[3 * size_t(record.vertex_normal_offset)], 9 * sizeof(float));
                record.vertex_normal_offset = static_cast<int32_t>(3 * kept_count);
            }
            kept_count++;
        }
        scene.vertex_normals.resize(9 * kept_count);
    }
    return scene;
}
