/** \file "GeometryHandler.cpp"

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

#include "GeometryHandler.h"

void GeometryHandler::allocateBufferSize(size_t primitive_count, VisualizerGeometryType geometry_type) {

    char vertex_count = getVertexCount(geometry_type);

    face_index_data[geometry_type].reserve(face_index_data[geometry_type].size() + primitive_count);
    vertex_data[geometry_type].reserve(vertex_data[geometry_type].size() + primitive_count * vertex_count * 3);
    normal_data[geometry_type].reserve(normal_data[geometry_type].size() + primitive_count * vertex_count * 3);
    vertex_normal_data[geometry_type].reserve(vertex_normal_data[geometry_type].size() + primitive_count * vertex_count * 3);
    color_data[geometry_type].reserve(color_data[geometry_type].size() + primitive_count * 4);
    uv_data[geometry_type].reserve(uv_data[geometry_type].size() + primitive_count * vertex_count * 2);
    texture_flag_data[geometry_type].reserve(texture_flag_data[geometry_type].size() + primitive_count);
    material_index_data[geometry_type].reserve(material_index_data[geometry_type].size() + primitive_count);
    texture_ID_data[geometry_type].reserve(texture_ID_data[geometry_type].size() + primitive_count);
    coordinate_flag_data[geometry_type].reserve(coordinate_flag_data[geometry_type].size() + primitive_count);
    delete_flag_data[geometry_type].reserve(delete_flag_data[geometry_type].size() + primitive_count);
    context_geometry_flag_data[geometry_type].reserve(context_geometry_flag_data[geometry_type].size() + primitive_count);
    sky_geometry_flag_data[geometry_type].reserve(sky_geometry_flag_data[geometry_type].size() + primitive_count);
    size_data[geometry_type].reserve(size_data[geometry_type].size() + primitive_count);
}

void GeometryHandler::addGeometry(size_t UUID, const VisualizerGeometryType &geometry_type, const std::vector<helios::vec3> &vertices, const helios::RGBAcolor &color, const std::vector<helios::vec2> &uvs, int textureID, bool override_texture_color,
                                  bool has_glyph_texture, uint coordinate_system, bool visible_flag, bool iscontextgeometry, bool isskygeometry, float size, bool blend_texture_alpha) {

    char vertex_count = getVertexCount(geometry_type);

#ifdef HELIOS_DEBUG
    assert(vertices.size() == vertex_count);
    assert(uvs.empty() || uvs.size() == vertex_count);
#endif

    std::vector<helios::vec3> vertices_copy = vertices; // make a copy so it can be modified

    bool geometry_is_new = false;
    bool geometry_was_deleted = false;
    if (!doesGeometryExist(UUID)) {
        registerUUID(UUID, geometry_type);
        geometry_is_new = true;
    } else if (getDeleteFlag(UUID)) {
        geometry_was_deleted = true;
        // Deleted geometry keeps its slot until the buffers are defragmented, so this ID still has one. Updating the slot in place
        // without clearing its flags left the re-added geometry deleted and invisible: a Context primitive deleted from the
        // Visualizer and later added back (for example hidden, then shown) was never drawn again.
        const PrimitiveIndexMap &index_map = UUID_map.at(UUID);
        if (index_map.geometry_type != geometry_type) {
            helios::helios_runtime_error("ERROR (GeometryHandler::addGeometry): Geometry " + std::to_string(UUID) + " was deleted as one geometry type and is being added back as another. This is an internal error in the Visualizer plug-in.");
        }
        delete_flag_data.at(geometry_type).at(index_map.delete_flag_index) = false;
        visible_flag_data.at(geometry_type).at(index_map.visible_index) = static_cast<char>(visible_flag);
        deleted_primitive_count--;
        layout_revision++;
    }

    if (coordinate_system == 0) { // No vertex transformation (i.e., identity matrix)

        // NOTE for vertex positions: OpenGL window coordinates range from -1 to 1, but our rectangle coordinates are from 0 to 1 ---- need to convert
        for (auto &vertex: vertices_copy) {
            vertex.x = 2.f * vertex.x - 1.f;
            vertex.y = 2.f * vertex.y - 1.f;
        }
    }

    size_t vertex_index = UUID_map.at(UUID).vertex_index;
    size_t normal_index = UUID_map.at(UUID).normal_index;
    size_t vertex_normal_index = UUID_map.at(UUID).vertex_normal_index;
    size_t uv_index = UUID_map.at(UUID).uv_index;
    size_t color_index = UUID_map.at(UUID).color_index;
    size_t texture_flag_index = UUID_map.at(UUID).texture_flag_index;
    size_t texture_ID_index = UUID_map.at(UUID).texture_ID_index;
    size_t size_index = UUID_map.at(UUID).size_index;

    // Everything about an element that decides the shadow it casts: where it is, the texture that may mask part of it out, and whether it is opaque. Adding
    // an element that already exists again, as a Context primitive is whenever anything about it changes, leaves the shadows as they were unless one of
    // these changed. Only triangles and rectangles cast shadows.
    // At most four vertices of three coordinates and two texture coordinates each, and three more values
    using ShadowCastingState = std::array<float, 4 * 3 + 4 * 2 + 3>;
    auto shadowCastingState = [&]() {
        const PrimitiveIndexMap &element = UUID_map.at(UUID);
        ShadowCastingState state{};
        size_t filled = 0;
        for (size_t i = 0; i < 3 * size_t(vertex_count); i++) {
            state[filled++] = vertex_data[geometry_type].at(element.vertex_index + i);
        }
        for (size_t i = 0; i < 2 * size_t(vertex_count); i++) {
            state[filled++] = uv_data[geometry_type].at(element.uv_index + i);
        }
        state[filled++] = static_cast<float>(texture_flag_data[geometry_type].at(element.texture_flag_index));
        state[filled++] = static_cast<float>(texture_ID_data[geometry_type].at(element.texture_ID_index));
        state[filled++] = color_data[geometry_type].at(element.color_index + 3) >= 1.f ? 1.f : 0.f;
        return state;
    };
    const bool compare_shadow_casting_state = !geometry_is_new && !geometry_was_deleted && (geometry_type == GEOMETRY_TYPE_TRIANGLE || geometry_type == GEOMETRY_TYPE_RECTANGLE);
    const ShadowCastingState shadow_casting_state_before = compare_shadow_casting_state ? shadowCastingState() : ShadowCastingState{};

    // (u,v) coordinates given without a texture place a normal map on an untextured primitive: they are stored for the normal map, and the primitive is colored by its RGB color
    const bool uv_only = textureID < 0 && !has_glyph_texture;
    int textured_flag;
    if (uv_only) {
        textured_flag = 0; // 0 means use RGB color
    } else if (has_glyph_texture) {
        textured_flag = 3; // 3 means use RGB for color and red channel of texture for alpha
    } else if (override_texture_color) { // if texture color is overridden, color primitive based on RGB color but use texture transparence for alpha mask
        textured_flag = 2; // 2 means use RGB for color and texture transparency for alpha
    } else if (blend_texture_alpha) {
        textured_flag = 4; // 4 means use texture for color and blend its alpha rather than thresholding it
    } else {
        textured_flag = 1; // 1 means use texture for color and transparency for alpha
    }

    for (char i = 0; i < vertex_count; i++) {

        if (geometry_is_new) {
            face_index_data[geometry_type].push_back(static_cast<int>(visible_flag_data[geometry_type].size()));

            vertex_data[geometry_type].push_back(vertices_copy.at(i).x);
            vertex_data[geometry_type].push_back(vertices_copy.at(i).y);
            vertex_data[geometry_type].push_back(vertices_copy.at(i).z);
        } else {
            // face index doesn't need to be updated

            vertex_data[geometry_type].at(vertex_index) = vertices_copy.at(i).x;
            vertex_data[geometry_type].at(vertex_index + 1) = vertices_copy.at(i).y;
            vertex_data[geometry_type].at(vertex_index + 2) = vertices_copy.at(i).z;
            vertex_index += 3;
        }

        if ((geometry_type == GEOMETRY_TYPE_TRIANGLE || geometry_type == GEOMETRY_TYPE_RECTANGLE) && !uvs.empty()) { // if (u, v)'s are provided, color triangle based on texture map image

            if (geometry_is_new) {
                uv_data[geometry_type].push_back(uvs.at(i).x);
                uv_data[geometry_type].push_back(1.f - uvs.at(i).y);

                if (i == 0) { // only need to do this one time
                    texture_flag_data[geometry_type].push_back(textured_flag);
                    texture_ID_data[geometry_type].push_back(uv_only ? 0 : textureID);
                }
            } else {
                uv_data[geometry_type].at(uv_index) = uvs.at(i).x;
                uv_data[geometry_type].at(uv_index + 1) = 1.f - uvs.at(i).y;
                uv_index += 2;

                if (i == 0) { // only need to do this one time
                    texture_flag_data[geometry_type].at(texture_flag_index) = textured_flag;
                    texture_flag_index++;
                    texture_ID_data[geometry_type].at(texture_ID_index) = uv_only ? 0 : textureID;
                    texture_ID_index++;
                }
            }
        } else { // if (u,v)'s are not provided, color primitive based on RGB color

            if (geometry_is_new) {
                uv_data[geometry_type].push_back(0.f);
                uv_data[geometry_type].push_back(0.f);

                if (i == 0) { // only need to do this one time
                    if (has_glyph_texture) {
                        texture_flag_data[geometry_type].push_back(3); // 3 means use RGB for color and red channel of texture for alpha
                        texture_ID_data[geometry_type].push_back(textureID);
                    } else {
                        texture_flag_data[geometry_type].push_back(0); // 0 means use RGB color
                        texture_ID_data[geometry_type].push_back(0);
                    }
                }
            } else {
                uv_data[geometry_type].at(uv_index) = 0.f;
                uv_data[geometry_type].at(uv_index + 1) = 0.f;
                uv_index += 2;

                if (i == 0) { // only need to do this one time
                    if (has_glyph_texture) {
                        texture_flag_data[geometry_type].at(texture_flag_index) = 3; // 3 means use RGB for color and red channel of texture for alpha
                        texture_ID_data[geometry_type].at(texture_ID_index) = textureID;
                    } else {
                        texture_flag_data[geometry_type].at(texture_flag_index) = 0; // 0 means use RGB color
                        texture_ID_data[geometry_type].at(texture_ID_index) = 0;
                    }
                    texture_flag_index++;
                    texture_ID_index++;
                }
            }
        }
    }

    helios::vec3 normal;
    if (geometry_type == GEOMETRY_TYPE_TRIANGLE || geometry_type == GEOMETRY_TYPE_RECTANGLE) {
        normal = normalize(cross(vertices_copy.at(1) - vertices_copy.at(0), vertices_copy.at(2) - vertices_copy.at(0)));
    }
    if (geometry_is_new) {
        normal_data[geometry_type].push_back(normal.x);
        normal_data[geometry_type].push_back(normal.y);
        normal_data[geometry_type].push_back(normal.z);

        // Per-vertex normals default to the face normal replicated across every vertex, so that
        // geometry with no authored vertex normals shades identically to flat shading.
        for (char v = 0; v < vertex_count; v++) {
            vertex_normal_data[geometry_type].push_back(normal.x);
            vertex_normal_data[geometry_type].push_back(normal.y);
            vertex_normal_data[geometry_type].push_back(normal.z);
        }

        color_data[geometry_type].push_back(color.r);
        color_data[geometry_type].push_back(color.g);
        color_data[geometry_type].push_back(color.b);
        color_data[geometry_type].push_back(color.a);

        // -1 means "no material-specific Phong parameters"; the shader falls back to the global ones.
        material_index_data[geometry_type].push_back(-1);

        coordinate_flag_data[geometry_type].push_back(coordinate_system);

        visible_flag_data[geometry_type].push_back(visible_flag);

        delete_flag_data[geometry_type].push_back(false);

        context_geometry_flag_data[geometry_type].push_back(iscontextgeometry);

        sky_geometry_flag_data[geometry_type].push_back(isskygeometry ? 1 : 0);

        size_data[geometry_type].push_back(size);
    } else {
        normal_data[geometry_type].at(normal_index) = normal.x;
        normal_data[geometry_type].at(normal_index + 1) = normal.y;
        normal_data[geometry_type].at(normal_index + 2) = normal.z;

        // Re-adding an existing primitive resets its vertex normals to the recomputed face normal.
        // Any smooth normals previously applied refer to the old vertex positions and would no
        // longer be correct for the new ones.
        for (char v = 0; v < vertex_count; v++) {
            vertex_normal_data[geometry_type].at(vertex_normal_index + 3 * v + 0) = normal.x;
            vertex_normal_data[geometry_type].at(vertex_normal_index + 3 * v + 1) = normal.y;
            vertex_normal_data[geometry_type].at(vertex_normal_index + 3 * v + 2) = normal.z;
        }

        color_data[geometry_type].at(color_index) = color.r;
        color_data[geometry_type].at(color_index + 1) = color.g;
        color_data[geometry_type].at(color_index + 2) = color.b;
        color_data[geometry_type].at(color_index + 3) = color.a;

        size_data[geometry_type].at(size_index) = size;
    }

    if (!compare_shadow_casting_state || shadowCastingState() != shadow_casting_state_before) {
        noteShadowCasterChange(UUID);
    }
    markDirty(UUID);
}

bool GeometryHandler::doesGeometryExist(size_t UUID) const {
    return (UUID_map.find(UUID) != UUID_map.end());
}

std::vector<size_t> GeometryHandler::getAllGeometryIDs() const {
    std::vector<size_t> result;
    result.reserve(UUID_map.size());
    for (const auto &[UUID, primitivemap]: UUID_map) {
        if (getDeleteFlag(UUID)) {
            // Only include non-deleted geometries
            continue;
        }
        result.push_back(UUID);
    }
    return result;
}

size_t GeometryHandler::getPrimitiveCount(bool include_deleted) const {
    size_t count = 0;
    if (include_deleted) {
        for (auto &type: all_geometry_types) {
            count += delete_flag_data.at(type).size();
        }
        return count;
    }

    for (auto &type: all_geometry_types) {
        count += std::count(delete_flag_data.at(type).begin(), delete_flag_data.at(type).end(), false);
    }
    return count;
}

[[nodiscard]] size_t GeometryHandler::getRectangleCount(bool include_deleted) const {
    VisualizerGeometryType type = GEOMETRY_TYPE_RECTANGLE;
    if (include_deleted) {
        return delete_flag_data.at(type).size();
    }

    size_t count = std::count(delete_flag_data.at(type).begin(), delete_flag_data.at(type).end(), false);
    return count;
}

[[nodiscard]] size_t GeometryHandler::getTriangleCount(bool include_deleted) const {
    VisualizerGeometryType type = GEOMETRY_TYPE_TRIANGLE;
    if (include_deleted) {
        return delete_flag_data.at(type).size();
    }

    size_t count = std::count(delete_flag_data.at(type).begin(), delete_flag_data.at(type).end(), false);
    return count;
}

[[nodiscard]] size_t GeometryHandler::getPointCount(bool include_deleted) const {
    VisualizerGeometryType type = GEOMETRY_TYPE_POINT;
    if (include_deleted) {
        return delete_flag_data.at(type).size();
    }

    size_t count = std::count(delete_flag_data.at(type).begin(), delete_flag_data.at(type).end(), false);
    return count;
}

[[nodiscard]] size_t GeometryHandler::getLineCount(bool include_deleted) const {
    VisualizerGeometryType type = GEOMETRY_TYPE_LINE;
    if (include_deleted) {
        return delete_flag_data.at(type).size();
    }

    size_t count = std::count(delete_flag_data.at(type).begin(), delete_flag_data.at(type).end(), false);
    return count;
}

const std::vector<int> *GeometryHandler::getFaceIndexData_ptr(VisualizerGeometryType geometry_type) const {
#ifdef HELIOS_DEBUG
    assert(face_index_data.find(geometry_type) != face_index_data.end());
#endif
    return &face_index_data.at(geometry_type);
}

std::vector<uint> GeometryHandler::getFaceContextUUIDs(VisualizerGeometryType geometry_type) const {

    // Every per-face array has one element per face, and a face's index in the shaders is its position in those arrays.
    std::vector<uint> face_context_UUIDs(visible_flag_data.at(geometry_type).size(), 0);

    for (const auto &[UUID, index_map]: UUID_map) {
        if (index_map.geometry_type != geometry_type) {
            continue;
        }
        if (!context_geometry_flag_data.at(geometry_type).at(index_map.context_geometry_flag_index) || delete_flag_data.at(geometry_type).at(index_map.delete_flag_index)) {
            continue;
        }
        face_context_UUIDs.at(index_map.visible_index) = getContextUUID(UUID) + 1;
    }

    return face_context_UUIDs;
}

void GeometryHandler::setVertices(size_t UUID, const std::vector<helios::vec3> &vertices) {

#ifdef HELIOS_DEBUG
    assert(UUID_map.find(UUID) != UUID_map.end());
#endif

    const PrimitiveIndexMap &index_map = UUID_map.at(UUID);

    const char vertex_count = getVertexCount(index_map.geometry_type);

#ifdef HELIOS_DEBUG
    assert(vertices.size() == vertex_count);
#endif

    // Apply transformation for window-normalized coordinates (same as addGeometry does)
    std::vector<helios::vec3> vertices_to_store = vertices;
    const uint coordinate_system = coordinate_flag_data.at(index_map.geometry_type).at(index_map.coordinate_flag_index);
    if (coordinate_system == 0) { // COORDINATES_WINDOW_NORMALIZED
        // Transform: [0,1] → [-1,1]
        for (auto &vertex: vertices_to_store) {
            vertex.x = 2.f * vertex.x - 1.f;
            vertex.y = 2.f * vertex.y - 1.f;
        }
    }

    const size_t vertex_ind = index_map.vertex_index;

    int ii = 0;
    for (int i = 0; i < vertex_count; i++) {
        vertex_data[index_map.geometry_type].at(vertex_ind + ii + 0) = vertices_to_store.at(i).x;
        vertex_data[index_map.geometry_type].at(vertex_ind + ii + 1) = vertices_to_store.at(i).y;
        vertex_data[index_map.geometry_type].at(vertex_ind + ii + 2) = vertices_to_store.at(i).z;
        ii += 3;
    }

    const size_t normal_ind = index_map.normal_index;

    const helios::vec3 normal = normalize(cross(vertices_to_store.at(1) - vertices_to_store.at(0), vertices_to_store.at(2) - vertices_to_store.at(0)));
    normal_data[index_map.geometry_type].at(normal_ind + 0) = normal.x;
    normal_data[index_map.geometry_type].at(normal_ind + 1) = normal.y;
    normal_data[index_map.geometry_type].at(normal_ind + 2) = normal.z;

    // Moving the vertices invalidates any smooth normals previously applied, since they were
    // computed for the old vertex positions. Reset them to the recomputed face normal.
    const size_t vertex_normal_ind = index_map.vertex_normal_index;
    for (int i = 0; i < vertex_count; i++) {
        vertex_normal_data[index_map.geometry_type].at(vertex_normal_ind + 3 * i + 0) = normal.x;
        vertex_normal_data[index_map.geometry_type].at(vertex_normal_ind + 3 * i + 1) = normal.y;
        vertex_normal_data[index_map.geometry_type].at(vertex_normal_ind + 3 * i + 2) = normal.z;
    }

    noteShadowCasterChange(UUID);
    markDirty(UUID);
}

void GeometryHandler::setVertexNormals(size_t UUID, const std::vector<helios::vec3> &vertex_normals) {

    if (UUID_map.find(UUID) == UUID_map.end()) {
        helios::helios_runtime_error("ERROR (GeometryHandler::setVertexNormals): UUID of " + std::to_string(UUID) + " does not exist in the visualizer geometry.");
    }

    const PrimitiveIndexMap &index_map = UUID_map.at(UUID);
    const char vertex_count = getVertexCount(index_map.geometry_type);

    if (vertex_normals.size() != static_cast<size_t>(vertex_count)) {
        helios::helios_runtime_error("ERROR (GeometryHandler::setVertexNormals): Expected " + std::to_string(int(vertex_count)) + " vertex normals for this primitive, but " + std::to_string(vertex_normals.size()) +
                             " were given. One normal must be supplied for each vertex.");
    }

    const size_t vertex_normal_ind = index_map.vertex_normal_index;
    for (int i = 0; i < vertex_count; i++) {
        const helios::vec3 n = normalize(vertex_normals.at(i));
        vertex_normal_data[index_map.geometry_type].at(vertex_normal_ind + 3 * i + 0) = n.x;
        vertex_normal_data[index_map.geometry_type].at(vertex_normal_ind + 3 * i + 1) = n.y;
        vertex_normal_data[index_map.geometry_type].at(vertex_normal_ind + 3 * i + 2) = n.z;
    }

    markDirty(UUID);
}

std::vector<helios::vec3> GeometryHandler::getVertices(size_t UUID) const {

#ifdef HELIOS_DEBUG
    assert(UUID_map.find(UUID) != UUID_map.end());
#endif

    const PrimitiveIndexMap &index_map = UUID_map.at(UUID);

    const size_t vertex_ind = index_map.vertex_index;

    const char vertex_count = getVertexCount(index_map.geometry_type);

    std::vector<helios::vec3> vertices(vertex_count);

    for (int i = 0; i < vertex_count; i++) {
        vertices.at(i).x = vertex_data.at(index_map.geometry_type).at(vertex_ind + i * 3 + 0);
        vertices.at(i).y = vertex_data.at(index_map.geometry_type).at(vertex_ind + i * 3 + 1);
        vertices.at(i).z = vertex_data.at(index_map.geometry_type).at(vertex_ind + i * 3 + 2);
    }

    // Apply inverse transformation for window-normalized coordinates
    // Internal storage is in OpenGL space [-1,1], so we need to convert back to [0,1]
    const uint coordinate_system = coordinate_flag_data.at(index_map.geometry_type).at(index_map.coordinate_flag_index);
    if (coordinate_system == 0) { // COORDINATES_WINDOW_NORMALIZED
        // Inverse transform: [-1,1] → [0,1]
        for (auto &vertex: vertices) {
            vertex.x = (vertex.x + 1.f) * 0.5f;
            vertex.y = (vertex.y + 1.f) * 0.5f;
        }
    }

    return vertices;
}

const std::vector<float> *GeometryHandler::getVertexData_ptr(VisualizerGeometryType geometry_type) const {
#ifdef HELIOS_DEBUG
    assert(vertex_data.find(geometry_type) != vertex_data.end());
#endif
    return &vertex_data.at(geometry_type);
}

helios::vec3 GeometryHandler::getNormal(size_t UUID) const {

#ifdef HELIOS_DEBUG
    assert(UUID_map.find(UUID) != UUID_map.end());
#endif

    const PrimitiveIndexMap &index_map = UUID_map.at(UUID);

    const size_t normal_ind = index_map.normal_index;

    helios::vec3 normal;

    normal.x = normal_data.at(index_map.geometry_type).at(normal_ind + 0);
    normal.y = normal_data.at(index_map.geometry_type).at(normal_ind + 1);
    normal.z = normal_data.at(index_map.geometry_type).at(normal_ind + 2);

    return normal;
}

const std::vector<float> *GeometryHandler::getNormalData_ptr(VisualizerGeometryType geometry_type) const {
#ifdef HELIOS_DEBUG
    assert(normal_data.find(geometry_type) != normal_data.end());
#endif
    return &normal_data.at(geometry_type);
}

const std::vector<int> *GeometryHandler::getMaterialIndexData_ptr(VisualizerGeometryType geometry_type) const {
#ifdef HELIOS_DEBUG
    assert(material_index_data.find(geometry_type) != material_index_data.end());
#endif
    return &material_index_data.at(geometry_type);
}

void GeometryHandler::setMaterialIndex(size_t UUID, int material_index) {

    if (UUID_map.find(UUID) == UUID_map.end()) {
        helios::helios_runtime_error("ERROR (GeometryHandler::setMaterialIndex): UUID of " + std::to_string(UUID) + " does not exist in the visualizer geometry.");
    }

    const PrimitiveIndexMap &index_map = UUID_map.at(UUID);
    int &stored_index = material_index_data[index_map.geometry_type].at(index_map.material_index_index);

    // Only dirty the primitive when the index actually changes. This is called for every displayed
    // primitive on every geometry build, so marking unconditionally would force a full per-primitive
    // GPU re-upload every frame even when nothing about the materials changed.
    if (stored_index == material_index) {
        return;
    }

    stored_index = material_index;
    markDirty(UUID);
}

const std::vector<float> *GeometryHandler::getVertexNormalData_ptr(VisualizerGeometryType geometry_type) const {
#ifdef HELIOS_DEBUG
    assert(vertex_normal_data.find(geometry_type) != vertex_normal_data.end());
#endif
    return &vertex_normal_data.at(geometry_type);
}

void GeometryHandler::setColor(size_t UUID, const helios::RGBAcolor &color) {

#ifdef HELIOS_DEBUG
    assert(UUID_map.find(UUID) != UUID_map.end());
#endif

    const PrimitiveIndexMap &index_map = UUID_map.at(UUID);

    const size_t color_ind = index_map.color_index;

    // A translucent rectangle is drawn without writing depth, so it casts no shadow: a change of color matters to the shadows only when it makes an
    // element translucent or opaque.
    const bool was_opaque = color_data[index_map.geometry_type].at(color_ind + 3) >= 1.f;

    color_data[index_map.geometry_type].at(color_ind + 0) = color.r;
    color_data[index_map.geometry_type].at(color_ind + 1) = color.g;
    color_data[index_map.geometry_type].at(color_ind + 2) = color.b;
    color_data[index_map.geometry_type].at(color_ind + 3) = color.a;

    if (was_opaque != (color.a >= 1.f)) {
        noteShadowCasterChange(UUID);
    }
    markDirty(UUID);
}

helios::RGBAcolor GeometryHandler::getColor(size_t UUID) const {

#ifdef HELIOS_DEBUG
    assert(UUID_map.find(UUID) != UUID_map.end());
#endif

    const PrimitiveIndexMap &index_map = UUID_map.at(UUID);

    const size_t color_ind = index_map.color_index;

    const helios::RGBAcolor color{color_data.at(index_map.geometry_type).at(color_ind), color_data.at(index_map.geometry_type).at(color_ind + 1), color_data.at(index_map.geometry_type).at(color_ind + 2),
                                  color_data.at(index_map.geometry_type).at(color_ind + 3)};

    return color;
}

const std::vector<float> *GeometryHandler::getColorData_ptr(VisualizerGeometryType geometry_type) const {
#ifdef HELIOS_DEBUG
    assert(color_data.find(geometry_type) != color_data.end());
#endif
    return &color_data.at(geometry_type);
}

void GeometryHandler::setUVs(size_t UUID, const std::vector<helios::vec2> &uvs) {

#ifdef HELIOS_DEBUG
    assert(UUID_map.find(UUID) != UUID_map.end());
#endif

    const PrimitiveIndexMap &index_map = UUID_map.at(UUID);

    if (index_map.geometry_type == GEOMETRY_TYPE_LINE || index_map.geometry_type == GEOMETRY_TYPE_POINT) {
        // These types do not have texture mapping
        return;
    }

    const char vertex_count = getVertexCount(index_map.geometry_type);

#ifdef HELIOS_DEBUG
    assert(uvs.size() == vertex_count);
#endif

    const size_t uv_ind = index_map.uv_index;

    int ii = 0;
    for (int i = 0; i < vertex_count; i++) {
        uv_data.at(index_map.geometry_type).at(uv_ind + ii) = uvs.at(i).x;
        uv_data.at(index_map.geometry_type).at(uv_ind + ii + 1) = uvs.at(i).y;
        ii += 2;
    }

    noteShadowCasterChange(UUID); // the texture coordinates place the part of the element its texture masks out
    markDirty(UUID);
}

std::vector<helios::vec2> GeometryHandler::getUVs(size_t UUID) const {

#ifdef HELIOS_DEBUG
    assert(UUID_map.find(UUID) != UUID_map.end());
#endif

    const PrimitiveIndexMap &index_map = UUID_map.at(UUID);

    const size_t uv_ind = index_map.uv_index;

    const char vertex_count = getVertexCount(index_map.geometry_type);

    std::vector<helios::vec2> uvs(vertex_count);

    for (int i = 0; i < vertex_count; i++) {
        uvs.at(i).x = uv_data.at(index_map.geometry_type).at(uv_ind + i * 2);
        uvs.at(i).y = uv_data.at(index_map.geometry_type).at(uv_ind + i * 2 + 1);
    }

    return uvs;
}

const std::vector<float> *GeometryHandler::getUVData_ptr(VisualizerGeometryType geometry_type) const {
#ifdef HELIOS_DEBUG
    assert(uv_data.find(geometry_type) != uv_data.end());
#endif
    return &uv_data.at(geometry_type);
}

void GeometryHandler::setTextureID(size_t UUID, int textureID) {

#ifdef HELIOS_DEBUG
    assert(UUID_map.find(UUID) != UUID_map.end());
#endif

    const PrimitiveIndexMap &index_map = UUID_map.at(UUID);

    if (index_map.geometry_type == GEOMETRY_TYPE_LINE || index_map.geometry_type == GEOMETRY_TYPE_POINT) {
        // These types do not have texture mapping
        return;
    }

    const size_t texture_ind = index_map.texture_ID_index;

    texture_ID_data.at(index_map.geometry_type).at(texture_ind) = textureID;

    noteShadowCasterChange(UUID); // a texture can mask part of the element out
    markDirty(UUID);
}

int GeometryHandler::getTextureID(size_t UUID) const {

#ifdef HELIOS_DEBUG
    assert(UUID_map.find(UUID) != UUID_map.end());
#endif

    const PrimitiveIndexMap &index_map = UUID_map.at(UUID);

    const size_t texture_ID_ind = index_map.texture_ID_index;

    return texture_ID_data.at(index_map.geometry_type).at(texture_ID_ind);
}

const std::vector<int> *GeometryHandler::getTextureIDData_ptr(VisualizerGeometryType geometry_type) const {
#ifdef HELIOS_DEBUG
    assert(texture_ID_data.find(geometry_type) != texture_ID_data.end());
#endif
    return &texture_ID_data.at(geometry_type);
}

void GeometryHandler::overrideTextureColor(size_t UUID) {

#ifdef HELIOS_DEBUG
    assert(UUID_map.find(UUID) != UUID_map.end());
#endif

    const PrimitiveIndexMap &index_map = UUID_map.at(UUID);

    if (index_map.geometry_type == GEOMETRY_TYPE_LINE || index_map.geometry_type == GEOMETRY_TYPE_POINT) {
        // These types do not have texture mapping
        return;
    }

    const size_t texture_flag_ind = index_map.texture_flag_index;

    const int current_flag = texture_flag_data.at(index_map.geometry_type).at(texture_flag_ind);
    if (current_flag == 1) {
        // \todo This might be a problem in the case that the primitive does not have a texture with a transparency. In that case we would want to set to 0
        texture_flag_data.at(index_map.geometry_type).at(texture_flag_ind) = 2;
    }

    noteShadowCasterChange(UUID);
    markDirty(UUID);
}

void GeometryHandler::useTextureColor(size_t UUID) {

#ifdef HELIOS_DEBUG
    assert(UUID_map.find(UUID) != UUID_map.end());
#endif

    const PrimitiveIndexMap &index_map = UUID_map.at(UUID);

    if (index_map.geometry_type == GEOMETRY_TYPE_LINE || index_map.geometry_type == GEOMETRY_TYPE_POINT) {
        // These types do not have texture mapping
        return;
    }

    const size_t texture_flag_ind = index_map.texture_flag_index;

    // \todo This might be a problem in the case that the primitive does not have a texture image. In this case, we would want to set to 0.
    texture_flag_data.at(index_map.geometry_type).at(texture_flag_ind) = 1;

    noteShadowCasterChange(UUID);
    markDirty(UUID);
}

const std::vector<int> *GeometryHandler::getTextureFlagData_ptr(VisualizerGeometryType geometry_type) const {
#ifdef HELIOS_DEBUG
    assert(texture_flag_data.find(geometry_type) != texture_flag_data.end());
#endif
    return &texture_flag_data.at(geometry_type);
}

void GeometryHandler::setVisibility(size_t UUID, bool isvisible) {

#ifdef HELIOS_DEBUG
    assert(UUID_map.find(UUID) != UUID_map.end());
#endif

    const PrimitiveIndexMap &index_map = UUID_map.at(UUID);

    const size_t visibile_ind = index_map.visible_index;

    visible_flag_data.at(index_map.geometry_type).at(visibile_ind) = static_cast<char>(isvisible);

    noteShadowCasterChange(UUID);
    markDirty(UUID);
}

bool GeometryHandler::isPrimitiveVisible(size_t UUID) const {

#ifdef HELIOS_DEBUG
    assert(UUID_map.find(UUID) != UUID_map.end());
#endif

    const PrimitiveIndexMap &index_map = UUID_map.at(UUID);

    const size_t visible_ind = index_map.visible_index;

    return static_cast<bool>(visible_flag_data.at(index_map.geometry_type).at(visible_ind));
}

const std::vector<char> *GeometryHandler::getVisibilityFlagData_ptr(VisualizerGeometryType geometry_type) const {
#ifdef HELIOS_DEBUG
    assert(visible_flag_data.find(geometry_type) != visible_flag_data.end());
#endif
    return &visible_flag_data.at(geometry_type);
}

const std::vector<int> *GeometryHandler::getCoordinateFlagData_ptr(VisualizerGeometryType geometry_type) const {
#ifdef HELIOS_DEBUG
    assert(coordinate_flag_data.find(geometry_type) != coordinate_flag_data.end());
#endif
    return &coordinate_flag_data.at(geometry_type);
}

bool GeometryHandler::isSkyGeometry(size_t UUID) const {
#ifdef HELIOS_DEBUG
    assert(UUID_map.find(UUID) != UUID_map.end());
#endif

    const PrimitiveIndexMap &index_map = UUID_map.at(UUID);
    const size_t sky_ind = index_map.sky_geometry_flag_index;

    return static_cast<bool>(sky_geometry_flag_data.at(index_map.geometry_type).at(sky_ind));
}

const std::vector<char> *GeometryHandler::getSkyGeometryFlagData_ptr(VisualizerGeometryType geometry_type) const {
#ifdef HELIOS_DEBUG
    assert(sky_geometry_flag_data.find(geometry_type) != sky_geometry_flag_data.end());
#endif
    return &sky_geometry_flag_data.at(geometry_type);
}

void GeometryHandler::setSize(size_t UUID, float size) {

#ifdef HELIOS_DEBUG
    assert(UUID_map.find(UUID) != UUID_map.end());
#endif

    const PrimitiveIndexMap &index_map = UUID_map.at(UUID);

    const size_t size_ind = index_map.size_index;

    size_data[index_map.geometry_type].at(size_ind) = size;

    markDirty(UUID);
}

float GeometryHandler::getSize(size_t UUID) const {

#ifdef HELIOS_DEBUG
    assert(UUID_map.find(UUID) != UUID_map.end());
#endif

    const PrimitiveIndexMap &index_map = UUID_map.at(UUID);

    const size_t size_ind = index_map.size_index;

    return size_data.at(index_map.geometry_type).at(size_ind);
}

bool GeometryHandler::isContextGeometry(size_t UUID) const {

#ifdef HELIOS_DEBUG
    assert(UUID_map.find(UUID) != UUID_map.end());
#endif

    const PrimitiveIndexMap &index_map = UUID_map.at(UUID);

    return context_geometry_flag_data.at(index_map.geometry_type).at(index_map.context_geometry_flag_index);
}

// The face number of a Context primitive is stored above the 32 bits that hold its UUID.
static_assert(sizeof(size_t) >= 8, "Geometry identifiers must be 64 bits wide to hold a Context UUID and a face number.");
static constexpr size_t context_UUID_bit_count = 32;

size_t GeometryHandler::getContextGeometryID(uint context_UUID, uint face) {
    return (static_cast<size_t>(face) << context_UUID_bit_count) | static_cast<size_t>(context_UUID);
}

uint GeometryHandler::getContextUUID(size_t context_geometry_ID) {
    return static_cast<uint>(context_geometry_ID & ((size_t(1) << context_UUID_bit_count) - 1));
}

uint GeometryHandler::getContextFaceNumber(size_t context_geometry_ID) {
    return static_cast<uint>(context_geometry_ID >> context_UUID_bit_count);
}

const std::vector<float> *GeometryHandler::getSizeData_ptr(VisualizerGeometryType geometry_type) const {
#ifdef HELIOS_DEBUG
    assert(size_data.find(geometry_type) != size_data.end());
#endif
    return &size_data.at(geometry_type);
}

bool GeometryHandler::getDeleteFlag(size_t UUID) const {
#ifdef HELIOS_DEBUG
    assert(UUID_map.find(UUID) != UUID_map.end());
#endif

    const PrimitiveIndexMap &index_map = UUID_map.at(UUID);

    const size_t delete_flag_ind = index_map.delete_flag_index;

    return delete_flag_data.at(index_map.geometry_type).at(delete_flag_ind);
}

void GeometryHandler::deleteGeometry(size_t UUID) {

#ifdef HELIOS_DEBUG
    assert(UUID_map.find(UUID) != UUID_map.end());
#endif

    const PrimitiveIndexMap &index_map = UUID_map.at(UUID);

    delete_flag_data.at(index_map.geometry_type).at(index_map.delete_flag_index) = true;
    visible_flag_data.at(index_map.geometry_type).at(index_map.visible_index) = false;
    layout_revision++;

    noteShadowCasterChange(UUID);
    markDirty(UUID);

    deleted_primitive_count++;

    if (deleted_primitive_count > 250000) {
        defragmentBuffers();
    }
}

void GeometryHandler::deleteGeometry(const std::vector<size_t> &UUIDs) {
    for (const auto &UUID: UUIDs) {
        deleteGeometry(UUID);
    }
}

void GeometryHandler::clearAllGeometry() {

    for (const auto &geometry_type: all_geometry_types) {
        if (vertex_data.find(geometry_type) == vertex_data.end()) {
            continue;
        }

        face_index_data.at(geometry_type).clear();
        vertex_data.at(geometry_type).clear();
        normal_data.at(geometry_type).clear();
        vertex_normal_data.at(geometry_type).clear();
        material_index_data.at(geometry_type).clear();
        uv_data.at(geometry_type).clear();
        color_data.at(geometry_type).clear();
        texture_flag_data.at(geometry_type).clear();
        texture_ID_data.at(geometry_type).clear();
        coordinate_flag_data.at(geometry_type).clear();
        visible_flag_data.at(geometry_type).clear();
        context_geometry_flag_data.at(geometry_type).clear();
        sky_geometry_flag_data.at(geometry_type).clear();
        delete_flag_data.at(geometry_type).clear();
        size_data.at(geometry_type).clear();
    }

    UUID_map.clear();
    layout_revision++;
    shadow_caster_revision++;

    deleted_primitive_count = 0;

    // Removing every primitive leaves no dirty UUIDs behind to signal that anything changed, so
    // flag the buffers for a full re-upload. Without this the GPU keeps the previously uploaded
    // geometry and continues to render the scene that was just cleared.
    buffer_needs_full_update = true;
    change_revision++;
}

void GeometryHandler::clearContextGeometry() {

    for (const auto &geometry_type: all_geometry_types) {
        if (vertex_data.find(geometry_type) == vertex_data.end()) {
            continue;
        }

        for (size_t i = 0; i < context_geometry_flag_data.at(geometry_type).size(); i++) {
            assert(context_geometry_flag_data.at(geometry_type).size() == delete_flag_data.at(geometry_type).size());
            if (context_geometry_flag_data.at(geometry_type).at(i)) {
                delete_flag_data.at(geometry_type).at(i) = true;
                // visible_flag_data.at(geometry_type).at(i) = false;
                deleted_primitive_count++;
                layout_revision++;
                shadow_caster_revision++;
            }
        }
    }

    defragmentBuffers();
}

void GeometryHandler::getDomainBoundingBox(helios::vec2 &xbounds, helios::vec2 &ybounds, helios::vec2 &zbounds) const {

    xbounds.x = 1e8;
    xbounds.y = -1e8;
    ybounds.x = 1e8;
    ybounds.y = -1e8;
    zbounds.x = 1e8;
    zbounds.y = -1e8;

    // Each per-primitive array of a geometry type holds one entry per slot, and the vertex array holds the vertices of the slots in the same order (see getShadowCasterBoundingBox()). Sweeping the arrays is
    // much faster than visiting every primitive through UUID_map, which matters for a point cloud.
    for (const auto &[geometry_type, vertices]: vertex_data) {
        const std::vector<int> &coordinate_flags = coordinate_flag_data.at(geometry_type);
        const std::vector<char> &visible_flags = visible_flag_data.at(geometry_type);
        const std::vector<bool> &delete_flags = delete_flag_data.at(geometry_type);
        const std::vector<bool> &context_flags = context_geometry_flag_data.at(geometry_type);
        const size_t slot_count = visible_flags.size();
        const size_t floats_per_slot = 3 * size_t(getVertexCount(geometry_type));
        if (coordinate_flags.size() != slot_count || delete_flags.size() != slot_count || context_flags.size() != slot_count || vertices.size() != slot_count * floats_per_slot) {
            helios::helios_runtime_error("ERROR (GeometryHandler::getDomainBoundingBox): The geometry buffers of one geometry type hold different numbers of primitives. This is an internal error in the Visualizer plug-in.");
        }

        for (size_t slot = 0; slot < slot_count; slot++) {
            // Only primitives with Cartesian coordinates should be included in bounding box
            if (coordinate_flags[slot] == 0) {
                continue;
            }
            // Deleted geometry keeps its slot until the buffers are defragmented, and a hidden Context primitive keeps its geometry flagged
            // invisible; neither is displayed, and counting them fitted the default camera to primitives that are not there.
            if (delete_flags[slot] || (context_flags[slot] && !visible_flags[slot])) {
                continue;
            }
            for (size_t offset = slot * floats_per_slot; offset < (slot + 1) * floats_per_slot; offset += 3) {
                xbounds.x = std::min(xbounds.x, vertices[offset]);
                xbounds.y = std::max(xbounds.y, vertices[offset]);
                ybounds.x = std::min(ybounds.x, vertices[offset + 1]);
                ybounds.y = std::max(ybounds.y, vertices[offset + 1]);
                zbounds.x = std::min(zbounds.x, vertices[offset + 2]);
                zbounds.y = std::max(zbounds.y, vertices[offset + 2]);
            }
        }
    }
}

bool GeometryHandler::getShadowCasterBoundingBox(helios::vec3 &bounds_min, helios::vec3 &bounds_max) const {

    // Accumulate in locals: the output references could alias the vertex arrays as far as the compiler knows, which would force a store and reload per vertex
    float min_x = std::numeric_limits<float>::max(), min_y = std::numeric_limits<float>::max(), min_z = std::numeric_limits<float>::max();
    float max_x = -std::numeric_limits<float>::max(), max_y = -std::numeric_limits<float>::max(), max_z = -std::numeric_limits<float>::max();
    bool found_caster = false;

    // Each per-primitive array of a geometry type holds one entry per primitive slot, in the order the primitives were
    // registered (see registerUUID() and defragmentBuffers()), and the vertex array holds the slot's vertices in the same
    // order. Sweeping the arrays directly, rather than visiting every primitive through UUID_map, keeps this pass a
    // contiguous read; it runs on every frame in which any geometry changes.
    for (const auto &[geometry_type, vertices]: vertex_data) {
        const std::vector<int> &coordinate_flags = coordinate_flag_data.at(geometry_type);
        const std::vector<char> &visible_flags = visible_flag_data.at(geometry_type);
        const std::vector<char> &sky_flags = sky_geometry_flag_data.at(geometry_type);
        const size_t slot_count = visible_flags.size();
        const size_t floats_per_slot = 3 * size_t(getVertexCount(geometry_type));
        if (coordinate_flags.size() != slot_count || sky_flags.size() != slot_count || vertices.size() != slot_count * floats_per_slot) {
            helios::helios_runtime_error("ERROR (GeometryHandler::getShadowCasterBoundingBox): The geometry buffers of one geometry type hold different numbers of primitives (" + std::to_string(slot_count) + " visibility flags, " +
                                 std::to_string(coordinate_flags.size()) + " coordinate flags, " + std::to_string(sky_flags.size()) + " sky flags, " + std::to_string(vertices.size() / floats_per_slot) +
                                 " vertex sets). This is an internal error in the Visualizer plug-in.");
        }

        for (size_t slot = 0; slot < slot_count; slot++) {
            // Only visible, non-sky COORDINATES_CARTESIAN (flag 1) geometry is drawn in the shadow pass; deleted primitives are invisible
            if (coordinate_flags[slot] != 1 || sky_flags[slot] != 0 || !visible_flags[slot]) {
                continue;
            }
            for (size_t offset = slot * floats_per_slot; offset < (slot + 1) * floats_per_slot; offset += 3) {
                min_x = std::min(min_x, vertices[offset]);
                min_y = std::min(min_y, vertices[offset + 1]);
                min_z = std::min(min_z, vertices[offset + 2]);
                max_x = std::max(max_x, vertices[offset]);
                max_y = std::max(max_y, vertices[offset + 1]);
                max_z = std::max(max_z, vertices[offset + 2]);
            }
            found_caster = true;
        }
    }

    bounds_min = helios::make_vec3(min_x, min_y, min_z);
    bounds_max = helios::make_vec3(max_x, max_y, max_z);
    return found_caster;
}

void GeometryHandler::getDomainBoundingSphere(helios::vec3 &center, helios::vec3 &radius) const {

    helios::vec2 xbounds, ybounds, zbounds;
    getDomainBoundingBox(xbounds, ybounds, zbounds);

    radius = {0.5f * (xbounds.y - xbounds.x), 0.5f * (ybounds.y - ybounds.x), 0.5f * (zbounds.y - zbounds.x)};

    center = {xbounds.x + radius.x, ybounds.x + radius.y, zbounds.x + radius.z};
}

size_t GeometryHandler::sampleUUID() {
    helios::uniform_int_distribution<size_t> dist(1, (std::numeric_limits<size_t>::max)());
    size_t UUID = 0;
    while (UUID == 0 || UUID_map.find(UUID) != UUID_map.end()) {
        UUID = dist(random_generator);
    }
    return UUID;
}

const GeometryHandler::PrimitiveIndexMap &GeometryHandler::getIndexMap(size_t UUID) const {
#ifdef HELIOS_DEBUG
    assert(UUID_map.find(UUID) != UUID_map.end());
#endif
    return UUID_map.at(UUID);
}

void GeometryHandler::defragmentBuffers() {

    // If no primitives were deleted, nothing to do
    if (deleted_primitive_count == 0) {
        return;
    }
    layout_revision++;

    // Iterate each geometry type

    for (const auto &geometry_type: all_geometry_types) {
        if (vertex_data.find(geometry_type) == vertex_data.end()) {
            continue;
        }

        auto &oldFace = face_index_data.at(geometry_type);
        auto &oldVertex = vertex_data.at(geometry_type);
        auto &oldNormal = normal_data.at(geometry_type);
        auto &oldVertexNormal = vertex_normal_data.at(geometry_type);
        auto &oldUV = uv_data.at(geometry_type);
        auto &oldColor = color_data.at(geometry_type);
        auto &oldTexFlag = texture_flag_data.at(geometry_type);
        auto &oldMatIndex = material_index_data.at(geometry_type);
        auto &oldTexID = texture_ID_data.at(geometry_type);
        auto &oldCoordFlag = coordinate_flag_data.at(geometry_type);
        auto &oldVisible = visible_flag_data.at(geometry_type);
        auto &oldContextFlag = context_geometry_flag_data.at(geometry_type);
        auto &oldSkyFlag = sky_geometry_flag_data.at(geometry_type);
        auto &oldDeleteFlag = delete_flag_data.at(geometry_type);
        auto &oldSize = size_data.at(geometry_type);

        // New buffers
        std::vector<VisualizerGeometryType> newType;
        std::vector<float> newVertex, newNormal, newVertexNormal, newUV, newColor, newSize;
        std::vector<int> newFace, newTexFlag, newMatIndex, newTexID, newCoordFlag;
        std::vector<bool> newDeleteFlag, newContextFlag;
        std::vector<char> newVisible, newSkyFlag;

        // Collect UUIDs to drop
        std::vector<size_t> toErase;

        // Walk the UUID_map and rebuild entries
        for (auto &[UUID, prim]: UUID_map) {
            if (prim.geometry_type != geometry_type) {
                continue; // this UUID is another geometry type
            }

            // If marked deleted => drop
            if (oldDeleteFlag[prim.delete_flag_index]) {
                toErase.push_back(UUID);
                continue;
            }

            // Otherwise copy its slices into the new buffers
            const char vcount = getVertexCount(prim.geometry_type);
            const size_t v3 = static_cast<size_t>(vcount) * 3;
            const size_t v2 = static_cast<size_t>(vcount) * 2;

            // Record new base indices
            const size_t fi = newFace.size();
            const size_t vi = newVertex.size();
            const size_t ni = newNormal.size();
            const size_t vni = newVertexNormal.size();
            const size_t ui = newUV.size();
            const size_t ci = newColor.size();
            const size_t tfi = newTexFlag.size();
            const size_t mii = newMatIndex.size();
            const size_t tidi = newTexID.size();
            const size_t cfi = newCoordFlag.size();
            const size_t vi2 = newVisible.size();
            const size_t cfi2 = newContextFlag.size();
            const size_t sfi = newSkyFlag.size();
            const size_t dfi = newDeleteFlag.size();
            const size_t si = newSize.size();

            // Copy raw data
            newFace.insert(newFace.end(), vcount, scast<int>(newVisible.size())); // the new face index should be the new index not just copying the previous value. Note that we take the size of newVisible, but could be any per-face array size.

            newVertex.insert(newVertex.end(), oldVertex.begin() + prim.vertex_index, oldVertex.begin() + prim.vertex_index + v3);

            newNormal.insert(newNormal.end(), oldNormal.begin() + prim.normal_index, oldNormal.begin() + prim.normal_index + 3);

            newVertexNormal.insert(newVertexNormal.end(), oldVertexNormal.begin() + prim.vertex_normal_index, oldVertexNormal.begin() + prim.vertex_normal_index + v3);

            newUV.insert(newUV.end(), oldUV.begin() + prim.uv_index, oldUV.begin() + prim.uv_index + v2);

            newColor.insert(newColor.end(), oldColor.begin() + prim.color_index, oldColor.begin() + prim.color_index + 4);

            newTexFlag.push_back(oldTexFlag[prim.texture_flag_index]);
            newMatIndex.push_back(oldMatIndex[prim.material_index_index]);
            newTexID.push_back(oldTexID[prim.texture_ID_index]);
            newCoordFlag.push_back(oldCoordFlag[prim.coordinate_flag_index]);
            newVisible.push_back(oldVisible[prim.visible_index]);
            newContextFlag.push_back(oldContextFlag[prim.context_geometry_flag_index]);
            newSkyFlag.push_back(oldSkyFlag[prim.sky_geometry_flag_index]);
            newDeleteFlag.push_back(oldDeleteFlag[prim.delete_flag_index]);
            newSize.push_back(oldSize[prim.size_index]);

            // Update the map entry to point at the new positions
            prim.face_index_index = fi;
            prim.vertex_index = vi;
            prim.normal_index = ni;
            prim.vertex_normal_index = vni;
            prim.uv_index = ui;
            prim.color_index = ci;
            prim.texture_flag_index = tfi;
            prim.material_index_index = mii;
            prim.texture_ID_index = tidi;
            prim.coordinate_flag_index = cfi;
            prim.visible_index = vi2;
            prim.context_geometry_flag_index = cfi2;
            prim.sky_geometry_flag_index = sfi;
            prim.delete_flag_index = dfi;
            prim.size_index = si;
        }

        // Erase deleted UUIDs
        for (auto UUID: toErase) {
            UUID_map.erase(UUID);
        }

        // Swap into place
        oldFace.swap(newFace);
        oldVertex.swap(newVertex);
        oldNormal.swap(newNormal);
        oldVertexNormal.swap(newVertexNormal);
        oldUV.swap(newUV);
        oldColor.swap(newColor);
        oldTexFlag.swap(newTexFlag);
        oldMatIndex.swap(newMatIndex);
        oldTexID.swap(newTexID);
        oldCoordFlag.swap(newCoordFlag);
        oldVisible.swap(newVisible);
        oldContextFlag.swap(newContextFlag);
        oldSkyFlag.swap(newSkyFlag);
        oldDeleteFlag.swap(newDeleteFlag);
        oldSize.swap(newSize);
    }

    // Reset deleted count
    deleted_primitive_count = 0;

    // Every primitive's buffer indices were just rewritten and the backing vectors replaced, so the
    // GPU's copy corresponds to none of them. The incremental upload path writes only the dirty
    // primitives' new slots, which would leave every other primitive rendering from a stale one.
    buffer_needs_full_update = true;
    change_revision++;
}

void GeometryHandler::registerUUID(size_t UUID, const VisualizerGeometryType &geometry_type) {

    layout_revision++;

    UUID_map[UUID] = {geometry_type,
                      face_index_data.at(geometry_type).size(),
                      vertex_data.at(geometry_type).size(),
                      normal_data.at(geometry_type).size(),
                      vertex_normal_data.at(geometry_type).size(),
                      uv_data.at(geometry_type).size(),
                      color_data.at(geometry_type).size(),
                      texture_flag_data.at(geometry_type).size(),
                      material_index_data.at(geometry_type).size(),
                      texture_ID_data.at(geometry_type).size(),
                      coordinate_flag_data.at(geometry_type).size(),
                      visible_flag_data.at(geometry_type).size(),
                      context_geometry_flag_data.at(geometry_type).size(),
                      sky_geometry_flag_data.at(geometry_type).size(),
                      delete_flag_data.at(geometry_type).size(),
                      size_data.at(geometry_type).size()};
}

char GeometryHandler::getVertexCount(const VisualizerGeometryType &geometry_type) {

    switch (geometry_type) {
        case GEOMETRY_TYPE_RECTANGLE:
            return 4;
        case GEOMETRY_TYPE_TRIANGLE:
            return 3;
        case GEOMETRY_TYPE_POINT:
            return 1;
        case GEOMETRY_TYPE_LINE:
            return 2;
        default:
            assert(true);
            return 0;
    }
}

void GeometryHandler::markDirty(size_t UUID) {
    dirty_UUIDs.insert(UUID);
    change_revision++;
}

const std::unordered_set<size_t> &GeometryHandler::getDirtyUUIDs() const {
    return dirty_UUIDs;
}

void GeometryHandler::clearDirtyUUIDs() {
    dirty_UUIDs.clear();
    buffer_needs_full_update = false;
}

size_t GeometryHandler::getLayoutRevision() const {
    return layout_revision;
}

size_t GeometryHandler::getChangeRevision() const {
    return change_revision;
}

size_t GeometryHandler::getShadowCasterRevision() const {
    return shadow_caster_revision;
}

void GeometryHandler::noteShadowCasterChange(size_t UUID) {
    const PrimitiveIndexMap &index_map = UUID_map.at(UUID);
    const VisualizerGeometryType geometry_type = index_map.geometry_type;
    if (geometry_type != GEOMETRY_TYPE_TRIANGLE && geometry_type != GEOMETRY_TYPE_RECTANGLE) {
        return; // lines and points are not drawn into shadow maps
    }
    // Geometry in window coordinates and sky geometry is not drawn into shadow maps either. The navigation gizmo, in window coordinates, is deleted and
    // added again each time the camera moves, which must not count as a change to what casts shadows.
    if (coordinate_flag_data.at(geometry_type).at(index_map.coordinate_flag_index) != 1 || sky_geometry_flag_data.at(geometry_type).at(index_map.sky_geometry_flag_index) != 0) {
        return;
    }
    shadow_caster_revision++;
}

bool GeometryHandler::doesBufferNeedFullUpdate() const {
    return buffer_needs_full_update;
}
