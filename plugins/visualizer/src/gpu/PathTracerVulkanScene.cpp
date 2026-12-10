/** \file "PathTracerVulkanScene.cpp" The path tracer's scene on the Vulkan device.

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

#include "PathTracerVulkanScene.h"
#include "PathTracerBVHBuilder.h"
#include "../PathTracer.h"

using namespace helios;
using namespace helios::pathtracer_gpu;

namespace {

    // Leaf record flags, as in shaders/common/traversal.glsl
    constexpr uint32_t LEAF_FLAG_TRIANGLE = 1u;
    constexpr uint32_t LEAF_FLAG_NEVER_HIT = 2u;
    constexpr uint32_t LEAF_FLAG_VOXEL = 4u;
    // Primitive types of the BVH build
    constexpr uint32_t BVH_TYPE_PATCH = 0u;
    constexpr uint32_t BVH_TYPE_TRIANGLE = 1u;
    constexpr uint32_t BVH_TYPE_VOXEL = 2u;
    //! Entries of the table that decodes a texture's 8-bit sRGB values to linear values (shaders/common/scene.glsl)
    constexpr uint32_t TEXTURE_DECODE_TABLE_SIZE = 256;

    vec3 recordVertex(const PathTracerSceneData &data, const PathTracerSceneRecord &record, uint32_t k) {
        const float *p = &data.vertices[3 * (size_t(record.vertex_offset) + k)];
        return make_vec3(p[0], p[1], p[2]);
    }

    void setFacetRecord(float *leaf, const PathTracerSceneData &data, const PathTracerSceneRecord &record, bool triangle, uint32_t primitive) {
        // Dual basis (du, dv) of the edges e1 = v1 - v0 and e2 = v3 - v0 (patch) or v2 - v0 (triangle) in the facet's plane, in double precision:
        // du.e1 = dv.e2 = 1 and du.e2 = dv.e1 = 0, so the edge parameters of a point are the dot products of its offset from v0 with them
        const vec3 v0 = recordVertex(data, record, 0);
        const vec3 v1 = recordVertex(data, record, 1);
        const vec3 far_vertex = recordVertex(data, record, triangle ? 2 : 3);
        const double e1[3] = {double(v1.x) - v0.x, double(v1.y) - v0.y, double(v1.z) - v0.z};
        const double e2[3] = {double(far_vertex.x) - v0.x, double(far_vertex.y) - v0.y, double(far_vertex.z) - v0.z};
        const double normal[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
        const double normal_length = std::sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
        uint32_t flags = triangle ? LEAF_FLAG_TRIANGLE : 0u;
        double du[3] = {0, 0, 0}, dv[3] = {0, 0, 0}, unit_normal[3] = {0, 0, 1};
        if (normal_length > 0) {
            for (int c = 0; c < 3; c++) {
                unit_normal[c] = normal[c] / normal_length;
            }
            du[0] = (e2[1] * unit_normal[2] - e2[2] * unit_normal[1]) / normal_length;
            du[1] = (e2[2] * unit_normal[0] - e2[0] * unit_normal[2]) / normal_length;
            du[2] = (e2[0] * unit_normal[1] - e2[1] * unit_normal[0]) / normal_length;
            dv[0] = (unit_normal[1] * e1[2] - unit_normal[2] * e1[1]) / normal_length;
            dv[1] = (unit_normal[2] * e1[0] - unit_normal[0] * e1[2]) / normal_length;
            dv[2] = (unit_normal[0] * e1[1] - unit_normal[1] * e1[0]) / normal_length;
        } else {
            flags |= LEAF_FLAG_NEVER_HIT; // a facet of zero area
        }
        leaf[0] = v0.x;
        leaf[1] = v0.y;
        leaf[2] = v0.z;
        std::memcpy(&leaf[3], &primitive, 4);
        for (int c = 0; c < 3; c++) {
            leaf[4 + c] = float(du[c]);
            leaf[8 + c] = float(dv[c]);
            leaf[12 + c] = float(unit_normal[c]);
        }
        std::memcpy(&leaf[7], &flags, 4);
        // Squared edge lengths, for the patch edge tolerance of the collision detection plug-in (1e-8 in squared length units); a facet of
        // zero area is never hit, so its values only need to be finite
        const double e1_squared = e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2];
        const double e2_squared = e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2];
        leaf[11] = float(e1_squared > 0 ? e1_squared : 1.0);
        leaf[15] = float(e2_squared > 0 ? e2_squared : 1.0);
    }

    void setVoxelRecord(float *leaf, const PathTracerSceneData &data, const PathTracerSceneRecord &record, uint32_t primitive) {
        // As the collision detection plug-in caches a voxel: vertex 0, the opposite corner (vertex 6), and the unit axes along the edges from
        // vertex 0 to vertices 1 and 3; a voxel with an edge of zero length cannot be hit
        const vec3 v0 = recordVertex(data, record, 0);
        const vec3 x_edge = recordVertex(data, record, 1) - v0;
        const vec3 y_edge = recordVertex(data, record, 3) - v0;
        const vec3 z_edge = recordVertex(data, record, 4) - v0;
        const vec3 upper = recordVertex(data, record, 6);
        uint32_t flags = LEAF_FLAG_VOXEL;
        vec3 x_axis(0, 0, 0), y_axis(0, 0, 0);
        if (x_edge.magnitude() == 0.f || y_edge.magnitude() == 0.f || z_edge.magnitude() == 0.f) {
            flags |= LEAF_FLAG_NEVER_HIT;
        } else {
            x_axis = x_edge / x_edge.magnitude();
            y_axis = y_edge / y_edge.magnitude();
        }
        leaf[0] = v0.x;
        leaf[1] = v0.y;
        leaf[2] = v0.z;
        std::memcpy(&leaf[3], &primitive, 4);
        leaf[4] = x_axis.x;
        leaf[5] = x_axis.y;
        leaf[6] = x_axis.z;
        std::memcpy(&leaf[7], &flags, 4);
        leaf[8] = y_axis.x;
        leaf[9] = y_axis.y;
        leaf[10] = y_axis.z;
        leaf[11] = 0.f;
        leaf[12] = upper.x;
        leaf[13] = upper.y;
        leaf[14] = upper.z;
        leaf[15] = 0.f;
    }

    //! Upload host data into a buffer, replacing it
    template<typename T>
    void uploadVector(VulkanDevice &device, VulkanBuffer &buffer, const std::vector<T> &host) {
        buffer = device.createBuffer(host.size() * sizeof(T));
        device.upload(buffer, host.data(), host.size() * sizeof(T));
    }

} // namespace

VulkanScene::VulkanScene(std::shared_ptr<VulkanDevice> device_ptr, bool hardware) : device(std::move(device_ptr)), hardware_traversal(hardware) {
    if (hardware_traversal && !device->info().ray_query) {
        helios_runtime_error("ERROR (PathTracerVulkanBackend): Rays cannot be traced with the GPU's ray-tracing hardware: " + device->info().ray_query_unavailable_reason + ". Use software traversal on this device.");
    }
}

void VulkanScene::update(const PathTracerSceneData &data) {
    validatePathTracerSceneData(data, "PathTracerVulkanBackend::setSceneData");
    record_count = data.records.size();
    if (record_count == 0) {
        // Nothing is traced, but a shader still binds every buffer: placeholders where nothing was uploaded yet
        for (VulkanBuffer *buffer: {&nodes, &leaf_records, &records, &uvs, &mask_bits, &mask_info, &vertices, &texture_texels, &texture_info, &normal_texels, &normal_info, &materials, &vertex_normals}) {
            if (buffer->size() == 0) {
                *buffer = device->createBuffer(16);
            }
        }
        if (hardware_traversal) {
            // A structure with nothing in it, which every ray misses (a structure of other primitives must not be left bound)
            const VulkanBuffer no_vertices = device->createGeometryBuffer(16);
            acceleration_structure = device->createAccelerationStructure(no_vertices, 0, no_vertices, 0, 0);
            geometry_uploaded = false;
        }
        return;
    }
    for (const PathTracerSceneRecord &record: data.records) {
        const bool voxel = record.type == uint32_t(PRIMITIVE_TYPE_VOXEL);
        const bool facet = record.type == uint32_t(PRIMITIVE_TYPE_PATCH) || record.type == uint32_t(PRIMITIVE_TYPE_TRIANGLE);
        const uint32_t needed_vertices = voxel ? 8 : (record.type == uint32_t(PRIMITIVE_TYPE_PATCH) ? 4 : 3);
        if ((!voxel && !facet) || record.vertex_count < needed_vertices) {
            helios_runtime_error("ERROR (PathTracerVulkanBackend::setSceneData): The record of primitive " + std::to_string(record.UUID) + " is not a patch, triangle or voxel with all its vertices.");
        }
    }

    // The acceleration structure, when the geometry or the order of the records changed
    std::vector<uint32_t> record_UUIDs(record_count);
    for (size_t index = 0; index < record_count; index++) {
        record_UUIDs[index] = data.records[index].UUID;
    }
    std::vector<uint8_t> masked(record_count);
    for (size_t index = 0; index < record_count; index++) {
        masked[index] = data.records[index].mask >= 0 ? 1 : 0;
    }
    if (hardware_traversal) {
        if (!geometry_uploaded || data.geometry_generation != uploaded_generation || record_UUIDs != uploaded_record_UUIDs || masked != uploaded_masked) {
            // Leaf records in primitive order (slot i is primitive i), and the triangles the device traverses: those of primitives without
            // a texture mask first, whose hits the device commits itself, then those of masked primitives, which the shader tests against
            // the mask. A primitive that cannot be hit (zero area, or a voxel with an edge of zero length) has no triangles.
            std::vector<float> leaves(record_count * 16, 0.f);
            std::vector<uint32_t> opaque_indices, candidate_indices, opaque_slots, candidate_slots;
            static const uint32_t PATCH_TRIANGLES[2][3] = {{0, 1, 2}, {0, 2, 3}};
            // The faces of a voxel, whose vertices 0 to 3 ring one face and 4 to 7 the opposite one (4 across the edge from 0)
            static const uint32_t VOXEL_TRIANGLES[12][3] = {{0, 1, 2}, {0, 2, 3}, {4, 5, 6}, {4, 6, 7}, {0, 1, 5}, {0, 5, 4}, {1, 2, 6}, {1, 6, 5}, {2, 3, 7}, {2, 7, 6}, {3, 0, 4}, {3, 4, 7}};
            static const uint32_t ONE_TRIANGLE[1][3] = {{0, 1, 2}};
            for (size_t index = 0; index < record_count; index++) {
                const PathTracerSceneRecord &record = data.records[index];
                float *leaf = &leaves[16 * index];
                const uint32_t(*triangles)[3] = ONE_TRIANGLE;
                uint32_t triangle_count = 1;
                if (record.type == uint32_t(PRIMITIVE_TYPE_VOXEL)) {
                    setVoxelRecord(leaf, data, record, uint32_t(index));
                    triangles = VOXEL_TRIANGLES;
                    triangle_count = 12;
                } else {
                    const bool is_triangle = record.type == uint32_t(PRIMITIVE_TYPE_TRIANGLE);
                    setFacetRecord(leaf, data, record, is_triangle, uint32_t(index));
                    if (!is_triangle) {
                        triangles = PATCH_TRIANGLES;
                        triangle_count = 2;
                    }
                }
                uint32_t flags;
                std::memcpy(&flags, &leaf[7], 4);
                if ((flags & LEAF_FLAG_NEVER_HIT) != 0u) {
                    continue;
                }
                std::vector<uint32_t> &indices = masked[index] ? candidate_indices : opaque_indices;
                std::vector<uint32_t> &slots = masked[index] ? candidate_slots : opaque_slots;
                for (uint32_t triangle = 0; triangle < triangle_count; triangle++) {
                    for (int corner = 0; corner < 3; corner++) {
                        indices.push_back(record.vertex_offset + triangles[triangle][corner]);
                    }
                    slots.push_back(uint32_t(index));
                }
            }
            // Binding 0: the number of triangles in the structure's first geometry, then the leaf slot of each triangle. The first geometry
            // is the opaque one unless there are no opaque triangles.
            std::vector<uint32_t> triangle_slots;
            triangle_slots.reserve(1 + opaque_slots.size() + candidate_slots.size());
            triangle_slots.push_back(uint32_t(opaque_slots.empty() ? candidate_slots.size() : opaque_slots.size()));
            triangle_slots.insert(triangle_slots.end(), opaque_slots.begin(), opaque_slots.end());
            triangle_slots.insert(triangle_slots.end(), candidate_slots.begin(), candidate_slots.end());
            uploadVector(*device, nodes, triangle_slots);
            uploadVector(*device, leaf_records, leaves);
            vertices = device->createGeometryBuffer(data.vertices.size() * sizeof(float));
            device->upload(vertices, data.vertices.data(), data.vertices.size() * sizeof(float));
            std::vector<uint32_t> all_indices = opaque_indices;
            all_indices.insert(all_indices.end(), candidate_indices.begin(), candidate_indices.end());
            VulkanBuffer index_buffer = device->createGeometryBuffer(all_indices.size() * sizeof(uint32_t));
            device->upload(index_buffer, all_indices.data(), all_indices.size() * sizeof(uint32_t));
            acceleration_structure.reset(); // before its successor is built, so that the two are not in memory at once
            acceleration_structure = device->createAccelerationStructure(vertices, data.vertices.size() / 3, index_buffer, opaque_slots.size(), candidate_slots.size());
            uploaded_generation = data.geometry_generation;
            uploaded_record_UUIDs = std::move(record_UUIDs);
            uploaded_masked = std::move(masked);
            geometry_uploaded = true;
        }
    } else if (!geometry_uploaded || data.geometry_generation != uploaded_generation || record_UUIDs != uploaded_record_UUIDs) {
        BVHGeometry geometry;
        geometry.primitive_count = record_count;
        geometry.primitive_types.resize(record_count);
        geometry.bounds.resize(record_count);
        for (size_t index = 0; index < record_count; index++) {
            const PathTracerSceneRecord &record = data.records[index];
            geometry.primitive_types[index] = (record.type == uint32_t(PRIMITIVE_TYPE_VOXEL)) ? BVH_TYPE_VOXEL : (record.type == uint32_t(PRIMITIVE_TYPE_TRIANGLE) ? BVH_TYPE_TRIANGLE : BVH_TYPE_PATCH);
            const vec3 first = recordVertex(data, record, 0);
            AABB bounds{first, first};
            for (uint32_t k = 1; k < record.vertex_count; k++) {
                const vec3 vertex = recordVertex(data, record, k);
                bounds.expand(AABB{vertex, vertex});
            }
            geometry.bounds[index] = bounds;
        }
        BVHBuilder builder;
        const std::vector<BVHNode> binary_nodes = builder.build(geometry);
        const std::vector<CWBVH_Node> wide_nodes = builder.convertToCWBVH(binary_nodes);
        if (wide_nodes.empty()) {
            helios_runtime_error("ERROR (PathTracerVulkanBackend::setSceneData): The BVH of " + std::to_string(record_count) + " primitives could not be built.");
        }
        const std::vector<uint32_t> &leaf_order = builder.getPrimitiveIndices();
        std::vector<float> leaves(std::max<size_t>(1, leaf_order.size()) * 16, 0.f);
        for (size_t slot = 0; slot < leaf_order.size(); slot++) {
            const uint32_t primitive = leaf_order[slot];
            const PathTracerSceneRecord &record = data.records[primitive];
            if (geometry.primitive_types[primitive] == BVH_TYPE_VOXEL) {
                setVoxelRecord(&leaves[16 * slot], data, record, primitive);
            } else {
                setFacetRecord(&leaves[16 * slot], data, record, geometry.primitive_types[primitive] == BVH_TYPE_TRIANGLE, primitive);
            }
        }
        nodes = device->createBuffer(wide_nodes.size() * sizeof(CWBVH_Node));
        device->upload(nodes, wide_nodes.data(), wide_nodes.size() * sizeof(CWBVH_Node));
        uploadVector(*device, leaf_records, leaves);
        uploadVector(*device, vertices, data.vertices);
        uploaded_generation = data.geometry_generation;
        uploaded_record_UUIDs = std::move(record_UUIDs);
        geometry_uploaded = true;
    }

    // Appearance, every time
    uploadVector(*device, records, data.records);
    uploadVector(*device, uvs, data.uvs);
    uploadVector(*device, materials, data.materials);
    uploadVector(*device, vertex_normals, data.vertex_normals);

    // Images, when their tables changed (the tables hold the images, so equal pointers are the same images)
    if (!images_uploaded || data.textures != uploaded_textures) {
        // Textures are read from 8-bit images, so each linear value is the decoding of one of 256 sRGB-encoded values: the device keeps that
        // byte (red, green and blue in one word, row 0 at the top) and a table of the 256 decoded values, computed as the CPU decodes them,
        // so that it reads exactly the CPU's texels in a third of the memory. Words 0 to 255 hold the table; information per texture:
        // width, height, first word, 0.
        std::vector<uint32_t> words(TEXTURE_DECODE_TABLE_SIZE);
        std::array<float, TEXTURE_DECODE_TABLE_SIZE> decoded{};
        for (uint32_t code = 0; code < TEXTURE_DECODE_TABLE_SIZE; code++) {
            decoded[code] = srgbToLinear(float(code) / 255.f);
            std::memcpy(&words[code], &decoded[code], sizeof(float));
        }
        auto encodedByte = [&](float linear) {
            const auto found = std::lower_bound(decoded.begin(), decoded.end(), linear);
            if (found == decoded.end() || *found != linear) {
                helios_runtime_error("ERROR (PathTracerVulkanBackend::setSceneData): A texture holds the linear value " + std::to_string(linear) +
                                     ", which is not the decoding of an 8-bit sRGB value. The Vulkan backend keeps textures as 8-bit values; render on the CPU device.");
            }
            return uint32_t(found - decoded.begin());
        };
        std::vector<uint32_t> info;
        for (const auto &texture: data.textures) {
            if (uint64_t(words.size()) + uint64_t(texture->texels.size()) > UINT32_MAX) {
                helios_runtime_error("ERROR (PathTracerVulkanBackend::setSceneData): The scene's textures hold more texels than the Vulkan backend can address.");
            }
            info.insert(info.end(), {texture->width, texture->height, uint32_t(words.size()), 0u});
            for (const RGBcolor &texel: texture->texels) {
                words.push_back(encodedByte(texel.r) | (encodedByte(texel.g) << 8) | (encodedByte(texel.b) << 16));
            }
        }
        uploadVector(*device, texture_texels, words);
        uploadVector(*device, texture_info, info);
        uploaded_textures = data.textures;
    }
    if (!images_uploaded || data.normal_maps != uploaded_normal_maps) {
        // The signed 16-bit x and y of each texel packed in one word (x in the low half); information per map: width, height, first texel, 0
        std::vector<uint32_t> texels;
        std::vector<uint32_t> info;
        for (const auto &normal_map: data.normal_maps) {
            const size_t count = size_t(normal_map->resolution.x) * size_t(normal_map->resolution.y);
            if (normal_map->resolution.x <= 0 || normal_map->resolution.y <= 0 || normal_map->xy.size() != 2 * count) {
                helios_runtime_error("ERROR (PathTracerVulkanBackend::setSceneData): Normal map '" + normal_map->file + "' holds no texels.");
            }
            info.insert(info.end(), {uint32_t(normal_map->resolution.x), uint32_t(normal_map->resolution.y), uint32_t(texels.size()), 0u});
            for (size_t texel = 0; texel < count; texel++) {
                const uint32_t x = uint16_t(normal_map->xy[2 * texel]);
                const uint32_t y = uint16_t(normal_map->xy[2 * texel + 1]);
                texels.push_back(x | (y << 16));
            }
        }
        uploadVector(*device, normal_texels, texels);
        uploadVector(*device, normal_info, info);
        uploaded_normal_maps = data.normal_maps;
    }
    if (!images_uploaded || data.masks != uploaded_masks) {
        // Bits, 1 = opaque, each mask starting on a word boundary; information per mask: width, height, first bit, 0
        std::vector<uint32_t> bits;
        std::vector<uint32_t> info;
        for (const auto &mask: data.masks) {
            if (uint64_t(bits.size()) * 32 + uint64_t(mask->bits.size()) * 32 > UINT32_MAX) {
                helios_runtime_error("ERROR (PathTracerVulkanBackend::setSceneData): The scene's texture masks hold more texels than the Vulkan backend can address.");
            }
            info.insert(info.end(), {mask->width, mask->height, uint32_t(bits.size() * 32), 0u});
            bits.insert(bits.end(), mask->bits.begin(), mask->bits.end());
        }
        uploadVector(*device, mask_bits, bits);
        uploadVector(*device, mask_info, info);
        uploaded_masks = data.masks;
    }
    images_uploaded = true;
}

std::string VulkanScene::unfinishedTraversalMessage(uint32_t ray_count) const {
    if (hardware_traversal) {
        // TRAVERSAL_PASSED_OVER_HITS of shaders/common/traversal.glsl
        return std::to_string(ray_count) + " rays met more than 16 surfaces within micrometres of where they started, more than tracing with the GPU's ray-tracing hardware passes over, so what they meet is not known. Render with software traversal "
                                           "(Visualizer::PathTraceSettings::hardware_ray_tracing = false) or on the CPU.";
    }
    return "The BVH traversal stack overflowed for " + std::to_string(ray_count) + " rays, whose results would be wrong. The scene's BVH is unusually deep; render it on the CPU.";
}

std::vector<const VulkanBuffer *> VulkanScene::traversalBindings() const {
    return {&nodes, &leaf_records, &records, &uvs, &mask_bits, &mask_info};
}

std::vector<const VulkanBuffer *> VulkanScene::allBindings() const {
    return {&nodes, &leaf_records, &records, &uvs, &mask_bits, &mask_info, &vertices, &texture_texels, &texture_info, &normal_texels, &normal_info, &materials, &vertex_normals};
}
