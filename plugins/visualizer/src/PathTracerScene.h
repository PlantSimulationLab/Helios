/** \file "PathTracerScene.h" Flat, device-ready description of the scene the path tracer renders (internal header).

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

#ifndef HELIOS_VISUALIZER_PATHTRACERSCENE_H
#define HELIOS_VISUALIZER_PATHTRACERSCENE_H

#include "Context.h"
#include "PathTracerMaterial.h"

namespace helios {

    //! How one Context primitive appears, as the Visualizer draws it
    struct PathTracerPrimitive {
        //! UUID of the Context primitive
        uint UUID = 0;
        //! Displayed color, sRGB-encoded as for the Visualizer (a colormap color for a primitive colored by data)
        RGBAcolor color = make_RGBAcolor(0, 0, 0, 1);
        //! True if the primitive's color texture gives its color; false if \ref color does (a texture then only cuts out the primitive's shape)
        bool use_texture_color = false;
        //! How the surface reflects and transmits light (matte by default; see \ref pathTracerMaterialFromContext() for the material of a Context primitive)
        PathTracerMaterial material;
        //! Whether the normal or bump map of the primitive's Context material, if it has one, tilts the shading normal
        bool use_normal_map = true;
        //! Whether the per-vertex normals of the primitive's parent object, if it supplies them (\ref contextObjectSuppliesVertexNormals()), shade a triangle smoothly rather than faceted
        bool use_smooth_normals = true;
    };

    //! What the path tracer needs to shade one primitive: a fixed-size record, in the layout a GPU backend reads (32-bit fields, no padding inside vectors)
    struct PathTracerSceneRecord {
        //! UUID of the Context primitive
        uint32_t UUID = 0;
        //! Context primitive type (PRIMITIVE_TYPE_PATCH, PRIMITIVE_TYPE_TRIANGLE or PRIMITIVE_TYPE_VOXEL)
        uint32_t type = 0;
        //! First vertex in \ref PathTracerSceneData::vertices (3 floats each)
        uint32_t vertex_offset = 0;
        //! Number of vertices: 4 for a patch, 3 for a triangle, 8 for a voxel
        uint32_t vertex_count = 0;
        //! First texture coordinate in \ref PathTracerSceneData::uvs (2 floats each)
        uint32_t uv_offset = 0;
        //! Number of texture coordinates: 4 for a patch, 3 for a triangle, or 0 if the primitive is neither textured nor normal mapped
        uint32_t uv_count = 0;
        //! Index into \ref PathTracerSceneData::materials
        uint32_t material = 0;
        //! Index into \ref PathTracerSceneData::textures of the image giving the primitive its color, or -1 if \ref color does
        int32_t color_texture = -1;
        //! Index into \ref PathTracerSceneData::normal_maps, or -1 for none
        int32_t normal_map = -1;
        //! 1 if \ref dPdu and \ref dPdv hold the tangent frame of the normal map, 0 if the texture coordinates are degenerate (the facet normal is then used)
        uint32_t has_tangent_frame = 0;
        //! Linear color used when the primitive is not colored by its texture
        float color[3] = {0, 0, 0};
        //! Unit normal of the facet of a patch or triangle, from its vertices (a voxel uses the normal of the face hit)
        float facet_normal[3] = {0, 0, 1};
        //! Derivative of position with respect to the texture coordinate u (valid only when \ref has_tangent_frame is 1)
        float dPdu[3] = {0, 0, 0};
        //! Derivative of position with respect to the texture coordinate v (valid only when \ref has_tangent_frame is 1)
        float dPdv[3] = {0, 0, 0};
        //! Index into \ref PathTracerSceneData::masks of the texture's transparency mask, which cuts the primitive's shape, or -1 for none
        int32_t mask = -1;
        //! First of the triangle's three vertex normals in \ref PathTracerSceneData::vertex_normals (3 floats each), or -1 if it is shaded by its facet normal
        int32_t vertex_normal_offset = -1;
    };
    static_assert(sizeof(PathTracerSceneRecord) == 96, "PathTracerSceneRecord must be 96 bytes, the layout a GPU backend reads");
    // The word offsets a GPU backend reads the record by (shaders/common/scene.glsl): the float[3] fields are packed, not aligned to 16 bytes
    static_assert(offsetof(PathTracerSceneRecord, color_texture) == 7 * 4 && offsetof(PathTracerSceneRecord, color) == 10 * 4 && offsetof(PathTracerSceneRecord, facet_normal) == 13 * 4 && offsetof(PathTracerSceneRecord, dPdu) == 16 * 4 &&
                          offsetof(PathTracerSceneRecord, dPdv) == 19 * 4 && offsetof(PathTracerSceneRecord, mask) == 22 * 4 && offsetof(PathTracerSceneRecord, vertex_normal_offset) == 23 * 4,
                  "PathTracerSceneRecord fields must lie at the word offsets the GPU backend reads");

    //! A material of the scene: the parameters of \ref PathTracerMaterial in the layout a GPU backend reads
    struct PathTracerSceneMaterial {
        float roughness = 0.5f;
        float specular = 0.f;
        float transmission = 0.f;
        //! 1 if \ref transmission_color gives the color of transmitted light, 0 if the surface's color does
        uint32_t transmission_color_set = 0;
        //! Linear color of transmitted light
        float transmission_color[3] = {1, 1, 1};
        float padding = 0.f;
    };
    static_assert(sizeof(PathTracerSceneMaterial) == 32, "PathTracerSceneMaterial must be 32 bytes, the layout a GPU backend reads");

    //! The transparency mask of a texture: which texels are opaque (the Context's transparency data)
    struct PathTracerSceneMask {
        uint width = 0;
        uint height = 0;
        //! One bit per texel, 1 = opaque: texel (column, row from the top) is bit k = row * width + column, at position k % 32 of word k / 32
        std::vector<uint32_t> bits;
    };

    //! A color texture, decoded to linear color, row 0 at the top
    struct PathTracerSceneTexture {
        uint width = 0;
        uint height = 0;
        std::vector<RGBcolor> texels;
    };

    //! Least cosine between a vertex normal in \ref PathTracerSceneData::vertex_normals and the facet normal of its triangle
    constexpr float PATH_TRACER_MINIMUM_VERTEX_NORMAL_COSINE = 0.01f;

    //! The scene the path tracer renders: everything a backend needs to shade, flat and indexed, built once from the Context
    /**
     * Built by \ref PathTracerSceneBuilder. Every backend reads the same data, so they shade the same scene. The acceleration structure is
     * not part of it: each backend builds its own from the primitives, and rebuilds it only when \ref geometry_generation changes.
     */
    struct PathTracerSceneData {
        //! One record per primitive, in increasing order of UUID
        std::vector<PathTracerSceneRecord> records;
        //! Vertex positions, 3 floats per vertex (referenced by PathTracerSceneRecord::vertex_offset)
        std::vector<float> vertices;
        //! Texture coordinates, 2 floats per vertex (referenced by PathTracerSceneRecord::uv_offset)
        std::vector<float> uvs;
        //! Vertex normals of the triangles shaded smoothly, 3 floats per vertex and three vertices per triangle in the order of its vertices
        //! (referenced by PathTracerSceneRecord::vertex_normal_offset). Each is a unit vector on the side of the triangle's facet normal, at
        //! a cosine of at least \ref PATH_TRACER_MINIMUM_VERTEX_NORMAL_COSINE to it, so that no normal interpolated between them vanishes or
        //! crosses to the other side of the facet.
        std::vector<float> vertex_normals;
        //! Number of vertex normals the Context gave as zero or not finite, for which the facet normal stands in
        size_t unusable_vertex_normal_count = 0;
        //! UUID of the first triangle with such a vertex normal (valid when \ref unusable_vertex_normal_count is above 0)
        uint first_unusable_vertex_normal_UUID = 0;
        //! Materials, shared by the primitives that have the same parameters
        std::vector<PathTracerSceneMaterial> materials;
        //! Color textures, shared by the primitives that use the same image
        std::vector<std::shared_ptr<const PathTracerSceneTexture>> textures;
        //! Decoded normal and bump maps of the Context materials
        std::vector<std::shared_ptr<const NormalMapTexels>> normal_maps;
        //! Transparency masks of textures, shared by the primitives that use the same image (the CPU backend reads masks through the
        //! collision detection plug-in instead, from the same Context data)
        std::vector<std::shared_ptr<const PathTracerSceneMask>> masks;
        //! Changes whenever the primitives listed or the geometry of one of them changed since the previous build, never otherwise; a
        //! backend whose acceleration structure was built for another generation must rebuild it
        uint64_t geometry_generation = 0;
    };

    //! Builds \ref PathTracerSceneData from the Context and the primitives the Visualizer draws, and keeps track of geometry changes between builds
    class PathTracerSceneBuilder {
    public:
        //! \param[in] context Context holding the primitives, which must outlive the builder
        explicit PathTracerSceneBuilder(Context *context);

        //! Build the scene data for a list of primitives
        /**
         * \param[in] primitives Each Context primitive to render, listed once, with its appearance, in any order.
         * \return The scene data, which does not depend on the order of the list: its records are in increasing order of UUID, and its
         * tables are filled in that order. A triangle whose parent object supplies vertex normals has them (see
         * PathTracerSceneData::vertex_normals) unless its use_smooth_normals is false or it has no area. Its geometry_generation is that of the previous build unless the primitives listed differ from the previous
         * build's or one of them has been changed, hidden, shown or deleted in the Context since (\ref Context::getModifiedUUIDs()).
         * \note An error is raised if a UUID does not exist in the Context, is listed twice, has a material parameter out of range, is a voxel
         * with transmission, a texture or a normal map (not supported), or is textured or normal mapped without valid texture coordinates.
         */
        [[nodiscard]] PathTracerSceneData build(const std::vector<PathTracerPrimitive> &primitives);

    private:
        //! Index into textures of an image, loading and decoding it on first use (images stay cached between builds)
        int textureIndex(const std::string &texture_file, PathTracerSceneData &scene, std::map<std::string, int> &index_of_file);

        Context *context;
        //! Index into masks of the transparency mask of a primitive's texture, packing it on first use (masks stay cached between builds)
        int maskIndex(uint UUID, PathTracerSceneData &scene, std::map<std::string, int> &index_of_file);

        //! Images decoded so far, by file name
        std::map<std::string, std::shared_ptr<const PathTracerSceneTexture>> decoded_textures;
        //! Transparency masks packed so far, by texture file name
        std::map<std::string, std::shared_ptr<const PathTracerSceneMask>> packed_masks;
        //! This builder's mark for Context::getModifiedUUIDs()
        uint64_t context_modification_mark = 0;
        //! The primitives of the previous build, sorted
        std::vector<uint> previous_UUIDs;
        //! Generation given to the previous build
        uint64_t generation = 0;
        //! Whether a build has been made
        bool built = false;
        //! Vertex normals of triangles of an object, as the Context gave them (see contextObjectVertexNormals())
        struct ObjectVertexNormals {
            std::vector<uint> UUIDs;
            std::vector<vec3> normals;
            std::vector<uint8_t> supplied;
        };
        //! Vertex normals of the sphere, tube and cone objects of the previous build, which hold while the geometry is unchanged
        std::map<uint, ObjectVertexNormals> analytic_vertex_normals;
    };

    //! Check that every reference in the records of scene data lies inside the arrays it indexes, as backends read them unchecked
    /**
     * \param[in] data Scene data.
     * \param[in] caller Name of the calling function, for the error message.
     * \note An error is raised for a reference outside its array.
     */
    void validatePathTracerSceneData(const PathTracerSceneData &data, const std::string &caller);

    //! Material parameters of a scene material, as the shading code takes them
    [[nodiscard]] PathTracerMaterial pathTracerMaterialOf(const PathTracerSceneMaterial &material);

} // namespace helios

#endif
