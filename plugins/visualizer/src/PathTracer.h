/** \file "PathTracer.h" Ray-traced rendering of Context geometry for the Visualizer plug-in (internal header).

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

#ifndef HELIOS_VISUALIZER_PATHTRACER_H
#define HELIOS_VISUALIZER_PATHTRACER_H

#include "Context.h"

class CollisionDetection;

namespace helios {

    //! Pinhole camera of the path tracer, with the conventions of the Visualizer camera
    /**
     * The image is formed as the Visualizer forms it (see Visualizer::updatePerspectiveTransformation()): the camera looks from
     * \ref position toward \ref lookat, the field of view is the angle subtended by the image height, and an image row counts down
     * from the top.
     */
    struct PathTracerCamera {
        //! Position of the camera
        vec3 position;
        //! Point the camera looks at, which lies on the optical axis
        vec3 lookat;
        //! World direction that appears up in the image. Only its component perpendicular to the viewing direction matters; it must not be parallel to it.
        vec3 up = make_vec3(0, 0, 1);
        //! Angle subtended by the image height, in degrees (0 to 180, exclusive)
        float vertical_fov_degrees = 45.f;
        //! Image width and height in pixels
        uint2 resolution = make_uint2(0, 0);
        //! Whether \ref principal_point is used; when false the optical axis passes through the centre of the image
        bool principal_point_set = false;
        //! Where the optical axis meets the image, in pixels: x is the column measured from the left edge and y the row measured from the top edge (so (width/2, height/2) is the centre)
        vec2 principal_point = make_vec2(0, 0);
    };

    //! How one Context primitive appears, as the Visualizer draws it
    struct PathTracerPrimitive {
        //! UUID of the Context primitive
        uint UUID = 0;
        //! Displayed color, sRGB-encoded as for the Visualizer (a colormap color for a primitive colored by data)
        RGBAcolor color = make_RGBAcolor(0, 0, 0, 1);
        //! True if the primitive's color texture gives its color; false if \ref color does (a texture then only cuts out the primitive's shape)
        bool use_texture_color = false;
    };

    //! Per-pixel result of tracing the first surface seen through each pixel
    /**
     * Each vector is row-major with row 0 at the top of the image, as an image saved by the Visualizer.
     */
    struct PathTracerFirstHit {
        //! Linear (not sRGB-encoded) color of the surface seen in each pixel; black where none is seen
        std::vector<RGBcolor> albedo;
        //! UUID of the Context primitive seen in each pixel plus one, or 0 where none is seen (the convention of Visualizer::getPixelUUIDs())
        std::vector<uint> pixel_UUIDs;
        //! Distance from the camera to the surface seen in each pixel, measured along the viewing direction (the convention of Visualizer::getDepthImage()), or -1 where none is seen
        std::vector<float> depth;
    };

    //! Ray tracer of the Context primitives the Visualizer draws, using the BVH of the collision detection plug-in on the CPU
    /**
     * The tracer knows nothing about the Visualizer: it is given the primitives to trace with their appearance (\ref setScene())
     * and a camera, so it can be used and tested without an OpenGL context. Texture transparency is that of the Context
     * (a texel is opaque when its 8-bit alpha is at least 250), applied while tracing.
     */
    class PathTracer {
    public:
        //! Create a tracer for primitives of a Context
        /**
         * \param[in] context Context holding the geometry, which must outlive the tracer.
         */
        explicit PathTracer(Context *context);

        ~PathTracer();

        PathTracer(const PathTracer &) = delete;
        PathTracer &operator=(const PathTracer &) = delete;

        //! Set the primitives to trace and how each appears
        /**
         * Builds the acceleration structure and the shading data. Primitives not listed are invisible to the tracer.
         * \param[in] primitives Each Context primitive to trace, listed once, with its appearance.
         * \note An error is raised if a UUID does not exist in the Context, is listed twice, or is a voxel colored by a texture
         * (not supported).
         */
        void setScene(const std::vector<PathTracerPrimitive> &primitives);

        //! Number of primitives in the scene given to \ref setScene()
        [[nodiscard]] size_t getScenePrimitiveCount() const;

        //! Trace one ray through the centre of each pixel and report the first surface it meets
        /**
         * \param[in] camera Camera to render from.
         * \param[out] result Albedo, primitive and depth of each pixel.
         * \note Unlike the Visualizer, which clips geometry nearer than its near plane, the tracer sees geometry at any distance in front of the camera.
         */
        void renderFirstHit(const PathTracerCamera &camera, PathTracerFirstHit &result);

    private:
        //! Image held in linear color, row 0 at the top
        struct LinearTexture {
            uint width = 0;
            uint height = 0;
            std::vector<RGBcolor> texels;
        };

        //! What the tracer needs to shade a hit on one primitive
        struct ShadingRecord {
            uint UUID = 0;
            PrimitiveType type = PRIMITIVE_TYPE_PATCH;
            //! Vertices from the Context: 4 for a patch, 3 for a triangle, 8 for a voxel
            std::vector<vec3> vertices;
            //! Texture (u,v) of each vertex of a patch or triangle; a patch without them maps the whole image, as in the Visualizer
            std::vector<vec2> uvs;
            //! Linear color used when the primitive is not colored by its texture
            RGBcolor linear_color;
            //! Index into textures of the image giving the primitive its color, or -1 if its color is linear_color
            int color_texture = -1;
        };

        //! Validate a camera and compute its basis; raises an error naming what is wrong
        static void cameraBasis(const PathTracerCamera &camera, vec3 &forward, vec3 &right, vec3 &up);

        //! Index into textures of an image, loading it on first use
        int loadTexture(const std::string &texture_file);

        //! Texture (u,v) at a point on a patch or triangle, mapped as the collision detection transparency test maps it
        [[nodiscard]] static vec2 surfaceUV(const ShadingRecord &record, const vec3 &point);

        //! Linear color of a primitive at a point on it
        [[nodiscard]] RGBcolor surfaceAlbedo(const ShadingRecord &record, const vec3 &point) const;

        Context *context;
        std::unique_ptr<CollisionDetection> collision;
        std::vector<ShadingRecord> records;
        //! Index into records of each UUID plus one, or 0 for a primitive not in the scene; indexed by UUID
        std::vector<uint> record_of_UUID;
        std::vector<LinearTexture> textures;
        std::map<std::string, int> texture_of_file;
    };

    //! sRGB decoding of one color component in [0,1] (IEC 61966-2-1), as the Visualizer's shaders apply it
    [[nodiscard]] float srgbToLinear(float encoded);

} // namespace helios

#endif
