/** \file "PathTracerRayBackend.h" Ray queries of the Visualizer's path tracer (internal header).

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

#ifndef HELIOS_VISUALIZER_PATHTRACERRAYBACKEND_H
#define HELIOS_VISUALIZER_PATHTRACERRAYBACKEND_H

#include "Context.h"

namespace helios {

    //! Value reported in place of a primitive UUID for a ray that meets nothing
    constexpr uint PATH_TRACER_NO_HIT = 0xFFFFFFFFu;

    //! The ray queries the path tracer makes of the scene, answered by a ray-tracing backend
    /**
     * The path tracer does all of its shading itself and asks a backend only where rays meet the scene, in batches (a wave of rays at a
     * time), so that a backend on another device -- a GPU -- can answer the same queries. Every query treats the scene the same way:
     * - Only the primitives given to build() are hit.
     * - A primitive whose texture is transparent where a ray meets it (the Context's transparency mask: 8-bit alpha below 250) is passed
     *   through, as by the collision detection plug-in, so that leaves are cut out of their rectangles. The texel is the collision
     *   detection plug-in's: (u,v) wrapped into [0,1), column int(u * width), row int((1 - v) * height) from the top.
     * - Rays start at their origins and have no length limit.
     * - Directions need not have unit length; distances are measured along the unit direction, in the units of the scene.
     * - Results do not depend on how the batch is divided among threads.
     */
    class PathTracerRayBackend {
    public:
        virtual ~PathTracerRayBackend() = default;

        //! Prepare to trace rays against these Context primitives (building an acceleration structure, for example)
        /**
         * \param[in] UUIDs Primitives of the scene, at least one, each listed once.
         */
        virtual void build(const std::vector<uint> &UUIDs) = 0;

        //! Nearest primitive met by each ray
        /**
         * \param[in] origins Ray origins, \p count of them.
         * \param[in] directions Ray directions, \p count of them, not zero.
         * \param[in] count Number of rays.
         * \param[out] distance Distance from the origin to the nearest hit along each ray.
         * \param[out] normal Unit normal of the face hit (needed for voxels, whose six faces share one UUID); its sign is not specified.
         * \param[out] UUID Primitive hit, or \ref helios::PATH_TRACER_NO_HIT where the ray meets nothing (distance and normal are then unspecified).
         */
        virtual void traceNearest(const vec3 *origins, const vec3 *directions, size_t count, float *distance, vec3 *normal, uint *UUID) = 0;

        //! Whether each ray meets any primitive (a shadow ray toward a light at infinity)
        /**
         * \param[in] origins Ray origins, \p count of them.
         * \param[in] directions Ray directions, \p count of them, not zero.
         * \param[in] count Number of rays.
         * \param[out] occluded 1 where the ray meets a primitive, 0 where it meets nothing.
         */
        virtual void traceOccluded(const vec3 *origins, const vec3 *directions, size_t count, uint8_t *occluded) = 0;
    };

    //! Backend that traces rays on the CPU through the BVH of the collision detection plug-in
    /**
     * GPU acceleration of the plug-in is turned off, so that a render does not depend on whether a GPU is present.
     * \param[in] context Context holding the primitives.
     */
    [[nodiscard]] std::unique_ptr<PathTracerRayBackend> createCollisionDetectionRayBackend(Context *context);

} // namespace helios

#endif
