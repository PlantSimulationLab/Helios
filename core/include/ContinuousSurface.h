/**
 * \file "ContinuousSurface.h" Finding the continuous surface, such as a leaf, that a primitive is part of.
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

#ifndef HELIOS_CONTINUOUS_SURFACE_H
#define HELIOS_CONTINUOUS_SURFACE_H

#include "Context.h" // Context.h includes this header at its end, so either may be included first

namespace helios {

    //! Finds the continuous surface that each primitive is part of, such as the leaf that one of its sub-patches belongs to
    /**
     * A boundary layer develops over a whole leaf, not over the primitives the leaf is made of, so models of it need the size of the leaf. The surface of a primitive is:
     * - the compound object the primitive belongs to, if it is a tile, sphere, tube, box, disk or cone;
     * - the connected piece of the mesh the primitive is in, if it belongs to a Polymesh object (see Context::getPolymeshObjectConnectedPrimitives()). A plant loaded from an OBJ or PLY file is a single
     *   Polymesh object, whose pieces are its leaves and stems;
     * - the primitive itself, if it belongs to no object.
     *
     * What is found is kept for the life of the lookup, so construct one for a pass over the primitives and construct it again after the geometry changes. A lookup must not be shared between threads, but
     * several threads can each use their own for the same Context.
     */
    class ContinuousSurfaceLookup {
    public:
        //! Construct a lookup
        /**
         * \param[in] context Context holding the primitives
         */
        explicit ContinuousSurfaceLookup(const Context *context) : context(context) {
        }

        //! Get the one-sided area of the surface a primitive is part of
        /**
         * \param[in] UUID Universally unique identifier of the primitive
         * \return Surface area (m^2)
         */
        [[nodiscard]] float getArea(uint UUID) {
            const Surface *surface = find(UUID);
            return (surface == nullptr) ? context->getPrimitiveArea(UUID) : surface->area;
        }

        //! Get the primitives of the surface a primitive is part of
        /**
         * \param[in] UUID Universally unique identifier of the primitive
         * \return UUIDs of the primitives making up the surface, including the one given
         */
        [[nodiscard]] std::vector<uint> getPrimitiveUUIDs(uint UUID) {
            const Surface *surface = find(UUID);
            if (surface == nullptr) {
                return {UUID};
            }
            return surface->piece_UUIDs.empty() ? context->getObjectPrimitiveUUIDs(context->getPrimitiveParentObjectID(UUID)) : surface->piece_UUIDs;
        }

        //! Get a number that is the same for all primitives of a surface and different for every other surface
        /**
         * \param[in] UUID Universally unique identifier of the primitive
         * \return UUID of the first primitive of the surface
         */
        [[nodiscard]] uint getSurfaceID(uint UUID) {
            const Surface *surface = find(UUID);
            return (surface == nullptr) ? UUID : surface->first_UUID;
        }

    private:
        struct Surface {
            float area = 0.f;
            uint first_UUID = 0;
            //! Primitives of one piece of a mesh. Empty for a surface that is a whole object, whose primitives the object lists.
            std::vector<uint> piece_UUIDs;
        };

        const Context *context;

        //! Surfaces found so far
        std::vector<Surface> surfaces;

        //! Index in `surfaces` of each object that is a single surface, or SIZE_MAX for a mesh in several pieces
        std::unordered_map<uint, size_t> surface_of_object;

        //! Index in `surfaces` of each primitive of a mesh in several pieces
        std::unordered_map<uint, size_t> surface_of_primitive;

        //! Find the surface of a primitive, or null if the primitive belongs to no object
        const Surface *find(uint UUID) {
            const uint objID = context->getPrimitiveParentObjectID(UUID);
            if (objID == 0) {
                return nullptr;
            }
            auto found = surface_of_object.find(objID);
            if (found == surface_of_object.end()) {
                std::vector<std::vector<uint>> pieces;
                if (context->getObjectType(objID) == OBJECT_TYPE_POLYMESH) {
                    pieces = context->getPolymeshObjectConnectedPrimitives(objID);
                }
                if (pieces.size() > 1) {
                    for (std::vector<uint> &piece: pieces) {
                        Surface surface;
                        surface.first_UUID = piece.front();
                        for (uint piece_UUID: piece) {
                            surface.area += context->getPrimitiveArea(piece_UUID);
                            surface_of_primitive[piece_UUID] = surfaces.size();
                        }
                        surface.piece_UUIDs = std::move(piece);
                        surfaces.push_back(std::move(surface));
                    }
                    found = surface_of_object.emplace(objID, SIZE_MAX).first;
                } else {
                    Surface surface;
                    surface.area = context->getObjectArea(objID);
                    surface.first_UUID = pieces.empty() ? context->getObjectPrimitiveUUIDs(objID).front() : pieces.front().front();
                    found = surface_of_object.emplace(objID, surfaces.size()).first;
                    surfaces.push_back(std::move(surface));
                }
            }
            return &surfaces.at(found->second == SIZE_MAX ? surface_of_primitive.at(UUID) : found->second);
        }
    };

} // namespace helios

#endif
