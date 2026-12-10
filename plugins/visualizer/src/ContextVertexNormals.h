/** \file "ContextVertexNormals.h" Per-vertex normals of Context triangles, for smooth shading (internal header).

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

#ifndef HELIOS_VISUALIZER_CONTEXTVERTEXNORMALS_H
#define HELIOS_VISUALIZER_CONTEXTVERTEXNORMALS_H

#include "Context.h"

namespace helios {

    //! Whether a Context object supplies per-vertex normals for its triangles, so that they are shaded smoothly rather than faceted
    /**
     * True for a Polymesh that holds authored or computed vertex normals, and for a curved object whose normal is known analytically (a
     * sphere, tube or cone). The OpenGL view and the path tracer of the Visualizer both decide what is smooth by this, so that they
     * smooth the same geometry.
     * \param[in] context The Context.
     * \param[in] ObjID Identifier of the object.
     * \return True if the object supplies vertex normals; false for any other object, for 0 (no parent object) and for an object that does
     * not exist.
     */
    [[nodiscard]] bool contextObjectSuppliesVertexNormals(const Context *context, uint ObjID);

    //! Per-vertex normals of triangles of a Context object that supplies them
    /**
     * Fetches what is expensive (a Polymesh's vertex and face tables, a tube's node tangents and taper rates) once for the object.
     * \param[in] context The Context.
     * \param[in] ObjID Identifier of an object for which \ref contextObjectSuppliesVertexNormals() is true.
     * \param[in] UUIDs Triangles of that object.
     * \param[out] normals Three normals for each triangle, in the order of \p UUIDs: those of its vertices in the order of
     * Context::getPrimitiveVertices(), in world coordinates, as the Context gives them (not necessarily unit length, nor on the side of the
     * triangle's own normal).
     * \param[out] supplied For each triangle, 1 if its normals were given and 0 if the object has none to give for it (an analytic object
     * whose transformation is degenerate), in which case its three entries of \p normals are zero.
     * \note An error is raised if the object does not supply vertex normals.
     */
    void contextObjectVertexNormals(const Context *context, uint ObjID, const std::vector<uint> &UUIDs, std::vector<vec3> &normals, std::vector<uint8_t> &supplied);

} // namespace helios

#endif
