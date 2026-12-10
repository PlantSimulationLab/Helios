/** \file "ContextVertexNormals.cpp" Per-vertex normals of Context triangles, for smooth shading.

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

#include "ContextVertexNormals.h"

using namespace helios;

bool helios::contextObjectSuppliesVertexNormals(const Context *context, uint ObjID) {
    if (ObjID == 0 || !context->doesObjectExist(ObjID)) {
        return false;
    }
    if (context->getObjectType(ObjID) == OBJECT_TYPE_POLYMESH) {
        return context->getPolymeshObjectVertexNormalSource(ObjID) != NORMAL_SOURCE_NONE;
    }
    return context->doesObjectHaveAnalyticVertexNormals(ObjID);
}

void helios::contextObjectVertexNormals(const Context *context, uint ObjID, const std::vector<uint> &UUIDs, std::vector<vec3> &normals, std::vector<uint8_t> &supplied) {
    if (!contextObjectSuppliesVertexNormals(context, ObjID)) {
        helios_runtime_error("ERROR (contextObjectVertexNormals): Object " + std::to_string(ObjID) + " does not supply vertex normals. Only a Polymesh with vertex normals, a sphere, a tube and a cone do.");
    }
    normals.assign(3 * UUIDs.size(), make_vec3(0, 0, 0));
    supplied.assign(UUIDs.size(), 0);
    if (context->getObjectType(ObjID) == OBJECT_TYPE_POLYMESH) {
        const std::vector<vec3> mesh_vertex_normals = context->getPolymeshObjectVertexNormals(ObjID);
        const std::vector<int3> mesh_faces = context->getPolymeshObjectFaces(ObjID);
        for (size_t k = 0; k < UUIDs.size(); k++) {
            const int3 &face = mesh_faces.at(context->getPolymeshObjectFaceIndexForPrimitive(ObjID, UUIDs[k]));
            normals[3 * k] = mesh_vertex_normals.at(face.x);
            normals[3 * k + 1] = mesh_vertex_normals.at(face.y);
            normals[3 * k + 2] = mesh_vertex_normals.at(face.z);
            supplied[k] = 1;
        }
        return;
    }
    // An object whose transformation is degenerate returns no normals for a triangle
    const std::vector<std::vector<vec3>> object_normals = context->getObjectPrimitiveVertexNormals(ObjID, UUIDs);
    for (size_t k = 0; k < UUIDs.size(); k++) {
        if (object_normals[k].size() == 3) {
            normals[3 * k] = object_normals[k][0];
            normals[3 * k + 1] = object_normals[k][1];
            normals[3 * k + 2] = object_normals[k][2];
            supplied[k] = 1;
        }
    }
}
