/**
 * \file "Context_primitive.cpp" Context primitive type definitions and methods.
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

#include "Context.h"

using namespace helios;

uint Context::addPatch() {
    return addPatch(make_vec3(0, 0, 0), make_vec2(1, 1), make_SphericalCoord(0, 0), make_RGBAcolor(0, 0, 0, 1));
}

uint Context::addPatch(const vec3 &center, const vec2 &size) {
    return addPatch(center, size, make_SphericalCoord(0, 0), make_RGBAcolor(0, 0, 0, 1));
}

uint Context::addPatch(const vec3 &center, const vec2 &size, const SphericalCoord &rotation) {
    return addPatch(center, size, rotation, make_RGBAcolor(0, 0, 0, 1));
}

uint Context::addPatch(const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const RGBcolor &color) {
    return addPatch(center, size, rotation, make_RGBAcolor(color, 1));
}

uint Context::addPatch(const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const RGBAcolor &color) {
    if (size.x < 1e-6f || size.y < 1e-6f) {
        helios_runtime_error("ERROR (Context::addPatch): Size of patch must be greater than 1e-6 to avoid numerical precision issues.");
    }

    auto *patch_new = (new Patch(color, 0, currentUUID));

    //    if( patch_new->getArea()==0 ){
    //        helios_runtime_error("ERROR (Context::addPatch): Patch has area of zero.");
    //    }

    patch_new->scale(make_vec3(size.x, size.y, 1));

    if (rotation.elevation != 0) {
        patch_new->rotate(-rotation.elevation, "x");
    }
    if (rotation.azimuth != 0) {
        patch_new->rotate(-rotation.azimuth, "z");
    }

    patch_new->translate(center);

    primitives[currentUUID] = patch_new;

    // Set context pointer
    patch_new->context_ptr = this;

    // Create or reuse material with de-duplication
    std::string mat_label = generateMaterialLabel(color, "", false);
    if (!doesMaterialExist(mat_label)) {
        patch_new->materialID = addMaterial_internal(mat_label, color, "");
    } else {
        patch_new->materialID = getMaterialIDFromLabel(mat_label);
    }
    // Increment material reference count
    materials[patch_new->materialID].reference_count++;

    currentUUID++;
    invalidateAllUUIDsCache();
    return currentUUID - 1;
}

uint Context::addPatch(const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const char *texture_file) {
    addTexture(texture_file);

    // Default (u, v) mapping
    const std::vector<helios::vec2> uv = {{0.f, 0.f}, {1.f, 0.f}, {1.f, 1.f}, {0.f, 1.f}};

    auto *patch_new = (new Patch(texture_file, uv, textures, 0, currentUUID));

    //    if( patch_new->getArea()==0 ){
    //        helios_runtime_error("ERROR (Context::addPatch): Patch has area of zero.");
    //    }

    assert(size.x > 0.f && size.y > 0.f);
    patch_new->scale(make_vec3(size.x, size.y, 1));

    if (rotation.elevation != 0) {
        patch_new->rotate(-rotation.elevation, "x");
    }
    if (rotation.azimuth != 0) {
        patch_new->rotate(-rotation.azimuth, "z");
    }

    patch_new->translate(center);

    primitives[currentUUID] = patch_new;

    // Set context pointer
    patch_new->context_ptr = this;

    // Create or reuse material with de-duplication
    std::string mat_label = generateMaterialLabel(make_RGBAcolor(0, 0, 0, 1), texture_file, false);
    if (!doesMaterialExist(mat_label)) {
        patch_new->materialID = addMaterial_internal(mat_label, make_RGBAcolor(0, 0, 0, 1), texture_file);
    } else {
        patch_new->materialID = getMaterialIDFromLabel(mat_label);
    }
    // Increment material reference count
    materials[patch_new->materialID].reference_count++;

    currentUUID++;
    invalidateAllUUIDsCache();
    return currentUUID - 1;
}

uint Context::addPatch(const vec3 &center, const vec2 &size, const SphericalCoord &rotation, const char *texture_file, const helios::vec2 &uv_center, const helios::vec2 &uv_size) {
    if (size.x < 1e-6f || size.y < 1e-6f) {
        helios_runtime_error("ERROR (Context::addPatch): Size of patch must be greater than 1e-6 to avoid numerical precision issues.");
    }

    if (uv_center.x - 0.5 * uv_size.x < -1e-3 || uv_center.y - 0.5 * uv_size.y < -1e-3 || uv_center.x + 0.5 * uv_size.x - 1.f > 1e-3 || uv_center.y + 0.5 * uv_size.y - 1.f > 1e-3) {
        helios_runtime_error("ERROR (Context::addPatch): Invalid texture coordinates. uv_center-0.5*uv_size should be >=0 and uv_center+0.5*uv_size should be <=1.");
    }

    addTexture(texture_file);

    const std::vector<helios::vec2> uv = {uv_center + make_vec2(-0.5f * uv_size.x, -0.5f * uv_size.y), uv_center + make_vec2(+0.5f * uv_size.x, -0.5f * uv_size.y), uv_center + make_vec2(+0.5f * uv_size.x, +0.5f * uv_size.y),
                                          uv_center + make_vec2(-0.5f * uv_size.x, +0.5f * uv_size.y)};

    auto *patch_new = (new Patch(texture_file, uv, textures, 0, currentUUID));

    //    if( patch_new->getArea()==0 ){
    //        helios_runtime_error("ERROR (Context::addPatch): Patch has area of zero.");
    //    }

    assert(size.x > 0.f && size.y > 0.f);
    patch_new->scale(make_vec3(size.x, size.y, 1));

    if (rotation.elevation != 0) {
        patch_new->rotate(-rotation.elevation, "x");
    }
    if (rotation.azimuth != 0) {
        patch_new->rotate(-rotation.azimuth, "z");
    }

    patch_new->translate(center);

    primitives[currentUUID] = patch_new;

    // Set context pointer
    patch_new->context_ptr = this;

    // Create or reuse material with de-duplication (texture-based)
    std::string mat_label = generateMaterialLabel(make_RGBAcolor(0, 0, 0, 1), texture_file, false);
    if (!doesMaterialExist(mat_label)) {
        patch_new->materialID = addMaterial_internal(mat_label, make_RGBAcolor(0, 0, 0, 1), texture_file);
    } else {
        patch_new->materialID = getMaterialIDFromLabel(mat_label);
    }
    // Increment material reference count
    materials[patch_new->materialID].reference_count++;

    currentUUID++;
    invalidateAllUUIDsCache();
    return currentUUID - 1;
}

uint Context::addTriangle(const vec3 &vertex0, const vec3 &vertex1, const vec3 &vertex2) {
    return addTriangle(vertex0, vertex1, vertex2, make_RGBAcolor(0, 0, 0, 1));
}

uint Context::addTriangle(const vec3 &vertex0, const vec3 &vertex1, const vec3 &vertex2, const RGBcolor &color) {
    return addTriangle(vertex0, vertex1, vertex2, make_RGBAcolor(color, 1));
}

uint Context::addTriangle(const vec3 &vertex0, const vec3 &vertex1, const vec3 &vertex2, const RGBAcolor &color) {
    auto *tri_new = (new Triangle(vertex0, vertex1, vertex2, color, 0, currentUUID));

#ifdef HELIOS_DEBUG
    if (calculateTriangleArea(vertex0, vertex1, vertex2) < 1e-10) {
        api_warnings.addWarning("addTriangle_malformed_triangle", "Triangle has near-zero surface area (< 1e-10).");
    }
#endif

    primitives[currentUUID] = tri_new;

    // Set context pointer
    tri_new->context_ptr = this;

    // Create or reuse material with de-duplication
    std::string mat_label = generateMaterialLabel(color, "", false);
    if (!doesMaterialExist(mat_label)) {
        tri_new->materialID = addMaterial_internal(mat_label, color, "");
    } else {
        tri_new->materialID = getMaterialIDFromLabel(mat_label);
    }
    // Increment material reference count
    materials[tri_new->materialID].reference_count++;

    currentUUID++;
    invalidateAllUUIDsCache();
    return currentUUID - 1;
}

uint Context::addTriangle(const helios::vec3 &vertex0, const helios::vec3 &vertex1, const helios::vec3 &vertex2, const char *texture_file, const helios::vec2 &uv0, const helios::vec2 &uv1, const helios::vec2 &uv2) {
    addTexture(texture_file);

    const std::vector<helios::vec2> uv{uv0, uv1, uv2};

    auto *tri_new = (new Triangle(vertex0, vertex1, vertex2, texture_file, uv, textures, 0, currentUUID));

#ifdef HELIOS_DEBUG
    if (calculateTriangleArea(vertex0, vertex1, vertex2) < 1e-10) {
        api_warnings.addWarning("addTriangle_malformed_triangle", "Triangle has near-zero surface area (< 1e-10).");
    }
#endif

    primitives[currentUUID] = tri_new;

    // Set context pointer
    tri_new->context_ptr = this;

    // Create or reuse material with de-duplication (texture-based)
    std::string mat_label = generateMaterialLabel(make_RGBAcolor(0, 0, 0, 1), texture_file, false);
    if (!doesMaterialExist(mat_label)) {
        tri_new->materialID = addMaterial_internal(mat_label, make_RGBAcolor(0, 0, 0, 1), texture_file);
    } else {
        tri_new->materialID = getMaterialIDFromLabel(mat_label);
    }
    // Increment material reference count
    materials[tri_new->materialID].reference_count++;

    currentUUID++;
    invalidateAllUUIDsCache();
    return currentUUID - 1;
}

uint Context::addVoxel(const vec3 &center, const vec3 &size) {
    return addVoxel(center, size, 0, make_RGBAcolor(0, 0, 0, 1));
}

uint Context::addVoxel(const vec3 &center, const vec3 &size, const float &rotation) {
    return addVoxel(center, size, rotation, make_RGBAcolor(0, 0, 0, 1));
}

uint Context::addVoxel(const vec3 &center, const vec3 &size, const float &rotation, const RGBcolor &color) {
    return addVoxel(center, size, rotation, make_RGBAcolor(color, 1));
}

uint Context::addVoxel(const vec3 &center, const vec3 &size, const float &rotation, const RGBAcolor &color) {
    auto *voxel_new = (new Voxel(color, 0, currentUUID));

    if (size.x * size.y * size.z == 0) {
        helios_runtime_error("ERROR (Context::addVoxel): Voxel has size of zero.");
    }

    voxel_new->scale(size);

    if (rotation != 0) {
        voxel_new->rotate(rotation, "z");
    }

    voxel_new->translate(center);

    primitives[currentUUID] = voxel_new;

    // Set context pointer
    voxel_new->context_ptr = this;

    // Create or reuse material with de-duplication
    std::string mat_label = generateMaterialLabel(color, "", false);
    if (!doesMaterialExist(mat_label)) {
        voxel_new->materialID = addMaterial_internal(mat_label, color, "");
    } else {
        voxel_new->materialID = getMaterialIDFromLabel(mat_label);
    }
    // Increment material reference count
    materials[voxel_new->materialID].reference_count++;

    currentUUID++;
    invalidateAllUUIDsCache();
    return currentUUID - 1;
}

void Context::translatePrimitive(uint UUID, const vec3 &shift) {
    getPrimitivePointer_private(UUID)->translate(shift);
}

void Context::translatePrimitive(const std::vector<uint> &UUIDs, const vec3 &shift) {
    float T[16];
    makeTranslationMatrix(shift, T);

    for (uint UUID: UUIDs) {
        getPrimitivePointer_private(UUID)->applyTransform(T);
    }
}

// Bulk translation of the primitives belonging to a compound object.
//
// One hash lookup per primitive, and the shift is added straight to the translation column rather than
// going through a general 4x4 product. Going through the public accessors instead cost three lookups per
// primitive -- doesPrimitiveExist(), then a get and a set of the matrix -- plus a copy of the matrix out
// and back and 64 multiply-adds to recompute twelve entries that a translation cannot change.
void Context::translateObjectPrimitives_private(const std::vector<uint> &UUIDs, const vec3 &shift) {
    for (uint UUID: UUIDs) {
        const auto primitive = primitives.find(UUID);
        if (primitive == primitives.end()) {
            continue;
        }

        primitive->second->translate_unlocked(shift);
        primitive->second->markShapeModified();
    }
}

void Context::transformObjectPrimitives_private(const std::vector<uint> &UUIDs, const float (&T)[16]) {
    for (uint UUID: UUIDs) {
        const auto primitive = primitives.find(UUID);
        if (primitive == primitives.end()) {
            continue;
        }
        primitive->second->applyMatrix_unlocked(T);
        primitive->second->markShapeModified();
    }
}

void Context::rotatePrimitive(uint UUID, float rotation_rad, const char *axis) {
    getPrimitivePointer_private(UUID)->rotate(rotation_rad, axis);
}

void Context::rotatePrimitive(const std::vector<uint> &UUIDs, float rotation_rad, const char *axis) {
    if (rotation_rad == 0) {
        return;
    }

    float T[16];
    if (strcmp(axis, "z") == 0) {
        makeRotationMatrix(rotation_rad, "z", T);
    } else if (strcmp(axis, "y") == 0) {
        makeRotationMatrix(rotation_rad, "y", T);
    } else if (strcmp(axis, "x") == 0) {
        makeRotationMatrix(rotation_rad, "x", T);
    } else {
        helios_runtime_error("ERROR (Context::rotatePrimitive): Rotation axis should be one of x, y, or z.");
    }

    WarningAggregator warnings;
    for (uint UUID: UUIDs) {
        if (strcmp(axis, "z") != 0 && getPrimitivePointer_private(UUID)->getType() == PRIMITIVE_TYPE_VOXEL) {
            warnings.addWarning("voxel_rotation_z_only", "Voxels can only be rotated about the z-axis. Ignoring this rotation.");
            continue;
        }
        getPrimitivePointer_private(UUID)->applyTransform(T);
    }
    warnings.report(std::cerr);
}

void Context::rotatePrimitive(uint UUID, float rotation_rad, const helios::vec3 &axis) {
    getPrimitivePointer_private(UUID)->rotate(rotation_rad, axis);
}

void Context::rotatePrimitive(const std::vector<uint> &UUIDs, float rotation_rad, const vec3 &axis) {
    if (rotation_rad == 0) {
        return;
    }

    float T[16];
    makeRotationMatrix(rotation_rad, axis, T);

    WarningAggregator warnings;
    for (uint UUID: UUIDs) {
        if (getPrimitivePointer_private(UUID)->getType() == PRIMITIVE_TYPE_VOXEL) {
            warnings.addWarning("voxel_rotation_z_only", "Voxels can only be rotated about the z-axis. Ignoring this rotation.");
            continue;
        }
        getPrimitivePointer_private(UUID)->applyTransform(T);
    }
    warnings.report(std::cerr);
}

void Context::rotatePrimitive(uint UUID, float rotation_rad, const helios::vec3 &origin, const helios::vec3 &axis) {
    getPrimitivePointer_private(UUID)->rotate(rotation_rad, origin, axis);
}

void Context::rotatePrimitive(const std::vector<uint> &UUIDs, float rotation_rad, const helios::vec3 &origin, const vec3 &axis) {
    if (rotation_rad == 0) {
        return;
    }

    float T[16];
    makeRotationMatrix(rotation_rad, origin, axis, T);

    WarningAggregator warnings;
    for (uint UUID: UUIDs) {
        if (getPrimitivePointer_private(UUID)->getType() == PRIMITIVE_TYPE_VOXEL) {
            warnings.addWarning("voxel_rotation_z_only", "Voxels can only be rotated about the z-axis. Ignoring this rotation.");
            continue;
        }
        getPrimitivePointer_private(UUID)->applyTransform(T);
    }
    warnings.report(std::cerr);
}

void Context::setPrimitiveNormal(uint UUID, const helios::vec3 &origin, const helios::vec3 &new_normal) {
#ifdef HELIOS_DEBUG
    if (!doesPrimitiveExist(UUID)) {
        helios_runtime_error("ERROR (Context::setPrimitiveNormal): UUID of " + std::to_string(UUID) + " not found in the context.");
    }
#endif

    auto *prim = getPrimitivePointer_private(UUID);

    // old and new normals, unitized
    helios::vec3 oldN = normalize(prim->getNormal());
    helios::vec3 newN = normalize(new_normal);

    // minimal rotation axis/angle
    float d = std::clamp(oldN * newN, -1.f, 1.f);
    float angle = acosf(d);
    helios::vec3 axis = cross(oldN, newN);
    if (axis.magnitude() < 1e-6f) {
        axis = (std::fabs(oldN.x) < std::fabs(oldN.z)) ? cross(oldN, {1, 0, 0}) : cross(oldN, {0, 0, 1});
    }
    axis = axis.normalize();

    // build M_delta about 'origin'
    float M_delta[16];
    makeRotationMatrix(angle, origin, axis, M_delta);

    // grab existing world‐space model matrix
    float M_old[16];
    prim->getTransformationMatrix(M_old);

    // preserve the rectangle's forward (local X) direction:
    //   - t0 is the world‐space image of (1,0,0) under M_old
    helios::vec3 t0{
            M_old[0], // row0·[1,0,0,0]
            M_old[4], // row1·[1,0,0,0]
            M_old[8] // row2·[1,0,0,0]
    };
    t0 = normalize(t0);

    //  apply M_delta to that direction (w=0)
    helios::vec3 t1{M_delta[0] * t0.x + M_delta[1] * t0.y + M_delta[2] * t0.z, M_delta[4] * t0.x + M_delta[5] * t0.y + M_delta[6] * t0.z, M_delta[8] * t0.x + M_delta[9] * t0.y + M_delta[10] * t0.z};
    t1 = normalize(t1);

    //  desired forward is world‐X projected onto the new plane
    helios::vec3 worldX{1.f, 0.f, 0.f};
    helios::vec3 targ = worldX - newN * (newN * worldX);
    targ = normalize(targ);

    // compute the twist about newN that carries t1 → targ
    //    using signed angle in that plane
    float twist = std::atan2(newN * cross(t1, targ), // dot(newN, t1×targ)
                             t1 * targ // dot(t1, targ)
    );

    // build that correction rotation
    float M_twist[16];
    makeRotationMatrix(twist, origin, newN, M_twist);

    // now combine: M_new = M_twist * (M_delta * M_old)
    float temp[16], M_new[16];
    matmult(M_delta, M_old, temp);
    matmult(M_twist, temp, M_new);

    // write it back
    prim->setTransformationMatrix(M_new);
}

void Context::setPrimitiveNormal(const std::vector<uint> &UUIDs, const helios::vec3 &origin, const vec3 &new_normal) {
    for (uint UUID: UUIDs) {
        setPrimitiveNormal(UUID, origin, new_normal);
    }
}

void Context::setPrimitiveElevation(uint UUID, const vec3 &origin, float elevation_rad) {
#ifdef HELIOS_DEBUG
    if (!doesPrimitiveExist(UUID))
        helios_runtime_error("setPrimitiveElevation: invalid UUID");
#endif

    // pull the existing normal
    auto *prim = getPrimitivePointer_private(UUID);
    vec3 oldN = prim->getNormal();

    // convert to spherical coords, extract azimuth
    SphericalCoord sc = cart2sphere(oldN);
    float az = sc.azimuth;

    // build the new unit‐normal with desired elevation, same azimuth
    SphericalCoord targetSC(1.0f, elevation_rad, az);
    vec3 targetN = sphere2cart(targetSC);

    // delegate to your normal‐setting routine
    setPrimitiveNormal(UUID, origin, targetN);
}

void Context::setPrimitiveAzimuth(uint UUID, const vec3 &origin, float azimuth_rad) {
#ifdef HELIOS_DEBUG
    if (!doesPrimitiveExist(UUID))
        helios_runtime_error("setPrimitiveAzimuth: invalid UUID");
#endif

    // pull the existing normal
    auto *prim = getPrimitivePointer_private(UUID);
    vec3 oldN = prim->getNormal();

    // convert to spherical coords, extract elevation
    SphericalCoord sc = cart2sphere(oldN);
    float elev = sc.elevation;

    // build the new unit‐normal with same elevation, desired azimuth
    SphericalCoord targetSC(1.0f, elev, azimuth_rad);
    vec3 targetN = sphere2cart(targetSC);

    // delegate to your normal‐setting routine
    setPrimitiveNormal(UUID, origin, targetN);
}

void Context::scalePrimitive(uint UUID, const helios::vec3 &S) {
#ifdef HELIOS_DEBUG
    if (!doesPrimitiveExist(UUID)) {
        helios_runtime_error("ERROR (Context::scalePrimitive): UUID of " + std::to_string(UUID) + " not found in the context.");
    }
#endif
    if (S.x == 1 && S.y == 1 && S.z == 1) {
        return;
    }

    float T[16];
    makeScaleMatrix(S, T);

    getPrimitivePointer_private(UUID)->applyTransform(T);
}

void Context::scalePrimitive(const std::vector<uint> &UUIDs, const helios::vec3 &S) {
    for (uint UUID: UUIDs) {
        scalePrimitive(UUID, S);
    }
}

void Context::scalePrimitiveAboutPoint(uint UUID, const helios::vec3 &S, const helios::vec3 &point) {
#ifdef HELIOS_DEBUG
    if (!doesPrimitiveExist(UUID)) {
        helios_runtime_error("ERROR (Context::scalePrimitiveAboutPoint): UUID of " + std::to_string(UUID) + " not found in the context.");
    }
#endif
    if (S.x == 1 && S.y == 1 && S.z == 1) {
        return;
    }

    getPrimitivePointer_private(UUID)->scale(S, point);
}

void Context::scalePrimitiveAboutPoint(const std::vector<uint> &UUIDs, const helios::vec3 &S, const helios::vec3 &point) {
    for (uint UUID: UUIDs) {
        scalePrimitiveAboutPoint(UUID, S, point);
    }
}

void Context::deletePrimitive(const std::vector<uint> &UUIDs) {
    // Detach the primitives from their parent objects as a batch before deleting them individually. Doing so lets an object repair any per-primitive bookkeeping once for the whole batch instead of once per
    // primitive, which matters for objects that maintain mesh topology. deletePrimitive(uint) below then finds no parent object to notify and simply frees each primitive.
    std::map<uint, std::vector<uint>> UUIDs_by_parent_object;
    for (uint UUID: UUIDs) {
        if (!doesPrimitiveExist(UUID)) {
            continue;
        }
        const uint ObjID = primitives.at(UUID)->getParentObjectID();
        if (ObjID != 0 && doesObjectExist(ObjID)) {
            UUIDs_by_parent_object[ObjID].push_back(UUID);
        }
    }
    for (const auto &[ObjID, object_UUIDs]: UUIDs_by_parent_object) {
        objects.at(ObjID)->deleteChildPrimitive(object_UUIDs);
        for (uint UUID: object_UUIDs) {
            primitives.at(UUID)->setParentObjectID(0);
        }
        if (getObjectPointer_private(ObjID)->getPrimitiveUUIDs().empty()) {
            CompoundObject *obj = objects.at(ObjID);
            delete obj;
            objects.erase(ObjID);
        }
    }

    for (uint UUID: UUIDs) {
        deletePrimitive(UUID);
    }
}

void Context::deletePrimitive(uint UUID) {
    if (primitives.find(UUID) == primitives.end()) {
        helios_runtime_error("ERROR (Context::deletePrimitive): UUID of " + std::to_string(UUID) + " not found in the context.");
    }

    Primitive *prim = primitives.at(UUID);

    prim->data_store.forEach([&](DataLabelID label, HeliosDataType) {
        const std::string &name = DataLabelRegistry::name(label);
        decrementPrimitiveDataLabelCounter(name);
        markPrimitiveDataModified(name);
    });

    if (prim->getParentObjectID() != 0) { // primitive belongs to an object

        uint ObjID = prim->getParentObjectID();
        if (doesObjectExist(ObjID)) {
            objects.at(ObjID)->deleteChildPrimitive(UUID);
            if (getObjectPointer_private(ObjID)->getPrimitiveUUIDs().empty()) {
                CompoundObject *obj = objects.at(ObjID);
                delete obj;
                objects.erase(ObjID);
            }
        }
    }

    // Decrement material reference count before deleting primitive
    materials[prim->materialID].reference_count--;

    delete prim;
    primitives.erase(UUID);
    dirty_deleted_primitives.push_back(UUID);
    primitive_deletion_log.emplace_back(Primitive::modification_clock.load(std::memory_order_relaxed), UUID);
    geometry_revision.markModified();
    shape_revision.markModified();
    invalidateAllUUIDsCache();
}

std::vector<uint> Context::copyPrimitive(const std::vector<uint> &UUIDs) {
    std::vector<uint> UUIDs_copy(UUIDs.size());
    size_t i = 0;
    for (uint UUID: UUIDs) {
        UUIDs_copy.at(i) = copyPrimitive(UUID);
        i++;
    }

    return UUIDs_copy;
}

uint Context::copyPrimitive(uint UUID) {
    if (primitives.find(UUID) == primitives.end()) {
        helios_runtime_error("ERROR (Context::copyPrimitive): UUID of " + std::to_string(UUID) + " not found in the context.");
    }

    PrimitiveType type = primitives.at(UUID)->getType();
    // The copy is a standalone primitive and belongs to no object. Inheriting the source's parent object ID made it claim a membership the object did not list, so the object never deleted or wrote it, and
    // deleting the object left the copy pointing at an ID that no longer existed. Context::copyObject() assigns the parent of each copy itself immediately after calling this, so nothing needs the inherited
    // value.
    const uint parentID = 0;
    bool textureoverride = primitives.at(UUID)->isTextureColorOverridden();

    if (type == PRIMITIVE_TYPE_PATCH) {
        Patch *p = getPatchPointer_private(UUID);
        const std::vector<vec2> &uv = p->getTextureUV();
        const vec2 &size = p->getSize();
        float solid_fraction = p->getArea() / (size.x * size.y);
        Patch *patch_new;
        if (!p->hasTexture()) {
            patch_new = (new Patch(p->getColorRGBA(), parentID, currentUUID));
            // A patch keeps its (u,v) coordinates when its texture is removed, and a normal map is placed on them
            if (uv.size() == 4) {
                patch_new->setTextureUV(uv);
            }
        } else {
            const std::string &texture_file = p->getTextureFile();
            if (uv.size() == 4) {
                patch_new = (new Patch(texture_file.c_str(), solid_fraction, parentID, currentUUID));
                patch_new->setTextureUV(uv);
            } else {
                patch_new = (new Patch(texture_file.c_str(), solid_fraction, parentID, currentUUID));
            }
            // Color will be preserved by copying the material below
        }
        float transform[16];
        p->getTransformationMatrix(transform);
        patch_new->setTransformationMatrix(transform);
        primitives[currentUUID] = patch_new;
    } else if (type == PRIMITIVE_TYPE_TRIANGLE) {
        const Triangle *p = getTrianglePointer_private(UUID);
        // A triangle keeps its (u,v) coordinates when its texture is removed, and a normal map is placed on them, so the vertices, coordinates and solid fraction are copied as stored.
        auto *tri_new = new Triangle(p->vertices[0], p->vertices[1], p->vertices[2], p->getColorRGBA(), parentID, currentUUID);
        std::copy(std::begin(p->uv), std::end(p->uv), std::begin(tri_new->uv));
        tri_new->has_uv = p->has_uv;
        tri_new->solid_fraction = p->solid_fraction;
        primitives[currentUUID] = tri_new;
    } else if (type == PRIMITIVE_TYPE_VOXEL) {
        Voxel *p = getVoxelPointer_private(UUID);
        Voxel *voxel_new;
        // if( !p->hasTexture() ){
        voxel_new = (new Voxel(p->getColorRGBA(), parentID, currentUUID));
        //}else{
        //  voxel_new = (new Voxel( p->getColorRGBA(), currentUUID ));
        /* \todo Texture-mapped voxels constructor here */
        //}
        float transform[16];
        p->getTransformationMatrix(transform);
        voxel_new->setTransformationMatrix(transform);
        primitives[currentUUID] = voxel_new;
    }

    // Set context pointer and copy material from source primitive
    Primitive *new_prim = getPrimitivePointer_private(currentUUID);
    new_prim->context_ptr = this;
    new_prim->materialID = primitives.at(UUID)->materialID;
    new_prim->color_texture_ID = primitives.at(UUID)->color_texture_ID;
    new_prim->spectral_class_map_ID = primitives.at(UUID)->spectral_class_map_ID;
    new_prim->spectral_palette_ID = primitives.at(UUID)->spectral_palette_ID;
    if (new_prim->spectral_class_map_ID != 0) {
        spectral_texture_revision.markModified(); // a primitive given a spectral texture (see getSpectralTextureRevision())
    }
    // Increment material reference count (another primitive now uses this material)
    materials[new_prim->materialID].reference_count++;

    copyPrimitiveData(UUID, currentUUID);

    if (textureoverride) {
        getPrimitivePointer_private(currentUUID)->overrideTextureColor();
    }

    currentUUID++;
    invalidateAllUUIDsCache();
    return currentUUID - 1;
}

Primitive *Context::getPrimitivePointer_private(uint UUID) const {
#ifdef HELIOS_DEBUG
    if (primitives.find(UUID) == primitives.end()) {
        helios_runtime_error("ERROR (Context::getPrimitivePointer_private): UUID of " + std::to_string(UUID) + " does not exist in the Context.");
    }
#endif
    return primitives.at(UUID);
}

bool Context::doesPrimitiveExist(uint UUID) const {
    return primitives.find(UUID) != primitives.end();
}

bool Context::doesPrimitiveExist(const std::vector<uint> &UUIDs) const {
    if (UUIDs.empty()) {
        return false;
    }
    for (uint UUID: UUIDs) {
        if (!doesPrimitiveExist(UUID)) {
            return false;
        }
    }
    return true;
}

namespace {
    //! Look up a primitive by UUID and confirm it is of the expected type before casting to that type
    /**
     * Both checks are made in every build type. They used to be made only in Debug builds, so a Release build given the UUID of a primitive of another type went on to dereference the null result of a
     * failed dynamic_cast. The lookup is made once and its result reused, so the checks add no hash lookup to the one the cast already needed.
     *
     * \param[in] primitives Primitives of the Context, keyed by UUID.
     * \param[in] UUID Unique universal identifier of the primitive.
     * \param[in] expected_type Type the primitive must have.
     * \param[in] method_name Name of the Context method to report in an error message.
     * \param[in] type_description Description of the expected type with its article (e.g. "a patch"), for the error message.
     * \return Pointer to the primitive as its concrete type.
     */
    template<typename PrimitiveClass>
    PrimitiveClass *getTypedPrimitivePointer(const std::unordered_map<uint, Primitive *> &primitives, uint UUID, PrimitiveType expected_type, const char *method_name, const char *type_description) {
        const auto primitive_iterator = primitives.find(UUID);
        if (primitive_iterator == primitives.end()) {
            helios_runtime_error("ERROR (Context::" + std::string(method_name) + "): UUID of " + std::to_string(UUID) + " does not exist in the Context.");
        }
        if (primitive_iterator->second->getType() != expected_type) {
            helios_runtime_error("ERROR (Context::" + std::string(method_name) + "): UUID of " + std::to_string(UUID) + " is not " + std::string(type_description) + ".");
        }
        return dynamic_cast<PrimitiveClass *>(primitive_iterator->second);
    }
} // namespace

Patch *Context::getPatchPointer_private(uint UUID) const {
    return getTypedPrimitivePointer<Patch>(primitives, UUID, PRIMITIVE_TYPE_PATCH, "getPatchPointer_private", "a patch");
}

helios::vec2 Context::getPatchSize(uint UUID) const {
    return getTypedPrimitivePointer<Patch>(primitives, UUID, PRIMITIVE_TYPE_PATCH, "getPatchSize", "a patch")->getSize();
}

helios::vec3 Context::getPatchCenter(uint UUID) const {
    return getTypedPrimitivePointer<Patch>(primitives, UUID, PRIMITIVE_TYPE_PATCH, "getPatchCenter", "a patch")->getCenter();
}

Triangle *Context::getTrianglePointer_private(uint UUID) const {
    return getTypedPrimitivePointer<Triangle>(primitives, UUID, PRIMITIVE_TYPE_TRIANGLE, "getTrianglePointer_private", "a triangle");
}

helios::vec3 Context::getTriangleVertex(uint UUID, uint number) const {
    if (number > 2) {
        helios_runtime_error("ERROR (Context::getTriangleVertex): Vertex index must be one of 0, 1, or 2.");
    }
    return getTypedPrimitivePointer<Triangle>(primitives, UUID, PRIMITIVE_TYPE_TRIANGLE, "getTriangleVertex", "a triangle")->getVertex(number);
}

void Context::setTriangleVertices(uint UUID, const helios::vec3 &vertex0, const helios::vec3 &vertex1, const helios::vec3 &vertex2) {
    getTypedPrimitivePointer<Triangle>(primitives, UUID, PRIMITIVE_TYPE_TRIANGLE, "setTriangleVertices", "a triangle")->setVertices(vertex0, vertex1, vertex2);
    const uint parent_ObjID = primitives.at(UUID)->getParentObjectID();
    if (parent_ObjID != 0 && doesObjectExist(parent_ObjID) && getObjectType(parent_ObjID) == OBJECT_TYPE_POLYMESH) {
        getPolymeshObjectPointer_private(parent_ObjID)->invalidateConnectedPieces();
    }
}

Voxel *Context::getVoxelPointer_private(uint UUID) const {
    return getTypedPrimitivePointer<Voxel>(primitives, UUID, PRIMITIVE_TYPE_VOXEL, "getVoxelPointer", "a voxel");
}

helios::vec3 Context::getVoxelSize(uint UUID) const {
    return getTypedPrimitivePointer<Voxel>(primitives, UUID, PRIMITIVE_TYPE_VOXEL, "getVoxelSize", "a voxel")->getSize();
}

helios::vec3 Context::getVoxelCenter(uint UUID) const {
    return getTypedPrimitivePointer<Voxel>(primitives, UUID, PRIMITIVE_TYPE_VOXEL, "getVoxelCenter", "a voxel")->getCenter();
}

size_t Context::getPrimitiveCount(bool include_hidden_primitives) const {
    if (include_hidden_primitives) {
        return primitives.size();
    } else {
        size_t count = 0;
        for (const auto &[UUID, primitive]: primitives) {
            if (!primitive->ishidden) {
                count++;
            }
        }
        return count;
    }
}

size_t Context::getTriangleCount(bool include_hidden_primitives) const {
    size_t count = 0;
    for (const auto &[UUID, primitive]: primitives) {
        if (primitive->getType() == PRIMITIVE_TYPE_TRIANGLE && (include_hidden_primitives || !primitive->ishidden)) {
            count++;
        }
    }
    return count;
}

size_t Context::getPatchCount(bool include_hidden_primitives) const {
    size_t count = 0;
    for (const auto &[UUID, primitive]: primitives) {
        if (primitive->getType() == PRIMITIVE_TYPE_PATCH && (include_hidden_primitives || !primitive->ishidden)) {
            count++;
        }
    }
    return count;
}

// ===== PRIMITIVE, PATCH, TRIANGLE, AND VOXEL CLASS METHODS =====
// Moved from Context.cpp

Primitive::~Primitive() = default;

uint Primitive::getUUID() const {
    return UUID;
}

PrimitiveType Primitive::getType() const {
    return prim_type;
}

void Primitive::setParentObjectID(uint objID) {
    parent_object_ID = objID;
}

uint Primitive::getParentObjectID() const {
    return parent_object_ID;
}

namespace {
    //! Translate an affine matrix by adding the shift to its translation column; a non-affine matrix is multiplied by the translation it stands in for
    void translateMatrix(float (&M)[16], const vec3 &shift) {
        if (M[12] == 0.f && M[13] == 0.f && M[14] == 0.f && M[15] == 1.f) {
            M[3] += shift.x;
            M[7] += shift.y;
            M[11] += shift.z;
        } else {
            float T[16];
            makeTranslationMatrix(shift, T);
            matmult(T, M, M);
        }
    }

    //! Image of a point under the affine part of a 4x4 matrix
    vec3 transformPoint(const float (&T)[16], const vec3 &v) {
        return {T[0] * v.x + T[1] * v.y + T[2] * v.z + T[3], T[4] * v.x + T[5] * v.y + T[6] * v.z + T[7], T[8] * v.x + T[9] * v.y + T[10] * v.z + T[11]};
    }
} // namespace

void Patch::getTransformationMatrix(float (&T)[16]) const {
    std::memcpy(T, transform, 16 * sizeof(float));
}

void Patch::setTransformationMatrix(float (&T)[16]) {
    std::memcpy(transform, T, 16 * sizeof(float));
    markShapeModified();
}

void Patch::applyMatrix_unlocked(const float (&T)[16]) {
    float product[16];
    matmult(T, transform, product);
    std::memcpy(transform, product, sizeof(product));
}

void Patch::translate_unlocked(const vec3 &shift) {
    translateMatrix(transform, shift);
}

void Voxel::getTransformationMatrix(float (&T)[16]) const {
    std::memcpy(T, transform, 16 * sizeof(float));
}

void Voxel::setTransformationMatrix(float (&T)[16]) {
    std::memcpy(transform, T, 16 * sizeof(float));
    markShapeModified();
}

void Voxel::applyMatrix_unlocked(const float (&T)[16]) {
    float product[16];
    matmult(T, transform, product);
    std::memcpy(transform, product, sizeof(product));
}

void Voxel::translate_unlocked(const vec3 &shift) {
    translateMatrix(transform, shift);
}

void Triangle::getTransformationMatrix(float (&T)[16]) const {
    // The affine matrix mapping the canonical vertices (0,0,0), (0,1,0) and (1,1,0) onto the vertices. Its third column only pads the matrix, as the canonical triangle has z = 0.
    const vec3 &v0 = vertices[0];
    const vec3 &v1 = vertices[1];
    const vec3 &v2 = vertices[2];
    T[0] = v2.x - v1.x;
    T[1] = v1.x - v0.x;
    T[2] = 1.f - v2.x;
    T[3] = v0.x;
    T[4] = v2.y - v1.y;
    T[5] = v1.y - v0.y;
    T[6] = 1.f - v2.y;
    T[7] = v0.y;
    T[8] = v2.z - v1.z;
    T[9] = v1.z - v0.z;
    T[10] = 1.f - v2.z;
    T[11] = v0.z;
    T[12] = 0.f;
    T[13] = 0.f;
    T[14] = 0.f;
    T[15] = 1.f;
}

void Triangle::setTransformationMatrix(float (&T)[16]) {
    float current[16];
    getTransformationMatrix(current);
    // Re-deriving the vertices from their own matrix would round them, so a matrix that was read back and set again leaves them untouched
    if (std::memcmp(current, T, sizeof(current)) != 0) {
        vertices[0] = transformPoint(T, make_vec3(0.f, 0.f, 0.f));
        vertices[1] = transformPoint(T, make_vec3(0.f, 1.f, 0.f));
        vertices[2] = transformPoint(T, make_vec3(1.f, 1.f, 0.f));
    }
    markShapeModified();
}

void Triangle::applyMatrix_unlocked(const float (&T)[16]) {
    for (vec3 &vertex: vertices) {
        vertex = transformPoint(T, vertex);
    }
}

void Triangle::translate_unlocked(const vec3 &shift) {
    for (vec3 &vertex: vertices) {
        vertex = vertex + shift;
    }
}

std::atomic<uint64_t> Primitive::modification_clock{1};

void Primitive::stampModification() {
    modification_stamp = modification_clock.load(std::memory_order_relaxed);
}

void Primitive::markDirty() {
    dirty_flag = true;
    stampModification();
    if (context_ptr != nullptr) {
        context_ptr->geometry_revision.markModified();
    }
}

void Primitive::markShapeModified() {
    markDirty();
    if (context_ptr != nullptr) {
        context_ptr->shape_revision.markModified();
    }
}

float Patch::getArea() const {
    const vec2 &size = getSize();

    return size.x * size.y * solid_fraction;
}

float Triangle::getArea() const {
    float area = calculateTriangleArea(vertices[0], vertices[1], vertices[2]);

    return area * solid_fraction;
}

float Voxel::getArea() const {
    const vec3 size(transform[0], transform[5], transform[10]);

    return 2.f * size.x * size.y + 2.f * size.x * size.z + 2.f * size.y * size.z;
}

vec3 Patch::getNormal() const {
    return normalize(make_vec3(transform[2], transform[6], transform[10]));
}

vec3 Triangle::getNormal() const {
    return normalize(cross(vertices[1] - vertices[0], vertices[2] - vertices[1]));
}

vec3 Voxel::getNormal() const {
    return nullorigin;
}

std::vector<vec3> Patch::getVertices() const {
    std::vector<vec3> vertices(4);

    const std::vector<vec3> Y = {{-0.5f, -0.5f, 0.f}, {0.5f, -0.5f, 0.f}, {0.5f, 0.5f, 0.f}, {-0.5f, 0.5f, 0.f}};

    for (int i = 0; i < 4; i++) {
        vertices[i].x = transform[0] * Y[i].x + transform[1] * Y[i].y + transform[2] * Y[i].z + transform[3];
        vertices[i].y = transform[4] * Y[i].x + transform[5] * Y[i].y + transform[6] * Y[i].z + transform[7];
        vertices[i].z = transform[8] * Y[i].x + transform[9] * Y[i].y + transform[10] * Y[i].z + transform[11];
    }
    return vertices;
}

std::vector<vec3> Triangle::getVertices() const {
    return {vertices[0], vertices[1], vertices[2]};
}

std::vector<vec3> Voxel::getVertices() const {
    std::vector<vec3> vertices(8);

    const std::vector<vec3> Y = {{-0.5f, -0.5f, -0.5f}, {0.5f, -0.5f, -0.5f}, {0.5f, 0.5f, -0.5f}, {-0.5f, 0.5f, -0.5f}, {-0.5f, -0.5f, 0.5f}, {0.5f, -0.5f, 0.5f}, {0.5f, 0.5f, 0.5f}, {-0.5f, 0.5f, 0.5f}};


    for (int i = 0; i < 8; i++) {
        vertices[i].x = transform[0] * Y[i].x + transform[1] * Y[i].y + transform[2] * Y[i].z + transform[3];
        vertices[i].y = transform[4] * Y[i].x + transform[5] * Y[i].y + transform[6] * Y[i].z + transform[7];
        vertices[i].z = transform[8] * Y[i].x + transform[9] * Y[i].y + transform[10] * Y[i].z + transform[11];
    }
    return vertices;
}

RGBcolor Primitive::getColor() const {
    if (context_ptr == nullptr) {
        helios_runtime_error("ERROR (Primitive::getColor): Primitive not associated with a Context. Use Context::getPrimitiveColor() instead.");
    }
    const Material &mat = context_ptr->materials.at(materialID);
    return {mat.color.r, mat.color.g, mat.color.b};
}

RGBcolor Primitive::getColorRGB() const {
    if (context_ptr == nullptr) {
        helios_runtime_error("ERROR (Primitive::getColorRGB): Primitive not associated with a Context. Use Context::getPrimitiveColor() instead.");
    }
    const Material &mat = context_ptr->materials.at(materialID);
    return {mat.color.r, mat.color.g, mat.color.b};
}

RGBAcolor Primitive::getColorRGBA() const {
    if (context_ptr == nullptr) {
        helios_runtime_error("ERROR (Primitive::getColorRGBA): Primitive not associated with a Context. Use Context::getPrimitiveColorRGBA() instead.");
    }
    const Material &mat = context_ptr->materials.at(materialID);
    return mat.color;
}

void Primitive::setColor(const helios::RGBcolor &newcolor) {
    if (context_ptr == nullptr) {
        helios_runtime_error("ERROR (Primitive::setColor): Primitive not associated with a Context. Use Context::setPrimitiveColor() instead.");
    }
    // Other primitives may obtain this primitive's material by its label, so it is not edited in place
    Context::MaterialAppearance appearance = Context::getMaterialAppearance(context_ptr->materials.at(materialID));
    appearance.color = make_RGBAcolor(newcolor, 1.f);
    context_ptr->setPrimitiveAppearance(this, appearance);
}

void Primitive::setColor(const helios::RGBAcolor &newcolor) {
    if (context_ptr == nullptr) {
        helios_runtime_error("ERROR (Primitive::setColor): Primitive not associated with a Context. Use Context::setPrimitiveColor() instead.");
    }
    // Other primitives may obtain this primitive's material by its label, so it is not edited in place
    Context::MaterialAppearance appearance = Context::getMaterialAppearance(context_ptr->materials.at(materialID));
    appearance.color = newcolor;
    context_ptr->setPrimitiveAppearance(this, appearance);
}

bool Primitive::hasTexture() const {
    if (context_ptr == nullptr) {
        helios_runtime_error("ERROR (Primitive::hasTexture): Primitive not associated with a Context.");
    }
    const Material &mat = context_ptr->materials.at(materialID);
    return !mat.texture_file.empty();
}

std::string Primitive::getTextureFile() const {
    if (context_ptr == nullptr) {
        helios_runtime_error("ERROR (Primitive::getTextureFile): Primitive not associated with a Context. Use Context::getPrimitiveTextureFile() instead.");
    }
    const Material &mat = context_ptr->materials.at(materialID);
    return mat.texture_file;
}

void Primitive::setTextureFile(const char *texture) {
    if (context_ptr == nullptr) {
        helios_runtime_error("ERROR (Primitive::setTextureFile): Primitive not associated with a Context. Use Context::setPrimitiveTextureFile() instead.");
    }
    // Other primitives may obtain this primitive's material by its label, so it is not edited in place
    Context::MaterialAppearance appearance = Context::getMaterialAppearance(context_ptr->materials.at(materialID));
    appearance.texture_file = texture;
    context_ptr->setPrimitiveAppearance(this, appearance);
}

std::vector<vec2> Primitive::getTextureUV() const {
    return {};
}

void Primitive::setTextureUV(const std::vector<vec2> &a_uv) {
    // A voxel has no surface to map a texture onto
    (void) a_uv;
    markShapeModified();
}

std::vector<vec2> Patch::getTextureUV() const {
    return uv;
}

void Patch::setTextureUV(const std::vector<vec2> &a_uv) {
    uv = a_uv;
    markShapeModified();
}

std::vector<vec2> Triangle::getTextureUV() const {
    if (!has_uv) {
        return {};
    }
    return {uv[0], uv[1], uv[2]};
}

void Triangle::setTextureUV(const std::vector<vec2> &a_uv) {
    assignUV(a_uv, false);
    markShapeModified();
}

void Triangle::assignUV(const std::vector<vec2> &a_uv, bool clamp_to_one) {
    if (a_uv.empty()) {
        has_uv = false;
        return;
    }
    if (a_uv.size() != 3) {
        helios_runtime_error("ERROR (Triangle::setTextureUV): A triangle takes 3 (u,v) texture coordinates, one per vertex, but " + std::to_string(a_uv.size()) + " were given for primitive " + std::to_string(UUID) + ".");
    }
    for (int i = 0; i < 3; i++) {
        uv[i] = a_uv[i];
        if (clamp_to_one) {
            uv[i].x = std::min(uv[i].x, 1.f);
            uv[i].y = std::min(uv[i].y, 1.f);
        }
    }
    has_uv = true;
}

void Primitive::overrideTextureColor() {
    if (context_ptr == nullptr) {
        helios_runtime_error("ERROR (Primitive::overrideTextureColor): Primitive not associated with a Context. Use Context::overridePrimitiveTextureColor() instead.");
    }
    // Other primitives may obtain this primitive's material by its label, so it is not edited in place
    Context::MaterialAppearance appearance = Context::getMaterialAppearance(context_ptr->materials.at(materialID));
    appearance.texture_color_overridden = true;
    context_ptr->setPrimitiveAppearance(this, appearance);
}

void Primitive::useTextureColor() {
    if (context_ptr == nullptr) {
        helios_runtime_error("ERROR (Primitive::useTextureColor): Primitive not associated with a Context. Use Context::usePrimitiveTextureColor() instead.");
    }
    // Other primitives may obtain this primitive's material by its label, so it is not edited in place
    Context::MaterialAppearance appearance = Context::getMaterialAppearance(context_ptr->materials.at(materialID));
    appearance.texture_color_overridden = false;
    context_ptr->setPrimitiveAppearance(this, appearance);
}

bool Primitive::isTextureColorOverridden() const {
    if (context_ptr == nullptr) {
        helios_runtime_error("ERROR (Primitive::isTextureColorOverridden): Primitive not associated with a Context. Use Context::isPrimitiveTextureColorOverridden() instead.");
    }
    const Material &mat = context_ptr->materials.at(materialID);
    return mat.texture_color_overridden;
}

float Primitive::getSolidFraction() const {
    return solid_fraction;
}

void Primitive::setSolidFraction(float solidFraction) {
    solid_fraction = solidFraction;
    markShapeModified();
}

bool Triangle::edgeFunction(const helios::vec2 &a, const helios::vec2 &b, const helios::vec2 &c) {
    return ((c.y - a.y) * (b.x - a.x) - (c.x - a.x) * (b.y - a.y) >= 0);
}

void Triangle::setVertices(const helios::vec3 &vertex0, const helios::vec3 &vertex1, const helios::vec3 &vertex2) {
    vertices[0] = vertex0;
    vertices[1] = vertex1;
    vertices[2] = vertex2;
    markShapeModified();
}

void Primitive::syncParentObjectAfterTransform() const {
    // A deformable parent object may keep geometry of its own that must follow the primitive. For a Polymesh this is the indexed face set: the mesh vertices this facet references are updated so that faces
    // sharing them move too, which is what keeps a deformed mesh welded instead of tearing it apart.
    if (parent_object_ID == 0 || context_ptr == nullptr || !context_ptr->doesObjectExist(parent_object_ID)) {
        return;
    }
    if (context_ptr->getObjectType(parent_object_ID) == helios::OBJECT_TYPE_POLYMESH) {
        context_ptr->getPolymeshObjectPointer_private(parent_object_ID)->syncVerticesFromPrimitive(UUID);
    }
}

bool Primitive::isTransformLockedByParentObject() const {
    if (parent_object_ID == 0) {
        return false;
    }
    if (context_ptr == nullptr || !context_ptr->doesObjectExist(parent_object_ID)) {
        return false;
    }
    // A deformable object (currently only Polymesh) imposes no shape constraint that an individual primitive transformation could violate.
    return !context_ptr->getObjectPointer_private(parent_object_ID)->isDeformable();
}

void Primitive::applyTransform(float (&T)[16]) {
    if (isTransformLockedByParentObject()) {
        static bool compound_transform_warning_shown = false;
        if (!compound_transform_warning_shown) {
            std::cerr << "WARNING (Primitive::applyTransform): Cannot transform individual primitives within a compound object. Use the setter function for objects." << std::endl;
            compound_transform_warning_shown = true;
        }
        return;
    }

    applyMatrix_unlocked(T);
    markShapeModified();
    syncParentObjectAfterTransform();
}

void Primitive::scale(const vec3 &S) {
    if (isTransformLockedByParentObject()) {
        static bool compound_scale_warning_shown = false;
        if (!compound_scale_warning_shown) {
            std::cerr << "WARNING (Primitive::scale): Cannot scale individual primitives within a compound object. Use the setter function for objects." << std::endl;
            compound_scale_warning_shown = true;
        }
        return;
    }
    if (S.x == 0 || S.y == 0 || S.z == 0) {
        helios_runtime_error("ERROR (Primitive::scale): Scaling factor cannot be zero.");
    } else if (S.x == 1 && S.y == 1 && S.z == 1) {
        return;
    }

    float T[16];
    makeScaleMatrix(S, T);
    applyMatrix_unlocked(T);
    markShapeModified();
    syncParentObjectAfterTransform();
}

void Primitive::scale(const vec3 &S, const vec3 &point) {
    if (isTransformLockedByParentObject()) {
        static bool compound_scale_point_warning_shown = false;
        if (!compound_scale_point_warning_shown) {
            std::cerr << "WARNING (Primitive::scale): Cannot scale individual primitives within a compound object. Use the setter function for objects." << std::endl;
            compound_scale_point_warning_shown = true;
        }
        return;
    }
    if (S.x == 0 || S.y == 0 || S.z == 0) {
        helios_runtime_error("ERROR (Primitive::scale): Scaling factor cannot be zero.");
    } else if (S.x == 1 && S.y == 1 && S.z == 1) {
        return;
    }

    float T[16];
    makeScaleMatrix(S, point, T);
    applyMatrix_unlocked(T);
    markShapeModified();
    syncParentObjectAfterTransform();
}

void Primitive::translate(const helios::vec3 &shift) {
    if (isTransformLockedByParentObject()) {
        static bool compound_translate_warning_shown = false;
        if (!compound_translate_warning_shown) {
            std::cerr << "WARNING (Primitive::translate): Cannot translate individual primitives within a compound object. Use the setter function for objects." << std::endl;
            compound_translate_warning_shown = true;
        }
        return;
    }

    if (shift == nullorigin) {
        return;
    }

    float T[16];
    makeTranslationMatrix(shift, T);
    applyMatrix_unlocked(T);
    markShapeModified();
    syncParentObjectAfterTransform();
}

void Patch::rotate(float rotation_radians, const char *rotation_axis_xyz_string) {
    if (isTransformLockedByParentObject()) {
        static bool patch_rotate_axis_warning_shown = false;
        if (!patch_rotate_axis_warning_shown) {
            std::cerr << "WARNING (Patch::rotate): Cannot rotate individual primitives within a compound object. Use the setter function for objects." << std::endl;
            patch_rotate_axis_warning_shown = true;
        }
        return;
    }
    if (rotation_radians == 0) {
        return;
    }

    if (strcmp(rotation_axis_xyz_string, "z") == 0) {
        float Rz[16];
        makeRotationMatrix(rotation_radians, "z", Rz);
        applyMatrix_unlocked(Rz);
    } else if (strcmp(rotation_axis_xyz_string, "y") == 0) {
        float Ry[16];
        makeRotationMatrix(rotation_radians, "y", Ry);
        applyMatrix_unlocked(Ry);
    } else if (strcmp(rotation_axis_xyz_string, "x") == 0) {
        float Rx[16];
        makeRotationMatrix(rotation_radians, "x", Rx);
        applyMatrix_unlocked(Rx);
    } else {
        helios_runtime_error("ERROR (Patch::rotate): Rotation axis should be one of x, y, or z.");
    }
    markShapeModified();
    syncParentObjectAfterTransform();
}

void Patch::rotate(float rotation_radians, const helios::vec3 &rotation_axis_vector) {
    if (isTransformLockedByParentObject()) {
        static bool patch_rotate_vec_warning_shown = false;
        if (!patch_rotate_vec_warning_shown) {
            std::cerr << "WARNING (Patch::rotate): Cannot rotate individual primitives within a compound object. Use the setter function for objects." << std::endl;
            patch_rotate_vec_warning_shown = true;
        }
        return;
    }
    if (rotation_radians == 0) {
        return;
    }

    float R[16];
    makeRotationMatrix(rotation_radians, rotation_axis_vector, R);
    applyMatrix_unlocked(R);
    markShapeModified();
    syncParentObjectAfterTransform();
}

void Patch::rotate(float rotation_radians, const helios::vec3 &origin, const helios::vec3 &rotation_axis_vector) {
    if (isTransformLockedByParentObject()) {
        static bool patch_rotate_origin_warning_shown = false;
        if (!patch_rotate_origin_warning_shown) {
            std::cerr << "WARNING (Patch::rotate): Cannot rotate individual primitives within a compound object. Use the setter function for objects." << std::endl;
            patch_rotate_origin_warning_shown = true;
        }
        return;
    }
    if (rotation_radians == 0) {
        return;
    }

    float R[16];
    makeRotationMatrix(rotation_radians, origin, rotation_axis_vector, R);
    applyMatrix_unlocked(R);
    markShapeModified();
    syncParentObjectAfterTransform();
}

void Triangle::rotate(float rotation_radians, const char *rotation_axis_xyz_string) {
    if (isTransformLockedByParentObject()) {
        static bool triangle_rotate_axis_warning_shown = false;
        if (!triangle_rotate_axis_warning_shown) {
            std::cerr << "WARNING (Triangle::rotate): Cannot rotate individual primitives within a compound object. Use the setter function for objects." << std::endl;
            triangle_rotate_axis_warning_shown = true;
        }
        return;
    }
    if (rotation_radians == 0) {
        return;
    }

    if (strcmp(rotation_axis_xyz_string, "z") == 0) {
        float Rz[16];
        makeRotationMatrix(rotation_radians, "z", Rz);
        applyMatrix_unlocked(Rz);
    } else if (strcmp(rotation_axis_xyz_string, "y") == 0) {
        float Ry[16];
        makeRotationMatrix(rotation_radians, "y", Ry);
        applyMatrix_unlocked(Ry);
    } else if (strcmp(rotation_axis_xyz_string, "x") == 0) {
        float Rx[16];
        makeRotationMatrix(rotation_radians, "x", Rx);
        applyMatrix_unlocked(Rx);
    } else {
        helios_runtime_error("ERROR (Triangle::rotate): Rotation axis should be one of x, y, or z.");
    }
    markShapeModified();
    syncParentObjectAfterTransform();
}

void Triangle::rotate(float rotation_radians, const helios::vec3 &rotation_axis_vector) {
    if (isTransformLockedByParentObject()) {
        static bool triangle_rotate_vec_warning_shown = false;
        if (!triangle_rotate_vec_warning_shown) {
            std::cerr << "WARNING (Triangle::rotate): Cannot rotate individual primitives within a compound object. Use the setter function for objects." << std::endl;
            triangle_rotate_vec_warning_shown = true;
        }
        return;
    }
    if (rotation_radians == 0) {
        return;
    }

    float R[16];
    makeRotationMatrix(rotation_radians, rotation_axis_vector, R);
    applyMatrix_unlocked(R);
    markShapeModified();
    syncParentObjectAfterTransform();
}

void Triangle::rotate(float rotation_radians, const helios::vec3 &origin, const helios::vec3 &rotation_axis_vector) {
    if (isTransformLockedByParentObject()) {
        static bool triangle_rotate_origin_warning_shown = false;
        if (!triangle_rotate_origin_warning_shown) {
            std::cerr << "WARNING (Triangle::rotate): Cannot rotate individual primitives within a compound object. Use the setter function for objects." << std::endl;
            triangle_rotate_origin_warning_shown = true;
        }
        return;
    }
    if (rotation_radians == 0) {
        return;
    }

    float R[16];
    makeRotationMatrix(rotation_radians, origin, rotation_axis_vector, R);
    applyMatrix_unlocked(R);
    markShapeModified();
    syncParentObjectAfterTransform();
}

void Voxel::rotate(float rotation_radians, const char *rotation_axis_xyz_string) {
    if (isTransformLockedByParentObject()) {
        static bool voxel_compound_rotate_warning_shown = false;
        if (!voxel_compound_rotate_warning_shown) {
            std::cerr << "WARNING (Voxel::rotate): Cannot rotate individual primitives within a compound object. Use the setter function for objects." << std::endl;
            voxel_compound_rotate_warning_shown = true;
        }
        return;
    }
    if (rotation_radians == 0) {
        return;
    }

    if (strcmp(rotation_axis_xyz_string, "z") != 0) {
        if (strcmp(rotation_axis_xyz_string, "x") != 0 && strcmp(rotation_axis_xyz_string, "y") != 0) {
            helios_runtime_error("ERROR (Voxel::rotate): Rotation axis should be one of x, y, or z.");
        }
        static bool voxel_rotate_axis_warning_shown = false;
        if (!voxel_rotate_axis_warning_shown) {
            std::cerr << "WARNING (Voxel::rotate) - Voxels can only be rotated about the z-axis. Ignoring this call to rotate()." << std::endl;
            voxel_rotate_axis_warning_shown = true;
        }
        return;
    }

    float Rz[16];
    makeRotationMatrix(rotation_radians, "z", Rz);
    applyMatrix_unlocked(Rz);
    markShapeModified();
    syncParentObjectAfterTransform();
}

void Voxel::rotate(float rotation_radians, const helios::vec3 &rotation_axis_vector) {
    static bool voxel_rotate_vec3_warning_shown = false;
    if (!voxel_rotate_vec3_warning_shown) {
        std::cerr << "WARNING (Voxel::rotate) - Voxels can only be rotated about the z-axis. Ignoring this call to rotate()." << std::endl;
        voxel_rotate_vec3_warning_shown = true;
    }
}

void Voxel::rotate(float rotation_radians, const helios::vec3 &origin, const helios::vec3 &rotation_axis_vector) {
    static bool voxel_rotate_vec3_origin_warning_shown = false;
    if (!voxel_rotate_vec3_origin_warning_shown) {
        std::cerr << "WARNING (Voxel::rotate) - Voxels can only be rotated about the z-axis. Ignoring this call to rotate()." << std::endl;
        voxel_rotate_vec3_origin_warning_shown = true;
    }
}

Patch::Patch(const RGBAcolor &a_color, uint a_parent_objID, uint a_UUID) {
    makeIdentityMatrix(transform);

    assert(a_color.r >= 0 && a_color.r <= 1 && a_color.g >= 0 && a_color.g <= 1 && a_color.b >= 0 && a_color.b <= 1);
    parent_object_ID = a_parent_objID;
    UUID = a_UUID;
    prim_type = PRIMITIVE_TYPE_PATCH;
    solid_fraction = 1.f;
    materialID = 0; // Will be set by Context after construction
    context_ptr = nullptr; // Will be set by Context after construction
    dirty_flag = true;
}

Patch::Patch(const char *a_texturefile, float a_solid_fraction, uint a_parent_objID, uint a_UUID) {
    makeIdentityMatrix(transform);

    parent_object_ID = a_parent_objID;
    UUID = a_UUID;
    prim_type = PRIMITIVE_TYPE_PATCH;
    solid_fraction = a_solid_fraction;
    materialID = 0; // Will be set by Context after construction
    context_ptr = nullptr; // Will be set by Context after construction
    dirty_flag = true;
}

Patch::Patch(const char *a_texturefile, const std::vector<helios::vec2> &a_uv, std::map<std::string, Texture> &textures, uint a_parent_objID, uint a_UUID) {
    makeIdentityMatrix(transform);

    parent_object_ID = a_parent_objID;
    UUID = a_UUID;
    prim_type = PRIMITIVE_TYPE_PATCH;

    uv = a_uv;
    for (auto &uv_vert: uv) {
        uv_vert.x = std::min(uv_vert.x, 1.f);
        uv_vert.y = std::min(uv_vert.y, 1.f);
    }

    solid_fraction = textures.at(a_texturefile).getSolidFraction(uv);
    materialID = 0; // Will be set by Context after construction
    context_ptr = nullptr; // Will be set by Context after construction
    dirty_flag = true;
}

helios::vec2 Patch::getSize() const {
    const std::vector<vec3> &vertices = getVertices();
    float l = (vertices.at(1) - vertices.at(0)).magnitude();
    float w = (vertices.at(3) - vertices.at(0)).magnitude();
    return {l, w};
}

helios::vec3 Patch::getCenter() const {
    return make_vec3(transform[3], transform[7], transform[11]);
}

Triangle::Triangle(const helios::vec3 &a_vertex0, const helios::vec3 &a_vertex1, const helios::vec3 &a_vertex2, const helios::RGBAcolor &a_color, uint a_parent_objID, uint a_UUID) {
    vertices[0] = a_vertex0;
    vertices[1] = a_vertex1;
    vertices[2] = a_vertex2;
    parent_object_ID = a_parent_objID;
    UUID = a_UUID;
    prim_type = PRIMITIVE_TYPE_TRIANGLE;
    solid_fraction = 1.f;
    materialID = 0; // Will be set by Context after construction
    context_ptr = nullptr; // Will be set by Context after construction
    dirty_flag = true;
}

Triangle::Triangle(const helios::vec3 &a_vertex0, const helios::vec3 &a_vertex1, const helios::vec3 &a_vertex2, const char *a_texturefile, const std::vector<helios::vec2> &a_uv, float solid_fraction, uint a_parent_objID, uint a_UUID) {
    vertices[0] = a_vertex0;
    vertices[1] = a_vertex1;
    vertices[2] = a_vertex2;
    parent_object_ID = a_parent_objID;
    UUID = a_UUID;
    prim_type = PRIMITIVE_TYPE_TRIANGLE;

    assignUV(a_uv, false);
    this->solid_fraction = solid_fraction;
    materialID = 0; // Will be set by Context after construction
    context_ptr = nullptr; // Will be set by Context after construction
    dirty_flag = true;
}

Triangle::Triangle(const helios::vec3 &a_vertex0, const helios::vec3 &a_vertex1, const helios::vec3 &a_vertex2, const char *a_texturefile, const std::vector<helios::vec2> &a_uv, std::map<std::string, Texture> &textures, uint a_parent_objID,
                   uint a_UUID) {
    vertices[0] = a_vertex0;
    vertices[1] = a_vertex1;
    vertices[2] = a_vertex2;
    parent_object_ID = a_parent_objID;
    UUID = a_UUID;
    prim_type = PRIMITIVE_TYPE_TRIANGLE;

    assignUV(a_uv, true);
    solid_fraction = textures.at(a_texturefile).getSolidFraction(getTextureUV());
    materialID = 0; // Will be set by Context after construction
    context_ptr = nullptr; // Will be set by Context after construction
    dirty_flag = true;
}

vec3 Triangle::getVertex(int vertex_index) const {
    if (vertex_index < 0 || vertex_index > 2) {
        helios_runtime_error("ERROR (Context::getVertex): vertex index must be 1, 2, or 3.");
    }

    return vertices[vertex_index];
}

vec3 Triangle::getCenter() const {
    return (vertices[0] + vertices[1] + vertices[2]) / 3.f;
}

Voxel::Voxel(const RGBAcolor &a_color, uint a_parent_objID, uint a_UUID) {
    makeIdentityMatrix(transform);

    assert(a_color.r >= 0 && a_color.r <= 1 && a_color.g >= 0 && a_color.g <= 1 && a_color.b >= 0 && a_color.b <= 1);
    solid_fraction = 1.f;
    parent_object_ID = a_parent_objID;
    UUID = a_UUID;
    prim_type = PRIMITIVE_TYPE_VOXEL;
    materialID = 0; // Will be set by Context after construction
    context_ptr = nullptr; // Will be set by Context after construction
    dirty_flag = true;
}

float Voxel::getVolume() {
    const vec3 &size = getSize();

    return size.x * size.y * size.z;
}

vec3 Voxel::getCenter() const {
    return make_vec3(transform[3], transform[7], transform[11]);
}

vec3 Voxel::getSize() const {
    vec3 n0(0, 0, 0), nx(1, 0, 0), ny(0, 1, 0), nz(0, 0, 1);
    vec3 n0_T, nx_T, ny_T, nz_T;

    vecmult(transform, n0, n0_T);
    vecmult(transform, nx, nx_T);
    vecmult(transform, ny, ny_T);
    vecmult(transform, nz, nz_T);

    float x = (nx_T - n0_T).magnitude();
    float y = (ny_T - n0_T).magnitude();
    float z = (nz_T - n0_T).magnitude();

    return {x, y, z};
}
