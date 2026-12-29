/** \file "PlantPhysics.cpp" Adds plants from the plant architecture plug-in to the physics engine.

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

#include "PlantPhysics.h"

#include <mujoco/mujoco.h>

using namespace helios;

namespace {

    void quaternionToMatrix(float qw, float qx, float qy, float qz, mjtNum (&R)[9]) {
        mjtNum quat[4] = {qw, qx, qy, qz};
        mju_normalize4(quat);
        mju_quat2Mat(R, quat);
    }

    // Rotate a vector by the transpose of a row-major rotation matrix (world frame to body frame)
    vec3 rotateToBodyFrame(const mjtNum (&R)[9], const vec3 &v) {
        return make_vec3(float(R[0] * v.x + R[3] * v.y + R[6] * v.z), float(R[1] * v.x + R[4] * v.y + R[7] * v.z), float(R[2] * v.x + R[5] * v.y + R[8] * v.z));
    }

    vec3 rotateToWorldFrame(const mjtNum (&R)[9], const vec3 &v) {
        return make_vec3(float(R[0] * v.x + R[1] * v.y + R[2] * v.z), float(R[3] * v.x + R[4] * v.y + R[5] * v.z), float(R[6] * v.x + R[7] * v.y + R[8] * v.z));
    }

    // Distance from a point to the axis segment of a plant link (the link origin itself for organ links)
    float distanceToLink(const PlantArticulationLink &link, const vec3 &point) {
        mjtNum R[9];
        quaternionToMatrix(link.qw, link.qx, link.qy, link.qz, R);
        vec3 axis = make_vec3(float(R[2]), float(R[5]), float(R[8]));
        vec3 start = link.position - axis * link.half_length;
        float segment_length = 2.f * link.half_length;
        float t = segment_length > 0.f ? std::clamp((point - start) * axis, 0.f, segment_length) : 0.f;
        return (point - (start + axis * t)).magnitude();
    }

    uint findNearestLink(const std::vector<PlantArticulationLink> &links, const vec3 &point) {
        uint nearest_link = 0;
        float nearest_distance = std::numeric_limits<float>::max();
        for (uint i = 0; i < links.size(); i++) {
            float distance = distanceToLink(links[i], point);
            if (distance < nearest_distance) {
                nearest_distance = distance;
                nearest_link = i;
            }
        }
        return nearest_link;
    }

    PhysicsCollisionShape makeShape(PhysicsShapeType type, const RGBcolor &color) {
        PhysicsCollisionShape shape;
        shape.type = type;
        shape.color = color;
        return shape;
    }

    // Fit the collision shapes of a fruit, leaf, or flower to its vertices, expressed in the link frame
    void addOrganShapes(PhysicsLink &physics_link, const PlantArticulationLink &link, const Context &context, const PlantPhysicsParameters &params) {
        mjtNum R_link[9];
        quaternionToMatrix(link.qw, link.qx, link.qy, link.qz, R_link);

        // Corners of each facet. A segment of a divided leaf has only its own part of the blade.
        std::vector<std::vector<vec3>> facets;
        if (link.leaf_segment_count > 1) {
            for (size_t i = 0; i + 2 < link.segment_triangles.size(); i += 3) {
                facets.push_back({link.segment_triangles[i], link.segment_triangles[i + 1], link.segment_triangles[i + 2]});
            }
        } else {
            for (uint UUID: context.getObjectPrimitiveUUIDs(link.source_objID)) {
                facets.emplace_back();
                for (const vec3 &vertex: context.getPrimitiveVertices(UUID)) {
                    facets.back().push_back(rotateToBodyFrame(R_link, vertex - link.position));
                }
            }
        }
        std::vector<vec3> vertices;
        for (const std::vector<vec3> &corners: facets) {
            vertices.insert(vertices.end(), corners.begin(), corners.end());
        }

        if (link.type == ARTICULATION_LINK_FRUIT) {
            vec3 lower = vertices.front();
            vec3 upper = vertices.front();
            for (const vec3 &v: vertices) {
                lower = make_vec3(std::min(lower.x, v.x), std::min(lower.y, v.y), std::min(lower.z, v.z));
                upper = make_vec3(std::max(upper.x, v.x), std::max(upper.y, v.y), std::max(upper.z, v.z));
            }
            vec3 extent = upper - lower;
            PhysicsCollisionShape sphere = makeShape(PHYSICS_SHAPE_SPHERE, make_RGBcolor(0.75f, 0.1f, 0.1f));
            sphere.size.x = (extent.x + extent.y + extent.z) / 6.f;
            sphere.position = 0.5f * (lower + upper);
            physics_link.shapes.push_back(sphere);
        } else if (params.leaf_collision_shape == "triangles") {
            // A thin prism for every triangle of the blade, so that the collision shape follows a folded or curved blade
            const float half_thickness = 0.5f * params.leaf_collision_thickness;
            for (const std::vector<vec3> &corners: facets) {
                for (size_t k = 1; k + 1 < corners.size(); k++) {
                    vec3 normal = cross(corners[k] - corners[0], corners[k + 1] - corners[0]);
                    if (normal.magnitude() < 1e-12f) {
                        continue;
                    }
                    normal.normalize();
                    PhysicsCollisionShape prism = makeShape(PHYSICS_SHAPE_CONVEX_MESH, make_RGBcolor(0.3f, 0.6f, 0.2f));
                    for (const vec3 &corner: {corners[0], corners[k], corners[k + 1]}) {
                        for (float side: {-1.f, 1.f}) {
                            prism.mesh_vertices.push_back(corner + side * half_thickness * normal);
                        }
                    }
                    physics_link.shapes.push_back(std::move(prism));
                }
            }
        } else {
            // Thin box or ellipsoid along the principal axes of the leaf blade
            mjtNum covariance[9] = {0};
            vec3 mean = make_vec3(0, 0, 0);
            for (const vec3 &v: vertices) {
                mean = mean + v;
            }
            mean = mean / float(vertices.size());
            for (const vec3 &v: vertices) {
                vec3 d = v - mean;
                mjtNum dv[3] = {d.x, d.y, d.z};
                for (int r = 0; r < 3; r++) {
                    for (int c = 0; c < 3; c++) {
                        covariance[3 * r + c] += dv[r] * dv[c];
                    }
                }
            }
            mjtNum eigenvalues[3], eigenvectors[9], principal_quat[4];
            mju_eig3(eigenvalues, eigenvectors, principal_quat, covariance);
            mjtNum R_principal[9];
            mju_quat2Mat(R_principal, principal_quat);

            vec3 lower = make_vec3(1e30f, 1e30f, 1e30f);
            vec3 upper = make_vec3(-1e30f, -1e30f, -1e30f);
            for (const vec3 &v: vertices) {
                vec3 p = rotateToBodyFrame(R_principal, v);
                lower = make_vec3(std::min(lower.x, p.x), std::min(lower.y, p.y), std::min(lower.z, p.z));
                upper = make_vec3(std::max(upper.x, p.x), std::max(upper.y, p.y), std::max(upper.z, p.z));
            }
            vec3 half_size = 0.5f * (upper - lower);
            // mju_eig3 sorts eigenvalues in decreasing order, so the third principal axis is the leaf normal
            half_size.z = 0.5f * params.leaf_collision_thickness;
            half_size.x = std::max(half_size.x, half_size.z);
            half_size.y = std::max(half_size.y, half_size.z);

            PhysicsCollisionShape blade = makeShape(params.leaf_collision_shape == "box" ? PHYSICS_SHAPE_BOX : PHYSICS_SHAPE_ELLIPSOID, make_RGBcolor(0.3f, 0.6f, 0.2f));
            blade.size = half_size;
            blade.position = rotateToWorldFrame(R_principal, 0.5f * (lower + upper));
            for (int k = 0; k < 4; k++) {
                blade.orientation[k] = principal_quat[k];
            }
            physics_link.shapes.push_back(blade);
        }
    }

    // Stem, petiole, and peduncle segments meeting at or near the same node overlap there by construction: a branch
    // starts inside the stem it grows from, and short segments overlap their neighbors. Those pairs are excluded when
    // they are within a few links of each other. Leaves, fruit, and flowers are excluded only from the link they hang
    // from and whatever else meets them at their point of attachment, so they are kept out of the stems and of each other.
    // Something at the point an organ turns about cannot be cleared by turning it, so a contact there would push without
    // end: this is a neighbor of the segment the organ hangs from that also reaches the attachment point, or the leaflet
    // opposite on a compound leaf. Each pair with the parent is listed explicitly because MuJoCo does not filter contacts
    // with a parent that is fixed to the world.
    std::vector<std::pair<uint, uint>> findContactExclusions(const PlantArticulation &plant, float leaf_thickness) {
        constexpr int axial_exclusion_links = 4;
        const std::vector<PlantArticulationLink> &links = plant.links;

        // Links start to push each other apart at this distance, before they touch
        const float margin = PhysicsEngineParameters().articulation_collision_margin;

        // Where each link is attached to its parent
        std::vector<vec3> attachment(links.size());
        for (const PlantArticulationJoint &joint: plant.joints) {
            const PlantArticulationLink &parent = links.at(joint.parent_index);
            mjtNum R_parent[9];
            quaternionToMatrix(parent.qw, parent.qx, parent.qy, parent.qz, R_parent);
            attachment.at(joint.child_index) = parent.position + rotateToWorldFrame(R_parent, joint.anchor_in_parent);
        }

        std::vector<std::vector<size_t>> children(links.size());
        for (size_t i = 0; i < links.size(); i++) {
            if (links[i].parent_index >= 0) {
                children.at(links[i].parent_index).push_back(i);
            }
        }
        auto isAxial = [&](size_t i) { return links[i].type == ARTICULATION_LINK_INTERNODE || links[i].type == ARTICULATION_LINK_PETIOLE || links[i].type == ARTICULATION_LINK_PEDUNCLE; };

        std::vector<std::pair<uint, uint>> exclusions;
        std::vector<int> distance(links.size(), -1);
        std::vector<size_t> visited;
        for (size_t start = 0; start < links.size(); start++) {
            if (links[start].parent_index >= 0) {
                exclusions.emplace_back(static_cast<uint>(links[start].parent_index), static_cast<uint>(start));
            }
            // The segments of one leaf blade meet along their edges, and bend against each other through their hinges rather than by contact
            if (links[start].leaf_segment > 0) {
                int inner = links[links[start].parent_index].parent_index;
                for (uint segment = links[start].leaf_segment - 1; segment > 0; segment--) {
                    exclusions.emplace_back(static_cast<uint>(inner), static_cast<uint>(start));
                    inner = links[inner].parent_index;
                }
            }
            if (!isAxial(start)) {
                continue;
            }
            // Breadth-first walk through the axial links within reach of this one, along the tree in both directions
            distance[start] = 0;
            visited.assign(1, start);
            for (size_t v = 0; v < visited.size(); v++) {
                size_t link = visited[v];
                if (distance[link] == axial_exclusion_links) {
                    continue;
                }
                std::vector<size_t> neighbors = children[link];
                if (links[link].parent_index >= 0) {
                    neighbors.push_back(static_cast<size_t>(links[link].parent_index));
                }
                for (size_t neighbor: neighbors) {
                    if (distance[neighbor] < 0 && isAxial(neighbor)) {
                        distance[neighbor] = distance[link] + 1;
                        visited.push_back(neighbor);
                        if (neighbor > start && distance[neighbor] > 1) {
                            exclusions.emplace_back(static_cast<uint>(start), static_cast<uint>(neighbor));
                        }
                    }
                }
            }
            // Organs that hang from this link, against the links within reach and the leaves that hang from those
            for (size_t organ: children[start]) {
                if (isAxial(organ)) {
                    continue;
                }
                const bool is_leaf = links[organ].type == ARTICULATION_LINK_LEAF;
                const float organ_half_thickness = is_leaf ? 0.5f * leaf_thickness : 0.f;
                for (size_t link: visited) {
                    if (link != start && distanceToLink(links[link], attachment[organ]) <= links[link].radius + organ_half_thickness + margin) {
                        exclusions.emplace_back(static_cast<uint>(link), static_cast<uint>(organ));
                    }
                    for (size_t other: children[link]) {
                        if (is_leaf && other > organ && links[other].type == ARTICULATION_LINK_LEAF && (attachment[other] - attachment[organ]).magnitude() <= leaf_thickness + margin) {
                            exclusions.emplace_back(static_cast<uint>(organ), static_cast<uint>(other));
                        }
                    }
                }
            }
            for (size_t link: visited) {
                distance[link] = -1;
            }
        }
        return exclusions;
    }

} // namespace

std::string plantLinkLabel(PlantArticulationLinkType type) {
    switch (type) {
        case ARTICULATION_LINK_INTERNODE:
            return "wood";
        case ARTICULATION_LINK_PETIOLE:
            return "petiole";
        case ARTICULATION_LINK_PEDUNCLE:
            return "peduncle";
        case ARTICULATION_LINK_LEAF:
            return "leaf";
        case ARTICULATION_LINK_FRUIT:
            return "fruit";
        case ARTICULATION_LINK_FLOWER:
            return "flower";
    }
    helios_runtime_error("ERROR (plantLinkLabel): Unknown plant articulation link type " + std::to_string(static_cast<int>(type)) + ".");
    return "";
}

std::vector<uint> findPlantLinksInBox(const PlantArticulation &articulation, PlantArticulationLinkType type, const vec3 &box_min, const vec3 &box_max) {
    std::vector<uint> found;
    for (uint i = 0; i < articulation.links.size(); i++) {
        const PlantArticulationLink &link = articulation.links[i];
        const vec3 &p = link.position;
        if (link.type == type && p.x >= box_min.x && p.x <= box_max.x && p.y >= box_min.y && p.y <= box_max.y && p.z >= box_min.z && p.z <= box_max.z) {
            found.push_back(i);
        }
    }
    return found;
}

uint findBearingInternode(const PlantArticulation &articulation, uint link_index) {
    if (link_index >= articulation.links.size()) {
        helios_runtime_error("ERROR (findBearingInternode): Link " + std::to_string(link_index) + " does not exist; the plant has " + std::to_string(articulation.links.size()) + " links.");
    }
    int link = articulation.links[link_index].parent_index;
    while (link >= 0 && articulation.links[link].type != ARTICULATION_LINK_INTERNODE) {
        link = articulation.links[link].parent_index;
    }
    if (link < 0) {
        helios_runtime_error("ERROR (findBearingInternode): Link " + articulation.links[link_index].name + " is not borne on an internode.");
    }
    return static_cast<uint>(link);
}

std::vector<uint> findSupportingInternodes(const PlantArticulation &articulation, uint link_index, uint count) {
    if (link_index >= articulation.links.size()) {
        helios_runtime_error("ERROR (findSupportingInternodes): Link " + std::to_string(link_index) + " does not exist; the plant has " + std::to_string(articulation.links.size()) + " links.");
    }
    std::vector<uint> internodes;
    for (int link = articulation.links[link_index].parent_index; link >= 0 && internodes.size() < count; link = articulation.links[link].parent_index) {
        if (articulation.links[link].type == ARTICULATION_LINK_INTERNODE && articulation.links[link].parent_index >= 0) {
            internodes.push_back(static_cast<uint>(link));
        }
    }
    return internodes;
}

NearestPlantOrgan::NearestPlantOrgan(const PlantArticulation &articulation, PlantArticulationLinkType type) {
    if (type != ARTICULATION_LINK_INTERNODE && type != ARTICULATION_LINK_PETIOLE && type != ARTICULATION_LINK_PEDUNCLE) {
        helios_runtime_error("ERROR (NearestPlantOrgan): Only organs with a capsule shape can be searched (internodes, petioles, and peduncles), but " + plantLinkLabel(type) + " was given.");
    }
    link_count = articulation.links.size();
    for (uint i = 0; i < articulation.links.size(); i++) {
        const PlantArticulationLink &link = articulation.links[i];
        if (link.type != type) {
            continue;
        }
        // The local +z axis of the link is the capsule axis, the third column of its rotation matrix
        const vec3 axis = make_vec3(2.f * (link.qx * link.qz + link.qw * link.qy), 2.f * (link.qy * link.qz - link.qw * link.qx), 1.f - 2.f * (link.qx * link.qx + link.qy * link.qy));
        segments.push_back({i, link.position - link.half_length * axis, link.position + link.half_length * axis, link.radius});
    }
    if (segments.empty()) {
        helios_runtime_error("ERROR (NearestPlantOrgan): The plant has no " + plantLinkLabel(type) + " links to search.");
    }
}

NearestPlantOrganResult NearestPlantOrgan::nearestOnSegment(const vec3 &point, const vec3 &start, const vec3 &end, float radius, uint link_index) {
    const vec3 along = end - start;
    const float length_squared = along * along;
    const float t = length_squared > 0.f ? std::clamp((point - start) * along / length_squared, 0.f, 1.f) : 0.f;
    NearestPlantOrganResult result;
    result.axis_offset = start + t * along - point;
    result.surface_distance = result.axis_offset.magnitude() - radius;
    result.link_index = link_index;
    return result;
}

NearestPlantOrganResult NearestPlantOrgan::find(const vec3 &point) const {
    NearestPlantOrganResult nearest;
    nearest.surface_distance = std::numeric_limits<float>::max();
    for (const Segment &segment: segments) {
        const NearestPlantOrganResult candidate = nearestOnSegment(point, segment.start, segment.end, segment.radius, segment.link_index);
        if (candidate.surface_distance < nearest.surface_distance) {
            nearest = candidate;
        }
    }
    return nearest;
}

NearestPlantOrganResult NearestPlantOrgan::find(const vec3 &point, const PhysicsEngine &engine, uint articulationID, uint instance) const {
    if (articulationID >= engine.getArticulationCount() || engine.getArticulationLinkCount(articulationID) != link_count) {
        helios_runtime_error("ERROR (NearestPlantOrgan::find): Articulation " + std::to_string(articulationID) + " of the physics engine is not the plant this search was built from (" + std::to_string(link_count) + " links).");
    }
    NearestPlantOrganResult nearest;
    nearest.surface_distance = std::numeric_limits<float>::max();
    for (const Segment &segment: segments) {
        const vec3 start = engine.getLinkPointPosition(articulationID, segment.link_index, segment.start, instance);
        const vec3 end = engine.getLinkPointPosition(articulationID, segment.link_index, segment.end, instance);
        const NearestPlantOrganResult candidate = nearestOnSegment(point, start, end, segment.radius, segment.link_index);
        if (candidate.surface_distance < nearest.surface_distance) {
            nearest = candidate;
        }
    }
    return nearest;
}

uint addPlantToPhysicsEngine(PhysicsEngine &engine, const Context &context, const PlantArchitecture &plantarchitecture, uint plantID, const USDExportParameters &plant_physics, const PlantPhysicsParameters &params) {

    if (params.leaf_collision_shape != "box" && params.leaf_collision_shape != "ellipsoid" && params.leaf_collision_shape != "triangles") {
        helios_runtime_error("ERROR (addPlantToPhysicsEngine): Unknown leaf collision shape \"" + params.leaf_collision_shape + "\". Use \"box\", \"ellipsoid\", or \"triangles\".");
    }

    const PlantArticulation plant = plantarchitecture.getPlantArticulation(plantID, plant_physics);
    const std::vector<PlantArticulationLink> &links = plant.links;

    std::vector<int> joint_of_child(links.size(), -1);
    for (size_t j = 0; j < plant.joints.size(); j++) {
        joint_of_child.at(plant.joints[j].child_index) = static_cast<int>(j);
    }

    if (params.stiffness_scales.size() != params.stiffness_scaled_links.size()) {
        helios_runtime_error("ERROR (addPlantToPhysicsEngine): " + std::to_string(params.stiffness_scaled_links.size()) + " stiffness-scaled links were given with " + std::to_string(params.stiffness_scales.size()) +
                             " stiffness scales; give one scale per link.");
    }
    if (!(params.modulus_of_rupture >= 0.f) || !std::isfinite(params.modulus_of_rupture)) {
        helios_runtime_error("ERROR (addPlantToPhysicsEngine): The modulus of rupture must be zero or positive and finite, but " + std::to_string(params.modulus_of_rupture) + " was given.");
    }
    std::vector<float> stiffness_scale(links.size(), 1.f);
    for (size_t k = 0; k < params.stiffness_scaled_links.size(); k++) {
        const uint link_index = params.stiffness_scaled_links[k];
        if (link_index >= links.size() || links[link_index].parent_index < 0) {
            helios_runtime_error("ERROR (addPlantToPhysicsEngine): Stiffness-scaled link " + std::to_string(link_index) + " of plant " + std::to_string(plantID) + " does not exist or has no joint.");
        }
        if (!(params.stiffness_scales[k] > 0.f) || !std::isfinite(params.stiffness_scales[k])) {
            helios_runtime_error("ERROR (addPlantToPhysicsEngine): The stiffness scale of link " + std::to_string(link_index) + " must be positive and finite, but " + std::to_string(params.stiffness_scales[k]) + " was given.");
        }
        stiffness_scale[link_index] = params.stiffness_scales[k];
    }

    std::vector<char> is_flexible(links.size(), 0);
    for (uint link_index: params.flexible_links) {
        if (link_index >= links.size() || links[link_index].type != ARTICULATION_LINK_INTERNODE) {
            helios_runtime_error("ERROR (addPlantToPhysicsEngine): Flexible link " + std::to_string(link_index) + " of plant " + std::to_string(plantID) + " does not exist or is not an internode.");
        }
        is_flexible[link_index] = 1;
    }

    PhysicsArticulation articulation;
    articulation.name = "p" + std::to_string(plantID);
    articulation.links.resize(links.size());
    for (size_t i = 0; i < links.size(); i++) {
        const PlantArticulationLink &link = links[i];
        PhysicsLink &physics_link = articulation.links[i];
        physics_link.name = link.name;
        physics_link.label = plantLinkLabel(link.type);
        physics_link.parent_index = link.parent_index;
        physics_link.position = link.position;
        physics_link.qw = link.qw;
        physics_link.qx = link.qx;
        physics_link.qy = link.qy;
        physics_link.qz = link.qz;
        physics_link.mass = link.mass;
        physics_link.inertia_diagonal = link.inertia_diagonal;

        if (link.parent_index >= 0 && joint_of_child[i] < 0) {
            helios_runtime_error("ERROR (addPlantToPhysicsEngine): Link " + link.name + " of plant " + std::to_string(plantID) + " has a parent but no joint.");
        }
        if (link.parent_index >= 0) {
            physics_link.anchor_in_parent = plant.joints.at(joint_of_child[i]).anchor_in_parent;
        }

        // A link without a joint is welded to its parent
        bool welded = (params.rigid_internodes && link.type == ARTICULATION_LINK_INTERNODE && !is_flexible[i]) || (params.rigid_leaves && (link.type == ARTICULATION_LINK_PETIOLE || link.type == ARTICULATION_LINK_LEAF));
        if (link.parent_index >= 0 && !welded) {
            const PlantArticulationJoint &joint = plant.joints.at(joint_of_child[i]);
            // Damping and armature are proportional to the stiffness (see computeJointDamping() and computeJointArmature()), so they scale with it
            const float scale = stiffness_scale[i];
            physics_link.joint_type = joint.is_hinge ? PHYSICS_JOINT_HINGE : PHYSICS_JOINT_BALL;
            physics_link.hinge_axis = joint.hinge_axis;
            physics_link.spring_preload = joint.spring_preload;
            physics_link.stiffness = scale * joint.stiffness;
            physics_link.damping = scale * joint.damping;
            physics_link.armature = params.apply_joint_armature ? scale * joint.armature : 0.f;
            physics_link.max_rotation = params.max_joint_bend_degrees * float(M_PI) / 180.f;
            if (link.type == ARTICULATION_LINK_INTERNODE && params.modulus_of_rupture > 0.f) {
                physics_link.rupture_moment = params.modulus_of_rupture * float(M_PI) * link.radius * link.radius * link.radius / 4.f;
            }
        } else if (stiffness_scale[i] != 1.f) {
            helios_runtime_error("ERROR (addPlantToPhysicsEngine): Stiffness-scaled link " + link.name + " of plant " + std::to_string(plantID) + " is welded to its parent, so it has no joint to scale.");
        }

        if (link.type == ARTICULATION_LINK_INTERNODE || link.type == ARTICULATION_LINK_PETIOLE || link.type == ARTICULATION_LINK_PEDUNCLE) {
            PhysicsCollisionShape capsule = makeShape(PHYSICS_SHAPE_CAPSULE, link.type == ARTICULATION_LINK_INTERNODE ? make_RGBcolor(0.45f, 0.32f, 0.2f) : make_RGBcolor(0.4f, 0.6f, 0.25f));
            capsule.size.x = link.radius;
            capsule.size.y = link.half_length;
            physics_link.shapes.push_back(capsule);
        } else if (link.source_objID != 0 && context.doesObjectExist(link.source_objID) && (link.type == ARTICULATION_LINK_FRUIT || (link.type == ARTICULATION_LINK_LEAF && params.leaf_collisions))) {
            addOrganShapes(physics_link, link, context, params);
        }
    }
    articulation.contact_exclusions = findContactExclusions(plant, params.leaf_collision_thickness);

    for (uint link_index: params.detachable_links) {
        if (link_index >= links.size() || links[link_index].parent_index < 0) {
            helios_runtime_error("ERROR (addPlantToPhysicsEngine): Detachable link " + std::to_string(link_index) + " of plant " + std::to_string(plantID) + " does not exist or has no parent to detach from.");
        }
        articulation.links[link_index].joint_type = PHYSICS_JOINT_DETACHABLE;
        // It is held rigidly, with no spring to carry its weight
        articulation.links[link_index].spring_preload = make_vec3(0, 0, 0);
    }

    uint articulationID = engine.addArticulation(articulation);

    std::map<uint, std::vector<uint>> links_by_object;
    for (uint i = 0; i < links.size(); i++) {
        if (links[i].source_objID != 0) {
            links_by_object[links[i].source_objID].push_back(i);
        }
    }

    // Every object of the plant follows a link: the link built from it when there is one, otherwise the nearest link
    for (uint objID: plantarchitecture.getAllPlantObjectIDs(plantID)) {
        if (!context.doesObjectExist(objID)) {
            continue;
        }
        auto bound_links = links_by_object.find(objID);

        if (context.getObjectType(objID) == OBJECT_TYPE_TUBE) {
            std::vector<uint> node_link_indices;
            for (const vec3 &node: context.getTubeObjectNodes(objID)) {
                uint link_index;
                if (bound_links != links_by_object.end()) {
                    link_index = bound_links->second.front();
                    float nearest = distanceToLink(links[link_index], node);
                    for (uint candidate: bound_links->second) {
                        float distance = distanceToLink(links[candidate], node);
                        if (distance < nearest) {
                            nearest = distance;
                            link_index = candidate;
                        }
                    }
                } else {
                    link_index = findNearestLink(links, node);
                }
                node_link_indices.push_back(link_index);
            }
            engine.bindTubeNodesToLinks(objID, articulationID, node_link_indices);
        } else if (bound_links != links_by_object.end() && links[bound_links->second.front()].leaf_segment_count > 1) {
            // A divided leaf bends with its segments
            std::vector<uint> vertex_link_indices(context.getPolymeshObjectVertexCount(objID));
            for (uint segment_link: bound_links->second) {
                for (uint vertex: links[segment_link].segment_vertices) {
                    vertex_link_indices.at(vertex) = segment_link;
                }
            }
            engine.bindPolymeshVerticesToLinks(objID, articulationID, vertex_link_indices);
        } else {
            uint link_index = bound_links != links_by_object.end() ? bound_links->second.front() : findNearestLink(links, context.getObjectCenter(objID));
            engine.bindObjectToLink(objID, articulationID, link_index);
        }
    }

    return articulationID;
}
