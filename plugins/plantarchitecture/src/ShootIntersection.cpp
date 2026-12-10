/** \file "ShootIntersection.cpp" Pruning of shoots whose internodes pass through other internodes of the same plant.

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

#include "CollisionGeometry.h"
#include "PlantArchitecture.h"
#include "PlantArchitectureInternal.h"

#include <numeric>

using namespace helios;

namespace {

    using branch_capsules::BranchSegment;

    //! One internode segment of a plant, with the place it holds in the plant
    struct ShootSegment {
        uint shootID = 0;
        //! Phytomer of the shoot whose internode the segment is part of
        uint node = 0;
        //! Position of the segment among the segments of its shoot, counted from the shoot's base
        uint index_along_shoot = 0;
        uint rank = 0;
        BranchSegment capsule;
        vec3 box_min;
        vec3 box_max;
    };

    //! Larger radius of a segment, its radius at its thicker end
    float maximumRadius(const BranchSegment &capsule) {
        return std::max(capsule.start_radius, capsule.end_radius);
    }

    //! Whether two tapered capsules come closer than \a clearance, taking the radius of each at the closest points of their axes
    bool capsulesOverlap(const BranchSegment &a, const BranchSegment &b, float clearance) {
        vec3 on_a;
        vec3 on_b;
        const float distance_squared = collision::closestPointsOnSegments(a.start, a.end, b.start, b.end, on_a, on_b);
        const float reach = branch_capsules::radiusAt(a, on_a) + branch_capsules::radiusAt(b, on_b) + clearance;
        return distance_squared < reach * reach;
    }

    //! Number of intervals at which a segment's axis is sampled to follow its contact with other capsules: intervals of half its smaller radius, at most 64
    int contactSampleIntervals(const BranchSegment &capsule) {
        const float length = (capsule.end - capsule.start).magnitude();
        const float thinner_radius = std::max(std::min(capsule.start_radius, capsule.end_radius), 1e-6f);
        return std::clamp(int(std::ceil(length / (0.5f * thinner_radius))), 1, 64);
    }

    //! Whether the segment, as a sphere of its radius at the fraction \a t of the way along its axis, overlaps one of \a others
    bool overlapsAnyAt(const BranchSegment &capsule, float t, const std::vector<const BranchSegment *> &others, float clearance) {
        const vec3 point = capsule.start + t * (capsule.end - capsule.start);
        const float radius = capsule.start_radius + t * (capsule.end_radius - capsule.start_radius);
        const BranchSegment sphere{point, point, radius, radius};
        for (const BranchSegment *other: others) {
            if (capsulesOverlap(sphere, *other, clearance)) {
                return true;
            }
        }
        return false;
    }

    //! First sampled fraction of the way along a segment's axis, from \a from to \a to, at which its overlap with \a others is \a in_contact; -1 if there is none
    float firstSampleWhere(const BranchSegment &capsule, float from, float to, bool in_contact, const std::vector<const BranchSegment *> &others, float clearance) {
        const int intervals = contactSampleIntervals(capsule);
        for (int i = int(std::ceil(from * float(intervals))); i <= intervals; i++) {
            const float t = float(i) / float(intervals);
            if (t > to) {
                break;
            }
            if (overlapsAnyAt(capsule, t, others, clearance) == in_contact) {
                return t;
            }
        }
        return -1.f;
    }

    //! Unbroken contact of consecutive segments of a shoot with something, from where it begins to where the shoot leaves it
    struct ContactRun {
        //! Segment in which the contact begins
        size_t first = 0;
        //! Last segment in contact: the one in which contact is lost, or the shoot's last segment if it is never lost
        size_t last = 0;
        //! Fraction of the way along segment \a last at which contact is lost; 1 if it is not lost
        float exit_fraction = 1.f;
        //! Whether the overlap of segment \a index (with capsule \a capsule) with \a other is part of this contact rather than a later one
        [[nodiscard]] bool joins(size_t index, const BranchSegment &capsule, const BranchSegment &other, float clearance) const {
            if (index < first || index > last) {
                return false;
            }
            if (index < last || exit_fraction >= 1.f) {
                return true;
            }
            // In the segment where contact is lost, only overlap before that point is part of it: anything the rest of the segment touches, it has come back to
            const vec3 exit_point = capsule.start + exit_fraction * (capsule.end - capsule.start);
            const float exit_radius = capsule.start_radius + exit_fraction * (capsule.end_radius - capsule.start_radius);
            return !capsulesOverlap(BranchSegment{exit_point, capsule.end, exit_radius, capsule.end_radius}, other, clearance);
        }
    };

    //! Contact of a shoot, whose segments end before \a end, with the capsules \a others_at(g) returns for each segment g, beginning at the fraction \a start_fraction of segment \a start, which must be in
    //! contact there
    template<typename OthersAt>
    ContactRun contactRun(const std::vector<ShootSegment> &segments, size_t start, float start_fraction, size_t end, const OthersAt &others_at, float clearance) {
        ContactRun run;
        run.first = start;
        for (size_t g = start; g < end; g++) {
            run.last = g;
            const float exit = firstSampleWhere(segments.at(g).capsule, (g == start) ? start_fraction : 0.f, 1.f, false, others_at(g), clearance);
            run.exit_fraction = (exit < 0.f) ? 1.f : exit;
            if (exit >= 0.f) {
                break;
            }
        }
        return run;
    }

    //! Whether a sphere lies inside a tapered capsule, taking the capsule's radius at the point of its axis nearest the sphere's center
    bool sphereInsideCapsule(const vec3 &center, float radius, const BranchSegment &capsule) {
        vec3 on_center;
        vec3 on_axis;
        const float distance = std::sqrt(collision::closestPointsOnSegments(center, center, capsule.start, capsule.end, on_center, on_axis));
        return distance + radius <= branch_capsules::radiusAt(capsule, on_axis);
    }

} // namespace

uint PlantArchitecture::pruneSelfIntersectingShoots(uint plantID, float clearance) {
    if (isInsidePhytomerCallback()) {
        helios_runtime_error("ERROR (PlantArchitecture::pruneSelfIntersectingShoots): This operation cannot be used inside a phytomer callback (PhytomerParameters::phytomer_creation_function or phytomer_callback_function), because it "
                             "removes plant structure while the plant is being grown. Call it from outside the callback, for example between calls to advanceTime().");
    }
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::pruneSelfIntersectingShoots): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }
    if (!std::isfinite(clearance) || clearance < 0.f) {
        helios_runtime_error("ERROR (PlantArchitecture::pruneSelfIntersectingShoots): The clearance must be a finite value of zero or more, but was " + std::to_string(clearance) + ".");
    }

    const PlantInstance &plant = plant_instances.at(plantID);

    // ---- Every internode segment of the plant as a tapered capsule ---- //
    // The segments of a shoot are stored consecutively, from its base to its tip.

    std::vector<ShootSegment> segments;
    std::vector<size_t> first_segment_of_shoot(plant.shoot_tree.size(), 0);
    std::vector<size_t> segment_count_of_shoot(plant.shoot_tree.size(), 0);
    for (uint shootID = 0; shootID < plant.shoot_tree.size(); shootID++) {
        const Shoot &shoot = *plant.shoot_tree.at(shootID);
        first_segment_of_shoot.at(shootID) = segments.size();
        if (shoot.isPruned()) {
            continue;
        }
        uint index_along_shoot = 0;
        for (uint node = 0; node < shoot.phytomers.size(); node++) {
            const size_t own_nodes = shoot.shoot_internode_vertices.at(node).size();
            if (own_nodes == 0 || own_nodes != shoot.shoot_internode_radii.at(node).size()) {
                helios_runtime_error("ERROR (PlantArchitecture::pruneSelfIntersectingShoots): Internode " + std::to_string(node) + " of shoot " + std::to_string(shootID) + " of plant " + std::to_string(plantID) +
                                     " has no tube nodes, or a different number of node positions and radii. The shoot's internode geometry is inconsistent.");
            }
            const size_t count = branch_capsules::internodeSegmentCount(shoot, node);
            for (uint s = 0; s < count; s++) {
                ShootSegment segment;
                segment.shootID = shootID;
                segment.node = node;
                segment.index_along_shoot = index_along_shoot++;
                segment.rank = shoot.rank;
                segment.capsule = branch_capsules::internodeSegment(shoot, node, s);
                const float pad = maximumRadius(segment.capsule) + 0.5f * clearance;
                const vec3 &start = segment.capsule.start;
                const vec3 &end = segment.capsule.end;
                segment.box_min = make_vec3(std::min(start.x, end.x) - pad, std::min(start.y, end.y) - pad, std::min(start.z, end.z) - pad);
                segment.box_max = make_vec3(std::max(start.x, end.x) + pad, std::max(start.y, end.y) + pad, std::max(start.z, end.z) + pad);
                segments.push_back(segment);
            }
        }
        segment_count_of_shoot.at(shootID) = segments.size() - first_segment_of_shoot.at(shootID);
    }

    // ---- Every pair of overlapping segments: a sweep along x over their bounding boxes, then the capsule test ---- //

    std::vector<size_t> by_box_start(segments.size());
    std::iota(by_box_start.begin(), by_box_start.end(), 0);
    std::sort(by_box_start.begin(), by_box_start.end(), [&](size_t a, size_t b) { return segments.at(a).box_min.x < segments.at(b).box_min.x || (segments.at(a).box_min.x == segments.at(b).box_min.x && a < b); });

    std::vector<std::vector<size_t>> overlapping(segments.size());
    for (size_t i = 0; i < by_box_start.size(); i++) {
        const size_t a = by_box_start.at(i);
        for (size_t j = i + 1; j < by_box_start.size(); j++) {
            const size_t b = by_box_start.at(j);
            if (segments.at(b).box_min.x > segments.at(a).box_max.x) {
                break;
            }
            if (segments.at(b).box_min.y > segments.at(a).box_max.y || segments.at(a).box_min.y > segments.at(b).box_max.y || segments.at(b).box_min.z > segments.at(a).box_max.z || segments.at(a).box_min.z > segments.at(b).box_max.z) {
                continue;
            }
            if (capsulesOverlap(segments.at(a).capsule, segments.at(b).capsule, clearance)) {
                overlapping.at(a).push_back(b);
                overlapping.at(b).push_back(a);
            }
        }
    }
    for (auto &neighbors: overlapping) {
        std::sort(neighbors.begin(), neighbors.end());
    }

    // ---- Overlap that a plant is built with ---- //
    // Consecutive segments of a shoot overlap where they meet, and a shoot starts inside the tube of the stem that bears it, so near its base it may also lie inside a sibling or an ancestor that emerges
    // close by. Such overlap begins at a junction and runs unbroken until the two separate. An intersection is overlap after they have separated: a shoot that leaves another, or its own earlier
    // segments, and later comes back into it. Where a shoot separates is followed along its segments, so that a long segment that leaves and comes back is not taken for one unbroken contact.

    // Along one shoot: the contact of segment g with the segments that follow it, from the next one, which starts at g's end.
    std::vector<ContactRun> joined_along_shoot(segments.size());
    for (uint shootID = 0; shootID < plant.shoot_tree.size(); shootID++) {
        const size_t end = first_segment_of_shoot.at(shootID) + segment_count_of_shoot.at(shootID);
        for (size_t g = first_segment_of_shoot.at(shootID); g + 1 < end; g++) {
            const std::vector<const BranchSegment *> own = {&segments.at(g).capsule};
            joined_along_shoot.at(g) = contactRun(segments, g + 1, 0.f, end, [&](size_t) { return own; }, clearance);
        }
    }

    // Along one shoot: a segment that lies inside earlier segments of the shoot along its whole length, its start, middle and end each inside one of them, is buried in the shoot's own wood, as is the
    // hidden node, doubled back inside the top of a stem, that some models seat child shoots on. Its surface is nowhere outside the shoot, so its overlap with the shoot is not an intersection. Its start
    // is the end of the segment before it, so that one is passed over in testing the start; a segment that starts outside the shoot's wood and plunges into it is not buried.
    std::vector<bool> buried(segments.size(), false);
    for (uint shootID = 0; shootID < plant.shoot_tree.size(); shootID++) {
        const size_t first = first_segment_of_shoot.at(shootID);
        for (size_t g = first + 2; g < first + segment_count_of_shoot.at(shootID); g++) {
            const BranchSegment &capsule = segments.at(g).capsule;
            const vec3 middle = 0.5f * (capsule.start + capsule.end);
            const float middle_radius = 0.5f * (capsule.start_radius + capsule.end_radius);
            bool start_inside = false;
            bool middle_inside = false;
            bool end_inside = false;
            for (size_t earlier = first; earlier < g && !(start_inside && middle_inside && end_inside); earlier++) {
                start_inside = start_inside || (earlier + 1 < g && sphereInsideCapsule(capsule.start, capsule.start_radius, segments.at(earlier).capsule));
                middle_inside = middle_inside || sphereInsideCapsule(middle, middle_radius, segments.at(earlier).capsule);
                end_inside = end_inside || sphereInsideCapsule(capsule.end, capsule.end_radius, segments.at(earlier).capsule);
            }
            buried.at(g) = start_inside && middle_inside && end_inside;
        }
    }

    // Between shoots: a shoot emerges from the tube of the stem that bears it, and until it has left that stem it is in among whatever else is crowded around the junction: its parent, a sibling that
    // emerges close by, an ancestor. joined_at_junction[{S, J}] is the contact of shoot S with shoot J that begins at the base of S, or later while S is emerging at a point of J that lies in the wood
    // of the parent of S, and lasts until S leaves J. There is no entry when S meets J only after it has emerged, or only where J is clear of the parent.
    std::map<std::pair<uint, uint>, ContactRun> joined_at_junction;
    for (uint shootID = 0; shootID < plant.shoot_tree.size(); shootID++) {
        const size_t count = segment_count_of_shoot.at(shootID);
        if (count == 0) {
            continue;
        }
        const size_t first = first_segment_of_shoot.at(shootID);
        const size_t end = first + count;
        const int parentID = plant.shoot_tree.at(shootID)->parent_shoot_ID;
        auto segmentsOfShootAt = [&](size_t g, uint other) {
            std::vector<const BranchSegment *> found;
            for (size_t neighbor: overlapping.at(g)) {
                if (segments.at(neighbor).shootID == other) {
                    found.push_back(&segments.at(neighbor).capsule);
                }
            }
            return found;
        };

        // Where the shoot is emerging: from its base for as long as it stays in contact with its parent, or only at its base if it has no parent or its base is clear of it
        ContactRun emerging;
        emerging.first = first;
        emerging.last = first;
        emerging.exit_fraction = 0.f;
        if (parentID >= 0 && overlapsAnyAt(segments.at(first).capsule, 0.f, segmentsOfShootAt(first, uint(parentID)), clearance)) {
            emerging = contactRun(segments, first, 0.f, end, [&](size_t g) { return segmentsOfShootAt(g, uint(parentID)); }, clearance);
        }

        // Shoots met while emerging, and the segments of each that are crowded around the junction: the parent itself, or segments that lie in the parent's wood too
        std::set<uint> met;
        for (size_t g = first; g <= emerging.last; g++) {
            for (size_t neighbor: overlapping.at(g)) {
                if (segments.at(neighbor).shootID != shootID) {
                    met.insert(segments.at(neighbor).shootID);
                }
            }
        }
        for (uint other: met) {
            auto crowdedSegmentsAt = [&](size_t g) {
                std::vector<const BranchSegment *> found;
                for (size_t neighbor: overlapping.at(g)) {
                    if (segments.at(neighbor).shootID != other) {
                        continue;
                    }
                    bool crowded = parentID < 0 || other == uint(parentID);
                    for (size_t beyond = 0; !crowded && beyond < overlapping.at(neighbor).size(); beyond++) {
                        crowded = segments.at(overlapping.at(neighbor).at(beyond)).shootID == uint(parentID);
                    }
                    if (crowded) {
                        found.push_back(&segments.at(neighbor).capsule);
                    }
                }
                return found;
            };
            auto otherAt = [&](size_t h) { return segmentsOfShootAt(h, other); };
            // Anything the base itself lies in is at the junction
            if (overlapsAnyAt(segments.at(first).capsule, 0.f, otherAt(first), clearance)) {
                joined_at_junction[{shootID, other}] = contactRun(segments, first, 0.f, end, otherAt, clearance);
                continue;
            }
            for (size_t g = first; g <= emerging.last; g++) {
                const float limit = (g == emerging.last) ? emerging.exit_fraction : 1.f;
                const float contact = firstSampleWhere(segments.at(g).capsule, 0.f, limit, true, crowdedSegmentsAt(g), clearance);
                if (contact >= 0.f) {
                    joined_at_junction[{shootID, other}] = contactRun(segments, g, contact, end, otherAt, clearance);
                    break;
                }
            }
        }
    }

    // Whether the overlap of segment g with segment h belongs to the contact of g's shoot with h's shoot at the junction g's shoot emerges from
    auto isJoinedAtJunction = [&](size_t g, size_t h) {
        const auto it = joined_at_junction.find({segments.at(g).shootID, segments.at(h).shootID});
        return it != joined_at_junction.end() && it->second.joins(g, segments.at(g).capsule, segments.at(h).capsule, clearance);
    };

    // ---- Intersections ---- //

    struct Intersection {
        size_t segment_a;
        size_t segment_b;
    };
    std::vector<Intersection> intersections;
    for (size_t a = 0; a < segments.size(); a++) {
        for (size_t b: overlapping.at(a)) {
            if (b <= a) {
                continue;
            }
            if (segments.at(a).shootID == segments.at(b).shootID) {
                // b lies farther along the shoot than a, since the segments of a shoot are stored from its base
                if (joined_along_shoot.at(a).joins(b, segments.at(b).capsule, segments.at(a).capsule, clearance) || buried.at(b) || segments.at(b).rank == 0) {
                    continue;
                }
            } else if (isJoinedAtJunction(a, b) || isJoinedAtJunction(b, a) || (segments.at(a).rank == 0 && segments.at(b).rank == 0)) {
                continue;
            }
            intersections.push_back({a, b});
        }
    }
    if (intersections.empty()) {
        return 0;
    }

    // ---- How much of the plant each possible cut removes ---- //
    // A cut at a node of a shoot removes that node and the rest of the shoot above it, with every shoot borne at those nodes. What it removes is measured as the volume of internode wood, which carries
    // the leaves, flowers and fruit too.

    std::vector<std::map<uint, double>> wood_volume_at_node(plant.shoot_tree.size());
    for (const ShootSegment &segment: segments) {
        const BranchSegment &capsule = segment.capsule;
        const double length = (capsule.end - capsule.start).magnitude();
        const double r0 = capsule.start_radius;
        const double r1 = capsule.end_radius;
        wood_volume_at_node.at(segment.shootID)[segment.node] += M_PI * length * (r0 * r0 + r0 * r1 + r1 * r1) / 3.0;
    }
    std::vector<std::vector<uint>> children_of(plant.shoot_tree.size());
    for (uint shootID = 0; shootID < plant.shoot_tree.size(); shootID++) {
        const Shoot &shoot = *plant.shoot_tree.at(shootID);
        if (!shoot.isPruned() && shoot.parent_shoot_ID >= 0) {
            children_of.at(shoot.parent_shoot_ID).push_back(shootID);
        }
    }
    // Wood of a shoot and everything it bears, children before parents since a child's ID is always greater than its parent's
    std::vector<double> wood_volume_borne(plant.shoot_tree.size(), 0.0);
    for (int shootID = int(plant.shoot_tree.size()) - 1; shootID >= 0; shootID--) {
        double volume = 0;
        for (const auto &[node, node_volume]: wood_volume_at_node.at(shootID)) {
            volume += node_volume;
        }
        for (uint child: children_of.at(shootID)) {
            volume += wood_volume_borne.at(child);
        }
        wood_volume_borne.at(shootID) = volume;
    }
    auto woodRemovedByCut = [&](uint shootID, uint node) {
        double volume = 0;
        for (auto it = wood_volume_at_node.at(shootID).lower_bound(node); it != wood_volume_at_node.at(shootID).end(); ++it) {
            volume += it->second;
        }
        for (uint child: children_of.at(shootID)) {
            if (plant.shoot_tree.at(child)->parent_node_index >= node) {
                volume += wood_volume_borne.at(child);
            }
        }
        return volume;
    };
    // Whether a cut at a node of a shoot removes the node \a at_node of shoot \a on_shoot: it is on that shoot at or above the cut, or on a shoot borne, directly or through others, at or above it
    auto cutRemovesNode = [&](uint shootID, uint node, uint on_shoot, uint at_node) {
        while (true) {
            if (on_shoot == shootID) {
                return at_node >= node;
            }
            const Shoot &shoot = *plant.shoot_tree.at(on_shoot);
            if (shoot.parent_shoot_ID < 0) {
                return false;
            }
            at_node = shoot.parent_node_index;
            on_shoot = uint(shoot.parent_shoot_ID);
        }
    };
    auto cutRemovesSegment = [&](uint shootID, uint node, size_t g) { return cutRemovesNode(shootID, node, segments.at(g).shootID, segments.at(g).node); };

    // ---- Cuts ---- //
    // Each intersection can be removed by cutting either of its two shoots at the node of its segment there (only the farther segment, when a shoot runs into itself, and never a shoot of rank 0), and
    // one cut often removes several intersections. The aim is to remove every intersection with the least wood, and of equally good choices with fewer cuts. Intersections fall into independent groups,
    // those linked by a cut that could remove them. A group with no more than max_exact_cuts possible cuts is solved exactly, by trying every combination of them. A larger group, as the whole crown of
    // a tree usually is, is given the best of three plans, each first rid of any cut whose intersections the plan's other cuts all remove: making one at a time the cut that removes the least wood
    // still on the plant for each intersection still left; cutting the cheaper shoot of each intersection still left, cheapest first; and cutting the shoot of higher rank, or the thinner, at each one.

    struct CandidateCut {
        uint shootID;
        uint node;
        double wood_volume;
        std::vector<size_t> intersections_removed;
    };
    std::vector<CandidateCut> candidates;
    std::map<std::pair<uint, uint>, size_t> candidate_index;
    // The cuts that could remove each intersection: for the farther segment of a shoot that runs into itself, or for each shoot of two that is not of rank 0
    std::vector<std::vector<size_t>> own_cuts(intersections.size());
    for (size_t i = 0; i < intersections.size(); i++) {
        const ShootSegment &segment_a = segments.at(intersections.at(i).segment_a);
        const ShootSegment &segment_b = segments.at(intersections.at(i).segment_b);
        std::vector<const ShootSegment *> cuttable;
        if (segment_a.shootID != segment_b.shootID && segment_a.rank > 0) {
            cuttable.push_back(&segment_a);
        }
        if (segment_b.rank > 0) {
            cuttable.push_back(&segment_b);
        }
        for (const ShootSegment *segment: cuttable) {
            const auto inserted = candidate_index.emplace(std::make_pair(segment->shootID, segment->node), candidates.size());
            if (inserted.second) {
                candidates.push_back({segment->shootID, segment->node, woodRemovedByCut(segment->shootID, segment->node), {}});
            }
            own_cuts.at(i).push_back(inserted.first->second);
        }
    }
    // Every cut that removes each intersection, which includes cuts made for other intersections lower down the same shoots
    std::vector<std::vector<size_t>> candidates_removing(intersections.size());
    for (size_t c = 0; c < candidates.size(); c++) {
        for (size_t i = 0; i < intersections.size(); i++) {
            if (cutRemovesSegment(candidates.at(c).shootID, candidates.at(c).node, intersections.at(i).segment_a) || cutRemovesSegment(candidates.at(c).shootID, candidates.at(c).node, intersections.at(i).segment_b)) {
                candidates.at(c).intersections_removed.push_back(i);
                candidates_removing.at(i).push_back(c);
            }
        }
    }
    // For each cut, the other cuts whose place it removes
    std::vector<std::vector<size_t>> cuts_inside(candidates.size());
    for (size_t c = 0; c < candidates.size(); c++) {
        for (size_t d = 0; d < candidates.size(); d++) {
            if (d != c && cutRemovesNode(candidates.at(c).shootID, candidates.at(c).node, candidates.at(d).shootID, candidates.at(d).node)) {
                cuts_inside.at(c).push_back(d);
            }
        }
    }

    // Wood removed by a set of cuts: each place removed once, so a cut inside another adds nothing
    auto woodOfPlan = [&](const std::vector<size_t> &plan) {
        std::vector<bool> in_plan(candidates.size(), false);
        for (size_t c: plan) {
            in_plan.at(c) = true;
        }
        std::vector<bool> covered(candidates.size(), false);
        for (size_t c: plan) {
            for (size_t d: cuts_inside.at(c)) {
                covered.at(d) = true;
            }
        }
        double wood = 0;
        for (size_t c: plan) {
            if (!covered.at(c)) {
                wood += candidates.at(c).wood_volume;
            }
        }
        return wood;
    };
    // Drop cuts whose intersections the plan's other cuts all remove, largest first
    auto withoutRedundantCuts = [&](std::vector<size_t> plan, const std::vector<size_t> &group_intersections) {
        std::map<size_t, int> times_removed;
        for (size_t i: group_intersections) {
            times_removed[i] = 0;
        }
        for (size_t c: plan) {
            for (size_t i: candidates.at(c).intersections_removed) {
                times_removed[i]++;
            }
        }
        std::sort(plan.begin(), plan.end(), [&](size_t c, size_t d) { return std::tie(candidates.at(d).wood_volume, c) < std::tie(candidates.at(c).wood_volume, d); });
        std::vector<size_t> kept;
        for (size_t c: plan) {
            bool needed = false;
            for (size_t i: candidates.at(c).intersections_removed) {
                needed = needed || times_removed.at(i) < 2;
            }
            if (needed) {
                kept.push_back(c);
            } else {
                for (size_t i: candidates.at(c).intersections_removed) {
                    times_removed.at(i)--;
                }
            }
        }
        std::sort(kept.begin(), kept.end());
        return kept;
    };

    // Groups of candidate cuts linked through the intersections they remove. A cut that removes the place of another cut also removes that cut's intersections, so the two are in one group.
    std::vector<size_t> group_root(candidates.size());
    std::iota(group_root.begin(), group_root.end(), 0);
    std::function<size_t(size_t)> findRoot = [&](size_t c) { return group_root.at(c) == c ? c : (group_root.at(c) = findRoot(group_root.at(c))); };
    for (const std::vector<size_t> &removers: candidates_removing) {
        for (size_t c: removers) {
            group_root.at(findRoot(c)) = findRoot(removers.front());
        }
    }
    std::map<size_t, std::vector<size_t>> groups; // keyed by the root, each listed in order of candidate index
    for (size_t c = 0; c < candidates.size(); c++) {
        groups[findRoot(c)].push_back(c);
    }

    constexpr size_t max_exact_cuts = 16;
    std::vector<size_t> plan; // the cuts to make, over all groups
    for (const auto &[root, group]: groups) {
        std::vector<size_t> group_intersections;
        for (size_t c: group) {
            for (size_t i: candidates.at(c).intersections_removed) {
                group_intersections.push_back(i);
            }
        }
        std::sort(group_intersections.begin(), group_intersections.end());
        group_intersections.erase(std::unique(group_intersections.begin(), group_intersections.end()), group_intersections.end());

        if (group.size() <= max_exact_cuts) {
            // Every combination of the group's cuts that removes all its intersections; a combination with a cut inside another is the same as the one without the inner cut, which is tried too
            const size_t K = group.size();
            std::vector<uint32_t> inside_mask(K, 0);
            for (size_t k = 0; k < K; k++) {
                for (size_t j = 0; j < K; j++) {
                    if (std::find(cuts_inside.at(group.at(k)).begin(), cuts_inside.at(group.at(k)).end(), group.at(j)) != cuts_inside.at(group.at(k)).end()) {
                        inside_mask.at(k) |= (uint32_t(1) << j);
                    }
                }
            }
            std::vector<uint32_t> removers_mask(group_intersections.size(), 0);
            for (size_t k = 0; k < K; k++) {
                for (size_t i: candidates.at(group.at(k)).intersections_removed) {
                    removers_mask.at(std::lower_bound(group_intersections.begin(), group_intersections.end(), i) - group_intersections.begin()) |= (uint32_t(1) << k);
                }
            }
            uint32_t best_mask = 0;
            double best_wood = std::numeric_limits<double>::infinity();
            int best_count = 0;
            for (uint32_t mask = 1; mask < (uint32_t(1) << K); mask++) {
                bool nested = false;
                bool all_removed = true;
                for (size_t k = 0; k < K && !nested; k++) {
                    nested = (mask & (uint32_t(1) << k)) && (inside_mask.at(k) & mask);
                }
                for (size_t i = 0; i < group_intersections.size() && all_removed && !nested; i++) {
                    all_removed = (removers_mask.at(i) & mask) != 0;
                }
                if (nested || !all_removed) {
                    continue;
                }
                double wood = 0;
                int count = 0;
                for (size_t k = 0; k < K; k++) {
                    if (mask & (uint32_t(1) << k)) {
                        wood += candidates.at(group.at(k)).wood_volume;
                        count++;
                    }
                }
                const double tolerance = 1e-9 * std::max(wood, std::isinf(best_wood) ? wood : best_wood);
                if (wood < best_wood - tolerance || (wood <= best_wood + tolerance && count < best_count)) {
                    best_mask = mask;
                    best_wood = wood;
                    best_count = count;
                }
            }
            for (size_t k = 0; k < K; k++) {
                if (best_mask & (uint32_t(1) << k)) {
                    plan.push_back(group.at(k));
                }
            }
            continue;
        }

        std::vector<std::vector<size_t>> plans;

        // Plan 1: one cut at a time, the one removing the least wood still on the plant for each intersection still left that it removes. Choosing a cut takes its wood out of every cut that contains it.
        {
            std::vector<size_t> left_count(candidates.size(), 0);
            std::vector<double> wood_left(candidates.size(), 0.0);
            for (size_t c: group) {
                left_count.at(c) = candidates.at(c).intersections_removed.size();
                wood_left.at(c) = candidates.at(c).wood_volume;
            }
            std::vector<std::vector<size_t>> cuts_containing(candidates.size());
            for (size_t c: group) {
                for (size_t d: cuts_inside.at(c)) {
                    cuts_containing.at(d).push_back(c);
                }
            }
            std::vector<bool> removed(intersections.size(), false);
            size_t left = group_intersections.size();
            std::vector<size_t> chosen;
            while (left > 0) {
                size_t best = candidates.size();
                for (size_t c: group) {
                    if (left_count.at(c) == 0) {
                        continue;
                    }
                    if (best == candidates.size()) {
                        best = c;
                        continue;
                    }
                    // Wood per intersection, compared without dividing; within rounding, the cut removing more intersections, then the lower index
                    const double lhs = wood_left.at(c) * double(left_count.at(best));
                    const double rhs = wood_left.at(best) * double(left_count.at(c));
                    const double tolerance = 1e-9 * std::max(lhs, rhs);
                    if (lhs < rhs - tolerance || (lhs <= rhs + tolerance && left_count.at(c) > left_count.at(best))) {
                        best = c;
                    }
                }
                chosen.push_back(best);
                const double taken = wood_left.at(best);
                for (size_t c: cuts_containing.at(best)) {
                    wood_left.at(c) -= taken;
                }
                for (size_t i: candidates.at(best).intersections_removed) {
                    if (!removed.at(i)) {
                        removed.at(i) = true;
                        left--;
                        for (size_t c: candidates_removing.at(i)) {
                            left_count.at(c)--;
                        }
                    }
                }
            }
            plans.push_back(chosen);
        }

        // Plan 2: for each intersection not yet removed, cheapest first, the cheaper of its own two cuts
        {
            std::vector<size_t> order = group_intersections;
            auto cheapest = [&](size_t i) {
                size_t best = own_cuts.at(i).front();
                for (size_t c: own_cuts.at(i)) {
                    if (candidates.at(c).wood_volume < candidates.at(best).wood_volume) {
                        best = c;
                    }
                }
                return best;
            };
            std::stable_sort(order.begin(), order.end(), [&](size_t i, size_t j) { return candidates.at(cheapest(i)).wood_volume < candidates.at(cheapest(j)).wood_volume; });
            std::vector<bool> removed(intersections.size(), false);
            std::vector<size_t> chosen;
            for (size_t i: order) {
                if (removed.at(i)) {
                    continue;
                }
                const size_t c = cheapest(i);
                chosen.push_back(c);
                for (size_t j: candidates.at(c).intersections_removed) {
                    removed.at(j) = true;
                }
            }
            plans.push_back(chosen);
        }

        // Plan 3: at each intersection not yet removed, in order, the shoot of higher rank, then the thinner, then the one of larger ID
        {
            std::vector<bool> removed(intersections.size(), false);
            std::vector<size_t> chosen;
            for (size_t i: group_intersections) {
                if (removed.at(i)) {
                    continue;
                }
                size_t c = own_cuts.at(i).front();
                if (own_cuts.at(i).size() == 2) {
                    const ShootSegment &segment_a = segments.at(intersections.at(i).segment_a);
                    const ShootSegment &segment_b = segments.at(intersections.at(i).segment_b);
                    const ShootSegment *to_cut;
                    if (segment_a.rank != segment_b.rank) {
                        to_cut = (segment_a.rank > segment_b.rank) ? &segment_a : &segment_b;
                    } else if (maximumRadius(segment_a.capsule) != maximumRadius(segment_b.capsule)) {
                        to_cut = (maximumRadius(segment_a.capsule) < maximumRadius(segment_b.capsule)) ? &segment_a : &segment_b;
                    } else {
                        to_cut = (segment_a.shootID > segment_b.shootID) ? &segment_a : &segment_b;
                    }
                    c = candidate_index.at({to_cut->shootID, to_cut->node});
                }
                chosen.push_back(c);
                for (size_t j: candidates.at(c).intersections_removed) {
                    removed.at(j) = true;
                }
            }
            plans.push_back(chosen);
        }

        // The plan removing the least wood, then the one with fewer cuts, then the first
        std::vector<size_t> best_plan;
        double best_wood = std::numeric_limits<double>::infinity();
        for (std::vector<size_t> &candidate_plan: plans) {
            candidate_plan = withoutRedundantCuts(candidate_plan, group_intersections);
            const double wood = woodOfPlan(candidate_plan);
            const double tolerance = 1e-9 * std::max(wood, std::isinf(best_wood) ? wood : best_wood);
            if (wood < best_wood - tolerance || (wood <= best_wood + tolerance && candidate_plan.size() < best_plan.size())) {
                best_plan = candidate_plan;
                best_wood = wood;
            }
        }
        plan.insert(plan.end(), best_plan.begin(), best_plan.end());
    }

    // Make the cuts, outermost first; a cut inside one already made is already done
    std::sort(plan.begin(), plan.end(), [&](size_t c, size_t d) { return std::tie(candidates.at(c).shootID, candidates.at(c).node) < std::tie(candidates.at(d).shootID, candidates.at(d).node); });
    uint cuts_made = 0;
    for (size_t c: plan) {
        const Shoot &shoot = *plant.shoot_tree.at(candidates.at(c).shootID);
        if (shoot.isPruned() || candidates.at(c).node >= shoot.phytomers.size()) {
            continue;
        }
        pruneBranch(plantID, candidates.at(c).shootID, candidates.at(c).node);
        cuts_made++;
    }
    return cuts_made;
}
