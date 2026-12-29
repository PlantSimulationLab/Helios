/** \file "Assets.cpp" Function definitions for plant organ prototypes plant architecture plug-in.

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

#include "PlantArchitectureInternal.h"
#include "global.h"

using namespace helios;

// The stalk is a cylinder followed by a join onto the blade. Both are rings of vertices around the leaflet's axis, and the join closes to a single point on the midrib.
static constexpr int petiolule_radial_subdivisions = 8;
static constexpr int petiolule_join_rings = 6;

uint petioluleRadialSubdivisions() {
    return uint(petiolule_radial_subdivisions);
}

uint petioluleVertexCount() {
    // Two rings bound the cylinder, the join adds one ring per step short of its tip, and the tip is a single vertex.
    return uint((2 + petiolule_join_rings - 1) * petiolule_radial_subdivisions + 1);
}

namespace {

    //! Deflect one cantilever of a leaf's midrib under its own weight
    /**
     * The moment balance of \ref deformLeafLattice(), on one run of midrib stations held at its first: \p points[0] is where the blade is clamped and the rest run outward from it. A blade attached at
     * its rear edge is one such run, from its base to its tip; one whose petiole meets it inside its outline is two, the blade ahead of the joint and the basal lobes behind it.
     * \param[in] points Rest midrib stations, from the clamp outward, in the lattice's unit-length frame.
     * \param[in] widths Blade width at each station, which sets the mass each carries.
     * \return The deflected stations, scaled by \p scale, the first held where the rest shape put it.
     */
    std::vector<vec3> deflectLeafCantilever(const std::vector<vec3> &points, const std::vector<float> &widths, float scale, float compliance, float flexibility, float taper, const vec3 &gravity) {

        const uint n = uint(points.size()) - 1;

        // Arclength between successive stations along the rest midrib.
        std::vector<float> ds(n + 1, 0.f);
        for (uint i = 1; i <= n; i++) {
            ds.at(i) = (points.at(i) - points.at(i - 1)).magnitude();
        }

        // ---- 2. Rest tangent angles ----

        // The rest shape already carries the turgor curvature the prototype was built with; the deflection is added on top of it rather than replacing it, so a leaf that is curved at rest stays curved and simply
        // droops further.
        std::vector<float> theta_rest(n + 1, 0.f);
        for (uint i = 1; i <= n; i++) {
            const vec3 segment = points.at(i) - points.at(i - 1);
            const float horizontal = sqrtf(segment.x * segment.x + segment.y * segment.y);
            theta_rest.at(i) = std::atan2(segment.z, horizontal);
        }
        theta_rest.at(0) = theta_rest.at(1);

        // ---- 2b. Gravity in each station's bending plane ----

        // Each station bends in the vertical plane of its own rest heading: tangent cos(theta)*heading + sin(theta)*z, rotating about the horizontal axis perpendicular to the heading. Gravity only bends the
        // blade through its component in that plane. Its direction there gives the angle at which a station hangs straight along gravity - the frame's -z gives -90 degrees, which is where the bend has always
        // stopped - and the side of it the rest shape starts on fixes which way the station may turn up to that point.
        const vec3 gravity_direction = gravity / gravity.magnitude();
        std::vector<vec3> station_heading(n + 1);
        std::vector<vec3> station_axis(n + 1);
        std::vector<float> turn_floor(n + 1, -0.5f * PI_F + 1e-3f);
        std::vector<float> turn_ceiling(n + 1, 0.5f * PI_F);
        for (uint i = 0; i <= n; i++) {
            const vec3 rest_segment = (i > 0) ? (points.at(i) - points.at(i - 1)) : (points.at(1) - points.at(0));
            const float rest_horizontal = sqrtf(rest_segment.x * rest_segment.x + rest_segment.y * rest_segment.y);
            station_heading.at(i) = (rest_horizontal > 1e-9f) ? make_vec3(rest_segment.x / rest_horizontal, rest_segment.y / rest_horizontal, 0.f) : make_vec3(1.f, 0.f, 0.f);
            station_axis.at(i) = make_vec3(-station_heading.at(i).y, station_heading.at(i).x, 0.f);

            const float gravity_along = gravity_direction * station_heading.at(i);
            const float gravity_vertical = gravity_direction.z;
            if (std::hypot(gravity_along, gravity_vertical) < 1e-6f) {
                // Gravity lies across this station's bending plane, so it exerts no bending moment here and there is no hanging direction to stop at.
                turn_floor.at(i) = -std::numeric_limits<float>::max();
                turn_ceiling.at(i) = std::numeric_limits<float>::max();
                continue;
            }
            const float hanging_angle = std::atan2(gravity_vertical, gravity_along);
            const float rest_from_hanging = std::remainder(theta_rest.at(i) - hanging_angle, 2.f * PI_F);
            const float hanging_branch = theta_rest.at(i) - rest_from_hanging;
            if (rest_from_hanging >= 0.f) {
                turn_floor.at(i) = hanging_branch + 1e-3f;
                turn_ceiling.at(i) = hanging_branch + PI_F;
            } else {
                turn_floor.at(i) = hanging_branch - PI_F;
                turn_ceiling.at(i) = hanging_branch - 1e-3f;
            }
        }

        // A midrib whose heading changes along it - a blade swept within its own plane - bends each station about a different axis, so the moment at a station has to sum the weight beyond it about that
        // station's own axis. The running scalar sum below adds each segment's contribution about the axis of the station where it is added instead, which is exact only while every station shares one axis:
        // on a swept blade it measured the lever arms along the curved midrib rather than straight across to the weight, and the blade drooped as much as if it were straight. Where the headings differ the
        // moment is therefore carried as a vector and resolved onto each station's own axis. A midrib that keeps one line of heading, as every unswept blade does, keeps the scalar sum and droops exactly as
        // it always has.
        bool heading_varies = false;
        for (uint i = 1; i <= n && !heading_varies; i++) {
            heading_varies = std::fabs(station_heading.at(i).x * station_heading.at(0).y - station_heading.at(i).y * station_heading.at(0).x) > 1e-6f;
        }

        // ---- 3. Iterate the moment balance ----

        // The bending moment at a station is the weight of everything distal to it acting through its lever arm. That lever arm depends on the DEFLECTED shape, not the rest shape, so the balance is solved by
        // iteration: deflect using the current lever arms, recompute them, repeat.
        //
        // Each pass moves the angles only part of the way to the ones the current lever arms call for. Taking the full step a fixed four times was enough for a blade that only sags a little, but a very flexible
        // one, or one that leaves its base steeply and arches over, overshoots the equilibrium and swings about it: four full passes left such a blade as much as a third of its length from where it settles,
        // and even a half step cycles indefinitely once the blade is floppy enough. How far a pass can safely go falls with how strongly the bend feeds back on itself, measured here by the blade's load: the
        // bend, in radians, its own weight would put into it if it were held straight and horizontal. The step is the reciprocal of that load, capped at a half. Across flexibilities up to a thousand, tapers up
        // to 150 and blades pitched up to 80 degrees from horizontal this reached equilibrium to within a thousandth of a radian in a median of nineteen passes; steps three times as large failed to settle.
        //
        // Everything is computed in units of the SCALED leaf. Scale enters twice - once through the lever arm and once through the distal mass - so the moment grows with the cube of leaf length at fixed shape,
        // which is what makes a leaf that doubles in length droop roughly eight times as much with no age term anywhere in the model.
        float load = 0.f;
        {
            float straight_moment = 0.f;
            float distal_mass = 0.f;
            for (int i = int(n) - 1; i >= 1; i--) {
                const uint i_outer = uint(i) + 1;
                const float segment_mass = widths.at(i_outer) * ds.at(i_outer) * scale * scale;
                const float lever_arm = ds.at(i_outer) * scale;
                straight_moment += distal_mass * lever_arm + segment_mass * 0.5f * lever_arm;
                distal_mass += segment_mass;
                load += compliance * powf(std::max(taper, 1e-3f), float(i) / float(n)) * straight_moment * ds.at(uint(i)) * scale;
            }
        }
        const float step = std::min(0.5f, 1.f / std::max(load, 1e-12f));
        constexpr int maximum_moment_iterations = 5000;
        // Stop once no station is more than this fraction of the blade's largest bend away from balance.
        constexpr float converged_fraction = 1e-4f;
        // A blade still further than this from balance when the passes run out is reported rather than returned.
        constexpr float unconverged_limit = 0.01f;

        std::vector<float> theta(theta_rest);
        std::vector<vec3> deflected_midrib(n + 1);
        std::vector<float> moment(n + 1, 0.f);
        std::vector<float> theta_balanced(theta_rest);
        float unbalanced = 0.f;

        // Integrate the current tangent angles into a centreline. The base station is clamped: it stays where the rest shape put it, which is what makes this a cantilever rather than a free body. The heading
        // of each rest segment is preserved and only its inclination changes, so the leaf bends in its own vertical plane instead of swinging sideways.
        auto integrateMidrib = [&]() {
            deflected_midrib.at(0) = points.at(0) * scale;
            for (uint i = 1; i <= n; i++) {
                deflected_midrib.at(i) = deflected_midrib.at(i - 1) + ds.at(i) * scale * (cosf(theta.at(i)) * station_heading.at(i) + make_vec3(0.f, 0.f, sinf(theta.at(i))));
            }
        };

        for (int iteration = 0; iteration < maximum_moment_iterations; iteration++) {

            integrateMidrib();

            // Accumulate the moment from the tip inward in a single pass. Stepping inward by one segment adds that segment's own weight (acting through half its length) and swings all the mass already counted
            // further out through the extra lever arm, so the running distal mass is carried along rather than re-summed at each station - the difference between an O(n) sweep and an O(n^2) one.
            moment.assign(n + 1, 0.f);
            float distal_mass = 0.f;
            vec3 distal_moment = nullorigin;
            for (int i = int(n) - 1; i >= 0; i--) {
                const uint i_outer = uint(i) + 1;
                const float segment_mass = widths.at(i_outer) * ds.at(i_outer) * scale * scale;
                const vec3 lever = deflected_midrib.at(i_outer) - deflected_midrib.at(uint(i));
                if (heading_varies) {
                    // Everything beyond the station acts through this segment's full lever and the segment's own weight through half of it, as below, but summed as moment vectors and only then resolved
                    // onto this station's axis.
                    distal_moment = distal_moment + (distal_mass + 0.5f * segment_mass) * cross(lever, gravity_direction);
                    moment.at(uint(i)) = distal_moment * station_axis.at(uint(i));
                    distal_mass += segment_mass;
                    continue;
                }
                // The weight's moment about the station's bending axis, signed so that a positive arm bends the blade toward gravity. Under the frame's -z this is the horizontal lever arm along the heading.
                const float lever_arm = cross(lever, gravity_direction) * station_axis.at(uint(i));

                // Everything already counted acts through this segment's full lever arm; this segment's own weight acts through half of it, being distributed along the segment rather than concentrated at its end.
                moment.at(uint(i)) = moment.at(i_outer) + distal_mass * lever_arm + segment_mass * 0.5f * lever_arm;
                distal_mass += segment_mass;
            }

            // Curvature is proportional to moment; integrating it along the arc gives how far the blade has bent. Integrating curvature along arclength (rather than solving the linear beam equation for a vertical
            // deflection field) is what keeps the tip well-behaved once it droops past the small-angle regime - the leaf curls over instead of running off to infinity.
            //
            // The bending is accumulated on its own and then ADDED to the rest angle, rather than integrated into the tangent angle directly. The prototype already carries the blade's turgor shape - its
            // longitudinal curvature, and the arc a grass leaf holds even when rigid - in theta_rest, and building the tangent angle purely from the bending would discard all of it and straighten the leaf out
            // into a flat board. A leaf that is curved at rest must stay curved and simply droop further.
            float accumulated_bend = 0.f;
            float residual = 0.f;
            float largest_bend = 0.f;
            for (uint i = 1; i <= n; i++) {
                // Compliance rises along the blade rather than being constant, because the points that carries the bending thins out toward the tip. Without this the blade hinges at its base and runs straight
                // from there, since that is where the moment is greatest; with it, the stiffness falls off faster than the moment does and the blade curves hardest where a real leaf does, near the tip.
                const float station = float(i) / float(n);
                const float local_compliance = compliance * powf(std::max(taper, 1e-3f), station);
                const float curvature = -local_compliance * moment.at(i);
                accumulated_bend += curvature * ds.at(i) * scale;
                // Clamp to just short of hanging straight along gravity. A station hanging along gravity carries no further lever arm, so this is a physical limit rather than an arbitrary cutoff, and it stops a
                // very flexible leaf from curling back underneath itself. Under the frame's -z the limits are -90 and +90 degrees.
                //
                // The accumulator is clamped along with the angle, not just the angle it produces. Letting it run past vertical while only the angle was limited pinned every station beyond that point at the
                // clamp, which drew the blade as a sharp hinge near the base followed by a dead-straight remainder - and no amount of stiffness taper could relieve it, because the excess bend had already been
                // banked into the accumulator further in.
                const float balanced = std::clamp(theta_rest.at(i) + accumulated_bend, turn_floor.at(i), turn_ceiling.at(i));
                accumulated_bend = balanced - theta_rest.at(i);
                residual = std::max(residual, std::fabs(balanced - theta.at(i)));
                largest_bend = std::max(largest_bend, std::fabs(accumulated_bend));
                theta_balanced.at(i) = balanced;
            }
            unbalanced = residual;
            if (residual <= converged_fraction * largest_bend) {
                break;
            }
            for (uint i = 1; i <= n; i++) {
                theta.at(i) += step * (theta_balanced.at(i) - theta.at(i));
            }
            theta.at(0) = theta_rest.at(0);
        }
        if (unbalanced > unconverged_limit) {
            helios_runtime_error("ERROR (deformLeafLattice): The blade did not settle under its own weight within " + std::to_string(maximum_moment_iterations) + " passes; it was still " + std::to_string(unbalanced) +
                                 " rad from balance at flexibility " + std::to_string(flexibility) + " and taper " + std::to_string(taper) + ". This is far outside the flexibility a real leaf has.");
        }
        // The lattice is carried along the centreline of the final angles, not the one the last moments were computed from.
        integrateMidrib();
        return deflected_midrib;
    }

} // namespace

std::vector<helios::vec3> deformLeafLattice(const std::vector<helios::vec3> &rest_vertices, uint Nx, uint Ny, float scale, float mature_scale, float flexibility, float taper, const helios::vec3 &gravity, const helios::vec3 &attachment) {

    const size_t vertex_count = (size_t(Nx) + 1) * (size_t(Ny) + 1);
    if (rest_vertices.size() != vertex_count) {
        helios_runtime_error("ERROR (deformLeafLattice): Expected " + std::to_string(vertex_count) + " vertices for a " + std::to_string(Nx) + "x" + std::to_string(Ny) + " leaf lattice, but " +
                             std::to_string(rest_vertices.size()) + " were given.");
    } else if (scale < 0.f) {
        helios_runtime_error("ERROR (deformLeafLattice): Leaf scale must be non-negative, but " + std::to_string(scale) + " was given.");
    } else if (flexibility < 0.f) {
        helios_runtime_error("ERROR (deformLeafLattice): Leaf flexibility must be non-negative, but " + std::to_string(flexibility) + " was given.");
    } else if (mature_scale <= 0.f && flexibility > 0.f) {
        helios_runtime_error("ERROR (deformLeafLattice): Mature leaf scale must be positive when the leaf is flexible, but " + std::to_string(mature_scale) +
                             " was given. The mature size sets the length that the dimensionless flexibility is measured against.");
    } else if (!std::isfinite(gravity.x) || !std::isfinite(gravity.y) || !std::isfinite(gravity.z) || gravity.magnitude() == 0.f) {
        helios_runtime_error("ERROR (deformLeafLattice): The gravity direction must be finite and non-zero, but (" + std::to_string(gravity.x) + ", " + std::to_string(gravity.y) + ", " +
                             std::to_string(gravity.z) + ") was given.");
    }

    // A rigid leaf keeps its rest shape exactly. This is the path every non-drooping species takes, so it must cost nothing beyond the copy.
    if (flexibility == 0.f || scale == 0.f) {
        return rest_vertices;
    }

    // The parameter is dimensionless: it says how far the leaf droops once it is FULLY GROWN, rather than being a compliance in physical units. Raw compliance would have to be set per species across orders
    // of magnitude, because deflection grows with the fifth power of blade length - calibrating the three grasses against their previous shapes gave 32, 131 and 5414 for mature blades of 0.90 m, 0.65 m and
    // 0.22 m. Dividing out that length dependence collapses the 167x spread to under 2x, so a value near 20 is a sensible droopiness for any grass and means the same thing on a wheat leaf as on a maize one.
    //
    // Crucially the reference length is the leaf's MATURE size, which is fixed for a given leaf, and not its current size. Normalizing by the current size would divide out the very thing being modelled and
    // leave a leaf drooping just as far when it is small as when it is full-grown; dividing by a constant instead only fixes the units, leaving the growth-driven droop intact.
    const float compliance = flexibility / powf(std::max(mature_scale, 1e-6f), 4);

    auto latticeVertexIndex = [Nx](uint i, uint j) { return size_t(j) * (size_t(Nx) + 1) + size_t(i); };

    // ---- 1. Extract the rest midrib and the mass distribution along it ----

    // The midrib is the lattice column at the mid-span row. The blade is built symmetric about y=0, so this row is the leaf's structural axis and the one the bending moment acts along.
    const uint j_mid = Ny / 2;

    // The local blade width sets how much mass each station carries. It is measured across the full lattice row rather than assumed, so a tapered or lobed blade loads the cantilever correctly without
    // needing its profile described separately.
    std::vector<vec3> midrib(Nx + 1);
    std::vector<float> width(Nx + 1, 0.f);
    for (uint i = 0; i <= Nx; i++) {
        midrib.at(i) = rest_vertices.at(latticeVertexIndex(i, j_mid));
        const vec3 &edge_low = rest_vertices.at(latticeVertexIndex(i, 0));
        const vec3 &edge_high = rest_vertices.at(latticeVertexIndex(i, Ny));
        width.at(i) = (edge_high - edge_low).magnitude();
    }

    // ---- 2. Where the blade is held ----

    // The blade is held where its petiole meets it. Most blades are attached at their rear edge, the first station. A cordate blade's basal lobes reach behind the joint (a negative leaf_offset x), so it
    // is held at the station nearest the joint: the blade ahead of it is one cantilever and the lobes behind it another, each loaded by its own weight. Clamped at the rear of its lobes instead, such a
    // blade swung down about the wrong point and left its petiole tip floating off it. The attachment is given rather than taken to be the frame's origin, because a leaf object's frame has its origin
    // at its first kept vertex: on a blade whose texture tapers to nothing at its base, a sorghum leaf's, that is several stations in and to one side.
    uint clamp = 0;
    float nearest = (midrib.front() - attachment).magnitude();
    for (uint i = 1; i <= Nx; i++) {
        const float distance = (midrib.at(i) - attachment).magnitude();
        if (distance < nearest) {
            nearest = distance;
            clamp = i;
        }
    }

    // ---- 3. Deflect each cantilever from the clamp outward ----

    std::vector<vec3> deflected_midrib;
    if (clamp == 0) {
        deflected_midrib = deflectLeafCantilever(midrib, width, scale, compliance, flexibility, taper, gravity);
    } else {
        deflected_midrib.assign(Nx + 1, midrib.at(clamp) * scale);
        const std::vector<vec3> ahead_points(midrib.begin() + clamp, midrib.end());
        const std::vector<float> ahead_widths(width.begin() + clamp, width.end());
        if (ahead_points.size() >= 2) {
            const std::vector<vec3> ahead = deflectLeafCantilever(ahead_points, ahead_widths, scale, compliance, flexibility, taper, gravity);
            std::copy(ahead.begin(), ahead.end(), deflected_midrib.begin() + clamp);
        }
        const std::vector<vec3> behind_points(midrib.rend() - clamp - 1, midrib.rend());
        const std::vector<float> behind_widths(width.rend() - clamp - 1, width.rend());
        const std::vector<vec3> behind = deflectLeafCantilever(behind_points, behind_widths, scale, compliance, flexibility, taper, gravity);
        for (uint k = 1; k <= clamp; k++) {
            deflected_midrib.at(clamp - k) = behind.at(k);
        }
    }

    // ---- 4. Carry the lattice with the deflected midrib ----

    // Each lattice row is rigidly attached to its midrib station and turned by how much that station's tangent turned, which keeps the blade's width and its cross-sectional shape (the midrib fold, the
    // lateral curvature, the waves) intact while the leaf as a whole bends - the difference between bending and stretching. Each row is carried from the one before it by the least rotation that takes the
    // rest midrib's direction to the drooped one's, so the blade bends without twisting about its own length. On a blade whose rest midrib keeps one heading every station turns about the same horizontal
    // axis and the rows stay level across the blade. On one swept within its plane the stations turn about different axes, and a strip both turned and bent without twisting tilts across its width, so a
    // swept blade's rows tilt as it droops. That is the untwisted carry of layLeafLatticeAlongMidrib(), which is shared with a blade laid along a prescribed midrib so that a blade given a drooped blade's
    // midrib takes the drooped blade's shape.
    return layLeafLatticeAlongMidrib(rest_vertices, Nx, Ny, deflected_midrib, {}, scale);
}

std::vector<helios::vec3> bendPetioleCenterline(const std::vector<helios::vec3> &rest_offsets, const std::vector<float> &radii, const std::vector<float> &load_arclength_fractions, const std::vector<float> &load_weights,
                                                float reference_load, float compliance, float *equilibrium_residual) {

    const size_t node_count = rest_offsets.size();
    if (node_count < 2) {
        helios_runtime_error("ERROR (bendPetioleCenterline): A centerline needs at least 2 nodes, but " + std::to_string(node_count) + " were given.");
    } else if (radii.size() != node_count) {
        helios_runtime_error("ERROR (bendPetioleCenterline): " + std::to_string(radii.size()) + " radii were given for " + std::to_string(node_count) + " centerline nodes; there must be one radius per node.");
    } else if (load_arclength_fractions.size() != load_weights.size()) {
        helios_runtime_error("ERROR (bendPetioleCenterline): " + std::to_string(load_arclength_fractions.size()) + " load positions were given with " + std::to_string(load_weights.size()) +
                             " load weights; every load needs both.");
    } else if (!(compliance >= 0.f) || !std::isfinite(compliance)) {
        helios_runtime_error("ERROR (bendPetioleCenterline): Compliance must be finite and non-negative, but " + std::to_string(compliance) + " was given.");
    } else if (!std::isfinite(reference_load)) {
        helios_runtime_error("ERROR (bendPetioleCenterline): Reference load must be finite, but " + std::to_string(reference_load) + " was given.");
    }
    for (size_t load = 0; load < load_weights.size(); load++) {
        if (!(load_arclength_fractions.at(load) >= 0.f && load_arclength_fractions.at(load) <= 1.f)) {
            helios_runtime_error("ERROR (bendPetioleCenterline): Load " + std::to_string(load) + " is at arclength fraction " + std::to_string(load_arclength_fractions.at(load)) + ", which is outside [0, 1].");
        } else if (!(load_weights.at(load) >= 0.f) || !std::isfinite(load_weights.at(load))) {
            helios_runtime_error("ERROR (bendPetioleCenterline): Load " + std::to_string(load) + " has weight " + std::to_string(load_weights.at(load)) + ", but weights must be finite and non-negative.");
        }
    }

    if (equilibrium_residual != nullptr) {
        *equilibrium_residual = 0.f;
    }
    if (compliance == 0.f || reference_load <= 0.f || load_weights.empty()) {
        return rest_offsets;
    }

    const size_t segment_count = node_count - 1;

    // ---- Rest geometry of each segment: length, horizontal heading and elevation ----

    // Worked in double precision: the iteration below compares successive shapes to decide when it has converged, and single precision noise in the lever arms would otherwise set a floor on that test.
    std::vector<double> segment_length(segment_count);
    std::vector<double> node_arclength(node_count, 0.0);
    std::vector<double> rest_elevation(segment_count);
    std::vector<double> heading_x(segment_count), heading_y(segment_count);
    std::vector<bool> has_heading(segment_count, false);
    for (size_t j = 0; j < segment_count; j++) {
        const double dx = double(rest_offsets.at(j + 1).x) - double(rest_offsets.at(j).x);
        const double dy = double(rest_offsets.at(j + 1).y) - double(rest_offsets.at(j).y);
        const double dz = double(rest_offsets.at(j + 1).z) - double(rest_offsets.at(j).z);
        segment_length.at(j) = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (segment_length.at(j) <= 0.0) {
            helios_runtime_error("ERROR (bendPetioleCenterline): Centerline nodes " + std::to_string(j) + " and " + std::to_string(j + 1) + " coincide, so the segment between them has no direction to bend.");
        }
        node_arclength.at(j + 1) = node_arclength.at(j) + segment_length.at(j);
        const double horizontal = std::sqrt(dx * dx + dy * dy);
        rest_elevation.at(j) = std::atan2(dz, horizontal);
        if (horizontal > 1e-6 * segment_length.at(j)) {
            heading_x.at(j) = dx / horizontal;
            heading_y.at(j) = dy / horizontal;
            has_heading.at(j) = true;
        }
    }
    const double total_length = node_arclength.back();

    // A segment standing exactly vertical has no heading of its own to bend toward; it bends toward the heading of the petiole as a whole, taken from its rest chord or failing that from the nearest segment
    // that has one. A centerline that is vertical throughout has no horizontal lever arm anywhere, so its loads exert no moment and it keeps its rest shape.
    double fallback_x = double(rest_offsets.back().x) - double(rest_offsets.front().x);
    double fallback_y = double(rest_offsets.back().y) - double(rest_offsets.front().y);
    double fallback_horizontal = std::sqrt(fallback_x * fallback_x + fallback_y * fallback_y);
    if (fallback_horizontal <= 1e-6 * total_length) {
        fallback_horizontal = 0.0;
        for (size_t j = 0; j < segment_count; j++) {
            if (has_heading.at(j)) {
                fallback_x = heading_x.at(j);
                fallback_y = heading_y.at(j);
                fallback_horizontal = 1.0;
                break;
            }
        }
        if (fallback_horizontal == 0.0) {
            return rest_offsets;
        }
    }
    for (size_t j = 0; j < segment_count; j++) {
        if (!has_heading.at(j)) {
            heading_x.at(j) = fallback_x / fallback_horizontal;
            heading_y.at(j) = fallback_y / fallback_horizontal;
        }
    }

    // ---- Stiffness taper ----

    // Bending stiffness goes with the fourth power of radius. The ratio is floored because the tube's taper parameter can take its tip radius to zero, which would make the last segment infinitely compliant; a
    // real petiole tip carries the terminal leaflet's petiolule and is never that thin.
    constexpr double minimum_radius_ratio = 0.5;
    std::vector<double> segment_compliance_factor(segment_count, 1.0);
    if (radii.front() > 0.f) {
        for (size_t j = 0; j < segment_count; j++) {
            const double ratio = std::max(minimum_radius_ratio, 0.5 * (double(radii.at(j)) + double(radii.at(j + 1))) / double(radii.front()));
            segment_compliance_factor.at(j) = 1.0 / (ratio * ratio * ratio * ratio);
        }
    }

    const double gain = 2.0 * double(compliance) / (double(reference_load) * total_length * total_length);

    const size_t load_count = load_weights.size();
    std::vector<double> load_arclength(load_count);
    std::vector<size_t> load_segment(load_count);
    for (size_t load = 0; load < load_count; load++) {
        load_arclength.at(load) = double(load_arclength_fractions.at(load)) * total_length;
        size_t segment = 0;
        while (segment + 1 < segment_count && load_arclength.at(load) > node_arclength.at(segment + 1)) {
            segment++;
        }
        load_segment.at(load) = segment;
    }

    // ---- Shape and moments ----

    // Nodes and unit directions of the shape given by a set of per-segment rotations. Each segment keeps its heading and is lowered by the rotations of the segments BEFORE it - the curvature accumulated up to its
    // own base, which for the first segment is nothing - and is stopped at hanging straight down.
    //
    // The first segment is therefore clamped: the petiole leaves the stem at the pitch it was generated with, however heavily it is loaded, and the bend appears beyond the insertion as curvature accumulating
    // along the length. That is what a cantilever built in at its support does, and it is what real petioles do. Measured Pheno4D tomato petioles hold a base elevation of 33.7, 20.9, 19.8 and 12.0 degrees at
    // leaf ages 3, 6, 9 and 12 days while their base-to-tip arch grows from 13 to 19 degrees: the outer petiole arches over while the insertion is roughly held. Rotating each segment through its own share as
    // well - which the bending moment makes largest at the base, where the moment is - swung the insertion itself down instead, to 9.9, 8.3, 1.9 and 2.8 degrees over the same ages, and no refinement of the
    // discretization recovered it (raising petiole.length_segments from 5 to 30 moved the base elevation only from 9.9 to 11.3 degrees).
    const double half_pi = 0.5 * M_PI;
    std::vector<double> elevation(segment_count);
    std::vector<double> node_x(node_count), node_y(node_count), node_z(node_count);
    std::vector<double> direction_x(segment_count), direction_y(segment_count), direction_z(segment_count);
    auto buildShape = [&](const std::vector<double> &rotation) {
        node_x.at(0) = rest_offsets.front().x;
        node_y.at(0) = rest_offsets.front().y;
        node_z.at(0) = rest_offsets.front().z;
        double accumulated = 0.0;
        for (size_t j = 0; j < segment_count; j++) {
            elevation.at(j) = std::max(rest_elevation.at(j) - accumulated, -half_pi);
            accumulated += rotation.at(j);
            const double horizontal = std::cos(elevation.at(j));
            direction_x.at(j) = horizontal * heading_x.at(j);
            direction_y.at(j) = horizontal * heading_y.at(j);
            direction_z.at(j) = std::sin(elevation.at(j));
            node_x.at(j + 1) = node_x.at(j) + segment_length.at(j) * direction_x.at(j);
            node_y.at(j + 1) = node_y.at(j) + segment_length.at(j) * direction_y.at(j);
            node_z.at(j + 1) = node_z.at(j) + segment_length.at(j) * direction_z.at(j);
        }
    };

    // Rotation of each segment called for by the moments of the shape last built. The moment at arclength s within segment j is the sum over loads beyond s of the load times the horizontal distance from s to
    // the load along the segment's heading; that distance falls linearly along the segment, so its integral over the part of the segment short of the load is exact in closed form.
    // horizontal_bound replaces every lever arm by the arclength to the load, which bounds the moment of any shape and gives the iteration's relaxation factor.
    auto momentRotations = [&](std::vector<double> &rotation, bool horizontal_bound) {
        for (size_t j = 0; j < segment_count; j++) {
            double moment_integral = 0.0;
            for (size_t load = 0; load < load_count; load++) {
                if (load_arclength.at(load) <= node_arclength.at(j) || load_weights.at(load) == 0.f) {
                    continue;
                }
                const double span = std::min(load_arclength.at(load), node_arclength.at(j + 1)) - node_arclength.at(j);
                double contribution;
                if (horizontal_bound) {
                    contribution = span * (load_arclength.at(load) - node_arclength.at(j)) - 0.5 * span * span;
                } else {
                    const size_t k = load_segment.at(load);
                    const double along_load_segment = load_arclength.at(load) - node_arclength.at(k);
                    const double load_x = node_x.at(k) + along_load_segment * direction_x.at(k);
                    const double load_y = node_y.at(k) + along_load_segment * direction_y.at(k);
                    const double lever_at_node = (load_x - node_x.at(j)) * heading_x.at(j) + (load_y - node_y.at(j)) * heading_y.at(j);
                    const double lever_decrease_rate = direction_x.at(j) * heading_x.at(j) + direction_y.at(j) * heading_y.at(j);
                    contribution = span * lever_at_node - 0.5 * lever_decrease_rate * span * span;
                }
                moment_integral += double(load_weights.at(load)) * std::max(0.0, contribution);
            }
            rotation.at(j) = gain * segment_compliance_factor.at(j) * moment_integral;
        }
    };

    // ---- Fixed-point iteration ----

    // Bending shortens the lever arms, so the rotations a shape calls for fall as the shape bends further, and the balance is found by iterating from the rest shape. Plain iteration overshoots and oscillates
    // once the bend is large, so each step moves only part of the way: with G bounding how strongly the rotations respond to the shape (the total rotation of the centerline laid out horizontally), a relaxation
    // factor of 2/(2+G) makes every step contract. The iteration stops when the elevations stop changing, or after a fixed number of steps, which only an extreme compliance reaches and which then leaves a
    // bounded, nearly vertical shape. The result depends only on the inputs, never on any earlier call.
    std::vector<double> rotation(segment_count, 0.0);
    std::vector<double> target(segment_count, 0.0);
    momentRotations(target, true);
    double response_bound = 0.0;
    for (double value: target) {
        response_bound += value;
    }
    const double relaxation = 2.0 / (2.0 + response_bound);

    constexpr int maximum_iterations = 256;
    constexpr double elevation_tolerance = 1e-9;
    std::vector<double> previous_elevation(segment_count);
    buildShape(rotation);
    for (int iteration = 0; iteration < maximum_iterations; iteration++) {
        momentRotations(target, false);
        previous_elevation = elevation;
        for (size_t j = 0; j < segment_count; j++) {
            rotation.at(j) += relaxation * (target.at(j) - rotation.at(j));
        }
        buildShape(rotation);
        double largest_change = 0.0;
        for (size_t j = 0; j < segment_count; j++) {
            largest_change = std::max(largest_change, std::fabs(elevation.at(j) - previous_elevation.at(j)));
        }
        if (largest_change < elevation_tolerance) {
            break;
        }
    }

    if (equilibrium_residual != nullptr) {
        // Compare the returned shape's elevations with those its own moments call for, both stopped at vertical, so a segment legitimately held at hanging straight down does not count as unconverged.
        momentRotations(target, false);
        double accumulated_target = 0.0;
        double accumulated_applied = 0.0;
        double largest_residual = 0.0;
        for (size_t j = 0; j < segment_count; j++) {
            // The rotations are accumulated exclusively here for the same reason buildShape() accumulates them that way: a segment is placed by the curvature accumulated up to its own base.
            const double applied = std::max(rest_elevation.at(j) - accumulated_applied, -half_pi);
            const double called_for = std::max(rest_elevation.at(j) - accumulated_target, -half_pi);
            largest_residual = std::max(largest_residual, std::fabs(applied - called_for));
            accumulated_target += target.at(j);
            accumulated_applied += rotation.at(j);
        }
        *equilibrium_residual = float(largest_residual);
    }

    std::vector<vec3> bent(node_count);
    for (size_t node = 0; node < node_count; node++) {
        bent.at(node) = make_vec3(float(node_x.at(node)), float(node_y.at(node)), float(node_z.at(node)));
    }
    return bent;
}

namespace {

    //! 3x3 rotation in row-major order, in double precision so that composing one per midrib station does not drift
    struct MidribRotation {
        double m[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};

        [[nodiscard]] vec3 apply(const vec3 &v) const {
            return make_vec3(float(m[0] * v.x + m[1] * v.y + m[2] * v.z), float(m[3] * v.x + m[4] * v.y + m[5] * v.z), float(m[6] * v.x + m[7] * v.y + m[8] * v.z));
        }

        [[nodiscard]] MidribRotation after(const MidribRotation &first) const {
            MidribRotation product;
            for (int row = 0; row < 3; row++) {
                for (int column = 0; column < 3; column++) {
                    product.m[row * 3 + column] = m[row * 3] * first.m[column] + m[row * 3 + 1] * first.m[3 + column] + m[row * 3 + 2] * first.m[6 + column];
                }
            }
            return product;
        }
    };

    //! Rotation by an angle about a unit axis (x, y, z), given in double precision (Rodrigues' formula)
    MidribRotation midribAxisRotation(double x, double y, double z, double angle) {
        const double c = std::cos(angle);
        const double s = std::sin(angle);
        const double v = 1.0 - c;
        MidribRotation r;
        r.m[0] = c + x * x * v;
        r.m[1] = x * y * v - z * s;
        r.m[2] = x * z * v + y * s;
        r.m[3] = y * x * v + z * s;
        r.m[4] = c + y * y * v;
        r.m[5] = y * z * v - x * s;
        r.m[6] = z * x * v - y * s;
        r.m[7] = z * y * v + x * s;
        r.m[8] = c + z * z * v;
        return r;
    }

    //! Rotation by an angle about a unit axis (Rodrigues' formula)
    MidribRotation midribAxisRotation(const vec3 &axis, double angle) {
        return midribAxisRotation(axis.x, axis.y, axis.z, angle);
    }

} // namespace

std::vector<helios::vec3> buildLeafBladeLattice(const LeafShapeValues &shape) {

    const uint Nx = shape.subdivisions_x;
    const uint Ny = shape.subdivisions_y;
    if (Nx == 0 || Ny < 2 || Ny % 2 != 0) {
        helios_runtime_error("ERROR (buildLeafBladeLattice): A leaf blade lattice needs at least one subdivision along the blade and an even number of at least two across it, but " + std::to_string(Nx) + " x " + std::to_string(Ny) +
                             " was given.");
    }
    if (!std::isfinite(shape.aspect_ratio) || shape.aspect_ratio <= 0.f) {
        helios_runtime_error("ERROR (buildLeafBladeLattice): The blade aspect ratio must be greater than zero, but " + std::to_string(shape.aspect_ratio) + " was given.");
    }
    if (!std::isfinite(shape.roll_fraction) || shape.roll_fraction < 0.f || shape.roll_fraction > 1.f) {
        helios_runtime_error("ERROR (buildLeafBladeLattice): The roll fraction must be between 0 (flat) and 1 (rolled into a closed tube), but " + std::to_string(shape.roll_fraction) + " was given.");
    }
    const std::pair<const char *, float> shape_terms[] = {{"longitudinal_curvature", shape.longitudinal_curvature},
                                                          {"longitudinal_curvature_exponent", shape.longitudinal_curvature_exponent},
                                                          {"lateral_curvature", shape.lateral_curvature},
                                                          {"midrib_fold_fraction", shape.midrib_fold_fraction},
                                                          {"petiole_roll", shape.petiole_roll},
                                                          {"wave_period", shape.wave_period},
                                                          {"wave_amplitude", shape.wave_amplitude},
                                                          {"sweep_curvature", shape.sweep_curvature}};
    for (const auto &term: shape_terms) {
        if (!std::isfinite(term.second)) {
            helios_runtime_error(std::string("ERROR (buildLeafBladeLattice): The leaf shape value ") + term.first + " must be a finite number, but " + std::to_string(term.second) +
                                 " was given. Check the leaf prototype's parameter of that name, or the distribution it was sampled from.");
        }
    }

    // Swept evenly, the midrib is an arc of radius 1 / sweep_curvature, and the inner edge of a blade wider than twice that would pass through the arc's centre and fold back over itself
    if (std::fabs(shape.sweep_curvature) * 0.5f * shape.aspect_ratio >= 1.f) {
        helios_runtime_error("ERROR (buildLeafBladeLattice): A sweep_curvature of " + std::to_string(shape.sweep_curvature) + " rad on a blade of aspect ratio " + std::to_string(shape.aspect_ratio) +
                             " would fold the inner edge of the blade back over itself; the sweep must be less than 2 / aspect ratio = " + std::to_string(2.f / shape.aspect_ratio) + " rad in magnitude.");
    }

    const float aspect_ratio = shape.aspect_ratio;
    const float dx = 1.f / float(Nx); // length of leaf subdivision in the x-direction
    const float dy = aspect_ratio / float(Ny); // length of leaf subdivision in the y-direction
    const uint cells_per_side = Ny / 2;
    const float half_width = 0.5f * aspect_ratio;

    // The cross-section is a planar curve described by its tangent angle as a function of arc length s from the midrib, psi(s) = fold + lateral + roll. Each lattice cell is laid along that curve with
    // its own length dy, so the cross-section bends without stretching however coarse the lattice: the blade keeps its area and the texture keeps its outline.
    //  - fold: the midrib fold, a V of constant angle on each side (tapering along the blade, below);
    //  - lateral: the slope of lateral_curvature * (y / aspect_ratio)^4, the profile this term has always had, evaluated at the arc length rather than the flat width;
    //  - roll: constant curvature roll_fraction * pi / half_width, which wraps the half-width onto an arc of half-angle roll_fraction * pi.
    // A segment is laid along the mean direction of the curve over its own length, so for a pure roll the vertices land on a circle and the facets are its chords.
    const bool pure_fold = shape.lateral_curvature == 0.f && shape.roll_fraction == 0.f;
    const float roll_curvature = shape.roll_fraction * float(M_PI) / half_width;
    constexpr int substeps_per_cell = 16;

    // cross_section[i][k] is the (lateral, vertical) position of the vertex k cells out from the midrib at station i
    std::vector<std::vector<vec2>> cross_section(Nx + 1, std::vector<vec2>(cells_per_side + 1, make_vec2(0, 0)));
    for (uint i = 0; i <= Nx && !pure_fold; i++) {
        const float x = float(i) * dx;
        const float fold_angle = 0.5f * shape.midrib_fold_fraction * 1.5f * (1.f - x * x) * float(M_PI);
        for (uint k = 1; k <= cells_per_side; k++) {
            float sum_cos = 0.f;
            float sum_sin = 0.f;
            for (int m = 0; m < substeps_per_cell; m++) {
                const float s = (float(k - 1) + (float(m) + 0.5f) / float(substeps_per_cell)) * dy;
                const float lateral_slope = 4.f * shape.lateral_curvature * s * s * s / (aspect_ratio * aspect_ratio * aspect_ratio * aspect_ratio);
                const float psi = fold_angle + atanf(lateral_slope) + roll_curvature * s;
                sum_cos += cosf(psi);
                sum_sin += sinf(psi);
            }
            const float direction_length = sqrtf(sum_cos * sum_cos + sum_sin * sum_sin);
            cross_section.at(i).at(k) = cross_section.at(i).at(k - 1) + dy * make_vec2(sum_cos, sum_sin) / direction_length;
        }
    }

    // Longitudinal curvature bends the blade along its midrib without stretching it. midrib_angle[i] is the angle the midrib's tangent has turned through by station i, and the midrib is laid by walking
    // out from the base one station at a time, each segment dx long along the mean of the tangents at its two ends, so the midrib keeps the blade's length and every part of it keeps its own. Each
    // cross-section is then carried rigidly along the midrib, turned with its tangent, so the fold, lateral curvature and petiole roll ride on the bent midrib unchanged.
    //
    // The tangent turns through longitudinal_curvature radians in all from base to tip; the exponent sets how that turn is distributed along the blade rather than how much of it there is - see
    // LeafPrototype::longitudinal_curvature_exponent - and is clamped to at least 1 because a smaller value would put a cusp at the leaf base.
    const bool longitudinally_curved = shape.longitudinal_curvature != 0.f;
    std::vector<float> midrib_angle(Nx + 1, 0.f);
    std::vector<vec3> midrib_station(Nx + 1, nullorigin);

    // Sweep bends the midrib within the blade's own plane, again without stretching it. With a sweep the midrib has two curvatures, so it is laid by carrying a frame out from the base - its columns the
    // midrib's tangent, the blade's lateral axis and its normal - and turning it at each station about its own normal by the sweep's share and about its own lateral axis by the longitudinal curvature's
    // share, both at once as a single rotation so that neither is applied first. Each segment is laid dx long along the frame turned half way through its station's turn, the mean tangent over the segment,
    // and each cross-section is carried rigidly with the frame, so the fold, lateral curvature, roll, petiole roll and waves ride on the swept midrib unchanged. The sweep is spread evenly along the blade,
    // making the midrib of a blade with no longitudinal curvature a circular arc. A blade without a sweep keeps the paths above and below, which build it exactly as they always have.
    const bool swept = shape.sweep_curvature != 0.f;
    std::vector<MidribRotation> station_frame;
    if (swept) {
        const float curvature_exponent = fmaxf(1.f, shape.longitudinal_curvature_exponent);
        const double sweep_turn = double(shape.sweep_curvature) * double(dx);
        station_frame.assign(Nx + 1, MidribRotation());
        double station_x = 0.0;
        double station_y = 0.0;
        double station_z = 0.0;
        for (uint i = 1; i <= Nx; i++) {
            const float x = float(i) * dx;
            // The same share of the longitudinal curvature, with the same sign, as the path below gives this station
            const double bend_turn = longitudinally_curved ? -double(atanf(curvature_exponent * shape.longitudinal_curvature * powf(x, curvature_exponent - 1.f) * dx)) : 0.0;
            const double turn = std::sqrt(sweep_turn * sweep_turn + bend_turn * bend_turn);
            // In the frame's own axes the normal is z and the lateral axis y. The axis is kept in double precision, since it is composed into the frame once per station.
            const double axis_y = bend_turn / turn;
            const double axis_z = sweep_turn / turn;
            const MidribRotation half_turned = station_frame.at(i - 1).after(midribAxisRotation(0.0, axis_y, axis_z, 0.5 * turn));
            station_x += double(dx) * half_turned.m[0];
            station_y += double(dx) * half_turned.m[3];
            station_z += double(dx) * half_turned.m[6];
            midrib_station.at(i) = make_vec3(float(station_x), float(station_y), float(station_z));
            station_frame.at(i) = station_frame.at(i - 1).after(midribAxisRotation(0.0, axis_y, axis_z, turn));
        }
    } else if (longitudinally_curved) {
        const float curvature_exponent = fmaxf(1.f, shape.longitudinal_curvature_exponent);
        double station_x = 0.0;
        double station_z = 0.0;
        for (uint i = 1; i <= Nx; i++) {
            const float x = float(i) * dx;
            midrib_angle.at(i) = midrib_angle.at(i - 1) - atanf(curvature_exponent * shape.longitudinal_curvature * powf(x, curvature_exponent - 1.f) * dx);
            const vec3 segment = rotatePointAboutLine(make_vec3(dx, 0, 0), nullorigin, make_vec3(0, 1, 0), 0.5f * (midrib_angle.at(i - 1) + midrib_angle.at(i)));
            station_x += segment.x;
            station_z += segment.z;
            midrib_station.at(i) = make_vec3(float(station_x), 0.f, float(station_z));
        }
    }

    std::vector<vec3> lattice(size_t(Nx + 1) * size_t(Ny + 1));

    for (int j = 0; j <= int(Ny); j++) {
        for (int i = 0; i <= int(Nx); i++) {

            const float x = float(i) * dx; // x-coordinate of leaf subdivision
            const float y = float(j) * dy - half_width; // flat y-coordinate of leaf subdivision, which is also its arc length from the midrib

            // Midrib folding, tapering along the blade. A leaf is most strongly channelled where its midrib is a prominent keel, near the base, and flattens out toward the tip as the midrib thins away;
            // folding the blade by the same amount along its whole length instead gives a leaf that is still V-shaped at the tip, which reads as a stiff gutter rather than a leaf.
            //
            // The taper is normalised to average one over the blade, so the parameter keeps meaning the same average fold it always did and an existing species is not silently flattened - only the
            // distribution of that fold along the leaf changes, from uniform to base-weighted.
            float y_section;
            float z_section;
            if (pure_fold) {
                // Written out in closed form so that a blade with only a fold is built exactly as it always was.
                const float local_fold = shape.midrib_fold_fraction * 1.5f * (1.f - x * x);
                y_section = cosf(0.5f * local_fold * M_PI) * y;
                z_section = sinf(0.5f * local_fold * M_PI) * fabs(y);
            } else {
                const int cells_out = std::abs(j - int(cells_per_side));
                const float side = j < int(cells_per_side) ? -1.f : 1.f;
                y_section = side * cross_section.at(i).at(cells_out).x;
                z_section = cross_section.at(i).at(cells_out).y;
            }

            // petiole roll
            float z_petiole = 0;
            if (shape.petiole_roll != 0.0f) {
                z_petiole = fmin(0.1f, shape.petiole_roll * powf(7.f * y / aspect_ratio, 4) * exp(-70.f * (x))) - 0.01 * shape.petiole_roll / fabs(shape.petiole_roll);
            }

            // vertical displacement for leaf wave at each of the four subdivision vertices.
            // The wave is applied along the local surface normal *after* the longitudinal
            // curvature and buckle rotations, so the bumps don't get tilted into the leaf
            // tangent direction (which would visually flatten the wave past the buckle).
            float z_wave = 0;
            if (shape.wave_period > 0.0f && shape.wave_amplitude > 0.0f) {
                const float wave_phase = (x + shape.wave_period * float(j >= 0.5 * Ny)) * M_PI / shape.wave_period;
                z_wave = 2.f * fabs(y) * shape.wave_amplitude * sinf(wave_phase);
            }

            if (swept) {
                // The cross-section offset and the wave displacement, both carried with the frame at this station
                const MidribRotation &frame = station_frame.at(i);
                const vec3 swept_vertex = midrib_station.at(i) + frame.apply(make_vec3(0.f, y_section, z_section + z_petiole)) + z_wave * frame.apply(make_vec3(0.f, 0.f, 1.f));
                lattice.at(size_t(j) * (Nx + 1) + size_t(i)) = swept_vertex + shape.lattice_offset;
                continue;
            }

            vec3 vertex = make_vec3(x, y_section, z_section + z_petiole);

            float rot_angle = 0.f;

            if (longitudinally_curved) {
                // The cross-section offset from the midrib, turned with the midrib's tangent at this station; rot_angle then orients the wave displacement along the bent blade's normal.
                rot_angle = midrib_angle.at(i);
                vertex = midrib_station.at(i) + rotatePointAboutLine(make_vec3(0.f, y_section, z_section + z_petiole), nullorigin, make_vec3(0, 1, 0), rot_angle);
            }

            // apply wave displacement along the rotated leaf-surface normal
            if (z_wave != 0.f) {
                vertex.x += z_wave * sinf(rot_angle);
                vertex.z += z_wave * cosf(rot_angle);
            }

            lattice.at(size_t(j) * (Nx + 1) + size_t(i)) = vertex + shape.lattice_offset;
        }
    }

    return lattice;
}

namespace {

    //! Least rotation that takes unit vector a to unit vector b: I + K + K^2 / (1 + a.b), with K the cross-product matrix of a x b
    MidribRotation midribLeastRotation(const vec3 &a, const vec3 &b, const char *caller) {
        const double ax = a.x, ay = a.y, az = a.z;
        const double bx = b.x, by = b.y, bz = b.z;
        const double c = ax * bx + ay * by + az * bz;
        // Near a reversal the formula divides by almost nothing, and inputs normalized in single precision no longer give a rotation
        if (c <= -1.0 + 1e-4) {
            helios_runtime_error(std::string("ERROR (") + caller + "): The midrib turns back on itself between two neighbouring stations, so the blade cannot be carried along it.");
        }
        const double kx = ay * bz - az * by;
        const double ky = az * bx - ax * bz;
        const double kz = ax * by - ay * bx;
        const double K[9] = {0, -kz, ky, kz, 0, -kx, -ky, kx, 0};
        double K2[9];
        for (int row = 0; row < 3; row++) {
            for (int column = 0; column < 3; column++) {
                K2[row * 3 + column] = K[row * 3] * K[column] + K[row * 3 + 1] * K[3 + column] + K[row * 3 + 2] * K[6 + column];
            }
        }
        MidribRotation r;
        for (int e = 0; e < 9; e++) {
            r.m[e] += K[e] + K2[e] / (1.0 + c);
        }
        return r;
    }

    //! Check the dimensions of a lattice and a set of midrib stations
    void checkMidribLattice(const std::vector<vec3> &rest_vertices, uint Nx, uint Ny, size_t station_count, const char *caller) {
        if (Nx == 0 || Ny < 2 || Ny % 2 != 0) {
            helios_runtime_error(std::string("ERROR (") + caller + "): A leaf blade lattice needs at least one subdivision along the blade and an even number of at least two across it, but " + std::to_string(Nx) + " x " +
                                 std::to_string(Ny) + " was given.");
        }
        if (rest_vertices.size() != size_t(Nx + 1) * size_t(Ny + 1)) {
            helios_runtime_error(std::string("ERROR (") + caller + "): Expected " + std::to_string(size_t(Nx + 1) * size_t(Ny + 1)) + " lattice vertices for a " + std::to_string(Nx) + " x " + std::to_string(Ny) +
                                 " lattice, but " + std::to_string(rest_vertices.size()) + " were given.");
        }
        if (station_count != size_t(Nx) + 1) {
            helios_runtime_error(std::string("ERROR (") + caller + "): Expected one midrib station per lattice column (" + std::to_string(Nx + 1) + "), but " + std::to_string(station_count) + " were given.");
        }
    }

    //! Midrib row of a lattice
    std::vector<vec3> latticeMidrib(const std::vector<vec3> &vertices, uint Nx, uint Ny) {
        std::vector<vec3> midrib(Nx + 1);
        for (uint i = 0; i <= Nx; i++) {
            midrib.at(i) = vertices.at(size_t(Ny / 2) * (Nx + 1) + i);
        }
        return midrib;
    }

    //! Direction of the midrib at each station: that of the segment ending there, and for the base that of the first segment
    std::vector<vec3> midribStationDirections(const std::vector<vec3> &stations, const char *caller) {
        std::vector<vec3> directions(stations.size());
        for (size_t i = 1; i < stations.size(); i++) {
            const vec3 segment = stations.at(i) - stations.at(i - 1);
            const float length = segment.magnitude();
            if (!(length > 0.f) || !std::isfinite(length)) {
                helios_runtime_error(std::string("ERROR (") + caller + "): Midrib stations " + std::to_string(i - 1) + " and " + std::to_string(i) + " coincide (or are not finite), so the midrib has no direction there.");
            }
            directions.at(i) = segment / length;
        }
        directions.at(0) = directions.at(1);
        return directions;
    }

    //! Untwisted rotation of each station of a blade laid along a midrib (see layLeafLatticeAlongMidrib())
    std::vector<MidribRotation> untwistedMidribRotations(const std::vector<vec3> &rest_directions, const std::vector<vec3> &new_directions, const char *caller) {
        std::vector<MidribRotation> rotations(rest_directions.size());
        for (size_t i = 1; i < rest_directions.size(); i++) {
            const vec3 carried = rotations.at(i - 1).apply(rest_directions.at(i));
            rotations.at(i) = midribLeastRotation(normalize(carried), new_directions.at(i), caller).after(rotations.at(i - 1));
        }
        return rotations;
    }

    //! Rotation of each station of a blade laid along a midrib, twisted by its roll (see layLeafLatticeAlongMidrib())
    std::vector<MidribRotation> twistedMidribRotations(const std::vector<vec3> &rest_midrib, const std::vector<vec3> &station_positions, const std::vector<float> &station_rolls, const char *caller) {
        const std::vector<vec3> new_directions = midribStationDirections(station_positions, caller);
        std::vector<MidribRotation> rotations = untwistedMidribRotations(midribStationDirections(rest_midrib, caller), new_directions, caller);
        if (!station_rolls.empty()) {
            for (size_t i = 0; i < rotations.size(); i++) {
                if (station_rolls.at(i) != 0.f) {
                    rotations.at(i) = midribAxisRotation(new_directions.at(i), station_rolls.at(i)).after(rotations.at(i));
                }
            }
        }
        return rotations;
    }

    //! Signed angle from a to b about a unit axis, both taken perpendicular to it; NaN if either has no component perpendicular to it
    float signedAngleAbout(const vec3 &a, const vec3 &b, const vec3 &axis) {
        const vec3 a_perpendicular = a - (a * axis) * axis;
        const vec3 b_perpendicular = b - (b * axis) * axis;
        const float scale = std::max(a.magnitude(), b.magnitude());
        if (a_perpendicular.magnitude() <= 1e-4f * scale || b_perpendicular.magnitude() <= 1e-4f * scale) {
            return std::numeric_limits<float>::quiet_NaN();
        }
        return std::atan2(cross(a_perpendicular, b_perpendicular) * axis, a_perpendicular * b_perpendicular);
    }

    //! Check a vector of station rolls, which may be empty
    void checkMidribRolls(const std::vector<float> &station_rolls, size_t station_count, const char *caller) {
        if (!station_rolls.empty() && station_rolls.size() != station_count) {
            helios_runtime_error(std::string("ERROR (") + caller + "): Expected one roll per midrib station (" + std::to_string(station_count) + ") or none, but " + std::to_string(station_rolls.size()) + " were given.");
        }
        for (const float roll: station_rolls) {
            if (!std::isfinite(roll)) {
                helios_runtime_error(std::string("ERROR (") + caller + "): The midrib rolls must be finite.");
            }
        }
    }

} // namespace

std::vector<float> leafMidribStationFractions(const std::vector<helios::vec3> &rest_vertices, uint Nx, uint Ny, float *midrib_length) {
    checkMidribLattice(rest_vertices, Nx, Ny, size_t(Nx) + 1, "leafMidribStationFractions");
    const std::vector<vec3> midrib = latticeMidrib(rest_vertices, Nx, Ny);
    std::vector<float> fractions(Nx + 1, 0.f);
    for (uint i = 1; i <= Nx; i++) {
        fractions.at(i) = fractions.at(i - 1) + (midrib.at(i) - midrib.at(i - 1)).magnitude();
    }
    const float length = fractions.back();
    if (!(length > 0.f)) {
        helios_runtime_error("ERROR (leafMidribStationFractions): The midrib of the lattice has no length.");
    }
    for (float &fraction: fractions) {
        fraction /= length;
    }
    fractions.back() = 1.f;
    if (midrib_length != nullptr) {
        *midrib_length = length;
    }
    return fractions;
}

namespace {
    //! Cumulative arclength of a polyline, with its points checked
    std::vector<float> checkedPolylineArclengths(const std::vector<vec3> &polyline, const char *caller) {
        if (polyline.size() < 2) {
            helios_runtime_error(std::string("ERROR (") + caller + "): A polyline needs at least two points, but " + std::to_string(polyline.size()) + " were given.");
        }
        std::vector<float> arclength(polyline.size(), 0.f);
        for (size_t node = 1; node < polyline.size(); node++) {
            const float segment = (polyline.at(node) - polyline.at(node - 1)).magnitude();
            if (!(segment > 0.f) || !std::isfinite(segment)) {
                helios_runtime_error(std::string("ERROR (") + caller + "): Points " + std::to_string(node - 1) + " and " + std::to_string(node) + " of the polyline coincide or are not finite.");
            }
            arclength.at(node) = arclength.at(node - 1) + segment;
        }
        return arclength;
    }

    //! Segment of a polyline containing a given arclength, and the fraction of the way along it
    std::pair<size_t, float> polylineSegmentAt(const std::vector<float> &arclength, float s) {
        size_t segment = 0;
        while (segment + 2 < arclength.size() && s > arclength.at(segment + 1)) {
            segment++;
        }
        const float t = std::clamp((s - arclength.at(segment)) / (arclength.at(segment + 1) - arclength.at(segment)), 0.f, 1.f);
        return {segment, t};
    }
} // namespace

std::vector<helios::vec3> placeMidribStationsAlongPolyline(const std::vector<helios::vec3> &polyline, const std::vector<float> &rest_segment_lengths, float &length_scale, std::vector<float> *station_fractions) {
    const std::vector<float> arclength = checkedPolylineArclengths(polyline, "placeMidribStationsAlongPolyline");
    if (rest_segment_lengths.empty()) {
        helios_runtime_error("ERROR (placeMidribStationsAlongPolyline): A midrib needs at least one segment.");
    }
    double rest_length = 0;
    for (const float segment_length: rest_segment_lengths) {
        if (!(segment_length > 0.f) || !std::isfinite(segment_length)) {
            helios_runtime_error("ERROR (placeMidribStationsAlongPolyline): Every rest segment length of the midrib must be positive and finite.");
        }
        rest_length += segment_length;
    }
    const double polyline_length = arclength.back();

    struct Walk {
        bool reached_every_station = false;
        std::vector<vec3> stations;
        std::vector<double> station_arclength;
    };

    // Walk the stations out along the polyline for one scale. Every point of the polyline between a station and the next lies within the sphere about the station whose radius is the next segment's
    // length, so the next station is where the polyline first leaves that sphere: the larger root of the quadratic on the segment it leaves from.
    auto walk = [&](double scale) {
        Walk result;
        result.stations.push_back(polyline.front());
        result.station_arclength.push_back(0.0);
        size_t segment = 0;
        double t_start = 0;
        for (const float segment_length: rest_segment_lengths) {
            const double radius = scale * double(segment_length);
            const vec3 &center = result.stations.back();
            bool found = false;
            while (segment + 1 < polyline.size()) {
                const vec3 &a = polyline.at(segment);
                const vec3 &b = polyline.at(segment + 1);
                const double dx = double(b.x) - a.x, dy = double(b.y) - a.y, dz = double(b.z) - a.z;
                const double ox = double(a.x) - center.x, oy = double(a.y) - center.y, oz = double(a.z) - center.z;
                const double qa = dx * dx + dy * dy + dz * dz;
                const double qb = 2.0 * (dx * ox + dy * oy + dz * oz);
                const double qc = ox * ox + oy * oy + oz * oz - radius * radius;
                const double discriminant = qb * qb - 4.0 * qa * qc;
                if (discriminant >= 0.0) {
                    const double t_exit = (-qb + std::sqrt(discriminant)) / (2.0 * qa);
                    if (t_exit >= t_start && t_exit <= 1.0) {
                        result.stations.push_back(make_vec3(float(a.x + t_exit * dx), float(a.y + t_exit * dy), float(a.z + t_exit * dz)));
                        result.station_arclength.push_back(arclength.at(segment) + t_exit * (double(arclength.at(segment + 1)) - arclength.at(segment)));
                        t_start = t_exit;
                        found = true;
                        break;
                    }
                }
                segment++;
                t_start = 0;
            }
            if (!found) {
                return result;
            }
        }
        result.reached_every_station = true;
        return result;
    };

    // The last station's position along the polyline grows with the scale, so the scale that puts it on the polyline's end is found by bisection. Chords are no longer than the arcs they span, so the
    // midrib's rest length stretched to the polyline's length reaches its end or beyond.
    double scale_short = 0;
    double scale_long = polyline_length / rest_length;
    for (int iteration = 0; iteration < 200 && scale_long - scale_short > 1e-15 * scale_long; iteration++) {
        const double scale = 0.5 * (scale_short + scale_long);
        const Walk trial = walk(scale);
        if (trial.reached_every_station && trial.station_arclength.back() < polyline_length) {
            scale_short = scale;
        } else {
            scale_long = scale;
        }
    }
    Walk placed = walk(scale_long);
    if (!placed.reached_every_station) {
        placed = walk(scale_short);
    }
    if (!placed.reached_every_station || polyline_length - placed.station_arclength.back() > 1e-5 * polyline_length) {
        helios_runtime_error("ERROR (placeMidribStationsAlongPolyline): The blade's midrib could not be laid along the polyline from its first point to its end. The polyline may double back on itself more "
                             "sharply than the blade's lattice can follow; give it fewer, smoother turns or a lattice with more subdivisions along the blade.");
    }
    // The end is where the bisection put the last station to within rounding; it is placed there exactly.
    placed.stations.back() = polyline.back();
    placed.station_arclength.back() = polyline_length;

    length_scale = float(scale_long);
    if (station_fractions != nullptr) {
        station_fractions->resize(placed.station_arclength.size());
        for (size_t station = 0; station < placed.station_arclength.size(); station++) {
            station_fractions->at(station) = float(placed.station_arclength.at(station) / polyline_length);
        }
    }
    return placed.stations;
}

std::vector<float> resamplePolylineValuesAtFractions(const std::vector<helios::vec3> &polyline, const std::vector<float> &values, const std::vector<float> &fractions) {
    const std::vector<float> arclength = checkedPolylineArclengths(polyline, "resamplePolylineValuesAtFractions");
    if (values.size() != polyline.size()) {
        helios_runtime_error("ERROR (resamplePolylineValuesAtFractions): Expected one value per polyline point (" + std::to_string(polyline.size()) + "), but " + std::to_string(values.size()) + " were given.");
    }
    std::vector<float> resampled(fractions.size());
    for (size_t k = 0; k < fractions.size(); k++) {
        if (fractions.at(k) <= 0.f) {
            resampled.at(k) = values.front();
        } else if (fractions.at(k) >= 1.f) {
            resampled.at(k) = values.back();
        } else {
            const auto [segment, t] = polylineSegmentAt(arclength, fractions.at(k) * arclength.back());
            resampled.at(k) = values.at(segment) + t * (values.at(segment + 1) - values.at(segment));
        }
    }
    return resampled;
}

std::vector<helios::vec3> layLeafLatticeAlongMidrib(const std::vector<helios::vec3> &rest_vertices, uint Nx, uint Ny, const std::vector<helios::vec3> &station_positions, const std::vector<float> &station_rolls,
                                                    float scale) {
    constexpr const char *caller = "layLeafLatticeAlongMidrib";
    checkMidribLattice(rest_vertices, Nx, Ny, station_positions.size(), caller);
    checkMidribRolls(station_rolls, station_positions.size(), caller);

    const std::vector<vec3> rest_midrib = latticeMidrib(rest_vertices, Nx, Ny);
    const std::vector<MidribRotation> rotations = twistedMidribRotations(rest_midrib, station_positions, station_rolls, caller);

    std::vector<vec3> laid(rest_vertices.size());
    for (uint j = 0; j <= Ny; j++) {
        for (uint i = 0; i <= Nx; i++) {
            const size_t index = size_t(j) * (Nx + 1) + i;
            laid.at(index) = station_positions.at(i) + rotations.at(i).apply((rest_vertices.at(index) - rest_midrib.at(i)) * scale);
        }
    }
    return laid;
}

std::vector<helios::vec3> carryPointsAlongMidrib(const std::vector<helios::vec3> &rest_vertices, uint Nx, uint Ny, const std::vector<helios::vec3> &station_positions, const std::vector<float> &station_rolls, float scale,
                                                 const std::vector<helios::vec3> &points) {
    constexpr const char *caller = "carryPointsAlongMidrib";
    checkMidribLattice(rest_vertices, Nx, Ny, station_positions.size(), caller);
    checkMidribRolls(station_rolls, station_positions.size(), caller);

    const std::vector<vec3> rest_midrib = latticeMidrib(rest_vertices, Nx, Ny);
    const std::vector<MidribRotation> rotations = twistedMidribRotations(rest_midrib, station_positions, station_rolls, caller);
    auto carryWithStation = [&](uint station, const vec3 &point) { return station_positions.at(station) + rotations.at(station).apply((point - rest_midrib.at(station)) * scale); };

    std::vector<vec3> carried(points.size());
    for (size_t p = 0; p < points.size(); p++) {
        const vec3 &point = points.at(p);
        if (point.x <= rest_midrib.front().x) {
            // Behind the blade's base, where nothing bends
            carried.at(p) = point;
            continue;
        }
        uint station = 1;
        while (station < Nx && rest_midrib.at(station).x < point.x) {
            station++;
        }
        const float x_inner = rest_midrib.at(station - 1).x;
        const float x_outer = rest_midrib.at(station).x;
        const float t = x_outer > x_inner ? std::clamp((point.x - x_inner) / (x_outer - x_inner), 0.f, 1.f) : 1.f;
        carried.at(p) = (1.f - t) * carryWithStation(station - 1, point) + t * carryWithStation(station, point);
    }
    return carried;
}

std::vector<helios::vec3> leafMidribStationNormals(const std::vector<helios::vec3> &rest_vertices, uint Nx, uint Ny, const std::vector<helios::vec3> &station_positions, const std::vector<float> &station_rolls) {
    constexpr const char *caller = "leafMidribStationNormals";
    checkMidribLattice(rest_vertices, Nx, Ny, station_positions.size(), caller);
    checkMidribRolls(station_rolls, station_positions.size(), caller);

    const std::vector<vec3> new_directions = midribStationDirections(station_positions, caller);
    const std::vector<vec3> rest_midrib = latticeMidrib(rest_vertices, Nx, Ny);
    const std::vector<MidribRotation> rotations = twistedMidribRotations(rest_midrib, station_positions, station_rolls, caller);
    // The blade's lateral axis at each station of its rest lattice: the base's, +y, carried along the rest midrib without twisting, as the lattice builder carries each cross-section. On a blade bent
    // only out of its plane, whose midrib stations all share one lateral coordinate, every turn is about +y and leaves it exactly +y; on one swept within its plane (LeafShapeValues::sweep_curvature) it
    // turns with the sweep.
    const std::vector<vec3> rest_directions = midribStationDirections(rest_midrib, caller);
    const std::vector<MidribRotation> rest_frames = untwistedMidribRotations(std::vector<vec3>(rest_directions.size(), make_vec3(1, 0, 0)), rest_directions, caller);
    std::vector<vec3> normals(Nx + 1);
    for (uint i = 0; i <= Nx; i++) {
        // The twist is about the midrib, so the twisted lateral axis stays perpendicular to it
        normals.at(i) = normalize(cross(new_directions.at(i), rotations.at(i).apply(rest_frames.at(i).apply(make_vec3(0, 1, 0)))));
    }
    return normals;
}

std::vector<float> leafMidribRollsFromNormals(const std::vector<helios::vec3> &rest_vertices, uint Nx, uint Ny, const std::vector<helios::vec3> &station_positions, const std::vector<helios::vec3> &station_normals) {
    constexpr const char *caller = "leafMidribRollsFromNormals";
    checkMidribLattice(rest_vertices, Nx, Ny, station_positions.size(), caller);
    if (station_normals.size() != station_positions.size()) {
        helios_runtime_error("ERROR (leafMidribRollsFromNormals): Expected one normal per midrib station (" + std::to_string(station_positions.size()) + "), but " + std::to_string(station_normals.size()) + " were given.");
    }
    const std::vector<vec3> untwisted = leafMidribStationNormals(rest_vertices, Nx, Ny, station_positions, {});
    const std::vector<vec3> new_directions = midribStationDirections(station_positions, caller);
    std::vector<float> rolls(Nx + 1);
    for (uint i = 0; i <= Nx; i++) {
        const vec3 &normal = station_normals.at(i);
        if (!std::isfinite(normal.x) || !std::isfinite(normal.y) || !std::isfinite(normal.z) || normal.magnitude() == 0.f) {
            helios_runtime_error("ERROR (leafMidribRollsFromNormals): The blade normal at midrib station " + std::to_string(i) + " is zero or not finite.");
        }
        rolls.at(i) = signedAngleAbout(untwisted.at(i), normal, new_directions.at(i));
        if (std::isnan(rolls.at(i))) {
            helios_runtime_error("ERROR (leafMidribRollsFromNormals): The blade normal given at midrib station " + std::to_string(i) +
                                 " is (nearly) parallel to the midrib there, so it does not fix how the blade is turned about the midrib. A blade's normal is perpendicular to its midrib.");
        }
    }
    return rolls;
}

std::vector<float> measureLeafMidribRolls(const std::vector<helios::vec3> &rest_vertices, const std::vector<helios::vec3> &current_vertices, uint Nx, uint Ny) {
    constexpr const char *caller = "measureLeafMidribRolls";
    checkMidribLattice(rest_vertices, Nx, Ny, size_t(Nx) + 1, caller);
    if (current_vertices.size() != rest_vertices.size()) {
        helios_runtime_error("ERROR (measureLeafMidribRolls): The current lattice has " + std::to_string(current_vertices.size()) + " vertices and the rest lattice " + std::to_string(rest_vertices.size()) + ".");
    }
    const std::vector<vec3> rest_directions = midribStationDirections(latticeMidrib(rest_vertices, Nx, Ny), caller);
    const std::vector<vec3> new_directions = midribStationDirections(latticeMidrib(current_vertices, Nx, Ny), caller);
    const std::vector<MidribRotation> rotations = untwistedMidribRotations(rest_directions, new_directions, caller);
    const size_t last_row = size_t(Ny) * (Nx + 1);
    std::vector<float> rolls(Nx + 1, 0.f);
    for (uint i = 0; i <= Nx; i++) {
        const vec3 rest_across = rotations.at(i).apply(rest_vertices.at(last_row + i) - rest_vertices.at(i));
        const vec3 current_across = current_vertices.at(last_row + i) - current_vertices.at(i);
        const float roll = signedAngleAbout(rest_across, current_across, new_directions.at(i));
        if (std::isnan(roll)) {
            helios_runtime_error("ERROR (measureLeafMidribRolls): The row across the blade at midrib station " + std::to_string(i) + " lies along the midrib, so its twist about the midrib cannot be measured.");
        }
        rolls.at(i) = roll;
    }
    return rolls;
}

uint GenericLeafPrototype(helios::Context *context_ptr, LeafPrototype *prototype_parameters, int compound_leaf_index) {

    // If OBJ model file is specified, load it and return the object ID
    if (!prototype_parameters->OBJ_model_file.empty()) {
        // Resolve OBJ file path (allows users to specify simple paths like "MyLeaf.obj")
        std::string resolved_obj = PlantArchitecture::resolveTextureFile(prototype_parameters->OBJ_model_file);
        return context_ptr->addPolymeshObject(context_ptr->loadOBJ(resolved_obj.c_str(), prototype_parameters->leaf_offset, 0, nullrotation, RGB::black, "ZUP", true));
    }

    std::string leaf_texture;
    if (!prototype_parameters->leaf_texture_series.empty()) {
        leaf_texture = prototype_parameters->getTextureSeriesVariant(compound_leaf_index, prototype_parameters->texture_series_selector).front();
    } else if (prototype_parameters->leaf_texture_file.empty()) {
        helios_runtime_error("ERROR (PlantArchitecture): Leaf prototype texture file was not specified.");
    } else if (prototype_parameters->leaf_texture_file.size() == 1) {
        leaf_texture = prototype_parameters->leaf_texture_file.begin()->second;
    } else if (prototype_parameters->leaf_texture_file.find(compound_leaf_index) == prototype_parameters->leaf_texture_file.end()) {
        helios_runtime_error("ERROR (PlantArchitecture): Leaf prototype texture file for compound leaf index " + std::to_string(compound_leaf_index) + " was not found.");
    } else {
        leaf_texture = prototype_parameters->leaf_texture_file[compound_leaf_index];
    }

    // Resolve leaf texture path (allows users to specify simple paths like "AlmondLeaf.png")
    leaf_texture = PlantArchitecture::resolveTextureFile(leaf_texture);

    // Checked when the leaf is built rather than when it first reaches each image, which could be far into a simulation
    if (!prototype_parameters->leaf_texture_series.empty()) {
        for (const std::string &stage_texture: prototype_parameters->getTextureSeriesVariant(compound_leaf_index, prototype_parameters->texture_series_selector)) {
            context_ptr->validateColorTexture(leaf_texture, PlantArchitecture::resolveTextureFile(stage_texture));
        }
    }

    // -- main leaf generation code -- //

    std::vector<uint> UUIDs;

    uint Nx = prototype_parameters->subdivisions; // number of leaf subdivisions in the x-direction (longitudinal)
    uint Ny = ceil(prototype_parameters->leaf_aspect_ratio.val() * float(Nx)); // number of leaf subdivisions in the y-direction (lateral)

    if (Ny % 2 != 0) { // Ny must be even
        Ny = Ny + 1;
    }

    const float dx = 1.f / float(Nx); // length of leaf subdivision in the x-direction
    const float dy = prototype_parameters->leaf_aspect_ratio.val() / float(Ny); // length of leaf subdivision in the y-direction

    if (!std::isfinite(prototype_parameters->roll_fraction.val()) || prototype_parameters->roll_fraction.val() < 0.f || prototype_parameters->roll_fraction.val() > 1.f) {
        helios_runtime_error("ERROR (PlantArchitecture): Leaf prototype roll_fraction must be between 0 (flat) and 1 (rolled into a closed tube), but " + std::to_string(prototype_parameters->roll_fraction.val()) + " was given.");
    }

    LeafShapeValues shape;
    shape.aspect_ratio = prototype_parameters->leaf_aspect_ratio.val();
    shape.midrib_fold_fraction = prototype_parameters->midrib_fold_fraction.val();
    shape.longitudinal_curvature = prototype_parameters->longitudinal_curvature.val();
    shape.longitudinal_curvature_exponent = prototype_parameters->longitudinal_curvature_exponent.val();
    shape.lateral_curvature = prototype_parameters->lateral_curvature.val();
    shape.petiole_roll = prototype_parameters->petiole_roll.val();
    shape.wave_period = prototype_parameters->wave_period.val();
    shape.wave_amplitude = prototype_parameters->wave_amplitude.val();
    shape.roll_fraction = prototype_parameters->roll_fraction.val();
    shape.sweep_curvature = prototype_parameters->sweep_curvature.val();
    shape.subdivisions_x = Nx;
    shape.subdivisions_y = Ny;
    // Built at the origin; the offsets are applied to the primitives below, and recorded in the shape once they are known.
    shape.lattice_offset = nullorigin;
    const std::vector<vec3> lattice = buildLeafBladeLattice(shape);

    std::vector<std::vector<vec3>> vertices;
    resize_vector(vertices, Nx + 1, Ny + 1);
    for (int j = 0; j <= Ny; j++) {
        for (int i = 0; i <= Nx; i++) {
            vertices.at(j).at(i) = lattice.at(size_t(j) * (Nx + 1) + size_t(i));
        }
    }

    // The leaf is a regular (Nx+1) x (Ny+1) lattice, so which facets meet at each vertex is known exactly. Recording it as an indexed face set lets consumers that reconstruct a field across the mesh - camera
    // flux smoothing in the radiation model, vertex normals, shared-vertex OBJ export - see the leaf as one connected surface rather than as a bag of loose triangles.
    std::vector<vec3> mesh_vertices;
    std::vector<vec2> mesh_vertex_uv;
    mesh_vertices.reserve(size_t(Nx + 1) * size_t(Ny + 1));
    mesh_vertex_uv.reserve(size_t(Nx + 1) * size_t(Ny + 1));
    for (int j = 0; j <= Ny; j++) {
        for (int i = 0; i <= Nx; i++) {
            mesh_vertices.push_back(vertices.at(j).at(i));
            // The texture coordinate of a lattice vertex is a function of its indices alone, so neighbouring facets agree on it and it can be stored per vertex rather than per corner.
            mesh_vertex_uv.push_back(make_vec2(float(i) * dx, float(j) * dy / prototype_parameters->leaf_aspect_ratio.val()));
        }
    }
    auto latticeVertexIndex = [Nx](int i, int j) { return j * (int(Nx) + 1) + i; };

    std::vector<int3> mesh_faces;
    std::vector<uint> mesh_face_UUIDs;

    for (int j = 0; j < Ny; j++) {
        for (int i = 0; i < Nx; i++) {

            const float x = float(i) * dx;
            const float y = float(j) * dy - 0.5f * prototype_parameters->leaf_aspect_ratio.val();
            vec2 uv0(x, (y + 0.5f * prototype_parameters->leaf_aspect_ratio.val()) / prototype_parameters->leaf_aspect_ratio.val());
            vec2 uv1(x + dx, (y + 0.5f * prototype_parameters->leaf_aspect_ratio.val()) / prototype_parameters->leaf_aspect_ratio.val());
            vec2 uv2(x + dx, (y + dy + 0.5f * prototype_parameters->leaf_aspect_ratio.val()) / prototype_parameters->leaf_aspect_ratio.val());
            vec2 uv3(x, (y + dy + 0.5f * prototype_parameters->leaf_aspect_ratio.val()) / prototype_parameters->leaf_aspect_ratio.val());

            vec3 v0 = vertices.at(j).at(i);
            vec3 v1 = vertices.at(j).at(i + 1);
            vec3 v2 = vertices.at(j + 1).at(i + 1);
            vec3 v3 = vertices.at(j + 1).at(i);

            // Add triangle 1 and check if it has effective area (including texture transparency)
            uint uuid1 = context_ptr->addTriangle(v0, v1, v2, leaf_texture.c_str(), uv0, uv1, uv2);
            if (context_ptr->getPrimitiveArea(uuid1) > 0) {
                UUIDs.push_back(uuid1);
                // Only the facets actually kept get a face entry, so the table continues to describe the geometry after the fully-transparent ones have been dropped.
                mesh_faces.push_back(make_int3(latticeVertexIndex(i, j), latticeVertexIndex(i + 1, j), latticeVertexIndex(i + 1, j + 1)));
                mesh_face_UUIDs.push_back(uuid1);
            } else {
                context_ptr->deletePrimitive(uuid1);
            }

            // Add triangle 2 and check if it has effective area (including texture transparency)
            uint uuid2 = context_ptr->addTriangle(v0, v2, v3, leaf_texture.c_str(), uv0, uv2, uv3);
            if (context_ptr->getPrimitiveArea(uuid2) > 0) {
                UUIDs.push_back(uuid2);
                mesh_faces.push_back(make_int3(latticeVertexIndex(i, j), latticeVertexIndex(i + 1, j + 1), latticeVertexIndex(i, j + 1)));
                mesh_face_UUIDs.push_back(uuid2);
            } else {
                context_ptr->deletePrimitive(uuid2);
            }
        }
    }

    // The lattice was built in the leaf's own frame, so every translation applied to the primitives has to be applied to the stored vertices as well or the face set would describe geometry that has moved.
    context_ptr->translatePrimitive(UUIDs, prototype_parameters->leaf_offset);
    for (vec3 &mesh_vertex: mesh_vertices) {
        mesh_vertex = mesh_vertex + prototype_parameters->leaf_offset;
    }
    shape.lattice_offset = prototype_parameters->leaf_offset;

    if (prototype_parameters->build_petiolule) {
        // The petiolule length is looked up by compound-leaf index the same way as the texture, so the terminal leaflet can carry a longer stalk than the laterals.
        float petiolule_length = 0.f;
        if (prototype_parameters->petiolule_length.empty()) {
            helios_runtime_error("ERROR (PlantArchitecture): Leaf prototype builds a petiolule but LeafPrototype::petiolule_length is empty.");
        } else if (prototype_parameters->petiolule_length.size() == 1) {
            petiolule_length = prototype_parameters->petiolule_length.begin()->second;
        } else if (prototype_parameters->petiolule_length.find(compound_leaf_index) == prototype_parameters->petiolule_length.end()) {
            helios_runtime_error("ERROR (PlantArchitecture): LeafPrototype::petiolule_length has no entry for compound leaf index " + std::to_string(compound_leaf_index) +
                                 ". With more than one entry, every leaflet index needs its own; give a single entry to use one length for all leaflets.");
        } else {
            petiolule_length = prototype_parameters->petiolule_length.at(compound_leaf_index);
        }
        // Set by Phytomer::buildLeafPrototype() from the petiole radius where this leaflet attaches, so that the stalk continues the petiole without a step.
        const float petiolule_radius = prototype_parameters->petiolule_radius_fraction;
        if (petiolule_length <= 0.f || petiolule_radius <= 0.f) {
            helios_runtime_error("ERROR (PlantArchitecture): A petiolule needs a positive length and radius (got length " + std::to_string(petiolule_length) + ", radius " + std::to_string(petiolule_radius) +
                                 "). The length is LeafPrototype::petiolule_length; the radius is taken from the petiole, so the petiole must have a positive radius.");
        }

        // The blade starts where the cylindrical part of the stalk ends.
        const vec3 blade_shift = make_vec3(petiolule_length, 0, 0);
        context_ptr->translatePrimitive(UUIDs, blade_shift);
        shape.lattice_offset = shape.lattice_offset + blade_shift;
        for (vec3 &mesh_vertex: mesh_vertices) {
            mesh_vertex = mesh_vertex + blade_shift;
        }

        // The stalk is a cylinder along the midrib axis from the leaflet base to the blade base, followed by a join under the blade base. A cylinder simply
        // stopping against a blade of zero thickness leaves a visible step, so over the join the stalk's cross-section flattens onto the blade plane: its
        // thickness falls to zero with zero slope at both ends, so it leaves the cylinder and meets the blade tangentially, while its width narrows to a
        // rounded tip on the midrib. Built directly into the leaf's face set, as rings of vertices, so that the combined object describes both surfaces.
        constexpr float petiolule_join_length_in_radii = 4.f;
        const float join_length = petiolule_join_length_in_radii * petiolule_radius;

        std::vector<float> ring_x = {0.f, petiolule_length};
        std::vector<float> ring_half_width = {petiolule_radius, petiolule_radius};
        std::vector<float> ring_half_thickness = {petiolule_radius, petiolule_radius};
        for (int ring = 1; ring < petiolule_join_rings; ring++) {
            const float t = float(ring) / float(petiolule_join_rings);
            ring_x.push_back(petiolule_length + t * join_length);
            ring_half_width.push_back(petiolule_radius * std::sqrt(1.f - t * t));
            ring_half_thickness.push_back(petiolule_radius * 0.5f * (1.f + cosf(float(M_PI) * t)));
        }

        const int first_ring_vertex = scast<int>(mesh_vertices.size());
        for (size_t ring = 0; ring < ring_x.size(); ring++) {
            for (int k = 0; k < petiolule_radial_subdivisions; k++) {
                const float theta = 2.f * float(M_PI) * float(k) / float(petiolule_radial_subdivisions);
                mesh_vertices.push_back(prototype_parameters->leaf_offset + make_vec3(ring_x.at(ring), ring_half_width.at(ring) * cosf(theta), ring_half_thickness.at(ring) * sinf(theta)));
                // The texture coordinate array has to stay parallel to the vertices. The petiolule is drawn in a flat colour rather than from a texture, so the entry
                // only keeps the arrays aligned and is never sampled.
                mesh_vertex_uv.push_back(make_vec2(0, 0));
            }
        }
        // The join closes to a single point on the midrib rather than a ring of coincident vertices, which would give zero-area facets.
        const int tip_vertex = scast<int>(mesh_vertices.size());
        mesh_vertices.push_back(prototype_parameters->leaf_offset + make_vec3(petiolule_length + join_length, 0, 0));
        mesh_vertex_uv.push_back(make_vec2(0, 0));

        std::vector<uint> UUIDs_petiolule;
        auto addPetioluleFacet = [&](int i0, int i1, int i2) {
            const uint UUID = context_ptr->addTriangle(mesh_vertices.at(i0), mesh_vertices.at(i1), mesh_vertices.at(i2));
            UUIDs_petiolule.push_back(UUID);
            mesh_faces.push_back(make_int3(i0, i1, i2));
            mesh_face_UUIDs.push_back(UUID);
        };
        // Wound so the facet normals point away from the stalk's axis.
        for (size_t ring = 0; ring + 1 < ring_x.size(); ring++) {
            for (int k = 0; k < petiolule_radial_subdivisions; k++) {
                const int k_next = (k + 1) % petiolule_radial_subdivisions;
                const int near_k = first_ring_vertex + int(ring) * petiolule_radial_subdivisions + k;
                const int near_next = first_ring_vertex + int(ring) * petiolule_radial_subdivisions + k_next;
                const int far_k = near_k + petiolule_radial_subdivisions;
                const int far_next = near_next + petiolule_radial_subdivisions;
                addPetioluleFacet(near_k, near_next, far_next);
                addPetioluleFacet(near_k, far_next, far_k);
            }
        }
        const int last_ring_start = first_ring_vertex + int(ring_x.size() - 1) * petiolule_radial_subdivisions;
        for (int k = 0; k < petiolule_radial_subdivisions; k++) {
            addPetioluleFacet(last_ring_start + k, last_ring_start + (k + 1) % petiolule_radial_subdivisions, tip_vertex);
        }
        // labelLeafPrototype() keeps this label when it labels the rest of the leaf "leaf", and gives these primitives the petiole's material.
        context_ptr->setPrimitiveData(UUIDs_petiolule, "object_label", "petiolule");

        UUIDs.insert(UUIDs.end(), UUIDs_petiolule.begin(), UUIDs_petiolule.end());
    }

    prototype_parameters->leaf_aspect_ratio.resample();
    prototype_parameters->midrib_fold_fraction.resample();
    prototype_parameters->longitudinal_curvature.resample();
    prototype_parameters->longitudinal_curvature_exponent.resample();
    prototype_parameters->lateral_curvature.resample();
    prototype_parameters->roll_fraction.resample();
    prototype_parameters->petiole_roll.resample();

    // Recorded so that the leaf can later be reshaped in place starting from exactly the shape it was built with (see Phytomer::buildLeafPrototype())
    prototype_parameters->last_built_shape = shape;
    prototype_parameters->last_built_shape_valid = true;
    prototype_parameters->wave_period.resample();
    prototype_parameters->wave_amplitude.resample();
    // Last, so that giving the sweep a distribution does not shift the draws of the shape terms before it
    prototype_parameters->sweep_curvature.resample();


    const uint objID = context_ptr->addPolymeshObject(UUIDs);

    // The face set covers every primitive of the object: the blade from the lattice above, and the petiolule from its rings. It is attached only when that is actually true, because
    // getFaceIndexForPrimitive() raises for a member the table omits, and writeOBJ() calls it for every primitive of any object reporting a non-zero face count.
    if (!mesh_faces.empty() && mesh_face_UUIDs.size() == context_ptr->getObjectPrimitiveUUIDs(objID).size()) {
        context_ptr->setPolymeshObjectTopology(objID, mesh_vertices, mesh_faces, mesh_face_UUIDs, {}, mesh_vertex_uv, helios::NORMAL_SOURCE_NONE);

        // Generate vertex normals from that topology. The blade is assembled from individual triangles,
        // which carry only a face normal, and Helios never synthesizes vertex normals implicitly -- so
        // without this a generated leaf renders faceted however the shading model is configured, and
        // the midrib fold and lateral curl that the lattice went to the trouble of describing read as
        // flat panels.
        //
        // The crease angle is 180 degrees, which smooths across every edge. A narrower angle splits the
        // shared vertices along any fold sharper than it -- a grass leaf's midrib is exactly such a
        // fold -- and a split rewrites the vertex array, which breaks consumers that read
        // getPolymeshObjectVertices() expecting the lattice's own row-major ordering. Smoothing the
        // whole blade is also what is wanted visually: the fold is a curve in the surface, not a
        // structural crease that should catch a hard highlight.
        constexpr float leaf_crease_angle_degrees = 180.f;
        context_ptr->computePolymeshObjectVertexNormals(objID, leaf_crease_angle_degrees);
    }

    // The class map of the leaf texture, recorded on each leaf triangle that covers a class so that LeafOptics can give the leaf's tissues their own spectra. A triangle covering only transparent texels
    // (as the radiation model samples the texture) can take no class, so it keeps the spectra given to the leaf as a whole.
    std::string class_map;
    if (prototype_parameters->leaf_class_map_file.size() == 1) {
        class_map = prototype_parameters->leaf_class_map_file.begin()->second;
    } else if (prototype_parameters->leaf_class_map_file.find(compound_leaf_index) != prototype_parameters->leaf_class_map_file.end()) {
        class_map = prototype_parameters->leaf_class_map_file.at(compound_leaf_index);
    }
    if (!class_map.empty()) {
        const std::string remedy = " A class map is made for one leaf texture (see utilities/leaf_class_maps). If the leaf texture was changed, clear LeafPrototype::leaf_class_map_file, or set it to a class map made for the new texture.";
        if (!prototype_parameters->leaf_texture_series.empty()) {
            helios_runtime_error("ERROR (PlantArchitecture): A leaf prototype has both a class map (LeafPrototype::leaf_class_map_file) and a texture series (LeafPrototype::leaf_texture_series), which cannot be combined." + remedy);
        }
        // The petiolule has no texture, so only the blade triangles are considered.
        PlantArchitecture::recordSpectralClassMap(context_ptr, context_ptr->getObjectPrimitiveUUIDs(objID), leaf_texture, class_map, "leaf", remedy);
    }

    return objID;
}

uint GeneralSphericalFruitPrototype(helios::Context *context_ptr, uint subdivisions, const std::map<std::string, float> &build_parameters) {
    return context_ptr->addSphereObject(5, make_vec3(0.5f, 0, 0), 0.5f, RGB::red);
}

uint AlmondFruitPrototype(helios::Context *context_ptr, uint subdivisions, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/AlmondHull.obj").string().c_str(), make_vec3(0., 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

uint AlmondFlowerPrototype(helios::Context *context_ptr, uint subdivisions, bool flower_is_open, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/AlmondFlower.obj").string().c_str(), make_vec3(0.0, 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

// ---- Training helpers shared by the trained tree models ---- //

//! Number of nodes to keep so that a shoot is cut back to about `length` metres (the first node whose far end reaches that length is kept).
static uint nodesToKeepForLength(const Shoot &shoot, float length) {
    float arc = 0;
    bool first_vertex = true;
    helios::vec3 previous;
    for (uint node = 0; node < shoot.shoot_internode_vertices.size(); node++) {
        for (const helios::vec3 &vertex: shoot.shoot_internode_vertices.at(node)) {
            if (!first_vertex) {
                arc += (vertex - previous).magnitude();
            }
            previous = vertex;
            first_vertex = false;
        }
        if (arc >= length) {
            return node + 1;
        }
    }
    return uint(shoot.shoot_internode_vertices.size());
}

//! Cut a shoot back to about `length` metres, ending its growth. Returns the number of nodes kept.
/** The cut is deferred to the end of the time step (see PlantArchCallbackEdits), but the tip is stopped at once: removing phytomers only
    ends a shoot's growth when the removed tip already has its geometry, so a young tip could otherwise survive the cut and regrow. */
static uint cutShootToLength(Shoot &shoot, float length) {
    uint keep = nodesToKeepForLength(shoot, length);
    if (keep < shoot.phytomers.size()) {
        shoot.plantarchitecture_ptr->pruneBranch(shoot.plantID, uint(shoot.ID), keep);
        shoot.meristem_is_alive = false;
    }
    return keep;
}

//! Make one vegetative bud on each of the top `node_count` nodes below `keep` break into a shoot of type `shoot_type_label`, standing in for the release from apical dominance a cut causes.
/** The bud-break probabilities cannot tell a cut from a natural shoot tip, so without this a headed shoot usually regrows from a single bud
    or none. Only valid while the shoot is growing: a bud set active in dormancy is drawn again when dormancy breaks. Node 0 is skipped
    (a blind node), and so are buds that have already grown a shoot. */
static void releaseBudsBelowCut(Shoot &shoot, uint keep, uint node_count, const std::string &shoot_type_label) {
    uint released = 0;
    for (int node = int(keep) - 1; node >= 1 && released < node_count; node--) {
        const std::shared_ptr<Phytomer> &phytomer = shoot.phytomers.at(node);
        bool released_here = false;
        for (auto &petiole: phytomer->axillary_vegetative_buds) {
            for (auto &vbud: petiole) {
                if (!released_here && vbud.shoot_ID == uint(-1)) {
                    // A bud already passed over for a spur (see growSpursFromUnbrokenBuds()) is growing a limb after all.
                    vbud.shoot_type_label = shoot_type_label;
                    Phytomer::setVegetativeBudState(BUD_ACTIVE, vbud);
                    released_here = true;
                }
            }
        }
        released++;
    }
}

//! Grow spurs from the lateral buds of a limb that did not grow a long shoot.
/** In almond and pistachio most lateral vegetative buds grow short shoots carrying a rosette of leaves, and these clothe the older wood
    and carry most of the tree's foliage. The bud-break probabilities decide which buds grow long shoots when a shoot leaves dormancy; a
    bud that lost that draw is dead, and here a fraction of those grow a shoot of type "spur" instead, so that the number of spurs can be
    set without changing the number of long shoots. A bud is considered once: its shoot type is set to "spur" whether or not it grows
    one, which is what marks it as considered. Buds of the current season's nodes are still dormant and are left for next spring's draw. */
static void growSpursFromUnbrokenBuds(const std::shared_ptr<Phytomer> &phytomer, float spur_fraction) {
    const Shoot &shoot = *phytomer->parent_shoot_ptr;
    if (spur_fraction <= 0.f || shoot.isdormant || shoot.shoot_type_label == "spur" || phytomer->shoot_index.x == 0) {
        return;
    }
    for (auto &petiole: phytomer->axillary_vegetative_buds) {
        for (auto &vbud: petiole) {
            if (vbud.state == BUD_DEAD && vbud.shoot_ID == uint(-1) && vbud.shoot_type_label != "spur") {
                vbud.shoot_type_label = "spur";
                if (shoot.context_ptr->randu() < spur_fraction) {
                    Phytomer::setVegetativeBudState(BUD_ACTIVE, vbud);
                }
            }
        }
    }
}

//! Fraction of the lateral vegetative buds left unbroken on an almond limb's year-old wood that grow a spur (see growSpursFromUnbrokenBuds()).
static constexpr float almond_spur_fraction = 0.2f;

void AlmondPhytomerCreationFunction(std::shared_ptr<Phytomer> phytomer, uint shoot_node_index, uint parent_shoot_node_index, uint shoot_max_nodes, float plant_age) {

    if (phytomer->internode_length_max < 0.01) { // spurs
        phytomer->setVegetativeBudState(BUD_DEAD);
        phytomer->scaleLeafPrototypeScale(0.8);
        phytomer->setFloralBudState(BUD_DEAD);
        // A shoot of type "spur" sets its own number of leaves per season.
        if (phytomer->parent_shoot_ptr->shoot_type_label != "spur") {
            phytomer->parent_shoot_ptr->growth_state.max_nodes_per_season_growth_cap = 7;
        }
    }

    // blind nodes
    //    if( shoot_node_index<3 ){
    //        phytomer->setVegetativeBudState( BUD_DEAD );
    //        phytomer->setFloralBudState( BUD_DEAD );
    //    }
}

void AlmondPhytomerCallbackFunction(std::shared_ptr<Phytomer> phytomer) {
}

void AlmondSpurPhytomerCallbackFunction(std::shared_ptr<Phytomer> phytomer) {
    growSpursFromUnbrokenBuds(phytomer, almond_spur_fraction);
}

uint AppleFruitPrototype(helios::Context *context_ptr, uint subdivisions, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/AppleFruit.obj").string().c_str(), make_vec3(0., 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    uint objID = context_ptr->addPolymeshObject(UUIDs);

    // Optical defaults for the radiation model, as the primitive data it reads: a red-apple skin spectrum (the radiation plugin's fruit spectral library; a stand-in for a measured one) under a waxy
    // specular surface layer, which is what makes the fruit read as an apple to a radiation camera. The layer's refractive index of 1.45 (within the range of plant waxes) reflects 0.034 at normal
    // incidence, below the spectrum's minimum of 0.038, which a reflectivity under the layer cannot go below. Every fruit copied from the prototype carries them, and a user overrides them by setting
    // the same primitive data (or the fruit material's data, which takes precedence) after the plant is built. Without the radiation model they are inert.
    context_ptr->setPrimitiveData(UUIDs, "reflectivity_spectrum", "apple_fruit_reflectivity_0000");
    context_ptr->setPrimitiveData(UUIDs, "specular_roughness", 0.15f);
    context_ptr->setPrimitiveData(UUIDs, "specular_n", 1.45f);
    return objID;
}

uint AppleFlowerPrototype(helios::Context *context_ptr, uint subdivisions, bool flower_is_open, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/AlmondFlower.obj").string().c_str(), make_vec3(0.0, 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

//! Fraction of the lateral vegetative buds left unbroken on an apple limb's year-old wood that grow a spur (see growSpursFromUnbrokenBuds()).
static constexpr float apple_spur_fraction = 0.2f;
//! Nodes at the base of each season's growth unit of a long shoot whose axillary buds never flower.
/** The basal buds of an apple growth unit, in the axils of its small first leaves, mostly stay latent. */
static constexpr uint apple_axillary_flowering_basal_nodes = 4;
//! Nodes below the tip of a long shoot whose axillary buds never flower.
/** The most distal lateral buds of a one-year-old apple shoot grow into long shoots (acrotony), and its axillary flower buds lie below
    them. These are the nodes where the proleptic bud-break probability is still well above its minimum. */
static constexpr uint apple_axillary_flowering_distal_nodes = 3;
//! Probability that a node of a long shoot between the basal and distal zones carries axillary flower buds.
static constexpr float apple_axillary_flowering_probability = 0.3f;
//! Light exposure, under the past summer's canopy, below which an apple flower bud does not form.
/** Flower bud formation in apple falls off steeply in the shade of the crown interior, which is why a mature tree bears its fruit in the
    outer, well-lit shell of the canopy. Exposure is that of PlantArchitecture::getSeasonPeakLightExposureAtPoint(), from 0 (fully
    shaded) to 1 (unshaded). */
static constexpr float apple_flowering_light_exposure_min = 0.45f;
//! Light exposure above which an apple flower bud holds its full cluster of flowers.
static constexpr float apple_flowering_light_exposure_full = 0.8f;

//! Remove the flowers that a node's light would not have supported
/** Between the two exposure thresholds a cluster keeps a proportional share of its flowers. The flowers kept are always the first ones of
    the cluster and the light is that of the past summer, so applying this on every dormant time step changes nothing after the first.
    \param[in] phytomer Phytomer whose dormant floral buds are thinned.
    \param[in] terminal Whether to thin the terminal cluster rather than the axillary ones.
    \param[in] light_exposure Light exposure at the node.
*/
static void thinAppleFlowerClusterForLight(const std::shared_ptr<Phytomer> &phytomer, bool terminal, float light_exposure) {
    float kept_fraction = std::clamp((light_exposure - apple_flowering_light_exposure_min) / (apple_flowering_light_exposure_full - apple_flowering_light_exposure_min), 0.f, 1.f);
    // The terminal buds of a shoot are each stored as their own petiole group, so they are counted as one cluster across groups; the
    // axillary buds of a petiole are a cluster of their own.
    std::vector<std::vector<FloralBud *>> clusters;
    if (terminal) {
        clusters.emplace_back();
    }
    for (auto &petiole: phytomer->floral_buds) {
        if (!terminal) {
            clusters.emplace_back();
        }
        for (auto &fbud: petiole) {
            if (fbud.isterminal == terminal) {
                clusters.back().push_back(&fbud);
            }
        }
    }
    for (auto &cluster: clusters) {
        size_t kept = size_t(std::ceil(kept_fraction * float(cluster.size())));
        for (size_t i = kept; i < cluster.size(); i++) {
            if (cluster.at(i)->state == BUD_DORMANT) {
                phytomer->setFloralBudState(BUD_DEAD, *cluster.at(i));
            }
        }
    }
}

void ApplePhytomerCreationFunction(std::shared_ptr<Phytomer> phytomer, uint shoot_node_index, uint parent_shoot_node_index, uint shoot_max_nodes, float plant_age) {

    const Shoot &shoot = *phytomer->parent_shoot_ptr;

    // An apple spur flowers only from its terminal mixed bud, which is added when the spur goes dormant and is not touched here.
    if (shoot.shoot_type_label == "spur") {
        phytomer->setVegetativeBudState(BUD_DEAD);
        phytomer->scaleLeafPrototypeScale(0.8);
        phytomer->setFloralBudState(BUD_DEAD);
        return;
    }

    // A lateral that breaks far below its parent's tip is held at the proleptic internode_length_min of 1 cm (the threshold sits between
    // that and the next length the 4 mm/node decay gives, 1.2 cm). It grows as a short shoot: a few nodes a season, ending each season in
    // the terminal flower cluster of a long shoot, and never branching. Its unbroken buds are marked as already considered for a spur, so
    // that growSpursFromUnbrokenBuds() does not grow spurs out of a short shoot.
    if (phytomer->internode_length_max < 0.011f) {
        phytomer->setVegetativeBudState(BUD_DEAD);
        for (auto &petiole: phytomer->axillary_vegetative_buds) {
            for (auto &vbud: petiole) {
                vbud.shoot_type_label = "spur";
            }
        }
        phytomer->scaleLeafPrototypeScale(0.8);
        phytomer->parent_shoot_ptr->growth_state.max_nodes_per_season_growth_cap = 6;
    }

    // Axillary flower buds of a long shoot. The basal latent zone is decided here, by position within the season's growth unit; the
    // distal zone depends on where the shoot ends the season and is applied in ApplePhytomerCallbackFunction(). nodes_this_season is
    // only counted from the shoot's first dormancy onward, so during the shoot's first season its node index is used instead.
    uint growth_unit_node_index = shoot.dormancy_cycles == 0 ? shoot_node_index : shoot.nodes_this_season;
    if (growth_unit_node_index < apple_axillary_flowering_basal_nodes || shoot.context_ptr->randu() >= apple_axillary_flowering_probability) {
        phytomer->setFloralBudState(BUD_DEAD);
    }
}

//! Rules shared by the apple models: spur release, flower-bud thinning by light, and the distal zone of a long shoot without axillary flowers.
static void applePhytomerCallback(const std::shared_ptr<Phytomer> &phytomer, float spur_fraction) {

    growSpursFromUnbrokenBuds(phytomer, spur_fraction);

    const Shoot &shoot = *phytomer->parent_shoot_ptr;
    if (!shoot.isdormant) {
        return;
    }

    // Flower buds are thinned by the light the node stood in over the past summer, spur clusters and long shoots alike.
    float light_exposure = shoot.plantarchitecture_ptr->getSeasonPeakLightExposureAtPoint(shoot.plantID, phytomer->getInternodeNodePositions().back());
    thinAppleFlowerClusterForLight(phytomer, false, light_exposure);
    if (phytomer->shoot_index.x == phytomer->shoot_index.y - 1) {
        thinAppleFlowerClusterForLight(phytomer, true, light_exposure);
    }

    // Once a long shoot has stopped for the season its tip is known, and the axillary flower buds in the distal zone are removed. Only
    // this season's nodes still hold dormant axillary flower buds, so the rule does not reach older wood and applying it on every
    // dormant time step changes nothing after the first.
    if (shoot.shoot_type_label == "spur") {
        return;
    }
    int nodes_below_tip = phytomer->shoot_index.y - phytomer->shoot_index.x - 1;
    if (nodes_below_tip >= int(apple_axillary_flowering_distal_nodes)) {
        return;
    }
    for (auto &petiole: phytomer->floral_buds) {
        for (auto &fbud: petiole) {
            if (!fbud.isterminal && fbud.state == BUD_DORMANT) {
                phytomer->setFloralBudState(BUD_DEAD, fbud);
            }
        }
    }
}

void ApplePhytomerCallbackFunction(std::shared_ptr<Phytomer> phytomer) {
    applePhytomerCallback(phytomer, apple_spur_fraction);
}

// ---- Apple fruiting wall (tall spindle) training ---- //
//
// The tall spindle (Hoying, Robinson & Fargione, "The Tall Spindle Planting System", Cornell Cooperative Extension; Robinson 2007, NY
// Fruit Quarterly 15(1); Robinson & Hoying 2014) is a single tied leader with no permanent scaffolds. Each winter the grower heads the
// leader back to a fruiting side branch once it has reached the wall's height, pinches the shoots that compete with it at the top of last year's extension,
// removes any fruiting branch that has grown to half the leader's diameter or too old with a bevel cut that leaves a short stub (a flat,
// weak replacement grows from the stub), keeps every branch columnar by removing its larger side shoots, and hedges the wall to its
// width. The rules below are state-based, so they are applied on every dormant time step and change nothing after the first.

//! Fraction of the lateral vegetative buds left unbroken on a fruiting branch's year-old wood that grow a spur (see growSpursFromUnbrokenBuds()).
static constexpr float apple_fruitingwall_spur_fraction = 0.3f;
//! The same fraction for the leader, whose wood is kept cleaner than the branches'.
static constexpr float apple_fruitingwall_leader_spur_fraction = 0.1f;
//! Fruiting branches renewed in one winter at most (Cornell: two or three of the largest limbs a year).
static constexpr uint apple_fruitingwall_renewals_per_winter = 3;
//! Wall dimensions used when a plant was not built with the corresponding build parameter (see PlantArchitecture::buildAppleFruitingWall()).
static constexpr float apple_fruitingwall_default_tree_height = 3.1f;
static constexpr float apple_fruitingwall_default_trunk_height = 0.7f;
static constexpr float apple_fruitingwall_default_tree_spacing = 0.9f;
static constexpr float apple_fruitingwall_default_row_spacing = 3.3f;
//! Width (m) of the wall across the row at the height of the lowest branch and at the top, for the reference row spacing (Robinson &
//! Hoying 2014: a summer-hedged wall about 1.5 m wide at the base and 0.75 m at the top). The widths scale with the row spacing.
static constexpr float apple_fruitingwall_wall_width_base = 1.5f;
static constexpr float apple_fruitingwall_wall_width_top = 0.75f;
static constexpr float apple_fruitingwall_reference_row_spacing = 3.3f;
//! A branch may reach this far past the midpoint between neighbouring trees along the row.
static constexpr float apple_fruitingwall_row_overlap = 0.05f;
//! Height (m) above the wall's height that a shoot may reach before it is cut back.
static constexpr float apple_fruitingwall_height_tolerance = 0.03f;
//! When the leader reaches the wall's height it is cut back to the highest fruiting branch within this distance (m) below it, which becomes the top of the tree.
static constexpr float apple_fruitingwall_heading_window = 0.5f;
//! A fruiting branch is renewed when its base diameter exceeds this fraction of the leader's diameter at its insertion ...
static constexpr float apple_fruitingwall_branch_diameter_ratio_max = 0.5f;
//! ... or exceeds this diameter (m) ...
static constexpr float apple_fruitingwall_branch_diameter_max = 0.025f;
//! ... or this many winters have passed since it grew.
static constexpr uint apple_fruitingwall_branch_age_max = 6;
//! Winters a branch must have stood before the diameter-ratio rule applies to it: a new branch at the top of the leader is as thick as
//! the leader there, and the ratio only becomes meaningful once the leader has thickened below it.
static constexpr uint apple_fruitingwall_branch_ratio_rule_age_min = 3;
//! A fruiting branch longer than this (m) is cut back ...
static constexpr float apple_fruitingwall_branch_length_max = 0.75f;
//! ... to about this length (m).
static constexpr float apple_fruitingwall_branch_length_headed = 0.6f;
//! Side shoots of a fruiting branch thicker than half the branch, and upright side shoots (water sprouts) longer than this (m), are
//! removed to keep the branch columnar ...
static constexpr float apple_fruitingwall_upright_side_shoot_length_max = 0.25f;
//! ... and any other side shoot longer than this (m) is cut back ...
static constexpr float apple_fruitingwall_side_shoot_length_max = 0.35f;
//! ... to about this length (m), as the hedger would.
static constexpr float apple_fruitingwall_side_shoot_length_headed = 0.2f;
//! Shoots that grew within this distance (m) of the leader's tip last season compete with it and are pinched ...
static constexpr float apple_fruitingwall_competitor_zone = 0.2f;
//! ... back to this many nodes.
static constexpr uint apple_fruitingwall_competitor_nodes_kept = 3;
//! Buds released below the leader's heading cut, so that the new top carries fresh fruiting branches.
static constexpr uint apple_fruitingwall_buds_released_at_heading = 2;
//! A feather that sits this far (m) below the trunk height is removed.
static constexpr float apple_fruitingwall_low_feather_tolerance = 0.05f;

struct AppleFruitingWallDimensions {
    float tree_height;
    float trunk_height;
    float tree_spacing;
    float row_spacing;
};

//! Wall dimensions the plant was built with (see PlantArchitecture::buildAppleFruitingWall()), or the defaults for a plant built another way.
static AppleFruitingWallDimensions appleFruitingWallDimensions(const PlantArchitecture *plantarchitecture, uint plantID) {
    const std::map<std::string, float> &build_parameters = plantarchitecture->getPlantBuildParameters(plantID);
    auto read = [&build_parameters](const char *name, float default_value) {
        const auto it = build_parameters.find(name);
        return it == build_parameters.end() ? default_value : it->second;
    };
    AppleFruitingWallDimensions wall{};
    wall.tree_height = read("tree_height", apple_fruitingwall_default_tree_height);
    wall.trunk_height = read("trunk_height", apple_fruitingwall_default_trunk_height);
    wall.tree_spacing = read("tree_spacing", apple_fruitingwall_default_tree_spacing);
    wall.row_spacing = read("row_spacing", apple_fruitingwall_default_row_spacing);
    return wall;
}

//! Half-width (m) of the wall across the row at `height` above the plant base: the wall tapers from its base width at the lowest branch to its top width at the leader's height.
static float appleFruitingWallHalfWidth(const AppleFruitingWallDimensions &wall, float height) {
    const float fraction = std::clamp((height - wall.trunk_height) / std::fmax(wall.tree_height - wall.trunk_height, 0.01f), 0.f, 1.f);
    const float width = apple_fruitingwall_wall_width_base + (apple_fruitingwall_wall_width_top - apple_fruitingwall_wall_width_base) * fraction;
    return 0.5f * width * wall.row_spacing / apple_fruitingwall_reference_row_spacing;
}

//! A bevel-cut stub: the single basal node left of a renewed fruiting branch.
static bool appleFruitingWallIsStub(const Shoot &shoot) {
    return shoot.phytomers.size() == 1 && !shoot.meristem_is_alive;
}

//! The fruiting branch borne at one node of the leader.
/** The leader's child at the node is the branch until it is renewed; then it is a stub, and the branch is the shoot regrown from the stub.
    A regrown branch renewed in its turn leaves a stub on the stub, so the branch is found by following the stubs down the chain. */
struct AppleFruitingWallBranch {
    //! Node of the leader the branch is borne at.
    uint leader_node;
    //! The last stub of the chain, or -1 if the branch has never been renewed.
    uint stubID;
    //! The branch itself, or -1 if the last stub has not regrown yet.
    uint branchID;
};

static std::vector<AppleFruitingWallBranch> appleFruitingWallBranches(const PlantArchitecture *plantarchitecture, const Shoot &leader) {
    const uint plantID = leader.plantID;
    std::vector<AppleFruitingWallBranch> branches;
    for (const uint childID: plantarchitecture->getChildShootIDs(plantID, uint(leader.ID))) {
        if (plantarchitecture->isShootPruned(plantID, childID) || plantarchitecture->getPlantShoot(plantID, childID)->shoot_type_label == "spur") {
            continue;
        }
        AppleFruitingWallBranch branch{plantarchitecture->getPlantShoot(plantID, childID)->parent_node_index, uint(-1), childID};
        for (uint depth = 0; depth < 16 && branch.branchID != uint(-1); depth++) {
            const std::shared_ptr<Shoot> &shoot = plantarchitecture->getPlantShoot(plantID, branch.branchID);
            if (!appleFruitingWallIsStub(*shoot)) {
                break;
            }
            branch.stubID = branch.branchID;
            branch.branchID = uint(-1);
            for (const uint regrownID: plantarchitecture->getChildShootIDs(plantID, branch.stubID)) {
                if (!plantarchitecture->isShootPruned(plantID, regrownID) && plantarchitecture->getPlantShoot(plantID, regrownID)->shoot_type_label != "spur") {
                    branch.branchID = regrownID;
                    break;
                }
            }
        }
        branches.push_back(branch);
    }
    return branches;
}

//! Dormant-season training of the wall (see the section comment above). Run once per time step from the leader.
static void appleFruitingWallWinterPruning(Shoot &leader, const AppleFruitingWallDimensions &wall) {
    PlantArchitecture *plantarchitecture = leader.plantarchitecture_ptr;
    const uint plantID = leader.plantID;
    const helios::vec3 base = plantarchitecture->getPlantBasePosition(plantID);
    const float z_cap = base.z + wall.tree_height + apple_fruitingwall_height_tolerance;
    const float row_half_extent = 0.5f * wall.tree_spacing + apple_fruitingwall_row_overlap;

    const std::vector<AppleFruitingWallBranch> branches = appleFruitingWallBranches(plantarchitecture, leader);

    // Once the leader reaches the wall's height it is headed, as the grower does, back to a weak fruiting side branch: the highest
    // fruiting branch within the heading window below the wall's height, which becomes the top of the tree. With no branch there it is
    // cut at the wall's height.
    if (leader.meristem_is_alive && leader.shoot_internode_vertices.back().back().z > z_cap) {
        uint cut_node = uint(leader.shoot_internode_vertices.size());
        for (uint node = 0; node < leader.shoot_internode_vertices.size(); node++) {
            if (leader.shoot_internode_vertices.at(node).back().z > z_cap) {
                cut_node = node;
                break;
            }
        }
        uint top_branch_node = 0;
        bool top_branch_found = false;
        for (const AppleFruitingWallBranch &entry: branches) {
            const float base_height = leader.shoot_internode_vertices.at(entry.leader_node).back().z - base.z;
            if (entry.branchID != uint(-1) && entry.leader_node + 1 < cut_node && base_height >= wall.tree_height - apple_fruitingwall_heading_window && (!top_branch_found || entry.leader_node > top_branch_node)) {
                top_branch_node = entry.leader_node;
                top_branch_found = true;
            }
        }
        if (top_branch_found) {
            cut_node = top_branch_node + 1;
        }
        if (cut_node >= 1 && cut_node < leader.phytomers.size()) {
            plantarchitecture->pruneBranch(plantID, uint(leader.ID), cut_node);
        }
        leader.meristem_is_alive = false;
    }

    // Everything else is kept inside the wall: shoots above the wall's height are cut back, and the branches are hedged to the wall's
    // width across the row and to half the tree spacing along it. A shoot is cut at its first node outside the wall.
    for (const uint shootID: plantarchitecture->getAllShootIDs(plantID)) {
        if (plantarchitecture->isShootPruned(plantID, shootID) || shootID == uint(leader.ID)) {
            continue;
        }
        const std::shared_ptr<Shoot> &shoot = plantarchitecture->getPlantShoot(plantID, shootID);
        const bool hedged = shoot->parent_shoot_ID >= 0 && shoot->shoot_type_label != "spur";
        for (uint node = 0; node < shoot->shoot_internode_vertices.size(); node++) {
            const helios::vec3 &tip = shoot->shoot_internode_vertices.at(node).back();
            bool outside = tip.z > z_cap;
            if (hedged) {
                outside = outside || std::fabs(tip.x - base.x) > appleFruitingWallHalfWidth(wall, tip.z - base.z) || std::fabs(tip.y - base.y) > row_half_extent;
            }
            if (outside) {
                plantarchitecture->pruneBranch(plantID, shootID, node);
                break;
            }
        }
    }

    // The fruiting branches on the leader.
    const float leader_tip_z = leader.shoot_internode_vertices.back().back().z;
    // A stub that has not regrown was cut this winter (a stub always regrows the following summer), so the stubs without a branch
    // count the renewals already made this winter.
    uint renewals_this_winter = 0;
    for (const AppleFruitingWallBranch &branch: branches) {
        if (branch.branchID == uint(-1)) {
            renewals_this_winter++;
        }
    }
    std::vector<std::pair<float, uint>> renewal_candidates; // base radius, shoot ID

    for (const AppleFruitingWallBranch &entry: branches) {
        if (entry.branchID == uint(-1)) {
            continue;
        }
        const std::shared_ptr<Shoot> &branch = plantarchitecture->getPlantShoot(plantID, entry.branchID);
        const float branch_base_height = leader.shoot_internode_vertices.at(entry.leader_node).back().z - base.z;

        // The trunk is kept clear.
        if (branch_base_height < wall.trunk_height - apple_fruitingwall_low_feather_tolerance) {
            plantarchitecture->pruneBranch(plantID, entry.stubID == uint(-1) ? entry.branchID : entry.stubID, 0);
            continue;
        }

        // Shoots that grew at the top of last season's leader extension compete with the leader and are pinched back.
        if (leader.meristem_is_alive && branch->dormancy_cycles == 1 && leader_tip_z - (branch_base_height + base.z) < apple_fruitingwall_competitor_zone && branch->phytomers.size() > apple_fruitingwall_competitor_nodes_kept) {
            plantarchitecture->pruneBranch(plantID, entry.branchID, apple_fruitingwall_competitor_nodes_kept);
            branch->meristem_is_alive = false;
            continue;
        }

        // Renewal candidates: a branch that has grown too thick for the leader, or too old. The thickest are cut first, a few a winter.
        const float branch_radius = branch->shoot_internode_radii.front().front();
        const float leader_radius = leader.shoot_internode_radii.at(entry.leader_node).back();
        const bool too_thick_for_leader = branch->dormancy_cycles >= apple_fruitingwall_branch_ratio_rule_age_min && branch_radius > apple_fruitingwall_branch_diameter_ratio_max * leader_radius;
        if (branch->phytomers.size() > 1 && (too_thick_for_leader || 2.f * branch_radius > apple_fruitingwall_branch_diameter_max || branch->dormancy_cycles >= apple_fruitingwall_branch_age_max)) {
            renewal_candidates.emplace_back(branch_radius, entry.branchID);
        }

        // A branch that has grown too long is cut back.
        if (branch->calculateShootLength() > apple_fruitingwall_branch_length_max) {
            static_cast<void>(cutShootToLength(*branch, apple_fruitingwall_branch_length_headed));
        }

        // The branch is kept columnar: side shoots that would become limbs are removed.
        for (const uint sideID: plantarchitecture->getChildShootIDs(plantID, entry.branchID)) {
            if (plantarchitecture->isShootPruned(plantID, sideID)) {
                continue;
            }
            const std::shared_ptr<Shoot> &side = plantarchitecture->getPlantShoot(plantID, sideID);
            if (side->shoot_type_label == "spur") {
                continue;
            }
            const float side_radius = side->shoot_internode_radii.front().front();
            const float branch_radius_at_side = branch->shoot_internode_radii.at(side->parent_node_index).back();
            const helios::vec3 side_axis = side->phytomers.front()->getInternodeAxisVector(0.5f);
            const float side_length = side->calculateShootLength();
            // A side shoot starts as thick as the branch wood it grew from, so its diameter is judged once it has stood a full season.
            if ((side->dormancy_cycles >= 2 && side_radius > 0.5f * branch_radius_at_side) || (side_axis.z > 0.5f && side_length > apple_fruitingwall_upright_side_shoot_length_max)) {
                plantarchitecture->pruneBranch(plantID, sideID, 0);
            } else if (side_length > apple_fruitingwall_side_shoot_length_max) {
                static_cast<void>(cutShootToLength(*side, apple_fruitingwall_side_shoot_length_headed));
            }
        }
    }

    // The bevel cuts: the branch is cut to its basal node, which regrows a replacement next season (see appleFruitingWallSummerTraining()).
    std::sort(renewal_candidates.begin(), renewal_candidates.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    for (const auto &[radius, branchID]: renewal_candidates) {
        if (renewals_this_winter >= apple_fruitingwall_renewals_per_winter) {
            break;
        }
        plantarchitecture->pruneBranch(plantID, branchID, 1);
        plantarchitecture->getPlantShoot(plantID, branchID)->meristem_is_alive = false;
        renewals_this_winter++;
    }
}

//! Growing-season training of the wall: stubs regrow, and a headed leader releases the buds below its cut. Run once per time step from the leader.
static void appleFruitingWallSummerTraining(Shoot &leader) {
    PlantArchitecture *plantarchitecture = leader.plantarchitecture_ptr;
    const uint plantID = leader.plantID;

    // Both rules stop by themselves once the released bud has grown a shoot (its shoot ID is then set).
    for (const AppleFruitingWallBranch &entry: appleFruitingWallBranches(plantarchitecture, leader)) {
        if (entry.branchID != uint(-1) || entry.stubID == uint(-1)) {
            continue;
        }
        const std::shared_ptr<Shoot> &stub = plantarchitecture->getPlantShoot(plantID, entry.stubID);
        for (auto &petiole: stub->phytomers.front()->axillary_vegetative_buds) {
            for (auto &vbud: petiole) {
                if (vbud.shoot_ID == uint(-1)) {
                    vbud.shoot_type_label = "renewal";
                    Phytomer::setVegetativeBudState(BUD_ACTIVE, vbud);
                }
            }
        }
    }

    if (!leader.meristem_is_alive) {
        releaseBudsBelowCut(leader, uint(leader.phytomers.size()), apple_fruitingwall_buds_released_at_heading, "branch");
    }
}

void AppleFruitingWallPhytomerCreationFunction(std::shared_ptr<Phytomer> phytomer, uint shoot_node_index, uint parent_shoot_node_index, uint shoot_max_nodes, float plant_age) {

    ApplePhytomerCreationFunction(phytomer, shoot_node_index, parent_shoot_node_index, shoot_max_nodes, plant_age);

    // The basal node of a lateral is blind: it never grows a shoot or a spur, which keeps the base of every branch clean. Its bud is the
    // one a bevel-cut stub regrows from, which appleFruitingWallSummerTraining() wakes explicitly.
    if (shoot_node_index == 0 && phytomer->parent_shoot_ptr->parent_shoot_ID >= 0) {
        phytomer->setVegetativeBudState(BUD_DEAD);
        for (auto &petiole: phytomer->axillary_vegetative_buds) {
            for (auto &vbud: petiole) {
                vbud.shoot_type_label = "spur";
            }
        }
    }
}

void AppleFruitingWallPhytomerCallbackFunction(std::shared_ptr<Phytomer> phytomer) {

    applePhytomerCallback(phytomer, phytomer->parent_shoot_ptr->parent_shoot_ID < 0 ? apple_fruitingwall_leader_spur_fraction : apple_fruitingwall_spur_fraction);

    // The training rules act on the whole plant once per time step, from the tip phytomer of the leader. Seasons are read from the
    // leader's own dormancy flag (see PistachioPhytomerCallbackFunction()).
    Shoot &leader = *phytomer->parent_shoot_ptr;
    if (leader.parent_shoot_ID >= 0 || leader.phytomers.empty() || phytomer != leader.phytomers.back()) {
        return;
    }

    if (leader.isdormant) {
        appleFruitingWallWinterPruning(leader, appleFruitingWallDimensions(leader.plantarchitecture_ptr, leader.plantID));
    } else {
        appleFruitingWallSummerTraining(leader);
    }
}

uint AsparagusLeafPrototype(helios::Context *context_ptr, LeafPrototype *prototype_parameters, int compound_leaf_index) {

    // Drawn from the prototype's own generator rather than the Context's, so that the shape of a cladode belongs to
    // the prototype the way every other species' blade shape does. Building the unique prototypes redirects that
    // generator at a private stream, and a cladode drawn straight from the Context would not follow it - a reloaded
    // plant would then rebuild differently-curved cladodes than the ones that were saved.
    std::minstd_rand0 *generator = prototype_parameters->getRandomGenerator();
    if (generator == nullptr) {
        helios_runtime_error("ERROR (AsparagusLeafPrototype): Leaf prototype has no random number generator. Construct LeafPrototype with the Context's generator, which can be retrieved with Context::getRandomGenerator().");
    }
    helios::uniform_real_distribution<float> unif_distribution;
    auto randu = [&](float minval, float maxval) { return minval + unif_distribution(*generator) * (maxval - minval); };

    float curve_magnitude = randu(0.f, 0.2f);

    std::vector<vec3> nodes;
    nodes.push_back(make_vec3(0, 0, 0));
    nodes.push_back(make_vec3(randu(0.4f, 0.7f), 0, -0.25f * curve_magnitude));
    nodes.push_back(make_vec3(0.95, 0, -0.9f * curve_magnitude));
    nodes.push_back(make_vec3(1, 0, -curve_magnitude));

    std::vector<float> radius;
    radius.push_back(0.015);
    radius.push_back(0.015);
    radius.push_back(0.015);
    radius.push_back(0.0);

    std::vector<RGBcolor> colors;
    colors.push_back(RGB::forestgreen);
    colors.push_back(RGB::forestgreen);
    colors.push_back(RGB::forestgreen);
    colors.push_back(RGB::forestgreen);

    uint objID = context_ptr->addTubeObject(8, nodes, radius, colors);
    context_ptr->rotateObject(objID, randu(0.f, 2.f * PI_F), "x");
    return objID;
}

void AsparagusPhytomerCreationFunction(std::shared_ptr<Phytomer> phytomer, uint shoot_node_index, uint parent_shoot_node_index, uint shoot_max_nodes, float plant_age) {

    // blind nodes
    if (shoot_node_index <= 2) {
        phytomer->scaleLeafPrototypeScale(0.6);
        phytomer->setVegetativeBudState(BUD_DEAD);
    }
}

uint BeanLeafPrototype_unifoliate_OBJ(helios::Context *context_ptr, LeafPrototype *prototype_parameters, int compound_leaf_index) {
    std::vector<uint> UUIDs;
    UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/BeanLeaf_unifoliate.obj").string().c_str(), true);

    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

uint BeanLeafPrototype_trifoliate_OBJ(helios::Context *context_ptr, LeafPrototype *prototype_parameters, int compound_leaf_index) {
    std::vector<uint> UUIDs;
    if (compound_leaf_index == 0) {
        UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/BeanLeaf_tip.obj").string().c_str(), true);
    } else if (compound_leaf_index < 0) {
        UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/BeanLeaf_right.obj").string().c_str(), true);
    } else {
        UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/BeanLeaf_left.obj").string().c_str(), true);
    }
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

uint BeanFruitPrototype(helios::Context *context_ptr, uint subdivisions, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/BeanPod.obj").string().c_str(), true);
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

uint BeanFlowerPrototype(helios::Context *context_ptr, uint subdivisions, bool flower_is_open, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs;
    if (flower_is_open) {
        UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/BeanFlower_open_white.obj").string().c_str(), true);
    } else {
        UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/BeanFlower_closed_white.obj").string().c_str(), true);
    }
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

void BeanPhytomerCreationFunction(std::shared_ptr<Phytomer> phytomer, uint shoot_node_index, uint parent_shoot_node_index, uint shoot_max_nodes, float plant_age) {

    // A determinate bush bean branches from its unifoliate node and its two lowest trifoliate nodes, and bears racemes in the axils above
    // them; the branches flower at every node and do not branch again.
    if (phytomer->rank > 0 || shoot_node_index >= 2) {
        phytomer->setVegetativeBudState(BUD_DEAD);
    }
    if (phytomer->rank == 0 && shoot_node_index < 2) {
        phytomer->setFloralBudState(BUD_DEAD);
    }

    // set leaf and internode scale based on position along the shoot
    float leaf_scale = fmin(1.f, 0.6 + 0.4 * plant_age / 8.f);
    phytomer->scaleLeafPrototypeScale(leaf_scale);

    // set internode length based on position along the shoot
    if (phytomer->rank == 0) {
        float inode_scale = fmin(1.f, 0.2 + 0.8 * plant_age / 10.f);
        phytomer->scaleInternodeMaxLength(inode_scale);
    }
}

uint BindweedFlowerPrototype(helios::Context *context_ptr, uint subdivisions, bool flower_is_open, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/BindweedFlower.obj").string().c_str(), true);
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

uint BougainvilleaFlowerPrototype(helios::Context *context_ptr, uint subdivisions, bool flower_is_open, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/BougainvilleaFlower.obj").string().c_str(), true);
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

uint CapsicumFruitPrototype(helios::Context *context_ptr, uint subdivisions, const std::map<std::string, float> &build_parameters) {
    std::string OBJ_file;
    if (context_ptr->randn() < 0.4) {
        OBJ_file = helios::resolvePluginAsset("plantarchitecture", "assets/obj/CapsicumFruit_green.obj").string().c_str();
    } else {
        OBJ_file = helios::resolvePluginAsset("plantarchitecture", "assets/obj/CapsicumFruit_red.obj").string().c_str();
    }

    std::vector<uint> UUIDs = context_ptr->loadOBJ(OBJ_file.c_str(), make_vec3(0., 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    return context_ptr->addPolymeshObject(UUIDs);
}

void CapsicumPhytomerCreationFunction(std::shared_ptr<Phytomer> phytomer, uint shoot_node_index, uint parent_shoot_node_index, uint shoot_max_nodes, float plant_age) {

    if (shoot_node_index < 6 && phytomer->rank == 0) {
        phytomer->setVegetativeBudState(BUD_DEAD);
        phytomer->setFloralBudState(BUD_DEAD);
        phytomer->removeLeaf();
    }

    if (phytomer->rank >= 2) {
        phytomer->setVegetativeBudState(BUD_DEAD);
        phytomer->setFloralBudState(BUD_DEAD);
    }

    // set leaf and internode scale based on position along the shoot
    float leaf_scale = std::min(1.f, 0.6f + 0.4f * shoot_node_index / 5.f);
    phytomer->scaleLeafPrototypeScale(leaf_scale);

    // set internode length based on position along the shoot
    if (phytomer->rank == 0) {
        float inode_scale = std::min(1.f, 0.05f + 0.95f * plant_age / 15.f);
        phytomer->scaleInternodeMaxLength(inode_scale);
    }
}

uint CheeseweedLeafPrototype(helios::Context *context_ptr, LeafPrototype *prototype_parameters, int compound_leaf_index) {
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/CheeseweedLeaf.obj").string().c_str(), true);
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

uint CowpeaLeafPrototype_unifoliate_OBJ(helios::Context *context_ptr, LeafPrototype *prototype_parameters, int compound_leaf_index) {
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/CowpeaLeaf_unifoliate.obj").string().c_str(), make_vec3(0., 0, 0), 0, nullrotation, RGB::black, "ZUP", true);

    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

uint CowpeaLeafPrototype_trifoliate_OBJ(helios::Context *context_ptr, LeafPrototype *prototype_parameters, int compound_leaf_index) {
    std::vector<uint> UUIDs;
    if (compound_leaf_index < 0) {
        UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/CowpeaLeaf_right_highres.obj").string().c_str(), make_vec3(0., 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    } else if (compound_leaf_index == 0) {
        UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/CowpeaLeaf_tip_highres.obj").string().c_str(), make_vec3(0., 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    } else {
        UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/CowpeaLeaf_left_highres.obj").string().c_str(), make_vec3(0., 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    }
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

uint CowpeaFruitPrototype(helios::Context *context_ptr, uint subdivisions, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/CowpeaPod.obj").string().c_str(), make_vec3(0., 0, 0), 0.75, nullrotation, RGB::black, "ZUP", true);
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

uint CowpeaFlowerPrototype(helios::Context *context_ptr, uint subdivisions, bool flower_is_open, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs;
    if (flower_is_open) {
        UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/CowpeaFlower_open_yellow.obj").string().c_str(), make_vec3(0.0, 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    } else {
        UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/CowpeaFlower_closed_yellow.obj").string().c_str(), make_vec3(0.0, 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    }
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

void CowpeaPhytomerCreationFunction(std::shared_ptr<Phytomer> phytomer, uint shoot_node_index, uint parent_shoot_node_index, uint shoot_max_nodes, float plant_age) {

    // Cowpea branches from its basal nodes and flowers from the upper nodes of every axis, which is what holds
    // the pods above the foliage (IBPGR "peduncle position: mostly above canopy"). Floral buds were previously
    // allowed on every node of a rank-2 shoot and on every node above the fifth of the main stem and its
    // branches, so most peduncles started at about half the canopy height and the pods they carried hung
    // back down into the leaves. Floral buds are now confined to the upper half of each shoot, on every rank;
    // the basal nodes carry vegetative buds on the main stem and its primary branches (this is where the
    // branches come from) and nothing on higher-order shoots.
    const uint first_floral_node = std::max(5u, shoot_max_nodes / 2);
    const bool can_branch = phytomer->rank <= 1;
    if (shoot_node_index >= first_floral_node) {
        phytomer->setVegetativeBudState(BUD_DEAD);
    } else if (can_branch) {
        phytomer->setFloralBudState(BUD_DEAD);
    } else {
        phytomer->setVegetativeBudState(BUD_DEAD);
        phytomer->setFloralBudState(BUD_DEAD);
    }

    // set leaf and internode scale based on position along the shoot
    float leaf_scale = fmin(1.f, 0.6 + 0.4 * plant_age / 8.f);
    phytomer->scaleLeafPrototypeScale(leaf_scale);

    // set internode length based on position along the shoot
    if (phytomer->rank == 0) {
        float inode_scale = fmin(1.f, 0.2 + 0.8 * plant_age / 10.f);
        phytomer->scaleInternodeMaxLength(inode_scale);
    }
}

static constexpr BuildParameterDeclaration grape_berry_diameter{"berry_diameter", 0.004f, 0.03f, false, "grape berry diameter in meters"};
static constexpr BuildParameterDeclaration grape_cluster_berry_count{"cluster_berry_count", 10.f, 400.f, false, "mean number of berries in a grape cluster"};

GrapeClusterParameters GrapeClusterParameters::fromBuildParameters(const std::map<std::string, float> &build_parameters) {
    GrapeClusterParameters parameters;
    parameters.berry_diameter = getBuildParameterValue(build_parameters, grape_berry_diameter, parameters.berry_diameter);
    parameters.cluster_berry_count = getBuildParameterValue(build_parameters, grape_cluster_berry_count, parameters.cluster_berry_count);
    return parameters;
}

std::vector<BuildParameterDeclaration> GrapeClusterParameters::buildParameterDeclarations() {
    return {grape_berry_diameter, grape_cluster_berry_count};
}

uint GrapevineFruitPrototype(helios::Context *context_ptr, uint subdivisions, const std::map<std::string, float> &build_parameters) {
    // Mature wine-grape cluster (Cabernet Sauvignon), built along +x from its attachment at the origin, in meters, so the fruit_prototype_scale that goes with it is 1. Defaults target ~90 berries of
    // ~12 mm (about 1 g; Przic & Markovic 2014, Travanic-Fuentes et al. 2024) in a conical cluster ~12 cm long and ~7 cm wide with medium compactness and 0-2 wings (OIV 202/204/208/209). Berries are
    // seeded on a rachis with ~15 primary branches (Dunn & Martin 2007) whose reach shrinks toward the tip, then relaxed until they pack against their neighbors.
    //
    // The cluster is laid out in units in which a cluster of the reference berry count is one unit long and holds berries of radius berry_radius_mean, and is scaled to meters at the end. Its size
    // therefore follows from its berries: a cluster grows with the cube root of its berry count, and in proportion to berry diameter.

    const GrapeClusterParameters cluster_parameters = GrapeClusterParameters::fromBuildParameters(build_parameters);
    const float berry_diameter = cluster_parameters.berry_diameter;
    const float cluster_berry_count = cluster_parameters.cluster_berry_count;

    constexpr int reference_berry_count = 90;
    constexpr float berry_radius_mean = 0.05f; // 12 mm berries in a 12 cm cluster
    constexpr float berry_radius_cv = 0.07f; // ~20% CV in berry mass
    constexpr uint berry_subdivisions = 8;
    const float meters_per_unit = 0.5f * berry_diameter / berry_radius_mean;

    // Berry count varies by -17% to +17% about the mean between clusters
    const int berry_count = context_ptr->randu(int(std::round(cluster_berry_count * 75.f / 90.f)), int(std::round(cluster_berry_count * 105.f / 90.f)));
    const float cluster_length = std::cbrt(float(berry_count) / float(reference_berry_count));

    // ---- Rachis skeleton ---- //

    const float shoulder_radius = 0.33f * cluster_length; // envelope radius at the shoulders
    const int primary_branch_count = context_ptr->randu(13, 17);
    const float first_branch_position = 0.06f * cluster_length;
    const float last_branch_position = 0.85f * cluster_length;

    std::vector<float> branch_position(primary_branch_count);
    std::vector<float> branch_reach(primary_branch_count);
    std::vector<vec3> branch_direction(primary_branch_count);
    std::vector<float> branch_length(primary_branch_count);
    std::vector<float> branch_berry_weight(primary_branch_count);

    const bool has_wing = context_ptr->randu() < 0.5f;
    const float azimuth_offset = context_ptr->randu(0.f, 2.f * PI_F);
    for (int branch = 0; branch < primary_branch_count; branch++) {
        branch_position.at(branch) = first_branch_position + (last_branch_position - first_branch_position) * (float(branch) + 0.5f * context_ptr->randu()) / float(primary_branch_count);
        // Conical outline: basal branches reach farthest from the rachis
        float reach = (shoulder_radius - berry_radius_mean) * (1.f - (branch_position.at(branch) - first_branch_position) / (cluster_length - first_branch_position));
        reach *= 1.f + 0.15f * context_ptr->randn();
        reach = std::max(reach, 0.3f * berry_radius_mean);

        float insertion_angle = deg2rad(context_ptr->randu(45.f, 65.f)); // from the rachis axis
        float azimuth = deg2rad(137.5f) * float(branch) + context_ptr->randu(-0.3f, 0.3f) + azimuth_offset;
        float length = reach / sin(insertion_angle);
        float berry_weight = reach * reach + std::pow(1.2f * berry_radius_mean, 2);

        // A wing is an enlarged basal branch that hangs alongside the main cluster
        if (has_wing && branch == 0) {
            insertion_angle = deg2rad(22.f);
            length = 0.4f * cluster_length;
            berry_weight *= 2.5f;
        }

        branch_reach.at(branch) = reach;
        branch_length.at(branch) = length;
        branch_berry_weight.at(branch) = berry_weight;
        branch_direction.at(branch) = make_vec3(cos(insertion_angle), sin(insertion_angle) * cos(azimuth), sin(insertion_angle) * sin(azimuth));
    }

    // One berry terminates the rachis; the rest are shared among branches by weight (largest remainder)
    const int branch_berries_total = berry_count - 1;
    float total_weight = 0.f;
    for (float weight: branch_berry_weight) {
        total_weight += weight;
    }
    std::vector<int> branch_berry_count(primary_branch_count);
    std::vector<std::pair<float, int>> remainders(primary_branch_count);
    int assigned = 0;
    for (int branch = 0; branch < primary_branch_count; branch++) {
        float share = branch_berry_weight.at(branch) / total_weight * float(branch_berries_total);
        branch_berry_count.at(branch) = int(std::floor(share));
        remainders.at(branch) = {share - std::floor(share), branch};
        assigned += branch_berry_count.at(branch);
    }
    std::sort(remainders.rbegin(), remainders.rend()); // largest remainder first
    for (int i = 0; i < branch_berries_total - assigned; i++) {
        branch_berry_count.at(remainders.at(i).second)++;
    }

    // ---- Seed berries on the skeleton ---- //

    // Each berry's anchor is its pedicel tip; secondary branching is represented by scatter about the primary branch
    std::vector<vec3> anchors;
    anchors.reserve(berry_count);
    anchors.push_back(make_vec3(last_branch_position + berry_radius_mean, 0, 0));
    for (int branch = 0; branch < primary_branch_count; branch++) {
        const vec3 &direction = branch_direction.at(branch);
        for (int berry = 0; berry < branch_berry_count.at(branch); berry++) {
            float along = 1.f - 0.75f * std::pow(context_ptr->randu(), 1.5f); // biased toward the distal end of the branch
            vec3 scatter = make_vec3(context_ptr->randn(), context_ptr->randn(), context_ptr->randn());
            scatter = scatter - direction * (scatter * direction);
            vec3 anchor = make_vec3(branch_position.at(branch), 0, 0) + direction * (branch_length.at(branch) * along) + scatter * (0.35f * branch_length.at(branch) * along);
            anchors.push_back(anchor);
        }
    }

    std::vector<float> berry_radii(berry_count);
    for (float &radius: berry_radii) {
        radius = berry_radius_mean * clamp(1.f + berry_radius_cv * context_ptr->randn(), 0.8f, 1.2f);
    }

    // ---- Pack the berries ---- //

    // Berries are drawn in toward the rachis and slightly toward the tip (hanging), held loosely to their pedicel tips, and pushed apart wherever they
    // overlap. The final iterations only resolve overlaps so the berries end up touching but not interpenetrating.
    constexpr int packing_iterations = 300;
    constexpr int settling_iterations = 100;
    constexpr float compaction_rate = 0.012f;
    constexpr float pedicel_spring = 0.02f;

    std::vector<vec3> centers = anchors;
    for (int iteration = 0; iteration < packing_iterations + settling_iterations; iteration++) {
        if (iteration < packing_iterations) {
            for (int berry = 0; berry < berry_count; berry++) {
                vec3 &center = centers.at(berry);
                center.y *= 1.f - compaction_rate;
                center.z *= 1.f - compaction_rate;
                center.x += 0.3f * compaction_rate * berry_radius_mean;
                center = center + (anchors.at(berry) - center) * pedicel_spring;
            }
        }
        for (int pass = 0; pass < 2; pass++) {
            std::vector<vec3> displacement(berry_count, make_vec3(0, 0, 0));
            for (int i = 0; i < berry_count; i++) {
                for (int j = i + 1; j < berry_count; j++) {
                    vec3 separation = centers.at(i) - centers.at(j);
                    float distance = separation.magnitude();
                    float overlap = berry_radii.at(i) + berry_radii.at(j) - distance;
                    if (overlap > 0.f && distance > 0.f) {
                        vec3 push = separation * (0.5f * overlap / distance);
                        displacement.at(i) = displacement.at(i) + push;
                        displacement.at(j) = displacement.at(j) - push;
                    }
                }
            }
            for (int berry = 0; berry < berry_count; berry++) {
                centers.at(berry) = centers.at(berry) + displacement.at(berry);
            }
        }
        // Keep berries below the attachment point and within the cluster length
        for (int berry = 0; berry < berry_count; berry++) {
            centers.at(berry).x = clamp(centers.at(berry).x, berry_radii.at(berry), cluster_length - 0.5f * berry_radii.at(berry));
        }
    }

    // ---- Geometry ---- //

    std::vector<uint> UUIDs;
    UUIDs.reserve(berry_count * 2 * berry_subdivisions * (berry_subdivisions - 1));
    for (int berry = 0; berry < berry_count; berry++) {
        std::vector<uint> UUIDs_berry = context_ptr->addSphere(berry_subdivisions, meters_per_unit * centers.at(berry), meters_per_unit * berry_radii.at(berry), make_RGBcolor(0.053, 0.076, 0.098));
        UUIDs.insert(UUIDs.end(), UUIDs_berry.begin(), UUIDs_berry.end());
    }

    context_ptr->setPrimitiveData(UUIDs, "object_label", "fruit");

    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

// uint GrapevineFlowerPrototype( helios::Context* context_ptr, uint subdivisions, bool flower_is_open ){
//     std::vector<uint> UUIDs = context_ptr->loadOBJ( helios::resolvePluginAsset("plantarchitecture", "assets/obj/OliveFlower_open.obj").string().c_str(), make_vec3(0.0,0,0), 0,nullrotation, RGB::black, "ZUP", true );
//     uint objID = context_ptr->addPolymeshObject( UUIDs );
//     return objID;
// }

void GrapevinePhytomerCreationFunction(std::shared_ptr<Phytomer> phytomer, uint shoot_node_index, uint parent_shoot_node_index, uint shoot_max_nodes, float plant_age) {

    // A grapevine shoot bears its clusters opposite the leaves at the third to sixth nodes from its base; the two basal
    // nodes carry none, and above the sixth the same positions bear tendrils. A shoot carries one to three clusters, and
    // with three, two sit on adjacent nodes, the next node has none and the following node has the third (Hellman,
    // Grapevine Structure and Function). The candidate nodes are therefore the third, fourth and sixth.
    const bool is_cluster_node = shoot_node_index == 2 || shoot_node_index == 3 || shoot_node_index == 5;
    if (!is_cluster_node) {
        phytomer->setFloralBudState(BUD_DEAD);
    }
    // Summer laterals arise at most nodes of a fruiting shoot and are most vigorous basally, dying out
    // toward the tip. Keeping them below node 8 is what gives a vine the 27-35% of its leaf area that
    // destructive defoliation finds on laterals (Navarrete 2015, VSP Pinot noir).
    if (phytomer->rank >= 1 && shoot_node_index >= 8) {
        phytomer->setVegetativeBudState(BUD_DEAD);
    }
    // A lateral does not fruit. A lateral is recognised by what bears it, a fruiting shoot or another lateral, rather than
    // by its rank: the fruiting shoots of a cane-trained vine grow from canes that themselves come off the trunk, so they are
    // of rank 2, and a test on rank killed every floral bud on the vine.
    const Shoot &shoot = *phytomer->parent_shoot_ptr;
    if (shoot.parent_shoot_ID >= 0) {
        const std::string &bearer_type = shoot.plantarchitecture_ptr->getPlantShoot(shoot.plantID, uint(shoot.parent_shoot_ID))->shoot_type_label;
        if (bearer_type == "grapevine_shoot" || bearer_type == "grapevine_shoot_mirrored" || bearer_type == "grapevine_lateral") {
            phytomer->setFloralBudState(BUD_DEAD);
        }
    }
    // Nor does a lateral itself bear further laterals: second-order branching is what would run the canopy away. As above, a
    // lateral is recognised by its type rather than its rank, which differs between training systems: the fruiting shoots of a
    // Wye vine grow from cordons borne on arms off the trunk, a rank deeper than those of a VSP vine.
    if (shoot.shoot_type_label == "grapevine_lateral") {
        phytomer->setVegetativeBudState(BUD_DEAD);
    }
}

// ---- Grapevine fruit-zone leaf removal ---- //
//
// Leaves around the clusters are pulled by hand or machine at about fruit set, to open the fruit zone to light and air. The leaves of
// the basal nodes of each fruiting shoot, up to and including the node of the highest cluster, are removed.

//! Number of basal nodes of a fruiting shoot whose leaves are pulled. Clusters are borne up to the sixth node (see GrapevinePhytomerCreationFunction()).
static constexpr uint grapevine_leaf_pulling_nodes = 6;
//! Age (days) of a fruiting shoot at which its fruit-zone leaves are pulled. Fruit set of the library vines is 45 days after a shoot's buds become active.
static constexpr float grapevine_leaf_pulling_shoot_age = 45.f;

void GrapevinePhytomerCallbackFunction(std::shared_ptr<Phytomer> phytomer) {

    const Shoot &shoot = *phytomer->parent_shoot_ptr;
    if (shoot.shoot_type_label != "grapevine_shoot" && shoot.shoot_type_label != "grapevine_shoot_mirrored") {
        return;
    }
    // A lateral borne on a fruiting shoot keeps its leaves. Where laterals have no shoot type of their own they carry the label of the shoot that bears them.
    if (shoot.parent_shoot_ID >= 0) {
        const std::string &bearer_type = shoot.plantarchitecture_ptr->getPlantShoot(shoot.plantID, uint(shoot.parent_shoot_ID))->shoot_type_label;
        if (bearer_type == "grapevine_shoot" || bearer_type == "grapevine_shoot_mirrored") {
            return;
        }
    }

    // The whole fruit zone is pulled in one pass, timed from the age of the shoot rather than of each leaf.
    if (uint(phytomer->shoot_index.x) < grapevine_leaf_pulling_nodes && phytomer->hasLeaf() && shoot.phytomers.front()->age >= grapevine_leaf_pulling_shoot_age) {
        phytomer->removeLeaf();
    }
}

uint MaizeEarPrototype(helios::Context *context_ptr, uint subdivisions, const std::map<std::string, float> &build_parameters) {

    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/MaizeEar.obj").string().c_str(), make_vec3(0., 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    return context_ptr->addPolymeshObject(UUIDs);
}

//! Turns the flag leaf of a library grass to a given angle off its culm
/**
 * A grass leaf has no petiole, so it leaves the culm at the leaf pitch it was drawn with, which Phytomer::petiole_pitch holds. The flag leaf is turned from there to the given angle with
 * Phytomer::rotateLeaf(), whose pitch the leaf keeps when it is re-posed, as it is when it droops or is read back from XML.
 * \param[in] phytomer Phytomer bearing the flag leaf.
 * \param[in] angle_off_culm_degrees Angle between the culm and the base of the flag leaf blade, in degrees.
 */
static void setGrassFlagLeafAngle(const std::shared_ptr<Phytomer> &phytomer, float angle_off_culm_degrees) {
    if (phytomer->leaf_objIDs.empty() || phytomer->leaf_objIDs.front().empty()) {
        return;
    }
    // A positive pitch turns the blade toward its upper face, which on a leaf without a petiole is toward the culm.
    const float drawn_angle_off_culm = std::fabs(phytomer->petiole_pitch.front());
    phytomer->rotateLeaf(0, 0, make_AxisRotation(drawn_angle_off_culm - deg2rad(angle_off_culm_degrees), 0.f, 0.f));
}

void MaizePhytomerCreationFunction(std::shared_ptr<Phytomer> phytomer, uint shoot_node_index, uint parent_shoot_node_index, uint shoot_max_nodes, float plant_age) {

    // set leaf scale based on position along the shoot
    float scale = 1.f;
    if (shoot_node_index <= 5) {
        scale = fmin(1.f, 0.7 + 0.3 * float(shoot_node_index) / 5.f);
        phytomer->scaleInternodeMaxLength(scale);
    }

    // Maize leaf area follows a bell-shaped profile that peaks at or just below the ear and falls away sharply over the last few ranks, so the upper leaves are much smaller than the ear leaf and the flag
    // leaf is the smallest blade on the plant. Fan et al. (2021, Journal of Agricultural Science 158:676) fit area = y0*exp(-(rank - x0)^2 / 2a^2) to two commercial hybrids: ZD958 (22 leaves, x0 = 13.8,
    // a = 4.5) and XY335 (21 leaves, x0 = 13.9, a = 4.3). Evaluating those over the top five ranks and taking the square root -- the prototype scale is linear, area goes as its square -- gives a decline
    // that is very nearly straight in ranks-from-the-top, and the ramp below is a least-squares fit to it (residual 6e-5). It reaches full size about six ranks down, which is where the two fitted profiles
    // are within a few percent of their peak.
    //
    // The previous ramp was far too shallow: it left the top three leaves at full size and the flag leaf at 0.767, which is 0.59 of the largest leaf's AREA against the 0.19-0.26 the two hybrids give.
    const float ranks_from_top = float(phytomer->shoot_index.z - 1 - int(shoot_node_index));
    scale = fmin(scale, fmin(1.f, 0.475f + 0.092f * ranks_from_top));

    phytomer->scaleLeafPrototypeScale(scale);

    // Upper leaves are stiffer than lower ones, so they hold the erect attitude their insertion angle gives them instead of arcing over to the horizontal. This is the erectophile canopy commercial maize
    // has been bred toward - roughly 20-50 degrees from vertical above the ear against 60-80 below it - and it is what lets a dense stand intercept light without the top of the canopy shading the bottom.
    //
    // Stiffness is the lever rather than insertion angle: the leaves already leave the stalk at a reasonably erect 50-55 degrees, and it is the blade's own curvature that takes 35-40 degrees back out of
    // that. Making the upper leaves less compliant leaves the lower ones free to keep the arc they should have.
    if (phytomer->shoot_index.z > 1) {
        const float rank_fraction = float(shoot_node_index) / float(phytomer->shoot_index.z - 1);
        // Full stiffening at the top of the canopy, fading out below the ear so the lower leaves are untouched.
        phytomer->leaf_flexibility *= 1.f - 0.75f * fmax(0.f, rank_fraction - 0.45f) / 0.55f;
    }

    // Maize forms an axillary ear meristem at every above-ground node except the upper six to eight
    // below the tassel, and apical dominance means only the uppermost eligible node develops a
    // harvestable ear. Anchoring the ear to the TOP of the shoot rather than to fixed node indices
    // keeps it in the right part of the canopy when max_nodes is changed; an absolute window is only
    // correct for one particular plant height.
    //
    // Computed in signed int deliberately: shoot_node_index and shoot_max_nodes are uint, so a plant
    // shorter than nodes_below_tassel would wrap to a huge value in unsigned arithmetic. In signed
    // arithmetic apical_ear_node simply goes negative and never matches, leaving a short shoot earless.
    constexpr int nodes_below_tassel = 6;
    const int apical_ear_node = int(shoot_max_nodes) - nodes_below_tassel;

    // Number of ears borne on the plant. Commercial hybrids are near-strictly single-eared, so this
    // is 1; a second sub-apical ear (seen at low planting density and high nitrogen) is obtained by
    // setting this to 2, which additionally bears an ear at the node just below the apical one.
    constexpr int ears_per_plant = 1;

    const bool is_ear = shoot_max_nodes > 0 && (int(shoot_node_index) == apical_ear_node || (ears_per_plant >= 2 && int(shoot_node_index) == apical_ear_node - 1));

    if (is_ear) {
        phytomer->phytomer_parameters.inflorescence.flowers_per_peduncle = 1;
        phytomer->phytomer_parameters.inflorescence.fruit_prototype_function = MaizeEarPrototype;
        phytomer->phytomer_parameters.inflorescence.fruit_prototype_scale = 0.2;
        phytomer->phytomer_parameters.inflorescence.pitch.uniformDistribution(0, 30);
        phytomer->phytomer_parameters.inflorescence.unique_prototypes = 1;
        // The phytomer parameters carry the tassel's 6-day inflorescence maturity period. The ear fills over the plant-level grain-fill period instead.
        phytomer->phytomer_parameters.inflorescence.inflorescence_maturity_period = -1;
        phytomer->phytomer_parameters.peduncle.color = phytomer->phytomer_parameters.internode.color;
        phytomer->phytomer_parameters.peduncle.length = 0.05f;
        phytomer->phytomer_parameters.peduncle.radius = 0.01;
        phytomer->phytomer_parameters.peduncle.pitch = 5;
        phytomer->setFloralBudState(BUD_ACTIVE);
    } else {
        phytomer->phytomer_parameters.inflorescence.fruit_prototype_function = MaizeTasselPrototype;
        phytomer->setFloralBudState(BUD_DEAD);
    }

    // The terminal phytomer bears the flag leaf, and the terminal floral bud carrying the tassel is anchored to the same node tip (Shoot::addTerminalFloralBud) with maize's peduncle.pitch of 0, so a
    // flag leaf leaving the culm nearly along it would pass through the tassel. It is set to 23 degrees off the culm.
    //
    // The angle stays smaller than the 30 degrees of sorghum, because the two species hold their flag leaves differently: sorghum's is the most horizontal leaf on the plant,
    // whereas maize is bred for an erectophile upper canopy -- 22.9 degrees from vertical for the leaves above the ear against 41.9 for those below it (Tang et al. 2021, Euphytica 217:75, measured on the
    // hybrid Pioneer 335), a gradient that does not reverse at the top.
    //
    // What has to be preserved is that the flag leaf is the most erect BLADE, which is what Tang et al. measure and not the same thing as the most erect insertion. In this model the erectophile gradient
    // comes almost entirely from the leaf_flexibility taper above rather than from insertion angle: every rank is inserted from the same U(16,30) distribution, and it is the stiffening of the upper leaves
    // that keeps their blades from arcing over. The flag leaf is the stiffest leaf on the plant, so it holds a blade inclination near 27 degrees from vertical against 38 for the leaf below it and 53 near
    // the base -- an 11 degree margin that an angle of this size does not close.
    if (shoot_max_nodes > 0 && shoot_node_index + 1 == shoot_max_nodes) {
        setGrassFlagLeafAngle(phytomer, 23.f);
    }
}

uint OliveLeafPrototype(helios::Context *context_ptr, LeafPrototype *prototype_parameters, int compound_leaf_index) {

    std::vector<uint> UUIDs_upper = context_ptr->addTile(make_vec3(0.5, 0, 0), make_vec2(1, 0.2), nullrotation, make_int2(prototype_parameters->subdivisions, prototype_parameters->subdivisions),
                                                         helios::resolvePluginAsset("plantarchitecture", "assets/textures/OliveLeaf_upper.png").string().c_str());
    std::vector<uint> UUIDs_lower = context_ptr->addTile(make_vec3(0.5, 0, -1e-4), make_vec2(1, 0.2), nullrotation, make_int2(prototype_parameters->subdivisions, prototype_parameters->subdivisions),
                                                         helios::resolvePluginAsset("plantarchitecture", "assets/textures/OliveLeaf_lower.png").string().c_str());
    context_ptr->rotatePrimitive(UUIDs_lower, M_PI, "x");

    // The class map of the upper side: its veins and blade, fitted from the texture (utilities/leaf_class_maps)
    PlantArchitecture::recordSpectralClassMap(context_ptr, UUIDs_upper, helios::resolvePluginAsset("plantarchitecture", "assets/textures/OliveLeaf_upper.png").string(), "OliveLeaf_upper_classes.png", "leaf",
                                              " It is part of the olive leaf prototype, so its files have been changed.");

    UUIDs_upper.insert(UUIDs_upper.end(), UUIDs_lower.begin(), UUIDs_lower.end());
    uint objID = context_ptr->addPolymeshObject(UUIDs_upper);
    return objID;
}

uint OliveFruitPrototype(helios::Context *context_ptr, uint subdivisions, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/OliveFruit.obj").string().c_str(), make_vec3(0., 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    std::vector<uint> UUIDs_fruit = context_ptr->filterPrimitivesByData(context_ptr->getObjectPrimitiveUUIDs(objID), "object_label", "fruit");
    context_ptr->setPrimitiveColor(UUIDs_fruit, make_RGBcolor(0.65, 0.7, 0.4)); // green
    return objID;
}

uint OliveFlowerPrototype(helios::Context *context_ptr, uint subdivisions, bool flower_is_open, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/OliveFlower_open.obj").string().c_str(), make_vec3(0.0, 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

void OlivePhytomerCreationFunction(std::shared_ptr<Phytomer> phytomer, uint shoot_node_index, uint parent_shoot_node_index, uint shoot_max_nodes, float plant_age) {
}

void OlivePhytomerCallbackFunction(std::shared_ptr<Phytomer> phytomer) {

    if (phytomer->isdormant) {
        if (phytomer->shoot_index.x < phytomer->shoot_index.y - 8) {
            phytomer->setFloralBudState(BUD_DEAD);
        }
    }
}

uint PistachioFruitPrototype(helios::Context *context_ptr, uint subdivisions, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/PistachioNut.obj").string().c_str(), make_vec3(0., 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

uint PistachioFlowerPrototype(helios::Context *context_ptr, uint subdivisions, bool flower_is_open, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/OliveFlower_open.obj").string().c_str(), make_vec3(0.0, 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

void PistachioPhytomerCreationFunction(std::shared_ptr<Phytomer> phytomer, uint shoot_node_index, uint parent_shoot_node_index, uint shoot_max_nodes, float plant_age) {

    // blind nodes
    if (shoot_node_index == 0) {
        phytomer->setVegetativeBudState(BUD_DEAD);
        phytomer->setFloralBudState(BUD_DEAD);
    }

    // A lateral that breaks well below its parent's tip gets short internodes and is a spur: a few leaves a season, and no branching.
    if (phytomer->internode_length_max < 0.01) {
        phytomer->setVegetativeBudState(BUD_DEAD);
        phytomer->parent_shoot_ptr->growth_state.max_nodes_per_season_growth_cap = 6;
    }
}

// ---- Pistachio orchard training ---- //
//
// California pistachio is trained in its first seasons after the scion is headed (UC ANR, Sample Costs to Establish and Produce
// Pistachios, San Joaquin Valley South, 2020): the primary scaffolds are tipped during their first growing season to make them branch,
// and in the following dormant season the secondaries are thinned to 2-3 per primary and headed to 11-13 in; after that the tree is left
// to grow. The values below reproduce the trees of the QSM calibration in projects/QSMcalibration.

//! Length (m) at which a scaffold is tipped in its first growing season.
static constexpr float pistachio_scaffold_tip_length = 0.45f;
//! Length (m) to which the secondaries are headed in the first winter.
static constexpr float pistachio_secondary_head_length = 0.30f;
//! Secondaries kept on each scaffold in the first winter.
static constexpr size_t pistachio_secondaries_per_scaffold = 3;
//! Nodes below a cut on which one bud each is made to break.
static constexpr uint pistachio_buds_released_per_cut = 2;
//! Nodes below a scaffold's tipping cut on which one bud each is made to break. More than the secondaries kept, so that the first-winter
//! thinning has a choice: the scaffold's other buds do not break until the following spring.
static constexpr uint pistachio_buds_released_at_tipping = 5;
//! Fraction of the lateral vegetative buds left unbroken on a limb's year-old wood that grow a spur (see growSpursFromUnbrokenBuds()).
static constexpr float pistachio_spur_fraction = 0.f;
void PistachioPhytomerCallbackFunction(std::shared_ptr<Phytomer> phytomer) {

    growSpursFromUnbrokenBuds(phytomer, pistachio_spur_fraction);

    if (phytomer->isdormant) {
        if (phytomer->shoot_index.x <= phytomer->shoot_index.y - 4) {
            phytomer->setFloralBudState(BUD_DORMANT);
        }
    }

    // The training rules act once per shoot per time step, from its tip phytomer. Seasons are read from the shoot's own dormancy flag, not
    // the phytomer's: a tip phytomer is also marked dormant when its shoot reaches its node cap for the season, while the plant grows on.
    Shoot &shoot = *phytomer->parent_shoot_ptr;
    if (shoot.phytomers.empty() || phytomer != shoot.phytomers.back()) {
        return;
    }
    PlantArchitecture *plantarchitecture = shoot.plantarchitecture_ptr;

    const bool is_scaffold = shoot.shoot_type_label == "scaffold";
    const bool is_secondary = shoot.shoot_type_label != "spur" && shoot.parent_shoot_ID >= 0 && plantarchitecture->getPlantShoot(shoot.plantID, uint(shoot.parent_shoot_ID))->shoot_type_label == "scaffold";

    // Regrowth below a training cut: a scaffold tipped in its first season, or a secondary headed in its first winter, regrows that
    // growing season from the buds just below the cut. The release waits until the cut has been applied (cuts from a callback take
    // effect at the end of the time step), because a new shoot's internode length is set by its distance below the parent's tip at the
    // moment it grows: released while the cut tip is still there, the buds would count as lying below it and start as short stubs. It
    // also waits for the shoot to be out of dormancy, since the dormancy-break draw overwrites any bud set earlier. It stops by itself
    // once those buds have grown shoots. (Scaffolds are in their first dormancy cycle from planting, secondaries from their first winter.)
    if ((is_scaffold || is_secondary) && !shoot.meristem_is_alive && !shoot.isdormant && shoot.dormancy_cycles == 1) {
        const uint buds_released = is_scaffold ? pistachio_buds_released_at_tipping : pistachio_buds_released_per_cut;
        releaseBudsBelowCut(shoot, uint(shoot.phytomers.size()), buds_released, "proleptic");

        // The shoots that grow from those buds are released from apical dominance, so they grow as leaders of the fork rather than as
        // laterals: each gets the full internode length of its shoot type. Without this only the top one did (a new shoot's internode
        // length shrinks with its distance below the parent's tip), and the one a node lower grew as a short stub, leaving each scaffold
        // with a single limb and the crown with gaps between them. The shoot's first internode, already built, keeps its length.
        for (uint childID: plantarchitecture->getChildShootIDs(shoot.plantID, uint(shoot.ID))) {
            const std::shared_ptr<Shoot> &child = plantarchitecture->getPlantShoot(shoot.plantID, childID);
            if (child->dormancy_cycles == 0 && child->parent_node_index + buds_released >= shoot.phytomers.size()) {
                child->internode_length_max_shoot_initial = child->shoot_parameters.internode_length_max.val();
            }
        }
    }

    if (is_scaffold) {
        // Tip each scaffold once, in the season it reaches the tipping length. Tipping removes the growing tip even when the node reaching
        // the tipping length is the tip itself and nothing is cut off.
        if (shoot.meristem_is_alive && !shoot.isdormant && shoot.calculateShootLength() >= pistachio_scaffold_tip_length) {
            static_cast<void>(cutShootToLength(shoot, pistachio_scaffold_tip_length));
            shoot.meristem_is_alive = false;
        }

        // First winter after the scaffolds grew (the builder's own dormancy at planting is the first cycle): thin the secondaries to the
        // longest few and head them. Run on every day of that winter, but a no-op once the cuts have been applied.
        if (shoot.isdormant && shoot.dormancy_cycles == 2) {
            std::vector<std::pair<float, uint>> secondaries;
            for (uint childID: plantarchitecture->getChildShootIDs(shoot.plantID, uint(shoot.ID))) {
                secondaries.emplace_back(plantarchitecture->getPlantShoot(shoot.plantID, childID)->calculateShootLength(), childID);
            }
            std::sort(secondaries.begin(), secondaries.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
            for (size_t i = 0; i < secondaries.size(); i++) {
                const std::shared_ptr<Shoot> &secondary = plantarchitecture->getPlantShoot(shoot.plantID, secondaries.at(i).second);
                if (i >= pistachio_secondaries_per_scaffold) {
                    plantarchitecture->pruneBranch(shoot.plantID, secondaries.at(i).second, 0);
                } else {
                    static_cast<void>(cutShootToLength(*secondary, pistachio_secondary_head_length));
                }
            }
        }
    }
}

uint PuncturevineFlowerPrototype(helios::Context *context_ptr, uint subdivisions, bool flower_is_open, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/PuncturevineFlower.obj").string().c_str(), make_vec3(0.0, 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

uint RedbudFlowerPrototype(helios::Context *context_ptr, uint subdivisions, bool flower_is_open, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/RedbudFlower_open.obj").string().c_str(), make_vec3(0.0, 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    return context_ptr->addPolymeshObject(UUIDs);
}

uint RedbudFruitPrototype(helios::Context *context_ptr, uint subdivisions, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/RedbudPod.obj").string().c_str(), make_vec3(0., 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    return context_ptr->addPolymeshObject(UUIDs);
}

void RedbudPhytomerCreationFunction(std::shared_ptr<Phytomer> phytomer, uint shoot_node_index, uint parent_shoot_node_index, uint shoot_max_nodes, float plant_age) {
}

void RedbudPhytomerCallbackFunction(std::shared_ptr<Phytomer> phytomer) {

    // redbud has the shoot pattern that the first few nodes on the shoot are vegetative, then the rest are floral
    if (phytomer->isdormant) {
        int Nchild_shoots = randu(2, 4);
        if (phytomer->shoot_index.x < phytomer->shoot_index.y - Nchild_shoots) {
            phytomer->setVegetativeBudState(BUD_DEAD);
        } else {
            phytomer->setFloralBudState(BUD_DEAD);
        }
    }
}

// Length of a rice leaf blade as a fraction of the longest blade on the plant, counted from the flag leaf down
static float riceBladeLengthFraction(uint node_index, uint shoot_max_nodes) {
    // The flag leaf, second and third leaves of Nipponbare are 33.4, 42.7 and 42.1 cm (SPO1 study, International Journal of Molecular Sciences 2023, doi:10.3390/ijms242316974), and the largest leaf is the second or
    // third from the last (Yoshida 1981, Fundamentals of Rice Crop Science). Below that blade length falls as the bell-shaped profile of Watanabe et al. (2005, Annals of Botany 95:1131); the lower values are read from photographs.
    constexpr std::array<float, 8> fraction_by_rank_from_top = {0.78f, 1.f, 0.99f, 0.93f, 0.84f, 0.74f, 0.63f, 0.52f};
    const int ranks_from_top = std::max(0, int(shoot_max_nodes) - 1 - int(node_index));
    if (ranks_from_top < int(fraction_by_rank_from_top.size())) {
        return fraction_by_rank_from_top.at(ranks_from_top);
    }
    // The leaves of the seedling are short.
    return std::max(0.2f, fraction_by_rank_from_top.back() - 0.1f * float(ranks_from_top - int(fraction_by_rank_from_top.size()) + 1));
}

// Length of the sheath of a rice leaf in meters
// No measurements by rank were found for a modern cultivar, so these lengths are estimates, set from photographs and the collar heights they give.
static float riceSheathLength(uint node_index, uint shoot_max_nodes) {
    constexpr std::array<float, 8> length_by_rank_from_top = {0.24f, 0.25f, 0.24f, 0.22f, 0.20f, 0.17f, 0.14f, 0.11f};
    const int ranks_from_top = std::max(0, int(shoot_max_nodes) - 1 - int(node_index));
    if (ranks_from_top < int(length_by_rank_from_top.size())) {
        return length_by_rank_from_top.at(ranks_from_top);
    }
    return std::max(0.03f, length_by_rank_from_top.back() - 0.02f * float(ranks_from_top - int(length_by_rank_from_top.size()) + 1));
}

// Length of a culm internode of rice in meters, counted from the flag leaf down. Only the upper internodes elongate; those below are crowded into the crown.
static float riceCulmInternodeLength(uint node_index, uint shoot_max_nodes) {
    // Rice has about five elongated internodes, lengthening up the culm, and the unelongated ones total only a few centimeters (Yoshida 1981). Measured lengths from the base are about 1, 4 and 6 cm in ZS97 (Frontiers
    // in Plant Science, internode QTL study, doi via PMC12748189), and the top three span about 85% of the culm (Xu et al. 2011, Annals of Botany 107:817). The uppermost is the peduncle, not listed here.
    constexpr std::array<float, 5> length_by_rank_from_top = {0.18f, 0.10f, 0.055f, 0.035f, 0.012f};
    const int ranks_from_top = std::max(0, int(shoot_max_nodes) - 1 - int(node_index));
    return ranks_from_top < int(length_by_rank_from_top.size()) ? length_by_rank_from_top.at(ranks_from_top) : 0.003f;
}

// One tiller a rice plant can bear: its position on the main stem, and for a secondary tiller its position on that primary tiller (zero for a primary tiller).
struct RiceTillerPosition {
    uint main_stem_leaf;
    uint primary_tiller_leaf;
};

// Tillers in the order they emerge. A tiller emerges from the axil of leaf n as leaf n+3 of its parent appears, and leaf 2 is usually the first to tiller (Yoshida 1981), so the primary tiller of main-stem leaf n appears with main-stem leaf n+3,
// and the secondary tiller of leaf k of that primary appears with main-stem leaf n+k+6. Positions that would appear at the same time are taken from the lowest main-stem leaf first.
static constexpr std::array<RiceTillerPosition, 18> rice_tiller_positions = {{{2, 0}, {3, 0}, {4, 0}, {5, 0}, {2, 1}, {6, 0}, {2, 2}, {3, 1}, {7, 0}, {2, 3}, {3, 2}, {4, 1}, {2, 4}, {3, 3}, {4, 2}, {5, 1}, {3, 4}, {4, 3}}};

int riceTillerCount(const std::map<std::string, float> &build_parameters) {
    return getBuildParameterIntegerValue(build_parameters, rice_tiller_count, 12);
}

void RicePhytomerCreationFunction(std::shared_ptr<Phytomer> phytomer, uint shoot_node_index, uint parent_shoot_node_index, uint shoot_max_nodes, float plant_age) {

    Shoot *shoot = phytomer->parent_shoot_ptr;
    const PlantArchitecture *plantarchitecture = shoot->plantarchitecture_ptr;
    const int tiller_count = riceTillerCount(plantarchitecture->getPlantBuildParameters(phytomer->plantID));
    const auto tiller_positions_begin = rice_tiller_positions.begin();
    const auto tiller_positions_end = tiller_positions_begin + tiller_count;

    if (shoot_node_index == 0 && phytomer->rank > 0) {
        // The leaves of all the tillers of a plant finish together, so a tiller carries as many fewer leaves than its parent as it was late in appearing: it starts 3 phyllochrons after the leaf that subtends it,
        // whose number is its position. Set on the tiller's own shoot parameters, so that its panicle forms at that node.
        const std::shared_ptr<Shoot> &parent_shoot = plantarchitecture->getPlantShoot(phytomer->plantID, shoot->parent_shoot_ID);
        const int tiller_max_nodes = std::max(3, parent_shoot->shoot_parameters.max_nodes.val() - int(parent_shoot_node_index + 1) - 2);
        shoot->shoot_parameters.max_nodes = tiller_max_nodes;
        phytomer->shoot_index.z = tiller_max_nodes;
        shoot_max_nodes = uint(tiller_max_nodes);
    }

    // The internodes at the positions tillers can arise from stay short, so that the tillers of a plant all come from a crown at the soil surface. Secondary tillers arise from the first four leaves of a primary tiller.
    constexpr uint highest_main_stem_tiller_leaf = 7;
    constexpr uint highest_primary_tiller_tiller_leaf = 4;
    auto node_is_in_crown = [&](uint node_index) { return node_index + 1 <= (phytomer->rank == 0 ? highest_main_stem_tiller_leaf : phytomer->rank == 1 ? highest_primary_tiller_tiller_leaf : 0u); };

    // Keep the bud in this axil only if it is the position of one of the plant's tillers.
    bool bud_makes_tiller = false;
    if (phytomer->rank == 0) {
        bud_makes_tiller = std::any_of(tiller_positions_begin, tiller_positions_end, [&](const RiceTillerPosition &position) { return position.primary_tiller_leaf == 0 && position.main_stem_leaf == shoot_node_index + 1; });
    } else if (phytomer->rank == 1) {
        const uint main_stem_leaf = parent_shoot_node_index + 1;
        bud_makes_tiller = std::any_of(tiller_positions_begin, tiller_positions_end, [&](const RiceTillerPosition &position) { return position.main_stem_leaf == main_stem_leaf && position.primary_tiller_leaf == shoot_node_index + 1; });
    }
    if (!bud_makes_tiller) {
        phytomer->setVegetativeBudState(BUD_DEAD);
    }

    // The blade is built at its fraction of the longest blade on the plant, applied relative to the size it is currently built at.
    phytomer->scaleLeafPrototypeScale(riceBladeLengthFraction(shoot_node_index, shoot_max_nodes));

    // A rice blade does not begin at the node its leaf is inserted on. The sheath wraps the culm upward from that node to the collar, where the blade begins. The model has no separate sheath, so, as for the library
    // wheat, its internodes run from collar to collar instead of from node to node. Each is the culm internode, plus the sheath of the leaf it carries, less the sheath of the leaf below, whose collar it starts from.
    // Within the crown the sheaths are not added, since a collar raised on a sheath would carry the tillers above it up the culm; the lowest blades, which are short and the first to die, come out at the crown instead.
    float model_internode_length = 0.004f;
    if (!node_is_in_crown(shoot_node_index)) {
        const float sheath_length_below = shoot_node_index == 0 || node_is_in_crown(shoot_node_index - 1) ? 0.f : riceSheathLength(shoot_node_index - 1, shoot_max_nodes);
        model_internode_length = std::max(0.002f, riceCulmInternodeLength(shoot_node_index, shoot_max_nodes) + riceSheathLength(shoot_node_index, shoot_max_nodes) - sheath_length_below);
    }
    phytomer->setInternodeMaxLength(model_internode_length);

    // The upper leaves stand close to the culm: 9.4, 9.3 and 12.4 degrees for the flag leaf, second and third leaves of Nipponbare (SPO1 study, 2023), with a spread read from photographs.
    constexpr std::array<float, 3> upper_leaf_angle = {9.4f, 9.3f, 12.4f};
    const int leaf_ranks_from_top = int(shoot_max_nodes) - 1 - int(shoot_node_index);
    if (shoot_max_nodes > 0 && leaf_ranks_from_top < int(upper_leaf_angle.size())) {
        setGrassFlagLeafAngle(phytomer, upper_leaf_angle.at(leaf_ranks_from_top) + phytomer->parent_shoot_ptr->context_ptr->randu(-3.f, 5.f));
    } else if (node_is_in_crown(shoot_node_index)) {
        // The sheaths of the lowest leaves hold them upright, which the model has no sheath to do, and they leave the crown on a tiller still leaning at its full insertion angle.
        setGrassFlagLeafAngle(phytomer, phytomer->parent_shoot_ptr->context_ptr->randu(3.f, 12.f));
    }
}

void ButterLettucePhytomerCreationFunction(std::shared_ptr<Phytomer> phytomer, uint shoot_node_index, uint parent_shoot_node_index, uint shoot_max_nodes, float plant_age) {

    float fact = float(shoot_max_nodes - shoot_node_index) / float(shoot_max_nodes);

    // set leaf scale based on position along the shoot
    //    float scale = fmin(1.f, 1 + 0.1*fact);
    //    phytomer->scaleLeafPrototypeScale(scale);

    //    phytomer->rotateLeaf( 0, 0, make_AxisRotation(-deg2rad(15)*fact, 0, 0));
    phytomer->rotateLeaf(0, 0, make_AxisRotation(-deg2rad(60) * fact, 0, 0));
}

SorghumPanicleParameters SorghumPanicleParameters::compact() {
    SorghumPanicleParameters parameters;
    parameters.length = 0.22f;
    parameters.compactness = 0.9f;
    parameters.primary_branch_count = 80;
    parameters.branch_length_base = 0.15f;
    parameters.branch_length_middle = 0.16f;
    parameters.branch_length_tip = 0.1f;
    parameters.branch_angle_base = 40.f;
    parameters.branch_angle_tip = 20.f;
    parameters.branch_upcurve = 10.f;
    parameters.branch_bare_fraction = 0.05f;
    parameters.splayed_branch_fraction = 0.02f;
    parameters.raceme_length_fraction = 0.25f;
    parameters.grain_count = 2000;
    return parameters;
}

SorghumPanicleParameters SorghumPanicleParameters::loose() {
    SorghumPanicleParameters parameters;
    parameters.length = 0.30f;
    parameters.compactness = 0.f;
    parameters.rachis_length_fraction = 0.8f;
    parameters.primary_branch_count = 50;
    parameters.branch_length_base = 0.35f;
    parameters.branch_length_middle = 0.25f;
    parameters.branch_length_tip = 0.12f;
    parameters.branch_length_variation = 0.25f;
    parameters.branch_angle_base = 50.f;
    parameters.branch_angle_tip = 25.f;
    parameters.branch_upcurve = 30.f;
    parameters.branch_bare_fraction = 0.35f;
    parameters.splayed_branch_fraction = 0.f;
    parameters.raceme_length_fraction = 0.15f;
    parameters.grains_per_raceme = 4;
    parameters.grain_count = 1100;
    return parameters;
}

// ---- Sorghum panicle build parameters ---- //
//
// Each build parameter of the library sorghum maps onto one field of SorghumPanicleParameters. The tables below are the single list of those keys: they are read by
// SorghumPanicleParameters::fromBuildParameters(), blended by the panicle_type preset, and declared to the plant library by SorghumPanicleParameters::buildParameterDeclarations(). The rachis radius, branch
// color and tube subdivisions are left out, since they are matched to the library peduncle, which is not built from the panicle parameters.

template<typename OrganParameters>
struct OrganFloatKey {
    const char *name;
    float OrganParameters::*field;
    float min_value;
    float max_value;
    const char *description;
};

template<typename OrganParameters>
struct OrganIntegerKey {
    const char *name;
    int OrganParameters::*field;
    int min_value;
    int max_value;
    const char *description;
};

template<typename OrganParameters>
struct OrganColorKey {
    const char *name;
    helios::RGBcolor OrganParameters::*field;
    float helios::RGBcolor::*channel;
    const char *description;
};

//! The tables of build parameter keys of one organ, each key mapping onto one field of its parameter structure
template<typename OrganParameters>
struct OrganKeyTables {
    const std::vector<OrganFloatKey<OrganParameters>> &float_keys;
    const std::vector<OrganIntegerKey<OrganParameters>> &integer_keys;
    const std::vector<OrganColorKey<OrganParameters>> &color_keys;
};

// Blend of two parameter sets, weighted by fraction toward the second. Only the fields in the key tables are blended.
template<typename OrganParameters>
static OrganParameters blendOrganParameters(const OrganKeyTables<OrganParameters> &tables, const OrganParameters &from, const OrganParameters &to, float fraction) {
    OrganParameters blended = from;
    for (const auto &key: tables.float_keys) {
        blended.*key.field = (1.f - fraction) * from.*key.field + fraction * to.*key.field;
    }
    for (const auto &key: tables.integer_keys) {
        blended.*key.field = int(std::round((1.f - fraction) * float(from.*key.field) + fraction * float(to.*key.field)));
    }
    for (const auto &key: tables.color_keys) {
        blended.*key.field.*key.channel = (1.f - fraction) * from.*key.field.*key.channel + fraction * to.*key.field.*key.channel;
    }
    return blended;
}

// Each key given in the build parameters overrides its field.
template<typename OrganParameters>
static void applyOrganBuildParameters(const OrganKeyTables<OrganParameters> &tables, const std::map<std::string, float> &build_parameters, OrganParameters &parameters) {
    for (const auto &key: tables.float_keys) {
        parameters.*key.field = getBuildParameterValue(build_parameters, key.name, parameters.*key.field, key.min_value, key.max_value, key.description);
    }
    for (const auto &key: tables.integer_keys) {
        parameters.*key.field = getBuildParameterIntegerValue(build_parameters, key.name, parameters.*key.field, key.min_value, key.max_value, key.description);
    }
    for (const auto &key: tables.color_keys) {
        parameters.*key.field.*key.channel = getBuildParameterValue(build_parameters, key.name, parameters.*key.field.*key.channel, 0.f, 1.f, key.description);
    }
}

template<typename OrganParameters>
static void appendOrganBuildParameterDeclarations(const OrganKeyTables<OrganParameters> &tables, std::vector<BuildParameterDeclaration> &declarations) {
    for (const auto &key: tables.float_keys) {
        declarations.push_back({key.name, key.min_value, key.max_value, false, key.description});
    }
    for (const auto &key: tables.integer_keys) {
        declarations.push_back({key.name, float(key.min_value), float(key.max_value), true, key.description});
    }
    for (const auto &key: tables.color_keys) {
        declarations.push_back({key.name, 0.f, 1.f, false, key.description});
    }
}

static const std::vector<OrganFloatKey<SorghumPanicleParameters>> sorghum_panicle_float_keys = {
        {"panicle_length", &SorghumPanicleParameters::length, 0.05f, 0.6f, "sorghum panicle length in meters"},
        {"panicle_length_variation", &SorghumPanicleParameters::length_variation, 0.f, 0.3f, "coefficient of variation of sorghum panicle length"},
        {"panicle_rachis_length_fraction", &SorghumPanicleParameters::rachis_length_fraction, 0.3f, 1.f, "fraction of the sorghum panicle length spanned by the rachis"},
        {"panicle_rachis_curvature", &SorghumPanicleParameters::rachis_curvature, 0.f, 180.f, "total bend of the sorghum rachis in degrees"},
        {"panicle_compactness", &SorghumPanicleParameters::compactness, 0.f, 1.f, "compactness of the sorghum panicle"},
        {"panicle_branch_length_base", &SorghumPanicleParameters::branch_length_base, 0.02f, 0.6f, "length of the basal sorghum primary branches as a fraction of panicle length"},
        {"panicle_branch_length_middle", &SorghumPanicleParameters::branch_length_middle, 0.02f, 0.6f, "length of the middle sorghum primary branches as a fraction of panicle length"},
        {"panicle_branch_length_tip", &SorghumPanicleParameters::branch_length_tip, 0.02f, 0.6f, "length of the apical sorghum primary branches as a fraction of panicle length"},
        {"panicle_branch_length_variation", &SorghumPanicleParameters::branch_length_variation, 0.f, 0.5f, "coefficient of variation of sorghum primary branch length"},
        {"panicle_branch_angle_base", &SorghumPanicleParameters::branch_angle_base, 0.f, 90.f, "insertion angle of the basal sorghum primary branches in degrees"},
        {"panicle_branch_angle_tip", &SorghumPanicleParameters::branch_angle_tip, 0.f, 90.f, "insertion angle of the apical sorghum primary branches in degrees"},
        {"panicle_branch_upcurve", &SorghumPanicleParameters::branch_upcurve, 0.f, 90.f, "upward turn of the sorghum primary branches in degrees"},
        {"panicle_branch_bare_fraction", &SorghumPanicleParameters::branch_bare_fraction, 0.f, 0.9f, "fraction of each sorghum primary branch that bears no racemes"},
        {"panicle_splayed_branch_fraction", &SorghumPanicleParameters::splayed_branch_fraction, 0.f, 1.f, "fraction of sorghum primary branches that splay out from the head"},
        {"panicle_splayed_branch_angle", &SorghumPanicleParameters::splayed_branch_angle, 0.f, 120.f, "insertion angle of a splayed sorghum primary branch in degrees"},
        {"panicle_branch_radius", &SorghumPanicleParameters::branch_radius, 0.0002f, 0.003f, "radius of a sorghum primary branch in meters"},
        {"panicle_raceme_length_fraction", &SorghumPanicleParameters::raceme_length_fraction, 0.02f, 1.f, "sorghum raceme length as a fraction of its primary branch"},
        {"panicle_raceme_angle", &SorghumPanicleParameters::raceme_angle, 0.f, 90.f, "angle of a sorghum raceme from its primary branch in degrees"},
        {"grain_length", &SorghumPanicleParameters::grain_length, 0.001f, 0.01f, "sorghum grain length in meters"},
        {"grain_width", &SorghumPanicleParameters::grain_width, 0.001f, 0.01f, "sorghum grain width in meters"},
        {"grain_thickness", &SorghumPanicleParameters::grain_thickness, 0.001f, 0.01f, "sorghum grain thickness in meters"},
        {"grain_size_variation", &SorghumPanicleParameters::grain_size_variation, 0.f, 0.3f, "coefficient of variation of sorghum grain size"},
        {"grain_color_variation", &SorghumPanicleParameters::grain_color_variation, 0.f, 0.5f, "coefficient of variation of sorghum grain brightness"},
        {"glume_length_fraction", &SorghumPanicleParameters::glume_length_fraction, 0.f, 1.2f, "sorghum glume length as a fraction of grain length"},
        {"glume_spread", &SorghumPanicleParameters::glume_spread, 0.f, 90.f, "gape of the sorghum glumes in degrees"},
};

static const std::vector<OrganIntegerKey<SorghumPanicleParameters>> sorghum_panicle_integer_keys = {
        {"panicle_branch_count", &SorghumPanicleParameters::primary_branch_count, 5, 200, "number of sorghum primary branches"},
        {"panicle_grains_per_raceme", &SorghumPanicleParameters::grains_per_raceme, 1, 20, "mean number of grains on a sorghum raceme"},
        {"grain_count", &SorghumPanicleParameters::grain_count, 100, 10000, "mean number of grains on a sorghum panicle"},
};

static const std::vector<OrganColorKey<SorghumPanicleParameters>> sorghum_panicle_color_keys = {
        {"grain_color_r", &SorghumPanicleParameters::grain_color, &helios::RGBcolor::r, "red component of the sorghum grain color"},
        {"grain_color_g", &SorghumPanicleParameters::grain_color, &helios::RGBcolor::g, "green component of the sorghum grain color"},
        {"grain_color_b", &SorghumPanicleParameters::grain_color, &helios::RGBcolor::b, "blue component of the sorghum grain color"},
        {"glume_color_r", &SorghumPanicleParameters::glume_color, &helios::RGBcolor::r, "red component of the sorghum glume color"},
        {"glume_color_g", &SorghumPanicleParameters::glume_color, &helios::RGBcolor::g, "green component of the sorghum glume color"},
        {"glume_color_b", &SorghumPanicleParameters::glume_color, &helios::RGBcolor::b, "blue component of the sorghum glume color"},
};

// The two keys that do not map onto a single field
static constexpr BuildParameterDeclaration sorghum_panicle_type{"panicle_type", 0.f, 1.f, false, "sorghum panicle type from 0 (compact) through 0.5 (semi-compact) to 1 (loose)"};
static constexpr BuildParameterDeclaration sorghum_grain_subdivisions{"grain_subdivisions", 3.f, 12.f, true, "number of facets around a sorghum grain"};

static const OrganKeyTables<SorghumPanicleParameters> sorghum_panicle_key_tables{sorghum_panicle_float_keys, sorghum_panicle_integer_keys, sorghum_panicle_color_keys};

SorghumPanicleParameters SorghumPanicleParameters::fromBuildParameters(const std::map<std::string, float> &build_parameters) {

    // The preset is applied first, so that individual parameters given alongside it override it
    SorghumPanicleParameters parameters;
    if (build_parameters.find("panicle_type") != build_parameters.end()) {
        const float panicle_type = getBuildParameterValue(build_parameters, sorghum_panicle_type, 0.5f);
        if (panicle_type <= 0.5f) {
            parameters = blendOrganParameters(sorghum_panicle_key_tables, compact(), SorghumPanicleParameters(), 2.f * panicle_type);
        } else {
            parameters = blendOrganParameters(sorghum_panicle_key_tables, SorghumPanicleParameters(), loose(), 2.f * panicle_type - 1.f);
        }
    }

    applyOrganBuildParameters(sorghum_panicle_key_tables, build_parameters, parameters);
    parameters.grain_subdivisions = uint(getBuildParameterIntegerValue(build_parameters, sorghum_grain_subdivisions, int(parameters.grain_subdivisions)));

    return parameters;
}

std::vector<BuildParameterDeclaration> SorghumPanicleParameters::buildParameterDeclarations() {
    std::vector<BuildParameterDeclaration> declarations = {sorghum_panicle_type, sorghum_grain_subdivisions};
    appendOrganBuildParameterDeclarations(sorghum_panicle_key_tables, declarations);
    return declarations;
}

// Quadratic through the base, middle and tip values of a profile along the rachis, evaluated at a normalized position from 0 at the base to 1 at the tip.
static float interpolateRachisProfile(float base_value, float middle_value, float tip_value, float position) {
    return base_value * (1.f - position) * (1.f - 2.f * position) + middle_value * 4.f * position * (1.f - position) + tip_value * position * (2.f * position - 1.f);
}

// Any unit vector perpendicular to the given unit vector.
static vec3 perpendicularTo(const vec3 &direction) {
    vec3 reference = std::fabs(direction.x) < 0.9f ? make_vec3(1, 0, 0) : make_vec3(0, 1, 0);
    return normalize(cross(direction, reference));
}

// Mesh of one grain: an obovoid with a pole at each end and two staggered rings of vertices, broader toward its apex than its base. The long axis is grain_axis; width and thickness lie along
// width_axis and the third, perpendicular axis.
static void addSorghumGrain(helios::Context *context_ptr, const vec3 &center, const vec3 &grain_axis, const vec3 &width_axis, float length, float width, float thickness, uint facets,
                            const RGBcolor &color, std::vector<uint> &UUIDs) {
    const vec3 thickness_axis = cross(grain_axis, width_axis);
    const float half_length = 0.5f * length;
    const float ring_height[2] = {-0.4f * half_length, 0.25f * half_length};

    const vec3 base_pole = center - grain_axis * half_length;
    const vec3 apex_pole = center + grain_axis * half_length;
    std::vector<vec3> rings[2];
    for (int ring = 0; ring < 2; ring++) {
        const float profile = std::sqrt(1.f - ring_height[ring] * ring_height[ring] / (half_length * half_length));
        rings[ring].resize(facets);
        for (uint facet = 0; facet < facets; facet++) {
            const float angle = 2.f * PI_F * (float(facet) + 0.5f * float(ring)) / float(facets);
            rings[ring].at(facet) = center + grain_axis * ring_height[ring] + width_axis * (0.5f * width * profile * cosf(angle)) + thickness_axis * (0.5f * thickness * profile * sinf(angle));
        }
    }

    for (uint facet = 0; facet < facets; facet++) {
        const uint next = (facet + 1) % facets;
        UUIDs.push_back(context_ptr->addTriangle(base_pole, rings[0].at(next), rings[0].at(facet), color));
        UUIDs.push_back(context_ptr->addTriangle(rings[0].at(facet), rings[0].at(next), rings[1].at(facet), color));
        UUIDs.push_back(context_ptr->addTriangle(rings[1].at(facet), rings[0].at(next), rings[1].at(next), color));
        UUIDs.push_back(context_ptr->addTriangle(apex_pole, rings[1].at(facet), rings[1].at(next), color));
    }
}

// The two glumes clasping the base of a grain, one over each flattened face. Each is a pointed scale of two triangles folded along its midline, which follows the grain surface outward.
static void addSorghumGlumes(helios::Context *context_ptr, const vec3 &center, const vec3 &grain_axis, const vec3 &width_axis, float length, float width, float thickness, float glume_length_fraction,
                             float glume_spread, const RGBcolor &color, std::vector<uint> &UUIDs) {
    const vec3 thickness_axis = cross(grain_axis, width_axis);
    const float half_length = 0.5f * length;
    const float glume_length = glume_length_fraction * length;

    // Half-width of the grain cross-section at a height above its center, as a fraction of the equatorial half-width.
    auto grain_profile = [&](float height) { return std::sqrt(std::max(0.f, 1.f - height * height / (half_length * half_length))); };

    const float tip_height = std::min(-half_length + glume_length, 1.05f * half_length);
    const float side_height = -half_length + 0.55f * glume_length;
    const vec3 base = center - grain_axis * (1.05f * half_length);
    for (float face: {-1.f, 1.f}) {
        const float tip_offset = 0.5f * thickness * (1.05f * grain_profile(tip_height) + 0.1f) + 0.5f * std::sin(deg2rad(glume_spread)) * glume_length;
        const vec3 tip = center + grain_axis * tip_height + thickness_axis * (face * tip_offset);
        const vec3 side_offset = thickness_axis * (face * 0.3f * thickness * grain_profile(side_height));
        const vec3 side_center = center + grain_axis * side_height + side_offset;
        const vec3 side_extent = width_axis * (0.48f * width * grain_profile(side_height) + 0.05f * width);
        UUIDs.push_back(context_ptr->addTriangle(base, side_center + side_extent, tip, color));
        UUIDs.push_back(context_ptr->addTriangle(base, tip, side_center - side_extent, color));
    }
}

uint buildSorghumPanicle(helios::Context *context_ptr, const SorghumPanicleParameters &parameters) {

    const SorghumPanicleParameters &p = parameters;
    if (p.length <= 0.f || p.grain_length <= 0.f || p.grain_width <= 0.f || p.grain_thickness <= 0.f || p.rachis_radius <= 0.f || p.branch_radius <= 0.f) {
        helios_runtime_error("ERROR (buildSorghumPanicle): Panicle length, rachis and branch radii, and grain dimensions must all be positive.");
    } else if (p.rachis_length_fraction <= 0.f || p.rachis_length_fraction > 1.f) {
        helios_runtime_error("ERROR (buildSorghumPanicle): rachis_length_fraction must be greater than 0 and at most 1, but " + std::to_string(p.rachis_length_fraction) + " was given.");
    } else if (p.primary_branch_count < 1 || p.grain_count < 1 || p.grains_per_raceme < 1) {
        helios_runtime_error("ERROR (buildSorghumPanicle): primary_branch_count, grain_count and grains_per_raceme must each be at least 1.");
    } else if (p.branch_bare_fraction < 0.f || p.branch_bare_fraction >= 1.f) {
        helios_runtime_error("ERROR (buildSorghumPanicle): branch_bare_fraction must be in the range [0,1), but " + std::to_string(p.branch_bare_fraction) + " was given.");
    } else if (p.compactness < 0.f || p.compactness > 1.f) {
        helios_runtime_error("ERROR (buildSorghumPanicle): compactness must be in the range [0,1], but " + std::to_string(p.compactness) + " was given.");
    } else if (p.glume_length_fraction < 0.f) {
        helios_runtime_error("ERROR (buildSorghumPanicle): glume_length_fraction cannot be negative.");
    } else if (p.grain_subdivisions < 3 || p.branch_radial_subdivisions < 3 || p.rachis_radial_subdivisions < 3) {
        helios_runtime_error("ERROR (buildSorghumPanicle): grain_subdivisions, branch_radial_subdivisions and rachis_radial_subdivisions must each be at least 3.");
    }

    const float size_factor = clamp(1.f + p.length_variation * context_ptr->randn(), 0.7f, 1.3f);
    const float panicle_length = p.length * size_factor;
    const int grain_count = std::max(1, int(std::round(float(p.grain_count) * size_factor)));

    // ---- Rachis ---- //

    // The rachis bends at constant curvature in a plane of random orientation through the x-axis. Each point along it carries a frame: the tangent and two normals spanning the plane in which the
    // primary branches radiate.
    const float rachis_length = p.rachis_length_fraction * panicle_length;
    const float total_bend = deg2rad(p.rachis_curvature);
    const float bend_azimuth = context_ptr->randu(0.f, 2.f * PI_F);
    const vec3 axis = make_vec3(1, 0, 0);
    const vec3 bend_direction = make_vec3(0, cosf(bend_azimuth), sinf(bend_azimuth));
    const vec3 binormal = cross(axis, bend_direction);

    auto rachis_position = [&](float arc_length) {
        if (std::fabs(total_bend) < 1e-4f) {
            return axis * arc_length;
        }
        const float bend_radius = rachis_length / total_bend;
        const float angle = arc_length / bend_radius;
        return axis * (bend_radius * sinf(angle)) + bend_direction * (bend_radius * (1.f - cosf(angle)));
    };
    auto rachis_tangent = [&](float arc_length) {
        const float angle = total_bend * arc_length / rachis_length;
        return axis * cosf(angle) + bend_direction * sinf(angle);
    };
    auto rachis_normal = [&](float arc_length) {
        const float angle = total_bend * arc_length / rachis_length;
        return bend_direction * cosf(angle) - axis * sinf(angle);
    };

    // Component of a point's offset from the panicle axis that is perpendicular to the axis. The axis is the rachis, continued straight past its tip. arc_length_hint is the arc length of a nearby
    // rachis point, from which the nearest one is found by a single projection.
    auto offset_from_axis = [&](const vec3 &point, float arc_length_hint) {
        float arc_length = arc_length_hint + (point - rachis_position(arc_length_hint)) * rachis_tangent(arc_length_hint);
        arc_length = std::max(0.f, arc_length);
        vec3 axis_point, tangent;
        if (arc_length <= rachis_length) {
            axis_point = rachis_position(arc_length);
            tangent = rachis_tangent(arc_length);
        } else {
            tangent = rachis_tangent(rachis_length);
            axis_point = rachis_position(rachis_length) + tangent * (arc_length - rachis_length);
        }
        const vec3 offset = point - axis_point;
        return offset - tangent * (offset * tangent);
    };

    // ---- Primary branches ---- //

    // Each primary branch leaves the rachis at its insertion angle and turns progressively back toward the rachis direction, so the branch tips point up the head as they do in the field. Branches are
    // spaced up the rachis with a divergence near the golden angle, which spreads them evenly around it without visible ranks.
    constexpr int branch_segments = 5;
    struct PrimaryBranch {
        std::vector<vec3> nodes;
        float length;
        float arc_length; // insertion point on the rachis
        vec3 outward; // radial direction from the rachis at the insertion point
    };
    std::vector<PrimaryBranch> branches(p.primary_branch_count);
    const float azimuth_offset = context_ptr->randu(0.f, 2.f * PI_F);
    for (int b = 0; b < p.primary_branch_count; b++) {
        PrimaryBranch &branch = branches.at(b);
        const float position = clamp((float(b) + 0.5f + context_ptr->randu(-0.3f, 0.3f)) / float(p.primary_branch_count), 0.f, 1.f);
        branch.arc_length = position * rachis_length;

        const float length_fraction = std::max(0.02f, interpolateRachisProfile(p.branch_length_base, p.branch_length_middle, p.branch_length_tip, position));
        branch.length = length_fraction * panicle_length * clamp(1.f + p.branch_length_variation * context_ptr->randn(), 0.4f, 1.6f);

        float insertion_angle = p.branch_angle_base + (p.branch_angle_tip - p.branch_angle_base) * position + context_ptr->randu(-5.f, 5.f);
        float upcurve = p.branch_upcurve;
        if (context_ptr->randu() < p.splayed_branch_fraction) {
            insertion_angle = p.splayed_branch_angle;
            upcurve *= 0.5f;
        }
        insertion_angle = deg2rad(clamp(insertion_angle, 0.f, 90.f));
        upcurve = deg2rad(upcurve);

        const float azimuth = azimuth_offset + deg2rad(137.5f) * float(b) + context_ptr->randu(-0.3f, 0.3f);
        const vec3 tangent = rachis_tangent(branch.arc_length);
        branch.outward = rachis_normal(branch.arc_length) * cosf(azimuth) + binormal * sinf(azimuth);

        branch.nodes.resize(branch_segments + 1);
        branch.nodes.at(0) = rachis_position(branch.arc_length);
        const float segment_length = branch.length / float(branch_segments);
        for (int segment = 0; segment < branch_segments; segment++) {
            const float angle = std::max(0.f, insertion_angle - upcurve * (float(segment) + 0.5f) / float(branch_segments));
            const vec3 direction = tangent * cosf(angle) + branch.outward * sinf(angle);
            branch.nodes.at(segment + 1) = branch.nodes.at(segment) + direction * segment_length;
        }
    }

    // Point and direction at a fraction of the way along a primary branch
    auto branch_point = [&](const PrimaryBranch &branch, float fraction, vec3 &point, vec3 &direction) {
        const float scaled = clamp(fraction, 0.f, 1.f) * float(branch_segments);
        const int segment = std::min(int(scaled), branch_segments - 1);
        const float local = scaled - float(segment);
        direction = normalize(branch.nodes.at(segment + 1) - branch.nodes.at(segment));
        point = branch.nodes.at(segment) + (branch.nodes.at(segment + 1) - branch.nodes.at(segment)) * local;
    };

    // ---- Racemes and grain placement ---- //

    // Racemes are shared among the primary branches in proportion to the fertile length of each (largest remainder), and grains among the racemes as evenly as the total allows.
    const int raceme_count = std::max(1, int(std::round(float(grain_count) / float(p.grains_per_raceme))));
    std::vector<float> fertile_length(p.primary_branch_count);
    float total_fertile_length = 0.f;
    for (int b = 0; b < p.primary_branch_count; b++) {
        fertile_length.at(b) = (1.f - p.branch_bare_fraction) * branches.at(b).length;
        total_fertile_length += fertile_length.at(b);
    }
    std::vector<int> branch_raceme_count(p.primary_branch_count);
    std::vector<std::pair<float, int>> remainders(p.primary_branch_count);
    int assigned = 0;
    for (int b = 0; b < p.primary_branch_count; b++) {
        const float share = fertile_length.at(b) / total_fertile_length * float(raceme_count);
        branch_raceme_count.at(b) = int(std::floor(share));
        remainders.at(b) = {share - std::floor(share), b};
        assigned += branch_raceme_count.at(b);
    }
    std::sort(remainders.rbegin(), remainders.rend());
    for (int i = 0; i < raceme_count - assigned; i++) {
        branch_raceme_count.at(remainders.at(i).second)++;
    }

    struct Raceme {
        int branch;
        float fraction; // position along the primary branch
        int first_grain;
        int grain_count;
    };
    struct Grain {
        vec3 anchor;
        vec3 center;
        vec3 axis;
        vec3 width_axis;
        float scale;
        float arc_length; // insertion of the bearing primary branch on the rachis
    };
    std::vector<Raceme> racemes;
    racemes.reserve(raceme_count);
    std::vector<Grain> grains;
    grains.reserve(grain_count);

    for (int b = 0; b < p.primary_branch_count; b++) {
        const PrimaryBranch &branch = branches.at(b);
        for (int r = 0; r < branch_raceme_count.at(b); r++) {
            // Grains are dealt out so that the first (grain_count mod raceme_count) racemes carry one extra.
            const int raceme_index = int(racemes.size());
            const int raceme_grains = grain_count / raceme_count + (raceme_index < grain_count % raceme_count ? 1 : 0);

            Raceme raceme;
            raceme.branch = b;
            raceme.fraction = p.branch_bare_fraction + (1.f - p.branch_bare_fraction) * (float(r) + context_ptr->randu(0.2f, 0.8f)) / float(branch_raceme_count.at(b));
            raceme.first_grain = int(grains.size());
            raceme.grain_count = raceme_grains;
            racemes.push_back(raceme);

            vec3 base, branch_direction;
            branch_point(branch, raceme.fraction, base, branch_direction);

            // Racemes leave the branch on all sides, but those facing back into the head are turned outward.
            const vec3 side_reference = perpendicularTo(branch_direction);
            const float side_angle = context_ptr->randu(0.f, 2.f * PI_F);
            vec3 side = side_reference * cosf(side_angle) + cross(branch_direction, side_reference) * sinf(side_angle);
            if (side * branch.outward < 0.f) {
                side = side - branch.outward * (1.5f * (side * branch.outward));
                side = normalize(side - branch_direction * (side * branch_direction));
            }
            const float raceme_angle = deg2rad(p.raceme_angle);
            const vec3 raceme_direction = branch_direction * cosf(raceme_angle) + side * sinf(raceme_angle);
            const float raceme_length = std::max(p.raceme_length_fraction * branch.length, 0.6f * float(raceme_grains) * p.grain_length);

            // Spikelets alternate from one side of the raceme to the other, each grain tilted outward from it.
            const vec3 alternation_axis = normalize(cross(raceme_direction, side));
            for (int g = 0; g < raceme_grains; g++) {
                const float along = (float(g) + 0.75f) / float(raceme_grains);
                const float alternation = (g % 2 == 0) ? 1.f : -1.f;
                const vec3 lateral = normalize(side + alternation_axis * (0.8f * alternation));

                Grain grain;
                grain.scale = clamp(1.f + p.grain_size_variation * context_ptr->randn(), 0.7f, 1.3f);
                grain.anchor = base + raceme_direction * (raceme_length * along) + lateral * (0.5f * p.grain_width * grain.scale);
                grain.center = grain.anchor;
                grain.axis = normalize(raceme_direction * 0.8f + lateral * 0.6f);
                grain.width_axis = normalize(cross(grain.axis, lateral));
                grain.arc_length = branch.arc_length;
                grains.push_back(grain);
            }
        }
    }

    // ---- Pack the grains ---- //

    // Grains placed on neighbouring racemes overlap freely. Overlapping grains are pushed apart while each is held to its place on its raceme by a weak spring, which leaves them touching.
    //
    // A real head is not solid grain: a compact head 7 cm across would need several times the grain it carries to fill, and instead holds its grain in a layer a few grains deep over the branches, with
    // the rachis and branches inside. Compactness draws the grains into that layer, the depth of which is set by the branch envelope at each height, from both sides: grains standing out beyond the
    // envelope are pulled in, and grains on the inner, hidden parts of the branches are moved out to where they can be seen. Within the layer the overlap resolution spreads them into a continuous
    // surface of grain. The spring holding grains to their racemes weakens in proportion so it does not undo the compaction. The final iterations only resolve overlaps. A uniform grid with cells about
    // one grain wide limits the overlap search to neighbouring cells.
    constexpr int packing_iterations = 24;
    constexpr int settling_iterations = 10;
    constexpr float compaction_rate = 0.25f;
    const float anchor_spring = 0.1f * (1.f - p.compactness);
    const float contact_radius = 0.25f * (p.grain_width + p.grain_thickness);
    const float layer_depth = 3.f * contact_radius;
    const float cell_size = 2.f * 1.3f * contact_radius;
    auto cell_index = [&](const vec3 &position) { return make_int3(int(std::floor(position.x / cell_size)), int(std::floor(position.y / cell_size)), int(std::floor(position.z / cell_size))); };
    auto cell_key = [](int ix, int iy, int iz) { return (int64_t(ix + (1 << 20)) << 42) | (int64_t(iy + (1 << 20)) << 21) | int64_t(iz + (1 << 20)); };

    // Envelope radius of the head along its length: a high percentile of the grain radial distances in each height band, smoothed between bands so the outline has no steps.
    constexpr int envelope_bands = 24;
    std::vector<int> grain_band(grains.size());
    std::vector<std::vector<float>> band_radii(envelope_bands);
    for (int i = 0; i < int(grains.size()); i++) {
        const Grain &grain = grains.at(i);
        const float axial = grain.arc_length + (grain.anchor - rachis_position(grain.arc_length)) * rachis_tangent(grain.arc_length);
        grain_band.at(i) = clamp(int(float(envelope_bands) * axial / panicle_length), 0, envelope_bands - 1);
        band_radii.at(grain_band.at(i)).push_back(offset_from_axis(grain.anchor, grain.arc_length).magnitude());
    }
    std::vector<float> band_envelope(envelope_bands, 0.f);
    for (int band = 0; band < envelope_bands; band++) {
        std::vector<float> &radii = band_radii.at(band);
        if (!radii.empty()) {
            std::sort(radii.begin(), radii.end());
            band_envelope.at(band) = radii.at(std::min(radii.size() - 1, size_t(0.85f * float(radii.size()))));
        }
    }
    std::vector<float> envelope = band_envelope;
    for (int band = 0; band < envelope_bands; band++) {
        float sum = 0.f;
        int count = 0;
        for (int neighbour = std::max(0, band - 1); neighbour <= std::min(envelope_bands - 1, band + 1); neighbour++) {
            if (!band_radii.at(neighbour).empty()) {
                sum += band_envelope.at(neighbour);
                count++;
            }
        }
        envelope.at(band) = count > 0 ? sum / float(count) : 0.f;
    }

    std::unordered_map<int64_t, std::vector<int>> grid;
    std::vector<vec3> displacement(grains.size());
    for (int iteration = 0; iteration < packing_iterations + settling_iterations; iteration++) {
        if (iteration < packing_iterations) {
            for (int i = 0; i < int(grains.size()); i++) {
                Grain &grain = grains.at(i);
                const vec3 radial = offset_from_axis(grain.center, grain.arc_length);
                const float radial_distance = radial.magnitude();
                const float outer_radius = envelope.at(grain_band.at(i));
                const float inner_radius = std::max(p.rachis_radius + contact_radius * grain.scale, outer_radius - layer_depth);
                float target_distance = radial_distance;
                if (radial_distance > outer_radius) {
                    target_distance = outer_radius;
                } else if (radial_distance < inner_radius) {
                    target_distance = inner_radius;
                }
                if (radial_distance > 1e-6f) {
                    grain.center = grain.center + radial * (p.compactness * compaction_rate * (target_distance / radial_distance - 1.f));
                }
                grain.center = grain.center + (grain.anchor - grain.center) * anchor_spring;
            }
        }
        for (int pass = 0; pass < 3; pass++) {
            grid.clear();
            for (int i = 0; i < int(grains.size()); i++) {
                const int3 cell = cell_index(grains.at(i).center);
                grid[cell_key(cell.x, cell.y, cell.z)].push_back(i);
            }
            std::fill(displacement.begin(), displacement.end(), make_vec3(0, 0, 0));
            for (int i = 0; i < int(grains.size()); i++) {
                const int3 home = cell_index(grains.at(i).center);
                for (int dx = -1; dx <= 1; dx++) {
                    for (int dy = -1; dy <= 1; dy++) {
                        for (int dz = -1; dz <= 1; dz++) {
                            auto cell = grid.find(cell_key(home.x + dx, home.y + dy, home.z + dz));
                            if (cell == grid.end()) {
                                continue;
                            }
                            for (int j: cell->second) {
                                if (j <= i) {
                                    continue;
                                }
                                const vec3 separation = grains.at(i).center - grains.at(j).center;
                                const float distance = separation.magnitude();
                                const float overlap = contact_radius * (grains.at(i).scale + grains.at(j).scale) - distance;
                                if (overlap > 0.f && distance > 1e-9f) {
                                    const vec3 push = separation * (0.5f * overlap / distance);
                                    displacement.at(i) = displacement.at(i) + push;
                                    displacement.at(j) = displacement.at(j) - push;
                                }
                            }
                        }
                    }
                }
            }
            for (int i = 0; i < int(grains.size()); i++) {
                grains.at(i).center = grains.at(i).center + displacement.at(i);
            }
        }
    }

    // ---- Branch geometry ---- //

    // Compaction moved the grains but not the branches that bear them, which would leave bare branch tips standing out of the head. Each primary branch is drawn in toward the axis by the mean factor
    // by which its own grains were, and its racemes are then run from the branch to the grains they carry.
    std::vector<uint> UUIDs;

    constexpr int rachis_segments = 10;
    std::vector<vec3> rachis_nodes(rachis_segments + 1);
    std::vector<float> rachis_radii(rachis_segments + 1);
    for (int node = 0; node <= rachis_segments; node++) {
        const float fraction = float(node) / float(rachis_segments);
        rachis_nodes.at(node) = rachis_position(fraction * rachis_length);
        rachis_radii.at(node) = p.rachis_radius * (1.f - 0.67f * fraction);
    }
    std::vector<uint> UUIDs_rachis = context_ptr->addTube(p.rachis_radial_subdivisions, rachis_nodes, rachis_radii, std::vector<RGBcolor>(rachis_nodes.size(), p.branch_color));
    UUIDs.insert(UUIDs.end(), UUIDs_rachis.begin(), UUIDs_rachis.end());

    std::vector<float> anchor_radial_sum(p.primary_branch_count, 0.f);
    std::vector<float> final_radial_sum(p.primary_branch_count, 0.f);
    for (const Raceme &raceme: racemes) {
        for (int g = raceme.first_grain; g < raceme.first_grain + raceme.grain_count; g++) {
            anchor_radial_sum.at(raceme.branch) += offset_from_axis(grains.at(g).anchor, grains.at(g).arc_length).magnitude();
            final_radial_sum.at(raceme.branch) += offset_from_axis(grains.at(g).center, grains.at(g).arc_length).magnitude();
        }
    }
    for (int b = 0; b < p.primary_branch_count; b++) {
        PrimaryBranch &branch = branches.at(b);
        if (anchor_radial_sum.at(b) > 0.f) {
            const float radial_ratio = std::min(1.f, final_radial_sum.at(b) / anchor_radial_sum.at(b));
            for (int node = 1; node <= branch_segments; node++) {
                const vec3 radial = offset_from_axis(branch.nodes.at(node), branch.arc_length);
                branch.nodes.at(node) = branch.nodes.at(node) - radial * (1.f - radial_ratio);
            }
        }
        std::vector<float> radii(branch_segments + 1);
        for (int node = 0; node <= branch_segments; node++) {
            radii.at(node) = p.branch_radius * (1.f - 0.5f * float(node) / float(branch_segments));
        }
        std::vector<uint> UUIDs_branch = context_ptr->addTube(p.branch_radial_subdivisions, branch.nodes, radii, std::vector<RGBcolor>(branch.nodes.size(), p.branch_color));
        UUIDs.insert(UUIDs.end(), UUIDs_branch.begin(), UUIDs_branch.end());
    }

    for (const Raceme &raceme: racemes) {
        if (raceme.grain_count == 0) {
            continue;
        }
        vec3 base, branch_direction;
        branch_point(branches.at(raceme.branch), raceme.fraction, base, branch_direction);
        const vec3 tip = grains.at(raceme.first_grain + raceme.grain_count - 1).center;
        if ((tip - base).magnitude() < 1e-5f) {
            continue;
        }
        std::vector<vec3> raceme_nodes = {base, tip};
        std::vector<float> raceme_radii = {0.6f * p.branch_radius, 0.4f * p.branch_radius};
        std::vector<uint> UUIDs_raceme = context_ptr->addTube(p.branch_radial_subdivisions, raceme_nodes, raceme_radii, std::vector<RGBcolor>(2, p.branch_color));
        UUIDs.insert(UUIDs.end(), UUIDs_raceme.begin(), UUIDs_raceme.end());
    }

    // ---- Grain geometry ---- //

    for (const Grain &grain: grains) {
        const float brightness = clamp(1.f + p.grain_color_variation * context_ptr->randn(), 0.6f, 1.4f);
        RGBcolor grain_color = p.grain_color;
        grain_color.scale(brightness);
        const float length = p.grain_length * grain.scale;
        const float width = p.grain_width * grain.scale;
        const float thickness = p.grain_thickness * grain.scale;
        addSorghumGrain(context_ptr, grain.center, grain.axis, grain.width_axis, length, width, thickness, p.grain_subdivisions, grain_color, UUIDs);
        if (p.glume_length_fraction > 0.f) {
            RGBcolor glume_color = p.glume_color;
            glume_color.scale(clamp(1.f + 0.5f * p.grain_color_variation * context_ptr->randn(), 0.6f, 1.4f));
            addSorghumGlumes(context_ptr, grain.center, grain.axis, grain.width_axis, length, width, thickness, p.glume_length_fraction, p.glume_spread, glume_color, UUIDs);
        }
    }

    context_ptr->setPrimitiveData(UUIDs, "object_label", "fruit");

    return context_ptr->addPolymeshObject(UUIDs);
}

uint SorghumPaniclePrototype(helios::Context *context_ptr, uint subdivisions, const std::map<std::string, float> &build_parameters) {
    return buildSorghumPanicle(context_ptr, SorghumPanicleParameters::fromBuildParameters(build_parameters));
}

// ---- Maize tassel ---- //

MaizeTasselParameters MaizeTasselParameters::fewBranched() {
    MaizeTasselParameters parameters;
    parameters.length = 0.36f;
    parameters.central_spike_fraction = 0.8f;
    parameters.primary_branch_count = 6;
    parameters.secondary_branch_count = 0;
    parameters.branch_length = 0.17f;
    parameters.branch_angle_base = 24.f;
    parameters.branch_angle_tip = 14.f;
    parameters.branch_droop_base = 12.f;
    parameters.branch_droop_tip = 3.f;
    return parameters;
}

MaizeTasselParameters MaizeTasselParameters::manyBranched() {
    MaizeTasselParameters parameters;
    parameters.length = 0.40f;
    parameters.central_spike_fraction = 0.55f;
    parameters.primary_branch_count = 22;
    parameters.secondary_branch_count = 8;
    parameters.branch_length = 0.23f;
    parameters.branch_length_tip_fraction = 0.45f;
    parameters.branch_angle_base = 54.f;
    parameters.branch_angle_tip = 28.f;
    parameters.branch_droop_base = 45.f;
    parameters.branch_droop_tip = 10.f;
    return parameters;
}

// The tables below are the single list of the tassel's build parameters. The radii of the axis, the branch color and the tube subdivisions are left out, since they are matched to the library peduncle, which is
// not built from the tassel parameters.
static const std::vector<OrganFloatKey<MaizeTasselParameters>> maize_tassel_float_keys = {
        {"tassel_length", &MaizeTasselParameters::length, 0.05f, 0.8f, "maize tassel length in meters, from its lowest branch to its tip"},
        {"tassel_length_variation", &MaizeTasselParameters::length_variation, 0.f, 0.3f, "coefficient of variation of maize tassel length"},
        {"tassel_central_spike_fraction", &MaizeTasselParameters::central_spike_fraction, 0.1f, 1.f, "fraction of the maize tassel length spanned by the central spike"},
        {"tassel_axis_curvature", &MaizeTasselParameters::axis_curvature, 0.f, 90.f, "total bend of the maize tassel axis in degrees"},
        {"tassel_branch_count_variation", &MaizeTasselParameters::primary_branch_count_variation, 0.f, 0.5f, "coefficient of variation of the number of maize tassel primary branches"},
        {"tassel_branch_length", &MaizeTasselParameters::branch_length, 0.02f, 0.5f, "length of the longest maize tassel primary branches in meters"},
        {"tassel_branch_length_tip_fraction", &MaizeTasselParameters::branch_length_tip_fraction, 0.1f, 1.f, "length of the uppermost maize tassel primary branch as a fraction of the longest"},
        {"tassel_branch_length_variation", &MaizeTasselParameters::branch_length_variation, 0.f, 0.5f, "coefficient of variation of maize tassel primary branch length"},
        {"tassel_branch_angle_base", &MaizeTasselParameters::branch_angle_base, 0.f, 100.f, "insertion angle of the lowest maize tassel primary branch in degrees from the axis"},
        {"tassel_branch_angle_tip", &MaizeTasselParameters::branch_angle_tip, 0.f, 100.f, "insertion angle of the uppermost maize tassel primary branch in degrees from the axis"},
        {"tassel_branch_droop_base", &MaizeTasselParameters::branch_droop_base, 0.f, 120.f, "downward arch of the lowest maize tassel primary branch in degrees"},
        {"tassel_branch_droop_tip", &MaizeTasselParameters::branch_droop_tip, 0.f, 120.f, "downward arch of the uppermost maize tassel primary branch in degrees"},
        {"tassel_branch_bare_fraction", &MaizeTasselParameters::branch_bare_fraction, 0.f, 0.9f, "fraction of each maize tassel branch that bears no spikelets"},
        {"tassel_branch_radius", &MaizeTasselParameters::branch_radius, 0.0002f, 0.003f, "radius of a maize tassel primary branch in meters"},
        {"tassel_spike_spikelet_density", &MaizeTasselParameters::spike_spikelet_density, 1.f, 40.f, "spikelets per centimeter of maize central spike"},
        {"tassel_branch_spikelet_density", &MaizeTasselParameters::branch_spikelet_density, 1.f, 20.f, "spikelets per centimeter of maize tassel branch"},
        {"spikelet_length", &MaizeTasselParameters::spikelet_length, 0.003f, 0.02f, "maize spikelet length in meters"},
        {"spikelet_width", &MaizeTasselParameters::spikelet_width, 0.001f, 0.008f, "maize spikelet width in meters"},
        {"spikelet_thickness", &MaizeTasselParameters::spikelet_thickness, 0.001f, 0.008f, "maize spikelet thickness in meters"},
        {"spikelet_size_variation", &MaizeTasselParameters::spikelet_size_variation, 0.f, 0.3f, "coefficient of variation of maize spikelet size"},
        {"spikelet_angle", &MaizeTasselParameters::spikelet_angle, 0.f, 60.f, "angle of a maize spikelet from the axis or branch bearing it in degrees"},
        {"glume_color_variation", &MaizeTasselParameters::glume_color_variation, 0.f, 0.5f, "coefficient of variation of maize glume brightness"},
        {"anther_fraction", &MaizeTasselParameters::anther_fraction, 0.f, 1.f, "fraction of maize spikelets with a floret at anthesis"},
        {"anther_length", &MaizeTasselParameters::anther_length, 0.001f, 0.012f, "maize anther length in meters"},
        {"anther_width", &MaizeTasselParameters::anther_width, 0.0003f, 0.004f, "maize anther width in meters"},
        {"filament_length", &MaizeTasselParameters::filament_length, 0.f, 0.02f, "maize filament length in meters"},
        {"anther_color_variation", &MaizeTasselParameters::anther_color_variation, 0.f, 0.5f, "coefficient of variation of maize anther brightness"},
};

static const std::vector<OrganIntegerKey<MaizeTasselParameters>> maize_tassel_integer_keys = {
        {"tassel_branch_count", &MaizeTasselParameters::primary_branch_count, 0, 60, "mean number of maize tassel primary branches"},
        {"tassel_secondary_branch_count", &MaizeTasselParameters::secondary_branch_count, 0, 40, "number of maize tassel secondary branches"},
};

static const std::vector<OrganColorKey<MaizeTasselParameters>> maize_tassel_color_keys = {
        {"glume_color_r", &MaizeTasselParameters::glume_color, &helios::RGBcolor::r, "red component of the maize glume color"},
        {"glume_color_g", &MaizeTasselParameters::glume_color, &helios::RGBcolor::g, "green component of the maize glume color"},
        {"glume_color_b", &MaizeTasselParameters::glume_color, &helios::RGBcolor::b, "blue component of the maize glume color"},
        {"glume_tip_color_r", &MaizeTasselParameters::glume_tip_color, &helios::RGBcolor::r, "red component of the maize glume tip color"},
        {"glume_tip_color_g", &MaizeTasselParameters::glume_tip_color, &helios::RGBcolor::g, "green component of the maize glume tip color"},
        {"glume_tip_color_b", &MaizeTasselParameters::glume_tip_color, &helios::RGBcolor::b, "blue component of the maize glume tip color"},
        {"anther_color_r", &MaizeTasselParameters::anther_color, &helios::RGBcolor::r, "red component of the maize anther color"},
        {"anther_color_g", &MaizeTasselParameters::anther_color, &helios::RGBcolor::g, "green component of the maize anther color"},
        {"anther_color_b", &MaizeTasselParameters::anther_color, &helios::RGBcolor::b, "blue component of the maize anther color"},
};

static const OrganKeyTables<MaizeTasselParameters> maize_tassel_key_tables{maize_tassel_float_keys, maize_tassel_integer_keys, maize_tassel_color_keys};

// The two keys that do not map onto a single field
static constexpr BuildParameterDeclaration maize_tassel_type{"tassel_type", 0.f, 1.f, false, "maize tassel type from 0 (few-branched) through 0.5 (the default) to 1 (many-branched)"};
static constexpr BuildParameterDeclaration maize_spikelet_subdivisions{"spikelet_subdivisions", 3.f, 12.f, true, "number of facets around a maize spikelet"};

MaizeTasselParameters MaizeTasselParameters::fromBuildParameters(const std::map<std::string, float> &build_parameters) {

    // The preset is applied first, so that individual parameters given alongside it override it
    MaizeTasselParameters parameters;
    if (build_parameters.find(maize_tassel_type.name) != build_parameters.end()) {
        const float tassel_type = getBuildParameterValue(build_parameters, maize_tassel_type, 0.5f);
        if (tassel_type <= 0.5f) {
            parameters = blendOrganParameters(maize_tassel_key_tables, fewBranched(), MaizeTasselParameters(), 2.f * tassel_type);
        } else {
            parameters = blendOrganParameters(maize_tassel_key_tables, MaizeTasselParameters(), manyBranched(), 2.f * tassel_type - 1.f);
        }
    }

    applyOrganBuildParameters(maize_tassel_key_tables, build_parameters, parameters);
    parameters.spikelet_subdivisions = uint(getBuildParameterIntegerValue(build_parameters, maize_spikelet_subdivisions, int(parameters.spikelet_subdivisions)));

    return parameters;
}

std::vector<BuildParameterDeclaration> MaizeTasselParameters::buildParameterDeclarations() {
    std::vector<BuildParameterDeclaration> declarations = {maize_tassel_type, maize_spikelet_subdivisions};
    appendOrganBuildParameterDeclarations(maize_tassel_key_tables, declarations);
    return declarations;
}

// Brightness factor of one spikelet or anther. Every distinct color in the Context takes its own material, so a continuous spread of brightness over a tassel's tens of thousands of triangles would create a
// material for each, and the cost of naming them grows with the square of their number. Rounded to steps too small to see, the spread is kept with a handful of materials.
static float quantizedBrightness(helios::Context *context_ptr, float coefficient_of_variation) {
    constexpr float brightness_step = 0.04f;
    return std::round(clamp(1.f + coefficient_of_variation * context_ptr->randn(), 0.6f, 1.4f) / brightness_step) * brightness_step;
}

// The primitives of a grass inflorescence with the face table the object is given. The table lets the object find which of its pieces are closed, since Polymesh::getVolume() cannot otherwise compute a volume for an
// object in which closed pieces mix with open ones, and the carbohydrate model needs the volume of every fruit. The spikelet hulls are the only closed pieces, so they are its volume.
struct GrassInflorescenceMesh {
    std::vector<vec3> vertices;
    std::vector<helios::int3> faces;
    std::vector<uint> UUIDs;

    [[nodiscard]] int addVertex(const vec3 &vertex) {
        vertices.push_back(vertex);
        return int(vertices.size()) - 1;
    }
    void addTriangle(helios::Context *context_ptr, int vertex0, int vertex1, int vertex2, const RGBcolor &color) {
        UUIDs.push_back(context_ptr->addTriangle(vertices.at(vertex0), vertices.at(vertex1), vertices.at(vertex2), color));
        faces.push_back(make_int3(vertex0, vertex1, vertex2));
    }
    //! A triangle that shares no vertices with any other, part of an open piece of the inflorescence
    void addIsolatedTriangle(helios::Context *context_ptr, const vec3 &vertex0, const vec3 &vertex1, const vec3 &vertex2, const RGBcolor &color) {
        const int first_vertex = addVertex(vertex0);
        static_cast<void>(addVertex(vertex1));
        static_cast<void>(addVertex(vertex2));
        addTriangle(context_ptr, first_vertex, first_vertex + 1, first_vertex + 2, color);
    }
    //! A tube, already in the Context, whose triangles are entered as an open piece of the inflorescence
    void addTube(helios::Context *context_ptr, const std::vector<uint> &tube_UUIDs) {
        for (uint UUID: tube_UUIDs) {
            const std::vector<vec3> corners = context_ptr->getPrimitiveVertices(UUID);
            const int first_vertex = int(vertices.size());
            vertices.insert(vertices.end(), corners.begin(), corners.end());
            faces.push_back(make_int3(first_vertex, first_vertex + 1, first_vertex + 2));
            UUIDs.push_back(UUID);
        }
    }
};

// Mesh of one spikelet: a closed spindle with a pole at each end and two staggered rings of vertices, broadest below its middle. Its long axis is spikelet_axis; width and thickness lie along width_axis and the
// third, perpendicular axis. Facets alternate slightly in brightness, standing in for the keels and veins of the glumes, and the apical facets take the tip color.
static void addMaizeSpikelet(helios::Context *context_ptr, const vec3 &center, const vec3 &spikelet_axis, const vec3 &width_axis, float length, float width, float thickness, uint facets, const RGBcolor &color,
                             const RGBcolor &tip_color, GrassInflorescenceMesh &mesh) {
    const vec3 thickness_axis = cross(spikelet_axis, width_axis);
    const float half_length = 0.5f * length;
    const float ring_height[2] = {-0.45f * half_length, 0.35f * half_length};
    const float ring_profile[2] = {1.f, 0.72f};

    const int base_pole = mesh.addVertex(center - spikelet_axis * half_length);
    const int apex_pole = mesh.addVertex(center + spikelet_axis * half_length);
    std::vector<int> rings[2];
    for (int ring = 0; ring < 2; ring++) {
        rings[ring].resize(facets);
        for (uint facet = 0; facet < facets; facet++) {
            const float angle = 2.f * PI_F * (float(facet) + 0.5f * float(ring)) / float(facets);
            rings[ring].at(facet) = mesh.addVertex(center + spikelet_axis * ring_height[ring] + width_axis * (0.5f * width * ring_profile[ring] * cosf(angle)) + thickness_axis * (0.5f * thickness * ring_profile[ring] * sinf(angle)));
        }
    }

    for (uint facet = 0; facet < facets; facet++) {
        const uint next = (facet + 1) % facets;
        RGBcolor body_color = color;
        body_color.scale(facet % 2 == 0 ? 1.08f : 0.92f);
        mesh.addTriangle(context_ptr, base_pole, rings[0].at(next), rings[0].at(facet), body_color);
        mesh.addTriangle(context_ptr, rings[0].at(facet), rings[0].at(next), rings[1].at(facet), body_color);
        mesh.addTriangle(context_ptr, rings[1].at(facet), rings[0].at(next), rings[1].at(next), body_color);
        mesh.addTriangle(context_ptr, apex_pole, rings[1].at(facet), rings[1].at(next), tip_color);
    }
}

// Mesh of one anther and the filament it hangs from. The anther is a blunt rod of 3 facets, and the filament a single hair-thin triangle from the spikelet to the top of the anther.
static constexpr uint grass_anther_facets = 3;
static void addGrassAnther(helios::Context *context_ptr, const vec3 &filament_base, const vec3 &hang_direction, const vec3 &anther_axis, float filament_length, float anther_length, float anther_width, const RGBcolor &color,
                           GrassInflorescenceMesh &mesh) {
    constexpr float filament_width = 0.00025f;

    const vec3 anther_top = filament_base + hang_direction * filament_length;
    const vec3 anther_bottom = anther_top + anther_axis * anther_length;
    const vec3 side_a = perpendicularTo(anther_axis);
    const vec3 side_b = cross(anther_axis, side_a);

    if (filament_length > 0.f) {
        RGBcolor filament_color = color;
        filament_color.scale(1.1f);
        const vec3 filament_side = perpendicularTo(hang_direction) * (0.5f * filament_width);
        mesh.addIsolatedTriangle(context_ptr, filament_base - filament_side, filament_base + filament_side, anther_top, filament_color);
    }

    int top_ring[grass_anther_facets];
    int bottom_ring[grass_anther_facets];
    for (uint facet = 0; facet < grass_anther_facets; facet++) {
        const float angle = 2.f * PI_F * float(facet) / float(grass_anther_facets);
        const vec3 radial = side_a * (0.5f * anther_width * cosf(angle)) + side_b * (0.5f * anther_width * sinf(angle));
        top_ring[facet] = mesh.addVertex(anther_top + radial * 0.8f);
        bottom_ring[facet] = mesh.addVertex(anther_bottom + radial);
    }
    for (uint facet = 0; facet < grass_anther_facets; facet++) {
        const uint next = (facet + 1) % grass_anther_facets;
        mesh.addTriangle(context_ptr, top_ring[facet], bottom_ring[facet], bottom_ring[next], color);
        mesh.addTriangle(context_ptr, top_ring[facet], bottom_ring[next], top_ring[next], color);
    }
}

uint buildMaizeTassel(helios::Context *context_ptr, const MaizeTasselParameters &parameters) {

    const MaizeTasselParameters &p = parameters;
    if (p.length <= 0.f || p.spikelet_length <= 0.f || p.spikelet_width <= 0.f || p.spikelet_thickness <= 0.f || p.axis_radius <= 0.f || p.axis_tip_radius <= 0.f || p.branch_radius <= 0.f) {
        helios_runtime_error("ERROR (buildMaizeTassel): Tassel length, axis and branch radii, and spikelet dimensions must all be positive.");
    } else if (p.central_spike_fraction <= 0.f || p.central_spike_fraction > 1.f) {
        helios_runtime_error("ERROR (buildMaizeTassel): central_spike_fraction must be greater than 0 and at most 1, but " + std::to_string(p.central_spike_fraction) + " was given.");
    } else if (p.primary_branch_count < 0 || p.secondary_branch_count < 0) {
        helios_runtime_error("ERROR (buildMaizeTassel): primary_branch_count and secondary_branch_count cannot be negative.");
    } else if (p.spike_spikelet_density <= 0.f || p.branch_spikelet_density <= 0.f) {
        helios_runtime_error("ERROR (buildMaizeTassel): spike_spikelet_density and branch_spikelet_density must be positive.");
    } else if (p.branch_bare_fraction < 0.f || p.branch_bare_fraction >= 1.f) {
        helios_runtime_error("ERROR (buildMaizeTassel): branch_bare_fraction must be in the range [0,1), but " + std::to_string(p.branch_bare_fraction) + " was given.");
    } else if (p.anther_fraction < 0.f || p.anther_fraction > 1.f) {
        helios_runtime_error("ERROR (buildMaizeTassel): anther_fraction must be in the range [0,1], but " + std::to_string(p.anther_fraction) + " was given.");
    } else if (p.anther_fraction > 0.f && (p.anther_length <= 0.f || p.anther_width <= 0.f)) {
        helios_runtime_error("ERROR (buildMaizeTassel): anther_length and anther_width must be positive when there are anthers.");
    } else if (p.filament_length < 0.f) {
        helios_runtime_error("ERROR (buildMaizeTassel): filament_length cannot be negative.");
    } else if (p.spikelet_subdivisions < 3 || p.branch_radial_subdivisions < 3 || p.axis_radial_subdivisions < 3) {
        helios_runtime_error("ERROR (buildMaizeTassel): spikelet_subdivisions, branch_radial_subdivisions and axis_radial_subdivisions must each be at least 3.");
    }

    const float size_factor = clamp(1.f + p.length_variation * context_ptr->randn(), 0.7f, 1.3f);
    const float tassel_length = p.length * size_factor;
    const int primary_branch_count = p.primary_branch_count == 0 ? 0 : std::max(1, int(std::round(float(p.primary_branch_count) * (1.f + p.primary_branch_count_variation * context_ptr->randn()))));
    // With no branches the whole axis is central spike.
    const float branched_length = primary_branch_count == 0 ? 0.f : (1.f - p.central_spike_fraction) * tassel_length;

    const vec3 gravity = make_vec3(-1, 0, 0);

    // ---- Axis ---- //

    // The axis bends at constant curvature in a plane of random orientation through the x-axis.
    const float total_bend = deg2rad(p.axis_curvature);
    const float bend_azimuth = context_ptr->randu(0.f, 2.f * PI_F);
    const vec3 axis_base_direction = make_vec3(1, 0, 0);
    const vec3 bend_direction = make_vec3(0, cosf(bend_azimuth), sinf(bend_azimuth));
    const vec3 binormal = cross(axis_base_direction, bend_direction);

    auto axis_position = [&](float arc_length) {
        if (std::fabs(total_bend) < 1e-4f) {
            return axis_base_direction * arc_length;
        }
        const float bend_radius = tassel_length / total_bend;
        const float angle = arc_length / bend_radius;
        return axis_base_direction * (bend_radius * sinf(angle)) + bend_direction * (bend_radius * (1.f - cosf(angle)));
    };
    auto axis_tangent = [&](float arc_length) {
        const float angle = total_bend * arc_length / tassel_length;
        return axis_base_direction * cosf(angle) + bend_direction * sinf(angle);
    };
    auto axis_normal = [&](float arc_length) {
        const float angle = total_bend * arc_length / tassel_length;
        return bend_direction * cosf(angle) - axis_base_direction * sinf(angle);
    };
    // The axis narrows from the base of the tassel to the tip of the central spike, fastest through the branched zone where it gives up the branches' share of its load.
    auto axis_radius_at = [&](float arc_length) { return p.axis_tip_radius + (p.axis_radius - p.axis_tip_radius) * std::pow(1.f - arc_length / tassel_length, 1.5f); };

    GrassInflorescenceMesh mesh;

    constexpr int axis_segments = 16;
    std::vector<vec3> axis_nodes(axis_segments + 1);
    std::vector<float> axis_radii(axis_segments + 1);
    for (int node = 0; node <= axis_segments; node++) {
        const float arc_length = tassel_length * float(node) / float(axis_segments);
        axis_nodes.at(node) = axis_position(arc_length);
        axis_radii.at(node) = axis_radius_at(arc_length);
    }
    mesh.addTube(context_ptr, context_ptr->addTube(p.axis_radial_subdivisions, axis_nodes, axis_radii, std::vector<RGBcolor>(axis_nodes.size(), p.branch_color)));

    // ---- Spikelet placement ---- //

    // A spikelet's size, colors and anthers are handled in one place, whichever axis or branch bears it. Toward the end of its axis a spikelet is smaller, as the last of each row are.
    auto add_spikelet = [&](const vec3 &surface_point, const vec3 &spikelet_axis, const vec3 &outward, float taper, const vec3 &hang_bias) {
        const float scale = taper * clamp(1.f + p.spikelet_size_variation * context_ptr->randn(), 0.7f, 1.3f);
        const float length = p.spikelet_length * scale;
        const float width = p.spikelet_width * scale;
        const float thickness = p.spikelet_thickness * scale;

        const vec3 width_axis = normalize(cross(spikelet_axis, outward));
        const vec3 spikelet_center = surface_point + outward * (0.45f * thickness) + spikelet_axis * (0.5f * length);

        RGBcolor body_color = p.glume_color;
        RGBcolor tip_color = p.glume_tip_color;
        const float brightness = quantizedBrightness(context_ptr, p.glume_color_variation);
        body_color.scale(brightness);
        tip_color.scale(brightness);
        addMaizeSpikelet(context_ptr, spikelet_center, spikelet_axis, width_axis, length, width, thickness, p.spikelet_subdivisions, body_color, tip_color, mesh);

        if (context_ptr->randu() < p.anther_fraction) {
            // The three anthers of a floret leave between the glumes near the apex and hang under gravity, spreading a little from one another. An anther on a filament hangs almost plumb but its own weight is
            // not centered on the filament's attachment, so each anther is tilted a little from the filament.
            const vec3 floret_point = spikelet_center + spikelet_axis * (0.3f * length) + outward * (0.5f * thickness);
            for (int anther = 0; anther < 3; anther++) {
                const vec3 scatter = make_vec3(0.f, context_ptr->randu(-0.25f, 0.25f), context_ptr->randu(-0.25f, 0.25f));
                const vec3 hang_direction = normalize(gravity + hang_bias + scatter);
                const vec3 anther_axis = normalize(hang_direction + make_vec3(0.f, context_ptr->randu(-0.2f, 0.2f), context_ptr->randu(-0.2f, 0.2f)));
                RGBcolor anther_color = p.anther_color;
                anther_color.scale(quantizedBrightness(context_ptr, p.anther_color_variation));
                addGrassAnther(context_ptr, floret_point, hang_direction, anther_axis, p.filament_length * context_ptr->randu(0.7f, 1.3f), p.anther_length * context_ptr->randu(0.85f, 1.15f), p.anther_width, anther_color, mesh);
            }
        }
    };

    // ---- Central spike ---- //

    // The spikelet pairs of the central spike stand in many ranks. Anderson & Brown (1948, Annals of the Missouri Botanical Garden) relate the ranks to the rows of the ear: an 8-rowed plant has opposite pairs in
    // whorls turned a quarter turn from one another, which is what is built here, 8 ranks of spikelets. Ranks are not perfectly straight, so each pair is displaced from its place by a few degrees.
    constexpr int pairs_per_whorl = 2;
    constexpr float spike_pair_step = 0.5f * PI_F;
    const float spike_length = tassel_length - branched_length;
    const float whorl_spacing = 0.01f * float(2 * pairs_per_whorl) / p.spike_spikelet_density;
    const int whorl_count = std::max(1, int(std::round(spike_length / whorl_spacing)));
    const float spike_azimuth_offset = context_ptr->randu(0.f, 2.f * PI_F);
    const float spikelet_angle = deg2rad(p.spikelet_angle);
    for (int whorl = 0; whorl < whorl_count; whorl++) {
        // The spikelet base sits at the whorl, so the last whorl stops short of the tip by what the last spikelets span.
        const float fraction = (float(whorl) + 0.5f) / float(whorl_count);
        const float arc_length = std::min(branched_length + fraction * spike_length, tassel_length - 0.5f * p.spikelet_length);
        const float taper = fraction < 0.8f ? 1.f : 1.f - 0.45f * (fraction - 0.8f) / 0.2f;
        const vec3 center = axis_position(arc_length);
        const vec3 tangent = axis_tangent(arc_length);
        const vec3 normal = axis_normal(arc_length);
        const float radius = axis_radius_at(arc_length);
        // The spikelets of a pair sit side by side around the axis.
        const float pair_half_angle = 0.5f * p.spikelet_width / (radius + 0.5f * p.spikelet_thickness);
        for (int pair = 0; pair < pairs_per_whorl; pair++) {
            const float pair_azimuth = spike_azimuth_offset + spike_pair_step * float(whorl) + PI_F * float(pair) + deg2rad(context_ptr->randu(-12.f, 12.f));
            for (float side: {-1.f, 1.f}) {
                const float azimuth = pair_azimuth + side * pair_half_angle;
                const vec3 outward = normal * cosf(azimuth) + binormal * sinf(azimuth);
                const vec3 spikelet_axis = normalize(tangent * cosf(spikelet_angle) + outward * sinf(spikelet_angle));
                // The pedicellate spikelet of the pair stands a little above the sessile one.
                const float pedicel_lift = side > 0.f ? 0.4f * whorl_spacing : 0.f;
                add_spikelet(center + tangent * pedicel_lift + outward * radius, spikelet_axis, outward, taper, outward * 0.3f);
            }
        }
    }

    // ---- Branches ---- //

    // One branch of the tassel: bent in the plane holding the direction of its parent and its outward direction, carrying a pair of spikelets on alternate sides every 2/density along its fertile length.
    constexpr int branch_segments = 8;
    auto add_branch = [&](const vec3 &base, const vec3 &parent_tangent, const vec3 &outward, float length, float insertion_angle, float droop, float base_radius, float bare_fraction, std::vector<vec3> *nodes_out) {
        std::vector<vec3> nodes(branch_segments + 1);
        std::vector<vec3> tangents(branch_segments);
        std::vector<float> radii(branch_segments + 1);
        nodes.at(0) = base;
        for (int segment = 0; segment < branch_segments; segment++) {
            // Stiff near its base and arching toward its tip
            const float position = (float(segment) + 0.5f) / float(branch_segments);
            const float angle = insertion_angle + droop * std::pow(position, 1.5f);
            tangents.at(segment) = normalize(parent_tangent * cosf(angle) + outward * sinf(angle));
            nodes.at(segment + 1) = nodes.at(segment) + tangents.at(segment) * (length / float(branch_segments));
        }
        for (int node = 0; node <= branch_segments; node++) {
            radii.at(node) = base_radius * (1.f - 0.6f * float(node) / float(branch_segments));
        }
        mesh.addTube(context_ptr, context_ptr->addTube(p.branch_radial_subdivisions, nodes, radii, std::vector<RGBcolor>(nodes.size(), p.branch_color)));

        const float pair_spacing = 0.01f * 2.f / p.branch_spikelet_density;
        const float fertile_length = (1.f - bare_fraction) * length;
        const int pair_count = std::max(1, int(std::round(fertile_length / pair_spacing)));
        const vec3 plane_normal = normalize(cross(parent_tangent, outward));
        for (int pair = 0; pair < pair_count; pair++) {
            const float fraction = (float(pair) + 0.5f) / float(pair_count);
            const float arc_length = bare_fraction * length + fraction * fertile_length;
            const int segment = std::min(int(float(branch_segments) * arc_length / length), branch_segments - 1);
            const float local = float(branch_segments) * arc_length / length - float(segment);
            const vec3 point = nodes.at(segment) + (nodes.at(segment + 1) - nodes.at(segment)) * local;
            const vec3 tangent = tangents.at(segment);
            const float radius = radii.at(segment) + (radii.at(segment + 1) - radii.at(segment)) * local;
            // The upper side of the branch, toward the parent's direction
            const vec3 upper = normalize(cross(plane_normal, tangent) * ((cross(plane_normal, tangent) * parent_tangent) >= 0.f ? 1.f : -1.f));
            const float row_side = pair % 2 == 0 ? 1.f : -1.f;
            const float taper = fraction < 0.85f ? 1.f : 1.f - 0.4f * (fraction - 0.85f) / 0.15f;

            // A pair lies on one flank of the branch: the sessile spikelet low on the flank and the pedicellate one above it and further along.
            const float sessile_elevation = deg2rad(context_ptr->randu(-30.f, 0.f));
            const float pedicellate_elevation = deg2rad(context_ptr->randu(25.f, 55.f));
            for (int member = 0; member < 2; member++) {
                const float elevation = member == 0 ? sessile_elevation : pedicellate_elevation;
                const vec3 flank = normalize(plane_normal * (row_side * cosf(elevation)) + upper * sinf(elevation));
                const vec3 spikelet_axis = normalize(tangent * cosf(spikelet_angle) + flank * sinf(spikelet_angle));
                const vec3 surface_point = point + flank * radius + tangent * (member == 1 ? 0.25f * pair_spacing : 0.f);
                if (member == 1) {
                    // The pedicel of the raised spikelet
                    const vec3 pedicel_side = spikelet_axis * 0.0004f;
                    mesh.addIsolatedTriangle(context_ptr, point - pedicel_side, point + pedicel_side, surface_point, p.branch_color);
                }
                add_spikelet(surface_point, spikelet_axis, flank, taper, flank * 0.25f);
            }
        }
        if (nodes_out != nullptr) {
            *nodes_out = nodes;
        }
    };

    struct PrimaryBranch {
        std::vector<vec3> nodes;
        vec3 parent_tangent;
        vec3 outward;
        float length;
    };
    std::vector<PrimaryBranch> primary_branches(primary_branch_count);
    const float branch_azimuth_offset = context_ptr->randu(0.f, 2.f * PI_F);
    for (int b = 0; b < primary_branch_count; b++) {
        // Position 0 at the lowest branch and 1 at the uppermost. The branches go up the axis with a divergence near the golden angle, so they surround the axis without visible ranks.
        const float position = primary_branch_count > 1 ? float(b) / float(primary_branch_count - 1) : 0.f;
        const float jittered_position = clamp(position + context_ptr->randu(-0.25f, 0.25f) / float(primary_branch_count), 0.f, 1.f);
        const float arc_length = jittered_position * branched_length;

        const float length_profile = position < 0.3f ? 1.f : 1.f + (p.branch_length_tip_fraction - 1.f) * (position - 0.3f) / 0.7f;
        const float length = p.branch_length * size_factor * length_profile * clamp(1.f + p.branch_length_variation * context_ptr->randn(), 0.5f, 1.5f);
        const float insertion_angle = deg2rad(clamp(p.branch_angle_base + (p.branch_angle_tip - p.branch_angle_base) * position + context_ptr->randu(-5.f, 5.f), 0.f, 120.f));
        const float droop = deg2rad((p.branch_droop_base + (p.branch_droop_tip - p.branch_droop_base) * position) * context_ptr->randu(0.7f, 1.3f));

        const float azimuth = branch_azimuth_offset + deg2rad(137.5f) * float(b) + deg2rad(context_ptr->randu(-20.f, 20.f));
        PrimaryBranch &branch = primary_branches.at(b);
        branch.parent_tangent = axis_tangent(arc_length);
        branch.outward = axis_normal(arc_length) * cosf(azimuth) + binormal * sinf(azimuth);
        branch.length = length;
        const vec3 base = axis_position(arc_length) + branch.outward * (0.8f * axis_radius_at(arc_length));
        add_branch(base, branch.parent_tangent, branch.outward, length, insertion_angle, droop, p.branch_radius, p.branch_bare_fraction, &branch.nodes);
    }

    // ---- Secondary branches ---- //

    // Secondary branches are short and leave the lowest primary branches near their base, on one side and then the other.
    for (int s = 0; s < p.secondary_branch_count && primary_branch_count > 0; s++) {
        const PrimaryBranch &parent = primary_branches.at(s % std::max(1, primary_branch_count / 2));
        const float side = s % 2 == 0 ? 1.f : -1.f;
        const vec3 parent_direction = normalize(parent.nodes.at(1) - parent.nodes.at(0));
        const vec3 plane_normal = normalize(cross(parent.parent_tangent, parent.outward));
        const vec3 base = parent.nodes.at(0) + (parent.nodes.at(1) - parent.nodes.at(0)) * 0.6f;
        const float length = 0.45f * parent.length * context_ptr->randu(0.8f, 1.2f);
        add_branch(base, parent_direction, plane_normal * side, length, deg2rad(context_ptr->randu(20.f, 35.f)), deg2rad(context_ptr->randu(0.f, 15.f)), 0.65f * p.branch_radius, 0.1f, nullptr);
    }

    context_ptr->setPrimitiveData(mesh.UUIDs, "object_label", "fruit");

    const uint objID = context_ptr->addPolymeshObject(mesh.UUIDs);
    context_ptr->setPolymeshObjectTopology(objID, mesh.vertices, mesh.faces, mesh.UUIDs, {}, {}, helios::NORMAL_SOURCE_NONE);
    return objID;
}

uint MaizeTasselPrototype(helios::Context *context_ptr, uint subdivisions, const std::map<std::string, float> &build_parameters) {
    return buildMaizeTassel(context_ptr, MaizeTasselParameters::fromBuildParameters(build_parameters));
}

// ---- Rice panicle ---- //

RicePanicleParameters RicePanicleParameters::erect() {
    RicePanicleParameters parameters;
    parameters.length = 0.19f;
    parameters.rachis_droop = 22.f;
    parameters.primary_branch_count = 13;
    parameters.branch_length_base = 0.085f;
    parameters.branch_length_tip = 0.04f;
    parameters.branch_angle_base = 14.f;
    parameters.branch_angle_tip = 8.f;
    parameters.branch_hang = 0.1f;
    parameters.secondary_branches_per_primary = 2.5f;
    parameters.secondary_branch_length = 0.016f;
    parameters.spikelet_spacing = 0.0052f;
    return parameters;
}

RicePanicleParameters RicePanicleParameters::lax() {
    RicePanicleParameters parameters;
    parameters.length = 0.30f;
    parameters.rachis_droop = 125.f;
    parameters.primary_branch_count = 10;
    parameters.branch_length_base = 0.15f;
    parameters.branch_length_tip = 0.06f;
    parameters.branch_angle_base = 32.f;
    parameters.branch_angle_tip = 16.f;
    parameters.branch_hang = 0.9f;
    parameters.secondary_branches_per_primary = 2.f;
    parameters.secondary_branch_length = 0.028f;
    parameters.spikelet_spacing = 0.0085f;
    return parameters;
}

static const std::vector<OrganFloatKey<RicePanicleParameters>> rice_panicle_float_keys = {
        {"panicle_length", &RicePanicleParameters::length, 0.05f, 0.6f, "rice panicle length in meters"},
        {"panicle_length_variation", &RicePanicleParameters::length_variation, 0.f, 0.3f, "coefficient of variation of rice panicle length"},
        {"rachis_droop", &RicePanicleParameters::rachis_droop, 0.f, 180.f, "angle through which the rachis of a ripe rice panicle turns from base to tip in degrees"},
        {"branch_count_variation", &RicePanicleParameters::primary_branch_count_variation, 0.f, 0.5f, "coefficient of variation of the number of rice panicle primary branches"},
        {"branch_length_base", &RicePanicleParameters::branch_length_base, 0.01f, 0.4f, "length of the lowest rice panicle primary branches in meters"},
        {"branch_length_tip", &RicePanicleParameters::branch_length_tip, 0.005f, 0.4f, "length of the uppermost rice panicle primary branch in meters"},
        {"branch_length_variation", &RicePanicleParameters::branch_length_variation, 0.f, 0.5f, "coefficient of variation of rice panicle primary branch length"},
        {"branch_angle_base", &RicePanicleParameters::branch_angle_base, 0.f, 90.f, "insertion angle of the lowest rice panicle primary branch in degrees from the rachis"},
        {"branch_angle_tip", &RicePanicleParameters::branch_angle_tip, 0.f, 90.f, "insertion angle of the uppermost rice panicle primary branch in degrees from the rachis"},
        {"branch_hang", &RicePanicleParameters::branch_hang, 0.f, 1.f, "how far a primary branch of a ripe rice panicle turns toward hanging, from 0 to 1"},
        {"branch_bare_fraction", &RicePanicleParameters::branch_bare_fraction, 0.f, 0.9f, "fraction of each rice panicle primary branch that bears nothing"},
        {"secondary_branches_per_primary", &RicePanicleParameters::secondary_branches_per_primary, 0.f, 10.f, "mean number of secondary branches on the longest rice panicle primary branches"},
        {"secondary_zone_fraction", &RicePanicleParameters::secondary_zone_fraction, 0.05f, 1.f, "fraction of a rice panicle primary branch over which its secondary branches arise"},
        {"secondary_branch_length", &RicePanicleParameters::secondary_branch_length, 0.003f, 0.1f, "length of a rice panicle secondary branch in meters"},
        {"spikelet_spacing", &RicePanicleParameters::spikelet_spacing, 0.002f, 0.03f, "distance along a rice panicle primary branch between successive spikelets in meters"},
        {"spikelet_length", &RicePanicleParameters::spikelet_length, 0.004f, 0.015f, "rice spikelet length in meters"},
        {"spikelet_width", &RicePanicleParameters::spikelet_width, 0.001f, 0.006f, "rice spikelet width in meters"},
        {"spikelet_thickness", &RicePanicleParameters::spikelet_thickness, 0.001f, 0.005f, "rice spikelet thickness in meters"},
        {"spikelet_size_variation", &RicePanicleParameters::spikelet_size_variation, 0.f, 0.3f, "coefficient of variation of rice spikelet size"},
        {"spikelet_angle", &RicePanicleParameters::spikelet_angle, 0.f, 60.f, "angle of a rice spikelet from the branch bearing it in degrees"},
        {"pedicel_length", &RicePanicleParameters::pedicel_length, 0.f, 0.015f, "length of a rice pedicel in meters"},
        {"ripeness", &RicePanicleParameters::ripeness, 0.f, 1.f, "ripeness of the hulls of a rice panicle, from 0 (green) to 1 (fully ripe)"},
        {"hull_color_variation", &RicePanicleParameters::hull_color_variation, 0.f, 0.5f, "coefficient of variation of rice hull brightness"},
        {"anther_fraction", &RicePanicleParameters::anther_fraction, 0.f, 1.f, "fraction of rice spikelets open at anthesis"},
        {"anther_length", &RicePanicleParameters::anther_length, 0.0005f, 0.006f, "rice anther length in meters"},
        {"anther_width", &RicePanicleParameters::anther_width, 0.0002f, 0.002f, "rice anther width in meters"},
        {"filament_length", &RicePanicleParameters::filament_length, 0.f, 0.015f, "rice filament length in meters"},
        {"anther_color_variation", &RicePanicleParameters::anther_color_variation, 0.f, 0.5f, "coefficient of variation of rice anther brightness"},
};

static const std::vector<OrganIntegerKey<RicePanicleParameters>> rice_panicle_integer_keys = {
        {"branch_count", &RicePanicleParameters::primary_branch_count, 1, 40, "mean number of rice panicle primary branches"},
        {"spikelets_per_secondary", &RicePanicleParameters::spikelets_per_secondary, 1, 12, "number of spikelets on a rice panicle secondary branch"},
};

static const std::vector<OrganColorKey<RicePanicleParameters>> rice_panicle_color_keys = {
        {"hull_green_color_r", &RicePanicleParameters::hull_green_color, &helios::RGBcolor::r, "red component of the hull color of an unripe rice spikelet"},
        {"hull_green_color_g", &RicePanicleParameters::hull_green_color, &helios::RGBcolor::g, "green component of the hull color of an unripe rice spikelet"},
        {"hull_green_color_b", &RicePanicleParameters::hull_green_color, &helios::RGBcolor::b, "blue component of the hull color of an unripe rice spikelet"},
        {"hull_ripe_color_r", &RicePanicleParameters::hull_ripe_color, &helios::RGBcolor::r, "red component of the hull color of a ripe rice spikelet"},
        {"hull_ripe_color_g", &RicePanicleParameters::hull_ripe_color, &helios::RGBcolor::g, "green component of the hull color of a ripe rice spikelet"},
        {"hull_ripe_color_b", &RicePanicleParameters::hull_ripe_color, &helios::RGBcolor::b, "blue component of the hull color of a ripe rice spikelet"},
        {"anther_color_r", &RicePanicleParameters::anther_color, &helios::RGBcolor::r, "red component of the rice anther color"},
        {"anther_color_g", &RicePanicleParameters::anther_color, &helios::RGBcolor::g, "green component of the rice anther color"},
        {"anther_color_b", &RicePanicleParameters::anther_color, &helios::RGBcolor::b, "blue component of the rice anther color"},
};

static const OrganKeyTables<RicePanicleParameters> rice_panicle_key_tables{rice_panicle_float_keys, rice_panicle_integer_keys, rice_panicle_color_keys};

// The two keys that do not map onto a single field
static constexpr BuildParameterDeclaration rice_panicle_type{"panicle_type", 0.f, 1.f, false, "rice panicle type from 0 (erect) through 0.5 (the default) to 1 (lax)"};
static constexpr BuildParameterDeclaration rice_spikelet_subdivisions{"spikelet_subdivisions", 3.f, 12.f, true, "number of facets around a rice spikelet"};

RicePanicleParameters RicePanicleParameters::fromBuildParameters(const std::map<std::string, float> &build_parameters) {

    // The preset is applied first, so that individual parameters given alongside it override it
    RicePanicleParameters parameters;
    if (build_parameters.find(rice_panicle_type.name) != build_parameters.end()) {
        const float panicle_type = getBuildParameterValue(build_parameters, rice_panicle_type, 0.5f);
        if (panicle_type <= 0.5f) {
            parameters = blendOrganParameters(rice_panicle_key_tables, erect(), RicePanicleParameters(), 2.f * panicle_type);
        } else {
            parameters = blendOrganParameters(rice_panicle_key_tables, RicePanicleParameters(), lax(), 2.f * panicle_type - 1.f);
        }
    }

    applyOrganBuildParameters(rice_panicle_key_tables, build_parameters, parameters);
    parameters.spikelet_subdivisions = uint(getBuildParameterIntegerValue(build_parameters, rice_spikelet_subdivisions, int(parameters.spikelet_subdivisions)));

    return parameters;
}

std::vector<BuildParameterDeclaration> RicePanicleParameters::buildParameterDeclarations() {
    std::vector<BuildParameterDeclaration> declarations = {rice_panicle_type, rice_spikelet_subdivisions};
    appendOrganBuildParameterDeclarations(rice_panicle_key_tables, declarations);
    return declarations;
}

// Mesh of one rice spikelet: a closed spindle with a pole at each end and three staggered rings of vertices, broadest just below its middle, plus the two small sterile lemmas at its base. The lemma covers one side
// of the spikelet and the slightly narrower, darker palea the other. Its long axis is spikelet_axis; width and thickness lie along width_axis and the third, perpendicular axis.
static void addRiceSpikelet(helios::Context *context_ptr, const vec3 &center, const vec3 &spikelet_axis, const vec3 &width_axis, float length, float width, float thickness, uint facets, const RGBcolor &color, GrassInflorescenceMesh &mesh) {
    const vec3 thickness_axis = cross(spikelet_axis, width_axis);
    const float half_length = 0.5f * length;
    constexpr int ring_count = 3;
    constexpr float ring_height[ring_count] = {-0.80f, -0.10f, 0.66f};
    constexpr float ring_profile[ring_count] = {0.70f, 1.f, 0.80f};

    const int base_pole = mesh.addVertex(center - spikelet_axis * half_length);
    const int apex_pole = mesh.addVertex(center + spikelet_axis * half_length);
    std::vector<int> rings[ring_count];
    for (int ring = 0; ring < ring_count; ring++) {
        rings[ring].resize(facets);
        for (uint facet = 0; facet < facets; facet++) {
            const float angle = 2.f * PI_F * (float(facet) + 0.5f * float(ring % 2)) / float(facets);
            rings[ring].at(facet) = mesh.addVertex(center + spikelet_axis * (ring_height[ring] * half_length) + width_axis * (0.5f * width * ring_profile[ring] * cosf(angle)) + thickness_axis * (0.5f * thickness * ring_profile[ring] * sinf(angle)));
        }
    }

    RGBcolor lemma_color = color;
    lemma_color.scale(1.05f);
    RGBcolor palea_color = color;
    palea_color.scale(0.88f);
    RGBcolor apex_color = color;
    apex_color.scale(0.86f);
    for (uint facet = 0; facet < facets; facet++) {
        const uint next = (facet + 1) % facets;
        const RGBcolor &body_color = facet < (facets + 1) / 2 ? lemma_color : palea_color;
        mesh.addTriangle(context_ptr, base_pole, rings[0].at(next), rings[0].at(facet), body_color);
        // Rings 0 and 2 are aligned with each other and ring 1 is staggered half a facet from them
        mesh.addTriangle(context_ptr, rings[0].at(facet), rings[0].at(next), rings[1].at(facet), body_color);
        mesh.addTriangle(context_ptr, rings[1].at(facet), rings[0].at(next), rings[1].at(next), body_color);
        mesh.addTriangle(context_ptr, rings[1].at(facet), rings[2].at(next), rings[2].at(facet), body_color);
        mesh.addTriangle(context_ptr, rings[1].at(facet), rings[1].at(next), rings[2].at(next), body_color);
        mesh.addTriangle(context_ptr, apex_pole, rings[2].at(facet), rings[2].at(next), apex_color);
    }

    // The sterile lemmas are two pale scales about a quarter of the spikelet's length, one to each side of its base.
    RGBcolor sterile_lemma_color = color;
    sterile_lemma_color.scale(1.2f);
    const vec3 base = center - spikelet_axis * half_length;
    for (float side: {-1.f, 1.f}) {
        const vec3 outer = width_axis * (side * 0.28f * width);
        mesh.addIsolatedTriangle(context_ptr, base + outer * 0.2f - thickness_axis * (0.12f * thickness), base + outer * 0.2f + thickness_axis * (0.12f * thickness), base + outer + spikelet_axis * (0.25f * length), sterile_lemma_color);
    }
}

uint buildRicePanicle(helios::Context *context_ptr, const RicePanicleParameters &parameters, RicePanicleStage stage) {

    const RicePanicleParameters &p = parameters;
    if (p.length <= 0.f || p.spikelet_length <= 0.f || p.spikelet_width <= 0.f || p.spikelet_thickness <= 0.f || p.rachis_radius <= 0.f || p.rachis_tip_radius <= 0.f || p.branch_radius <= 0.f) {
        helios_runtime_error("ERROR (buildRicePanicle): Panicle length, rachis and branch radii, and spikelet dimensions must all be positive.");
    } else if (p.primary_branch_count < 1) {
        helios_runtime_error("ERROR (buildRicePanicle): primary_branch_count must be at least 1.");
    } else if (p.spikelet_spacing <= 0.f) {
        helios_runtime_error("ERROR (buildRicePanicle): spikelet_spacing must be positive.");
    } else if (p.branch_length_base <= 0.f || p.branch_length_tip <= 0.f) {
        helios_runtime_error("ERROR (buildRicePanicle): Primary branch lengths must be positive.");
    } else if (p.branch_bare_fraction < 0.f || p.branch_bare_fraction >= 1.f) {
        helios_runtime_error("ERROR (buildRicePanicle): branch_bare_fraction must be in the range [0,1), but " + std::to_string(p.branch_bare_fraction) + " was given.");
    } else if (p.secondary_branches_per_primary < 0.f || p.secondary_branch_length <= 0.f || p.spikelets_per_secondary < 1) {
        helios_runtime_error("ERROR (buildRicePanicle): secondary_branches_per_primary cannot be negative, secondary_branch_length must be positive, and spikelets_per_secondary must be at least 1.");
    } else if (p.secondary_zone_fraction <= 0.f || p.secondary_zone_fraction > 1.f) {
        helios_runtime_error("ERROR (buildRicePanicle): secondary_zone_fraction must be greater than 0 and at most 1, but " + std::to_string(p.secondary_zone_fraction) + " was given.");
    } else if (p.branch_hang < 0.f || p.branch_hang > 1.f || p.ripeness < 0.f || p.ripeness > 1.f || p.anther_fraction < 0.f || p.anther_fraction > 1.f) {
        helios_runtime_error("ERROR (buildRicePanicle): branch_hang, ripeness and anther_fraction must each be in the range [0,1].");
    } else if (p.anther_fraction > 0.f && (p.anther_length <= 0.f || p.anther_width <= 0.f)) {
        helios_runtime_error("ERROR (buildRicePanicle): anther_length and anther_width must be positive when there are anthers.");
    } else if (p.filament_length < 0.f || p.pedicel_length < 0.f) {
        helios_runtime_error("ERROR (buildRicePanicle): filament_length and pedicel_length cannot be negative.");
    } else if (p.spikelet_subdivisions < 3 || p.branch_radial_subdivisions < 3 || p.rachis_radial_subdivisions < 3) {
        helios_runtime_error("ERROR (buildRicePanicle): spikelet_subdivisions, branch_radial_subdivisions and rachis_radial_subdivisions must each be at least 3.");
    }

    // A panicle comes out of the flag leaf sheath upright with its branches held against the rachis. They spread at anthesis, and only the weight of the filling grain bends the rachis over and pulls the branches
    // down. The fractions of the ripe form at the two earlier stages are read from photographs.
    float droop_fraction = 1.f;
    float hang_fraction = 1.f;
    float spread_fraction = 1.f;
    if (stage == RicePanicleStage::heading) {
        droop_fraction = 0.1f;
        hang_fraction = 0.1f;
        spread_fraction = 0.35f;
    } else if (stage == RicePanicleStage::anthesis) {
        droop_fraction = 0.3f;
        hang_fraction = 0.25f;
        spread_fraction = 0.75f;
    }

    const float size_factor = clamp(1.f + p.length_variation * context_ptr->randn(), 0.7f, 1.3f);
    const float panicle_length = p.length * size_factor;
    const float rachis_bend = deg2rad(p.rachis_droop * droop_fraction);
    const float branch_hang = p.branch_hang * hang_fraction;
    const vec3 gravity = make_vec3(-1, 0, 0);
    const vec3 binormal = make_vec3(0, 1, 0);

    // ---- Rachis ---- //

    // The rachis lies in the xz-plane and bends from +x toward -z, more strongly toward its tip, where it has the least to stiffen it and the most lever arm to the branches below.
    constexpr int rachis_segments = 20;
    constexpr float rachis_bend_exponent = 1.4f;
    auto rachis_tangent = [&](float arc_length) {
        const float angle = rachis_bend * std::pow(clamp(arc_length / panicle_length, 0.f, 1.f), rachis_bend_exponent);
        return make_vec3(cosf(angle), 0.f, -sinf(angle));
    };
    auto rachis_normal = [&](float arc_length) {
        const float angle = rachis_bend * std::pow(clamp(arc_length / panicle_length, 0.f, 1.f), rachis_bend_exponent);
        return make_vec3(sinf(angle), 0.f, cosf(angle));
    };
    auto rachis_radius_at = [&](float arc_length) { return p.rachis_tip_radius + (p.rachis_radius - p.rachis_tip_radius) * (1.f - arc_length / panicle_length); };

    std::vector<vec3> rachis_nodes(rachis_segments + 1);
    std::vector<float> rachis_radii(rachis_segments + 1);
    rachis_nodes.at(0) = nullorigin;
    rachis_radii.at(0) = p.rachis_radius;
    for (int node = 1; node <= rachis_segments; node++) {
        const float segment_length = panicle_length / float(rachis_segments);
        rachis_nodes.at(node) = rachis_nodes.at(node - 1) + rachis_tangent((float(node) - 0.5f) * segment_length) * segment_length;
        rachis_radii.at(node) = rachis_radius_at(float(node) * segment_length);
    }
    auto rachis_position = [&](float arc_length) {
        const float position = clamp(arc_length / panicle_length, 0.f, 1.f) * float(rachis_segments);
        const int segment = std::min(int(position), rachis_segments - 1);
        return rachis_nodes.at(segment) + (rachis_nodes.at(segment + 1) - rachis_nodes.at(segment)) * (position - float(segment));
    };

    GrassInflorescenceMesh mesh;
    mesh.addTube(context_ptr, context_ptr->addTube(p.rachis_radial_subdivisions, rachis_nodes, rachis_radii, std::vector<RGBcolor>(rachis_nodes.size(), p.branch_color)));

    // ---- Spikelet placement ---- //

    // Colors are drawn from a short list of steps rather than a continuous range, since every distinct color takes its own material (see quantizedBrightness()).
    auto hull_color_at = [&](float height_on_panicle) {
        float ripe_weight = 0.f;
        if (stage == RicePanicleStage::ripening) {
            constexpr float ripeness_step = 0.2f;
            // The top of a panicle ripens first, so the base lags the ripeness of the panicle as a whole until the panicle is fully ripe.
            const float lag = (1.f - height_on_panicle) * (1.f - p.ripeness);
            ripe_weight = std::round(clamp(p.ripeness - lag + context_ptr->randu(-0.1f, 0.1f), 0.f, 1.f) / ripeness_step) * ripeness_step;
        }
        RGBcolor color = make_RGBcolor(p.hull_green_color.r + (p.hull_ripe_color.r - p.hull_green_color.r) * ripe_weight, p.hull_green_color.g + (p.hull_ripe_color.g - p.hull_green_color.g) * ripe_weight,
                                       p.hull_green_color.b + (p.hull_ripe_color.b - p.hull_green_color.b) * ripe_weight);
        color.scale(quantizedBrightness(context_ptr, p.hull_color_variation));
        return color;
    };

    auto add_spikelet = [&](const vec3 &attachment, const vec3 &spikelet_axis, float height_on_panicle) {
        const float scale = clamp(1.f + p.spikelet_size_variation * context_ptr->randn(), 0.8f, 1.2f);
        const float length = p.spikelet_length * scale;
        const vec3 hull_base = attachment + spikelet_axis * p.pedicel_length;
        const vec3 center = hull_base + spikelet_axis * (0.5f * length);
        const vec3 reference = perpendicularTo(spikelet_axis);
        const float twist = context_ptr->randu(0.f, 2.f * PI_F);
        const vec3 width_axis = normalize(reference * cosf(twist) + cross(spikelet_axis, reference) * sinf(twist));

        if (p.pedicel_length > 0.f) {
            constexpr float pedicel_width = 0.0005f;
            mesh.addIsolatedTriangle(context_ptr, attachment - width_axis * (0.5f * pedicel_width), attachment + width_axis * (0.5f * pedicel_width), hull_base, p.branch_color);
        }
        addRiceSpikelet(context_ptr, center, spikelet_axis, width_axis, length, p.spikelet_width * scale, p.spikelet_thickness * scale, p.spikelet_subdivisions, hull_color_at(height_on_panicle), mesh);

        if (stage == RicePanicleStage::anthesis && context_ptr->randu() < p.anther_fraction) {
            // Six anthers leave the open floret near its apex and hang on filaments, spreading a little from one another.
            const vec3 floret_point = center + spikelet_axis * (0.25f * length);
            for (int anther = 0; anther < 6; anther++) {
                const vec3 scatter = make_vec3(0.f, context_ptr->randu(-0.35f, 0.35f), context_ptr->randu(-0.35f, 0.35f));
                const vec3 hang_direction = normalize(gravity + scatter);
                RGBcolor anther_color = p.anther_color;
                anther_color.scale(quantizedBrightness(context_ptr, p.anther_color_variation));
                addGrassAnther(context_ptr, floret_point, hang_direction, hang_direction, p.filament_length * context_ptr->randu(0.7f, 1.3f), p.anther_length * context_ptr->randu(0.9f, 1.1f), p.anther_width, anther_color, mesh);
            }
        }
    };

    // ---- Branches ---- //

    // One branch: a curve that starts out along initial_direction and turns toward hanging along its length.
    struct RiceBranchCurve {
        std::vector<vec3> nodes;
        std::vector<vec3> tangents;
        float length;
    };
    auto add_branch_curve = [&](const vec3 &base, const vec3 &initial_direction, float length, float base_radius, float hang, int segments) {
        RiceBranchCurve curve;
        curve.length = length;
        curve.nodes.resize(segments + 1);
        curve.tangents.resize(segments);
        std::vector<float> radii(segments + 1);
        curve.nodes.at(0) = base;
        for (int segment = 0; segment < segments; segment++) {
            const float position = (float(segment) + 0.5f) / float(segments);
            const float weight = hang * std::pow(position, 0.8f);
            curve.tangents.at(segment) = normalize(initial_direction * (1.f - weight) + gravity * weight);
            curve.nodes.at(segment + 1) = curve.nodes.at(segment) + curve.tangents.at(segment) * (length / float(segments));
        }
        for (int node = 0; node <= segments; node++) {
            radii.at(node) = base_radius * (1.f - 0.5f * float(node) / float(segments));
        }
        mesh.addTube(context_ptr, context_ptr->addTube(p.branch_radial_subdivisions, curve.nodes, radii, std::vector<RGBcolor>(curve.nodes.size(), p.branch_color)));
        return curve;
    };
    auto point_on_curve = [](const RiceBranchCurve &curve, float arc_length, vec3 &point, vec3 &tangent) {
        const int segments = int(curve.tangents.size());
        const float position = clamp(arc_length / curve.length, 0.f, 1.f) * float(segments);
        const int segment = std::min(int(position), segments - 1);
        point = curve.nodes.at(segment) + (curve.nodes.at(segment + 1) - curve.nodes.at(segment)) * (position - float(segment));
        tangent = curve.tangents.at(segment);
    };
    // Spikelets from one arc length to another on a branch, alternating between the two sides, with the last at the very tip pointing along the branch.
    auto add_branch_spikelets = [&](const RiceBranchCurve &curve, float first_arc, float last_arc, int count, const vec3 &side_axis, float height_on_panicle) {
        const float spikelet_angle = deg2rad(p.spikelet_angle);
        for (int spikelet = 0; spikelet < count; spikelet++) {
            const bool is_terminal = spikelet == count - 1;
            const float fraction = count > 1 ? float(spikelet) / float(count - 1) : 1.f;
            vec3 point, tangent;
            point_on_curve(curve, first_arc + (last_arc - first_arc) * fraction, point, tangent);
            const float side = spikelet % 2 == 0 ? 1.f : -1.f;
            const float jitter = deg2rad(context_ptr->randu(-6.f, 6.f));
            const vec3 lateral = normalize(side_axis - tangent * (side_axis * tangent)) * side;
            const vec3 spikelet_axis = is_terminal ? tangent : normalize(tangent * cosf(spikelet_angle + jitter) + lateral * sinf(spikelet_angle + jitter));
            add_spikelet(point, spikelet_axis, height_on_panicle);
        }
    };

    const int primary_branch_count = std::max(1, int(std::round(float(p.primary_branch_count) * (1.f + p.primary_branch_count_variation * context_ptr->randn()))));
    const float azimuth_offset = context_ptr->randu(0.f, 2.f * PI_F);
    for (int b = 0; b < primary_branch_count; b++) {
        // Position 0 at the lowest branch and 1 at the uppermost, which ends the rachis. The lowest branches come off close together at the panicle base, and the rest are spaced evenly up the rachis.
        const float position = primary_branch_count > 1 ? float(b) / float(primary_branch_count - 1) : 1.f;
        const float crowded_position = std::pow(position, 1.25f);
        const float jittered_position = b + 1 == primary_branch_count ? 1.f : clamp(crowded_position + context_ptr->randu(-0.2f, 0.2f) / float(primary_branch_count), 0.f, 1.f);
        const float arc_length = jittered_position * panicle_length;

        const float length = size_factor * (p.branch_length_base + (p.branch_length_tip - p.branch_length_base) * position) * clamp(1.f + p.branch_length_variation * context_ptr->randn(), 0.6f, 1.4f);
        const float insertion_angle = deg2rad(clamp((p.branch_angle_base + (p.branch_angle_tip - p.branch_angle_base) * position) * spread_fraction + context_ptr->randu(-4.f, 4.f), 0.f, 90.f));
        const float azimuth = azimuth_offset + deg2rad(137.5f) * float(b) + deg2rad(context_ptr->randu(-15.f, 15.f));

        const vec3 tangent = rachis_tangent(arc_length);
        const vec3 outward = rachis_normal(arc_length) * cosf(azimuth) + binormal * sinf(azimuth);
        const vec3 initial_direction = normalize(tangent * cosf(insertion_angle) + outward * sinf(insertion_angle));
        const vec3 base = rachis_position(arc_length) + outward * (0.7f * rachis_radius_at(arc_length));
        const float hang = branch_hang * context_ptr->randu(0.8f, 1.2f);
        const RiceBranchCurve primary = add_branch_curve(base, initial_direction, length, p.branch_radius, clamp(hang, 0.f, 1.f), 8);

        const vec3 branch_side = normalize(cross(initial_direction, outward));

        // A primary branch carries secondary branches on its lower part, and spikelets directly above them up to its tip. The bare part of the branch comes first.
        const float bare_length = p.branch_bare_fraction * length;
        const float zone_end = std::max(bare_length, p.secondary_zone_fraction * length);
        const int secondary_count = int(std::round(p.secondary_branches_per_primary * length / (size_factor * p.branch_length_base) * context_ptr->randu(0.8f, 1.2f)));
        for (int s = 0; s < secondary_count; s++) {
            const float arc = bare_length + (zone_end - bare_length) * (float(s) + 0.5f) / float(secondary_count);
            vec3 point, primary_tangent;
            point_on_curve(primary, arc, point, primary_tangent);
            const float side = s % 2 == 0 ? 1.f : -1.f;
            const vec3 lateral = normalize(branch_side - primary_tangent * (branch_side * primary_tangent)) * side;
            const float secondary_angle = deg2rad(context_ptr->randu(14.f, 28.f) * spread_fraction);
            const vec3 secondary_direction = normalize(primary_tangent * cosf(secondary_angle) + lateral * sinf(secondary_angle));
            const RiceBranchCurve secondary = add_branch_curve(point, secondary_direction, p.secondary_branch_length * size_factor * context_ptr->randu(0.8f, 1.2f), 0.6f * p.branch_radius, clamp(hang, 0.f, 1.f), 3);
            add_branch_spikelets(secondary, 0.15f * secondary.length, secondary.length, p.spikelets_per_secondary, cross(secondary_direction, lateral), jittered_position);
        }

        const float direct_start = secondary_count > 0 ? zone_end : bare_length;
        const int direct_count = std::max(1, int(std::round((length - direct_start) / p.spikelet_spacing)) + 1);
        add_branch_spikelets(primary, direct_start, length, direct_count, branch_side, jittered_position);
    }

    context_ptr->setPrimitiveData(mesh.UUIDs, "object_label", "fruit");

    const uint objID = context_ptr->addPolymeshObject(mesh.UUIDs);
    context_ptr->setPolymeshObjectTopology(objID, mesh.vertices, mesh.faces, mesh.UUIDs, {}, {}, helios::NORMAL_SOURCE_NONE);
    return objID;
}

uint RicePaniclePrototype(helios::Context *context_ptr, uint subdivisions, const std::map<std::string, float> &build_parameters) {
    return buildRicePanicle(context_ptr, RicePanicleParameters::fromBuildParameters(build_parameters), RicePanicleStage::ripening);
}

uint RiceFloweringPaniclePrototype(helios::Context *context_ptr, uint subdivisions, bool flower_is_open, const std::map<std::string, float> &build_parameters) {
    return buildRicePanicle(context_ptr, RicePanicleParameters::fromBuildParameters(build_parameters), flower_is_open ? RicePanicleStage::anthesis : RicePanicleStage::heading);
}

int sorghumTillerCount(const std::map<std::string, float> &build_parameters) {
    return getBuildParameterIntegerValue(build_parameters, sorghum_tiller_count, 0);
}

void SorghumPhytomerCreationFunction(std::shared_ptr<Phytomer> phytomer, uint shoot_node_index, uint parent_shoot_node_index, uint shoot_max_nodes, float plant_age) {

    Shoot *shoot = phytomer->parent_shoot_ptr;
    const PlantArchitecture *plantarchitecture = shoot->plantarchitecture_ptr;
    if (phytomer->rank == 0) {
        // Tillers grow from the axils of the lowest main-stem leaves, and are added in the order of the hierarchy of tiller emergence, fertility and grain number T3 > T4 > T2 > T1 > T5 > T6 (Lafarge,
        // Broad & Hammer 2002, Annals of Botany 90:87). Fertile tillers of field hybrids are likewise mostly T2-T4 (Kim et al. 2010, Annals of Botany 106:57). The bud in every other axil is killed.
        constexpr std::array<uint, 6> tiller_leaf_numbers = {3, 4, 2, 1, 5, 6};
        const int tiller_count = sorghumTillerCount(plantarchitecture->getPlantBuildParameters(phytomer->plantID));
        const auto tillering_end = tiller_leaf_numbers.begin() + tiller_count;
        if (std::find(tiller_leaf_numbers.begin(), tillering_end, shoot_node_index + 1) == tillering_end) {
            phytomer->setVegetativeBudState(BUD_DEAD);
        }
    } else if (shoot_node_index == 0) {
        // The final leaf number of a tiller falls by one for each main-stem leaf below its own, from about 15 on tiller 1 to 10 on tiller 6 of a main stem of about 16 leaves, which brings the final
        // leaves of every tiller out together (Lafarge et al. 2002). Set on the tiller's own shoot parameters, so that its panicle forms at that node.
        const std::shared_ptr<Shoot> &main_stem = plantarchitecture->getPlantShoot(phytomer->plantID, shoot->parent_shoot_ID);
        const int tiller_max_nodes = std::max(1, main_stem->shoot_parameters.max_nodes.val() - int(parent_shoot_node_index + 1));
        shoot->shoot_parameters.max_nodes = tiller_max_nodes;
        phytomer->shoot_index.z = tiller_max_nodes;
        shoot_max_nodes = uint(tiller_max_nodes);
    }

    // Leaf size and internode length are scaled separately along the shoot. A single ramp cannot serve both: the lowest leaves of a sorghum plant are already close to full length while the internodes
    // carrying them are the shortest on the plant, so one factor either stunts the bottom leaves or spreads the base of the stem out too far.
    //
    // Blade length rises from the base, peaks several ranks below the top, and then falls away over the last few leaves. The rank of the largest leaf follows xs = 4.64 + 0.46*TLN for a total leaf number
    // below 20.5 (Demarco, van Oosterom, Kholova & Hammer 2026, Annals of Botany 137(4):920), which places it three to four ranks below the flag leaf on a plant of this size and agrees with the profiles
    // of Lafarge & Hammer (2002, Field Crops Research 77:137). Without the decline every leaf from the fourth node upward came out at the same maximum size, leaving the flag leaf fractionally the largest
    // blade on the plant -- the opposite of the real canopy, where it is conspicuously the smallest.
    float leaf_scale = fmin(1.f, 0.82f + 0.18f * float(shoot_node_index) / 3.f);
    if (shoot_max_nodes > 0) {
        const float largest_leaf_rank = 4.64f + 0.46f * float(shoot_max_nodes);
        const float ranks_above_largest = float(shoot_node_index + 1) - largest_leaf_rank;
        if (ranks_above_largest > 0.f) {
            // Linear in blade length, so leaf area -- which goes as roughly its square -- falls off faster, leaving the flag leaf near 40% of the largest blade's area.
            const float ranks_to_flag = fmax(1.f, float(shoot_max_nodes) - largest_leaf_rank);
            leaf_scale *= fmax(0.80f, 1.f - 0.20f * ranks_above_largest / ranks_to_flag);
        }
    }

    // Applied relative to the size the blade is currently built at, rather than as an absolute target. leaf_size_max holds that size, and current_leaf_scale_factor -- how far the leaf has expanded toward
    // it -- is left alone, because both setters divide it by whatever factor they apply and a reduced fraction would apply the shrink a second time.
    if (!phytomer->leaf_size_max.empty() && !phytomer->leaf_size_max.front().empty()) {
        const float leaf_size_target = leaf_scale * phytomer->phytomer_parameters.leaf.prototype_scale.val();
        const float leaf_size_current = phytomer->leaf_size_max.front().front();
        if (leaf_size_current > 0.f && std::fabs(leaf_size_target - leaf_size_current) > 1e-5f) {
            phytomer->scaleLeafPrototypeScale(leaf_size_target / leaf_size_current);
        }
    }

    // The lowest internodes do not elongate. They form a crown at the soil surface from which the lowest leaves and the tillers emerge. In sweet sorghum, internodes 3-6 lack an intercalary meristem and
    // stay shorter than 1 cm, internodes 7-8 may or may not elongate, and those from 9 upward elongate (Nakamura & Goto 1996, Japanese Journal of Crop Science 65:324). The shorter-season grain types
    // modelled here elongate few internodes before floral initiation, so the crown is taken as the first six, which also bear all six tiller positions, with the next two transitional.
    constexpr uint crown_internodes = 6;
    if (shoot_node_index < crown_internodes) {
        phytomer->setInternodeMaxLength(0.008f);
    } else {
        // Above the crown, internodes lengthen with height rather than shortening, so the upper leaves are not bunched together at the apex.
        const float internode_scale = fmin(1.f, 0.60f + 0.20f * float(shoot_node_index - crown_internodes));
        phytomer->scaleInternodeMaxLength(internode_scale);
    }

    // The terminal phytomer carries the panicle; its leaf is the flag leaf, which is set 30 degrees off the culm so that it clears the panicle.
    const bool is_flag_leaf = (shoot_max_nodes > 0 && shoot_node_index + 1 == shoot_max_nodes);
    if (is_flag_leaf) {
        setGrassFlagLeafAngle(phytomer, 30.f);

        // Sorghum bears a conspicuously long internode between the last normal leaf and the flag leaf, so the flag leaf stands clear of the canopy below it rather than sitting among the upper leaves. The
        // internode ramp above saturates at 1.0 by node 5, which left this internode the same length as the eleven below it and removed the segment entirely.
        //
        // Its length is tied to the peduncle rather than set outright, so that the last-normal-leaf-to-flag-leaf distance matches the flag-leaf-to-panicle-base distance. That keeps the relationship intact
        // if the peduncle length is changed, and anchors the elongation to a quantity that is itself measured: the sorghum peduncle is 35-39 cm in three-dwarf grain types (Wang et al. 2024, Genes 15(1):83),
        // which the 0.30 m used here sits just below. No published length for this internode itself was found, so the tie to the peduncle is the calibration.
        phytomer->setInternodeMaxLength(phytomer->phytomer_parameters.peduncle.length.val());
    }
}

uint SoybeanFruitPrototype(helios::Context *context_ptr, uint subdivisions, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/SoybeanPod.obj").string().c_str(), make_vec3(0., 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

uint SoybeanFlowerPrototype(helios::Context *context_ptr, uint subdivisions, bool flower_is_open, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs;
    if (flower_is_open) {
        UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/SoybeanFlower_open_white.obj").string().c_str(), make_vec3(0.0, 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    } else {
        UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/BeanFlower_closed_white.obj").string().c_str(), make_vec3(0.0, 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    }
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

void SoybeanPhytomerCreationFunction(std::shared_ptr<Phytomer> phytomer, uint shoot_node_index, uint parent_shoot_node_index, uint shoot_max_nodes, float plant_age) {

    // A field soybean branches only from its five lowest main-stem nodes and flowers in the axils above them; its branches flower at every
    // node and do not branch again.
    if (phytomer->rank > 0 || shoot_node_index >= 5) {
        phytomer->setVegetativeBudState(BUD_DEAD);
    }
    if (phytomer->rank == 0 && shoot_node_index < 5) {
        phytomer->setFloralBudState(BUD_DEAD);
    }

    // set leaf and internode scale based on position along the shoot
    float leaf_scale = fmin(1.f, 0.2 + 0.8 * plant_age / 15.f);
    phytomer->scaleLeafPrototypeScale(leaf_scale);

    // set internode length based on position along the shoot
    float inode_scale = fmin(1.f, 0.1 + 0.9 * plant_age / 15.f);
    phytomer->scaleInternodeMaxLength(inode_scale);
}

uint StrawberryFlowerPrototype(helios::Context *context_ptr, uint subdivisions, bool flower_is_open, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/StrawberryFlower.obj").string().c_str(), make_vec3(0.0, 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

uint StrawberryFruitPrototype(helios::Context *context_ptr, uint subdivisions, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/StrawberryFruit.obj").string().c_str(), make_vec3(0., 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

uint TomatoFruitPrototype(helios::Context *context_ptr, uint subdivisions, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/TomatoFruit.obj").string().c_str(), make_vec3(0., 0, 0), 0.75, nullrotation, RGB::black, "ZUP", true);
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

uint TomatoFlowerPrototype(helios::Context *context_ptr, uint subdivisions, bool flower_is_open, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/TomatoFlower.obj").string().c_str(), make_vec3(0.0, 0, 0), 0.75, nullrotation, RGB::black, "ZUP", true);
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

void TomatoPhytomerCreationFunction(std::shared_ptr<Phytomer> phytomer, uint shoot_node_index, uint parent_shoot_node_index, uint shoot_max_nodes, float plant_age) {

    if (shoot_node_index < 8 && phytomer->rank == 0) {
        phytomer->setFloralBudState(BUD_DEAD);
    }
    if (phytomer->rank > 1) {
        phytomer->setFloralBudState(BUD_DEAD);
        phytomer->setVegetativeBudState(BUD_DEAD);
    }

    // set leaf and internode scale based on position along the shoot
    float leaf_scale = fmin(1.f, 0.5 + 0.5 * plant_age / 10.f);
    phytomer->scaleLeafPrototypeScale(leaf_scale);

    // set internode length based on position along the shoot
    float inode_scale = fmin(1.f, 0.7 + 0.3 * plant_age / 10.f);
    phytomer->scaleInternodeMaxLength(inode_scale);
}

void CherryTomatoPhytomerCreationFunction(std::shared_ptr<Phytomer> phytomer, uint shoot_node_index, uint parent_shoot_node_index, uint shoot_max_nodes, float plant_age) {

    if (shoot_node_index < 8 || phytomer->rank > 1) {
        phytomer->setFloralBudState(BUD_DEAD);
        phytomer->setVegetativeBudState(BUD_DEAD);
    }

    // set leaf and internode scale based on position along the shoot
    float leaf_scale = fmin(1.f, 0.7 + 0.3 * plant_age / 15.f);
    phytomer->scaleLeafPrototypeScale(leaf_scale);

    // set internode length based on position along the shoot
    float inode_scale = fmin(1.f, 0.7 + 0.3 * plant_age / 10.f);
    phytomer->scaleInternodeMaxLength(inode_scale);
}

void CherryTomatoPhytomerCallbackFunction(std::shared_ptr<Phytomer> phytomer) {

    float pruning_height = 1.f;
    float pruning_day = 101.f;

    float plant_age = phytomer->parent_shoot_ptr->plantarchitecture_ptr->getPlantAge(phytomer->plantID);

    if (phytomer->hasLeaf() && plant_age >= pruning_day) {
        float height = phytomer->getInternodeNodePositions().at(0).z;
        if (height < pruning_height) {
            phytomer->removeLeaf();
        }
    }
}

uint WalnutFruitPrototype(helios::Context *context_ptr, uint subdivisions, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/WalnutHull.obj").string().c_str(), make_vec3(0., 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

uint WalnutFlowerPrototype(helios::Context *context_ptr, uint subdivisions, bool flower_is_open, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/AlmondFlower.obj").string().c_str(), make_vec3(0.0, 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

void WalnutPhytomerCreationFunction(std::shared_ptr<Phytomer> phytomer, uint shoot_node_index, uint parent_shoot_node_index, uint shoot_max_nodes, float plant_age) {

    // blind nodes
    if (shoot_node_index < 4) {
        phytomer->setVegetativeBudState(BUD_DEAD);
        phytomer->setFloralBudState(BUD_DEAD);
    }
}

void WalnutPhytomerCallbackFunction(std::shared_ptr<Phytomer> phytomer) {
}

uint WheatSpikePrototype(helios::Context *context_ptr, uint subdivisions, const std::map<std::string, float> &build_parameters) {
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/WheatSpike.obj").string().c_str(), make_vec3(0., 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    uint objID = context_ptr->addPolymeshObject(UUIDs);
    return objID;
}

//! Length of a wheat blade as a fraction of the longest blade on the plant
/**
 * Blade length rises steadily up the culm to the penultimate leaf (Weightman et al. 1997, Journal of Agricultural Science 129:385) and falls away again at the flag leaf, which is 88% of it. The lowest blade
 * is built at 40% of the longest, about 10 cm. No measured rank-by-rank table was available to calibrate the ramp below that, so its slope is an estimate.
 * \param[in] node_index Index of the phytomer along its shoot, counted from the base.
 * \param[in] shoot_max_nodes Number of phytomers the shoot will carry.
 */
static float wheatBladeLengthFraction(uint node_index, uint shoot_max_nodes) {
    float fraction = std::fmin(1.f, 0.4f + 0.6f * float(node_index) / 5.f);
    if (shoot_max_nodes > 1) {
        const float ranks_from_top = float(int(shoot_max_nodes) - 1 - int(node_index));
        fraction = std::fmin(fraction, 0.88f + 0.12f * std::fmin(1.f, ranks_from_top));
    }
    return fraction;
}

//! Length of the sheath of a wheat leaf, from the node it is inserted on to its ligule
/**
 * The sheath is longest relative to its blade at the top of the culm. The ratios are those measured on the main stem of winter wheat 'Soissons', whose flag-leaf sheath was 0.78 of its blade and whose
 * lowest sheaths were about a third (Ljutovac 2002, as tabulated in the elong-wheat model of OpenAlea). They are matched to the leaves of the model by rank counted down from the flag leaf, since that
 * plant carried 11 leaves to the model's 8.
 * \param[in] node_index Index of the phytomer along its shoot, counted from the base.
 * \param[in] shoot_max_nodes Number of phytomers the shoot will carry.
 * \param[in] blade_length_max Length of the longest blade on the plant (m).
 */
static float wheatSheathLength(uint node_index, uint shoot_max_nodes, float blade_length_max) {
    constexpr std::array<float, 8> sheath_to_blade_ratio = {0.78f, 0.60f, 0.56f, 0.62f, 0.55f, 0.46f, 0.36f, 0.33f};
    const int ranks_from_top = std::max(0, int(shoot_max_nodes) - 1 - int(node_index));
    const float ratio = sheath_to_blade_ratio.at(std::min(ranks_from_top, int(sheath_to_blade_ratio.size()) - 1));
    return ratio * blade_length_max * wheatBladeLengthFraction(node_index, shoot_max_nodes);
}

int wheatTillerCount(const std::map<std::string, float> &build_parameters) {
    return getBuildParameterIntegerValue(build_parameters, wheat_tiller_count, 0);
}

void WheatPhytomerCreationFunction(std::shared_ptr<Phytomer> phytomer, uint shoot_node_index, uint parent_shoot_node_index, uint shoot_max_nodes, float plant_age) {

    Shoot *shoot = phytomer->parent_shoot_ptr;
    const PlantArchitecture *plantarchitecture = shoot->plantarchitecture_ptr;
    if (phytomer->rank == 0) {
        // Tillers grow from the axils of the lowest main-stem leaves. They are added in the order in which they emerge, T1 to T4, since the last-formed tillers are the first to die
        // (AHDB Wheat Growth Guide): the ears of a winter wheat crop came 56% from the main stem, 26% from T1 and 16% from T2 (Journal of Agricultural Science, "Contributions of shoot categories to growth
        // and yield of winter wheat"). The bud in every other axil is killed.
        const int tiller_count = wheatTillerCount(plantarchitecture->getPlantBuildParameters(phytomer->plantID));
        if (int(shoot_node_index) >= tiller_count) {
            phytomer->setVegetativeBudState(BUD_DEAD);
        }
    } else if (shoot_node_index == 0) {
        // Tillers carry fewer leaves than the main stem, which brings their ears out close to those of the main stem (Stern & Kirby 1979, Journal of Agricultural Science). No count by tiller position
        // was found, so the final leaf number of a tiller is taken to fall by one for each main-stem leaf below its own, as for sorghum. Set on the tiller's own shoot parameters, so that its ear forms at
        // that node.
        const std::shared_ptr<Shoot> &main_stem = plantarchitecture->getPlantShoot(phytomer->plantID, shoot->parent_shoot_ID);
        const int tiller_max_nodes = std::max(1, main_stem->shoot_parameters.max_nodes.val() - int(parent_shoot_node_index + 1));
        shoot->shoot_parameters.max_nodes = tiller_max_nodes;
        phytomer->shoot_index.z = tiller_max_nodes;
        shoot_max_nodes = uint(tiller_max_nodes);
    }

    // The blade is built at its fraction of the longest blade on the plant, applied relative to the size it is currently built at (see wheatBladeLengthFraction()).
    phytomer->scaleLeafPrototypeScale(wheatBladeLengthFraction(shoot_node_index, shoot_max_nodes));

    // A wheat blade does not begin at the node its leaf is inserted on. The sheath wraps the culm upward from that node to the ligule, where the blade begins, and on the upper leaves it encloses the
    // whole of the internode above: on winter wheat 'Soissons' the ligule of each of the top leaves stood within 3 cm of the next node up (Ljutovac 2002, as tabulated in the elong-wheat model of
    // OpenAlea). The model has no separate sheath, so its internodes run from ligule to ligule instead of from node to node. Each is the culm internode, plus the sheath of the leaf it carries, less the
    // sheath of the leaf below, whose ligule it starts from.
    //
    // Only the upper four culm internodes elongate. The lowest are crowded into a crown at the soil surface (Kang et al. 2008, Annals of Botany 101:1099), so the lowest blades stand on their sheaths
    // alone, a few centimetres above the soil. The elongated internodes lengthen up the culm to the one below the flag leaf, which is internode_length_max. Counted from the top of the shoot, so that the
    // crown absorbs any change to the number of leaves rather than the elongated part of the culm.
    constexpr int elongated_internodes = 4;
    const int internode_ranks_from_top = int(shoot_max_nodes) - 1 - int(shoot_node_index);
    const float culm_internode_length = internode_ranks_from_top >= elongated_internodes ? 0.008f : phytomer->internode_length_max * (1.f - 0.25f * float(internode_ranks_from_top));
    const float blade_length_max = phytomer->phytomer_parameters.leaf.prototype_scale.val();
    const float sheath_length = wheatSheathLength(shoot_node_index, shoot_max_nodes, blade_length_max);
    const float sheath_length_below = shoot_node_index > 0 ? wheatSheathLength(shoot_node_index - 1, shoot_max_nodes, blade_length_max) : 0.f;
    phytomer->setInternodeMaxLength(culm_internode_length + sheath_length - sheath_length_below);

    // The terminal phytomer carries the ear, and its leaf is the flag leaf. It is set 33 degrees off the culm, so that it swings clear of the ear rather than lying along the culm through the spike, as on a
    // real plant, where the flag leaf is the most horizontal leaf of the canopy rather than the most upright.
    if (shoot_max_nodes > 0 && shoot_node_index + 1 == shoot_max_nodes) {
        setGrassFlagLeafAngle(phytomer, 33.f);

        // The lower part of the peduncle is hidden inside the flag-leaf sheath, so only the part above the flag ligule, where the model's culm ends, is built. Taken from the shoot type's peduncle length,
        // which is the whole peduncle, rather than from this phytomer's own copy, so that it is only shortened once.
        const float peduncle_length = shoot->shoot_parameters.phytomer_parameters.peduncle.length.val();
        phytomer->phytomer_parameters.peduncle.length = std::max(0.01f, peduncle_length - sheath_length);
    }
}

// The species' palettes: the spectra of each tissue class of an organ's class map, as
// Heliades' radiation camera gives them. The spectra are in the radiation plug-in's
// surface spectral libraries.
static void CucumberSpectralPalettes(helios::Context *context) {
    if (!context->doesSpectralPaletteExist("cucumber_fruit")) {  // the fruit's classes
        context->addSpectralPalette("cucumber_fruit", {
            {"cucumber_fruit_reflectivity", "cucumber_fruit_transmissivity", "skin: the organ's own spectra"},
            {"cucumber_petal_reflectivity", "cucumber_petal_transmissivity", "withered_corolla: judged, the petal layer standing in for the dried corolla at the blossom end"}
        });
    }
    if (!context->doesSpectralPaletteExist("cucumber_flower")) {  // the flower's classes
        context->addSpectralPalette("cucumber_flower", {
            {"cucumber_stem_reflectivity", "cucumber_stem_transmissivity", "ovary: the organ's own spectra"},
            {"cucumber_petal_reflectivity", "cucumber_petal_transmissivity", "corolla: judged: a carotenoid layer (30 ug/cm2 carotenoids, 1 ug/cm2 chlorophyll) for the yellow corolla; no cucumber petal spectrum was found"}
        });
    }
}

// Baked by Heliades from the species' procedural fruit: each file is one
// prototype, its parameters sampled about their means by their coefficients of
// variation.
uint CucumberFruitPrototype(helios::Context *context_ptr, uint subdivisions, const std::map<std::string, float> &build_parameters) {
    const std::vector<std::string> variants = {"fruit_00.obj", "fruit_01.obj", "fruit_02.obj", "fruit_03.obj", "fruit_04.obj", "fruit_05.obj"};
    const int pick = context_ptr->randu(0, int(variants.size()) - 1);
    const std::string &file = variants.at(pick);
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/Cucumber/" + file).string().c_str(), make_vec3(0, 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    // its spectra, and its tissue classes' through the class map baked with it;
    // every copy made of this prototype carries them
    helios::Context *context = context_ptr;
    context->setPrimitiveData(UUIDs, "reflectivity_spectrum", std::string("cucumber_fruit_reflectivity"));
    context->setPrimitiveData(UUIDs, "transmissivity_spectrum", std::string("cucumber_fruit_transmissivity"));
    CucumberSpectralPalettes(context);
    context->setPrimitiveSpectralTexture(UUIDs, helios::resolvePluginAsset("plantarchitecture", "assets/obj/Cucumber/" + file.substr(0, file.size() - 4) + "_classes.png").string(), "cucumber_fruit");
    return context_ptr->addPolymeshObject(UUIDs);
}

// Baked by Heliades from the species' procedural flower: each file is one
// prototype, its parameters sampled about their means by their coefficients of
// variation.
uint CucumberFlowerPrototype(helios::Context *context_ptr, uint subdivisions, bool flower_is_open, const std::map<std::string, float> &build_parameters) {
    const std::vector<std::string> open = {"flower_open_00.obj", "flower_open_01.obj", "flower_open_02.obj", "flower_open_03.obj", "flower_open_04.obj", "flower_open_05.obj"};
    const std::vector<std::string> closed = {"flower_closed_00.obj", "flower_closed_01.obj", "flower_closed_02.obj", "flower_closed_03.obj", "flower_closed_04.obj", "flower_closed_05.obj"};
    const std::vector<std::string> &variants = flower_is_open ? open : closed;
    const int pick = context_ptr->randu(0, int(variants.size()) - 1);
    const std::string &file = variants.at(pick);
    std::vector<uint> UUIDs = context_ptr->loadOBJ(helios::resolvePluginAsset("plantarchitecture", "assets/obj/Cucumber/" + file).string().c_str(), make_vec3(0, 0, 0), 0, nullrotation, RGB::black, "ZUP", true);
    // its spectra, and its tissue classes' through the class map baked with it;
    // every copy made of this prototype carries them
    helios::Context *context = context_ptr;
    context->setPrimitiveData(UUIDs, "reflectivity_spectrum", std::string("cucumber_stem_reflectivity"));
    context->setPrimitiveData(UUIDs, "transmissivity_spectrum", std::string("cucumber_stem_transmissivity"));
    CucumberSpectralPalettes(context);
    context->setPrimitiveSpectralTexture(UUIDs, helios::resolvePluginAsset("plantarchitecture", "assets/obj/Cucumber/" + file.substr(0, file.size() - 4) + "_classes.png").string(), "cucumber_flower");
    return context_ptr->addPolymeshObject(UUIDs);
}

void CucumberMainPhytomerCreationFunction(std::shared_ptr<Phytomer> phytomer, uint shoot_node_index, uint parent_shoot_node_index, uint shoot_max_nodes, float plant_age) {
    TomatoPhytomerCreationFunction(phytomer, shoot_node_index, parent_shoot_node_index, shoot_max_nodes, plant_age);  // tomato's own, kept
    // Each leaf is cut from one of the four photographed texture variants (initializeCucumberShoots()). A texture series cannot carry a class map
    // (LeafPrototype::leaf_class_map_file), so each leaf is given its own variant's here: the class map of the photograph's tones, for LeafOptics
    // (CucumberLeaf_<k>_classes.xml), and the bump map of its veins and blisters, at a strength of 0.6% of the texture's width.
    helios::Context *context = phytomer->parent_shoot_ptr->context_ptr;
    std::map<std::string, std::vector<uint>> leaf_UUIDs_by_texture;
    for (const auto &petiole: phytomer->leaf_objIDs) {
        for (uint objID: petiole) {
            for (uint UUID: context->getObjectPrimitiveUUIDs(objID)) {
                const std::string texture = context->getPrimitiveTextureFile(UUID);
                if (!texture.empty()) {
                    leaf_UUIDs_by_texture[texture].push_back(UUID);
                }
            }
        }
    }
    const std::string remedy = " The cucumber's leaf textures and their class maps are made together (Heliades heliades.plant.photo_blade); replace them together.";
    for (const auto &[texture, UUIDs]: leaf_UUIDs_by_texture) {
        const std::string stem = std::filesystem::path(texture).stem().string();
        if (stem.rfind("CucumberLeaf_", 0) != 0) {
            helios_runtime_error("ERROR (CucumberMainPhytomerCreationFunction): A cucumber leaf has the texture " + texture + ", which is not one of the CucumberLeaf_<k>.png variants whose class and bump maps this function gives." + remedy);
        }
        const std::string class_map = helios::resolvePluginAsset("plantarchitecture", "assets/textures/" + stem + "_classes.png").string();
        PlantArchitecture::recordSpectralClassMap(context, UUIDs, texture, class_map, "leaf", remedy);
        context->setPrimitiveBumpMap(UUIDs, helios::resolvePluginAsset("plantarchitecture", "assets/textures/" + stem + "_bump.png").string(), 6.144f);
    }
}

namespace {
    // High-wire training of the cucumber: the stem is tied to a string hung from a wire, and once its head reaches the wire the
    // grower lowers it and slides its hook along the wire ("lowering and leaning"), so the head stays at the wire while the older,
    // leafless stem lies along the row just above the floor. Heights are relative to the plant base; the row runs along +y.
    constexpr float cucumber_wire_height = 3.8f; //!< Height the head is held at, in m.
    // The string's attraction points run on above the wire, so that the head, which the lowering holds just below the wire, always has
    // string ahead of it to grow along; with none ahead, the tip loses the string, and once it turns aside nothing turns it back up.
    constexpr float cucumber_string_top = cucumber_wire_height + 0.6f; //!< Height of the top of the string's attraction points, in m.
    constexpr float cucumber_string_point_spacing = 0.05f; //!< Spacing of the attraction points along the string, in m.
    constexpr float cucumber_laid_stem_height = 0.3f; //!< Height of the stem lying along the row, in m.
    constexpr float cucumber_bend_radius = 0.2f; //!< Radius of the bends from the upright stem into the laid stem and back, in m.

    //! Point at arclength t along the path a lowered cucumber stem of laid length laid_length takes from its base, in the row's (y,z) plane relative to the base.
    /**
     * The stem rises from its base, bends over into the row, runs along it at cucumber_laid_stem_height, and bends back up into the upright stem, which leaves the
     * path heading straight up. A laid length too short to complete both bends turns through two equal, shallower bends instead, so the upright stem keeps
     * leaving vertically and the path grows continuously from a straight stem as the laid length increases. Beyond the laid length the path continues straight up.
     */
    helios::vec2 cucumberLoweredStemPath(float laid_length, float t) {
        const float radius = cucumber_bend_radius;
        const float rise = cucumber_laid_stem_height - radius; // straight rise before the first bend
        if (t <= rise || laid_length <= rise) {
            return helios::make_vec2(0.f, t);
        }
        const float bend_angle = std::min(0.5f * float(M_PI), (laid_length - rise) / (2.f * radius));
        const float bend_length = radius * bend_angle;
        const float run_length = std::max(0.f, laid_length - rise - 2.f * bend_length);

        // first bend: from straight up toward +y; the heading angle is measured from +z toward +y
        float s = t - rise;
        if (s <= bend_length) {
            const float heading = s / radius;
            return helios::make_vec2(radius * (1.f - std::cos(heading)), rise + radius * std::sin(heading));
        }
        const helios::vec2 first_bend_end = helios::make_vec2(radius * (1.f - std::cos(bend_angle)), rise + radius * std::sin(bend_angle));
        const helios::vec2 first_bend_heading = helios::make_vec2(std::sin(bend_angle), std::cos(bend_angle));
        s -= bend_length;

        // the run along the row
        if (s <= run_length) {
            return first_bend_end + first_bend_heading * s;
        }
        const helios::vec2 run_end = first_bend_end + first_bend_heading * run_length;
        s -= run_length;

        // second bend: back from the run's heading to straight up
        const helios::vec2 second_bend_center = run_end + helios::make_vec2(-std::cos(bend_angle), std::sin(bend_angle)) * radius;
        if (s <= bend_length) {
            const float heading = bend_angle - s / radius;
            return second_bend_center + helios::make_vec2(std::cos(heading), -std::sin(heading)) * radius;
        }
        const helios::vec2 second_bend_end = second_bend_center + helios::make_vec2(radius, 0.f);
        return second_bend_end + helios::make_vec2(0.f, s - bend_length);
    }
} // namespace

std::vector<helios::vec3> CucumberStringAttractionPoints(const helios::vec3 &string_base) {
    std::vector<helios::vec3> string_points;
    const int point_count = int(std::round(cucumber_string_top / cucumber_string_point_spacing));
    string_points.reserve(point_count);
    for (int i = 1; i <= point_count; i++) {
        string_points.push_back(string_base + make_vec3(0, 0, float(i) * cucumber_string_point_spacing));
    }
    return string_points;
}

void CucumberMainPhytomerCallbackFunction(std::shared_ptr<Phytomer> phytomer) {
    // Fruit are picked once they reach full size, about 10-14 days after the flower opens; setting the bud dead removes the fruit.
    for (auto &petiole: phytomer->floral_buds) {
        for (FloralBud &fbud: petiole) {
            if (fbud.state == BUD_FRUITING && fbud.current_fruit_scale_factor >= 1.f) {
                phytomer->setFloralBudState(BUD_DEAD, fbud);
            }
        }
    }

    // Lowering and leaning acts on the whole stem once per time step, from its tip phytomer, and only on the main stem.
    Shoot &stem = *phytomer->parent_shoot_ptr;
    if (stem.parent_shoot_ID >= 0 || stem.phytomers.empty() || phytomer != stem.phytomers.back()) {
        return;
    }

    // The stem's nodes as one polyline from its base to its tip, remembering which phytomer and segment each node belongs to.
    std::vector<helios::int2> node_index;
    for (int p = 0; p < int(stem.shoot_internode_vertices.size()); p++) {
        for (int s = 0; s < int(stem.shoot_internode_vertices.at(p).size()); s++) {
            node_index.push_back(helios::make_int2(p, s));
        }
    }
    auto node = [&](size_t i) -> helios::vec3 & { return stem.shoot_internode_vertices.at(node_index.at(i).x).at(node_index.at(i).y); };
    if (node_index.size() < 2) {
        return;
    }
    const size_t tip = node_index.size() - 1;
    const helios::vec3 base = node(0);

    // The upright stem is the part below the head that reaches down to where the second bend leaves the laid stem. Its shape is left as grown;
    // everything below it is laid along the row.
    const float upright_base_height = cucumber_laid_stem_height + cucumber_bend_radius;
    const float upright_rise = cucumber_wire_height - upright_base_height;
    size_t upright_base = tip;
    while (upright_base > 0 && node(tip).z - node(upright_base).z < upright_rise) {
        upright_base--;
    }
    if (upright_base == 0) {
        return; // the head has not yet risen far enough above the base for any of the stem to be lowered
    }

    // Lay the stem below the upright stem on the path, node by node, keeping every internode segment its own length so that repeated lowering
    // neither stretches nor shrinks the stem.
    std::vector<float> segment_length(upright_base + 1, 0.f);
    float laid_length = 0.f;
    for (size_t i = 1; i <= upright_base; i++) {
        segment_length.at(i) = (node(i) - node(i - 1)).magnitude();
        laid_length += segment_length.at(i);
    }
    auto path_point = [&](float t) {
        const helios::vec2 yz = cucumberLoweredStemPath(laid_length, t);
        return base + make_vec3(0.f, yz.x, yz.y);
    };

    std::vector<helios::vec3> laid_nodes(upright_base + 1);
    laid_nodes.front() = base;
    float t_previous = 0.f;
    for (size_t i = 1; i <= upright_base; i++) {
        // The path never doubles back, so the distance from the previous node grows with t; a chord is never longer than the path it spans, and
        // never shorter than half of it on these bends, so the node lies between one and two segment lengths further along.
        float t_low = t_previous + segment_length.at(i);
        float t_high = t_previous + 2.f * segment_length.at(i);
        for (int iteration = 0; iteration < 40; iteration++) {
            const float t_mid = 0.5f * (t_low + t_high);
            if ((path_point(t_mid) - laid_nodes.at(i - 1)).magnitude() < segment_length.at(i)) {
                t_low = t_mid;
            } else {
                t_high = t_mid;
            }
        }
        t_previous = 0.5f * (t_low + t_high);
        laid_nodes.at(i) = path_point(t_previous);
    }

    // The upright stem moves with its base, down and along the row.
    const helios::vec3 upright_shift = laid_nodes.back() - node(upright_base);
    for (size_t i = 1; i <= upright_base; i++) {
        node(i) = laid_nodes.at(i);
    }
    for (size_t i = upright_base + 1; i <= tip; i++) {
        node(i) += upright_shift;
    }
    stem.updateShootNodes(true);

    // The hook has slid along the wire with the head, and the string with it.
    if (laid_nodes.back().y - base.y > 1e-4f) {
        stem.plantarchitecture_ptr->updateAttractionPoints(stem.plantID, CucumberStringAttractionPoints(make_vec3(base.x, laid_nodes.back().y, base.z)));
    }
}
