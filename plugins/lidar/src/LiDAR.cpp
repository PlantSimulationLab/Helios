/** \file "LiDAR.cpp" Primary source file for LiDAR plug-in.

    Copyright (C) 2016-2025 Brian Bailey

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

#include "LiDAR.h"
#include "SystemMemory.h"

#include <limits> // numeric_limits, for the ray/slab intersection bounds
#include <random> // per-beam range-noise RNG in the parallelized syntheticScan post-processing
#include <set>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace std;
using namespace helios;

namespace {
    //! Column-format tokens that map to geometry/standard hit fields handled directly by file I/O.
    //! Any other column-format label is treated as a primitive-data field to sample onto hits.
    bool isStandardColumnToken(const std::string &label) {
        static const std::set<std::string> standard_tokens = {"x", "y", "z", "r", "g", "b", "r255", "g255", "b255", "row", "column", "zenith", "azimuth", "zenith_rad", "azimuth_rad",
                                                              // "raydir" is reserved here so it is never treated as a primitive-data label,
                                                              // even though the ASCII file reader treats it as a generic scalar column.
                                                              "raydir"};
        return standard_tokens.find(label) != standard_tokens.end();
    }

    //! Resolve a scalar (FLOAT/DOUBLE/INT/UINT) data field named `label` for the hit primitive `UUID`, as a double.
    /** Resolution precedence: the hit primitive's own primitive data is checked first; if the label is not present
        there, the data of the primitive's parent compound object is checked. This lets a synthetic-scan column label
        be sampled from either primitive data or object data (e.g. a per-object "branch_order"), with the more specific
        per-primitive value winning when a label exists on both. Returns true and sets `value` on success; returns false
        if neither source carries the label or the stored data is a non-scalar type (vector/string), which cannot be
        transferred to a scalar hit field. */
    bool resolveScalarHitData(helios::Context *context, uint UUID, const std::string &label, double &value) {
        if (context->doesPrimitiveDataExist(UUID, label.c_str())) {
            switch (context->getPrimitiveDataType(label.c_str())) {
                case helios::HELIOS_TYPE_FLOAT: {
                    float v;
                    context->getPrimitiveData(UUID, label.c_str(), v);
                    value = double(v);
                    return true;
                }
                case helios::HELIOS_TYPE_DOUBLE: {
                    context->getPrimitiveData(UUID, label.c_str(), value);
                    return true;
                }
                case helios::HELIOS_TYPE_INT: {
                    int v;
                    context->getPrimitiveData(UUID, label.c_str(), v);
                    value = double(v);
                    return true;
                }
                case helios::HELIOS_TYPE_UINT: {
                    uint v;
                    context->getPrimitiveData(UUID, label.c_str(), v);
                    value = double(v);
                    return true;
                }
                default:
                    return false; // non-scalar primitive-data types are not transferable to hits
            }
        }

        // Fall back to the hit primitive's parent object data. Primitives with no parent object have object id 0;
        // guard with doesObjectExist() because doesObjectDataExist() only checks object existence under HELIOS_DEBUG.
        uint objID = context->getPrimitiveParentObjectID(UUID);
        if (context->doesObjectExist(objID) && context->doesObjectDataExist(objID, label.c_str())) {
            switch (context->getObjectDataType(label.c_str())) {
                case helios::HELIOS_TYPE_FLOAT: {
                    float v;
                    context->getObjectData(objID, label.c_str(), v);
                    value = double(v);
                    return true;
                }
                case helios::HELIOS_TYPE_DOUBLE: {
                    context->getObjectData(objID, label.c_str(), value);
                    return true;
                }
                case helios::HELIOS_TYPE_INT: {
                    int v;
                    context->getObjectData(objID, label.c_str(), v);
                    value = double(v);
                    return true;
                }
                case helios::HELIOS_TYPE_UINT: {
                    uint v;
                    context->getObjectData(objID, label.c_str(), v);
                    value = double(v);
                    return true;
                }
                default:
                    return false; // non-scalar object-data types are not transferable to hits
            }
        }

        return false;
    }

    //! Inverse of the standard normal CDF (quantile function), Acklam's rational approximation.
    //! Returns z such that Phi(z) = p, for p in (0,1). Relative error < 1.15e-9.
    //! Used to convert a confidence level into the two-sided z-multiplier z_{alpha/2}.
    double normalQuantile(double p) {
        if (p <= 0.0 || p >= 1.0) {
            helios_runtime_error("ERROR (normalQuantile): probability must be strictly between 0 and 1.");
        }
        // Coefficients for Acklam's algorithm
        static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00};
        static const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01};
        static const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00};
        static const double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00};
        const double p_low = 0.02425;
        const double p_high = 1.0 - p_low;
        double q, r;
        if (p < p_low) { // lower tail
            q = std::sqrt(-2.0 * std::log(p));
            return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
        } else if (p <= p_high) { // central region
            q = p - 0.5;
            r = q * q;
            return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
        } else { // upper tail
            q = std::sqrt(-2.0 * std::log(1.0 - p));
            return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
        }
    }

    // ---- Quaternion math for moving-platform LiDAR ----
    // Convention (pinned): Hamilton quaternions, body->world, stored as helios::vec4 components (x,y,z,w) = (qx,qy,qz,qw).
    // quat_rotate(q, v) rotates a vector v expressed in the body frame into the world frame. quat_from_rpy builds a
    // quaternion from intrinsic Z-Y-X (yaw-pitch-roll) Tait-Bryan angles: q = qz(yaw) * qy(pitch) * qx(roll), so the
    // resulting rotation applies roll first, then pitch, then yaw (the standard aerospace convention). Helios stores
    // geometry in single precision, so these operate on float vec4/vec3 to match the rest of the pipeline.

    //! Rotate a body-frame vector into the world frame by a Hamilton quaternion (qx,qy,qz,qw).
    helios::vec3 quat_rotate(const helios::vec4 &q, const helios::vec3 &v) {
        // v' = v + 2*qw*(qv x v) + 2*(qv x (qv x v)), with qv = (qx,qy,qz). Assumes q is unit-norm.
        const helios::vec3 qv = helios::make_vec3(q.x, q.y, q.z);
        const helios::vec3 t = helios::cross(qv, v) * 2.f;
        return v + t * q.w + helios::cross(qv, t);
    }

    //! Spherically interpolate (SLERP) between two Hamilton quaternions; falls back to normalized lerp when nearly parallel.
    helios::vec4 quat_slerp(helios::vec4 q0, helios::vec4 q1, double u) {
        q0.normalize();
        q1.normalize();
        double dot = double(q0.x) * q1.x + double(q0.y) * q1.y + double(q0.z) * q1.z + double(q0.w) * q1.w;
        // Quaternions q and -q represent the same rotation; choose the shorter arc.
        if (dot < 0.0) {
            q1 = helios::make_vec4(-q1.x, -q1.y, -q1.z, -q1.w);
            dot = -dot;
        }
        if (dot > 0.9995) {
            // Nearly parallel: normalized linear interpolation avoids division by ~zero sin(theta).
            helios::vec4 result = helios::make_vec4(q0.x + float(u) * (q1.x - q0.x), q0.y + float(u) * (q1.y - q0.y), q0.z + float(u) * (q1.z - q0.z), q0.w + float(u) * (q1.w - q0.w));
            result.normalize();
            return result;
        }
        const double theta_0 = std::acos(dot);
        const double theta = theta_0 * u;
        const double sin_theta_0 = std::sin(theta_0);
        const double s0 = std::sin(theta_0 - theta) / sin_theta_0;
        const double s1 = std::sin(theta) / sin_theta_0;
        helios::vec4 result = helios::make_vec4(float(s0 * q0.x + s1 * q1.x), float(s0 * q0.y + s1 * q1.y), float(s0 * q0.z + s1 * q1.z), float(s0 * q0.w + s1 * q1.w));
        result.normalize();
        return result;
    }

    //! Build a Hamilton quaternion (qx,qy,qz,qw) from intrinsic Z-Y-X (yaw-pitch-roll) Tait-Bryan angles in radians.
    helios::vec4 quat_from_rpy(float roll, float pitch, float yaw) {
        const float cr = std::cos(roll * 0.5f), sr = std::sin(roll * 0.5f);
        const float cp = std::cos(pitch * 0.5f), sp = std::sin(pitch * 0.5f);
        const float cy = std::cos(yaw * 0.5f), sy = std::sin(yaw * 0.5f);
        // q = qz(yaw) * qy(pitch) * qx(roll) (Hamilton product), components (x,y,z,w).
        helios::vec4 q;
        q.w = cr * cp * cy + sr * sp * sy;
        q.x = sr * cp * cy - cr * sp * sy;
        q.y = cr * sp * cy + sr * cp * sy;
        q.z = cr * cp * sy - sr * sp * cy;
        return q;
    }

    //! Test a caller-owned cancellation flag (the one registered via LiDARcloud::setCancelFlag).
    //! Returns true when the pointed-to int is non-zero, i.e. the caller has requested an abort.
    //! Cheap enough to call from the top of a loop; in hot inner loops it is gated behind a coarse
    //! iteration-count guard so the read happens only every ~128k iterations.
    inline bool triangulationCancelled(volatile int *cancel_flag) {
        return cancel_flag != nullptr && *cancel_flag != 0;
    }

    //! Keep a triangulation's hit indices in step with its points after de_duplicate() has removed some of them.
    /** The Delaunay step returns positions in the de-duplicated point array, so the array that maps a position to
        a hit point must lose the same entries. Each remaining point's id is its position before the removal, and
        the points keep their order, so the entries can be moved down in place. */
    inline void keepIndicesOfRemainingPoints(const std::vector<Shx> &pts, std::vector<int> &hit_indices) {
        for (size_t i = 0; i < pts.size(); i++) {
            hit_indices[i] = hit_indices[size_t(pts[i].id)];
        }
        hit_indices.resize(pts.size());
    }
} // namespace

ScanMetadata::ScanMetadata() {

    origin = make_vec3(0, 0, 0);
    Ntheta = 100;
    thetaMin = 0;
    thetaMax = M_PI;
    Nphi = 200;
    phiMin = 0;
    phiMax = 2.f * M_PI;
    exitDiameter = 0;
    beamDivergence = 0;
    rangeNoiseStdDev = 0;
    angleNoiseStdDev = 0;
    scanTilt_roll = 0;
    scanTilt_pitch = 0;
    scanTilt_azimuth = 0;
    columnFormat = {"x", "y", "z"};
    scanPattern = SCAN_PATTERN_RASTER;

    data_file = "";
}

ScanMetadata::ScanMetadata(const vec3 &a_origin, uint a_Ntheta, float a_thetaMin, float a_thetaMax, uint a_Nphi, float a_phiMin, float a_phiMax, float a_exitDiameter, float a_beamDivergence, float a_rangeNoiseStdDev, float a_angleNoiseStdDev,
                           const vector<string> &a_columnFormat, float a_scanTiltRoll, float a_scanTiltPitch, float a_scanAzimuthOffset) {

    // Copy arguments into structure variables
    origin = a_origin;
    Ntheta = a_Ntheta;
    thetaMin = a_thetaMin;
    thetaMax = a_thetaMax;
    Nphi = a_Nphi;
    phiMin = a_phiMin;
    phiMax = a_phiMax;
    exitDiameter = a_exitDiameter;
    beamDivergence = a_beamDivergence;
    rangeNoiseStdDev = a_rangeNoiseStdDev;
    angleNoiseStdDev = a_angleNoiseStdDev;
    scanTilt_roll = a_scanTiltRoll;
    scanTilt_pitch = a_scanTiltPitch;
    scanTilt_azimuth = a_scanAzimuthOffset;
    columnFormat = a_columnFormat;
    scanPattern = SCAN_PATTERN_RASTER;

    data_file = "";
}

ScanMetadata::ScanMetadata(const vec3 &a_origin, const std::vector<float> &a_beamZenithAngles, uint a_Nphi, float a_phiMin, float a_phiMax, float a_exitDiameter, float a_beamDivergence, float a_rangeNoiseStdDev, float a_angleNoiseStdDev,
                           const vector<string> &a_columnFormat, float a_scanTiltRoll, float a_scanTiltPitch, float a_scanAzimuthOffset) {

    if (a_beamZenithAngles.empty()) {
        helios_runtime_error("ERROR (ScanMetadata): A spinning multibeam scan requires at least one beam (channel) zenith angle, but the provided beamZenithAngles vector is empty.");
    }

    origin = a_origin;
    scanPattern = SCAN_PATTERN_SPINNING_MULTIBEAM;
    beamZenithAngles = a_beamZenithAngles;
    Ntheta = uint(a_beamZenithAngles.size()); // one row per laser channel
    // thetaMin/thetaMax bracket the channel angles so range queries and bounding logic remain valid for non-uniform spacing.
    thetaMin = *std::min_element(a_beamZenithAngles.begin(), a_beamZenithAngles.end());
    thetaMax = *std::max_element(a_beamZenithAngles.begin(), a_beamZenithAngles.end());
    Nphi = a_Nphi;
    phiMin = a_phiMin;
    phiMax = a_phiMax;
    exitDiameter = a_exitDiameter;
    beamDivergence = a_beamDivergence;
    rangeNoiseStdDev = a_rangeNoiseStdDev;
    angleNoiseStdDev = a_angleNoiseStdDev;
    scanTilt_roll = a_scanTiltRoll;
    scanTilt_pitch = a_scanTiltPitch;
    scanTilt_azimuth = a_scanAzimuthOffset;
    columnFormat = a_columnFormat;

    data_file = "";
}

namespace {

    //! Minimal double-precision 3-vector for the Risley-prism refraction math (kept in double precision so the rotation phase rotor_rate*t stays accurate over a long acquisition).
    struct dvec3 {
        double x, y, z;
    };
    inline dvec3 operator-(const dvec3 &v) {
        return {-v.x, -v.y, -v.z};
    }
    inline double dot(const dvec3 &a, const dvec3 &b) {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    }
    inline dvec3 normalize(const dvec3 &v) {
        double m = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
        return {v.x / m, v.y / m, v.z / m};
    }

    //! Refract a unit ray at a planar interface using the vector form of Snell's law.
    /**
     * Standard non-paraxial refraction: given a unit incident direction \p incident, the unit surface normal \p normal pointing
     * back toward the medium the ray is leaving, and the indices on the two sides, the transmitted unit direction is
     *   t = r*d + (r*c - sqrt(1 - r^2*(1 - c^2)))*n,   r = n_from/n_to,   c = -(n . d),
     * which is the textbook vector form of Snell's law (e.g. Glassner, "An Introduction to Ray Tracing", 1989). A negative
     * radicand means the critical angle is exceeded; the function returns false (total internal reflection - the ray does not
     * pass) in that case.
     * \param[in] incident  Unit incident ray direction.
     * \param[in] normal  Unit interface normal, oriented toward the incoming medium.
     * \param[in] n_from  Refractive index of the medium the ray is leaving.
     * \param[in] n_to  Refractive index of the medium the ray is entering.
     * \param[out] refracted  Unit transmitted ray direction (unchanged on total internal reflection).
     * \return true if the ray is transmitted, false on total internal reflection.
     */
    bool refractRay(const dvec3 &incident, const dvec3 &normal, double n_from, double n_to, dvec3 &refracted) {
        const double r = n_from / n_to;
        const double c = -dot(normal, incident); // cosine of the incidence angle
        const double radicand = 1.0 - r * r * (1.0 - c * c);
        if (radicand < 0.0) {
            return false; // total internal reflection
        }
        const double k = r * c - std::sqrt(radicand);
        refracted = normalize({r * incident.x + k * normal.x, r * incident.y + k * normal.y, r * incident.z + k * normal.z});
        return true;
    }

    //! Body-frame unit beam direction of a single pulse of a Risley-prism (Livox-style rosette) scan.
    /**
     * Models a stack of rotating wedge prisms by non-paraxial ray tracing: the transmitted beam is propagated through each
     * prism by refracting it at the prism's two faces in turn with the vector form of Snell's law (see \ref refractRay). Each
     * prism is a glass wedge with one face perpendicular to the optical axis and one face tilted by the wedge angle; the prism
     * spins about the optical axis, so at pulse time t its tilted face has rolled to the clocking angle
     * phi = phase + rotor_rate*t. With two (or more) prisms rotating at different, generally incommensurate, rates the exit
     * beam sweeps a non-repetitive rosette inside a circular field of view, denser toward the center - the characteristic
     * Livox pattern. This ray-tracing-through-wedges treatment is the standard non-paraxial Risley-prism model (e.g. Li,
     * "Third-order theory of the Risley-prism-based beam steering system", Appl. Opt. 2011).
     *
     * The optical axis (the un-deflected incident beam) is +y, which is exactly the Helios LiDAR body-forward axis: the
     * azimuth-zero, horizontal direction produced by sphere2cart at phi=0, zenith=pi/2, and the same forward axis the
     * moving-platform path rotates by the boresight and trajectory quaternions. The lateral axis is +x and the up axis is +z,
     * so the tilted-face normal lies on a cone of half-angle (pi/2 - wedge) about +y and rolls in the x-z plane with phi. The
     * pulse time is t = pulse_index * pulse_period, scan-relative: the prism clocking is referenced to the start of the scan,
     * independent of the trajectory t0.
     *
     * The maximum deflection (and hence the circular field of view) is an emergent property of the wedge angles and refractive
     * indices, not a specified parameter: a single ~18.7 deg wedge at n=1.51 deflects the beam ~9.8 deg, so a counter-rotating
     * pair fills a ~38 deg circular FoV.
     *
     * On total internal reflection at any face the beam does not exit; the un-deflected optical axis (+y) is returned (this
     * does not occur for physical Livox-class wedge angles and indices).
     */
    helios::vec3 risleyBodyDirection(const ScanMetadata &scan, size_t pulse_index) {

        const double t = double(pulse_index) * scan.pulse_period;
        const double n_air = scan.risley_refractive_index_air;

        // Incident beam along the optical axis (+y, the Helios body-forward axis). The flat face is perpendicular to this axis.
        dvec3 beam = {0.0, 1.0, 0.0};
        const dvec3 flat_normal = {0.0, -1.0, 0.0}; // entry face normal, oriented back toward the incoming (+y) beam

        for (const RisleyPrism &prism : scan.risley_prisms) {
            const double phi = prism.phase + prism.rotor_rate * t; // clocking angle of this prism's wedge at pulse time t
            const double sinW = std::sin(prism.wedge_angle);
            const double cosW = std::cos(prism.wedge_angle);

            // Tilted (exit) face normal: the face is inclined by the wedge angle from the plane perpendicular to the optical
            // axis, so its outward normal sits at angle wedge off the +y axis and rolls around it with the clocking angle phi.
            // Built directly from the rotation geometry (no external code): axial component cos(wedge) along +y, transverse
            // component sin(wedge) in the x-z plane at angle phi.
            const dvec3 tilted_normal = normalize({sinW * std::cos(phi), cosW, sinW * std::sin(phi)});

            // Refract through the flat entry face (air -> glass), then the tilted exit face (glass -> air). The normal handed to
            // refractRay points back toward the medium the ray is leaving, so the exit-face normal is negated.
            dvec3 in_glass;
            if (!refractRay(beam, flat_normal, n_air, prism.refractive_index, in_glass)) {
                return helios::make_vec3(0.f, 1.f, 0.f); // total internal reflection: return the optical axis (+y)
            }
            dvec3 out_glass;
            if (!refractRay(in_glass, -tilted_normal, prism.refractive_index, n_air, out_glass)) {
                return helios::make_vec3(0.f, 1.f, 0.f);
            }
            beam = out_glass;
        }

        beam = normalize(beam);
        return helios::make_vec3(float(beam.x), float(beam.y), float(beam.z));
    }

} // namespace

helios::SphericalCoord ScanMetadata::rc2direction(uint row, uint column) const {

    if (scanPattern == SCAN_PATTERN_RISLEY_PRISM) {
        // A Risley-prism scan is non-separable: each column is one pulse whose body-frame direction comes from the rotating
        // prism optics at that pulse's time, not from a row x column angular grid. The single source of truth is
        // risleyBodyDirection(); rc2direction returns its spherical form so callers that reason in (zenith,azimuth) stay
        // consistent with the ray generator.
        return cart2sphere(risleyBodyDirection(*this, column));
    }

    // Zenith and azimuth step. A raster scan samples inclusive endpoints, so the Ntheta (Nphi) samples span
    // [thetaMin,thetaMax] ([phiMin,phiMax]) and the step divides by (N-1); this is the convention the synthetic-scan
    // ray generator uses and the one documented for the rectangular scan pattern. A continuously-spinning multibeam
    // scan samples a periodic azimuth with no duplicated wrap column, so its azimuth step divides by Nphi (exclusive
    // endpoint). The (N-1) denominators are guarded so a single-row/column scan samples once at the minimum angle
    // instead of dividing by zero.
    const bool spinning_multibeam = (scanPattern == SCAN_PATTERN_SPINNING_MULTIBEAM);

    float zenith;
    if (spinning_multibeam) {
        // Each row is a laser channel fired at its own fixed (generally non-uniform) zenith angle.
        uint clamped_row = (row < beamZenithAngles.size()) ? row : uint(beamZenithAngles.size()) - 1;
        zenith = beamZenithAngles.at(clamped_row);
    } else {
        const float dtheta = (Ntheta > 1) ? (thetaMax - thetaMin) / float(Ntheta - 1) : 0.f;
        zenith = thetaMin + dtheta * float(row);
    }
    float elevation = 0.5f * M_PI - zenith;
    const float dphi = spinning_multibeam ? (phiMax - phiMin) / float(Nphi) : ((Nphi > 1) ? (phiMax - phiMin) / float(Nphi - 1) : 0.f);
    float phi = phiMin + dphi * float(column);
    return make_SphericalCoord(1, elevation, phi);
};

helios::int2 ScanMetadata::direction2rc(const SphericalCoord &direction) const {

    if (scanPattern == SCAN_PATTERN_RISLEY_PRISM) {
        // A Risley-prism scan has no row x column angular grid (it is stored as a single row, one pulse per column), and it is
        // always trajectory-driven so the direction passed here is in world coordinates and cannot be inverted back to a pulse
        // index. Row/column is meaningless for this pattern; return (0,0). Downstream, moving scans identify points by
        // timestamp / pulse_id / origin rather than (row,column), and triangulation / gap-filling reject moving scans outright.
        return helios::make_int2(0, 0);
    }

    float theta = direction.zenith;
    float phi = direction.azimuth;

    int row;
    if (scanPattern == SCAN_PATTERN_SPINNING_MULTIBEAM) {
        // Channel zenith angles are not uniformly spaced, so map to the nearest channel rather than interpolating linearly.
        int nearest = 0;
        float best = std::fabs(theta - beamZenithAngles.at(0));
        for (uint k = 1; k < beamZenithAngles.size(); k++) {
            float d = std::fabs(theta - beamZenithAngles.at(k));
            if (d < best) {
                best = d;
                nearest = int(k);
            }
        }
        row = nearest;
    } else {
        row = (Ntheta > 1) ? int(std::round((theta - thetaMin) / (thetaMax - thetaMin) * float(Ntheta - 1))) : 0;
    }

    // Azimuth is measured from phiMin in the direction of the sweep. The direction handed in is normally derived with
    // cart2sphere() (see LiDARcloud::getHitRaydir), whose azimuth is normalized to [0,2pi), so a scan whose sweep
    // crosses 360 degrees yields azimuths numerically BELOW phiMin. Unwrap the offset into [0,2pi) rather than taking
    // its absolute value: fabs() would fold the sweep back on itself, mapping directions past the wrap onto the wrong
    // column (and, for a sweep of more than half a turn, collapsing several columns onto one).
    const float two_pi = 2.f * float(M_PI);
    float delta_phi = std::fmod(phi - phiMin, two_pi);
    if (delta_phi < 0.f) {
        delta_phi += two_pi;
    }
    const float phi_span = phiMax - phiMin;
    // A sweep of a full turn or more (a multi-revolution spinning scan) cannot be disambiguated from the wrapped
    // azimuth alone, so the unwrapped offset is used directly; within a sub-turn sweep the unwrapping above is exact.
    const float column_divisor = (scanPattern == SCAN_PATTERN_SPINNING_MULTIBEAM) ? float(Nphi) : float((Nphi > 1) ? Nphi - 1 : 1);
    int column = int(std::round(delta_phi / phi_span * column_divisor));

    if (row <= -1) {
        row = 0;
    } else if (row >= Ntheta) {
        row = Ntheta - 1;
    }
    if (column <= -1) {
        column = 0;
    } else if (column >= Nphi) {
        column = Nphi - 1;
    }

    return helios::make_int2(row, column);
};

void ScanMetadata::poseAt(double t, helios::vec3 &pos, helios::vec4 &quat) const {

    const size_t M = traj_t.size();
    if (M == 0) {
        helios_runtime_error("ERROR (ScanMetadata::poseAt): the scan has no trajectory samples. This scan was not created as a moving-platform scan (see LiDARcloud::addScanMoving).");
    }
    if (traj_pos.size() != M || traj_quat.size() != M) {
        helios_runtime_error("ERROR (ScanMetadata::poseAt): trajectory arrays have inconsistent lengths (traj_t=" + std::to_string(M) + ", traj_pos=" + std::to_string(traj_pos.size()) + ", traj_quat=" + std::to_string(traj_quat.size()) +
                             "). All three must have the same number of samples.");
    }

    // Single sample: constant pose (also covers a degenerate zero-velocity trajectory).
    if (M == 1) {
        pos = traj_pos.at(0);
        quat = traj_quat.at(0);
        return;
    }

    // Clamp to the trajectory endpoints rather than extrapolating.
    if (t <= traj_t.front()) {
        pos = traj_pos.front();
        quat = traj_quat.front();
        return;
    }
    if (t >= traj_t.back()) {
        pos = traj_pos.back();
        quat = traj_quat.back();
        return;
    }

    // Binary search for the bracketing interval [traj_t[i], traj_t[i+1]] containing t.
    // upper_bound returns the first sample strictly greater than t, so the lower index is one before it.
    const auto upper = std::upper_bound(traj_t.begin(), traj_t.end(), t);
    const size_t i1 = size_t(upper - traj_t.begin());
    const size_t i0 = i1 - 1;

    const double t0_s = traj_t.at(i0);
    const double t1_s = traj_t.at(i1);
    const double denom = t1_s - t0_s;
    if (denom <= 0.0) {
        helios_runtime_error("ERROR (ScanMetadata::poseAt): trajectory times are not strictly increasing (traj_t[" + std::to_string(i0) + "]=" + std::to_string(t0_s) + " >= traj_t[" + std::to_string(i1) + "]=" + std::to_string(t1_s) + ").");
    }
    const double u = (t - t0_s) / denom;

    // Linear interpolation of position; SLERP of orientation.
    pos = traj_pos.at(i0) + (traj_pos.at(i1) - traj_pos.at(i0)) * float(u);
    quat = quat_slerp(traj_quat.at(i0), traj_quat.at(i1), u);
};

LiDARcloud::LiDARcloud() {

    hitgridcellcomputed = false;
    triangulationcomputed = false;
    triangulation_candidate_count = 0;
    triangulation_dropped_lmax = 0;
    triangulation_dropped_aspect = 0;
    triangulation_dropped_degenerate = 0;
    printmessages = true;
    collision_detection = nullptr;
}

LiDARcloud::~LiDARcloud(void) {
    delete collision_detection;
}

void LiDARcloud::disableMessages() {
    printmessages = false;
}

void LiDARcloud::initializeCollisionDetection(helios::Context *context) {
    if (collision_detection == nullptr) {
        collision_detection = new CollisionDetection(context);
        collision_detection->disableMessages();
    }
    // Forward any registered cancellation flag so an in-flight syntheticScan can
    // be aborted mid-trace (the ray loop in castRaysSoA polls it). Re-applied
    // here because the CD object is created lazily, after setCancelFlag().
    collision_detection->setCancelFlag(cancel_flag);
}

void LiDARcloud::setCancelFlag(volatile int *flag) {
    cancel_flag = flag;
    if (collision_detection != nullptr) {
        collision_detection->setCancelFlag(flag);
    }
}

void LiDARcloud::setSyntheticScanProgressPointer(volatile int *ptr) {
    synthetic_scan_progress = ptr;
}

void LiDARcloud::prepareUnifiedRayTracing(helios::Context *context) {
    initializeCollisionDetection(context);
    // Disable automatic BVH rebuilds for the whole batch (geometry is static during a scan) and build the BVH once. When
    // the per-scan beam fan-out is traced in chunks, this prevents a full O(P log P) BVH rebuild on every chunk.
    collision_detection->disableAutomaticBVHRebuilds();
    collision_detection->buildBVH();
}

void LiDARcloud::finishUnifiedRayTracing() {
    collision_detection->enableAutomaticBVHRebuilds();
}

void LiDARcloud::castRaysUnified(size_t total_rays, helios::vec3 *ray_origins, helios::vec3 *direction, float *hit_t, float *hit_fnorm, int *hit_ID, size_t packet_size) {
    const float miss_distance = LIDAR_RAYTRACE_MISS_T;
    constexpr uint MISS_UUID = 0xFFFFFFFFu; // sentinel written by castRaysSoA for a miss

    if (total_rays == 0) {
        return;
    }

    // Low-memory SoA cast: results are written directly into per-ray scratch arrays rather than a full-length
    // RayQuery input vector plus a HitResult output vector (which together cost ~96 bytes/ray of transient storage).
    // The primitive UUID doubles as the hit/miss flag (MISS_UUID == miss); distance/normal are reused below.
    std::vector<uint> uuid(total_rays);
    std::vector<helios::vec3> normal(total_rays);
    // hit_t is reused as the SoA distance output array (float, length total_rays) to avoid a separate allocation.
    // When the rays are grouped into coherent pulses (packet_size > 1) the packet traversal amortizes node/primitive
    // fetches across each pulse's sub-rays; results are identical to the per-ray path.
    if (packet_size > 1) {
        collision_detection->castRaysSoA_packets(ray_origins, direction, total_rays, packet_size, miss_distance, hit_t, normal.data(), uuid.data());
    } else {
        collision_detection->castRaysSoA(ray_origins, direction, total_rays, miss_distance, hit_t, normal.data(), uuid.data());
    }

    // Convert the SoA results to the LiDAR per-ray format expected by the waveform reduction.
    for (size_t i = 0; i < total_rays; i++) {
        if (uuid[i] != MISS_UUID) {
            hit_ID[i] = static_cast<int>(uuid[i]);
            // hit_t[i] already holds the hit distance (written in place by castRaysSoA).
            const helios::vec3 &ray_dir = direction[i];
            hit_fnorm[i] = ray_dir.x * normal[i].x + ray_dir.y * normal[i].y + ray_dir.z * normal[i].z;
        } else {
            hit_t[i] = miss_distance;
            hit_ID[i] = -1;
            hit_fnorm[i] = 1e6;
        }
    }
}

void LiDARcloud::performUnifiedRayTracing(helios::Context *context, size_t N, int Npulse, helios::vec3 *ray_origins, helios::vec3 *direction, float *hit_t, float *hit_fnorm, int *hit_ID) {
    // Standalone single-batch entry point (used directly by tests): prepare the BVH, cast all N*Npulse rays, then restore
    // automatic rebuilds. The chunked syntheticScan path instead calls prepareUnifiedRayTracing() once and
    // castRaysUnified() per chunk to build the BVH only once across the whole scan.
    prepareUnifiedRayTracing(context);
    castRaysUnified(N * size_t(Npulse), ray_origins, direction, hit_t, hit_fnorm, hit_ID, size_t(Npulse));
    finishUnifiedRayTracing();
}

float LiDARcloud::applyRangeIntensityCorrection(float intensity, float distance) {
    // Helios reports RANGE-NORMALIZED intensity: the range-independent return amplitude rho*cos(theta), as if the
    // geometric 1/R^2 loss of the LiDAR range equation had been measured and then divided back out. Equivalently,
    // the physical raw return rho*cos(theta)/R^2 is multiplied by R^2 to remove the range dependence:
    //
    //     I_norm = (rho*cos(theta) / R^2) * R^2 = rho*cos(theta)
    //
    // Because the synthetic intensity is generated directly as rho*cos(theta) (no 1/R^2 loss is ever applied), the
    // two operations cancel and the normalization is the identity on the value. This helper makes that contract
    // explicit and is the single place to change if the raw (range-dependent) convention is ever desired instead.
    // The partial-footprint (point-target) attenuation of sub-footprint returns (in multi-return mode) is carried by the
    // fraction of beam sub-rays that strike the target and is intentionally retained (it is a target property, not
    // a range-geometry loss). The distance argument is accepted for interface symmetry and future raw-mode use.
    (void) distance;
    return intensity;
}

void LiDARcloud::enableMessages() {
    printmessages = true;
}

void LiDARcloud::setProgressCallback(std::function<void(float, const std::string &)> callback) {
    progress_callback = std::move(callback);
}

void LiDARcloud::setSyntheticScanMemoryBudget(size_t bytes) {
    if (bytes == 0) {
        helios_runtime_error("ERROR (LiDARcloud::setSyntheticScanMemoryBudget): the memory budget must be greater than zero.");
    }
    synthetic_scan_memory_budget_bytes = bytes;
}

size_t LiDARcloud::getSyntheticScanMemoryBudget() const {
    return synthetic_scan_memory_budget_bytes;
}

bool LiDARcloud::anyScanMoving() const {
    for (const auto &scan: scans) {
        if (scan.isMoving) {
            return true;
        }
    }
    return false;
}

void LiDARcloud::validateRayDirections() {

    // This validation reconstructs each hit's direction from the single scan origin, which is not meaningful for a
    // moving-platform scan (each pulse has its own origin). Fail fast rather than report spurious mismatches.
    if (anyScanMoving()) {
        helios_runtime_error("ERROR (LiDARcloud::validateRayDirections): ray-direction validation is not supported for moving-platform scans (see addScanMoving), because the per-pulse origins make a single-origin direction check meaningless.");
    }

    // Check every hit whose scan-grid cell is known (carried as "row"/"column" hit data, as written by a loader whose
    // ASCII_format declares those columns) against the direction the nominal grid predicts for that cell. A synthetic
    // scan records the beam direction rather than a grid cell, so its hits are skipped.
    // This is the consistency check between ScanMetadata::rc2direction() and the directions actually recorded; a
    // mismatch means the two have drifted apart and the (row,column) mapping can no longer be trusted.
    for (uint r = 0; r < getHitCount(); r++) {

        if (!doesHitDataExist(r, "row") || !doesHitDataExist(r, "column")) {
            continue;
        }

        const uint scanID = getHitScanID(r);
        const double row = getHitData(r, "row");
        const double column = getHitData(r, "column");
        if (!std::isfinite(row) || !std::isfinite(column)) {
            continue;
        }

        const SphericalCoord nominal = scans.at(scanID).rc2direction(uint(std::lround(row)), uint(std::lround(column)));
        const SphericalCoord actual = getHitRaydir(r);

        // Compare the unit direction vectors rather than the angles, so the comparison is free of the 2pi azimuth
        // branch cut and of the azimuth's degeneracy at the poles.
        const vec3 v_nominal = sphere2cart(nominal);
        const vec3 v_actual = sphere2cart(make_SphericalCoord(1.f, actual.elevation, actual.azimuth));
        const float angular_error = std::acos(std::max(-1.f, std::min(1.f, v_nominal * v_actual)));

        // The synthetic raster sweep drifts the azimuth by one column step across each zenith column, so a hit may sit
        // up to a full cell away from its nominal cell center. Flag only departures well beyond that.
        const uint Nphi_scan = scans.at(scanID).Nphi;
        const uint Ntheta_scan = scans.at(scanID).Ntheta;
        const float cell_phi = (Nphi_scan > 1) ? (scans.at(scanID).phiMax - scans.at(scanID).phiMin) / float(Nphi_scan - 1) : 0.f;
        const float cell_theta = (Ntheta_scan > 1) ? (scans.at(scanID).thetaMax - scans.at(scanID).thetaMin) / float(Ntheta_scan - 1) : 0.f;
        const float tolerance = 2.f * std::max(std::fabs(cell_phi), std::fabs(cell_theta)) + 1e-4f;

        if (angular_error > tolerance) {
            helios_runtime_error("ERROR (LiDARcloud::validateRayDirections): hit #" + std::to_string(r) + " of scan #" + std::to_string(scanID) + " has a recorded direction that is " + std::to_string(angular_error) +
                                 " radians from the direction its scan-grid cell (row=" + std::to_string(int(std::lround(row))) + ", column=" + std::to_string(int(std::lround(column))) +
                                 ") maps to. The recorded directions and the (row,column) grid mapping disagree; check that the scan's Ntheta/Nphi and angular ranges match the data.");
        }
    }
}

uint LiDARcloud::getScanCount() const {
    return scans.size();
}

uint LiDARcloud::addScan(ScanMetadata &newscan) {

    float epsilon = 1e-5;

    if (newscan.thetaMin < 0) {
        std::cerr << "WARNING (LiDARcloud::addScan): Specified scan minimum zenith angle of " << newscan.thetaMin << " is less than 0. Truncating to 0." << std::endl;
        newscan.thetaMin = 0;
    }
    if (newscan.phiMin < 0) {
        std::cerr << "WARNING (LiDARcloud::addScan): Specified scan minimum azimuth angle of " << newscan.phiMin << " is less than 0. Truncating to 0." << std::endl;
        newscan.phiMin = 0;
    }
    if (newscan.thetaMax > M_PI + epsilon) {
        std::cerr << "WARNING (LiDARcloud::addScan): Specified scan maximum zenith angle of " << newscan.thetaMax << " is greater than pi. Setting thetaMin to 0 and truncating thetaMax to pi. Did you mistakenly use degrees instead of radians?"
                  << std::endl;
        newscan.thetaMax = M_PI;
        newscan.thetaMin = 0;
    }
    // Only the static raster path has a physically-bounded azimuth sweep where phiMax >> 2pi signals a degrees/radians
    // mistake. A spinning multibeam scan legitimately encodes phiMax = n_revolutions*2pi (many multiples of 2pi), and a
    // moving raster scan may sweep an arbitrary azimuth, so the warning is gated to SCAN_MODE_STATIC_RASTER.
    if (newscan.scanMode == SCAN_MODE_STATIC_RASTER && newscan.phiMax > 4.f * M_PI + epsilon) {
        std::cerr << "WARNING (LiDARcloud::addScan): Specified scan maximum azimuth angle of " << newscan.phiMax << " is greater than 2pi. Did you mistakenly use degrees instead of radians?" << std::endl;
    }

    scans.emplace_back(newscan);
    invalidateScanIndex();

    return scans.size() - 1;
}

uint LiDARcloud::addScanMoving(ScanMetadata scan, const std::vector<double> &traj_t, const std::vector<vec3> &traj_pos, const std::vector<vec4> &traj_quat, const vec3 &lever_arm, const vec3 &boresight_rpy, float pulse_rate_hz, double t0) {

    const size_t M = traj_t.size();
    if (M == 0) {
        helios_runtime_error("ERROR (LiDARcloud::addScanMoving): the trajectory is empty. At least one pose sample is required.");
    }
    if (traj_pos.size() != M || traj_quat.size() != M) {
        helios_runtime_error("ERROR (LiDARcloud::addScanMoving): trajectory arrays have inconsistent lengths (traj_t=" + std::to_string(M) + ", traj_pos=" + std::to_string(traj_pos.size()) + ", traj_quat=" + std::to_string(traj_quat.size()) +
                             "). All three must have the same number of samples.");
    }
    for (size_t k = 1; k < M; k++) {
        if (traj_t.at(k) <= traj_t.at(k - 1)) {
            helios_runtime_error("ERROR (LiDARcloud::addScanMoving): trajectory times must be strictly increasing, but traj_t[" + std::to_string(k - 1) + "]=" + std::to_string(traj_t.at(k - 1)) + " >= traj_t[" + std::to_string(k) + "]=" +
                                 std::to_string(traj_t.at(k)) + ".");
        }
    }
    // Reject non-finite trajectory data up front: a single NaN/inf would otherwise propagate silently through the SLERP
    // interpolation and produce NaN origins/directions for a whole range of pulses. Quaternions must also be non-zero so
    // they can be normalized.
    for (size_t k = 0; k < M; k++) {
        if (!std::isfinite(traj_t.at(k))) {
            helios_runtime_error("ERROR (LiDARcloud::addScanMoving): trajectory time traj_t[" + std::to_string(k) + "] is not finite (NaN or infinity).");
        }
        const helios::vec3 &p = traj_pos.at(k);
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
            helios_runtime_error("ERROR (LiDARcloud::addScanMoving): trajectory position traj_pos[" + std::to_string(k) + "] is not finite (NaN or infinity).");
        }
        const helios::vec4 &q = traj_quat.at(k);
        if (!std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z) || !std::isfinite(q.w)) {
            helios_runtime_error("ERROR (LiDARcloud::addScanMoving): trajectory quaternion traj_quat[" + std::to_string(k) + "] is not finite (NaN or infinity).");
        }
        if (q.magnitude() < 1e-6f) {
            helios_runtime_error("ERROR (LiDARcloud::addScanMoving): trajectory quaternion traj_quat[" + std::to_string(k) + "] has near-zero magnitude and cannot be normalized to a valid rotation.");
        }
    }
    if (!std::isfinite(t0)) {
        helios_runtime_error("ERROR (LiDARcloud::addScanMoving): t0 must be finite, but a non-finite value was provided.");
    }
    if (pulse_rate_hz <= 0.f) {
        helios_runtime_error("ERROR (LiDARcloud::addScanMoving): pulse_rate_hz must be greater than 0, but " + std::to_string(pulse_rate_hz) + " was provided.");
    }
    // Trajectory replaces scanTilt: the static roll/pitch/yaw tilt is incompatible with a trajectory-driven attitude.
    if (scan.scanTilt_roll != 0.f || scan.scanTilt_pitch != 0.f || scan.scanTilt_azimuth != 0.f) {
        helios_runtime_error("ERROR (LiDARcloud::addScanMoving): the scan specifies a non-zero static tilt (scanTilt_roll/pitch/azimuth), which is not applied for moving-platform scans. Platform attitude must be supplied entirely "
                             "through the trajectory quaternions and the boresight; leave the static tilt at zero.");
    }

    scan.isMoving = true;
    scan.traj_t = traj_t;
    scan.traj_pos = traj_pos;
    scan.traj_quat = traj_quat;
    scan.lever_arm = lever_arm;
    scan.boresight_rpy = boresight_rpy;
    scan.pulse_period = 1.0 / double(pulse_rate_hz);
    scan.t0 = t0;
    // The trajectory supplies position; the static origin field is unused for moving scans.
    scan.origin = traj_pos.front();

    return addScan(scan);
}

uint LiDARcloud::addScanMoving(ScanMetadata scan, const std::vector<double> &traj_t, const std::vector<vec3> &traj_pos, const std::vector<vec3> &traj_rpy, const vec3 &lever_arm, const vec3 &boresight_rpy, float pulse_rate_hz, double t0) {

    // Convert the per-sample roll/pitch/yaw Euler angles to Hamilton body->world quaternions (intrinsic Z-Y-X, the same
    // convention used for the boresight), then delegate to the quaternion overload so all validation lives in one place.
    // The length check is duplicated here only so the error message names traj_rpy rather than the converted traj_quat.
    if (traj_rpy.size() != traj_t.size()) {
        helios_runtime_error("ERROR (LiDARcloud::addScanMoving): trajectory arrays have inconsistent lengths (traj_t=" + std::to_string(traj_t.size()) + ", traj_rpy=" + std::to_string(traj_rpy.size()) + "). All trajectory arrays must have the same number of samples.");
    }

    std::vector<vec4> traj_quat;
    traj_quat.reserve(traj_rpy.size());
    for (const vec3 &rpy: traj_rpy) {
        traj_quat.push_back(quat_from_rpy(rpy.x, rpy.y, rpy.z));
    }

    return addScanMoving(scan, traj_t, traj_pos, traj_quat, lever_arm, boresight_rpy, pulse_rate_hz, t0);
}

uint LiDARcloud::addScanSpinning(const std::vector<float> &beamElevationAngles, float azimuthStep_rad, float pulse_rate_hz, const std::vector<double> &traj_t, const std::vector<vec3> &traj_pos, const std::vector<vec4> &traj_quat,
                                 const vec3 &lever_arm, const vec3 &boresight_rpy, float exitDiameter, float beamDivergence, float rangeNoiseStdDev, float angleNoiseStdDev, const std::vector<std::string> &columnFormat, double t0) {

    // Physical-parameter setup for a continuously-spinning multibeam sensor. The caller supplies the instrument's
    // channel elevations, azimuth resolution, and PRF; the internal Ntheta x Nphi grid, rotation rate, and revolution
    // count are derived here so the caller never hand-flattens the instrument into a raster grid. The heavy lifting
    // (per-pulse time/pose, validation) is delegated to addScanMoving once the grid is built.

    if (beamElevationAngles.empty()) {
        helios_runtime_error("ERROR (LiDARcloud::addScanSpinning): beamElevationAngles is empty. A spinning multibeam sensor requires at least one channel.");
    }
    if (azimuthStep_rad <= 0.f) {
        helios_runtime_error("ERROR (LiDARcloud::addScanSpinning): azimuthStep_rad must be greater than 0, but " + std::to_string(azimuthStep_rad) + " was provided.");
    }
    if (pulse_rate_hz <= 0.f) {
        helios_runtime_error("ERROR (LiDARcloud::addScanSpinning): pulse_rate_hz must be greater than 0, but " + std::to_string(pulse_rate_hz) + " was provided.");
    }
    const size_t M = traj_t.size();
    if (M == 0) {
        helios_runtime_error("ERROR (LiDARcloud::addScanSpinning): the trajectory is empty. At least one pose sample is required (a stationary capture is expressed as two coincident poses separated by the acquisition duration).");
    }
    // Validate the trajectory array lengths here, before traj_pos.front() is used to seed the ScanMetadata origin below.
    // addScanMoving() also validates these, but it runs only after that dereference, so an empty/short traj_pos would be
    // undefined behavior rather than a clear error. Fail fast with an actionable message instead.
    if (traj_pos.size() != M || traj_quat.size() != M) {
        helios_runtime_error("ERROR (LiDARcloud::addScanSpinning): trajectory arrays have inconsistent lengths (traj_t=" + std::to_string(M) + ", traj_pos=" + std::to_string(traj_pos.size()) + ", traj_quat=" + std::to_string(traj_quat.size()) +
                             "). All trajectory arrays must have the same number of samples.");
    }

    // Convert per-channel elevation (above horizon) to the zenith convention used internally (0 = up, pi/2 = horizontal).
    std::vector<float> beamZenithAngles;
    beamZenithAngles.reserve(beamElevationAngles.size());
    for (float elevation: beamElevationAngles) {
        beamZenithAngles.push_back(0.5f * float(M_PI) - elevation);
    }

    const uint channels = uint(beamZenithAngles.size());
    // Round to an integer number of azimuth steps per revolution and use the exact dphi = 2pi/steps_per_rev so the
    // sampling closes the circle perfectly regardless of the requested step.
    const uint steps_per_rev = uint(std::lround(2.0 * M_PI / double(azimuthStep_rad)));
    if (steps_per_rev == 0) {
        helios_runtime_error("ERROR (LiDARcloud::addScanSpinning): azimuthStep_rad=" + std::to_string(azimuthStep_rad) + " is larger than 2pi, which yields zero azimuth steps per revolution. Use a finer azimuth resolution.");
    }

    const double duration = traj_t.back() - traj_t.front();
    if (duration <= 0.0) {
        helios_runtime_error("ERROR (LiDARcloud::addScanSpinning): the trajectory duration (traj_t.back() - traj_t.front() = " + std::to_string(duration) + ") must be greater than 0.");
    }

    const double rotation_rate = double(pulse_rate_hz) / (double(channels) * double(steps_per_rev)); // revolutions per second
    const double n_revolutions = rotation_rate * duration;
    const uint Nphi = uint(std::lround(double(steps_per_rev) * n_revolutions));
    if (Nphi == 0) {
        helios_runtime_error("ERROR (LiDARcloud::addScanSpinning): the derived azimuth-step count is zero (PRF=" + std::to_string(pulse_rate_hz) + " Hz over a " + std::to_string(duration) +
                             " s trajectory yields less than one azimuth step). Increase the PRF, the trajectory duration, or the azimuth resolution.");
    }

    // Build a spinning-multibeam ScanMetadata. phiMax encodes the full multi-revolution sweep (n_revolutions*2pi); the
    // ray generator and rc2direction/direction2rc use the periodic convention (dphi = phiMax/Nphi) so this closes correctly.
    ScanMetadata scan(traj_pos.front(), beamZenithAngles, Nphi, 0.f, float(n_revolutions * 2.0 * M_PI), exitDiameter, beamDivergence, rangeNoiseStdDev, angleNoiseStdDev, columnFormat);
    scan.scanMode = SCAN_MODE_SPINNING;
    scan.steps_per_rev = steps_per_rev;
    scan.rotation_rate = rotation_rate;
    scan.n_revolutions = n_revolutions;

    return addScanMoving(scan, traj_t, traj_pos, traj_quat, lever_arm, boresight_rpy, pulse_rate_hz, t0);
}

uint LiDARcloud::addScanSpinning(const std::vector<float> &beamElevationAngles, float azimuthStep_rad, float pulse_rate_hz, const std::vector<double> &traj_t, const std::vector<vec3> &traj_pos, const std::vector<vec3> &traj_rpy,
                                 const vec3 &lever_arm, const vec3 &boresight_rpy, float exitDiameter, float beamDivergence, float rangeNoiseStdDev, float angleNoiseStdDev, const std::vector<std::string> &columnFormat, double t0) {

    // Convert the per-sample roll/pitch/yaw Euler angles to quaternions, then delegate to the quaternion overload.
    if (traj_rpy.size() != traj_t.size()) {
        helios_runtime_error("ERROR (LiDARcloud::addScanSpinning): trajectory arrays have inconsistent lengths (traj_t=" + std::to_string(traj_t.size()) + ", traj_rpy=" + std::to_string(traj_rpy.size()) + "). All trajectory arrays must have the same number of samples.");
    }

    std::vector<vec4> traj_quat;
    traj_quat.reserve(traj_rpy.size());
    for (const vec3 &rpy: traj_rpy) {
        traj_quat.push_back(quat_from_rpy(rpy.x, rpy.y, rpy.z));
    }

    return addScanSpinning(beamElevationAngles, azimuthStep_rad, pulse_rate_hz, traj_t, traj_pos, traj_quat, lever_arm, boresight_rpy, exitDiameter, beamDivergence, rangeNoiseStdDev, angleNoiseStdDev, columnFormat, t0);
}

uint LiDARcloud::addScanMovingRaster(uint Ntheta, float thetaMin, float thetaMax, uint Nphi, float phiMin, float phiMax, float pulse_rate_hz, const std::vector<double> &traj_t, const std::vector<vec3> &traj_pos,
                                     const std::vector<vec4> &traj_quat, const vec3 &lever_arm, const vec3 &boresight_rpy, float exitDiameter, float beamDivergence, float rangeNoiseStdDev, float angleNoiseStdDev,
                                     const std::vector<std::string> &columnFormat, double t0) {

    // Non-spinning sensor on a moving platform: the caller specifies the per-frame angular fan and the trajectory, and
    // addScanMoving derives the per-pulse time sampling. This is a thin convenience over the low-level addScanMoving so
    // the caller does not pre-build a ScanMetadata; it additionally stamps the SCAN_MODE_MOVING_RASTER descriptor.
    ScanMetadata scan(traj_pos.empty() ? make_vec3(0, 0, 0) : traj_pos.front(), Ntheta, thetaMin, thetaMax, Nphi, phiMin, phiMax, exitDiameter, beamDivergence, rangeNoiseStdDev, angleNoiseStdDev, columnFormat);
    scan.scanMode = SCAN_MODE_MOVING_RASTER;

    return addScanMoving(scan, traj_t, traj_pos, traj_quat, lever_arm, boresight_rpy, pulse_rate_hz, t0);
}

uint LiDARcloud::addScanRisley(const std::vector<RisleyPrism> &prisms, double refractive_index_air, float pulse_rate_hz, const std::vector<double> &traj_t, const std::vector<vec3> &traj_pos, const std::vector<vec4> &traj_quat,
                               const vec3 &lever_arm, const vec3 &boresight_rpy, float exitDiameter, float beamDivergence, float rangeNoiseStdDev, float angleNoiseStdDev, const std::vector<std::string> &columnFormat, double t0) {

    // Physical-parameter setup for a rotating-Risley-prism (Livox-style rosette) sensor. The caller supplies the prism stack
    // and PRF; the pulse count Npulses is derived from the PRF and the trajectory duration, and the scan is stored as an
    // Ntheta=1, Nphi=Npulses table (one beam direction per pulse). The heavy lifting (per-pulse time/pose, trajectory
    // validation) is delegated to addScanMoving once the single-row grid is built.

    if (prisms.empty()) {
        helios_runtime_error("ERROR (LiDARcloud::addScanRisley): the prism stack is empty. A Risley-prism scanner requires at least one rotating wedge prism (a Livox-style sensor uses two counter-rotating prisms).");
    }
    if (pulse_rate_hz <= 0.f) {
        helios_runtime_error("ERROR (LiDARcloud::addScanRisley): pulse_rate_hz must be greater than 0, but " + std::to_string(pulse_rate_hz) + " was provided.");
    }
    if (refractive_index_air <= 0.0) {
        helios_runtime_error("ERROR (LiDARcloud::addScanRisley): refractive_index_air must be greater than 0, but " + std::to_string(refractive_index_air) + " was provided.");
    }
    for (size_t k = 0; k < prisms.size(); k++) {
        if (prisms.at(k).refractive_index <= 0.0) {
            helios_runtime_error("ERROR (LiDARcloud::addScanRisley): prism " + std::to_string(k) + " has a non-positive refractive index (" + std::to_string(prisms.at(k).refractive_index) + ").");
        }
    }
    const size_t M = traj_t.size();
    if (M == 0) {
        helios_runtime_error("ERROR (LiDARcloud::addScanRisley): the trajectory is empty. At least one pose sample is required (a stationary capture is expressed as two coincident poses separated by the acquisition duration).");
    }
    // Validate the trajectory array lengths here, before traj_pos.front() is used to seed the ScanMetadata origin below.
    // addScanMoving() also validates these, but it runs only after that dereference, so an empty/short traj_pos would be
    // undefined behavior rather than a clear error. Fail fast with an actionable message instead.
    if (traj_pos.size() != M || traj_quat.size() != M) {
        helios_runtime_error("ERROR (LiDARcloud::addScanRisley): trajectory arrays have inconsistent lengths (traj_t=" + std::to_string(M) + ", traj_pos=" + std::to_string(traj_pos.size()) + ", traj_quat=" + std::to_string(traj_quat.size()) +
                             "). All trajectory arrays must have the same number of samples.");
    }

    const double duration = traj_t.back() - traj_t.front();
    if (duration <= 0.0) {
        helios_runtime_error("ERROR (LiDARcloud::addScanRisley): the trajectory duration (traj_t.back() - traj_t.front() = " + std::to_string(duration) + ") must be greater than 0.");
    }

    // One pulse per firing of the PRF over the acquisition. Stored as a single-row (Ntheta=1) table so the existing pulse
    // ordinal k = Ntheta*column + row collapses to k = column = pulse index, and every per-pulse quantity (time, origin) is
    // derived exactly as for any other moving scan.
    const uint Npulses = uint(std::lround(double(pulse_rate_hz) * duration));
    if (Npulses == 0) {
        helios_runtime_error("ERROR (LiDARcloud::addScanRisley): the derived pulse count is zero (PRF=" + std::to_string(pulse_rate_hz) + " Hz over a " + std::to_string(duration) +
                             " s trajectory yields less than one pulse). Increase the PRF or the trajectory duration.");
    }

    // Build the single-row Risley-prism ScanMetadata, then attach the prism stack. The angular bounds are not used for ray
    // generation (the Risley branch of the ray generator computes each direction from the prism optics), but are populated
    // with the emergent circular field of view so range queries and bounding logic stay meaningful. The maximum half-angle is
    // estimated by sampling the rosette - the field of view is an emergent property of the optics, not an input.
    ScanMetadata scan(traj_pos.front(), 1u, 0.f, float(M_PI), Npulses, 0.f, float(2.0 * M_PI), exitDiameter, beamDivergence, rangeNoiseStdDev, angleNoiseStdDev, columnFormat);
    scan.scanPattern = SCAN_PATTERN_RISLEY_PRISM;
    scan.scanMode = SCAN_MODE_RISLEY_PRISM;
    scan.risley_prisms = prisms;
    scan.risley_refractive_index_air = refractive_index_air;
    scan.pulse_period = 1.0 / double(pulse_rate_hz); // set early so risleyBodyDirection() below uses the real per-pulse time

    // Estimate the emergent circular field of view by sampling the rosette over a bounded number of pulses, then set the
    // zenith bounds to a cone of that half-angle about the optical axis (+y, zenith pi/2). Clamped to [0, pi].
    const size_t Nsample = std::min<size_t>(Npulses, 20000);
    float max_halfangle = 0.f;
    for (size_t k = 0; k < Nsample; k++) {
        helios::vec3 dir = risleyBodyDirection(scan, k);
        float halfangle = std::acos(std::max(-1.f, std::min(1.f, dir.y))); // angle from the +y optical axis
        if (halfangle > max_halfangle) {
            max_halfangle = halfangle;
        }
    }
    scan.thetaMin = std::max(0.f, 0.5f * float(M_PI) - max_halfangle);
    scan.thetaMax = std::min(float(M_PI), 0.5f * float(M_PI) + max_halfangle);

    return addScanMoving(scan, traj_t, traj_pos, traj_quat, lever_arm, boresight_rpy, pulse_rate_hz, t0);
}

uint LiDARcloud::addScanRisley(const std::vector<RisleyPrism> &prisms, double refractive_index_air, float pulse_rate_hz, const std::vector<double> &traj_t, const std::vector<vec3> &traj_pos, const std::vector<vec3> &traj_rpy,
                               const vec3 &lever_arm, const vec3 &boresight_rpy, float exitDiameter, float beamDivergence, float rangeNoiseStdDev, float angleNoiseStdDev, const std::vector<std::string> &columnFormat, double t0) {

    // Convert the per-sample roll/pitch/yaw Euler angles to quaternions, then delegate to the quaternion overload.
    if (traj_rpy.size() != traj_t.size()) {
        helios_runtime_error("ERROR (LiDARcloud::addScanRisley): trajectory arrays have inconsistent lengths (traj_t=" + std::to_string(traj_t.size()) + ", traj_rpy=" + std::to_string(traj_rpy.size()) + "). All trajectory arrays must have the same number of samples.");
    }

    std::vector<vec4> traj_quat;
    traj_quat.reserve(traj_rpy.size());
    for (const vec3 &rpy: traj_rpy) {
        traj_quat.push_back(quat_from_rpy(rpy.x, rpy.y, rpy.z));
    }

    return addScanRisley(prisms, refractive_index_air, pulse_rate_hz, traj_t, traj_pos, traj_quat, lever_arm, boresight_rpy, exitDiameter, beamDivergence, rangeNoiseStdDev, angleNoiseStdDev, columnFormat, t0);
}

void LiDARcloud::addHitPoint(uint scanID, const vec3 &xyz, const SphericalCoord &direction) {

    // default color
    RGBcolor color = make_RGBcolor(1, 0, 0);

    // empty data
    std::map<std::string, double> data;

    addHitPoint(scanID, xyz, direction, color, data);
}

void LiDARcloud::addHitPoint(uint scanID, const vec3 &xyz, const SphericalCoord &direction, const map<string, double> &data) {

    // default color
    RGBcolor color = make_RGBcolor(1, 0, 0);

    addHitPoint(scanID, xyz, direction, color, data);
}

void LiDARcloud::addHitPoint(uint scanID, const vec3 &xyz, const SphericalCoord &direction, const RGBcolor &color) {

    // empty data
    std::map<std::string, double> data;

    addHitPoint(scanID, xyz, direction, color, data);
}

// ---- HitDataColumn storage primitives ----

void LiDARcloud::HitDataColumn::resize(size_t n) {
    switch (type) {
        case HitDataType::FLOAT32:
            f32.resize(n, 0.f);
            break;
        case HitDataType::INT32:
            i32.resize(n, 0);
            break;
        default:
            f64.resize(n, 0.0);
            break;
    }
    present.resize((n + 63) / 64, 0ull);
    // Bits above the new length must be clear so a later growth starts absent.
    if (n % 64 != 0 && !present.empty()) {
        present.back() &= (1ull << (n % 64)) - 1ull;
    }
    length = n;
}

void LiDARcloud::HitDataColumn::reserve(size_t n) {
    switch (type) {
        case HitDataType::FLOAT32:
            f32.reserve(n);
            break;
        case HitDataType::INT32:
            i32.reserve(n);
            break;
        default:
            f64.reserve(n);
            break;
    }
    present.reserve((n + 63) / 64);
}

void LiDARcloud::HitDataColumn::setPresentRange(size_t first, size_t count) {
    if (count == 0) {
        return;
    }
    const size_t last = first + count - 1;
    size_t w0 = first >> 6, w1 = last >> 6;
    if (w0 == w1) {
        const uint64_t lo = ~0ull << (first & 63);
        const uint64_t hi = ~0ull >> (63 - (last & 63));
        present[w0] |= (lo & hi);
        return;
    }
    present[w0] |= ~0ull << (first & 63);
    for (size_t w = w0 + 1; w < w1; w++) {
        present[w] = ~0ull;
    }
    present[w1] |= ~0ull >> (63 - (last & 63));
}

void LiDARcloud::HitDataColumn::widenToFloat64() {
    if (type == HitDataType::FLOAT64) {
        return;
    }
    std::vector<double> wide;
    wide.reserve(type == HitDataType::FLOAT32 ? f32.capacity() : i32.capacity()); // keep any reserveHitPoints() headroom
    wide.resize(length);
    if (type == HitDataType::FLOAT32) {
        for (size_t i = 0; i < length; i++) {
            wide[i] = double(f32[i]);
        }
        std::vector<float>().swap(f32);
    } else {
        for (size_t i = 0; i < length; i++) {
            wide[i] = double(i32[i]);
        }
        std::vector<int32_t>().swap(i32);
    }
    f64.swap(wide);
    type = HitDataType::FLOAT64;
}

void LiDARcloud::HitDataColumn::swapAndPop(size_t i) {
    const size_t last = length - 1;
    if (i != last) {
        set(i, get(last));
        if (isPresent(last)) {
            setPresent(i);
        } else {
            clearPresent(i);
        }
    }
    resize(last);
}

void LiDARcloud::HitDataColumn::eraseRange(size_t first, size_t count) {
    if (count == 0) {
        return;
    }
    const size_t n = length;
    switch (type) {
        case HitDataType::FLOAT32:
            f32.erase(f32.begin() + std::ptrdiff_t(first), f32.begin() + std::ptrdiff_t(first + count));
            break;
        case HitDataType::INT32:
            i32.erase(i32.begin() + std::ptrdiff_t(first), i32.begin() + std::ptrdiff_t(first + count));
            break;
        default:
            f64.erase(f64.begin() + std::ptrdiff_t(first), f64.begin() + std::ptrdiff_t(first + count));
            break;
    }
    // Shift the presence bits above the hole down by `count`. Rows above the erased range are the
    // tail; for a tail erase (the streaming drain) this loop is empty.
    for (size_t src = first + count, dst = first; src < n; src++, dst++) {
        if (isPresent(src)) {
            setPresent(dst);
        } else {
            clearPresent(dst);
        }
    }
    length = n; // resize() masks the bits above the new length
    resize(n - count);
}

void LiDARcloud::HitDataColumn::releaseStorage() {
    if (length != 0) {
        helios_runtime_error("ERROR (LiDARcloud::HitDataColumn::releaseStorage): the column still holds " + std::to_string(length) + " rows.");
    }
    std::vector<double>().swap(f64);
    std::vector<float>().swap(f32);
    std::vector<int32_t>().swap(i32);
    std::vector<uint64_t>().swap(present);
}

HitDataType LiDARcloud::defaultHitDataType(const std::string &label) {
    // The starting type of an implicitly created column, for the standard labels the plug-in itself produces. It is
    // only a starting point: such a column widens to double on the first value it does not hold exactly (see
    // prepareHitDataColumn), so no caller ever reads back a different value than it stored. Labels whose values
    // routinely need a double from the outset -- timestamps, pulse ids that pass 2^31, projected coordinates such
    // as a UTM easting -- start as doubles, as does every label the plug-in does not recognize.
    static const std::unordered_map<std::string, HitDataType> registry = {
            {"target_index", HitDataType::INT32},  {"target_count", HitDataType::INT32},         {"is_miss", HitDataType::INT32},     {"nRaysHit", HitDataType::INT32},
            {"channel", HitDataType::INT32},       {"gapfillMisses_code", HitDataType::INT32},   {"row", HitDataType::INT32},         {"column", HitDataType::INT32},
            {"intensity", HitDataType::FLOAT32},   {"distance", HitDataType::FLOAT32},           {"deviation", HitDataType::FLOAT32}, {"echo_width", HitDataType::FLOAT32},
            {"reflectance", HitDataType::FLOAT32}, {"reflectivity_lidar", HitDataType::FLOAT32}, {"pulse_id", HitDataType::FLOAT64},  {"origin_x", HitDataType::FLOAT64},
            {"origin_y", HitDataType::FLOAT64},    {"origin_z", HitDataType::FLOAT64},           {"timestamp", HitDataType::FLOAT64},
    };
    auto it = registry.find(label);
    return it == registry.end() ? HitDataType::FLOAT64 : it->second;
}

void LiDARcloud::throwHitDataDoesNotFit(const std::string &label, HitDataType type, double value) const {
    std::ostringstream shown;
    shown << std::setprecision(17) << value;
    const std::string kind = (type == HitDataType::INT32) ? "a 32-bit integer" : "a 32-bit float";
    const std::string cannot = (type == HitDataType::INT32) ? " is not an integer in the 32-bit range" : " is outside the range of a float";
    helios_runtime_error("ERROR (LiDARcloud): hit data label ``" + label + "'' was created as " + kind + " column with createHitDataColumn(), and the value " + shown.str() + cannot + ". Create the column as createHitDataColumn(\"" + label +
                         "\", HitDataType::FLOAT64) before adding any hit data, or do not create it explicitly (an automatically typed column widens to hold any value).");
}

void LiDARcloud::prepareHitDataColumn(size_t slot, double value) {
    HitDataColumn &column = hit_data_columns[slot];
    if (column.accepts(value)) {
        return;
    }
    if (column.explicit_type) {
        throwHitDataDoesNotFit(hit_data_labels[slot], column.type, value);
    }
    column.widenToFloat64();
}

void LiDARcloud::rejectHitDataForIngest(const std::map<std::string, double> &data) const {
    for (const auto &kv: data) {
        if (std::isnan(kv.second)) {
            continue; // absent
        }
        auto it = hit_data_label_index.find(kv.first);
        if (it == hit_data_label_index.end()) {
            continue; // a new column is typed implicitly and widens as needed
        }
        const HitDataColumn &column = hit_data_columns[it->second];
        if (column.explicit_type && !column.accepts(kv.second)) {
            throwHitDataDoesNotFit(kv.first, column.type, kv.second);
        }
    }
}

size_t LiDARcloud::getOrCreateHitDataColumn(const std::string &label) {
    auto it = hit_data_label_index.find(label);
    if (it != hit_data_label_index.end()) {
        return it->second;
    }
    // New label: create a column back-filled "absent" for all hits that already exist, so the column
    // stays length-aligned with `hits`. In practice the synthetic scan inserts every standard label on
    // the first hit, so this back-fill is empty; only labels introduced mid-cloud (e.g. gapfill codes)
    // pay an O(N) fill, and there are only a handful of those.
    const size_t slot = hit_data_labels.size();
    hit_data_labels.push_back(label);
    hit_data_label_index[label] = slot;
    hit_data_columns.emplace_back(defaultHitDataType(label));
    hit_data_columns.back().resize(hits.size());
    // A column created after reserveHitPoints() would otherwise start at exactly hits.size() capacity and
    // reallocate its way up on its own; match whatever `hits` is already reserved for.
    if (hits.capacity() > hits.size()) {
        hit_data_columns.back().reserve(hits.capacity());
    }
    return slot;
}

void LiDARcloud::createHitDataColumn(const char *label, HitDataType type) {
    const std::string key(label);
    auto it = hit_data_label_index.find(key);
    if (it != hit_data_label_index.end()) {
        HitDataColumn &column = hit_data_columns[it->second];
        if (column.type == type) {
            column.explicit_type = true;
            return;
        }
        if (type == HitDataType::FLOAT64 && !column.explicit_type) {
            column.widenToFloat64(); // lossless
            column.explicit_type = true;
            return;
        }
        helios_runtime_error("ERROR (LiDARcloud::createHitDataColumn): a column for label ``" + key +
                             "'' already exists with a different storage type. The type is fixed when the column is created, so call createHitDataColumn() before any hit data is added under that label.");
    }
    const size_t slot = hit_data_labels.size();
    hit_data_labels.push_back(key);
    hit_data_label_index[key] = slot;
    hit_data_columns.emplace_back(type);
    hit_data_columns.back().explicit_type = true;
    hit_data_columns.back().resize(hits.size());
    if (hits.capacity() > hits.size()) {
        hit_data_columns.back().reserve(hits.capacity());
    }
}

HitDataType LiDARcloud::getHitDataType(const char *label) const {
    auto it = hit_data_label_index.find(label);
    if (it == hit_data_label_index.end()) {
        helios_runtime_error("ERROR (LiDARcloud::getHitDataType): no hit data column exists for label ``" + std::string(label) + "''.");
    }
    return hit_data_columns[it->second].type;
}

void LiDARcloud::deleteHitData(const char *label) {
    const std::string key(label);
    auto it = hit_data_label_index.find(key);
    if (it == hit_data_label_index.end()) {
        helios_runtime_error("ERROR (LiDARcloud::deleteHitData): no hit data column exists for label ``" + key + "''.");
    }

    // Synthesized misses report some labels from their scan-grid cell rather than from a column (see virtualMissData).
    // Those they merely annotate are switched off with the column; those that define them cannot go while they exist.
    const bool defines_misses = (key == "is_miss" || key == "row" || key == "column" || key == "nRaysHit");
    const bool is_origin = (key == "origin_x" || key == "origin_y" || key == "origin_z");
    for (uint s = 0; s < uint(virtual_misses.size()); s++) {
        VirtualMissSet &vm = virtual_misses[s];
        if (!vm.active) {
            continue;
        }
        if (defines_misses || (is_origin && vm.moving)) {
            helios_runtime_error("ERROR (LiDARcloud::deleteHitData): cannot remove hit data ``" + key + "'': scan " + std::to_string(s) +
                                 " has misses synthesized by gapfillMisses(), which are defined by this label. Remove it before gap-filling, or not at all.");
        }
    }
    for (VirtualMissSet &vm: virtual_misses) {
        if (key == "timestamp") {
            vm.emit_timestamp = false;
            virtual_miss_generation++;
        } else if (key == "gapfillMisses_code") {
            vm.add_flags = false;
            virtual_miss_generation++;
        }
    }

    const size_t slot = it->second;
    hit_data_columns.erase(hit_data_columns.begin() + std::ptrdiff_t(slot));
    hit_data_labels.erase(hit_data_labels.begin() + std::ptrdiff_t(slot));
    hit_data_label_index.clear();
    for (size_t s = 0; s < hit_data_labels.size(); s++) {
        hit_data_label_index[hit_data_labels[s]] = s;
    }
}

//! Append one hit's scalar data as a new row across all columns. The hit has already been pushed onto
//! `hits`, so its index is hits.size()-1 and every existing column is currently one element short.
void LiDARcloud::appendHitData(const std::map<std::string, double> &data) {
    const size_t i = hits.size() - 1;

    // Extend every existing column by one absent slot for this new hit.
    for (size_t s = 0; s < hit_data_columns.size(); s++) {
        hit_data_columns[s].resize(i + 1);
    }

    // Fill in the values this hit actually carries (creating new columns as needed; a column created
    // here is back-filled absent for prior hits AND already extended for this hit, since
    // getOrCreateHitDataColumn sizes a new column to hits.size()).
    // A NaN is an absent value, as in addHitPoints(). The caller has already rejected values an explicitly typed
    // column cannot take (rejectHitDataForIngest), so preparing a column here only ever widens it.
    for (const auto &kv: data) {
        if (std::isnan(kv.second)) {
            continue;
        }
        const size_t s = getOrCreateHitDataColumn(kv.first);
        prepareHitDataColumn(s, kv.second);
        HitDataColumn &column = hit_data_columns[s];
        column.set(i, kv.second);
        column.setPresent(i);
    }
}

void LiDARcloud::addHitPoint(uint scanID, const vec3 &xyz, const SphericalCoord &direction, const RGBcolor &color, const map<string, double> &data) {
    hitgridcellcomputed = false; // the new hit has not been binned into the grid

    // Every check comes before the cloud is touched, so a rejected call leaves it exactly as it was: no virtualized
    // miss collapsed into storage and no column created for a label the rejected hit carried.
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::addHitPoint): Hit point cannot be added to scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    rejectHitDataForIngest(data);
    checkHitPointCapacity(hits.size() + size_t(Nvirtual) + 1);

    // A new hit takes the next real index, which is where the virtual range currently begins; collapse
    // it first so the [real | virtual] split of the index space is preserved.
    if (Nvirtual > 0) {
        materializeVirtualMisses();
    }

    HitPoint hit(scanID, xyz, direction, color);

    hits.push_back(hit);
    appendHitData(data);
    invalidateScanIndex();
}

void LiDARcloud::addHitPoint(uint scanID, const vec3 &xyz, const int2 &row_column, const RGBcolor &color, const map<string, double> &data) {
    hitgridcellcomputed = false; // the new hit has not been binned into the grid

    // As for the other overload: validate before touching the cloud.
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::addHitPoint): Hit point cannot be added to scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    rejectHitDataForIngest(data);
    checkHitPointCapacity(hits.size() + size_t(Nvirtual) + 1);

    if (Nvirtual > 0) {
        materializeVirtualMisses();
    }

    const ScanMetadata &scan = scans[scanID]; // reference, not a per-hit copy (ScanMetadata holds vectors)
    SphericalCoord direction = scan.rc2direction(row_column.x, row_column.y);

    HitPoint hit(scanID, xyz, direction, color);

    hits.push_back(hit);
    appendHitData(data);
    invalidateScanIndex();
}

void LiDARcloud::deleteHitPoint(uint index) {

    // Deleting renumbers the real index space via swap-and-pop, which would invalidate the identity of
    // every virtualized miss addressed by an index above hits.size(). Collapse them into real storage
    // first, then delete normally.
    if (Nvirtual > 0) {
        materializeVirtualMisses();
    }


    if (index >= hits.size()) {
        cerr << "WARNING (deleteHitPoint): Hit point #" << index << " cannot be deleted from the scan because there have only been " << hits.size() << " hit points added." << endl;
        return;
    }

    // erase from vector of hits (use swap-and-pop method). The columnar scalar-data store is indexed by
    // hit position, so it must be swapped-and-popped in exact lockstep or the columns desync from the
    // surviving hits' positions/colors and silently corrupt every subsequent read/export.
    for (size_t s = 0; s < hit_data_columns.size(); s++) {
        hit_data_columns[s].swapAndPop(index);
    }

    std::swap(hits.at(index), hits.back());
    hits.pop_back();
    invalidateScanIndex();
}

size_t LiDARcloud::appendHitRows(size_t count) {
    const size_t old_n = hits.size();
    const size_t new_n = old_n + count;
    checkHitPointCapacity(new_n);
    hits.resize(new_n); // default-constructed HitPoints (gridcell=-2); the caller overwrites them
    for (size_t sl = 0; sl < hit_data_columns.size(); sl++) {
        hit_data_columns[sl].resize(new_n); // every column stays length-aligned with `hits`
    }
    invalidateScanIndex();
    return old_n;
}

void LiDARcloud::addHitPoints(uint scanID, size_t n, const double *xyz, const float *dir_spherical, const std::vector<std::string> &labels, const double *values) {

    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::addHitPoints): Hit points cannot be added to scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    if (n == 0) {
        return;
    }
    if (xyz == nullptr) {
        helios_runtime_error("ERROR (LiDARcloud::addHitPoints): the xyz array is null.");
    }
    if (!labels.empty() && values == nullptr) {
        helios_runtime_error("ERROR (LiDARcloud::addHitPoints): " + std::to_string(labels.size()) + " labels were given but the values array is null.");
    }

    // Validate the whole batch against the explicitly typed columns, and the capacity, BEFORE anything changes, so
    // a rejected chunk leaves the cloud exactly as it was (no virtualized miss collapsed, no column created).
    const size_t K = labels.size();
    for (size_t k = 0; k < K; k++) {
        auto it = hit_data_label_index.find(labels[k]);
        if (it == hit_data_label_index.end() || !hit_data_columns[it->second].explicit_type) {
            continue;
        }
        const HitDataColumn &column = hit_data_columns[it->second];
        for (size_t i = 0; i < n; i++) {
            const double v = values[i * K + k];
            if (!std::isnan(v) && !column.accepts(v)) {
                throwHitDataDoesNotFit(labels[k], column.type, v);
            }
        }
    }
    checkHitPointCapacity(hits.size() + size_t(Nvirtual) + n);

    // New hits take the next real indices, which is where the virtual range currently begins; collapse
    // it first so the [real | virtual] split of the index space is preserved (as addHitPoint does).
    if (Nvirtual > 0) {
        materializeVirtualMisses();
    }

    // Resolve (or create) every column once, and widen -- before the parallel scatter -- any implicitly typed column
    // for which this batch carries a value it does not hold exactly.
    std::vector<size_t> slot(K);
    for (size_t k = 0; k < K; k++) {
        slot[k] = getOrCreateHitDataColumn(labels[k]);
    }
    for (size_t k = 0; k < K; k++) {
        if (hit_data_columns[slot[k]].type == HitDataType::FLOAT64) {
            continue;
        }
        for (size_t i = 0; i < n; i++) {
            const double v = values[i * K + k];
            if (!std::isnan(v) && !hit_data_columns[slot[k]].accepts(v)) {
                prepareHitDataColumn(slot[k], v);
                break;
            }
        }
    }

    const size_t first = appendHitRows(n);
    const helios::vec3 origin = scans.at(scanID).origin;

    // Values scatter in parallel (distinct rows); presence bits are packed 64 rows to a word and are
    // therefore set serially afterwards.
#pragma omp parallel for schedule(static)
    for (int i = 0; i < static_cast<int>(n); i++) {
        const size_t row = first + size_t(i);
        HitPoint &hp = hits[row];
        hp.position = helios::make_vec3(float(xyz[3 * size_t(i)]), float(xyz[3 * size_t(i) + 1]), float(xyz[3 * size_t(i) + 2]));
        if (dir_spherical != nullptr) {
            hp.dir_radius = dir_spherical[3 * size_t(i)];
            hp.dir_elevation = dir_spherical[3 * size_t(i) + 1];
            hp.dir_azimuth = dir_spherical[3 * size_t(i) + 2];
        } else {
            hp.setDirection(helios::cart2sphere(hp.position - origin));
        }
        hp.color = helios::RGB::red;
        hp.scanID = int(scanID);
        for (size_t k = 0; k < K; k++) {
            const double v = values[size_t(i) * K + k];
            if (!std::isnan(v)) {
                hit_data_columns[slot[k]].set(row, v);
            }
        }
    }
    for (size_t k = 0; k < K; k++) {
        HitDataColumn &column = hit_data_columns[slot[k]];
        for (size_t i = 0; i < n; i++) {
            if (!std::isnan(values[i * K + k])) {
                column.setPresent(first + i);
            }
        }
    }

    // The new points have no grid cell yet; a later triangulation or inversion re-bins the cloud.
    hitgridcellcomputed = false;
}

void LiDARcloud::deleteHitPoints(size_t first, size_t count) {

    if (Nvirtual > 0) {
        materializeVirtualMisses();
    }
    if (count == 0) {
        return;
    }
    if (first >= hits.size() || count > hits.size() - first) {
        helios_runtime_error("ERROR (LiDARcloud::deleteHitPoints): cannot delete hits [" + std::to_string(first) + ", " + std::to_string(first + count) + ") because the point cloud only has " + std::to_string(hits.size()) + " hit points.");
    }
    hits.erase(hits.begin() + std::ptrdiff_t(first), hits.begin() + std::ptrdiff_t(first + count));
    for (size_t sl = 0; sl < hit_data_columns.size(); sl++) {
        hit_data_columns[sl].eraseRange(first, count);
    }
    if (hits.empty()) {
        // An erase keeps a vector's storage. A cloud that has been emptied -- one that held a scan's returns only to
        // triangulate them, say -- gives it back, so what follows does not carry the memory of points that are gone.
        std::vector<HitPoint>().swap(hits);
        for (HitDataColumn &column: hit_data_columns) {
            column.releaseStorage();
        }
    }
    invalidateScanIndex();
}

size_t LiDARcloud::getHitPointCapacity() const {
    return hits.capacity();
}

uint LiDARcloud::getHitCount() const {
    // Virtualized gap-filled misses occupy the index range above the stored hits (see VirtualMissSet),
    // so they are counted here and readable through every index-based accessor below.
    return uint(hits.size() + Nvirtual);
}

helios::vec3 LiDARcloud::getScanOrigin(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanOrigin): Cannot get origin of scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return scans.at(scanID).origin;
}

uint LiDARcloud::getScanSizeTheta(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanSizeTheta): Cannot get theta size for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return scans.at(scanID).Ntheta;
}

uint LiDARcloud::getScanSizePhi(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanSizePhi): Cannot get phi size for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return scans.at(scanID).Nphi;
}

helios::vec2 LiDARcloud::getScanRangeTheta(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanRangeTheta): Cannot get theta range for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return helios::make_vec2(scans.at(scanID).thetaMin, scans.at(scanID).thetaMax);
}

helios::vec2 LiDARcloud::getScanRangePhi(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanRangePhi): Cannot get phi range for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return helios::make_vec2(scans.at(scanID).phiMin, scans.at(scanID).phiMax);
}

float LiDARcloud::getScanBeamExitDiameter(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanBeamExitDiameter): Cannot get exit diameter for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return scans.at(scanID).exitDiameter;
}

float LiDARcloud::getScanBeamDivergence(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanBeamDivergence): Cannot get beam divergence for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return scans.at(scanID).beamDivergence;
}

float LiDARcloud::getScanRangeNoiseStdDev(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanRangeNoiseStdDev): Cannot get range noise standard deviation for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return scans.at(scanID).rangeNoiseStdDev;
}

float LiDARcloud::getScanAngleNoiseStdDev(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanAngleNoiseStdDev): Cannot get angular noise standard deviation for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return scans.at(scanID).angleNoiseStdDev;
}

ReturnMode LiDARcloud::getScanReturnMode(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanReturnMode): Cannot get return mode for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return scans.at(scanID).returnMode;
}

void LiDARcloud::setScanReturnMode(uint scanID, ReturnMode returnMode) {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::setScanReturnMode): Cannot set return mode for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    scans.at(scanID).returnMode = returnMode;
}

SingleReturnSelection LiDARcloud::getScanSingleReturnSelection(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanSingleReturnSelection): Cannot get single-return selection for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return scans.at(scanID).singleReturnSelection;
}

void LiDARcloud::setScanSingleReturnSelection(uint scanID, SingleReturnSelection selection) {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::setScanSingleReturnSelection): Cannot set single-return selection for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    scans.at(scanID).singleReturnSelection = selection;
}

int LiDARcloud::getScanMaxReturns(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanMaxReturns): Cannot get maximum returns for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return scans.at(scanID).maxReturns;
}

void LiDARcloud::setScanMaxReturns(uint scanID, int maxReturns) {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::setScanMaxReturns): Cannot set maximum returns for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    if (maxReturns < 1) {
        helios_runtime_error("ERROR (LiDARcloud::setScanMaxReturns): Maximum returns must be at least 1, but " + std::to_string(maxReturns) + " was given.");
    }
    scans.at(scanID).maxReturns = maxReturns;
}

float LiDARcloud::getScanPulseWidth(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanPulseWidth): Cannot get pulse width for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return scans.at(scanID).pulseWidth;
}

void LiDARcloud::setScanPulseWidth(uint scanID, float pulseWidth) {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::setScanPulseWidth): Cannot set pulse width for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    if (pulseWidth < 0.f) {
        helios_runtime_error("ERROR (LiDARcloud::setScanPulseWidth): Pulse width must be non-negative, but " + std::to_string(pulseWidth) + " was given.");
    }
    scans.at(scanID).pulseWidth = pulseWidth;
}

float LiDARcloud::getScanDetectionThreshold(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanDetectionThreshold): Cannot get detection threshold for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return scans.at(scanID).detectionThreshold;
}

void LiDARcloud::setScanDetectionThreshold(uint scanID, float detectionThreshold) {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::setScanDetectionThreshold): Cannot set detection threshold for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    if (detectionThreshold < 0.f) {
        helios_runtime_error("ERROR (LiDARcloud::setScanDetectionThreshold): Detection threshold must be non-negative, but " + std::to_string(detectionThreshold) + " was given.");
    }
    scans.at(scanID).detectionThreshold = detectionThreshold;
}

bool LiDARcloud::getScanRecordPartialMisses(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanRecordPartialMisses): Cannot get partial-miss recording for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return scans.at(scanID).recordPartialMisses;
}

void LiDARcloud::setScanRecordPartialMisses(uint scanID, bool recordPartialMisses) {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::setScanRecordPartialMisses): Cannot set partial-miss recording for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    scans.at(scanID).recordPartialMisses = recordPartialMisses;
}

float LiDARcloud::getScanTiltRoll(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanTiltRoll): Cannot get scanner tilt roll for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return scans.at(scanID).scanTilt_roll;
}

float LiDARcloud::getScanTiltPitch(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanTiltPitch): Cannot get scanner tilt pitch for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return scans.at(scanID).scanTilt_pitch;
}

float LiDARcloud::getScanAzimuthOffset(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanAzimuthOffset): Cannot get scanner azimuth offset for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return scans.at(scanID).scanTilt_azimuth;
}

std::vector<std::string> LiDARcloud::getScanColumnFormat(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanColumnFormat): Cannot get column format for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return scans.at(scanID).columnFormat;
}

ScanPattern LiDARcloud::getScanPattern(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanPattern): Cannot get scan pattern for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return scans.at(scanID).scanPattern;
}

std::vector<float> LiDARcloud::getScanBeamZenithAngles(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanBeamZenithAngles): Cannot get beam zenith angles for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return scans.at(scanID).beamZenithAngles;
}

ScanMode LiDARcloud::getScanMode(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanMode): Cannot get scan mode for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return scans.at(scanID).scanMode;
}

uint LiDARcloud::getScanStepsPerRev(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanStepsPerRev): Cannot get steps per revolution for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return scans.at(scanID).steps_per_rev;
}

double LiDARcloud::getScanRotationRate(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanRotationRate): Cannot get rotation rate for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return scans.at(scanID).rotation_rate;
}

double LiDARcloud::getScanRevolutions(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanRevolutions): Cannot get revolution count for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return scans.at(scanID).n_revolutions;
}

std::vector<RisleyPrism> LiDARcloud::getScanRisleyPrisms(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanRisleyPrisms): Cannot get Risley prisms for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return scans.at(scanID).risley_prisms;
}

double LiDARcloud::getScanRisleyRefractiveIndexAir(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanRisleyRefractiveIndexAir): Cannot get the Risley air refractive index for scan #" + std::to_string(scanID) + " because there have only been " + std::to_string(scans.size()) + " scans added.");
    }
    return scans.at(scanID).risley_refractive_index_air;
}

helios::vec3 LiDARcloud::getHitXYZ(uint index) const {

    if (index >= hits.size()) {
        if (index < hits.size() + Nvirtual) {
            uint scanID;
            int row, col;
            resolveVirtualMiss(index, scanID, row, col);
            const VirtualMissSet &vm = virtual_misses[scanID];
            return virtualMissOrigin(vm, scanID, row, col) + helios::sphere2cart(virtualMissDirection(vm, row, col));
        }
        helios_runtime_error("ERROR (LiDARcloud::getHitXYZ): Hit point index out of bounds. Requesting hit #" + std::to_string(index) + " but scan only has " + std::to_string(getHitCount()) + " hits.");
    }

    return hits.at(index).position;
}

helios::vec3 LiDARcloud::getHitOrigin(uint index) const {

    if (index >= hits.size()) {
        if (index < hits.size() + Nvirtual) {
            uint scanID;
            int row, col;
            resolveVirtualMiss(index, scanID, row, col);
            return virtualMissOrigin(virtual_misses[scanID], scanID, row, col);
        }
        helios_runtime_error("ERROR (LiDARcloud::getHitOrigin): Hit point index out of bounds. Requesting hit #" + std::to_string(index) + " but scan only has " + std::to_string(getHitCount()) + " hits.");
    }

    // Moving-platform scans store the per-pulse emission origin on each hit. Static scans do not, so fall back to the
    // single scan origin.
    if (doesHitDataExist(index, "origin_x") && doesHitDataExist(index, "origin_y") && doesHitDataExist(index, "origin_z")) {
        return helios::make_vec3(float(getHitData(index, "origin_x")), float(getHitData(index, "origin_y")), float(getHitData(index, "origin_z")));
    }

    return getScanOrigin(uint(getHitScanID(index)));
}

helios::SphericalCoord LiDARcloud::getHitRaydir(uint index) const {

    if (index >= hits.size() + Nvirtual) {
        helios_runtime_error("ERROR (LiDARcloud::getHitRaydir): Hit point index out of bounds. Requesting hit #" + std::to_string(index) + " but scan only has " + std::to_string(getHitCount()) + " hits.");
    }

    // Use the beam's own emission origin (per-pulse for moving-platform scans; the scan origin for static scans) so the
    // recovered ray direction is correct regardless of platform motion.
    vec3 direction_cart = getHitXYZ(index) - getHitOrigin(index);
    return cart2sphere(direction_cart);
}

void LiDARcloud::setHitData(uint index, const char *label, double value) {

    // Writing hit data requires real storage behind the index. Collapse the virtual population first.
    if (Nvirtual > 0) {
        materializeVirtualMisses();
    }

    if (index >= hits.size()) {
        helios_runtime_error("ERROR (LiDARcloud::setHitScalarData): Hit point index out of bounds. Tried to set hit #" + std::to_string(index) + " but scan only has " + std::to_string(hits.size()) + " hits.");
    }

    // Columnar store: resolve (or create, back-filled absent) the label's column, then set this hit's
    // value and mark it present. Observably identical to the old per-hit map[label]=value.
    const size_t slot = getOrCreateHitDataColumn(label);
    prepareHitDataColumn(slot, value); // widen an implicitly typed column that does not hold the value exactly
    HitDataColumn &column = hit_data_columns[slot];
    column.set(index, value);
    column.setPresent(index);
}

double LiDARcloud::getHitData(uint index, const char *label) const {

    if (index >= hits.size()) {
        if (index < hits.size() + Nvirtual) {
            double value;
            if (virtualMissData(index, label, value)) {
                return value;
            }
            helios_runtime_error("ERROR (LiDARcloud::getHitData): Data value ``" + std::string(label) + "'' does not exist.");
        }
        helios_runtime_error("ERROR (LiDARcloud::getHitData): Hit point index out of bounds. Requesting hit #" + std::to_string(index) + " but scan only has " + std::to_string(getHitCount()) + " hits.");
    }

    // O(1): one small label->slot hash lookup + one contiguous indexed read, instead of a per-hit
    // red-black-tree descent. Absent (label never set, or not set on this hit) throws the same error.
    auto it = hit_data_label_index.find(label);
    if (it == hit_data_label_index.end() || !hit_data_columns[it->second].isPresent(index)) {
        helios_runtime_error("ERROR (LiDARcloud::getHitData): Data value ``" + std::string(label) + "'' does not exist.");
    }

    return hit_data_columns[it->second].get(index);
}

bool LiDARcloud::doesHitDataExist(uint index, const char *label) const {

    if (index >= hits.size()) {
        if (index < hits.size() + Nvirtual) {
            double value;
            return virtualMissData(index, label, value);
        }
        return false;
    }

    auto it = hit_data_label_index.find(label);
    return it != hit_data_label_index.end() && hit_data_columns[it->second].isPresent(index);
}

int LiDARcloud::getHitDataColumnIndex(const char *label) const {
    auto it = hit_data_label_index.find(label);
    if (it == hit_data_label_index.end()) {
        return -1;
    }
    return int(it->second);
}

namespace {
    //! Convert a stored hit-data value to the element type of a bulk read. Reading into a double is exact; a float is
    //! the nearest float (an infinity beyond its range); an int32_t requires an integer in the 32-bit range, because
    //! converting anything else is undefined behaviour -- such a value raises an error naming the label.
    template<typename T>
    T hitDataValueAs(double value, const char *label) {
        (void) label;
        return T(value);
    }
    template<>
    float hitDataValueAs<float>(double value, const char *label) {
        (void) label;
        if (std::isfinite(value) && std::fabs(value) > double(std::numeric_limits<float>::max())) {
            return value > 0.0 ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity();
        }
        return float(value);
    }
    template<>
    int32_t hitDataValueAs<int32_t>(double value, const char *label) {
        if (!(std::isfinite(value) && value == std::floor(value) && value >= -2147483648.0 && value <= 2147483647.0)) {
            std::ostringstream shown;
            shown << std::setprecision(17) << value;
            helios_runtime_error("ERROR (LiDARcloud): hit data ``" + std::string(label) + "'' holds the value " + shown.str() +
                                 ", which a 32-bit integer cannot represent, so it cannot be read into an int32_t array. Read the label into a double array instead.");
        }
        return int32_t(value);
    }
} // namespace

template<typename T>
void LiDARcloud::readHitDataColumn(const char *label, std::vector<T> &data, T absent_value) const {
    const size_t N = hits.size();
    data.resize(N + size_t(Nvirtual));

    // Virtualized misses occupy the tail of the index space and carry a small fixed label set. Walk each
    // scan's vacancy bitset in row-major order -- which IS index order -- rather than resolving each
    // index individually, since a per-index resolve is a binary search plus a bit-select and this is the
    // bulk path.
    if (Nvirtual > 0) {
        const std::string key(label);
        for (size_t sc = 0; sc < virtual_misses.size(); sc++) {
            const VirtualMissSet &vm = virtual_misses[sc];
            if (!vm.active) {
                continue;
            }
            const size_t scan_base = N + size_t(scan_virtual_offset[sc]);
            const bool is_row = (key == "row"), is_col = (key == "column");
            const bool is_ts = vm.emit_timestamp && key == "timestamp";
            const bool is_code = vm.add_flags && key == "gapfillMisses_code";
            const bool is_const = (key == "is_miss" || key == "nRaysHit");
            const int origin_axis = (vm.moving && key == "origin_x") ? 0 : (vm.moving && key == "origin_y") ? 1 : (vm.moving && key == "origin_z") ? 2 : -1;
            const double const_value = (key == "is_miss") ? 1.0 : 0.0;
            if (!is_row && !is_col && !is_ts && !is_code && !is_const && origin_axis < 0) {
                // std::ptrdiff_t, not long: these are element offsets into a point-cloud-sized
                // vector, and long is 32 bits on Windows (LLP64) against 64 on Linux/macOS (LP64),
                // so a long cast would silently truncate past ~2.1e9 elements on Windows only and
                // produce an out-of-range fill. ptrdiff_t is the iterator difference type and is
                // 64-bit on all three. Same reasoning as the long long note in
                // Context::addAdaptiveTileObject().
                std::fill(data.begin() + std::ptrdiff_t(scan_base), data.begin() + std::ptrdiff_t(scan_base + size_t(vm.count())), absent_value);
                continue;
            }
            for (int row = 0; row < vm.Ntheta; row++) {
                size_t write = scan_base + size_t(vm.row_prefix[row]);
                for (int col = 0; col < vm.Nphi; col++) {
                    const size_t bit = (size_t) row * (size_t) vm.Nphi + (size_t) col;
                    if (((vm.vacant[bit >> 6] >> (bit & 63)) & 1ull) == 0) {
                        continue;
                    }
                    double v = const_value;
                    if (is_row) {
                        v = double(row);
                    } else if (is_col) {
                        v = double(col);
                    } else if (is_ts) {
                        v = virtualMissTimestamp(vm, row, col);
                    } else if (is_code) {
                        v = 1.0; // interior gapfill; code 4 (extrapolated row) is retired -- see setMaxHitPoints docs
                    } else if (origin_axis >= 0) {
                        const helios::vec3 o = virtualMissOrigin(vm, uint(sc), row, col);
                        v = double(origin_axis == 0 ? o.x : (origin_axis == 1 ? o.y : o.z));
                    }
                    data[write++] = hitDataValueAs<T>(v, label);
                }
            }
        }
    }

    auto it = hit_data_label_index.find(label);
    if (it == hit_data_label_index.end()) {
        // Label never set on any stored hit: every stored entry is absent.
        std::fill(data.begin(), data.begin() + std::ptrdiff_t(N), absent_value);
        return;
    }

    // Single cache-linear pass over the contiguous value column and its presence bits.
    const HitDataColumn &column = hit_data_columns[it->second];
    for (size_t i = 0; i < N; i++) {
        data[i] = column.isPresent(i) ? hitDataValueAs<T>(column.get(i), label) : absent_value;
    }
}

void LiDARcloud::getHitDataColumn(const char *label, std::vector<double> &data, double absent_value) const {
    readHitDataColumn<double>(label, data, absent_value);
}

void LiDARcloud::getHitDataColumn(const char *label, std::vector<float> &data, float absent_value) const {
    readHitDataColumn<float>(label, data, absent_value);
}

void LiDARcloud::getHitDataColumn(const char *label, std::vector<int32_t> &data, int32_t absent_value) const {
    readHitDataColumn<int32_t>(label, data, absent_value);
}

void LiDARcloud::clearHits() {
    discardVirtualMisses();
    hits.clear();
    invalidateScanIndex();
    hit_data_labels.clear();
    hit_data_label_index.clear();
    hit_data_columns.clear();
}

RGBcolor LiDARcloud::getHitColor(uint index) const {

    if (index >= hits.size()) {
        if (index < hits.size() + Nvirtual) {
            return helios::RGB::red; // the default a gap-filled miss was created with
        }
        helios_runtime_error("ERROR (LiDARcloud::getHitColor): Hit point index out of bounds. Requesting hit #" + std::to_string(index) + " but scan only has " + std::to_string(getHitCount()) + " hits.");
    }

    return hits.at(index).color;
}

int LiDARcloud::getHitScanID(uint index) const {

    if (index >= hits.size()) {
        if (index < hits.size() + Nvirtual) {
            uint scanID;
            int row, col;
            resolveVirtualMiss(index, scanID, row, col);
            return int(scanID);
        }
        helios_runtime_error("ERROR (LiDARcloud::getHitScanID): Hit point index out of bounds. Requesting hit #" + std::to_string(index) + " but scan only has " + std::to_string(getHitCount()) + " hits.");
    }

    return hits.at(index).scanID;
}

int LiDARcloud::getHitIndex(uint scanID, uint row, uint column) const {

    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getHitIndex): scan " + std::to_string(scanID) + " does not exist; only " + std::to_string(scans.size()) + " scans have been added.");
    }
    if (row >= getScanSizeTheta(scanID)) {
        helios_runtime_error("ERROR (LiDARcloud::getHitIndex): Row in scan data table out of range.");
    } else if (column >= getScanSizePhi(scanID)) {
        helios_runtime_error("ERROR (LiDARcloud::getHitIndex): Column in scan data table out of range.");
    }

    // A hit's cell is its row/column hit data. The per-scan (row, column) -> hit table this used to read was allocated
    // for every scan but never written, so every lookup returned -1; the cell is now found from the data itself.
    bool any_cell_known = false;
    ensureScanIndex();
    const int slot_row = getHitDataColumnIndex("row"), slot_col = getHitDataColumnIndex("column");
    if (slot_row >= 0 && slot_col >= 0) {
        const HitDataColumn &crow = hit_data_columns[size_t(slot_row)], &ccol = hit_data_columns[size_t(slot_col)];
        const size_t Nreal = scanRealHitCount(scanID);
        for (size_t local = 0; local < Nreal; local++) {
            const uint r = scanRealHitIndex(scanID, local);
            if (!crow.isPresent(r) || !ccol.isPresent(r)) {
                continue;
            }
            any_cell_known = true;
            if (std::lround(crow.get(r)) == long(row) && std::lround(ccol.get(r)) == long(column)) {
                return int(r);
            }
        }
    }
    if (scanID < virtual_misses.size() && virtual_misses[scanID].active) {
        const VirtualMissSet &vm = virtual_misses[scanID];
        any_cell_known = true;
        if (int(row) < vm.Ntheta && int(column) < vm.Nphi) {
            const size_t bit = size_t(row) * size_t(vm.Nphi) + size_t(column);
            if ((vm.vacant[bit >> 6] >> (bit & 63)) & 1ull) {
                uint64_t k = 0; // virtual misses before this one in its row
                for (uint c = 0; c < column; c++) {
                    const size_t b = size_t(row) * size_t(vm.Nphi) + size_t(c);
                    k += (vm.vacant[b >> 6] >> (b & 63)) & 1ull;
                }
                return int(hits.size() + size_t(scan_virtual_offset[scanID]) + size_t(vm.row_prefix[row]) + size_t(k));
            }
        }
    }
    if (!any_cell_known) {
        helios_runtime_error("ERROR (LiDARcloud::getHitIndex): no hit of scan " + std::to_string(scanID) +
                             " carries \"row\" and \"column\" hit data, so no hit can be located by its scan-grid cell. Load the scan with row and column columns, or gap-fill it with gapfillMisses(), first.");
    }
    return -1;
}

int LiDARcloud::getHitGridCell(uint index) const {

    if (index >= hits.size()) {
        if (index < hits.size() + Nvirtual) {
            // A gap-filled miss sits at LIDAR_MISS_DISTANCE, outside every voxel, so it is never in a cell.
            return -1;
        }
        helios_runtime_error("ERROR (LiDARcloud::getHitGridCell): Hit point index out of bounds. Requesting hit #" + std::to_string(index) + " but scan only has " + std::to_string(getHitCount()) + " hits.");
    } else if (hits.at(index).gridcell == -2) {
        cerr << "WARNING (LiDARcloud::getHitGridCell): hit grid cell for point #" << index << " was never set.  Returning a value of `-1'.  Did you forget to call calculateHitGridCell[*] first?" << endl;
        return -1;
    }

    return hits.at(index).gridcell;
}

void LiDARcloud::setHitGridCell(uint index, int cell) {

    // A virtualized miss has no stored HitPoint to carry a grid cell (it is definitionally -1); any
    // write into the index space requires real storage behind it.
    if (Nvirtual > 0) {
        materializeVirtualMisses();
    }


    if (index >= hits.size()) {
        helios_runtime_error("ERROR (LiDARcloud::setHitGridCell): Hit point index out of bounds. Tried to set hit #" + std::to_string(index) + " but scan only has " + std::to_string(hits.size()) + " hits.");
    }

    hits.at(index).gridcell = cell;
}

void LiDARcloud::transformHitOrigin(uint index, const std::function<helios::vec3(const helios::vec3 &)> &transform) {
    // Moving-platform hits store their own per-pulse emission origin (labels origin_x/y/z), which must be
    // transformed together with the hit position so the two stay in the same coordinate frame. Static hits
    // carry no such labels and are left unchanged. All-three-or-none semantics preserved.
    if (doesHitDataExist(index, "origin_x") && doesHitDataExist(index, "origin_y") && doesHitDataExist(index, "origin_z")) {
        helios::vec3 o = helios::make_vec3(float(getHitData(index, "origin_x")), float(getHitData(index, "origin_y")), float(getHitData(index, "origin_z")));
        o = transform(o);
        setHitData(index, "origin_x", o.x);
        setHitData(index, "origin_y", o.y);
        setHitData(index, "origin_z", o.z);
    }
}

helios::vec3 LiDARcloud::hitOriginOrFallback(uint index, const helios::vec3 &fallback) const {
    if (doesHitDataExist(index, "origin_x") && doesHitDataExist(index, "origin_y") && doesHitDataExist(index, "origin_z")) {
        return helios::make_vec3(float(getHitData(index, "origin_x")), float(getHitData(index, "origin_y")), float(getHitData(index, "origin_z")));
    }
    return fallback;
}

void LiDARcloud::coordinateShift(const vec3 &shift) {
    hitgridcellcomputed = false; // moved hits fall in different grid cells
    // A virtualized miss's position is reconstructed from the scan origin captured when it was created,
    // so a transform applied to `hits` and to scans[].origin would leave the misses behind. Rotation
    // would also have to rotate the fitted angular model, not just an origin. Collapse them to real
    // storage first and transform them like any other point.
    if (Nvirtual > 0) {
        materializeVirtualMisses();
    }


    for (auto &scan: scans) {
        scan.origin = scan.origin + shift;
    }

    for (size_t i = 0; i < hits.size(); i++) {
        hits[i].position = hits[i].position + shift;
        transformHitOrigin(uint(i), [&](const vec3 &o) { return o + shift; });
    }
}

void LiDARcloud::coordinateShift(uint scanID, const vec3 &shift) {
    hitgridcellcomputed = false; // moved hits fall in different grid cells
    // A virtualized miss's position is reconstructed from the scan origin captured when it was created,
    // so a transform applied to `hits` and to scans[].origin would leave the misses behind. Rotation
    // would also have to rotate the fitted angular model, not just an origin. Collapse them to real
    // storage first and transform them like any other point.
    if (Nvirtual > 0) {
        materializeVirtualMisses();
    }


    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::coordinateShift): Cannot apply coordinate shift to scan " + std::to_string(scanID) + " because it does not exist.");
    }

    scans.at(scanID).origin = scans.at(scanID).origin + shift;

    for (size_t i = 0; i < hits.size(); i++) {
        if (hits[i].scanID == scanID) {
            hits[i].position = hits[i].position + shift;
            transformHitOrigin(uint(i), [&](const vec3 &o) { return o + shift; });
        }
    }
}

void LiDARcloud::coordinateRotation(const SphericalCoord &rotation) {
    hitgridcellcomputed = false; // moved hits fall in different grid cells
    // A virtualized miss's position is reconstructed from the scan origin captured when it was created,
    // so a transform applied to `hits` and to scans[].origin would leave the misses behind. Rotation
    // would also have to rotate the fitted angular model, not just an origin. Collapse them to real
    // storage first and transform them like any other point.
    if (Nvirtual > 0) {
        materializeVirtualMisses();
    }


    for (auto &scan: scans) {
        scan.origin = rotatePoint(scan.origin, rotation);
    }

    for (size_t i = 0; i < hits.size(); i++) {
        hits[i].position = rotatePoint(hits[i].position, rotation);
        hits[i].setDirection(cart2sphere(hits[i].position - hitOriginOrFallback(uint(i), scans.at(hits[i].scanID).origin)));
        transformHitOrigin(uint(i), [&](const vec3 &o) { return rotatePoint(o, rotation); });
        // Recompute the stored ray direction from the hit's own (transformed) origin so it remains correct for moving scans.
    }
}

void LiDARcloud::coordinateRotation(uint scanID, const SphericalCoord &rotation) {
    hitgridcellcomputed = false; // moved hits fall in different grid cells
    // A virtualized miss's position is reconstructed from the scan origin captured when it was created,
    // so a transform applied to `hits` and to scans[].origin would leave the misses behind. Rotation
    // would also have to rotate the fitted angular model, not just an origin. Collapse them to real
    // storage first and transform them like any other point.
    if (Nvirtual > 0) {
        materializeVirtualMisses();
    }


    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::coordinateRotation): Cannot apply rotation to scan " + std::to_string(scanID) + " because it does not exist.");
    }

    scans.at(scanID).origin = rotatePoint(scans.at(scanID).origin, rotation);

    for (size_t i = 0; i < hits.size(); i++) {
        if (hits[i].scanID == scanID) {
            hits[i].position = rotatePoint(hits[i].position, rotation);
            hits[i].setDirection(cart2sphere(hits[i].position - hitOriginOrFallback(uint(i), scans.at(scanID).origin)));
            transformHitOrigin(uint(i), [&](const vec3 &o) { return rotatePoint(o, rotation); });
        }
    }
}

void LiDARcloud::coordinateRotation(float rotation, const vec3 &line_base, const vec3 &line_direction) {
    hitgridcellcomputed = false; // moved hits fall in different grid cells
    // A virtualized miss's position is reconstructed from the scan origin captured when it was created,
    // so a transform applied to `hits` and to scans[].origin would leave the misses behind. Rotation
    // would also have to rotate the fitted angular model, not just an origin. Collapse them to real
    // storage first and transform them like any other point.
    if (Nvirtual > 0) {
        materializeVirtualMisses();
    }


    for (auto &scan: scans) {
        scan.origin = rotatePointAboutLine(scan.origin, line_base, line_direction, rotation);
    }

    for (size_t i = 0; i < hits.size(); i++) {
        hits[i].position = rotatePointAboutLine(hits[i].position, line_base, line_direction, rotation);
        hits[i].setDirection(cart2sphere(hits[i].position - hitOriginOrFallback(uint(i), scans.at(hits[i].scanID).origin)));
        transformHitOrigin(uint(i), [&](const vec3 &o) { return rotatePointAboutLine(o, line_base, line_direction, rotation); });
    }
}

uint LiDARcloud::getTriangleCount() const {
    return triangles.size(); // 0 while a run's triangles have been streamed to a sink (see setTriangulationSink)
}

std::size_t LiDARcloud::getTriangulationCandidateCount() const {
    return triangulation_candidate_count;
}

std::size_t LiDARcloud::getTriangulationDroppedByLmax() const {
    return triangulation_dropped_lmax;
}

std::size_t LiDARcloud::getTriangulationDroppedByAspect() const {
    return triangulation_dropped_aspect;
}

std::size_t LiDARcloud::getTriangulationDroppedByDegenerate() const {
    return triangulation_dropped_degenerate;
}

Triangulation LiDARcloud::getTriangle(uint index) const {
    requireRetainedTriangles("getTriangle");
    if (index >= triangles.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getTriangle): Triangle index out of bounds. Tried to get triangle #" + std::to_string(index) + " but point cloud only has " + std::to_string(triangles.size()) + " triangles.");
    }

    return triangles.at(index);
}

void LiDARcloud::clearTriangulation() {
    triangles.clear();
    triangles_streamed = false;
    triangles_from_sources = false;
    gtheta_stream_num.clear();
    gtheta_stream_den.clear();
    gtheta_stream_count.clear();
}

void LiDARcloud::requireRetainedTriangles(const char *caller) const {
    if (triangles_from_sources) {
        helios_runtime_error("ERROR (LiDARcloud::" + std::string(caller) +
                             "): the triangulation was made by triangulateHitPointsStreamed(), which keeps the per-voxel leaf-angle sums and not the mesh. Set a callback with setTriangulationSink() to receive the triangles as they are formed, or "
                             "store the returns in the point cloud and call triangulateHitPoints() to keep the mesh.");
    }
    if (triangles_streamed) {
        helios_runtime_error("ERROR (LiDARcloud::" + std::string(caller) +
                             "): the triangulation was streamed to the callback set by setTriangulationSink() and is not retained in the point cloud. Clear the sink and triangulate again to keep the mesh.");
    }
}

void LiDARcloud::setTriangulationSink(std::function<void(uint, const std::vector<Triangulation> &)> sink) {
    triangulation_sink = std::move(sink);
}

void LiDARcloud::setSyntheticScanHitSink(std::function<void(size_t, size_t)> sink) {
    synthetic_hit_sink = std::move(sink);
}

void LiDARcloud::addHitsToVisualizer(Visualizer *visualizer, uint pointsize) const {
    addHitsToVisualizer(visualizer, pointsize, "");
}

void LiDARcloud::addHitsToVisualizer(Visualizer *visualizer, uint pointsize, const RGBcolor &point_color) const {

    if (scans.size() == 0) {
        if (printmessages) {
            std::cout << "WARNING (LiDARcloud::addHitsToVisualizer): There are no scans in the point cloud, and thus there is no geometry to add...skipping." << std::endl;
        }
        return;
    }

    for (uint i = 0; i < getHitCount(); i++) {
        vec3 center = getHitXYZ(i);

        visualizer->addPoint(center, point_color, pointsize, Visualizer::COORDINATES_CARTESIAN);
    }
}

void LiDARcloud::addHitsToVisualizer(Visualizer *visualizer, uint pointsize, const char *color_value) const {

    if (scans.size() == 0) {
        if (printmessages) {
            std::cout << "WARNING (LiDARcloud::addHitsToVisualizer): There are no scans in the point cloud, and thus there is no geometry to add...skipping." << std::endl;
        }
        return;
    }

    //-- hit points --//
    float minval = 1e9;
    float maxval = -1e9;
    if (strcmp(color_value, "gridcell") == 0) {
        minval = 0;
        maxval = getGridCellCount() - 1;
    } else if (strcmp(color_value, "") != 0) {
        for (uint i = 0; i < getHitCount(); i++) {
            if (doesHitDataExist(i, color_value)) {
                float data = float(getHitData(i, color_value));
                if (data < minval) {
                    minval = data;
                }
                if (data > maxval) {
                    maxval = data;
                }
            }
        }
    }

    RGBcolor color;
    Colormap cmap = visualizer->getCurrentColormap();
    if (minval != 1e9 && maxval != -1e9) {
        cmap.setRange(minval, maxval);
    }

    for (uint i = 0; i < getHitCount(); i++) {

        if (strcmp(color_value, "") == 0) {
            color = getHitColor(i);
        } else if (strcmp(color_value, "gridcell") == 0) {
            if (getHitGridCell(i) < 0) {
                color = RGB::red;
            } else {
                color = cmap.query(getHitGridCell(i));
            }
        } else {
            if (!doesHitDataExist(i, color_value)) {
                color = RGB::red;
            } else {
                float data = float(getHitData(i, color_value));
                color = cmap.query(data);
            }
        }

        vec3 center = getHitXYZ(i);

        visualizer->addPoint(center, color, pointsize, Visualizer::COORDINATES_CARTESIAN);
    }
}

void LiDARcloud::addGridToVisualizer(Visualizer *visualizer) const {

    if (scans.size() == 0) {
        if (printmessages) {
            std::cout << "WARNING (LiDARcloud::addGridToVisualizer): There are no scans in the point cloud, and thus there is no geometry to add...skipping." << std::endl;
        }
        return;
    }

    float minval = 1e9;
    float maxval = -1e9;
    for (uint i = 0; i < getGridCellCount(); i++) {
        float data = getCellLeafAreaDensity(i);
        if (data < minval) {
            minval = data;
        }
        if (data > maxval) {
            maxval = data;
        }
    }

    Colormap cmap = visualizer->getCurrentColormap();
    if (minval != 1e9 && maxval != -1e9) {
        cmap.setRange(minval, maxval);
    }

    for (uint i = 0; i < getGridCellCount(); i++) {

        if (getCellLeafAreaDensity(i) == 0) {
            continue;
        }

        vec3 center = getCellCenterUnrotated(i);

        vec3 anchor = getCellGlobalAnchor(i);

        SphericalCoord rotation = make_SphericalCoord(0, getCellRotationRadians(i));

        center = rotatePointAboutLine(center, anchor, make_vec3(0, 0, 1), rotation.azimuth);
        vec3 size = getCellSize(i);

        RGBAcolor color = make_RGBAcolor(cmap.query(getCellLeafAreaDensity(i)), 0.5);

        visualizer->addVoxelByCenter(center, size, rotation, color, Visualizer::COORDINATES_CARTESIAN);
    }
}

void LiDARcloud::addTrianglesToVisualizer(Visualizer *visualizer) const {

    if (scans.size() == 0) {
        if (printmessages) {
            std::cout << "WARNING (LiDARcloud::addGeometryToVisualizer): There are no scans in the point cloud, and thus there is no geometry to add...skipping." << std::endl;
        }
        return;
    }

    for (uint i = 0; i < triangles.size(); i++) {

        Triangulation tri = triangles.at(i);

        visualizer->addTriangle(tri.vertex0, tri.vertex1, tri.vertex2, tri.color, Visualizer::COORDINATES_CARTESIAN);
    }
}

void LiDARcloud::addTrianglesToVisualizer(Visualizer *visualizer, uint gridcell) const {

    if (scans.size() == 0) {
        if (printmessages) {
            std::cout << "WARNING (LiDARcloud::addTrianglesToVisualizer): There are no scans in the point cloud, and thus there is no geometry to add...skipping." << std::endl;
        }
        return;
    }

    for (uint i = 0; i < triangles.size(); i++) {

        Triangulation tri = triangles.at(i);

        if (tri.gridcell == gridcell) {
            visualizer->addTriangle(tri.vertex0, tri.vertex1, tri.vertex2, tri.color, Visualizer::COORDINATES_CARTESIAN);
        }
    }
}

void LiDARcloud::addGrid(const vec3 &center, const vec3 &size, const int3 &ndiv, float rotation) {
    addGrid(center, size, ndiv, rotation, std::vector<float>());
}

void LiDARcloud::addGrid(const vec3 &center, const vec3 &size, const int3 &ndiv, float rotation, const std::vector<float> &column_z_offsets) {
    hitgridcellcomputed = false; // the hits have to be binned again into the new cells
    if (size.x <= 0 || size.y <= 0 || size.z <= 0) {
        cerr << "failed.\n";
        helios_runtime_error("ERROR (LiDARcloud::addGrid): The grid cell size must be positive.");
    }

    if (ndiv.x <= 0 || ndiv.y <= 0 || ndiv.z <= 0) {
        cerr << "failed.\n";
        helios_runtime_error("ERROR (LiDARcloud::addGrid): The number of grid cells in each direction must be positive.");
    }

    // Optional per-column vertical offset for terrain following. When supplied it must hold one value
    // per (x,y) column, row-major as [j*ndiv.x + i]. Each cell's z is shifted by its column's offset so
    // that vertical voxel columns track an external terrain surface (e.g. a DEM). Empty => no shift, in
    // which case this is byte-for-byte identical to the axis-regular grid built previously.
    const bool terrain_follow = !column_z_offsets.empty();
    if (terrain_follow && column_z_offsets.size() != size_t(ndiv.x) * size_t(ndiv.y)) {
        helios_runtime_error("ERROR (LiDARcloud::addGrid): column_z_offsets must have length ndiv.x*ndiv.y (one value per grid column).");
    }

    // add cells to grid
    vec3 gsubsize = make_vec3(float(size.x) / float(ndiv.x), float(size.y) / float(ndiv.y), float(size.z) / float(ndiv.z));

    float x, y, z;
    uint count = 0;
    for (int k = 0; k < ndiv.z; k++) {
        z = -0.5f * float(size.z) + (float(k) + 0.5f) * float(gsubsize.z);
        for (int j = 0; j < ndiv.y; j++) {
            y = -0.5f * float(size.y) + (float(j) + 0.5f) * float(gsubsize.y);
            for (int i = 0; i < ndiv.x; i++) {
                x = -0.5f * float(size.x) + (float(i) + 0.5f) * float(gsubsize.x);

                float zoff = terrain_follow ? column_z_offsets[size_t(j) * size_t(ndiv.x) + size_t(i)] : 0.f;

                vec3 subcenter = make_vec3(x, y, z + zoff);

                if (printmessages) {
                    // The grid cell stores the un-rotated lattice center; report the true (rotated) world-space center.
                    vec3 subcenter_rot = rotatePoint(subcenter, make_SphericalCoord(0, rotation * M_PI / 180.f));
                    cout << "Adding grid cell #" << count << " with center " << subcenter_rot.x + center.x << "," << subcenter_rot.y + center.y << "," << subcenter.z + center.z << " and size " << gsubsize.x << " x " << gsubsize.y << " x "
                         << gsubsize.z << endl;
                }

                addGridCell(subcenter + center, center, gsubsize, size, rotation * M_PI / 180.f, make_int3(i, j, k), ndiv);

                if (terrain_follow) {
                    grid_cells.back().ground_height = zoff;
                }

                count++;
            }
        }
    }
}

void LiDARcloud::addGridWireFrametoVisualizer(Visualizer *visualizer, float linewidth_pixels) const {


    for (int i = 0; i < getGridCellCount(); i++) {
        // Build the eight corners of the un-rotated lattice box, then rotate each about the grid anchor
        // by the cell's azimuthal rotation (about +z) so the wireframe lines up with the rotated voxels
        // (matches the eight-corner enclosure in getGridBoundingBox() and the rotated centers returned by
        // getCellCenter()).
        helios::vec3 center = getCellCenterUnrotated(i);
        helios::vec3 size = getCellSize(i);
        helios::vec3 anchor = getCellGlobalAnchor(i);
        float rotation = getCellRotationRadians(i);

        helios::vec3 boxmin = make_vec3(center.x - 0.5f * size.x, center.y - 0.5f * size.y, center.z - 0.5f * size.z);
        helios::vec3 boxmax = make_vec3(center.x + 0.5f * size.x, center.y + 0.5f * size.y, center.z + 0.5f * size.z);

        // Corner index bit layout: bit0=x (0:min,1:max), bit1=y, bit2=z.
        helios::vec3 corner[8];
        for (int b = 0; b < 8; b++) {
            corner[b] = make_vec3((b & 1) ? boxmax.x : boxmin.x, (b & 2) ? boxmax.y : boxmin.y, (b & 4) ? boxmax.z : boxmin.z);
            if (fabsf(rotation) > 1e-6f) {
                corner[b] = rotatePointAboutLine(corner[b], anchor, make_vec3(0, 0, 1), rotation);
            }
        }

        // The twelve edges of the box (pairs of corner indices that differ in exactly one axis bit).
        static const int edges[12][2] = {{0, 4}, {2, 6}, {1, 5}, {3, 7}, {4, 6}, {4, 5}, {5, 7}, {6, 7}, {0, 2}, {0, 1}, {1, 3}, {2, 3}};
        for (const auto &e: edges) {
            visualizer->addLine(corner[e[0]], corner[e[1]], RGB::black, linewidth_pixels, Visualizer::COORDINATES_CARTESIAN);
        }
    }
}

void LiDARcloud::addLeafReconstructionToVisualizer(Visualizer *visualizer) const {

    size_t Ngroups = reconstructed_triangles.size();

    std::vector<helios::RGBcolor> ctable;
    std::vector<float> clocs;

    ctable.push_back(RGB::violet);
    ctable.push_back(RGB::blue);
    ctable.push_back(RGB::green);
    ctable.push_back(RGB::yellow);
    ctable.push_back(RGB::orange);
    ctable.push_back(RGB::red);

    clocs.push_back(0.f);
    clocs.push_back(0.2f);
    clocs.push_back(0.4f);
    clocs.push_back(0.6f);
    clocs.push_back(0.8f);
    clocs.push_back(1.f);

    Colormap colormap(ctable, clocs, 100, 0, Ngroups - 1);

    for (size_t g = 0; g < Ngroups; g++) {

        // Deliberately a continuous draw, not randu(0,Ngroups-1): this indexes nothing, it is a
        // position along the colormap, which query() interpolates over [0,Ngroups-1]. The
        // round-to-nearest endpoint bias that applies to the integer index draws elsewhere in this
        // file does not arise here.
        float randi = randu() * (Ngroups - 1);
        RGBcolor color = colormap.query(randi);

        for (size_t t = 0; t < reconstructed_triangles.at(g).size(); t++) {

            helios::vec3 v0 = reconstructed_triangles.at(g).at(t).vertex0;
            helios::vec3 v1 = reconstructed_triangles.at(g).at(t).vertex1;
            helios::vec3 v2 = reconstructed_triangles.at(g).at(t).vertex2;

            // RGBcolor color = reconstructed_triangles.at(g).at(t).color;

            visualizer->addTriangle(v0, v1, v2, color, Visualizer::COORDINATES_CARTESIAN);
        }
    }

    Ngroups = reconstructed_alphamasks_center.size();

    for (size_t g = 0; g < Ngroups; g++) {

        visualizer->addRectangleByCenter(reconstructed_alphamasks_center.at(g), reconstructed_alphamasks_size.at(g), reconstructed_alphamasks_rotation.at(g), reconstructed_alphamasks_maskfile.c_str(), Visualizer::COORDINATES_CARTESIAN);
    }
}

void LiDARcloud::addTrunkReconstructionToVisualizer(Visualizer *visualizer) const {

    size_t Ngroups = reconstructed_trunk_triangles.size();

    for (size_t g = 0; g < Ngroups; g++) {

        for (size_t t = 0; t < reconstructed_trunk_triangles.at(g).size(); t++) {

            helios::vec3 v0 = reconstructed_trunk_triangles.at(g).at(t).vertex0;
            helios::vec3 v1 = reconstructed_trunk_triangles.at(g).at(t).vertex1;
            helios::vec3 v2 = reconstructed_trunk_triangles.at(g).at(t).vertex2;

            RGBcolor color = reconstructed_trunk_triangles.at(g).at(t).color;

            visualizer->addTriangle(v0, v1, v2, color, Visualizer::COORDINATES_CARTESIAN);
        }
    }
}

void LiDARcloud::addTrunkReconstructionToVisualizer(Visualizer *visualizer, const RGBcolor &trunk_color) const {

    size_t Ngroups = reconstructed_trunk_triangles.size();

    for (size_t g = 0; g < Ngroups; g++) {

        for (size_t t = 0; t < reconstructed_trunk_triangles.at(g).size(); t++) {

            helios::vec3 v0 = reconstructed_trunk_triangles.at(g).at(t).vertex0;
            helios::vec3 v1 = reconstructed_trunk_triangles.at(g).at(t).vertex1;
            helios::vec3 v2 = reconstructed_trunk_triangles.at(g).at(t).vertex2;

            visualizer->addTriangle(v0, v1, v2, trunk_color, Visualizer::COORDINATES_CARTESIAN);
        }
    }
}

std::vector<uint> LiDARcloud::addLeafReconstructionToContext(Context *context) const {
    return addLeafReconstructionToContext(context, helios::make_int2(1, 1));
}

std::vector<uint> LiDARcloud::addLeafReconstructionToContext(Context *context, const int2 &subpatches) const {

    std::vector<uint> UUIDs;

    std::vector<uint> UUID_leaf_template;
    if (subpatches.x > 1 || subpatches.y > 1) {
        UUID_leaf_template = context->addTile(make_vec3(0, 0, 0), make_vec2(1, 1), make_SphericalCoord(0, 0), subpatches, reconstructed_alphamasks_maskfile.c_str());
    }

    size_t Ngroups = reconstructed_alphamasks_center.size();

    for (size_t g = 0; g < Ngroups; g++) {

        helios::RGBcolor color = helios::RGB::red;

        uint zone = reconstructed_alphamasks_gridcell.at(g);

        if (reconstructed_alphamasks_size.at(g).x > 0 && reconstructed_alphamasks_size.at(g).y > 0) {
            std::vector<uint> UUIDs_leaf;
            if (subpatches.x == 1 && subpatches.y == 1) {
                UUIDs_leaf.push_back(context->addPatch(reconstructed_alphamasks_center.at(g), reconstructed_alphamasks_size.at(g), reconstructed_alphamasks_rotation.at(g), reconstructed_alphamasks_maskfile.c_str()));
            } else {
                UUIDs_leaf = context->copyPrimitive(UUID_leaf_template);
                context->scalePrimitive(UUIDs_leaf, make_vec3(reconstructed_alphamasks_size.at(g).x, reconstructed_alphamasks_size.at(g).y, 1));
                context->rotatePrimitive(UUIDs_leaf, -reconstructed_alphamasks_rotation.at(g).elevation, "x");
                context->rotatePrimitive(UUIDs_leaf, -reconstructed_alphamasks_rotation.at(g).azimuth, "z");
                context->translatePrimitive(UUIDs_leaf, reconstructed_alphamasks_center.at(g));
            }
            context->setPrimitiveData(UUIDs_leaf, "gridCell", zone);
            uint flag = reconstructed_alphamasks_direct_flag.at(g);
            context->setPrimitiveData(UUIDs_leaf, "directFlag", flag);
            UUIDs.insert(UUIDs.end(), UUIDs_leaf.begin(), UUIDs_leaf.end());
        }
    }

    context->deletePrimitive(UUID_leaf_template);

    return UUIDs;
}

std::vector<uint> LiDARcloud::addReconstructedTriangleGroupsToContext(helios::Context *context) const {

    std::vector<uint> UUIDs;

    size_t Ngroups = reconstructed_triangles.size();

    for (size_t g = 0; g < Ngroups; g++) {

        // randu(0,N-1) rather than round(randu()*(N-1)): the latter rounds a continuous draw to
        // nearest, which gives the first and last group only half the weight of the others.
        int leafGroup = context->randu(0, int(Ngroups) - 1);

        for (size_t t = 0; t < reconstructed_triangles.at(g).size(); t++) {

            helios::vec3 v0 = reconstructed_triangles.at(g).at(t).vertex0;
            helios::vec3 v1 = reconstructed_triangles.at(g).at(t).vertex1;
            helios::vec3 v2 = reconstructed_triangles.at(g).at(t).vertex2;

            RGBcolor color = reconstructed_triangles.at(g).at(t).color;

            UUIDs.push_back(context->addTriangle(v0, v1, v2, color));

            uint zone = reconstructed_triangles.at(g).at(t).gridcell;
            context->setPrimitiveData(UUIDs.back(), "gridCell", zone);

            context->setPrimitiveData(UUIDs.back(), "leafGroup", leafGroup);
        }
    }

    return UUIDs;
}

std::vector<uint> LiDARcloud::addTrunkReconstructionToContext(Context *context) const {

    std::vector<uint> UUIDs;

    size_t Ngroups = reconstructed_trunk_triangles.size();

    for (size_t g = 0; g < Ngroups; g++) {

        for (size_t t = 0; t < reconstructed_trunk_triangles.at(g).size(); t++) {

            helios::vec3 v0 = reconstructed_trunk_triangles.at(g).at(t).vertex0;
            helios::vec3 v1 = reconstructed_trunk_triangles.at(g).at(t).vertex1;
            helios::vec3 v2 = reconstructed_trunk_triangles.at(g).at(t).vertex2;

            RGBcolor color = reconstructed_trunk_triangles.at(g).at(t).color;

            UUIDs.push_back(context->addTriangle(v0, v1, v2, color));
        }
    }

    return UUIDs;
}

void LiDARcloud::getHitBoundingBox(helios::vec3 &boxmin, helios::vec3 &boxmax) const {

    if (hits.empty()) {
        helios_runtime_error("ERROR (LiDARcloud::getHitBoundingBox): There are no hit points in the point cloud, so it has no bounding box.");
    }

    boxmin = make_vec3(1e6, 1e6, 1e6);
    boxmax = make_vec3(-1e6, -1e6, -1e6);

    for (std::size_t i = 0; i < hits.size(); i++) {

        vec3 xyz = getHitXYZ(i);

        if (xyz.x < boxmin.x) {
            boxmin.x = xyz.x;
        }
        if (xyz.x > boxmax.x) {
            boxmax.x = xyz.x;
        }
        if (xyz.y < boxmin.y) {
            boxmin.y = xyz.y;
        }
        if (xyz.y > boxmax.y) {
            boxmax.y = xyz.y;
        }
        if (xyz.z < boxmin.z) {
            boxmin.z = xyz.z;
        }
        if (xyz.z > boxmax.z) {
            boxmax.z = xyz.z;
        }
    }
}

void LiDARcloud::getGridBoundingBox(helios::vec3 &boxmin, helios::vec3 &boxmax) const {

    if (getGridCellCount() == 0) {
        helios_runtime_error("ERROR (LiDARcloud::getGridBoundingBox): There are no grid cells in the point cloud, so the grid has no bounding box. Add a grid with addGrid() or addGridCell(), or load one from XML.");
    }

    boxmin = make_vec3(1e6, 1e6, 1e6);
    boxmax = make_vec3(-1e6, -1e6, -1e6);

    for (uint c = 0; c < getGridCellCount(); c++) {

        vec3 center = getCellCenterUnrotated(c);
        vec3 size = getCellSize(c);
        vec3 cellanchor = getCellGlobalAnchor(c);
        float rotation = getCellRotationRadians(c);

        vec3 cellmin = center - 0.5f * size;
        vec3 cellmax = center + 0.5f * size;

        // Enclose all eight corners of the un-rotated lattice box, each rotated about the grid anchor by the cell's
        // azimuthal rotation (about +z). Rotating only the min and max corners does NOT bound the rotated box: for a
        // 0.6 m cell at 30 degrees it reports one horizontal extent 3.7x too small (and swaps min/max past 90
        // degrees), which under-sizes the ray cull that syntheticScan() derives from this box. Matches the eight-corner
        // construction in addGridWireFrametoVisualizer().
        for (int b = 0; b < 8; b++) {
            vec3 corner = make_vec3((b & 1) ? cellmax.x : cellmin.x, (b & 2) ? cellmax.y : cellmin.y, (b & 4) ? cellmax.z : cellmin.z);
            if (fabsf(rotation) > 1e-6f) {
                corner = rotatePointAboutLine(corner, cellanchor, make_vec3(0, 0, 1), rotation);
            }

            boxmin.x = std::min(boxmin.x, corner.x);
            boxmax.x = std::max(boxmax.x, corner.x);
            boxmin.y = std::min(boxmin.y, corner.y);
            boxmax.y = std::max(boxmax.y, corner.y);
            boxmin.z = std::min(boxmin.z, corner.z);
            boxmax.z = std::max(boxmax.z, corner.z);
        }
    }
}

void LiDARcloud::distanceFilter(float maxdistance) {

    std::size_t delete_count = 0;

    // A virtualized gap-filled miss sits at LIDAR_MISS_DISTANCE from its scan origin by construction, so
    // any threshold below that deletes every one of them. Drop the whole population by clearing the
    // occupancy sets rather than materializing tens of millions of points only to delete each in turn --
    // observably identical, including the reported count.
    if (Nvirtual > 0 && maxdistance < LIDAR_MISS_DISTANCE) {
        delete_count += size_t(Nvirtual);
        discardVirtualMisses();
    }

    for (int i = (getHitCount() - 1); i >= 0; i--) {

        vec3 xyz = getHitXYZ(i);
        // Range is measured from the beam's own emission origin (per-pulse for moving scans, scan origin for static).
        vec3 r = xyz - getHitOrigin(i);

        if (r.magnitude() > maxdistance) {
            deleteHitPoint(i);
            delete_count++;
        }
    }

    if (printmessages) {
        std::cout << "Removed " << delete_count << " hit points based on distance filter." << std::endl;
    }
}

void LiDARcloud::reflectanceFilter(float minreflectance) {

    std::size_t delete_count = 0;
    for (int r = (getHitCount() - 1); r >= 0; r--) {
        if (doesHitDataExist(r, "reflectance")) {
            double R = getHitData(r, "reflectance");
            if (R < minreflectance) {
                deleteHitPoint(r);
                delete_count++;
            }
        }
    }

    if (printmessages) {
        std::cout << "Removed " << delete_count << " hit points based on reflectance filter." << std::endl;
    }
}

void LiDARcloud::scalarFilter(const char *scalar_field, float threshold, const char *comparator) {

    std::size_t delete_count = 0;
    for (int r = (getHitCount() - 1); r >= 0; r--) {
        if (doesHitDataExist(r, scalar_field)) {
            double R = getHitData(r, scalar_field);
            if (strcmp(comparator, "<") == 0) {
                if (R < threshold) {
                    deleteHitPoint(r);
                    delete_count++;
                }
            } else if (strcmp(comparator, ">") == 0) {
                if (R > threshold) {
                    deleteHitPoint(r);
                    delete_count++;
                }
            } else if (strcmp(comparator, "=") == 0) {
                if (R == threshold) {
                    deleteHitPoint(r);
                    delete_count++;
                }
            }
        }
    }

    if (printmessages) {
        std::cout << "Removed " << delete_count << " hit points based on scalar filter." << std::endl;
    }
}

void LiDARcloud::xyzFilter(float xmin, float xmax, float ymin, float ymax, float zmin, float zmax) {

    xyzFilter(xmin, xmax, ymin, ymax, zmin, zmax, true);
}

void LiDARcloud::xyzFilter(float xmin, float xmax, float ymin, float ymax, float zmin, float zmax, bool deleteOutside) {

    if (xmin > xmax || ymin > ymax || zmin > zmax) {
        std::cout << "WARNING: at least one minimum value provided is greater than one maximum value. " << std::endl;
    }

    std::size_t delete_count = 0;

    if (deleteOutside) {
        for (int i = (getHitCount() - 1); i >= 0; i--) {
            vec3 xyz = getHitXYZ(i);

            if (xyz.x < xmin || xyz.x > xmax || xyz.y < ymin || xyz.y > ymax || xyz.z < zmin || xyz.z > zmax) {
                deleteHitPoint(i);
                delete_count++;
            }
        }
    } else {
        for (int i = (getHitCount() - 1); i >= 0; i--) {
            vec3 xyz = getHitXYZ(i);

            if (xyz.x >= xmin && xyz.x < xmax && xyz.y > ymin && xyz.y < ymax && xyz.z > zmin && xyz.z < zmax) {
                deleteHitPoint(i);
                delete_count++;
            }
        }
    }


    if (printmessages) {
        std::cout << "Removed " << delete_count << " hit points based on provided bounding box." << std::endl;
    }
}

// bool sortcol0( const std::vector<float>& v0, const std::vector<float>& v1 ){
//   return v0.at(0)<v1.at(0);
// }

// bool sortcol1( const std::vector<float>& v0, const std::vector<float>& v1 ){
//   return v0.at(1)<v1.at(1);
// }

bool sortcol0(const std::vector<double> &v0, const std::vector<double> &v1) {
    return v0.at(0) < v1.at(0);
}

bool sortcol1(const std::vector<double> &v0, const std::vector<double> &v1) {
    return v0.at(1) < v1.at(1);
}

namespace {

    //! Median of a vector of doubles (modifies the input via nth_element). Caller guarantees non-empty.
    double median_double(std::vector<double> &v) {
        const size_t n = v.size();
        const size_t mid = n / 2;
        std::nth_element(v.begin(), v.begin() + mid, v.end());
        const double hi = v.at(mid);
        if (n % 2 == 1) {
            return hi;
        }
        // even count: average the two central order statistics
        const double lo = *std::max_element(v.begin(), v.begin() + mid);
        return 0.5 * (lo + hi);
    }

    //! Robust line fit y = slope*x + intercept using the Theil-Sen estimator (median of pairwise slopes).
    /**
     * The slope is the median over all sample pairs of (y_j - y_i)/(x_j - x_i); the intercept is the
     * median of (y_i - slope*x_i). Theil-Sen has a ~29% breakdown point and requires no tuning, which
     * makes it well suited to noisy encoder angles with occasional gross outliers. Pairs with x_i == x_j
     * are skipped. To bound the O(n^2) pair count, when the sample is large a deterministic strided subset
     * of pairs is used (fixed stride, not RNG) so results are reproducible.
     *
     * \param[in] x Predictor samples (e.g. column index).
     * \param[in] y Response samples (e.g. measured azimuth).
     * \param[out] slope Fitted slope.
     * \param[out] intercept Fitted intercept.
     * \return true if a fit was produced (>=2 samples with distinct x), false otherwise.
     */

    //! Least squares for y = c0 + c1*x; degenerate x (every sample equal) falls back to the mean.
    void lineFit(const std::vector<double> &x, const std::vector<double> &y, double &c0, double &c1) {
        const double n = (double) x.size();
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (size_t i = 0; i < x.size(); i++) {
            sx += x[i];
            sy += y[i];
            sxx += x[i] * x[i];
            sxy += x[i] * y[i];
        }
        const double denom = n * sxx - sx * sx;
        if (std::fabs(denom) < 1e-12) {
            c1 = 0.0;
            c0 = (n > 0) ? sy / n : 0.0;
            return;
        }
        c1 = (n * sxy - sx * sy) / denom;
        c0 = (sy - c1 * sx) / n;
    }

    //! Weighted least squares azimuth = a0 + a1*column + a2*row over scan-grid samples.
    //! Each sample should be weighted by how well its direction determines its azimuth -- sin^2 of its zenith, since an
    //! azimuth error displaces a beam by sin(zenith) times as much -- so that a return at the zenith or nadir, whose
    //! azimuth is meaningless, carries no weight. The samples are unwrapped across the 0/2pi seam against a per-column
    //! reference (the weighted circular mean of the column's samples), and those references are unwrapped along the
    //! columns using the median column-to-column advance, so neither a stray sample nor a run of empty columns can put
    //! the fit on the wrong branch. (Unwrapping every sample in one chain, as before, let a single pole sample shift
    //! every later column by a full turn.) When the samples span a single column or a single row the plane is
    //! degenerate and that coefficient is fixed at zero.
    //! \return Weighted RMS residual of the fit in radians.
    double fitAzimuthPlane(const std::vector<double> &scol, const std::vector<double> &srow, const std::vector<double> &saz, const std::vector<double> &sweight, double &a0, double &a1, double &a2) {
        const size_t n = scol.size();
        a0 = a1 = a2 = 0.0;
        if (n == 0) {
            return 0.0;
        }
        double total_weight = 0.0;
        for (double w: sweight) {
            total_weight += w;
        }
        const bool unit_weights = !(total_weight > 0.0); // every sample at a pole: fall back to equal weights
        auto weight = [&](size_t i) { return unit_weights ? 1.0 : sweight[i]; };
        auto wrap = [](double a) { return a - 2.0 * M_PI * std::floor((a + M_PI) / (2.0 * M_PI)); }; // to [-pi, pi)

        std::vector<size_t> order(n);
        for (size_t i = 0; i < n; i++) {
            order[i] = i;
        }
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return scol[a] < scol[b]; });

        // Per-column references: the weighted circular mean of each column's samples.
        std::vector<double> ref_col, ref_az;
        std::vector<std::pair<size_t, size_t>> ref_span; // [first, last) positions in `order`
        for (size_t k = 0; k < n;) {
            size_t e = k;
            double sx = 0.0, sy = 0.0;
            while (e < n && scol[order[e]] == scol[order[k]]) {
                const size_t i = order[e];
                sx += weight(i) * std::cos(saz[i]);
                sy += weight(i) * std::sin(saz[i]);
                e++;
            }
            ref_col.push_back(scol[order[k]]);
            ref_az.push_back((sx != 0.0 || sy != 0.0) ? std::atan2(sy, sx) : saz[order[k]]);
            ref_span.emplace_back(k, e);
            k = e;
        }
        // The column-to-column advance, from neighbouring references; then the references unwrapped along the columns.
        std::vector<double> advances;
        for (size_t r = 1; r < ref_col.size(); r++) {
            const double dc = ref_col[r] - ref_col[r - 1];
            if (dc > 0.0 && dc <= 4.0) {
                advances.push_back(wrap(ref_az[r] - ref_az[r - 1]) / dc);
            }
        }
        const double advance = advances.empty() ? 0.0 : median_double(advances);
        std::vector<double> ref_unwrapped(ref_col.size());
        for (size_t r = 0; r < ref_col.size(); r++) {
            if (r == 0) {
                ref_unwrapped[r] = ref_az[r];
            } else {
                const double predicted = ref_unwrapped[r - 1] + advance * (ref_col[r] - ref_col[r - 1]);
                ref_unwrapped[r] = predicted + wrap(ref_az[r] - predicted);
            }
        }

        double W = 0, Sc = 0, Sr = 0, Sa = 0, Scc = 0, Srr = 0, Scr = 0, Sca = 0, Sra = 0;
        std::vector<double> uaz(n);
        for (size_t r = 0; r < ref_col.size(); r++) {
            for (size_t k = ref_span[r].first; k < ref_span[r].second; k++) {
                const size_t i = order[k];
                const double a = ref_unwrapped[r] + wrap(saz[i] - ref_unwrapped[r]);
                uaz[i] = a;
                const double w = weight(i), col = scol[i], row = srow[i];
                W += w;
                Sc += w * col;
                Sr += w * row;
                Sa += w * a;
                Scc += w * col * col;
                Srr += w * row * row;
                Scr += w * col * row;
                Sca += w * col * a;
                Sra += w * row * a;
            }
        }
        // Normal equations [W Sc Sr; Sc Scc Scr; Sr Scr Srr] [a0 a1 a2]^T = [Sa Sca Sra]^T, by Cramer's rule.
        const double det = W * (Scc * Srr - Scr * Scr) - Sc * (Sc * Srr - Scr * Sr) + Sr * (Sc * Scr - Scc * Sr);
        const double scale = std::max(1e-300, W * Scc * Srr);
        if (std::fabs(det) > 1e-12 * scale) {
            a0 = (Sa * (Scc * Srr - Scr * Scr) - Sc * (Sca * Srr - Scr * Sra) + Sr * (Sca * Scr - Scc * Sra)) / det;
            a1 = (W * (Sca * Srr - Scr * Sra) - Sa * (Sc * Srr - Scr * Sr) + Sr * (Sc * Sra - Sca * Sr)) / det;
            a2 = (W * (Scc * Sra - Sca * Scr) - Sc * (Sc * Sra - Sca * Sr) + Sa * (Sc * Scr - Scc * Sr)) / det;
        } else {
            // Degenerate plane (one column or one row): weighted line in the column.
            const double denom = W * Scc - Sc * Sc;
            if (std::fabs(denom) > 1e-12 * std::max(1e-300, W * Scc)) {
                a1 = (W * Sca - Sc * Sa) / denom;
                a0 = (Sa - a1 * Sc) / W;
            } else {
                a1 = 0.0;
                a0 = W > 0.0 ? Sa / W : 0.0;
            }
            a2 = 0.0;
        }
        double ss = 0.0;
        for (size_t i = 0; i < n; i++) {
            const double e = uaz[i] - (a0 + a1 * scol[i] + a2 * srow[i]);
            ss += weight(i) * e * e;
        }
        return W > 0.0 ? std::sqrt(ss / W) : 0.0;
    }

    //! Eigenvector of the smallest eigenvalue of a symmetric 3x3 matrix (Jacobi rotations).
    helios::vec3 smallestEigenvector3(double m[3][3]) {
        double v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        for (int sweep = 0; sweep < 50; sweep++) {
            double off = std::fabs(m[0][1]) + std::fabs(m[0][2]) + std::fabs(m[1][2]);
            if (off < 1e-15) {
                break;
            }
            for (int p = 0; p < 3; p++) {
                for (int q = p + 1; q < 3; q++) {
                    if (std::fabs(m[p][q]) < 1e-300) {
                        continue;
                    }
                    const double theta = (m[q][q] - m[p][p]) / (2.0 * m[p][q]);
                    const double t = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                    const double c = 1.0 / std::sqrt(t * t + 1.0), sn = t * c;
                    for (int k = 0; k < 3; k++) {
                        const double mkp = m[k][p], mkq = m[k][q];
                        m[k][p] = c * mkp - sn * mkq;
                        m[k][q] = sn * mkp + c * mkq;
                    }
                    for (int k = 0; k < 3; k++) {
                        const double mpk = m[p][k], mqk = m[q][k];
                        m[p][k] = c * mpk - sn * mqk;
                        m[q][k] = sn * mpk + c * mqk;
                    }
                    for (int k = 0; k < 3; k++) {
                        const double vkp = v[k][p], vkq = v[k][q];
                        v[k][p] = c * vkp - sn * vkq;
                        v[k][q] = sn * vkp + c * vkq;
                    }
                }
            }
        }
        int imin = 0;
        for (int i = 1; i < 3; i++) {
            if (m[i][i] < m[imin][imin]) {
                imin = i;
            }
        }
        return helios::make_vec3(float(v[0][imin]), float(v[1][imin]), float(v[2][imin]));
    }

    //! Smallest signed difference between two angles, in (-pi, pi].
    double wrapAngle(double a) {
        a = std::fmod(a + M_PI, 2.0 * M_PI);
        if (a < 0.0) {
            a += 2.0 * M_PI;
        }
        return a - M_PI;
    }
} // namespace

namespace {
    //! Keep one return per pulse: the one with the largest (or smallest) value of a scalar field.
    /**
     * A pulse is identified by its scan and its time stamp together. Time stamps alone are not unique across scans: every static synthetic
     * scan numbers its pulses from zero, and real scans often carry time relative to the start of the scan.
     */
    void filterPulseReturns(LiDARcloud &cloud, const char *scalar, bool keep_largest, const std::string &method_name, const std::string &filter_name) {
        struct PulseReturn {
            int scanID;
            double timestamp;
            double value;
            size_t hit_index;
        };

        const size_t hit_count = cloud.getHitCount();
        std::vector<PulseReturn> returns;
        returns.reserve(hit_count);
        for (uint r = 0; r < hit_count; r++) {
            if (!cloud.doesHitDataExist(r, "timestamp")) {
                helios_runtime_error("ERROR (LiDARcloud::" + method_name + "): Hit point " + std::to_string(r) + " does not have scalar data 'timestamp', which is required for " + filter_name + " pulse filtering.");
            } else if (!cloud.doesHitDataExist(r, scalar)) {
                helios_runtime_error("ERROR (LiDARcloud::" + method_name + "): Hit point " + std::to_string(r) + " does not have scalar data '" + scalar + "', which is required for " + filter_name + " pulse filtering.");
            }
            returns.push_back({cloud.getHitScanID(r), cloud.getHitData(r, "timestamp"), cloud.getHitData(r, scalar), r});
        }

        // Order by pulse, and within a pulse so that the return to keep comes first
        std::sort(returns.begin(), returns.end(), [keep_largest](const PulseReturn &a, const PulseReturn &b) {
            if (a.scanID != b.scanID) {
                return a.scanID < b.scanID;
            }
            if (a.timestamp != b.timestamp) {
                return a.timestamp < b.timestamp;
            }
            if (a.value != b.value) {
                return keep_largest ? a.value > b.value : a.value < b.value;
            }
            return a.hit_index < b.hit_index;
        });

        std::vector<size_t> to_delete;
        for (size_t i = 1; i < returns.size(); i++) {
            const bool same_pulse = returns[i].scanID == returns[i - 1].scanID && returns[i].timestamp == returns[i - 1].timestamp;
            if (same_pulse) {
                to_delete.push_back(returns[i].hit_index);
            }
        }

        // Delete from the highest index down so that the remaining indices stay valid
        std::sort(to_delete.begin(), to_delete.end());
        for (size_t i = to_delete.size(); i-- > 0;) {
            cloud.deleteHitPoint(uint(to_delete[i]));
        }
    }
} // namespace

void LiDARcloud::maxPulseFilter(const char *scalar) {

    if (printmessages) {
        std::cout << "Filtering point cloud by maximum " << scalar << " per pulse..." << std::flush;
    }

    filterPulseReturns(*this, scalar, true, "maxPulseFilter", "max");

    if (printmessages) {
        std::cout << "done." << std::endl;
    }
}

void LiDARcloud::minPulseFilter(const char *scalar) {

    if (printmessages) {
        std::cout << "Filtering point cloud by minimum " << scalar << " per pulse..." << std::flush;
    }

    filterPulseReturns(*this, scalar, false, "minPulseFilter", "min");

    if (printmessages) {
        std::cout << "done." << std::endl;
    }
}

void LiDARcloud::firstHitFilter() {

    if (printmessages) {
        std::cout << "Filtering point cloud to only first hits per pulse..." << std::flush;
    }

    std::vector<float> target_index;
    target_index.resize(getHitCount());
    int min_tindex = 1;

    for (std::size_t r = 0; r < target_index.size(); r++) {

        if (!doesHitDataExist(r, "target_index")) {
            std::cerr << "failed\nERROR (LiDARcloud::firstHitFilter): Hit point " << r
                      << " does not have scalar data "
                         "target_index"
                         ". No filtering will be performed."
                      << std::endl;
            return;
        }

        target_index.at(r) = getHitData(r, "target_index");

        if (target_index.at(r) == 0) {
            min_tindex = 0;
        }
    }

    for (int r = target_index.size() - 1; r >= 0; r--) {

        if (target_index.at(r) != min_tindex) {
            deleteHitPoint(r);
        }
    }

    if (printmessages) {
        std::cout << "done." << std::endl;
    }
}

void LiDARcloud::lastHitFilter() {

    if (printmessages) {
        std::cout << "Filtering point cloud to only last hits per pulse..." << std::flush;
    }

    std::vector<float> target_index;
    target_index.resize(getHitCount());
    int min_tindex = 1;

    for (std::size_t r = 0; r < target_index.size(); r++) {

        if (!doesHitDataExist(r, "target_index")) {
            std::cout << "failed\n";
            std::cerr << "ERROR (LiDARcloud::lastHitFilter): Hit point " << r
                      << " does not have scalar data "
                         "target_index"
                         ". No filtering will be performed."
                      << std::endl;
            return;
        } else if (!doesHitDataExist(r, "target_count")) {
            std::cout << "failed\n";
            std::cerr << "ERROR (LiDARcloud::lastHitFilter): Hit point " << r
                      << " does not have scalar data "
                         "target_count"
                         ". No filtering will be performed."
                      << std::endl;
            return;
        }

        target_index.at(r) = getHitData(r, "target_index");

        if (target_index.at(r) == 0) {
            min_tindex = 0;
        }
    }

    for (int r = target_index.size() - 1; r >= 0; r--) {

        float target_count = getHitData(r, "target_count");

        // Keep only the last return of each pulse: delete every hit whose index is not the pulse's final one.
        if (target_index.at(r) != target_count - 1 + min_tindex) {
            deleteHitPoint(r);
        }
    }

    if (printmessages) {
        std::cout << "done." << std::endl;
    }
}

bool LiDARcloud::fitHeadAxis(const std::vector<int> &columns, const std::vector<int> &rows, const std::vector<helios::vec3> &dirs, helios::vec3 &e1, helios::vec3 &e2, helios::vec3 &e3) {
    e1 = helios::make_vec3(1, 0, 0);
    e2 = helios::make_vec3(0, 1, 0);
    e3 = helios::make_vec3(0, 0, 1);
    // Group the samples by column, sort each column by row, and take each column's line axis as the summed
    // cross product of successive directions (the sweep's rotation axis, up to sign).
    std::vector<size_t> order(dirs.size());
    for (size_t i = 0; i < order.size(); i++) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return columns[a] != columns[b] ? columns[a] < columns[b] : rows[a] < rows[b]; });
    double scatter[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
    size_t columns_used = 0;
    for (size_t i = 0; i < order.size();) {
        size_t j = i;
        helios::vec3 acc = helios::make_vec3(0, 0, 0);
        while (j + 1 < order.size() && columns[order[j + 1]] == columns[order[i]]) {
            if (rows[order[j + 1]] != rows[order[j]]) {
                acc = acc + helios::cross(dirs[order[j]], dirs[order[j + 1]]);
            }
            j++;
        }
        const float n = acc.magnitude();
        if (n > 1e-9f) {
            const double a[3] = {acc.x / n, acc.y / n, acc.z / n};
            const double w = double(j - i); // more row pairs, more weight
            for (int r = 0; r < 3; r++) {
                for (int c = 0; c < 3; c++) {
                    scatter[r][c] += w * a[r] * a[c];
                }
            }
            columns_used++;
        }
        i = j + 1;
    }
    if (columns_used < 2) {
        return false;
    }
    helios::vec3 axis = smallestEigenvector3(scatter);
    axis.normalize();
    if (axis.z < 0.f) {
        axis = axis * -1.f;
    }
    // Within 1e-4 rad of vertical: keep the world frame, so a level scan evaluates exactly as before.
    if (std::acos(std::min(1.0, (double) axis.z)) < 1e-4) {
        return false;
    }
    e3 = axis;
    helios::vec3 seed = helios::make_vec3(1, 0, 0);
    if (std::fabs(e3.x) > 0.9f) {
        seed = helios::make_vec3(0, 1, 0);
    }
    e1 = seed - e3 * (seed * e3);
    e1.normalize();
    e2 = helios::cross(e3, e1);
    return true;
}

namespace {

    //! Exact order statistics of a stream of values that is read in passes and never held whole
    /** The gap-filler takes medians and percentiles over every return of a scan (the zenith step per pulse, the spread of
        the zeniths). Sorting them needs the scan in memory; this finds the same order statistics from repeated passes over
        the values instead. Each value is given as an integer key that orders as the value does. The first pass counts the
        keys by their leading 16 bits and, while they fit a memory limit, also keeps them: a small scan is then finished by
        an ordinary selection after that one pass. Otherwise each later pass counts, among the keys sharing the leading
        bits already found for a wanted rank, the next 16 bits, so a rank over 64-bit keys is exact after four passes
        whatever the number of values. */
    class StreamSelector {
    public:
        StreamSelector(size_t memory_limit, int key_bits) : limit(memory_limit), key_bits(key_bits), leading(65536, 0) {
        }

        void beginPass() {
            for (State &state: states) {
                state.histogram.assign(65536, 0);
            }
        }

        void add(uint64_t key) {
            if (pass == 0) {
                total++;
                leading[size_t(key >> 48)]++;
                if (!overflowed) {
                    if (kept.size() < limit) {
                        kept.push_back(key);
                    } else {
                        overflowed = true;
                        std::vector<uint64_t>().swap(kept);
                    }
                }
                return;
            }
            for (State &state: states) {
                if (state.bits < key_bits && (key >> (64 - state.bits)) == state.prefix) {
                    state.histogram[size_t((key >> (64 - state.bits - 16)) & 0xFFFFull)]++;
                }
            }
        }

        void endPass() {
            if (pass > 0) {
                for (State &state: states) {
                    if (state.bits >= key_bits) {
                        continue;
                    }
                    narrow(state, state.histogram);
                }
            }
            pass++;
        }

        //! Number of values seen (known once the first pass has ended)
        uint64_t count() const {
            return total;
        }

        //! Name the ranks wanted (0-based, each below count()), after the first pass
        void setRanks(const std::vector<uint64_t> &ranks) {
            for (uint64_t rank: ranks) {
                if (rank >= total) {
                    helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): order statistic " + std::to_string(rank) + " was asked of " + std::to_string(total) + " values.");
                }
            }
            if (!overflowed) {
                for (uint64_t rank: ranks) {
                    std::nth_element(kept.begin(), kept.begin() + std::ptrdiff_t(rank), kept.end());
                    results.push_back(kept[size_t(rank)]);
                }
                std::vector<uint64_t>().swap(kept);
                finished = true;
                return;
            }
            for (uint64_t rank: ranks) {
                State state;
                state.rank = rank;
                narrow(state, leading);
                states.push_back(state);
            }
            ranks_set = true;
        }

        //! Whether every wanted rank is known
        bool done() const {
            if (finished) {
                return true;
            }
            if (!ranks_set) {
                return false;
            }
            for (const State &state: states) {
                if (state.bits < key_bits) {
                    return false;
                }
            }
            return true;
        }

        //! Key at the i-th wanted rank
        uint64_t result(size_t i) const {
            return finished ? results[i] : (states[i].prefix << (64 - states[i].bits));
        }

    private:
        struct State {
            uint64_t rank = 0; //!< Rank wanted among the keys sharing \ref prefix
            uint64_t prefix = 0; //!< Leading bits of the key at that rank found so far
            int bits = 0; //!< How many
            std::vector<uint64_t> histogram;
        };

        //! Extend a state's prefix by the 16-bit digit holding its rank
        static void narrow(State &state, const std::vector<uint64_t> &histogram) {
            uint64_t before = 0;
            size_t digit = 0;
            for (; digit + 1 < histogram.size() && before + histogram[digit] <= state.rank; digit++) {
                before += histogram[digit];
            }
            if (before + histogram[digit] <= state.rank) {
                // Fewer values share the leading bits found so far than the earlier passes counted: the values changed.
                helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): the scan's returns were not the same on every pass over them. A source read by gapfillMissesStreamed() must supply identical returns each time a range is asked for.");
            }
            state.prefix = (state.prefix << 16) | uint64_t(digit);
            state.rank -= before;
            state.bits += 16;
        }

        size_t limit;
        int key_bits;
        int pass = 0;
        uint64_t total = 0;
        bool overflowed = false, finished = false, ranks_set = false;
        std::vector<uint64_t> leading; //!< Count of keys by their leading 16 bits (first pass)
        std::vector<uint64_t> kept; //!< The keys themselves, while they fit the limit
        std::vector<uint64_t> results;
        std::vector<State> states;
    };

    //! Integer key that orders as a float does (in the high 32 bits, so 32 key bits)
    uint64_t orderedKey(float value) {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        bits = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
        return uint64_t(bits) << 32;
    }
    float floatOfKey(uint64_t key) {
        uint32_t bits = uint32_t(key >> 32);
        bits = (bits & 0x80000000u) ? (bits & 0x7FFFFFFFu) : ~bits;
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
    //! Integer key that orders as a double does (64 key bits)
    uint64_t orderedKey(double value) {
        uint64_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return (bits & 0x8000000000000000ull) ? ~bits : (bits | 0x8000000000000000ull);
    }
    double doubleOfKey(uint64_t key) {
        uint64_t bits = (key & 0x8000000000000000ull) ? (key & 0x7FFFFFFFFFFFFFFFull) : ~key;
        double value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

    //! Ranks whose values give the median of \p count values as median_double() defines it
    std::vector<uint64_t> medianRanks(uint64_t count) {
        if (count % 2 == 1) {
            return {count / 2};
        }
        return {count / 2 - 1, count / 2};
    }
    //! The median from a selector given medianRanks(): the middle value, or the mean of the two central ones
    double medianOfSelector(const StreamSelector &selector) {
        if (selector.count() % 2 == 1) {
            return doubleOfKey(selector.result(0));
        }
        return 0.5 * (doubleOfKey(selector.result(0)) + doubleOfKey(selector.result(1)));
    }

} // namespace

LiDARcloud::ScanGridModel LiDARcloud::fitScanGridModel(uint scanID, const std::vector<int> &irow, const std::vector<int> &icol, const std::vector<helios::vec3> &sdir) const {

    ScanGridModel model;
    const ScanMetadata &scan = scans.at(scanID);
    const int Ntheta = (int) scan.Ntheta;

    // The sample is the caller's: returns that carry row/column indices inside the raster, taken at a fixed stride
    // across the scan's stored order (see gapfillCore). The stride is deterministic so the fit is reproducible run to
    // run, and spread across the whole scan so the sample is not confined to one part of the grid.
    std::vector<double> srow(irow.size()), scol(icol.size()), szen, saz;
    for (size_t i = 0; i < irow.size(); i++) {
        srow[i] = (double) irow[i];
        scol[i] = (double) icol[i];
    }
    szen.reserve(srow.size());
    saz.reserve(srow.size());

    if (srow.size() < 2) {
        helios_runtime_error("ERROR (LiDARcloud::fitScanGridModel): scan " + std::to_string(scanID) + " has fewer than two returns carrying valid 'row'/'column' indices, so its scan-grid geometry cannot be reconstructed.");
    }

    // The model is fitted in two frames and the better one kept. A scanner that was not level sweeps its columns about
    // an axis that is not +z, so a zenith measured from +z is not linear in the row; the head axis is fitted from the
    // returns and the angles are fitted about it. But the axis estimate is itself slightly biased by the azimuth drift of
    // a column sweep (the head keeps rotating while the mirror sweeps), so for a scanner that WAS level the world frame
    // fits better; the fitted frame is used only when it reduces the zenith residual.
    auto fit_in_frame = [&](ScanGridModel m) {
        szen.clear();
        saz.clear();
        for (size_t i = 0; i < sdir.size(); i++) {
            double zen, az;
            m.toFrame(sdir[i], zen, az);
            szen.push_back(zen);
            saz.push_back(az);
        }

        // ---- zenith ----
        if (scan.scanPattern == SCAN_PATTERN_SPINNING_MULTIBEAM) {
            // Channel zenith angles are non-uniform by design, so a line in `row` is the wrong model; take
            // each row's median instead. The count is bounded by the channel count, not the scan size.
            std::vector<std::vector<double>> per_row(Ntheta);
            for (size_t i = 0; i < srow.size(); i++) {
                per_row[(size_t) srow[i]].push_back(szen[i]);
            }
            m.zenith_per_row.assign(Ntheta, 0.0);
            double last = 0.0;
            for (int row = 0; row < Ntheta; row++) {
                if (!per_row[row].empty()) {
                    last = median_double(per_row[row]);
                }
                m.zenith_per_row[row] = last; // a channel with no sample inherits the previous one
            }
        } else {
            lineFit(srow, szen, m.z0, m.z1);
            double ss = 0.0;
            for (size_t i = 0; i < srow.size(); i++) {
                const double e = szen[i] - (m.z0 + m.z1 * srow[i]);
                ss += e * e;
            }
            m.zenith_residual = std::sqrt(ss / (double) srow.size());
        }

        // ---- azimuth ----
        // Weighted by sin^2(zenith): a return near the zenith or nadir says little about the azimuth of its column.
        std::vector<double> sweight(szen.size());
        for (size_t i = 0; i < szen.size(); i++) {
            const double s = std::sin(szen[i]);
            sweight[i] = s * s;
        }
        fitAzimuthPlane(scol, srow, saz, sweight, m.a0, m.a1, m.a2);

        // ---- per-row correction tables ----
        // A real sweep is not exactly a line in the row: the sweep plane need not pass through the head axis, so along a
        // column the zenith bows by a row or two and the azimuth drifts. Both repeat identically in every column, so the
        // per-row median residual over all columns is a clean estimate of them. Applied only when the bow is real (more
        // than a tenth of a row step), so an ideal raster keeps the closed-form model bit for bit.
        if (scan.scanPattern != SCAN_PATTERN_SPINNING_MULTIBEAM && Ntheta > 2) {
            std::vector<std::vector<double>> zres(Ntheta), ares(Ntheta);
            for (size_t i = 0; i < srow.size(); i++) {
                const int row = (int) srow[i];
                zres[row].push_back(szen[i] - (m.z0 + m.z1 * srow[i]));
                ares[row].push_back(wrapAngle(saz[i] - (m.a0 + m.a1 * scol[i] + m.a2 * srow[i])));
            }
            std::vector<double> zt(Ntheta, std::numeric_limits<double>::quiet_NaN()), at(Ntheta, std::numeric_limits<double>::quiet_NaN());
            size_t filled = 0;
            double max_bow = 0.0;
            for (int row = 0; row < Ntheta; row++) {
                if (zres[row].size() >= 3) {
                    zt[row] = median_double(zres[row]);
                    at[row] = median_double(ares[row]);
                    max_bow = std::max(max_bow, std::fabs(zt[row]));
                    filled++;
                }
            }
            if (filled >= 8 && max_bow > 0.1 * std::fabs(m.z1)) {
                // Interpolate rows without enough samples from their nearest sampled neighbours; extend flat at the ends.
                auto interpolate = [&](std::vector<double> &t) {
                    int prev = -1;
                    for (int row = 0; row < Ntheta; row++) {
                        if (std::isnan(t[row])) {
                            continue;
                        }
                        if (prev < 0) {
                            for (int k = 0; k < row; k++) {
                                t[k] = t[row];
                            }
                        } else {
                            for (int k = prev + 1; k < row; k++) {
                                t[k] = t[prev] + (t[row] - t[prev]) * double(k - prev) / double(row - prev);
                            }
                        }
                        prev = row;
                    }
                    for (int k = prev + 1; k < Ntheta; k++) {
                        t[k] = t[prev];
                    }
                };
                interpolate(zt);
                interpolate(at);
                m.zenith_per_row.resize(Ntheta);
                m.azimuth_per_row.resize(Ntheta);
                for (int row = 0; row < Ntheta; row++) {
                    m.zenith_per_row[row] = m.z0 + m.z1 * (double) row + zt[row];
                    m.azimuth_per_row[row] = at[row];
                }
            }
        }
        return m;
    };

    model = fit_in_frame(ScanGridModel());
    ScanGridModel head;
    {
        std::vector<helios::vec3> unit_dirs(sdir.size());
        for (size_t i = 0; i < sdir.size(); i++) {
            unit_dirs[i] = sdir[i];
            unit_dirs[i].normalize();
        }
        head.rotated = fitHeadAxis(icol, irow, unit_dirs, head.e1, head.e2, head.e3);
    }
    if (head.rotated) {
        ScanGridModel tilted = fit_in_frame(head);
        // Spinning multibeam channels carry no zenith residual to compare; keep their fitted axis as before.
        if (scan.scanPattern == SCAN_PATTERN_SPINNING_MULTIBEAM || tilted.zenith_residual < 0.9 * model.zenith_residual) {
            model = tilted;
        }
    }

    return model;
}

std::vector<double> LiDARcloud::selectOrderStatisticsByPasses(const std::vector<double> &values, const std::vector<uint64_t> &ranks, size_t memory_limit, bool as_float, size_t &passes) {
    StreamSelector selector(memory_limit, as_float ? 32 : 64);
    passes = 0;
    bool ranks_named = false;
    while (!selector.done()) {
        selector.beginPass();
        for (double value: values) {
            selector.add(as_float ? orderedKey(float(value)) : orderedKey(value));
        }
        selector.endPass();
        passes++;
        if (!ranks_named) {
            selector.setRanks(ranks);
            ranks_named = true;
        }
    }
    std::vector<double> selected(ranks.size());
    for (size_t i = 0; i < ranks.size(); i++) {
        selected[i] = as_float ? double(floatOfKey(selector.result(i))) : doubleOfKey(selector.result(i));
    }
    return selected;
}

// -------- GAP-FILL ENGINE --------- //
// Gap-filling reads a scan's returns through a ScanReturnReader, block by block and as many times as it needs, and keeps
// nothing per return: what it carries from one pass to the next is per raster column, per raster cell (one bit) or a
// bounded sample. The same code therefore fills a scan stored in the cloud (cloudScanReturnReader) and one the caller
// holds elsewhere and supplies through a callback (sourceScanReturnReader, see gapfillMissesStreamed).

void LiDARcloud::forEachReturnBlock(const ScanReturnReader &reader, bool positions, const std::function<void(const ScanReturnChunk &)> &visit) {
    ScanReturnChunk chunk;
    const size_t block = std::max<size_t>(1, gapfill_block_size);
    gapfill_passes++;
    for (size_t first = 0; first < reader.count; first += block) {
        const size_t n = std::min(block, reader.count - first);
        chunk.first = first;
        chunk.count = n;
        reader.read(first, n, positions, chunk);
        gapfill_max_block = std::max(gapfill_max_block, n);
        visit(chunk);
    }
}

LiDARcloud::ScanReturnReader LiDARcloud::cloudScanReturnReader(uint scanID, bool time_order) const {

    ensureScanIndex();
    const size_t Nreal = scanRealHitCount(scanID);
    const int slot_row = getHitDataColumnIndex("row"), slot_col = getHitDataColumnIndex("column"), slot_t = getHitDataColumnIndex("timestamp");

    ScanReturnReader reader;
    reader.count = Nreal;
    reader.has_target_index = getHitDataColumnIndex("target_index") >= 0;
    for (size_t local = 0; local < Nreal && !(reader.has_rowcolumn && reader.has_timestamp); local++) {
        const uint r = scanRealHitIndex(scanID, local);
        if (slot_row >= 0 && slot_col >= 0 && hit_data_columns[size_t(slot_row)].isPresent(r) && hit_data_columns[size_t(slot_col)].isPresent(r)) {
            reader.has_rowcolumn = true;
        }
        if (slot_t >= 0 && hit_data_columns[size_t(slot_t)].isPresent(r)) {
            reader.has_timestamp = true;
        }
    }

    // A stored hit carries a timestamp when its column marks one present, whatever the value.
    reader.timestamp_present = reader.has_timestamp;

    // The timestamp path reads the returns in time order. Stored hits usually are (a scanner's file is); when they are
    // not, the order is a permutation of the scan's returns, the one array per return this path keeps.
    std::shared_ptr<std::vector<uint>> order;
    if (time_order) {
        std::vector<double> stamps(Nreal);
        bool ordered = true;
        for (size_t local = 0; local < Nreal; local++) {
            const uint r = scanRealHitIndex(scanID, local);
            if (slot_t < 0 || !hit_data_columns[size_t(slot_t)].isPresent(r)) {
                helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): Hit " + std::to_string(r) + " is missing required 'timestamp' data. Cannot perform gap filling.");
            }
            stamps[local] = hit_data_columns[size_t(slot_t)].get(r);
            if (std::isnan(stamps[local])) {
                helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): Hit " + std::to_string(r) + " is missing required 'timestamp' data. Cannot perform gap filling.");
            }
            ordered = ordered && (local == 0 || !(stamps[local] < stamps[local - 1]));
        }
        if (!ordered) {
            order = std::make_shared<std::vector<uint>>(Nreal);
            for (size_t i = 0; i < Nreal; i++) {
                (*order)[i] = uint(i);
            }
            // Stable, so that returns sharing a timestamp keep their stored order.
            std::stable_sort(order->begin(), order->end(), [&](uint a, uint b) { return stamps[a] < stamps[b]; });
        }
    }

    // The emission origin getHitOrigin() reports for a stored hit -- its own origin_x/y/z where it carries all three, else
    // the scan origin -- with the three columns located once rather than by name for every return.
    const int slot_ox = getHitDataColumnIndex("origin_x"), slot_oy = getHitDataColumnIndex("origin_y"), slot_oz = getHitDataColumnIndex("origin_z");
    const bool origin_columns = slot_ox >= 0 && slot_oy >= 0 && slot_oz >= 0;
    const helios::vec3 scan_origin = getScanOrigin(scanID);

    reader.read = [this, scanID, order, slot_row, slot_col, slot_t, slot_ox, slot_oy, slot_oz, origin_columns, scan_origin](size_t first, size_t n, bool positions, ScanReturnChunk &chunk) {
        const double absent = std::numeric_limits<double>::quiet_NaN();
        chunk.timestamp.resize(n);
        chunk.stored.resize(positions ? n : 0);
        chunk.row.resize(positions ? n : 0);
        chunk.column.resize(positions ? n : 0);
        chunk.xyz.resize(positions ? n : 0);
        chunk.origin.resize(positions ? n : 0);
        for (size_t j = 0; j < n; j++) {
            const size_t local = order ? size_t((*order)[first + j]) : first + j;
            const uint r = scanRealHitIndex(scanID, local);
            chunk.timestamp[j] = (slot_t >= 0 && hit_data_columns[size_t(slot_t)].isPresent(r)) ? hit_data_columns[size_t(slot_t)].get(r) : absent;
            if (!positions) {
                continue; // a pass over the timestamps alone
            }
            chunk.stored[j] = local;
            chunk.row[j] = (slot_row >= 0 && hit_data_columns[size_t(slot_row)].isPresent(r)) ? hit_data_columns[size_t(slot_row)].get(r) : absent;
            chunk.column[j] = (slot_col >= 0 && hit_data_columns[size_t(slot_col)].isPresent(r)) ? hit_data_columns[size_t(slot_col)].get(r) : absent;
            chunk.xyz[j] = hits[r].position;
            chunk.origin[j] = scan_origin;
            if (origin_columns && hit_data_columns[size_t(slot_ox)].isPresent(r) && hit_data_columns[size_t(slot_oy)].isPresent(r) && hit_data_columns[size_t(slot_oz)].isPresent(r)) {
                chunk.origin[j] = helios::make_vec3(float(hit_data_columns[size_t(slot_ox)].get(r)), float(hit_data_columns[size_t(slot_oy)].get(r)), float(hit_data_columns[size_t(slot_oz)].get(r)));
            }
        }
    };
    return reader;
}

LiDARcloud::ScanReturnReader LiDARcloud::sourceScanReturnReader(uint scanID, const ScanReturnSource &source) const {

    const size_t K = source.labels.size();
    int slot_t = -1, slot_row = -1, slot_col = -1, slot_origin[3] = {-1, -1, -1};
    for (size_t k = 0; k < K; k++) {
        int *slot = nullptr;
        if (source.labels[k] == "timestamp") {
            slot = &slot_t;
        } else if (source.labels[k] == "row") {
            slot = &slot_row;
        } else if (source.labels[k] == "column") {
            slot = &slot_col;
        } else if (source.labels[k] == "origin_x") {
            slot = &slot_origin[0];
        } else if (source.labels[k] == "origin_y") {
            slot = &slot_origin[1];
        } else if (source.labels[k] == "origin_z") {
            slot = &slot_origin[2];
        }
        if (slot == nullptr) {
            continue; // a label gap-filling does not read
        }
        if (*slot >= 0) {
            helios_runtime_error("ERROR (LiDARcloud::gapfillMissesStreamed): the label '" + source.labels[k] + "' is listed more than once.");
        }
        *slot = int(k);
    }
    const int origin_labels = (slot_origin[0] >= 0 ? 1 : 0) + (slot_origin[1] >= 0 ? 1 : 0) + (slot_origin[2] >= 0 ? 1 : 0);
    if (origin_labels != 0 && origin_labels != 3) {
        helios_runtime_error("ERROR (LiDARcloud::gapfillMissesStreamed): a pulse's emission origin needs all three of 'origin_x', 'origin_y' and 'origin_z'; only " + std::to_string(origin_labels) + " of them were given.");
    }

    ScanReturnReader reader;
    reader.count = source.count;
    reader.has_timestamp = slot_t >= 0;
    reader.has_rowcolumn = slot_row >= 0 && slot_col >= 0;
    reader.has_target_index = std::find(source.labels.begin(), source.labels.end(), "target_index") != source.labels.end();

    const helios::vec3 scan_origin = getScanOrigin(scanID);
    const std::function<void(size_t, size_t, double *, double *)> read_source = source.read;
    auto positions_buffer = std::make_shared<std::vector<double>>();
    auto values_buffer = std::make_shared<std::vector<double>>();
    const int ox = slot_origin[0], oy = slot_origin[1], oz = slot_origin[2];
    reader.read = [read_source, positions_buffer, values_buffer, K, slot_t, slot_row, slot_col, ox, oy, oz, scan_origin](size_t first, size_t n, bool positions, ScanReturnChunk &chunk) {
        const double absent = std::numeric_limits<double>::quiet_NaN();
        // Buffers are pre-filled with NaN, so a label the callback leaves unwritten reads as absent rather than as stale data.
        positions_buffer->assign(positions ? 3 * n : 0, absent);
        values_buffer->assign(n * K, absent);
        read_source(first, n, positions ? positions_buffer->data() : nullptr, K > 0 ? values_buffer->data() : nullptr);
        const std::vector<double> &xyz = *positions_buffer, &values = *values_buffer;
        chunk.timestamp.resize(n);
        chunk.stored.resize(positions ? n : 0);
        chunk.row.resize(positions ? n : 0);
        chunk.column.resize(positions ? n : 0);
        chunk.xyz.resize(positions ? n : 0);
        chunk.origin.resize(positions ? n : 0);
        for (size_t j = 0; j < n; j++) {
            chunk.timestamp[j] = slot_t >= 0 ? values[j * K + size_t(slot_t)] : absent;
            if (positions) {
                chunk.stored[j] = first + j; // the source's order is the scan's stored order
                chunk.row[j] = slot_row >= 0 ? values[j * K + size_t(slot_row)] : absent;
                chunk.column[j] = slot_col >= 0 ? values[j * K + size_t(slot_col)] : absent;
                // Narrowed to float exactly as a stored hit's position and origin are.
                chunk.xyz[j] = helios::make_vec3(float(xyz[3 * j]), float(xyz[3 * j + 1]), float(xyz[3 * j + 2]));
                chunk.origin[j] = scan_origin;
                if (ox >= 0) {
                    const double x = values[j * K + size_t(ox)], y = values[j * K + size_t(oy)], z = values[j * K + size_t(oz)];
                    if (!std::isnan(x) && !std::isnan(y) && !std::isnan(z)) {
                        chunk.origin[j] = helios::make_vec3(float(x), float(y), float(z));
                    }
                }
            }
        }
    };
    return reader;
}

LiDARcloud::GapfillCellModel LiDARcloud::gapfillTimestampCells(uint scanID, const ScanReturnReader &reader) {

    const ScanMetadata &scan = scans.at(scanID);
    const int Ntheta = (int) scan.Ntheta, Nphi = (int) scan.Nphi;
    const double Ncells = (double) Ntheta * (double) Nphi;
    const size_t Nreal = reader.count;
    const helios::vec3 origin = getScanOrigin(scanID);
    const bool moving = scan.isMoving;

    // ---- 1. The pulse clock and the raster ----
    // A scan's returns are samples of a pulse train fired column after column. The declared clock (t0, period) with
    // ordinal = column*Ntheta + row is kept when it reproduces the timestamps and the declared raster describes the
    // beam angles -- a synthetic scan -- or when the scan is moving (its clock and raster are its trajectory's).
    // Otherwise the period is recovered from the timestamps and the raster is measured from the timestamps and the
    // beam angles, so that a declared size which only approximates the instrument's (a caller that estimates it from
    // the point count, say) still yields the instrument's misses; see 1a.
    //
    // The returns are read in time order, block by block, in as many passes as the measurements need: every quantity
    // carried from one pass to the next is per column of the raster or a bounded sample, never per return.
    GapfillCellModel model;
    model.declared_rows = Ntheta;
    model.declared_cells = Ncells;
    model.t0 = scan.t0;
    model.period = scan.pulse_period;
    model.raster_rows = Ntheta;
    model.raster_cols = Nphi;

    // First pass. Before any clock is built from the timestamps -- including the declared one, which rounded times that
    // happen to fall on multiples of its period would reproduce -- make sure a timestamp names one pulse: the returns of
    // one pulse share its time and lie along one beam, so returns that share an exact timestamp but point in different
    // directions belong to different pulses. The same pass tests the declared clock against every timestamp, samples the
    // cells it implies (for the raster check below) and begins the selection of the zenith spread.
    bool declared_clock = moving || scan.pulse_period > 0.0; // a moving scan's clock is authoritative: its trajectory is parameterized by it
    size_t shared_groups = 0, mixed_groups = 0;
    double largest_angle = 0.0;
    double resolution = std::numeric_limits<double>::infinity();
    PulseDirectionSpread pulse;
    bool pulse_open = false;
    double pulse_time = 0.0;
    helios::vec3 pulse_first_return;
    size_t pulse_returns = 0;
    auto close_pulse = [&]() {
        if (pulse_returns >= 2) {
            shared_groups++;
            if (pulse.spread > pulseCollinearityTolerance(scanID, pulse.nearest_range)) {
                mixed_groups++;
                largest_angle = std::max(largest_angle, pulse.spread);
            }
        }
    };
    size_t distinct_times = 0;
    double time_first = 0.0, time_last = 0.0;

    struct CellSample {
        size_t stored;
        int row, col;
        helios::vec3 dir;
    };
    const size_t residual_stride = std::max<size_t>(1, Nreal / SCAN_GRID_FIT_SAMPLE_LIMIT);
    const bool sample_declared_cells = !moving && scan.pulse_period > 0.0;
    std::vector<CellSample> residual_sample;

    StreamSelector zenith_select(gapfill_select_limit, 32);
    zenith_select.beginPass();
    forEachReturnBlock(reader, true, [&](const ScanReturnChunk &chunk) {
        for (size_t j = 0; j < chunk.count; j++) {
            const double t = chunk.timestamp[j];
            if (std::isnan(t)) {
                helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): return " + std::to_string(chunk.first + j) + " of scan " + std::to_string(scanID) + " is missing required 'timestamp' data. Cannot perform gap filling.");
            }
            if (pulse_open && t < pulse_time) {
                std::ostringstream shown;
                shown << std::setprecision(17) << t << " follows " << pulse_time;
                helios_runtime_error("ERROR (LiDARcloud::gapfillMissesStreamed): the returns of scan " + std::to_string(scanID) + " are not supplied in time order: at return " + std::to_string(chunk.first + j) + ", timestamp " + shown.str() +
                                     ". The timestamp route reads the scan as the pulse train it is, so the source must deliver its returns sorted by timestamp.");
            }
            if (!pulse_open || t != pulse_time) {
                close_pulse();
                if (pulse_open) {
                    resolution = std::min(resolution, t - pulse_time);
                } else {
                    time_first = t;
                }
                pulse_open = true;
                pulse_time = t;
                pulse_first_return = chunk.xyz[j];
                pulse_returns = 1;
                distinct_times++;
            } else {
                // A second return at this time: only now is the emission origin needed (a pose lookup for a moving scan).
                if (pulse_returns == 1) {
                    beginPulseSpread(scanID, t, pulse_first_return, pulse);
                }
                addToPulseSpread(chunk.xyz[j], pulse);
                pulse_returns++;
            }
            time_last = t;

            if (!moving && declared_clock) {
                const double ord = (t - scan.t0) / scan.pulse_period;
                declared_clock = std::isfinite(ord) && std::fabs(ord - std::round(ord)) <= 1e-6 && ord >= -0.5 && ord < Ncells - 0.5;
            }
            if (sample_declared_cells && chunk.stored[j] % residual_stride == 0) {
                int row = -1, col = -1;
                if (model.cell(0, t, row, col)) {
                    helios::vec3 d = chunk.xyz[j] - origin;
                    d.normalize();
                    residual_sample.push_back({chunk.stored[j], row, col, d});
                }
            }
            zenith_select.add(orderedKey(cart2sphere(chunk.xyz[j] - origin).zenith));
        }
    });
    close_pulse();
    zenith_select.endPass();

    if (mixed_groups != 0 && double(mixed_groups) > 0.01 * double(shared_groups)) {
        const double tolerance = pulseCollinearityTolerance(scanID);
        const double span = time_last - time_first;
        const std::string clock = moving ? "the scan's declared pulse period is " + std::to_string(scan.pulse_period) + " s"
                                         : "the scan's declared " + std::to_string(scan.Ntheta) + " x " + std::to_string(scan.Nphi) + " raster over its " + std::to_string(span) + " s implies about " + std::to_string(span / Ncells) + " s per pulse";
        helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): the timestamps of scan " + std::to_string(scanID) + " do not identify its pulses: " + std::to_string(mixed_groups) + " of the " + std::to_string(shared_groups) +
                             " timestamps shared by several returns are shared by returns pointing in different directions (up to " + std::to_string(largest_angle * 180.0 / M_PI) + " degrees apart, more than a quarter of the raster step of " +
                             std::to_string(4.0 * tolerance * 180.0 / M_PI) + " degrees and more than the angle " + std::to_string(std::lround(pulse_emission_offset_tolerance * 1000.0)) +
                             " mm subtends at the group's nearest return), which the returns of one pulse cannot do. The timestamps appear to have been rounded more coarsely than the scanner fires (a 32-bit float " +
                             "round-trip, for example): their resolution is " + std::to_string(resolution) + " s (the smallest spacing between distinct timestamps), while " + clock +
                             ". A pulse clock recovered from them would be the rounding step, and misses synthesized on it would land in the wrong cells." + roundedTimestampRemedy(scanID, reader.has_target_index));
    }

    // A declared clock fixes every return's pulse ordinal; whether column*Ntheta + row then describes the instrument's
    // raster is checked against the beam angles, because the declared size may be an estimate. The zenith of the
    // returns, measured about the fitted head axis, must be linear in the row to within the same tolerance the core
    // applies (see gapfillCore).
    bool period_known = false;
    if (declared_clock && !moving) {
        std::sort(residual_sample.begin(), residual_sample.end(), [](const CellSample &a, const CellSample &b) { return a.stored < b.stored; });
        double residual = std::numeric_limits<double>::infinity(), row_step = 0.0;
        if (residual_sample.size() >= 2) {
            std::vector<int> icol, irow;
            std::vector<helios::vec3> dirs;
            for (const CellSample &sample: residual_sample) {
                irow.push_back(sample.row);
                icol.push_back(sample.col);
                dirs.push_back(sample.dir);
            }
            ScanGridModel probe;
            probe.rotated = fitHeadAxis(icol, irow, dirs, probe.e1, probe.e2, probe.e3);
            std::vector<double> srow(irow.size()), szen(irow.size());
            for (size_t i = 0; i < irow.size(); i++) {
                double zen, az;
                probe.toFrame(dirs[i], zen, az);
                srow[i] = irow[i];
                szen[i] = zen;
            }
            double z0, z1;
            lineFit(srow, szen, z0, z1);
            double ss = 0.0;
            for (size_t i = 0; i < srow.size(); i++) {
                const double e = szen[i] - (z0 + z1 * srow[i]);
                ss += e * e;
            }
            row_step = z1;
            residual = std::sqrt(ss / (double) srow.size());
        }
        if (!(residual <= std::max(SCAN_GRID_RESIDUAL_FLOOR, 20.0 * std::fabs(row_step)))) {
            declared_clock = false; // the clock is right, but the declared raster is not the instrument's
            period_known = true;
        }
    }
    std::vector<CellSample>().swap(residual_sample);

    if (!declared_clock) {
        // ---- 1a. Measure the raster from the timestamps and the beam angles ----
        // A terrestrial scanner fires its pulses on a regular clock in columns: within a column the beam advances one row
        // per pulse, and the next column starts one column period later -- Ntheta pulse periods for a continuous pulse
        // train, many more when the mirror has dead time between columns. Nothing below relies on the declared
        // Ntheta x Nphi, which may only approximate the instrument's: columns are found where the zenith jumps back, rows
        // are counted in pulses from each column's first return and anchored to the declared zenith range, and columns
        // are numbered by the column period and anchored to the declared azimuth range. The raster holds as many rows and
        // columns of the measured spacing as the declared angular extent spans (the declared count when it agrees to
        // within one), and the scan's declared size is updated to it.
        double period = scan.pulse_period;

        // Visit each distinct timestamp of the scan in order, with its index among them.
        auto for_each_distinct_time = [&](const auto &visit) {
            bool have = false;
            double previous = 0.0;
            size_t index = 0;
            forEachReturnBlock(reader, false, [&](const ScanReturnChunk &chunk) {
                for (size_t j = 0; j < chunk.count; j++) {
                    const double t = chunk.timestamp[j];
                    if (have && t == previous) {
                        continue;
                    }
                    if (have) {
                        index++;
                    }
                    have = true;
                    previous = t;
                    visit(t, index);
                }
            });
        };

        if (!period_known) {
            // Period. The spacing of consecutive returns is the period up to the absolute precision of the timestamps
            // (a quarter of a microsecond at GPS magnitudes, so a few tenths of a percent of a 10 kHz period), which over
            // a scan of millions of pulses drifts by whole pulses. Baselines of many pulses divide that error by their
            // length, but a baseline can only be counted in pulses once the period is known well enough that the count
            // rounds correctly -- so the estimate is refined over baselines of increasing length, each stage reliable
            // because the previous one made it so. The directions are not used for this: the measured raster below is
            // deliberately independent of the declared Ntheta x Nphi grid, so that an instrument whose true grid differs
            // from the declared one is still reconstructed from its own timing.
            if (distinct_times < 2) {
                helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): scan " + std::to_string(scanID) + " has returns at fewer than two distinct timestamps, so its pulse period cannot be determined.");
            }
            const size_t pair_stride = std::max<size_t>(1, distinct_times / SCAN_GRID_FIT_SAMPLE_LIMIT);
            std::vector<double> spacing;
            {
                double anchor = 0.0;
                bool anchored = false;
                for_each_distinct_time([&](double t, size_t index) {
                    if (anchored) {
                        spacing.push_back(t - anchor); // the spacing after a sampled timestamp
                        anchored = false;
                    }
                    if (index % pair_stride == 0) {
                        anchor = t;
                        anchored = true;
                    }
                });
            }
            period = median_double(spacing);
            if (!(period > 0.0) || !std::isfinite(period)) {
                helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): scan " + std::to_string(scanID) + " has a degenerate timestamp spacing (" + std::to_string(period) + "); cannot reconstruct its pulse clock.");
            }
            // The starting estimate can be off by the timestamps' quantum (a GPS-epoch double resolves a quarter
            // microsecond, a few percent of a fast scanner's period), so the first baseline is short enough that that
            // error still rounds to the right pulse count, and each stage lengthens it by only what the previous stage's
            // precision allows. A stage is one pass: each sampled timestamp waits, in order, for the first later one at
            // least a baseline away.
            const double span_pulses = (time_last - time_first) / period;
            for (double baseline = 4.0; baseline < span_pulses; baseline *= 4.0) {
                std::vector<double> estimates;
                std::vector<std::pair<double, double>> waiting; // (sampled timestamp, the time a baseline after it)
                size_t next_waiting = 0;
                for_each_distinct_time([&](double t, size_t index) {
                    while (next_waiting < waiting.size() && waiting[next_waiting].second <= t) {
                        const double start = waiting[next_waiting].first;
                        next_waiting++;
                        const double pulses = std::round((t - start) / period);
                        if (pulses >= 0.5 * baseline && pulses <= 4.0 * baseline) {
                            estimates.push_back((t - start) / pulses);
                        }
                    }
                    if (index % pair_stride == 0) {
                        waiting.emplace_back(t, t + baseline * period);
                    }
                });
                if (estimates.empty()) {
                    break;
                }
                period = median_double(estimates);
            }
        }
        model.period = period;

        // Columns. Consecutive returns lie in the same column when the zenith between them advanced by as many rows as
        // pulses were fired; across a column boundary it falls short by at least a whole column of rows, which is more
        // than the zenith spread of all the scan's returns. A shortfall above half that spread therefore separates
        // columns, whatever the column period and whatever the declared size.
        //
        // Both thresholds are order statistics over every return (the median zenith step per pulse, and the 1st to 99th
        // percentile spread of the zeniths), found exactly by selection passes (see StreamSelector).
        zenith_select.setRanks({uint64_t(Nreal / 100), uint64_t(Nreal - 1 - Nreal / 100)});
        StreamSelector step_select(gapfill_select_limit, 64);
        bool first_step_pass = true;
        while (!step_select.done() || !zenith_select.done()) {
            const bool feed_steps = !step_select.done(), feed_zenith = !zenith_select.done();
            if (feed_steps) {
                step_select.beginPass();
            }
            if (feed_zenith) {
                zenith_select.beginPass();
            }
            bool have = false;
            double previous_time = 0.0;
            float previous_zenith = 0.f;
            forEachReturnBlock(reader, true, [&](const ScanReturnChunk &chunk) {
                for (size_t j = 0; j < chunk.count; j++) {
                    const double t = chunk.timestamp[j];
                    const float zenith = cart2sphere(chunk.xyz[j] - origin).zenith;
                    if (feed_zenith) {
                        zenith_select.add(orderedKey(zenith));
                    }
                    if (feed_steps && have) {
                        const long long pulses = std::llround((t - previous_time) / period);
                        if (pulses >= 1 && pulses <= 8) {
                            step_select.add(orderedKey((double(zenith) - double(previous_zenith)) / double(pulses)));
                        }
                    }
                    have = true;
                    previous_time = t;
                    previous_zenith = zenith;
                }
            });
            if (feed_steps) {
                step_select.endPass();
                if (first_step_pass) {
                    first_step_pass = false;
                    if (step_select.count() < 2) {
                        helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): scan " + std::to_string(scanID) + " has too few returns in consecutive pulses to determine its row spacing.");
                    }
                    step_select.setRanks(medianRanks(step_select.count()));
                }
            }
            if (feed_zenith) {
                zenith_select.endPass();
            }
        }
        const double pulse_zenith_step = medianOfSelector(step_select);
        if (!(std::fabs(pulse_zenith_step) > 0.0)) {
            helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): scan " + std::to_string(scanID) + ": the beam does not advance in zenith from pulse to pulse, so its columns cannot be reconstructed.");
        }
        const double zenith_spread = double(floatOfKey(zenith_select.result(1))) - double(floatOfKey(zenith_select.result(0)));
        const double column_cut = std::max(0.5 * zenith_spread, 4.0 * std::fabs(pulse_zenith_step));

        // The columns: where each starts (its position in time order, and its first return's time).
        model.line_start.assign(1, 0);
        {
            bool have = false;
            double previous_time = 0.0;
            float previous_zenith = 0.f;
            forEachReturnBlock(reader, true, [&](const ScanReturnChunk &chunk) {
                for (size_t j = 0; j < chunk.count; j++) {
                    const double t = chunk.timestamp[j];
                    const float zenith = cart2sphere(chunk.xyz[j] - origin).zenith;
                    if (!have) {
                        model.line_time.push_back(t);
                    } else {
                        const double pulses = (t - previous_time) / period;
                        const double shortfall = std::fabs((double(zenith) - double(previous_zenith)) - pulse_zenith_step * pulses);
                        if (shortfall > column_cut) {
                            model.line_start.push_back(chunk.first + j);
                            model.line_time.push_back(t);
                        }
                    }
                    have = true;
                    previous_time = t;
                    previous_zenith = zenith;
                }
            });
        }
        model.line_start.push_back(Nreal);
        const size_t Nlines = model.line_start.size() - 1;

        // Visit every return with the column it lies in and its position within that column. Pulses are counted from
        // each column's own first return: counted from the start of the scan, a few parts per million of period error and
        // the instrument's timing jitter merge neighbouring pulses tens of seconds in.
        //   visit(chunk, j, line, a, b, q): return j of the chunk is in column `line`, which spans positions [a, b) of the
        //   scan in time order, q pulses after the column's first return.
        auto for_each_return_in_columns = [&](const auto &visit) {
            size_t line = 0;
            forEachReturnBlock(reader, true, [&](const ScanReturnChunk &chunk) {
                for (size_t j = 0; j < chunk.count; j++) {
                    const size_t position = chunk.first + j;
                    while (position >= model.line_start[line + 1]) {
                        line++;
                    }
                    visit(chunk, j, line, model.line_start[line], model.line_start[line + 1], model.pulsesIntoLine(line, chunk.timestamp[j]));
                }
            });
        };

        // Head axis from the columns' sweep axes; then every return's zenith and azimuth in the head's frame. The same
        // pass records how many pulses each column spans.
        std::vector<long long> line_span(Nlines, 0);
        std::vector<int> ax_col, ax_row;
        std::vector<helios::vec3> ax_dir;
        const size_t line_stride = std::max<size_t>(1, Nlines / 2000);
        for_each_return_in_columns([&](const ScanReturnChunk &chunk, size_t j, size_t line, size_t a, size_t b, long long q) {
            const size_t position = chunk.first + j;
            if (position == b - 1) {
                line_span[line] = q;
            }
            if (line % line_stride == 0 && (position - a) % std::max<size_t>(1, (b - a) / 64) == 0) {
                helios::vec3 d = chunk.xyz[j] - origin;
                d.normalize();
                ax_col.push_back(int(line));
                ax_row.push_back(int(q));
                ax_dir.push_back(d);
            }
        });
        ScanGridModel frame;
        frame.rotated = fitHeadAxis(ax_col, ax_row, ax_dir, frame.e1, frame.e2, frame.e3);
        auto frame_angles = [&](const helios::vec3 &position, float &fzen, float &faz) {
            double zen, az;
            frame.toFrame(position - origin, zen, az);
            fzen = float(zen);
            faz = float(az);
        };

        // Row step: the zenith advance per pulse period, taken end to end over each column (median across the columns
        // spanning at least half the longest), not from successive pulses: a real sweep has a small systematic bow, and
        // the local step's median is not its mean.
        long long longest_span = 0;
        for (size_t l = 0; l < Nlines; l++) {
            longest_span = std::max(longest_span, line_span[l]);
        }
        std::vector<double> steps;
        {
            float first_zenith = 0.f;
            for_each_return_in_columns([&](const ScanReturnChunk &chunk, size_t j, size_t line, size_t a, size_t b, long long q) {
                const size_t position = chunk.first + j;
                if (position != a && position != b - 1) {
                    return;
                }
                float fzen, faz;
                frame_angles(chunk.xyz[j], fzen, faz);
                if (position == a) {
                    first_zenith = fzen;
                }
                if (position == b - 1) {
                    const long long dq = line_span[line];
                    if (dq >= std::max<long long>(1, longest_span / 2)) {
                        steps.push_back((double(fzen) - double(first_zenith)) / double(dq));
                    }
                }
                (void) q;
            });
        }
        double zen_step = 0.0;
        if (steps.size() < 2) {
            // Short columns only (a small or heavily occluded scan): fall back to successive pulses, with the median over
            // every such pair of the scan found by selection passes.
            StreamSelector pair_select(gapfill_select_limit, 64);
            bool first_pair_pass = true;
            while (!pair_select.done()) {
                pair_select.beginPass();
                for (double step: steps) {
                    pair_select.add(orderedKey(step));
                }
                float previous_zenith = 0.f;
                long long previous_q = 0;
                for_each_return_in_columns([&](const ScanReturnChunk &chunk, size_t j, size_t line, size_t a, size_t b, long long q) {
                    float fzen, faz;
                    frame_angles(chunk.xyz[j], fzen, faz);
                    if (chunk.first + j != a) {
                        const long long dq = q - previous_q;
                        if (dq > 0 && dq <= 8) {
                            pair_select.add(orderedKey((double(fzen) - double(previous_zenith)) / double(dq)));
                        }
                    }
                    previous_zenith = fzen;
                    previous_q = q;
                    (void) line;
                    (void) b;
                });
                pair_select.endPass();
                if (first_pair_pass) {
                    first_pair_pass = false;
                    if (pair_select.count() < 2) {
                        helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): scan " + std::to_string(scanID) + " has too few returns in consecutive pulses to determine its row spacing.");
                    }
                    pair_select.setRanks(medianRanks(pair_select.count()));
                }
            }
            zen_step = medianOfSelector(pair_select);
        } else {
            zen_step = median_double(steps);
        }
        if (!(std::fabs(zen_step) > 0.0)) {
            helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): scan " + std::to_string(scanID) + ": the beam does not advance in zenith from pulse to pulse, so its columns cannot be reconstructed.");
        }
        // Row 0 is the end of the declared zenith range the sweep starts from.
        const double sweep_start = zen_step > 0.0 ? double(scan.thetaMin) : double(scan.thetaMax);
        const long long measured_rows = std::llround((double(scan.thetaMax) - double(scan.thetaMin)) / std::fabs(zen_step)) + 1;
        const int raster_rows = (std::llabs(measured_rows - (long long) Ntheta) <= 1) ? Ntheta : int(std::max<long long>(measured_rows, 1));

        // Per column: anchor the pulse count to the row its zenith falls at, by the median offset over the column's
        // returns. Two passes: the first against the linear sweep, the second against the per-row zenith table the first
        // pass yields (the median zenith of every row over all columns), which removes the sweep's bow from the anchor so
        // that a column seen only in part anchors like a complete one.
        model.line_r0.assign(Nlines, 0);
        std::vector<double> zenith_table; // per-row median zenith, built after the first pass
        auto row_of_zenith = [&](double zen) -> double {
            if (zenith_table.empty()) {
                return (zen - sweep_start) / zen_step;
            }
            // Monotonic table: locate by binary search in the sweep's direction, then interpolate.
            const bool increasing = zenith_table.back() > zenith_table.front();
            size_t lo = 0, hi = zenith_table.size() - 1;
            while (hi - lo > 1) {
                const size_t mid = (lo + hi) / 2;
                if ((zenith_table[mid] <= zen) == increasing) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            const double span = zenith_table[hi] - zenith_table[lo];
            return std::fabs(span) > 0.0 ? (double) lo + (zen - zenith_table[lo]) / span : (double) lo;
        };
        for (int pass = 0; pass < 2; pass++) {
            std::vector<double> offsets;
            for_each_return_in_columns([&](const ScanReturnChunk &chunk, size_t j, size_t line, size_t a, size_t b, long long q) {
                const size_t position = chunk.first + j;
                if (position == a) {
                    offsets.clear();
                }
                if ((position - a) % std::max<size_t>(1, (b - a) / 256) == 0) {
                    float fzen, faz;
                    frame_angles(chunk.xyz[j], fzen, faz);
                    offsets.push_back(row_of_zenith(double(fzen)) - double(q));
                }
                if (position == b - 1) {
                    long long r0 = (long long) std::llround(median_double(offsets));
                    // A return cannot lie outside the raster. The anchor comes from the returns' apparent zenith seen from the
                    // scan origin, which a real beam's few-millimeter emission offset shifts by up to about a raster step at
                    // close range, so the rounded anchor can land one row off. When that pushes the column's end returns out of
                    // the raster and a one-row shift fits them all inside, take the shift: the dropped end return would
                    // otherwise leave an empty cell at the column's other end, filled with a miss that was never fired. A
                    // larger disagreement is left to surface.
                    const long long r0_min = 0; // the column's first return is its pulse 0
                    const long long r0_max = (long long) raster_rows - 1 - line_span[line];
                    if (r0_min <= r0_max) {
                        if (r0 == r0_min - 1) {
                            r0 = r0_min;
                        } else if (r0 == r0_max + 1) {
                            r0 = r0_max;
                        }
                    }
                    model.line_r0[line] = r0;
                }
            });
            if (pass == 0 && raster_rows > 1) {
                std::vector<std::vector<float>> per_row(static_cast<size_t>(raster_rows));
                const size_t stride = std::max<size_t>(1, Nreal / (32 * size_t(raster_rows)));
                for_each_return_in_columns([&](const ScanReturnChunk &chunk, size_t j, size_t line, size_t a, size_t b, long long q) {
                    if (chunk.stored[j] % stride != 0) {
                        return;
                    }
                    const long long row = q + model.line_r0[line];
                    if (row >= 0 && row < raster_rows) {
                        float fzen, faz;
                        frame_angles(chunk.xyz[j], fzen, faz);
                        per_row[size_t(row)].push_back(fzen);
                    }
                    (void) a;
                    (void) b;
                });
                zenith_table.assign(size_t(raster_rows), std::numeric_limits<double>::quiet_NaN());
                int prev = -1;
                for (int row = 0; row < raster_rows; row++) {
                    if (per_row[row].size() >= 3) {
                        std::nth_element(per_row[row].begin(), per_row[row].begin() + per_row[row].size() / 2, per_row[row].end());
                        zenith_table[row] = per_row[row][per_row[row].size() / 2];
                        if (prev < 0) {
                            for (int k = 0; k < row; k++) {
                                zenith_table[k] = zenith_table[row] - (row - k) * zen_step;
                            }
                        } else {
                            for (int k = prev + 1; k < row; k++) {
                                zenith_table[k] = zenith_table[prev] + (zenith_table[row] - zenith_table[prev]) * double(k - prev) / double(row - prev);
                            }
                        }
                        prev = row;
                    }
                }
                if (prev < 0) {
                    zenith_table.clear(); // no row had enough samples; keep the linear anchor
                    break;
                }
                for (int k = prev + 1; k < raster_rows; k++) {
                    zenith_table[k] = zenith_table[prev] + (k - prev) * zen_step;
                }
            }
        }
        std::vector<double> line_t0(Nlines);
        for (size_t l = 0; l < Nlines; l++) {
            line_t0[l] = model.line_time[l] - (double) model.line_r0[l] * period;
        }

        // Column period from the columns' nominal first-pulse times (missing columns show up as multiples), refined by
        // least squares through the first column; then each column's index from its time.
        std::vector<double> diffs;
        for (size_t l = 0; l + 1 < Nlines; l++) {
            diffs.push_back(line_t0[l + 1] - line_t0[l]);
        }
        if (diffs.empty()) {
            helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): every return of scan " + std::to_string(scanID) + " lies in a single column of its raster, so the spacing of its columns cannot be measured.");
        }
        double LP = median_double(diffs);
        for (int pass = 0; pass < 2; pass++) {
            double sxx = 0, sxy = 0;
            for (size_t l = 0; l < Nlines; l++) {
                const double n = std::round((line_t0[l] - line_t0[0]) / LP);
                sxx += n * n;
                sxy += n * (line_t0[l] - line_t0[0]);
            }
            if (sxx > 0) {
                LP = sxy / sxx;
            }
        }
        if (!(LP > (double) raster_rows * period * (1.0 - 1e-6))) {
            helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): scan " + std::to_string(scanID) + ": the reconstructed column period (" + std::to_string(LP) + " s) is shorter than a column of " + std::to_string(raster_rows) +
                                 " pulses; the beam angles are inconsistent with the declared zenith range.");
        }
        model.line_k.assign(Nlines, 0);
        long long last_k = 0;
        for (size_t l = 0; l < Nlines; l++) {
            model.line_k[l] = (long long) std::llround((line_t0[l] - line_t0[0]) / LP);
            last_k = std::max(last_k, model.line_k[l]);
        }

        // Column spacing and anchor from the azimuth in the head's frame: azimuth = a0 + a1*k + a2*row fitted over a
        // sample of every column, weighted by how well each return's direction determines its azimuth.
        std::vector<double> sk, sr, sa, sw;
        for_each_return_in_columns([&](const ScanReturnChunk &chunk, size_t j, size_t line, size_t a, size_t b, long long q) {
            const size_t position = chunk.first + j;
            if (line % line_stride != 0 || (position - a) % std::max<size_t>(1, (b - a) / 64) != 0) {
                return;
            }
            const long long row = q + model.line_r0[line];
            if (row < 0 || row >= raster_rows) {
                return;
            }
            float fzen, faz;
            frame_angles(chunk.xyz[j], fzen, faz);
            const double sz = std::sin(double(fzen));
            sk.push_back(double(model.line_k[line]));
            sr.push_back(double(int32_t(row)));
            sa.push_back(double(faz));
            sw.push_back(sz * sz);
        });
        double col_a0 = 0.0, col_a1 = 0.0, col_a2 = 0.0;
        fitAzimuthPlane(sk, sr, sa, sw, col_a0, col_a1, col_a2);
        if (!(std::fabs(col_a1) > 0.0)) {
            helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): scan " + std::to_string(scanID) + ": the beam does not advance in azimuth from column to column, so its columns cannot be numbered.");
        }
        const double phi_range = double(scan.phiMax) - double(scan.phiMin);
        const bool full_turn = phi_range >= 2.0 * M_PI - 1.5 * std::fabs(col_a1);
        const long long measured_cols = std::llround(phi_range / std::fabs(col_a1)) + 1;
        int raster_cols = (std::llabs(measured_cols - (long long) Nphi) <= 1) ? Nphi : int(std::max<long long>(measured_cols, 1));
        long long c0 = 0;
        if (full_turn) {
            // A full turn has no recoverable starting angle (the frame angle at which the instrument started is not
            // recorded), so column 0 is the first column that returned anything and the raster holds every column.
            raster_cols = int(std::max<long long>(raster_cols, last_k + 1));
        } else {
            // The first column's azimuth at row 0, measured in the head's frame. The declared azimuth range is the
            // instrument's, about its own axis; the fitted frame's azimuth origin is world x projected onto the head's
            // plane, which matches a level instrument's exactly and a tilted one's to second order in the tilt. (The
            // WORLD azimuth of a steep beam from a tilted head is off by the tilt times the cotangent of its zenith --
            // tens of columns on a fine raster.)
            const double unscanned = 2.0 * M_PI - phi_range;
            double into = (col_a1 > 0.0) ? col_a0 - double(scan.phiMin) : double(scan.phiMax) - col_a0;
            into = std::fmod(into + 0.5 * unscanned, 2.0 * M_PI); // centre the 2pi ambiguity in the unscanned sector
            if (into < 0.0) {
                into += 2.0 * M_PI;
            }
            into -= 0.5 * unscanned;
            c0 = std::llround(into / std::fabs(col_a1));
        }
        if ((double) raster_rows * (double) raster_cols > 64.0 * std::max(Ncells, double(Nreal))) {
            helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): scan " + std::to_string(scanID) + ": the measured raster (" + std::to_string(raster_rows) + " x " + std::to_string(raster_cols) + ") is far larger than the declared " +
                                 std::to_string(Ntheta) + " x " + std::to_string(Nphi) + "; check the scan's declared angular ranges and its origin.");
        }
        model.measured = true;
        model.raster_rows = raster_rows;
        model.raster_cols = raster_cols;
        model.c0 = c0;
        model.t0 = line_t0[0] - (double) c0 * LP; // column 0's nominal first pulse
        model.line_period = LP;
        if (printmessages) {
            std::cout << "measured " << raster_rows << " x " << raster_cols << " raster from " << Nlines << " columns with returns (column period " << LP << " s = " << LP / period << " pulse periods)..." << std::flush;
        }
    }
    if (model.raster_rows != Ntheta || model.raster_cols != Nphi) {
        // The declared size did not describe the instrument's raster; every consumer of the scan's size from here on
        // (a later gap-fill, the row/column data just measured, export) sees the measured one.
        if (printmessages) {
            std::cout << "replacing the declared " << Ntheta << " x " << Nphi << " raster size..." << std::flush;
        }
        scans.at(scanID).Ntheta = uint(model.raster_rows);
        scans.at(scanID).Nphi = uint(model.raster_cols);
    }
    return model;
}

size_t LiDARcloud::gapfillCore(uint scanID, const ScanReturnReader &reader, const GapfillCellModel *cells, const bool add_flags, const bool collect_positions, bool grid_only_rows, std::vector<helios::vec3> &xyz_filled,
                               const std::function<void(const ScanReturnChunk &, const std::vector<int32_t> &, const std::vector<int32_t> &)> &on_cells, const std::function<void()> &before_fit) {

    const helios::vec3 origin = getScanOrigin(scanID);
    const int Ntheta = (int) scans.at(scanID).Ntheta;
    const int Nphi = (int) scans.at(scanID).Nphi;
    const size_t Nreal = reader.count;
    xyz_filled.clear();

    // ---- 1. Every return's scan-grid cell: occupancy, and the samples the fits below are made from ---- //
    // Occupancy of the (row,column) scan grid, one bit per cell. A std::set of pairs costs a ~48-byte
    // red-black-tree node per return (gigabytes on a production scan) and makes both the inserts here and
    // the Ntheta*Nphi lookups in the emit loop below cache-cold tree descents; the grid is dense and its
    // extent is known, so a bitset is both smaller and O(1).
    const size_t total_cells = (size_t) Ntheta * (size_t) Nphi;
    std::vector<uint64_t> occupied(total_cells / 64 + 1, 0);
    auto cellOccupied = [&](int row, int col) -> bool {
        const size_t bit = (size_t) row * (size_t) Nphi + (size_t) col;
        return (occupied[bit >> 6] >> (bit & 63)) & 1ull;
    };

    // The angular model and the pulse clock are each fitted to a bounded sample of the returns: those at a fixed stride
    // across the scan's stored order (deterministic, so the fit is reproducible run to run, and spread across the whole
    // scan), gathered here in whatever order the reader delivers and put back in stored order before fitting.
    struct ModelSample {
        size_t stored;
        int row, col;
        helios::vec3 dir;
    };
    struct ClockSample {
        size_t stored;
        double ordinal, time;
    };
    const size_t model_limit = std::max<size_t>(SCAN_GRID_FIT_SAMPLE_LIMIT, 16 * size_t(Ntheta));
    const size_t model_stride = (Nreal > model_limit) ? (Nreal / model_limit) : 1;
    const size_t clock_stride = (Nreal > SCAN_GRID_FIT_SAMPLE_LIMIT) ? (Nreal / SCAN_GRID_FIT_SAMPLE_LIMIT) : 1;
    std::vector<ModelSample> model_sample;
    std::vector<ClockSample> clock_sample;

    // Multi-return clouds group a pulse's returns into a beam by their shared 'timestamp'
    // (see groupSliceIntoBeams), and that grouping silently degrades to one-hit-per-beam if ANY hit in
    // the scan lacks the label. Synthesized misses must therefore carry a timestamp too, or gap-filling a
    // multi-return cloud through this path would corrupt the leaf-area inversion with no error. The
    // scan-grid pulse ordinal is column*Ntheta + row (the same encoding syntheticScan uses), so the miss's
    // acquisition time is reproducible from its cell without any per-hit timestamp data.
    bool emit_timestamp = reader.timestamp_present;
    size_t assigned = 0;
    {
        size_t line = 0;
        std::vector<int32_t> rows, cols;
        forEachReturnBlock(reader, true, [&](const ScanReturnChunk &chunk) {
            rows.assign(chunk.count, -1);
            cols.assign(chunk.count, -1);
            for (size_t j = 0; j < chunk.count; j++) {
                const double t = chunk.timestamp[j];
                if (!std::isnan(t)) {
                    emit_timestamp = true;
                }
                int row = -1, col = -1;
                bool in_raster = false;
                if (cells != nullptr) {
                    // The cell the pulse clock (and, for a measured raster, the return's column) puts the return in.
                    if (cells->measured) {
                        while (chunk.first + j >= cells->line_start[line + 1]) {
                            line++;
                        }
                    }
                    in_raster = cells->cell(line, t, row, col);
                    assigned += in_raster ? 1 : 0;
                } else if (!std::isnan(chunk.row[j]) && !std::isnan(chunk.column[j])) {
                    row = (int) std::lround(chunk.row[j]);
                    col = (int) std::lround(chunk.column[j]);
                    in_raster = row >= 0 && row < Ntheta && col >= 0 && col < Nphi; // an index outside the declared scan grid is ignored
                }
                if (!in_raster) {
                    continue;
                }
                rows[j] = row;
                cols[j] = col;
                const size_t bit = (size_t) row * (size_t) Nphi + (size_t) col;
                occupied[bit >> 6] |= (1ull << (bit & 63));
                if (chunk.stored[j] % model_stride == 0) {
                    model_sample.push_back({chunk.stored[j], row, col, chunk.xyz[j] - chunk.origin[j]});
                }
                if (!std::isnan(t) && chunk.stored[j] % clock_stride == 0) {
                    clock_sample.push_back({chunk.stored[j], (double) col * (double) Ntheta + (double) row, t});
                }
            }
            if (on_cells) {
                on_cells(chunk, rows, cols);
            }
        });
    }
    if (cells != nullptr && assigned < 2) {
        helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): fewer than two returns of scan " + std::to_string(scanID) + " fall inside its " + std::to_string(Ntheta) + " x " + std::to_string(Nphi) +
                             " scan grid on the reconstructed pulse clock (t0 = " + std::to_string(cells->t0) + ", period = " + std::to_string(cells->period) + "). Check the scan's <size> and its origin.");
    }
    if (before_fit) {
        before_fit();
    }

    // ---- 2. Fit the scan-grid angular model ---- //
    // A few coefficients for the whole scan (see ScanGridModel), estimated from a bounded sample rather
    // than from every return, which is what allows a cell's direction to be decided without having seen
    // the rest of the grid.
    std::sort(model_sample.begin(), model_sample.end(), [](const ModelSample &a, const ModelSample &b) { return a.stored < b.stored; });
    ScanGridModel grid_model;
    {
        std::vector<int> irow(model_sample.size()), icol(model_sample.size());
        std::vector<helios::vec3> sdir(model_sample.size());
        for (size_t i = 0; i < model_sample.size(); i++) {
            irow[i] = model_sample[i].row;
            icol[i] = model_sample[i].col;
            sdir[i] = model_sample[i].dir;
        }
        std::vector<ModelSample>().swap(model_sample);
        grid_model = fitScanGridModel(scanID, irow, icol, sdir);
    }

    // The residual of the zenith fit is also a check on the scan origin. Directions are recovered as
    // (position - origin), so a wrong origin perturbs each by ~origin_error/range -- range-dependent,
    // and therefore not something any angular model can absorb. A correct origin leaves a residual on
    // the order of the angular step; anything far above that means the geometry is not a raster from
    // this origin.
    if (grid_model.zenith_per_row.empty()) {
        const double step = std::fabs(grid_model.z1);
        const double tolerance = std::max(SCAN_GRID_RESIDUAL_FLOOR, 20.0 * step);
        if (grid_model.zenith_residual > tolerance) {
            helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): scan " + std::to_string(scanID) + " does not form a consistent angular raster about its stated origin (" + std::to_string(origin.x) + ", " + std::to_string(origin.y) + ", " +
                                 std::to_string(origin.z) + "): the scan-grid fit leaves a residual of " + std::to_string(grid_model.zenith_residual) + " rad against an expected " + std::to_string(tolerance) +
                                 ". The usual cause is an incorrect <origin> in the scan XML, or points expressed in a different coordinate frame than the origin -- beam directions are computed as (position - origin), so an origin that is "
                                 "off by d displaces a return at range R by about d/R radians, which is worst for the near returns that dominate a canopy scan.");
        }
    }

    // Grid-only mode: the zenith window the voxel grid spans, measured about the same axis as grid_model's zenith.
    double grid_zenith_min = 0.0, grid_zenith_max = M_PI;
    if (grid_only_rows) {
        helios::vec3 boxmin, boxmax;
        getGridBoundingBox(boxmin, boxmax); // axis aligned bounding box of all grid cells
        gridZenithRangeInFrame(grid_model, origin, boxmin, boxmax, grid_zenith_min, grid_zenith_max);
    }

    // ---- 3. The pulse clock the misses are stamped with ---- //
    // Supplied by the timestamp path (which already determined it to assign cells), or -- for a static scan whose
    // returns carry timestamps -- determined here so that an imported scan's misses carry times on the same base as its
    // returns rather than the declared default (0, 1). A moving scan's clock is its trajectory time base.
    double pulse_t0 = scans.at(scanID).t0;
    double pulse_period = scans.at(scanID).pulse_period;
    double line_period = 0.0;
    if (cells != nullptr) {
        pulse_t0 = cells->t0;
        pulse_period = cells->period;
        line_period = cells->line_period;
    } else if (emit_timestamp && !scans.at(scanID).isMoving) {
        std::sort(clock_sample.begin(), clock_sample.end(), [](const ClockSample &a, const ClockSample &b) { return a.stored < b.stored; });
        std::vector<double> ordinal(clock_sample.size()), time(clock_sample.size());
        for (size_t i = 0; i < clock_sample.size(); i++) {
            ordinal[i] = clock_sample[i].ordinal;
            time[i] = clock_sample[i].time;
        }
        // The fit's verdict is not used: whatever clock it arrives at stamps the misses, as it always has -- including a
        // negative period for returns whose times fall as the raster ordinal rises.
        static_cast<void>(fitPulseTimeBase(scanID, ordinal, time, pulse_t0, pulse_period));
    }
    std::vector<ClockSample>().swap(clock_sample);

    // ---- 4. Virtualize the miss population instead of materializing it ---- //
    // Every synthesized miss is a pure function of (row, column) plus the model fitted above and
    // the scan origin, so the whole population is stored as one bit per grid cell plus that model rather
    // than as a HitPoint and a row across every hit-data column per miss. On a production raster that is
    // ~12 MB in place of ~10 GB, and the saving is persistent: it is the steady state of the cloud after
    // this call returns, not scratch. The misses remain visible through getHitCount() and every
    // index-based accessor; see VirtualMissSet.
    VirtualMissSet vm;
    vm.Ntheta = Ntheta;
    vm.Nphi = Nphi;
    vm.add_flags = add_flags;
    vm.emit_timestamp = emit_timestamp;
    vm.t0 = pulse_t0;
    vm.pulse_period = pulse_period;
    vm.line_period = line_period;
    vm.origin = origin;
    vm.moving = scans.at(scanID).isMoving;
    vm.grid_model = grid_model;

    // The vacancy bitset is the complement of `occupied` over the declared grid.
    vm.vacant.assign(occupied.size(), 0);
    for (int row = 0; row < Ntheta; row++) {
        // Grid-only mode: a row whose beams point outside the voxel grid's zenith window is left unfilled.
        if (grid_only_rows) {
            const double zenith = grid_model.zenith(row);
            if (zenith < grid_zenith_min || zenith > grid_zenith_max) {
                continue;
            }
        }
        for (int col = 0; col < Nphi; col++) {
            if (cellOccupied(row, col)) {
                continue; // cell already has a return
            }
            const size_t bit = (size_t) row * (size_t) Nphi + (size_t) col;
            vm.vacant[bit >> 6] |= (1ull << (bit & 63));
        }
    }
    attachVirtualMissSet(scanID, std::move(vm));
    const VirtualMissSet &attached = virtual_misses.at(scanID);
    const uint64_t nfilled = attached.count();

    // Collect the filled positions only if the caller asked for them. Reconstructing them costs one
    // vec3 per miss, which for a fine raster is a large allocation a caller that only wants the count
    // does not need (see gapfillMissesCount).
    if (collect_positions) {
        xyz_filled.resize(nfilled);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8)
#endif
        for (int row = 0; row < Ntheta; row++) {
            size_t write = (size_t) attached.row_prefix[row];
            for (int col = 0; col < Nphi; col++) {
                const size_t bit = (size_t) row * (size_t) Nphi + (size_t) col;
                if (((attached.vacant[bit >> 6] >> (bit & 63)) & 1ull) == 0) {
                    continue;
                }
                const helios::SphericalCoord spherical = virtualMissDirection(attached, row, col);
                xyz_filled[write++] = virtualMissOrigin(attached, scanID, row, col) + helios::sphere2cart(spherical);
            }
        }
    }

    if (printmessages) {
        std::cout << "filled " << nfilled << " points." << std::endl;
    }
    return size_t(nfilled);
}

void LiDARcloud::flagStoredReturnsForGapfill(uint scanID, bool add_flags) {
    // Column writes on stored hits renumber nothing, so every other scan's virtualized misses stay virtual.
    ensureScanIndex();
    const size_t Nreal = scanRealHitCount(scanID);
    const int slot_is_miss_existing = getHitDataColumnIndex("is_miss");
    bool needs_is_miss = false;
    for (size_t local = 0; local < Nreal && !needs_is_miss; local++) {
        needs_is_miss = slot_is_miss_existing < 0 || !hit_data_columns[size_t(slot_is_miss_existing)].isPresent(scanRealHitIndex(scanID, local));
    }
    if (needs_is_miss) {
        // Canonical miss flag: existing points are returns unless already flagged as misses.
        HitDataColumn &is_miss = hit_data_columns[getOrCreateHitDataColumn("is_miss")];
        for (size_t local = 0; local < Nreal; local++) {
            const uint r = scanRealHitIndex(scanID, local);
            if (!is_miss.isPresent(r)) {
                is_miss.set(r, 0.0);
                is_miss.setPresent(r);
            }
        }
    }
    if (add_flags) {
        HitDataColumn &code = hit_data_columns[getOrCreateHitDataColumn("gapfillMisses_code")];
        for (size_t local = 0; local < Nreal; local++) {
            const uint r = scanRealHitIndex(scanID, local);
            code.set(r, 0.0); // 0 = original point
            code.setPresent(r);
        }
    }
}

std::vector<helios::vec3> LiDARcloud::gapfillMisses_rowcolumn(uint scanID, const bool add_flags, const bool collect_positions, size_t &filled_count, bool grid_only_rows) {

    if (printmessages) {
        std::cout << "Gap filling complete misses in scan " << scanID << " using row/column indices..." << std::flush;
    }

    // Row/column data alone carries no time from which a moving platform's pose could be recovered, so the entry that
    // dispatches on row/column data rejects moving scans. The timestamp path assigns cells from the pulse clock, whose
    // time base is the trajectory's; each miss is then emitted from the pose at its cell's time (see virtualMissOrigin).
    if (scans.at(scanID).isMoving) {
        helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): the row/column gap-filling path does not support moving-platform scans (see addScanMoving). A moving scan should be gap-filled via its per-pulse timestamps; ensure the scan "
                             "data carries 'timestamp' (and not 'row'/'column') so the timestamp-based path is used.");
    }

    const ScanReturnReader reader = cloudScanReturnReader(scanID, false);
    std::vector<helios::vec3> xyz_filled;
    filled_count = gapfillCore(scanID, reader, nullptr, add_flags, collect_positions, grid_only_rows, xyz_filled, nullptr, [&]() { flagStoredReturnsForGapfill(scanID, add_flags); });
    return xyz_filled;
}

size_t LiDARcloud::gapfillMisses_timestamp(uint scanID, const bool gapfill_grid_only, const bool add_flags, const bool collect_positions, std::vector<helios::vec3> &xyz_filled) {

    if (printmessages) {
        std::cout << "Gap filling complete misses in scan " << scanID << " using timestamps..." << std::flush;
    }
    xyz_filled.clear();

    ensureScanIndex();
    if (scanRealHitCount(scanID) == 0) {
        if (printmessages) {
            std::cout << "scan has no hits. Skipping gap fill." << std::endl;
        }
        return 0;
    }

    // ---- 1. The pulse clock and the raster: every return's scan-grid cell ----
    const ScanReturnReader reader = cloudScanReturnReader(scanID, true);
    const GapfillCellModel cells = gapfillTimestampCells(scanID, reader);

    // ---- 2. Record every return's scan-grid cell as row/column hit data ----
    // From here on the scan is indistinguishable from one whose file carried row/column indices: the same core
    // fits the same angular model and synthesizes the same virtualized miss population, and a later gap-fill of
    // this scan takes the row/column path directly.
    // Column writes on stored hits renumber nothing, so every other scan's virtualized misses stay virtual.
    const size_t slot_row = getOrCreateHitDataColumn("row");
    const size_t slot_col = getOrCreateHitDataColumn("column");
    auto record_cells = [&](const ScanReturnChunk &chunk, const std::vector<int32_t> &rows, const std::vector<int32_t> &cols) {
        HitDataColumn &crow = hit_data_columns[slot_row];
        HitDataColumn &ccol = hit_data_columns[slot_col];
        for (size_t j = 0; j < chunk.count; j++) {
            if (rows[j] < 0) {
                continue; // outside the raster: carries no cell, and the core ignores it
            }
            const uint r = scanRealHitIndex(scanID, chunk.stored[j]);
            crow.set(r, double(rows[j]));
            crow.setPresent(r);
            ccol.set(r, double(cols[j]));
            ccol.setPresent(r);
        }
    };

    // ---- 3. Shared core ----
    // In grid-only mode the core restricts the fill to the rows whose beams can reach the voxel grid, measuring the
    // grid's zenith window in the frame of the model it fits (see gridZenithRangeInFrame).
    return gapfillCore(scanID, reader, &cells, add_flags, collect_positions, gapfill_grid_only, xyz_filled, record_cells, [&]() { flagStoredReturnsForGapfill(scanID, add_flags); });
}

size_t LiDARcloud::gapfillMissesStreamed(uint scanID, const ScanReturnSource &source, const bool gapfill_grid_only, const bool add_flags) {

    if (scanID >= getScanCount()) {
        helios_runtime_error("ERROR (LiDARcloud::gapfillMissesStreamed): Invalid scanID " + std::to_string(scanID) + ". Only " + std::to_string(getScanCount()) + " scans exist.");
    }
    if (!source.read) {
        helios_runtime_error("ERROR (LiDARcloud::gapfillMissesStreamed): the source has no read function.");
    }
    if (leafarea_session.active) {
        helios_runtime_error("ERROR (LiDARcloud::gapfillMissesStreamed): a chunked leaf-area inversion is in progress. Gap-fill every scan before beginLeafArea().");
    }
    ensureScanIndex();
    if (scanRealHitCount(scanID) > 0) {
        helios_runtime_error("ERROR (LiDARcloud::gapfillMissesStreamed): scan " + std::to_string(scanID) + " has " + std::to_string(scanRealHitCount(scanID)) +
                             " hit points stored in the cloud. The streamed gap-fill takes a scan's returns from the source alone, so a cell holding only a stored return would be filled with a miss. Use gapfillMisses() for a scan held "
                             "in the cloud, or supply all of the scan's returns through the source.");
    }
    if (printmessages) {
        std::cout << "Gap filling complete misses in scan " << scanID << " from a streamed source..." << std::flush;
    }
    if (source.count == 0) {
        if (printmessages) {
            std::cout << "the source holds no returns. Skipping gap fill." << std::endl;
        }
        return 0;
    }

    const ScanReturnReader reader = sourceScanReturnReader(scanID, source);
    const ScanMetadata &scan = scans.at(scanID);
    std::vector<helios::vec3> positions_unused;

    // The same choice of route gapfillMisses() makes: a moving scan by its timestamps always, otherwise row/column
    // indices where the returns carry them, otherwise timestamps.
    if (reader.has_timestamp && (scan.isMoving || !reader.has_rowcolumn)) {
        const GapfillCellModel cells = gapfillTimestampCells(scanID, reader);
        return gapfillCore(scanID, reader, &cells, add_flags, false, gapfill_grid_only, positions_unused, nullptr, nullptr);
    }
    if (reader.has_rowcolumn) {
        if (scan.isMoving) {
            helios_runtime_error("ERROR (LiDARcloud::gapfillMissesStreamed): scan " + std::to_string(scanID) +
                                 " is a moving-platform scan whose source supplies no 'timestamp'. Its misses are fired from the platform pose at each pulse's time, so they cannot be reconstructed without per-pulse timestamps.");
        }
        // As for gapfillMisses(), the grid-only mode applies to the timestamp route only.
        return gapfillCore(scanID, reader, nullptr, add_flags, false, false, positions_unused, nullptr, nullptr);
    }
    helios_runtime_error("ERROR (LiDARcloud::gapfillMissesStreamed): the source of scan " + std::to_string(scanID) +
                         " supplies neither 'timestamp' nor 'row' and 'column'. Placing returns on the declared raster from their directions alone needs the whole scan at once; store the scan's returns in the cloud and use gapfillMisses() "
                         "for that, or supply per-pulse timestamps or scan row/column indices.");
    return 0;
}

void LiDARcloud::gridZenithRangeInFrame(const ScanGridModel &model, const helios::vec3 &origin, const helios::vec3 &boxmin, const helios::vec3 &boxmax, double &zenith_min, double &zenith_max) {
    // The zenith of a point about the model's axis, over an axis-aligned box. Inside the box every zenith occurs. Otherwise
    // the extremes lie on the box's boundary: 0 (or pi) where the axis ray from the origin pierces the box, and else on
    // an edge -- along a segment the cosine of the zenith has at most one interior stationary point, found in closed form.
    const double axis[3] = {model.rotated ? model.e3.x : 0.0, model.rotated ? model.e3.y : 0.0, model.rotated ? model.e3.z : 1.0};
    const double o[3] = {origin.x, origin.y, origin.z};
    const double lo[3] = {boxmin.x, boxmin.y, boxmin.z}, hi[3] = {boxmax.x, boxmax.y, boxmax.z};
    if (o[0] >= lo[0] && o[0] <= hi[0] && o[1] >= lo[1] && o[1] <= hi[1] && o[2] >= lo[2] && o[2] <= hi[2]) {
        zenith_min = 0.0;
        zenith_max = M_PI;
        return;
    }
    auto ray_meets_box = [&](double sign) {
        double t_near = -std::numeric_limits<double>::infinity(), t_far = std::numeric_limits<double>::infinity();
        for (int a = 0; a < 3; a++) {
            const double d = sign * axis[a];
            if (std::fabs(d) < 1e-15) {
                if (o[a] < lo[a] || o[a] > hi[a]) {
                    return false;
                }
                continue;
            }
            double t1 = (lo[a] - o[a]) / d, t2 = (hi[a] - o[a]) / d;
            if (t1 > t2) {
                std::swap(t1, t2);
            }
            t_near = std::max(t_near, t1);
            t_far = std::min(t_far, t2);
            if (t_near > t_far) {
                return false;
            }
        }
        return t_far >= 0.0;
    };
    zenith_min = M_PI;
    zenith_max = 0.0;
    if (ray_meets_box(1.0)) {
        zenith_min = 0.0;
    }
    if (ray_meets_box(-1.0)) {
        zenith_max = M_PI;
    }
    auto consider = [&](const double p[3]) {
        const double len = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
        if (len <= 0.0) {
            return;
        }
        const double zenith = std::acos(std::min(1.0, std::max(-1.0, (p[0] * axis[0] + p[1] * axis[1] + p[2] * axis[2]) / len)));
        zenith_min = std::min(zenith_min, zenith);
        zenith_max = std::max(zenith_max, zenith);
    };
    for (int i = 0; i < 8; i++) {
        for (int bit: {1, 2, 4}) {
            if (i & bit) {
                continue;
            }
            const int j = i | bit;
            const double A[3] = {((i & 1) ? hi[0] : lo[0]) - o[0], ((i & 2) ? hi[1] : lo[1]) - o[1], ((i & 4) ? hi[2] : lo[2]) - o[2]};
            const double B[3] = {((j & 1) ? hi[0] : lo[0]) - o[0], ((j & 2) ? hi[1] : lo[1]) - o[1], ((j & 4) ? hi[2] : lo[2]) - o[2]};
            const double D[3] = {B[0] - A[0], B[1] - A[1], B[2] - A[2]};
            consider(A);
            consider(B);
            // cos(zenith) along A + u D is (a + b u) / sqrt(c + 2 e u + f u^2); its derivative vanishes at u*.
            const double a = A[0] * axis[0] + A[1] * axis[1] + A[2] * axis[2];
            const double b = D[0] * axis[0] + D[1] * axis[1] + D[2] * axis[2];
            const double cc = A[0] * A[0] + A[1] * A[1] + A[2] * A[2];
            const double e = A[0] * D[0] + A[1] * D[1] + A[2] * D[2];
            const double f = D[0] * D[0] + D[1] * D[1] + D[2] * D[2];
            const double denom = b * e - a * f;
            if (std::fabs(denom) > 1e-15 * std::max(1.0, std::fabs(b * e) + std::fabs(a * f))) {
                const double u = (a * e - b * cc) / denom;
                if (u > 0.0 && u < 1.0) {
                    const double P[3] = {A[0] + u * D[0], A[1] + u * D[1], A[2] + u * D[2]};
                    consider(P);
                }
            }
        }
    }
}

void LiDARcloud::rebuildVirtualMissIndex() {
    // Every change to a scan's virtualized misses comes through here; a chunked inversion in progress notices by this count.
    virtual_miss_generation++;
    // The per-scan index covers stored hits only (each scan's virtual block is located through scan_virtual_offset),
    // so it stays valid here.
    scan_virtual_offset.assign(virtual_misses.size() + 1, 0);
    for (size_t s = 0; s < virtual_misses.size(); s++) {
        const uint64_t n = virtual_misses[s].active ? virtual_misses[s].count() : 0;
        scan_virtual_offset[s + 1] = scan_virtual_offset[s] + n;
    }
    Nvirtual = scan_virtual_offset.empty() ? 0 : scan_virtual_offset.back();
}

helios::SphericalCoord LiDARcloud::virtualMissDirection(const VirtualMissSet &vm, int row, int col) const {
    // Evaluates the identical expression the materializing path used, from the identical stored doubles,
    // so a virtual miss and its materialized counterpart are bit-for-bit the same point.
    if (vm.grid_model.rotated) {
        const helios::SphericalCoord sc = helios::cart2sphere(vm.grid_model.direction(row, col));
        return helios::SphericalCoord(LIDAR_MISS_DISTANCE, sc.elevation, sc.azimuth);
    }
    const double zenith = vm.grid_model.zenith(row);
    const double azimuth = vm.grid_model.azimuth(row, col);
    return helios::SphericalCoord(LIDAR_MISS_DISTANCE, 0.5 * M_PI - (float) zenith, (float) azimuth);
}

void LiDARcloud::resolveVirtualMiss(uint index, uint &scanID, int &row, int &col) const {
    // index is in [hits.size(), hits.size()+Nvirtual). Locate the scan, then the row (binary search over
    // the per-row prefix sum), then select the n-th set bit within that row.
    uint64_t v = uint64_t(index) - uint64_t(hits.size());

    size_t s = 0;
    while (s + 1 < scan_virtual_offset.size() && scan_virtual_offset[s + 1] <= v) {
        s++;
    }
    scanID = uint(s);
    const VirtualMissSet &vm = virtual_misses[s];
    v -= scan_virtual_offset[s];

    size_t lo = 0, hi = size_t(vm.Ntheta);
    while (lo + 1 < hi) {
        const size_t mid = (lo + hi) / 2;
        if (vm.row_prefix[mid] <= v) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    row = int(lo);

    uint64_t k = v - vm.row_prefix[lo];
    for (int c = 0; c < vm.Nphi; c++) {
        const size_t bit = (size_t) row * (size_t) vm.Nphi + (size_t) c;
        if ((vm.vacant[bit >> 6] >> (bit & 63)) & 1ull) {
            if (k == 0) {
                col = c;
                return;
            }
            k--;
        }
    }
    col = 0; // unreachable while the prefix sums agree with the bitset
}

helios::vec3 LiDARcloud::virtualMissOrigin(const VirtualMissSet &vm, uint scanID, int row, int col) const {
    if (!vm.moving) {
        return vm.origin;
    }
    // A moving scan fired this cell's pulse from wherever the platform was at that time, which is a pure function
    // of the cell (its ordinal) and the scan's trajectory -- so it, too, needs no per-miss storage.
    const ScanMetadata &scan = scans.at(scanID);
    helios::vec3 pos;
    helios::vec4 quat;
    scan.poseAt(virtualMissTimestamp(vm, row, col), pos, quat);
    return pos + quat_rotate(quat, scan.lever_arm);
}

bool LiDARcloud::fitPulseTimeBase(uint scanID, const std::vector<double> &ordinal, const std::vector<double> &time, double &t0, double &period) const {
    const ScanMetadata &scan = scans.at(scanID);
    t0 = scan.t0;
    period = scan.pulse_period;

    // The sample is the caller's: the returns carrying a timestamp and a row/column inside the raster, at a fixed stride
    // across the scan's stored order (see gapfillCore), each as its pulse ordinal column*Ntheta + row and its time.
    if (ordinal.size() < 2) {
        return false;
    }
    bool declared_consistent = true;
    for (size_t i = 0; i < ordinal.size() && declared_consistent; i++) {
        declared_consistent = !(std::fabs(time[i] - (scan.t0 + ordinal[i] * scan.pulse_period)) > 1e-6 * std::fabs(scan.pulse_period));
    }
    if (declared_consistent) {
        return true; // the declared clock reproduces the returns' timestamps: keep it exactly
    }
    // Least squares of timestamp on pulse ordinal, in centered form. Timestamps are often seconds since an epoch (~1e9),
    // and the raw sums of the textbook formula lose the pulse period to rounding -- returns that all share one time would
    // fit a small nonzero period whose size and sign depend on the platform. Times are taken relative to the first
    // sample, so equal times give a period of exactly zero.
    const double n = (double) ordinal.size();
    const double time_ref = time[0];
    double sum_ordinal = 0, sum_dtime = 0;
    for (size_t i = 0; i < ordinal.size(); i++) {
        sum_ordinal += ordinal[i];
        sum_dtime += time[i] - time_ref;
    }
    const double mean_ordinal = sum_ordinal / n;
    const double mean_dtime = sum_dtime / n;
    double sxx = 0, sxy = 0;
    for (size_t i = 0; i < ordinal.size(); i++) {
        const double dx = ordinal[i] - mean_ordinal;
        sxx += dx * dx;
        sxy += dx * (time[i] - time_ref - mean_dtime);
    }
    if (n * sxx < 1e-12) {
        return false; // every sample in one cell
    }
    period = sxy / sxx;
    t0 = time_ref + mean_dtime - period * mean_ordinal;
    return std::isfinite(period) && period > 0.0 && std::isfinite(t0);
}

bool LiDARcloud::virtualMissData(uint index, const char *label, double &value) const {
    uint scanID;
    int row, col;
    resolveVirtualMiss(index, scanID, row, col);
    const VirtualMissSet &vm = virtual_misses[scanID];

    const std::string key(label);
    if (key == "is_miss") {
        value = 1.0;
        return true;
    }
    if (key == "row") {
        value = double(row);
        return true;
    }
    if (key == "column") {
        value = double(col);
        return true;
    }
    if (key == "nRaysHit") {
        value = 0.0;
        return true;
    }
    if (vm.emit_timestamp && key == "timestamp") {
        value = virtualMissTimestamp(vm, row, col);
        return true;
    }
    if (vm.add_flags && key == "gapfillMisses_code") {
        value = 1.0; // interior gapfill; code 4 (extrapolated row) is retired
        return true;
    }
    if (vm.moving && (key == "origin_x" || key == "origin_y" || key == "origin_z")) {
        const helios::vec3 o = virtualMissOrigin(vm, scanID, row, col);
        value = double(key == "origin_x" ? o.x : (key == "origin_y" ? o.y : o.z));
        return true;
    }
    return false;
}

void LiDARcloud::materializeVirtualMisses() {
    if (Nvirtual == 0) {
        return;
    }

    // Virtualized misses cost about a bit per grid cell, so the cap does not apply while they stay
    // virtual; materializing turns each into a full stored point, which is exactly the growth the cap
    // exists to catch.
    checkHitPointCapacity(hits.size() + size_t(Nvirtual));

    // Append every virtual miss as a real hit, in exactly the index order it occupied while virtual, so
    // no observable changes. Column slots are resolved once and storage sized once, matching the
    // gap-filler's own emit path.
    const size_t base_index = hits.size();
    const size_t total = size_t(Nvirtual);

    bool any_timestamp = false, any_flags = false, any_moving = false;
    for (const VirtualMissSet &vm: virtual_misses) {
        if (!vm.active) {
            continue;
        }
        any_timestamp = any_timestamp || vm.emit_timestamp;
        any_flags = any_flags || vm.add_flags;
        any_moving = any_moving || vm.moving;
    }

    const size_t slot_column = getOrCreateHitDataColumn("column");
    const size_t slot_code = any_flags ? getOrCreateHitDataColumn("gapfillMisses_code") : 0;
    const size_t slot_is_miss = getOrCreateHitDataColumn("is_miss");
    const size_t slot_nrayshit = getOrCreateHitDataColumn("nRaysHit");
    const size_t slot_ox = any_moving ? getOrCreateHitDataColumn("origin_x") : 0;
    const size_t slot_oy = any_moving ? getOrCreateHitDataColumn("origin_y") : 0;
    const size_t slot_oz = any_moving ? getOrCreateHitDataColumn("origin_z") : 0;
    const size_t slot_row = getOrCreateHitDataColumn("row");
    const size_t slot_timestamp = any_timestamp ? getOrCreateHitDataColumn("timestamp") : 0;

    // Synthesized timestamps and per-pulse origins are doubles; a column for them created narrow must be widened (or,
    // if its narrow type was chosen explicitly, cannot take them).
    auto requireDoubleColumn = [&](size_t slot) {
        HitDataColumn &column = hit_data_columns[slot];
        if (column.type == HitDataType::FLOAT64) {
            return;
        }
        if (column.explicit_type) {
            helios_runtime_error("ERROR (LiDARcloud::materializeMisses): hit data ``" + hit_data_labels[slot] +
                                 "'' was created as a narrow column with createHitDataColumn(), but the gap-filled misses carry double-precision values for it. Create it as HitDataType::FLOAT64.");
        }
        column.widenToFloat64();
    };
    if (any_timestamp) {
        requireDoubleColumn(slot_timestamp);
    }
    if (any_moving) {
        requireDoubleColumn(slot_ox);
        requireDoubleColumn(slot_oy);
        requireDoubleColumn(slot_oz);
    }

    appendHitRows(total); // returns base_index

    for (size_t s = 0; s < virtual_misses.size(); s++) {
        const VirtualMissSet &vm = virtual_misses[s];
        if (!vm.active) {
            continue;
        }
        const size_t scan_base = base_index + size_t(scan_virtual_offset[s]);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8)
#endif
        for (int row = 0; row < vm.Ntheta; row++) {
            size_t write = scan_base + size_t(vm.row_prefix[row]);
            for (int col = 0; col < vm.Nphi; col++) {
                const size_t bit = (size_t) row * (size_t) vm.Nphi + (size_t) col;
                if (((vm.vacant[bit >> 6] >> (bit & 63)) & 1ull) == 0) {
                    continue;
                }
                const helios::SphericalCoord spherical = virtualMissDirection(vm, row, col);
                const helios::vec3 miss_origin = virtualMissOrigin(vm, uint(s), row, col);
                const size_t hit_index = write++;
                hits[hit_index] = HitPoint(int(s), miss_origin + helios::sphere2cart(spherical), spherical, helios::RGB::red);
                // Values only: neighbouring rows share presence words, so the presence bits are set
                // serially per scan once this parallel loop has finished (see HitDataColumn).
                auto writeSlot = [&](size_t slot, double value) { hit_data_columns[slot].set(hit_index, value); };
                writeSlot(slot_is_miss, 1.0);
                writeSlot(slot_row, (double) row);
                writeSlot(slot_column, (double) col);
                writeSlot(slot_nrayshit, 0.0);
                if (vm.emit_timestamp) {
                    writeSlot(slot_timestamp, virtualMissTimestamp(vm, row, col));
                }
                if (vm.moving) {
                    writeSlot(slot_ox, double(miss_origin.x));
                    writeSlot(slot_oy, double(miss_origin.y));
                    writeSlot(slot_oz, double(miss_origin.z));
                }
                if (vm.add_flags) {
                    writeSlot(slot_code, 1.0); // interior gapfill; code 4 (extrapolated row) is retired
                }
            }
        }
        // Every miss of this scan carries the same label set, so presence is a contiguous bit range.
        const size_t scan_count = size_t(vm.count());
        hit_data_columns[slot_is_miss].setPresentRange(scan_base, scan_count);
        hit_data_columns[slot_row].setPresentRange(scan_base, scan_count);
        hit_data_columns[slot_column].setPresentRange(scan_base, scan_count);
        hit_data_columns[slot_nrayshit].setPresentRange(scan_base, scan_count);
        if (vm.emit_timestamp) {
            hit_data_columns[slot_timestamp].setPresentRange(scan_base, scan_count);
        }
        if (vm.add_flags) {
            hit_data_columns[slot_code].setPresentRange(scan_base, scan_count);
        }
        if (vm.moving) {
            hit_data_columns[slot_ox].setPresentRange(scan_base, scan_count);
            hit_data_columns[slot_oy].setPresentRange(scan_base, scan_count);
            hit_data_columns[slot_oz].setPresentRange(scan_base, scan_count);
        }
    }

    discardVirtualMisses();
}

void LiDARcloud::discardVirtualMisses() {
    for (VirtualMissSet &vm: virtual_misses) {
        vm = VirtualMissSet();
    }
    rebuildVirtualMissIndex();
}

void LiDARcloud::getHitXYZColumn(std::vector<helios::vec3> &xyz) const {
    xyz.resize(hits.size() + size_t(Nvirtual));
    for (size_t i = 0; i < hits.size(); i++) {
        xyz[i] = hits[i].position;
    }
    // Virtual misses occupy the tail, ordered by scan then row then column -- exactly the order this
    // walk produces, so no per-hit index resolution is needed.
    for (size_t sc = 0; sc < virtual_misses.size(); sc++) {
        const VirtualMissSet &vm = virtual_misses[sc];
        if (!vm.active) {
            continue;
        }
        const size_t base = hits.size() + size_t(scan_virtual_offset[sc]);
        for (int row = 0; row < vm.Ntheta; row++) {
            size_t w = base + size_t(vm.row_prefix[row]);
            for (int col = 0; col < vm.Nphi; col++) {
                const size_t bit = (size_t) row * (size_t) vm.Nphi + (size_t) col;
                if (((vm.vacant[bit >> 6] >> (bit & 63)) & 1ull) == 0) {
                    continue;
                }
                xyz[w++] = virtualMissOrigin(vm, sc, row, col) + helios::sphere2cart(virtualMissDirection(vm, row, col));
            }
        }
    }
}

void LiDARcloud::getHitScanIDColumn(std::vector<int> &scanID) const {
    scanID.resize(hits.size() + size_t(Nvirtual));
    for (size_t i = 0; i < hits.size(); i++) {
        scanID[i] = hits[i].scanID;
    }
    for (size_t sc = 0; sc < virtual_misses.size(); sc++) {
        const VirtualMissSet &vm = virtual_misses[sc];
        if (!vm.active) {
            continue;
        }
        const size_t base = hits.size() + size_t(scan_virtual_offset[sc]);
        std::fill(scanID.begin() + std::ptrdiff_t(base), scanID.begin() + std::ptrdiff_t(base + size_t(vm.count())), int(sc));
    }
}

// ---- Per-scan hit index ----

void LiDARcloud::ensureScanIndex() const {
    // Double-checked under the guard's mutex: const readers may run on several threads at once, and the index is
    // published as valid only once it is complete (see ScanIndexGuard).
    if (scan_index_guard.valid.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lock(scan_index_guard.mutex);
    if (scan_index_guard.valid.load(std::memory_order_acquire)) {
        return;
    }
    if (scan_index_build_hook) {
        scan_index_build_hook();
    }
    scan_index_builds++;
    const size_t Nscans = scans.size();
    const size_t N = hits.size();

    // Count per scan and detect whether the stored order is already grouped by ascending scan ID --
    // the shape every loader and the synthetic scanner produce -- in which case no permutation is
    // needed and the index is just the offsets.
    std::vector<size_t> counts(Nscans + 1, 0);
    bool ordered = true;
    int previous = -1;
    for (size_t i = 0; i < N; i++) {
        const int s = hits[i].scanID;
        if (s < 0 || size_t(s) >= Nscans) {
            helios_runtime_error("ERROR (LiDARcloud): hit point #" + std::to_string(i) + " belongs to scan " + std::to_string(s) + ", but only " + std::to_string(Nscans) + " scans have been added.");
        }
        counts[size_t(s) + 1]++;
        if (s < previous) {
            ordered = false;
        }
        previous = s;
    }
    scan_hit_offsets.assign(Nscans + 1, 0);
    for (size_t s = 0; s < Nscans; s++) {
        scan_hit_offsets[s + 1] = scan_hit_offsets[s] + counts[s + 1];
    }

    if (ordered) {
        std::vector<uint>().swap(scan_hit_order); // identity: hits[offsets[s] .. offsets[s+1]) ARE scan s
    } else {
        // Counting sort by scan ID, stable, so each scan's hits keep their stored (acquisition) order.
        // One 4-byte entry per hit, built once and reused until the next mutation.
        scan_hit_order.resize(N);
        std::vector<size_t> next(scan_hit_offsets.begin(), scan_hit_offsets.end() - 1);
        for (size_t i = 0; i < N; i++) {
            scan_hit_order[next[size_t(hits[i].scanID)]++] = uint(i);
        }
    }
    scan_index_guard.valid.store(true, std::memory_order_release);
}

size_t LiDARcloud::scanRealHitCount(uint scanID) const {
    ensureScanIndex();
    return scan_hit_offsets[scanID + 1] - scan_hit_offsets[scanID];
}

uint LiDARcloud::scanRealHitIndex(uint scanID, size_t local) const {
    // Caller has already run ensureScanIndex() (every public path does), so no re-check here: this is
    // the inner step of per-scan loops.
    const size_t pos = scan_hit_offsets[scanID] + local;
    return scan_hit_order.empty() ? uint(pos) : scan_hit_order[pos];
}

size_t LiDARcloud::scanVirtualMissCount(uint scanID) const {
    if (scanID + 1 >= scan_virtual_offset.size()) {
        return 0;
    }
    return size_t(scan_virtual_offset[scanID + 1] - scan_virtual_offset[scanID]);
}

size_t LiDARcloud::getScanHitCount(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanHitCount): scan " + std::to_string(scanID) + " does not exist; only " + std::to_string(scans.size()) + " scans have been added.");
    }
    return scanRealHitCount(scanID) + scanVirtualMissCount(scanID);
}

void LiDARcloud::getScanHitIndices(uint scanID, std::vector<uint> &indices) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanHitIndices): scan " + std::to_string(scanID) + " does not exist; only " + std::to_string(scans.size()) + " scans have been added.");
    }
    ensureScanIndex();
    const size_t nreal = scanRealHitCount(scanID);
    const size_t nvirt = scanVirtualMissCount(scanID);
    indices.resize(nreal + nvirt);
    for (size_t i = 0; i < nreal; i++) {
        indices[i] = scanRealHitIndex(scanID, i);
    }
    const size_t vbase = hits.size() + (nvirt > 0 ? size_t(scan_virtual_offset[scanID]) : 0);
    for (size_t i = 0; i < nvirt; i++) {
        indices[nreal + i] = uint(vbase + i);
    }
}

void LiDARcloud::getScanHitXYZColumn(uint scanID, std::vector<helios::vec3> &xyz) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanHitXYZColumn): scan " + std::to_string(scanID) + " does not exist; only " + std::to_string(scans.size()) + " scans have been added.");
    }
    ensureScanIndex();
    const size_t nreal = scanRealHitCount(scanID);
    const size_t nvirt = scanVirtualMissCount(scanID);
    xyz.resize(nreal + nvirt);
    for (size_t i = 0; i < nreal; i++) {
        xyz[i] = hits[scanRealHitIndex(scanID, i)].position;
    }
    if (nvirt > 0) {
        // Same row-major bitset walk as getHitXYZColumn, restricted to this scan; that walk IS index
        // order within the scan's virtual block.
        const VirtualMissSet &vm = virtual_misses[scanID];
        size_t w = nreal;
        for (int row = 0; row < vm.Ntheta; row++) {
            for (int col = 0; col < vm.Nphi; col++) {
                const size_t bit = (size_t) row * (size_t) vm.Nphi + (size_t) col;
                if (((vm.vacant[bit >> 6] >> (bit & 63)) & 1ull) == 0) {
                    continue;
                }
                xyz[w++] = virtualMissOrigin(vm, scanID, row, col) + helios::sphere2cart(virtualMissDirection(vm, row, col));
            }
        }
    }
}

template<typename T>
void LiDARcloud::readScanHitDataColumn(uint scanID, const char *label, std::vector<T> &data, T absent_value) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getScanHitDataColumn): scan " + std::to_string(scanID) + " does not exist; only " + std::to_string(scans.size()) + " scans have been added.");
    }
    ensureScanIndex();
    const size_t nreal = scanRealHitCount(scanID);
    const size_t nvirt = scanVirtualMissCount(scanID);
    data.resize(nreal + nvirt);

    auto it = hit_data_label_index.find(label);
    if (it == hit_data_label_index.end()) {
        std::fill(data.begin(), data.begin() + std::ptrdiff_t(nreal), absent_value);
    } else {
        const HitDataColumn &column = hit_data_columns[it->second];
        for (size_t i = 0; i < nreal; i++) {
            const uint r = scanRealHitIndex(scanID, i);
            data[i] = column.isPresent(r) ? hitDataValueAs<T>(column.get(r), label) : absent_value;
        }
    }

    if (nvirt > 0) {
        const VirtualMissSet &vm = virtual_misses[scanID];
        const std::string key(label);
        const bool is_row = (key == "row"), is_col = (key == "column");
        const bool is_ts = vm.emit_timestamp && key == "timestamp";
        const bool is_code = vm.add_flags && key == "gapfillMisses_code";
        const bool is_const = (key == "is_miss" || key == "nRaysHit");
        const int origin_axis = (vm.moving && key == "origin_x") ? 0 : (vm.moving && key == "origin_y") ? 1 : (vm.moving && key == "origin_z") ? 2 : -1;
        const double const_value = (key == "is_miss") ? 1.0 : 0.0;
        if (!is_row && !is_col && !is_ts && !is_code && !is_const && origin_axis < 0) {
            std::fill(data.begin() + std::ptrdiff_t(nreal), data.end(), absent_value);
            return;
        }
        size_t w = nreal;
        for (int row = 0; row < vm.Ntheta; row++) {
            for (int col = 0; col < vm.Nphi; col++) {
                const size_t bit = (size_t) row * (size_t) vm.Nphi + (size_t) col;
                if (((vm.vacant[bit >> 6] >> (bit & 63)) & 1ull) == 0) {
                    continue;
                }
                double v = const_value;
                if (is_row) {
                    v = double(row);
                } else if (is_col) {
                    v = double(col);
                } else if (is_ts) {
                    v = virtualMissTimestamp(vm, row, col);
                } else if (is_code) {
                    v = 1.0;
                } else if (origin_axis >= 0) {
                    const helios::vec3 o = virtualMissOrigin(vm, scanID, row, col);
                    v = double(origin_axis == 0 ? o.x : (origin_axis == 1 ? o.y : o.z));
                }
                data[w++] = hitDataValueAs<T>(v, label);
            }
        }
    }
}

void LiDARcloud::getScanHitDataColumn(uint scanID, const char *label, std::vector<double> &data, double absent_value) const {
    readScanHitDataColumn<double>(scanID, label, data, absent_value);
}

void LiDARcloud::getScanHitDataColumn(uint scanID, const char *label, std::vector<float> &data, float absent_value) const {
    readScanHitDataColumn<float>(scanID, label, data, absent_value);
}

void LiDARcloud::getScanHitDataColumn(uint scanID, const char *label, std::vector<int32_t> &data, int32_t absent_value) const {
    readScanHitDataColumn<int32_t>(scanID, label, data, absent_value);
}

helios::SphericalCoord LiDARcloud::getScanGridDirection(uint scanID, int row, int column) const {
    if (scanID >= virtual_misses.size() || !virtual_misses[scanID].active) {
        helios_runtime_error("ERROR (LiDARcloud::getScanGridDirection): scan " + std::to_string(scanID) + " has no fitted scan-grid model. The model is fitted by gapfillMisses(); call it first.");
    }
    const VirtualMissSet &vm = virtual_misses[scanID];
    if (vm.grid_model.rotated) {
        const helios::SphericalCoord sc = helios::cart2sphere(vm.grid_model.direction(row, column));
        return helios::SphericalCoord(1.f, sc.elevation, sc.azimuth);
    }
    return helios::SphericalCoord(1.f, 0.5f * float(M_PI) - float(vm.grid_model.zenith(row)), float(vm.grid_model.azimuth(row, column)));
}

helios::int2 LiDARcloud::getNominalScanGridCell(uint scanID, const helios::vec3 &point) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getNominalScanGridCell): Invalid scanID " + std::to_string(scanID) + ". Only " + std::to_string(scans.size()) + " scans exist.");
    }
    const ScanMetadata &scan = scans.at(scanID);
    if (scan.isMoving) {
        helios_runtime_error("ERROR (LiDARcloud::getNominalScanGridCell): scan " + std::to_string(scanID) +
                             " is a moving-platform scan. A moving scan's beam direction depends on the platform pose at each pulse's time, so its scan-grid cell cannot be recovered from a return's position; its pulses are identified by "
                             "their timestamps.");
    }
    if (scan.scanPattern == SCAN_PATTERN_SPINNING_MULTIBEAM || scan.scanPattern == SCAN_PATTERN_RISLEY_PRISM) {
        helios_runtime_error("ERROR (LiDARcloud::getNominalScanGridCell): scan " + std::to_string(scanID) + " is not a raster scan (spinning multibeam or Risley prism pattern), so it has no uniform zenith x azimuth grid to map a return onto.");
    }

    double row = 0.0, column = 0.0, zenith = 0.0;
    nominalScanGridPosition(scanID, point, row, column, zenith);
    return helios::make_int2(int(std::llround(row)), int(std::llround(column)));
}

void LiDARcloud::nominalScanGridPosition(uint scanID, const helios::vec3 &point, double &row, double &column, double &zenith) const {
    const ScanMetadata &scan = scans.at(scanID);
    // Undo the synthetic scanner's static orientation (see syntheticScan): it applied the azimuth offset about +z, then roll
    // about the body's lateral axis, then pitch about its forward axis -- axes fixed in the world -- so the inverse applies
    // the negated rotations in the reverse order.
    helios::vec3 direction = point - scan.origin;
    direction.normalize();
    const float heading = scan.phiMin - scan.scanTilt_azimuth;
    const helios::vec3 pivot = helios::make_vec3(0, 0, 0);
    const helios::vec3 forward_axis = helios::make_vec3(sinf(heading), cosf(heading), 0.f);
    const helios::vec3 lateral_axis = helios::make_vec3(cosf(heading), -sinf(heading), 0.f);
    if (scan.scanTilt_roll != 0.f || scan.scanTilt_pitch != 0.f) {
        direction = rotatePointAboutLine(direction, pivot, forward_axis, -scan.scanTilt_pitch);
        direction = rotatePointAboutLine(direction, pivot, lateral_axis, -scan.scanTilt_roll);
    }
    if (scan.scanTilt_azimuth != 0.f) {
        direction = rotatePointAboutLine(direction, pivot, helios::make_vec3(0.f, 0.f, 1.f), -scan.scanTilt_azimuth);
    }
    const helios::SphericalCoord sc = cart2sphere(direction);
    zenith = double(sc.zenith);

    // Row: the zenith on the inclusive-endpoint grid rc2direction uses.
    const double dtheta = (scan.Ntheta > 1) ? (double(scan.thetaMax) - double(scan.thetaMin)) / double(scan.Ntheta - 1) : 0.0;
    row = (dtheta != 0.0) ? (double(sc.zenith) - double(scan.thetaMin)) / dtheta : 0.0;
    const double nearest_row = std::round(row);

    // Column: the azimuth from phiMin, less the head's rotation during the column's sweep (dphi/Ntheta per row, as the
    // synthetic scanner fires it). Without that correction the later rows of each column would round into the next one.
    const double two_pi = 2.0 * M_PI;
    const double phi_span = double(scan.phiMax) - double(scan.phiMin);
    const double dphi = (scan.Nphi > 1) ? phi_span / double(scan.Nphi - 1) : 0.0;
    double delta_phi = std::fmod(double(sc.azimuth) - double(scan.phiMin) - nearest_row * dphi / double(std::max(1u, scan.Ntheta)), two_pi);
    if (delta_phi < 0.0) {
        delta_phi += two_pi;
    }
    // cart2sphere's azimuth is only known modulo a turn. Within a sweep of less than a turn, split the ambiguity in the
    // middle of the unscanned sector, so a direction just before phiMin maps to column -1 rather than past the end; a
    // full turn has no unscanned sector, and half a column before phiMin is column 0.
    if (std::fabs(phi_span) < two_pi - std::fabs(dphi)) {
        if (delta_phi > 0.5 * (std::fabs(phi_span) + two_pi)) {
            delta_phi -= two_pi;
        }
    } else if (delta_phi > two_pi - 0.5 * std::fabs(dphi)) {
        delta_phi -= two_pi;
    }
    column = (dphi != 0.0) ? delta_phi / dphi : 0.0;
}

void LiDARcloud::assignDirectionScanGridCells(uint scanID, const std::vector<helios::vec3> &scan_xyz, size_t Nreal, std::vector<helios::int2> &cells) const {
    const ScanMetadata &scan = scans.at(scanID);
    const std::string scan_label = "scan " + std::to_string(scanID);
    const std::string declared = "declared " + std::to_string(scan.Ntheta) + " x " + std::to_string(scan.Nphi) + " raster (zenith " + std::to_string(double(scan.thetaMin) * 180.0 / M_PI) + " to " +
                                 std::to_string(double(scan.thetaMax) * 180.0 / M_PI) + " degrees, azimuth " + std::to_string(double(scan.phiMin) * 180.0 / M_PI) + " to " + std::to_string(double(scan.phiMax) * 180.0 / M_PI) + " degrees)";

    std::vector<double> row_fraction(Nreal), column_fraction(Nreal), zenith(Nreal);
    cells.assign(Nreal, helios::make_int2(-1, -1));
    size_t outside = 0;
    for (size_t local = 0; local < Nreal; local++) {
        double row = 0.0, column = 0.0;
        nominalScanGridPosition(scanID, scan_xyz[local], row, column, zenith[local]);
        const long long nearest_row = std::llround(row), nearest_column = std::llround(column);
        row_fraction[local] = row - double(nearest_row);
        column_fraction[local] = column - double(nearest_column);
        if (nearest_row < 0 || nearest_row >= (long long) scan.Ntheta || nearest_column < 0 || nearest_column >= (long long) scan.Nphi) {
            outside++;
            continue; // outside the declared raster: carries no cell, and the gap-fill core ignores it
        }
        cells[local] = helios::make_int2(int(nearest_row), int(nearest_column));
    }

    // The checks below judge the declared raster by how the returns fall on it, which takes enough returns to be
    // meaningful. A scan with fewer (a small segmented tree, say) is gap-filled on the declared raster as it stands.
    const size_t min_returns_to_verify = 200;
    if (Nreal < min_returns_to_verify) {
        if (printmessages) {
            std::cout << "Scan " << scanID << " has only " << Nreal << " returns, too few to verify that its " << declared << " matches the scanner; its misses are placed on it as declared." << std::endl;
        }
        return;
    }

    // ---- Check 1: the returns sit at the centres of their cells ----
    // On a raster that matches the scanner every return lies close to the centre of its cell. A wrong step (size or
    // angular range) accumulates across the scan and spreads the offsets evenly over +/-0.5 cell; a wrong tilt or
    // azimuth offset shifts them smoothly with direction; a step twice the scanner's puts every other row's returns at the
    // cell edges. Each puts about half of the returns more than a quarter cell off centre, against almost none on a sound
    // raster, so a quarter of them is the threshold: well clear of both, and of a few displaced returns.
    auto off_centre_fraction = [](const std::vector<double> &offsets) -> double {
        size_t off_centre = 0;
        for (double offset: offsets) {
            if (std::fabs(offset) > 0.25) {
                off_centre++;
            }
        }
        return double(off_centre) / double(offsets.size());
    };
    const double max_off_centre_fraction = 0.25;
    const double row_off_centre = (scan.Ntheta > 1) ? off_centre_fraction(row_fraction) : 0.0;
    const double column_off_centre = (scan.Nphi > 1) ? off_centre_fraction(column_fraction) : 0.0;
    if (row_off_centre > max_off_centre_fraction || column_off_centre > max_off_centre_fraction) {
        std::string finding;
        if (row_off_centre > max_off_centre_fraction) {
            // Which zenith step the returns do fall on: the step whose phase they share most coherently. A sub-multiple of
            // the true step is as coherent as the step itself, so the largest near-best step is reported.
            const size_t sample_count = std::min<size_t>(Nreal, 2000);
            const double declared_step = std::fabs(double(scan.thetaMax) - double(scan.thetaMin)) / double(scan.Ntheta - 1);
            const size_t candidate_count = std::min<size_t>(40000, 16 * size_t(scan.Ntheta) + 64);
            std::vector<double> coherence(candidate_count), candidate_step(candidate_count);
            double best = 0.0;
            for (size_t c = 0; c < candidate_count; c++) {
                candidate_step[c] = declared_step * std::pow(16.0, double(c) / double(candidate_count - 1)) / 4.0; // declared/4 .. declared*4
                double sum_cos = 0.0, sum_sin = 0.0;
                for (size_t k = 0; k < sample_count; k++) {
                    const double phase = 2.0 * M_PI * (zenith[k * Nreal / sample_count] - double(scan.thetaMin)) / candidate_step[c];
                    sum_cos += std::cos(phase);
                    sum_sin += std::sin(phase);
                }
                coherence[c] = std::sqrt(sum_cos * sum_cos + sum_sin * sum_sin) / double(sample_count);
                best = std::max(best, coherence[c]);
            }
            finding = std::to_string(long(std::lround(100.0 * row_off_centre))) +
                      "% of the returns lie more than a quarter of a row from the centre of their cell, where a raster matching the scanner puts almost every return within a small fraction of a row of it";
            if (best >= 0.7) {
                size_t chosen = 0;
                for (size_t c = 0; c < candidate_count; c++) {
                    if (coherence[c] >= 0.9 * best) {
                        chosen = c; // the largest near-best step
                    }
                }
                const double implied_rows = std::fabs(double(scan.thetaMax) - double(scan.thetaMin)) / candidate_step[chosen] + 1.0;
                finding += ". The returns' zeniths fall on a uniform step of " + std::to_string(candidate_step[chosen] * 180.0 / M_PI) + " degrees, against the declared " + std::to_string(declared_step * 180.0 / M_PI) +
                           " degrees; over the declared zenith range that is about " + std::to_string(long(std::lround(implied_rows))) + " rows rather than " + std::to_string(scan.Ntheta);
            } else {
                finding += ". The returns' zeniths fall on no uniform step, which points to a scan tilt or origin that does not match the scanner rather than a wrong size";
            }
        }
        if (column_off_centre > max_off_centre_fraction) {
            finding +=
                    std::string(finding.empty() ? "" : "; and ") + std::to_string(long(std::lround(100.0 * column_off_centre))) +
                    "% of the returns lie more than a quarter of a column from the centre of their cell (check the declared azimuth range, its number of columns, the scan's azimuth offset, and its number of rows, which sets how far the head turns during each column)";
        }
        helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): the returns of " + scan_label + " do not lie on its " + declared + ": " + finding +
                             ". Its returns carry neither timestamps nor row/column indices, so their cells, and the directions of the misses synthesized for the empty cells, come from this raster, and on it they would land in the "
                             "wrong cells. Correct the scan's size, angular ranges, tilt and origin to the instrument's.");
    }

    // ---- Check 2: no rows or columns left systematically empty ----
    // A raster k times finer than the scanner's still puts every return near a cell centre, but only every k-th row (or
    // column) can hold one. Within each column the occupied rows are then spaced by multiples of k, which a sound raster
    // never produces: its surfaces occupy adjacent cells, and random thinning of the cloud makes the commonest spacing 1.
    auto check_spacing = [&](bool along_rows) {
        std::vector<std::pair<int, int>> occupied; // (line, position along it)
        occupied.reserve(Nreal);
        for (const helios::int2 &cell: cells) {
            if (cell.x >= 0) {
                occupied.emplace_back(along_rows ? cell.y : cell.x, along_rows ? cell.x : cell.y);
            }
        }
        std::sort(occupied.begin(), occupied.end());
        occupied.erase(std::unique(occupied.begin(), occupied.end()), occupied.end());
        std::map<int, size_t> spacing_count;
        size_t spacings = 0;
        for (size_t i = 1; i < occupied.size(); i++) {
            if (occupied[i].first == occupied[i - 1].first) {
                spacing_count[occupied[i].second - occupied[i - 1].second]++;
                spacings++;
            }
        }
        if (spacings < 100) {
            return;
        }
        int commonest = 1;
        size_t commonest_count = 0;
        for (const auto &entry: spacing_count) {
            if (entry.second > commonest_count) {
                commonest = entry.first;
                commonest_count = entry.second;
            }
        }
        if (commonest < 2) {
            return;
        }
        size_t multiples = 0;
        for (const auto &entry: spacing_count) {
            if (entry.first % commonest == 0) {
                multiples += entry.second;
            }
        }
        if (double(multiples) < 0.95 * double(spacings)) {
            return;
        }
        const uint declared_count = along_rows ? scan.Ntheta : scan.Nphi;
        const std::string axis = along_rows ? "row" : "column";
        helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): the " + declared + " of " + scan_label + " is finer than the scanner's: " + std::to_string(size_t(std::lround(100.0 * double(multiples) / double(spacings)))) +
                             "% of the spacings between occupied " + axis + "s are multiples of " + std::to_string(commonest) + ", so only one " + axis + " in every " + std::to_string(commonest) +
                             " holds returns. The instrument's raster has about " + std::to_string((declared_count - 1) / uint(commonest) + 1) + " " + axis + "s over the declared range rather than " + std::to_string(declared_count) +
                             ". Its returns carry neither timestamps nor row/column indices, so on this raster a miss would be synthesized in every " + axis + " the scanner never fired. Correct the scan's size to the instrument's.");
    };
    if (scan.Ntheta > 1) {
        check_spacing(true);
    }
    if (scan.Nphi > 1) {
        check_spacing(false);
    }

    // ---- Check 3: the returns lie within the raster ----
    // A return outside the declared raster was fired at a cell the raster does not have, so the declared extent or its
    // offset is not the scanner's, and the misses around those returns would never be synthesized.
    const double max_outside_fraction = 0.05;
    if (double(outside) > max_outside_fraction * double(Nreal)) {
        double row_min = std::numeric_limits<double>::infinity(), row_max = -row_min, column_min = row_min, column_max = -row_min;
        for (size_t local = 0; local < Nreal; local++) {
            double row = 0.0, column = 0.0, z = 0.0;
            nominalScanGridPosition(scanID, scan_xyz[local], row, column, z);
            row_min = std::min(row_min, row);
            row_max = std::max(row_max, row);
            column_min = std::min(column_min, column);
            column_max = std::max(column_max, column);
        }
        helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): " + std::to_string(outside) + " of the " + std::to_string(Nreal) + " returns of " + scan_label + " (" + std::to_string(size_t(std::lround(100.0 * double(outside) / double(Nreal)))) +
                             "%) lie outside its " + declared + ": the returns span rows " + std::to_string(long(std::lround(row_min))) + " to " + std::to_string(long(std::lround(row_max))) + " and columns " +
                             std::to_string(long(std::lround(column_min))) + " to " + std::to_string(long(std::lround(column_max))) + ", against 0 to " + std::to_string(scan.Ntheta - 1) + " and 0 to " + std::to_string(scan.Nphi - 1) +
                             ". Its returns carry neither timestamps nor row/column indices, so their cells come from this raster, and no misses would be synthesized around the returns that fall outside it. Correct the scan's angular "
                             "ranges, tilt and origin to the instrument's.");
    }
}

size_t LiDARcloud::getVirtualMissCount() const {
    return size_t(Nvirtual);
}

bool LiDARcloud::hasVirtualMisses() const {
    return Nvirtual > 0;
}

size_t LiDARcloud::getVirtualMissCount(uint scanID) const {
    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getVirtualMissCount): scan " + std::to_string(scanID) + " does not exist; only " + std::to_string(scans.size()) + " scans have been added.");
    }
    return scanVirtualMissCount(scanID);
}

void LiDARcloud::attachVirtualMissSet(uint scanID, VirtualMissSet &&vm) {

    if (virtual_misses.size() < scans.size()) {
        virtual_misses.resize(scans.size());
    }
    // The set replaces whatever virtual population the scan held.
    if (virtual_misses.at(scanID).active) {
        virtual_misses.at(scanID) = VirtualMissSet();
        rebuildVirtualMissIndex();
    }

    // The labels a gap-filled cloud carries, created in the order gapfillMisses() creates them (alphabetical), so a cloud
    // given its misses this way has the same columns as one that was gap-filled in place.
    getOrCreateHitDataColumn("column");
    if (vm.add_flags) {
        getOrCreateHitDataColumn("gapfillMisses_code");
    }
    getOrCreateHitDataColumn("is_miss");
    getOrCreateHitDataColumn("nRaysHit");
    getOrCreateHitDataColumn("row");
    if (vm.emit_timestamp) {
        getOrCreateHitDataColumn("timestamp");
    }

    // row_prefix makes "which cell is the n-th virtual miss of this scan" an O(log Ntheta) + O(Nphi/64) lookup.
    vm.active = true;
    vm.row_prefix.assign(size_t(vm.Ntheta) + 1, 0);
    for (int row = 0; row < vm.Ntheta; row++) {
        uint64_t in_row = 0;
        for (int col = 0; col < vm.Nphi; col++) {
            const size_t bit = (size_t) row * (size_t) vm.Nphi + (size_t) col;
            in_row += (vm.vacant[bit >> 6] >> (bit & 63)) & 1ull;
        }
        vm.row_prefix[size_t(row) + 1] = vm.row_prefix[size_t(row)] + in_row;
    }

    virtual_misses.at(scanID) = std::move(vm);
    rebuildVirtualMissIndex();
}

LiDARcloud::VirtualMissData LiDARcloud::getVirtualMisses(uint scanID) const {

    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getVirtualMisses): scan " + std::to_string(scanID) + " does not exist; only " + std::to_string(scans.size()) + " scans have been added.");
    }
    if (scanID >= virtual_misses.size() || !virtual_misses[scanID].active) {
        helios_runtime_error("ERROR (LiDARcloud::getVirtualMisses): scan " + std::to_string(scanID) +
                             " holds no virtualized gap-filled misses. They exist after gapfillMisses() (or setVirtualMisses()) and until the scan's hits are next added to, deleted or transformed, which stores them as ordinary points.");
    }
    const VirtualMissSet &vm = virtual_misses[scanID];
    VirtualMissData data;
    data.Ntheta = uint(vm.Ntheta);
    data.Nphi = uint(vm.Nphi);
    data.vacant = vm.vacant;
    data.zenith_offset = vm.grid_model.z0;
    data.zenith_step = vm.grid_model.z1;
    data.azimuth_offset = vm.grid_model.a0;
    data.azimuth_column_step = vm.grid_model.a1;
    data.azimuth_row_step = vm.grid_model.a2;
    data.tilted_frame = vm.grid_model.rotated;
    data.frame_x = vm.grid_model.e1;
    data.frame_y = vm.grid_model.e2;
    data.frame_z = vm.grid_model.e3;
    data.zenith_per_row = vm.grid_model.zenith_per_row;
    data.azimuth_per_row = vm.grid_model.azimuth_per_row;
    data.zenith_residual = vm.grid_model.zenith_residual;
    data.add_flags = vm.add_flags;
    data.has_timestamps = vm.emit_timestamp;
    data.t0 = vm.t0;
    data.pulse_period = vm.pulse_period;
    data.line_period = vm.line_period;
    data.origin = vm.origin;
    data.moving = vm.moving;
    return data;
}

void LiDARcloud::setVirtualMisses(uint scanID, const VirtualMissData &data) {

    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::setVirtualMisses): scan " + std::to_string(scanID) + " does not exist; only " + std::to_string(scans.size()) + " scans have been added. Add the scan before attaching its misses.");
    }
    if (leafarea_session.active) {
        helios_runtime_error("ERROR (LiDARcloud::setVirtualMisses): a chunked leaf-area inversion is in progress. Attach every scan's misses before beginLeafArea().");
    }
    if (data.Ntheta == 0 || data.Nphi == 0) {
        helios_runtime_error("ERROR (LiDARcloud::setVirtualMisses): the record's raster is " + std::to_string(data.Ntheta) + " x " + std::to_string(data.Nphi) + "; both dimensions must be positive.");
    }
    const size_t cells = size_t(data.Ntheta) * size_t(data.Nphi);
    const size_t words_needed = (cells + 63) / 64;
    if (data.vacant.size() < words_needed) {
        helios_runtime_error("ERROR (LiDARcloud::setVirtualMisses): the record's vacancy bitset holds " + std::to_string(data.vacant.size()) + " 64-bit words, but a " + std::to_string(data.Ntheta) + " x " + std::to_string(data.Nphi) +
                             " raster needs " + std::to_string(words_needed) + " (one bit per cell).");
    }
    if (data.moving != scans[scanID].isMoving) {
        helios_runtime_error("ERROR (LiDARcloud::setVirtualMisses): the record was read from a " + std::string(data.moving ? "moving-platform" : "static") + " scan, but scan " + std::to_string(scanID) + " is a " +
                             std::string(scans[scanID].isMoving ? "moving-platform" : "static") + " scan. A moving scan's misses are fired from its trajectory, so the two cannot be exchanged.");
    }
    if ((data.has_timestamps || data.moving) && !(std::isfinite(data.t0) && std::isfinite(data.pulse_period) && std::isfinite(data.line_period) && data.pulse_period != 0.0 && data.line_period >= 0.0)) {
        helios_runtime_error("ERROR (LiDARcloud::setVirtualMisses): the record's pulse clock (t0 = " + std::to_string(data.t0) + ", pulse period = " + std::to_string(data.pulse_period) + ", column period = " + std::to_string(data.line_period) +
                             ") is not usable: every value must be finite, the pulse period nonzero and the column period zero or positive.");
    }
    const double model_values[6] = {data.zenith_offset, data.zenith_step, data.azimuth_offset, data.azimuth_column_step, data.azimuth_row_step, data.zenith_residual};
    bool model_finite = true;
    for (double v: model_values) {
        model_finite = model_finite && std::isfinite(v);
    }
    for (double v: data.zenith_per_row) {
        model_finite = model_finite && std::isfinite(v);
    }
    for (double v: data.azimuth_per_row) {
        model_finite = model_finite && std::isfinite(v);
    }
    if (!model_finite) {
        helios_runtime_error("ERROR (LiDARcloud::setVirtualMisses): the record's angular model holds a value that is not finite.");
    }
    if ((!data.zenith_per_row.empty() && data.zenith_per_row.size() != size_t(data.Ntheta)) || (!data.azimuth_per_row.empty() && data.azimuth_per_row.size() != size_t(data.Ntheta))) {
        helios_runtime_error("ERROR (LiDARcloud::setVirtualMisses): the record's per-row tables hold " + std::to_string(data.zenith_per_row.size()) + " zeniths and " + std::to_string(data.azimuth_per_row.size()) +
                             " azimuth offsets; each must be empty or hold one value for each of the raster's " + std::to_string(data.Ntheta) + " rows.");
    }
    if (!(std::isfinite(data.origin.x) && std::isfinite(data.origin.y) && std::isfinite(data.origin.z))) {
        helios_runtime_error("ERROR (LiDARcloud::setVirtualMisses): the record's origin is not finite.");
    }
    if (data.tilted_frame) {
        // The three axes of the fitted frame are unit vectors at right angles; anything else turns every miss direction
        // into a wrong or undefined one.
        const helios::vec3 axes[3] = {data.frame_x, data.frame_y, data.frame_z};
        bool orthonormal = true;
        for (int i = 0; i < 3; i++) {
            for (int j = i; j < 3; j++) {
                const float dot = axes[i] * axes[j];
                orthonormal = orthonormal && std::isfinite(dot) && std::fabs(dot - (i == j ? 1.f : 0.f)) < 1e-3f;
            }
        }
        if (!orthonormal) {
            helios_runtime_error("ERROR (LiDARcloud::setVirtualMisses): the record's fitted frame (frame_x, frame_y, frame_z) is not three unit vectors at right angles.");
        }
    }

    VirtualMissSet vm;
    vm.Ntheta = int(data.Ntheta);
    vm.Nphi = int(data.Nphi);
    // The cloud keeps cells/64 + 1 words; bits past the last cell are never read as cells, and are cleared so the
    // per-row counts cannot see them.
    vm.vacant.assign(cells / 64 + 1, 0);
    std::copy(data.vacant.begin(), data.vacant.begin() + std::ptrdiff_t(std::min(data.vacant.size(), vm.vacant.size())), vm.vacant.begin());
    for (size_t bit = cells; bit < vm.vacant.size() * 64; bit++) {
        vm.vacant[bit >> 6] &= ~(1ull << (bit & 63));
    }
    vm.grid_model.z0 = data.zenith_offset;
    vm.grid_model.z1 = data.zenith_step;
    vm.grid_model.a0 = data.azimuth_offset;
    vm.grid_model.a1 = data.azimuth_column_step;
    vm.grid_model.a2 = data.azimuth_row_step;
    vm.grid_model.rotated = data.tilted_frame;
    vm.grid_model.e1 = data.frame_x;
    vm.grid_model.e2 = data.frame_y;
    vm.grid_model.e3 = data.frame_z;
    vm.grid_model.zenith_per_row = data.zenith_per_row;
    vm.grid_model.azimuth_per_row = data.azimuth_per_row;
    vm.grid_model.zenith_residual = data.zenith_residual;
    vm.add_flags = data.add_flags;
    vm.emit_timestamp = data.has_timestamps;
    vm.t0 = data.t0;
    vm.pulse_period = data.pulse_period;
    vm.line_period = data.line_period;
    vm.origin = data.origin;
    vm.moving = data.moving;

    // The misses lie on the record's raster, which a gap-fill may have measured to differ from the size the scan was
    // declared with; every consumer of the scan's size must see the one its misses are indexed by.
    scans[scanID].Ntheta = data.Ntheta;
    scans[scanID].Nphi = data.Nphi;
    attachVirtualMissSet(scanID, std::move(vm));
}

void LiDARcloud::getVirtualMissRange(uint scanID, uint64_t first, uint64_t count, std::vector<helios::vec3> &xyz, std::vector<double> &timestamp, std::vector<int> &row, std::vector<int> &column, std::vector<helios::vec3> &origin) const {

    if (scanID >= scans.size()) {
        helios_runtime_error("ERROR (LiDARcloud::getVirtualMissRange): scan " + std::to_string(scanID) + " does not exist; only " + std::to_string(scans.size()) + " scans have been added.");
    }
    const uint64_t available = scanVirtualMissCount(scanID);
    if (first > available || count > available - first) {
        helios_runtime_error("ERROR (LiDARcloud::getVirtualMissRange): misses [" + std::to_string(first) + ", " + std::to_string(first + count) + ") were requested, but scan " + std::to_string(scanID) + " holds " + std::to_string(available) +
                             " virtualized misses.");
    }
    xyz.resize(size_t(count));
    timestamp.resize(size_t(count));
    row.resize(size_t(count));
    column.resize(size_t(count));
    origin.resize(size_t(count));
    if (count == 0) {
        return;
    }
    const VirtualMissSet &vm = virtual_misses[scanID];
    const double no_timestamp = std::numeric_limits<double>::quiet_NaN();

    // The row holding miss `first`: the last row whose preceding rows hold at most `first` misses.
    int r = int(std::upper_bound(vm.row_prefix.begin(), vm.row_prefix.end(), first) - vm.row_prefix.begin()) - 1;
    uint64_t index_in_scan = vm.row_prefix[size_t(r)];
    size_t written = 0;
    for (; r < vm.Ntheta && written < count; r++) {
        for (int c = 0; c < vm.Nphi && written < count; c++) {
            const size_t bit = (size_t) r * (size_t) vm.Nphi + (size_t) c;
            if (((vm.vacant[bit >> 6] >> (bit & 63)) & 1ull) == 0) {
                continue;
            }
            if (index_in_scan++ < first) {
                continue;
            }
            const helios::vec3 miss_origin = virtualMissOrigin(vm, scanID, r, c);
            xyz[written] = miss_origin + helios::sphere2cart(virtualMissDirection(vm, r, c));
            timestamp[written] = vm.emit_timestamp ? virtualMissTimestamp(vm, r, c) : no_timestamp;
            row[written] = r;
            column[written] = c;
            origin[written] = miss_origin;
            written++;
        }
    }
}

size_t LiDARcloud::estimateHitPointMemory(size_t hit_count) const {
    // Dense columnar storage: every label costs its value type on EVERY point, whether or not that point
    // carries a value for it (see the invariant on hit_data_columns), plus one presence bit per point
    // packed into 64-bit words.
    size_t value_bytes_per_point = sizeof(HitPoint);
    for (const HitDataColumn &column: hit_data_columns) {
        value_bytes_per_point += HitDataColumn::valueBytes(column.type);
    }
    const size_t presence_bytes = hit_data_columns.size() * ((hit_count + 63) / 64) * sizeof(uint64_t);
    return hit_count * value_bytes_per_point + presence_bytes;
}

void LiDARcloud::setMaxHitPoints(size_t max_hits) {
    max_hit_points = max_hits;
}

size_t LiDARcloud::getMaxHitPoints() const {
    return max_hit_points;
}

void LiDARcloud::checkHitPointCapacity(size_t projected_hit_count) const {
    if (max_hit_points == 0 || projected_hit_count <= max_hit_points) {
        return;
    }
    // Fail here, with the numbers, rather than several gigabytes later inside the allocator: a
    // std::bad_alloc from deep in the standard library names neither the scan that was too large nor
    // how much memory it would have needed.
    const size_t required_mb = estimateHitPointMemory(projected_hit_count) / (1024 * 1024);
    const size_t permitted_mb = estimateHitPointMemory(max_hit_points) / (1024 * 1024);
    helios_runtime_error("ERROR (LiDARcloud): this operation would bring the point cloud to " + std::to_string(projected_hit_count) + " hit points (about " + std::to_string(required_mb) + " MB of hit storage), exceeding the limit of " +
                         std::to_string(max_hit_points) + " (about " + std::to_string(permitted_mb) +
                         " MB). If the machine has the memory, raise the limit with setMaxHitPoints(); note that gap-filling a scan adds one point per empty cell of its declared Ntheta x Nphi grid, so an "
                         "over-fine grid in the scan XML is a common cause of an unexpectedly large count.");
}

void LiDARcloud::reserveHitPoints(size_t hit_count) {
    checkHitPointCapacity(hit_count);
    if (hit_count <= hits.size()) {
        return;
    }
    hits.reserve(hit_count);
    // Keep every existing column's capacity in step with `hits`, since they are extended together on
    // every insertion and would otherwise each carry their own reallocation transient.
    for (size_t sl = 0; sl < hit_data_columns.size(); sl++) {
        hit_data_columns[sl].reserve(hit_count);
    }
}

void LiDARcloud::materializeMisses() {
    materializeVirtualMisses();
}

std::vector<helios::vec3> LiDARcloud::gapfillMisses() {
    std::vector<helios::vec3> xyz_filled;
    for (uint scanID = 0; scanID < getScanCount(); scanID++) {
        std::vector<helios::vec3> filled_this_scan = gapfillMisses(scanID, false, false);
        xyz_filled.insert(xyz_filled.end(), filled_this_scan.begin(), filled_this_scan.end());
    }
    return xyz_filled;
}

std::vector<helios::vec3> LiDARcloud::gapfillMisses(uint scanID) {
    return gapfillMisses(scanID, false, false);
}

std::vector<helios::vec3> LiDARcloud::gapfillMisses(uint scanID, const bool gapfill_grid_only, const bool add_flags) {
    size_t filled_count = 0;
    return gapfillMissesInner(scanID, gapfill_grid_only, add_flags, true, filled_count);
}

size_t LiDARcloud::gapfillMissesCount(uint scanID, const bool gapfill_grid_only, const bool add_flags) {
    size_t filled_count = 0;
    gapfillMissesInner(scanID, gapfill_grid_only, add_flags, false, filled_count);
    return filled_count;
}

size_t LiDARcloud::gapfillMissesCount() {
    size_t total = 0;
    for (uint scanID = 0; scanID < getScanCount(); scanID++) {
        total += gapfillMissesCount(scanID, false, false);
    }
    return total;
}

std::vector<helios::vec3> LiDARcloud::gapfillMissesInner(uint scanID, const bool gapfill_grid_only, const bool add_flags, const bool collect_positions, size_t &filled_count) {

    filled_count = 0;

    // Validate scanID
    if (scanID >= getScanCount()) {
        helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): Invalid scanID " + std::to_string(scanID) + ". Only " + std::to_string(getScanCount()) + " scans exist.");
    }

    // Auto-detect which reconstruction path to use based on the data available on this scan's returns.
    // The row/column path reconstructs miss directions from the native scan-grid indices and is robust to
    // scanner tilt, angular noise, and azimuth sweep; the timestamp path reconstructs the grid from per-hit
    // timestamps. When both are available we prefer row/column. When neither is available, a static raster scan's
    // cells are found from its returns' directions on the declared raster; any other scan fails fast. The scan's stored returns are located through the per-scan
    // index and their data read from the columns, so this costs O(hits in the scan), not O(hits in the cloud).
    ensureScanIndex();
    const size_t scan_hit_count = scanRealHitCount(scanID);
    bool has_rowcolumn = false;
    bool has_timestamp = false;
    {
        const int slot_row = getHitDataColumnIndex("row"), slot_col = getHitDataColumnIndex("column"), slot_t = getHitDataColumnIndex("timestamp");
        for (size_t local = 0; local < scan_hit_count && !(has_rowcolumn && has_timestamp); local++) {
            const uint r = scanRealHitIndex(scanID, local);
            if (slot_row >= 0 && slot_col >= 0 && hit_data_columns[size_t(slot_row)].isPresent(r) && hit_data_columns[size_t(slot_col)].isPresent(r)) {
                has_rowcolumn = true;
            }
            if (slot_t >= 0 && hit_data_columns[size_t(slot_t)].isPresent(r)) {
                has_timestamp = true;
            }
        }
    }

    // A scan with no returns at all (e.g. rays that all missed empty geometry) has nothing to reconstruct;
    // return gracefully.
    if (scan_hit_count == 0) {
        if (printmessages) {
            std::cout << "Gap filling complete misses in scan " << scanID << "...scan has no hits. Skipping gap fill." << std::endl;
        }
        return {};
    }

    // A moving scan is gap-filled from its timestamps even when its returns carry row/column data (the first pass
    // records it on them): only the pulse clock locates the platform pose each miss was fired from.
    if (has_timestamp && scans.at(scanID).isMoving) {
        std::vector<helios::vec3> filled;
        filled_count = gapfillMisses_timestamp(scanID, gapfill_grid_only, add_flags, collect_positions, filled);
        return filled;
    }

    if (has_rowcolumn) {
        return gapfillMisses_rowcolumn(scanID, add_flags, collect_positions, filled_count);
    } else if (has_timestamp) {
        // The timestamp path assigns each return its scan-grid cell from the pulse clock and then runs the
        // same virtualizing core as the row/column path.
        std::vector<helios::vec3> filled;
        filled_count = gapfillMisses_timestamp(scanID, gapfill_grid_only, add_flags, collect_positions, filled);
        return filled;
    }

    // Neither a pulse clock nor scan-grid indices: a static raster scan's cells still follow from each return's direction
    // on the declared raster, which is all the row/column core needs. This is how a scan whose timestamps were unusable
    // (rounded on export, and removed with deleteHitData) is gap-filled. A moving scan has no such route: the platform
    // pose each miss was fired from is known only from the clock.
    const ScanMetadata &scan = scans.at(scanID);
    if (scan.isMoving) {
        helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): scan " + std::to_string(scanID) +
                             " is a moving-platform scan whose returns carry no 'timestamp' hit data. Its misses are fired from the platform pose at each pulse's time, so they cannot be reconstructed without per-pulse timestamps.");
    }
    if (scan.scanPattern == SCAN_PATTERN_SPINNING_MULTIBEAM || scan.scanPattern == SCAN_PATTERN_RISLEY_PRISM) {
        helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): scan " + std::to_string(scanID) +
                             " has neither 'timestamp' nor 'row'/'column' hit data, and is not a raster scan (spinning multibeam or Risley prism pattern), so its returns' scan-grid cells cannot be found from their directions. Provide "
                             "either per-hit timestamps or scan row/column indices.");
    }
    if (printmessages) {
        std::cout << "Gap filling complete misses in scan " << scanID << ": its returns carry neither timestamps nor row/column indices, so each is placed on the declared " << scan.Ntheta << " x " << scan.Nphi << " raster by its direction..."
                  << std::endl;
    }
    std::vector<helios::vec3> scan_xyz;
    getScanHitXYZColumn(scanID, scan_xyz);
    std::vector<helios::int2> cells;
    assignDirectionScanGridCells(scanID, scan_xyz, scan_hit_count, cells);
    // Resolve both slots before taking references: creating the second column can reallocate the column vector.
    const size_t slot_row = getOrCreateHitDataColumn("row");
    const size_t slot_col = getOrCreateHitDataColumn("column");
    HitDataColumn &crow = hit_data_columns[slot_row];
    HitDataColumn &ccol = hit_data_columns[slot_col];
    size_t assigned = 0;
    for (size_t local = 0; local < scan_hit_count; local++) {
        const helios::int2 cell = cells[local];
        if (cell.x < 0) {
            continue; // outside the declared raster: carries no cell, and the core ignores it
        }
        const uint r = scanRealHitIndex(scanID, local);
        crow.set(r, double(cell.x));
        crow.setPresent(r);
        ccol.set(r, double(cell.y));
        ccol.setPresent(r);
        assigned++;
    }
    if (assigned < 2) {
        helios_runtime_error("ERROR (LiDARcloud::gapfillMisses): fewer than two returns of scan " + std::to_string(scanID) + " point into its declared " + std::to_string(scan.Ntheta) + " x " + std::to_string(scan.Nphi) +
                             " raster. The returns carry neither timestamps nor row/column indices, so their cells are found from their directions; check the scan's declared size, zenith and azimuth ranges, tilt and origin.");
    }
    return gapfillMisses_rowcolumn(scanID, add_flags, collect_positions, filled_count, gapfill_grid_only);
}

double LiDARcloud::pulseCollinearityTolerance(uint scanID) const {
    // A quarter of the finer raster step: well above the float precision of a return's direction, well below the
    // angle between neighbouring pulses. The steps follow rc2direction's conventions.
    const ScanMetadata &scan = scans.at(scanID);
    const bool spinning = (scan.scanPattern == SCAN_PATTERN_SPINNING_MULTIBEAM);
    const double dtheta = (scan.Ntheta > 1) ? std::fabs(double(scan.thetaMax) - double(scan.thetaMin)) / double(scan.Ntheta - 1) : 0.0;
    const double phi_span = std::fabs(double(scan.phiMax) - double(scan.phiMin));
    const double dphi = spinning ? phi_span / double(std::max(1u, scan.Nphi)) : ((scan.Nphi > 1) ? phi_span / double(scan.Nphi - 1) : 0.0);
    double raster_step = 0.0;
    for (double step: {dtheta, dphi}) {
        if (step > 0.0 && (raster_step == 0.0 || step < raster_step)) {
            raster_step = step;
        }
    }
    if (raster_step == 0.0) {
        raster_step = 4.0e-3; // no raster to speak of (a single pulse direction per column): a 1 mrad tolerance
    }
    return 0.25 * raster_step;
}

double LiDARcloud::pulseCollinearityTolerance(uint scanID, double nearest_return_range) const {
    // A beam leaving the instrument pulse_emission_offset_tolerance from the origin makes its returns point apart, seen
    // from the origin, by up to about that offset over the nearest return's range. atan2 keeps a return at the origin finite.
    return std::max(pulseCollinearityTolerance(scanID), std::atan2(pulse_emission_offset_tolerance, std::max(nearest_return_range, 0.0)));
}

void LiDARcloud::beginPulseSpread(uint scanID, double timestamp, const helios::vec3 &first_return, PulseDirectionSpread &pulse) const {
    // Every return of the group was fired (if it is one pulse) from the same place at the same time.
    const ScanMetadata &scan = scans.at(scanID);
    pulse.emission_origin = getScanOrigin(scanID);
    if (scan.isMoving) {
        helios::vec3 pos;
        helios::vec4 quat;
        scan.poseAt(timestamp, pos, quat);
        pulse.emission_origin = pos + quat_rotate(quat, scan.lever_arm);
    }
    pulse.reference = first_return - pulse.emission_origin;
    pulse.nearest_range = double(pulse.reference.magnitude());
    pulse.reference.normalize();
    pulse.spread = 0.0;
    pulse.members = 1;
}

void LiDARcloud::addToPulseSpread(const helios::vec3 &next_return, PulseDirectionSpread &pulse) {
    helios::vec3 direction = next_return - pulse.emission_origin;
    pulse.nearest_range = std::min(pulse.nearest_range, double(direction.magnitude()));
    direction.normalize();
    pulse.spread = std::max(pulse.spread, std::atan2(double(cross(pulse.reference, direction).magnitude()), double(pulse.reference * direction)));
    pulse.members++;
}

double LiDARcloud::sharedTimestampSpread(uint scanID, double timestamp, const std::vector<helios::vec3> &scan_xyz, const uint *members, size_t member_count, double &nearest_range) const {
    nearest_range = 0.0;
    if (member_count < 2) {
        return 0.0;
    }
    PulseDirectionSpread pulse;
    beginPulseSpread(scanID, timestamp, scan_xyz[members[0]], pulse);
    for (size_t i = 1; i < member_count; i++) {
        addToPulseSpread(scan_xyz[members[i]], pulse);
    }
    nearest_range = pulse.nearest_range;
    return pulse.spread;
}

std::string LiDARcloud::roundedTimestampRemedy(uint scanID) const {
    return roundedTimestampRemedy(scanID, getHitDataColumnIndex("target_index") >= 0);
}

std::string LiDARcloud::roundedTimestampRemedy(uint scanID, bool has_target_index) const {
    if (scans.at(scanID).isMoving) {
        return " A moving scan's misses are placed from the platform pose at their pulse's time, and its beams are grouped by it, so it cannot be processed without per-pulse timestamps: re-export them at full (64-bit) precision.";
    }
    std::string remedy = " The exact fix is to re-export the scan with its GPS time at full (64-bit) precision and the scanner's original return numbers. To process this data as it is, call deleteHitData(\"timestamp\")";
    if (has_target_index) {
        remedy += " and deleteHitData(\"target_index\")";
    }
    remedy += " and gap-fill again: gapfillMisses() then places the misses by each return's direction on the scan's declared raster, and calculateLeafArea() inverts each return as its own pulse.";
    if (has_target_index) {
        remedy += " target_index must be removed too: with each return its own beam, the other returns of its pulse would otherwise be counted a second time as returns removed from it.";
    }
    return remedy;
}

namespace {

    //! Largest ratio of an edge's length to the angle between its two beams, over a triangle's three edges
    /** Returns of one surface are about as far apart as their beams; an edge that joins two surfaces is much longer
        than that. \p L0, \p L1 and \p L2 are the lengths of edges 0-1, 0-2 and 1-2. */
    float maxSeparationRatio(float L0, float L1, float L2, const helios::SphericalCoord &raydir0, const helios::SphericalCoord &raydir1, const helios::SphericalCoord &raydir2) {
        float ang01 = sqrt(pow(raydir0.zenith - raydir1.zenith, 2) + pow(raydir0.azimuth - raydir1.azimuth, 2));
        float ang02 = sqrt(pow(raydir0.zenith - raydir2.zenith, 2) + pow(raydir0.azimuth - raydir2.azimuth, 2));
        float ang12 = sqrt(pow(raydir1.zenith - raydir2.zenith, 2) + pow(raydir1.azimuth - raydir2.azimuth, 2));

        float ratio01 = L0 / (ang01 + 1e-6);
        float ratio02 = L1 / (ang02 + 1e-6);
        float ratio12 = L2 / (ang12 + 1e-6);
        return max(max(ratio01, ratio02), ratio12);
    }

    //! Refuse a filtered triangulation whose field or comparator is missing, or whose comparator is not one of the three
    /** A comparator the filter does not know used to leave every return in, as if no filter had been asked for. */
    void requireTriangulationFilter(const char *caller, const char *scalar_field, const char *comparator) {
        if (scalar_field == nullptr || comparator == nullptr) {
            helios_runtime_error("ERROR (LiDARcloud::" + std::string(caller) + "): the scalar field and the comparator of the filtered overload must not be null.");
        }
        if (strcmp(comparator, "<") != 0 && strcmp(comparator, ">") != 0 && strcmp(comparator, "=") != 0) {
            helios_runtime_error("ERROR (LiDARcloud::" + std::string(caller) + "): the comparator '" + std::string(comparator) + "' is not one of '<', '>' and '='. A return is left out of the triangulation when its '" + std::string(scalar_field) +
                                 "' is less than, greater than or equal to the threshold.");
        }
    }

    //! Whether a return is left out of a triangulation by the scalar-field filter of the filtered overloads
    bool excludedByScalarFilter(double value, float threshold, const char *comparator) {
        if (strcmp(comparator, "<") == 0) {
            return value < threshold;
        }
        if (strcmp(comparator, ">") == 0) {
            return value > threshold;
        }
        if (strcmp(comparator, "=") == 0) {
            return value == threshold;
        }
        return false;
    }

    //! Bytes a scan's Delaunay tessellation needs at its peak for each point it triangulates
    /** Measured as the heap in use while triangulating scans of 3 to 20 million points, synthetic and real: what is
        kept of each point, the tessellation's own arrays, and the copy of its triangles handed back. A real scan's
        uneven point density costs somewhat more than an even raster, and the value covers it. */
    const size_t TRIANGULATION_BYTES_PER_POINT = 190;

    //! Bytes still held for each point once the tessellation's arrays are released, while its triangles are filtered
    const size_t TRIANGULATION_BYTES_PER_POINT_AFTER = 48;

    //! Candidate triangles a tessellation forms for each point (twice the points, less the hull)
    const size_t TRIANGULATION_TRIANGLES_PER_POINT = 2;

} // namespace

// The returns of one scan that a triangulation pass works on, read where they are stored. The tessellation is of the
// returns' (zenith, azimuth) from the scan origin; everything else about a return -- its position, its beam direction,
// its voxel -- is looked up by its place in the gathered list.
struct LiDARcloud::StoredTriangulationPoints {
    const LiDARcloud *cloud = nullptr;
    std::vector<int> hit; //!< Index in the cloud of each gathered return

    helios::vec3 xyz(int i) const {
        return cloud->getHitXYZ(uint(hit.at(size_t(i))));
    }
    helios::SphericalCoord raydir(int i) const {
        return cloud->getHitRaydir(uint(hit.at(size_t(i))));
    }
    int gridcell(int i) const {
        return cloud->getHitGridCell(uint(hit.at(size_t(i))));
    }
    helios::RGBcolor color(int i) const {
        return cloud->hits.at(size_t(hit.at(size_t(i)))).color;
    }
    int id(int i) const {
        return hit.at(size_t(i));
    }
    //! How an error message names gathered point \p i
    std::string describe(int i) const {
        return "hit point " + std::to_string(id(i));
    }
    //! Drop the entries of the points de_duplicate() removed from \p pts
    void keepRemaining(const std::vector<Shx> &pts) {
        keepIndicesOfRemainingPoints(pts, hit);
    }
};

// The same, for returns read from a ScanReturnSource: only what the triangulation needs of each in-grid return is kept.
struct LiDARcloud::SourceTriangulationPoints {
    helios::vec3 origin; //!< Scan origin
    std::vector<helios::vec3> position; //!< Position of each gathered return, narrowed to float as a stored hit's is
    std::vector<int> cell; //!< Grid cell of each gathered return
    std::vector<int> ordinal; //!< Position of each gathered return in its scan's source

    helios::vec3 xyz(int i) const {
        return position.at(size_t(i));
    }
    helios::SphericalCoord raydir(int i) const {
        return cart2sphere(position.at(size_t(i)) - origin);
    }
    int gridcell(int i) const {
        return cell.at(size_t(i));
    }
    helios::RGBcolor color(int) const {
        return helios::RGB::red; // the color addHitPoints() gives a stored return
    }
    int id(int i) const {
        return ordinal.at(size_t(i));
    }
    //! How an error message names gathered point \p i
    std::string describe(int i) const {
        return "return " + std::to_string(id(i)) + " of the source";
    }
    void keepRemaining(const std::vector<Shx> &pts) {
        for (size_t i = 0; i < pts.size(); i++) {
            const size_t from = size_t(pts[i].id);
            position[i] = position[from];
            cell[i] = cell[from];
            ordinal[i] = ordinal[from];
        }
        position.resize(pts.size());
        cell.resize(pts.size());
        ordinal.resize(pts.size());
    }
};

// Where a triangulation run gets each scan's points from. A run asks three things of it: whether the data is
// multi-return, how many points a pass over a scan will triangulate (for the memory check, before anything is
// changed), and the points themselves. Pass 1 is the multi-return calibration pass; pass 2 builds the mesh.
struct LiDARcloud::StoredTriangulationScans {
    typedef StoredTriangulationPoints Points;

    LiDARcloud &cloud;
    const char *scalar_field; //!< Field of the filtered overload, or nullptr for the two-argument overload
    float threshold;
    const char *comparator;
    bool multi_return = false;

    static const bool from_sources = false;

    StoredTriangulationScans(LiDARcloud &cloud, const char *scalar_field, float threshold, const char *comparator) : cloud(cloud), scalar_field(scalar_field), threshold(threshold), comparator(comparator) {
        multi_return = cloud.isMultiReturnData();
    }

    //! Visit, in stored order, the returns of scan \p s that pass \p pass triangulates. \return False if cancelled.
    template<class Visit>
    bool forEachGathered(uint s, int pass, bool poll_cancel, bool warn, size_t &filtered_out, Visit visit) const {
        // Only this scan's STORED returns, through the per-scan index (a virtualized miss sits at LIDAR_MISS_DISTANCE,
        // outside every voxel, so it can never qualify). The label slots are resolved once here rather than by a
        // string lookup per hit, and the hit's fields are read directly.
        //
        // The two-argument overload keeps the first return of each pulse when the data is multi-return, in both
        // passes. The filtered overload applies its scalar-field comparison instead, and only when it builds the
        // mesh: its calibration pass works on every in-grid return.
        const bool first_returns_only = (scalar_field == nullptr) && multi_return;
        const bool use_scalar_filter = (scalar_field != nullptr) && pass == 2;
        cloud.ensureScanIndex();
        const size_t Nreal_s = cloud.scanRealHitCount(s);
        const int slot_field = use_scalar_filter ? cloud.getHitDataColumnIndex(scalar_field) : -1;
        const int slot_tindex = cloud.getHitDataColumnIndex("target_index");
        const int min_tindex = (first_returns_only && slot_tindex >= 0) ? cloud.scanTargetIndexBase(s) : 0;
        bool warned_unset_cell = false;
        filtered_out = 0;
        for (size_t local = 0; local < Nreal_s; local++) {

            // Coarse cancellation poll (~every 128k hits) so a huge single scan can be aborted before it even reaches
            // the Delaunay call.
            if (poll_cancel && (local & 0x1FFFF) == 0 && triangulationCancelled(cloud.cancel_flag)) {
                return false;
            }

            const uint r = cloud.scanRealHitIndex(s, local);
            const HitPoint &hit = cloud.hits[r];
            if (warn && hit.gridcell == -2 && !warned_unset_cell) {
                warned_unset_cell = true;
                std::cerr << "WARNING (LiDARcloud::triangulateHitPoints): hit grid cells for scan " << s << " were never set. Treating those points as outside the grid. Did you forget to call calculateHitGridCell[*] first?" << std::endl;
            }
            if (hit.gridcell < 0) {
                continue;
            }
            if (use_scalar_filter) {
                if (slot_field >= 0 && cloud.hit_data_columns[size_t(slot_field)].isPresent(r) && excludedByScalarFilter(cloud.hit_data_columns[size_t(slot_field)].get(r), threshold, comparator)) {
                    filtered_out++;
                    continue;
                }
            } else if (first_returns_only) {
                // target_index may count from 0 or 1; see scanTargetIndexBase
                if (slot_tindex >= 0 && cloud.hit_data_columns[size_t(slot_tindex)].isPresent(r) && cloud.hit_data_columns[size_t(slot_tindex)].get(r) != double(min_tindex)) {
                    continue;
                }
            }
            visit(r, hit);
        }
        return true;
    }

    size_t pointCount(uint s, int pass) const {
        size_t count = 0, filtered_out = 0;
        forEachGathered(s, pass, false, false, filtered_out, [&](uint, const HitPoint &) { count++; });
        return count;
    }

    bool gather(uint s, int pass, std::vector<Shx> &pts, Points &points) const {
        const helios::vec3 scan_origin = cloud.getScanOrigin(s);
        points.cloud = &cloud;
        size_t filtered_out = 0;
        const bool completed = forEachGathered(s, pass, pass == 2, pass == 2, filtered_out, [&](uint r, const HitPoint &hit) {
            // Project into the scan's (zenith, azimuth) grid from the scan origin.
            const helios::SphericalCoord direction = cart2sphere(hit.position - scan_origin);
            Shx pt;
            pt.id = int(pts.size());
            pt.r = direction.zenith;
            pt.c = direction.azimuth;
            pts.push_back(pt);
            points.hit.push_back(int(r));
        });
        if (completed && pass == 2 && cloud.printmessages && scalar_field != nullptr) {
            std::cout << "Scan " << s << " triangulation: " << pts.size() << " points used, " << filtered_out << " points filtered out";
            if (strlen(scalar_field) > 0) {
                std::cout << " (filter: " << scalar_field << " " << comparator << " " << threshold << ")";
            }
            std::cout << std::endl;
        }
        return completed;
    }
};

struct LiDARcloud::SourceTriangulationScans {
    typedef SourceTriangulationPoints Points;

    //! Where in a source's values each label the triangulation reads is found (-1 if the source does not supply it)
    struct LabelSlots {
        int target_index = -1, target_count = -1, timestamp = -1, is_miss = -1, field = -1;
    };
    //! What a scan's in-grid returns hold, counted before anything is triangulated
    struct Tally {
        size_t in_grid = 0;
        size_t target_index_zero = 0, target_index_one = 0, target_index_other = 0; //!< In-grid returns numbered 0, 1 and anything else
        size_t excluded_by_filter = 0; //!< In-grid returns the scalar-field filter leaves out
    };

    LiDARcloud &cloud;
    const std::vector<ScanReturnSource> &sources;
    const char *scalar_field;
    float threshold;
    const char *comparator;
    const char *caller;
    GridCellLocator locator;
    std::vector<LabelSlots> slots;
    std::vector<Tally> tally;
    std::vector<int> index_base; //!< Number each scan gives a pulse's first return
    bool multi_return = false;
    bool cancelled = false; //!< True if the cancellation flag was raised while the sources were first read

    static const bool from_sources = true;

    SourceTriangulationScans(LiDARcloud &cloud, const std::vector<ScanReturnSource> &sources, const char *scalar_field, float threshold, const char *comparator, const char *caller) :
        cloud(cloud), sources(sources), scalar_field(scalar_field), threshold(threshold), comparator(comparator), caller(caller) {

        const std::string prefix = "ERROR (LiDARcloud::" + std::string(caller) + "): ";
        const uint Nscans = cloud.getScanCount();
        slots.resize(Nscans);
        for (uint s = 0; s < Nscans; s++) {
            const ScanReturnSource &source = sources.at(s);
            if (source.count > 0 && !source.read) {
                helios_runtime_error(prefix + "the source of scan " + std::to_string(s) + " has no read function.");
            }
            if (source.count > size_t(std::numeric_limits<int>::max())) {
                helios_runtime_error(prefix + "the source of scan " + std::to_string(s) + " holds " + std::to_string(source.count) + " returns, more than the " + std::to_string(std::numeric_limits<int>::max()) + " a triangulated scan can have.");
            }
            for (size_t k = 0; k < source.labels.size(); k++) {
                const std::string &label = source.labels[k];
                if (label == "origin_x" || label == "origin_y" || label == "origin_z") {
                    helios_runtime_error(prefix + "the source of scan " + std::to_string(s) + " lists '" + label +
                                         "'. A per-return origin belongs to a moving-platform scan, which has no fixed theta-phi scan grid to triangulate; every return of a triangulated scan is taken to come from the scan origin. Remove the label.");
                }
                const bool is_read = label == "target_index" || label == "target_count" || label == "timestamp" || label == "is_miss" || (scalar_field != nullptr && label == scalar_field);
                if (!is_read) {
                    continue; // a label the triangulation does not read
                }
                if (std::find(source.labels.begin(), source.labels.begin() + std::ptrdiff_t(k), label) != source.labels.begin() + std::ptrdiff_t(k)) {
                    helios_runtime_error(prefix + "the label '" + label + "' is listed more than once in the source of scan " + std::to_string(s) + ".");
                }
                if (label == "target_index") {
                    slots[s].target_index = int(k);
                } else if (label == "target_count") {
                    slots[s].target_count = int(k);
                } else if (label == "timestamp") {
                    slots[s].timestamp = int(k);
                } else if (label == "is_miss") {
                    slots[s].is_miss = int(k);
                }
                if (scalar_field != nullptr && label == scalar_field) {
                    slots[s].field = int(k); // the filter's field may also be one of the labels above
                }
            }
        }

        // One read of every scan settles what the stored triangulation decides from the whole cloud: whether any pulse
        // has several returns, and whether each scan numbers a pulse's returns from 0 or from 1. The same read counts
        // the in-grid returns, so the memory each scan's tessellation needs is known before anything is changed.
        locator = cloud.buildGridCellLocator();
        tally.assign(Nscans, Tally());
        index_base.assign(Nscans, 1);
        for (uint s = 0; s < Nscans; s++) {
            const LabelSlots &slot = slots[s];
            const helios::vec3 scan_origin = cloud.getScanOrigin(s);
            if (slot.target_index < 0) {
                index_base[s] = 0;
            }
            const bool completed = forEachReturn(s, true, [&](size_t ordinal, const helios::vec3 &position, const double *values) {
                const double count = slot.target_count >= 0 ? values[slot.target_count] : std::numeric_limits<double>::quiet_NaN();
                const double index = slot.target_index >= 0 ? values[slot.target_index] : std::numeric_limits<double>::quiet_NaN();
                if (!multi_return && count > 1) {
                    // As isMultiReturnData() requires of a stored cloud.
                    if (slot.timestamp < 0 || std::isnan(values[slot.timestamp])) {
                        helios_runtime_error(prefix + "multi-return data detected (target_count > 1 at return " + std::to_string(ordinal) + " of scan " + std::to_string(s) + ") but its 'timestamp' is missing. Cannot group hits into beams.");
                    }
                    if (std::isnan(index)) {
                        helios_runtime_error(prefix + "multi-return data detected (target_count > 1 at return " + std::to_string(ordinal) + " of scan " + std::to_string(s) +
                                             ") but its 'target_index' is missing. Cannot filter first returns for triangulation.");
                    }
                    multi_return = true;
                }
                if (index == 0.0 && index_base[s] != 0) {
                    // A real return numbered 0 means the scan counts from 0. A miss's index is not a return number (see
                    // scanTargetIndexBase), and a miss is known by its flag or, without one, by its distance.
                    const double flag = slot.is_miss >= 0 ? values[slot.is_miss] : std::numeric_limits<double>::quiet_NaN();
                    const bool miss = !std::isnan(flag) ? flag != 0.0 : (position - scan_origin).magnitude() >= 0.98f * LIDAR_MISS_DISTANCE;
                    if (!miss) {
                        index_base[s] = 0;
                    }
                }
                if (locator.locate(position) < 0) {
                    return;
                }
                Tally &t = tally[s];
                t.in_grid++;
                if (index == 0.0) {
                    t.target_index_zero++;
                } else if (index == 1.0) {
                    t.target_index_one++;
                } else if (!std::isnan(index)) {
                    t.target_index_other++;
                }
                if (slot.field >= 0 && !std::isnan(values[slot.field]) && excludedByScalarFilter(values[slot.field], threshold, comparator)) {
                    t.excluded_by_filter++;
                }
            });
            if (!completed) {
                cancelled = true;
                return;
            }
        }
    }

    //! Read scan \p s from its source in blocks and visit every return in order. \return False if cancelled.
    template<class Visit>
    bool forEachReturn(uint s, bool poll_cancel, Visit visit) const {
        const ScanReturnSource &source = sources.at(s);
        const size_t K = source.labels.size();
        const double absent = std::numeric_limits<double>::quiet_NaN();
        std::vector<double> xyz, values;
        for (size_t first = 0; first < source.count; first += cloud.triangulation_block_size) {
            if (poll_cancel && triangulationCancelled(cloud.cancel_flag)) {
                return false;
            }
            const size_t n = std::min(cloud.triangulation_block_size, source.count - first);
            // Pre-filled with NaN, so a value the callback leaves unwritten reads as absent rather than as stale data.
            xyz.assign(3 * n, absent);
            values.assign(n * K, absent);
            source.read(first, n, xyz.data(), K > 0 ? values.data() : nullptr);
            for (size_t j = 0; j < n; j++) {
                // Narrowed to float exactly as a stored hit's position is.
                const helios::vec3 position = helios::make_vec3(float(xyz[3 * j]), float(xyz[3 * j + 1]), float(xyz[3 * j + 2]));
                visit(first + j, position, K > 0 ? &values[j * K] : nullptr);
            }
        }
        return true;
    }

    //! Whether pass \p pass triangulates an in-grid return of scan \p s with these values
    bool gathered(uint s, int pass, const double *values) const {
        const LabelSlots &slot = slots[s];
        if (scalar_field != nullptr) {
            return !(pass == 2 && slot.field >= 0 && !std::isnan(values[slot.field]) && excludedByScalarFilter(values[slot.field], threshold, comparator));
        }
        if (multi_return && slot.target_index >= 0) {
            const double index = values[slot.target_index];
            return std::isnan(index) || index == double(index_base[s]);
        }
        return true;
    }

    size_t pointCount(uint s, int pass) const {
        const Tally &t = tally[s];
        if (scalar_field != nullptr) {
            return pass == 2 ? t.in_grid - t.excluded_by_filter : t.in_grid;
        }
        if (multi_return && slots[s].target_index >= 0) {
            return t.in_grid - t.target_index_other - (index_base[s] == 0 ? t.target_index_one : t.target_index_zero);
        }
        return t.in_grid;
    }

    bool gather(uint s, int pass, std::vector<Shx> &pts, Points &points) const {
        const helios::vec3 scan_origin = cloud.getScanOrigin(s);
        const size_t expected = pointCount(s, pass);
        points.origin = scan_origin;
        pts.reserve(expected);
        points.position.reserve(expected);
        points.cell.reserve(expected);
        points.ordinal.reserve(expected);
        const bool completed = forEachReturn(s, true, [&](size_t ordinal, const helios::vec3 &position, const double *values) {
            const int cell = locator.locate(position);
            if (cell < 0 || !gathered(s, pass, values)) {
                return;
            }
            const helios::SphericalCoord direction = cart2sphere(position - scan_origin);
            Shx pt;
            pt.id = int(pts.size());
            pt.r = direction.zenith;
            pt.c = direction.azimuth;
            pts.push_back(pt);
            points.position.push_back(position);
            points.cell.push_back(cell);
            points.ordinal.push_back(int(ordinal));
        });
        if (completed && pts.size() != expected) {
            helios_runtime_error("ERROR (LiDARcloud::" + std::string(caller) + "): the returns of scan " + std::to_string(s) + " were not the same on every read of its source: " + std::to_string(expected) +
                                 " of them were to be triangulated on the first read and " + std::to_string(pts.size()) + " on a later one. The source must give the same returns each time a range is asked for.");
        }
        if (completed && pass == 2 && cloud.printmessages && scalar_field != nullptr) {
            std::cout << "Scan " << s << " triangulation: " << pts.size() << " points used, " << tally[s].excluded_by_filter << " points filtered out";
            if (strlen(scalar_field) > 0) {
                std::cout << " (filter: " << scalar_field << " " << comparator << " " << threshold << ")";
            }
            std::cout << std::endl;
        }
        return completed;
    }
};

bool LiDARcloud::shiftAzimuthsOffSeam(std::vector<Shx> &pts) {
    if (!azimuthsSpanSeam(pts.size(), [&pts](size_t i) { return pts[i].c; })) {
        return false;
    }
    for (size_t r = 0; r < pts.size(); r++) {
        pts[r].c += M_PI;
        if (pts[r].c > 2.f * M_PI) {
            pts[r].c -= 2.f * M_PI;
        }
    }
    return true;
}

bool LiDARcloud::azimuthsSpanSeam(size_t count, const std::function<float(size_t)> &azimuth_of) {
    // Counted in integers: a single-precision count stops at 2^24, which a large scan's returns exceed.
    size_t first_quarter = 0, last_quarter = 0;
    for (size_t r = 0; r < count; r++) {
        const float azimuth = azimuth_of(r);
        if (azimuth < 0.5 * M_PI) {
            first_quarter++;
        } else if (azimuth > 1.5 * M_PI) {
            last_quarter++;
        }
    }
    const float h[2] = {float(first_quarter) / float(count), float(last_quarter) / float(count)};
    return h[0] + h[1] > 0.4;
}

int LiDARcloud::tessellateScan(uint s, std::vector<Shx> &pts, std::vector<Triad> &triads, const char *caller) {
    // CDT uses robust geometric predicates, so the s_hull-era rotate-and-retry recovery is no longer needed: a failure
    // is deterministic. It is raised as an error, since a scan left out of the mesh without one gives a G(theta) that
    // looks like any other.
    try {
        return triangulate_CDT(pts, triads);
    } catch (const std::bad_alloc &) {
        throw; // reported by the run as a whole (see triangulateScans)
    } catch (const std::exception &e) {
        helios_runtime_error("ERROR (LiDARcloud::" + std::string(caller) + "): the Delaunay tessellation of scan " + std::to_string(s) + " failed: " + e.what() + ". No triangulation was kept.");
    }
    return 0;
}

template<class Points>
void LiDARcloud::requireTriangulableDirections(uint s, const std::vector<Shx> &pts, const Points &points, const char *caller) const {
    // A return at the scan origin, or whose position is not a number, has no (zenith, azimuth): it cannot be ordered
    // or tessellated with the rest, and used to take its whole scan out of the mesh.
    for (size_t i = 0; i < pts.size(); i++) {
        if (!std::isfinite(pts[i].r) || !std::isfinite(pts[i].c)) {
            const helios::vec3 scan_origin = getScanOrigin(s);
            helios_runtime_error("ERROR (LiDARcloud::" + std::string(caller) + "): " + points.describe(int(i)) + " of scan " + std::to_string(s) + " has no direction from the scanner: it lies at the scan origin (" + std::to_string(scan_origin.x) +
                                 ", " + std::to_string(scan_origin.y) + ", " + std::to_string(scan_origin.z) + ") or its position is not a number. Such a return cannot be triangulated; remove it from the scan.");
        }
    }
}

void LiDARcloud::addTriangleToGthetaSums(const Triangulation &tri) {
    // What computeGtheta() forms from a retained mesh, one triangle at a time and in the same (scan, triangle) order.
    const int cell = tri.gridcell;
    if (cell < 0 || cell >= int(gtheta_stream_num.size())) {
        return;
    }
    helios::vec3 v0 = tri.vertex1 - tri.vertex0;
    helios::vec3 v1 = tri.vertex2 - tri.vertex0;
    helios::vec3 v2 = tri.vertex2 - tri.vertex1;
    float L0 = v0.magnitude();
    float L1 = v1.magnitude();
    float L2 = v2.magnitude();
    float S = 0.5f * (L0 + L1 + L2);
    float area = sqrt(S * (S - L0) * (S - L1) * (S - L2));
    helios::vec3 normal = cross(v0, v1);
    normal.normalize();
    helios::vec3 raydir = tri.vertex0 - getScanOrigin(tri.scanID);
    raydir.normalize();
    float theta = fabs(acos_safe(raydir.z));
    if (std::isfinite(area) && area > 0.f) {
        float normal_dot_ray = fabs(normal * raydir);
        gtheta_stream_num.at(cell) += normal_dot_ray * area * fabs(sin(theta));
        gtheta_stream_den.at(cell) += fabs(sin(theta)) * area;
        gtheta_stream_count.at(cell) += 1;
    }
}

template<class Points>
void LiDARcloud::collectSeparationRatios(uint s, std::vector<Shx> &pts, Points &points, float Lmax, std::vector<float> &ratios, const char *caller) {

    // The calibration pass for multi-return data: the separation ratio of every candidate triangle of one scan that the
    // edge-length filter would keep. Unlike the pass that builds the mesh, it does not snap the coordinates.
    requireTriangulableDirections(s, pts, points, caller);
    shiftAzimuthsOffSeam(pts);

    std::vector<int> dupes;
    if (de_duplicate(pts, dupes) > 0) {
        points.keepRemaining(pts);
    }
    std::vector<int>().swap(dupes);

    std::vector<Triad> triads;
    if (tessellateScan(s, pts, triads, caller) != 1) { // releases pts
        return; // fewer than three points: nothing to triangulate
    }

    for (size_t t = 0; t < triads.size(); t++) {
        const int i0 = triads[t].a, i1 = triads[t].b, i2 = triads[t].c;

        helios::vec3 v0 = points.xyz(i0);
        helios::vec3 v1 = points.xyz(i1);
        helios::vec3 v2 = points.xyz(i2);

        float L0 = (v0 - v1).magnitude();
        float L1 = (v0 - v2).magnitude();
        float L2 = (v1 - v2).magnitude();

        // Skip triangles that fail edge length filter
        if (L0 > Lmax || L1 > Lmax || L2 > Lmax) {
            continue;
        }

        ratios.push_back(maxSeparationRatio(L0, L1, L2, points.raydir(i0), points.raydir(i1), points.raydir(i2)));
    }
}

template<class Points>
bool LiDARcloud::triangulateGatheredScan(uint s, std::vector<Shx> &pts, Points &points, float Lmax, float max_aspect_ratio, bool use_adaptive_threshold, float adaptive_sep_threshold, bool sums_only, int &Ntriangles, const char *caller) {

    // One scan of the pass that builds the mesh: wrap handling, coordinate snapping, de-duplication, the Delaunay call
    // and the edge-length/aspect/separation filtering. Returns false only on cancellation.

    if (pts.size() == 0) {
        if (printmessages) {
            std::cout << "Scan " << s << " contains no triangles. Skipping this scan..." << std::endl;
        }
        return true;
    }

    requireTriangulableDirections(s, pts, points, caller);

    if (shiftAzimuthsOffSeam(pts) && printmessages) {
        std::cout << "Shifting scan " << s << std::endl;
    }

    // Snap coordinates to fixed precision for cross-platform consistency.
    // Even with CDT's robust predicates (which make the triangulation
    // deterministic for identical input), the upstream cart2sphere
    // coordinates can differ at the ULP level across architectures
    // (ARM64 vs x86_64); snapping collapses those so de_duplicate and the
    // tessellation stay platform-independent.
    const float COORD_SNAP_PRECISION = 1e-6f;
    for (auto &pt: pts) {
        pt.r = std::round(pt.r / COORD_SNAP_PRECISION) * COORD_SNAP_PRECISION;
        pt.c = std::round(pt.c / COORD_SNAP_PRECISION) * COORD_SNAP_PRECISION;
    }

    std::vector<int> dupes;
    if (de_duplicate(pts, dupes) > 0) {
        points.keepRemaining(pts);
    }
    // dupes is dead once de_duplicate returns; release it before the (uninterruptible) Delaunay call.
    std::vector<int>().swap(dupes);

    std::vector<Triad> triads;

    if (printmessages) {
        std::cout << "starting triangulation for scan " << s << "..." << std::endl;
    }

    // Cancellation poll immediately before the (uninterruptible) Delaunay call: if the caller
    // already requested an abort, skip this scan's CDT work entirely and return empty.
    if (triangulationCancelled(cancel_flag)) {
        clearTriangulation();
        return false;
    }

    // The call releases pts once it has copied the coordinates: the loop below reads the points through `points`.
    // A tessellation that fails raises an error; what comes back as "no success" is a scan with fewer than three points.
    int success = tessellateScan(s, pts, triads, caller);

    // Cancellation poll immediately after CDT: bail before building the output mesh so a run
    // cancelled during the (one-scan-bounded) tessellation still aborts promptly.
    if (triangulationCancelled(cancel_flag)) {
        clearTriangulation();
        return false;
    }

    if (success != 1) {
        if (printmessages) {
            std::cout << "Scan " << s << " has fewer than three points to triangulate. Skipping this scan." << std::endl;
        }
        return true;
    } else if (printmessages) {
        std::cout << "finished triangulation" << std::endl;
    }

    triangulation_candidate_count += triads.size();

    // A run that keeps only the per-cell sums adds each kept triangle to them as it is formed. The scan's triangles
    // are held only when something will take them: the retained mesh, or a sink.
    const bool streamed = sums_only || bool(triangulation_sink);
    const bool hold_triangles = !sums_only || bool(triangulation_sink);
    std::vector<Triangulation> scan_triangles;
    if (hold_triangles) {
        scan_triangles.reserve(triads.size());
    }

    for (size_t t = 0; t < triads.size(); t++) {

        // Coarse cancellation poll inside the triad-build loop (~every 128k triangles).
        if ((t & 0x1FFFF) == 0 && triangulationCancelled(cancel_flag)) {
            clearTriangulation();
            return false;
        }

        const int i0 = triads.at(t).a;
        const int i1 = triads.at(t).b;
        const int i2 = triads.at(t).c;

        helios::vec3 vertex0 = points.xyz(i0);
        helios::vec3 vertex1 = points.xyz(i1);
        helios::vec3 vertex2 = points.xyz(i2);

        helios::vec3 v;
        v = vertex0 - vertex1;
        float L0 = v.magnitude();
        v = vertex0 - vertex2;
        float L1 = v.magnitude();
        v = vertex1 - vertex2;
        float L2 = v.magnitude();

        float aspect_ratio = max(max(L0, L1), L2) / min(min(L0, L1), L2);

        // Apply filtering. Attribute each dropped triangle to ONE primary
        // reason in priority order (Lmax, then aspect/separation) so the
        // diagnostic counts reconcile: candidates == kept + dropped_lmax +
        // dropped_aspect + dropped_degenerate.
        bool dropped_lmax = (L0 > Lmax || L1 > Lmax || L2 > Lmax);
        bool dropped_aspect = false;

        if (use_adaptive_threshold) {
            // Multi-return: use BOTH separation ratio filter AND aspect ratio filter
            float max_sep_ratio = maxSeparationRatio(L0, L1, L2, points.raydir(i0), points.raydir(i1), points.raydir(i2));

            dropped_aspect = (max_sep_ratio > adaptive_sep_threshold) || (aspect_ratio > max_aspect_ratio);
        } else {
            // Single-return: use aspect ratio filter
            dropped_aspect = (aspect_ratio > max_aspect_ratio);
        }

        if (dropped_lmax) {
            triangulation_dropped_lmax++;
            continue;
        }
        if (dropped_aspect) {
            triangulation_dropped_aspect++;
            continue;
        }

        // A triangle belongs to the voxel of its first vertex.
        int gridcell = points.gridcell(i0);

        const RGBcolor color0 = points.color(i0), color1 = points.color(i1), color2 = points.color(i2);
        RGBcolor color = make_RGBcolor(0, 0, 0);
        color.r = (color0.r + color1.r + color2.r) / 3.f;
        color.g = (color0.g + color1.g + color2.g) / 3.f;
        color.b = (color0.b + color1.b + color2.b) / 3.f;

        Triangulation tri(s, vertex0, vertex1, vertex2, points.id(i0), points.id(i1), points.id(i2), color, gridcell);

        if (tri.area != tri.area) {
            triangulation_dropped_degenerate++;
            continue;
        }

        if (streamed) {
            // Keep what the leaf-area inversion needs of the mesh: the per-cell G(theta) sums, formed per triangle
            // exactly as computeGtheta() forms them and in the same (scan, triangle) order.
            addTriangleToGthetaSums(tri);
        }
        if (hold_triangles) {
            scan_triangles.push_back(tri);
        }

        Ntriangles++;
    }

    if (streamed) {
        triangles_streamed = true;
        if (triangulation_sink) {
            triangulation_sink(s, scan_triangles);
        }
    } else {
        triangles.insert(triangles.end(), scan_triangles.begin(), scan_triangles.end());
    }

    return true;
}

size_t LiDARcloud::estimateTriangulationMemory(size_t point_count, bool triangles_held) const {
    // Two peaks, of which the larger counts: the tessellation itself, and then, with its arrays released, the scan's
    // candidate triangles being filtered -- into a vector with room for all of them when the triangles are held.
    const size_t tessellation = point_count * TRIANGULATION_BYTES_PER_POINT;
    size_t filtering = point_count * TRIANGULATION_BYTES_PER_POINT_AFTER;
    if (triangles_held) {
        filtering += point_count * TRIANGULATION_TRIANGLES_PER_POINT * sizeof(Triangulation);
    }
    return std::max(tessellation, filtering);
}

size_t LiDARcloud::defaultMaxTriangulationMemory() {
    // Four fifths of the machine's memory: the rest is left to the operating system and to whatever else is running.
    return size_t(0.8 * double(lidarPhysicalMemoryBytes()));
}

void LiDARcloud::setMaxTriangulationMemory(size_t max_bytes) {
    max_triangulation_memory = max_bytes;
}

size_t LiDARcloud::getMaxTriangulationMemory() const {
    return max_triangulation_memory;
}

template<class Scans>
void LiDARcloud::triangulateScans(Scans &source, float Lmax, float max_aspect_ratio, const char *caller) {

    const uint Nscans = getScanCount();

    // Multi-return data gets a calibration pass first, which sets the separation-ratio threshold of the pass that
    // builds the mesh.
    const bool use_adaptive_threshold = source.multi_return;

    // A run that keeps only the per-cell sums never holds a scan's triangles unless a sink is there to take them.
    const bool sums_only = Scans::from_sources;
    const bool triangles_held = !sums_only || bool(triangulation_sink);
    const bool mesh_retained = !sums_only && !triangulation_sink;

    // Refuse a run whose tessellation would not fit in memory, before anything is changed: the previous triangulation,
    // if there is one, is left as it was. An allocation that large does not fail cleanly on most systems; the process
    // is swapped out or killed instead.
    // The points each pass will triangulate in each scan, counted before anything is changed.
    std::vector<size_t> mesh_points(Nscans, 0), calibration_points(Nscans, 0);
    size_t ratio_count = 0; // room for the calibration pass's separation ratios, pooled over every scan
    for (uint s = 0; s < Nscans; s++) {
        mesh_points[s] = source.pointCount(s, 2);
        if (use_adaptive_threshold) {
            calibration_points[s] = source.pointCount(s, 1);
            ratio_count += calibration_points[s] * TRIANGULATION_TRIANGLES_PER_POINT;
        }
    }

    if (max_triangulation_memory > 0) {
        const size_t megabyte = 1024 * 1024;
        const size_t stored_bytes = estimateHitPointMemory(hits.size());
        const size_t ratio_bytes = ratio_count * sizeof(float);
        size_t retained_bytes = 0; // the mesh kept from the scans so far, this one included
        for (uint s = 0; s < Nscans; s++) {
            if (mesh_retained) {
                retained_bytes += mesh_points[s] * TRIANGULATION_TRIANGLES_PER_POINT * sizeof(Triangulation);
            }
            const size_t calibration_bytes = use_adaptive_threshold ? ratio_bytes + estimateTriangulationMemory(calibration_points[s], false) : 0;
            const size_t mesh_bytes = retained_bytes + estimateTriangulationMemory(mesh_points[s], triangles_held);
            const size_t needed = stored_bytes + std::max(calibration_bytes, mesh_bytes);
            if (needed > max_triangulation_memory) {
                helios_runtime_error(
                        "ERROR (LiDARcloud::" + std::string(caller) + "): triangulating scan " + std::to_string(s) + " (" + std::to_string(std::max(mesh_points[s], calibration_points[s])) + " returns inside the grid) would need about " +
                        std::to_string(needed / megabyte) + " MB, of which " + std::to_string(stored_bytes / megabyte) + " MB is the stored hit points, more than the limit of " + std::to_string(max_triangulation_memory / megabyte) +
                        " MB. The triangulation the point cloud already held, if any, was left as it was. Triangulate fewer returns (a smaller grid, or a filter), free memory held elsewhere, or, if the machine has the memory, raise the limit with setMaxTriangulationMemory(); 0 removes it.");
            }
        }
    }

    int Ntriangles = 0;

    // Reset triangulation diagnostics for this run (see getTriangulation* getters), and start from an empty mesh
    // (a run no longer appends to the triangles of a previous call).
    triangulation_candidate_count = 0;
    triangulation_dropped_lmax = 0;
    triangulation_dropped_aspect = 0;
    triangulation_dropped_degenerate = 0;
    clearTriangulation();
    // From here the previous triangulation is gone, and until this run finishes there is none: a run that is
    // cancelled or fails part-way must not leave the cloud passing for triangulated.
    triangulationcomputed = false;
    if (sums_only || triangulation_sink) {
        gtheta_stream_num.assign(getGridCellCount(), 0.f);
        gtheta_stream_den.assign(getGridCellCount(), 0.f);
        gtheta_stream_count.assign(getGridCellCount(), 0);
    }
    if (sums_only) {
        triangles_streamed = true;
        triangles_from_sources = true;
    }

    float adaptive_sep_threshold = 0.0f;

    try {

        if (use_adaptive_threshold) {
            if (printmessages) {
                std::cout << "Multi-return data detected - calculating adaptive separation ratio threshold..." << std::endl;
            }

            // First pass: collect separation ratios from all potential triangles. A tessellation forms fewer than two
            // triangles per point, so this is room for all of them and the vector never has to grow.
            std::vector<float> all_separation_ratios;
            all_separation_ratios.reserve(ratio_count);

            for (uint s = 0; s < Nscans; s++) {
                std::vector<Shx> pts_pass1;
                typename Scans::Points points_pass1;
                if (!source.gather(s, 1, pts_pass1, points_pass1)) {
                    clearTriangulation();
                    return;
                }
                if (pts_pass1.size() == 0) {
                    continue;
                }
                collectSeparationRatios(s, pts_pass1, points_pass1, Lmax, all_separation_ratios, caller);
            }

            // Calculate 25th percentile and set adaptive threshold
            if (!all_separation_ratios.empty()) {
                std::sort(all_separation_ratios.begin(), all_separation_ratios.end());
                size_t idx_25 = all_separation_ratios.size() / 4;
                float percentile_25 = all_separation_ratios[idx_25];
                adaptive_sep_threshold = 8.5f * percentile_25;

                if (printmessages) {
                    std::cout << "  25th percentile separation ratio: " << percentile_25 << std::endl;
                    std::cout << "  Adaptive threshold: " << adaptive_sep_threshold << std::endl;
                }
            }
        }

        // Second pass: perform triangulation with adaptive filtering.
        for (uint s = 0; s < Nscans; s++) {

            // Cancellation checkpoint between scans: a cancelled run discards any mesh built so far and
            // returns empty, with triangulationcomputed false, rather than starting the next scan.
            if (triangulationCancelled(cancel_flag)) {
                clearTriangulation();
                return;
            }

            std::vector<Shx> pts;
            typename Scans::Points points;
            if (!source.gather(s, 2, pts, points)) {
                clearTriangulation();
                return; // cancelled while gathering
            }
            if (!triangulateGatheredScan(s, pts, points, Lmax, max_aspect_ratio, use_adaptive_threshold, adaptive_sep_threshold, sums_only, Ntriangles, caller)) {
                return; // cancelled mid-scan (mesh already cleared)
            }
        }

    } catch (const std::bad_alloc &) {
        // The estimate above can fall short, and so can the machine. A triangulation that ran out of memory part-way
        // leaves nothing behind for the leaf-area inversion to pick up by mistake.
        clearTriangulation();
        helios_runtime_error("ERROR (LiDARcloud::" + std::string(caller) + "): the triangulation ran out of memory. No triangulation was kept. Triangulate fewer returns (a smaller grid, or a filter) or free memory held elsewhere.");
    } catch (...) {
        // Any other failure part-way (a source that changed between reads, an error raised by the sink) likewise leaves
        // no partial triangulation behind.
        clearTriangulation();
        throw;
    }

    triangulationcomputed = true;

    if (printmessages) {
        cout << "\r                                           ";
        cout << "\rTriangulating...formed " << Ntriangles << " total triangles." << endl;
    }
}

void LiDARcloud::triangulateStoredHitPoints(float Lmax, float max_aspect_ratio, const char *scalar_field, float threshold, const char *comparator) {

    // Triangulation projects hits into the scan's (zenith, azimuth) grid space from a single origin. A moving-platform
    // scan has no fixed theta-phi grid (each pulse fires from a different pose), so the projection is meaningless and
    // would produce garbage triangles. Fail fast. For leaf-area inversion of a moving scan use the calculateLeafArea
    // overload that takes a supplied G(theta), which does not require triangulation.
    if (anyScanMoving()) {
        helios_runtime_error("ERROR (LiDARcloud::triangulateHitPoints): triangulation is not supported for moving-platform scans (see addScanMoving), which have no fixed theta-phi scan grid to triangulate. For leaf-area inversion of a "
                             "moving scan, call the calculateLeafArea overload that takes a G(theta) argument (it does not require triangulation).");
    }

    if (getScanCount() == 0) {
        if (printmessages) {
            cout << "WARNING (triangulateHitPoints): No scans have been added to the point cloud.  Skipping triangulation..." << endl;
        }
        return;
    } else if (getHitCount() == 0) {
        if (printmessages) {
            cout << "WARNING (triangulateHitPoints): No hit points have been added to the point cloud.  Skipping triangulation..." << endl;
        }
        return;
    }

    if (!hitgridcellcomputed) {
        calculateHitGridCell();
    }

    StoredTriangulationScans stored(*this, scalar_field, threshold, comparator);
    triangulateScans(stored, Lmax, max_aspect_ratio, "triangulateHitPoints");
}

void LiDARcloud::triangulateHitPoints(float Lmax, float max_aspect_ratio) {
    // The two-argument overload keeps the first return of each pulse when the data is multi-return.
    triangulateStoredHitPoints(Lmax, max_aspect_ratio, nullptr, 0.f, nullptr);
}

void LiDARcloud::triangulateHitPoints(float Lmax, float max_aspect_ratio, const char *scalar_field, float threshold, const char *comparator) {
    requireTriangulationFilter("triangulateHitPoints", scalar_field, comparator);
    triangulateStoredHitPoints(Lmax, max_aspect_ratio, scalar_field, threshold, comparator);
}

void LiDARcloud::triangulateSourceReturns(const std::vector<ScanReturnSource> &sources, float Lmax, float max_aspect_ratio, const char *scalar_field, float threshold, const char *comparator) {

    const char *caller = "triangulateHitPointsStreamed";
    const std::string prefix = "ERROR (LiDARcloud::triangulateHitPointsStreamed): ";

    if (anyScanMoving()) {
        helios_runtime_error(prefix + "triangulation is not supported for moving-platform scans (see addScanMoving), which have no fixed theta-phi scan grid to triangulate. For leaf-area inversion of a moving scan, give beginLeafArea() "
                                      "a G(theta) argument (it does not require triangulation).");
    }
    if (leafarea_session.active) {
        helios_runtime_error(prefix + "a chunked leaf-area inversion is in progress. Triangulate before beginLeafArea().");
    }
    if (sources.size() != getScanCount()) {
        helios_runtime_error(prefix + std::to_string(sources.size()) + " sources were given for " + std::to_string(getScanCount()) + " scans. Give one source per scan, in scan order; a scan with no returns takes a source whose count is 0.");
    }
    if (getScanCount() == 0) {
        helios_runtime_error(prefix + "no scans have been added to the point cloud.");
    }
    if (getGridCellCount() == 0) {
        helios_runtime_error(prefix + "the point cloud has no grid. The triangulation is of the returns inside the grid and gives each voxel its G(theta), so the grid must be added first (see addGrid).");
    }
    if (!hits.empty()) {
        helios_runtime_error(prefix + "the point cloud has " + std::to_string(hits.size()) + " hit points stored. Returns are triangulated either from the cloud, with triangulateHitPoints(), or from sources, not from both.");
    }

    SourceTriangulationScans from_sources(*this, sources, scalar_field, threshold, comparator, caller);
    if (from_sources.cancelled) {
        // Cancelled while the sources were first read. As for any cancelled run, no triangulation is left.
        clearTriangulation();
        triangulationcomputed = false;
        return;
    }
    triangulateScans(from_sources, Lmax, max_aspect_ratio, caller);
}

void LiDARcloud::triangulateHitPointsStreamed(const std::vector<ScanReturnSource> &sources, float Lmax, float max_aspect_ratio) {
    triangulateSourceReturns(sources, Lmax, max_aspect_ratio, nullptr, 0.f, nullptr);
}

void LiDARcloud::triangulateHitPointsStreamed(const std::vector<ScanReturnSource> &sources, float Lmax, float max_aspect_ratio, const char *scalar_field, float threshold, const char *comparator) {
    requireTriangulationFilter("triangulateHitPointsStreamed", scalar_field, comparator);
    triangulateSourceReturns(sources, Lmax, max_aspect_ratio, scalar_field, threshold, comparator);
}

int LiDARcloud::getContainingGridCell(const helios::vec3 &p) const {

    // Mirrors the per-cell containment test in calculateHitGridCell(): the original ray-from-origin
    // slab test reduces to a point-in-AABB containment test, applied in each cell's local frame
    // (inverse-rotated about the cell anchor when the cell is rotated). Kept here as a self-contained
    // helper using the bounds-checked getters; calculateHitGridCell() caches cell geometry in flat
    // arrays for its OpenMP hot loop, but the external-triangle path is far smaller and does not need
    // that, so the two stay logically identical without sharing the cached buffers.
    const uint Ncells = getGridCellCount();
    for (uint c = 0; c < Ncells; c++) {

        helios::vec3 center = getCellCenterUnrotated(c);
        helios::vec3 size = getCellSize(c);
        helios::vec3 lo = center - size * 0.5f;
        helios::vec3 hi = center + size * 0.5f;

        helios::vec3 q = p;
        float rotation = getCellRotationRadians(c);
        if (fabs(rotation) > 1e-6f) {
            helios::vec3 anchor = getCellGlobalAnchor(c);
            q = rotatePointAboutLine(p - anchor, helios::make_vec3(0, 0, 0), helios::make_vec3(0, 0, 1), -rotation) + anchor;
        }

        if (q.x >= lo.x && q.x <= hi.x && q.y >= lo.y && q.y <= hi.y && q.z >= lo.z && q.z <= hi.z) {
            return static_cast<int>(c);
        }
    }
    return -1;
}

void LiDARcloud::setExternalTriangulation(const std::vector<helios::vec3> &triangle_vertices, const std::vector<int> &scanIDs) {

    if (triangle_vertices.size() % 3 != 0) {
        helios_runtime_error("ERROR (LiDARcloud::setExternalTriangulation): triangle_vertices size (" + std::to_string(triangle_vertices.size()) + ") must be a multiple of 3 (three vertices per triangle).");
    }

    const size_t Ntri = triangle_vertices.size() / 3;

    if (scanIDs.size() != Ntri) {
        helios_runtime_error("ERROR (LiDARcloud::setExternalTriangulation): scanIDs size (" + std::to_string(scanIDs.size()) + ") must equal the triangle count (" + std::to_string(Ntri) +
                             "). Each triangle requires a source scan for the G(theta) ray direction.");
    }

    if (getGridCellCount() == 0) {
        helios_runtime_error("ERROR (LiDARcloud::setExternalTriangulation): a grid must be defined (see addGrid()) before supplying an external triangulation, so each triangle can be assigned to a grid cell.");
    }

    const uint Nscans = getScanCount();
    for (size_t t = 0; t < Ntri; t++) {
        if (scanIDs.at(t) < 0 || static_cast<uint>(scanIDs.at(t)) >= Nscans) {
            helios_runtime_error("ERROR (LiDARcloud::setExternalTriangulation): triangle " + std::to_string(t) + " has scanID " + std::to_string(scanIDs.at(t)) + ", which is not a valid scan index in [0, " + std::to_string(Nscans) +
                                 "). Per-scan provenance is required; a merged mesh with no scan association is not a valid input.");
        }
    }

    // Discard any previous triangulation and reset diagnostics for this run (see getTriangulation*).
    clearTriangulation();
    triangulation_candidate_count = Ntri;
    triangulation_dropped_lmax = 0;
    triangulation_dropped_aspect = 0;
    triangulation_dropped_degenerate = 0;

    for (size_t t = 0; t < Ntri; t++) {

        const helios::vec3 &v0 = triangle_vertices.at(3 * t + 0);
        const helios::vec3 &v1 = triangle_vertices.at(3 * t + 1);
        const helios::vec3 &v2 = triangle_vertices.at(3 * t + 2);

        // Assign by centroid containment so the triangle lands in the same cell its bulk occupies.
        helios::vec3 centroid = (v0 + v1 + v2) / 3.f;
        int gridcell = getContainingGridCell(centroid);

        // ID0/ID1/ID2 are hit-point indices for the internal path; unused by G(theta), so -1 here.
        Triangulation tri(scanIDs.at(t), v0, v1, v2, -1, -1, -1, helios::RGB::green, gridcell);

        // Drop degenerate triangles (collinear/zero-extent vertices give NaN area via Heron's formula),
        // matching triangulateHitPoints().
        if (tri.area != tri.area || tri.area <= 0.f) {
            triangulation_dropped_degenerate++;
            continue;
        }

        triangles.push_back(tri);
    }

    triangulationcomputed = true;

    if (printmessages) {
        std::cout << "Set external triangulation: " << triangles.size() << " triangles (" << triangulation_dropped_degenerate << " degenerate dropped)." << std::endl;
    }
}


void LiDARcloud::addTrianglesToContext(Context *context) const {

    requireRetainedTriangles("addTrianglesToContext");

    if (scans.size() == 0) {
        if (printmessages) {
            std::cout << "WARNING (addTrianglesToContext): There are no scans in the point cloud, and thus there are no triangles to add...skipping." << std::endl;
        }
        return;
    }

    for (std::size_t i = 0; i < getTriangleCount(); i++) {

        Triangulation tri = getTriangle(i);

        context->addTriangle(tri.vertex0, tri.vertex1, tri.vertex2, tri.color);
    }
}

uint LiDARcloud::getGridCellCount(void) const {
    return grid_cells.size();
}

void LiDARcloud::addGridCell(const vec3 &center, const vec3 &size, float rotation) {
    addGridCell(center, center, size, size, rotation, make_int3(1, 1, 1), make_int3(1, 1, 1));
}

void LiDARcloud::addGridCell(const vec3 &center, const vec3 &global_anchor, const vec3 &size, const vec3 &global_size, float rotation, const int3 &global_ijk, const int3 &global_count) {

    GridCell newcell(center, global_anchor, size, global_size, rotation, global_ijk, global_count);

    grid_cells.push_back(newcell);
}

helios::vec3 LiDARcloud::getCellCenter(uint index) const {

    if (index >= getGridCellCount()) {
        helios_runtime_error("ERROR (LiDARcloud::getCellCenter): grid cell index out of range.  Requested center of cell #" + std::to_string(index) + " but there are only " + std::to_string(getGridCellCount()) + " cells in the grid.");
    }

    const GridCell &cell = grid_cells.at(index);
    if (fabsf(cell.azimuthal_rotation) <= 1e-6f) {
        return cell.center; // un-rotated fast path
    }
    // Return the TRUE world-space center: rotate the un-rotated lattice center about the grid anchor
    // by the cell's azimuthal rotation (about +z). The struct stores the un-rotated center as a
    // load-bearing internal convention (see getCellCenterUnrotated()); the rotation is applied here so
    // that the public coordinate matches the rotated world frame used by every other exposed coordinate.
    return rotatePointAboutLine(cell.center, cell.global_anchor, make_vec3(0, 0, 1), cell.azimuthal_rotation);
}

helios::vec3 LiDARcloud::getCellGlobalAnchor(uint index) const {

    if (index >= getGridCellCount()) {
        helios_runtime_error("ERROR (LiDARcloud::getCellGlobalAnchor): grid cell index out of range.  Requested anchor of cell #" + std::to_string(index) + " but there are only " + std::to_string(getGridCellCount()) + " cells in the grid.");
    }

    return grid_cells.at(index).global_anchor;
}

helios::vec3 LiDARcloud::getCellSize(uint index) const {

    if (index >= getGridCellCount()) {
        helios_runtime_error("ERROR (LiDARcloud::getCellSize): grid cell index out of range.  Requested size of cell #" + std::to_string(index) + " but there are only " + std::to_string(getGridCellCount()) + " cells in the grid.");
    }

    return grid_cells.at(index).size;
}

float LiDARcloud::getCellRotation(uint index) const {

    if (index >= getGridCellCount()) {
        helios_runtime_error("ERROR (LiDARcloud::getCellRotation): grid cell index out of range.  Requested rotation of cell #" + std::to_string(index) + " but there are only " + std::to_string(getGridCellCount()) + " cells in the grid.");
    }

    // Public API convention: angles are returned in degrees (matching the degrees expected by addGrid()).
    // The value is stored internally in radians; internal radian consumers use getCellRotationRadians().
    return rad2deg(grid_cells.at(index).azimuthal_rotation);
}

std::vector<float> LiDARcloud::calculateSyntheticGtheta(helios::Context *context) {

    size_t Nprims = context->getPrimitiveCount();

    uint Nscans = getScanCount();

    uint Ncells = getGridCellCount();

    std::vector<float> Gtheta;
    Gtheta.resize(Ncells, 0.f);

    std::vector<float> area_sum;
    area_sum.resize(Ncells, 0.f);
    std::vector<uint> cell_tri_count;
    cell_tri_count.resize(Ncells, 0);

    std::vector<uint> UUIDs = context->getAllUUIDs();
    for (int p = 0; p < UUIDs.size(); p++) {

        uint UUID = UUIDs.at(p);

        if (context->doesPrimitiveDataExist(UUID, "gridCell")) {

            uint gridCell;
            context->getPrimitiveData(UUID, "gridCell", gridCell);

            std::vector<vec3> vertices = context->getPrimitiveVertices(UUID);
            float area = context->getPrimitiveArea(UUID);
            vec3 normal = context->getPrimitiveNormal(UUID);

            for (int s = 0; s < Nscans; s++) {
                vec3 origin = getScanOrigin(s);
                vec3 raydir = vertices.front() - origin;
                raydir.normalize();

                if (area == area) { // in rare cases you can get area=NaN

                    Gtheta.at(gridCell) += fabs(normal * raydir) * area;

                    area_sum.at(gridCell) += area;
                    cell_tri_count.at(gridCell) += 1;
                }
            }
        }
    }

    // G is the area-weighted mean of the projection |n . r| over the primitives (and scans) of each cell
    for (uint v = 0; v < Ncells; v++) {
        if (cell_tri_count[v] > 0 && area_sum[v] > 0.f) {
            Gtheta[v] /= area_sum[v];
        }
    }

    // Give each primitive the value of the cell it is in
    for (uint UUID: UUIDs) {
        if (context->doesPrimitiveDataExist(UUID, "gridCell")) {
            uint gridCell;
            context->getPrimitiveData(UUID, "gridCell", gridCell);
            context->setPrimitiveData(UUID, "synthetic_Gtheta", Gtheta.at(gridCell));
        }
    }

    return Gtheta;
}

void LiDARcloud::setCellLeafArea(float area, uint index) {

    if (index > getGridCellCount()) {
        helios_runtime_error("ERROR (LiDARcloud::setCellLeafArea): grid cell index out of range.");
    }

    grid_cells.at(index).leaf_area = area;
}

float LiDARcloud::getCellLeafArea(uint index) const {

    if (index >= getGridCellCount()) {
        helios_runtime_error("ERROR (LiDARcloud::getCellLeafArea): grid cell index out of range. Requested leaf area of cell #" + std::to_string(index) + " but there are only " + std::to_string(getGridCellCount()) + " cells in the grid.");
    }

    return grid_cells.at(index).leaf_area;
}

float LiDARcloud::getCellLeafAreaDensity(uint index) const {

    if (index >= getGridCellCount()) {
        helios_runtime_error("ERROR (LiDARcloud::getCellLeafAreaDensity): grid cell index out of range. Requested leaf area density of cell #" + std::to_string(index) + " but there are only " + std::to_string(getGridCellCount()) +
                             " cells in the grid.");
    }

    helios::vec3 gridsize = grid_cells.at(index).size;
    return grid_cells.at(index).leaf_area / (gridsize.x * gridsize.y * gridsize.z);
}

void LiDARcloud::setCellGtheta(float Gtheta, uint index) {

    if (index > getGridCellCount()) {
        helios_runtime_error("ERROR (LiDARcloud::setCellGtheta): grid cell index out of range.");
    }

    grid_cells.at(index).Gtheta = Gtheta;
}

float LiDARcloud::getCellGtheta(uint index) const {

    if (index >= getGridCellCount()) {
        helios_runtime_error("ERROR (LiDARcloud::getCellGtheta): grid cell index out of range. Requested leaf area of cell #" + std::to_string(index) + " but there are only " + std::to_string(getGridCellCount()) + " cells in the grid.");
    }

    return grid_cells.at(index).Gtheta;
}

int LiDARcloud::getCellBeamCount(uint index) const {

    if (index >= getGridCellCount()) {
        helios_runtime_error("ERROR (LiDARcloud::getCellBeamCount): grid cell index out of range. Requested beam count of cell #" + std::to_string(index) + " but there are only " + std::to_string(getGridCellCount()) + " cells in the grid.");
    }

    return grid_cells.at(index).beam_count;
}

float LiDARcloud::getCellRelativeDensityIndex(uint index) const {

    if (index >= getGridCellCount()) {
        helios_runtime_error("ERROR (LiDARcloud::getCellRelativeDensityIndex): grid cell index out of range. Requested RDI of cell #" + std::to_string(index) + " but there are only " + std::to_string(getGridCellCount()) + " cells in the grid.");
    }

    return grid_cells.at(index).I_rdi;
}

float LiDARcloud::getCellMeanPathLength(uint index) const {

    if (index >= getGridCellCount()) {
        helios_runtime_error("ERROR (LiDARcloud::getCellMeanPathLength): grid cell index out of range. Requested mean path length of cell #" + std::to_string(index) + " but there are only " + std::to_string(getGridCellCount()) +
                             " cells in the grid.");
    }

    return grid_cells.at(index).zbar_e;
}

float LiDARcloud::getCellLADVariance(uint index) const {

    if (index >= getGridCellCount()) {
        helios_runtime_error("ERROR (LiDARcloud::getCellLADVariance): grid cell index out of range. Requested LAD variance of cell #" + std::to_string(index) + " but there are only " + std::to_string(getGridCellCount()) + " cells in the grid.");
    }

    return grid_cells.at(index).LAD_variance;
}

bool LiDARcloud::getCellLeafAreaConfidenceInterval(uint index, float confidence_level, float &lower, float &upper) const {

    if (index >= getGridCellCount()) {
        helios_runtime_error("ERROR (LiDARcloud::getCellLeafAreaConfidenceInterval): grid cell index out of range. Requested cell #" + std::to_string(index) + " but there are only " + std::to_string(getGridCellCount()) + " cells in the grid.");
    }
    if (confidence_level <= 0.f || confidence_level >= 1.f) {
        helios_runtime_error("ERROR (LiDARcloud::getCellLeafAreaConfidenceInterval): confidence_level must be strictly between 0 and 1.");
    }

    const GridCell &cell = grid_cells.at(index);
    if (cell.LAD_variance < 0.f || cell.beam_count <= 0) {
        return false; // variance undefined for this voxel
    }

    const float volume = cell.size.x * cell.size.y * cell.size.z;
    const float a = (volume > 0.f) ? cell.leaf_area / volume : 0.f; // LAD point estimate
    const float L = a * cell.Gtheta * cell.zbar_e; // voxel optical depth
    if (!ciValidPimont(L, cell.L1_element, cell.beam_count, confidence_level)) {
        return false; // outside the trustworthy regime -> refuse to emit an interval
    }

    // Two-sided z-multiplier for the requested confidence level.
    const double z = normalQuantile(1.0 - (1.0 - (double) confidence_level) / 2.0);
    const float lad_se = std::sqrt(cell.LAD_variance); // standard error of LAD [1/m]
    const float half_width = (float) z * volume * lad_se; // converted to leaf-area scale [m^2]
    lower = cell.leaf_area - half_width;
    if (lower < 0.f) {
        lower = 0.f; // leaf area is non-negative
    }
    upper = cell.leaf_area + half_width;
    return true;
}

bool LiDARcloud::getGroupLADConfidenceInterval(const std::vector<uint> &indices, float confidence_level, float &mean_lad, float &lower, float &upper) const {

    if (confidence_level <= 0.f || confidence_level >= 1.f) {
        helios_runtime_error("ERROR (LiDARcloud::getGroupLADConfidenceInterval): confidence_level must be strictly between 0 and 1.");
    }

    // Aggregate over the valid voxels in the group (Pimont et al. 2018, Eq. 39): the CI on the mean
    // LAD assumes voxel independence and uses the sum of the per-voxel LAD variances. Voxels outside
    // the Table-3 validity envelope (or with undefined variance) are skipped.
    double sum_lad = 0.0;
    double sum_variance = 0.0;
    uint n_valid = 0;
    for (uint index: indices) {
        if (index >= getGridCellCount()) {
            helios_runtime_error("ERROR (LiDARcloud::getGroupLADConfidenceInterval): grid cell index out of range. Requested cell #" + std::to_string(index) + " but there are only " + std::to_string(getGridCellCount()) + " cells in the grid.");
        }
        const GridCell &cell = grid_cells.at(index);
        if (cell.LAD_variance < 0.f || cell.beam_count <= 0) {
            continue;
        }
        const float volume = cell.size.x * cell.size.y * cell.size.z;
        const float a = (volume > 0.f) ? cell.leaf_area / volume : 0.f;
        const float L = a * cell.Gtheta * cell.zbar_e;
        if (!ciValidPimont(L, cell.L1_element, cell.beam_count, confidence_level)) {
            continue;
        }
        sum_lad += a;
        sum_variance += cell.LAD_variance;
        n_valid++;
    }

    if (n_valid == 0) {
        return false;
    }

    mean_lad = (float) (sum_lad / (double) n_valid);
    const double z = normalQuantile(1.0 - (1.0 - (double) confidence_level) / 2.0);
    const float half_width = (float) (z * std::sqrt(sum_variance) / (double) n_valid);
    lower = mean_lad - half_width;
    if (lower < 0.f) {
        lower = 0.f;
    }
    upper = mean_lad + half_width;
    return true;
}

void LiDARcloud::leafReconstructionFloodfill() {

    size_t group_count = 0;
    int current_group = 0;

    vector<vector<int>> nodes;
    nodes.resize(getHitCount());

    size_t Ntri = 0;
    for (size_t t = 0; t < getTriangleCount(); t++) {

        Triangulation tri = getTriangle(t);

        if (tri.gridcell >= 0) {

            nodes.at(tri.ID0).push_back(t);
            nodes.at(tri.ID1).push_back(t);
            nodes.at(tri.ID2).push_back(t);

            Ntri++;
        }
    }

    std::vector<int> fill_flag;
    fill_flag.resize(Ntri);
    for (size_t t = 0; t < Ntri; t++) {
        fill_flag.at(t) = -1;
    }

    for (size_t t = 0; t < Ntri; t++) { // looping through all triangles

        if (fill_flag.at(t) < 0) {

            floodfill(t, triangles, fill_flag, nodes, current_group, 0, 1e3);

            current_group++;
        }
    }

    for (size_t t = 0; t < Ntri; t++) { // looping through all triangles

        if (fill_flag.at(t) >= 0) {
            int fill_group = fill_flag.at(t);

            if (fill_group >= reconstructed_triangles.size()) {
                reconstructed_triangles.resize(fill_group + 1);
            }

            reconstructed_triangles.at(fill_group).push_back(triangles.at(t));
        }
    }
}

void LiDARcloud::floodfill(size_t t, std::vector<Triangulation> &cloud_triangles, std::vector<int> &fill_flag, std::vector<std::vector<int>> &nodes, int tag, int depth, int maxdepth) {

    Triangulation tri = cloud_triangles.at(t);

    int verts[3] = {tri.ID0, tri.ID1, tri.ID2};

    std::vector<int> connection_list;

    for (int i = 0; i < 3; i++) {
        std::vector<int> connected_tris = nodes.at(verts[i]);
        connection_list.insert(connection_list.begin(), connected_tris.begin(), connected_tris.end());
    }

    std::sort(connection_list.begin(), connection_list.end());

    int count = 0;
    for (int tt = 1; tt < connection_list.size(); tt++) {
        if (connection_list.at(tt - 1) != connection_list.at(tt)) {

            if (count >= 2) {

                int index = connection_list.at(tt - 1);

                if (fill_flag.at(index) == -1 && index != t) {

                    fill_flag.at(index) = tag;

                    if (depth < maxdepth) {
                        floodfill(index, cloud_triangles, fill_flag, nodes, tag, depth + 1, maxdepth);
                    }
                }
            }

            count = 1;
        } else {
            count++;
        }
    }
}

void LiDARcloud::leafReconstructionAlphaMask(float minimum_leaf_group_area, float maximum_leaf_group_area, float leaf_aspect_ratio, const char *mask_file) {
    reconstructLeavesAlphaMask(minimum_leaf_group_area, maximum_leaf_group_area, leaf_aspect_ratio, std::nullopt, mask_file);
}

void LiDARcloud::leafReconstructionAlphaMask(float minimum_leaf_group_area, float maximum_leaf_group_area, float leaf_aspect_ratio, float leaf_length_constant, const char *mask_file) {
    if (!(leaf_length_constant > 0.f)) {
        helios_runtime_error("ERROR (LiDARcloud::leafReconstructionAlphaMask): The constant leaf length must be positive, but " + std::to_string(leaf_length_constant) +
                             " was given. Call the version of this function without a leaf length to have the size of the leaves estimated from the scan.");
    }
    reconstructLeavesAlphaMask(minimum_leaf_group_area, maximum_leaf_group_area, leaf_aspect_ratio, leaf_length_constant, mask_file);
}

void LiDARcloud::reconstructLeavesAlphaMask(float minimum_leaf_group_area, float maximum_leaf_group_area, float leaf_aspect_ratio, std::optional<float> leaf_length, const char *mask_file) {

    if (printmessages) {
        cout << "Performing alphamask leaf reconstruction..." << flush;
    }

    if (triangles.size() == 0) {
        std::cout << "failed." << std::endl;
        helios_runtime_error("ERROR (LiDARcloud::leafReconstructionAlphamask): There are no triangulated points.  Either the triangulation failed or 'triangulateHitPoints()' was not called.");
    }

    std::string file = mask_file;
    if (file.substr(file.find_last_of(".") + 1) != "png") {
        std::cout << "failed." << std::endl;
        helios_runtime_error("ERROR (LiDARcloud::leafReconstructionAlphaMask): Mask data file " + std::string(mask_file) + " must be PNG image format.");
    }
    std::vector<std::vector<bool>> maskdata = readPNGAlpha(mask_file);
    if (maskdata.size() == 0) {
        std::cout << "failed." << std::endl;
        helios_runtime_error("ERROR (LiDARcloud::leafReconstructionAlphaMask): Could not load mask file " + std::string(mask_file) + ". It contains no data.");
    }
    int ix = maskdata.front().size();
    int jy = maskdata.size();
    int2 masksize = make_int2(ix, jy);
    uint Atotal = 0;
    uint Asolid = 0;
    for (uint j = 0; j < masksize.y; j++) {
        for (uint i = 0; i < masksize.x; i++) {
            Atotal++;
            if (maskdata.at(j).at(i)) {
                Asolid++;
            }
        }
    }

    float solidfraction = float(Asolid) / float(Atotal);

    float total_area = 0.f;

    std::vector<std::vector<float>> group_areas;
    group_areas.resize(getGridCellCount());

    // This reconstruction replaces an earlier one
    reconstructed_triangles.clear();
    reconstructed_alphamasks_center.clear();
    reconstructed_alphamasks_size.clear();
    reconstructed_alphamasks_rotation.clear();
    reconstructed_alphamasks_gridcell.clear();
    reconstructed_alphamasks_direct_flag.clear();

    reconstructed_alphamasks_maskfile = mask_file;

    leafReconstructionFloodfill();

    // Filter out small groups by an area threshold

    uint group_count = reconstructed_triangles.size();

    float group_area_max = 0;

    std::vector<bool> group_filter_flag;
    group_filter_flag.resize(reconstructed_triangles.size());

    for (int group = group_count - 1; group >= 0; group--) {

        float garea = 0.f;

        for (size_t t = 0; t < reconstructed_triangles.at(group).size(); t++) {

            float triangle_area = reconstructed_triangles.at(group).at(t).area;

            garea += triangle_area;
        }

        if (garea < minimum_leaf_group_area || garea > maximum_leaf_group_area) {
            group_filter_flag.at(group) = false;
            // reconstructed_triangles.erase( reconstructed_triangles.begin()+group );
        } else {
            group_filter_flag.at(group) = true;
            int cell = reconstructed_triangles.at(group).front().gridcell;
            group_areas.at(cell).push_back(garea);
        }
    }

    // Square root of the solid area of a leaf in each grid cell
    vector<float> Lavg;
    Lavg.resize(getGridCellCount(), 0.f);

    int Navg = 20;

    for (int v = 0; v < getGridCellCount(); v++) {

        if (leaf_length) {
            Lavg.at(v) = *leaf_length * sqrtf(solidfraction / leaf_aspect_ratio);
            continue;
        }

        std::sort(group_areas.at(v).begin(), group_areas.at(v).end());
        // std::partial_sort( group_areas.at(v).begin(), group_areas.at(v).begin()+Navg,group_areas.at(v).end(), std::greater<float>() );

        if (group_areas.at(v).size() > Navg) {
            for (int i = group_areas.at(v).size() - 1; i >= group_areas.at(v).size() - Navg; i--) {
                Lavg.at(v) += sqrtf(group_areas.at(v).at(i)) / float(Navg);
            }
        } else if (group_areas.at(v).size() == 0) {
            Lavg.at(v) = 0.05; // NOTE: hard-coded
        } else {
            for (int i = 0; i < group_areas.at(v).size(); i++) {
                Lavg.at(v) += sqrtf(group_areas.at(v).at(i)) / float(group_areas.at(v).size());
            }
        }

        if (printmessages) {
            std::cout << "Average leaf length for volume #" << v << " : " << Lavg.at(v) << endl;
        }
    }

    // Form alphamasks

    for (int group = 0; group < reconstructed_triangles.size(); group++) {

        if (!group_filter_flag.at(group)) {
            continue;
        }

        int cell = reconstructed_triangles.at(group).front().gridcell;

        helios::vec3 position = make_vec3(0, 0, 0);
        for (int t = 0; t < reconstructed_triangles.at(group).size(); t++) {
            position = position + reconstructed_triangles.at(group).at(t).vertex0 / float(reconstructed_triangles.at(group).size());
        }

        // See the note at leafGroup above: round(randu()*(N-1)) under-weights both end indices.
        int gind = randu(0, int(reconstructed_triangles.at(group).size()) - 1);

        reconstructed_alphamasks_center.push_back(position);
        float l = Lavg.at(reconstructed_triangles.at(group).front().gridcell) * sqrt(leaf_aspect_ratio / solidfraction);
        float w = l / leaf_aspect_ratio;
        reconstructed_alphamasks_size.push_back(helios::make_vec2(w, l));
        helios::vec3 normal = cross(reconstructed_triangles.at(group).at(gind).vertex1 - reconstructed_triangles.at(group).at(gind).vertex0, reconstructed_triangles.at(group).at(gind).vertex2 - reconstructed_triangles.at(group).at(gind).vertex0);
        reconstructed_alphamasks_rotation.push_back(make_SphericalCoord(cart2sphere(normal).zenith, cart2sphere(normal).azimuth));
        reconstructed_alphamasks_gridcell.push_back(reconstructed_triangles.at(group).front().gridcell);
        reconstructed_alphamasks_direct_flag.push_back(1);
    }

    if (printmessages) {
        cout << "done." << endl;
        cout << "Directly reconstructed " << reconstructed_alphamasks_center.size() << " leaf groups." << endl;
    }

    backfillLeavesAlphaMask(Lavg, leaf_aspect_ratio, solidfraction, group_filter_flag);

    // Keep the triangle groups that passed the area thresholds
    size_t groups_kept = 0;
    for (size_t group = 0; group < reconstructed_triangles.size(); group++) {
        if (group_filter_flag.at(group)) {
            if (groups_kept != group) {
                reconstructed_triangles.at(groups_kept) = std::move(reconstructed_triangles.at(group));
            }
            groups_kept++;
        }
    }
    reconstructed_triangles.resize(groups_kept);
}


void LiDARcloud::backfillLeavesAlphaMask(const vector<float> &leaf_size, float leaf_aspect_ratio, float solidfraction, const vector<bool> &group_filter_flag) {

    if (printmessages) {
        cout << "Backfilling leaves..." << endl;
    }

    unsigned seed = std::chrono::system_clock::now().time_since_epoch().count();
    std::minstd_rand0 generator;
    generator.seed(seed);
    helios::normal_distribution<float> randn;

    uint Ngroups = reconstructed_triangles.size();

    uint Ncells = getGridCellCount();

    std::vector<std::vector<uint>> group_gridcell;
    group_gridcell.resize(Ncells);

    // Calculate the current alphamask leaf area for each grid cell
    std::vector<float> leaf_area_current;
    leaf_area_current.resize(Ncells);

    int cell;
    int count = 0;
    for (uint g = 0; g < Ngroups; g++) {
        if (group_filter_flag.at(g)) {
            if (reconstructed_triangles.at(g).size() > 0) {
                cell = reconstructed_triangles.at(g).front().gridcell;
                // The size of a leaf is the square root of its solid area: what its mask leaves out has already been allowed for
                leaf_area_current.at(cell) += leaf_size.at(cell) * leaf_size.at(cell);
                group_gridcell.at(cell).push_back(count);
            }
            count++;
        }
    }

    // Number of whole leaves that make up an area. The part of a leaf left over is rounded up or down at random, in proportion to its size, so that the leaf area of the cells is right on average however few
    // leaves each of them holds.
    auto leafCountForArea = [](float area, float area_of_leaf) {
        const float count = area / area_of_leaf;
        const float whole_leaves = std::floor(count);
        return size_t(whole_leaves) + ((randu() < count - whole_leaves) ? 1 : 0);
    };

    std::vector<uint> deleted_groups;
    int backfill_count = 0;

    helios::WarningAggregator backfill_warnings;
    backfill_warnings.setEnabled(printmessages);

    // Get the total theoretical leaf area for each grid cell based on LiDAR scan
    for (uint v = 0; v < Ncells; v++) {

        float leaf_area_total = getCellLeafArea(v);

        if (leaf_area_total == 0 || reconstructed_alphamasks_size.size() == 0) { // no leaves in gridcell
            backfill_warnings.addWarning("volume_no_measured_leaf_area", "skipping volume #" + std::to_string(v) + " because it has no measured leaf area.");
            continue;
        } else if (getTriangleCount() == 0) {
            backfill_warnings.addWarning("volume_no_triangles", "skipping volume #" + std::to_string(v) + " because it has no triangles.");
            continue;
        } else if (leaf_area_current.at(v) == 0) { // no directly reconstructed leaves in gridcell

            std::vector<SphericalCoord> tri_rots;

            size_t Ntri = 0;
            for (size_t t = 0; t < getTriangleCount(); t++) {
                Triangulation tri = getTriangle(t);
                if (tri.gridcell == v) {
                    helios::vec3 normal = cross(tri.vertex1 - tri.vertex0, tri.vertex2 - tri.vertex0);
                    tri_rots.push_back(make_SphericalCoord(cart2sphere(normal).zenith, cart2sphere(normal).azimuth));
                }
            }

            if (tri_rots.empty()) {
                backfill_warnings.addWarning("volume_no_triangles", "skipping volume #" + std::to_string(v) + " because it has no triangles.");
                continue;
            }

            const vec2 size_of_leaf = reconstructed_alphamasks_size.front();
            const size_t leaves_to_add = leafCountForArea(leaf_area_total, size_of_leaf.x * size_of_leaf.y * solidfraction);
            for (size_t leaf = 0; leaf < leaves_to_add; leaf++) {

                int randi = randu(0, int(tri_rots.size()) - 1); // unbiased over all indices

                helios::vec3 cellsize = getCellSize(v);
                helios::vec3 position = getCellCenterUnrotated(v) + helios::make_vec3((randu() - 0.5) * cellsize.x, (randu() - 0.5) * cellsize.y, (randu() - 0.5) * cellsize.z);
                position = rotatePointAboutLine(position, getCellGlobalAnchor(v), make_vec3(0, 0, 1), getCellRotationRadians(v));

                reconstructed_alphamasks_center.push_back(position);
                reconstructed_alphamasks_size.push_back(size_of_leaf);
                reconstructed_alphamasks_rotation.push_back(tri_rots.at(randi));
                reconstructed_alphamasks_gridcell.push_back(v);
                reconstructed_alphamasks_direct_flag.push_back(0);

                backfill_count++;
            }


        } else if (leaf_area_current.at(v) > leaf_area_total) { // too much leaf area in gridcell

            // Each leaf can be deleted only once, so it is taken off the list it is drawn from
            std::vector<uint> remaining_groups = group_gridcell.at(v);
            const size_t leaves_to_delete = std::min(remaining_groups.size(), leafCountForArea(leaf_area_current.at(v) - leaf_area_total, leaf_size.at(v) * leaf_size.at(v)));
            for (size_t leaf = 0; leaf < leaves_to_delete; leaf++) {
                const int randi = randu(0, int(remaining_groups.size()) - 1); // unbiased over all indices
                deleted_groups.push_back(remaining_groups.at(randi));
                remaining_groups.at(randi) = remaining_groups.back();
                remaining_groups.pop_back();
            }

        } else { // not enough leaf area in gridcell

            const size_t leaves_to_add = leafCountForArea(leaf_area_total - leaf_area_current.at(v), leaf_size.at(v) * leaf_size.at(v));
            for (size_t leaf = 0; leaf < leaves_to_add; leaf++) {

                int randi = randu(0, int(group_gridcell.at(v).size()) - 1); // unbiased over all indices

                uint group_index = group_gridcell.at(v).at(randi);

                // Gaussian shift about the group along the axes of the cell. The group is where the scan found it, so only the shift turns with the grid.
                helios::vec3 cellsize = getCellSize(v);
                helios::vec3 shift = helios::make_vec3(0.25 * randn(generator) * cellsize.x, 0.25 * randn(generator) * cellsize.y, 0.25 * randn(generator) * cellsize.z);
                shift = rotatePointAboutLine(shift, nullorigin, make_vec3(0, 0, 1), getCellRotationRadians(v));

                if (reconstructed_alphamasks_gridcell.at(group_index) != v) {
                    helios_runtime_error("ERROR (LiDARcloud::leafReconstructionAlphaMask): Leaf group " + std::to_string(group_index) + " selected to fill in volume #" + std::to_string(v) + " belongs to volume #" +
                                         std::to_string(reconstructed_alphamasks_gridcell.at(group_index)) + ". This is a bug in the LiDAR plug-in.");
                }

                reconstructed_alphamasks_center.push_back(reconstructed_alphamasks_center.at(group_index) + shift);
                reconstructed_alphamasks_size.push_back(reconstructed_alphamasks_size.at(group_index));
                reconstructed_alphamasks_rotation.push_back(reconstructed_alphamasks_rotation.at(group_index));
                reconstructed_alphamasks_gridcell.push_back(v);
                reconstructed_alphamasks_direct_flag.push_back(0);

                backfill_count++;
            }
        }
    }

    if (printmessages) {
        cout << "Backfilled " << backfill_count << " total leaf groups." << endl;
        cout << "Deleted " << deleted_groups.size() << " total leaf groups." << endl;
    }

    // Deleted from the last to the first, so that the leaf moved from the end into the place of a deleted one is never itself due to be deleted
    std::sort(deleted_groups.begin(), deleted_groups.end(), std::greater<uint>());
    for (uint group_index: deleted_groups) {
        // use swap-and-pop method
        std::swap(reconstructed_alphamasks_center.at(group_index), reconstructed_alphamasks_center.back());
        reconstructed_alphamasks_center.pop_back();
        std::swap(reconstructed_alphamasks_size.at(group_index), reconstructed_alphamasks_size.back());
        reconstructed_alphamasks_size.pop_back();
        std::swap(reconstructed_alphamasks_rotation.at(group_index), reconstructed_alphamasks_rotation.back());
        reconstructed_alphamasks_rotation.pop_back();
        std::swap(reconstructed_alphamasks_gridcell.at(group_index), reconstructed_alphamasks_gridcell.back());
        reconstructed_alphamasks_gridcell.pop_back();
        std::swap(reconstructed_alphamasks_direct_flag.at(group_index), reconstructed_alphamasks_direct_flag.back());
        reconstructed_alphamasks_direct_flag.pop_back();
    }

    backfill_warnings.report(std::cerr);

    if (printmessages) {
        cout << "done." << endl;
    }
}

void LiDARcloud::calculateLeafAngleCDF(uint Nbins, std::vector<std::vector<float>> &CDF_theta, std::vector<std::vector<float>> &CDF_phi) {

    uint Ncells = getGridCellCount();

    std::vector<std::vector<float>> PDF_theta, PDF_phi;
    CDF_theta.resize(Ncells);
    PDF_theta.resize(Ncells);
    CDF_phi.resize(Ncells);
    PDF_phi.resize(Ncells);
    for (uint v = 0; v < Ncells; v++) {
        CDF_theta.at(v).resize(Nbins, 0.f);
        PDF_theta.at(v).resize(Nbins, 0.f);
        CDF_phi.at(v).resize(Nbins, 0.f);
        PDF_phi.at(v).resize(Nbins, 0.f);
    }
    float db_theta = 0.5 * M_PI / Nbins;
    float db_phi = 2.f * M_PI / Nbins;

    // calculate PDF from triangulated hit points (not reconstructed triangles)
    for (size_t t = 0; t < triangles.size(); t++) {
        float triangle_area = triangles.at(t).area;
        int gridcell = triangles.at(t).gridcell;

        if (gridcell >= 0 && gridcell < (int) Ncells) { // Valid grid cell
            helios::vec3 normal = cross(triangles.at(t).vertex1 - triangles.at(t).vertex0, triangles.at(t).vertex2 - triangles.at(t).vertex0);
            normal.z = fabs(normal.z); // keep in upper hemisphere

            helios::SphericalCoord normal_dir = cart2sphere(normal);

            int bin_theta = floor(normal_dir.zenith / db_theta);
            if (bin_theta >= Nbins) {
                bin_theta = Nbins - 1;
            }

            int bin_phi = floor(normal_dir.azimuth / db_phi);
            if (bin_phi >= Nbins) {
                bin_phi = Nbins - 1;
            }

            PDF_theta.at(gridcell).at(bin_theta) += triangle_area;
            PDF_phi.at(gridcell).at(bin_phi) += triangle_area;
        }
    }

    // calculate PDF from CDF
    for (uint v = 0; v < Ncells; v++) {
        for (uint i = 0; i < Nbins; i++) {
            for (uint j = 0; j <= i; j++) {
                CDF_theta.at(v).at(i) += PDF_theta.at(v).at(j);
                CDF_phi.at(v).at(i) += PDF_phi.at(v).at(j);
            }
        }
    }

    // char filename[50];
    // std::ofstream file_theta, file_phi;
    // for (uint v = 0; v < Ncells; v++) {
    //     sprintf(filename, "../output/PDF_theta%d.txt", v);
    //     file_theta.open(filename);
    //     sprintf(filename, "../output/PDF_phi%d.txt", v);
    //     file_phi.open(filename);
    //     for (uint i = 0; i < Nbins; i++) {
    //         file_theta << PDF_theta.at(v).at(i) << std::endl;
    //         file_phi << PDF_phi.at(v).at(i) << std::endl;
    //     }
    //     file_theta.close();
    //     file_phi.close();
    // }
}

void LiDARcloud::cropBeamsToGridAngleRange(uint source) {

    // loop through the vertices of the voxel grid.
    std::vector<helios::vec3> grid_vertices;
    helios::vec3 boxmin, boxmax;
    getGridBoundingBox(boxmin, boxmax); // axis aligned bounding box of all grid cells
    grid_vertices.push_back(boxmin);
    grid_vertices.push_back(boxmax);
    grid_vertices.push_back(helios::make_vec3(boxmin.x, boxmin.y, boxmax.z));
    grid_vertices.push_back(helios::make_vec3(boxmax.x, boxmax.y, boxmin.z));
    grid_vertices.push_back(helios::make_vec3(boxmin.x, boxmax.y, boxmin.z));
    grid_vertices.push_back(helios::make_vec3(boxmin.x, boxmax.y, boxmax.z));
    grid_vertices.push_back(helios::make_vec3(boxmax.x, boxmin.y, boxmin.z));
    grid_vertices.push_back(helios::make_vec3(boxmax.x, boxmin.y, boxmax.z));

    float max_theta = 0;
    float min_theta = M_PI;
    float max_phi = 0;
    float min_phi = 2 * M_PI;
    for (uint gg = 0; gg < grid_vertices.size(); gg++) {
        helios::vec3 direction_cart = grid_vertices.at(gg) - getScanOrigin(source);
        helios::SphericalCoord sc = cart2sphere(direction_cart);

        if (sc.azimuth < min_phi) {
            min_phi = sc.azimuth;
        }

        if (sc.azimuth > max_phi) {
            max_phi = sc.azimuth;
        }

        if (sc.zenith < min_theta) {
            min_theta = sc.zenith;
        }

        if (sc.zenith > max_theta) {
            max_theta = sc.zenith;
        }
    }

    vec2 theta_range = helios::make_vec2(min_theta, max_theta);
    vec2 phi_range = helios::make_vec2(min_phi, max_phi);

    for (int r = (getHitCount() - 1); r >= 0; r--) {
        if (getHitScanID(r) == source) {
            helios::SphericalCoord raydir = getHitRaydir(r);
            float this_theta = raydir.zenith;
            float this_phi = raydir.azimuth;
            double this_phi_d = double(this_phi);
            setHitData(r, "beam_azimuth", this_phi_d);
            if (this_phi < phi_range.x || this_phi > phi_range.y || this_theta < theta_range.x || this_theta > theta_range.y) {
                deleteHitPoint(r);
            }
        }
    }
}

// ========== SHARED METHODS FOR GPU AND CD IMPLEMENTATIONS ==========

// WHAT THIS IS FOR, because it is easily misread: the triangulation exists to
// measure ORIENTATION, not area. G(theta) is the mean projection coefficient --
// how much of an element's area faces the beam -- and the mesh supplies it because
// a triangle has a NORMAL. The areas below are only WEIGHTS, so a big surface
// counts for more than a small one when averaging those normals; they are not a
// measurement of how much surface is present, and LAD never sums them.
//
// The practical consequence: an INCOMPLETE mesh is still a usable orientation
// estimator. A terrestrial scan only ever triangulates the scanner-facing side of
// anything, so this function's own OUTPUT is an average over roughly half of a
// convex element -- for a cylinder, about 2x what a whole-surface convention would
// give. That does NOT make the mesh useless for such a convention: a direction is
// not an area, and the hidden half of a cylinder is redundant by symmetry (every
// cylinder-surface normal is perpendicular to the axis, so the axis is the
// smallest eigenvector of the normals' scatter, recoverable from the visible half
// alone). Take the normals and convert analytically rather than rescaling this
// number.
void LiDARcloud::computeGtheta(uint Ncells, uint Nscans, std::vector<float> &Gtheta, std::vector<float> &Gtheta_bar) {

    // Initialize output vectors
    Gtheta.resize(Ncells, 0.f);
    Gtheta_bar.resize(Ncells, 0.f);

    if (triangles_streamed) {
        // The mesh went to a sink; its per-cell sums were accumulated as it was produced (see triangulateScanSecondPass).
        for (uint v = 0; v < Ncells; v++) {
            if (v < gtheta_stream_count.size() && gtheta_stream_count[v] > 0) {
                Gtheta[v] = gtheta_stream_num[v] / gtheta_stream_den[v];
                Gtheta_bar[v] += Gtheta[v] / float(Nscans);
            }
        }
        return;
    }

    const size_t Ntri = getTriangleCount();

    std::vector<float> denom_sum;
    denom_sum.resize(Ncells, 0.f);
    std::vector<uint> cell_tri_count;
    cell_tri_count.resize(Ncells, 0);

    // Compute G(theta) for each triangle
    for (size_t t = 0; t < Ntri; t++) {

        Triangulation tri = getTriangle(t);
        int cell = tri.gridcell;

        if (cell >= 0 && cell < Ncells) { // triangle is inside a grid cell

            helios::vec3 t0 = tri.vertex0;
            helios::vec3 t1 = tri.vertex1;
            helios::vec3 t2 = tri.vertex2;

            helios::vec3 v0 = t1 - t0;
            helios::vec3 v1 = t2 - t0;
            helios::vec3 v2 = t2 - t1;

            float L0 = v0.magnitude();
            float L1 = v1.magnitude();
            float L2 = v2.magnitude();

            // Heron's formula for triangle area
            float S = 0.5f * (L0 + L1 + L2);
            float area = sqrt(S * (S - L0) * (S - L1) * (S - L2));

            // Triangle normal from two edges sharing vertex t0 (standard convention). Sign is
            // irrelevant here since only fabs(normal . raydir) is used below.
            helios::vec3 normal = cross(v0, v1);
            normal.normalize();

            helios::vec3 raydir = t0 - getScanOrigin(tri.scanID);
            raydir.normalize();

            float theta = fabs(acos_safe(raydir.z));

            // Skip degenerate triangles: Heron's formula yields NaN (slightly-negative radicand
            // from float error) or zero area for collinear/zero-extent vertices.
            if (std::isfinite(area) && area > 0.f) {
                float normal_dot_ray = fabs(normal * raydir);
                Gtheta.at(cell) += normal_dot_ray * area * fabs(sin(theta));
                denom_sum.at(cell) += fabs(sin(theta)) * area;
                cell_tri_count.at(cell) += 1;
            }
        }
    }

    // Normalize by denominator and average over scans
    for (uint v = 0; v < Ncells; v++) {
        if (cell_tri_count[v] > 0) {
            Gtheta[v] = Gtheta[v] / denom_sum[v];
            Gtheta_bar[v] += Gtheta[v] / float(Nscans);
        }
    }
}

bool LiDARcloud::invertLAD(uint voxel_index, float P, float Gtheta, const PathLengthAccumulator &dr_samples, int min_voxel_hits, const helios::vec3 &gridsize, float &leaf_area, helios::WarningAggregator &warnings, double var_I) {

    // Validation checks
    if (Gtheta == 0 || Gtheta != Gtheta) { // Check for zero or NaN
        leaf_area = 0.0f;
        return false;
    }

    if (dr_samples.total < size_t(min_voxel_hits)) {
        leaf_area = 0.0f;
        return false;
    }
    const double dr_weight_total = double(dr_samples.total);

    // Solve mean_w(exp(-a d G)) = P for the leaf area density a, over the voxel's beam path lengths d.
    //
    // No beam intercepted: no leaf area.
    if (P >= 1.f) {
        leaf_area = 0.f;
        return true;
    }
    // N beams cannot resolve a transmission below about 1/(2N+2) (Pimont et al. 2018, Eq. C26, the bound the
    // variance below also uses), and a voxel that stopped every beam (P = 0) has no finite solution at all.
    // Floor P there, so a fully intercepted voxel gets the densest value its own beam count can support,
    // rather than a fixed limit on leaf area density.
    const double N = dr_weight_total;
    const double P_solve = std::max(double(P), 1.0 / (2.0 * N + 2.0));
    const double G = double(Gtheta);

    double dr_bar_acc = 0.0;
    double dr_min = std::numeric_limits<double>::max();
    forEachPathLength(dr_samples, [&](float d, double w) {
        dr_bar_acc += w * double(d);
        dr_min = std::min(dr_min, double(d));
    });
    const double dr_bar = dr_bar_acc / dr_weight_total;
    if (!(dr_bar > 0.0) || !(dr_min > 0.0)) {
        leaf_area = 0.f;
        return false;
    }

    // f(a) = mean_w(exp(-a d G)) - P is decreasing and convex in a, so Newton's method started anywhere f >= 0
    // climbs to the root without overshooting it (each tangent lies below the curve). The mean-path value
    // -ln(P)/(dr_bar G) is such a start: by Jensen, mean(exp(-a d G)) >= exp(-a dr_bar G), so f >= 0 there. It
    // is the exact answer when every beam crosses the voxel with the same path length. The upper bound
    // -ln(P)/(dr_min G), where f <= 0, only guards against floating-point error.
    const double log_P = std::log(P_solve);
    double a = -log_P / (dr_bar * G);
    const double a_max = -log_P / (dr_min * G);
    bool converged = false;
    for (int iter = 0; iter < 200; iter++) {
        double mean = 0.0, slope = 0.0;
        forEachPathLength(dr_samples, [&](float d, double w) {
            const double e = w * std::exp(-a * double(d) * G);
            mean += e;
            slope += e * double(d) * G;
        });
        mean /= dr_weight_total;
        slope /= dr_weight_total;
        const double f = mean - P_solve;
        if (f <= 0.0 || slope <= 0.0) { // at the root, to rounding
            converged = true;
            break;
        }
        const double step = f / slope;
        a = std::min(a + step, a_max);
        if (step <= 1e-9 * a || a >= a_max) {
            converged = true;
            break;
        }
    }
    if (!converged) {
        warnings.addWarning("invertLAD_did_not_converge", "LAD inversion did not converge for volume #" + std::to_string(voxel_index) + ". Using the last iterate.");
    }

    // Finite-sample bias correction. P is estimated from N beams, and the root a = h(I) of the equation above, with
    // I = 1 - P, is convex in I, so E[h(I_hat)] exceeds h(E[I]) by about h''(I) var(I) / 2 (Pimont et al. 2018: a
    // "convexity bias", positive, and largest when few beams are transmitted). Subtract that. Differentiating
    // F(h(I)) = 1 - I, with F(a) = mean_w(exp(-a d G)), gives h'' = F''(a) / |F'(a)|^3; for equal path lengths
    // d this is exactly Pimont's Eq. 25, a = (-ln(1-I) - I / (2N(1-I))) / (d G), and it carries over to unequal
    // path lengths without the second-order approximation of their Eq. 27. A floored voxel is left as it is: that
    // is their rule for I = 1, log(2N+2)/(d G).
    if (P_solve == double(P) && P < 1.f) {
        const double I = 1.0 - double(P);
        const double vI = (var_I < 0.0) ? I * (1.0 - I) / N : var_I;
        if (vI > 0.0) {
            double F1 = 0.0, F2 = 0.0;
            forEachPathLength(dr_samples, [&](float d, double w) {
                const double k = double(d) * G;
                const double e = w * std::exp(-a * k);
                F1 += e * k;
                F2 += e * k * k;
            });
            F1 /= dr_weight_total;
            F2 /= dr_weight_total;
            if (F1 > 0.0) {
                a = std::max(0.0, a - 0.5 * (F2 / (F1 * F1 * F1)) * vI);
            }
        }
    }

    // Compute final leaf area
    leaf_area = float(a) * gridsize.x * gridsize.y * gridsize.z;

    return true;
}

LiDARcloud::LADInversionResult LiDARcloud::invertLADWithVariance(uint voxel_index, float P, float Gtheta, const PathLengthAccumulator &dr_samples, float sum_frac_sq, float element_width, int min_voxel_hits, const helios::vec3 &gridsize,
                                                                 helios::WarningAggregator &warnings) {

    // The point estimate is produced by the Beer-Lambert inversion, invertLAD(). On top of
    // it we compute the per-voxel statistical SAMPLING variance of LAD following Pimont et al.
    // (2018), RSE 215:343-370. The point estimator solves mean(exp(-a*dr*Gtheta)) = P, which for
    // equal path lengths is a = -log(1-I)/(dr_bar*Gtheta), i.e. the Beer-Lambert estimator with
    // a = LAD (the projection coefficient Gtheta is folded into the exponent). We therefore use the
    // Beer-Lambert delta-method variance, consistent with this estimator: with I = 1 - P,
    //   d a / d I = 1 / ((1-I) * dr_bar * Gtheta)
    //   var(a)    = var(I) / ((1-I)^2 * dr_bar^2 * Gtheta^2)
    // and var(I) is the sum of (a) a finite-N sampling term and (b) an N-independent
    // element-position-variability term.

    LADInversionResult result;
    result.beam_count = (int) dr_samples.total;
    result.I_rdi = 1.f - P;

    // Point estimate. Its finite-sample bias correction uses the sampling variance of I: the variance of the per-beam
    // transmitted fractions over N, which is the binomial I(1-I)/N for single-return data (fractions 0 or 1) and smaller
    // for multi-return data, whose fractions carry sub-beam information.
    float leaf_area = 0.f;
    double var_I_bias = -1.0;
    if (dr_samples.total > 0) {
        const double Nb = double(dr_samples.total);
        var_I_bias = std::max(0.0, (double(sum_frac_sq) / Nb - double(P) * double(P)) / Nb);
    }
    bool ok = invertLAD(voxel_index, P, Gtheta, dr_samples, min_voxel_hits, gridsize, leaf_area, warnings, var_I_bias);
    result.leaf_area = leaf_area;
    result.converged = ok;

    // Mean and variance of the per-beam path lengths.
    const int N = result.beam_count;
    if (N > 0) {
        double sum = 0.0;
        forEachPathLength(dr_samples, [&](float d, double w) { sum += w * double(d); });
        result.zbar_e = float(sum / double(N));
        double ss = 0.0;
        forEachPathLength(dr_samples, [&](float d, double w) {
            const double dev = double(d) - double(result.zbar_e);
            ss += w * dev * dev;
        });
        result.var_path = float(ss / double(N));
    }

    // Variance is only defined for a successful inversion with a usable geometry.
    const float dr_bar = result.zbar_e;
    if (!ok || N < min_voxel_hits || Gtheta <= 0.f || Gtheta != Gtheta || dr_bar <= 0.f) {
        result.LAD_variance = -1.f;
        return result;
    }

    const float I = result.I_rdi;
    // Bounded RDI for numerical stability near the fully-intercepted (I -> 1) case (Pimont Eq. C26).
    const float I_b = std::min(I, 1.f - 1.f / (2.f * float(N) + 2.f));

    // --- Term (a): finite-beam sampling variance of the RDI ---
    // Binomial variance I_b(1-I_b)/N is a provable upper bound on the variance of the per-beam
    // transmittance mean (a [0,1]-bounded statistic). For multi-return data the per-beam fraction
    // carries sub-beam information; we guard against model mismatch by taking the larger of the
    // binomial bound and the empirical variance of the per-beam fractions (for single-return data
    // the per-beam fraction is in {0,1}, so the empirical variance equals the binomial bound and
    // the guard is a no-op).
    const float binomial_varI = I_b * (1.f - I_b) / float(N);
    float empirical_varI = (sum_frac_sq / float(N) - P * P) / float(N); // var of the per-beam mean
    if (empirical_varI < 0.f) {
        empirical_varI = 0.f; // floating-point guard
    }
    const float var_I_a = std::max(binomial_varI, empirical_varI);

    // --- Term (b): N-independent element-position-variability variance of the RDI ---
    // Requires the single-element optical depth L1 = lambda1*delta (Pimont Appendix A). For a flat
    // leaf of width w the mean element cross section is S1 = pi*w^2/8, giving L1 = pi*w^2/(8*delta^2)
    // with delta the characteristic voxel size. The asymptotic RDI variance is the empirical fit
    // sigma2_Iinf = 0.23 * L1 * (1-I) * I^(1.9 - 2.3*L1) (valid L1 < 0.3; Pimont Fig. 2).
    float var_I_b = 0.f;
    if (element_width > 0.f) {
        const float volume = gridsize.x * gridsize.y * gridsize.z;
        const float delta = std::cbrt(volume); // characteristic voxel size [m]
        const float L1 = (float) (M_PI) *element_width * element_width / (8.f * delta * delta);
        result.L1_element = L1;
        result.element_size_known = true;
        if (L1 < 0.3f && I > 0.f && I < 1.f) {
            var_I_b = 0.23f * L1 * (1.f - I) * std::pow(I, 1.9f - 2.3f * L1);
            if (var_I_b < 0.f) {
                var_I_b = 0.f;
            }
        }
    }

    // Delta-method propagation to var(a). Use the bounded RDI in the denominator to stay finite.
    const float denom = (1.f - I_b) * (1.f - I_b) * dr_bar * dr_bar * Gtheta * Gtheta;
    result.LAD_variance = (var_I_a + var_I_b) / denom;

    return result;
}

bool LiDARcloud::ciValidPimont(float L, float L1, int N, float confidence_level) const {
    // Range-of-validity envelope for the confidence interval of the bias-corrected estimator
    // (Pimont et al. 2018, Table 3). Outside these ranges the Wald interval is not trustworthy, so
    // the caller refuses to emit one. When the element size was not supplied (L1 < 0) the
    // element-position term was omitted, leaving a sampling-only variance; we gate as if elements
    // were small (L1 = 0), which is the most favorable assumption (documented as sampling-only).
    const float l1 = (L1 < 0.f) ? 0.f : L1;
    if (confidence_level > 0.925f) { // 95% envelope
        return (L <= 2.0f && l1 <= 0.05f && N >= 30) || (L <= 2.5f && l1 <= 0.01f && N >= 150) || (l1 <= 0.05f && N >= 150);
    }
    // 90% envelope (also used as a conservative proxy for confidence levels below 0.90)
    return (L >= 0.5f && L <= 2.0f && l1 <= 0.05f && N >= 40) || (l1 <= 0.01f && N >= 100) || (l1 <= 0.05f && N >= 200);
}

void LiDARcloud::calculateLeafArea(helios::Context *context) {
    calculateLeafArea(context, 1);
}

void LiDARcloud::calculateLeafArea(helios::Context *context, int min_voxel_hits) {
    // Default characteristic element width of 5 cm (matches the leaf-reconstruction fallback). This
    // feeds only the element-position term of the LAD sampling-uncertainty estimate; the leaf-area
    // point estimate is independent of it.
    calculateLeafArea(context, min_voxel_hits, 0.05f);
}

void LiDARcloud::calculateLeafArea(helios::Context *context, int min_voxel_hits, float element_width) {
    // Triangulation-derived G(theta) (the original behavior): an empty supplied-G(theta) vector tells the inner
    // routine to compute G(theta) per voxel from triangulation.
    calculateLeafArea_inner(context, min_voxel_hits, element_width, std::vector<float>{});
}

void LiDARcloud::calculateLeafArea(helios::Context *context, float Gtheta, int min_voxel_hits, float element_width) {
    // Caller-supplied G(theta) for scans that cannot be triangulated (e.g. moving-platform scans). A single value is
    // broadcast to every voxel by the inner routine.
    if (!(Gtheta > 0.f) || Gtheta > 1.f) {
        helios_runtime_error("ERROR (LiDARcloud::calculateLeafArea): The supplied G(theta) must be in the range (0,1], but " + std::to_string(Gtheta) + " was provided. Use 0.5 for a spherical (random) leaf-angle distribution.");
    }
    calculateLeafArea_inner(context, min_voxel_hits, element_width, std::vector<float>{Gtheta});
}

void LiDARcloud::calculateLeafArea(helios::Context *context, const std::vector<float> &Gtheta_per_cell, int min_voxel_hits, float element_width) {
    // Caller-supplied PER-VOXEL G(theta) (e.g. a vertically-varying leaf-angle distribution). The length must match the
    // grid-cell count and every value must be in (0,1]; the inner routine uses each value for its corresponding voxel.
    const uint Ncells = getGridCellCount();
    if (Gtheta_per_cell.size() != Ncells) {
        helios_runtime_error("ERROR (LiDARcloud::calculateLeafArea): The per-voxel G(theta) vector has " + std::to_string(Gtheta_per_cell.size()) + " entries but the grid has " + std::to_string(Ncells) +
                             " cells. Supply exactly one G(theta) per cell, in grid-cell order.");
    }
    for (size_t v = 0; v < Gtheta_per_cell.size(); v++) {
        const float g = Gtheta_per_cell[v];
        if (!(g > 0.f) || g > 1.f) {
            helios_runtime_error("ERROR (LiDARcloud::calculateLeafArea): Per-voxel G(theta) values must be in the range (0,1], but cell " + std::to_string(v) + " was given " + std::to_string(g) +
                                 ". Use 0.5 for a spherical (random) leaf-angle distribution.");
        }
    }
    calculateLeafArea_inner(context, min_voxel_hits, element_width, Gtheta_per_cell);
}

void LiDARcloud::calculateLeafArea(helios::Context *context, int min_voxel_hits, float element_width, const helios::int3 &ijk_min, const helios::int3 &ijk_max) {
    calculateLeafArea_inner(context, min_voxel_hits, element_width, std::vector<float>{}, &ijk_min, &ijk_max);
}

void LiDARcloud::calculateLeafArea(helios::Context *context, float Gtheta, int min_voxel_hits, float element_width, const helios::int3 &ijk_min, const helios::int3 &ijk_max) {
    if (!(Gtheta > 0.f) || Gtheta > 1.f) {
        helios_runtime_error("ERROR (LiDARcloud::calculateLeafArea): The supplied G(theta) must be in the range (0,1], but " + std::to_string(Gtheta) + " was provided. Use 0.5 for a spherical (random) leaf-angle distribution.");
    }
    calculateLeafArea_inner(context, min_voxel_hits, element_width, std::vector<float>{Gtheta}, &ijk_min, &ijk_max);
}

void LiDARcloud::calculateLeafArea(helios::Context *context, const std::vector<float> &Gtheta_per_cell, int min_voxel_hits, float element_width, const helios::int3 &ijk_min, const helios::int3 &ijk_max) {
    const uint Ncells = getGridCellCount();
    if (Gtheta_per_cell.size() != Ncells) {
        helios_runtime_error("ERROR (LiDARcloud::calculateLeafArea): The per-voxel G(theta) vector has " + std::to_string(Gtheta_per_cell.size()) + " entries but the grid has " + std::to_string(Ncells) +
                             " cells. Supply exactly one G(theta) per cell, in grid-cell order.");
    }
    for (size_t v = 0; v < Gtheta_per_cell.size(); v++) {
        const float g = Gtheta_per_cell[v];
        if (!(g > 0.f) || g > 1.f) {
            helios_runtime_error("ERROR (LiDARcloud::calculateLeafArea): Per-voxel G(theta) values must be in the range (0,1], but cell " + std::to_string(v) + " was given " + std::to_string(g) +
                                 ". Use 0.5 for a spherical (random) leaf-angle distribution.");
        }
    }
    calculateLeafArea_inner(context, min_voxel_hits, element_width, Gtheta_per_cell, &ijk_min, &ijk_max);
}

helios::int3 LiDARcloud::getCellGlobalIJK(uint index) const {
    if (index >= getGridCellCount()) {
        helios_runtime_error("ERROR (LiDARcloud::getCellGlobalIJK): grid cell " + std::to_string(index) + " does not exist; the grid has " + std::to_string(getGridCellCount()) + " cells.");
    }
    return grid_cells.at(index).global_ijk;
}

helios::int3 LiDARcloud::getGridGlobalCount() const {
    const VoxelLattice lattice = detectVoxelLattice();
    if (!lattice.valid) {
        helios_runtime_error("ERROR (LiDARcloud::getGridGlobalCount): the grid cells do not form a regular lattice (see addGrid()), so there is no lattice cell count.");
    }
    return lattice.count;
}

LiDARcloud::VoxelLattice LiDARcloud::restrictLattice(const VoxelLattice &lattice, const helios::int3 &ijk_min, const helios::int3 &ijk_max, const std::vector<int> &cell_to_active) {
    VoxelLattice block = lattice;
    block.ijk_offset = ijk_min;
    block.count = helios::make_int3(ijk_max.x - ijk_min.x + 1, ijk_max.y - ijk_min.y + 1, ijk_max.z - ijk_min.z + 1);
    block.origin = lattice.origin + helios::make_vec3(float(ijk_min.x) * lattice.cell_extent.x, float(ijk_min.y) * lattice.cell_extent.y, float(ijk_min.z) * lattice.cell_extent.z);
    block.ijk_to_index.assign((size_t) block.count.x * block.count.y * block.count.z, -1);
    for (int k = 0; k < block.count.z; k++) {
        for (int j = 0; j < block.count.y; j++) {
            for (int i = 0; i < block.count.x; i++) {
                const size_t global_flat = ((size_t) (k + ijk_min.z) * lattice.count.y + (j + ijk_min.y)) * lattice.count.x + (i + ijk_min.x);
                const int c = lattice.ijk_to_index[global_flat];
                const size_t local_flat = ((size_t) k * block.count.y + j) * block.count.x + i;
                block.ijk_to_index[local_flat] = (c >= 0) ? cell_to_active[size_t(c)] : -1;
            }
        }
    }
    return block;
}

void LiDARcloud::setExactPathLengths(bool exact) {
    exact_path_lengths = exact;
}

bool LiDARcloud::getExactPathLengths() const {
    return exact_path_lengths;
}

void LiDARcloud::addPathLength(PathLengthAccumulator &acc, float dr, float max_path) const {
    acc.total++;

    if (acc.collapsed()) {
        const size_t b = (dr >= max_path) ? (DR_HISTOGRAM_BINS - 1) : size_t(dr / acc.bin_width);
        const size_t bin = (b < DR_HISTOGRAM_BINS) ? b : (DR_HISTOGRAM_BINS - 1);
        acc.bin_count[bin]++;
        acc.bin_sum[bin] += double(dr);
        return;
    }

    acc.samples.push_back(dr);

    // Collapse once this voxel has enough samples that the histogram is the cheaper representation.
    // Exact mode never collapses, so a caller can reproduce the unbinned result.
    if (!exact_path_lengths && acc.samples.size() > DR_HISTOGRAM_THRESHOLD && max_path > 0.f) {
        acc.bin_count.assign(DR_HISTOGRAM_BINS, 0);
        acc.bin_sum.assign(DR_HISTOGRAM_BINS, 0.0);
        acc.bin_width = max_path / float(DR_HISTOGRAM_BINS);
        for (float v: acc.samples) {
            const size_t b = (v >= max_path) ? (DR_HISTOGRAM_BINS - 1) : size_t(v / acc.bin_width);
            const size_t bin = (b < DR_HISTOGRAM_BINS) ? b : (DR_HISTOGRAM_BINS - 1);
            acc.bin_count[bin]++;
            acc.bin_sum[bin] += double(v);
        }
        acc.samples.clear();
        acc.samples.shrink_to_fit();
    }
}

void LiDARcloud::mergePathLengths(PathLengthAccumulator &dst, const PathLengthAccumulator &src, float max_path) const {
    if (src.total == 0) {
        return;
    }
    if (src.collapsed()) {
        // Merging a collapsed source into an exact destination forces the destination to collapse too,
        // since the source's individual samples no longer exist.
        if (!dst.collapsed()) {
            const std::vector<float> carried = dst.samples;
            dst.bin_count.assign(DR_HISTOGRAM_BINS, 0);
            dst.bin_sum.assign(DR_HISTOGRAM_BINS, 0.0);
            dst.bin_width = (src.bin_width > 0.f) ? src.bin_width : (max_path / float(DR_HISTOGRAM_BINS));
            dst.samples.clear();
            dst.samples.shrink_to_fit();
            for (float v: carried) {
                const size_t b = (dst.bin_width > 0.f) ? size_t(v / dst.bin_width) : 0;
                dst.bin_count[(b < DR_HISTOGRAM_BINS) ? b : (DR_HISTOGRAM_BINS - 1)]++;
                dst.bin_sum[(b < DR_HISTOGRAM_BINS) ? b : (DR_HISTOGRAM_BINS - 1)] += double(v);
            }
        }
        for (size_t b = 0; b < DR_HISTOGRAM_BINS; b++) {
            dst.bin_count[b] += src.bin_count[b];
            dst.bin_sum[b] += src.bin_sum[b];
        }
        dst.total += src.total;
        return;
    }
    for (float v: src.samples) {
        addPathLength(dst, v, max_path);
    }
}

LiDARcloud::BeamCellContribution LiDARcloud::beamCellContribution(const uint *return_indices, size_t Nreturns, const std::vector<float> &dr, const std::vector<uint> &hit_location, float extra_after) {

    float E_inside = 0, E_after = 0;
    float drr = 0;
    int dr_count = 0; // Count returns with dr > 0

    // Count returns in each location for this beam. Misses (transmitted beams)
    // are class-3 (after voxel), so they are folded into E_after here.
    for (size_t r = 0; r < Nreturns; r++) {
        uint local_index = return_indices[r];
        if (dr[local_index] > 0) {
            drr += dr[local_index];
            dr_count++;
        }

        if (hit_location[local_index] == 2)
            E_inside++;
        else if (hit_location[local_index] == 3)
            E_after++;
    }

    // Returns the pulse recorded beyond the grid that are no longer in the cloud (see inferSliceHiddenReturns). They
    // count as transmitted through every voxel the beam pierces; dr_count > 0 is the pierce test in both callers.
    if (extra_after > 0.f && dr_count > 0) {
        E_after += extra_after;
    }

    // Equal weighting P calculation - simple average per Eq. 7
    // P = (1/B_tot) Σ[E_after / (E_inside + E_after)]. A fully-transmitted beam
    // (E_inside == 0, E_after >= 1) contributes frac = 1; a beam that only
    // terminated before the voxel (E_before only) never entered it and
    // contributes nothing.
    //
    // The path-length sample is recorded for the SAME population of beams that
    // entered the voxel. A beam whose returns all stopped short of the voxel has a
    // positive geometric path length through it (its ray LINE crosses the voxel),
    // but it never sampled the voxel's contents, so it belongs neither in the beam
    // count N used for the sampling variance and CI validity (Pimont et al. 2018
    // define N as the beams that entered the voxel) nor in the mean path length,
    // and it must not satisfy min_voxel_hits on the voxel's behalf. Counting it
    // inflated N by every beam blocked in front of the voxel, which shrank the
    // binomial variance I(1-I)/N and the confidence interval of any occluded
    // voxel by that ratio.
    BeamCellContribution contribution;
    contribution.entered = (E_inside != 0 || E_after != 0);
    if (contribution.entered) {
        contribution.fraction = E_after / (E_inside + E_after);
        // Average dr over the returns of a beam that entered the voxel
        if (dr_count > 0) {
            contribution.has_path = true;
            contribution.path = drr / float(dr_count);
        }
    }
    return contribution;
}

void LiDARcloud::addCellTransmission(TransmissionSums &sums, size_t cell, const CellTransmission &contribution, float max_path) const {
    if (!contribution.entered) {
        return;
    }
    // The sums are double: a voxel of a large scan is entered by tens of millions of beams, more than a float can count
    // (2^24) and far more than it can sum fractions over without losing them.
    sums.P_num[cell] += double(contribution.fraction);
    sums.P_sumsq[cell] += double(contribution.fraction * contribution.fraction);
    sums.P_den[cell] += 1.0;
    if (contribution.has_path) {
        addPathLength(sums.dr[cell], contribution.path, max_path);
    }
}

void LiDARcloud::addBeamCellContribution(LeafAreaSums &sums, size_t cell, const BeamCellContribution &contribution, float max_path) const {
    addCellTransmission(sums, cell, contribution, max_path);
    for (size_t ch = 0; ch < sums.channel.size(); ch++) {
        addCellTransmission(sums.channel[ch], cell, contribution.channel[ch], max_path);
    }
}

void LiDARcloud::mergeLeafAreaSums(LeafAreaSums &into, const LeafAreaSums &from, const std::vector<float> &cell_max_path) const {
    auto merge = [&](TransmissionSums &a, const TransmissionSums &b) {
        for (size_t c = 0; c < b.P_num.size(); c++) {
            a.P_num[c] += b.P_num[c];
            a.P_den[c] += b.P_den[c];
            a.P_sumsq[c] += b.P_sumsq[c];
            mergePathLengths(a.dr[c], b.dr[c], cell_max_path[c]);
        }
    };
    merge(into, from);
    for (size_t ch = 0; ch < std::min(into.channel.size(), from.channel.size()); ch++) {
        merge(into.channel[ch], from.channel[ch]);
    }
}

int LiDARcloud::beamFirstReturn(const ScanBeamSlice &slice, const uint *members, size_t Nret, const std::vector<uint8_t> &standin, int index_base, const float *distance) {
    // With return numbers, the first return is the one numbered first. A pulse holding real returns but not that one had it
    // removed, and a removed return numbered below every surviving one lies before them; under the crop-to-grid assumption
    // the hidden-return inference makes (inferSliceHiddenReturns), before the grid. Its first return then never reached a
    // voxel, as a cloud holding only first returns would show by not holding the pulse at all.
    const bool numbered = !slice.target_index.empty();
    int nearest = -1, numbered_first = -1;
    bool has_numbered_real = false;
    float best = std::numeric_limits<float>::max();
    for (size_t j = 0; j < Nret; j++) {
        const uint m = members[j];
        if (standin[m]) {
            continue;
        }
        const float d = distance != nullptr ? distance[j] : (slice.xyz[m] - slice.originOf(m)).magnitude();
        if (d < best) {
            best = d;
            nearest = int(j);
        }
        if (numbered && slice.is_miss[m] == 0 && !std::isnan(slice.target_index[m])) {
            has_numbered_real = true;
            if (int(std::lround(slice.target_index[m])) == index_base) {
                numbered_first = int(j);
            }
        }
    }
    if (has_numbered_real) {
        return numbered_first >= 0 ? numbered_first : -2;
    }
    return nearest; // no numbered real return: a sky miss, or data without return numbers
}

void LiDARcloud::fillChannelContributions(BeamCellContribution &contribution, int first_index, const std::vector<float> &dr, const std::vector<uint> &hit_location, bool in_subset) {
    CellTransmission first = contribution; // a beam holding only stand-ins counts as it does in the main inversion
    if (first_index == -2) {
        first = CellTransmission(); // its first return was removed, before the grid: it reached no voxel
    } else if (first_index >= 0) {
        // The first return alone, with nothing inferred beyond the grid: what an inversion of a cloud holding only first
        // returns (and misses) computes for this pulse.
        const uint index = uint(first_index);
        first = beamCellContribution(&index, 1, dr, hit_location, 0.f);
    }
    contribution.channel[LEAFAREA_CHANNEL_FIRST_RETURN] = first;
    contribution.channel[LEAFAREA_CHANNEL_SUBSET] = in_subset ? static_cast<const CellTransmission &>(contribution) : CellTransmission();
    contribution.channel[LEAFAREA_CHANNEL_SUBSET_FIRST_RETURN] = in_subset ? first : CellTransmission();
}

void LiDARcloud::checkChannelSubset(uint scanID, const ScanBeamSlice &slice, const BeamGrouping &beams) const {
    const std::string &label = leafarea_session.channel_label;
    if (label.empty()) {
        return;
    }
    if (slice.subset.size() != slice.size()) {
        helios_runtime_error("ERROR (LiDARcloud::calculateLeafArea): the leaf-area channel subset of scan " + std::to_string(scanID) + " was not read (internal error).");
    }
    if (slice.size() > slice.Nreal) {
        helios_runtime_error("ERROR (LiDARcloud::calculateLeafArea): scan " + std::to_string(scanID) + " holds " + std::to_string(slice.size() - slice.Nreal) + " virtualized misses (from gapfillMisses()), which carry no '" + label +
                             "' value, so the pulses they stand for would drop out of the leaf-area channel subset. Store the misses as hit points carrying the label, or disable the channels.");
    }
    for (uint k = 0; k < beams.Nbeams; k++) {
        const uint start = beams.beam_offsets[k], end = beams.beam_offsets[k + 1];
        for (uint m = start + 1; m < end; m++) {
            if (slice.subset[beams.beam_members[m]] != slice.subset[beams.beam_members[start]]) {
                helios_runtime_error("ERROR (LiDARcloud::calculateLeafArea): the returns of one pulse of scan " + std::to_string(scanID) + " (timestamp " + std::to_string(slice.timestamp[beams.beam_members[start]]) + ") disagree on '" + label +
                                     "'. A pulse is in the leaf-area channel subset or not as a whole: give every return of a pulse the same value.");
            }
        }
    }
}

void LiDARcloud::enableLeafAreaChannels(const std::string &subset_label) {
    if (leafarea_session.active) {
        helios_runtime_error("ERROR (LiDARcloud::enableLeafAreaChannels): a chunked leaf-area inversion is in progress. Enable the channels before beginLeafArea().");
    }
    leafarea_channels_enabled = true;
    leafarea_channel_label = subset_label;
}

void LiDARcloud::disableLeafAreaChannels() {
    if (leafarea_session.active) {
        helios_runtime_error("ERROR (LiDARcloud::disableLeafAreaChannels): a chunked leaf-area inversion is in progress. Finish or cancel it first.");
    }
    leafarea_channels_enabled = false;
    leafarea_channel_label.clear();
    for (size_t ch = 0; ch < LEAFAREA_CHANNEL_COUNT; ch++) {
        std::vector<float>().swap(leafarea_channel_extinction[ch]);
        std::vector<int>().swap(leafarea_channel_beams[ch]);
        std::vector<float>().swap(leafarea_channel_path[ch]);
    }
}

bool LiDARcloud::leafAreaChannelsEnabled() const {
    return leafarea_channels_enabled;
}

namespace {
    size_t checkedChannel(int channel, const char *caller) {
        if (channel < 0 || size_t(channel) >= 3) {
            helios_runtime_error("ERROR (LiDARcloud::" + std::string(caller) + "): " + std::to_string(channel) + " is not a leaf-area channel (LEAFAREA_CHANNEL_FIRST_RETURN, LEAFAREA_CHANNEL_SUBSET or LEAFAREA_CHANNEL_SUBSET_FIRST_RETURN).");
        }
        return size_t(channel);
    }
} // namespace

std::vector<float> LiDARcloud::getLeafAreaChannelExtinction(LeafAreaChannel channel) const {
    const size_t ch = checkedChannel(int(channel), "getLeafAreaChannelExtinction");
    if (leafarea_channel_extinction[ch].empty()) {
        helios_runtime_error("ERROR (LiDARcloud::getLeafAreaChannelExtinction): no leaf-area inversion has run with the channels enabled. Call enableLeafAreaChannels() before calculateLeafArea().");
    }
    return leafarea_channel_extinction[ch];
}

std::vector<int> LiDARcloud::getLeafAreaChannelBeamCount(LeafAreaChannel channel) const {
    const size_t ch = checkedChannel(int(channel), "getLeafAreaChannelBeamCount");
    if (leafarea_channel_beams[ch].empty()) {
        helios_runtime_error("ERROR (LiDARcloud::getLeafAreaChannelBeamCount): no leaf-area inversion has run with the channels enabled. Call enableLeafAreaChannels() before calculateLeafArea().");
    }
    return leafarea_channel_beams[ch];
}

std::vector<float> LiDARcloud::getLeafAreaChannelMeanPathLength(LeafAreaChannel channel) const {
    const size_t ch = checkedChannel(int(channel), "getLeafAreaChannelMeanPathLength");
    if (leafarea_channel_path[ch].empty()) {
        helios_runtime_error("ERROR (LiDARcloud::getLeafAreaChannelMeanPathLength): no leaf-area inversion has run with the channels enabled. Call enableLeafAreaChannels() before calculateLeafArea().");
    }
    return leafarea_channel_path[ch];
}

LiDARcloud::CroppedReturnStats LiDARcloud::getCroppedReturnStats() const {
    return cropped_return_stats;
}

int LiDARcloud::scanTargetIndexBase(uint scanID) const {
    // Whether target_index counts from 0 or 1, decided over this scan's real returns: any zero means 0-based, else
    // 1-based (every LAS/LAZ export). Misses are left out, since a miss's index is not a return number (syntheticScan
    // gives its misses 99).
    const int slot_tindex = getHitDataColumnIndex("target_index");
    if (slot_tindex < 0) {
        return 0;
    }
    ensureScanIndex();
    const HitDataColumn &tindex = hit_data_columns[size_t(slot_tindex)];
    const int slot_is_miss = getHitDataColumnIndex("is_miss");
    const size_t Nreal = scanRealHitCount(scanID);
    for (size_t local = 0; local < Nreal; local++) {
        const uint r = scanRealHitIndex(scanID, local);
        if (!tindex.isPresent(r) || tindex.get(r) != 0.0) {
            continue;
        }
        const bool miss = (slot_is_miss >= 0 && hit_data_columns[size_t(slot_is_miss)].isPresent(r)) ? hit_data_columns[size_t(slot_is_miss)].get(r) != 0.0 : isHitMiss(r);
        if (!miss) {
            return 0;
        }
    }
    return 1;
}

bool LiDARcloud::sliceHasZeroTargetIndex(const ScanBeamSlice &slice) {
    // The rule of scanTargetIndexBase(), over a slice: a real (non-miss) return numbered 0 means the scan counts its
    // returns from 0. A miss's index is not a return number (syntheticScan gives its misses 99).
    if (slice.target_index.empty()) {
        return false;
    }
    for (size_t local = 0; local < slice.Nreal; local++) {
        if (slice.target_index[local] == 0.0 && slice.is_miss[local] == 0) {
            return true;
        }
    }
    return false;
}

void LiDARcloud::inferSliceHiddenReturns(const ScanBeamSlice &slice, const BeamGrouping &beams, int index_base, std::vector<float> &beam_extra_after, std::vector<uint8_t> &standin_local, CroppedReturnStats &stats) const {

    beam_extra_after.assign(beams.Nbeams, 0.f);
    standin_local.assign(slice.size(), 0);

    // No return carries both per-pulse columns, so there is nothing to infer.
    if (slice.target_index.empty() || slice.target_count.empty()) {
        return;
    }

    // NaN marks a return that lacks the label. A virtualized gap-filled miss (local position past the slice's stored
    // returns) is a miss by construction and carries neither per-pulse column.
    const std::vector<double> &target_index = slice.target_index;
    const std::vector<double> &target_count = slice.target_count;

    std::vector<uint> miss_locals;
    for (uint k = 0; k < beams.Nbeams; k++) {
        miss_locals.clear();
        size_t Nreal_beam = 0;
        long declared = 0;
        long min_idx = std::numeric_limits<long>::max();
        long max_idx = std::numeric_limits<long>::min();
        bool complete = true;
        for (uint m = beams.beam_offsets[k]; m < beams.beam_offsets[k + 1]; m++) {
            const uint local = beams.beam_members[m];
            if (slice.is_miss[local] != 0) {
                miss_locals.push_back(local);
                continue;
            }
            if (std::isnan(target_index[local]) || std::isnan(target_count[local])) {
                complete = false;
                break;
            }
            const long idx = std::lround(target_index[local]);
            const long cnt = std::lround(target_count[local]);
            Nreal_beam++;
            min_idx = std::min(min_idx, idx);
            max_idx = std::max(max_idx, idx);
            declared = std::max(declared, cnt);
        }
        // Legacy behaviour for anything the inference cannot speak to: no per-pulse columns, a beam made only of misses
        // (gap-filled or recorded), or a pulse whose every recorded return is still present.
        if (!complete || Nreal_beam == 0 || declared <= long(Nreal_beam)) {
            continue;
        }
        const long hidden_total = declared - long(Nreal_beam);
        long hidden_before = std::max(0L, min_idx - index_base);
        long hidden_after = std::max(0L, (declared - 1 + index_base) - max_idx);
        // Indices outside [index_base, declared-1+index_base] are malformed; never let the placement exceed the count.
        hidden_before = std::min(hidden_before, hidden_total);
        hidden_after = std::min(hidden_after, hidden_total - hidden_before);
        const long hidden_between = hidden_total - hidden_before - hidden_after;

        beam_extra_after[k] = float(hidden_after);
        for (uint l: miss_locals) {
            standin_local[l] = 1;
        }

        stats.beams_with_hidden_returns++;
        stats.hidden_before += uint64_t(hidden_before);
        stats.hidden_after += uint64_t(hidden_after);
        stats.hidden_ambiguous += uint64_t(hidden_between);
        if (hidden_between > 0) {
            stats.beams_ambiguous++;
        }
        stats.standins_ignored += uint64_t(miss_locals.size());
    }
}

// Ray-AABB slab test producing the entry (t0) and exit (t1) parameters for a single voxel. This uses the IDENTICAL
// per-axis expression as the brute-force inversion path ((min-origin)/dir, swap, max-of-mins / min-of-maxs) so that the
// DDA fast path classifies returns bit-for-bit the same as the brute-force path. Returns true if the ray's slab
// interval is non-empty (t0 < t1). Axis-parallel rays are handled by IEEE infinity arithmetic, as in the original.
static bool cellSlab(const helios::vec3 &origin, const helios::vec3 &direction, const helios::vec3 &voxel_min, const helios::vec3 &voxel_max, float &t0, float &t1) {
    float tx_min = (voxel_min.x - origin.x) / direction.x;
    float tx_max = (voxel_max.x - origin.x) / direction.x;
    if (tx_min > tx_max)
        std::swap(tx_min, tx_max);

    float ty_min = (voxel_min.y - origin.y) / direction.y;
    float ty_max = (voxel_max.y - origin.y) / direction.y;
    if (ty_min > ty_max)
        std::swap(ty_min, ty_max);

    float tz_min = (voxel_min.z - origin.z) / direction.z;
    float tz_max = (voxel_max.z - origin.z) / direction.z;
    if (tz_min > tz_max)
        std::swap(tz_min, tz_max);

    t0 = std::max({tx_min, ty_min, tz_min});
    t1 = std::min({tx_max, ty_max, tz_max});
    return t0 < t1;
}

// Ray-AABB slab test against the whole-grid bounding box, used to find where a beam enters/exits the lattice before
// running DDA. Handles axis-parallel rays explicitly (the fixed coordinate must lie within the box on that axis).
static bool rayGridIntersect(const helios::vec3 &origin, const helios::vec3 &direction, const helios::vec3 &grid_min, const helios::vec3 &grid_max, float &t_enter, float &t_exit) {
    const float o[3] = {origin.x, origin.y, origin.z};
    const float d[3] = {direction.x, direction.y, direction.z};
    const float lo[3] = {grid_min.x, grid_min.y, grid_min.z};
    const float hi[3] = {grid_max.x, grid_max.y, grid_max.z};

    float tmin = -std::numeric_limits<float>::max();
    float tmax = std::numeric_limits<float>::max();
    for (int ax = 0; ax < 3; ax++) {
        if (fabs(d[ax]) < 1e-9f) {
            if (o[ax] < lo[ax] || o[ax] > hi[ax])
                return false; // parallel and outside the slab
        } else {
            float t1 = (lo[ax] - o[ax]) / d[ax];
            float t2 = (hi[ax] - o[ax]) / d[ax];
            if (t1 > t2)
                std::swap(t1, t2);
            tmin = std::max(tmin, t1);
            tmax = std::min(tmax, t2);
            if (tmin > tmax)
                return false;
        }
    }
    t_enter = tmin;
    t_exit = tmax;
    return true;
}

LiDARcloud::VoxelLattice LiDARcloud::detectVoxelLattice() const {

    VoxelLattice lattice;

    const uint Ncells = getGridCellCount();
    if (Ncells == 0) {
        return lattice; // invalid (no cells)
    }

    // Reference values taken from the first cell; every cell must agree for a regular lattice.
    const GridCell &ref = grid_cells.front();
    const helios::int3 count = ref.global_count;
    if (count.x <= 0 || count.y <= 0 || count.z <= 0) {
        return lattice;
    }

    // The grid produced by addGrid() has exactly count.x*count.y*count.z cells. A different total
    // means the cells were assembled some other way and cannot be assumed to tile the lattice.
    const size_t expected_cells = (size_t) count.x * (size_t) count.y * (size_t) count.z;
    if ((size_t) Ncells != expected_cells) {
        return lattice;
    }

    const helios::vec3 cell_extent = make_vec3(ref.global_size.x / float(count.x), ref.global_size.y / float(count.y), ref.global_size.z / float(count.z));
    const helios::vec3 lattice_origin = ref.global_anchor - ref.global_size * 0.5f;

    // Tolerances scaled to the cell size so the checks are robust to float round-off in the stored centers.
    const float pos_tol = 1e-4f * std::max({cell_extent.x, cell_extent.y, cell_extent.z, 1e-6f});
    const float rot_tol = 1e-6f;

    std::vector<int> ijk_to_index(expected_cells, -1);

    for (uint c = 0; c < Ncells; c++) {
        const GridCell &cell = grid_cells.at(c);

        // Terrain-following grids are NOT a regular lattice: addGrid() shifts each
        // column's cells vertically by a per-column offset (recorded in
        // ground_height) so the columns track a surface. The DDA fast path below
        // assumes a regular axis-aligned lattice and reconstructs cell corners from
        // (origin + ijk*extent) with NO per-column offset, so a terrain grid that
        // slipped through would get wrong cell bounds and the lifted (uphill) voxels
        // would receive no beams (empty/NaN LAD). The expected-center check further
        // down catches any meaningful offset via position tolerance, but key off the
        // explicit flag too so the rejection can't depend on a tolerance that a tiny
        // offset could sneak under. Any non-zero column offset => brute-force path.
        if (cell.ground_height != 0.f) {
            return lattice;
        }

        // Shared lattice parameters
        if (cell.global_count.x != count.x || cell.global_count.y != count.y || cell.global_count.z != count.z) {
            return lattice;
        }
        if ((cell.global_anchor - ref.global_anchor).magnitude() > pos_tol || (cell.global_size - ref.global_size).magnitude() > pos_tol || fabs(cell.azimuthal_rotation - ref.azimuthal_rotation) > rot_tol) {
            return lattice;
        }

        // Per-cell size must equal the lattice cell extent
        if (fabs(cell.size.x - cell_extent.x) > pos_tol || fabs(cell.size.y - cell_extent.y) > pos_tol || fabs(cell.size.z - cell_extent.z) > pos_tol) {
            return lattice;
        }

        // global_ijk must be in range and unique
        const helios::int3 ijk = cell.global_ijk;
        if (ijk.x < 0 || ijk.x >= count.x || ijk.y < 0 || ijk.y >= count.y || ijk.z < 0 || ijk.z >= count.z) {
            return lattice;
        }
        const size_t flat = ((size_t) ijk.z * count.y + ijk.y) * count.x + ijk.x;
        if (ijk_to_index[flat] != -1) {
            return lattice; // duplicate ijk
        }
        ijk_to_index[flat] = (int) c;

        // Stored center must match the lattice position for this ijk (un-rotated frame: addGrid stores
        // the un-rotated offset; see addGrid()/calculateHitGridCell()).
        const helios::vec3 expected_center = lattice_origin + make_vec3((float(ijk.x) + 0.5f) * cell_extent.x, (float(ijk.y) + 0.5f) * cell_extent.y, (float(ijk.z) + 0.5f) * cell_extent.z);
        if ((cell.center - expected_center).magnitude() > pos_tol) {
            return lattice;
        }
    }

    lattice.valid = true;
    lattice.origin = lattice_origin;
    lattice.global_origin = lattice_origin;
    lattice.anchor = ref.global_anchor;
    lattice.cell_extent = cell_extent;
    lattice.rotation = ref.azimuthal_rotation;
    lattice.count = count;
    lattice.ijk_to_index = std::move(ijk_to_index);

    return lattice;
}

namespace {
    //! Add one hidden-return tally into another
    void addCroppedReturnStats(LiDARcloud::CroppedReturnStats &total, const LiDARcloud::CroppedReturnStats &part) {
        total.beams_with_hidden_returns += part.beams_with_hidden_returns;
        total.hidden_before += part.hidden_before;
        total.hidden_after += part.hidden_after;
        total.hidden_ambiguous += part.hidden_ambiguous;
        total.beams_ambiguous += part.beams_ambiguous;
        total.standins_ignored += part.standins_ignored;
    }
} // namespace

void LiDARcloud::calculateLeafArea_inner(helios::Context *context, int min_voxel_hits, float element_width, const std::vector<float> &supplied_Gtheta, const helios::int3 *ijk_min, const helios::int3 *ijk_max) {

    // An empty vector means "compute G(theta) per voxel from triangulation"; a non-empty vector (size 1 = broadcast, or
    // size == Ncells = per-voxel) means the caller supplied G(theta) and triangulation is not required.
    const bool use_supplied_Gtheta = !supplied_Gtheta.empty();

    if (printmessages) {
        std::cout << "Calculating leaf area (CollisionDetection)..." << std::endl;
    }

    if (leafarea_session.active) {
        helios_runtime_error("ERROR (LiDARcloud::calculateLeafArea): a chunked leaf-area inversion started with beginLeafArea() is in progress. Call finishLeafArea() or cancelLeafArea() before inverting the cloud's stored hits.");
    }

    // Validation checks (same as GPU version). Triangulation is required only to estimate G(theta); when the caller
    // supplies G(theta) directly (e.g. for a moving-platform scan, which cannot be triangulated) it is not needed.
    if (!use_supplied_Gtheta && !triangulationcomputed) {
        helios_runtime_error("ERROR (LiDARcloud::calculateLeafAreaCD): Triangulation must be performed prior to leaf area calculation. See triangulateHitPoints(). For scans that cannot be triangulated (e.g. moving-platform scans), use the "
                             "calculateLeafArea overload that takes a G(theta) argument.");
    }

    if (!hitgridcellcomputed) {
        calculateHitGridCell();
    }

    // Initialize CollisionDetection if needed
    initializeCollisionDetection(context);

    const uint Nscans = getScanCount();

    cropped_return_stats = CroppedReturnStats{};

    // Leaf-area inversion requires the full fired-beam population, including pulses
    // that returned nothing (misses / transmitted beams) so that the per-voxel
    // transmission probability has a valid denominator. Misses must be supplied
    // upstream: either the imported scan format retains them, or gapfillMisses() was
    // run to synthesize them. We fail fast (rather than silently producing biased LAD)
    // if no misses are present. This single beam-based equal-weighting algorithm
    // handles both single- and multi-return data: each pulse's returns are grouped
    // into a beam (one return per beam for single-return data) and classified
    // before/inside/after/miss relative to each voxel; P = E_after/(E_inside+E_after).
    if (!hasMisses()) {
        helios_runtime_error(
                "ERROR (LiDARcloud::calculateLeafArea): No miss points found in the point cloud. Leaf area inversion requires fired pulses that returned nothing (misses) in order to count transmitted beams. Provide a scan format that retains misses, or call gapfillMisses() to synthesize them, before calling calculateLeafArea().");
    }

    if (printmessages) {
        if (isMultiReturnData()) {
            std::cout << "Multi-return data detected - using beam-based equal weighting algorithm (CD)" << std::endl;
        } else {
            std::cout << "Single-return data with misses - using beam-based equal weighting algorithm (CD)" << std::endl;
        }
    }

    // The inversion itself is the session the chunked API drives (beginLeafArea() ... finishLeafArea()), fed here with
    // one slice per scan holding every return of it. A failure anywhere leaves no session behind.
    struct SessionGuard {
        LeafAreaSession &session;
        bool completed = false;
        ~SessionGuard() {
            if (!completed) {
                session = LeafAreaSession();
            }
        }
    };
    leafAreaBegin(min_voxel_hits, element_width, supplied_Gtheta, ijk_min, ijk_max, false, "calculateLeafArea");
    SessionGuard guard{leafarea_session};
    leafarea_session.saw_target_index = getHitDataColumnIndex("target_index") >= 0;

    // Process each scan. Every per-scan array is sized to THIS scan's hits: the scan's stored
    // returns are located through the per-scan index (built once for the whole cloud and kept until
    // it changes, see ensureScanIndex) and its virtualized misses are walked in occupancy order, so
    // nothing in this loop scales with the size of the cloud. A previous version read the whole
    // cloud's positions and scan IDs and then, for EVERY scan, allocated a getHitCount()-sized
    // global-to-local map and walked all N hits to find the scan's own: O(Nscans * N) time and
    // 4 bytes per hit per scan of scratch before any inversion happened.
    leafarea_max_scan_scratch = 0;
    for (uint s = 0; s < Nscans; s++) {

        const size_t Nhits = getScanHitCount(s);
        if (Nhits == 0)
            continue;
        leafarea_max_scan_scratch = std::max(leafarea_max_scan_scratch, Nhits);

        const ScanBeamSlice slice = scanBeamSliceFromCloud(s);

        // The whole scan is in hand, so everything a chunked session has to settle as the scan arrives is known now:
        // whether its returns are grouped by timestamp (all of them carry one), and whether target_index counts from 0.
        LeafAreaScanState &scan = leafarea_session.scan;
        scan = LeafAreaScanState();
        scan.scanID = s;
        scan.grouped = true;
        for (size_t i = 0; i < Nhits && scan.grouped; i++) {
            scan.grouped = !std::isnan(slice.timestamp[i]);
        }
        scan.has_target_index = !slice.target_index.empty();
        scan.has_target_count = !slice.target_count.empty();
        scan.index_base = (scan.has_target_index && !sliceHasZeroTargetIndex(slice)) ? 1 : 0;
        scan.chunks = 1;
        leafarea_session.scan_open = true;
        leafarea_session.scan_status[s] = 1;

        leafAreaAccumulateSlice(s, slice, true);

        leafarea_session.scan_open = false;
        leafarea_session.scan_status[s] = 2;
    }

    leafAreaFinish();
    guard.completed = true;
}

void LiDARcloud::leafAreaBegin(int min_voxel_hits, float element_width, const std::vector<float> &supplied_Gtheta, const helios::int3 *ijk_min, const helios::int3 *ijk_max, bool chunked, const char *caller) {

    const uint Ncells = getGridCellCount();

    LeafAreaSession session;
    session.chunked = chunked;
    session.min_voxel_hits = min_voxel_hits;
    session.element_width = element_width;
    session.supplied_Gtheta = supplied_Gtheta;
    session.channels = leafarea_channels_enabled;
    session.channel_label = leafarea_channel_label;

    // When the grid cells form a regular lattice (the common addGrid() case), walk each beam through only the
    // voxels it pierces (3D-DDA) instead of testing every hit against every voxel. This reduces the inversion from
    // O(Nscans * Ncells * Nhits) to O(Nscans * Nbeams * cells_pierced_per_beam). Grids that are not a regular
    // lattice (e.g. assembled cell-by-cell with mixed sizes/rotations) fall back to the brute-force per-cell loop.
    session.lattice = detectVoxelLattice();

    // The cells being inverted: every cell, or -- for a block call -- only those inside [ijk_min, ijk_max]. Every
    // per-cell sum is indexed by position in this list, so a block call's sums (including the per-thread copies of
    // them) are sized to the block, not the grid.
    std::vector<int> cell_to_active(Ncells, -1);
    if (ijk_min != nullptr && ijk_max != nullptr) {
        const VoxelLattice &lattice = session.lattice;
        if (!lattice.valid) {
            helios_runtime_error("ERROR (LiDARcloud::" + std::string(caller) + "): a block of the grid can only be inverted when the grid cells form a regular lattice (see addGrid()); this grid does not.");
        }
        const helios::int3 lo = *ijk_min, hi = *ijk_max;
        if (lo.x < 0 || lo.y < 0 || lo.z < 0 || hi.x >= lattice.count.x || hi.y >= lattice.count.y || hi.z >= lattice.count.z || lo.x > hi.x || lo.y > hi.y || lo.z > hi.z) {
            helios_runtime_error("ERROR (LiDARcloud::" + std::string(caller) + "): the block [" + std::to_string(lo.x) + "," + std::to_string(lo.y) + "," + std::to_string(lo.z) + "] .. [" + std::to_string(hi.x) + "," + std::to_string(hi.y) + "," +
                                 std::to_string(hi.z) + "] is not a valid range of lattice cells for a " + std::to_string(lattice.count.x) + " x " + std::to_string(lattice.count.y) + " x " + std::to_string(lattice.count.z) +
                                 " grid (indices are inclusive and must satisfy 0 <= min <= max < count on every axis).");
        }
        for (int k = lo.z; k <= hi.z; k++) {
            for (int j = lo.y; j <= hi.y; j++) {
                for (int i = lo.x; i <= hi.x; i++) {
                    const int c = lattice.ijk_to_index[((size_t) k * lattice.count.y + j) * lattice.count.x + i];
                    if (c >= 0) {
                        cell_to_active[size_t(c)] = int(session.active_cells.size());
                        session.active_cells.push_back(uint(c));
                    }
                }
            }
        }
        // Restrict the walk to the block: beams then traverse only block voxels and index block-sized sums.
        session.lattice = restrictLattice(lattice, lo, hi, cell_to_active);
    } else {
        // Identity mapping: with every cell active, an active index IS the cell index.
        session.active_cells.resize(Ncells);
        for (uint c = 0; c < Ncells; c++) {
            session.active_cells[c] = c;
        }
    }
    const size_t Nactive = session.active_cells.size();

    // Longest path a beam can take through each voxel (its diagonal), which sets the path-length histogram range.
    session.cell_max_path.assign(Nactive, 0.f);
    for (size_t a = 0; a < Nactive; a++) {
        const helios::vec3 sz = getCellSize(session.active_cells[a]);
        session.cell_max_path[a] = std::sqrt(sz.x * sz.x + sz.y * sz.y + sz.z * sz.z);
    }

    // One set of sums per thread. Beams are independent, so each thread adds into its own and the sets are reduced in
    // ascending thread order when the session finishes. The order in which beams reach a voxel still depends on how
    // they are distributed across threads, so its sums differ at the rounding level from the serial order.
#ifdef _OPENMP
    const int num_threads = std::max(1, omp_get_max_threads());
#else
    const int num_threads = 1;
#endif
    session.thread_sums.resize(size_t(num_threads));
    for (LeafAreaSums &sums: session.thread_sums) {
        sums.allocate(Nactive, session.channels);
    }

    session.scan_status.assign(getScanCount(), 0);
    session.active = true;
    leafarea_session = std::move(session);
}

void LiDARcloud::leafAreaResolveIndexBase(int index_base) {
    LeafAreaSession &session = leafarea_session;
    LeafAreaScanState &scan = session.scan;
    LeafAreaSums &chosen = scan.side[index_base];
    if (chosen.allocated()) {
        mergeLeafAreaSums(session.thread_sums[0], chosen, session.cell_max_path);
    }
    addCroppedReturnStats(session.stats, scan.side_stats[index_base]);
    scan.side[0].release();
    scan.side[1].release();
    scan.side_stats[0] = CroppedReturnStats{};
    scan.side_stats[1] = CroppedReturnStats{};
    scan.index_base = index_base;
}

void LiDARcloud::leafAreaAccumulateSlice(uint scanID, const ScanBeamSlice &slice, bool raise_validation_now) {

    LeafAreaSession &session = leafarea_session;
    LeafAreaScanState &scan = session.scan;

    const size_t Nhits = slice.size();
    if (Nhits == 0) {
        return;
    }
    session.max_slice = std::max(session.max_slice, Nhits);
    if (!session.saw_miss) {
        for (size_t i = 0; i < Nhits; i++) {
            if (slice.is_miss[i] != 0) {
                session.saw_miss = true;
                break;
            }
        }
    }

    const VoxelLattice &lattice = session.lattice;
    const std::vector<float> &cell_max_path = session.cell_max_path;
    const uint Nactive = uint(session.active_cells.size());

    // Group hits by timestamp into beams (CSR layout). beam_members holds LOCAL positions in the slice, which is also
    // what the per-voxel classification arrays use.
    const BeamGrouping beams = groupSliceIntoBeams(scanID, slice, scan.grouped, scan.tally);
    if (raise_validation_now) {
        raiseBeamValidationErrors(scanID, scan.tally, session.saw_target_index);
    }
    const uint Nbeams = beams.Nbeams;
    const std::vector<uint> &beam_members_local = beams.beam_members;
    if (session.channels) {
        checkChannelSubset(scanID, slice, beams);
    }
    const bool channels = session.channels;
    auto beam_in_subset = [&](uint k) -> bool { return channels && !slice.subset.empty() && slice.subset[beam_members_local[beams.beam_offsets[k]]] != 0; };

    // Returns each pulse recorded that are no longer present, recovered from target_count so a cloud cropped to the
    // grid keeps the transmittance its full record implied (see inferSliceHiddenReturns). Where a removed return is
    // placed depends on whether target_index counts from 0 or 1, which is a property of the whole scan (any real return
    // numbered 0 settles it). A scan arriving in chunks may not have shown one yet: until it does, or the scan ends,
    // each affected beam is added under both hypotheses to sums kept apart from the session's, and the pair that turns
    // out true is folded in (leafAreaResolveIndexBase).
    const bool can_infer = !slice.target_index.empty() && !slice.target_count.empty();
    if (scan.index_base < 0 && can_infer && sliceHasZeroTargetIndex(slice)) {
        leafAreaResolveIndexBase(0);
    }
    const bool undecided = scan.index_base < 0 && can_infer;
    // Return numbering base for the first-return channels, read after this slice has had the chance to settle it (a return
    // numbered 0 settles it as 0). A chunked scan still undecided has shown no return numbered 0, so its returns are taken
    // as numbered from 1, the base it resolves to unless a 0 appears later.
    const int first_base = scan.index_base >= 0 ? scan.index_base : 1;
    std::vector<float> beam_extra_after, beam_extra_after_alt;
    std::vector<uint8_t> standin_local;
    if (undecided) {
        std::vector<uint8_t> standin_alt;
        inferSliceHiddenReturns(slice, beams, 0, beam_extra_after, standin_local, scan.side_stats[0]);
        inferSliceHiddenReturns(slice, beams, 1, beam_extra_after_alt, standin_alt, scan.side_stats[1]);
    } else {
        inferSliceHiddenReturns(slice, beams, std::max(scan.index_base, 0), beam_extra_after, standin_local, session.stats);
    }
    // A beam whose count of returns beyond the grid is the same either way adds the same thing either way.
    auto base_dependent = [&](uint k) -> bool { return undecided && beam_extra_after[k] != beam_extra_after_alt[k]; };
    auto ensure_side_sums = [&]() {
        for (LeafAreaSums &side: scan.side) {
            if (!side.allocated()) {
                side.allocate(Nactive, session.channels);
            }
        }
    };

    if (lattice.valid && !force_bruteforce_LAD) {

        // -------- FAST PATH: per-beam 3D-DDA over the voxel lattice --------

        // What a base-dependent beam adds to one voxel under each hypothesis, held until the threads have finished a
        // batch and then applied serially to the two side sums.
        struct PendingContribution {
            uint cell;
            BeamCellContribution base0, base1;
        };

        // Walk one beam through the lattice, classifying its returns in each pierced voxel and accumulating
        // into the supplied per-cell sums. Factored into a lambda so it can run with thread-private sums.
        // The caller supplies reusable per-thread scratch buffers (ret_dist/dr_cell/hl_cell/local_seq) so the
        // hot per-beam path performs no heap allocation - with millions of beams, per-call allocation would
        // dominate the runtime and serialize the threads through the allocator lock.
        const helios::vec3 global_origin = lattice.global_origin; // stored, never rederived from a block's shifted origin
        auto process_beam = [&](uint k, LeafAreaSums &sums, std::vector<PendingContribution> &pending, std::vector<float> &ret_dist, std::vector<float> &dr_cell, std::vector<uint> &hl_cell, std::vector<uint> &local_seq) {
            const uint beam_start = beams.beam_offsets[k];
            const size_t Nret = beams.beam_offsets[k + 1] - beam_start;
            if (Nret == 0)
                return;
            const bool both_bases = base_dependent(k);

            // All returns of a pulse share one emission origin; use the first return's origin.
            helios::vec3 origin = slice.originOf(beam_members_local[beam_start]);

            // Beam direction: use the farthest return (typically the miss point) so the ray spans the
            // full beam. Transform origin and hit points into the un-rotated lattice frame (rotation is
            // shared across all cells and pivots on the lattice anchor - matches calculateHitGridCell()).
            helios::vec3 origin_L = origin;
            if (fabs(lattice.rotation) > 1e-6f) {
                origin_L = rotatePointAboutLine(origin - lattice.anchor, helios::make_vec3(0, 0, 0), helios::make_vec3(0, 0, 1), -lattice.rotation) + lattice.anchor;
            }

            helios::vec3 direction(0, 0, 0);
            float max_hit_distance = -1.f;
            // Per-return distance from origin (lattice frame), into the reusable buffer.
            ret_dist.resize(Nret);
            for (size_t j = 0; j < Nret; j++) {
                uint i = beam_members_local[beam_start + j];
                helios::vec3 hit_L = slice.xyz[i];
                if (fabs(lattice.rotation) > 1e-6f) {
                    hit_L = rotatePointAboutLine(hit_L - lattice.anchor, helios::make_vec3(0, 0, 0), helios::make_vec3(0, 0, 1), -lattice.rotation) + lattice.anchor;
                }
                helios::vec3 d = hit_L - origin_L;
                float dist = d.magnitude();
                ret_dist[j] = dist;
                if (dist > max_hit_distance) {
                    max_hit_distance = dist;
                    direction = d;
                }
            }
            if (max_hit_distance <= 0.f)
                return;
            direction.normalize();

            // The beam's first return for the first-return channels (see beamFirstReturn).
            const int first_j = channels ? beamFirstReturn(slice, &beam_members_local[beam_start], Nret, standin_local, first_base, ret_dist.data()) : -1;
            const bool in_subset = beam_in_subset(k);

            // Slab-test the beam against the walked lattice's AABB (the whole grid, or the block) to find the entry/exit
            // parameters. The walk below runs in GLOBAL lattice indices from the stored whole-grid origin, evaluating
            // the same expressions the whole-grid walk does, so a block walk reproduces it cell for cell.
            const int lo_arr[3] = {lattice.ijk_offset.x, lattice.ijk_offset.y, lattice.ijk_offset.z};
            const int hi_arr[3] = {lattice.ijk_offset.x + lattice.count.x - 1, lattice.ijk_offset.y + lattice.count.y - 1, lattice.ijk_offset.z + lattice.count.z - 1};
            helios::vec3 grid_min = global_origin + make_vec3(lattice.cell_extent.x * float(lo_arr[0]), lattice.cell_extent.y * float(lo_arr[1]), lattice.cell_extent.z * float(lo_arr[2]));
            helios::vec3 grid_max = global_origin + make_vec3(lattice.cell_extent.x * float(hi_arr[0] + 1), lattice.cell_extent.y * float(hi_arr[1] + 1), lattice.cell_extent.z * float(hi_arr[2] + 1));

            float t_enter, t_exit;
            if (!rayGridIntersect(origin_L, direction, grid_min, grid_max, t_enter, t_exit))
                return; // beam misses the grid entirely

            float t_start = std::max(t_enter, 0.f);
            if (t_exit <= 1e-6f)
                return; // grid entirely behind the origin

            // Amanatides-Woo DDA initialization.
            helios::vec3 entry = origin_L + direction * t_start;
            int ijk[3];
            int step[3];
            float tMax[3];
            float tDelta[3];
            const float origin_arr[3] = {origin_L.x, origin_L.y, origin_L.z};
            const float dir_arr[3] = {direction.x, direction.y, direction.z};
            const float entry_arr[3] = {entry.x, entry.y, entry.z};
            const float gmin_arr[3] = {global_origin.x, global_origin.y, global_origin.z};
            const float extent_arr[3] = {lattice.cell_extent.x, lattice.cell_extent.y, lattice.cell_extent.z};
            const int count_arr[3] = {lattice.count.x, lattice.count.y, lattice.count.z};
            for (int ax = 0; ax < 3; ax++) {
                int idx = (int) std::floor((entry_arr[ax] - gmin_arr[ax]) / extent_arr[ax]);
                if (idx < lo_arr[ax])
                    idx = lo_arr[ax];
                if (idx > hi_arr[ax])
                    idx = hi_arr[ax];
                ijk[ax] = idx;
                if (fabs(dir_arr[ax]) < 1e-9f) {
                    // Ray parallel to this axis' slabs: never crosses a boundary on this axis.
                    step[ax] = 0;
                    tMax[ax] = std::numeric_limits<float>::max();
                    tDelta[ax] = std::numeric_limits<float>::max();
                } else {
                    step[ax] = (dir_arr[ax] > 0) ? 1 : -1;
                    float next_boundary = gmin_arr[ax] + float(idx + (step[ax] > 0 ? 1 : 0)) * extent_arr[ax];
                    tMax[ax] = (next_boundary - origin_arr[ax]) / dir_arr[ax];
                    tDelta[ax] = extent_arr[ax] / fabs(dir_arr[ax]);
                }
            }

            // Walk the lattice from entry to exit, classifying the beam's returns in each pierced voxel.
            // dr_cell/hl_cell/local_seq are the caller's reusable buffers; size them to this beam.
            dr_cell.assign(Nret, 0.f);
            hl_cell.assign(Nret, 0);
            local_seq.resize(Nret);
            for (uint j = 0; j < Nret; j++)
                local_seq[j] = j;

            const size_t max_steps = (size_t) count_arr[0] + count_arr[1] + count_arr[2] + 3;
            for (size_t stepcount = 0; stepcount <= max_steps; stepcount++) {
                if (ijk[0] < lo_arr[0] || ijk[0] > hi_arr[0] || ijk[1] < lo_arr[1] || ijk[1] > hi_arr[1] || ijk[2] < lo_arr[2] || ijk[2] > hi_arr[2])
                    break;

                const size_t flat = ((size_t) (ijk[2] - lo_arr[2]) * count_arr[1] + (ijk[1] - lo_arr[1])) * count_arr[0] + (ijk[0] - lo_arr[0]);
                int cell_index = lattice.ijk_to_index[flat];
                if (cell_index >= 0) {
                    // Compute (t0,t1) from this cell's own corners with the SAME slab expression the
                    // brute-force path uses, so classification is bit-identical (not from running tMax).
                    // Cell bounds from the GLOBAL lattice index and the stored whole-grid origin, so a block
                    // walk reproduces the whole-grid walk's bounds bit for bit.
                    helios::vec3 cmin = global_origin + make_vec3(ijk[0] * lattice.cell_extent.x, ijk[1] * lattice.cell_extent.y, ijk[2] * lattice.cell_extent.z);
                    helios::vec3 cmax = cmin + lattice.cell_extent;

                    float ct0, ct1;
                    if (cellSlab(origin_L, direction, cmin, cmax, ct0, ct1) && ct1 > 1e-6f) {
                        // A beam that starts inside the voxel has crossed it only from the scanner on
                        float drval = ct1 - std::max(ct0, 0.f);
                        // Classify each return of this beam against [ct0,ct1]. A stand-in miss keeps its
                        // path length (it set the beam direction) but is left out of the counts.
                        for (size_t j = 0; j < Nret; j++) {
                            float hd = ret_dist[j];
                            dr_cell[j] = drval;
                            if (standin_local[beam_members_local[beam_start + j]])
                                hl_cell[j] = 0;
                            else if (hd >= ct0 && hd <= ct1)
                                hl_cell[j] = 2;
                            else if (hd > ct1)
                                hl_cell[j] = 3;
                            else
                                hl_cell[j] = 1;
                        }
                        if (both_bases) {
                            PendingContribution contribution;
                            contribution.cell = uint(cell_index);
                            contribution.base0 = beamCellContribution(local_seq.data(), Nret, dr_cell, hl_cell, beam_extra_after[k]);
                            contribution.base1 = beamCellContribution(local_seq.data(), Nret, dr_cell, hl_cell, beam_extra_after_alt[k]);
                            if (channels) {
                                fillChannelContributions(contribution.base0, first_j, dr_cell, hl_cell, in_subset);
                                fillChannelContributions(contribution.base1, first_j, dr_cell, hl_cell, in_subset);
                            }
                            pending.push_back(contribution);
                        } else {
                            BeamCellContribution contribution = beamCellContribution(local_seq.data(), Nret, dr_cell, hl_cell, beam_extra_after[k]);
                            if (channels) {
                                fillChannelContributions(contribution, first_j, dr_cell, hl_cell, in_subset);
                            }
                            addBeamCellContribution(sums, size_t(cell_index), contribution, cell_max_path[size_t(cell_index)]);
                        }
                    }
                }

                // Advance to the next voxel along the smallest tMax.
                int axis = 0;
                if (tMax[1] < tMax[axis])
                    axis = 1;
                if (tMax[2] < tMax[axis])
                    axis = 2;
                if (tMax[axis] > t_exit)
                    break; // exited the grid
                if (step[axis] == 0)
                    break; // no further progress possible
                ijk[axis] += step[axis];
                tMax[axis] += tDelta[axis];
            }
        };

        // Parallelize over beams (independent). Each thread accumulates into its own set of the session's sums. While
        // the target_index base is undecided the beams are taken in batches, so that the contributions held for the
        // side sums stay bounded however many of the slice's beams depend on it.
        const int num_threads = int(session.thread_sums.size());
        std::vector<std::vector<PendingContribution>> pending_thread(static_cast<size_t>(num_threads));
        const uint batch_beams = undecided ? uint(1u << 16) : std::max(Nbeams, 1u);
        for (uint batch_start = 0; batch_start < Nbeams; batch_start += batch_beams) {
            const int batch_end = int(std::min<size_t>(size_t(batch_start) + batch_beams, Nbeams));
#pragma omp parallel num_threads(num_threads) if (batch_end - int(batch_start) > 512)
            {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                // Per-thread reusable scratch buffers (no per-beam allocation in the hot loop).
                std::vector<float> ret_dist, dr_cell;
                std::vector<uint> hl_cell, local_seq;
#pragma omp for schedule(dynamic, 256)
                for (int k = int(batch_start); k < batch_end; k++) {
                    process_beam((uint) k, session.thread_sums[size_t(tid)], pending_thread[size_t(tid)], ret_dist, dr_cell, hl_cell, local_seq);
                }
            }
            if (undecided) {
                for (std::vector<PendingContribution> &pending: pending_thread) {
                    if (pending.empty()) {
                        continue;
                    }
                    ensure_side_sums();
                    for (const PendingContribution &contribution: pending) {
                        addBeamCellContribution(scan.side[0], contribution.cell, contribution.base0, cell_max_path[contribution.cell]);
                        addBeamCellContribution(scan.side[1], contribution.cell, contribution.base1, cell_max_path[contribution.cell]);
                    }
                    pending.clear();
                }
            }
        }

    } else {

        // -------- FALLBACK PATH: brute-force per-cell slab test (non-lattice grids) --------

        // CPU-based voxel intersection with hit_location classification
        std::vector<float> dr(Nhits, 0.0f);
        std::vector<uint> hit_location(Nhits, 0);
        LeafAreaSums &sums = session.thread_sums[0];

        // Each beam's first return for the first-return channels (its nearest return that is not a stand-in), as a
        // position in the slice, found once rather than per voxel.
        std::vector<int> beam_first;
        if (channels) {
            beam_first.assign(Nbeams, -1);
            for (uint k = 0; k < Nbeams; k++) {
                const uint *members = &beam_members_local[beams.beam_offsets[k]];
                const int j = beamFirstReturn(slice, members, beams.beamSize(k), standin_local, first_base, nullptr);
                beam_first[k] = (j >= 0) ? int(members[j]) : j; // a position in the slice, or -1 / -2
            }
        }

        // Process each voxel being inverted (c indexes the sums; cell is the grid cell)
        for (uint c = 0; c < Nactive; c++) {
            const uint cell = session.active_cells[c];

            helios::vec3 center = getCellCenterUnrotated(cell);
            helios::vec3 size = getCellSize(cell);
            float rotation = getCellRotationRadians(cell);
            helios::vec3 anchor = getCellGlobalAnchor(cell); // rotate about the grid anchor (matches calculateHitGridCell())

            // Reset for this voxel
            std::fill(dr.begin(), dr.end(), 0.0f);
            std::fill(hit_location.begin(), hit_location.end(), 0);

// Test each hit against this voxel (CPU/OpenMP)
#pragma omp parallel for
            for (int i = 0; i < static_cast<int>(Nhits); i++) {
                helios::vec3 hit_xyz = slice.xyz[i];
                helios::vec3 origin = slice.originOf(size_t(i)); // this beam's emission origin (per-pulse for moving scans)

                // Inverse rotate if needed. Apply the same inverse rotation (about the grid anchor) to BOTH
                // the hit point and the beam origin so the ray-voxel geometry stays consistent with hit binning.
                if (fabs(rotation) > 1e-6f) {
                    hit_xyz = rotatePointAboutLine(hit_xyz - anchor, helios::make_vec3(0, 0, 0), helios::make_vec3(0, 0, 1), -rotation) + anchor;
                    origin = rotatePointAboutLine(origin - anchor, helios::make_vec3(0, 0, 0), helios::make_vec3(0, 0, 1), -rotation) + anchor;
                }

                // Ray from origin to hit
                helios::vec3 direction = hit_xyz - origin;
                float hit_distance = direction.magnitude();
                direction.normalize();

                // AABB bounds
                helios::vec3 voxel_min = center - size * 0.5f;
                helios::vec3 voxel_max = center + size * 0.5f;

                // Ray-AABB intersection (slab method)
                float tx_min = (voxel_min.x - origin.x) / direction.x;
                float tx_max = (voxel_max.x - origin.x) / direction.x;
                if (tx_min > tx_max)
                    std::swap(tx_min, tx_max);

                float ty_min = (voxel_min.y - origin.y) / direction.y;
                float ty_max = (voxel_max.y - origin.y) / direction.y;
                if (ty_min > ty_max)
                    std::swap(ty_min, ty_max);

                float tz_min = (voxel_min.z - origin.z) / direction.z;
                float tz_max = (voxel_max.z - origin.z) / direction.z;
                if (tz_min > tz_max)
                    std::swap(tz_min, tz_max);

                float t0 = std::max({tx_min, ty_min, tz_min});
                float t1 = std::min({tx_max, ty_max, tz_max});

                // Classify each hit/beam termination by where it lies along the beam
                // relative to this voxel's entry (t0) and exit (t1):
                //   1 = before voxel (return stopped short of it)
                //   2 = inside voxel (return terminated within it)
                //   3 = after voxel (beam passed through and terminated beyond the exit)
                // A "miss" (a fired pulse that returned nothing, placed far out along the
                // beam) is, geometrically, simply a beam that passed through and kept going,
                // so it is class-3 like any other transmitted beam. Classification is
                // therefore purely geometric and INDEPENDENT of the absolute placement
                // distance of the miss point: a miss at 1001 m and a miss at 20000 m both
                // classify as "after voxel" and contribute identically to the transmission
                // probability P. This is the correct Beer-Lambert treatment - a transmitted
                // beam is a transmission event regardless of where (or whether) it eventually
                // returned.
                if (t0 < t1 && t1 > 1e-6f) {
                    dr[i] = t1 - std::max(t0, 0.f); // a beam that starts inside the voxel has crossed it only from the scanner on

                    if (standin_local[i]) {
                        hit_location[i] = 0; // stand-in miss: path length only, not counted (see inferSliceHiddenReturns)
                    } else if (hit_distance >= t0 && hit_distance <= t1) {
                        hit_location[i] = 2; // Inside voxel
                    } else if (hit_distance > t1) {
                        hit_location[i] = 3; // After voxel (transmitted through, incl. misses)
                    } else if (hit_distance < t0) {
                        hit_location[i] = 1; // Before voxel
                    }
                }
            }

            // Beam-level processing
            for (uint k = 0; k < Nbeams; k++) {
                const uint *members = &beam_members_local[beams.beam_offsets[k]];
                auto contribution_for = [&](float extra_after) {
                    BeamCellContribution contribution = beamCellContribution(members, beams.beamSize(k), dr, hit_location, extra_after);
                    if (channels) {
                        fillChannelContributions(contribution, beam_first[k], dr, hit_location, beam_in_subset(k));
                    }
                    return contribution;
                };
                if (base_dependent(k)) {
                    ensure_side_sums();
                    addBeamCellContribution(scan.side[0], c, contribution_for(beam_extra_after[k]), cell_max_path[c]);
                    addBeamCellContribution(scan.side[1], c, contribution_for(beam_extra_after_alt[k]), cell_max_path[c]);
                } else {
                    addBeamCellContribution(sums, c, contribution_for(beam_extra_after[k]), cell_max_path[c]);
                }
            }
        }
    }
}

void LiDARcloud::leafAreaFinish() {

    LeafAreaSession &session = leafarea_session;
    const uint Nscans = getScanCount();
    const uint Ncells = getGridCellCount();
    const uint Nactive = uint(session.active_cells.size());
    const int min_voxel_hits = session.min_voxel_hits;
    const float element_width = session.element_width;

    // Deterministic reduction across threads (ascending thread id), into the first thread's sums.
    LeafAreaSums &sums = session.thread_sums[0];
    for (size_t t = 1; t < session.thread_sums.size(); t++) {
        LeafAreaSums &part = session.thread_sums[t];
        mergeLeafAreaSums(sums, part, session.cell_max_path);
        part.release();
    }

    // Obtain G(theta) per voxel. Normally computed from triangulation; when the caller supplied G(theta) (e.g. for a
    // moving-platform scan that cannot be triangulated, or a prescribed leaf-angle distribution) use that instead -
    // a single supplied value is broadcast to every voxel, a per-voxel vector is used as-is. The public overloads
    // validate the length (1 or Ncells) and range (0,1] before calling this; assert the size invariant here.
    std::vector<float> Gtheta;
    if (!session.supplied_Gtheta.empty()) {
        if (session.supplied_Gtheta.size() == 1) {
            Gtheta.assign(Ncells, session.supplied_Gtheta[0]);
        } else {
            assert(session.supplied_Gtheta.size() == Ncells);
            Gtheta = session.supplied_Gtheta;
        }
    } else {
        std::vector<float> Gtheta_bar;
        computeGtheta(Ncells, Nscans, Gtheta, Gtheta_bar);
    }

    // LAD inversion with equal weighting P
    if (printmessages) {
        std::cout << "Inverting to find LAD..." << std::flush;
    }

    helios::WarningAggregator invertLAD_warnings;
    invertLAD_warnings.setEnabled(printmessages);

    // Only the cells being inverted are written; a block call leaves every other cell's results as they were.
    for (uint act = 0; act < Nactive; act++) {
        const uint v = session.active_cells[act];
        // Calculate P using equal weighting formula
        float P = 0.0f;
        if (sums.P_den[act] > 0) {
            P = float(sums.P_num[act] / sums.P_den[act]);
        }

        // The path lengths hold one positive value per beam that entered this voxel (a sample is added only for beams
        // with a return inside or beyond the voxel and a measured path), so their total is the beam count N of the
        // transmission-probability population.
        const PathLengthAccumulator &path_lengths = sums.dr[act];

        // Apply min_voxel_hits filtering
        if (path_lengths.total < size_t(min_voxel_hits)) {
            setCellLeafArea(0, v);
            setCellGtheta(Gtheta[v], v);
            grid_cells.at(v).beam_count = (int) path_lengths.total;
            grid_cells.at(v).LAD_variance = -1.f;
            grid_cells.at(v).ci_valid = false;
            continue;
        }

        // Invert for leaf area AND its sampling variance. The point estimate is unchanged from
        // the shared invertLAD(); the additional output quantifies statistical sampling
        // uncertainty (Pimont et al. 2018), which is stored on the grid cell.
        helios::vec3 gridsize = getCellSize(v);
        LADInversionResult inv = invertLADWithVariance(v, P, Gtheta[v], path_lengths, float(sums.P_sumsq[act]), element_width, min_voxel_hits, gridsize, invertLAD_warnings);

        setCellLeafArea(inv.leaf_area, v);
        setCellGtheta(Gtheta[v], v);

        GridCell &cell = grid_cells.at(v);
        cell.beam_count = inv.beam_count;
        cell.I_rdi = inv.I_rdi;
        cell.zbar_e = inv.zbar_e;
        cell.var_path = inv.var_path;
        cell.L1_element = inv.L1_element;
        cell.LAD_variance = inv.LAD_variance;

        // Pre-evaluate CI validity at the 95% level for export / quick filtering. Per-query
        // accessors re-check validity at the requested confidence level. L = lambda*delta is the
        // voxel optical depth: lambda = a*Gtheta and a = leaf_area/volume, so L = a*Gtheta*zbar_e.
        const float volume = gridsize.x * gridsize.y * gridsize.z;
        const float a = (volume > 0.f) ? inv.leaf_area / volume : 0.f;
        const float L = a * Gtheta[v] * inv.zbar_e;
        cell.ci_valid = (inv.LAD_variance >= 0.f) && ciValidPimont(L, inv.L1_element, inv.beam_count, 0.95f);
    }

    invertLAD_warnings.report(std::cerr);

    if (session.channels) {
        solveLeafAreaChannels(sums);
    }

    cropped_return_stats = session.stats;

    if (printmessages) {
        std::cout << "done." << std::endl;
        if (cropped_return_stats.beams_with_hidden_returns > 0) {
            std::cout << "Recovered removed returns from target_count for " << cropped_return_stats.beams_with_hidden_returns << " pulses: " << cropped_return_stats.hidden_after << " beyond the grid (counted as transmitted), "
                      << cropped_return_stats.hidden_before << " before it, " << cropped_return_stats.hidden_ambiguous << " of unknown position (not counted)." << std::endl;
        }
    }

    session = LeafAreaSession();
}

void LiDARcloud::solveLeafAreaChannels(const LeafAreaSums &sums) {
    const LeafAreaSession &session = leafarea_session;
    const uint Ncells = getGridCellCount();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    helios::WarningAggregator warnings;
    warnings.setEnabled(printmessages);
    for (size_t ch = 0; ch < LEAFAREA_CHANNEL_COUNT; ch++) {
        std::vector<float> &extinction = leafarea_channel_extinction[ch];
        std::vector<int> &beams = leafarea_channel_beams[ch];
        std::vector<float> &path = leafarea_channel_path[ch];
        // A block call writes its own cells and leaves the rest as an earlier call left them, as the main results do.
        if (extinction.size() != Ncells) {
            extinction.assign(Ncells, nan);
            beams.assign(Ncells, 0);
            path.assign(Ncells, nan);
        }
        const TransmissionSums &cs = sums.channel[ch];
        for (size_t act = 0; act < session.active_cells.size(); act++) {
            const uint v = session.active_cells[act];
            const PathLengthAccumulator &paths = cs.dr[act];
            beams[v] = int(paths.total);
            extinction[v] = nan;
            path[v] = nan;
            if (paths.total == 0 || paths.total < size_t(session.min_voxel_hits)) {
                continue;
            }
            const float P = (cs.P_den[act] > 0) ? float(cs.P_num[act] / cs.P_den[act]) : 0.f;
            const helios::vec3 gridsize = getCellSize(v);
            // Solved at G = 1, so the leaf area the solver reports per unit volume is the extinction coefficient.
            const LADInversionResult inv = invertLADWithVariance(v, P, 1.f, paths, float(cs.P_sumsq[act]), session.element_width, session.min_voxel_hits, gridsize, warnings);
            const float volume = gridsize.x * gridsize.y * gridsize.z;
            beams[v] = inv.beam_count;
            if (inv.converged && volume > 0.f) {
                extinction[v] = inv.leaf_area / volume;
                path[v] = inv.zbar_e;
            }
        }
    }
    warnings.report(std::cerr);
}

// -------- CHUNKED LEAF-AREA INVERSION --------- //

namespace {
    //! Validate a caller-supplied G(theta) for the chunked inversion (the rule of the calculateLeafArea overloads)
    void checkSuppliedGtheta(float Gtheta) {
        if (!(Gtheta > 0.f) || Gtheta > 1.f) {
            helios_runtime_error("ERROR (LiDARcloud::beginLeafArea): The supplied G(theta) must be in the range (0,1], but " + std::to_string(Gtheta) + " was provided. Use 0.5 for a spherical (random) leaf-angle distribution.");
        }
    }
    void checkSuppliedGtheta(const std::vector<float> &Gtheta_per_cell, uint Ncells) {
        if (Gtheta_per_cell.size() != Ncells) {
            helios_runtime_error("ERROR (LiDARcloud::beginLeafArea): The per-voxel G(theta) vector has " + std::to_string(Gtheta_per_cell.size()) + " entries but the grid has " + std::to_string(Ncells) +
                                 " cells. Supply exactly one G(theta) per cell, in grid-cell order.");
        }
        for (size_t v = 0; v < Gtheta_per_cell.size(); v++) {
            const float g = Gtheta_per_cell[v];
            if (!(g > 0.f) || g > 1.f) {
                helios_runtime_error("ERROR (LiDARcloud::beginLeafArea): Per-voxel G(theta) values must be in the range (0,1], but cell " + std::to_string(v) + " was given " + std::to_string(g) +
                                     ". Use 0.5 for a spherical (random) leaf-angle distribution.");
            }
        }
    }
} // namespace

void LiDARcloud::beginLeafArea(int min_voxel_hits, float element_width) {
    leafAreaBeginChunked(min_voxel_hits, element_width, {}, nullptr, nullptr);
}

void LiDARcloud::beginLeafArea(float Gtheta, int min_voxel_hits, float element_width) {
    checkSuppliedGtheta(Gtheta);
    leafAreaBeginChunked(min_voxel_hits, element_width, std::vector<float>{Gtheta}, nullptr, nullptr);
}

void LiDARcloud::beginLeafArea(const std::vector<float> &Gtheta_per_cell, int min_voxel_hits, float element_width) {
    checkSuppliedGtheta(Gtheta_per_cell, getGridCellCount());
    leafAreaBeginChunked(min_voxel_hits, element_width, Gtheta_per_cell, nullptr, nullptr);
}

void LiDARcloud::beginLeafArea(int min_voxel_hits, float element_width, const helios::int3 &ijk_min, const helios::int3 &ijk_max) {
    leafAreaBeginChunked(min_voxel_hits, element_width, {}, &ijk_min, &ijk_max);
}

void LiDARcloud::beginLeafArea(float Gtheta, int min_voxel_hits, float element_width, const helios::int3 &ijk_min, const helios::int3 &ijk_max) {
    checkSuppliedGtheta(Gtheta);
    leafAreaBeginChunked(min_voxel_hits, element_width, std::vector<float>{Gtheta}, &ijk_min, &ijk_max);
}

void LiDARcloud::beginLeafArea(const std::vector<float> &Gtheta_per_cell, int min_voxel_hits, float element_width, const helios::int3 &ijk_min, const helios::int3 &ijk_max) {
    checkSuppliedGtheta(Gtheta_per_cell, getGridCellCount());
    leafAreaBeginChunked(min_voxel_hits, element_width, Gtheta_per_cell, &ijk_min, &ijk_max);
}

void LiDARcloud::leafAreaBeginChunked(int min_voxel_hits, float element_width, const std::vector<float> &supplied_Gtheta, const helios::int3 *ijk_min, const helios::int3 *ijk_max) {
    if (leafarea_session.active) {
        helios_runtime_error("ERROR (LiDARcloud::beginLeafArea): a chunked leaf-area inversion is already in progress. Call finishLeafArea() to complete it or cancelLeafArea() to abandon it before beginning another.");
    }
    if (getGridCellCount() == 0) {
        helios_runtime_error("ERROR (LiDARcloud::beginLeafArea): the point cloud has no voxel grid. Add the grid (see addGrid()) before beginning the inversion.");
    }
    if (supplied_Gtheta.empty() && !triangulationcomputed) {
        helios_runtime_error("ERROR (LiDARcloud::beginLeafArea): Triangulation must be performed prior to leaf area calculation when no G(theta) is supplied. See triangulateHitPoints(). For scans that cannot be triangulated (e.g. "
                             "moving-platform scans), use the beginLeafArea overload that takes a G(theta) argument.");
    }
    leafAreaBegin(min_voxel_hits, element_width, supplied_Gtheta, ijk_min, ijk_max, true, "beginLeafArea");
    leafarea_session.grid_cell_count = getGridCellCount();
    leafarea_session.virtual_generation = virtual_miss_generation;
}

void LiDARcloud::cancelLeafArea() {
    leafarea_session = LeafAreaSession();
}

void LiDARcloud::requireLeafAreaSession(const char *caller, uint scanID) const {
    const LeafAreaSession &session = leafarea_session;
    if (!session.active || !session.chunked) {
        helios_runtime_error("ERROR (LiDARcloud::" + std::string(caller) + "): no chunked leaf-area inversion is in progress. Call beginLeafArea() first.");
    }
    if (scanID >= session.scan_status.size()) {
        helios_runtime_error("ERROR (LiDARcloud::" + std::string(caller) + "): scan " + std::to_string(scanID) + " is not one of the " + std::to_string(session.scan_status.size()) +
                             " scans the point cloud held when beginLeafArea() was called. Add every scan before beginning the inversion.");
    }
    if (virtual_miss_generation != session.virtual_generation) {
        helios_runtime_error("ERROR (LiDARcloud::" + std::string(caller) +
                             "): the point cloud's gap-filled misses changed after beginLeafArea() was called. Adding, deleting or transforming hit points turns them into stored points, which the chunked inversion does not read, and "
                             "gap-filling a scan replaces them, so the inversion would trace the wrong beams. Do these before beginLeafArea().");
    }
    if (getGridCellCount() != session.grid_cell_count) {
        helios_runtime_error("ERROR (LiDARcloud::" + std::string(caller) + "): the voxel grid changed after beginLeafArea() was called (" + std::to_string(session.grid_cell_count) + " cells then, " + std::to_string(getGridCellCount()) +
                             " now). The inversion's sums belong to the grid it began with.");
    }
}

void LiDARcloud::leafAreaOpenScan(uint scanID, const std::vector<std::string> &labels, bool every_return_timestamped) {

    LeafAreaSession &session = leafarea_session;
    LeafAreaScanState &scan = session.scan;
    scan = LeafAreaScanState();
    scan.scanID = scanID;
    scan.labels = labels;
    scan.has_target_index = std::find(labels.begin(), labels.end(), "target_index") != labels.end();
    scan.has_target_count = std::find(labels.begin(), labels.end(), "target_count") != labels.end();
    // Hidden returns are inferred only where both per-pulse labels are supplied; until a return numbered 0 shows that
    // the scan counts from 0, or the scan ends, the base of target_index is undecided.
    scan.index_base = (scan.has_target_index && scan.has_target_count) ? -1 : 0;

    // Returns are grouped into pulses by timestamp only when every return of the scan has one, virtualized misses
    // included -- the rule of the whole-cloud inversion, applied to the scan's first chunk.
    const VirtualMissSet *vm = (scanID < virtual_misses.size() && virtual_misses[scanID].active && virtual_misses[scanID].count() > 0) ? &virtual_misses[scanID] : nullptr;
    scan.grouped = every_return_timestamped && (vm == nullptr || vm->emit_timestamp);

    if (vm != nullptr && scan.grouped) {
        // The misses are merged with the chunks in time order, walking the raster column by column. Their times run
        // t0 + column*column_period + row*pulse_period, which increases along that walk for a positive pulse period and
        // decreases along it for a negative one (a clock fitted to a raster swept the other way).
        const double period = vm->pulse_period;
        const double column_period = vm->line_period > 0.0 ? vm->line_period : double(vm->Ntheta) * period;
        const double column_span = double(vm->Ntheta - 1) * period; // from a column's first row to its last
        if (period > 0.0 && column_period > column_span) {
            scan.virtual_ascending = true;
        } else if (period < 0.0 && column_period < column_span) {
            scan.virtual_ascending = false;
        } else {
            helios_runtime_error("ERROR (LiDARcloud::addLeafAreaChunk): the reconstructed times of the gap-filled misses of scan " + std::to_string(scanID) + " (pulse period " + std::to_string(period) + " s, column period " +
                                 std::to_string(column_period) + " s over " + std::to_string(vm->Ntheta) +
                                 " rows) neither increase nor decrease steadily through the raster, so they cannot be merged with the scan's chunks in time order. Invert this scan with calculateLeafArea() instead.");
        }
    }

    session.saw_target_index = session.saw_target_index || scan.has_target_index;
    session.scan_status[scanID] = 1;
    session.scan_open = true;
}

bool LiDARcloud::leafAreaTakeVirtualMisses(ScanBeamSlice &slice, double time_limit, size_t max_count) {

    LeafAreaScanState &scan = leafarea_session.scan;
    const uint scanID = scan.scanID;
    if (scanID >= virtual_misses.size() || !virtual_misses[scanID].active) {
        return false;
    }
    const VirtualMissSet &vm = virtual_misses[scanID];
    const size_t Ntheta = size_t(vm.Ntheta), Nphi = size_t(vm.Nphi);
    const size_t Ncells = Ntheta * Nphi;
    const double no_timestamp = std::numeric_limits<double>::quiet_NaN();

    size_t taken = 0;
    while (scan.virtual_cursor < Ncells) {
        const size_t position = scan.virtual_ascending ? scan.virtual_cursor : Ncells - 1 - scan.virtual_cursor;
        const int col = int(position / Ntheta), row = int(position % Ntheta);
        const size_t bit = size_t(row) * Nphi + size_t(col);
        if (((vm.vacant[bit >> 6] >> (bit & 63)) & 1ull) == 0) {
            scan.virtual_cursor++;
            continue;
        }
        const double t = vm.emit_timestamp ? virtualMissTimestamp(vm, row, col) : no_timestamp;
        if (scan.grouped && t > time_limit) {
            return false; // the next miss is later than the limit: nothing more to merge yet
        }
        if (taken == max_count) {
            return true;
        }
        // The position and origin every reader of a virtualized miss reports (see getScanHitXYZColumn, getHitOrigin).
        const helios::vec3 origin = virtualMissOrigin(vm, scanID, row, col);
        slice.xyz.push_back(origin + helios::sphere2cart(virtualMissDirection(vm, row, col)));
        slice.timestamp.push_back(t);
        slice.is_miss.push_back(1);
        slice.origin.push_back(origin);
        scan.virtual_cursor++;
        taken++;
    }
    return false;
}

void LiDARcloud::addLeafAreaChunk(uint scanID, size_t n, const double *xyz, const std::vector<std::string> &labels, const double *values) {

    try {
        requireLeafAreaSession("addLeafAreaChunk", scanID);
        if (n == 0) {
            return;
        }
        if (xyz == nullptr) {
            helios_runtime_error("ERROR (LiDARcloud::addLeafAreaChunk): the xyz array is null.");
        }
        if (!labels.empty() && values == nullptr) {
            helios_runtime_error("ERROR (LiDARcloud::addLeafAreaChunk): " + std::to_string(labels.size()) + " labels were given but the values array is null.");
        }

        // Locate the labels the inversion reads; any other is ignored.
        const size_t K = labels.size();
        int slot_timestamp = -1, slot_index = -1, slot_count = -1, slot_miss = -1, slot_origin[3] = {-1, -1, -1}, slot_subset = -1;
        const bool channels = leafarea_session.channels;
        const std::string &subset_label = leafarea_session.channel_label;
        for (size_t k = 0; k < K; k++) {
            int *slot = nullptr;
            if (channels && !subset_label.empty() && labels[k] == subset_label) {
                slot = &slot_subset;
            } else if (labels[k] == "timestamp") {
                slot = &slot_timestamp;
            } else if (labels[k] == "target_index") {
                slot = &slot_index;
            } else if (labels[k] == "target_count") {
                slot = &slot_count;
            } else if (labels[k] == "is_miss") {
                slot = &slot_miss;
            } else if (labels[k] == "origin_x") {
                slot = &slot_origin[0];
            } else if (labels[k] == "origin_y") {
                slot = &slot_origin[1];
            } else if (labels[k] == "origin_z") {
                slot = &slot_origin[2];
            }
            if (slot == nullptr) {
                continue;
            }
            if (*slot >= 0) {
                helios_runtime_error("ERROR (LiDARcloud::addLeafAreaChunk): the label '" + labels[k] + "' is listed more than once.");
            }
            *slot = int(k);
        }
        if (channels && !subset_label.empty() && slot_subset < 0) {
            helios_runtime_error("ERROR (LiDARcloud::addLeafAreaChunk): the leaf-area channels are enabled with the subset label '" + subset_label + "', but the chunk does not carry it. Every return must say whether its pulse is in the subset.");
        }
        const int origin_labels = (slot_origin[0] >= 0 ? 1 : 0) + (slot_origin[1] >= 0 ? 1 : 0) + (slot_origin[2] >= 0 ? 1 : 0);
        if (origin_labels != 0 && origin_labels != 3) {
            helios_runtime_error("ERROR (LiDARcloud::addLeafAreaChunk): a pulse's emission origin needs all three of 'origin_x', 'origin_y' and 'origin_z'; only " + std::to_string(origin_labels) + " of them were given.");
        }
        auto value = [&](size_t i, int slot) -> double { return values[i * K + size_t(slot)]; };

        // Whether every return of the chunk carries a timestamp, and the span of those it has.
        bool every_return_timestamped = slot_timestamp >= 0;
        double time_min = std::numeric_limits<double>::infinity(), time_max = -std::numeric_limits<double>::infinity();
        if (slot_timestamp >= 0) {
            for (size_t i = 0; i < n; i++) {
                const double t = value(i, slot_timestamp);
                if (std::isnan(t)) {
                    every_return_timestamped = false;
                } else {
                    time_min = std::min(time_min, t);
                    time_max = std::max(time_max, t);
                }
            }
        }

        LeafAreaSession &session = leafarea_session;
        LeafAreaScanState &scan = session.scan;
        if (session.scan_open && scan.scanID != scanID) {
            helios_runtime_error("ERROR (LiDARcloud::addLeafAreaChunk): scan " + std::to_string(scan.scanID) + " is still being received; call endLeafAreaScan(" + std::to_string(scan.scanID) + ") before supplying returns of scan " +
                                 std::to_string(scanID) + ". The chunked inversion takes one scan at a time.");
        }
        if (!session.scan_open) {
            if (session.scan_status[scanID] == 2) {
                helios_runtime_error("ERROR (LiDARcloud::addLeafAreaChunk): scan " + std::to_string(scanID) +
                                     " was already closed with endLeafAreaScan() in this inversion, so no more of its returns can be added. Supply all of a scan's chunks before closing it.");
            }
            leafAreaOpenScan(scanID, labels, every_return_timestamped);
        } else if (labels != scan.labels) {
            helios_runtime_error("ERROR (LiDARcloud::addLeafAreaChunk): this chunk of scan " + std::to_string(scanID) +
                                 " does not carry the same labels, in the same order, as the scan's first chunk. Every chunk of a scan must supply the same labels.");
        }
        if (scan.grouped) {
            if (!every_return_timestamped) {
                helios_runtime_error("ERROR (LiDARcloud::addLeafAreaChunk): this chunk of scan " + std::to_string(scanID) +
                                     " holds a return without a timestamp, but every return of the scan's first chunk carried one, so the scan's returns are being grouped into pulses by timestamp. Supply a timestamp for every return of the "
                                     "scan, or for none of them (each return is then its own pulse). calculateLeafArea() treats a scan that mixes the two as having no timestamps at all.");
            }
            if (scan.has_chunk_time && !(time_min > scan.chunk_time_max)) {
                std::ostringstream shown;
                shown << std::setprecision(17) << "earliest timestamp " << time_min << " is not later than " << scan.chunk_time_max;
                helios_runtime_error("ERROR (LiDARcloud::addLeafAreaChunk): this chunk of scan " + std::to_string(scanID) + " is out of time order: its " + shown.str() +
                                     ", the latest timestamp already received for the scan. Returns are grouped into pulses by shared timestamp, so a scan's chunks must be supplied in increasing time order and cut between pulses "
                                     "(a pulse's returns, and any recorded miss of it, all in one chunk); recorded misses must be merged into that order rather than appended after the returns.");
            }
            scan.has_chunk_time = true;
            scan.chunk_time_max = time_max;
        }
        scan.chunks++;

        const helios::vec3 scan_origin = getScanOrigin(scanID);
        const VirtualMissSet *vm = (scanID < virtual_misses.size() && virtual_misses[scanID].active && virtual_misses[scanID].count() > 0) ? &virtual_misses[scanID] : nullptr;
        // Origins vary from pulse to pulse when the chunk supplies them, or when the scan's virtualized misses were fired
        // from a moving platform.
        const bool per_pulse_origin = origin_labels == 3 || (vm != nullptr && vm->moving);
        const double absent = std::numeric_limits<double>::quiet_NaN();

        auto begin_slice = [&](ScanBeamSlice &slice) {
            slice.scan_origin = scan_origin;
            slice.virtual_origin = (vm != nullptr) ? vm->origin : scan_origin;
        };
        // Append return i of the chunk to a slice, read exactly as a stored hit carrying the same values would be.
        auto append_return = [&](ScanBeamSlice &slice, size_t i) {
            const helios::vec3 position = helios::make_vec3(float(xyz[3 * i]), float(xyz[3 * i + 1]), float(xyz[3 * i + 2]));
            slice.xyz.push_back(position);
            slice.timestamp.push_back(slot_timestamp >= 0 ? value(i, slot_timestamp) : absent);
            if (slot_index >= 0) {
                slice.target_index.push_back(value(i, slot_index));
            }
            if (slot_count >= 0) {
                slice.target_count.push_back(value(i, slot_count));
            }
            if (channels) {
                const double in_subset = slot_subset >= 0 ? value(i, slot_subset) : 0.0;
                if (std::isnan(in_subset)) {
                    helios_runtime_error("ERROR (LiDARcloud::addLeafAreaChunk): return " + std::to_string(i) + " of the chunk has no '" + subset_label + "' value. Every return must say whether its pulse is in the leaf-area channel subset.");
                }
                slice.subset.push_back(in_subset != 0.0 ? 1 : 0);
            }
            const double miss_flag = slot_miss >= 0 ? value(i, slot_miss) : absent;
            if (!std::isnan(miss_flag)) {
                slice.is_miss.push_back(miss_flag != 0.0 ? 1 : 0);
            } else {
                // Legacy data without the flag: the distance rule of isHitMiss().
                slice.is_miss.push_back((position - scan_origin).magnitude() >= 0.98f * LIDAR_MISS_DISTANCE ? 1 : 0);
            }
            if (per_pulse_origin) {
                helios::vec3 origin = scan_origin;
                if (origin_labels == 3) {
                    const double ox = value(i, slot_origin[0]), oy = value(i, slot_origin[1]), oz = value(i, slot_origin[2]);
                    const float fx = std::isnan(ox) ? float(absent) : hitDataValueAs<float>(ox, "origin_x");
                    const float fy = std::isnan(oy) ? float(absent) : hitDataValueAs<float>(oy, "origin_y");
                    const float fz = std::isnan(oz) ? float(absent) : hitDataValueAs<float>(oz, "origin_z");
                    if (std::isfinite(fx) && std::isfinite(fy) && std::isfinite(fz)) {
                        origin = helios::make_vec3(fx, fy, fz);
                    }
                }
                slice.origin.push_back(origin);
            }
            slice.Nreal++;
        };
        // Append a batch of the scan's virtualized misses after a slice's returns.
        auto append_virtual = [&](ScanBeamSlice &slice, const ScanBeamSlice &virtual_part) {
            const size_t Nvirtual_part = virtual_part.size();
            slice.xyz.insert(slice.xyz.end(), virtual_part.xyz.begin(), virtual_part.xyz.end());
            slice.timestamp.insert(slice.timestamp.end(), virtual_part.timestamp.begin(), virtual_part.timestamp.end());
            slice.is_miss.insert(slice.is_miss.end(), virtual_part.is_miss.begin(), virtual_part.is_miss.end());
            if (channels) {
                slice.subset.resize(slice.subset.size() + Nvirtual_part, 0); // refused by checkChannelSubset()
            }
            if (slot_index >= 0) {
                slice.target_index.resize(slice.target_index.size() + Nvirtual_part, absent);
            }
            if (slot_count >= 0) {
                slice.target_count.resize(slice.target_count.size() + Nvirtual_part, absent);
            }
            if (per_pulse_origin) {
                slice.origin.insert(slice.origin.end(), virtual_part.origin.begin(), virtual_part.origin.end());
            }
        };

        if (vm == nullptr || !scan.grouped) {
            // Nothing to merge by time: the chunk is one slice. (An ungrouped scan's virtualized misses are each their
            // own beam whenever they are walked, which endLeafAreaScan() does.)
            ScanBeamSlice slice;
            begin_slice(slice);
            for (size_t i = 0; i < n; i++) {
                append_return(slice, i);
            }
            leafAreaAccumulateSlice(scanID, slice, false);
            return;
        }

        // The scan's virtualized misses fired up to this chunk's latest pulse join it, so that every beam holds the same
        // returns and misses it would if the whole scan were grouped at once. Where a great many fall in the chunk's
        // span, the span is cut at one of their times and walked in parts, each bounded in size.
        std::vector<uint> time_order; // the chunk's returns by timestamp, built only if the span is cut
        size_t next_return = 0;
        while (true) {
            ScanBeamSlice virtual_part;
            const bool more = leafAreaTakeVirtualMisses(virtual_part, time_max, leafarea_slice_limit);
            ScanBeamSlice slice;
            begin_slice(slice);
            if (!more) {
                if (time_order.empty()) {
                    for (size_t i = 0; i < n; i++) {
                        append_return(slice, i);
                    }
                } else {
                    for (; next_return < n; next_return++) {
                        append_return(slice, time_order[next_return]);
                    }
                }
                append_virtual(slice, virtual_part);
                leafAreaAccumulateSlice(scanID, slice, false);
                break;
            }
            if (time_order.empty()) {
                time_order.resize(n);
                for (size_t i = 0; i < n; i++) {
                    time_order[i] = uint(i);
                }
                std::stable_sort(time_order.begin(), time_order.end(), [&](uint a, uint b) { return value(a, slot_timestamp) < value(b, slot_timestamp); });
            }
            const double cut_time = virtual_part.timestamp.back();
            for (; next_return < n && value(time_order[next_return], slot_timestamp) <= cut_time; next_return++) {
                append_return(slice, time_order[next_return]);
            }
            append_virtual(slice, virtual_part);
            leafAreaAccumulateSlice(scanID, slice, false);
        }
    } catch (...) {
        cancelLeafArea();
        throw;
    }
}

void LiDARcloud::endLeafAreaScan(uint scanID) {

    try {
        requireLeafAreaSession("endLeafAreaScan", scanID);
        LeafAreaSession &session = leafarea_session;
        LeafAreaScanState &scan = session.scan;
        if (session.scan_open && scan.scanID != scanID) {
            helios_runtime_error("ERROR (LiDARcloud::endLeafAreaScan): scan " + std::to_string(scan.scanID) + " is the scan being received, not scan " + std::to_string(scanID) + ". Close scan " + std::to_string(scan.scanID) + " first.");
        }
        if (!session.scan_open) {
            if (session.scan_status[scanID] == 2) {
                helios_runtime_error("ERROR (LiDARcloud::endLeafAreaScan): scan " + std::to_string(scanID) + " was already closed in this inversion.");
            }
            // A scan with no returns: only its virtualized misses, if it has any, are traced.
            leafAreaOpenScan(scanID, {}, true);
        }

        // The virtualized misses no chunk reached (those fired after the scan's last return, or all of them for a scan
        // whose returns are not grouped by timestamp), in bounded batches.
        const VirtualMissSet *vm = (scanID < virtual_misses.size() && virtual_misses[scanID].active && virtual_misses[scanID].count() > 0) ? &virtual_misses[scanID] : nullptr;
        if (vm != nullptr) {
            const double absent = std::numeric_limits<double>::quiet_NaN();
            bool more = true;
            while (more) {
                ScanBeamSlice slice;
                slice.scan_origin = getScanOrigin(scanID);
                slice.virtual_origin = vm->origin;
                more = leafAreaTakeVirtualMisses(slice, std::numeric_limits<double>::infinity(), leafarea_slice_limit);
                if (!vm->moving) {
                    slice.origin.clear(); // every miss shares the captured origin
                }
                if (scan.has_target_index) {
                    slice.target_index.assign(slice.size(), absent);
                }
                if (scan.has_target_count) {
                    slice.target_count.assign(slice.size(), absent);
                }
                leafAreaAccumulateSlice(scanID, slice, false);
            }
        }

        // The scan is complete: without a return numbered 0 its target_index counts from 1, and what its beams showed
        // about its timestamps and return numbering can now be judged.
        if (scan.index_base < 0) {
            leafAreaResolveIndexBase(1);
        }
        raiseBeamValidationErrors(scanID, scan.tally, session.saw_target_index);

        session.scan_open = false;
        session.scan_status[scanID] = 2;
        scan = LeafAreaScanState();
    } catch (...) {
        cancelLeafArea();
        throw;
    }
}

void LiDARcloud::finishLeafArea() {

    try {
        const LeafAreaSession &session = leafarea_session;
        if (!session.active || !session.chunked) {
            helios_runtime_error("ERROR (LiDARcloud::finishLeafArea): no chunked leaf-area inversion is in progress. Call beginLeafArea() first.");
        }
        if (virtual_miss_generation != session.virtual_generation) {
            helios_runtime_error("ERROR (LiDARcloud::finishLeafArea): the point cloud's gap-filled misses changed after beginLeafArea() was called. Adding, deleting or transforming hit points turns them into stored points, which the "
                                 "chunked inversion does not read, and gap-filling a scan replaces them, so the inversion would trace the wrong beams. Do these before beginLeafArea().");
        }
        if (getGridCellCount() != session.grid_cell_count) {
            helios_runtime_error("ERROR (LiDARcloud::finishLeafArea): the voxel grid changed after beginLeafArea() was called (" + std::to_string(session.grid_cell_count) + " cells then, " + std::to_string(getGridCellCount()) +
                                 " now). The inversion's sums belong to the grid it began with.");
        }
        if (session.scan_open) {
            helios_runtime_error("ERROR (LiDARcloud::finishLeafArea): scan " + std::to_string(session.scan.scanID) + " is still being received. Call endLeafAreaScan(" + std::to_string(session.scan.scanID) + ") before finishing the inversion.");
        }
        for (size_t s = 0; s < session.scan_status.size(); s++) {
            if (session.scan_status[s] != 2 && s < virtual_misses.size() && virtual_misses[s].active && virtual_misses[s].count() > 0) {
                helios_runtime_error("ERROR (LiDARcloud::finishLeafArea): scan " + std::to_string(s) + " holds " + std::to_string(virtual_misses[s].count()) +
                                     " gap-filled misses that were not traced, because the scan was never closed with endLeafAreaScan(). Its misses are transmitted beams the inversion needs; supply the scan's returns and close it "
                                     "(or close it alone if it has no returns).");
            }
        }
        if (!session.saw_miss) {
            helios_runtime_error(
                    "ERROR (LiDARcloud::finishLeafArea): No miss points were supplied. Leaf area inversion requires fired pulses that returned nothing (misses) in order to count transmitted beams. Supply the scans' recorded misses with their "
                    "returns (flagged is_miss), or gap-fill each scan (see gapfillMissesStreamed() and setVirtualMisses()) before the inversion.");
        }
        leafarea_max_scan_scratch = session.max_slice;
        leafAreaFinish();
    } catch (...) {
        cancelLeafArea();
        throw;
    }
}

// Deprecated wrapper functions for backward compatibility
void LiDARcloud::calculateLeafAreaGPU(helios::Context *context) {
    calculateLeafArea(context);
}

void LiDARcloud::calculateLeafAreaGPU(helios::Context *context, int min_voxel_hits) {
    calculateLeafArea(context, min_voxel_hits);
}

void LiDARcloud::enableGPUAcceleration() {
    if (collision_detection != nullptr) {
        collision_detection->enableGPUAcceleration();
    }
}

void LiDARcloud::disableGPUAcceleration() {
    if (collision_detection != nullptr) {
        collision_detection->disableGPUAcceleration();
    }
}

bool LiDARcloud::isGPUAvailable() const {
    return CollisionDetection::isGPUAvailable(); // static - valid even before the instance exists
}

bool LiDARcloud::isGPUAccelerationEnabled() const {
    // collision_detection is created lazily; before then the effective state is the
    // constructor default, which is isGPUAvailable().
    return collision_detection != nullptr ? collision_detection->isGPUAccelerationEnabled() : CollisionDetection::isGPUAvailable();
}

LiDARcloud::GridCellLocator LiDARcloud::buildGridCellLocator() const {

    GridCellLocator locator;
    const uint Ncells = getGridCellCount();
    std::vector<helios::vec3> &cell_min = locator.cell_min, &cell_max = locator.cell_max, &cell_anchor = locator.cell_anchor;
    std::vector<float> &cell_rotation = locator.cell_rotation;
    std::vector<bool> &cell_rotated = locator.cell_rotated;
    helios::vec3 &grid_lo = locator.grid_lo, &grid_hi = locator.grid_hi;

    // Hoist the (constant) voxel geometry out of the per-hit loop into flat arrays. The inner loop
    // below runs up to total_hits * Ncells times (billions for a dense scan), so re-fetching each
    // cell's center/anchor/size/rotation through the bounds-checked getters every iteration dominates
    // the cost. Caching them once in contiguous vectors keeps the hot loop reading from cache instead.
    cell_min.resize(Ncells);
    cell_max.resize(Ncells);
    cell_anchor.resize(Ncells);
    cell_rotation.resize(Ncells);
    cell_rotated.resize(Ncells);
    for (uint c = 0; c < Ncells; c++) {
        helios::vec3 center = getCellCenterUnrotated(c);
        helios::vec3 size = getCellSize(c);
        cell_min[c] = center - size * 0.5f;
        cell_max[c] = center + size * 0.5f;
        cell_anchor[c] = getCellGlobalAnchor(c);
        cell_rotation[c] = getCellRotationRadians(c);
        cell_rotated[c] = (fabs(cell_rotation[c]) > 1e-6f);
    }

    // Whole-grid bounding box, used as a cheap reject before the per-cell scan below. A point outside
    // the box that contains every voxel (grown by the rotation-safe radius of each rotated cell) cannot
    // lie inside any one of them, so it is definitionally cell -1 and the O(Ncells) scan is pure waste.
    // This matters because gapfillMisses() synthesizes a miss for every empty scan-grid cell and places
    // it at LIDAR_MISS_DISTANCE (20 km): tens of millions of points that each run the full inner loop to
    // no purpose. The bound is conservative -- a rotated cell's axis-aligned extent can exceed its
    // unrotated one, so each rotated cell contributes its anchor-to-farthest-corner radius -- which
    // keeps the reject exactly equivalent to the scan it replaces rather than merely close to it.
    grid_lo = helios::make_vec3(1e30f, 1e30f, 1e30f);
    grid_hi = helios::make_vec3(-1e30f, -1e30f, -1e30f);
    for (uint c = 0; c < Ncells; c++) {
        helios::vec3 lo = cell_min[c];
        helios::vec3 hi = cell_max[c];
        if (cell_rotated[c]) {
            // The cell test rotates the query point about the anchor, so the world-space region it
            // accepts is this box rotated about that anchor. Rotation preserves distance from the
            // anchor, so every accepted point lies within max|corner - anchor| of it in x/y. Using
            // that radius makes the reject conservative for any rotation angle. (z is unaffected --
            // the rotation is about the z axis.)
            float radius_sq = 0.f;
            for (int sx = 0; sx < 2; sx++) {
                for (int sy = 0; sy < 2; sy++) {
                    const float px = (sx == 0 ? lo.x : hi.x) - cell_anchor[c].x;
                    const float py = (sy == 0 ? lo.y : hi.y) - cell_anchor[c].y;
                    radius_sq = std::max(radius_sq, px * px + py * py);
                }
            }
            const float radius = std::sqrt(radius_sq);
            lo = helios::make_vec3(cell_anchor[c].x - radius, cell_anchor[c].y - radius, lo.z);
            hi = helios::make_vec3(cell_anchor[c].x + radius, cell_anchor[c].y + radius, hi.z);
        }
        grid_lo.x = std::min(grid_lo.x, lo.x);
        grid_lo.y = std::min(grid_lo.y, lo.y);
        grid_lo.z = std::min(grid_lo.z, lo.z);
        grid_hi.x = std::max(grid_hi.x, hi.x);
        grid_hi.y = std::max(grid_hi.y, hi.y);
        grid_hi.z = std::max(grid_hi.z, hi.z);
    }

    // On a regular lattice (the addGrid() case) the containing cell is located arithmetically instead
    // of by scanning every cell per hit, which turns an O(N * Ncells) pass -- 10^12 tests for a
    // 100-million-return cloud on a 10^4-cell grid -- into O(N). The arithmetic candidate is only a
    // starting point: the assignment itself is decided by the SAME containment test against the same
    // stored cell bounds as the brute-force loop, over the candidate and its neighbours in cell-index
    // order, so a hit on a shared face lands in the same cell it always did.
    locator.lattice = detectVoxelLattice();
    locator.lattice_rotated = fabs(locator.lattice.rotation) > 1e-6f;
    return locator;
}

int LiDARcloud::GridCellLocator::locate(const helios::vec3 &hit_xyz) const {

    // Written so that a position that is not a number is rejected here too, rather than reaching the arithmetic below.
    if (!(hit_xyz.x >= grid_lo.x && hit_xyz.x <= grid_hi.x && hit_xyz.y >= grid_lo.y && hit_xyz.y <= grid_hi.y && hit_xyz.z >= grid_lo.z && hit_xyz.z <= grid_hi.z)) {
        return -1; // outside every voxel
    }

    if (lattice.valid) {
        const int count_arr[3] = {lattice.count.x, lattice.count.y, lattice.count.z};
        helios::vec3 p = hit_xyz;
        if (lattice_rotated) {
            p = rotatePointAboutLine(hit_xyz - lattice.anchor, helios::make_vec3(0, 0, 0), helios::make_vec3(0, 0, 1), -lattice.rotation) + lattice.anchor;
        }
        const float p_arr[3] = {p.x, p.y, p.z};
        const float o_arr[3] = {lattice.origin.x, lattice.origin.y, lattice.origin.z};
        const float e_arr[3] = {lattice.cell_extent.x, lattice.cell_extent.y, lattice.cell_extent.z};
        int lo_ijk[3], hi_ijk[3];
        for (int ax = 0; ax < 3; ax++) {
            const int idx = (int) std::floor((p_arr[ax] - o_arr[ax]) / e_arr[ax]);
            lo_ijk[ax] = std::max(idx - 1, 0);
            hi_ijk[ax] = std::min(idx + 1, count_arr[ax] - 1);
        }
        // Candidate cells in ascending cell-index order, so the first containing cell is the one the
        // brute-force scan (which iterates cells in index order) would have picked.
        int assigned_cell = -1;
        for (int k = lo_ijk[2]; k <= hi_ijk[2]; k++) {
            for (int j = lo_ijk[1]; j <= hi_ijk[1]; j++) {
                for (int i = lo_ijk[0]; i <= hi_ijk[0]; i++) {
                    const size_t flat = ((size_t) k * count_arr[1] + j) * count_arr[0] + i;
                    const int c = lattice.ijk_to_index[flat];
                    if (c < 0) {
                        continue;
                    }
                    const helios::vec3 &lo = cell_min[c];
                    const helios::vec3 &hi = cell_max[c];
                    if (p.x >= lo.x && p.x <= hi.x && p.y >= lo.y && p.y <= hi.y && p.z >= lo.z && p.z <= hi.z) {
                        if (assigned_cell < 0 || c < assigned_cell) {
                            assigned_cell = c;
                        }
                    }
                }
            }
        }
        return assigned_cell;
    }

    // Test against each voxel. The original ray-from-origin slab test reduces exactly to a
    // point-in-AABB containment test: the ray is cast from the origin through the hit point P,
    // so it passes through P at parameter T = |P|, and "T lies within the box's [t0,t1] entry/exit
    // interval" is true iff P lies within the box bounds. (The old t1 > 1e-6 guard only excluded a
    // box containing the origin, which cannot happen for a hit point away from the origin.)
    const uint Ncells = uint(cell_min.size());
    for (uint c = 0; c < Ncells; c++) {

        // Inverse rotate hit point into the voxel's local axis-aligned frame if the voxel is rotated.
        helios::vec3 p = hit_xyz;
        if (cell_rotated[c]) {
            p = rotatePointAboutLine(hit_xyz - cell_anchor[c], helios::make_vec3(0, 0, 0), helios::make_vec3(0, 0, 1), -cell_rotation[c]) + cell_anchor[c];
        }

        const helios::vec3 &lo = cell_min[c];
        const helios::vec3 &hi = cell_max[c];
        if (p.x >= lo.x && p.x <= hi.x && p.y >= lo.y && p.y <= hi.y && p.z >= lo.z && p.z <= hi.z) {
            return int(c); // Found the cell, stop searching
        }
    }
    return -1;
}

void LiDARcloud::calculateHitGridCell() {

    if (printmessages) {
        std::cout << "Grouping hit points by grid cell (CPU)..." << std::flush;
    }

    // Only stored hits need binning. A virtualized gap-filled miss sits at LIDAR_MISS_DISTANCE, outside
    // every voxel, so its grid cell is definitionally -1 and getHitGridCell() reports that without any
    // storage. Iterating them here would also force materialization (setHitGridCell writes a stored
    // HitPoint), which would defeat the whole point of virtualizing them.
    //
    // The loop below writes hits[r].gridcell directly rather than through setHitGridCell(): that setter
    // carries the materialization barrier every index-space write needs, and calling it from inside the
    // parallel region would let several threads race to materialize at once. Here r is always a stored
    // index and each iteration owns a distinct element, so the direct write is both safe and correct.
    const size_t total_hits = hits.size();

    if (total_hits == 0) {
        std::cout << "WARNING (calculateHitGridCellCD): There are no hits currently in the point cloud. Skipping grid cell binning calculation." << std::endl;
        return;
    }

    // The voxel geometry is gathered once into flat arrays, and the containing cell of each hit is found by
    // GridCellLocator::locate(): arithmetically on a regular lattice, otherwise by testing the cells in index order.
    const GridCellLocator locator = buildGridCellLocator();

    if (locator.lattice.valid) {
#pragma omp parallel for schedule(static)
        for (int r = 0; r < static_cast<int>(total_hits); r++) {
            hits[r].gridcell = locator.locate(hits[r].position);
        }
    } else {
        // Process each hit point (parallelized with OpenMP); thread-safe due to unique index per thread
#pragma omp parallel for schedule(dynamic, 1000)
        for (int r = 0; r < static_cast<int>(total_hits); r++) {
            hits[r].gridcell = locator.locate(hits[r].position);
        }
    }

    if (printmessages) {
        std::cout << "done." << std::endl;
    }

    hitgridcellcomputed = true;
}

bool LiDARcloud::isMultiReturnData() const {
    // Only stored hits are examined. A virtualized gap-filled miss carries a fixed, small label set
    // that never includes target_count, so resolving each one here (an O(Nphi) walk of its row's
    // occupancy bits) would cost a great deal to learn nothing.
    // Check if any hit has target_count > 1 (multi-return indicator). The column slots are resolved
    // once; the scan is then a linear pass over the column rather than a string lookup per hit.
    const int slot_count = getHitDataColumnIndex("target_count");
    if (slot_count < 0) {
        return false;
    }
    const HitDataColumn &target_count = hit_data_columns[size_t(slot_count)];
    const int slot_timestamp = getHitDataColumnIndex("timestamp");
    const int slot_index = getHitDataColumnIndex("target_index");
    for (size_t r = 0; r < hits.size(); r++) {
        if (target_count.isPresent(r) && target_count.get(r) > 1) {
            // Multi-return data requires timestamp for beam grouping
            if (slot_timestamp < 0 || !hit_data_columns[size_t(slot_timestamp)].isPresent(r)) {
                helios_runtime_error("ERROR (isMultiReturnData): Multi-return data detected (target_count > 1) but 'timestamp' field is missing. Cannot group hits into beams.");
            }
            // Multi-return data requires target_index for triangulation filtering
            if (slot_index < 0 || !hit_data_columns[size_t(slot_index)].isPresent(r)) {
                helios_runtime_error("ERROR (isMultiReturnData): Multi-return data detected (target_count > 1) but 'target_index' field is missing. Cannot filter first returns for triangulation.");
            }
            return true;
        }
    }
    return false;
}

bool LiDARcloud::isHitMiss(uint index) const {
    // Canonical miss flag (matches the Python `is_miss` LAS extra dimension): a hit is
    // a "miss" (the pulse was fired but returned nothing - transmitted to the sky) when
    // is_miss == 1. This flag is the durable contract and is set by every path that
    // produces misses (the importer, gapfillMisses(), and syntheticScan()), so the
    // distance fallback below is not reached for any data Helios produces. Note that the
    // placement distance of a miss point is path-dependent: gapfillMisses() uses
    // LIDAR_MISS_DISTANCE, while syntheticScan() leaves misses at the ray-tracer no-hit
    // distance LIDAR_RAYTRACE_MISS_T so they classify as transmitted-through beams in the
    // leaf-area inversion. Miss classification must therefore key on the flag, not distance.
    if (doesHitDataExist(index, "is_miss")) {
        return getHitData(index, "is_miss") != 0.0;
    }
    // Interim fallback for legacy data that predates the is_miss flag: treat a return whose
    // range from its scan origin reaches the gapfill miss sentinel distance as a miss. This
    // only catches the gapfillMisses() convention; flagged data never reaches this line.
    helios::vec3 d = getHitXYZ(index) - getScanOrigin(getHitScanID(index));
    return d.magnitude() >= 0.98f * LIDAR_MISS_DISTANCE;
}

bool LiDARcloud::hasMisses() const {
    // Any virtualized miss is a miss by construction, so their presence settles it without touching the
    // stored hits -- and avoids resolving virtual indices one at a time if the answer is only reached
    // after scanning every real return first.
    if (Nvirtual > 0) {
        return true;
    }
    // Same test as isHitMiss() per hit, with the is_miss column resolved once instead of per hit; only a
    // hit that carries no flag at all falls back to the per-index distance test.
    const int slot = getHitDataColumnIndex("is_miss");
    const HitDataColumn *is_miss = slot >= 0 ? &hit_data_columns[size_t(slot)] : nullptr;
    for (size_t r = 0; r < hits.size(); r++) {
        if (is_miss != nullptr && is_miss->isPresent(r)) {
            if (is_miss->get(r) != 0.0) {
                return true;
            }
        } else if (isHitMiss(uint(r))) {
            return true;
        }
    }
    return false;
}

LiDARcloud::ScanBeamSlice LiDARcloud::scanBeamSliceFromCloud(uint scanID) const {

    ScanBeamSlice slice;
    const size_t Nhits = getScanHitCount(scanID);
    slice.Nreal = scanRealHitCount(scanID);
    if (Nhits == 0) {
        return slice;
    }
    const size_t Nreal = slice.Nreal;

    getScanHitXYZColumn(scanID, slice.xyz);

    // Timestamps for the whole scan in one pass through the per-scan column reader (a virtualized miss reports its
    // reconstructed timestamp when the gap-filler emitted one). NaN marks a hit without one.
    const double absent = std::numeric_limits<double>::quiet_NaN();
    getScanHitDataColumn(scanID, "timestamp", slice.timestamp, absent);

    // The per-pulse columns, left empty when no hit in the cloud carries them. A virtualized gap-filled miss carries
    // neither.
    if (getHitDataColumnIndex("target_index") >= 0) {
        getScanHitDataColumn(scanID, "target_index", slice.target_index, absent);
    }
    if (getHitDataColumnIndex("target_count") >= 0) {
        getScanHitDataColumn(scanID, "target_count", slice.target_count, absent);
    }

    // Which returns are misses: a virtualized gap-filled miss by construction, a stored return by its flag, and legacy
    // data without the flag by isHitMiss()'s distance rule.
    std::vector<double> miss_flag;
    getScanHitDataColumn(scanID, "is_miss", miss_flag, absent);
    slice.is_miss.resize(Nhits);
    for (size_t local = 0; local < Nhits; local++) {
        if (local >= Nreal) {
            slice.is_miss[local] = 1;
        } else if (!std::isnan(miss_flag[local])) {
            slice.is_miss[local] = (miss_flag[local] != 0.0) ? 1 : 0;
        } else {
            slice.is_miss[local] = isHitMiss(scanRealHitIndex(scanID, local)) ? 1 : 0;
        }
    }

    // Per-hit beam emission origin. For a moving-platform scan each pulse was fired from a different position,
    // so the beam geometry (direction and voxel entry/exit) must be measured from that pulse's own origin,
    // recorded on the hit as origin_x/y/z. A static scan shares one origin (a virtualized miss keeps the
    // origin captured at gap-fill time, as getHitOrigin() reports), so no per-hit array is built for it.
    slice.scan_origin = getScanOrigin(scanID);
    const VirtualMissSet *scan_virtual = (scanID < virtual_misses.size() && virtual_misses[scanID].active) ? &virtual_misses[scanID] : nullptr;
    slice.virtual_origin = (scan_virtual != nullptr) ? scan_virtual->origin : slice.scan_origin;
    if (getHitDataColumnIndex("origin_x") < 0 && scan_virtual != nullptr && scan_virtual->moving) {
        // No stored hit carries an origin, but a moving scan's virtualized misses were each fired from the platform
        // pose at their pulse's time -- the origin getHitOrigin() reports for them -- so they are walked in index
        // order (the vacancy bitset, row-major) and given it.
        slice.origin.assign(Nhits, slice.scan_origin);
        const VirtualMissSet &vm = *scan_virtual;
        size_t w = Nreal;
        for (int row = 0; row < vm.Ntheta; row++) {
            for (int col = 0; col < vm.Nphi; col++) {
                const size_t bit = (size_t) row * (size_t) vm.Nphi + (size_t) col;
                if (((vm.vacant[bit >> 6] >> (bit & 63)) & 1ull) != 0) {
                    slice.origin[w++] = virtualMissOrigin(vm, scanID, row, col);
                }
            }
        }
    } else if (getHitDataColumnIndex("origin_x") >= 0 && getHitDataColumnIndex("origin_y") >= 0 && getHitDataColumnIndex("origin_z") >= 0) {
        const float no_origin = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> ox, oy, oz;
        getScanHitDataColumn(scanID, "origin_x", ox, no_origin);
        getScanHitDataColumn(scanID, "origin_y", oy, no_origin);
        getScanHitDataColumn(scanID, "origin_z", oz, no_origin);
        slice.origin.resize(Nhits);
        for (size_t i = 0; i < Nhits; i++) {
            if (std::isfinite(ox[i]) && std::isfinite(oy[i]) && std::isfinite(oz[i])) {
                slice.origin[i] = helios::make_vec3(ox[i], oy[i], oz[i]);
            } else {
                slice.origin[i] = (i < Nreal) ? slice.scan_origin : slice.virtual_origin;
            }
        }
    }
    // The leaf-area channel subset, per return (see enableLeafAreaChannels()). A stored return without the label is an
    // error rather than "not in the subset", which would drop its pulse without notice; virtualized misses carry no data
    // and are left at 0 here, for checkChannelSubset() to refuse.
    if (leafarea_session.active && leafarea_session.channels) {
        slice.subset.assign(Nhits, 0);
        if (!leafarea_session.channel_label.empty()) {
            const std::string &label = leafarea_session.channel_label;
            std::vector<double> flag;
            getScanHitDataColumn(scanID, label.c_str(), flag, absent);
            for (size_t local = 0; local < Nreal; local++) {
                if (std::isnan(flag[local])) {
                    helios_runtime_error("ERROR (LiDARcloud::calculateLeafArea): hit point " + std::to_string(scanRealHitIndex(scanID, local)) + " of scan " + std::to_string(scanID) + " carries no '" + label +
                                         "' value. With the leaf-area channels enabled every stored return must carry the subset label (nonzero = in the subset).");
                }
                slice.subset[local] = flag[local] != 0.0 ? 1 : 0;
            }
        }
    }
    return slice;
}

LiDARcloud::BeamGrouping LiDARcloud::groupHitsByTimestamp(uint scanID) const {
    // The grouping the leaf-area inversion applies to a scan held whole in the cloud.
    const ScanBeamSlice slice = scanBeamSliceFromCloud(scanID);
    bool grouped = slice.size() > 0;
    for (size_t i = 0; i < slice.size() && grouped; i++) {
        grouped = !std::isnan(slice.timestamp[i]);
    }
    BeamValidationTally tally;
    BeamGrouping beams = groupSliceIntoBeams(scanID, slice, grouped, tally);
    raiseBeamValidationErrors(scanID, tally, getHitDataColumnIndex("target_index") >= 0);
    return beams;
}

LiDARcloud::BeamGrouping LiDARcloud::groupSliceIntoBeams(uint scanID, const ScanBeamSlice &slice, bool grouped, BeamValidationTally &tally) const {

    BeamGrouping result;

    const size_t N = slice.size();
    if (N == 0) {
        result.Nbeams = 0;
        return result;
    }

    const std::vector<double> &timestamps = slice.timestamp;

    // Timestamp groups multiple returns of one pulse into a single beam. When the
    // data has no timestamp (e.g. single-return data where each pulse yields at most
    // one return), there is nothing to group: each hit is its own one-return beam.
    if (!grouped) {
        // Each hit is its own beam. CSR layout: members are the local positions in order, offsets are 0,1,2,...,N.
        result.Nbeams = (uint) N;
        result.beam_members.resize(N);
        result.beam_offsets.resize(N + 1);
        for (size_t i = 0; i < N; i++) {
            result.beam_members[i] = (uint) i;
            result.beam_offsets[i] = (uint) i;
        }
        result.beam_offsets[N] = (uint) N;
        return result;
    }

    // Returns already in acquisition order need no sort: returns of one pulse are
    // already contiguous, so grouping is a run-length pass. This is the shape a scanner emits and a
    // LAS/LAZ file records (every return of a pulse carries that pulse's GPS time), and it is the shape
    // a streaming source delivers. Detecting it costs one linear comparison against an
    // O(N log N) sort that also materializes a permutation of every index.
    //
    // A gap-filled cloud is NOT in this shape: gapfillMisses_timestamp emits synthesized misses grouped
    // by sweep column, so timestamps restart at each column boundary and the array has as many
    // descents as there are columns. Those clouds take the sort, as before.
    bool already_ordered = true;
    for (size_t i = 1; i < N; i++) {
        if (timestamps[i] < timestamps[i - 1]) {
            already_ordered = false;
            break;
        }
    }

    std::vector<uint> order;
    if (!already_ordered) {
        order.resize(N);
        for (size_t i = 0; i < N; i++) {
            order[i] = (uint) i;
        }
        // Stable, so that returns sharing a timestamp keep their acquisition order within the beam --
        // which the ordered path above preserves by construction.
        std::stable_sort(order.begin(), order.end(), [&](uint a, uint b) { return timestamps[a] < timestamps[b]; });
    }
    auto position = [&](size_t i) -> uint { return already_ordered ? (uint) i : order[i]; };

    // Build the CSR layout in one pass: members are the timestamp-sorted local positions, and a new beam
    // starts wherever the timestamp changes.
    result.beam_members.resize(N);
    result.beam_offsets.clear();
    result.beam_offsets.push_back(0);
    double previous_time = 0.0;
    for (size_t i = 0; i < N; i++) {
        uint si = position(i);
        result.beam_members[i] = si;
        if (i == 0) {
            previous_time = timestamps[si];
        } else if (timestamps[si] != previous_time) {
            result.beam_offsets.push_back((uint) i);
            previous_time = timestamps[si];
        }
    }
    result.beam_offsets.push_back((uint) N);
    result.Nbeams = (uint) result.beam_offsets.size() - 1;

    // Validate that a shared timestamp really does mean "one pulse". Grouping by timestamp is an
    // assumption about the data, not a property the format enforces: a cloud whose timestamps were
    // rounded on export, or synthesized by a tool that stamped a whole sweep with one time, silently
    // merges unrelated returns into a single enormous beam and the transmittance it implies is
    // meaningless. The returns of one pulse lie along one beam, so real returns sharing a time must point the
    // same way from where the scan fired (the check gapfillMisses applies before trusting a clock). Where the returns
    // carry target_count -- the number of returns the scanner recorded for that pulse -- the number of real returns
    // in the group must not exceed it, and where they carry target_index no two of them can be the same return of
    // the pulse. Fail loudly rather than invert nonsense, and say which data is wrong: directions that disagree
    // condemn the timestamps, while collinear groups with contradictory counts or indices condemn those columns.
    //
    // Each beam is judged on its own real returns. A miss may legitimately share its pulse's time (syntheticScan
    // records a pulse's miss alongside its returns and counts it in target_count), and a gap-filled miss carries a
    // reconstructed time but no per-pulse columns, so misses neither count toward the group nor supply its declared
    // count. Which member of a beam happens to sort first says nothing about the others.
    //
    // What is found is added to the tally rather than raised here: the verdict on a scan's timestamps is a ratio over
    // all of its beams, and a scan may arrive in several slices. See raiseBeamValidationErrors().
    const bool has_target_count = !slice.target_count.empty();
    const bool has_target_index = !slice.target_index.empty();
    // -1: this return declares no count / carries no index
    auto count_of = [&](uint local) -> int32_t { return std::isnan(slice.target_count[local]) ? int32_t(-1) : hitDataValueAs<int32_t>(slice.target_count[local], "target_count"); };
    auto index_of = [&](uint local) -> int32_t { return std::isnan(slice.target_index[local]) ? int32_t(-1) : hitDataValueAs<int32_t>(slice.target_index[local], "target_index"); };

    if (tally.has_last_time) {
        // The gap between this slice's first beam and the last beam of the scan's previous slice.
        tally.resolution = std::min(tally.resolution, timestamps[result.beam_members[0]] - tally.last_time);
    }
    std::vector<uint> real_members;
    std::vector<int32_t> beam_indices;
    for (uint k = 0; k < result.Nbeams; k++) {
        if (k + 1 < result.Nbeams) {
            tally.resolution = std::min(tally.resolution, timestamps[result.beam_members[result.beam_offsets[k + 1]]] - timestamps[result.beam_members[result.beam_offsets[k]]]);
        }
        int32_t declared = -1;
        real_members.clear();
        beam_indices.clear();
        size_t virtual_misses_in_beam = 0;
        for (uint m = result.beam_offsets[k]; m < result.beam_offsets[k + 1]; m++) {
            const uint local = result.beam_members[m];
            if (slice.is_miss[local] != 0) {
                virtual_misses_in_beam += (local >= slice.Nreal) ? 1 : 0;
                continue;
            }
            real_members.push_back(local);
            if (has_target_count) {
                declared = std::max(declared, count_of(local));
            }
            if (has_target_index) {
                const int32_t index = index_of(local);
                if (index >= 0) {
                    beam_indices.push_back(index);
                }
            }
        }
        // Every virtualized miss is a pulse of its own (one empty cell of the raster), so two of them in one beam means
        // the clock their times were reconstructed on gave two cells the same time.
        if (virtual_misses_in_beam >= 2) {
            if (tally.shared_miss_beams == 0) {
                tally.first_shared_miss = std::to_string(virtual_misses_in_beam) + " of them share timestamp " + std::to_string(timestamps[result.beam_members[result.beam_offsets[k]]]);
            }
            tally.shared_miss_beams++;
        }
        if (real_members.size() < 2) {
            continue; // a lone return (or a beam of misses) cannot contradict itself
        }
        tally.shared_beams++;
        const double t = timestamps[real_members[0]];

        double nearest_range = 0.0;
        const double spread = sharedTimestampSpread(scanID, t, slice.xyz, real_members.data(), real_members.size(), nearest_range);
        if (spread > pulseCollinearityTolerance(scanID, nearest_range)) {
            tally.mixed_beams++;
            tally.largest_angle = std::max(tally.largest_angle, spread);
        }

        const size_t numbering_offenses_before = tally.count_beams + tally.index_beams;
        if (declared > 0 && real_members.size() > size_t(declared)) {
            if (tally.count_beams == 0) {
                tally.first_count_offense = std::to_string(real_members.size()) + " returns share timestamp " + std::to_string(t) + ", but the pulse declares target_count = " + std::to_string(declared);
            }
            tally.count_beams++;
        }
        if (beam_indices.size() > 1) {
            std::sort(beam_indices.begin(), beam_indices.end());
            for (size_t i = 0; i + 1 < beam_indices.size(); i++) {
                if (beam_indices[i] == beam_indices[i + 1]) {
                    if (tally.index_beams == 0) {
                        const size_t repeats = size_t(std::upper_bound(beam_indices.begin(), beam_indices.end(), beam_indices[i]) - std::lower_bound(beam_indices.begin(), beam_indices.end(), beam_indices[i]));
                        tally.first_index_offense = std::to_string(real_members.size()) + " returns share timestamp " + std::to_string(t) + ", and target_index " + std::to_string(beam_indices[i]) + " appears " + std::to_string(repeats) +
                                                    " times among them (one pulse has only one return of each index)";
                    }
                    tally.index_beams++;
                    break;
                }
            }
        }
        if (tally.count_beams + tally.index_beams > numbering_offenses_before) {
            tally.numbering_beams++;
        }
    }
    tally.beams += result.Nbeams;
    tally.has_last_time = true;
    tally.last_time = timestamps[result.beam_members[result.beam_offsets[result.Nbeams - 1]]];

    return result;
}

void LiDARcloud::raiseBeamValidationErrors(uint scanID, const BeamValidationTally &tally, bool any_target_index) const {

    const double tolerance = pulseCollinearityTolerance(scanID);
    const std::string scan_label = "scan " + std::to_string(scanID);
    // The same 1% allowance as gapfillMisses, so that a few returns displaced by noise cannot condemn a scan's clock.
    if (tally.mixed_beams > 0 && double(tally.mixed_beams) > 0.01 * double(tally.shared_beams)) {
        std::string corroboration;
        if (tally.count_beams > 0) {
            corroboration += " " + std::to_string(tally.count_beams) + " of these beams also hold more returns than their pulse's target_count (for example, " + tally.first_count_offense + ").";
        }
        if (tally.index_beams > 0) {
            corroboration += " " + std::to_string(tally.index_beams) + " of these beams also repeat a target_index (for example, " + tally.first_index_offense + ").";
        }
        helios_runtime_error("ERROR (LiDARcloud::groupHitsByTimestamp): the timestamps of " + scan_label + " do not identify its pulses: in " + std::to_string(tally.mixed_beams) + " of the " + std::to_string(tally.shared_beams) +
                             " beams in which several returns share a timestamp, those returns point in different directions (up to " + std::to_string(tally.largest_angle * 180.0 / M_PI) +
                             " degrees apart, more than a quarter of the raster step of " + std::to_string(4.0 * tolerance * 180.0 / M_PI) + " degrees and more than the angle " + std::to_string(std::lround(pulse_emission_offset_tolerance * 1000.0)) +
                             " mm subtends at the beam's nearest return), which the returns of one pulse cannot do." + corroboration +
                             " Returns are grouped into beams by shared timestamp, so the leaf-area inversion would treat several pulses as one beam and report a meaningless transmittance for it. The timestamps appear to have been "
                             "rounded or truncated on export (e.g. stored as 32-bit floats), or synthesized per sweep rather than per pulse: their resolution is " +
                             std::to_string(tally.resolution) + " s (the smallest spacing between distinct timestamps)." + roundedTimestampRemedy(scanID, any_target_index));
    }
    if (tally.count_beams > 0 || tally.index_beams > 0) {
        std::string detail;
        if (tally.count_beams > 0) {
            detail += " In " + std::to_string(tally.count_beams) + " of them more returns share a timestamp than their pulse's target_count declares (for example, " + tally.first_count_offense + ").";
        }
        if (tally.index_beams > 0) {
            detail += " In " + std::to_string(tally.index_beams) + " of them a target_index repeats (for example, " + tally.first_index_offense + ").";
        }
        std::string drop;
        if (tally.index_beams > 0) {
            drop = "deleteHitData(\"target_index\")";
        }
        if (tally.count_beams > 0) {
            drop += std::string(drop.empty() ? "" : " and ") + "deleteHitData(\"target_count\")";
        }
        helios_runtime_error("ERROR (LiDARcloud::groupHitsByTimestamp): in " + scan_label + ", " + std::to_string(tally.numbering_beams) + " of " + std::to_string(tally.beams) +
                             " beams (returns grouped by shared timestamp) contradict their per-pulse return numbering." + detail +
                             " The returns of each such beam lie along one direction, so the timestamps do identify pulses; it is the return numbering that does not describe them (a return number rewritten on export, for "
                             "example every return exported as return 1). The exact fix is to re-export the scan with the scanner's original return numbers. To process this data as it is, call " +
                             drop +
                             " and keep 'timestamp': returns stay grouped into pulses by their timestamp, and the inversion places each return of a pulse by its range, which does not depend on its return number. Returns removed "
                             "from a pulse (by cropping or filtering) can then no longer be accounted for.");
    }
    if (tally.shared_miss_beams > 0) {
        helios_runtime_error("ERROR (LiDARcloud::groupHitsByTimestamp): in " + scan_label + ", " + std::to_string(tally.shared_miss_beams) + " of " + std::to_string(tally.beams) +
                             " beams (returns grouped by shared timestamp) hold more than one gap-filled miss (for example, " + tally.first_shared_miss +
                             "). A gap-filled miss is one pulse that returned nothing, so each must have a time of its own; these would be counted as a single transmitted beam and the leaf area would come out too high. The pulse "
                             "clock the misses were stamped with does not give every cell of the scan's raster its own time: it was fitted to returns whose timestamps do not advance from pulse to pulse, or it came from a saved "
                             "record whose column period is shorter than a column of pulses. Gap-fill the scan from timestamps that identify its pulses, or call deleteHitData(\"timestamp\") and gap-fill again so that "
                             "every return and every miss is its own beam.");
    }
}

std::vector<float> LiDARcloud::calculateSyntheticLeafArea(helios::Context *context) {

    std::vector<uint> UUIDs_all = context->getAllUUIDs();
    const uint N = UUIDs_all.size();
    const uint Ncells = getGridCellCount();

    // Result: which voxel each primitive belongs to (-1 if none)
    std::vector<int> prim_vol(N, -1);

// CPU/OpenMP version of primitive-to-voxel assignment
#pragma omp parallel for
    for (int p = 0; p < static_cast<int>(N); p++) {
        std::vector<helios::vec3> verts = context->getPrimitiveVertices(UUIDs_all[p]);
        helios::vec3 prim_xyz = verts[0]; // Use first vertex

        // Test against each voxel (same logic as calculateHitGridCellCD)
        for (uint c = 0; c < Ncells; c++) {
            helios::vec3 center = getCellCenterUnrotated(c);
            helios::vec3 anchor = getCellGlobalAnchor(c);
            helios::vec3 size = getCellSize(c);
            float rotation = getCellRotationRadians(c);

            // Inverse rotate primitive position if voxel is rotated
            helios::vec3 prim_xyz_rot = prim_xyz;
            if (fabs(rotation) > 1e-6f) {
                prim_xyz_rot = rotatePointAboutLine(prim_xyz - anchor, helios::make_vec3(0, 0, 0), helios::make_vec3(0, 0, 1), -rotation) + anchor;
            }

            // Point-in-AABB test (treating as ray from origin for consistency with GPU kernel)
            helios::vec3 origin_pt = helios::make_vec3(0, 0, 0);
            helios::vec3 direction = prim_xyz_rot - origin_pt;
            direction.normalize();

            // AABB bounds
            float x0 = center.x - 0.5f * size.x;
            float x1 = center.x + 0.5f * size.x;
            float y0 = center.y - 0.5f * size.y;
            float y1 = center.y + 0.5f * size.y;
            float z0 = center.z - 0.5f * size.z;
            float z1 = center.z + 0.5f * size.z;

            // Slab method
            float tx_min = (x0 - origin_pt.x) / direction.x;
            float tx_max = (x1 - origin_pt.x) / direction.x;
            if (tx_min > tx_max)
                std::swap(tx_min, tx_max);

            float ty_min = (y0 - origin_pt.y) / direction.y;
            float ty_max = (y1 - origin_pt.y) / direction.y;
            if (ty_min > ty_max)
                std::swap(ty_min, ty_max);

            float tz_min = (z0 - origin_pt.z) / direction.z;
            float tz_max = (z1 - origin_pt.z) / direction.z;
            if (tz_min > tz_max)
                std::swap(tz_min, tz_max);

            float t0 = std::max({tx_min, ty_min, tz_min});
            float t1 = std::min({tx_max, ty_max, tz_max});

            // Check if primitive is inside voxel
            if (t0 < t1 && t1 > 1e-6f) {
                float T = (prim_xyz_rot - origin_pt).magnitude();
                if (T >= t0 && T <= t1) {
                    prim_vol[p] = c;
                    break; // Found the voxel
                }
            }
        }
    }

    // Sum primitive areas per voxel
    std::vector<float> total_area(Ncells, 0.f);
    for (size_t p = 0; p < N; p++) {
        if (prim_vol[p] >= 0) {
            uint gridcell = prim_vol[p];
            total_area[gridcell] += context->getPrimitiveArea(UUIDs_all[p]);
            context->setPrimitiveData(UUIDs_all[p], "gridCell", gridcell);
        }
    }

    // Per-voxel leaf area to return
    std::vector<float> output_LeafArea(Ncells);
    for (uint v = 0; v < Ncells; v++) {
        output_LeafArea[v] = total_area[v];
    }

    // Annotate each primitive with the total leaf area of its containing voxel. Iterate
    // primitives (indexed 0..N), NOT cells: UUIDs_all is sized by primitive count, so
    // indexing it by a cell index is out of bounds whenever Ncells > N and otherwise maps
    // the wrong UUID to a voxel total.
    for (size_t p = 0; p < N; p++) {
        if (prim_vol[p] >= 0) {
            context->setPrimitiveData(UUIDs_all[p], "synthetic_leaf_area", total_area[prim_vol[p]]);
        }
    }

    return output_LeafArea;
}

namespace {
    //! Detect discrete returns from one pulse's sub-ray hits using an analytic (sparse sum-of-Gaussians) waveform model.
    /**
     * The sorted sub-ray hits are treated as a waveform formed by summing, for each hit, a Gaussian of range-extent
     * \p range_resolution and amplitude (weight * cos). Hits separated by less than \p range_resolution are unresolved and
     * merge into a single return at the energy-weighted range, so two surfaces within one pulse width blend into one
     * "ghost"/"mixed pixel" return at an intermediate range. Each output row is
     * {distance, intensity, nPulseHit, IDmap, echo_width}:
     *   - distance:   energy-weighted mean range of the return's members,
     *   - intensity:  range-normalized echo amplitude = sum(weight*cos) / total_pulse_weight (a fraction of total beam
     *                 energy); an all-miss beam carries the historical sentinel 1.0 and a partial-miss tail 0.0,
     *   - nPulseHit:  integer count of sub-rays in the return,
     *   - IDmap:      primitive identifier (taken from the last member; identifiers are never averaged),
     *   - echo_width: sqrt(range_resolution^2 + weighted range variance), the pulse-width-convolved range spread.
     * \p t_pulse rows are {t, cos, ID, weight} and are sorted in place by range. Returns whose |intensity| is below
     * \p detection_threshold are discarded (miss sentinels are retained so transmitted beams remain available for leaf-area
     * inversion). With \p keep_partial_misses false, the miss sentinel of a pulse that kept a real return is dropped, as a
     * real instrument records nothing for the escaped energy. \p max_returns caps how many returns are reported per pulse: <= 0 means unlimited (report every detected
     * return; the discrete multi-return instrument), while N >= 1 keeps at most N real returns selected by
     * \p single_return_selection (N=1 reproduces classic single-return, N=2 dual-return, etc.). The kept returns are always
     * re-ordered nearest-first. When a pulse produces only misses (a fully transmitted beam) a single miss sentinel is kept
     * regardless of the cap; when real returns exist any miss sentinels are dropped, so a limited-mode pulse reports only
     * real points (matching a real discrete-return instrument).
     */
    std::vector<std::vector<float>> detectReturnsFromSubrays(std::vector<std::vector<float>> &t_pulse, float total_pulse_weight, int Npulse, float range_resolution, float detection_threshold, int max_returns,
                                                             SingleReturnSelection single_return_selection, float miss_distance, bool keep_partial_misses = true) {

        std::vector<std::vector<float>> t_hit;
        if (t_pulse.empty()) {
            return t_hit;
        }

        std::sort(t_pulse.begin(), t_pulse.end(), [](const std::vector<float> &a, const std::vector<float> &b) { return a[0] < b[0]; });

        // Total emitted beam energy used to normalize intensity into an energy fraction. Falls back to the sub-ray count
        // (so equal weights reproduce the historical intensity = sum(cos)/Npulse) if the weight sum is degenerate.
        const float denom = (total_pulse_weight > 0.f) ? total_pulse_weight : float(Npulse);

        // Group sorted sub-ray hits into returns. A hit joins the current return if it lies within range_resolution of the
        // return's first (nearest) member; otherwise it opens a new return. This is the peak-resolution of the waveform:
        // members within one pulse range-extent are unresolved and merge into one (blended) return.
        size_t i = 0;
        while (i < t_pulse.size()) {
            const float t0 = t_pulse[i][0];
            double sum_w = 0.0, sum_wt = 0.0, sum_wt2 = 0.0, sum_wcos = 0.0;
            int count = 0;
            float lastID = t_pulse[i][2];
            size_t j = i;
            while (j < t_pulse.size() && (t_pulse[j][0] - t0) <= range_resolution) {
                const float t = t_pulse[j][0];
                const float cosval = t_pulse[j][1];
                const float w = t_pulse[j][3];
                sum_w += w;
                sum_wt += double(w) * t;
                sum_wt2 += double(w) * double(t) * t;
                sum_wcos += double(w) * cosval;
                lastID = t_pulse[j][2];
                count++;
                j++;
            }
            i = j;

            const bool is_miss = (t0 >= 0.98f * miss_distance);
            const float distance = (sum_w > 0.0) ? float(sum_wt / sum_w) : t0;
            float intensity;
            float echo_width;
            if (is_miss) {
                // Pure-miss cluster (misses sit at miss_distance and never group with real hits). Preserve the historical
                // sentinel: a fully transmitted beam (every sub-ray missed) is flagged with intensity 1, a partial-miss tail 0.
                intensity = (count == Npulse) ? 1.0f : 0.0f;
                echo_width = 0.f;
            } else {
                intensity = float(sum_wcos / denom);
                double var = (sum_w > 0.0) ? (sum_wt2 / sum_w - double(distance) * distance) : 0.0;
                if (var < 0.0) {
                    var = 0.0; // guard against round-off for a single-member return
                }
                echo_width = sqrtf(range_resolution * range_resolution + float(var));
            }

            t_hit.push_back({distance, intensity, float(count), lastID, echo_width});
        }

        // Detection threshold (noise floor): discard real returns whose echo amplitude is too weak to be detected. Miss
        // sentinels are always retained so transmitted beams remain recorded for leaf-area inversion.
        if (detection_threshold > 0.f) {
            std::vector<std::vector<float>> kept;
            kept.reserve(t_hit.size());
            for (const auto &h: t_hit) {
                const bool h_is_miss = (h[0] >= 0.98f * miss_distance);
                if (h_is_miss || fabsf(h[1]) >= detection_threshold) {
                    kept.push_back(h);
                }
            }
            t_hit.swap(kept);
        }

        // A real instrument records only the returns it detects: the energy that escaped a partly intercepted pulse leaves
        // no point. Unless partial misses are requested, drop the miss sentinel of any pulse that kept a real return (a
        // pulse whose returns all fell below the detection threshold keeps its miss and reads as transmitted).
        if (!keep_partial_misses) {
            const bool any_real = std::any_of(t_hit.begin(), t_hit.end(), [&](const std::vector<float> &h) { return h[0] < 0.98f * miss_distance; });
            if (any_real) {
                t_hit.erase(std::remove_if(t_hit.begin(), t_hit.end(), [&](const std::vector<float> &h) { return h[0] >= 0.98f * miss_distance; }), t_hit.end());
            }
        }

        // Limited-return mode (max_returns >= 1): keep at most max_returns real returns per pulse, selected by the policy.
        // max_returns <= 0 is unlimited (discrete multi-return): every detected return is reported, including any miss
        // sentinel alongside real returns, so this path is left untouched. For the limited case the kept real returns are
        // re-ordered nearest-first so the downstream target_index assignment stays in range order. Miss handling: a pulse
        // with no real return keeps a single miss sentinel (a transmitted beam, needed for leaf-area inversion); a pulse
        // with real returns drops the miss sentinel so only real points are reported (matching a real discrete instrument).
        // The SINGLE_RETURN_STRONGEST_PLUS_LAST policy is special: it reports the strongest-plus-last pair (1 or 2 returns)
        // and ignores max_returns entirely.
        if (max_returns > 0) {
            std::vector<size_t> real_idx;
            real_idx.reserve(t_hit.size());
            for (size_t k = 0; k < t_hit.size(); k++) {
                const bool h_is_miss = (t_hit[k][0] >= 0.98f * miss_distance);
                if (!h_is_miss) {
                    real_idx.push_back(k);
                }
            }

            if (real_idx.empty()) {
                // No real return: keep exactly the first (nearest) miss sentinel so the transmitted beam is still recorded.
                if (t_hit.size() > 1) {
                    std::vector<std::vector<float>> only_miss{t_hit[0]};
                    t_hit.swap(only_miss);
                }
            } else if (single_return_selection == SINGLE_RETURN_STRONGEST_PLUS_LAST) {
                // Strongest-plus-last dual return: keep the strongest echo and the last (farthest) return of the pulse,
                // deduplicated to one point when they coincide. This is "pick these two specific returns", not a top-N
                // ranking, so it bypasses the partial_sort path and ignores max_returns (it yields 1 or 2 returns).
                // real_idx is ascending by range, so its last entry is the farthest (last) return.
                const size_t last_idx = real_idx.back();
                size_t strongest_idx = real_idx.front();
                for (const size_t k: real_idx) {
                    if (fabsf(t_hit[k][1]) > fabsf(t_hit[strongest_idx][1])) {
                        strongest_idx = k;
                    }
                }
                std::vector<size_t> ranked;
                if (strongest_idx == last_idx) {
                    ranked = {last_idx}; // strongest IS the last return: report a single point, not a doubled one.
                } else {
                    ranked = {strongest_idx, last_idx};
                    // Re-order the kept pair nearest-first so target_index downstream stays in range order.
                    std::sort(ranked.begin(), ranked.end(), [&](size_t a, size_t b) { return t_hit[a][0] < t_hit[b][0]; });
                }
                std::vector<std::vector<float>> kept;
                kept.reserve(ranked.size());
                for (const size_t k: ranked) {
                    kept.push_back(t_hit[k]);
                }
                t_hit.swap(kept);
            } else {
                std::vector<size_t> ranked = real_idx; // misses are never selectable
                if (int(ranked.size()) > max_returns) {
                    // Rank the real returns by the selection policy and keep the strongest/nearest/farthest max_returns.
                    auto better = [&](size_t a, size_t b) {
                        if (single_return_selection == SINGLE_RETURN_STRONGEST) {
                            return fabsf(t_hit[a][1]) > fabsf(t_hit[b][1]);
                        } else if (single_return_selection == SINGLE_RETURN_FIRST) {
                            return t_hit[a][0] < t_hit[b][0];
                        } else { // SINGLE_RETURN_LAST
                            return t_hit[a][0] > t_hit[b][0];
                        }
                    };
                    std::partial_sort(ranked.begin(), ranked.begin() + max_returns, ranked.end(), better);
                    ranked.resize(size_t(max_returns));
                    // Re-order the kept subset nearest-first so target_index downstream stays in range order.
                    std::sort(ranked.begin(), ranked.end(), [&](size_t a, size_t b) { return t_hit[a][0] < t_hit[b][0]; });
                }
                // ranked now holds the kept real returns in ascending range order (real_idx was already ascending).
                std::vector<std::vector<float>> kept;
                kept.reserve(ranked.size());
                for (const size_t k: ranked) {
                    kept.push_back(t_hit[k]);
                }
                t_hit.swap(kept);
            }
        }

        return t_hit;
    }
} // namespace

void LiDARcloud::syntheticScan(helios::Context *context) {
    syntheticScan(context, 1, 0, false, false, true);
}

void LiDARcloud::syntheticScan(helios::Context *context, bool append) {
    syntheticScan(context, 1, 0, false, false, append);
}

void LiDARcloud::syntheticScan(helios::Context *context, bool scan_grid_only, bool record_misses) {
    syntheticScan(context, 1, 0, scan_grid_only, record_misses, true);
}

void LiDARcloud::syntheticScan(helios::Context *context, bool scan_grid_only, bool record_misses, bool append) {
    syntheticScan(context, 1, 0, scan_grid_only, record_misses, append);
}

void LiDARcloud::syntheticScan(helios::Context *context, int rays_per_pulse, float pulse_distance_threshold) {
    syntheticScan(context, rays_per_pulse, pulse_distance_threshold, false, false, true);
}

void LiDARcloud::syntheticScan(helios::Context *context, int rays_per_pulse, float pulse_distance_threshold, bool append) {
    syntheticScan(context, rays_per_pulse, pulse_distance_threshold, false, false, append);
}

void LiDARcloud::syntheticScan(helios::Context *context, int rays_per_pulse, float pulse_distance_threshold, bool scan_grid_only, bool record_misses) {
    syntheticScan(context, rays_per_pulse, pulse_distance_threshold, scan_grid_only, record_misses, true);
}

void LiDARcloud::syntheticScan(helios::Context *context, int rays_per_pulse, float pulse_distance_threshold, ReturnMode return_mode, bool scan_grid_only, bool record_misses, bool append) {
    // Apply the requested return mode to every scan for the duration of this call, then restore the stored per-scan values.
    // The master implementation below reads the return mode (and the other waveform parameters) from each scan's metadata,
    // so this lets a caller select the mode at the call site without permanently mutating the scan configuration.
    std::vector<ReturnMode> saved_modes(scans.size());
    for (size_t s = 0; s < scans.size(); s++) {
        saved_modes[s] = scans[s].returnMode;
        scans[s].returnMode = return_mode;
    }
    syntheticScan(context, rays_per_pulse, pulse_distance_threshold, scan_grid_only, record_misses, append);
    for (size_t s = 0; s < scans.size(); s++) {
        scans[s].returnMode = saved_modes[s];
    }
}

void LiDARcloud::syntheticScan(helios::Context *context, int rays_per_pulse, float pulse_distance_threshold, bool scan_grid_only, bool record_misses, bool append) {

    // Clear existing hit data if not appending
    if (!append) {
        clearHits();
        hitgridcellcomputed = false;
        triangulationcomputed = false;
    }

    int Npulse;
    if (rays_per_pulse < 1) {
        Npulse = 1;
    } else {
        Npulse = rays_per_pulse;
    }

    if (printmessages) {
        if (Npulse > 1) {
            std::cout << "Performing multi-return synthetic LiDAR scan..." << std::endl;
        } else {
            std::cout << "Performing single-return synthetic LiDAR scan..." << std::endl;
        }
    }

    if (getScanCount() == 0) {
        std::cout << "WARNING (syntheticScan): No scans added to the point cloud. Exiting.." << std::endl;
        return;
    }

    // Ray-tracer no-hit threshold: a traced ray that intersects nothing returns this t value
    // (see performUnifiedRayTracing). Used below to classify whether a beam hit a primitive.
    // This is NOT where miss points are placed in the cloud (that is LIDAR_MISS_DISTANCE).
    float miss_distance = LIDAR_RAYTRACE_MISS_T;

    helios::vec3 bb_center;
    helios::vec3 bb_size;

    if (scan_grid_only == false) {

        // Determine bounding box for Context geometry
        helios::vec2 xbounds, ybounds, zbounds;
        context->getDomainBoundingBox(xbounds, ybounds, zbounds);

        // When misses are recorded, also enclose the voxel grid. A pulse that crosses a voxel beside the geometry is a
        // transmission event for that voxel, which the leaf-area inversion needs; culling against the geometry alone would
        // drop it whenever the grid extends past the geometry (e.g. a grid with a margin around a crown). A Context with no
        // geometry is left alone: no pulse hits its bounding box, and every pulse is then recorded as a miss below.
        if (record_misses && getGridCellCount() > 0 && context->getPrimitiveCount() > 0) {
            helios::vec3 grid_min, grid_max;
            getGridBoundingBox(grid_min, grid_max);
            xbounds = helios::make_vec2(std::min(xbounds.x, grid_min.x), std::max(xbounds.y, grid_max.x));
            ybounds = helios::make_vec2(std::min(ybounds.x, grid_min.y), std::max(ybounds.y, grid_max.y));
            zbounds = helios::make_vec2(std::min(zbounds.x, grid_min.z), std::max(zbounds.y, grid_max.z));
        }

        bb_center = helios::make_vec3(xbounds.x + 0.5 * (xbounds.y - xbounds.x), ybounds.x + 0.5 * (ybounds.y - ybounds.x), zbounds.x + 0.5 * (zbounds.y - zbounds.x));
        bb_size = helios::make_vec3(xbounds.y - xbounds.x, ybounds.y - ybounds.x, zbounds.y - zbounds.x);

        // Pad any degenerate (zero-extent) axis so the AABB slab cull does not reject every ray for planar/flat
        // scene geometry (e.g. a single patch or a flat wall with no thickness). A zero-thickness axis forces the
        // slab test's entry and exit parameters to coincide (t0 == t1), failing the strict t0 < t1 test below for
        // any ray actually pointing at the plane. Giving the axis a tiny finite thickness keeps the slab test (and
        // its 1/ray_dir division for axis-aligned rays) well-conditioned without affecting non-degenerate geometry.
        const float bb_pad = 1e-4f;
        if (bb_size.x < bb_pad)
            bb_size.x = bb_pad;
        if (bb_size.y < bb_pad)
            bb_size.y = bb_pad;
        if (bb_size.z < bb_pad)
            bb_size.z = bb_pad;

    } else {

        // Determine bounding box for voxels instead of whole domain
        helios::vec3 boxmin, boxmax;
        getGridBoundingBox(boxmin, boxmax);
        bb_center = helios::make_vec3(boxmin.x + 0.5 * (boxmax.x - boxmin.x), boxmin.y + 0.5 * (boxmax.y - boxmin.y), boxmin.z + 0.5 * (boxmax.z - boxmin.z));
        bb_size = helios::make_vec3(boxmax.x - boxmin.x, boxmax.y - boxmin.y, boxmax.z - boxmin.z);

        // Pad any degenerate (zero-extent) axis so the AABB slab cull does not reject every ray for a single-layer
        // (flat) voxel grid. See the matching note in the domain-bounding-box branch above.
        const float bb_pad = 1e-4f;
        if (bb_size.x < bb_pad)
            bb_size.x = bb_pad;
        if (bb_size.y < bb_pad)
            bb_size.y = bb_pad;
        if (bb_size.z < bb_pad)
            bb_size.z = bb_pad;
    }

    // get geometry information and copy to GPU

    size_t c = 0;

    std::map<std::string, int> textures;
    std::map<std::string, helios::int2> texture_size;
    std::map<std::string, std::vector<std::vector<bool>>> texture_data;
    int tID = 0;

    std::vector<uint> UUIDs_all = context->getAllUUIDs();

    std::vector<uint> ID_mapping;

    //----- PATCHES ----- //

    // figure out how many patches
    size_t Npatches = 0;
    for (int p = 0; p < UUIDs_all.size(); p++) {
        if (context->getPrimitiveType(UUIDs_all.at(p)) == helios::PRIMITIVE_TYPE_PATCH) {
            Npatches++;
        }
    }

    ID_mapping.resize(Npatches);

    helios::vec3 *patch_vertex = (helios::vec3 *) malloc(4 * Npatches * sizeof(helios::vec3)); // allocate host memory
    int *patch_textureID = (int *) malloc(Npatches * sizeof(int)); // allocate host memory
    helios::vec2 *patch_uv = (helios::vec2 *) malloc(2 * Npatches * sizeof(helios::vec2)); // allocate host memory

    c = 0;
    for (int p = 0; p < UUIDs_all.size(); p++) {
        uint UUID = UUIDs_all.at(p);
        if (context->getPrimitiveType(UUID) == helios::PRIMITIVE_TYPE_PATCH) {
            std::vector<helios::vec3> verts = context->getPrimitiveVertices(UUID);
            patch_vertex[4 * c] = verts.at(0);
            patch_vertex[4 * c + 1] = verts.at(1);
            patch_vertex[4 * c + 2] = verts.at(2);
            patch_vertex[4 * c + 3] = verts.at(3);

            ID_mapping.at(c) = UUIDs_all.at(p);

            if (!context->getPrimitiveTextureFile(UUID).empty() && context->primitiveTextureHasTransparencyChannel(UUID)) {
                std::string tex = context->getPrimitiveTextureFile(UUID);
                std::map<std::string, int>::iterator it = textures.find(tex);
                if (it != textures.end()) { // texture already exits
                    patch_textureID[c] = textures.at(tex);
                } else { // new texture
                    patch_textureID[c] = tID;
                    textures[tex] = tID;
                    helios::int2 tsize = context->getPrimitiveTextureSize(UUID);
                    texture_size[tex] = helios::make_int2(tsize.x, tsize.y);
                    texture_data[tex] = *context->getPrimitiveTextureTransparencyData(UUID);
                    tID++;
                }

                std::vector<helios::vec2> uv = context->getPrimitiveTextureUV(UUID);
                if (uv.size() == 4) { // custom uv coordinates
                    patch_uv[2 * c] = uv.at(1);
                    patch_uv[2 * c + 1] = uv.at(3);
                } else { // default uv coordinates
                    patch_uv[2 * c] = helios::make_vec2(0, 0);
                    patch_uv[2 * c + 1] = helios::make_vec2(1, 1);
                }

            } else {
                patch_textureID[c] = -1;
            }

            c++;
        }
    }

    // GPU allocations removed - performUnifiedRayTracing uses CollisionDetection instead

    //----- TRIANGLES ----- //

    // figure out how many triangles
    size_t Ntriangles = 0;
    for (int p = 0; p < UUIDs_all.size(); p++) {
        if (context->getPrimitiveType(UUIDs_all.at(p)) == helios::PRIMITIVE_TYPE_TRIANGLE) {
            Ntriangles++;
        }
    }

    ID_mapping.resize(Npatches + Ntriangles);

    helios::vec3 *tri_vertex = (helios::vec3 *) malloc(3 * Ntriangles * sizeof(helios::vec3)); // allocate host memory
    int *tri_textureID = (int *) malloc(Ntriangles * sizeof(int)); // allocate host memory
    helios::vec2 *tri_uv = (helios::vec2 *) malloc(3 * Ntriangles * sizeof(helios::vec2)); // allocate host memory

    c = 0;
    for (int p = 0; p < UUIDs_all.size(); p++) {
        uint UUID = UUIDs_all.at(p);
        if (context->getPrimitiveType(UUID) == helios::PRIMITIVE_TYPE_TRIANGLE) {
            std::vector<helios::vec3> verts = context->getPrimitiveVertices(UUID);
            tri_vertex[3 * c] = verts.at(0);
            tri_vertex[3 * c + 1] = verts.at(1);
            tri_vertex[3 * c + 2] = verts.at(2);

            ID_mapping.at(Npatches + c) = UUIDs_all.at(p);

            if (!context->getPrimitiveTextureFile(UUID).empty() && context->primitiveTextureHasTransparencyChannel(UUID)) {
                std::string tex = context->getPrimitiveTextureFile(UUID);
                std::map<std::string, int>::iterator it = textures.find(tex);
                if (it != textures.end()) { // texture already exits
                    tri_textureID[c] = textures.at(tex);
                } else { // new texture
                    tri_textureID[c] = tID;
                    textures[tex] = tID;
                    helios::int2 tsize = context->getPrimitiveTextureSize(UUID);
                    texture_size[tex] = helios::make_int2(tsize.x, tsize.y);
                    texture_data[tex] = *context->getPrimitiveTextureTransparencyData(UUID);
                    tID++;
                }

                std::vector<helios::vec2> uv = context->getPrimitiveTextureUV(UUID);
                assert(uv.size() == 3);
                tri_uv[3 * c] = uv.at(0);
                tri_uv[3 * c + 1] = uv.at(1);
                tri_uv[3 * c + 2] = uv.at(2);

            } else {
                tri_textureID[c] = -1;
            }

            c++;
        }
    }

    // GPU allocations removed - performUnifiedRayTracing uses CollisionDetection instead

    // transfer texture data to GPU
    const int Ntextures = textures.size();

    helios::int2 masksize_max = helios::make_int2(0, 0);
    for (std::map<std::string, helios::int2>::iterator it = texture_size.begin(); it != texture_size.end(); ++it) {
        if (it->second.x > masksize_max.x) {
            masksize_max.x = it->second.x;
        }
        if (it->second.y > masksize_max.y) {
            masksize_max.y = it->second.y;
        }
    }

    bool *maskdata = (bool *) malloc(Ntextures * masksize_max.x * masksize_max.y * sizeof(bool)); // allocate host memory
    helios::int2 *masksize = (helios::int2 *) malloc(Ntextures * sizeof(helios::int2)); // allocate host memory

    for (std::map<std::string, helios::int2>::iterator it = texture_size.begin(); it != texture_size.end(); ++it) {
        std::string texture_file = it->first;

        int ID = textures.at(texture_file);

        masksize[ID] = it->second;

        int ind = 0;
        for (int j = 0; j < masksize_max.y; j++) {
            for (int i = 0; i < masksize_max.x; i++) {

                if (i < texture_size.at(texture_file).x && j < texture_size.at(texture_file).y) {
                    maskdata[ID * masksize_max.x * masksize_max.y + ind] = texture_data.at(texture_file).at(j).at(i);
                } else {
                    maskdata[ID * masksize_max.x * masksize_max.y + ind] = false;
                }
                ind++;
            }
        }
    }

    // GPU allocations removed - texture data no longer copied to GPU

    // Per-scan cache of decoded texture RGB pixel maps for sampling hit colors.
    // Row 0 is the top of the texture (matches readPNG/readJPEG storage); UV y=0 is the bottom.
    struct TextureColorMap {
        uint width = 0;
        uint height = 0;
        std::vector<helios::RGBcolor> pixels;
    };
    std::map<std::string, TextureColorMap> texture_color_cache;

    auto load_texture_colors = [&](const std::string &filename) -> const TextureColorMap & {
        auto it = texture_color_cache.find(filename);
        if (it != texture_color_cache.end()) {
            return it->second;
        }
        TextureColorMap entry;
        std::string ext;
        size_t dot = filename.find_last_of('.');
        if (dot != std::string::npos) {
            ext = filename.substr(dot);
            for (char &ch: ext) {
                ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            }
        }
        if (ext == ".png") {
            std::vector<helios::RGBAcolor> rgba;
            helios::readPNG(filename, entry.width, entry.height, rgba);
            entry.pixels.resize(rgba.size());
            for (size_t i = 0; i < rgba.size(); i++) {
                entry.pixels[i] = helios::make_RGBcolor(rgba[i].r, rgba[i].g, rgba[i].b);
            }
        } else if (ext == ".jpg" || ext == ".jpeg") {
            helios::readJPEG(filename, entry.width, entry.height, entry.pixels);
        }
        return texture_color_cache.emplace(filename, std::move(entry)).first->second;
    };

    auto sample_hit_color = [&](uint UUID, const helios::vec3 &hit_pos) -> helios::RGBcolor {
        const std::string tex_file = context->getPrimitiveTextureFile(UUID);
        if (tex_file.empty() || context->isPrimitiveTextureColorOverridden(UUID)) {
            return context->getPrimitiveColor(UUID);
        }
        const TextureColorMap &tex = load_texture_colors(tex_file);
        if (tex.pixels.empty()) {
            return context->getPrimitiveColor(UUID);
        }

        std::vector<helios::vec3> verts = context->getPrimitiveVertices(UUID);
        std::vector<helios::vec2> uvs = context->getPrimitiveTextureUV(UUID);
        helios::vec2 uv;

        helios::PrimitiveType ptype = context->getPrimitiveType(UUID);
        if (ptype == helios::PRIMITIVE_TYPE_PATCH) {
            // Patch corners are (BL, BR, TR, TL); project the hit onto the (BL->BR, BL->TL) basis.
            helios::vec3 e1 = verts[1] - verts[0];
            helios::vec3 e2 = verts[3] - verts[0];
            helios::vec3 d = hit_pos - verts[0];
            float e1_sq = e1 * e1;
            float e2_sq = e2 * e2;
            float s_param = (e1_sq > 0.f) ? (d * e1) / e1_sq : 0.f;
            float t_param = (e2_sq > 0.f) ? (d * e2) / e2_sq : 0.f;
            if (s_param < 0.f)
                s_param = 0.f;
            else if (s_param > 1.f)
                s_param = 1.f;
            if (t_param < 0.f)
                t_param = 0.f;
            else if (t_param > 1.f)
                t_param = 1.f;
            if (uvs.size() == 4) {
                uv = (1.f - s_param) * (1.f - t_param) * uvs[0] + s_param * (1.f - t_param) * uvs[1] + s_param * t_param * uvs[2] + (1.f - s_param) * t_param * uvs[3];
            } else {
                uv = helios::make_vec2(s_param, t_param);
            }
        } else if (ptype == helios::PRIMITIVE_TYPE_TRIANGLE && uvs.size() == 3) {
            helios::vec3 e1 = verts[1] - verts[0];
            helios::vec3 e2 = verts[2] - verts[0];
            helios::vec3 d = hit_pos - verts[0];
            float dot11 = e1 * e1;
            float dot12 = e1 * e2;
            float dot22 = e2 * e2;
            float dot1d = e1 * d;
            float dot2d = e2 * d;
            float denom = dot11 * dot22 - dot12 * dot12;
            if (std::fabs(denom) < 1e-20f) {
                return context->getPrimitiveColor(UUID);
            }
            float inv_denom = 1.f / denom;
            float beta = (dot22 * dot1d - dot12 * dot2d) * inv_denom;
            float gamma = (dot11 * dot2d - dot12 * dot1d) * inv_denom;
            uv = uvs[0] + beta * (uvs[1] - uvs[0]) + gamma * (uvs[2] - uvs[0]);
        } else {
            return context->getPrimitiveColor(UUID);
        }

        // Wrap UV into [0,1) so repeat-style mappings sample correctly.
        uv.x -= std::floor(uv.x);
        uv.y -= std::floor(uv.y);

        int px = static_cast<int>(uv.x * static_cast<float>(tex.width));
        if (px < 0)
            px = 0;
        if (px >= static_cast<int>(tex.width))
            px = static_cast<int>(tex.width) - 1;
        // Pixel rows: 0 at top, height-1 at bottom; UV y=0 at bottom.
        int py = static_cast<int>((1.f - uv.y) * static_cast<float>(tex.height));
        if (py < 0)
            py = 0;
        if (py >= static_cast<int>(tex.height))
            py = static_cast<int>(tex.height) - 1;
        return tex.pixels[static_cast<size_t>(py) * tex.width + static_cast<size_t>(px)];
    };

    helios::WarningAggregator scan_warnings;
    scan_warnings.setEnabled(printmessages);

    helios::ProgressBar progress_bar(getScanCount(), 50, getScanCount() > 1 && printmessages, "Synthetic scan");
    if (progress_callback) {
        progress_bar.setCallback(progress_callback);
    }

    if (synthetic_scan_progress != nullptr) {
        *synthetic_scan_progress = 0;
    }

    for (int s = 0; s < getScanCount(); s++) {

        // Surface the current scan index on the caller-registered polling counter (if any) at the very top of the loop,
        // before any early-continue, so a host thread watching it advances even for scans whose rays miss the scene.
        if (synthetic_scan_progress != nullptr) {
            *synthetic_scan_progress = s;
        }

        // Report progress at the start of each scan iteration. Using the absolute step (number of scans already
        // completed) keeps the callback firing on every code path through the loop body, including the early
        // "no rays hit the bounding box" continue below; finish() after the loop clamps the bar to 100%.
        progress_bar.update(static_cast<size_t>(s));

        // RETURN_MODE_MULTI reports every detected return, so a return cap stored on a MULTI scan has no effect. Say so
        // rather than silently producing an unlimited-return cloud for a caller who set the cap expecting an N-echo
        // instrument (which is RETURN_MODE_SINGLE + maxReturns N + SINGLE_RETURN_FIRST). Checked here, at scan time, so it
        // sees the effective mode (including a per-call return-mode override) whatever order the setters were called in.
        if (Npulse > 1 && scans.at(s).returnMode == RETURN_MODE_MULTI && scans.at(s).maxReturns != 1) {
            scan_warnings.addWarning("multi_return_cap_ignored", "Scan #" + std::to_string(s) + " has maxReturns = " + std::to_string(scans.at(s).maxReturns) +
                                                                     ", which is ignored because its return mode is RETURN_MODE_MULTI (every detected return is reported). To model an N-echo instrument, "
                                                                     "use setScanReturnMode(RETURN_MODE_SINGLE) with setScanMaxReturns(N) and setScanSingleReturnSelection(SINGLE_RETURN_FIRST).");
        }

        helios::vec3 scan_origin = getScanOrigin(s);

        int Ntheta = getScanSizeTheta(s);
        int Nphi = getScanSizePhi(s);

        helios::vec2 thetarange = getScanRangeTheta(s);
        float thetamin = thetarange.x;
        float thetamax = thetarange.y;
        helios::vec2 phirange = getScanRangePhi(s);
        float phimin = phirange.x;
        float phimax = phirange.y;

        std::vector<std::string> column_format = getScanColumnFormat(s);

        // Global scanner orientation. This models the full roll/pitch/yaw pose of a real terrestrial scanner:
        //   - roll and pitch are the residual tilt of the scanner spin axis reported by the dual-axis inclinometer,
        //   - the azimuth offset is the compass heading (yaw) of the instrument about the local vertical.
        // The orientation rotates the entire fan of ray directions about the scanner origin using right-hand-rule
        // rotations, matching the right-handed, Z-up body frame used by commercial scanners (e.g. RIEGL SOCS).
        // The azimuth offset is a right-hand rotation about the world +z axis applied on top of the azimuth sweep; the
        // roll/pitch body axes are defined relative to the scan's azimuth-zero (phiMin) facing direction and rotate with
        // that heading:
        //   - the body "forward" axis is the horizontal projection of the phiMin scan direction, after the azimuth offset (Y_body),
        //   - the body "lateral" (right) axis completes the right-handed frame (X_body = Y_body x Z),
        //   - roll  = right-hand rotation about X_body (the lateral axis),
        //   - pitch = right-hand rotation about Y_body (the forward / azimuth-zero axis).
        // The rotation order is yaw (azimuth) first, then pitch, then roll. A level, north-facing scanner has
        // roll = pitch = azimuth = 0. When phiMin - azimuth = 0 the azimuth-zero direction is +y, so X_body = +x and
        // Y_body = +y (tilt reduces to roll about world-x, pitch about world-y).
        float scanTiltRoll = getScanTiltRoll(s);
        float scanTiltPitch = getScanTiltPitch(s);
        float scanAzimuthOffset = getScanAzimuthOffset(s);
        bool apply_azimuth = (scanAzimuthOffset != 0.f);
        bool apply_tilt = (scanTiltRoll != 0.f || scanTiltPitch != 0.f);
        const helios::vec3 tilt_pivot = helios::make_vec3(0, 0, 0); // rotate directions about the origin (pure rotation of the unit vector)
        const helios::vec3 vertical_axis = helios::make_vec3(0.f, 0.f, 1.f); // world +z: azimuth (yaw) rotation axis
        // Body frame from the azimuth-zero (phiMin) direction, offset by the scanner heading. sphere2cart with zero
        // elevation gives the horizontal heading; the azimuth offset then rotates that heading about world +z by the
        // SAME right-hand rotation applied to the ray directions below. Because phi is measured CW-from-+y while the
        // offset is a CCW (right-hand) rotation about +z, advancing the heading by the offset SUBTRACTS it from the
        // phi-angle: rotating (sin phiMin, cos phiMin) CCW by az gives (sin(phiMin-az), cos(phiMin-az)). Using +az here
        // reflected the body frame about the un-offset heading, so any tilt leaned the wrong way once a heading was set.
        const float heading = phimin - scanAzimuthOffset;
        const helios::vec3 forward_axis = helios::make_vec3(sinf(heading), cosf(heading), 0.f); // Y_body: azimuth-zero heading (after offset)
        const helios::vec3 lateral_axis = helios::make_vec3(cosf(heading), -sinf(heading), 0.f); // X_body = Y_body x (0,0,1)

        // Scan pattern determines how the (theta-index, phi-index) grid maps to zenith angles. For a raster scan the zenith is
        // uniformly spaced over [thetamin,thetamax]; for a spinning multibeam scan each theta-index is a laser channel fired at
        // its own fixed (generally non-uniform) zenith angle. Both patterns share the same azimuth sweep and grid storage.
        const ScanMetadata &scan = scans.at(s);
        const bool spinning_multibeam = (scan.scanPattern == SCAN_PATTERN_SPINNING_MULTIBEAM);
        // A Risley-prism (Livox-style rosette) scan is non-separable: each column is one pulse whose body-frame direction comes
        // from the rotating prism optics at that pulse's time. It is stored as a single row (Ntheta=1), so the (i,j) loop below
        // visits one direction per column; the per-pulse direction replaces the raster/spinning theta-phi computation.
        const bool risley = (scan.scanPattern == SCAN_PATTERN_RISLEY_PRISM);

        // Moving-platform support: when the scan carries a 6-DOF trajectory (see addScanMoving), each grid cell's pulse has
        // its own acquisition time, emission origin, and orientation. The pulse time is t = t0 + ordinal*pulse_period, where
        // the pulse ordinal is the cell's position in the firing sequence (ordinal = Ntheta*j + i), matching the value written
        // to data["timestamp"]. For static scans is_moving is false, pulse_period defaults to 1.0 and t0 to 0.0, so the
        // timestamp equals the historical pulse ordinal and the per-cell origin equals the single static scan_origin.
        const bool is_moving = scan.isMoving;
        const double pulse_period = scan.pulse_period;
        const double pulse_t0 = scan.t0;
        // Fixed sensor boresight misalignment (body frame), applied to every beam direction before the platform quaternion.
        const helios::vec4 boresight_quat = quat_from_rpy(scan.boresight_rpy.x, scan.boresight_rpy.y, scan.boresight_rpy.z);

        std::vector<helios::vec3> raydir;
        raydir.resize(Ntheta * Nphi);

        // Per-cell beam emission origin. For static scans every entry is scan_origin (preserving the original single-origin
        // behavior); for moving scans each entry is the platform pose origin at that pulse's time.
        std::vector<helios::vec3> raygrid_origin;
        raygrid_origin.resize(Ntheta * Nphi, scan_origin);

        // Inclusive endpoint sampling: Nphi/Ntheta samples spanning [phimin,phimax] / [thetamin,thetamax].
        // Guard the (N-1) denominator so a single-row/column scan (N==1) samples once at the minimum angle
        // instead of dividing by zero and producing NaN ray directions.
        // A continuously-spinning multibeam scan samples a periodic azimuth: the columns are uniformly spaced with no
        // duplicated wrap column, so dphi = (phimax-phimin)/Nphi (exclusive endpoint). A raster scan samples inclusive
        // endpoints (dphi = (phimax-phimin)/(Nphi-1)); dphi is the column-to-column azimuth step and also sets the
        // continuous-azimuth drift applied within each column below. ScanMetadata::rc2direction()/direction2rc() branch
        // on the scan pattern the same way, so the nominal (row,column) grid mapping matches the directions emitted here.
        const float dphi = spinning_multibeam ? (phimax - phimin) / float(Nphi) : ((Nphi > 1) ? (phimax - phimin) / float(Nphi - 1) : 0.f);
        const float dtheta = (Ntheta > 1) ? (thetamax - thetamin) / float(Ntheta - 1) : 0.f;

        // Continuous-azimuth (skewed-column) raster sweep. A real terrestrial scanner sweeps the beam vertically with a fast
        // mirror while the entire head rotates continuously in azimuth, so the azimuth advances during each zenith sweep and the
        // zenith columns are slightly skewed (tilted) rather than perfectly vertical. We model this for the raster pattern by
        // drifting the azimuth across the inner (zenith) loop: over one full column (i = 0..Ntheta-1) the azimuth advances by
        // exactly one column step dphi, so row i of column j ends where row 0 of column j+1 begins (seamless continuous rotation,
        // no azimuth gaps or overlap). The per-row increment is therefore dphi/Ntheta. This drift is intentionally NOT reflected
        // in the nominal ScanMetadata::rc2direction()/direction2rc() grid mapping: it is sub-cell (dphi/Ntheta per step) and
        // hit-point binning uses the nominal grid. The skew is disabled for spinning multibeam (all channels in a column fire at
        // one azimuth; azimuth steps between firings) and for Risley (non-separable, no zenith/azimuth grid).
        const float dphi_per_row = (!spinning_multibeam && !risley && Ntheta > 0) ? dphi / float(Ntheta) : 0.f;

        for (uint j = 0; j < Nphi; j++) {
            float phi = phimin + float(j) * dphi;
            for (uint i = 0; i < Ntheta; i++) {
                helios::vec3 dir;
                if (risley) {
                    // Body-frame beam direction from the rotating prism optics at this pulse's time. With Ntheta=1 the column j
                    // is the pulse index; the direction then flows into the same is_moving composition as every other pattern.
                    dir = risleyBodyDirection(scan, j);
                } else {
                    float theta_z = spinning_multibeam ? scan.beamZenithAngles.at(i) : (thetamin + float(i) * dtheta);
                    float theta_elev = 0.5f * M_PI - theta_z;
                    // Skewed azimuth for the raster sweep (dphi_per_row is zero for spinning multibeam, leaving fixed-azimuth columns).
                    float phi_skew = phi + float(i) * dphi_per_row;
                    dir = sphere2cart(helios::make_SphericalCoord(1.f, theta_elev, phi_skew));
                }
                if (is_moving) {
                    // Trajectory-driven pose. The static scanTilt is not applied here (addScanMoving requires it to be zero):
                    // attitude is composed as dir_world = R(quat) * R(boresight) * dir_body, and the origin includes the lever arm.
                    const size_t ordinal = size_t(Ntheta) * j + i;
                    const double t = pulse_t0 + double(ordinal) * pulse_period;
                    helios::vec3 pos;
                    helios::vec4 quat;
                    scan.poseAt(t, pos, quat);
                    helios::vec3 dir_body = quat_rotate(boresight_quat, dir);
                    dir = quat_rotate(quat, dir_body);
                    dir.normalize();
                    raygrid_origin.at(Ntheta * j + i) = pos + quat_rotate(quat, scan.lever_arm);
                } else {
                    if (apply_azimuth) {
                        dir = rotatePointAboutLine(dir, tilt_pivot, vertical_axis, scanAzimuthOffset); // yaw about the world +z axis (heading offset)
                    }
                    if (apply_tilt) {
                        dir = rotatePointAboutLine(dir, tilt_pivot, lateral_axis, scanTiltRoll); // roll about the lateral (X_body) axis
                        dir = rotatePointAboutLine(dir, tilt_pivot, forward_axis, scanTiltPitch); // pitch about the forward (Y_body) axis
                    }
                }
                raydir.at(Ntheta * j + i) = dir;
            }
        }

        size_t N = Ntheta * Nphi;

        // Bounding box intersection test (CPU version, no CUDA)
        std::vector<uint> bb_hit(N, 0);

        // Calculate BB bounds once
        helios::vec3 bb_min = bb_center - bb_size * 0.5f;
        helios::vec3 bb_max = bb_center + bb_size * 0.5f;

        // Check if the (static) origin is inside the bounding box. For moving scans each pulse has its own origin, so this
        // fast path is only taken for static scans; moving scans evaluate the per-pulse origin inside the loop below.
        bool origin_inside_bb = !is_moving && (scan_origin.x >= bb_min.x && scan_origin.x <= bb_max.x && scan_origin.y >= bb_min.y && scan_origin.y <= bb_max.y && scan_origin.z >= bb_min.z && scan_origin.z <= bb_max.z);

        for (size_t r = 0; r < N; r++) {
            // If origin inside BB, all rays automatically hit
            if (origin_inside_bb) {
                bb_hit[r] = 1;
                continue;
            }

            // Per-pulse emission origin (equals scan_origin for static scans).
            const helios::vec3 cell_origin = raygrid_origin.at(r);

            // For a moving scan a pulse whose origin is inside the bounding box always interacts with the grid.
            if (is_moving && cell_origin.x >= bb_min.x && cell_origin.x <= bb_max.x && cell_origin.y >= bb_min.y && cell_origin.y <= bb_max.y && cell_origin.z >= bb_min.z && cell_origin.z <= bb_max.z) {
                bb_hit[r] = 1;
                continue;
            }

            helios::vec3 ray_dir = raydir.at(r);

            // AABB ray intersection using slab method
            float tx_min, tx_max, ty_min, ty_max, tz_min, tz_max;

            float a = 1.0f / ray_dir.x;
            if (a >= 0) {
                tx_min = (bb_min.x - cell_origin.x) * a;
                tx_max = (bb_max.x - cell_origin.x) * a;
            } else {
                tx_min = (bb_max.x - cell_origin.x) * a;
                tx_max = (bb_min.x - cell_origin.x) * a;
            }

            float b = 1.0f / ray_dir.y;
            if (b >= 0) {
                ty_min = (bb_min.y - cell_origin.y) * b;
                ty_max = (bb_max.y - cell_origin.y) * b;
            } else {
                ty_min = (bb_max.y - cell_origin.y) * b;
                ty_max = (bb_min.y - cell_origin.y) * b;
            }

            float c = 1.0f / ray_dir.z;
            if (c >= 0) {
                tz_min = (bb_min.z - cell_origin.z) * c;
                tz_max = (bb_max.z - cell_origin.z) * c;
            } else {
                tz_min = (bb_max.z - cell_origin.z) * c;
                tz_max = (bb_min.z - cell_origin.z) * c;
            }

            // Find largest entering t value
            float t0 = tx_min;
            if (ty_min > t0)
                t0 = ty_min;
            if (tz_min > t0)
                t0 = tz_min;

            // Find smallest exiting t value
            float t1 = tx_max;
            if (ty_max < t1)
                t1 = ty_max;
            if (tz_max < t1)
                t1 = tz_max;

            if (t0 < t1 && t1 > 1e-6f) {
                bb_hit[r] = 1;
            }
        }

        // determine how many rays hit the bounding box
        size_t total_scan_rays = Ntheta * Nphi;
        N = 0;
        float hit_out = 0;
        for (int i = 0; i < total_scan_rays; i++) {
            if (bb_hit[i] == 1) {
                N++;
                helios::SphericalCoord dir = cart2sphere(raydir[i]);
                hit_out += sin(dir.zenith);
            }
        }

        // Store base beam directions that hit bounding box
        std::vector<helios::vec3> base_directions;
        base_directions.reserve(N);
        std::vector<helios::int2> pulse_scangrid_ij(N);
        // Per-beam emission origin (equals scan_origin for static scans; the per-pulse platform origin for moving scans).
        std::vector<helios::vec3> pulse_origin(N);

        int count = 0;
        for (int i = 0; i < Ntheta * Nphi; i++) {
            if (bb_hit[i] == 1) {

                base_directions.push_back(raydir.at(i));

                int jj = floor(i / Ntheta);
                int ii = i - jj * Ntheta;
                pulse_scangrid_ij[count] = helios::make_int2(ii, jj);
                pulse_origin[count] = raygrid_origin.at(i);

                count++;
            }
            // Pulses that miss the bounding box are not recorded as misses. With record_misses the box encloses the voxel
            // grid as well as the geometry (see above), so those pulses cannot cross a voxel. Misses for traced pulses are
            // recorded where the returns are assembled.
        }

        // Handle case where no rays hit bounding box
        if (N == 0) {
            // If record_misses=true, record all rays as misses
            if (record_misses) {
                // Place miss points just beyond any real target at the ray-tracer no-hit distance.
                // The exact placement distance is not significant: the leaf-area inversion classifies
                // a miss geometrically as a beam transmitted through the voxel ("after voxel"),
                // independent of how far out the point sits. The canonical miss marker is the
                // is_miss flag set below.
                float miss_dist = LIDAR_RAYTRACE_MISS_T;
                const size_t first_miss_row = hits.size() + size_t(Nvirtual); // addHitPoint materializes any virtual misses first
                for (int i = 0; i < Ntheta * Nphi; i++) {
                    std::map<std::string, double> data;
                    data["target_index"] = 0;
                    data["target_count"] = 1;
                    data["deviation"] = 0.0;
                    // Real per-pulse acquisition time. The grid index i is the pulse ordinal (i = Ntheta*j + row), so this
                    // matches the encoding used on the hit path and unifies miss/hit timestamps at the same scan-grid cell.
                    data["timestamp"] = pulse_t0 + double(i) * pulse_period;
                    data["intensity"] = 1.0; // Full miss
                    data["distance"] = miss_dist;
                    data["nRaysHit"] = Npulse; // All rays in pulse missed together
                    data["echo_width"] = 0.0; // no detectable echo for a full miss
                    data["is_miss"] = 1.0; // canonical miss flag
                    if (spinning_multibeam) {
                        data["channel"] = double(i % Ntheta); // laser channel index (scan-table row) that fired this beam
                    }
                    if (std::find(column_format.begin(), column_format.end(), "reflectance") != column_format.end()) {
                        data["reflectance"] = 0.0; // 10*log10(1.0): full-miss sentinel intensity maps to 0 dB
                    }

                    helios::vec3 dir = raydir.at(i);
                    helios::vec3 cell_origin = raygrid_origin.at(i);
                    if (is_moving) {
                        data["pulse_id"] = double(i);
                        data["origin_x"] = cell_origin.x;
                        data["origin_y"] = cell_origin.y;
                        data["origin_z"] = cell_origin.z;
                    }
                    helios::vec3 p = cell_origin + dir * miss_dist;
                    addHitPoint(s, p, helios::cart2sphere(dir), helios::RGB::red, data);
                }
                if (synthetic_hit_sink && hits.size() > first_miss_row) {
                    synthetic_hit_sink(first_miss_row, hits.size() - first_miss_row);
                }
            } else {
                scan_warnings.addWarning("synthetic_rays_no_hit", "Synthetic rays did not hit any primitives.");
            }
            continue; // Move to next scan
        }

        float exit_diameter = getScanBeamExitDiameter(s);
        float beam_divergence = getScanBeamDivergence(s);
        float range_noise_stddev = getScanRangeNoiseStdDev(s);
        float angle_noise_stddev = getScanAngleNoiseStdDev(s);

        // Analytic-waveform return-detection parameters for this scan (see ScanMetadata). The range resolution that merges
        // sub-ray hits into discrete returns is the scan's pulse width when set, otherwise the pulse_distance_threshold
        // argument (preserving the historical behavior of the multi-return overloads).
        const ReturnMode return_mode = scans.at(s).returnMode;
        const SingleReturnSelection single_return_selection = scans.at(s).singleReturnSelection;
        // Effective per-pulse return cap: RETURN_MODE_MULTI reports every detected return (unlimited, signalled by 0);
        // RETURN_MODE_SINGLE limits to maxReturns real returns (1 = single-return, 2 = dual-return, N = N-return).
        const int max_returns = (return_mode == RETURN_MODE_MULTI) ? 0 : scans.at(s).maxReturns;
        const float detection_threshold = scans.at(s).detectionThreshold;
        const bool keep_partial_misses = scans.at(s).recordPartialMisses;
        const float range_resolution = (scans.at(s).pulseWidth > 0.f) ? scans.at(s).pulseWidth : pulse_distance_threshold;

        // Apply angular (beam-pointing) jitter to the nominal direction of each beam. This is a per-pulse pointing error of
        // the whole beam, distinct from beam divergence (which spreads sub-rays within a beam) and from range noise (which
        // perturbs the distance along the beam). It contributes the across-beam component of the positional error, which
        // grows with range. The jittered direction becomes the new nominal direction, so the divergence cone, finite
        // aperture, and hit-point reconstruction all rotate together with the beam.
        std::vector<helios::vec3> nominal_directions(N);
        for (size_t beam = 0; beam < N; beam++) {
            helios::vec3 base_dir = base_directions[beam];
            if (angle_noise_stddev > 0) {
                // Build an orthonormal tangent basis {u, v} perpendicular to the beam and apply a small-angle tilt with an
                // independent zero-mean Gaussian offset (stddev = angle_noise_stddev) in each tangent direction.
                helios::vec3 reference = (fabs(base_dir.z) < 0.9f) ? helios::make_vec3(0, 0, 1) : helios::make_vec3(1, 0, 0);
                helios::vec3 u = helios::cross(base_dir, reference);
                u.normalize();
                helios::vec3 v = helios::cross(base_dir, u); // orthonormal since base_dir and u are orthonormal
                float a = context->randn(0.f, angle_noise_stddev);
                float b = context->randn(0.f, angle_noise_stddev);
                helios::vec3 jittered = base_dir + u * a + v * b;
                jittered.normalize();
                nominal_directions[beam] = jittered;
            } else {
                nominal_directions[beam] = base_dir;
            }
        }

        // Determine the beam-chunk size that keeps the live ray-tracing scratch buffers near the configured memory budget.
        // The per-beam fan-out into Npulse sub-rays dominates peak memory: each sub-ray costs BYTES_PER_SUBRAY across the
        // direction/origin/weight/result/SoA buffers held live during the trace. Processing beams in chunks of chunk_beams
        // bounds peak to ~chunk_beams*Npulse*BYTES_PER_SUBRAY regardless of N. The chunk is floored so each trace batch is
        // large enough to be efficient (and to reach the collision-detection GPU path when available) and clamped to N so a
        // small scan runs in a single chunk. The chunking does not change the result: the footprint random numbers are
        // drawn in single-chunk order whatever the chunk size (see the generators set up before the chunk loop).
        constexpr size_t BYTES_PER_SUBRAY = 40; // direction(12)+origin(12)+weight(4)+hit_t/fnorm/ID(12) + SoA uuid/normal scratch
        constexpr size_t MIN_RAYS_PER_CHUNK = 1050000; // keep batches >= ~1M rays (collision-detection GPU threshold)
        // Resolve the effective budget. When the user has not set one (auto), default to a larger cap on the GPU path than
        // the CPU path, since the GPU ray-tracer handles bigger batches efficiently; users can lower it via
        // setSyntheticScanMemoryBudget(). Initialize the collision engine first so its GPU-enabled state is known here
        // (idempotent; prepareUnifiedRayTracing() below re-uses the same engine).
        initializeCollisionDetection(context);
        size_t effective_budget_bytes = synthetic_scan_memory_budget_bytes;
        if (effective_budget_bytes == 0) {
            effective_budget_bytes = collision_detection->isGPUAccelerationEnabled() ? SYNTHETIC_SCAN_DEFAULT_BUDGET_GPU : SYNTHETIC_SCAN_DEFAULT_BUDGET_CPU;
        }
        size_t target_subrays = effective_budget_bytes / BYTES_PER_SUBRAY;
        size_t chunk_beams = target_subrays / size_t(Npulse);
        size_t min_chunk_beams = (MIN_RAYS_PER_CHUNK + size_t(Npulse) - 1) / size_t(Npulse);
        // Each detected return is staged before the merge as a std::map of its scalar data, roughly a kilobyte
        // with node and string overhead, which the per-sub-ray figure above does not include. Cap the chunk so
        // that staging for a whole chunk of returns also fits the budget -- but never below the GPU batch floor,
        // which the small-budget behaviour (and its tests) rely on.
        constexpr size_t STAGED_BYTES_PER_RETURN = 1024;
        const size_t staged_returns_per_beam = size_t(max_returns > 0 ? max_returns : Npulse);
        const size_t staging_cap_beams = std::max(min_chunk_beams, effective_budget_bytes / std::max<size_t>(1, staged_returns_per_beam * STAGED_BYTES_PER_RETURN));
        if (chunk_beams > staging_cap_beams) {
            chunk_beams = staging_cap_beams;
        }
        if (chunk_beams < min_chunk_beams) {
            chunk_beams = min_chunk_beams;
        }
        if (chunk_beams < 1) {
            chunk_beams = 1;
        }
        if (chunk_beams > N) {
            chunk_beams = N;
        }

        // Per-scan running totals (accumulated across all chunks).
        size_t Nhits = 0;
        size_t beams_with_zero_hits = 0;
        size_t beams_with_one_hit = 0;
        size_t beams_with_multi_hits = 0;

        // Prepare the collision-detection engine once for the whole scan so the BVH is built a single time rather than once
        // per chunk (geometry is static during a scan). Paired with finishUnifiedRayTracing() after the chunk loop.
        prepareUnifiedRayTracing(context);

        // Per-chunk scratch buffers, sized for the largest chunk (chunk_beams*Npulse) and reused across chunks. These are the
        // buffers whose N*Npulse sizing previously drove the memory explosion; bounding them to chunk_beams*Npulse is the fix.
        const size_t chunk_capacity = chunk_beams * size_t(Npulse);
        helios::vec3 *direction = (helios::vec3 *) malloc(chunk_capacity * sizeof(helios::vec3));
        helios::vec3 *ray_origins = (helios::vec3 *) malloc(chunk_capacity * sizeof(helios::vec3));
        float *hit_t = (float *) malloc(chunk_capacity * sizeof(float));
        float *hit_fnorm = (float *) malloc(chunk_capacity * sizeof(float));
        int *hit_ID = (int *) malloc(chunk_capacity * sizeof(int));
        std::vector<float> subray_weight(chunk_capacity, 1.0f);
        if (direction == nullptr || ray_origins == nullptr || hit_t == nullptr || hit_fnorm == nullptr || hit_ID == nullptr) {
            helios_runtime_error("ERROR (LiDARcloud::syntheticScan): failed to allocate ray-tracing scratch buffers for a beam chunk of " + std::to_string(chunk_capacity) + " sub-rays. Lower the synthetic-scan memory budget (setSyntheticScanMemoryBudget) or reduce rays_per_pulse.");
        }

        // Pre-warm the texture color cache (serial) so the parallelized per-beam post-processing below performs only
        // read-only lookups into it. load_texture_colors() lazily inserts into a shared std::map, which would be a data
        // race under OpenMP; warming every used texture up front makes the in-loop sample_hit_color() calls race-free.
        // Untextured scenes collect no filenames, so this is a no-op.
        {
            std::set<std::string> warm_tex_files;
            std::vector<uint> all_uuids = context->getAllUUIDs();
            for (uint warm_uuid: all_uuids) {
                std::string tf = context->getPrimitiveTextureFile(warm_uuid);
                if (!tf.empty()) {
                    warm_tex_files.insert(tf);
                }
            }
            for (const std::string &tf: warm_tex_files) {
                load_texture_colors(tf);
            }
        }

        // Salt for the per-beam range-noise RNG seeds (only used when range noise is enabled). Drawn once from the Context
        // RNG so the now thread-parallel range noise stays controllable via Context::seedRandomGenerator and reproducible;
        // each beam's seed = salt + global beam index, making the realization independent of thread count / scheduling.
        const unsigned int range_noise_seed_salt = (range_noise_stddev > 0.f) ? static_cast<unsigned int>(context->randu() * 4294967000.0f) : 0u;

        // Per-beam post-processing outputs, collected in parallel then appended to the point cloud in beam order below.
        struct SyntheticBeamHit {
            helios::vec3 xyz;
            helios::RGBcolor color;
            std::map<std::string, double> data;
        };
        struct SyntheticBeamOutput {
            std::vector<SyntheticBeamHit> hits;
            helios::SphericalCoord dir_sph;
            int npulse_hits = 0; // number of sub-ray hits forming this beam's waveform (drives the zero/one/multi counters)
        };

        // Constants/helpers for the stratified Gaussian footprint sampler (used by the per-sub-ray generation below).
        // GOLDEN_ANGLE = pi*(3 - sqrt(5)): the azimuthal increment that spreads successive sub-rays maximally evenly
        // around the footprint (Vogel/sunflower spiral), shared by the divergence-cone and exit-aperture samplers.
        constexpr float GOLDEN_ANGLE = 2.39996322972865332f; // pi*(3 - sqrt(5))
        // Base-2 radical inverse (van der Corput). The aperture radial strata are driven by this low-discrepancy
        // sequence while the divergence radial strata use linear strata; using two different sequences decorrelates
        // the two independent Gaussian radial dimensions so the joint footprint stays an even disk (no diagonal smear).
        auto radicalInverse2 = [](uint32_t i) -> float {
            i = (i << 16) | (i >> 16);
            i = ((i & 0x55555555u) << 1) | ((i & 0xAAAAAAAAu) >> 1);
            i = ((i & 0x33333333u) << 2) | ((i & 0xCCCCCCCCu) >> 2);
            i = ((i & 0x0F0F0F0Fu) << 4) | ((i & 0xF0F0F0F0u) >> 4);
            i = ((i & 0x00FF00FFu) << 8) | ((i & 0xFF00FF00u) >> 8);
            return float(i) * 2.3283064365386963e-10f; // / 2^32
        };

        // Footprint random numbers. Drawn from copies of the Context generator positioned exactly where a single-chunk
        // scan draws them -- every beam's divergence pair first, then every beam's aperture pair -- so the realization
        // for a given seed does not depend on how the scan is chunked, and therefore not on the memory budget. After
        // the loop the Context generator is left where the single-chunk scan leaves it.
        const bool draw_divergence = (beam_divergence != 0.0f && Npulse > 1);
        const bool draw_aperture = (exit_diameter > 0.0f);
        std::minstd_rand0 &context_generator = *context->getRandomGenerator();
        std::minstd_rand0 divergence_generator = context_generator;
        std::minstd_rand0 aperture_generator = context_generator;
        helios::uniform_real_distribution<float> unit_uniform; // the distribution Context::randu() samples
        if (draw_divergence && draw_aperture) {
            for (size_t k = 0; k < 2 * N; k++) {
                static_cast<void>(unit_uniform(aperture_generator)); // skip past the divergence draws
            }
        }

        for (size_t chunk_begin = 0; chunk_begin < N; chunk_begin += chunk_beams) {
            // Cancellation checkpoint between chunks. castRaysUnified() already short-circuits an in-flight trace to all
            // misses when the flag is set, but without breaking here the loop would still generate rays and run the
            // waveform reduction for every remaining chunk (and, with record_misses=true, record a full grid of miss
            // points). Breaking stops further work so the scan aborts promptly with whatever was recorded so far; the
            // buffer free and finishUnifiedRayTracing() after the loop still run, and the outer scan loop exits below.
            if (cancel_flag != nullptr && *cancel_flag != 0) {
                break;
            }

            const size_t chunk_end = std::min(chunk_begin + chunk_beams, N);
            const size_t chunk_N = chunk_end - chunk_begin; // beams in this chunk

            // Generate this chunk's chunk_N*Npulse sub-ray directions, origins, and (unit) footprint weights. The
            // expensive part is the per-sub-ray trigonometry (cart2sphere/sphere2cart/cos/sin/sqrt/normalize), which is
            // parallelized over beams below.
            //
            // The beam footprint is importance-sampled: rather than drawing sub-rays uniformly over a disk and then
            // re-weighting each by a Gaussian envelope (which wastes the outer, near-zero-weight rays and hard-truncates
            // the beam at its 1/e^2 radius), each radial offset is drawn FROM the Gaussian via the Rayleigh inverse-CDF
            // -- the Gaussian irradiance profile I(r) ~ exp(-2 (r/r0)^2) now lives in the sample DENSITY, so every
            // sub-ray carries unit weight and the beam wings are sampled in proportion to their energy. Coverage is made
            // even and stripe-free with stratification: linear radial strata + golden-angle azimuth for the divergence
            // cone, and a base-2 van der Corput radial sequence + golden-angle azimuth for the exit aperture (the two
            // independent radial dimensions use different sequences so the joint footprint does not develop a diagonal
            // artifact). The per-beam stratum offsets are Cranley-Patterson rotations (one random radial shift + one
            // random azimuth base per beam) so the pattern is decorrelated pulse-to-pulse rather than a fixed lattice.
            //
            // The random per-beam offsets are drawn FIRST, serially, into divergence_rand/aperture_rand because the
            // generation loop below is OpenMP-parallel and Context's mt19937 (context->randu()) is not thread-safe;
            // pre-drawing also keeps a seeded Context (Context::seedRandomGenerator) reproducible independent of thread
            // count/scheduling. NOTE: this sampler intentionally changes the RNG consumption (two draws per BEAM, not per
            // sub-ray) and the sub-ray pattern relative to the previous uniform+weight sampler -- it is NOT bit-identical
            // to the old output by design. subray_weight stays at its initialized value of 1 in every new path; the array
            // and its plumbing are retained as a fallback for future non-Gaussian beam profiles that need explicit weights.
            // Serial RNG pre-draw: two values per BEAM for each enabled footprint dimension -- a radial stratum shift and
            // an azimuth base rotation (the divergence azimuth and aperture azimuth use independent rotations, so only the
            // radial dimension needs the separate van der Corput sequence to decorrelate). Buffers stay empty when no
            // sampling is needed (rays_per_pulse==1, zero divergence, point source).
            std::vector<float> divergence_rand, aperture_rand;
            if (draw_divergence) {
                divergence_rand.resize(chunk_N * 2, 0.f);
                for (size_t local = 0; local < chunk_N; local++) {
                    divergence_rand[local * 2] = unit_uniform(divergence_generator); // xi_r: radial stratum jitter
                    divergence_rand[local * 2 + 1] = 2.0f * float(M_PI) * unit_uniform(divergence_generator); // phi0: azimuth base rotation
                }
            }
            if (draw_aperture) {
                aperture_rand.resize(chunk_N * 2, 0.f);
                for (size_t local = 0; local < chunk_N; local++) {
                    aperture_rand[local * 2] = unit_uniform(aperture_generator); // xi_ap: aperture radial Cranley-Patterson offset
                    aperture_rand[local * 2 + 1] = 2.0f * float(M_PI) * unit_uniform(aperture_generator); // phi0_ap: aperture azimuth rotation
                }
            }
            // Truncate the Gaussian footprint sampling at the detectability radius. The radial irradiance falls off as
            // exp(-2 r^2/r0^2); beyond the radius where it drops below the detection threshold, no return there could
            // clear detectReturnsFromSubrays' detection_threshold, so sampling further out only spends rays and injects
            // tail shot-noise -- with unit weights a lone outer sub-ray would otherwise create a full 1/Npulse-weight
            // return at a location the real (attenuated) beam could never illuminate enough to detect. The radial CDF is
            // F(r) = 1 - exp(-2 r^2/r0^2), so truncating at that radius means stratifying the uniform CDF variate over
            // [0, 1 - thr] rather than [0, 1) -- this also removes the previous hard 3*r0 clamp and its tail pile-up.
            // When no detection threshold is set, trim only the negligible outer 0.1% of beam energy (~1.86 r0) as a safe
            // default. The 0.5 cap keeps the beam core sampled even if an aggressive (>50%) threshold is requested.
            const float footprint_trim = fminf(0.5f, (detection_threshold > 0.f) ? detection_threshold : 1.0e-3f);
            const float u_max_foot = 1.0f - footprint_trim; // upper bound of the kept CDF interval (1 - exp(-2 R_max^2/r0^2))

            const float aperture_radius = 0.5f * exit_diameter;
#pragma omp parallel for schedule(dynamic, 256)
            for (int local = 0; local < static_cast<int>(chunk_N); local++) {
                const size_t global_r = chunk_begin + local; // length-N array index
                const helios::vec3 base_dir = nominal_directions[global_r];
                const helios::vec3 beam_origin = pulse_origin[global_r];

                // Orthonormal disk basis {u, v} perpendicular to the beam, for finite-aperture origins (constant per beam).
                helios::vec3 u, v;
                if (draw_aperture) {
                    const helios::vec3 reference = (fabs(base_dir.z) < 0.9f) ? helios::make_vec3(0, 0, 1) : helios::make_vec3(1, 0, 0);
                    u = helios::cross(base_dir, reference);
                    u.normalize();
                    v = helios::cross(base_dir, u); // already unit (base_dir and u are orthonormal)
                }
                // Beam-axis spherical coordinates for the divergence perturbation (constant per beam).
                const helios::SphericalCoord base_spherical = helios::cart2sphere(base_dir);

                for (int p = 0; p < Npulse; p++) {
                    const size_t idx = local * size_t(Npulse) + size_t(p);
                    float w = 1.0f;

                    // Sub-ray direction (stratified Gaussian-warped, importance-sampled): the first ray and zero-divergence
                    // beams use the nominal axis (exact center ray, no floating-point spread); other sub-rays are drawn
                    // FROM the divergence-cone Gaussian so each carries unit weight.
                    if (p == 0 || beam_divergence == 0.0f) {
                        direction[idx] = base_dir;
                    } else {
                        const float xi_r = divergence_rand[local * 2]; // per-beam radial stratum jitter
                        const float phi0 = divergence_rand[local * 2 + 1]; // per-beam azimuth base rotation
                        const int j = p - 1; // p==0 is reserved for the center ray
                        const int M = Npulse - 1; // number of stratified sub-rays
                        float uu = (float(j) + 0.5f) / float(M) + xi_r; // Cranley-Patterson-rotated radial stratum
                        uu -= floorf(uu); // wrap into [0,1)
                        uu *= u_max_foot; // map onto [0, u_max_foot): truncate the undetectable Gaussian tail (no pile-up)
                        // Rayleigh inverse-CDF for P(R<=theta)=1-exp(-2 theta^2/D^2), D=beam_divergence (the 1/e^2 half-angle):
                        // density ~ Gaussian irradiance, so the Gaussian lives in the sample density and the weight stays 1.
                        // 1 - uu >= footprint_trim > 0, so logf is always finite (no separate guard needed).
                        float theta_offset = beam_divergence * sqrtf(-0.5f * logf(1.0f - uu));
                        const float phi_offset = phi0 + float(j) * GOLDEN_ANGLE; // golden-angle azimuth
                        // Perturb in elevation space (SphericalCoord takes elevation, not zenith).
                        const float new_elevation = base_spherical.elevation + theta_offset * cosf(phi_offset);
                        const float new_azimuth = base_spherical.azimuth + theta_offset * sinf(phi_offset) / fmaxf(cosf(base_spherical.elevation), 1e-6f);
                        helios::vec3 perturbed_dir = helios::sphere2cart(helios::SphericalCoord(1.0f, new_elevation, new_azimuth));
                        perturbed_dir.normalize();
                        direction[idx] = perturbed_dir;
                    }

                    // Sub-ray origin (stratified Gaussian-warped, importance-sampled over the exit aperture): point source
                    // (exit_diameter==0) emits all rays from beam_origin; otherwise origins are drawn FROM the aperture
                    // Gaussian so each carries unit weight. The radial dimension uses a base-2 van der Corput sequence
                    // (radicalInverse2) so it decorrelates from the divergence radial strata above.
                    if (draw_aperture) {
                        if (p == 0) {
                            ray_origins[idx] = beam_origin; // axial ray: aperture center
                        } else {
                            const float xi_ap = aperture_rand[local * 2]; // per-beam radial CP offset
                            const float phi0_ap = aperture_rand[local * 2 + 1]; // per-beam azimuth rotation
                            const int j = p - 1; // mirror the direction sampler's center-ray reservation
                            float s = radicalInverse2((uint32_t)(j + 1)) + xi_ap;
                            s -= floorf(s); // wrap into [0,1)
                            s *= u_max_foot; // truncate the undetectable aperture tail at the same detectability radius (no pile-up)
                            // Rayleigh inverse-CDF, aperture_radius = the 1/e^2 radius (matches the existing convention).
                            float r_sample = aperture_radius * sqrtf(-0.5f * logf(1.0f - s));
                            const float theta = phi0_ap + float(j) * GOLDEN_ANGLE; // golden-angle azimuth
                            const float x_disk = r_sample * cosf(theta);
                            const float y_disk = r_sample * sinf(theta);
                            const helios::vec3 offset = u * x_disk + v * y_disk;
                            ray_origins[idx] = beam_origin + offset;
                        }
                    } else {
                        ray_origins[idx] = beam_origin;
                    }

                    subray_weight[idx] = w; // w == 1 in every path above; Gaussian is now carried by the sample density
                }
            }

            // Trace this chunk's rays into the scratch result buffers (BVH already built by prepareUnifiedRayTracing).
            // The chunk buffers are laid out pulse-contiguously (sub-ray p of beam local at local*Npulse + p), so passing
            // Npulse as the packet size lets the collision layer traverse each pulse's coherent sub-rays together.
            castRaysUnified(chunk_N * size_t(Npulse), ray_origins, direction, hit_t, hit_fnorm, hit_ID, size_t(Npulse));

            // Post-process beams in this chunk. The per-beam waveform reduction, color/primitive-data sampling, and per-hit
            // data-map construction are independent and run in parallel into per-beam output slots; the results are then
            // merged into the shared point cloud (the merge below pre-sizes the columnar storage and scatters hits into
            // distinct rows, so it is also parallel while reproducing the serial recorded values).
            std::vector<SyntheticBeamOutput> beam_outputs(chunk_N);
#pragma omp parallel for schedule(dynamic, 256)
            for (int local = 0; local < static_cast<int>(chunk_N); local++) {
                const size_t r = local; // index into the per-chunk scratch buffers
                const size_t global_r = chunk_begin + local; // index into the length-N beam arrays
                SyntheticBeamOutput &beam_out = beam_outputs[local];

            // Sub-ray hits for this beam, each row {t, cos, ID, weight}. The Gaussian footprint weight is carried through
            // so the analytic-waveform return detection (detectReturnsFromSubrays) can form energy-weighted ranges and
            // intensities. total_pulse_weight is the total emitted beam energy (sum of weights over ALL fired sub-rays,
            // including those that missed), so intensity is reported as a fraction of the whole pulse.
            std::vector<std::vector<float>> t_pulse;
            float total_pulse_weight = 0.f;

            // looping over rays in each beam
            for (size_t p = 0; p < Npulse; p++) {

                float t = hit_t[r * Npulse + p]; // distance to hit (misses t=1001.0)
                float i = hit_fnorm[r * Npulse + p]; // dot product between beam direction and primitive normal
                float ID = float(hit_ID[r * Npulse + p]); // ID of intersected primitive
                float w = subray_weight[r * Npulse + p]; // Gaussian footprint weight

                total_pulse_weight += w;

                if (record_misses || (!record_misses && t < miss_distance)) {
                    std::vector<float> v{t, i, ID, w};
                    t_pulse.push_back(v);
                }
            }

            // Record this beam's sub-ray-hit class; the shared zero/one/multi counters are tallied in the serial merge.
            beam_out.npulse_hits = int(t_pulse.size());

            // Detect discrete returns from the analytic sum-of-Gaussians waveform. Returns rows
            // {distance, intensity, nPulseHit, IDmap, echo_width}.
            std::vector<std::vector<float>> t_hit = detectReturnsFromSubrays(t_pulse, total_pulse_weight, Npulse, range_resolution, detection_threshold, max_returns, single_return_selection, miss_distance, keep_partial_misses);

            // Count non-miss returns for proper target_index assignment
            int non_miss_count = 0;
            for (size_t hit = 0; hit < t_hit.size(); hit++) {
                if (t_hit.at(hit).at(0) < 0.98f * miss_distance) {
                    non_miss_count++;
                }
            }

            // Per-beam range-noise RNG, constructed only when noise is enabled and seeded deterministically by the global
            // beam index so the (thread-parallel) noise is reproducible and independent of thread count. When
            // range_noise_stddev==0 no random numbers are drawn and the output is bit-identical to the serial path.
            std::mt19937 beam_rng;
            helios::normal_distribution<float> range_noise_dist;
            if (range_noise_stddev > 0.f) {
                beam_rng.seed(range_noise_seed_salt + static_cast<unsigned int>(global_r));
                range_noise_dist = helios::normal_distribution<float>(0.f, range_noise_stddev);
            }

            int real_hit_index = 0;
            for (size_t hit = 0; hit < t_hit.size(); hit++) {

                std::map<std::string, double> data;

                // Check if this is a miss point
                bool is_miss = (t_hit.at(hit).at(0) >= 0.98f * miss_distance);

                // Apply Gaussian range (along-beam) measurement noise to real returns. LiDAR positional error is anisotropic and
                // dominated by an error in the measured range, so the noise is added to the scalar distance and the hit point is
                // reconstructed along the nominal beam direction below, rather than perturbing (x,y,z) isotropically. Misses keep
                // their ray-tracer no-hit distance and are not noise-displaced. Each return draws independently (per-return noise).
                float measured_distance = t_hit.at(hit).at(0);
                if (!is_miss && range_noise_stddev > 0.f) {
                    measured_distance += range_noise_dist(beam_rng);
                }

                // Assign target_index: misses get 99, real hits get sequential index (0, 1, 2...)
                if (is_miss) {
                    data["target_index"] = 99; // Special value to exclude from triangulation
                } else {
                    data["target_index"] = real_hit_index;
                    real_hit_index++;
                }

                data["is_miss"] = is_miss ? 1.0 : 0.0; // canonical miss flag
                data["target_count"] = t_hit.size();
                // Pulse-shape deviation: a dimensionless measure of how distorted (broadened) this return's pulse is
                // relative to a clean transmit pulse, analogous to the RIEGL "pulse shape deviation" confidence metric
                // (small = clean single-surface return, large = mixed/sloped/blended return). echo_width is the
                // pulse-width-convolved range spread, echo_width = sqrt(range_resolution^2 + var), so sqrt(var) is the
                // excess broadening beyond the transmit pulse and dividing by range_resolution makes it dimensionless.
                // 0 for misses, clean returns, and the degenerate no-pulse-width case (no reference pulse to deviate from).
                const float echo_width = t_hit.at(hit).at(4);
                float deviation = 0.f;
                if (!is_miss && range_resolution > 0.f) {
                    const float excess_var = echo_width * echo_width - range_resolution * range_resolution;
                    deviation = (excess_var > 0.f) ? sqrtf(excess_var) / range_resolution : 0.f;
                }
                data["deviation"] = deviation;
                // Real per-pulse acquisition time. The pulse ordinal is its position in the firing sequence
                // (ordinal = Ntheta*j + i); scaling by pulse_period and offsetting by t0 turns it into seconds. For static
                // scans pulse_period=1 and t0=0, so this equals the historical grid ordinal. All returns of one pulse (this
                // loop over `hit` for a fixed beam r) share the identical time, as required by groupHitsByTimestamp.
                const size_t pulse_ordinal = size_t(pulse_scangrid_ij.at(global_r).y) * Ntheta + size_t(pulse_scangrid_ij.at(global_r).x);
                data["timestamp"] = pulse_t0 + double(pulse_ordinal) * pulse_period;
                // Record range-normalized intensity: the range-independent return amplitude rho*cos(theta) with the
                // 1/R^2 range loss of the LiDAR range equation normalized out (see applyRangeIntensityCorrection()).
                data["intensity"] = applyRangeIntensityCorrection(t_hit.at(hit).at(1), measured_distance);
                data["distance"] = measured_distance;
                data["nRaysHit"] = t_hit.at(hit).at(2);
                // Pulse-width-convolved range spread of the return (the transmit pulse range-extent combined in quadrature
                // with the range spread of the surfaces that merged into this return). 0 for misses and zero-spread beams.
                data["echo_width"] = t_hit.at(hit).at(4);
                if (spinning_multibeam) {
                    data["channel"] = double(pulse_scangrid_ij.at(global_r).x); // laser channel index (scan-table row) that fired this beam
                }

                float UUID = t_hit.at(hit).at(3);

                // Use base direction for this beam (first ray: r*Npulse+0)
                helios::vec3 dir = direction[r * Npulse];
                // Reconstruct the hit point along the beam from its own emission origin (the per-pulse platform origin for
                // moving scans; scan_origin for static scans). For moving scans, record the per-pulse origin and firing index.
                const helios::vec3 beam_origin = pulse_origin[global_r];
                helios::vec3 p = beam_origin + dir * measured_distance;
                if (is_moving) {
                    data["pulse_id"] = double(pulse_ordinal);
                    data["origin_x"] = beam_origin.x;
                    data["origin_y"] = beam_origin.y;
                    data["origin_z"] = beam_origin.z;
                }

                helios::RGBcolor color = helios::RGB::red;

                if (UUID >= 0 && context->doesPrimitiveExist(uint(UUID))) {

                    color = sample_hit_color(uint(UUID), p);

                    // Sample arbitrary data fields named in the scan's column format onto this hit. The column
                    // format is the source of truth: add a (non-standard) label to the scan's column format and the
                    // scanner copies that data here. Each label is resolved from the hit primitive's own primitive
                    // data first, then (on a miss) from the primitive's parent-object data, so a label may be sourced
                    // from either primitive or object data.
                    for (const std::string &label: column_format) {
                        if (isStandardColumnToken(label)) {
                            continue;
                        }

                        double value;
                        if (!resolveScalarHitData(context, uint(UUID), label, value)) {
                            continue;
                        }

                        if (label == "reflectivity_lidar") {
                            // Preserve historical semantics: reflectivity modulates intensity.
                            data.at("intensity") *= value;
                        } else if (label == "reflectance") {
                            // "reflectance" is a computed synthetic output (see below), not a primitive-data field
                            // to copy. Skip it here so it is not overwritten by (or silently zeroed from) primitive
                            // data of the same name.
                            continue;
                        } else {
                            data[label] = value;
                        }
                    }
                }

                // If the scan requests "reflectance", record reflectance in decibels. Following the convention used
                // by terrestrial laser scanners (e.g. RIEGL), reflectance is reported relative to a perfect diffuse
                // (Lambertian) reflector viewed at normal incidence, which corresponds to intensity = 1 (0 dB):
                //
                //     reflectance_dB = 10 * log10( |intensity| )
                //
                // where intensity is the range-normalized return amplitude rho*cos(theta) (see
                // applyRangeIntensityCorrection()). Returns with non-positive intensity (misses, fully grazing or
                // back-facing hits) have no detectable signal and are floored at REFLECTANCE_FLOOR_DB rather than
                // -infinity, mirroring a scanner's minimum detectable reflectance.
                if (std::find(column_format.begin(), column_format.end(), "reflectance") != column_format.end()) {
                    constexpr double REFLECTANCE_FLOOR_DB = -999.0;
                    double abs_intensity = fabs(data.at("intensity"));
                    data["reflectance"] = (abs_intensity > 0.0) ? 10.0 * log10(abs_intensity) : REFLECTANCE_FLOOR_DB;
                }

                // Stage this hit in the beam's output slot; appended to the cloud in beam order in the serial merge below.
                beam_out.dir_sph = helios::cart2sphere(dir);
                beam_out.hits.push_back(SyntheticBeamHit{p, color, std::move(data)});
            }
            } // end per-beam (parallel) loop for this chunk

            // Merge the staged per-beam hits into the shared columnar point-cloud storage. The serial equivalent is a
            // per-hit addHitPoint()/appendHitData() loop whose cost (string-keyed column lookups + per-hit column
            // extension for millions of hits) dominates a GPU-fast scan. Instead: (1) collect the union of hit-data
            // labels and pre-create every column once, (2) pre-size `hits` and all columns to their final length, then
            // (3) scatter each hit into its final row in parallel. Each hit owns a distinct, precomputed row (beam-order
            // prefix sum) and each label a distinct column slot, so the parallel writes are race-free and the recorded
            // values are identical to the serial path. Column slot order is the sorted label union rather than strict
            // first-appearance order; for a synthetic scan every hit carries the same standard label set, so the first
            // hit would create those columns in (alphabetical) std::map order anyway -> identical order in the common
            // case. The only observable effect of the difference is the column order of a no-explicit-columnFormat ASCII
            // export when sparse per-primitive-data labels appear only on later hits; recorded values are unaffected.
            {
                // (1) Union of hit-data labels across this chunk (parallel collect into per-thread sets, then merge).
#ifdef _OPENMP
                std::vector<std::set<std::string>> thread_label_sets(static_cast<size_t>(omp_get_max_threads()));
#else
                std::vector<std::set<std::string>> thread_label_sets(1);
#endif
#pragma omp parallel for schedule(dynamic, 256)
                for (int local = 0; local < static_cast<int>(chunk_N); local++) {
#ifdef _OPENMP
                    std::set<std::string> &my_labels = thread_label_sets[static_cast<size_t>(omp_get_thread_num())];
#else
                    std::set<std::string> &my_labels = thread_label_sets[0];
#endif
                    for (const SyntheticBeamHit &bh: beam_outputs[local].hits) {
                        for (const auto &kv: bh.data) {
                            my_labels.insert(kv.first);
                        }
                    }
                }
                std::set<std::string> all_labels;
                for (const std::set<std::string> &ts: thread_label_sets) {
                    all_labels.insert(ts.begin(), ts.end());
                }

                // Pre-create all columns (sorted order via std::set) and resolve label -> slot once.
                std::unordered_map<std::string, size_t> slot_of;
                for (const std::string &lbl: all_labels) {
                    slot_of[lbl] = getOrCreateHitDataColumn(lbl);
                }

                // (2) Beam-order row offsets + final sizes; tally the beam-class counters in the same pass.
                std::vector<size_t> row_offset(chunk_N + 1, 0);
                for (size_t local = 0; local < chunk_N; local++) {
                    const SyntheticBeamOutput &beam_out = beam_outputs[local];
                    if (beam_out.npulse_hits == 0) {
                        beams_with_zero_hits++;
                    } else if (beam_out.npulse_hits == 1) {
                        beams_with_one_hit++;
                    } else {
                        beams_with_multi_hits++;
                    }
                    row_offset[local + 1] = row_offset[local] + beam_out.hits.size();
                }
                const size_t chunk_hits = row_offset[chunk_N];
                const size_t old_n = appendHitRows(chunk_hits);

                // Widen, before the parallel scatter, any implicitly typed column that a value of this chunk does not
                // fit exactly (an error must not be raised, nor a column reallocated, inside the OpenMP region). Only a
                // label sampled from primitive data can need it -- every standard synthetic label fits by construction.
                for (size_t local = 0; local < chunk_N; local++) {
                    for (const SyntheticBeamHit &bh: beam_outputs[local].hits) {
                        for (const auto &kv: bh.data) {
                            prepareHitDataColumn(slot_of.at(kv.first), kv.second);
                        }
                    }
                }

                // (3) Scatter each beam's hits into their final rows in parallel (distinct rows/slots => race-free).
                const ScanMetadata &scan = scans.at(s);
#pragma omp parallel for schedule(dynamic, 256)
                for (int local = 0; local < static_cast<int>(chunk_N); local++) {
                    SyntheticBeamOutput &beam_out = beam_outputs[local];
                    if (beam_out.hits.empty()) {
                        continue;
                    }
                    const size_t base = old_n + row_offset[local];
                    for (size_t h = 0; h < beam_out.hits.size(); h++) {
                        SyntheticBeamHit &bh = beam_out.hits[h];
                        const size_t row = base + h;
                        HitPoint &hp = hits[row];
                        hp.position = bh.xyz;
                        hp.setDirection(beam_out.dir_sph);
                        hp.color = bh.color;
                        hp.scanID = int(s);
                        for (const auto &kv: bh.data) {
                            const size_t sl = slot_of.at(kv.first); // concurrent read-only lookup (no inserts here)
                            hit_data_columns[sl].set(row, kv.second);
                        }
                    }
                }
                // Presence bits are packed 64 rows to a word, so they are set serially after the scatter.
                for (size_t local = 0; local < chunk_N; local++) {
                    const SyntheticBeamOutput &beam_out = beam_outputs[local];
                    const size_t base = old_n + row_offset[local];
                    for (size_t h = 0; h < beam_out.hits.size(); h++) {
                        for (const auto &kv: beam_out.hits[h].data) {
                            hit_data_columns[slot_of.at(kv.first)].setPresent(base + h);
                        }
                    }
                }
                Nhits += chunk_hits;

                // Streaming: hand this chunk's stored returns to the caller now that they are readable. The
                // callback may drain them with deleteHitPoints(first, count); they are the tail of the cloud.
                if (synthetic_hit_sink && chunk_hits > 0) {
                    synthetic_hit_sink(old_n, chunk_hits);
                }
            }
        } // end chunk loop

        // Leave the Context generator where a single-chunk scan leaves it.
        if (draw_aperture) {
            context_generator = aperture_generator;
        } else if (draw_divergence) {
            context_generator = divergence_generator;
        }

        // Restore automatic BVH rebuilds now that this scan's batched ray tracing is complete.
        finishUnifiedRayTracing();

        // Free the per-chunk scratch buffers (allocated once before the chunk loop, reused across chunks).
        free(ray_origins);
        free(direction);
        free(hit_t);
        free(hit_fnorm);
        free(hit_ID);

        if (printmessages) {
            std::cout << "Created synthetic scan #" << s << " with " << Nhits << " hit points." << std::endl;
        }

        // Cancellation checkpoint between scans: this scan's buffers are freed and ray tracing finished above, so a
        // cancelled run stops here and falls through to progress_bar.finish() rather than starting the next scan.
        if (cancel_flag != nullptr && *cancel_flag != 0) {
            break;
        }
    }

    // Signal completion on the polling counter (host also learns this from the call returning).
    if (synthetic_scan_progress != nullptr) {
        *synthetic_scan_progress = getScanCount();
    }

    progress_bar.finish();

    scan_warnings.report(std::cerr);

    // No device memory to free
    free(patch_vertex);
    free(patch_textureID);
    free(patch_uv);
    free(tri_vertex);
    free(tri_textureID);
    free(tri_uv);
    free(maskdata);
    free(masksize);
}
