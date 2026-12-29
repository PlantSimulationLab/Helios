/** \file "LiDAR.h" Primary header file for LiDAR plug-in.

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

#ifndef LIDARPLUGIN
#define LIDARPLUGIN

#include "CollisionDetection.h"
#include "Context.h"
#include "Visualizer.h"

#include "triangulation_cdt.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <optional>

template<class datatype>
class HitTable {
public:
    uint Ntheta, Nphi;

    HitTable(void) {
        Ntheta = 0;
        Nphi = 0;
    }
    HitTable(const int nx, const int ny) {
        Ntheta = nx;
        Nphi = ny;
        data.resize(Nphi);
        for (int j = 0; j < Nphi; j++) {
            data.at(j).resize(Ntheta);
        }
    }
    HitTable(const int nx, const int ny, const datatype initval) {
        Ntheta = nx;
        Nphi = ny;
        data.resize(Nphi);
        for (int j = 0; j < Nphi; j++) {
            data.at(j).resize(Ntheta, initval);
        }
    }

    datatype get(const int i, const int j) const {
        if (i >= 0 && i < Ntheta && j >= 0 && j < Nphi) {
            return data.at(j).at(i);
        } else {
            helios::helios_runtime_error("ERROR (hit_map.get): get index out of range. Attempting to get index map at (" + std::to_string(i) + "," + std::to_string(j) + "), but size of scan is " + std::to_string(Ntheta) + " x " +
                                         std::to_string(Nphi) + ".");
        }
        return data.at(j).at(i); // unreachable; silences control-reaches-end-of-non-void-function warning
    }
    void set(const int i, const int j, const datatype value) {
        if (i >= 0 && i < Ntheta && j >= 0 && j < Nphi) {
            data.at(j).at(i) = value;
        } else {
            helios::helios_runtime_error("ERROR (hit_map.set): set index out of range. Attempting to set index map at (" + std::to_string(i) + "," + std::to_string(j) + "), but size of scan is " + std::to_string(Ntheta) + " x " +
                                         std::to_string(Nphi) + ".");
        }
    }
    void resize(const int nx, const int ny, const datatype initval) {
        Ntheta = nx;
        Nphi = ny;
        data.resize(Nphi);
        for (int j = 0; j < Nphi; j++) {
            data.at(j).resize(Ntheta);
            for (int i = 0; i < Ntheta; i++) {
                data.at(j).at(i) = initval;
            }
        }
    }

private:
    std::vector<std::vector<datatype>> data;
};

struct HitPoint {
    helios::vec3 position;
    //! Beam direction, stored as (radius, elevation, azimuth) rather than a helios::SphericalCoord.
    /** The value is identical -- \ref getDirection() reconstitutes the coordinate -- but the struct is
        not: helios::SphericalCoord keeps `elevation` and `zenith` as const-reference members aliasing its
        own private fields, so it occupies 40 bytes to carry four floats. Sixteen of those bytes are
        pointers into the object itself, which is pure overhead repeated on every point in the cloud. */
    float dir_radius;
    float dir_elevation;
    float dir_azimuth;
    helios::RGBcolor color;
    int gridcell;
    int scanID;
    // NOTE: the hit's (row,column) scan-grid index is deliberately NOT stored. Where a scan-grid index is needed it is either recovered
    // from the direction (ScanMetadata::direction2rc) or carried as "row"/"column" hit data by the
    // importer and the gap filler.
    //
    // `direction` IS load-bearing and must not be dropped, despite getHitRaydir() recomputing a
    // direction from (position - origin): for a synthetic scan with a finite beam footprint the two
    // differ. syntheticScan() stores the beam's central sub-ray here, while the recorded position is
    // the merged return of all sub-rays across the footprint, so substituting one for the other shifts
    // the leaf-angle inversion.
    // NOTE: per-hit scalar data (intensity, distance, timestamp, custom labels, ...) is NOT stored
    // here. It lives in cloud-level columnar storage on LiDARcloud (hit_data_columns/hit_data_present),
    // indexed by the hit's position in the `hits` vector. See LiDARcloud::getHitData / getHitDataColumn.
    //! Beam direction as a helios::SphericalCoord (reconstituted from the stored components).
    helios::SphericalCoord getDirection() const {
        return helios::make_SphericalCoord(dir_radius, dir_elevation, dir_azimuth);
    }
    void setDirection(const helios::SphericalCoord &d) {
        dir_radius = d.radius;
        dir_elevation = d.elevation;
        dir_azimuth = d.azimuth;
    }
    HitPoint(void) {
        position = helios::make_vec3(0, 0, 0);
        setDirection(helios::make_SphericalCoord(0, 0));
        color = helios::RGB::red;
        gridcell = -2;
        scanID = -1;
    }
    HitPoint(int __scanID, helios::vec3 __position, const helios::SphericalCoord &__direction, helios::RGBcolor __color) {
        scanID = __scanID;
        position = __position;
        setDirection(__direction);
        color = __color;
        gridcell = -2;
    }
};

//! Storage type of a per-hit scalar-data column (see \ref LiDARcloud::createHitDataColumn)
enum class HitDataType {
    FLOAT64, //!< 8-byte double. Holds any value exactly; the type of every label the plug-in does not recognize, and of any narrower column that has been widened.
    FLOAT32, //!< 4-byte float. For measurements such as intensity or reflectance. Created implicitly, a column widens to FLOAT64 on the first value a float does not hold exactly; created explicitly, it stores values at float precision.
    INT32 //!< 4-byte signed integer. For counts and indices. Created implicitly, a column widens to FLOAT64 on the first value that is not a 32-bit integer; created explicitly, such a value is an error.
};

struct Triangulation {
    helios::vec3 vertex0, vertex1, vertex2;
    int ID0, ID1, ID2;
    int scanID;
    int gridcell;
    helios::RGBcolor color;
    float area;
    Triangulation(void) {
        vertex0 = helios::make_vec3(0, 0, 0);
        vertex1 = helios::make_vec3(0, 0, 0);
        vertex2 = helios::make_vec3(0, 0, 0);
        ID0 = 0;
        ID1 = 0;
        ID2 = 0;
        scanID = -1;
        gridcell = -2;
        color = helios::RGB::green;
        area = 0;
    }
    Triangulation(int __scanID, helios::vec3 __vertex0, helios::vec3 __vertex1, helios::vec3 __vertex2, int __ID0, int __ID1, int __ID2, helios::RGBcolor __color, int __gridcell) {
        scanID = __scanID;
        vertex0 = __vertex0;
        vertex1 = __vertex1;
        vertex2 = __vertex2;
        ID0 = __ID0;
        ID1 = __ID1;
        ID2 = __ID2;
        gridcell = __gridcell;
        color = __color;

        // calculate area
        helios::vec3 s0 = vertex1 - vertex0;
        helios::vec3 s1 = vertex2 - vertex0;
        helios::vec3 s2 = vertex2 - vertex1;

        float a = s0.magnitude();
        float b = s1.magnitude();
        float c = s2.magnitude();
        float s = 0.5f * (a + b + c);

        area = sqrt(s * (s - a) * (s - b) * (s - c));
    }
};

struct GridCell {
    //! Un-rotated lattice center of the cell (load-bearing internal convention). The public
    //! LiDARcloud::getCellCenter() rotates this about global_anchor by azimuthal_rotation to return
    //! the true world-space center; internal AABB consumers read this un-rotated value directly.
    helios::vec3 center;
    helios::vec3 global_anchor;
    helios::vec3 size;
    helios::vec3 global_size;
    helios::int3 global_ijk;
    helios::int3 global_count;
    //! Rotation of the grid cell about the z-axis in radians
    float azimuthal_rotation;
    float leaf_area;
    float Gtheta;
    float ground_height;
    float vegetation_height;
    float maximum_height;
    // ---- LAD inversion uncertainty (sufficient statistics + sampling variance) ----
    // These quantify the statistical SAMPLING uncertainty of the leaf-area inversion,
    // conditional on the beams that entered the voxel (Pimont et al. 2018, RSE 215:343-370).
    // They do NOT capture occlusion/coverage bias (voxels shadowed so beams never penetrate).
    int beam_count = -1; //!< N: number of beams that entered the voxel (-1 if not computed)
    float I_rdi = 0.f; //!< Relative density index I = 1 - P (fraction of beams intercepted)
    float zbar_e = 0.f; //!< Mean beam path length through the voxel [m]
    float var_path = 0.f; //!< Empirical variance of per-beam path lengths [m^2]
    float L1_element = -1.f; //!< Single-element optical depth L1 = lambda1*delta (-1 if element size unknown)
    float LAD_variance = -1.f; //!< Sampling variance of LAD [1/m]^2 (terms a+b); -1 if undefined
    bool ci_valid = false; //!< True if (L, L1, N) fall within the Pimont Table-3 CI-validity envelope
    GridCell(helios::vec3 __center, helios::vec3 __global_anchor, helios::vec3 __size, helios::vec3 __global_size, float __azimuthal_rotation, helios::int3 __global_ijk, helios::int3 __global_count) {
        center = __center;
        global_anchor = __global_anchor;
        size = __size;
        global_size = __global_size;
        azimuthal_rotation = __azimuthal_rotation;
        global_ijk = __global_ijk;
        global_count = __global_count;
        leaf_area = 0;
        Gtheta = 0;
        ground_height = 0;
        vegetation_height = 0;
        maximum_height = 0;
    }
};

//! Geometric pattern that maps a scan's (row,column) table indices to beam directions
/**
 * Determines how the (row, column) scan-table indices are converted to beam directions. The default \ref SCAN_PATTERN_RASTER
 * is a uniform angular grid in zenith and azimuth (panoramic terrestrial laser scanner).
 * \ref SCAN_PATTERN_SPINNING_MULTIBEAM models a rotating multi-channel sensor (e.g. Velodyne, Ouster, Hesai) where each table
 * row corresponds to a laser channel fired at a fixed - and generally non-uniformly spaced - zenith angle, while each column is
 * a uniform azimuth step. \ref SCAN_PATTERN_RISLEY_PRISM models a rotating-Risley-prism scanner (the optical mechanism used by
 * Livox rosette-pattern sensors such as the Mid-40/Mid-70/Avia): a single beam is refracted through a stack of continuously
 * rotating wedge prisms, tracing a non-repetitive rosette inside a circular field of view. It is non-separable - each column is
 * one pulse whose direction comes from the prism optics at that pulse's time, not from a row x column angular grid - so it is
 * stored as an Ntheta=1 (single-row) table and is always trajectory-driven. The raster and spinning patterns share the same
 * Ntheta x Nphi table storage, so all downstream processing (ray tracing, hit tables, leaf-area and leaf-angle inversion) is
 * common to both.
 */
enum ScanPattern {
    //! Uniform angular grid: zenith uniformly spaced over [thetaMin, thetaMax], azimuth over [phiMin, phiMax]
    SCAN_PATTERN_RASTER = 0,
    //! Rotating multi-channel sensor: each row is a laser channel at a fixed zenith angle (see \ref ScanMetadata::beamZenithAngles), each column a uniform azimuth step
    SCAN_PATTERN_SPINNING_MULTIBEAM = 1,
    //! Rotating-Risley-prism scanner (Livox-style rosette): each column is one pulse whose body-frame direction is computed by refracting the beam through the rotating prisms (see \ref ScanMetadata::risley_prisms) at that pulse's time. Stored as a single-row (Ntheta=1) table; always trajectory-driven.
    SCAN_PATTERN_RISLEY_PRISM = 2
};

//! High-level, introspective descriptor of how a scan was acquired
/**
 * Combines the geometric beam pattern (see \ref ScanPattern) and the platform motion into a single descriptor so a scan
 * can be queried ("how was this acquired?") without reverse-engineering it from \ref ScanMetadata::isMoving,
 * \ref ScanMetadata::scanPattern, and \ref ScanMetadata::phiMax. It is set by the scan-creation entry points and is
 * purely descriptive: the underlying mechanism is still driven by \ref ScanMetadata::scanPattern and
 * \ref ScanMetadata::isMoving.
 */
enum ScanMode {
    //! Uniform angular grid acquired from a single fixed origin (static terrestrial / tripod scan)
    SCAN_MODE_STATIC_RASTER = 0,
    //! Uniform angular grid acquired while the platform moves along a trajectory (mobile/airborne raster sensor)
    SCAN_MODE_MOVING_RASTER = 1,
    //! Continuously-spinning multi-channel sensor (always trajectory-driven; a stationary capture is two coincident poses)
    SCAN_MODE_SPINNING = 2,
    //! Rotating-Risley-prism rosette sensor (Livox-style; always trajectory-driven; a stationary capture is two coincident poses separated in time by the acquisition duration)
    SCAN_MODE_RISLEY_PRISM = 3
};

//! How the analytic-waveform synthetic scanner reports the returns detected along each pulse
/**
 * Selects how many points a pulse contributes when synthetic-scan waveform processing is active (more than one ray per
 * pulse; see \ref LiDARcloud::syntheticScan). With \ref RETURN_MODE_MULTI every detected return above the detection
 * threshold is reported (discrete multi-return instrument with no return limit). With \ref RETURN_MODE_SINGLE a limited
 * number of returns per pulse is reported - at most \ref ScanMetadata::maxReturns of them (default 1 = classic
 * single-return, 2 = dual-return, N = N-return) - selected by \ref SingleReturnSelection. In single-return mode (maxReturns
 * = 1) two surfaces falling within the pulse range-resolution merge into one blended return at an intermediate range,
 * reproducing the "ghost"/"mixed pixel" point that a real single-return instrument records at an edge. A single ray per
 * pulse always produces an idealized exact intersection regardless of mode.
 *
 * \ref RETURN_MODE_MULTI is the idealized instrument with no return limit; it ignores \ref ScanMetadata::maxReturns. A
 * real discrete-return instrument that records up to N echoes per pulse is modeled with \ref RETURN_MODE_SINGLE,
 * \ref ScanMetadata::maxReturns = N and \ref SINGLE_RETURN_FIRST, which reports the N nearest of the returns
 * \ref RETURN_MODE_MULTI resolves (with \ref ScanMetadata::recordPartialMisses false the two records are otherwise identical).
 */
enum ReturnMode {
    //! Report every detected return above the detection threshold (discrete multi-return, no return limit)
    RETURN_MODE_MULTI = 0,
    //! Report at most \ref ScanMetadata::maxReturns detector-selected returns per pulse (see \ref SingleReturnSelection)
    RETURN_MODE_SINGLE = 1
};

//! Which return(s) a limited-return instrument reports when a pulse resolves more returns than the return limit
/** Used only when \ref ReturnMode is \ref RETURN_MODE_SINGLE. When a pulse produces more returns than
 *  \ref ScanMetadata::maxReturns, this policy selects which subset to keep (the kept subset is always reported nearest-first).
 *  Mirrors the configurable first/last/strongest selection of real discrete-return scanners. \ref SINGLE_RETURN_STRONGEST,
 *  \ref SINGLE_RETURN_FIRST and \ref SINGLE_RETURN_LAST each keep the top \ref ScanMetadata::maxReturns returns by a single
 *  key; \ref SINGLE_RETURN_STRONGEST_PLUS_LAST instead keeps the strongest-plus-last pair (1 or 2 returns) and ignores
 *  \ref ScanMetadata::maxReturns. */
enum SingleReturnSelection {
    //! Keep the return(s) with the largest intensity (echo amplitude)
    SINGLE_RETURN_STRONGEST = 0,
    //! Keep the nearest return(s) (smallest range)
    SINGLE_RETURN_FIRST = 1,
    //! Keep the farthest return(s) (largest range)
    SINGLE_RETURN_LAST = 2,
    //! Dual return: keep the strongest return AND the last (farthest) return of the pulse, deduplicated to one when they
    //! are the same return. Models the "strongest + last" dual-return mode of real discrete-return scanners. Intrinsically
    //! yields 1 or 2 returns and ignores \ref ScanMetadata::maxReturns.
    SINGLE_RETURN_STRONGEST_PLUS_LAST = 3
};

//! Additional transmission statistics a leaf-area inversion can gather in the same walk of the beams
/** Enabled with \ref LiDARcloud::enableLeafAreaChannels(). Each channel is a second Beer's-law inversion over the same
 *  voxels, solved at G(theta) = 1, so its result is an extinction coefficient (leaf area density times G). */
enum LeafAreaChannel {
    //! Every beam's first return alone, as if the scan had recorded one return per pulse ("first hits")
    LEAFAREA_CHANNEL_FIRST_RETURN = 0,
    //! Every return of the beams in the subset, equally weighted: the main inversion restricted to those beams
    LEAFAREA_CHANNEL_SUBSET = 1,
    //! The first return of the beams in the subset
    LEAFAREA_CHANNEL_SUBSET_FIRST_RETURN = 2
};

//! A single rotating wedge prism in a Risley-prism beam deflector
/**
 * One element of the rotating-prism stack used by a \ref SCAN_PATTERN_RISLEY_PRISM scan. Each prism is a glass wedge with one
 * face perpendicular to the optical axis and one face tilted by the wedge angle; it deflects the transmitted beam by refraction
 * and rotates continuously about the optical axis. A pair of such prisms with different (and generally incommensurate) rotation
 * rates traces the characteristic non-repetitive rosette of a Livox sensor. The beam direction is computed by non-paraxial ray
 * tracing - refracting the beam through both faces of each prism with the vector form of Snell's law - so the maximum beam
 * deflection, and therefore the circular field of view, is an emergent property of the wedge angles and refractive indices,
 * not a directly specified parameter.
 */
struct RisleyPrism {

    //! Default Risley prism (no deflection)
    RisleyPrism() : wedge_angle(0.0), refractive_index(1.0), rotor_rate(0.0), phase(0.0) {
    }

    //! Construct a Risley prism
    /**
     * \param[in] wedge_angle  Wedge (inclination) angle of the prism in radians
     * \param[in] refractive_index  Refractive index of the prism glass
     * \param[in] rotor_rate  Rotation rate of the prism about the optical axis in radians per second (the sign sets the direction of rotation; a counter-rotating pair traces a rosette)
     * \param[in] phase  Initial clocking angle of the wedge about the optical axis in radians at scan time t=0 (defaults to 0)
     */
    RisleyPrism(double wedge_angle, double refractive_index, double rotor_rate, double phase = 0.0) : wedge_angle(wedge_angle), refractive_index(refractive_index), rotor_rate(rotor_rate), phase(phase) {
    }

    //! Wedge (inclination) angle of the prism in radians
    double wedge_angle;
    //! Refractive index of the prism glass
    double refractive_index;
    //! Rotation rate of the prism about the optical axis in radians per second (sign sets the rotation direction)
    double rotor_rate;
    //! Initial clocking angle of the wedge about the optical axis in radians at scan time t=0
    double phase;
};

//! Structure containing metadata for a scan
/** A static raster scan is initialized by providing 1) the origin of the scan (see \ref origin), 2) the number of zenithal scan directions (see \ref Ntheta), 3) the range of zenithal scan angles (see \ref thetaMin, \ref thetaMax), 4) the number of
azimuthal scan directions (see \ref Nphi), 5) the range of azimuthal scan angles (see \ref phiMin, \ref phiMax). This creates a grid of Ntheta x Nphi scan points which are all initialized as misses.  Points are set as hits using the addHitPoint()
function. There are various functions to query the scan data. \note During synthetic scan generation the raster pattern models the continuous azimuth rotation of a real terrestrial scanner: the azimuth drifts across each zenith column by one column step
((phiMax-phiMin)/(Nphi-1)), so the emitted zenith columns are slightly skewed (tilted) rather than perfectly vertical. The drift is sub-cell ((phiMax-phiMin)/((Nphi-1)*Ntheta) per zenith step) and is not reflected in the nominal (row,column) grid
mapping used by \ref rc2direction() / \ref direction2rc(). The same Ntheta x Nphi grid storage backs the other scan patterns and modes (see \ref ScanPattern and \ref ScanMode): a spinning multibeam scan stores per-channel zenith angles in
\ref beamZenithAngles, and a moving-platform scan additionally carries a 6-DOF trajectory (\ref traj_t, \ref traj_pos, \ref traj_quat) with the derived rotation rate and revolution count (\ref rotation_rate, \ref n_revolutions). Prefer the
high-level entry points \ref LiDARcloud::addScanSpinning() and \ref LiDARcloud::addScanMovingRaster() to set up moving/spinning scans from physical instrument parameters.
*/
struct ScanMetadata {

    //! Default LiDAR scan data structure
    ScanMetadata();

    //! Create a LiDAR scan data structure
    /**
     * \param[in] origin  (x,y,z) position of the scanner
     * \param[in] Ntheta  Number of scan points in the theta (zenithal) direction
     * \param[in] thetaMin  Minimum scan angle in the theta (zenithal) direction in radians
     * \param[in] thetaMax  Maximum scan angle in the theta (zenithal) direction in radians
     * \param[in] Nphi  Number of scan points in the phi (azimuthal) direction
     * \param[in] phiMin  Minimum scan angle in the phi (azimuthal) direction in radians
     * \param[in] phiMax  Maximum scan angle in the phi (azimuthal) direction in radians
     * \param[in] exitDiameter  Diameter of the laser pulse at exit from the scanner in meters
     * \param[in] beamDivergence  Divergence angle of the laser beam in radians
     * \param[in] rangeNoiseStdDev  Standard deviation of Gaussian range (along-beam) measurement noise in meters (0 disables noise)
     * \param[in] angleNoiseStdDev  Standard deviation of Gaussian angular (beam-pointing) jitter in radians (0 disables jitter)
     * \param[in] columnFormat  Vector of strings specifying the columns of the scan ASCII file for input/output
     * \param[in] scanTiltRoll  Global scanner tilt roll angle in radians (right-hand rotation about the body lateral axis; 0 = perfectly level) [optional]
     * \param[in] scanTiltPitch  Global scanner tilt pitch angle in radians (right-hand rotation about the body forward/azimuth-zero axis; 0 = perfectly level) [optional]
     * \param[in] scanAzimuthOffset  Global scanner azimuth (heading) offset in radians (right-hand rotation about the world +z axis applied on top of the azimuth sweep; 0 = no offset) [optional]
     */
    ScanMetadata(const helios::vec3 &origin, uint Ntheta, float thetaMin, float thetaMax, uint Nphi, float phiMin, float phiMax, float exitDiameter, float beamDivergence, float rangeNoiseStdDev, float angleNoiseStdDev,
                 const std::vector<std::string> &columnFormat, float scanTiltRoll = 0.f, float scanTiltPitch = 0.f, float scanAzimuthOffset = 0.f);

    //! Create a spinning multibeam LiDAR scan data structure (e.g. Velodyne/Ouster/Hesai rotating multi-channel sensor)
    /**
     * Each laser channel is fired at a fixed zenith angle (taken from \p beamZenithAngles) as the sensor head rotates through a
     * uniform sequence of azimuth angles. The scan is stored as an Ntheta x Nphi table where Ntheta equals the number of channels
     * (rows) and Nphi is the number of azimuth steps (columns), so all downstream processing is shared with raster scans. The
     * \ref scanPattern is set to \ref SCAN_PATTERN_SPINNING_MULTIBEAM and \ref thetaMin / \ref thetaMax are set to the minimum and
     * maximum of \p beamZenithAngles.
     * \note This is the low-level grid primitive. To set up a spinning multibeam scan from physical instrument parameters
     * (channel elevations, azimuth resolution, PRF, trajectory) with the azimuth grid, rotation rate, and revolution count
     * derived internally, use \ref LiDARcloud::addScanSpinning() instead.
     * \param[in] origin  (x,y,z) position of the scanner
     * \param[in] beamZenithAngles  Per-channel zenith angles in radians (zenith convention: 0 = upward, pi/2 = horizontal, pi = downward). Its size sets Ntheta. Manufacturer spec sheets typically list channel angles as elevation above the horizon;
     * zenith = pi/2 - elevation.
     * \param[in] Nphi  Number of azimuth steps (columns) per rotation
     * \param[in] phiMin  Minimum scan angle in the phi (azimuthal) direction in radians
     * \param[in] phiMax  Maximum scan angle in the phi (azimuthal) direction in radians
     * \param[in] exitDiameter  Diameter of the laser pulse at exit from the scanner in meters
     * \param[in] beamDivergence  Divergence angle of the laser beam in radians
     * \param[in] rangeNoiseStdDev  Standard deviation of Gaussian range (along-beam) measurement noise in meters (0 disables noise)
     * \param[in] angleNoiseStdDev  Standard deviation of Gaussian angular (beam-pointing) jitter in radians (0 disables jitter)
     * \param[in] columnFormat  Vector of strings specifying the columns of the scan ASCII file for input/output
     * \param[in] scanTiltRoll  Global scanner tilt roll angle in radians (right-hand rotation about the body lateral axis; 0 = perfectly level) [optional]
     * \param[in] scanTiltPitch  Global scanner tilt pitch angle in radians (right-hand rotation about the body forward/azimuth-zero axis; 0 = perfectly level) [optional]
     * \param[in] scanAzimuthOffset  Global scanner azimuth (heading) offset in radians (right-hand rotation about the world +z axis applied on top of the azimuth sweep; 0 = no offset) [optional]
     */
    ScanMetadata(const helios::vec3 &origin, const std::vector<float> &beamZenithAngles, uint Nphi, float phiMin, float phiMax, float exitDiameter, float beamDivergence, float rangeNoiseStdDev, float angleNoiseStdDev,
                 const std::vector<std::string> &columnFormat, float scanTiltRoll = 0.f, float scanTiltPitch = 0.f, float scanAzimuthOffset = 0.f);

    //! File containing hit point data
    std::string data_file;

    //! Number of zenithal angles in scan (rows)
    uint Ntheta;
    //! Minimum zenithal angle of scan in radians
    /**
     * \note Zenithal angles range from 0 (upward) to pi (downward).
     */
    float thetaMin;
    //! Maximum zenithal angle of scan in radians
    /**
     * \note Zenithal angles range from 0 (upward) to pi (downward).
     */
    float thetaMax;

    //! Number of azimuthal angles in scan (columns)
    uint Nphi;
    //! Minimum azimuthal angle of scan in radians
    /**
     * \note Azimuthal angles start at 0 (x=+,y=0) to 2pi (x=0,y=+) through 2pi.
     */
    float phiMin;
    //! Maximum azimuthal angle of scan in radians
    /**
     * \note Azimuthal angles start at 0 (x=+,y=0) to 2pi (x=0,y=+) through 2pi.
     */
    float phiMax;

    //!(x,y,z) coordinate of scanner location
    helios::vec3 origin;

    //! Diameter of laser pulse at exit from the scanner
    /**
     * \note This is not needed for single-return instruments, and is only used for synthetic scan generation.
     */
    float exitDiameter;

    //! Divergence angle of the laser beam in radians
    /**
     * \note This is not needed for single-return instruments, and is only used for synthetic scan generation.
     */
    float beamDivergence;

    //! Standard deviation of Gaussian range (along-beam) measurement noise in meters
    /**
     * Realistic LiDAR positional error is anisotropic: it is dominated by an error in the measured range (distance), which
     * displaces the hit point along the beam direction rather than isotropically in (x,y,z). During synthetic scan generation
     * the measured range of each return is perturbed by a zero-mean Gaussian draw with this standard deviation, and the hit
     * point is reconstructed along the nominal beam direction. A value of 0 disables range noise.
     * \note This is only used for synthetic scan generation.
     */
    float rangeNoiseStdDev;

    //! Standard deviation of Gaussian angular (beam-pointing) jitter in radians
    /**
     * Real LiDAR instruments have a small random error in the pointing direction of each emitted pulse. This contributes
     * the across-beam (lateral) component of the per-point positional error, which grows with range as approximately
     * range times this standard deviation, and is distinct from the within-beam spread produced by beam divergence. During
     * synthetic scan generation the nominal beam direction of each pulse is perturbed by an independent zero-mean Gaussian
     * angular offset with this standard deviation before ray tracing, so the whole beam (including any divergence cone and
     * finite aperture) is rotated together. A value of 0 disables angular jitter.
     * \note This is only used for synthetic scan generation.
     */
    float angleNoiseStdDev;

    //! Return-reporting mode for analytic-waveform synthetic scans
    /**
     * Selects whether a pulse reports all detected returns (\ref RETURN_MODE_MULTI, the default) or a single
     * detector-selected return (\ref RETURN_MODE_SINGLE). Only takes effect when more than one ray per pulse is fired (see
     * \ref LiDARcloud::syntheticScan); a single ray per pulse always produces an idealized exact intersection.
     * \note This is only used for synthetic scan generation.
     */
    ReturnMode returnMode = RETURN_MODE_MULTI;

    //! Which return(s) to keep in single/limited-return mode (see \ref SingleReturnSelection)
    /**
     * Used only when \ref returnMode is \ref RETURN_MODE_SINGLE. When a pulse resolves more returns than \ref maxReturns,
     * this policy selects which subset to keep (\ref SINGLE_RETURN_FIRST keeps the nearest, \ref SINGLE_RETURN_LAST the
     * farthest, \ref SINGLE_RETURN_STRONGEST the highest-amplitude). \ref SINGLE_RETURN_STRONGEST_PLUS_LAST is special: it
     * keeps the strongest return plus the last (farthest) return (deduplicated to one when they coincide) and ignores
     * \ref maxReturns, reporting 1 or 2 returns.
     * \note This is only used for synthetic scan generation.
     */
    SingleReturnSelection singleReturnSelection = SINGLE_RETURN_STRONGEST;

    //! Maximum number of returns reported per pulse in single/limited-return mode
    /**
     * Used only when \ref returnMode is \ref RETURN_MODE_SINGLE. 1 = classic single-return (the default), 2 = dual-return,
     * N = N-return; the kept returns are the subset chosen by \ref singleReturnSelection, always ordered nearest-first.
     * Ignored when \ref returnMode is \ref RETURN_MODE_MULTI (which reports every detected return; synthetic scanning prints a
     * warning when this is not 1 in that mode), and also ignored when \ref singleReturnSelection is
     * \ref SINGLE_RETURN_STRONGEST_PLUS_LAST (which intrinsically reports 1 or 2 returns). An N-echo discrete-return
     * instrument is \ref RETURN_MODE_SINGLE with maxReturns N and \ref SINGLE_RETURN_FIRST. Must be >= 1.
     * \note This is only used for synthetic scan generation.
     */
    int maxReturns = 1;

    //! Range resolution (transmit pulse range-extent) in meters, used to merge sub-ray hits into discrete returns
    /**
     * Two surfaces separated by less than this distance fall within one transmit pulse and merge into a single detected
     * return at the energy-weighted range, reproducing the range-resolution / dead-zone limit of a real instrument (roughly
     * c*pulse_duration/2). When 0 the synthetic scanner falls back to the pulse_distance_threshold argument of
     * \ref LiDARcloud::syntheticScan.
     * \note This is only used for synthetic scan generation.
     */
    float pulseWidth = 0.f;

    //! Minimum return energy fraction for a return to be detected (noise floor)
    /**
     * A detected return whose intensity (range-normalized echo amplitude, expressed as a fraction of the total per-pulse
     * beam energy) is below this value is discarded, modeling the minimum detectable signal above the noise floor of a real
     * instrument. Set to 0 to disable suppression so every return is reported.
     *
     * The default of 0.001 (-30 dB) matches the noise floor measured in terrestrial RIEGL scans, where the weakest
     * detected echo lies 30-40 dB below a full-footprint leaf return (0.0002-0.002 of the pulse energy) at 3-80 m. A
     * threshold under 1/N has no effect with N sub-rays per pulse (no return can be weaker than one sub-ray), so at the
     * recommended ~40 rays/pulse every resolved return is reported, as a real instrument would. The number of weak
     * returns per pulse then grows slowly with N (each sub-ray stands for a smaller sliver of the footprint); raising the
     * threshold to ~2/N suppresses those single-sub-ray returns at the cost of discarding partial interceptions a real
     * instrument would detect, which biases leaf-area inversion low.
     * \note This is only used for synthetic scan generation.
     */
    float detectionThreshold = 0.001f;

    //! Whether a multi-return pulse also records the energy that escaped it as a miss point
    /**
     * With miss recording on, a \ref RETURN_MODE_MULTI pulse that is only partly intercepted also writes a miss point
     * (intensity 0) for the part of the beam that left the scene. A real instrument never records that point: it reports
     * the returns it detected and nothing for the escaped energy. Leaf-area inversion that weights a pulse's returns
     * equally reads close to unbiased with these points and HIGH without them, because a partial edge hit then counts as
     * a full interception. Set to false to produce the record a real instrument (plus a gap-filled miss for each fully
     * transmitted pulse) would provide. Fully transmitted pulses are always recorded as a miss when miss recording is on.
     * \ref RETURN_MODE_SINGLE never records a partial miss.
     * \note This is only used for synthetic scan generation.
     */
    bool recordPartialMisses = true;

    //! Global scanner tilt roll angle in radians (right-hand rotation about the body lateral axis)
    /**
     * Real terrestrial laser scanners are never perfectly leveled; a dual-axis inclinometer reports the residual tilt of the
     * scanner spin axis away from true vertical (plumb) as two orthogonal angles. This field is the roll component: a right-hand
     * rotation of the entire scan frame (the fan of ray directions) about the body lateral axis, applied about the scanner
     * origin during synthetic scan generation. The body frame is right-handed and Z-up, matching commercial scanners (e.g.
     * RIEGL SOCS): the forward axis is the horizontal projection of the azimuth-zero (\ref phiMin) scan direction, and the
     * lateral axis completes the right-handed frame. When \ref phiMin is 0 the lateral axis is the world +x axis. A value of 0
     * corresponds to a perfectly level scanner.
     * \note The sign convention is right-handed; commercial scanners do not share a universal inclinometer sign convention, so
     *       when matching a specific instrument the sign should be verified against that instrument's reported tilt.
     * \note This is only used for synthetic scan generation. See also \ref scanTilt_pitch.
     */
    float scanTilt_roll;

    //! Global scanner tilt pitch angle in radians (right-hand rotation about the body forward/azimuth-zero axis)
    /**
     * Pitch component of the global scanner tilt (see \ref scanTilt_roll): a right-hand rotation of the entire scan frame about
     * the body forward axis (the horizontal projection of the azimuth-zero / \ref phiMin scan direction), applied about the
     * scanner origin during synthetic scan generation. When \ref phiMin is 0 the forward axis is the world +y axis. Together
     * \ref scanTilt_roll and \ref scanTilt_pitch model the two angles reported by a real dual-axis inclinometer. A value of 0
     * corresponds to a perfectly level scanner. Roll is applied before pitch.
     * \note This is only used for synthetic scan generation.
     */
    float scanTilt_pitch;

    //! Global scanner azimuth (heading) offset in radians (right-hand rotation about the world vertical +z axis)
    /**
     * Yaw component of the global scanner orientation that completes the roll/pitch/yaw (\ref scanTilt_roll,
     * \ref scanTilt_pitch, azimuth) triad used by real instruments. While roll and pitch come from the dual-axis
     * inclinometer, the azimuth (heading) is the compass orientation of the scanner about the local vertical. This field
     * applies a right-hand rotation of the entire scan frame (the fan of ray directions and the tilt body axes) about the
     * world +z axis, about the scanner origin, during synthetic scan generation. It is applied as a heading offset on top
     * of the per-scan azimuth sweep [\ref phiMin, \ref phiMax]: the rotation order is yaw (azimuth) first, then pitch, then
     * roll. A value of 0 leaves the azimuth-zero (\ref phiMin) direction unchanged.
     * \note The sign convention is right-handed (counter-clockwise about +z when viewed from above). Commercial scanners do
     *       not share a universal heading sign convention, so when matching a specific instrument the sign should be
     *       verified against that instrument's reported azimuth.
     * \note This is only used for synthetic scan generation. See also \ref scanTilt_roll and \ref scanTilt_pitch.
     */
    float scanTilt_azimuth;

    //! Vector of strings specifying the columns of the scan ASCII file for input/output
    std::vector<std::string> columnFormat;

    //! Geometric pattern that maps scan-table (row,column) indices to beam directions
    /** Defaults to \ref SCAN_PATTERN_RASTER (uniform angular grid). When set to \ref SCAN_PATTERN_SPINNING_MULTIBEAM the
     *  per-channel zenith angles in \ref beamZenithAngles define the row directions instead of uniform [thetaMin,thetaMax] spacing.
     */
    ScanPattern scanPattern;

    //! Per-channel zenith angles for a spinning multibeam scan, in radians
    /** Used only when \ref scanPattern is \ref SCAN_PATTERN_SPINNING_MULTIBEAM. The number of entries equals \ref Ntheta (one per
     *  laser channel / row) and the values need not be uniformly spaced. Zenith convention: 0 = upward, pi/2 = horizontal,
     *  pi = downward. Manufacturer spec sheets typically list channel angles as elevation above the horizon, so zenith =
     *  pi/2 - elevation. Empty for \ref SCAN_PATTERN_RASTER scans.
     */
    std::vector<float> beamZenithAngles;

    //! Rotating wedge prisms of a Risley-prism (Livox-style rosette) scan
    /** Used only when \ref scanPattern is \ref SCAN_PATTERN_RISLEY_PRISM. The beam is refracted in order through each prism in
     *  this stack (a Livox sensor uses two counter-rotating prisms; the underlying model supports any number). The per-pulse
     *  body-frame beam direction is computed by full Snell's-law refraction through the rotating prisms at the pulse's time
     *  (see \ref rc2direction). Empty for the other scan patterns.
     */
    std::vector<RisleyPrism> risley_prisms;

    //! Refractive index of the medium surrounding the Risley prisms (air)
    /** Used only when \ref scanPattern is \ref SCAN_PATTERN_RISLEY_PRISM. Defaults to 1.0 (vacuum/air). */
    double risley_refractive_index_air = 1.0;

    //! Convert the (row,column) of hit point in a scan to a direction vector
    /**
     * For a raster scan the grid samples inclusive endpoints: row 0 is at \ref thetaMin and row Ntheta-1 at
     * \ref thetaMax, column 0 is at \ref phiMin and column Nphi-1 at \ref phiMax, so the azimuth increases with
     * column across the sweep from \ref phiMin to \ref phiMax. For a spinning multibeam scan the zenith of each row is
     * that channel's fixed angle and the azimuth step is periodic ((phiMax-phiMin)/Nphi, exclusive endpoint) so that no
     * wrap column is duplicated. This is the same grid the synthetic scan generator emits.
     * \param[in] row  Index of hit point in the theta (zenithal) direction.
     * \param[in] column  Index of hit point in the phi (azimuthal) direction.
     * \return Spherical vector corresponding to the ray direction for the given hit point.
     */
    helios::SphericalCoord rc2direction(uint row, uint column) const;

    //! Convert the scan ray direction into (row,column) table index
    /**
     * The inverse of \ref rc2direction(): a direction on the nominal scan grid maps back to the cell that produced it.
     * The azimuth is unwrapped relative to \ref phiMin before binning, so a direction obtained from
     * \ref LiDARcloud::getHitRaydir() (whose azimuth is normalized to [0,2pi)) is handled correctly even when the
     * scan's sweep crosses 360 degrees. The returned indices are clamped to the scan's grid.
     * \param[in] direction  Spherical vector corresponding to the ray direction for the given hit point.
     * \return (row,column) table index for the given hit point
     */
    helios::int2 direction2rc(const helios::SphericalCoord &direction) const;

    // ---- Moving-platform (mobile/airborne) scan support ----
    // When isMoving is true the scanner pose is driven by a dense timestamped 6-DOF trajectory and the
    // synthetic scan generates a per-pulse origin and orientation instead of a single static origin. The
    // static scanTilt_roll/pitch/azimuth fields are NOT applied in this mode: attitude comes entirely from
    // the trajectory quaternions composed with the fixed boresight misalignment. When isMoving is false the
    // scan uses a single static origin. Populated via \ref LiDARcloud::addScanMoving().

    //! Whether this scan uses a moving-platform trajectory (true) or a single static origin (false)
    bool isMoving = false;

    //! Monotonically increasing trajectory sample times in seconds (size M)
    std::vector<double> traj_t;

    //! Trajectory platform (body-frame origin) positions in world coordinates, one per \ref traj_t entry (size M)
    std::vector<helios::vec3> traj_pos;

    //! Trajectory platform orientations as quaternions (qx,qy,qz,qw), one per \ref traj_t entry (size M)
    /**
     * Hamilton convention, body->world: the quaternion rotates a vector expressed in the platform body frame
     * into the world frame. Stored as (x,y,z,w) in a \ref helios::vec4.
     */
    std::vector<helios::vec4> traj_quat;

    //! Position of the sensor optical center in the platform body frame, in meters (lever arm)
    helios::vec3 lever_arm = helios::make_vec3(0, 0, 0);

    //! Fixed sensor rotational misalignment (boresight) as roll/pitch/yaw in radians, in the body frame
    helios::vec3 boresight_rpy = helios::make_vec3(0, 0, 0);

    //! Time between consecutive pulses in seconds (= 1 / pulse_rate_hz). For static scans this defaults to 1.0
    //! so per-pulse timestamps equal the pulse ordinal.
    double pulse_period = 1.0;

    //! Time of the first pulse (pulse ordinal 0) in seconds. Relative time; no absolute GPS epoch.
    double t0 = 0.0;

    // ---- Self-describing acquisition descriptors ----
    // These make a scan introspectable ("how was it acquired / how fast did it spin / how many revolutions?")
    // without reverse-engineering the answer from scanPattern, isMoving, and phiMax. They are set by the
    // high-level scan-creation entry points (\ref LiDARcloud::addScanSpinning, \ref LiDARcloud::addScanMovingRaster,
    // etc.) and are purely descriptive; the underlying mechanism is still scanPattern + isMoving.

    //! High-level acquisition-mode descriptor (see \ref ScanMode)
    ScanMode scanMode = SCAN_MODE_STATIC_RASTER;

    //! Number of azimuth firing steps per full 360-degree revolution (spinning multibeam scans only; 0 otherwise)
    uint steps_per_rev = 0;

    //! Sensor-head rotation rate in revolutions per second (spinning multibeam scans only; 0 otherwise)
    /** Derived internally as PRF / (channels * steps_per_rev). */
    double rotation_rate = 0.0;

    //! Total number of full 360-degree revolutions collected (spinning multibeam scans only; may be fractional; 0 otherwise)
    /** Derived internally as rotation_rate * trajectory_duration. */
    double n_revolutions = 0.0;

    //! Interpolate the platform pose at trajectory time \p t (moving-platform scans only)
    /**
     * Brackets \p t in \ref traj_t by binary search, linearly interpolates \ref traj_pos, and spherically
     * interpolates (SLERP) \ref traj_quat. Times outside [traj_t.front(), traj_t.back()] are clamped to the
     * nearest endpoint. Throws via helios_runtime_error if the trajectory is empty, the three trajectory
     * vectors differ in length, or \ref traj_t is not strictly increasing.
     * \param[in] t  Query time in seconds.
     * \param[out] pos  Interpolated platform position in world coordinates.
     * \param[out] quat  Interpolated platform orientation quaternion (qx,qy,qz,qw), Hamilton body->world.
     */
    void poseAt(double t, helios::vec3 &pos, helios::vec4 &quat) const;
};

//! Primary class for terrestrial LiDAR scan
class LiDARcloud {
public:
    //! Returns the last leaf-area inversion inferred from `target_count` rather than read from the cloud
    /** Filled by \ref calculateLeafArea(). When a pulse has fewer returns in the cloud than its `target_count`, the removed returns
        are placed from the surviving `target_index` values: below the smallest are before it, above the largest are beyond it,
        and any in between cannot be placed. All counts are per return except the
        two `beams_*` fields, which count pulses. `hidden_before` is expected after any culling of near returns and changes
        nothing; `hidden_after` changes the per-voxel transmittance and is the count a caller would report; `hidden_ambiguous`
        returns could not be placed and were left out, so a non-zero value means the cloud was cropped INSIDE the grid and the
        inversion is biased for the affected beams. */
    struct CroppedReturnStats {
        uint64_t beams_with_hidden_returns = 0; //!< Pulses with at least one return recovered from `target_count`
        uint64_t hidden_before = 0; //!< Removed returns placed before the first surviving return (no effect on P)
        uint64_t hidden_after = 0; //!< Removed returns placed beyond the last surviving return (counted as transmitted)
        uint64_t hidden_ambiguous = 0; //!< Removed returns between two surviving returns (position unknown; not counted)
        uint64_t beams_ambiguous = 0; //!< Pulses carrying at least one ambiguous removed return
        uint64_t standins_ignored = 0; //!< Stand-in misses left out of the counts because the inference covered them
    };

    //! A scan's returns held outside the point cloud, read by \ref gapfillMissesStreamed() and \ref triangulateHitPointsStreamed() through a callback
    /** \c read is asked for the returns in a range of positions, and must write the position of each into \p xyz (x,y,z per
        return) and one value per label into \p values (row-major, the labels in the order of \c labels), leaving NaN for a
        value a return does not carry. \p xyz is null on the passes that need only the values. The same range may be asked
        for any number of times and must give the same returns each time. */
    struct ScanReturnSource {
        size_t count = 0; //!< Number of returns in the scan
        std::vector<std::string> labels; //!< Values supplied per return. Gap-filling reads "timestamp", or "row" and "column", or both, and "origin_x", "origin_y", "origin_z" for a moving-platform scan. Triangulation reads "target_index",
                                         //!< "target_count", "timestamp" and "is_miss", and the scalar field of a filter. Other labels are ignored.
        std::function<void(size_t first, size_t n, double *xyz, double *values)> read; //!< Supply returns [first, first+n)
    };

    //! A scan's gap-filled misses in the compact form the point cloud holds them in
    /** Gap-filling does not store a point per miss: it records which cells of the scan's raster returned nothing and the
        angular model that gives each cell its beam direction, from which a miss's position, time and origin are computed
        when asked for (see \ref gapfillMisses()). This structure is that record, read with \ref getVirtualMisses() and
        restored with \ref setVirtualMisses(), so a gap-fill result can be kept with a scan and attached again later
        without the scan's returns. It is a few megabytes for a raster of a hundred million pulses.

        A miss in row \c r and column \c c has zenith <tt>zenith_per_row[r]</tt> (or <tt>zenith_offset + zenith_step*r</tt>
        when the table is empty) and azimuth <tt>azimuth_offset + azimuth_column_step*c + azimuth_row_step*r</tt> (plus
        <tt>azimuth_per_row[r]</tt> when that table is not empty), measured in the frame below; it was fired at
        <tt>t0 + c*line_period + r*pulse_period</tt>, with the column period taken as <tt>Ntheta*pulse_period</tt> when
        \c line_period is zero. */
    struct VirtualMissData {
        uint Ntheta = 0; //!< Rows of the raster the misses lie on (the scan's measured size, see \ref getScanSizeTheta())
        uint Nphi = 0; //!< Columns of that raster
        std::vector<uint64_t> vacant; //!< One bit per raster cell, row-major: bit <tt>row*Nphi + column</tt> (64 to a word, least significant first) is set where the cell holds a miss
        double zenith_offset = 0.0; //!< Zenith of row 0 [rad]
        double zenith_step = 0.0; //!< Zenith advance per row [rad]
        double azimuth_offset = 0.0; //!< Azimuth of row 0, column 0 [rad]
        double azimuth_column_step = 0.0; //!< Azimuth advance per column [rad]
        double azimuth_row_step = 0.0; //!< Azimuth advance per row [rad]
        bool tilted_frame = false; //!< Whether the angles are measured in the fitted frame below rather than the world frame
        helios::vec3 frame_x = helios::make_vec3(1, 0, 0); //!< First axis of the fitted frame
        helios::vec3 frame_y = helios::make_vec3(0, 1, 0); //!< Second axis of the fitted frame
        helios::vec3 frame_z = helios::make_vec3(0, 0, 1); //!< Third axis of the fitted frame: the scanner head's rotation axis
        std::vector<double> zenith_per_row; //!< Zenith of each row [rad], where the sweep is not linear in the row; empty otherwise
        std::vector<double> azimuth_per_row; //!< Azimuth offset of each row [rad]; empty when there is none
        double zenith_residual = 0.0; //!< RMS residual of the zenith fit [rad]
        bool add_flags = false; //!< Whether the misses report `gapfillMisses_code`
        bool has_timestamps = false; //!< Whether the misses report a reconstructed `timestamp`
        double t0 = 0.0; //!< Time of the pulse at row 0, column 0 [s]
        double pulse_period = 1.0; //!< Time between consecutive pulses of a column [s]
        double line_period = 0.0; //!< Time from one column's first pulse to the next column's [s]; 0 for a continuous pulse train
        helios::vec3 origin; //!< Origin the misses of a static scan are fired from
        bool moving = false; //!< Moving-platform scan: each miss is fired from the platform pose at its time
    };

private:
    std::vector<ScanMetadata> scans;

    std::vector<HitPoint> hits;

    // ---- Columnar per-hit scalar data ----
    // Per-hit scalar fields are stored column-wise (one contiguous array per label) rather than as one
    // std::map<std::string,double> per hit. This makes bulk field extraction a cache-linear pass instead
    // of N cache-cold red-black-tree lookups, matching the speed of XYZ/RGB export.
    // INVARIANT: every column in hit_data_columns has length hits.size() at all times. Column slot `s`
    // holds label hit_data_labels[s]; a value is meaningful only where the column's presence bit for
    // hit i is set (a hit may be missing a value for a label). These structures are kept in lockstep
    // with the `hits` vector everywhere it is mutated (addHitPoint, addHitPoints, deleteHitPoint's
    // swap-and-pop, deleteHitPoints, clearHits, materializeVirtualMisses, the syntheticScan merge).
    //
    // Each column has a fixed storage type chosen when it is created (see \ref HitDataType and
    // \ref createHitDataColumn): 8-byte double for labels that need it (timestamps), 4-byte float for
    // measurements, 4-byte integer for counts and indices. Presence is one bit per hit, so a float or integer
    // label costs 4.125 bytes per hit.
    //
    // THREADING: values may be scattered into distinct rows from several threads, but presence bits
    // share 64-bit words between neighbouring rows, so presence is always written serially
    // (setPresent / setPresentRange after the parallel value scatter). Never set a presence bit from
    // inside a parallel region.
    struct HitDataColumn {
        HitDataType type;
        bool explicit_type = false; //!< Type fixed by createHitDataColumn(): never widened (see \ref HitDataType)
        std::vector<double> f64; //!< Populated when type == FLOAT64
        std::vector<float> f32; //!< Populated when type == FLOAT32
        std::vector<int32_t> i32; //!< Populated when type == INT32
        std::vector<uint64_t> present; //!< Presence bitset: hit i is present iff (present[i>>6] >> (i&63)) & 1
        size_t length = 0; //!< Number of rows (== hits.size())

        explicit HitDataColumn(HitDataType t) : type(t) {
        }

        size_t size() const {
            return length;
        }
        //! Grow (absent, zero-valued) or shrink to n rows.
        void resize(size_t n);
        void reserve(size_t n);
        //! Value at row i (caller checks presence). Widened to double regardless of storage type.
        double get(size_t i) const {
            switch (type) {
                case HitDataType::FLOAT32:
                    return double(f32[i]);
                case HitDataType::INT32:
                    return double(i32[i]);
                default:
                    return f64[i];
            }
        }
        //! Store v at row i, converting to the column type. The caller has established \ref accepts(v) (see
        //! LiDARcloud::prepareHitDataColumn), which is what makes the conversion well defined.
        void set(size_t i, double v) {
            switch (type) {
                case HitDataType::FLOAT32:
                    f32[i] = float(v);
                    break;
                case HitDataType::INT32:
                    i32[i] = int32_t(v);
                    break;
                default:
                    f64[i] = v;
                    break;
            }
        }
        //! Whether v is stored and read back exactly: always for FLOAT64; for FLOAT32 when a float represents v
        //! (a NaN or an infinity included); for INT32 when v is an integer in the 32-bit range.
        bool holds(double v) const {
            switch (type) {
                case HitDataType::FLOAT32:
                    return !std::isfinite(v) || (std::fabs(v) <= double(std::numeric_limits<float>::max()) && double(float(v)) == v);
                case HitDataType::INT32:
                    return std::isfinite(v) && v == std::floor(v) && v >= -2147483648.0 && v <= 2147483647.0;
                default:
                    return true;
            }
        }
        //! Whether v may be stored without widening: \ref holds(v), or -- for a FLOAT32 column the caller typed
        //! explicitly, which asked for float precision -- any value within the float range.
        bool accepts(double v) const {
            return holds(v) || (type == HitDataType::FLOAT32 && explicit_type && std::fabs(v) <= double(std::numeric_limits<float>::max()));
        }
        //! Convert the column to FLOAT64 in place, keeping every value exactly and every presence bit.
        void widenToFloat64();
        bool isPresent(size_t i) const {
            return ((present[i >> 6] >> (i & 63)) & 1ull) != 0;
        }
        void setPresent(size_t i) {
            present[i >> 6] |= (1ull << (i & 63));
        }
        void clearPresent(size_t i) {
            present[i >> 6] &= ~(1ull << (i & 63));
        }
        //! Mark rows [first, first+count) present. Word-wise, so cheap for the whole tail of a bulk append.
        void setPresentRange(size_t first, size_t count);
        //! Swap row i with the last row and drop the last row (mirrors deleteHitPoint on `hits`).
        void swapAndPop(size_t i);
        //! Remove rows [first, first+count) preserving the order of the rest (mirrors deleteHitPoints).
        void eraseRange(size_t first, size_t count);
        //! Give back the storage of a column that has no rows left; the column keeps its label and type.
        void releaseStorage();
        //! Bytes of value storage per row for a column of the given type.
        static size_t valueBytes(HitDataType t) {
            return t == HitDataType::FLOAT64 ? sizeof(double) : 4;
        }
    };

    std::vector<std::string> hit_data_labels; //!< Column order; hit_data_labels[s] is the label of slot s.
    std::unordered_map<std::string, size_t> hit_data_label_index; //!< label -> column slot.
    std::vector<HitDataColumn> hit_data_columns; //!< One typed column per label, indexed by slot.

    //! Storage type a label receives when its column is created implicitly (see \ref createHitDataColumn).
    static HitDataType defaultHitDataType(const std::string &label);

    //! Raise the error for a value an explicitly typed column cannot take (see HitDataColumn::accepts). Always throws.
    void throwHitDataDoesNotFit(const std::string &label, HitDataType type, double value) const;

    //! Make column \p slot able to store \p value: a column typed implicitly is widened to FLOAT64 if it does not hold
    //! the value exactly; a column typed explicitly that cannot take it raises an error naming the remedy.
    void prepareHitDataColumn(size_t slot, double value);

    //! Throw, before anything is changed, if a value of \p data (NaN values excepted: they are absent) could not be
    //! stored in the explicitly typed column of its label. Implicit columns take any value (they widen).
    void rejectHitDataForIngest(const std::map<std::string, double> &data) const;

    //! Shared body of the \ref getHitDataColumn overloads: one pass over the column, then the virtual tail.
    template<typename T>
    void readHitDataColumn(const char *label, std::vector<T> &data, T absent_value) const;

    // ---- Per-scan hit index ----
    // Which stored hits belong to which scan, without walking the whole cloud once per scan. Every
    // loader and the synthetic scanner append hits grouped by ascending scan ID, in which case the index
    // is just a CSR offset table over `hits` and costs O(Nscans). A cloud whose order was scrambled (a
    // filter's swap-and-pop, or hits added in interleaved scan order) additionally gets a stable
    // permutation `scan_hit_order` -- one 4-byte entry per hit, built ONCE per invalidation, not once
    // per scan. The index is rebuilt lazily by the per-scan readers; the per-index accessors never
    // touch it (filters call deleteHitPoint per hit, which would otherwise rebuild it N times).
    // Virtual misses are already grouped per scan by scan_virtual_offset and need no entry here.
    //
    // THREADING: const readers may be called from several threads at once on a cloud that is not being mutated, and
    // the first of them after a mutation rebuilds the index. The rebuild runs under the guard's mutex and the index is
    // published as valid only once it is complete, so concurrent readers build it once and never see it half-built.
    // (Mutations themselves are not thread-safe.) A copied cloud gets a fresh mutex and rebuilds its own index.
    struct ScanIndexGuard {
        std::mutex mutex;
        std::atomic<bool> valid{false};
        ScanIndexGuard() = default;
        ScanIndexGuard(const ScanIndexGuard &) {
        }
        ScanIndexGuard &operator=(const ScanIndexGuard &) {
            valid.store(false);
            return *this;
        }
    };
    mutable ScanIndexGuard scan_index_guard;
    mutable std::vector<size_t> scan_hit_offsets; //!< Size scans.size()+1; scan s owns positions [offsets[s], offsets[s+1]) of the order.
    mutable std::vector<uint> scan_hit_order; //!< Stored hit index at each position; EMPTY means identity (already grouped).
    void invalidateScanIndex() {
        scan_index_guard.valid.store(false);
    }
    void ensureScanIndex() const;
    //! Test hooks (see LiDARTestHelper): how many times the per-scan index has been rebuilt, and a callback run inside
    //! each rebuild so a test can observe rebuilds that overlap.
    mutable size_t scan_index_builds = 0;
    std::function<void()> scan_index_build_hook;
    //! Number of STORED (non-virtual) hits in a scan. Builds the index if needed.
    size_t scanRealHitCount(uint scanID) const;
    //! Stored index of the local-th stored hit of a scan (index must already be built).
    uint scanRealHitIndex(uint scanID, size_t local) const;
    //! Number of virtualized misses in a scan.
    size_t scanVirtualMissCount(uint scanID) const;
    //! Shared body of the \ref getScanHitDataColumn overloads.
    template<typename T>
    void readScanHitDataColumn(uint scanID, const char *label, std::vector<T> &data, T absent_value) const;

    // ---- Virtualized gap-filled misses ----
    //! Per-scan population of misses synthesized by \ref gapfillMisses_rowcolumn(), stored implicitly.
    /** A gap-filled miss is a pure function of its scan-grid cell: given (row, column), the per-row
        angular model fitted at gap-fill time, and the scan origin, its direction is
        \f$\mathrm{zenith}=Z[\mathrm{row}]\f$, \f$\mathrm{azimuth}=B[\mathrm{row}]+M[\mathrm{row}]\cdot\mathrm{column}\f$
        and its position is \c origin + \ref LIDAR_MISS_DISTANCE times that direction. Storing the
        occupancy as one bit per cell therefore costs Ntheta*Nphi/8 bytes for the whole population
        rather than a HitPoint plus a row across every hit-data column for each miss. Virtual misses
        occupy the index range [hits.size(), hits.size()+Nvirtual) and are NOT elements of \c hits, so
        \c hits.back() is always a real hit and \ref deleteHitPoint()'s swap-and-pop is unaffected. */
    //! Angular model mapping a scan-grid cell to the direction of the beam that produced it
    /** A raster scan steps its beam by a fixed angular increment per row and per column, so over the
        whole grid

        \f[ \mathrm{zenith} = z_0 + z_1\,\mathrm{row}, \qquad \mathrm{azimuth} = a_0 + a_1\,\mathrm{column} + a_2\,\mathrm{row} \f]

        with five coefficients for the entire scan. The row term in the azimuth is the continuous sweep of a
        terrestrial scanner's head: it rotates while the fast mirror sweeps a column, so the azimuth advances
        by one column step over the column. Helios' own synthetic scanner models exactly that drift, and a
        model without the term places every synthesized miss of a column at the column's mean azimuth,
        up to half a column step from the beam that was actually fired there.

        The surveying literature does describe departures from this: a scanner's collimation and
        trunnion axis errors make the horizontal angle depend on the vertical one, as
        \f$b_1\sec\alpha + b_2\tan\alpha\f$ (Lichti 2009), and encoder eccentricity and tilt add
        harmonics to the vertical angle (Chow et al. 2013). Those are real but small: a self-calibration
        of a RIEGL VZ-400 put them at tens to ~100 arcseconds, i.e. below 5e-4 rad, and a manufacturer
        applies its own calibration before writing coordinates. Against a beam divergence of 0.25 mrad
        the neglected terms are smaller than the beam itself, so they are deliberately not modelled --
        fitting them would fit noise. \ref fitScanGridModel guards the assumption instead, by checking
        the fit residual. They are estimated by least squares from a bounded
        random sample of the returns (see \ref fitScanGridModel), which is what lets a gap-fill decide a
        cell's direction without having seen the rest of the grid.

        For \ref SCAN_PATTERN_SPINNING_MULTIBEAM the zenith angles are per-channel and deliberately
        non-uniform, so \ref zenith_per_row holds them instead and the linear form is not used. */
    struct ScanGridModel {
        double z0 = 0.0, z1 = 0.0; //!< zenith = z0 + z1*row (raster pattern).
        double a0 = 0.0, a1 = 0.0, a2 = 0.0; //!< azimuth = a0 + a1*column + a2*row.
        //! Orthonormal basis the zenith and azimuth are measured in: e3 is the head's rotation axis as fitted from the
        //! returns, so a scanner that was not level is modelled exactly rather than absorbed into the residual. When
        //! `rotated` is false the basis is the world frame and the model evaluates exactly as it did without it.
        bool rotated = false;
        helios::vec3 e1 = helios::make_vec3(1, 0, 0), e2 = helios::make_vec3(0, 1, 0), e3 = helios::make_vec3(0, 0, 1);

        //! World-frame unit direction of the beam at a scan-grid cell.
        helios::vec3 direction(int row, int column) const {
            const double zen = zenith(row), az = azimuth(row, column);
            if (!rotated) {
                return helios::sphere2cart(helios::SphericalCoord(1.f, 0.5f * float(M_PI) - float(zen), float(az)));
            }
            // The same spherical convention as the world frame (sphere2cart), applied in the fitted basis.
            const helios::vec3 f = helios::sphere2cart(helios::SphericalCoord(1.f, 0.5f * float(M_PI) - float(zen), float(az)));
            return helios::make_vec3(f.x * e1.x + f.y * e2.x + f.z * e3.x, f.x * e1.y + f.y * e2.y + f.z * e3.y, f.x * e1.z + f.y * e2.z + f.z * e3.z);
        }
        //! Zenith and azimuth of a world-frame direction in this model's basis (same convention as cart2sphere).
        void toFrame(const helios::vec3 &d, double &zen, double &az) const {
            if (!rotated) {
                const helios::SphericalCoord sc = helios::cart2sphere(d);
                zen = sc.zenith;
                az = sc.azimuth;
                return;
            }
            const helios::vec3 f = helios::make_vec3(d.x * e1.x + d.y * e1.y + d.z * e1.z, d.x * e2.x + d.y * e2.y + d.z * e2.z, d.x * e3.x + d.y * e3.y + d.z * e3.z);
            const helios::SphericalCoord sc = helios::cart2sphere(f);
            zen = sc.zenith;
            az = sc.azimuth;
        }
        std::vector<double> zenith_per_row; //!< Per-row zenith: spinning-multibeam channels, or a raster whose sweep deviates measurably from a line in the row; empty otherwise.
        std::vector<double> azimuth_per_row; //!< Per-row azimuth offset added to the plane (a sweep plane not through the head axis drifts in azimuth along the line); empty otherwise.
        double zenith_residual = 0.0; //!< RMS residual of the zenith fit, in radians (see fitScanGridModel).

        //! Zenith of the beam in the given row.
        double zenith(int row) const {
            if (!zenith_per_row.empty()) {
                const size_t i = (size_t) row < zenith_per_row.size() ? (size_t) row : zenith_per_row.size() - 1;
                return zenith_per_row[i];
            }
            return z0 + z1 * (double) row;
        }

        //! Azimuth of the beam at the given scan-grid cell, wrapped to [0, 2pi).
        double azimuth(int row, int column) const {
            double a = a0 + a1 * (double) column + a2 * (double) row;
            if (!azimuth_per_row.empty()) {
                const size_t i = (size_t) row < azimuth_per_row.size() ? (size_t) row : azimuth_per_row.size() - 1;
                a += azimuth_per_row[i];
            }
            a = std::fmod(a, 2.0 * M_PI);
            if (a < 0.0) {
                a += 2.0 * M_PI;
            }
            return a;
        }
    };

    struct VirtualMissSet {
        bool active = false; //!< Whether this scan currently has virtualized misses.
        int Ntheta = 0, Nphi = 0; //!< Grid dimensions the occupancy was built against.
        std::vector<uint64_t> vacant; //!< Bit per cell, row-major (row*Nphi+col); set = this cell is a virtual miss.
        std::vector<uint64_t> row_prefix; //!< Size Ntheta+1; virtual misses in rows [0,row).
        ScanGridModel grid_model; //!< Angular model mapping (row,column) to a beam direction.
        bool add_flags = false; //!< Whether gapfillMisses_code is reported for these misses.
        bool emit_timestamp = false; //!< Whether a reconstructed timestamp is reported.
        double t0 = 0.0, pulse_period = 1.0; //!< For reconstructing per-cell timestamps.
        double line_period = 0.0; //!< Time from one column's first pulse to the next's; 0 means Ntheta*pulse_period (a continuous pulse train).
        helios::vec3 origin; //!< Scan origin captured at gap-fill time (static scans).
        bool moving = false; //!< Moving-platform scan: each miss is emitted from the platform pose at its reconstructed timestamp (see virtualMissOrigin).

        //! Number of virtual misses in this scan.
        uint64_t count() const {
            return row_prefix.empty() ? 0 : row_prefix.back();
        }
    };
    std::vector<VirtualMissSet> virtual_misses; //!< Parallel to \ref scans.
    size_t virtual_miss_generation = 0; //!< Counts every change to a scan's virtualized misses, so a chunked inversion can tell that the misses it began with are still the cloud's.
    uint64_t Nvirtual = 0; //!< Total virtual misses across all scans.
    std::vector<uint64_t> scan_virtual_offset; //!< Size scans.size()+1; prefix sum of per-scan counts.

    //! Tally of returns the last leaf-area inversion inferred from `target_count` (see \ref getCroppedReturnStats()).
    CroppedReturnStats cropped_return_stats;

    //! Returns sampled when fitting a \ref ScanGridModel. The model has four coefficients over a highly
    //! redundant grid, so a sample of this size is ample.
    static constexpr size_t SCAN_GRID_FIT_SAMPLE_LIMIT = 20000;

    //! Floor on the acceptable scan-grid fit residual, in radians, below which no origin warning is
    //! raised regardless of the angular step.
    static constexpr double SCAN_GRID_RESIDUAL_FLOOR = 2.0e-3;

    //! Fit a \ref ScanGridModel to a bounded sample of a scan's returns
    /** Least squares on a sample of the returns that carry a scan-grid cell, drawn at a fixed stride across the scan by
        the caller (see \ref gapfillCore()). The sample does not need to be large, because the model has few coefficients
        and the grid is highly redundant.

        \p zenith_residual on the result is the RMS of the zenith fit and doubles as a correctness
        check on the scan origin. Beam directions are recovered as `position - origin`, so a wrong
        origin perturbs each one by roughly `origin_error / range` -- a range-dependent error, not a
        rigid rotation, which no angular model can absorb. It shows up directly in this residual, which
        grows with the size of the origin error.

     * \param[in] scanID Scan to fit
     * \param[in] irow Row of each sampled return
     * \param[in] icol Column of each sampled return
     * \param[in] sdir Direction of each sampled return from its emission origin (position - origin, any length)
     * \return The fitted model
     */
    ScanGridModel fitScanGridModel(uint scanID, const std::vector<int> &irow, const std::vector<int> &icol, const std::vector<helios::vec3> &sdir) const;

    //! Resolve a global hit index in the virtual range to its (scan, row, column).
    void resolveVirtualMiss(uint index, uint &scanID, int &row, int &col) const;

    //! Make \p vm the virtualized miss population of a scan, replacing any it holds
    /** Fills the set's per-row counts from its vacancy bits, creates the hit-data columns a gap-filled cloud carries and
        rebuilds the index of the virtual range. */
    void attachVirtualMissSet(uint scanID, VirtualMissSet &&vm);

    //! Reconstruct a virtual miss's direction from its cell and the stored per-row model.
    helios::SphericalCoord virtualMissDirection(const VirtualMissSet &vm, int row, int col) const;

    //! Emission origin of a virtual miss: the captured scan origin, or for a moving scan the platform pose at the cell's time.
    helios::vec3 virtualMissOrigin(const VirtualMissSet &vm, uint scanID, int row, int col) const;

    //! Reconstructed acquisition time of a virtual miss's cell (pulse ordinal = column*Ntheta + row, or column*line_period + row*pulse_period when the mirror has dead time between columns).
    static double virtualMissTimestamp(const VirtualMissSet &vm, int row, int col) {
        if (vm.line_period > 0.0) {
            return vm.t0 + (double) col * vm.line_period + (double) row * vm.pulse_period;
        }
        return vm.t0 + ((double) col * (double) vm.Ntheta + (double) row) * vm.pulse_period;
    }

    //! Fit the head (frame) rotation axis of a scan from returns that carry scan-grid cells
    /** Within one column the beam sweeps about the head's horizontal line axis; across columns those line axes turn
        about the head axis, which is therefore the direction perpendicular to all of them: the smallest-eigenvalue
        direction of their scatter. Returns false (identity basis) when the samples do not span at least two rows in
        two columns, or the fitted axis is within 1e-4 rad of +z.
        \param[in] columns Column of each sample
        \param[in] rows Row of each sample
        \param[in] dirs World-frame unit direction of each sample
        \param[out] e1 First basis vector (perpendicular to e3)
        \param[out] e2 Second basis vector (e3 x e1)
        \param[out] e3 The head axis (chosen with a non-negative z component) */
    static bool fitHeadAxis(const std::vector<int> &columns, const std::vector<int> &rows, const std::vector<helios::vec3> &dirs, helios::vec3 &e1, helios::vec3 &e2, helios::vec3 &e3);

    //! Determine the pulse time base t = t0 + ordinal*period of a scan from a bounded sample of its returns
    /** The scan's declared (t0, pulse_period) are kept when they reproduce the timestamps of the sampled returns (the
        synthetic scanner's own clock, or a moving scan's trajectory time base). Otherwise -- an imported scan whose
        timestamps are, say, GPS seconds -- the two are estimated by least squares of timestamp on pulse ordinal.
        \param[in] scanID Scan whose clock to determine
        \param[in] ordinal Pulse ordinal (column*Ntheta + row) of each sampled return
        \param[in] time Timestamp of each sampled return
        \param[out] t0 Time of pulse ordinal 0
        \param[out] period Time between consecutive pulses
        \return false when the sample holds fewer than two returns or lies in one cell (the declared values are then returned unchanged), or when the fitted period is not positive (the fitted values are returned all the same) */
    bool fitPulseTimeBase(uint scanID, const std::vector<double> &ordinal, const std::vector<double> &time, double &t0, double &period) const;

    //! Look up a virtual miss's value for \p label; returns false when the miss does not carry it.
    bool virtualMissData(uint index, const char *label, double &value) const;

    //! Collapse every virtualized miss into real \c hits / column storage. No-op when none exist.
    void materializeVirtualMisses();

    //! Discard every virtualized miss without materializing (used by filters that would delete them all).
    void discardVirtualMisses();

    //! Keep every path-length sample rather than binning. See \ref setExactPathLengths.
    bool exact_path_lengths = false;

    //! Cap on stored hit points; 0 disables. See \ref setMaxHitPoints.
    size_t max_hit_points = DEFAULT_MAX_HIT_POINTS;

    //! Raise a diagnostic error if \p projected_hit_count would exceed \ref max_hit_points.
    void checkHitPointCapacity(size_t projected_hit_count) const;

    //! Resolve a label to its column slot, creating a new full-length, absent-back-filled column if it
    //! does not yet exist. Returns the slot index.
    size_t getOrCreateHitDataColumn(const std::string &label);

    //! Append one hit's scalar data as a new row across all columns. Call AFTER the HitPoint has been
    //! pushed onto `hits` (it uses index hits.size()-1). Keeps every column length-aligned with `hits`.
    void appendHitData(const std::map<std::string, double> &data);

    //! Clear all hits AND their columnar scalar data, keeping the two in lockstep.
    void clearHits();

    //! Grow `hits` and every column by \p count rows in one step (default-constructed points, absent data)
    /** The shared first half of every bulk append (\ref addHitPoints, the synthetic-scan chunk merge,
        materializing virtual misses): one capacity check, one growth of each array, and the index
        invalidation. The caller then scatters values into rows [old size, old size + count) -- in parallel
        if it likes, since rows are distinct -- and marks presence serially. \return The first new row. */
    size_t appendHitRows(size_t count);

    //! Apply an in-place transform to hit `index`'s per-pulse emission origin (labels origin_x/y/z), if
    //! it carries one. All-three-or-none semantics. Used by coordinateShift/coordinateRotation.
    void transformHitOrigin(uint index, const std::function<helios::vec3(const helios::vec3 &)> &transform);

    //! Return hit `index`'s per-pulse origin if it carries one (labels origin_x/y/z), else `fallback`.
    helios::vec3 hitOriginOrFallback(uint index, const helios::vec3 &fallback) const;

    std::vector<GridCell> grid_cells;

    //! Internal: the un-rotated lattice center stored in \ref GridCell.center.
    /** This is NOT the public world-space center returned by \ref getCellCenter(). Internal hot paths that build an
     *  axis-aligned AABB from center +/- size/2 and inverse-rotate the query point about the anchor must use this value,
     *  not the public getter (which applies the azimuthal rotation). \param[in] index Index of a grid cell. */
    [[nodiscard]] helios::vec3 getCellCenterUnrotated(uint index) const {
        return grid_cells.at(index).center;
    }

    //! Internal: the cell's azimuthal rotation about +z in RADIANS (as stored).
    /** The public \ref getCellRotation() returns degrees; internal consumers that feed the rotation into radian-based
     *  math (rotatePoint / rotatePointAboutLine) must use this. \param[in] index Index of a grid cell. */
    [[nodiscard]] float getCellRotationRadians(uint index) const {
        return grid_cells.at(index).azimuthal_rotation;
    }

    //! Test-only accessor for the private test/diagnostic state below
    /**
     * Defined solely in the plug-in's selfTest.cpp, so nothing test-related is exposed to users
     * of the library.
     */
    friend class LiDARTestHelper;

    //! Test/diagnostic hook: when true, \ref calculateLeafArea_inner() uses the brute-force per-cell slab loop even for
    //! regular lattices that would otherwise use the fast DDA path. Used by the self-tests to A/B the two paths against
    //! each other; has no effect on results, only on which code path computes them.
    bool force_bruteforce_LAD = false;

    //! Test/diagnostic hook: the largest per-scan working array \ref calculateLeafArea_inner() allocated in its most
    //! recent run (elements, i.e. hits of the largest scan). The self-tests assert that this tracks the largest scan
    //! rather than the whole cloud, which is the property that keeps the inversion's scratch bounded by one scan.
    size_t leafarea_max_scan_scratch = 0;

    std::vector<Triangulation> triangles;

    // ---- Streamed triangulation ----
    // When a sink is set, triangulateHitPoints() hands each scan's triangles to it instead of retaining them in
    // `triangles`, and keeps only the per-cell G(theta) sufficient statistics the leaf-area inversion needs
    // (the same three sums computeGtheta() would form from the retained mesh, accumulated in the same order so the
    // inversion is bit-identical). Consumers that need the mesh itself throw while triangles_streamed is set.
    std::function<void(uint, const std::vector<Triangulation> &)> triangulation_sink;
    bool triangles_streamed = false; //!< True once a run has streamed its triangles to the sink (cleared by clearTriangulation)
    bool triangles_from_sources = false; //!< True when the sums are those of \ref triangulateHitPointsStreamed(), which never retains the mesh (cleared by clearTriangulation)
    std::vector<float> gtheta_stream_num; //!< Per cell: sum of |n.r| * area * |sin(theta)| over streamed triangles
    std::vector<float> gtheta_stream_den; //!< Per cell: sum of |sin(theta)| * area
    std::vector<uint> gtheta_stream_count; //!< Per cell: streamed triangles counted

    //! Discard the retained mesh and the streamed sufficient statistics together.
    void clearTriangulation();

    //! Throw if the mesh was streamed to a sink and is therefore not available to \p caller.
    void requireRetainedTriangles(const char *caller) const;

    //! Hit sink for a streaming synthetic scan (see \ref setSyntheticScanHitSink)
    std::function<void(size_t, size_t)> synthetic_hit_sink;

    //! Flag denoting whether \ref LiDARcloud::calculateHitGridCell[*]() has been called previously.
    bool hitgridcellcomputed;

    //! Flag denoting whether triangulation has been performed previously
    bool triangulationcomputed;

    //! Diagnostics from the most recent \ref triangulateHitPoints() call. Each
    //! dropped triangle is attributed to ONE primary reason (Lmax, then aspect,
    //! then degenerate), so candidates == kept + dropped_lmax + dropped_aspect +
    //! dropped_degenerate. `kept` mirrors triangles.size() for the run.
    std::size_t triangulation_candidate_count;
    std::size_t triangulation_dropped_lmax;
    std::size_t triangulation_dropped_aspect;
    std::size_t triangulation_dropped_degenerate;

    // ---- Triangulation shared by the stored and the source-fed forms ----
    // A run takes each scan's points from a provider (the stored hit points, or a ScanReturnSource per scan) and puts
    // them through the same per-scan code, so the two forms give the same mesh from the same returns. The providers
    // and the point lists they fill are defined in LiDAR.cpp.
    struct StoredTriangulationPoints;
    struct SourceTriangulationPoints;
    struct StoredTriangulationScans;
    struct SourceTriangulationScans;

    //! Run a triangulation over every scan of \p source (see \ref triangulateHitPoints() and \ref triangulateHitPointsStreamed())
    /** Checks the memory each scan's tessellation needs before changing anything, runs the multi-return calibration
        pass when the data is multi-return, then builds the mesh a scan at a time.
     * \param[in] source Provider of each scan's points.
     * \param[in] Lmax Maximum triangle edge length; longer triangles are dropped.
     * \param[in] max_aspect_ratio Maximum triangle aspect ratio; more elongated triangles are dropped.
     * \param[in] caller Name of the public method, for error messages.
     */
    template<class Scans>
    void triangulateScans(Scans &source, float Lmax, float max_aspect_ratio, const char *caller);

    //! Add to \p ratios the separation ratio of every candidate triangle of one scan that the edge-length filter keeps
    /** The multi-return calibration pass for one scan: \p pts are its gathered points as (zenith, azimuth) and
        \p points gives what else is needed of each. Both are consumed. */
    template<class Points>
    void collectSeparationRatios(uint s, std::vector<Shx> &pts, Points &points, float Lmax, std::vector<float> &ratios, const char *caller);

    //! Raise an error if a gathered point of scan \p s has no (zenith, azimuth): a return at the scan origin, or one whose position is not a number
    template<class Points>
    void requireTriangulableDirections(uint s, const std::vector<Shx> &pts, const Points &points, const char *caller) const;

    //! Run the Delaunay tessellation of scan \p s's points, raising an error if it fails
    /** \p pts is consumed. \return 1 on success, 0 if there are fewer than three points to triangulate. */
    int tessellateScan(uint s, std::vector<Shx> &pts, std::vector<Triad> &triads, const char *caller);

    //! Triangulate one scan's gathered points and keep the triangles that pass the filters
    /**
     * \param[in] s Scan index.
     * \param[in,out] pts The scan's gathered points as (zenith, azimuth); consumed.
     * \param[in,out] points Position, beam direction, voxel and identity of each gathered point; consumed.
     * \param[in] Lmax Maximum triangle edge length; longer triangles are dropped.
     * \param[in] max_aspect_ratio Maximum triangle aspect ratio; more elongated triangles are dropped.
     * \param[in] use_adaptive_threshold True for multi-return data, enabling the separation-ratio filter.
     * \param[in] adaptive_sep_threshold Separation-ratio threshold from the calibration pass.
     * \param[in] sums_only True to keep only the per-voxel leaf-angle sums: the scan's triangles are then held only
     *            if a sink is set to take them. False to retain the mesh, or hand it to the sink, as
     *            \ref triangulateHitPoints() does.
     * \param[in,out] Ntriangles Running count of kept triangles across the scans of the run.
     * \param[in] caller Name of the public method, for error messages.
     * \return false if the run was cancelled via \ref cancel_flag (the triangulation has been cleared);
     *         true otherwise, including scans that were skipped because they had fewer than three points to triangulate.
     */
    template<class Points>
    bool triangulateGatheredScan(uint s, std::vector<Shx> &pts, Points &points, float Lmax, float max_aspect_ratio, bool use_adaptive_threshold, float adaptive_sep_threshold, bool sums_only, int &Ntriangles, const char *caller);

    //! Both \ref triangulateHitPoints() overloads; \p scalar_field is nullptr for the two-argument one
    void triangulateStoredHitPoints(float Lmax, float max_aspect_ratio, const char *scalar_field, float threshold, const char *comparator);

    //! Both \ref triangulateHitPointsStreamed() overloads; \p scalar_field is nullptr for the unfiltered one
    void triangulateSourceReturns(const std::vector<ScanReturnSource> &sources, float Lmax, float max_aspect_ratio, const char *scalar_field, float threshold, const char *comparator);

    //! Add one triangle to the per-cell G(theta) sums, as \ref computeGtheta() forms them from a retained mesh
    void addTriangleToGthetaSums(const Triangulation &tri);

    //! Whether a scan's triangulated returns straddle the 0 / 2 pi azimuth seam
    /** A scan is triangulated in the (zenith, azimuth) plane, which is cut along azimuth 0. When more than 40% of the
        returns lie in the first or the last quarter turn they are taken to span that cut.
     * \param[in] count Number of returns.
     * \param[in] azimuth_of Azimuth of return i, in [0, 2 pi).
     */
    static bool azimuthsSpanSeam(size_t count, const std::function<float(size_t)> &azimuth_of);

    //! Move a scan's azimuths half a turn when its points straddle the 0 / 2 pi seam, so that the seam falls outside them
    /** \return True if the azimuths were shifted (see \ref azimuthsSpanSeam()). */
    static bool shiftAzimuthsOffSeam(std::vector<Shx> &pts);

    //! Limit on the memory a triangulation may need (see \ref setMaxTriangulationMemory); 0 disables the check
    size_t max_triangulation_memory = defaultMaxTriangulationMemory();

    //! The default of \ref max_triangulation_memory: four fifths of the machine's physical memory, or 0 if it is not known
    static size_t defaultMaxTriangulationMemory();

    //! Returns \ref triangulateHitPointsStreamed() asks a source for at a time
    size_t triangulation_block_size = 1u << 18;

    //! Return the index of the grid cell containing point \p p, or -1 if \p p lies outside every
    //! cell. Uses the same axis-aligned containment test (with inverse rotation for rotated cells)
    //! as \ref calculateHitGridCell(), so hit-point binning and external-triangle binning agree.
    int getContainingGridCell(const helios::vec3 &p) const;

    //! Flag denoting whether messages should be printed to screen
    bool printmessages;

    //! Optional callback fired with (progress_fraction, message) during syntheticScan
    std::function<void(float, const std::string &)> progress_callback;

    //! Soft cap (bytes) on the transient ray-tracing buffers held live at once during \ref syntheticScan. The per-scan beam
    //! fan-out is processed in chunks so that only chunk_beams * rays_per_pulse sub-rays are materialized simultaneously,
    //! bounding peak working memory to roughly this budget regardless of scan size. See \ref setSyntheticScanMemoryBudget.
    //! A value of 0 (the default) selects an automatic, path-dependent cap: \ref SYNTHETIC_SCAN_DEFAULT_BUDGET_GPU on a
    //! GPU build (the GPU ray-tracer handles larger batches efficiently) and \ref SYNTHETIC_SCAN_DEFAULT_BUDGET_CPU
    //! otherwise. This bounds only the trace-time scratch buffers; the output point cloud grows with the number of
    //! recorded returns and is not affected by this setting.
    size_t synthetic_scan_memory_budget_bytes = 0; // 0 => automatic (see syntheticScan)

    //! Automatic \ref syntheticScan memory cap used on the CPU/OpenMP ray-tracing path when no explicit budget is set.
    static constexpr size_t SYNTHETIC_SCAN_DEFAULT_BUDGET_CPU = size_t(4) * 1024 * 1024 * 1024; // 4 GiB

    //! Automatic \ref syntheticScan memory cap used on the GPU ray-tracing path when no explicit budget is set.
    static constexpr size_t SYNTHETIC_SCAN_DEFAULT_BUDGET_GPU = size_t(8) * 1024 * 1024 * 1024; // 8 GiB

    //! Collision detection plugin for unified ray-tracing
    CollisionDetection *collision_detection;

    //! External cancellation flag forwarded to the collision-detection ray loop
    //! so a long syntheticScan can be aborted mid-trace (nullptr = none).
    volatile int *cancel_flag = nullptr;

    //! Optional caller-owned counter that syntheticScan writes the index of the
    //! scan currently being ray-traced into (0-based), updated at the start of each
    //! scan (nullptr = none). Lets a host poll per-scan progress from another thread
    //! while the blocking syntheticScan call runs. Not owned by LiDARcloud — the
    //! caller manages its lifetime.
    volatile int *synthetic_scan_progress = nullptr;

    //! Prepare the collision-detection engine for a batch of ray-tracing calls over static geometry.
    /**
     * Initializes the collision-detection plugin, disables automatic BVH rebuilds, and builds the BVH once. Use this once
     * before issuing many \ref castRaysUnified() calls (e.g. one per beam chunk) so the BVH is not rebuilt on every call;
     * pair with \ref finishUnifiedRayTracing() after the batch. The geometry must not change between prepare and finish.
     * \param[in] context Pointer to the Helios context.
     */
    void prepareUnifiedRayTracing(helios::Context *context);

    //! Re-enable automatic BVH rebuilds after a batch of ray-tracing calls (see \ref prepareUnifiedRayTracing).
    void finishUnifiedRayTracing();

    //! Trace a batch of already-prepared rays into the caller's result buffers (no BVH (re)build).
    /**
     * Casts total_rays rays and writes per-ray results into hit_t/hit_fnorm/hit_ID using the low-memory SoA path
     * (\ref CollisionDetection::castRaysSoA), avoiding any per-call full-length RayQuery/HitResult vectors. A miss writes
     * hit_t = \ref LIDAR_RAYTRACE_MISS_T, hit_ID = -1, hit_fnorm = 1e6; a hit writes the hit distance, primitive UUID, and
     * the dot product of the ray direction with the surface normal. The BVH must already be current — call
     * \ref prepareUnifiedRayTracing() once before the first batch.
     * \param[in] total_rays Number of rays to trace.
     * \param[in] ray_origins Array of ray origins (length total_rays).
     * \param[in] direction Array of ray directions (length total_rays).
     * \param[out] hit_t Array (length total_rays) receiving the hit distance (or miss sentinel) per ray.
     * \param[out] hit_fnorm Array (length total_rays) receiving dot(direction, normal) per hit (1e6 on a miss).
     * \param[out] hit_ID Array (length total_rays) receiving the hit primitive UUID (-1 on a miss).
     * \param[in] packet_size Rays per coherent packet (the rays are laid out so each consecutive group of packet_size
     *                        rays is one pulse's sub-rays). >1 enables coherent packet traversal
     *                        (\ref CollisionDetection::castRaysSoA_packets); 1 (default) uses per-ray traversal.
     */
    void castRaysUnified(size_t total_rays, helios::vec3 *ray_origins, helios::vec3 *direction, float *hit_t, float *hit_fnorm, int *hit_ID, size_t packet_size = 1);

    // -------- I/O --------- //

    // -------- RECONSTRUCTION --------- //

    // first index: leaf group, second index: triangle #
    std::vector<std::vector<Triangulation>> reconstructed_triangles;

    std::vector<std::vector<Triangulation>> reconstructed_trunk_triangles;

    std::vector<helios::vec3> reconstructed_alphamasks_center;
    std::vector<helios::vec2> reconstructed_alphamasks_size;
    std::vector<helios::SphericalCoord> reconstructed_alphamasks_rotation;
    std::vector<uint> reconstructed_alphamasks_gridcell;
    std::string reconstructed_alphamasks_maskfile;
    std::vector<uint> reconstructed_alphamasks_direct_flag;

    void leafReconstructionFloodfill();

    //! Reconstruct leaves from the triangulation, as \ref leafReconstructionAlphaMask() does
    /**
     * \param[in] minimum_leaf_group_area Minimum allowable area of leaf triangular fill groups.
     * \param[in] maximum_leaf_group_area Maximum area of leaf triangular fill groups.
     * \param[in] leaf_aspect_ratio Ratio of the length of a leaf to its width.
     * \param[in] leaf_length Length of every leaf, or none to estimate the size of the leaves of each grid cell from its triangle groups.
     * \param[in] mask_file Path to PNG image file to be used with Alpha Mask.
     */
    void reconstructLeavesAlphaMask(float minimum_leaf_group_area, float maximum_leaf_group_area, float leaf_aspect_ratio, std::optional<float> leaf_length, const char *mask_file);

    //! Add or remove leaves at random so that the leaves in each grid cell have the leaf area measured in it
    /**
     * \param[in] leaf_size Square root of the solid area of a leaf in each grid cell.
     * \param[in] leaf_aspect_ratio Ratio of the length of a leaf to its width.
     * \param[in] solidfraction Fraction of the leaf mask that is solid.
     * \param[in] group_filter_flag Whether each triangle group passed the area thresholds and was made into a leaf.
     */
    void backfillLeavesAlphaMask(const std::vector<float> &leaf_size, float leaf_aspect_ratio, float solidfraction, const std::vector<bool> &group_filter_flag);

    void calculateLeafAngleCDF(uint Nbins, std::vector<std::vector<float>> &CDF_theta, std::vector<std::vector<float>> &CDF_phi);

    void floodfill(size_t t, std::vector<Triangulation> &cloud_triangles, std::vector<int> &fill_flag, std::vector<std::vector<int>> &nodes, int tag, int depth, int maxdepth);

    // -------- HELPERS --------- //

    //! Compute G(theta) values for all grid cells from triangulation data
    /**
     * \param[in] Ncells Number of grid cells
     * \param[in] Nscans Number of scans
     * \param[out] Gtheta G(theta) value for each cell (size = Ncells)
     * \param[out] Gtheta_bar Average G(theta) for each cell (size = Ncells)
     */
    void computeGtheta(uint Ncells, uint Nscans, std::vector<float> &Gtheta, std::vector<float> &Gtheta_bar);

    //! True if any scan in the cloud is a moving-platform scan (see \ref addScanMoving())
    /**
     * Used to guard functions that assume a single static scan origin (triangulation, ray-direction validation,
     * distance filtering) and therefore cannot operate correctly on a moving-platform scan.
     */
    bool anyScanMoving() const;

    //! Shared implementation of the beam-based leaf-area inversion (see the public \ref calculateLeafArea overloads)
    /**
     * Performs the per-voxel beam classification and Beer-Lambert LAD inversion. Beam geometry is computed from the
     * per-pulse emission origin recorded on each hit (\ref getHitOrigin()), so it is correct for both static and
     * moving-platform scans.
     * \param[in] context Pointer to the Helios context
     * \param[in] min_voxel_hits Minimum number of beams that must have entered a voxel (see \ref getCellBeamCount()) for its leaf area to be inverted; voxels with fewer beams are assigned zero leaf area
     * \param[in] element_width Characteristic vegetation element width [m] (<= 0 reports sampling-only uncertainty)
     * \param[in] supplied_Gtheta Controls the source of G(theta):
     *            - empty: G(theta) is computed per voxel from triangulation, which must have been performed.
     *            - size 1: the single value is broadcast to every voxel; triangulation is NOT required.
     *            - size == grid-cell count: the value is used per voxel in cell order; triangulation is NOT required.
     *            Any other size is an error. Every supplied value must be in (0,1].
     */
    void calculateLeafArea_inner(helios::Context *context, int min_voxel_hits, float element_width, const std::vector<float> &supplied_Gtheta, const helios::int3 *ijk_min = nullptr, const helios::int3 *ijk_max = nullptr);

    //! Perform LAD inversion for a single voxel: solve mean(exp(-a dr G)) = P for a by Newton's method from below, with P floored at 1/(2N+2)
    /**
     * \param[in] voxel_index Grid cell index
     * \param[in] P Transmission probability for this voxel
     * \param[in] Gtheta G(theta) value for this voxel
     * \param[in] dr_samples Vector of path length samples through this voxel
     * \param[in] min_voxel_hits Minimum number of hits required
     * \param[in] gridsize Voxel dimensions (x, y, z)
     * \param[out] leaf_area Computed leaf area for this voxel
     * \param[in,out] warnings Warning aggregator for per-voxel convergence warnings
     * \param[in] var_I Sampling variance of the intercepted fraction I = 1 - P, which sets the finite-sample bias correction; negative uses the binomial I(1-I)/N, 0 returns the uncorrected root
     * \return True if inversion succeeded, false otherwise
     */
    //! Per-voxel collection of beam path lengths, bounded in size regardless of beam count
    /** The leaf-area inversion solves \f$\frac{1}{N}\sum_j e^{-a\,dr_j\,G(\theta)} = P\f$ for the
        extinction coefficient \f$a\f$. That mean is a linear functional of the empirical distribution
        of \f$dr\f$, so grouping equal-valued samples and weighting by their count is exact; binning
        nearby values is a quadrature approximation of it.

        Collecting every sample costs one float per beam-voxel intersection, which grows without bound
        as a scan gets larger and is what stops the inversion from being computable in a single pass.
        This accumulator instead keeps exact samples until a voxel exceeds \ref DR_HISTOGRAM_THRESHOLD,
        then collapses them into \ref DR_HISTOGRAM_BINS bins over [0, max path length] and accumulates
        into those thereafter. Each bin carries its count and the sum of its members, so the bin's own
        mean is used as its representative value rather than the bin centre -- worth roughly an order of
        magnitude of accuracy for free.

        256 bins recovers \f$a\f$ to within about 5e-5 (relative), below anything the inversion resolves. The
        distribution is favourable for binning: most beams cross a voxel nearly axially, so path lengths
        cluster tightly near the voxel size with a thin tail from grazing beams. Set
        \ref setExactPathLengths() to keep every sample if a scan's geometry is ever less benign. */
    struct PathLengthAccumulator {
        std::vector<float> samples; //!< Exact samples, while below the collapse threshold.
        std::vector<uint32_t> bin_count; //!< Per-bin sample count once collapsed; empty while exact.
        std::vector<double> bin_sum; //!< Per-bin sum of sample values, for the bin-mean representative.
        float bin_width = 0.f; //!< Width of each bin once collapsed.
        size_t total = 0; //!< Total samples added, exact or binned.

        //! Whether this voxel has collapsed to histogram form.
        bool collapsed() const {
            return !bin_count.empty();
        }
    };

    //! Number of bins a collapsed \ref PathLengthAccumulator uses. See its documentation for the
    //! accuracy this was measured to deliver against the solver's own tolerance.
    static constexpr size_t DR_HISTOGRAM_BINS = 256;

    //! Sample count above which a voxel's path lengths are collapsed to a histogram.
    /** Set so collapsing never costs more than the samples it replaces. The table is
        \ref DR_HISTOGRAM_BINS entries of (uint32 count + double sum) = 3 KB, equivalent to 768 float
        samples, so collapsing below that point would enlarge the voxel rather than bound it. Above it
        the saving grows without limit -- a voxel crossed by 100k beams costs the same 3 KB as one
        crossed by 1k. (The sum is kept in double deliberately: a bin may accumulate a hundred thousand
        values, and float32 would lose several digits of the bin mean that the representative value
        depends on.) */
    static constexpr size_t DR_HISTOGRAM_THRESHOLD = 1024;

    //! Visit a path-length accumulator as (representative value, weight) pairs.
    /** Exact samples are visited with weight 1; a collapsed histogram is visited once per non-empty bin,
        with that bin's own mean as the representative value and its count as the weight. Every consumer
        of the distribution goes through this, so the exact and binned paths cannot drift apart. */
    template<typename F>
    static void forEachPathLength(const PathLengthAccumulator &acc, F &&visit) {
        if (acc.collapsed()) {
            for (size_t b = 0; b < acc.bin_count.size(); b++) {
                if (acc.bin_count[b] > 0) {
                    visit(float(acc.bin_sum[b] / double(acc.bin_count[b])), double(acc.bin_count[b]));
                }
            }
            return;
        }
        for (float v: acc.samples) {
            visit(v, 1.0);
        }
    }

    //! Add one path-length sample to a voxel's accumulator, collapsing it to a histogram if needed.
    void addPathLength(PathLengthAccumulator &acc, float dr, float max_path) const;

    //! Merge \p src into \p dst (used to fold per-thread and per-scan accumulators together).
    void mergePathLengths(PathLengthAccumulator &dst, const PathLengthAccumulator &src, float max_path) const;

    bool invertLAD(uint voxel_index, float P, float Gtheta, const PathLengthAccumulator &dr_samples, int min_voxel_hits, const helios::vec3 &gridsize, float &leaf_area, helios::WarningAggregator &warnings, double var_I = -1.0);

    //! Result of a per-voxel leaf-area-density inversion, including sampling uncertainty
    struct LADInversionResult {
        float leaf_area = 0.f; //!< Point estimate of leaf area in the voxel [m^2]
        float LAD_variance = -1.f; //!< Sampling variance of LAD [1/m]^2 (terms a+b); -1 if undefined
        int beam_count = 0; //!< N: beams that entered the voxel
        float I_rdi = 0.f; //!< Relative density index I = 1 - P
        float zbar_e = 0.f; //!< Mean beam path length through the voxel [m]
        float var_path = 0.f; //!< Empirical variance of per-beam path lengths [m^2]
        float L1_element = -1.f; //!< Single-element optical depth L1 (-1 if element size unknown)
        bool converged = false; //!< True if the inversion produced a value (false for a degenerate voxel: no beams, no path length, or G = 0)
        bool element_size_known = false; //!< False => variance is sampling-only (term a; term b omitted)
    };

    //! Invert Beer-Lambert per voxel for leaf area AND its statistical sampling variance
    /** Wraps the point-estimate inversion (\ref invertLAD()) and additionally computes the
        per-voxel sampling variance of LAD following Pimont et al. (2018), RSE 215:343-370.
        The variance has two components: (a) a finite-beam sampling term that decays as 1/N, and
        (b) an N-independent element-position-variability term that requires the element size.
        \param[in] voxel_index Index of the voxel being inverted (for warning messages)
        \param[in] P Transmission probability for this voxel
        \param[in] Gtheta G(theta) value for this voxel
        \param[in] dr_samples Per-beam path length samples through this voxel [m]
        \param[in] sum_frac_sq Sum over beams of the squared per-beam transmittance fraction (for the empirical-variance guard)
        \param[in] element_width Characteristic vegetation element width [m] (<=0 => term (b) omitted, sampling-only)
        \param[in] min_voxel_hits Minimum number of beams required to attempt inversion
        \param[in] gridsize Voxel dimensions (x, y, z) [m]
        \param[in,out] warnings Warning aggregator for per-voxel convergence warnings
        \return LADInversionResult with the point estimate and its sampling variance
     */
    LADInversionResult invertLADWithVariance(uint voxel_index, float P, float Gtheta, const PathLengthAccumulator &dr_samples, float sum_frac_sq, float element_width, int min_voxel_hits, const helios::vec3 &gridsize,
                                             helios::WarningAggregator &warnings);

    //! Test whether a voxel's (L, L1, N) fall within the Pimont (2018) Table-3 CI-validity envelope
    /** \param[in] L Voxel optical depth L = lambda*delta (= a*Gtheta*zbar_e)
        \param[in] L1 Single-element optical depth L1 = lambda1*delta
        \param[in] N Number of beams that entered the voxel
        \param[in] confidence_level Confidence level (0.90 and 0.95 are tabulated; others use the 0.95 envelope)
        \return True if the Wald confidence interval is trustworthy for this voxel
     */
    bool ciValidPimont(float L, float L1, int N, float confidence_level) const;

    // -------- MULTI-RETURN HELPERS --------- //

    //! Beam grouping structure for multi-return data (compressed-sparse-row layout)
    /** A pulse ("beam") may produce several returns. Rather than a vector-of-vectors (one small heap allocation per
        beam - prohibitive for the tens of millions of beams in a dense scan), the returns are stored CSR-style: \ref
        beam_members holds every return's global hit index, grouped contiguously by beam, and \ref beam_offsets gives
        the [start,end) range of each beam within it. Beam \c k owns members[beam_offsets[k] .. beam_offsets[k+1]). */
    struct BeamGrouping {
        uint Nbeams = 0;
        std::vector<uint> beam_members; //!< All returns' LOCAL positions within the scan (see getScanHitIndices), grouped contiguously by beam
        std::vector<uint> beam_offsets; //!< Size Nbeams+1; beam k spans beam_members[beam_offsets[k] .. beam_offsets[k+1])

        //! Number of returns in beam \p k
        uint beamSize(uint k) const {
            return beam_offsets[k + 1] - beam_offsets[k];
        }
    };

    //! Group one scan's hit points by timestamp into beams
    /** Reads the scan's timestamps once through the per-scan column reader; the returned members are
        the scan's LOCAL positions, i.e. indices into the arrays \ref getScanHitXYZColumn and
        \ref getScanHitDataColumn fill for that scan (stored returns first, then virtualized misses).
     * \param[in] scanID Scan to group
     * \return BeamGrouping structure with beam organization
     */
    BeamGrouping groupHitsByTimestamp(uint scanID) const;

    //! Description of a regular voxel lattice reconstructed from the grid cells, used by the fast LAD inversion path
    /** When every grid cell shares a common anchor, size, division count, and azimuthal rotation (the case produced by
        \ref addGrid()), the cells form a regular axis-aligned lattice and the leaf-area inversion can walk each beam
        through only the voxels it pierces (3D-DDA) instead of testing every hit against every voxel. \ref detectVoxelLattice()
        validates this and fills in the geometry below. \p valid is false when the cells do not form such a lattice (e.g. a
        grid assembled cell-by-cell with mixed sizes/rotations), in which case the inversion falls back to the brute-force
        per-cell slab test. */
    struct VoxelLattice {
        bool valid = false; //!< True if the cells form a regular lattice that the DDA path can use
        helios::vec3 origin; //!< Minimum corner of the lattice in the un-rotated lattice frame (= global_anchor - 0.5*global_size)
        helios::vec3 anchor; //!< Rotation pivot (= shared global_anchor)
        helios::vec3 cell_extent; //!< Per-cell dimensions (= global_size / global_count)
        float rotation = 0.f; //!< Shared azimuthal rotation about z [rad]
        helios::int3 count; //!< Number of cells along each axis (= global_count)
        std::vector<int> ijk_to_index; //!< Dense (i,j,k)->cell-index map (size count.x*count.y*count.z); -1 if no cell occupies that slot
        helios::int3 ijk_offset = helios::make_int3(0, 0, 0); //!< Global lattice (i,j,k) of this lattice's cell (0,0,0); non-zero for a block restricted by restrictLattice()
        helios::vec3 global_origin; //!< Minimum corner of the WHOLE lattice, kept unchanged by restrictLattice() so a block walk computes cell bounds from exactly the whole grid's origin
    };

    //! Restrict a lattice to the block [ijk_min, ijk_max], mapping its slots to indices into \p active_cells
    /** The returned lattice covers only the block (its origin and count are the block's; global_origin stays the whole
        grid's, from which the walk computes every cell bound), and its
        ijk_to_index yields the position of the cell in \p active_cells (the list of cell indices the inversion is
        accumulating), so a beam walked through it touches only block voxels and indexes only block-sized scratch. */
    static VoxelLattice restrictLattice(const VoxelLattice &lattice, const helios::int3 &ijk_min, const helios::int3 &ijk_max, const std::vector<int> &cell_to_active);

    //! Detect whether the current grid cells form a regular lattice and reconstruct its geometry
    /** \return A \ref VoxelLattice with \p valid set appropriately. When valid, the DDA fast path in
        \ref calculateLeafArea_inner() is used; otherwise the brute-force fallback is used. */
    VoxelLattice detectVoxelLattice() const;

    //! Finds the grid cell that contains a point, as \ref calculateHitGridCell() assigns it
    /** Holds the voxel geometry in flat arrays so that locating a point costs no lookups: arithmetically on a
        regular lattice, otherwise by testing the cells in index order. Built once for a pass over many points
        (see \ref buildGridCellLocator()); it is a snapshot of the grid at that moment. */
    struct GridCellLocator {
        std::vector<helios::vec3> cell_min, cell_max, cell_anchor; //!< Per cell: bounds in its un-rotated frame and its rotation pivot
        std::vector<float> cell_rotation; //!< Per cell: azimuthal rotation about z [rad]
        std::vector<bool> cell_rotated; //!< Per cell: whether that rotation is non-zero
        helios::vec3 grid_lo, grid_hi; //!< Box outside which a point is in no cell
        VoxelLattice lattice; //!< The grid as a regular lattice, when it is one
        bool lattice_rotated = false; //!< Whether the lattice is rotated about z

        //! Index of the cell containing \p point (the lowest index if it lies on a shared face), or -1 if none does
        int locate(const helios::vec3 &point) const;
    };

    //! Build a \ref GridCellLocator for the current grid
    GridCellLocator buildGridCellLocator() const;

    //! Whether a scan's target_index values count from 0 or from 1
    /** Decided over the scan's real (non-miss) returns: 0 if any of them has target_index 0, otherwise 1 (every LAS/LAZ
        export numbers returns from 1). Used wherever "the first return of a pulse" or "return k of n" is needed, so the
        rule cannot differ between callers.
        \param[in] scanID Scan to examine
        \return 0 or 1; 0 when no hit carries target_index */
    [[nodiscard]] int scanTargetIndexBase(uint scanID) const;

    // -------- LEAF-AREA INVERSION KERNEL --------- //
    // calculateLeafArea() and the chunked session (beginLeafArea() ... finishLeafArea()) run the same code: the returns of
    // a scan reach it as one or more ScanBeamSlice batches, each batch is grouped into beams and walked through the
    // voxels, and what it adds to the per-voxel sums is all that is kept of it.

    //! One batch of one scan's returns, as the leaf-area inversion reads them
    /** The stored (or supplied) returns come first, the virtualized misses of the batch after them, which is the local
        order every per-return array below is indexed in. The whole-cloud inversion builds one slice per scan holding
        every return of it; the chunked session builds one per chunk (or per part of a chunk). */
    struct ScanBeamSlice {
        size_t Nreal = 0; //!< Stored or supplied returns; local positions at or past this are virtualized misses
        std::vector<helios::vec3> xyz; //!< Position of each return
        std::vector<double> timestamp; //!< Pulse time of each return; NaN where the return has none
        std::vector<double> target_index; //!< Return number within its pulse; NaN where absent. Empty when no return carries the label.
        std::vector<double> target_count; //!< Returns its pulse recorded; NaN where absent. Empty when no return carries the label.
        std::vector<uint8_t> is_miss; //!< 1 for a pulse that returned nothing (flagged, virtualized, or by the legacy range rule), else 0
        std::vector<uint8_t> subset; //!< 1 for a return whose pulse is in the leaf-area channel subset, else 0. Empty when channels are off.
        std::vector<helios::vec3> origin; //!< Emission origin of each return; empty when every return shares \ref scan_origin (virtualized misses \ref virtual_origin)
        helios::vec3 scan_origin; //!< The scan's origin
        helios::vec3 virtual_origin; //!< Origin the scan's virtualized misses were captured with

        //! Number of returns in the slice, stored and virtualized
        size_t size() const {
            return xyz.size();
        }
        //! Emission origin of the return at a local position
        helios::vec3 originOf(size_t local) const {
            if (!origin.empty()) {
                return origin[local];
            }
            return (local < Nreal) ? scan_origin : virtual_origin;
        }
    };

    //! What the beam grouping found wrong with a scan's timestamps and return numbering, summed over its slices
    /** Whether a scan's timestamps identify its pulses is judged over the whole scan (a few returns displaced by noise
        must not condemn it), so the counts are kept here and the errors raised once the scan is complete; see
        \ref raiseBeamValidationErrors(). */
    struct BeamValidationTally {
        size_t beams = 0; //!< Beams grouped so far
        size_t shared_beams = 0; //!< Beams in which several real returns share a timestamp
        size_t mixed_beams = 0; //!< Of those, beams whose returns point in different directions
        size_t count_beams = 0; //!< Beams holding more real returns than their pulse's target_count
        size_t index_beams = 0; //!< Beams in which a target_index repeats
        size_t numbering_beams = 0; //!< Beams with either numbering offense
        double largest_angle = 0.0; //!< Largest direction spread found in a mixed beam [rad]
        double resolution = std::numeric_limits<double>::infinity(); //!< Smallest spacing between distinct beam timestamps [s]
        std::string first_count_offense; //!< Description of the first count offense
        std::string first_index_offense; //!< Description of the first index offense
        size_t shared_miss_beams = 0; //!< Beams holding more than one virtualized miss (each is a pulse of its own, so their times should differ)
        std::string first_shared_miss; //!< Description of the first such beam
        bool has_last_time = false; //!< Whether \ref last_time is set
        double last_time = 0.0; //!< Timestamp of the last beam grouped (the scan's latest so far)
    };

    //! Per-voxel sums of the transmission statistics of one inversion, indexed by position in the session's list of active cells
    struct TransmissionSums {
        std::vector<double> P_num; //!< Sum over beams of the transmitted fraction E_after/(E_inside+E_after)
        std::vector<double> P_den; //!< Beams that entered the voxel
        std::vector<double> P_sumsq; //!< Sum of the squared fractions
        std::vector<PathLengthAccumulator> dr; //!< Path length of each beam that entered the voxel

        //! Size every sum to \p Nactive voxels, zeroed
        void allocateSums(size_t Nactive) {
            P_num.assign(Nactive, 0.0);
            P_den.assign(Nactive, 0.0);
            P_sumsq.assign(Nactive, 0.0);
            dr.assign(Nactive, PathLengthAccumulator());
        }
        //! Release the sums
        void releaseSums() {
            std::vector<double>().swap(P_num);
            std::vector<double>().swap(P_den);
            std::vector<double>().swap(P_sumsq);
            std::vector<PathLengthAccumulator>().swap(dr);
        }
        //! Whether the sums are allocated
        bool allocated() const {
            return !P_num.empty();
        }
    };

    //! Number of \ref LeafAreaChannel values
    static constexpr size_t LEAFAREA_CHANNEL_COUNT = 3;

    //! The sums of the main inversion, and of each leaf-area channel when channels are enabled
    struct LeafAreaSums : TransmissionSums {
        std::vector<TransmissionSums> channel; //!< One per \ref LeafAreaChannel, or empty when channels are off

        //! Size every sum to \p Nactive voxels, zeroed, with the channel sums when \p channels
        void allocate(size_t Nactive, bool channels = false) {
            allocateSums(Nactive);
            channel.assign(channels ? LEAFAREA_CHANNEL_COUNT : 0, TransmissionSums());
            for (TransmissionSums &c: channel) {
                c.allocateSums(Nactive);
            }
        }
        //! Release the sums
        void release() {
            releaseSums();
            std::vector<TransmissionSums>().swap(channel);
        }
    };

    //! What one beam adds to one voxel it pierces, for one inversion
    struct CellTransmission {
        bool entered = false; //!< The beam has a return inside or beyond the voxel
        float fraction = 0.f; //!< Its transmitted fraction E_after/(E_inside+E_after)
        bool has_path = false; //!< A path length was measured for it
        float path = 0.f; //!< Mean path length of its returns through the voxel [m]
    };

    //! What one beam adds to one voxel it pierces: to the main inversion, and to each leaf-area channel
    struct BeamCellContribution : CellTransmission {
        CellTransmission channel[LEAFAREA_CHANNEL_COUNT]; //!< Read only when the session's channels are enabled
    };

    //! State of the scan a leaf-area session is currently receiving
    struct LeafAreaScanState {
        uint scanID = 0;
        bool grouped = false; //!< Returns are grouped into beams by timestamp (every return carries one)
        bool has_target_index = false; //!< The scan's returns carry target_index
        bool has_target_count = false; //!< The scan's returns carry target_count
        std::vector<std::string> labels; //!< Label set of the scan's chunks, fixed by the first
        size_t chunks = 0; //!< Chunks received
        BeamValidationTally tally;
        //! Base of target_index: 0 or 1 once known, -1 while no real return with index 0 has been seen and the scan is not complete
        int index_base = -1;
        //! Sums of the beams whose hidden-return placement depends on the undecided base, under each hypothesis
        LeafAreaSums side[2];
        //! Hidden-return tally of the undecided period under each hypothesis
        CroppedReturnStats side_stats[2];
        //! Next cell (column-major position, in the direction of increasing time) of the scan's virtualized misses to walk
        size_t virtual_cursor = 0;
        bool virtual_ascending = true; //!< Whether time increases along the column-major order of the scan's virtualized misses (else it decreases)
        bool has_chunk_time = false; //!< Whether \ref chunk_time_max is set
        double chunk_time_max = 0.0; //!< Latest timestamp among the chunks received
    };

    //! A leaf-area inversion in progress: its configuration and the per-voxel sums gathered so far
    struct LeafAreaSession {
        bool active = false;
        bool chunked = false; //!< Started by beginLeafArea() rather than by calculateLeafArea()
        bool channels = false; //!< The leaf-area channels are being accumulated (see enableLeafAreaChannels())
        std::string channel_label; //!< Hit data label naming the channel subset
        int min_voxel_hits = 1;
        float element_width = 0.f;
        std::vector<float> supplied_Gtheta; //!< Empty: from triangulation; size 1: every voxel; else one value per grid cell
        VoxelLattice lattice; //!< The lattice walked (restricted to the block for a block inversion)
        std::vector<uint> active_cells; //!< Grid cells being inverted
        std::vector<float> cell_max_path; //!< Diagonal of each active cell
        std::vector<LeafAreaSums> thread_sums; //!< One set of sums per thread, reduced when the session finishes
        CroppedReturnStats stats; //!< Hidden-return tally of the completed part
        bool saw_miss = false; //!< Some slice held a miss
        bool saw_target_index = false; //!< Some scan's returns carried target_index
        size_t grid_cell_count = 0; //!< Grid cells when the session began
        size_t virtual_generation = 0; //!< \ref virtual_miss_generation when the session began
        std::vector<uint8_t> scan_status; //!< Per scan: 0 untouched, 1 receiving, 2 complete
        bool scan_open = false;
        LeafAreaScanState scan; //!< The scan being received, while \ref scan_open
        size_t max_slice = 0; //!< Largest slice processed (returns)
    };
    LeafAreaSession leafarea_session;

    //! Returns a chunked session holds in one slice beyond the caller's chunk: the cap on the virtualized misses merged into a slice
    size_t leafarea_slice_limit = 1u << 20;

    //! Start a session over the whole grid or a block of it (shared by calculateLeafArea_inner and beginLeafArea)
    void leafAreaBegin(int min_voxel_hits, float element_width, const std::vector<float> &supplied_Gtheta, const helios::int3 *ijk_min, const helios::int3 *ijk_max, bool chunked, const char *caller);

    //! Group one slice into beams, walk them through the voxels and add them to the session's sums
    /** \param[in] scanID Scan the slice belongs to (the session's open scan)
        \param[in] slice The returns
        \param[in] raise_validation_now Raise the grouping errors for this slice's tally at once (a slice that is the whole scan) */
    void leafAreaAccumulateSlice(uint scanID, const ScanBeamSlice &slice, bool raise_validation_now);

    //! Fold the open scan's undecided-base sums into the session under the hypothesis that turned out true
    void leafAreaResolveIndexBase(int index_base);

    //! Validate the arguments common to the beginLeafArea() overloads and start the chunked session
    void leafAreaBeginChunked(int min_voxel_hits, float element_width, const std::vector<float> &supplied_Gtheta, const helios::int3 *ijk_min, const helios::int3 *ijk_max);

    //! Throw unless a chunked session is in progress and \p scanID is a scan it can receive
    void requireLeafAreaSession(const char *caller, uint scanID) const;

    //! Open a scan of the chunked session
    void leafAreaOpenScan(uint scanID, const std::vector<std::string> &labels, bool every_return_timestamped);

    //! Append to \p slice the open scan's virtualized misses, in time order from the session's cursor, whose time is at most \p time_limit
    /** At most \p max_count are taken. Returns true when more of them at or before \p time_limit remain. For a scan that is
        not grouped by timestamp the time limit is ignored. */
    bool leafAreaTakeVirtualMisses(ScanBeamSlice &slice, double time_limit, size_t max_count);

    //! Reduce the per-thread sums, obtain G(theta), invert every active voxel and write the grid-cell results
    void leafAreaFinish();

    //! Read every return of a scan (stored returns, then its virtualized misses) into a slice
    ScanBeamSlice scanBeamSliceFromCloud(uint scanID) const;

    //! Group a slice's returns into beams by shared timestamp, adding what is wrong with them to \p tally
    /** With \p grouped false every return is its own beam and nothing is checked. Members of the result are local
        positions in the slice. */
    BeamGrouping groupSliceIntoBeams(uint scanID, const ScanBeamSlice &slice, bool grouped, BeamValidationTally &tally) const;

    //! Raise the error a scan's grouping tally calls for, if any (timestamps that do not identify pulses; contradictory return numbering; gap-filled misses that share a timestamp)
    void raiseBeamValidationErrors(uint scanID, const BeamValidationTally &tally, bool any_target_index) const;

    //! Recover, per beam, the returns a pulse recorded that are no longer in the cloud, from `target_count` and the surviving `target_index` values
    /** A pulse's returns are ordered by range, and a beam crosses a convex voxel grid in one contiguous segment. So when
        a cloud has been cropped to the grid (or otherwise had returns removed) but its surviving returns still carry the
        per-pulse `target_index` / `target_count` the scanner wrote, the missing returns can be placed relative to the grid
        without their coordinates: indices below the smallest surviving index terminated before the first surviving return,
        indices above the largest surviving index terminated beyond the last one, and only indices BETWEEN two surviving
        returns are of unknown position. Under the crop-to-grid assumption the first group is before every voxel
        (contributes nothing), the second is beyond every voxel (a transmission for each voxel the beam pierces), and the
        third is left uncounted and reported as ambiguous. A stand-in miss (a return flagged `is_miss` sharing the pulse's
        timestamp, which a cropping tool may emit to mark the removed energy) is ignored for counting when the inference
        applies, since the count already covers it; its geometry still sets the beam direction.

        Beams whose real returns lack either column, or whose declared count is not larger than the number of real returns
        present, are untouched and behave exactly as before. Misses grouped alone (gap-filled or recorded) are unaffected.
        \param[in] slice The returns the beams were grouped from
        \param[in] beams Beam grouping of the slice, as returned by \ref groupSliceIntoBeams() (local positions)
        \param[in] index_base Whether target_index counts from 0 or 1 in this scan (see \ref scanTargetIndexBase())
        \param[out] beam_extra_after Per-beam count of removed returns known to lie beyond the grid (size beams.Nbeams)
        \param[out] standin_local Per-local-return flag: 1 if the return is a stand-in miss to leave out of the counts (size of the slice)
        \param[in,out] stats Tally the inference adds to */
    void inferSliceHiddenReturns(const ScanBeamSlice &slice, const BeamGrouping &beams, int index_base, std::vector<float> &beam_extra_after, std::vector<uint8_t> &standin_local, CroppedReturnStats &stats) const;

    //! Whether any real return of a slice has target_index 0
    static bool sliceHasZeroTargetIndex(const ScanBeamSlice &slice);

    //! Fold one beam's already-classified returns into what it contributes to a voxel's equal-weighting transmission statistics
    /** Shared by both the DDA fast path and the brute-force fallback of the inversion so the two paths produce identical
        results. The caller classifies each of the beam's returns relative to the voxel and supplies the per-return path
        length \p dr (\c |t1-t0|, 0 if the return's ray misses the voxel) and \p hit_location (0=miss-voxel, 1=before,
        2=inside, 3=after). This folds those into the per-beam transmittance fraction P = E_after/(E_inside+E_after)
        (Eq. 7) and the per-voxel path-length sample (mean dr over the beam's intersecting returns).
        \param[in] return_indices Pointer to this beam's return indices (into \p dr / \p hit_location)
        \param[in] Nreturns Number of returns belonging to this beam
        \param[in] dr Path length through the voxel per return index [m] (0 if that return's ray does not intersect the voxel)
        \param[in] hit_location Classification per return index (0=miss-voxel, 1=before, 2=inside, 3=after)
        \param[in] extra_after Returns of this beam that were removed from the cloud but are known from `target_count` to
                   have terminated BEYOND the grid (see \ref inferSliceHiddenReturns()). Folded into E_after whenever the
                   beam pierces the voxel, so a cropped beam keeps the transmittance fraction its full record would have had. */
    static BeamCellContribution beamCellContribution(const uint *return_indices, size_t Nreturns, const std::vector<float> &dr, const std::vector<uint> &hit_location, float extra_after);

    //! Add a beam's contribution to a voxel's sums, and to its channel sums when they are allocated
    void addBeamCellContribution(LeafAreaSums &sums, size_t cell, const BeamCellContribution &contribution, float max_path) const;

    //! Add one inversion's contribution of a beam to a voxel's sums
    void addCellTransmission(TransmissionSums &sums, size_t cell, const CellTransmission &contribution, float max_path) const;

    //! Add every voxel's sums of \p from into \p into (the channel sums too when both hold them)
    void mergeLeafAreaSums(LeafAreaSums &into, const LeafAreaSums &from, const std::vector<float> &cell_max_path) const;

    //! Fill a beam's channel contributions to one voxel from its main contribution
    /** The first-return channels see only the beam's first return: the nearest return that is not a stand-in. Its
        contribution is computed from that return alone, with no returns inferred from target_count, as an inversion of a
        cloud holding only first returns would compute it. A beam with no such return (only stand-ins) contributes to the
        first-return channels as it does to the main inversion. The subset channels see the beam only when it is in the
        subset.
        \param[in,out] contribution The beam's main contribution; its channels are written
        \param[in] first_index Index (into \p dr / \p hit_location) of the beam's first return; -1 when it holds only
                   stand-ins (it then counts as in the main inversion); -2 when its first return was removed before the grid
                   (it then reaches no voxel)
        \param[in] dr Path length through the voxel per return index [m]
        \param[in] hit_location Classification per return index (0=stand-in, 1=before, 2=inside, 3=after)
        \param[in] in_subset Whether the beam is in the channel subset */
    static void fillChannelContributions(BeamCellContribution &contribution, int first_index, const std::vector<float> &dr, const std::vector<uint> &hit_location, bool in_subset);

    //! The first return of a beam, for the first-return channels
    /** With return numbers, the return numbered \p index_base. A beam holding real returns but not that one had its first
        return removed, before the grid under the crop-to-grid assumption, and gets -2: it reaches no voxel. Without return
        numbers (or for a beam of misses only), the nearest return that is not a stand-in. -1 when the beam holds only
        stand-ins.
        \param[in] slice The slice holding the beam
        \param[in] members The beam's returns, as positions in the slice
        \param[in] Nret Number of returns in the beam
        \param[in] standin Per slice position, 1 for a stand-in miss
        \param[in] index_base Number of a pulse's first return (0 or 1)
        \param[in] distance Range of each of the beam's returns from its origin, or null to compute it
        \return Index into \p members, -1, or -2 */
    static int beamFirstReturn(const ScanBeamSlice &slice, const uint *members, size_t Nret, const std::vector<uint8_t> &standin, int index_base, const float *distance);

    //! Read the channel subset flag of every return of a slice from \p values, and check that each pulse is wholly in or out
    /** Raises an error naming the label for a stored return that does not carry it, or a virtualized miss (which carries no
        data), since either would drop a pulse from the subset without notice. */
    void checkChannelSubset(uint scanID, const ScanBeamSlice &slice, const BeamGrouping &beams) const;

    //! Solve each leaf-area channel of the finishing session and store the per-cell results
    void solveLeafAreaChannels(const LeafAreaSums &sums);

    //! Whether the leaf-area channels are gathered (see enableLeafAreaChannels())
    bool leafarea_channels_enabled = false;

    //! Hit data label naming the channel subset, or empty for none (see enableLeafAreaChannels())
    std::string leafarea_channel_label;

    //! Per channel, per grid cell: extinction coefficient (G = 1) [1/m], NaN where unsolved
    std::vector<float> leafarea_channel_extinction[LEAFAREA_CHANNEL_COUNT];
    //! Per channel, per grid cell: beams that entered the voxel
    std::vector<int> leafarea_channel_beams[LEAFAREA_CHANNEL_COUNT];
    //! Per channel, per grid cell: mean path length of those beams through the voxel [m], NaN where unsolved
    std::vector<float> leafarea_channel_path[LEAFAREA_CHANNEL_COUNT];

    //! Helper method for loading TreeQSM cylinder files with different coloring strategies
    /**
     * \param[in] context Pointer to the Helios context where tube objects will be added.
     * \param[in] filename Path to the TreeQSM cylinder text file.
     * \param[in] radial_subdivisions Number of radial subdivisions for the tube objects.
     * \param[in] use_colormap If true, use colormap coloring; if false, use texture or solid color.
     * \param[in] colormap_or_texture Either colormap name (if use_colormap=true) or texture file path (if use_colormap=false).
     * \return Vector of tube object UUIDs that were created.
     */
    std::vector<uint> loadTreeQSM_impl(helios::Context *context, const std::string &filename, uint radial_subdivisions, bool use_colormap, const std::string &colormap_or_texture);

    //! Timestamp-based implementation of gap filling (see \ref gapfillMisses).
    /** Finds each return's scan-grid cell from the pulse clock and the beam angles (\ref gapfillTimestampCells()), records
        the cells as row/column hit data, and then runs the shared core (\ref gapfillCore()) so both paths synthesize the
        same virtualized miss population.
     * \param[in] scanID ID of scan to gapfill
     * \param[in] gapfill_grid_only if true, only the rows whose beams can reach the voxel grid are filled (the core measures the grid's zenith window in the fitted model's frame)
     * \param[in] add_flags if true, gapfillMisses_code is added as hitpoint data
     * \param[in] collect_positions if true, \p xyz_filled receives the position of every synthesized miss
     * \param[out] xyz_filled (x,y,z) of missing points added to the scan (only when \p collect_positions)
     * \return Number of missing points added to the scan
     */
    size_t gapfillMisses_timestamp(uint scanID, const bool gapfill_grid_only, const bool add_flags, const bool collect_positions, std::vector<helios::vec3> &xyz_filled);

    //! Distance (m) between where a real scanner's beam leaves the instrument and the scan origin that the pulse-timestamp checks allow for
    /** The returns of one real pulse do not lie exactly on one ray from the scan origin (the instrument's mirror and
        encoder geometry, for example). On RIEGL multi-return scans of eight positions, stored at 0.25 mm, the returns of
        a pulse lie on lines that pass about 2 mm (median) and 4 mm (90th percentile) from the best-fitting scan origin.
     */
    static constexpr double pulse_emission_offset_tolerance = 0.005;

    //! Angle (rad) within which the returns of one pulse of a scan lie along one beam fired exactly from the emission origin: a quarter of the scan's finer raster step
    [[nodiscard]] double pulseCollinearityTolerance(uint scanID) const;

    //! Angle (rad) within which the returns of one pulse lie along one beam, seen from the emission origin, when the nearest of them is \p nearest_return_range away
    /** Returns on a line that passes a distance \f$\delta\f$ from the emission origin point apart,
        seen from the origin, by up to about \f$\delta\f$ divided by the range of the nearest of them. The tolerance is
        therefore the larger of \ref pulseCollinearityTolerance(uint) const and the angle that
        \ref pulse_emission_offset_tolerance subtends at \p nearest_return_range. Timestamps rounded coarsely enough to
        merge pulses whole raster steps apart still exceed it, except for near returns on a fine raster.
     * \param[in] scanID Scan the returns belong to
     * \param[in] nearest_return_range Distance (m) from the emission origin to the nearest return of the group
     */
    [[nodiscard]] double pulseCollinearityTolerance(uint scanID, double nearest_return_range) const;

    //! Largest angle (rad) between the first of a group of returns sharing one timestamp and any other, seen from where the scan fired at that time
    /**
     * \param[in] scanID Scan the returns belong to
     * \param[in] timestamp Timestamp the returns share (locates a moving platform's emission origin)
     * \param[in] scan_xyz Position of each of the scan's hits, in local order
     * \param[in] members Local positions of the group's returns in \p scan_xyz
     * \param[in] member_count Number of entries in \p members
     * \param[out] nearest_range Distance (m) from the emission origin to the nearest return of the group
     */
    [[nodiscard]] double sharedTimestampSpread(uint scanID, double timestamp, const std::vector<helios::vec3> &scan_xyz, const uint *members, size_t member_count, double &nearest_range) const;

    //! A point's fractional position on a static scan's declared raster (the unrounded form of \ref getNominalScanGridCell)
    /**
     * \param[in] scanID Static raster scan
     * \param[in] point (x,y,z) of the return
     * \param[out] row Fractional row; the cell is the nearest integer
     * \param[out] column Fractional column, after the head's rotation during the nearest row's sweep is removed
     * \param[out] zenith Zenith (rad) of the point's direction in the scanner's frame
     */
    void nominalScanGridPosition(uint scanID, const helios::vec3 &point, double &row, double &column, double &zenith) const;

    //! Give a static scan's returns their cells on the declared raster by direction, after checking the raster describes them
    /** Used by \ref gapfillMisses() for a scan whose returns carry neither timestamps nor row/column indices. Raises an error
        when the returns show the declared raster is not the scanner's: more than a quarter of them lie over a quarter cell
        from their cell centres (a wrong step, tilt or offset), only every k-th row or column holds returns (a raster k times too fine), or more than 5% of them
        fall outside it. A scan with fewer than 200 returns is not checked.
     * \param[in] scanID Static raster scan
     * \param[in] scan_xyz Position of each of the scan's hits, in local order
     * \param[in] Nreal Number of the scan's stored hits (the first Nreal entries of \p scan_xyz)
     * \param[out] cells Cell (row, column) of each stored hit; (-1,-1) for one outside the declared raster
     */
    void assignDirectionScanGridCells(uint scanID, const std::vector<helios::vec3> &scan_xyz, size_t Nreal, std::vector<helios::int2> &cells) const;

    //! How to proceed with a scan whose timestamps do not identify its pulses, appended to the errors that detect it
    [[nodiscard]] std::string roundedTimestampRemedy(uint scanID) const;

    //! As \ref roundedTimestampRemedy(uint) const, told whether the returns carry target_index rather than looking in the cloud (the chunked inversion's returns are not stored in it)
    [[nodiscard]] std::string roundedTimestampRemedy(uint scanID, bool has_target_index) const;

    //! Row/column-based implementation of gap filling (see \ref gapfillMisses).
    /**
     * Reconstructs miss-pulse directions from the native scan-grid row/column indices when per-hit timestamps are
     * unavailable. A scan-grid model (see \ref ScanGridModel) is fitted across the whole scan from the returns, and every
     * empty grid cell is then emitted as a miss along the direction the model gives for that cell.
     *
     * This is the shared core of both gap-filling paths: the timestamp path assigns every return its scan-grid cell
     * from the pulse clock, records it as row/column hit data, and then calls this.
     * \param[in] scanID ID of scan to gapfill
     * \param[in] add_flags if true, gapfillMisses_code is added as hitpoint data (0 = original points, 1 = gapfilled).
     * \param[in] collect_positions if true, the filled positions are reconstructed and returned
     * \param[out] filled_count Number of misses synthesized
     * \param[in] grid_only_rows Fill only the rows whose model zenith lies within the zenith window of the voxel grid, measured in the model's own frame (see \ref gridZenithRangeInFrame)
     * \return (x,y,z) of missing points added to the scan from gapfilling (empty unless \p collect_positions)
     */
    std::vector<helios::vec3> gapfillMisses_rowcolumn(uint scanID, const bool add_flags, const bool collect_positions, size_t &filled_count, bool grid_only_rows = false);

    //! Zenith range an axis-aligned box spans as seen from \p origin, measured about the axis of \p model
    /** The frame of a \ref ScanGridModel's zenith: its fitted head axis when \p model is rotated, world +z otherwise. Exact:
        0 or pi where the axis ray from the origin pierces the box, otherwise the extremes over the box's edges. */
    static void gridZenithRangeInFrame(const ScanGridModel &model, const helios::vec3 &origin, const helios::vec3 &boxmin, const helios::vec3 &boxmax, double &zenith_min, double &zenith_max);

    //! Recompute \ref Nvirtual and \ref scan_virtual_offset from the per-scan virtual miss sets.
    void rebuildVirtualMissIndex();

    //! Shared implementation behind \ref gapfillMisses() and \ref gapfillMissesCount().
    std::vector<helios::vec3> gapfillMissesInner(uint scanID, const bool gapfill_grid_only, const bool add_flags, const bool collect_positions, size_t &filled_count);

    // -------- GAP-FILL ENGINE --------- //

    //! One block of a scan's returns, as the gap-filler reads them
    struct ScanReturnChunk {
        size_t first = 0; //!< Position in the reader's order of the block's first return
        size_t count = 0; //!< Returns in the block
        std::vector<helios::vec3> xyz; //!< Position of each return (empty when positions were not asked for)
        std::vector<helios::vec3> origin; //!< Emission origin of each return, as getHitOrigin() reports it (empty when positions were not asked for)
        std::vector<double> timestamp; //!< Pulse time of each return; NaN where absent
        std::vector<double> row; //!< Scan-grid row of each return; NaN where absent (empty when positions were not asked for)
        std::vector<double> column; //!< Scan-grid column of each return; NaN where absent (empty when positions were not asked for)
        std::vector<size_t> stored; //!< Position of each return in the scan's stored order, the order the bounded samples stride over (empty when positions were not asked for)
    };

    //! A scan's returns, readable in blocks any number of times
    /** The gap-filler never holds a scan's returns: it asks a reader for them a block at a time, in as many passes as it
        needs. \ref cloudScanReturnReader() reads the hit points stored in the cloud; \ref sourceScanReturnReader() reads a
        caller's \ref ScanReturnSource. The timestamp route needs the returns in time order, which is then the reader's
        order. */
    struct ScanReturnReader {
        size_t count = 0; //!< Returns in the scan
        bool has_timestamp = false; //!< Some return carries a timestamp
        bool has_rowcolumn = false; //!< Some return carries both a row and a column
        bool has_target_index = false; //!< The returns carry target_index (it only changes the advice an error gives)
        bool timestamp_present = false; //!< Some stored hit has a timestamp marked present (a source's timestamps are judged by value instead: NaN is absent)
        std::function<void(size_t first, size_t n, bool positions, ScanReturnChunk &chunk)> read; //!< Fill \p chunk with returns [first, first+n): everything when \p positions, the timestamps alone otherwise
    };

    //! Where the returns of a scan lie on its raster, as determined from their timestamps and beam angles
    /** Either the declared pulse clock (ordinal = (t - t0)/period, row = ordinal mod Ntheta, column = ordinal / Ntheta),
        or a raster measured from the returns: the scan cut into the columns it was fired in, each with the row of its
        first pulse and its column number. A return's cell follows from its time and the column it lies in, so no cell is
        stored per return. */
    struct GapfillCellModel {
        bool measured = false; //!< The raster was measured (else the declared clock gives the cells)
        double t0 = 0.0; //!< Time of the pulse at row 0, column 0
        double period = 1.0; //!< Pulse period
        double line_period = 0.0; //!< Column period of a measured raster; 0 for a continuous pulse train
        int raster_rows = 0; //!< Rows of the raster the cells lie on
        int raster_cols = 0; //!< Columns of that raster
        int declared_rows = 0; //!< Rows of the declared raster (the declared clock's ordinal wraps on it)
        double declared_cells = 0.0; //!< Cells of the declared raster
        std::vector<size_t> line_start; //!< Measured raster: position in time order of each column's first return, and the return count at the end
        std::vector<double> line_time; //!< Measured raster: time of each column's first return
        std::vector<long long> line_r0; //!< Measured raster: row of each column's first return
        std::vector<long long> line_k; //!< Measured raster: each column's number, counted from the first column with returns
        long long c0 = 0; //!< Measured raster: raster column of the first column with returns

        //! Pulses fired between a column's first return and the return at time \p t
        long long pulsesIntoLine(size_t line, double t) const {
            return (long long) std::llround((t - line_time[line]) / period);
        }
        //! Cell of the return at time \p t lying in column \p line (ignored for the declared clock); false when it falls outside the raster
        bool cell(size_t line, double t, int &row, int &column) const {
            if (!measured) {
                const double ord = std::round((t - t0) / period);
                if (!(ord >= 0.0) || ord >= declared_cells) {
                    return false;
                }
                const long long ordinal = (long long) ord;
                row = int(ordinal % declared_rows);
                column = int(ordinal / declared_rows);
                return true;
            }
            const long long r = pulsesIntoLine(line, t) + line_r0[line];
            const long long c = c0 + line_k[line];
            if (r < 0 || r >= raster_rows || c < 0 || c >= raster_cols) {
                return false;
            }
            row = int(r);
            column = int(c);
            return true;
        }
    };

    //! Returns the gap-filler reads from a reader at a time
    size_t gapfill_block_size = 1u << 18;
    //! Values up to which an order statistic over a scan's returns is found by holding them (above it, by selection passes)
    size_t gapfill_select_limit = 1u << 22;
    //! Test/diagnostic: the largest block the gap-filler has read, and the passes it has made over a scan's returns
    size_t gapfill_max_block = 0;
    size_t gapfill_passes = 0;

    //! Test/diagnostic hook: order statistics of \p values found the way the gap-filler finds them over a scan it cannot hold
    /** Runs the pass-based selection (holding at most \p memory_limit values) over the given values, as doubles or, with
        \p as_float, narrowed to floats, and returns the value at each of \p ranks (0-based) with the passes it took. */
    static std::vector<double> selectOrderStatisticsByPasses(const std::vector<double> &values, const std::vector<uint64_t> &ranks, size_t memory_limit, bool as_float, size_t &passes);

    //! Call \p visit with every block of a reader's returns, in order (one pass)
    void forEachReturnBlock(const ScanReturnReader &reader, bool positions, const std::function<void(const ScanReturnChunk &)> &visit);

    //! Reader over the hit points a scan has stored in the cloud; in time order when \p time_order (every return must then carry a timestamp)
    ScanReturnReader cloudScanReturnReader(uint scanID, bool time_order) const;

    //! Reader over a caller's source of a scan's returns
    ScanReturnReader sourceScanReturnReader(uint scanID, const ScanReturnSource &source) const;

    //! Find where the returns of a timestamped scan lie on its raster: by the declared pulse clock, or by measuring the raster
    /** Checks that the timestamps identify pulses, keeps the declared clock and raster when they describe the returns, and
        otherwise recovers the pulse period from the timestamps and measures the raster from the timestamps and beam
        angles. Replaces the scan's declared raster size with the measured one where they differ. Reads the returns in
        time order, in several passes. */
    GapfillCellModel gapfillTimestampCells(uint scanID, const ScanReturnReader &reader);

    //! The gap-filling core: from every return's scan-grid cell to the scan's virtualized misses
    /** One pass marks the occupied cells and gathers the bounded samples; the angular model and the pulse clock are fitted
        to those, and every empty cell becomes a virtualized miss (see \ref VirtualMissSet).
     * \param[in] scanID Scan to gap-fill
     * \param[in] reader The scan's returns
     * \param[in] cells Where the returns lie on the raster, from \ref gapfillTimestampCells(); null to take each return's cell from its row/column data
     * \param[in] add_flags Report gapfillMisses_code on the misses
     * \param[in] collect_positions Compute the position of every miss into \p xyz_filled
     * \param[in] grid_only_rows Fill only the rows whose beams can reach the voxel grid
     * \param[out] xyz_filled Position of every miss (only when \p collect_positions)
     * \param[in] on_cells Called with each block of returns and their cells (row and column, -1 outside the raster), if set
     * \param[in] before_fit Called once every return has been read and before anything is fitted, if set
     * \return Number of misses
     */
    size_t gapfillCore(uint scanID, const ScanReturnReader &reader, const GapfillCellModel *cells, const bool add_flags, const bool collect_positions, bool grid_only_rows, std::vector<helios::vec3> &xyz_filled,
                       const std::function<void(const ScanReturnChunk &, const std::vector<int32_t> &, const std::vector<int32_t> &)> &on_cells, const std::function<void()> &before_fit);

    //! Give a scan's stored returns the flags a gap-filled cloud carries: is_miss = 0 where absent and, with \p add_flags, gapfillMisses_code = 0
    void flagStoredReturnsForGapfill(uint scanID, bool add_flags);

    //! Spread of the directions of returns that share a timestamp, accumulated one return at a time
    struct PulseDirectionSpread {
        helios::vec3 emission_origin; //!< Where the pulse was fired from
        helios::vec3 reference; //!< Unit direction of the group's first return
        double nearest_range = 0.0; //!< Range of the nearest return of the group
        double spread = 0.0; //!< Largest angle between the first return's direction and another's [rad]
        size_t members = 0; //!< Returns in the group
    };
    //! Begin a group of returns sharing \p timestamp with its first return
    void beginPulseSpread(uint scanID, double timestamp, const helios::vec3 &first_return, PulseDirectionSpread &pulse) const;
    //! Add another return to the group
    static void addToPulseSpread(const helios::vec3 &next_return, PulseDirectionSpread &pulse);

public:
    //! LiDAR point cloud constructor
    LiDARcloud();

    //! LiDAR point cloud destructor
    ~LiDARcloud();

    //! Self-test (unit test) function
    static int selfTest(int argc = 0, char **argv = nullptr);

    //! Reject ray-direction validation for moving-platform scans
    /** Raises an error if any scan is a moving-platform scan, whose per-pulse origins make a single-origin direction
        check meaningless. For static scans, every hit that carries "row" and "column" hit data has its recorded
        direction compared against the direction \ref ScanMetadata::rc2direction() maps that cell to, and an error is
        raised if the two disagree by substantially more than one grid cell. Hits without row/column data are skipped. */
    void validateRayDirections();

    //! Disable all print messages to the screen except for fatal error messages
    void disableMessages();

    //! Enable all print messages to the screen
    void enableMessages();

    //! Register a callback to receive progress updates during syntheticScan
    /**
     * progress_fraction is in [0, 1]. message describes the current operation phase.
     * Pass an empty std::function to clear the callback.
     * \param[in] callback Function that receives (progress_fraction, message_string).
     */
    void setProgressCallback(std::function<void(float, const std::string &)> callback);

    //! Register an external cancellation flag polled during long-running operations
    /**
     * When the pointed-to int becomes non-zero, the current long-running operation aborts at the
     * next poll point. \ref syntheticScan() stops its parallel ray loop and returns early with
     * whatever hits were recorded so far; \ref triangulateHitPoints() discards any partial mesh
     * and returns an empty triangulation. The flag is owned by the caller and must outlive the operation; pass nullptr to clear. Set this before
     * calling the operation to be cancelled.
     * \param[in] flag Pointer to a 0/non-zero cancellation flag, or nullptr.
     */
    void setCancelFlag(volatile int *flag);

    //! Register an external counter for per-scan syntheticScan progress
    /**
     * syntheticScan writes the 0-based index of the scan it is currently ray-tracing
     * into the pointed-to int, updated at the start of each scan, and sets it to
     * getScanCount() when the batch finishes. The counter is owned by the caller and must outlive the scan; pass nullptr
     * to clear. Set this before calling syntheticScan().
     * \param[in] ptr Pointer to a caller-owned progress counter, or nullptr.
     */
    void setSyntheticScanProgressPointer(volatile int *ptr);

    //! Initialize collision detection plugin for unified ray-tracing (called automatically when needed)
    void initializeCollisionDetection(helios::Context *context);

    //! Perform unified ray-tracing using collision detection plugin
    void performUnifiedRayTracing(helios::Context *context, size_t N, int Npulse, helios::vec3 *ray_origins, helios::vec3 *direction, float *hit_t, float *hit_fnorm, int *hit_ID);

    //! Normalize a synthetic return intensity for range
    /** Helios reports <b>range-normalized</b> intensity: the range-independent return amplitude
     * \f$\rho\,\cos\theta\f$ (per-primitive reflectivity times the incidence-angle cosine), as if the geometric
     * \f$1/R^2\f$ loss of the LiDAR range equation had been measured and then divided back out
     * (\f$(\rho\,\cos\theta/R^2)\cdot R^2 = \rho\,\cos\theta\f$). Two identical surfaces at different ranges
     * therefore return the same intensity. Because \ref syntheticScan() generates intensity directly as
     * \f$\rho\,\cos\theta\f$ without ever applying the \f$1/R^2\f$ loss, this normalization is the identity on
     * the value; the helper exists to make the convention explicit and is the single place to change should the
     * raw (range-dependent) convention be wanted instead. Partial-footprint attenuation of sub-footprint
     * returns (in multi-return mode) is carried separately by the fraction of beam sub-rays that strike the target and is
     * deliberately preserved, as it reflects a target property rather than a range-geometry loss.
     * \param[in] intensity Return intensity (\f$\rho\,\cos\theta\f$).
     * \param[in] distance Measured range from the scanner to the return, in meters (accepted for interface
     * symmetry and future raw-mode use).
     * \return Range-normalized intensity.
     */
    [[nodiscard]] static float applyRangeIntensityCorrection(float intensity, float distance);

    // ------- SCANS -------- //

    //! Get number of scans in point cloud
    uint getScanCount() const;

    //! Add a LiDAR scan to the point cloud
    /**
     * \param[in] newscan LiDAR scan data structure
     * \return ID for scan that was created
     */
    uint addScan(ScanMetadata &newscan);

    //! Add a moving-platform (mobile/airborne) LiDAR scan driven by a 6-DOF pose trajectory
    /**
     * Registers a scan whose scanner pose changes during the sweep. The synthetic scan generator (see
     * \ref syntheticScan()) computes, for each pulse, its acquisition time \f$t = t_0 + \mathrm{ordinal}\cdot
     * \mathrm{pulse\_period}\f$ (where pulse_period = 1/\p pulse_rate_hz and the ordinal is the pulse's position
     * in the scan-grid firing sequence), interpolates the platform pose at that time via \ref ScanMetadata::poseAt(),
     * and emits a per-pulse origin \f$\mathbf{o} = \mathbf{pos} + R(\mathbf{q})\,\mathbf{lever\_arm}\f$ and direction
     * \f$\mathbf{d} = R(\mathbf{q})\,R(\mathbf{boresight})\,\mathbf{d}_{body}\f$. Every resulting hit and miss stores
     * its own origin (data labels "origin_x"/"origin_y"/"origin_z"), real timestamp ("timestamp"), and firing index
     * ("pulse_id"). The static \ref ScanMetadata::scanTilt_roll / scanTilt_pitch / scanTilt_azimuth fields are not
     * applied in this mode and must be zero (attitude is defined entirely by \p traj_quat and \p boresight_rpy).
     * \param[in] scan  Scan metadata defining the angular sampling grid and beam parameters (origin is ignored; the trajectory supplies position).
     * \param[in] traj_t  Monotonically increasing trajectory sample times in seconds (size M).
     * \param[in] traj_pos  Platform positions in world coordinates, one per \p traj_t entry (size M).
     * \param[in] traj_quat  Platform orientation quaternions (qx,qy,qz,qw), Hamilton body->world, one per \p traj_t entry (size M).
     * \param[in] lever_arm  Sensor optical center in the platform body frame (meters).
     * \param[in] boresight_rpy  Fixed sensor rotational misalignment as roll/pitch/yaw in radians (body frame).
     * \param[in] pulse_rate_hz  Pulse repetition rate in Hz (must be > 0); sets the time between consecutive pulses.
     * \param[in] t0  Time of the first pulse in seconds (relative time; defaults to 0).
     * \return ID for scan that was created
     */
    uint addScanMoving(ScanMetadata scan, const std::vector<double> &traj_t, const std::vector<helios::vec3> &traj_pos, const std::vector<helios::vec4> &traj_quat, const helios::vec3 &lever_arm, const helios::vec3 &boresight_rpy,
                       float pulse_rate_hz, double t0 = 0.0);

    //! Add a moving-platform (mobile/airborne) LiDAR scan with the orientation trajectory given as Euler angles
    /**
     * Convenience overload of \ref addScanMoving() that takes the per-sample platform orientation as roll/pitch/yaw
     * Euler angles (radians) instead of quaternions. Each \p traj_rpy entry is converted to a Hamilton body->world
     * quaternion using the same intrinsic Z-Y-X (yaw-pitch-roll) convention as \p boresight_rpy, then the scan is
     * registered exactly as the quaternion overload. Use this when hand-authoring a trajectory; prefer the quaternion
     * overload when the trajectory comes from an INS/IMU that natively reports quaternions (avoids a round-trip through
     * Euler angles and the associated gimbal-lock ambiguity).
     * \param[in] scan  Scan metadata defining the angular sampling grid and beam parameters (origin is ignored; the trajectory supplies position).
     * \param[in] traj_t  Monotonically increasing trajectory sample times in seconds (size M).
     * \param[in] traj_pos  Platform positions in world coordinates, one per \p traj_t entry (size M).
     * \param[in] traj_rpy  Platform orientations as roll/pitch/yaw Euler angles in radians (intrinsic Z-Y-X), one per \p traj_t entry (size M).
     * \param[in] lever_arm  Sensor optical center in the platform body frame (meters).
     * \param[in] boresight_rpy  Fixed sensor rotational misalignment as roll/pitch/yaw in radians (body frame).
     * \param[in] pulse_rate_hz  Pulse repetition rate in Hz (must be > 0); sets the time between consecutive pulses.
     * \param[in] t0  Time of the first pulse in seconds (relative time; defaults to 0).
     * \return ID for scan that was created
     */
    uint addScanMoving(ScanMetadata scan, const std::vector<double> &traj_t, const std::vector<helios::vec3> &traj_pos, const std::vector<helios::vec3> &traj_rpy, const helios::vec3 &lever_arm, const helios::vec3 &boresight_rpy,
                       float pulse_rate_hz, double t0 = 0.0);

    //! Add a continuously-spinning multibeam (Velodyne/Ouster/Hesai-style) scan driven by a 6-DOF platform trajectory
    /**
     * Sets up a rotating multi-channel sensor from its physical instrument parameters; Helios derives the internal
     * sampling grid, rotation rate, and revolution count rather than requiring the caller to hand-flatten them into an
     * Ntheta x Nphi grid. A spinning sensor rotates continuously through 360 degrees while the platform moves along the
     * trajectory, so there is no partial-arc azimuth range: the only azimuth control is the angular resolution
     * (\p azimuthStep_rad). The number of points is dictated by the pulse repetition rate and the total trajectory
     * duration: n_pulses = pulse_rate_hz * (traj_t.back() - traj_t.front()), distributed across the channels and the
     * derived number of azimuth steps.
     *
     * From the physical parameters Helios derives: steps_per_rev = round(2*pi / azimuthStep_rad);
     * rotation_rate = pulse_rate_hz / (channels * steps_per_rev); n_revolutions = rotation_rate * duration;
     * Nphi = round(steps_per_rev * n_revolutions); Ntheta = number of channels. The per-pulse timestamp, origin, and
     * orientation are produced exactly as in \ref addScanMoving(), and each pulse fires at the EXACT per-channel
     * elevation (not a resampled uniform grid).
     *
     * \note This is the only way to set up a spinning scan. A stationary "spin in place" capture (e.g. a tripod) is
     * expressed as a trajectory of two coincident poses with the same position and orientation, separated in time by the
     * desired acquisition duration; the duration determines the number of revolutions, exactly as for a moving capture.
     *
     * \param[in] beamElevationAngles  Per-channel beam elevation angles above the horizon, in radians (zenith = pi/2 - elevation). Its size sets the channel count. \note This is ELEVATION, unlike the zenith-angle \ref ScanMetadata spinning constructor.
     * \param[in] azimuthStep_rad  Azimuth angular resolution in radians per firing step (e.g. 0.2 degrees = 0.2*pi/180). Must be > 0.
     * \param[in] pulse_rate_hz  Pulse repetition rate (PRF) in Hz (must be > 0).
     * \param[in] traj_t  Monotonically increasing trajectory sample times in seconds (size M).
     * \param[in] traj_pos  Platform positions in world coordinates, one per \p traj_t entry (size M).
     * \param[in] traj_quat  Platform orientation quaternions (qx,qy,qz,qw), Hamilton body->world, one per \p traj_t entry (size M).
     * \param[in] lever_arm  Sensor optical center in the platform body frame (meters).
     * \param[in] boresight_rpy  Fixed sensor rotational misalignment as roll/pitch/yaw in radians (body frame).
     * \param[in] exitDiameter  Diameter of the laser pulse at exit from the scanner in meters.
     * \param[in] beamDivergence  Divergence angle of the laser beam in radians.
     * \param[in] rangeNoiseStdDev  Standard deviation of Gaussian range (along-beam) measurement noise in meters (0 disables).
     * \param[in] angleNoiseStdDev  Standard deviation of Gaussian angular (beam-pointing) jitter in radians (0 disables).
     * \param[in] columnFormat  Vector of strings specifying the columns of the scan ASCII file for input/output.
     * \param[in] t0  Time of the first pulse (pulse ordinal 0) in seconds (relative time; defaults to 0).
     * \return ID for scan that was created
     */
    uint addScanSpinning(const std::vector<float> &beamElevationAngles, float azimuthStep_rad, float pulse_rate_hz, const std::vector<double> &traj_t, const std::vector<helios::vec3> &traj_pos, const std::vector<helios::vec4> &traj_quat,
                         const helios::vec3 &lever_arm, const helios::vec3 &boresight_rpy, float exitDiameter, float beamDivergence, float rangeNoiseStdDev, float angleNoiseStdDev,
                         const std::vector<std::string> &columnFormat = {"x", "y", "z"}, double t0 = 0.0);

    //! Add a continuously-spinning multibeam scan with the orientation trajectory given as Euler angles
    /**
     * Convenience overload of \ref addScanSpinning() that takes the per-sample platform orientation as roll/pitch/yaw
     * Euler angles (radians, intrinsic Z-Y-X) instead of quaternions. Each \p traj_rpy entry is converted to a Hamilton
     * body->world quaternion, then the scan is registered exactly as the quaternion overload.
     * \param[in] beamElevationAngles  Per-channel beam elevation angles above the horizon, in radians.
     * \param[in] azimuthStep_rad  Azimuth angular resolution in radians per firing step. Must be > 0.
     * \param[in] pulse_rate_hz  Pulse repetition rate (PRF) in Hz (must be > 0).
     * \param[in] traj_t  Monotonically increasing trajectory sample times in seconds (size M).
     * \param[in] traj_pos  Platform positions in world coordinates, one per \p traj_t entry (size M).
     * \param[in] traj_rpy  Platform orientations as roll/pitch/yaw Euler angles in radians (intrinsic Z-Y-X), one per \p traj_t entry (size M).
     * \param[in] lever_arm  Sensor optical center in the platform body frame (meters).
     * \param[in] boresight_rpy  Fixed sensor rotational misalignment as roll/pitch/yaw in radians (body frame).
     * \param[in] exitDiameter  Diameter of the laser pulse at exit from the scanner in meters.
     * \param[in] beamDivergence  Divergence angle of the laser beam in radians.
     * \param[in] rangeNoiseStdDev  Standard deviation of Gaussian range (along-beam) measurement noise in meters (0 disables).
     * \param[in] angleNoiseStdDev  Standard deviation of Gaussian angular (beam-pointing) jitter in radians (0 disables).
     * \param[in] columnFormat  Vector of strings specifying the columns of the scan ASCII file for input/output.
     * \param[in] t0  Time of the first pulse (pulse ordinal 0) in seconds (relative time; defaults to 0).
     * \return ID for scan that was created
     */
    uint addScanSpinning(const std::vector<float> &beamElevationAngles, float azimuthStep_rad, float pulse_rate_hz, const std::vector<double> &traj_t, const std::vector<helios::vec3> &traj_pos, const std::vector<helios::vec3> &traj_rpy,
                         const helios::vec3 &lever_arm, const helios::vec3 &boresight_rpy, float exitDiameter, float beamDivergence, float rangeNoiseStdDev, float angleNoiseStdDev,
                         const std::vector<std::string> &columnFormat = {"x", "y", "z"}, double t0 = 0.0);

    //! Add a moving-platform raster scan: a fixed uniform angular fan swept while the platform moves along a trajectory
    /**
     * Convenience wrapper around \ref addScanMoving() for a non-spinning sensor on a moving platform. The caller specifies
     * the per-frame angular fan resolution (Ntheta x Nphi over [thetaMin,thetaMax] x [phiMin,phiMax]) plus the trajectory
     * and PRF, and Helios derives the per-pulse time sampling along the trajectory (t = t0 + ordinal/pulse_rate_hz). Unlike
     * the low-level \ref addScanMoving(), the caller does not pre-build a \ref ScanMetadata or compute pulse
     * counts to make the sweep span the flight. Sets the scan's \ref ScanMode to \ref SCAN_MODE_MOVING_RASTER.
     * \param[in] Ntheta  Number of zenith samples in the angular fan.
     * \param[in] thetaMin  Minimum zenith angle in radians.
     * \param[in] thetaMax  Maximum zenith angle in radians.
     * \param[in] Nphi  Number of azimuth samples in the angular fan.
     * \param[in] phiMin  Minimum azimuth angle in radians.
     * \param[in] phiMax  Maximum azimuth angle in radians.
     * \param[in] pulse_rate_hz  Pulse repetition rate (PRF) in Hz (must be > 0).
     * \param[in] traj_t  Monotonically increasing trajectory sample times in seconds (size M).
     * \param[in] traj_pos  Platform positions in world coordinates, one per \p traj_t entry (size M).
     * \param[in] traj_quat  Platform orientation quaternions (qx,qy,qz,qw), Hamilton body->world, one per \p traj_t entry (size M).
     * \param[in] lever_arm  Sensor optical center in the platform body frame (meters).
     * \param[in] boresight_rpy  Fixed sensor rotational misalignment as roll/pitch/yaw in radians (body frame).
     * \param[in] exitDiameter  Diameter of the laser pulse at exit from the scanner in meters.
     * \param[in] beamDivergence  Divergence angle of the laser beam in radians.
     * \param[in] rangeNoiseStdDev  Standard deviation of Gaussian range (along-beam) measurement noise in meters (0 disables).
     * \param[in] angleNoiseStdDev  Standard deviation of Gaussian angular (beam-pointing) jitter in radians (0 disables).
     * \param[in] columnFormat  Vector of strings specifying the columns of the scan ASCII file for input/output.
     * \param[in] t0  Time of the first pulse (pulse ordinal 0) in seconds (relative time; defaults to 0).
     * \return ID for scan that was created
     */
    uint addScanMovingRaster(uint Ntheta, float thetaMin, float thetaMax, uint Nphi, float phiMin, float phiMax, float pulse_rate_hz, const std::vector<double> &traj_t, const std::vector<helios::vec3> &traj_pos,
                             const std::vector<helios::vec4> &traj_quat, const helios::vec3 &lever_arm, const helios::vec3 &boresight_rpy, float exitDiameter, float beamDivergence, float rangeNoiseStdDev, float angleNoiseStdDev,
                             const std::vector<std::string> &columnFormat = {"x", "y", "z"}, double t0 = 0.0);

    //! Add a rotating-Risley-prism (Livox-style rosette) scan from physical instrument parameters
    /**
     * Sets up a non-repetitive rosette scan produced by a stack of continuously rotating wedge prisms (the optical mechanism
     * used by Livox rosette-pattern sensors such as the Mid-40, Mid-70, and Avia). Each pulse fires a single beam that is
     * refracted through the rotating prisms; with the prisms rotating at different (and generally incommensurate) rates the
     * beam traces a non-repetitive pattern that fills a circular field of view, denser toward the center. The body-frame beam
     * direction of each pulse is computed by full Snell's-law refraction through the prisms at that pulse's time, then composed
     * with the boresight and platform-trajectory orientation exactly as in \ref addScanMoving(). The scan is stored as an
     * Ntheta=1, Nphi=Npulses table (one direction per pulse), where Npulses = round(pulse_rate_hz * trajectory_duration). The
     * \ref ScanPattern is set to \ref SCAN_PATTERN_RISLEY_PRISM and the \ref ScanMode to \ref SCAN_MODE_RISLEY_PRISM.
     *
     * Like a spinning scan, a Risley-prism scan is always trajectory-driven. A stationary capture (e.g. on a tripod) is
     * expressed as a trajectory of two coincident poses with the same position and orientation, separated in time by the
     * desired acquisition duration; the duration determines how many pulses (and how much of the rosette) are collected.
     *
     * \note Only the rotating-Risley-prism rosette mechanism is modeled. Livox's deterministic line-scan mode and the newer
     *       non-Risley (MEMS/galvanometer) non-repetitive patterns are different mechanisms not covered by this entry point.
     * \note The field of view is an emergent property of the prism wedge angles and refractive indices; it is not specified
     *       directly. The beam direction is computed by non-paraxial ray tracing through the rotating wedges (vector-form
     *       Snell's law at each face).
     *
     * \param[in] prisms  Rotating wedge prisms in the order the beam passes through them (see \ref RisleyPrism). At least one is required; a Livox sensor uses two counter-rotating prisms.
     * \param[in] refractive_index_air  Refractive index of the medium surrounding the prisms (typically 1.0 for air).
     * \param[in] pulse_rate_hz  Pulse repetition rate (PRF) in Hz (must be > 0).
     * \param[in] traj_t  Monotonically increasing trajectory sample times in seconds (size M).
     * \param[in] traj_pos  Platform positions in world coordinates, one per \p traj_t entry (size M).
     * \param[in] traj_quat  Platform orientation quaternions (qx,qy,qz,qw), Hamilton body->world, one per \p traj_t entry (size M).
     * \param[in] lever_arm  Sensor optical center in the platform body frame (meters).
     * \param[in] boresight_rpy  Fixed sensor rotational misalignment as roll/pitch/yaw in radians (body frame).
     * \param[in] exitDiameter  Diameter of the laser pulse at exit from the scanner in meters.
     * \param[in] beamDivergence  Divergence angle of the laser beam in radians.
     * \param[in] rangeNoiseStdDev  Standard deviation of Gaussian range (along-beam) measurement noise in meters (0 disables).
     * \param[in] angleNoiseStdDev  Standard deviation of Gaussian angular (beam-pointing) jitter in radians (0 disables).
     * \param[in] columnFormat  Vector of strings specifying the columns of the scan ASCII file for input/output.
     * \param[in] t0  Time of the first pulse (pulse ordinal 0) in seconds (relative time; defaults to 0).
     * \return ID for scan that was created
     */
    uint addScanRisley(const std::vector<RisleyPrism> &prisms, double refractive_index_air, float pulse_rate_hz, const std::vector<double> &traj_t, const std::vector<helios::vec3> &traj_pos, const std::vector<helios::vec4> &traj_quat,
                       const helios::vec3 &lever_arm, const helios::vec3 &boresight_rpy, float exitDiameter, float beamDivergence, float rangeNoiseStdDev, float angleNoiseStdDev, const std::vector<std::string> &columnFormat = {"x", "y", "z"},
                       double t0 = 0.0);

    //! Add a rotating-Risley-prism (Livox-style rosette) scan with the orientation trajectory given as Euler angles
    /**
     * Convenience overload of \ref addScanRisley() that takes the per-sample platform orientation as roll/pitch/yaw Euler
     * angles (radians, intrinsic Z-Y-X) instead of quaternions; it converts each to a quaternion and delegates to the
     * quaternion overload.
     * \param[in] prisms  Rotating wedge prisms in the order the beam passes through them (see \ref RisleyPrism).
     * \param[in] refractive_index_air  Refractive index of the medium surrounding the prisms (typically 1.0 for air).
     * \param[in] pulse_rate_hz  Pulse repetition rate (PRF) in Hz (must be > 0).
     * \param[in] traj_t  Monotonically increasing trajectory sample times in seconds (size M).
     * \param[in] traj_pos  Platform positions in world coordinates, one per \p traj_t entry (size M).
     * \param[in] traj_rpy  Platform orientations as roll/pitch/yaw Euler angles in radians, one per \p traj_t entry (size M).
     * \param[in] lever_arm  Sensor optical center in the platform body frame (meters).
     * \param[in] boresight_rpy  Fixed sensor rotational misalignment as roll/pitch/yaw in radians (body frame).
     * \param[in] exitDiameter  Diameter of the laser pulse at exit from the scanner in meters.
     * \param[in] beamDivergence  Divergence angle of the laser beam in radians.
     * \param[in] rangeNoiseStdDev  Standard deviation of Gaussian range (along-beam) measurement noise in meters (0 disables).
     * \param[in] angleNoiseStdDev  Standard deviation of Gaussian angular (beam-pointing) jitter in radians (0 disables).
     * \param[in] columnFormat  Vector of strings specifying the columns of the scan ASCII file for input/output.
     * \param[in] t0  Time of the first pulse (pulse ordinal 0) in seconds (relative time; defaults to 0).
     * \return ID for scan that was created
     */
    uint addScanRisley(const std::vector<RisleyPrism> &prisms, double refractive_index_air, float pulse_rate_hz, const std::vector<double> &traj_t, const std::vector<helios::vec3> &traj_pos, const std::vector<helios::vec3> &traj_rpy,
                       const helios::vec3 &lever_arm, const helios::vec3 &boresight_rpy, float exitDiameter, float beamDivergence, float rangeNoiseStdDev, float angleNoiseStdDev, const std::vector<std::string> &columnFormat = {"x", "y", "z"},
                       double t0 = 0.0);

    //! Specify a scan point as a hit by providing the (x,y,z) coordinates and scan ray direction
    /**
     * \param[in] scanID ID of scan hit point to which hit point should be added.
     * \param[in] xyz (x,y,z) coordinates of hit point.
     * \param[in] direction Spherical coordinate corresponding to the scanner ray direction for the hit point.
     * \note If only the (row,column) scan table coordinates are available, use \ref ScanMetadata::rc2direction() to convert them to a spherical scan direction coordinate.
     */
    void addHitPoint(uint scanID, const helios::vec3 &xyz, const helios::SphericalCoord &direction);

    //! Specify a scan point as a hit by providing the (x,y,z) coordinates and scan ray direction
    /**
     * \param[in] scanID ID of scan hit point to which hit point should be added.
     * \param[in] xyz (x,y,z) coordinates of hit point.
     * \param[in] direction Spherical coordinate corresponding to the scanner ray direction for the hit point.
     * \param[in] color r-g-b color of the hit point
     * \note If only the (row,column) scan table coordinates are available, use \ref ScanMetadata::rc2direction() to convert them to a spherical scan direction coordinate.
     */
    void addHitPoint(uint scanID, const helios::vec3 &xyz, const helios::SphericalCoord &direction, const helios::RGBcolor &color);

    //! Specify a scan point as a hit by providing the (x,y,z) coordinates and scan ray direction
    /**
     * \param[in] scanID ID of scan hit point to which hit point should be added.
     * \param[in] xyz (x,y,z) coordinates of hit point.
     * \param[in] direction Spherical coordinate corresponding to the scanner ray direction for the hit point.
     * \param[in] data Map data structure containing floating point data values for the hit point. E.g., "reflectance" could be mapped to a value of 965.2.
     */
    void addHitPoint(uint scanID, const helios::vec3 &xyz, const helios::SphericalCoord &direction, const std::map<std::string, double> &data);

    //! Specify a scan point as a hit by providing the (x,y,z) coordinates and scan ray direction
    /**
     * \param[in] scanID ID of scan hit point to which hit point should be added.
     * \param[in] xyz (x,y,z) coordinates of hit point.
     * \param[in] direction Spherical coordinate corresponding to the scanner ray direction for the hit point.
     * \param[in] color r-g-b color of the hit point
     * \param[in] data Map data structure containing floating point data values for the hit point. E.g., "reflectance" could be mapped to a value of 965.2.
     */
    void addHitPoint(uint scanID, const helios::vec3 &xyz, const helios::SphericalCoord &direction, const helios::RGBcolor &color, const std::map<std::string, double> &data);

    //! Specify a scan point as a hit by providing the (x,y,z) coordinates and row,column in scan table
    /**
     * \param[in] scanID ID of scan hit point to which hit point should be added.
     * \param[in] xyz (x,y,z) coordinates of hit point.
     * \param[in] row_column row (theta index) and column (phi index) for point in scan table
     * \param[in] color r-g-b color of the hit point
     * \param[in] data Map data structure containing floating point data values for the hit point. E.g., "reflectance" could be mapped to a value of 965.2.
     */
    void addHitPoint(uint scanID, const helios::vec3 &xyz, const helios::int2 &row_column, const helios::RGBcolor &color, const std::map<std::string, double> &data);

    //! Add many hit points to a scan in one call, from contiguous arrays
    /** The bulk form of \ref addHitPoint() for clouds that arrive from a file or another process in
        row chunks. One call appends \p n points with a single capacity check, a single growth of the
        point array and of every scalar-data column, and a parallel scatter of the values -- so a loop
        of calls over successive chunks costs amortised O(1) per point and never re-copies the cloud.
        Positions are taken as doubles and converted point by point, so the caller does not need a
        single-precision copy of its data; reserve the eventual total with \ref reserveHitPoints()
        first to avoid the growth transient entirely.

        The scalar-data columns for \p labels are created on first use as described at
        \ref createHitDataColumn() and read back every value exactly; NaN marks a value as absent for
        that point. A value an explicitly typed column cannot take raises an error, as do an unknown scan
        and a batch beyond \ref setMaxHitPoints(), before anything in the cloud is changed.
     * \param[in] scanID ID of the scan the points belong to.
     * \param[in] n Number of points.
     * \param[in] xyz Row-major n x 3 array of (x,y,z) positions.
     * \param[in] dir_spherical Row-major n x 3 array of beam directions as (radius, elevation, azimuth), the
     *            layout of \ref helios::SphericalCoord; or nullptr to derive each direction from the point's
     *            position relative to the scan origin, as the ASCII loader does.
     * \param[in] labels Scalar-data labels carried by every point (may be empty).
     * \param[in] values Row-major n x labels.size() array of values, or nullptr when \p labels is empty. A NaN
     *            entry leaves that label absent on that point.
     */
    void addHitPoints(uint scanID, size_t n, const double *xyz, const float *dir_spherical, const std::vector<std::string> &labels, const double *values);

    //! Delete a hit point in the scan
    /**
     * \param[in] index Index of hit point in the point cloud
     */
    void deleteHitPoint(uint index);

    //! Delete a contiguous range of hit points, preserving the order of the rest
    /** Removes hits [first, first+count). Unlike \ref deleteHitPoint(), which fills the freed slot with
        the last hit, this keeps every surviving hit in its relative order, so removing the tail of the
        cloud -- the drain step of a streaming \ref syntheticScan(), see \ref setSyntheticScanHitSink() --
        costs O(count) and leaves earlier indices unchanged. Gap-filled misses held in virtualized form are
        materialized first, as for \ref deleteHitPoint().

        The storage of the deleted points is kept for the points added next, except when the call leaves the
        cloud empty: then the storage of the points and of their scalar data is released (the scalar-data
        columns themselves remain, with their types).
     * \param[in] first Index of the first hit to delete
     * \param[in] count Number of hits to delete
     */
    void deleteHitPoints(size_t first, size_t count);

    //! Get the number of hit points in the point cloud
    uint getHitCount() const;

    //! Get the (x,y,z) scan origin
    /**
     * \param[in] scanID ID of scan.
     */
    helios::vec3 getScanOrigin(uint scanID) const;

    //! Get the number of scan points in the theta (zenithal) direction
    /**
     * \param[in] scanID ID of scan.
     * \note Gap-filling a scan from its timestamps replaces a declared size that does not describe the returns with the measured one.
     */
    uint getScanSizeTheta(uint scanID) const;

    //! Get the number of scan points in the phi (azimuthal) direction
    /**
     * \param[in] scanID ID of scan.
     * \note Gap-filling a scan from its timestamps replaces a declared size that does not describe the returns with the measured one.
     */
    uint getScanSizePhi(uint scanID) const;

    //! Get the range of scan directions in the theta (zenithal) direction
    /**
     * \param[in] scanID ID of scan.
     * \return vec2.x is the minimum scan zenithal angle, and vec2.y is the maximum scan zenithal angle, both in radians
     */
    helios::vec2 getScanRangeTheta(uint scanID) const;

    //! Get the range of scan directions in the phi (azimuthal) direction
    /**
     * \param[in] scanID ID of scan.
     * \return vec2.x is the minimum scan azimuthal angle, and vec2.y is the maximum scan azimuthal angle, both in radians
     */
    helios::vec2 getScanRangePhi(uint scanID) const;

    //! Get the diameter of the laser beam at exit from the instrument
    /**
     * \param[in] scanID ID of scan.
     * \return Diameter of the beam at exit.
     */
    float getScanBeamExitDiameter(uint scanID) const;

    //! Get the labels for columns in ASCII input/output file
    /**
     * \param[in] scanID ID of scan.
     */
    std::vector<std::string> getScanColumnFormat(uint scanID) const;

    //! Get the geometric beam pattern of a scan
    /**
     * \param[in] scanID ID of scan.
     * \return \ref SCAN_PATTERN_RASTER for a uniform angular grid, or \ref SCAN_PATTERN_SPINNING_MULTIBEAM for a rotating multi-channel sensor.
     */
    ScanPattern getScanPattern(uint scanID) const;

    //! Get the per-channel zenith angles of a spinning multibeam scan
    /**
     * \param[in] scanID ID of scan.
     * \return Vector of per-channel zenith angles in radians (one per row). Empty for a \ref SCAN_PATTERN_RASTER scan.
     */
    std::vector<float> getScanBeamZenithAngles(uint scanID) const;

    //! Get the high-level acquisition-mode descriptor of a scan
    /**
     * \param[in] scanID ID of scan.
     * \return \ref SCAN_MODE_STATIC_RASTER, \ref SCAN_MODE_MOVING_RASTER, \ref SCAN_MODE_SPINNING, or \ref SCAN_MODE_RISLEY_PRISM.
     */
    ScanMode getScanMode(uint scanID) const;

    //! Get the number of azimuth firing steps per full 360-degree revolution of a spinning multibeam scan
    /**
     * \param[in] scanID ID of scan.
     * \return Azimuth steps per revolution. 0 for scans that are not \ref SCAN_MODE_SPINNING.
     */
    uint getScanStepsPerRev(uint scanID) const;

    //! Get the sensor-head rotation rate of a spinning multibeam scan
    /**
     * \param[in] scanID ID of scan.
     * \return Rotation rate in revolutions per second (PRF / (channels * steps_per_rev)). 0 for non-spinning scans.
     */
    double getScanRotationRate(uint scanID) const;

    //! Get the total number of full 360-degree revolutions collected by a spinning multibeam scan
    /**
     * \param[in] scanID ID of scan.
     * \return Number of revolutions (may be fractional). 0 for non-spinning scans.
     */
    double getScanRevolutions(uint scanID) const;

    //! Get the rotating wedge prisms of a Risley-prism (Livox-style rosette) scan
    /**
     * \param[in] scanID ID of scan.
     * \return The prism stack in beam-traversal order (see \ref RisleyPrism). Empty for scans that are not \ref SCAN_MODE_RISLEY_PRISM.
     */
    std::vector<RisleyPrism> getScanRisleyPrisms(uint scanID) const;

    //! Get the refractive index of the medium surrounding the prisms of a Risley-prism scan
    /**
     * \param[in] scanID ID of scan.
     * \return Refractive index of air (typically 1.0). Returns 1.0 for non-Risley scans.
     */
    double getScanRisleyRefractiveIndexAir(uint scanID) const;

    //! Divergence angle of the laser beam in radians
    /**
     * \param[in] scanID ID of scan.
     * \return Divergence angle of the beam, in radians.
     */
    float getScanBeamDivergence(uint scanID) const;

    //! Standard deviation of Gaussian range (along-beam) measurement noise in meters
    /**
     * \param[in] scanID ID of scan.
     * \return Standard deviation of the range measurement noise applied during synthetic scan generation, in meters (0 if disabled).
     */
    float getScanRangeNoiseStdDev(uint scanID) const;

    //! Standard deviation of Gaussian angular (beam-pointing) jitter in radians
    /**
     * \param[in] scanID ID of scan.
     * \return Standard deviation of the beam-pointing jitter applied during synthetic scan generation, in radians (0 if disabled).
     */
    float getScanAngleNoiseStdDev(uint scanID) const;

    //! Get the return-reporting mode of a scan
    /**
     * \param[in] scanID ID of scan.
     * \return \ref RETURN_MODE_MULTI or \ref RETURN_MODE_SINGLE used during analytic-waveform synthetic scan generation.
     */
    ReturnMode getScanReturnMode(uint scanID) const;

    //! Set the return-reporting mode of a scan
    /**
     * \param[in] scanID ID of scan.
     * \param[in] returnMode \ref RETURN_MODE_MULTI to report all detected returns, or \ref RETURN_MODE_SINGLE for one return per pulse.
     */
    void setScanReturnMode(uint scanID, ReturnMode returnMode);

    //! Get the single-return selection policy of a scan
    /**
     * \param[in] scanID ID of scan.
     * \return The \ref SingleReturnSelection used when \ref getScanReturnMode is \ref RETURN_MODE_SINGLE.
     */
    SingleReturnSelection getScanSingleReturnSelection(uint scanID) const;

    //! Set the single-return selection policy of a scan
    /**
     * \param[in] scanID ID of scan.
     * \param[in] selection Which return to report in single-return mode (\ref SINGLE_RETURN_STRONGEST, \ref SINGLE_RETURN_FIRST, \ref SINGLE_RETURN_LAST, or \ref SINGLE_RETURN_STRONGEST_PLUS_LAST).
     */
    void setScanSingleReturnSelection(uint scanID, SingleReturnSelection selection);

    //! Get the maximum number of returns reported per pulse in single/limited-return mode
    /**
     * \param[in] scanID ID of scan.
     * \return Maximum returns per pulse used when \ref getScanReturnMode is \ref RETURN_MODE_SINGLE (1 = single-return, 2 = dual-return, N = N-return). Ignored in \ref RETURN_MODE_MULTI.
     */
    int getScanMaxReturns(uint scanID) const;

    //! Set the maximum number of returns reported per pulse in single/limited-return mode
    /**
     * \param[in] scanID ID of scan.
     * \param[in] maxReturns Maximum returns per pulse (must be >= 1): 1 = single-return, 2 = dual-return, N = N-return. The kept returns are the subset chosen by \ref setScanSingleReturnSelection. Ignored in \ref RETURN_MODE_MULTI.
     * \note The cap applies only in \ref RETURN_MODE_SINGLE. To model a discrete-return instrument that records up to N echoes per pulse, set \ref RETURN_MODE_SINGLE with maxReturns N and \ref SINGLE_RETURN_FIRST, which reports the N
     * nearest of the returns \ref RETURN_MODE_MULTI would resolve. If a scan is in \ref RETURN_MODE_MULTI and maxReturns is not 1 when \ref syntheticScan runs, the cap is ignored and a warning is printed.
     */
    void setScanMaxReturns(uint scanID, int maxReturns);

    //! Get the range resolution (transmit pulse range-extent) of a scan in meters
    /**
     * \param[in] scanID ID of scan.
     * \return Range resolution used to merge sub-ray hits into discrete returns, in meters (0 if the syntheticScan pulse_distance_threshold argument is used instead).
     */
    float getScanPulseWidth(uint scanID) const;

    //! Set the range resolution (transmit pulse range-extent) of a scan in meters
    /**
     * \param[in] scanID ID of scan.
     * \param[in] pulseWidth Range resolution in meters; surfaces closer than this merge into one return. 0 falls back to the syntheticScan pulse_distance_threshold argument.
     */
    void setScanPulseWidth(uint scanID, float pulseWidth);

    //! Get the detection threshold (minimum return energy fraction) of a scan
    /**
     * \param[in] scanID ID of scan.
     * \return Minimum return energy fraction below which a return is discarded (0 if suppression is disabled).
     */
    float getScanDetectionThreshold(uint scanID) const;

    //! Set the detection threshold (minimum return energy fraction) of a scan
    /**
     * \param[in] scanID ID of scan.
     * \param[in] detectionThreshold Minimum return energy fraction in [0,1]; returns weaker than this are discarded. 0 disables suppression.
     */
    void setScanDetectionThreshold(uint scanID, float detectionThreshold);

    //! Get whether a scan's partly intercepted multi-return pulses also record the escaped energy as a miss point
    /**
     * \param[in] scanID ID of scan.
     * \return True if a partial-miss point is recorded alongside the detected returns (see \ref ScanMetadata::recordPartialMisses).
     */
    [[nodiscard]] bool getScanRecordPartialMisses(uint scanID) const;

    //! Set whether a scan's partly intercepted multi-return pulses also record the escaped energy as a miss point
    /**
     * \param[in] scanID ID of scan.
     * \param[in] recordPartialMisses False reproduces what a real instrument records: detected returns only, plus a miss for each fully transmitted pulse when miss recording is on.
     */
    void setScanRecordPartialMisses(uint scanID, bool recordPartialMisses);

    //! Get the global scanner tilt roll angle for a scan
    /**
     * \param[in] scanID ID of scan.
     * \return Scanner tilt roll angle (rotation about the world x-axis) applied during synthetic scan generation, in radians (0 if level).
     */
    float getScanTiltRoll(uint scanID) const;

    //! Get the global scanner tilt pitch angle for a scan
    /**
     * \param[in] scanID ID of scan.
     * \return Scanner tilt pitch angle (rotation about the world y-axis) applied during synthetic scan generation, in radians (0 if level).
     */
    float getScanTiltPitch(uint scanID) const;

    //! Get the global scanner azimuth (heading) offset for a scan
    /**
     * \param[in] scanID ID of scan.
     * \return Scanner azimuth offset (right-hand rotation about the world z-axis) applied during synthetic scan generation, in radians (0 if none).
     */
    float getScanAzimuthOffset(uint scanID) const;

    //! Get (x,y,z) coordinate of hit point by index
    /**
     * \param [in] index Hit number
     */
    helios::vec3 getHitXYZ(uint index) const;

    //! Get the (x,y,z) origin from which the beam producing this hit point was emitted
    /**
     * For moving-platform scans (see \ref addScanMoving()) each hit stores its own per-pulse emission origin in the
     * data labels "origin_x"/"origin_y"/"origin_z"; this function returns that origin. For static scans (which store
     * no per-hit origin) it falls back to the single scan origin \ref getScanOrigin() of the hit's scan.
     * \param [in] index Hit number
     * \return (x,y,z) world-coordinate origin of the beam that produced this hit.
     */
    helios::vec3 getHitOrigin(uint index) const;

    //! Get ray direction of hit point in the scan based on its index
    /**
     * \param [in] index Hit number
     */
    helios::SphericalCoord getHitRaydir(uint index) const;

    //! Get floating point data value associated with a hit point.
    /**
     * \param[in] index Hit number.
     * \param[in] label Label of the data value (e.g., "reflectance").
     * \return Value of scalar data.
     */
    double getHitData(uint index, const char *label) const;

    //! Set floating point data value associated with a hit point.
    /**
     * \param[in] index Hit number.
     * \param[in] label Label of the data value (e.g., "reflectance").
     * \param[in] value Value of scalar data.
     */
    void setHitData(uint index, const char *label, double value);

    //! Check if scalar data exists for a hit point
    /**
     * \param[in] index Hit number.
     * \param[in] label Label of the data value (e.g., "reflectance").
     */
    bool doesHitDataExist(uint index, const char *label) const;

    //! Get the internal column index for a hit-data label.
    /**
     * Per-hit scalar data is stored column-wise (see \ref getHitDataColumn()). This returns the column
     * slot for a label, which is useful for repeated bulk access without re-resolving the label.
     * \param[in] label Label of the data value (e.g., "intensity").
     * \return Column index for the label, or -1 if the label has never been set on any hit.
     */
    int getHitDataColumnIndex(const char *label) const;

    //! Bulk-read a per-hit scalar field across all hits into a contiguous array.
    /**
     * This is the fast path for extracting a whole scalar field from a large cloud: it is a single
     * cache-linear pass over the field's storage column, equivalent in cost to \ref getHitXYZ over all
     * hits, rather than N separate \ref getHitData lookups. The output has one entry per hit, in hit-index
     * order; hits that have no value for the label receive `absent_value`.
     * \param[in] label Label of the data value (e.g., "intensity").
     * \param[out] data Filled with one value per hit (resized to \ref getHitCount()).
     * \param[in] absent_value Value written for hits that lack the label (default -9999, matching the
     *            sentinel used by ASCII export).
     */
    void getHitDataColumn(const char *label, std::vector<double> &data, double absent_value = -9999) const;

    //! Bulk-read a per-hit scalar field into a float array (see the double overload)
    /** Reads a FLOAT32 column without widening it to 8 bytes per hit; a FLOAT64 or INT32 column is
        converted element-wise. Virtualized misses are included, as in the double overload.
     * \param[in] label Label of the data value.
     * \param[out] data Filled with one value per hit (resized to \ref getHitCount()).
     * \param[in] absent_value Value written for hits that lack the label.
     */
    void getHitDataColumn(const char *label, std::vector<float> &data, float absent_value = -9999.f) const;

    //! Bulk-read a per-hit scalar field into a 32-bit integer array (see the double overload)
    /** Reads an INT32 column without widening it. A value that is not an integer in the 32-bit range (a
        fractional value, a NaN, or a timestamp, say) raises an error naming the label: read such a label
        into the double overload.
     * \param[in] label Label of the data value.
     * \param[out] data Filled with one value per hit (resized to \ref getHitCount()).
     * \param[in] absent_value Value written for hits that lack the label.
     */
    void getHitDataColumn(const char *label, std::vector<int32_t> &data, int32_t absent_value = -9999) const;

    //! Create a per-hit scalar-data column with an explicit storage type
    /** Every label is stored in one contiguous column. A column created implicitly (by the first
        \ref addHitPoint, \ref setHitData, \ref addHitPoints, file load or synthetic scan that carries the
        label) starts with a type chosen from the label's name -- 32-bit integers for the standard count and
        index labels (target_index, target_count, is_miss, nRaysHit, channel, gapfillMisses_code, row,
        column), 32-bit floats for the standard measurement labels (intensity, distance, deviation,
        echo_width, reflectance, reflectivity_lidar), 64-bit doubles for timestamp, pulse_id, origin_x/y/z
        and every label the plug-in does not recognize -- and widens itself to a double column the first
        time it is given a value it does not hold exactly, so every value reads back as it was stored.

        Call this before adding data to fix the type instead. An explicit INT32 column rejects a value
        that is not a 32-bit integer with an error naming the label; an explicit FLOAT32 column stores
        values at float precision. Neither is ever widened.
     * \param[in] label Label of the data value.
     * \param[in] type Storage type for the column.
     * \note Throws if the column already exists with a different type, unless \p type is FLOAT64 and the
     *       existing column was typed implicitly (it is then widened).
     */
    void createHitDataColumn(const char *label, HitDataType type);

    //! Storage type of an existing per-hit scalar-data column (see \ref createHitDataColumn)
    /**
     * \param[in] label Label of the data value.
     * \return The column's current storage type (an implicitly typed column may since have widened to FLOAT64).
     * \note Throws if no column exists for the label (see \ref getHitDataColumnIndex()).
     */
    [[nodiscard]] HitDataType getHitDataType(const char *label) const;

    //! Remove a per-hit scalar-data column from every hit in the cloud
    /** Use this to discard hit data that is wrong and that later processing would otherwise trust -- for example
        timestamps rounded more coarsely than the scanner fires, which can then no longer group returns into pulses, or a
        target_index rewritten on export. Every other column keeps its values.

        Misses synthesized by \ref gapfillMisses() report some labels themselves. Removing "timestamp" or
        "gapfillMisses_code" also removes it from those misses. The labels they need to exist ("is_miss", "row",
        "column", "nRaysHit", and "origin_x"/"origin_y"/"origin_z" on a moving scan) cannot be removed while any scan
        has synthesized misses.
     * \param[in] label Label of the data value.
     * \note Throws if no column exists for the label.
     */
    void deleteHitData(const char *label);

    //! Distance (m) at which a "miss" point is placed along its beam direction.
    /** A fired pulse that returns nothing (transmitted to the sky) is represented as a
     * point at this distance from the scan origin along the beam. The value is far beyond
     * any real target so misses are unambiguously classified as transmitted beams in the
     * leaf-area inversion. Shared by \ref gapfillMisses(), \ref syntheticScan(), and the
     * miss classification (see \ref isHitMiss()). This is the distance at which the miss
     * POINT is positioned in the cloud; it is distinct from \ref LIDAR_RAYTRACE_MISS_T,
     * the ray-tracer's internal no-hit parameter. */
    static constexpr float LIDAR_MISS_DISTANCE = 20000.f;

    //! Ray-tracer "no hit" parameter (m): the maximum ray length passed to the backend.
    /** A traced ray that intersects nothing returns this value as its hit distance t. The
     * synthetic-scan miss detection compares the returned t against this sentinel to decide
     * whether a beam hit a primitive. This is an internal ray-tracing threshold and is NOT
     * the distance at which a miss point is placed in the cloud (that is
     * \ref LIDAR_MISS_DISTANCE). Used by \ref performUnifiedRayTracing() and
     * \ref syntheticScan(). */
    static constexpr float LIDAR_RAYTRACE_MISS_T = 1001.f;

    //! Determine whether a hit point is a "miss" (a fired pulse that returned nothing)
    /**
     * A miss represents a laser beam transmitted through the scene to the sky. Misses are
     * stored as points placed along the beam direction at \ref LIDAR_MISS_DISTANCE.
     * \param[in] index Hit point index
     * \return True if the hit is flagged as a miss (per-hit `is_miss` data == 1), or, for
     *         legacy data lacking the flag, if its range reaches \ref LIDAR_MISS_DISTANCE.
     */
    bool isHitMiss(uint index) const;

    //! Determine whether the point cloud contains any miss points
    /**
     * Leaf-area inversion (\ref calculateLeafArea()) requires misses to count the beams
     * transmitted through each voxel.
     * \return True if at least one hit is a miss (see \ref isHitMiss()).
     */
    bool hasMisses() const;

    //! Determine whether the point cloud contains multi-return data
    /**
     * Multi-return data is data in which a single laser pulse produced more than one recorded
     * return. This is a behavioral switch, not just a descriptive property: \ref triangulateHitPoints()
     * branches on it, triangulating first returns only (with an adaptive separation filter) for
     * multi-return data, and treating every return as an independent single return otherwise. The two
     * branches can differ substantially in reconstructed surface area, so a caller that assembles a
     * cloud itself (e.g. via \ref loadASCIIFile()) can use this to confirm which one will run.
     *
     * Multi-return data must also carry the `timestamp` and `target_index` hit-data fields, which
     * \ref triangulateHitPoints() needs to group returns into beams and to select first returns. If
     * `target_count > 1` is found but either field is absent, this function throws rather than
     * reporting an answer the rest of the pipeline cannot act on.
     *
     * \return True if any hit has a `target_count` value greater than 1, false otherwise.
     * \note Throws a runtime error if multi-return data is detected but the `timestamp` or
     *       `target_index` hit-data field is missing.
     */
    bool isMultiReturnData() const;

    //! Tally of returns inferred from `target_count` by the most recent \ref calculateLeafArea() call
    /** All zero before the first inversion and for a cloud whose pulses are complete. */
    CroppedReturnStats getCroppedReturnStats() const;

    //! Get color of hit point
    /**
     * \param[in] index Hit number
     */
    helios::RGBcolor getHitColor(uint index) const;

    //! Get the scan with which a hit is associated
    /**
     * \param[in] index Hit number
     */
    int getHitScanID(uint index) const;

    //! Get the index of the hit recorded at a scan-grid cell
    /**
     * The cell of a hit is its "row" and "column" hit data (carried by a scan loaded with those columns, and
     * recorded by \ref gapfillMisses(), whose synthesized misses carry it too). Returns the first stored hit of the
     * scan whose row/column name the cell, else the virtualized miss synthesized for it. Costs O(hits in the scan).
     * \param[in] scanID ID of scan.
     * \param[in] row Row in the 2D scan data table (elevation angle).
     * \param[in] column Column in the 2D scan data table (azimuthal angle).
     * \return Index of the hit, or -1 if no hit of the scan is recorded at that cell.
     * \note Throws if the scan, row or column is out of range, or if no hit of the scan carries row/column data
     *       (no cell of any hit is known, so an empty cell could not be told apart from an unknown one).
     */
    int getHitIndex(uint scanID, uint row, uint column) const;

    //! Get the grid cell in which the hit point resides
    /**
     * \param[in] index Hit number
     * \note If the point does not reside in any grid cells, this function returns -1.
     * \note Calling this function requires that the function calculateHitGridCell[*]() has been called previously.
     */
    int getHitGridCell(uint index) const;

    //! Set the grid cell in which the hit point resides
    /**
     * \param[in] index Hit number
     * \param[in] cell Cell number
     */
    void setHitGridCell(uint index, int cell);

    //! Apply a translation to all points in the point cloud
    /**
     * \param[in] shift Distance to translate in x-, y-, and z- direction
     */
    void coordinateShift(const helios::vec3 &shift);

    //! Apply a translation to all points in a given scan
    /**
     * \param[in] scanID ID of scan to be shifted
     * \param[in] shift Distance to translate in x-, y-, and z- direction
     */
    void coordinateShift(uint scanID, const helios::vec3 &shift);

    //! Rotate all points in the point cloud about the origin
    /**
     * \param[in] rotation Spherical rotation angle
     */
    void coordinateRotation(const helios::SphericalCoord &rotation);

    //! Rotate all points in the point cloud about the origin
    /**
     * \param[in] scanID ID of scan to be shifted
     * \param[in] rotation Spherical rotation angle
     */
    void coordinateRotation(uint scanID, const helios::SphericalCoord &rotation);

    //! Rotate all points in the point cloud about an arbitrary line
    /**
     * \param[in] rotation Rotation angle in radians
     * \param[in] line_base (x,y,z) coordinate of a point on the line about which points will be rotated
     * \param[in] line_direction Unit vector pointing in the direction of the line about which points will be rotated
     */
    void coordinateRotation(float rotation, const helios::vec3 &line_base, const helios::vec3 &line_direction);

    //! Get the number of triangles formed by the triangulation
    uint getTriangleCount() const;

    //! Number of candidate triangles the Delaunay pass produced in the most
    //! recent triangulateHitPoints() call, before edge-length/aspect/degenerate
    //! filtering. Zero if triangulation has not been run.
    std::size_t getTriangulationCandidateCount() const;

    //! Number of candidate triangles dropped because an edge exceeded Lmax in
    //! the most recent triangulateHitPoints() call.
    std::size_t getTriangulationDroppedByLmax() const;

    //! Number of candidate triangles dropped by the aspect-ratio test (and, for
    //! multi-return data, the adaptive separation-ratio test) in the most recent
    //! triangulateHitPoints() call. Triangles already dropped by Lmax are not
    //! double-counted here.
    std::size_t getTriangulationDroppedByAspect() const;

    //! Number of candidate triangles dropped because their computed area was
    //! degenerate (NaN) in the most recent triangulateHitPoints() call.
    std::size_t getTriangulationDroppedByDegenerate() const;

    //! Get hit point corresponding to first vertex of triangle
    /**
     * \param[in] index Triangulation index (0 thru Ntriangles-1)
     * \return Hit point index (0 thru Nhits-1)
     */
    Triangulation getTriangle(uint index) const;

    // ------- FILE I/O --------- //

    //! Read an XML file containing scan information
    /**
     * \param[in] filename Path to XML file
     */
    void loadXML(const char *filename);

    //! Read an XML file containing scan information
    /**
     * \param[in] filename Path to XML file
     * \param[in] load_grid_only if true only the voxel grid defined in the xml file will be loaded, the scans themselves will not be loaded.
     */
    void loadXML(const char *filename, bool load_grid_only);

    //! Load point cloud data from a tabular ASCII text file into an existing scan
    /**
     * \param[in] scanID  ID of the scan to which the point cloud data should be added.
     * \param[in]  ASCII_data_file  Metadata for point cloud data contained in the ASCII text file.
     * \return Number of points loaded from the file.
     */
    size_t loadASCIIFile(uint scanID, const std::string &ASCII_data_file);

    //! Export to file the normal vectors (nx,ny,nz) for all triangles formed
    /**
     * \param[in] filename Name of file
     */
    void exportTriangleNormals(const char *filename);

    //! Export to file the normal vectors (nx,ny,nz) for triangles formed within a single gridcell
    /**
     * \param[in] filename Name of file
     * \param[in] gridcell Index of gridcell to get triangles from
     */
    void exportTriangleNormals(const char *filename, int gridcell);

    //! Export to file the area of all triangles formed
    /**
     * \param[in] filename Name of file
     */
    void exportTriangleAreas(const char *filename);

    //! Export to file the area of all triangles formed within a single grid cell
    /**
     * \param[in] filename Name of file
     * \param[in] gridcell Index of gridcell to get triangles from
     */
    void exportTriangleAreas(const char *filename, int gridcell);

    //! Export to file discrete area-weighted inclination angle probability distribution based on the triangulation. Inclination angles are between 0 and 90 degrees. The probability distribution is normalized such that the sine-weighted integral over
    //! all angles is 1. The value of each bin is written as a column in the output file; lines correspond to each voxel grid cell.
    /**
     * \param[in] filename Name of file
     * \param[in] Nbins Number of bins to use for the histogram
     */
    void exportTriangleInclinationDistribution(const char *filename, uint Nbins);

    //! Export to file discrete azimuthal angle probability distribution based on the triangulation. Azimuthal angles are between 0 and 360 degrees. The probability distribution is normalized such that the integral over all angles is 1. The value of
    //! each bin is written as a column in the output file; lines correspond to each voxel grid cell.
    /**
     * \param[in] filename Name of file
     * \param[in] Nbins Number of bins to use for the histogram
     */
    void exportTriangleAzimuthDistribution(const char *filename, uint Nbins);

    //! Export to file the leaf area within each grid cell. Lines of the file correspond to each grid cell
    /**
     * \param[in] filename Name of file
     */
    void exportLeafAreas(const char *filename);

    //! Export to file the leaf area density within each grid cell. Lines of the file correspond to each grid cell
    /**
     * \param[in] filename Name of file
     */
    void exportLeafAreaDensities(const char *filename);

    //! Export to file the G(theta) value within each grid cell. Lines of the file correspond to each grid cell
    /**
     * \param[in] filename Name of file
     */
    void exportGtheta(const char *filename);

    //! Export to file the per-voxel leaf-area inversion sampling uncertainty. Lines of the file correspond to each grid cell
    /** Columns: cell_index leaf_area beam_count I_rdi LAD_std_error ci_valid. The standard error
        column reports the SAMPLING standard error of LAD [1/m] (sqrt of the per-voxel variance);
        undefined values are written as the sentinel -1. This is statistical sampling uncertainty
        conditional on the beams that entered each voxel and does NOT capture occlusion/coverage bias.
        \param[in] filename Name of file
     */
    void exportLeafAreaUncertainty(const char *filename);

    //! Export to file all points in the point cloud to an ASCII text file following the column format specified by the \<ASCII_format>\</ASCII_format> tag in the scan XML file
    /**
     * \param[in] filename Name of file
     * \param[in] write_header [optional] If true (default), a leading comment line beginning with '#' that lists the column field names is written at the top of each file. The loader ignores '#' comment lines, so headered files round-trip through
     * \ref loadXML().
     * \note If there are multiple scans in the point cloud, each scan will be exported to a different file with the scan ID appended to the filename. This is because different scans may have a different column format.
     * \note Every value is written with as many digits as it takes to read the same value back, so timestamps still tell the pulses of a scan apart when the file is loaded again.
     */
    void exportPointCloud(const char *filename, bool write_header = true);

    //! Export to file all points from a given scan to an ASCII text file following the column format specified by the \<ASCII_format>\</ASCII_format> tag in the scan XML file
    /**
     * \param[in] filename Name of file
     * \param[in] scanID Identifier of scan to be exported
     * \param[in] write_header [optional] If true (default), a leading comment line beginning with '#' that lists the column field names is written at the top of the file. The loader ignores '#' comment lines, so headered files round-trip through
     * \ref loadXML().
     * \note Every value is written with as many digits as it takes to read the same value back, so timestamps still tell the pulses of a scan apart when the file is loaded again.
     */
    void exportPointCloud(const char *filename, uint scanID, bool write_header = true);

    //! Export to file all points from a given scan to PTX file.
    /**
     * \param[in] filename Name of file
     * \param[in] scanID Identifier of scan to be exported
     */
    void exportPointCloudPTX(const char *filename, uint scanID);

    //! Export all scans in the point cloud to an XML metadata file plus one ASCII data file per scan
    /**
     * \param[in] filename Name of the XML metadata file to write (e.g. "output/scans.xml")
     * \note One ASCII point cloud data file is auto-generated per scan, named by stripping the extension of \p filename and appending "_\<scanID>.xyz". For example, passing "output/scans.xml" with three scans produces "output/scans_0.xyz",
     * "output/scans_1.xyz", and "output/scans_2.xyz" alongside the XML. The ASCII column format follows the per-scan \<ASCII_format>\</ASCII_format> tag, and the XML output can be re-loaded with \ref LiDARcloud::loadXML() when invoked from the same
     * working directory used at export time.
     */
    void exportScans(const char *filename);

    // ------- VISUALIZER --------- //

    //! Add all hit points to the visualizer plug-in, and color them by their r-g-b color
    /**
     * \param[in] visualizer Pointer to the Visualizer plugin object.
     * \param[in] pointsize Size of scan point in font points.
     */
    void addHitsToVisualizer(Visualizer *visualizer, uint pointsize) const;

    //! Add all hit points to the visualizer plug-in, and color them by a specified r-g-b color
    /**
     * \param[in] visualizer Pointer to the Visualizer plugin object.
     * \param[in] pointsize Size of scan point in font points.
     * \param[in] point_color r-g-b color of the hit points.
     */
    void addHitsToVisualizer(Visualizer *visualizer, uint pointsize, const helios::RGBcolor &point_color) const;

    //! Add all hit points to the visualizer plug-in, and color them by a hit scalar data value
    /**
     * \param[in] visualizer Pointer to the Visualizer plugin object.
     * \param[in] pointsize Size of scan point in font points.
     * \param[in] color_value Label for scalar hit data value to be used for coloring the points based on a pseudocolor mapping (e.g., "reflectance"). If the label does not exist, the function will print a warning and use the default color.
     */
    void addHitsToVisualizer(Visualizer *visualizer, uint pointsize, const char *color_value) const;

    //! Add all grid cells to the visualizer plug-in
    /**
     * \param[in] visualizer Pointer to the Visualizer plug-in object.
     */
    void addGridToVisualizer(Visualizer *visualizer) const;

    //! Add wire frame of the grid to the visualizer plug-in
    /**
     * \param[in] visualizer Pointer to the Visualizer plug-in object.
     * \param[in] linewidth_pixels Width of the wire frame lines in pixels (default = 1.0).
     */
    void addGridWireFrametoVisualizer(Visualizer *visualizer, float linewidth_pixels = 1.0f) const;

    //! Add a grid to point cloud instead of reading in from an xml file
    /**
     * \param[in] center center of the grid.
     * \param[in] size Size of the grid in each dimension.
     * \param[in] ndiv number of cells in the grid in each dimension.
     * \param[in] rotation horizontal rotation in degrees.
     */
    void addGrid(const helios::vec3 &center, const helios::vec3 &size, const helios::int3 &ndiv, float rotation);

    //! Add a grid to the point cloud with per-column vertical offsets (terrain following)
    /**
     * Identical to the four-argument overload, but each vertical column of voxels is shifted in z by a
     * per-column offset so the grid can follow a terrain surface (e.g. a DEM). Cell centers are stored
     * unrotated (rotation is applied downstream), so the offset is a pure vertical shift.
     * \param[in] center center of the grid.
     * \param[in] size Size of the grid in each dimension.
     * \param[in] ndiv number of cells in the grid in each dimension.
     * \param[in] rotation horizontal rotation in degrees.
     * \param[in] column_z_offsets per-(x,y)-column vertical offset, row-major as [j*ndiv.x + i], length ndiv.x*ndiv.y. Empty for no offset.
     */
    void addGrid(const helios::vec3 &center, const helios::vec3 &size, const helios::int3 &ndiv, float rotation, const std::vector<float> &column_z_offsets);

    //! Add all triangles to the visualizer plug-in, and color them by their r-g-b color
    /**
     * \param[in] visualizer Pointer to the Visualizer plug-in object.
     */
    void addTrianglesToVisualizer(Visualizer *visualizer) const;

    //! Add triangles within a given grid cell to the visualizer plug-in, and color them by their r-g-b color
    /**
     * \param[in] visualizer Pointer to the Visualizer plugin object.
     * \param[in] gridcell Index of grid cell.
     */
    void addTrianglesToVisualizer(Visualizer *visualizer, uint gridcell) const;

    //! Add reconstructed leaves (triangles or alpha masks) to the visualizer plug-in
    /**
     * \param[in] visualizer Pointer to the Visualizer plugin object.
     */
    void addLeafReconstructionToVisualizer(Visualizer *visualizer) const;

    //! Add trunk reconstruction to the visualizer plug-in.  Colors reconstructed triangles by hit point color.
    /**
     * \param[in] visualizer Pointer to the Visualizer plugin object.
     */
    void addTrunkReconstructionToVisualizer(Visualizer *visualizer) const;

    //! Add trunk reconstruction to the visualizer plug-in
    /**
     * \param[in] visualizer Pointer to the Visualizer plugin object.
     * \param[in] trunk_color r-g-b color of trunk.
     */
    void addTrunkReconstructionToVisualizer(Visualizer *visualizer, const helios::RGBcolor &trunk_color) const;

    //! Add reconstructed leaves (texture-masked patches) to the Context
    /**
     * \param[in] context Pointer to the Helios context
     * \note This function creates the following primitive data for each patch 1) "gridCell" which indicates the index of the gridcell that contains the patch, 2) "directFlag" which equals 1 if the leaf was part of the direct reconstruction, and 0 if
     * the leaf was backfilled.
     */
    std::vector<uint> addLeafReconstructionToContext(helios::Context *context) const;

    //! Add reconstructed leaves (texture-masked patches) to the Context with leaves divided into sub-patches (tiled)
    /**
     * \param[in] context Pointer to the Helios context
     * \param[in] subpatches Number of leaf sub-patches (tiles) in the x- and y- directions.
     * \note This function creates the following primitive data for each patch 1) "gridCell" which indicates the index of the gridcell that contains the patch, 2) "directFlag" which equals 1 if the leaf was part of the direct reconstruction, and 0 if
     * the leaf was backfilled.
     */
    std::vector<uint> addLeafReconstructionToContext(helios::Context *context, const helios::int2 &subpatches) const;

    //! Add triangle groups used in the direct reconstruction to the Context
    /**
     * \param[in] context Pointer to the Helios context.
     * \note This function creates primitive data called "leafGroup" which provides an identifier for each triangle based on the fill group it is in.
     */
    std::vector<uint> addReconstructedTriangleGroupsToContext(helios::Context *context) const;

    //! Add reconstructed trunk triangles to the Context
    /**
     * \param[in] context Pointer to the Helios context
     */
    std::vector<uint> addTrunkReconstructionToContext(helios::Context *context) const;

    //! Form an axis-aligned bounding box for all hit points in the point cloud
    /**
     * \note An error is raised if the point cloud has no hit points.
     * \param[out] boxmin Coordinates of the bounding box vertex in the (-x,-y,-z) direction.
     * \param[out] boxmax Coordinates of the bounding box vertex in the (+x,+y,+z) direction.
     */
    void getHitBoundingBox(helios::vec3 &boxmin, helios::vec3 &boxmax) const;

    //! Form an axis-aligned bounding box for all grid cells in the point cloud
    /**
     * \note An error is raised if the point cloud has no grid cells.
     * \param[out] boxmin Coordinates of the bounding box vertex in the (-x,-y,-z) direction.
     * \param[out] boxmax Coordinates of the bounding box vertex in the (+x,+y,+z) direction.
     */
    void getGridBoundingBox(helios::vec3 &boxmin, helios::vec3 &boxmax) const;

    // --------- POINT FILTERING ----------- //

    //! Filter scan by imposing a maximum distance from the scanner
    /**
     * \param[in] maxdistance Maximum hit point distance from scanner
     */
    void distanceFilter(float maxdistance);

    //! overloaded version of xyzFilter that defaults to deleting points outside the provided bounding box
    /**
     * \param[in] xmin minimum x coordinate of bounding box
     * \param[in] xmax maximum x coordinate of bounding box
     * \param[in] ymin minimum y coordinate of bounding box
     * \param[in] ymax maximum y coordinate of bounding box
     * \param[in] zmin minimum z coordinate of bounding box
     * \param[in] zmax maximum z coordinate of bounding box
     * \note points outside the provided bounding box are deleted by default
     */
    void xyzFilter(float xmin, float xmax, float ymin, float ymax, float zmin, float zmax);

    //! Filter scan with a bounding box
    /**
     * \param[in] xmin minimum x coordinate of bounding box
     * \param[in] xmax maximum x coordinate of bounding box
     * \param[in] ymin minimum y coordinate of bounding box
     * \param[in] ymax maximum y coordinate of bounding box
     * \param[in] zmin minimum z coordinate of bounding box
     * \param[in] zmax maximum z coordinate of bounding box
     * \param[in] deleteOutside if true, deletes points outside the bounding box, if false deletes points inside the bounding box
     * \note points outside the provided bounding box are deleted
     */
    void xyzFilter(float xmin, float xmax, float ymin, float ymax, float zmin, float zmax, bool deleteOutside);


    //! Filter scan by imposing a minimum reflectance value
    /**
     * \param[in] minreflectance Miniimum hit point reflectance value
     * \note If "reflectance" data was not provided for a hit point when calling \ref LiDARcloud::addHitPoint(), the point will not be filtered.
     */
    void reflectanceFilter(float minreflectance);

    //! Filter hit points based on a scalar field given by a column in the ASCII data
    /**
     * \param[in] scalar_field Name of a scalar field defined in the ASCII point cloud data (e.g., "reflectance")
     * \param[in] threshold Value for filter threshold
     * \param[in] comparator Points will be filtered if "scalar (comparator) threshold", where (comparator) is one of ">", "<", or "="
     * \note As an example, imagine we wanted to remove all hit points where the reflectance is less than -10. In this case we would call scalarFilter( "reflectance", -10, "<" );
     */
    void scalarFilter(const char *scalar_field, float threshold, const char *comparator);

    //! Filter multi-return data according to the maximum scalar value along each pulse. Any scalar value can be used, provided it is a field in the hit point data file. The resulting point cloud will have only one hit point per laser pulse.
    /**
     * \param[in] scalar Name of hit point scalar data in the hit data file.
     * \note This function is only applicable for multi-return data and requires that the scalar field "timestamp" is provided in the ASCII hit point data file.
     */
    void maxPulseFilter(const char *scalar);

    //! Filter multi-return data according to the minimum scalar value along each pulse. Any scalar value can be used, provided it is a field in the hit point data file. The resulting point cloud will have only one hit point per laser pulse.
    /**
     * \param[in] scalar Name of hit point scalar data in the ASCII hit data file.
     * \note This function is only applicable for multi-return data and requires that the scalar field "timestamp" is provided in the hit point data file.
     */
    void minPulseFilter(const char *scalar);

    //! Filter multi-return data to include only the first hit per laser pulse. The resulting point cloud will have only one hit point per laser pulse (first hits).
    /**
     * \note This function is only applicable for multi-return data and requires that the scalar field "target_index" is provided in the hit point data file. The "target_index" values can start at 0 or 1 for first hits as long as it is consistent
     * throughout the point cloud.
     */
    void firstHitFilter();

    //! Filter multi-return data to include only the last hit per laser pulse. The resulting point cloud will have only one hit point per laser pulse (last hits).
    /**
     * \note This function is only applicable for multi-return data and requires that the scalar fields "target_index" and "target_count" are provided in the hit point data file. The "target_index" values can start at 0 or 1 for first hits as long
     * as it is consistent throughout the point cloud.
     */
    void lastHitFilter();

    // ------- TRIANGULATION --------- //

    //! Perform triangulation on all hit points in point cloud
    /**
     * \param[in] Lmax Maximum allowable length of triangle sides.
     * \param[in] max_aspect_ratio Maximum allowable aspect ratio of triangles.
     * \note A return inside the grid that lies at its scan's origin, or whose position is not a number, has no direction from the scanner and raises an error, as does a scan whose Delaunay tessellation fails. A scan with fewer than three
     * returns inside the grid contributes no triangles.
     * \note This call honors the cancellation flag registered via \ref setCancelFlag(): if the flag becomes non-zero (set from another thread) the triangulation aborts, discards any partial mesh, and returns an empty triangulation
     * (\ref getTriangleCount() == 0) rather than running to completion. The point cloud is then not triangulated: a leaf-area inversion that takes G(theta) from the
     * triangulation raises an error until a triangulation has run to completion.
     */
    void triangulateHitPoints(float Lmax, float max_aspect_ratio);

    //! Perform triangulation on hit points in point cloud that meet some filtering criteria based on scalar data
    /**
     * \param[in] Lmax Maximum allowable length of triangle sides.
     * \param[in] max_aspect_ratio Maximum allowable aspect ratio of triangles.
     * \param[in] scalar_field Name of a scalar field defined in the ASCII point cloud data (e.g., "deviation")
     * \param[in] threshold Value for filter threshold
     * \param[in] comparator Points will not be used in triangulation if "scalar (comparator) threshold", where (comparator) is one of ">", "<", or "=". Any other comparator raises an error.
     * \note As an example, imagine we wanted to remove all hit points where the deviation is greater than 15 for the purposes of the triangulation. In this case we would call triangulateHitPoints(Lmax, max_aspect_ratio, "deviation", 15, ">" );
     * \note This call honors the cancellation flag registered via \ref setCancelFlag(): if the flag becomes non-zero (set from another thread) the triangulation aborts, discards any partial mesh, and returns an empty triangulation
     * (\ref getTriangleCount() == 0) rather than running to completion. The point cloud is then not triangulated: a leaf-area inversion that takes G(theta) from the
     * triangulation raises an error until a triangulation has run to completion.
     */
    void triangulateHitPoints(float Lmax, float max_aspect_ratio, const char *scalar_field, float threshold, const char *comparator);

    //! Stream each scan's triangles to a callback instead of retaining the mesh in memory
    /** A 30-million-return scan triangulates to tens of millions of triangles, each 72 bytes, which the cloud
        would otherwise hold until it is destroyed. With a sink set, \ref triangulateHitPoints() calls it once
        per scan with that scan's finished triangles (after every filter, in the order they would have been
        stored) and then releases them, keeping only the per-voxel leaf-angle sums the leaf-area inversion needs,
        so \ref calculateLeafArea() still works and gives the same result. Retained memory is then one scan's
        triangles at a time. The per-scan tessellation itself still needs working memory proportional to the
        scan's returns; the sink bounds what is kept, not that transient.

        While a run's triangles have been streamed, \ref getTriangleCount() reports zero and the consumers of
        the mesh -- \ref getTriangle(), \ref addTrianglesToContext(), the exportTriangle*() functions and the
        leaf reconstruction -- throw rather than silently operate on an empty mesh.
     * \param[in] sink Callback receiving (scanID, triangles) once per scan; pass an empty std::function to clear it
     */
    void setTriangulationSink(std::function<void(uint scanID, const std::vector<Triangulation> &triangles)> sink);

    //! Triangulate scans whose returns are read through callbacks instead of being stored in the point cloud
    /** Gives each voxel the leaf-angle sums \ref triangulateHitPoints() gives it, from which
        \ref beginLeafArea() and \ref calculateLeafArea() get G(theta), without a single hit point being stored.
        Each scan's returns are read from its \ref ScanReturnSource in blocks, and only what the triangulation needs
        of the returns inside the grid is kept while that scan is triangulated (see
        \ref estimateTriangulationMemory()). The mesh is not retained: set a callback with
        \ref setTriangulationSink() to receive each scan's triangles.

        The result is that of \ref triangulateHitPoints() on a point cloud that stores every return of every scan
        in the order its source supplies them: the same triangles, kept by the same filters, and the same sums to
        the last bit. In particular the decisions that depend on a whole scan or on every scan are made from all of
        their returns, inside the grid or not: whether the data is multi-return (any \c target_count above 1),
        whether a scan numbers a pulse's returns from 0 or 1, and the multi-return separation threshold.

        A source supplies each return's position and, for multi-return data, its \c "target_index",
        \c "target_count" and \c "timestamp"; \c "is_miss" if the source includes misses. Each source is read up
        to three times (once to make the decisions above, once more for multi-return data, and once to build the
        mesh), always with positions. Every scan is triangulated in one call because the multi-return decisions are
        shared between scans.

        An error is raised, and the previous triangulation left as it was, if the point cloud has hit points
        stored, has no grid, or has a moving-platform scan; if a source lists \c "origin_x", \c "origin_y" or
        \c "origin_z"; or if a scan's triangulation would need more memory than
        \ref setMaxTriangulationMemory() allows.
     * \param[in] sources One source per scan, in scan order. A scan with no returns takes a source whose \c count is 0.
     * \param[in] Lmax Maximum allowable length of triangle sides.
     * \param[in] max_aspect_ratio Maximum allowable aspect ratio of triangles.
     * \note This call honors the cancellation flag registered via \ref setCancelFlag(), as \ref triangulateHitPoints() does: a cancelled run returns with no triangulation.
     * \note With a sink set, each triangle's \c ID0, \c ID1 and \c ID2 are the positions of its vertices in the scan's source.
     */
    void triangulateHitPointsStreamed(const std::vector<ScanReturnSource> &sources, float Lmax, float max_aspect_ratio);

    //! Triangulate scans read through callbacks, leaving out returns by a comparison on scalar data
    /** The form of \ref triangulateHitPointsStreamed() that corresponds to the filtered overload of
        \ref triangulateHitPoints(): a return is not triangulated if "scalar (comparator) threshold". The source
        supplies the scalar as one of its labels; a return whose value is NaN is kept, as is every return when the
        source does not list the label.
     * \param[in] sources One source per scan, in scan order. A scan with no returns takes a source whose \c count is 0.
     * \param[in] Lmax Maximum allowable length of triangle sides.
     * \param[in] max_aspect_ratio Maximum allowable aspect ratio of triangles.
     * \param[in] scalar_field Label of the scalar the sources supply (e.g., "deviation")
     * \param[in] threshold Value for filter threshold
     * \param[in] comparator One of ">", "<", or "="; any other raises an error
     */
    void triangulateHitPointsStreamed(const std::vector<ScanReturnSource> &sources, float Lmax, float max_aspect_ratio, const char *scalar_field, float threshold, const char *comparator);

    //! Estimate the memory triangulating one scan needs, in bytes
    /** The Delaunay tessellation of a scan needs all of the scan's triangulated returns at once, and its working
        memory is several times what the returns themselves occupy. This is the peak for a scan of \p point_count
        triangulated returns, on top of the hit points the cloud stores (see \ref estimateHitPointMemory()). The
        triangulated returns are those inside the grid: the first return of each pulse for multi-return data, or the
        returns a scalar-field filter keeps.
     * \param[in] point_count Number of returns of the scan that are triangulated.
     * \param[in] triangles_held True if the scan's triangles are held while it is triangulated, which
     *            \ref triangulateHitPoints() always does and \ref triangulateHitPointsStreamed() does only when a
     *            sink is set (see \ref setTriangulationSink()).
     * \return Approximate bytes
     */
    [[nodiscard]] size_t estimateTriangulationMemory(size_t point_count, bool triangles_held) const;

    //! Limit the memory a triangulation may need before it is refused with an error
    /** Before triangulating, \ref triangulateHitPoints() and \ref triangulateHitPointsStreamed() add up what each
        scan will need -- the stored hit points, the triangles retained from earlier scans, and the scan's own
        tessellation (\ref estimateTriangulationMemory()) -- and raise an error naming the scan and the amounts if
        that exceeds this limit, leaving the triangulation the point cloud already held as it was. Without the check a triangulation too large
        for the machine does not fail cleanly: the allocation succeeds and the process is later swapped out or
        killed.

        The default is four fifths of the machine's physical memory. The check is a prediction from the number of
        returns; it does not see what other processes are using, nor a memory limit placed on the process (a
        container's, for example), which is lower than the machine's memory and should be set here by hand.
     * \param[in] max_bytes Limit in bytes, or 0 to disable the check
     */
    void setMaxTriangulationMemory(size_t max_bytes);

    //! Current limit on the memory a triangulation may need (see \ref setMaxTriangulationMemory()); 0 if there is none
    /** 0 is also the default on a machine whose operating system does not report its physical memory. */
    [[nodiscard]] size_t getMaxTriangulationMemory() const;

    //! Replace the internal triangulation with an externally-supplied world-space mesh
    /**
     * Bypasses the internal Constrained-Delaunay triangulation so a mesh produced elsewhere
     * (e.g. a re-used Helios triangulation, or a per-scan open3d Ball-Pivot mesh) can drive
     * leaf-area inversion. Leaf-area inversion only consumes triangulation through the per-voxel
     * G(theta) leaf-angle term (see \ref calculateLeafArea()), which needs each triangle's three
     * vertices, its source scan (to recover the ray zenith from \ref getScanOrigin()), and the
     * grid cell its centroid falls in -- nothing about the triangulation topology. This method
     * supplies exactly that, then sets the triangulation-computed flag so \ref calculateLeafArea()
     * runs unchanged.
     *
     * A grid must already be defined (see \ref addGrid()). Each triangle's grid cell is determined
     * by centroid containment; triangles whose centroid lies outside every cell are kept but
     * contribute to no cell (same as the internal path). Degenerate (zero/NaN-area) triangles are
     * dropped. Any previously-computed triangulation is discarded.
     *
     * \param[in] triangle_vertices Flat list of triangle vertices in world coordinates, three
     *            consecutive entries (v0, v1, v2) per triangle. Size must be a multiple of 3.
     * \param[in] scanIDs Source scan index for each triangle (size = triangle_vertices.size()/3).
     *            Used to recover the ray direction for G(theta); every entry must be a valid scan
     *            index in [0, getScanCount()). Per-scan provenance is required -- a merged mesh
     *            with no scan association is not a valid input for leaf-area inversion.
     */
    void setExternalTriangulation(const std::vector<helios::vec3> &triangle_vertices, const std::vector<int> &scanIDs);


    //! Add triangle geometry to Helios context
    /**
     * \param[in] context Pointer to Helios context
     */
    void addTrianglesToContext(helios::Context *context) const;

    // -------- GRID ----------- //

    //! Get the number of cells in the grid
    uint getGridCellCount() const;

    //! Lattice index of a grid cell along x, y and z
    /** For a grid built by \ref addGrid() this is the cell's position in the ndiv.x by ndiv.y by ndiv.z lattice;
        cells are stored in the order k*ny*nx + j*nx + i. It is the coordinate the block overloads of
        \ref calculateLeafArea() take.
     * \param[in] index Index of a grid cell
     * \return (i, j, k) of the cell
     */
    [[nodiscard]] helios::int3 getCellGlobalIJK(uint index) const;

    //! Number of lattice cells along x, y and z of the grid (the ndiv passed to \ref addGrid())
    /**
     * \return (nx, ny, nz); throws if the grid is empty or its cells do not form a regular lattice
     */
    [[nodiscard]] helios::int3 getGridGlobalCount() const;

    //! Add a cell to the grid
    /**
     * \param[in] center (x,y,z) coordinate of grid center.
     * \param[in] size size of the grid cell in the x,y,z directions.
     * \param[in] rotation rotation angle (in radians) of the grid cell about the z-axis.
     */
    void addGridCell(const helios::vec3 &center, const helios::vec3 &size, float rotation);

    //! Add a cell to the grid, where the cell is part of a larger global rectangular grid
    /**
     * \param[in] center (x,y,z) coordinate of grid center
     * \param[in] global_anchor (x,y,z) coordinate of grid global anchor, i.e., this is the 'center' coordinate entered in the xml file.  If grid Nx=Ny=Nz=1, global_anchor=center
     * \param[in] size size of the grid cell in the x,y,z directions
     * \param[in] global_size size of the global grid in the x,y,z directions
     * \param[in] rotation rotation angle (in radians) of the grid cell about the z-axis
     * \param[in] global_ijk index within the global grid in the x,y,z directions
     * \param[in] global_count total number of cells in global grid in the x,y,z directions
     */
    void addGridCell(const helios::vec3 &center, const helios::vec3 &global_anchor, const helios::vec3 &size, const helios::vec3 &global_size, float rotation, const helios::int3 &global_ijk, const helios::int3 &global_count);

    //! Get the (x,y,z) coordinate of a grid cell center by its index
    /**
     * Returns the TRUE world-space center of the cell. For a grid created with a non-zero azimuthal
     * rotation (see \ref addGrid()), this is the lattice center rotated about the grid anchor (about
     * +z), i.e. it lies in the same rotated world frame as the hit points, scan origins, and grid
     * bounding box. For an un-rotated grid it is simply the lattice center.
     * \param[in] index Index of a grid cell.  Note: the index of a grid cell is given by the order in which it was added to the grid. E.g., the first cell's index is 0, and the last cell's index is Ncells-1.
     */
    helios::vec3 getCellCenter(uint index) const;

    //! Get the (x,y,z) coordinate of a grid global anchor by its index
    /**
     * \param[in] index Index of a grid cell.  Note: the index of a grid cell is given by the order in which it was added to the grid. E.g., the first cell's index is 0, and the last cell's index is Ncells-1.
     */
    helios::vec3 getCellGlobalAnchor(uint index) const;

    //! Get the size of a grid cell by its index
    /**
     * \param[in] index Index of a grid cell.  Note: the index of a grid cell is given by the order in which it was added to the grid. E.g., the first cell's index is 0, an
  d the last cell's index is Ncells-1.
     */
    helios::vec3 getCellSize(uint index) const;

    //! Get the rotation angle of a grid cell about the z-axis by its index
    /**
     * \param[in] index Index of a grid cell.  Note: the index of a grid cell is given by the order in which it was added to the grid. E.g., the first cell's index is 0, and the last cell's index is Ncells-1.
     * \return Rotation angle of the cell about the z-axis, in degrees (matching the units expected by \ref addGrid()).
     */
    float getCellRotation(uint index) const;

    // ------- SYNTHETIC SCAN ------ //

    //! Run a single-return synthetic LiDAR scan based on scan parameters given in an XML file, returning one laser hit per pulse
    /**
     * \param[in] context Pointer to the Helios context
     * \note This overload does NOT record miss points (transmitted beams). The resulting cloud cannot be used with calculateLeafArea(), which requires misses. To record misses, use the overload with the record_misses argument: syntheticScan(context,
     * scan_grid_only, record_misses).
     * \note Any non-standard label listed in the scan column format is used to label each hit point with that scalar data field of the intersected primitive. The value is taken from the primitive's own primitive data when present, otherwise from
     * the object data of the primitive's parent compound object (per-primitive data takes precedence). See \ref LiDARsynthetic.
     */
    void syntheticScan(helios::Context *context);

    //! Run a single-return synthetic LiDAR scan based on scan parameters given in an XML file, returning one laser hit per pulse
    /**
     * \param[in] context Pointer to the Helios context
     * \param[in] append If true, new hit points are appended to existing data. If false, existing hit points are cleared before adding new ones.
     */
    void syntheticScan(helios::Context *context, bool append);

    //! Run a single-return synthetic LiDAR scan based on scan parameters given in an XML file, returning one laser hit per pulse
    /**
     * \param[in] context Pointer to the Helios context.
     * \param[in] scan_grid_only If true, only record hit points for rays that intersect the voxel grid.
     * \param[in] record_misses If true, "miss" points (i.e., beam did not hit any primitives) are recorded in the scan.
     * \note Calling syntheticScan() with scan_grid_only=true can save substantial memory for contexts with large domains.
     */
    void syntheticScan(helios::Context *context, bool scan_grid_only, bool record_misses);

    //! Run a single-return synthetic LiDAR scan based on scan parameters given in an XML file, returning one laser hit per pulse
    /**
     * \param[in] context Pointer to the Helios context.
     * \param[in] scan_grid_only If true, only record hit points for rays that intersect the voxel grid.
     * \param[in] record_misses If true, "miss" points (i.e., beam did not hit any primitives) are recorded in the scan.
     * \param[in] append If true, new hit points are appended to existing data. If false, existing hit points are cleared before adding new ones.
     * \note Calling syntheticScan() with scan_grid_only=true can save substantial memory for contexts with large domains.
     */
    void syntheticScan(helios::Context *context, bool scan_grid_only, bool record_misses, bool append);

    //! Run a multi-return synthetic LiDAR scan based on scan parameters given in an XML file, returning multiple laser hits per pulse
    /**
     * \param[in] context Pointer to the Helios context.
     * \param[in] rays_per_pulse Number of ray launches per laser pulse direction.
     * \param[in] pulse_distance_threshold Threshold distance for determining laser hit locations. Hits within pulse_distance_threshold of each other will be grouped into a single hit.
     * \note Calling syntheticScan() with rays_per_pulse=1 will effectively run a single-return synthetic scan.
     * \note This overload does NOT record miss points (transmitted beams). The resulting cloud cannot be used with calculateLeafArea(), which requires misses. To record misses, use the overload with the record_misses argument: syntheticScan(context,
     * rays_per_pulse, pulse_distance_threshold, scan_grid_only, record_misses).
     */
    void syntheticScan(helios::Context *context, int rays_per_pulse, float pulse_distance_threshold);

    //! Run a multi-return synthetic LiDAR scan based on scan parameters given in an XML file, returning multiple laser hits per pulse
    /**
     * \param[in] context Pointer to the Helios context.
     * \param[in] rays_per_pulse Number of ray launches per laser pulse direction.
     * \param[in] pulse_distance_threshold Threshold distance for determining laser hit locations. Hits within pulse_distance_threshold of each other will be grouped into a single hit.
     * \param[in] append If true, new hit points are appended to existing data. If false, existing hit points are cleared before adding new ones.
     * \note Calling syntheticScan() with rays_per_pulse=1 will effectively run a single-return synthetic scan.
     */
    void syntheticScan(helios::Context *context, int rays_per_pulse, float pulse_distance_threshold, bool append);

    //! Run a multi-return synthetic LiDAR scan based on scan parameters given in an XML file, returning multiple laser hits per pulse
    /**
     * \param[in] context Pointer to the Helios context.
     * \param[in] rays_per_pulse Number of ray launches per laser pulse direction.
     * \param[in] pulse_distance_threshold Threshold distance for determining laser hit locations. Hits within pulse_distance_threshold of each other will be grouped into a single hit.
     * \param[in] scan_grid_only If true, only considers context geometry within the scan grid. scan_grid_only=true can save substantial memory for contexts with large domains.
     * \param[in] record_misses If true, "miss" points (i.e., beam did not hit any primitives) are recorded in the scan.
     * \note Calling syntheticScan() with rays_per_pulse=1 will effectively run a single-return synthetic scan.
     */
    void syntheticScan(helios::Context *context, int rays_per_pulse, float pulse_distance_threshold, bool scan_grid_only, bool record_misses);

    //! Run a multi-return synthetic LiDAR scan based on scan parameters given in an XML file, returning multiple laser hits per pulse
    /**
     * \param[in] context Pointer to the Helios context.
     * \param[in] rays_per_pulse Number of ray launches per laser pulse direction.
     * \param[in] pulse_distance_threshold Threshold distance for determining laser hit locations. Hits within pulse_distance_threshold of each other will be grouped into a single hit.
     * \param[in] scan_grid_only If true, only considers context geometry within the scan grid. scan_grid_only=true can save substantial memory for contexts with large domains.
     * \param[in] record_misses If true, "miss" points (i.e., beam did not hit any primitives) are recorded in the scan.
     * \param[in] append If true, new hit points are appended to existing data. If false, existing hit points are cleared before adding new ones.
     * \note Calling syntheticScan() with rays_per_pulse=1 will effectively run a single-return synthetic scan.
     */
    void syntheticScan(helios::Context *context, int rays_per_pulse, float pulse_distance_threshold, bool scan_grid_only, bool record_misses, bool append);

    //! Run a synthetic LiDAR scan with an explicit return-reporting mode (analytic-waveform processing)
    /**
     * Fires \p rays_per_pulse sub-rays per pulse and forms an analytic (sum-of-Gaussians) waveform whose detected returns are
     * reported according to \p return_mode. With \ref RETURN_MODE_MULTI all detected returns are reported; with
     * \ref RETURN_MODE_SINGLE up to the scan's \ref getScanMaxReturns returns per pulse are reported (see
     * \ref setScanSingleReturnSelection), and (in single-return mode, maxReturns=1) two surfaces within the pulse
     * range-resolution blend into one return at an intermediate range (a "ghost"/"mixed pixel" point). The range-resolution
     * used to merge returns is the scan's \ref getScanPulseWidth when set, otherwise \p pulse_distance_threshold; the noise
     * floor is the scan's \ref getScanDetectionThreshold. This overrides each scan's stored \ref getScanReturnMode for this
     * call only (the stored value is restored afterward); the per-scan \ref getScanMaxReturns and selection policy still apply.
     * \param[in] context Pointer to the Helios context.
     * \param[in] rays_per_pulse Number of ray launches per laser pulse direction. A value of 1 produces an idealized exact-intersection scan regardless of \p return_mode.
     * \param[in] pulse_distance_threshold Range-resolution distance used to merge sub-ray hits into returns when the scan's pulse width is 0. Hits within this distance merge into one return.
     * \param[in] return_mode \ref RETURN_MODE_MULTI to report all detected returns, or \ref RETURN_MODE_SINGLE for one return per pulse.
     * \param[in] scan_grid_only If true, only considers context geometry within the scan grid. [optional]
     * \param[in] record_misses If true, "miss" points (beam did not hit any primitives) are recorded in the scan. [optional]
     * \param[in] append If true, new hit points are appended to existing data; if false, existing hit points are cleared first. [optional]
     */
    void syntheticScan(helios::Context *context, int rays_per_pulse, float pulse_distance_threshold, ReturnMode return_mode, bool scan_grid_only = false, bool record_misses = false, bool append = true);

    //! Set the soft memory budget (in bytes) for the transient ray-tracing buffers used during \ref syntheticScan.
    /**
     * \ref syntheticScan fans each laser pulse out into rays_per_pulse sub-rays; for a large multi-return scan the
     * total number of simultaneously-traced sub-rays (beams x rays_per_pulse) can demand tens of gigabytes if traced in
     * one batch. To bound this, the per-scan beam fan-out is processed in chunks sized so that the live trace buffers stay
     * near this budget, independent of the scan resolution. Larger rays_per_pulse automatically yields fewer beams per
     * chunk. The budget bounds only the transient scratch buffers, not the output point cloud (which grows with the number
     * of recorded returns). A very small budget is clamped up internally so each chunk still contains at least one beam and
     * stays large enough for efficient batched ray tracing.
     *
     * If never called, the budget is automatic and path-dependent: 8 GiB on a
     * GPU build and 4 GiB otherwise. Call this to override that with a fixed cap
     * (typically to lower peak memory on a constrained host).
     * \param[in] bytes Soft cap in bytes on the live ray-tracing scratch buffers. Must be > 0.
     */
    void setSyntheticScanMemoryBudget(size_t bytes);

    //! Hand each traced chunk of a synthetic scan to a callback as soon as it is stored
    /** \ref syntheticScan() traces a scan in chunks whose size is bounded by \ref setSyntheticScanMemoryBudget();
        without a sink every chunk's returns accumulate in the cloud until the scan finishes, so a 100-million-pulse
        scan holds every return before the caller can read any. With a sink set, the callback is invoked after each
        chunk's returns have landed in the cloud, with the index of the first new hit and the number of new hits.
        Inside the callback the caller can read them (through the column readers, for example), write them out,
        and then release them with \ref deleteHitPoints() -- the new hits are always the tail of the
        cloud, so that erase is cheap and the cloud never holds more than one chunk.
     * \param[in] sink Callback receiving (first, count) after each chunk; pass an empty std::function to clear it
     */
    void setSyntheticScanHitSink(std::function<void(size_t first, size_t count)> sink);

    //! Get the soft memory budget (in bytes) for the transient ray-tracing buffers used during \ref syntheticScan.
    /**
     * \return The explicitly configured budget in bytes, or 0 if using the automatic path-dependent default (8 GiB on a
     * GPU build, 4 GiB otherwise; see \ref setSyntheticScanMemoryBudget).
     */
    [[nodiscard]] size_t getSyntheticScanMemoryBudget() const;

    //! Calculate the surface area of all primitives in the context
    /**
     * \param[in] context Pointer to the Helios context
     */
    std::vector<float> calculateSyntheticLeafArea(helios::Context *context);

    //! Calculate the G(theta) of all primitives in the context
    /**
     * \param[in] context Pointer to the Helios context
     */
    std::vector<float> calculateSyntheticGtheta(helios::Context *context);

    // -------- LEAF AREA -------- //

    //! Set the leaf area of a grid cell in m^2
    /**
     * \param[in] area Leaf area in cell in m^2.
     * \param[in] index Index of a grid cell.  Note: the index of a grid cell is given by the order in which it was added to the grid. E.g., the first cell's index is 0, and the last cell's index is Ncells-1.
     */
    void setCellLeafArea(float area, uint index);

    //! Get the leaf area of a grid cell in m^2
    /**
     * \param[in] index Index of a grid cell.  Note: the index of a grid cell is given by the order in which it was added to the grid. E.g., the first cell's index is 0, and the last cell's index is Ncells-1.
     */
    float getCellLeafArea(uint index) const;

    //! Get the leaf area density of a grid cell in 1/m
    /**
     * \param[in] index Index of a grid cell.  Note: the index of a grid cell is given by the order in which it was added to the grid. E.g., the first cell's index is 0, and the last cell's index is Ncells-1.
     */
    float getCellLeafAreaDensity(uint index) const;

    //! Set the average G(theta) value of a grid cell
    /**
     * \param[in] Gtheta G(theta) in cell.
     * \param[in] index Index of a grid cell.  Note: the index of a grid cell is given by the order in which it was added to the grid. E.g., the first cell's index is 0, and the last cell's index is Ncells-1.
     */
    void setCellGtheta(float Gtheta, uint index);

    //! Get the G(theta) of a grid cell
    /**
     * \param[in] index Index of a grid cell.  Note: the index of a grid cell is given by the order in which it was added to the grid. E.g., the first cell's index is 0, and the last cell's index is Ncells-1.
     */
    float getCellGtheta(uint index) const;

    // -------- LEAF AREA INVERSION UNCERTAINTY -------- //
    //
    // The following accessors expose the per-voxel statistical SAMPLING uncertainty of the
    // leaf-area inversion (Pimont et al. 2018, RSE 215:343-370). This is the uncertainty owing
    // to the finite number of beams that sampled the voxel and to vegetation-element position
    // variability. It is CONDITIONAL on the beams that entered the voxel and does NOT capture
    // occlusion/coverage bias (voxels shadowed so that beams never penetrate). The group form
    // (\ref getGroupLADConfidenceInterval()) is the recommended path: single-voxel intervals are
    // routinely +-50-100%, whereas group intervals (a vertical slice, a whole plant) are +-5-10%.

    //! Get the number of beams that entered a grid cell during the leaf-area inversion
    /**
     * A beam entered the cell if at least one of its returns (or its miss) lies inside or beyond the cell along the
     * beam. Beams whose returns all terminated in front of the cell are not counted even though their ray line
     * crosses it; this is the population over which the transmission probability, the mean path length and the
     * sampling variance are defined (Pimont et al. 2018).
     * \param[in] index Index of a grid cell.
     * \return Beam count N, or -1 if \ref calculateLeafArea() has not been run for this cell.
     */
    int getCellBeamCount(uint index) const;

    //! Get the relative density index of a grid cell
    /** The relative density index is RDI = 1 - P, where P is the transmission probability.
     * \param[in] index Index of a grid cell.
     * \return RDI between 0 and 1 (the fraction of beams intercepted within the voxel).
     */
    float getCellRelativeDensityIndex(uint index) const;

    //! Get the mean beam path length through a grid cell in meters
    /**
     * \param[in] index Index of a grid cell.
     * \return Mean per-beam path length through the voxel [m].
     */
    float getCellMeanPathLength(uint index) const;

    //! Get the sampling variance of leaf area density for a grid cell
    /**
     * \param[in] index Index of a grid cell.
     * \return Sampling variance of LAD in (1/m)^2, or -1 if undefined (too few beams, etc.).
     */
    float getCellLADVariance(uint index) const;

    //! Get the single-voxel sampling confidence interval on leaf area
    /** Returns the interval centered on the cell's leaf-area point estimate. Returns false (no
        interval written) when the voxel falls outside the Pimont (2018) Table-3 validity envelope,
        rather than emitting an untrustworthy interval.
        \param[in] index Index of a grid cell.
        \param[in] confidence_level Confidence level in (0,1), e.g. 0.95.
        \param[out] lower Lower bound of the leaf-area confidence interval [m^2].
        \param[out] upper Upper bound of the leaf-area confidence interval [m^2].
        \return True if a valid confidence interval was produced, false otherwise.
     */
    bool getCellLeafAreaConfidenceInterval(uint index, float confidence_level, float &lower, float &upper) const;

    //! Get the group-scale sampling confidence interval on mean leaf area density - the recommended path
    /** Computes the confidence interval on the mean LAD over a set of voxels, assuming voxel
        independence (Pimont et al. 2018, Eq. 39): mean_LAD +- z * sqrt(sum(sigma^2)) / n_v.
        Voxels outside the Table-3 validity envelope are skipped (not counted in n_v).
        \param[in] indices Indices of the grid cells in the group.
        \param[in] confidence_level Confidence level between 0 and 1, e.g. 0.95.
        \param[out] mean_lad Mean leaf area density over the valid voxels in the group, in 1/m.
        \param[out] lower Lower bound of the mean-LAD confidence interval, in 1/m.
        \param[out] upper Upper bound of the mean-LAD confidence interval, in 1/m.
        \return True if at least one valid voxel contributed and an interval was produced.
     */
    bool getGroupLADConfidenceInterval(const std::vector<uint> &indices, float confidence_level, float &mean_lad, float &lower, float &upper) const;

    //! For scans that are missing points (e.g., sky points), this function will attempt to fill in missing points for all scans. This increases the accuracy of LAD calculations because it makes sure all pulses are accounted for.
    /**
     * \return (x,y,z) of missing points added to the scan from gapfilling
     */
    std::vector<helios::vec3> gapfillMisses();

    //! For scans that are missing points (e.g., sky points), this function will attempt to fill in missing points. This increases the accuracy of LAD calculations because it makes sure all pulses are accounted for.
    /**
     * \param[in] scanID ID of scan to gapfill
     * \return (x,y,z) of missing points added to the scan from gapfilling
     */
    std::vector<helios::vec3> gapfillMisses(uint scanID);

    //! For scans that are missing points (e.g., sky points), this function will attempt to fill in missing points. This increases the accuracy of LAD calculations because it makes sure all pulses are accounted for.
    /**
     * \param[in] scanID ID of scan to gapfill
     * \param[in] gapfill_grid_only if true, a scan gap-filled from its timestamps is filled only in the rows whose beams can reach the voxel grid (the rows whose modelled zenith lies within the zenith range the grid spans, both measured about the
     * fitted head axis). If false, every empty cell of the scan's raster is filled.
     * \param[in] add_flags if true, gapfillMisses_code is added as hitpoint data: 0 = original points, 1 = gap-filled misses
     * \return (x,y,z) of missing points added to the scan from gapfilling
     * \note On the timestamp path the declared Ntheta x Nphi may approximate the instrument's raster: when the declared clock and size
     *       do not describe the returns, the raster is measured from the timestamps and beam angles within the declared angular extent,
     *       and the measured size replaces the declared one (see \ref getScanSizeTheta()). See the gap-filling section of the plug-in
     *       documentation for the details and the declared-range conventions.
     */
    std::vector<helios::vec3> gapfillMisses(uint scanID, const bool gapfill_grid_only, const bool add_flags);

    //! Gap-fill a scan's missing points, returning only how many were added
    /** Identical to \ref gapfillMisses(uint,bool,bool) except that the filled positions are not
        collected. The vector-returning overloads materialize one \ref helios::vec3 per filled point,
        which for a fine raster is a large allocation the caller usually does not need; prefer this
        form when only the count matters.
     * \param[in] scanID ID of scan to gapfill
     * \param[in] gapfill_grid_only see \ref gapfillMisses(uint,bool,bool)
     * \param[in] add_flags if true, gapfillMisses_code is added as hitpoint data
     * \return Number of missing points added to the scan
     */
    size_t gapfillMissesCount(uint scanID, const bool gapfill_grid_only, const bool add_flags);

    //! Gap-fill every scan's missing points, returning only how many were added
    /**
     * \return Number of missing points added across all scans
     */
    size_t gapfillMissesCount();

    //! Gap-fill a scan whose returns are not stored in the point cloud
    /**
     * Gives the scan the same virtualized misses \ref gapfillMisses() would give it if its returns were stored in the cloud,
     * reading them instead from \p source, a block at a time, so that the memory used does not grow with the number of
     * returns. The returns are read more than once: a scan with row/column indices, or one whose timestamps lie on its
     * declared pulse clock, in one or two passes; a real scanner's timestamped scan, whose pulse period and raster are
     * measured from the returns, in about thirty (most of them reading only the timestamps).
     *
     * The route is chosen as \ref gapfillMisses() chooses it: row/column indices where the source supplies them, otherwise
     * timestamps; a moving-platform scan always by its timestamps. For the timestamp route the source must supply the
     * returns sorted by timestamp. A source with neither is refused: placing returns by their directions alone needs the
     * whole scan (store it and use \ref gapfillMisses()). The misses can be read with \ref getVirtualMissRange(), kept
     * with \ref getVirtualMisses(), and are traced by the chunked leaf-area inversion (see \ref beginLeafArea(int, float)).
     * \param[in] scanID Scan to gap-fill; it must hold no stored hit points
     * \param[in] source The scan's returns
     * \param[in] gapfill_grid_only Fill only the rows whose beams can reach the voxel grid (timestamp route only, as for \ref gapfillMisses())
     * \param[in] add_flags Report `gapfillMisses_code` = 1 on the misses
     * \return Number of misses synthesized
     */
    size_t gapfillMissesStreamed(uint scanID, const ScanReturnSource &source, const bool gapfill_grid_only = false, const bool add_flags = false);

    //! Read every hit's position in index order, in one pass
    /** The per-index accessors resolve a virtualized miss by binary-searching to its scan and row and
        then scanning that row's occupancy bits to find its column -- fine for a single lookup, but
        O(Nphi) per call, which is ruinous as the inner step of a loop over the whole cloud. This walks
        each scan's occupancy bitset in row-major order instead, which IS index order, so every hit
        costs O(1).

        Prefer this (and \ref getHitScanIDColumn) to a `for r in 0..getHitCount()` loop of accessor
        calls whenever the whole cloud is being read.
     * \param[out] xyz Resized to \ref getHitCount() and filled with each hit's position
     */
    void getHitXYZColumn(std::vector<helios::vec3> &xyz) const;

    //! Read every hit's scan ID in index order, in one pass (see \ref getHitXYZColumn)
    /**
     * \param[out] scanID Resized to \ref getHitCount() and filled with each hit's scan index
     */
    void getHitScanIDColumn(std::vector<int> &scanID) const;

    //! Number of hit points (stored returns plus virtualized misses) belonging to one scan
    /**
     * \param[in] scanID Scan index
     * \return Number of hits in that scan, i.e. the length of the arrays the per-scan readers fill
     */
    [[nodiscard]] size_t getScanHitCount(uint scanID) const;

    //! Global indices of one scan's hit points, in the order the per-scan readers use
    /** A scan's hits need not be contiguous in the global index space (a filter's swap-and-pop
        deletion reorders the cloud, and gap-filled misses live above every stored return). The
        per-scan readers (\ref getScanHitXYZColumn, \ref getScanHitDataColumn) therefore present a
        scan's hits in their own local order; this returns the global index at each local position so
        a result computed per scan can be mapped back to \ref getHitXYZ() and friends. Stored returns
        come first, in stored order, followed by the scan's virtualized misses.
     * \param[in] scanID Scan index
     * \param[out] indices Resized to \ref getScanHitCount(); indices[local] is the global hit index
     */
    void getScanHitIndices(uint scanID, std::vector<uint> &indices) const;

    //! Read one scan's hit positions in a single pass (see \ref getHitXYZColumn)
    /** Costs O(hits in the scan), not O(hits in the cloud): the scan's stored returns are located
        through an index that is built once and kept until the cloud changes, and its virtualized
        misses are walked in occupancy order rather than resolved one at a time.
     * \param[in] scanID Scan index
     * \param[out] xyz Resized to \ref getScanHitCount(); the position of each of the scan's hits in local order
     */
    void getScanHitXYZColumn(uint scanID, std::vector<helios::vec3> &xyz) const;

    //! Read one scan's values of a scalar-data label in a single pass (see \ref getHitDataColumn)
    /**
     * \param[in] scanID Scan index
     * \param[in] label Label of the data value
     * \param[out] data Resized to \ref getScanHitCount(); one value per hit in local order
     * \param[in] absent_value Value written for hits that lack the label
     */
    void getScanHitDataColumn(uint scanID, const char *label, std::vector<double> &data, double absent_value = -9999) const;

    //! Read one scan's values of a scalar-data label into a float array (see the double overload)
    void getScanHitDataColumn(uint scanID, const char *label, std::vector<float> &data, float absent_value = -9999.f) const;

    //! Read one scan's values of a scalar-data label into a 32-bit integer array (see the double overload)
    void getScanHitDataColumn(uint scanID, const char *label, std::vector<int32_t> &data, int32_t absent_value = -9999) const;

    //! Direction of the beam at a scan-grid cell, from the model fitted during gap-filling
    /** Available once \ref gapfillMisses() has run on the scan through the row/column path. This is the
        same reconstruction used to place synthesized misses, exposed so a caller can check the fitted
        geometry against known directions.
     * \param[in] scanID Scan index
     * \param[in] row Scan-grid row (zenith index)
     * \param[in] column Scan-grid column (azimuth index)
     * \return Unit direction of that cell's beam
     */
    [[nodiscard]] helios::SphericalCoord getScanGridDirection(uint scanID, int row, int column) const;

    //! Scan-grid cell (row, column) a point lies in, from the scan's declared raster
    /** The inverse of the raster the synthetic scanner fires (see \ref syntheticScan()): the point's direction from the
        scan origin is taken back through the scan's azimuth offset and tilt (\ref getScanAzimuthOffset(),
        \ref getScanTiltRoll(), \ref getScanTiltPitch()) into the scanner's frame, the row is its zenith on the uniform
        [thetaMin, thetaMax] grid, and the column its azimuth from phiMin on the uniform [phiMin, phiMax] grid after the
        head's continuous rotation during each column (dphi/Ntheta per row) is removed. Unlike
        \ref ScanMetadata::direction2rc(), the cell is not clamped: a point outside the declared raster maps to a row or
        column outside [0, Ntheta) or [0, Nphi), which \ref gapfillMisses() ignores.

        Use it to give returns `row`/`column` hit data when their timestamps cannot identify their pulses (rounded on
        export, say), so that \ref gapfillMisses() places the misses through its row/column path. The cells are only as
        good as the declared raster: the scan's angular ranges, size, tilt and azimuth offset must describe the instrument.
     * \param[in] scanID Scan index; must be a static raster scan (not a moving, spinning multibeam or Risley scan)
     * \param[in] point (x,y,z) of the return
     * \return Cell as (row, column): x is the row (zenith index), y the column (azimuth index)
     */
    [[nodiscard]] helios::int2 getNominalScanGridCell(uint scanID, const helios::vec3 &point) const;

    //! Number of gap-filled misses currently held in virtualized form
    /** Misses synthesized by the row/column gap-filling path are stored implicitly as a per-cell
        occupancy bitset plus a per-row angular model, rather than as elements of the hit-point array.
        They are reported by \ref getHitCount() and readable through every index-based accessor, but
        occupy no per-point storage. \return Number of virtualized misses across all scans. */
    size_t getVirtualMissCount() const;

    //! Whether any gap-filled miss is currently held in virtualized form (see \ref getVirtualMissCount)
    bool hasVirtualMisses() const;

    //! Number of gap-filled misses one scan holds in virtualized form
    /** \param[in] scanID Scan to count
        \return Number of virtualized misses of that scan (0 if it has none) */
    size_t getVirtualMissCount(uint scanID) const;

    //! Read a scan's virtualized gap-filled misses as a compact record that \ref setVirtualMisses() can restore
    /** \param[in] scanID Scan whose misses to read; it must hold virtualized misses (see \ref getVirtualMissCount(uint) const)
        \return The scan's miss population: its raster, which cells are misses, the angular model and the pulse clock */
    [[nodiscard]] VirtualMissData getVirtualMisses(uint scanID) const;

    //! Give a scan the virtualized gap-filled misses recorded by \ref getVirtualMisses()
    /** Replaces any virtualized misses the scan holds. The scan's declared raster size becomes the record's, as it does
        when a gap-fill measures the raster. The misses then behave exactly as they did in the cloud they were read from:
        they are counted by \ref getHitCount(), readable through the hit accessors, and traced by \ref calculateLeafArea()
        and by the chunked inversion (see \ref beginLeafArea(int, float)). The scan must already exist and be of the kind the
        record came from (static or moving-platform).
        \param[in] scanID Scan to attach the misses to
        \param[in] data Record read by \ref getVirtualMisses() */
    void setVirtualMisses(uint scanID, const VirtualMissData &data);

    //! Compute a range of a scan's virtualized gap-filled misses
    /** Misses are numbered within the scan in raster order (row by row, column by column within a row), the order the hit
        accessors list them in, so a scan's misses can be read in blocks for display or export without ever being stored
        as points.
        \param[in] scanID Scan whose misses to compute
        \param[in] first Index within the scan of the first miss wanted
        \param[in] count Number of misses wanted; first + count must not exceed \ref getVirtualMissCount(uint) const
        \param[out] xyz Position of each miss
        \param[out] timestamp Reconstructed time of each miss [s]; NaN where the scan's misses carry no time
        \param[out] row Raster row of each miss
        \param[out] column Raster column of each miss
        \param[out] origin Emission origin of each miss (the scan origin, or for a moving-platform scan the platform pose at the miss's time) */
    void getVirtualMissRange(uint scanID, uint64_t first, uint64_t count, std::vector<helios::vec3> &xyz, std::vector<double> &timestamp, std::vector<int> &row, std::vector<int> &column, std::vector<helios::vec3> &origin) const;

    //! Estimate the resident memory a cloud of \p hit_count points will occupy, in bytes
    /** Each stored point costs \c sizeof(HitPoint) plus, for every scalar-data label the cloud carries,
        one \c double of value and one byte of presence (the columnar store is dense -- see
        \ref getHitDataColumn). The estimate uses the labels currently present, so it is most accurate
        once at least one point has been added; before then it reflects only the labels created so far.

        This is the steady-state cost. It excludes gap-filled misses held in virtualized form (see
        \ref getVirtualMissCount), which cost roughly one bit per scan-grid cell rather than a point
        each, and it excludes the transient of growing the arrays -- call \ref reserveHitPoints() to
        remove that.
     * \param[in] hit_count Number of stored hit points
     * \return Approximate resident bytes
     */
    [[nodiscard]] size_t estimateHitPointMemory(size_t hit_count) const;

    //! Keep every beam path length exactly, instead of binning them once a voxel accumulates many
    /** The leaf-area inversion needs the distribution of per-beam path lengths through each voxel, not
        just its moments, so the samples cannot be reduced to a running sum. They are therefore binned
        once a voxel exceeds an internal threshold, which bounds the memory a voxel can consume no matter
        how many beams cross it. Binning recovers the extinction coefficient well inside the solver's
        own tolerance for typical geometry, but this switch restores exact accumulation for a scan whose geometry might be less favourable, or to confirm
        that binning is not responsible for a difference in results.
     * \param[in] exact True to keep every sample; false (the default) to bin above the threshold
     */
    void setExactPathLengths(bool exact);

    //! Whether path lengths are accumulated exactly (see \ref setExactPathLengths)
    [[nodiscard]] bool getExactPathLengths() const;

    //! Default cap on the number of stored hit points in a cloud (see \ref setMaxHitPoints).
    /** At the current per-point cost this is on the order of 20 GB of hit storage, so it does not
        constrain any scan a workstation can actually hold; it exists so that a mis-specified scan grid
        fails with an actionable message instead of exhausting the machine. */
    static constexpr size_t DEFAULT_MAX_HIT_POINTS = size_t(100) * 1000 * 1000; // 100 million

    //! Maximum number of hit points a cloud may hold before loading fails with a diagnostic
    /** Exceeding this raises an error naming the required and permitted memory rather than letting the
        allocation fail deep inside the standard library, where the message says nothing about which
        scan was too large or by how much. A value of 0 disables the cap.

        The default (\ref DEFAULT_MAX_HIT_POINTS) is deliberately generous -- it is a guard against a
        mis-specified scan silently exhausting the machine, not a statement of what a given machine can
        hold. Raise it with \ref setMaxHitPoints() when the machine genuinely has the memory.
     * \param[in] max_hits Maximum stored hit points, or 0 to disable the check
     */
    void setMaxHitPoints(size_t max_hits);

    //! Current cap on stored hit points (see \ref setMaxHitPoints)
    [[nodiscard]] size_t getMaxHitPoints() const;

    //! Reserve storage for an expected total number of hit points
    /** Growing the hit-point array and its scalar-data columns by repeated insertion reallocates each of
        them geometrically, and during every reallocation the old and new buffers are both live. For a
        cloud of tens of millions of returns that transient is gigabytes on top of the steady-state cost,
        and on Windows it is charged against the system commit limit at allocation time -- so a load that
        would comfortably fit once settled can still fail while growing. Reserving the final size once
        removes the transient entirely.

        This only reserves capacity; it does not create hit points, and \ref getHitCount() is unchanged.
        Reserving less than the eventual total is harmless (growth resumes normally), as is reserving more
        (the excess is released when the hits are cleared).
     * \param[in] hit_count Expected total number of hit points in the cloud
     */
    void reserveHitPoints(size_t hit_count);

    //! Number of hit points the cloud can hold before its arrays reallocate (see \ref reserveHitPoints)
    [[nodiscard]] size_t getHitPointCapacity() const;

    //! Convert every virtualized gap-filled miss into a stored hit point
    /** Every observable is unchanged by this call -- it trades the memory saving for real storage.
        It happens automatically before any operation that renumbers the hit index space (deleting or
        adding a hit point, writing hit data or a grid cell). */
    void materializeMisses();


    //! Calculate the leaf area for each grid volume
    /**
     * \param[in] context Pointer to the Helios context
     * \note Requires that the point cloud contains miss points (transmitted beams); see
     *       \ref hasMisses() and \ref gapfillMisses(). Throws if no misses are present.
     */
    void calculateLeafArea(helios::Context *context);

    //! Calculate the leaf area for each grid volume
    /**
     * \param[in] context Pointer to the Helios context
     * \param[in] min_voxel_hits Minimum number of beams that must have entered a voxel (see \ref getCellBeamCount()) for its leaf area to be inverted; voxels with fewer beams are assigned zero leaf area
     * \note Requires that the point cloud contains miss points (transmitted beams), which
     *       count the beams transmitted through each voxel for the transmission-probability
     *       inversion. Supply them via a miss-retaining scan format or \ref gapfillMisses();
     *       throws (fail-fast) if no misses are present. Misses are identified by the per-hit
     *       `is_miss` flag (see \ref isHitMiss()). Handles single- and multi-return data with a
     *       unified beam-based equal-weighting algorithm.
     */
    void calculateLeafArea(helios::Context *context, int min_voxel_hits);

    //! Calculate the leaf area for each grid volume, with element size for uncertainty estimation
    /**
     * \param[in] context Pointer to the Helios context
     * \param[in] min_voxel_hits Minimum number of beams that must have entered a voxel (see \ref getCellBeamCount()) for its leaf area to be inverted; voxels with fewer beams are assigned zero leaf area
     * \param[in] element_width Characteristic vegetation element width [m] (e.g. mean leaf width),
     *            used by the per-voxel LAD sampling-uncertainty estimate (the element-position
     *            variance term; Pimont et al. 2018, Appendix A). Pass a value <= 0 to omit that
     *            term and report SAMPLING-ONLY uncertainty. The leaf-area point estimate is
     *            identical regardless of this argument.
     * \note Requires miss points; see the two-argument overload. After calling, per-voxel sampling
     *       uncertainty is available via \ref getCellLADVariance, \ref getCellBeamCount,
     *       \ref getCellLeafAreaConfidenceInterval, and \ref getGroupLADConfidenceInterval.
     */
    void calculateLeafArea(helios::Context *context, int min_voxel_hits, float element_width);

    //! Calculate the leaf area for each grid volume using a caller-supplied G(theta), without requiring triangulation
    /**
     * Beam-based leaf-area inversion for scans that cannot be triangulated - in particular moving-platform
     * (mobile/airborne) scans (see \ref addScanMoving()), whose pulses do not lie on a fixed theta-phi grid and so
     * cannot be Delaunay-triangulated. Triangulation is normally required only to estimate the per-voxel mean
     * leaf-projection coefficient G(theta); this overload takes G(theta) directly instead, so it does NOT require
     * \ref triangulateHitPoints() to have been called.
     *
     * The inversion uses the per-pulse beam origin recorded on each hit (see \ref getHitOrigin()) when classifying
     * beams against voxels, so it is geometrically correct for a scanner that moved during acquisition. For a static
     * scan the per-hit origin equals the scan origin, so this overload also works (with a supplied G(theta)) there.
     *
     * \param[in] context Pointer to the Helios context
     * \param[in] Gtheta Mean leaf-projection coefficient G(theta), applied to every voxel. Must be in (0,1]. Use 0.5
     *            for a spherical (random) leaf-angle distribution; supply a measured/assumed value otherwise.
     * \param[in] min_voxel_hits Minimum number of beams that must have entered a voxel (see \ref getCellBeamCount()) for its leaf area to be inverted; voxels with fewer beams are assigned zero leaf area
     * \param[in] element_width Characteristic vegetation element width [m]; see the three-argument overload. Pass <= 0
     *            to report sampling-only uncertainty.
     * \note Requires miss points (transmitted beams), like the other overloads; supply a miss-retaining scan format or
     *       call \ref gapfillMisses() first.
     */
    void calculateLeafArea(helios::Context *context, float Gtheta, int min_voxel_hits, float element_width);

    //! Calculate the leaf area for each grid volume using a caller-supplied PER-VOXEL G(theta), without requiring triangulation
    /**
     * Identical to the single-G(theta) overload above, but takes one G(theta) per grid cell instead of a single value
     * applied everywhere. This supports a vertically-varying (or otherwise spatially-varying) leaf-angle distribution -
     * e.g. a canopy whose leaf inclination changes with height - without triangulating. Like the scalar overload it
     * inverts Beer's law from each beam's own origin and does NOT require \ref triangulateHitPoints().
     *
     * \param[in] context Pointer to the Helios context
     * \param[in] Gtheta_per_cell Mean leaf-projection coefficient G(theta) for each grid cell, in grid-cell order (the
     *            same order as \ref getCellCenter()). Its length must equal \ref getGridCellCount(). Every value must be
     *            in (0,1].
     * \param[in] min_voxel_hits Minimum number of beams that must have entered a voxel (see \ref getCellBeamCount()) for its leaf area to be inverted; voxels with fewer beams are assigned zero leaf area
     * \param[in] element_width Characteristic vegetation element width [m]; see the three-argument overload. Pass <= 0
     *            to report sampling-only uncertainty.
     * \note Requires miss points (transmitted beams), like the other overloads; supply a miss-retaining scan format or
     *       call \ref gapfillMisses() first.
     */
    void calculateLeafArea(helios::Context *context, const std::vector<float> &Gtheta_per_cell, int min_voxel_hits, float element_width);

    //! Gather additional transmission statistics ("channels") in the same walk of the beams as the leaf-area inversion
    /**
     * While enabled, every \ref calculateLeafArea() call (whole grid or block) and every chunked inversion
     * (\ref beginLeafArea() ... \ref finishLeafArea()) also inverts, voxel by voxel, three more populations of beams,
     * each solved at G(theta) = 1 (see \ref LeafAreaChannel):
     * - every beam's first return alone, as an inversion of a cloud holding only first returns and misses would;
     * - every return of the beams in a subset, equally weighted, as the main inversion of a cloud holding only those
     *   pulses would;
     * - the first returns of that subset.
     *
     * The beams are walked once and the scans read once, so it costs much less than four separate inversions (the extra
     * work is the channel sums and their solves). The main inversion's results
     * are unchanged. Read the channels with \ref getLeafAreaChannelExtinction(), \ref getLeafAreaChannelBeamCount() and
     * \ref getLeafAreaChannelMeanPathLength().
     *
     * A beam's first return is the return numbered first (target_index 0 or 1) when the returns carry return numbers, and
     * its nearest return otherwise. A pulse whose first return was removed (a crop, or a cull to the grid's beam frustum)
     * had it before its surviving returns, and before the grid under the crop-to-grid assumption the hidden-return
     * inference makes; it reaches no voxel in the first-return channels, as in an inversion of the remaining first returns,
     * which would not hold the pulse.
     *
     * The subset is named per return by a hit data value: \p subset_label nonzero puts the return's pulse in the subset.
     * Every stored return must carry the label, with the same value for every return of a pulse, and the scans must hold
     * no virtualized misses (from \ref gapfillMisses()), which carry no data; the inversion raises an error otherwise.
     * Pass an empty label to gather the first-return channel only (the subset channels then hold no beams).
     *
     * Used to correct the multi-return bias of equal weighting: where nothing lies behind a voxel, a partly intercepted
     * pulse leaves no later echo and reads as fully intercepted. With the subset being the pulses whose ray meets a
     * surface beyond the grid, the ratio of the subset's first-return to equal-weighting extinction measures the
     * footprint dilation of first returns, by which the first-return channel can be divided.
     *
     * \param[in] subset_label Hit data label marking the pulses of the subset, or "" for none
     */
    void enableLeafAreaChannels(const std::string &subset_label);

    //! Stop gathering the leaf-area channels (see \ref enableLeafAreaChannels()) and discard their results
    void disableLeafAreaChannels();

    //! Whether the leaf-area channels are enabled (see \ref enableLeafAreaChannels())
    [[nodiscard]] bool leafAreaChannelsEnabled() const;

    //! Extinction coefficient of every grid cell for one leaf-area channel, from the last inversion
    /**
     * \param[in] channel The channel
     * \return One value per grid cell, in grid-cell order [1/m]: leaf area density times G(theta), solved at G = 1. NaN for
     *         a cell not inverted or entered by fewer beams than the inversion's minimum.
     * \note Raises an error when no inversion has run with channels enabled.
     */
    [[nodiscard]] std::vector<float> getLeafAreaChannelExtinction(LeafAreaChannel channel) const;

    //! Beams that entered each grid cell for one leaf-area channel, from the last inversion
    /** \param[in] channel The channel
        \return One count per grid cell, in grid-cell order (0 for a cell not inverted) */
    [[nodiscard]] std::vector<int> getLeafAreaChannelBeamCount(LeafAreaChannel channel) const;

    //! Mean path length through each grid cell of the beams that entered it, for one leaf-area channel
    /** \param[in] channel The channel
        \return One value per grid cell, in grid-cell order [m]. NaN where the extinction is NaN. */
    [[nodiscard]] std::vector<float> getLeafAreaChannelMeanPathLength(LeafAreaChannel channel) const;

    //! Calculate the leaf area for only a block of the voxel grid
    /**
     * Inverts only the cells whose lattice index lies in [ijk_min, ijk_max] (inclusive, see \ref getCellGlobalIJK()),
     * leaving every other cell's results untouched, so a grid can be inverted block by block and the union of the
     * block calls equals one whole-grid call cell for cell. The scratch the inversion allocates is sized to the
     * block rather than the grid, and only the hit points passed in are visited -- the intended use is to build one
     * cloud per block holding just the beams (returns and misses) that intersect the block's bounding box, with a
     * margin of one voxel, so that neither the cloud nor the working memory ever scales with the whole scene. Beams
     * that do not reach the block contribute nothing to it, which is what makes that culling result-neutral.
     *
     * Requires a regular lattice grid (as built by \ref addGrid()); triangulation supplies G(theta) as in the
     * three-argument overload.
     * \param[in] context Pointer to the Helios context
     * \param[in] min_voxel_hits Minimum number of beams that must have entered a voxel for its leaf area to be inverted
     * \param[in] element_width Characteristic vegetation element width [m]; see the three-argument overload
     * \param[in] ijk_min Lattice index of the block's first cell along x, y and z
     * \param[in] ijk_max Lattice index of the block's last cell along x, y and z (inclusive)
     */
    void calculateLeafArea(helios::Context *context, int min_voxel_hits, float element_width, const helios::int3 &ijk_min, const helios::int3 &ijk_max);

    //! Calculate the leaf area for only a block of the voxel grid, with a caller-supplied G(theta)
    /** The block form of the single-G(theta) overload; see the block overload above and \ref calculateLeafArea(helios::Context*,float,int,float).
     * \param[in] context Pointer to the Helios context
     * \param[in] Gtheta Mean leaf-projection coefficient applied to every voxel, in (0,1]
     * \param[in] min_voxel_hits Minimum number of beams that must have entered a voxel for its leaf area to be inverted
     * \param[in] element_width Characteristic vegetation element width [m]
     * \param[in] ijk_min Lattice index of the block's first cell along x, y and z
     * \param[in] ijk_max Lattice index of the block's last cell along x, y and z (inclusive)
     */
    void calculateLeafArea(helios::Context *context, float Gtheta, int min_voxel_hits, float element_width, const helios::int3 &ijk_min, const helios::int3 &ijk_max);

    //! Calculate the leaf area for only a block of the voxel grid, with a caller-supplied per-voxel G(theta)
    /** The block form of the per-voxel-G(theta) overload; \p Gtheta_per_cell still has one entry per grid cell.
     * \param[in] context Pointer to the Helios context
     * \param[in] Gtheta_per_cell G(theta) for every grid cell, in grid-cell order; length \ref getGridCellCount()
     * \param[in] min_voxel_hits Minimum number of beams that must have entered a voxel for its leaf area to be inverted
     * \param[in] element_width Characteristic vegetation element width [m]
     * \param[in] ijk_min Lattice index of the block's first cell along x, y and z
     * \param[in] ijk_max Lattice index of the block's last cell along x, y and z (inclusive)
     */
    void calculateLeafArea(helios::Context *context, const std::vector<float> &Gtheta_per_cell, int min_voxel_hits, float element_width, const helios::int3 &ijk_min, const helios::int3 &ijk_max);

    //! Begin a leaf-area inversion whose returns are supplied in chunks, with G(theta) taken from the triangulation
    /**
     * The chunked inversion gives the results of \ref calculateLeafArea() without the returns ever being stored in the
     * point cloud: each scan's returns are passed through \ref addLeafAreaChunk() a chunk at a time, added to per-voxel
     * sums and dropped, so the memory used is that of the voxel grid (the per-voxel sums, kept per thread) plus one chunk
     * however many returns the scans hold.
     * The sequence is
     * \code
     * cloud.beginLeafArea(0.5f, 1, 0.05f);
     * for each scan:
     *     for each chunk of the scan, in time order:
     *         cloud.addLeafAreaChunk(scanID, n, xyz, labels, values);
     *     cloud.endLeafAreaScan(scanID);
     * cloud.finishLeafArea();   // writes the same per-voxel results as calculateLeafArea()
     * \endcode
     * The scans and the voxel grid must have been added first, and a scan's gap-filled misses (see
     * \ref gapfillMissesStreamed() and \ref setVirtualMisses()) are traced with it. Hit points stored in the cloud take
     * no part, but the cloud must not change under the inversion: adding, deleting or transforming hit points, gap-filling
     * a scan or changing the grid between this call and \ref finishLeafArea() is an error. Only one inversion can be in
     * progress, and an error raised by any of its calls cancels it, leaving the grid's results as they were.
     *
     * This overload takes G(theta) per voxel from the triangulation, which must have been computed (see
     * \ref triangulateHitPoints()) from a cloud holding the scans' returns inside the grid; those hit points may be
     * cleared afterwards. See the "Large Point Clouds" section of the plug-in documentation.
     * \param[in] min_voxel_hits Minimum number of beams that must have entered a voxel (see \ref getCellBeamCount()) for its leaf area to be inverted; voxels with fewer beams are assigned zero leaf area
     * \param[in] element_width Characteristic vegetation element width [m] (see \ref calculateLeafArea(helios::Context*, int, float)). Pass <= 0 to report sampling-only uncertainty.
     */
    void beginLeafArea(int min_voxel_hits, float element_width);

    //! Begin a chunked leaf-area inversion with a single caller-supplied G(theta)
    /**
     * \param[in] Gtheta Mean leaf-projection coefficient G(theta), in (0,1], applied to every voxel
     * \param[in] min_voxel_hits Minimum number of beams that must have entered a voxel for its leaf area to be inverted
     * \param[in] element_width Characteristic vegetation element width [m]; pass <= 0 to report sampling-only uncertainty
     * \sa beginLeafArea(int, float)
     */
    void beginLeafArea(float Gtheta, int min_voxel_hits, float element_width);

    //! Begin a chunked leaf-area inversion with a caller-supplied G(theta) for each voxel
    /**
     * \param[in] Gtheta_per_cell G(theta) for every grid cell, in grid-cell order; length \ref getGridCellCount(), every value in (0,1]
     * \param[in] min_voxel_hits Minimum number of beams that must have entered a voxel for its leaf area to be inverted
     * \param[in] element_width Characteristic vegetation element width [m]; pass <= 0 to report sampling-only uncertainty
     * \sa beginLeafArea(int, float)
     */
    void beginLeafArea(const std::vector<float> &Gtheta_per_cell, int min_voxel_hits, float element_width);

    //! Begin a chunked leaf-area inversion of a block of the voxel grid, with G(theta) taken from the triangulation
    /**
     * Inverts only the cells whose lattice index lies in [ijk_min, ijk_max] (inclusive), leaving every other cell's
     * results untouched, as the block overloads of \ref calculateLeafArea() do. The per-voxel sums are sized to the block.
     * \param[in] min_voxel_hits Minimum number of beams that must have entered a voxel for its leaf area to be inverted
     * \param[in] element_width Characteristic vegetation element width [m]; pass <= 0 to report sampling-only uncertainty
     * \param[in] ijk_min Lattice index of the block's minimum corner cell
     * \param[in] ijk_max Lattice index of the block's maximum corner cell (inclusive)
     * \sa beginLeafArea(int, float)
     */
    void beginLeafArea(int min_voxel_hits, float element_width, const helios::int3 &ijk_min, const helios::int3 &ijk_max);

    //! Begin a chunked leaf-area inversion of a block of the voxel grid with a single caller-supplied G(theta)
    /**
     * \param[in] Gtheta Mean leaf-projection coefficient G(theta), in (0,1], applied to every voxel
     * \param[in] min_voxel_hits Minimum number of beams that must have entered a voxel for its leaf area to be inverted
     * \param[in] element_width Characteristic vegetation element width [m]; pass <= 0 to report sampling-only uncertainty
     * \param[in] ijk_min Lattice index of the block's minimum corner cell
     * \param[in] ijk_max Lattice index of the block's maximum corner cell (inclusive)
     * \sa beginLeafArea(int, float)
     */
    void beginLeafArea(float Gtheta, int min_voxel_hits, float element_width, const helios::int3 &ijk_min, const helios::int3 &ijk_max);

    //! Begin a chunked leaf-area inversion of a block of the voxel grid with a caller-supplied G(theta) for each voxel
    /**
     * \param[in] Gtheta_per_cell G(theta) for every grid cell, in grid-cell order; length \ref getGridCellCount()
     * \param[in] min_voxel_hits Minimum number of beams that must have entered a voxel for its leaf area to be inverted
     * \param[in] element_width Characteristic vegetation element width [m]; pass <= 0 to report sampling-only uncertainty
     * \param[in] ijk_min Lattice index of the block's minimum corner cell
     * \param[in] ijk_max Lattice index of the block's maximum corner cell (inclusive)
     * \sa beginLeafArea(int, float)
     */
    void beginLeafArea(const std::vector<float> &Gtheta_per_cell, int min_voxel_hits, float element_width, const helios::int3 &ijk_min, const helios::int3 &ijk_max);

    //! Add one chunk of a scan's returns to the chunked leaf-area inversion
    /**
     * The arguments follow \ref addHitPoints(): \p xyz holds \p n positions and \p values holds \p n rows of one value
     * per label, with NaN marking a value the return does not carry. The labels read are `timestamp`, `target_index`,
     * `target_count`, `is_miss` and, for a moving-platform scan, `origin_x`, `origin_y`, `origin_z`; any other label is
     * ignored. Nothing is stored: the chunk's beams are walked through the voxels and added to the per-voxel sums.
     *
     * One scan is received at a time, and each must be closed with \ref endLeafAreaScan(). The first chunk of a scan
     * fixes its labels and how its returns are grouped into beams:
     * - If every return of the chunk carries a timestamp (and the scan's gap-filled misses, if it has any, do too), returns
     *   are grouped into pulses by shared timestamp. Each later chunk's earliest timestamp must then be later than every
     *   timestamp already received, which is what guarantees that no pulse is split between chunks; returns need not be
     *   ordered within a chunk. Recorded misses must be supplied in that time order with the returns. A later chunk holding
     *   a return without a timestamp is an error.
     * - Otherwise every return is its own beam, and chunks may come in any order.
     *
     * \param[in] scanID Scan the returns belong to
     * \param[in] n Number of returns in the chunk
     * \param[in] xyz Positions, x,y,z per return (length 3*n)
     * \param[in] labels Names of the per-return values supplied
     * \param[in] values Per-return values, row-major (length n*labels.size()); NaN where a return lacks the value. May be null when \p labels is empty.
     * \sa beginLeafArea(int, float)
     */
    void addLeafAreaChunk(uint scanID, size_t n, const double *xyz, const std::vector<std::string> &labels, const double *values);

    //! Close a scan of the chunked leaf-area inversion
    /**
     * Traces the scan's gap-filled misses that no chunk has reached yet, and raises the errors that can only be judged
     * over a whole scan: timestamps that do not identify pulses, and return numbering that contradicts them (as
     * \ref calculateLeafArea() does). A scan that has gap-filled misses but no returns is traced by calling this alone.
     * Every scan holding gap-filled misses must be closed before \ref finishLeafArea(). A scan without gap-filled misses
     * for which no chunk is supplied simply contributes nothing, as a scan with no hit points contributes nothing to
     * \ref calculateLeafArea(); supplying every scan that crosses the grid is the caller's part.
     * \param[in] scanID Scan to close
     */
    void endLeafAreaScan(uint scanID);

    //! Finish the chunked leaf-area inversion: invert every voxel and store its results
    /**
     * Writes the per-voxel results \ref calculateLeafArea() writes (leaf area, G(theta), beam count, relative density
     * index, path length statistics, variance) and the tally \ref getCroppedReturnStats() reports, then ends the session.
     */
    void finishLeafArea();

    //! Abandon the chunked leaf-area inversion in progress, if any, leaving the grid's results as they were
    void cancelLeafArea();

    //! Calculate the leaf area for each grid volume (DEPRECATED - use calculateLeafArea)
    /**
     * \deprecated This function has been renamed to calculateLeafArea(). The GPU-specific implementation has been replaced with CollisionDetection plugin integration. Use calculateLeafArea() instead. For GPU acceleration, call
     * enableCDGPUAcceleration() before calculateLeafArea().
     * \param[in] context Pointer to the Helios context
     */
    [[deprecated("Use calculateLeafArea() instead. GPU functionality is now provided by the CollisionDetection plugin.")]]
    void calculateLeafAreaGPU(helios::Context *context);

    //! Calculate the leaf area for each grid volume (DEPRECATED - use calculateLeafArea)
    /**
     * \deprecated This function has been renamed to calculateLeafArea(). The GPU-specific implementation has been replaced with CollisionDetection plugin integration. Use calculateLeafArea() instead. For GPU acceleration, call
     * enableCDGPUAcceleration() before calculateLeafArea().
     * \param[in] context Pointer to the Helios context
     * \param[in] min_voxel_hits Minimum number of beams that must have entered a voxel (see \ref getCellBeamCount()) for its leaf area to be inverted; voxels with fewer beams are assigned zero leaf area
     */
    [[deprecated("Use calculateLeafArea(context, min_voxel_hits) instead. GPU functionality is now provided by the CollisionDetection plugin.")]]
    void calculateLeafAreaGPU(helios::Context *context, int min_voxel_hits);

    //! Enable GPU acceleration in CollisionDetection plugin
    void enableGPUAcceleration();

    //! Disable GPU acceleration in CollisionDetection plugin (use CPU/OpenMP only)
    void disableGPUAcceleration();

    //! Check whether a CUDA-capable GPU is available for acceleration
    /** Returns true only if the CollisionDetection plugin was compiled with CUDA support, a
        CUDA device is present at runtime, and the GPU path is not disabled via the
        HELIOS_NO_GPU environment variable. Reports capability; use isGPUAccelerationEnabled()
        to query whether GPU acceleration is currently toggled on. */
    [[nodiscard]] bool isGPUAvailable() const;

    //! Check whether GPU acceleration is currently enabled
    [[nodiscard]] bool isGPUAccelerationEnabled() const;

    //! Determine which grid cell each hit point resides in
    void calculateHitGridCell();

    // -------- RECONSTRUCTION --------- //

    //! Perform a leaf reconstruction based on texture-masked Patches within each gridcell.  The reconstruction produces Patches for each reconstructed leaf surface, with leaf size automatically estimated algorithmically.
    /**
     * \param[in] minimum_leaf_group_area Minimum allowable area of leaf triangular fill groups. Leaf fill groups with total areas less than minimum_leaf_group_area are not considered in the reconstruction.
     * \param[in] maximum_leaf_group_area Maximum area of leaf triangular fill groups. Leaf fill groups with total areas greater than maximum_leaf_group_area are not considered in the reconstruction.
     * \param[in] leaf_aspect_ratio Ratio of length of leaf along midrib to with of leaf perpendicular to leaf midrib.  This will generally be the length/width of leaf mask.
     * \param[in] mask_file Path to PNG image file to be used with Alpha Mask.
     * \note The leaves of each grid cell are given the leaf area that \ref calculateLeafArea() measured in it, by adding or removing leaves at random. Calling this again replaces the earlier reconstruction.
     */
    void leafReconstructionAlphaMask(float minimum_leaf_group_area, float maximum_leaf_group_area, float leaf_aspect_ratio, const char *mask_file);

    //! Perform a leaf reconstruction based on texture-masked Patches within each gridcell.  The reconstruction produces Patches for each reconstructed leaf surface, with leaf size set to a constant value.
    /**
     * \param[in] minimum_leaf_group_area Minimum allowable area of leaf triangular fill groups. Leaf fill groups with total areas less than minimum_leaf_group_area are not considered in the reconstruction.
     * \param[in] maximum_leaf_group_area Maximum area of leaf triangular fill groups. Leaf fill groups with total areas greater than maximum_leaf_group_area are not considered in the reconstruction.
     * \param[in] leaf_aspect_ratio Ratio of length of leaf along midrib to with of leaf perpendicular to leaf midrib.  This will generally be the length/width of leaf mask.
     * \param[in] leaf_length_constant Constant length of all reconstructed leaves. Must be positive.
     * \param[in] mask_file Path to PNG image file to be used with Alpha Mask.
     * \note The leaves of each grid cell are given the leaf area that \ref calculateLeafArea() measured in it, by adding or removing leaves at random. Calling this again replaces the earlier reconstruction.
     */
    void leafReconstructionAlphaMask(float minimum_leaf_group_area, float maximum_leaf_group_area, float leaf_aspect_ratio, float leaf_length_constant, const char *mask_file);

    //! Reconstruct the trunk of the tree. In order to do this, you must specify the center and size of a rectangular box that encompasses the tree trunk. This routine will then try to find the largest continuous triangle group, which is assumed to
    //! correspond to the trunk.
    /**
     * \param[in] box_center (x,y,z) coordinates of the center of a rectangular box that encompasses the tree trunk.
     * \param[in] box_size Dimension of the trunk box in the x-, y-, and z- directions.
     * \param[in] Lmax maximum dimension of triangles (see also triangulateHitPoints()).
     * \param[in] max_aspect_ratio Maximum allowable aspect ratio of triangles (see also triangulateHitPoints())
     */
    void trunkReconstruction(const helios::vec3 &box_center, const helios::vec3 &box_size, float Lmax, float max_aspect_ratio);

    //! Read a TreeQSM cylinder file and add tube objects to the context for each branch
    /**
     * \param[in] context Pointer to the Helios context where tube objects will be added.
     * \param[in] filename Path to the TreeQSM cylinder text file.
     * \param[in] radial_subdivisions Number of radial subdivisions for the tube objects.
     * \param[in] texture_file Optional path to texture image file for the tube objects. If empty, tubes will be colored red.
     * \return Vector of tube object IDs that were created.
     */
    std::vector<uint> loadTreeQSM(helios::Context *context, const std::string &filename, uint radial_subdivisions, const std::string &texture_file = "");

    //! Read a TreeQSM cylinder file and add tube objects to the context for each branch with colormap-based coloring
    /**
     * \param[in] context Pointer to the Helios context where tube objects will be added.
     * \param[in] filename Path to the TreeQSM cylinder text file.
     * \param[in] radial_subdivisions Number of radial subdivisions for the tube objects.
     * \param[in] colormap_name Name of the Helios colormap to use for coloring branches (e.g., "hot", "cool", "rainbow").
     * \return Vector of tube object UUIDs that were created.
     * \note Each branch will be colored with a color randomly sampled from the colormap based on the branch ID.
     */
    std::vector<uint> loadTreeQSMColormap(helios::Context *context, const std::string &filename, uint radial_subdivisions, const std::string &colormap_name);

    //! Delete hitpoints that do not pass through / intersect the voxel grid
    /**
     * \param[in] source the scan index
     */
    void cropBeamsToGridAngleRange(uint source);

    //! find the indices of the peaks of a vector of floats
    /**
     * \param[in] signal the signal we want to detect peaks in
     */
    std::vector<uint> peakFinder(std::vector<float> signal);
};

bool sortcol0(const std::vector<double> &v0, const std::vector<double> &v1);

bool sortcol1(const std::vector<double> &v0, const std::vector<double> &v1);

#endif
