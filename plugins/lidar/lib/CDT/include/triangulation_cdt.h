/** \file "triangulation_cdt.h" Adapter exposing the CDT library through an
    s_hull_pro-compatible interface for the Helios LiDAR plug-in.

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

#ifndef HELIOS_LIDAR_TRIANGULATION_CDT_H
#define HELIOS_LIDAR_TRIANGULATION_CDT_H

#include "CDT.h"

#include <algorithm>
#include <new>
#include <vector>

// ---------------------------------------------------------------------------
// Minimal point/triangle types and de-duplication.
//
// These were historically provided by the s_hull_pro library (now removed).
// LiDAR.cpp only uses Shx.{id,r,c}, Triad.{a,b,c}, and de_duplicate(), so the
// minimal definitions are kept here alongside the CDT adapter. The names and
// field semantics are preserved so the call sites in LiDAR.cpp are unchanged.
// ---------------------------------------------------------------------------

/// 2D input point: id is the caller's index, (r,c) are the 2D coordinates
/// (zenith, azimuth) to triangulate.
struct Shx {
    int id = -1;
    float r = 0.f, c = 0.f;
};

/// Triangle as three vertex indices (a,b,c) into the input point vector.
struct Triad {
    int a = 0, b = 0, c = 0;
};

/// Helper used only by de_duplicate() to sort points by (r,c).
struct Dupex {
    int id;
    float r, c;
};

inline bool operator<(const Dupex &a, const Dupex &b) {
    // By r, then c, then position in the input. The comparison is exact: duplicates are points whose coordinates are
    // equal, and an order that also treated nearly equal r as equal was not a consistent one (a < b and b < c did not
    // give a < c), so a sort by it could leave equal points apart. Ordering equal points by their position in the
    // input makes the copy that is kept independent of the sort.
    if (a.r != b.r)
        return a.r < b.r;
    if (a.c != b.c)
        return a.c < b.c;
    return a.id < b.id;
}

/// Remove duplicate points (identical r and c) from \p pts in place, keeping the order of the rest.
/// Of the points that share coordinates, the one that comes first in \p pts is kept. The points that remain keep
/// their \c id, which is how a caller finds what each one was after the removal has shifted their positions.
/// \param[in,out] pts  Points; duplicates are erased.
/// \param[out]    outx Positions in the original \p pts that were removed, in ascending order.
/// \return Number of removed points.
inline int de_duplicate(std::vector<Shx> &pts, std::vector<int> &outx) {

    int nump = (int) pts.size();
    std::vector<Dupex> dpx;
    dpx.reserve(pts.size());
    Dupex d;
    for (int k = 0; k < nump; k++) {
        d.r = pts[k].r;
        d.c = pts[k].c;
        d.id = k;
        dpx.push_back(d);
    }

    std::sort(dpx.begin(), dpx.end());

    for (int k = 0; k < nump - 1; k++) {
        if (dpx[k].r == dpx[k + 1].r && dpx[k].c == dpx[k + 1].c) {
            outx.push_back(dpx[k + 1].id);
        }
    }

    if (outx.size() == 0)
        return (0);

    std::sort(outx.begin(), outx.end());

    // One pass over the points, closing the gaps the removed ones leave. Erasing them one at a time moved the whole
    // tail of the array for each duplicate, which took time quadratic in their number.
    int nx = (int) outx.size();
    size_t next_removed = 0, kept = 0;
    for (int k = 0; k < nump; k++) {
        if (next_removed < outx.size() && outx[next_removed] == k) {
            next_removed++;
            continue;
        }
        pts[kept++] = pts[k];
    }
    pts.resize(kept);

    return (nx);
}

/**
 * \brief Compute a 2D Delaunay triangulation of \p pts using the CDT library.
 *
 * The i-th point in \p pts maps to input index i, and the returned Triad
 * vertex indices (a/b/c) are indices back into \p pts, so the
 * Delaunay_inds.at(triad.a) mapping in LiDAR.cpp is straightforward.
 *
 * This function does NOT de-duplicate internally -- de-duplication is performed
 * by the caller (de_duplicate()) prior to this call, preserving the
 * pts[i] <-> caller-index correspondence. CDT throws on duplicate/degenerate
 * input, and on running out of memory; such exceptions are passed on to the
 * caller, so that a scan that could not be tessellated is reported as an error
 * rather than left out of the triangulation. Coordinates must be finite.
 *
 * \param[in,out] pts Points to triangulate. Shx.r is used as the x-coordinate
 *                    (zenith) and Shx.c as the y-coordinate (azimuth). The points
 *                    are consumed: the vector is emptied and its storage released
 *                    once the coordinates have been copied, so that it is not
 *                    held alongside the tessellation.
 * \param[out] triads Resulting triangles (a/b/c vertex indices into \p pts as it
 *                    was passed in).
 * \return 1 on success, 0 if there are fewer than three points (nothing to triangulate).
 */
inline int triangulate_CDT(std::vector<Shx> &pts, std::vector<Triad> &triads) {

    triads.clear();

    // CDT requires at least 3 points to form a triangle.
    if (pts.size() < 3) {
        return 0;
    }

    CDT::Triangulation<float> cdt;

    std::vector<CDT::V2d<float>> verts;
    verts.reserve(pts.size());
    for (const Shx &p: pts) {
        // s_hull uses (r=zenith, c=azimuth) as the 2D coordinates.
        verts.push_back(CDT::V2d<float>(p.r, p.c));
    }
    std::vector<Shx>().swap(pts);

    cdt.insertVertices(verts);

    // insertVertices copies the coordinates into CDT's own internal vertex
    // buffer, so this local copy is dead from here on. Release it before the
    // (potentially large) triangle extraction below to lower peak memory.
    std::vector<CDT::V2d<float>>().swap(verts);

    cdt.eraseSuperTriangle();

    // After eraseSuperTriangle(), CDT subtracts the super-triangle vertex
    // offset, so triangle vertex indices reference the original input
    // order (index i == pts[i]).
    triads.reserve(cdt.triangles.size());
    for (const CDT::Triangle &t: cdt.triangles) {
        Triad tri;
        tri.a = static_cast<int>(t.vertices[0]);
        tri.b = static_cast<int>(t.vertices[1]);
        tri.c = static_cast<int>(t.vertices[2]);
        triads.push_back(tri);
    }

    return 1;
}

#endif // HELIOS_LIDAR_TRIANGULATION_CDT_H
