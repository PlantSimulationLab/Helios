/** \file "PathTracerCache.h" What the Visualizer keeps between path-traced renders (internal header).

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

#ifndef HELIOS_VISUALIZER_PATHTRACERCACHE_H
#define HELIOS_VISUALIZER_PATHTRACERCACHE_H

#include "NishitaSky.h"
#include "PathTracer.h"

namespace helios {

    //! What the Visualizer keeps from one path-traced render to the next, so that a render of an unchanged scene or sky does not rebuild them
    struct PathTracerCache {
        //! Render backend for the Visualizer's Context, which keeps its acceleration structure (see PathTracerBackend::setSceneData()); null before the first render
        std::unique_ptr<PathTracerBackend> backend;
        //! Device the backend was made for
        PathTracerDevice backend_device = PathTracerDevice::AUTO;
        //! How the backend was asked to trace rays
        PathTracerTraversal backend_traversal = PathTracerTraversal::AUTO;
        //! Builder of the scene data, which keeps the decoded textures and the geometry generation between renders
        std::unique_ptr<PathTracerSceneBuilder> scene_builder;
        //! Context the backend and builder were made for
        const Context *tracer_context = nullptr;
        //! Name of the device of the last render, empty before the first
        std::string last_device;
        //! Whether sky and sky_parameters hold a computed physical sky
        bool sky_valid = false;
        //! Parameters the sky was computed with
        NishitaSkyParameters sky_parameters;
        //! The physical sky for sky_parameters
        NishitaSky sky;
    };

    //! Whether two sets of physical-sky parameters give the same sky (every field equal)
    [[nodiscard]] inline bool sameNishitaSkyParameters(const NishitaSkyParameters &a, const NishitaSkyParameters &b) {
        return a.sun_direction == b.sun_direction && a.strength == b.strength && a.sun_intensity == b.sun_intensity && a.sun_disc == b.sun_disc && a.sun_angular_diameter_degrees == b.sun_angular_diameter_degrees && a.altitude == b.altitude &&
               a.air_density == b.air_density && a.dust_density == b.dust_density && a.ozone_density == b.ozone_density && a.ground_albedo == b.ground_albedo && a.map_width == b.map_width;
    }

} // namespace helios

#endif
