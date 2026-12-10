/** \file "PathTracerRayBackend.cpp" Ray queries of the Visualizer's path tracer.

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

#include "PathTracerRayBackend.h"
#include "CollisionDetection.h"

using namespace helios;

namespace {

    class CollisionDetectionRayBackend final : public PathTracerRayBackend {
    public:
        explicit CollisionDetectionRayBackend(Context *context) : context(context) {
            if (context == nullptr) {
                helios_runtime_error("ERROR (createCollisionDetectionRayBackend): The Context pointer is null.");
            }
        }

        void build(const std::vector<uint> &UUIDs) override {
            if (UUIDs.empty()) {
                // buildBVH() with an empty list would take every primitive in the Context
                helios_runtime_error("ERROR (PathTracerRayBackend::build): The scene has no primitives to trace.");
            }
            collision = std::make_unique<CollisionDetection>(context);
            collision->disableMessages();
            collision->disableGPUAcceleration(); // CPU-only, so that a render is the same with and without a GPU
            collision->disableAutomaticBVHRebuilds();
            collision->buildBVH(UUIDs);
        }

        void traceNearest(const vec3 *origins, const vec3 *directions, size_t count, float *distance, vec3 *normal, uint *UUID) override {
            requireBuilt("traceNearest");
            collision->castRaysSoA(origins, directions, count, -1.f, distance, normal, UUID);
        }

        void traceOccluded(const vec3 *origins, const vec3 *directions, size_t count, uint8_t *occluded) override {
            requireBuilt("traceOccluded");
            collision->castOcclusionRaysSoA(origins, directions, count, -1.f, occluded);
        }

    private:
        void requireBuilt(const char *query) const {
            if (collision == nullptr) {
                helios_runtime_error(std::string("ERROR (PathTracerRayBackend::") + query + "): build() has not been called, so there is no scene to trace.");
            }
        }

        Context *context;
        std::unique_ptr<CollisionDetection> collision;
    };

} // namespace

std::unique_ptr<PathTracerRayBackend> helios::createCollisionDetectionRayBackend(Context *context) {
    return std::make_unique<CollisionDetectionRayBackend>(context);
}
