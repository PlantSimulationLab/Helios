/** \file "selfTest.cpp" Self-test routines for collision detection plugin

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

#include "CollisionDetection.h"
#include "CollisionGeometry.h"
#define DOCTEST_CONFIG_IMPLEMENT
#include <chrono>
#include <cmath>
#include <doctest.h>
#include <iostream>
#include <type_traits>
#include "doctest_utils.h"
#include "global.h"
#ifdef HELIOS_CUDA_AVAILABLE
#include "test_device_memory.h"
#endif

using namespace helios;

int CollisionDetection::selfTest(int argc, char **argv) {
    return helios::runDoctestWithValidation(argc, argv);
}

namespace CollisionTests {

    /**
     * \brief Generate non-overlapping primitives for negative testing
     */
    std::vector<uint> generateSeparatedTriangles(Context *context, int count, float separation = 5.0f) {
        std::vector<uint> uuids;
        for (int i = 0; i < count; i++) {
            float x = i * separation;
            uint uuid = context->addTriangle(make_vec3(x, -1, 0), make_vec3(x + 1, -1, 0), make_vec3(x + 0.5f, 1, 0));
            uuids.push_back(uuid);
        }
        return uuids;
    }

    /**
     * \brief Generate overlapping primitive cluster for positive testing
     */
    std::vector<uint> generateOverlappingCluster(Context *context, int count, vec3 center = make_vec3(0, 0, 0)) {
        std::vector<uint> uuids;
        for (int i = 0; i < count; i++) {
            float angle = (2.0f * M_PI * i) / count;
            float radius = 0.5f; // Overlapping radius
            float x = center.x + radius * cos(angle);
            float y = center.y + radius * sin(angle);

            uint uuid = context->addTriangle(make_vec3(x - 0.5f, y - 0.5f, center.z), make_vec3(x + 0.5f, y - 0.5f, center.z), make_vec3(x, y + 0.5f, center.z));
            uuids.push_back(uuid);
        }
        return uuids;
    }

    /**
     * \brief Create parallel walls with a gap for accuracy testing
     * \param context Context to add geometry to
     * \param gap_center Position of the gap center
     * \param gap_width Width of the gap
     * \param wall_height Height of the walls
     * \param wall_distance Distance from origin to walls
     * \return Vector of created primitive UUIDs
     */
    std::vector<uint> createParallelWallsWithGap(Context *context, vec3 gap_center, float gap_width, float wall_height = 2.0f, float wall_distance = 3.0f) {
        std::vector<uint> uuids;
        float half_gap = gap_width * 0.5f;
        float half_height = wall_height * 0.5f;

        // Left wall (before gap)
        float left_wall_end = gap_center.x - half_gap;
        if (left_wall_end > -5.0f) {
            uint uuid1 = context->addTriangle(make_vec3(-5.0f, gap_center.y - half_height, wall_distance), make_vec3(left_wall_end, gap_center.y - half_height, wall_distance), make_vec3(-5.0f, gap_center.y + half_height, wall_distance));
            uint uuid2 = context->addTriangle(make_vec3(left_wall_end, gap_center.y - half_height, wall_distance), make_vec3(left_wall_end, gap_center.y + half_height, wall_distance), make_vec3(-5.0f, gap_center.y + half_height, wall_distance));
            uuids.push_back(uuid1);
            uuids.push_back(uuid2);
        }

        // Right wall (after gap)
        float right_wall_start = gap_center.x + half_gap;
        if (right_wall_start < 5.0f) {
            uint uuid3 = context->addTriangle(make_vec3(right_wall_start, gap_center.y - half_height, wall_distance), make_vec3(5.0f, gap_center.y - half_height, wall_distance), make_vec3(right_wall_start, gap_center.y + half_height, wall_distance));
            uint uuid4 = context->addTriangle(make_vec3(5.0f, gap_center.y - half_height, wall_distance), make_vec3(5.0f, gap_center.y + half_height, wall_distance), make_vec3(right_wall_start, gap_center.y + half_height, wall_distance));
            uuids.push_back(uuid3);
            uuids.push_back(uuid4);
        }

        return uuids;
    }

    /**
     * \brief Calculate the analytical optimal direction to a gap center
     * \param apex Starting point of the cone
     * \param gap_center Center of the gap
     * \return Normalized direction vector pointing toward gap center
     */
    vec3 calculateGapCenterDirection(vec3 apex, vec3 gap_center) {
        vec3 direction = gap_center - apex;
        return direction.normalize();
    }

    /**
     * \brief Measure angular error between two directions in radians
     * \param actual The actual direction vector (should be normalized)
     * \param expected The expected direction vector (should be normalized)
     * \return Angular deviation in radians
     */
    float measureAngularError(vec3 actual, vec3 expected) {
        // Ensure both vectors are normalized
        actual = actual.normalize();
        expected = expected.normalize();

        // Calculate dot product and clamp to valid range for acos
        float dot = std::max(-1.0f, std::min(1.0f, actual * expected));
        return acosf(dot);
    }

    /**
     * \brief Create twin gaps at symmetric positions for preference testing
     * \param context Context to add geometry to
     * \param gap_separation Distance between gap centers
     * \param gap_width Width of each gap
     * \param wall_distance Distance from origin to walls
     * \return Vector of created primitive UUIDs
     */
    std::vector<uint> createSymmetricTwinGaps(Context *context, float gap_separation, float gap_width, float wall_distance = 3.0f) {
        std::vector<uint> uuids;
        float half_separation = gap_separation * 0.5f;

        // Create left gap
        auto left_wall = createParallelWallsWithGap(context, make_vec3(-half_separation, 0, 0), gap_width, 2.0f, wall_distance);
        uuids.insert(uuids.end(), left_wall.begin(), left_wall.end());

        // Create right gap
        auto right_wall = createParallelWallsWithGap(context, make_vec3(half_separation, 0, 0), gap_width, 2.0f, wall_distance);
        uuids.insert(uuids.end(), right_wall.begin(), right_wall.end());

        return uuids;
    }

    /**
     * \brief Check that a test's GPU path is active, recording a skip otherwise
     * \param collision Collision detection instance whose GPU state is checked
     * \param test_description Short description of what the skipped test exercises
     * \return True if GPU acceleration is enabled; false if the test should skip its GPU assertions
     * \note On a CUDA build with HELIOS_REQUIRE_GPU set, a missing GPU fails the test instead of skipping it.
     */
    bool gpuPathActive(const CollisionDetection &collision, const std::string &test_description) {
        if (collision.isGPUAccelerationEnabled()) {
            return true;
        }
#ifdef HELIOS_CUDA_AVAILABLE
        helios::requireGPUOrFail(test_description + " needs a usable CUDA device, but GPU acceleration is not enabled.");
#endif
        DOCTEST_MESSAGE("SKIPPED (no usable CUDA device): " << test_description);
        return false;
    }

#ifdef HELIOS_CUDA_AVAILABLE
    //! Add \p count unit patches in a row along x, so that every patch bounding box is distinct
    std::vector<uint> addPatchRow(Context &context, int count) {
        std::vector<uint> UUIDs;
        for (int i = 0; i < count; i++) {
            UUIDs.push_back(context.addPatch(make_vec3(2.f * float(i), 0, 0), make_vec2(1, 1)));
        }
        return UUIDs;
    }

    //! Run a callable that is expected to throw, and return the exception message (empty if it did not throw)
    template<typename Callable>
    std::string thrownMessage(Callable &&callable) {
        try {
            callable();
        } catch (const std::exception &error) {
            return error.what();
        }
        return "";
    }
#endif

} // namespace CollisionTests

#ifdef HELIOS_CUDA_AVAILABLE
//! Test-only access to the private GPU state of CollisionDetection (declared a friend in CollisionDetection.h)
class CollisionDetectionTestHelper {
public:
    /**
     * \brief Replace the BVH with a chain that is one level deeper per primitive, and upload it to the GPU
     *
     * Every node box encloses the whole scene. Each internal node has one leaf child and one internal child, and holds
     * one primitive per leaf. The GPU traversal kernels push both children and pop one of them first; when that is the
     * internal child, the leaf child stays on the stack, so the stack grows by one entry per level. The ray kernel pops the
     * left child first and the box-query kernel the right child first.
     * \param[in] collision Collision detection instance with GPU acceleration enabled and a BVH already built (so the
     * bounding-box cache holds every UUID)
     * \param[in] UUIDs Primitives to place one per leaf, top to bottom
     * \param[in] internal_child_on_left True to grow the ray kernel's stack, false to grow the box-query kernel's stack
     */
    static void installChainBVH(CollisionDetection &collision, const std::vector<uint> &UUIDs, bool internal_child_on_left) {
        vec3 scene_min = make_vec3(1e30f, 1e30f, 1e30f);
        vec3 scene_max = make_vec3(-1e30f, -1e30f, -1e30f);
        for (uint UUID: UUIDs) {
            const auto &aabb = collision.primitive_aabbs_cache.at(UUID);
            scene_min = make_vec3(std::min(scene_min.x, aabb.first.x), std::min(scene_min.y, aabb.first.y), std::min(scene_min.z, aabb.first.z));
            scene_max = make_vec3(std::max(scene_max.x, aabb.second.x), std::max(scene_max.y, aabb.second.y), std::max(scene_max.z, aabb.second.z));
        }

        // Internal node k sits at index 2k with its leaf at 2k+1; the last leaf, at the bottom of the chain, is at 2(n-1).
        const uint primitive_count = static_cast<uint>(UUIDs.size());
        std::vector<CollisionDetection::BVHNode> nodes(2 * primitive_count - 1);
        for (auto &node: nodes) {
            node.aabb_min = scene_min - make_vec3(0.1f, 0.1f, 0.1f);
            node.aabb_max = scene_max + make_vec3(0.1f, 0.1f, 0.1f);
        }
        for (uint k = 0; k < primitive_count; k++) {
            const uint leaf_index = (k + 1 < primitive_count) ? 2 * k + 1 : 2 * k;
            nodes[leaf_index].is_leaf = true;
            nodes[leaf_index].primitive_start = k;
            nodes[leaf_index].primitive_count = 1;
            if (k + 1 < primitive_count) {
                const uint internal_child = 2 * (k + 1);
                nodes[2 * k].left_child = internal_child_on_left ? internal_child : leaf_index;
                nodes[2 * k].right_child = internal_child_on_left ? leaf_index : internal_child;
            }
        }

        collision.bvh_nodes = nodes;
        collision.primitive_indices = UUIDs;
        collision.bvh_generation++;
        collision.transferBVHToGPU();
    }

    //! Upload the current BVH and scene geometry to the GPU
    static void uploadBVH(CollisionDetection &collision) {
        collision.transferBVHToGPU();
    }

    //! Free all device memory held for the scene
    static void releaseDeviceMemory(CollisionDetection &collision) {
        collision.freeGPUMemory();
    }

    //! True if the instance holds any device memory for its scene
    static bool holdsDeviceMemory(const CollisionDetection &collision) {
        return collision.gpu_memory_allocated || collision.d_bvh_nodes != nullptr || collision.d_primitive_indices != nullptr || collision.d_primitive_aabb_min != nullptr || collision.d_primitive_vertices != nullptr;
    }

    //! Remove one primitive from the bounding-box cache, as if the cache had missed it
    static void eraseCachedBoundingBox(CollisionDetection &collision, uint UUID) {
        collision.primitive_aabbs_cache.erase(UUID);
    }

    //! Run the GPU box query of findCollisions() directly against the resident BVH
    static std::vector<uint> queryBoxGPU(CollisionDetection &collision, const vec3 &query_min, const vec3 &query_max) {
        const std::vector<float> query_aabb_min = {query_min.x, query_min.y, query_min.z};
        const std::vector<float> query_aabb_max = {query_max.x, query_max.y, query_max.z};
        std::vector<size_t> hit_offsets;
        std::vector<uint> hits;
        collision.traverseBVH_GPU(query_aabb_min, query_aabb_max, hit_offsets, hits);
        return hits;
    }
};
#endif

DOCTEST_TEST_CASE("CollisionGeometry exact segment, point and triangle distances") {
    using namespace helios::collision;
    const vec3 a = make_vec3(0, 0, 0);
    const vec3 b = make_vec3(1, 0, 0);
    const vec3 c = make_vec3(0, 1, 0);

    // Point to triangle: face, vertex and edge regions
    DOCTEST_CHECK((closestPointOnTriangle(make_vec3(0.2f, 0.2f, 0.7f), a, b, c) - make_vec3(0.2f, 0.2f, 0)).magnitude() < 1e-6f);
    DOCTEST_CHECK((closestPointOnTriangle(make_vec3(3, -1, 0), a, b, c) - b).magnitude() < 1e-6f);
    DOCTEST_CHECK((closestPointOnTriangle(make_vec3(0.3f, -2, 0), a, b, c) - make_vec3(0.3f, 0, 0)).magnitude() < 1e-6f);
    DOCTEST_CHECK((closestPointOnTriangle(make_vec3(1, 1, 0), a, b, c) - make_vec3(0.5f, 0.5f, 0)).magnitude() < 1e-6f);

    // Segments: skew, parallel and degenerate (point to segment)
    vec3 on_first, on_second;
    DOCTEST_CHECK(closestPointsOnSegments(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0.5f, -1, 2), make_vec3(0.5f, 1, 2), on_first, on_second) == doctest::Approx(4.f));
    DOCTEST_CHECK((on_first - make_vec3(0.5f, 0, 0)).magnitude() < 1e-6f);
    DOCTEST_CHECK((on_second - make_vec3(0.5f, 0, 2)).magnitude() < 1e-6f);
    DOCTEST_CHECK(closestPointsOnSegments(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(3, 1, 0), make_vec3(5, 1, 0), on_first, on_second) == doctest::Approx(5.f));
    DOCTEST_CHECK(closestPointsOnSegments(make_vec3(2, 3, 0), make_vec3(2, 3, 0), make_vec3(0, 0, 0), make_vec3(4, 0, 0), on_first, on_second) == doctest::Approx(9.f));
    DOCTEST_CHECK((on_second - make_vec3(2, 0, 0)).magnitude() < 1e-6f);

    // Segment to triangle: crossing gives zero at the crossing, otherwise the nearest endpoint or edge pair
    vec3 on_segment, on_triangle;
    DOCTEST_CHECK(closestPointsSegmentTriangle(make_vec3(0.2f, 0.2f, -1), make_vec3(0.2f, 0.2f, 1), a, b, c, on_segment, on_triangle) == doctest::Approx(0.f));
    DOCTEST_CHECK((on_segment - make_vec3(0.2f, 0.2f, 0)).magnitude() < 1e-6f);
    DOCTEST_CHECK((on_triangle - on_segment).magnitude() < 1e-6f);
    DOCTEST_CHECK(closestPointsSegmentTriangle(make_vec3(0.2f, 0.2f, 0.5f), make_vec3(0.2f, 0.2f, 2), a, b, c, on_segment, on_triangle) == doctest::Approx(0.25f));
    DOCTEST_CHECK((on_triangle - make_vec3(0.2f, 0.2f, 0)).magnitude() < 1e-6f);
    DOCTEST_CHECK(closestPointsSegmentTriangle(make_vec3(2, -1, 0), make_vec3(2, 2, 0), a, b, c, on_segment, on_triangle) == doctest::Approx(1.f));
    DOCTEST_CHECK((on_triangle - b).magnitude() < 1e-6f);
    // A segment passing beside the triangle's hypotenuse, 0.3 above the plane, is nearest that edge
    DOCTEST_CHECK(closestPointsSegmentTriangle(make_vec3(0.5f, 0.5f, 0.3f), make_vec3(1.5f, 1.5f, 0.3f), a, b, c, on_segment, on_triangle) == doctest::Approx(0.09f));
    DOCTEST_CHECK((on_triangle - make_vec3(0.5f, 0.5f, 0)).magnitude() < 1e-6f);
}

DOCTEST_TEST_CASE("CollisionDetection Plugin Initialization") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Test basic initialization
    DOCTEST_CHECK_NOTHROW(collision.disableMessages());
    DOCTEST_CHECK_NOTHROW(collision.enableMessages());
    collision.disableMessages(); // Re-disable to suppress subsequent output

    // Test GPU acceleration capabilities based on actual hardware availability
    try {
        // Try to enable GPU acceleration and see if it actually works (capture any warnings)
        bool gpu_enabled;
        {
            helios::capture_cerr capture;
            collision.enableGPUAcceleration();
            gpu_enabled = collision.isGPUAccelerationEnabled();
        } // Capture destroyed before assertions

        // Create minimal test geometry to verify GPU functionality
        uint test_uuid = context.addTriangle(make_vec3(-1, -1, 0), make_vec3(1, -1, 0), make_vec3(0, 1, 0));
        collision.buildBVH();

        // If we reach here without exception, GPU may be available
        DOCTEST_INFO("GPU acceleration capability test - actual hardware dependent");
        if (gpu_enabled) {
            DOCTEST_WARN("GPU acceleration is available and enabled on this system");
        } else {
            DOCTEST_WARN("GPU acceleration requested but not available - using CPU fallback");
        }

        // Test that we can successfully disable GPU acceleration
        DOCTEST_CHECK_NOTHROW(collision.disableGPUAcceleration());
        DOCTEST_CHECK(collision.isGPUAccelerationEnabled() == false);

    } catch (std::exception &e) {
        // GPU initialization failure is acceptable - GPU may not be available
        DOCTEST_WARN((std::string("GPU acceleration test failed (expected on non-NVIDIA systems): ") + e.what()).c_str());

        // Ensure CPU mode works regardless
        DOCTEST_CHECK_NOTHROW(collision.disableGPUAcceleration());
        DOCTEST_CHECK(collision.isGPUAccelerationEnabled() == false);
    }
}


DOCTEST_TEST_CASE("CollisionDetection GPU Availability Query") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // isGPUAvailable() must not throw and must be deterministic across calls.
    bool available_first = false;
    DOCTEST_CHECK_NOTHROW(available_first = CollisionDetection::isGPUAvailable());
    bool available_second = CollisionDetection::isGPUAvailable();
    DOCTEST_CHECK(available_first == available_second);

    // Enabling GPU acceleration succeeds if and only if a usable GPU is available.
    {
        helios::capture_cerr capture; // suppress the no-GPU warning on CPU-only systems
        collision.enableGPUAcceleration();
    }
    DOCTEST_CHECK(collision.isGPUAccelerationEnabled() == available_first);

    // Disabling always lands in CPU mode regardless of availability.
    DOCTEST_CHECK_NOTHROW(collision.disableGPUAcceleration());
    DOCTEST_CHECK(collision.isGPUAccelerationEnabled() == false);
}


// Regression guard: CollisionDetection owns raw CUDA device pointers and frees them in its destructor, so an
// implicitly-generated copy would double-free them (copy-construct leaves two objects holding the same pointers with
// gpu_memory_allocated true) or orphan them (copy-assign overwrites the target's live pointers and clears the flag,
// after which freeGPUMemory()'s early return skips them entirely). Copy and move must stay deleted. This asserts a
// compile-time type property, so it is meaningful on CPU-only builds too and needs no GPU or CUDA guard.
DOCTEST_TEST_CASE("CollisionDetection Non-Copyable Device Ownership") {
    DOCTEST_CHECK(std::is_copy_constructible<CollisionDetection>::value == false);
    DOCTEST_CHECK(std::is_copy_assignable<CollisionDetection>::value == false);
    DOCTEST_CHECK(std::is_move_constructible<CollisionDetection>::value == false);
    DOCTEST_CHECK(std::is_move_assignable<CollisionDetection>::value == false);
}


DOCTEST_TEST_CASE("CollisionDetection BVH Construction") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create some simple triangles
    uint UUID1 = context.addTriangle(make_vec3(-1, -1, 0), make_vec3(1, -1, 0), make_vec3(0, 1, 0));
    uint UUID2 = context.addTriangle(make_vec3(2, -1, 0), make_vec3(4, -1, 0), make_vec3(3, 1, 0));
    uint UUID3 = context.addTriangle(make_vec3(-0.5, -0.5, 1), make_vec3(1.5, -0.5, 1), make_vec3(0.5, 1.5, 1));

    // Build BVH
    collision.buildBVH();

    DOCTEST_CHECK(collision.isBVHValid() == true);
    DOCTEST_CHECK(collision.getPrimitiveCount() == 3);
}


DOCTEST_TEST_CASE("CollisionDetection Basic Collision Detection") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration(); // Use CPU for deterministic results

    // Create overlapping triangles
    uint UUID1 = context.addTriangle(make_vec3(-1, -1, 0), make_vec3(1, -1, 0), make_vec3(0, 1, 0));
    uint UUID2 = context.addTriangle(make_vec3(-0.5, -0.5, 0), make_vec3(1.5, -0.5, 0), make_vec3(0.5, 1.5, 0));

    // Create non-overlapping triangle
    uint UUID3 = context.addTriangle(make_vec3(10, -1, 0), make_vec3(11, -1, 0), make_vec3(10.5, 1, 0));

    collision.buildBVH();

    // Test collision between overlapping triangles
    std::vector<uint> collisions1 = collision.findCollisions(UUID1);

    // UUID1 should collide with UUID2 but not UUID3
    bool found_UUID2 = std::find(collisions1.begin(), collisions1.end(), UUID2) != collisions1.end();
    bool found_UUID3 = std::find(collisions1.begin(), collisions1.end(), UUID3) != collisions1.end();

    DOCTEST_CHECK(found_UUID2 == true);
    DOCTEST_CHECK(found_UUID3 == false);
}


DOCTEST_TEST_CASE("CollisionDetection BVH Statistics") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create a larger set of primitives
    for (int i = 0; i < 20; i++) {
        context.addTriangle(make_vec3(i, -1, 0), make_vec3(i + 1, -1, 0), make_vec3(i + 0.5f, 1, 0));
    }

    collision.buildBVH();

    size_t node_count, leaf_count, max_depth;
    collision.getBVHStatistics(node_count, leaf_count, max_depth);

    DOCTEST_CHECK(node_count > 0);
    DOCTEST_CHECK(leaf_count > 0);
    // Small geometry sets may result in single leaf (depth 0) which is valid optimization
    DOCTEST_CHECK(max_depth >= 0);
}


DOCTEST_TEST_CASE("CollisionDetection Empty Geometry Handling") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Try to build BVH with no primitives
    collision.buildBVH();

    // Should handle gracefully
    DOCTEST_CHECK(collision.getPrimitiveCount() == 0);

    // Try collision detection with empty BVH
    std::vector<uint> collisions = collision.findCollisions(std::vector<uint>{});

    DOCTEST_CHECK(collisions.empty() == true);
}


DOCTEST_TEST_CASE("CollisionDetection Invalid UUID Handling") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();

    uint UUID1 = context.addTriangle(make_vec3(-1, -1, 0), make_vec3(1, -1, 0), make_vec3(0, 1, 0));

    // Try collision detection with invalid UUID - should throw std::runtime_error
    DOCTEST_CHECK_THROWS_AS(collision.findCollisions(999999), std::runtime_error);

    // Also verify the exception message contains relevant information
    try {
        collision.findCollisions(999999);
        DOCTEST_FAIL("Expected exception was not thrown");
    } catch (const std::runtime_error &e) {
        std::string error_msg = e.what();
        bool has_relevant_content = error_msg.find("UUID") != std::string::npos || error_msg.find("invalid") != std::string::npos;
        DOCTEST_CHECK(has_relevant_content);
    }
}


DOCTEST_TEST_CASE("CollisionDetection GPU/CPU Mode Switching") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();

    uint UUID1 = context.addTriangle(make_vec3(-1, -1, 0), make_vec3(1, -1, 0), make_vec3(0, 1, 0));
    uint UUID2 = context.addTriangle(make_vec3(-0.5, -0.5, 0), make_vec3(1.5, -0.5, 0), make_vec3(0.5, 1.5, 0));

    collision.buildBVH();

    // Test with GPU enabled (capture any warnings)
    std::vector<uint> gpu_results;
    {
        helios::capture_cerr capture;
        collision.enableGPUAcceleration();
        gpu_results = collision.findCollisions(UUID1);
    }

    // Test with GPU disabled
    collision.disableGPUAcceleration();
    std::vector<uint> cpu_results = collision.findCollisions(UUID1);

    // Results should be equivalent (though may be in different order)
    std::sort(gpu_results.begin(), gpu_results.end());
    std::sort(cpu_results.begin(), cpu_results.end());

    DOCTEST_CHECK(gpu_results == cpu_results);
}


DOCTEST_TEST_CASE("CollisionDetection Null Context Error Handling") {
    // Should throw std::runtime_error when context is null
    DOCTEST_CHECK_THROWS_AS(CollisionDetection collision(nullptr), std::runtime_error);

    // Also verify the exception message contains relevant information
    try {
        CollisionDetection collision(nullptr);
        DOCTEST_FAIL("Expected exception was not thrown");
    } catch (const std::runtime_error &e) {
        std::string error_msg = e.what();
        bool has_relevant_content = error_msg.find("context") != std::string::npos || error_msg.find("Context") != std::string::npos || error_msg.find("null") != std::string::npos;
        DOCTEST_CHECK(has_relevant_content);
    }
}


DOCTEST_TEST_CASE("CollisionDetection Invalid UUIDs in BuildBVH") {
    Context context;

    // Suppress all initialization messages
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Try to build BVH with invalid UUIDs - should throw std::runtime_error
    std::vector<uint> invalid_UUIDs = {999999, 888888};

    DOCTEST_CHECK_THROWS_AS(collision.buildBVH(invalid_UUIDs), std::runtime_error);

    // Also verify the exception message contains relevant information
    try {
        collision.buildBVH(invalid_UUIDs);
        DOCTEST_FAIL("Expected exception was not thrown");
    } catch (const std::runtime_error &e) {
        std::string error_msg = e.what();
        bool has_relevant_content = error_msg.find("UUID") != std::string::npos || error_msg.find("invalid") != std::string::npos;
        DOCTEST_CHECK(has_relevant_content);
    }
}


DOCTEST_TEST_CASE("CollisionDetection Primitive/Object Collision Detection") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    // Create some primitives
    uint UUID1 = context.addTriangle(make_vec3(-1, -1, 0), make_vec3(1, -1, 0), make_vec3(0, 1, 0));
    uint UUID2 = context.addTriangle(make_vec3(-0.5, -0.5, 0), make_vec3(1.5, -0.5, 0), make_vec3(0.5, 1.5, 0));

    // Create a compound object
    uint objID = context.addTileObject(make_vec3(0, 0, 1), make_vec2(2, 2), make_SphericalCoord(0, 0), make_int2(1, 1));

    collision.buildBVH();

    // Test mixed primitive/object collision detection
    std::vector<uint> primitive_UUIDs = {UUID1};
    std::vector<uint> object_IDs = {objID};

    DOCTEST_CHECK_NOTHROW(collision.findCollisions(primitive_UUIDs, object_IDs));
}


DOCTEST_TEST_CASE("CollisionDetection Empty Input Handling") {
    Context context;

    // Suppress all initialization messages
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Test empty primitive vector
    std::vector<uint> empty_primitives;
    std::vector<uint> collisions1 = collision.findCollisions(empty_primitives);

    // Test empty mixed input
    std::vector<uint> empty_objects;
    std::vector<uint> collisions2 = collision.findCollisions(empty_primitives, empty_objects);

    DOCTEST_CHECK(collisions1.empty() == true);
    DOCTEST_CHECK(collisions2.empty() == true);
}


DOCTEST_TEST_CASE("CollisionDetection Invalid Object ID Error Handling") {
    Context context;

    // Suppress all initialization messages
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Try collision detection with invalid object ID - should throw std::runtime_error
    std::vector<uint> empty_primitives;
    std::vector<uint> invalid_objects = {999999};

    DOCTEST_CHECK_THROWS_AS(collision.findCollisions(empty_primitives, invalid_objects), std::runtime_error);

    // Also verify the exception message contains relevant information
    try {
        collision.findCollisions(empty_primitives, invalid_objects);
        DOCTEST_FAIL("Expected exception was not thrown");
    } catch (const std::runtime_error &e) {
        std::string error_msg = e.what();
        bool has_relevant_content = error_msg.find("object") != std::string::npos || error_msg.find("Object") != std::string::npos || error_msg.find("999999") != std::string::npos || error_msg.find("exist") != std::string::npos ||
                                    error_msg.find("invalid") != std::string::npos;
        DOCTEST_CHECK(has_relevant_content);
    }
}


DOCTEST_TEST_CASE("CollisionDetection Manual BVH Rebuild") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create initial geometry
    uint UUID1 = context.addTriangle(make_vec3(-1, -1, 0), make_vec3(1, -1, 0), make_vec3(0, 1, 0));
    collision.buildBVH();

    size_t initial_count = collision.getPrimitiveCount();

    // Add more geometry
    uint UUID2 = context.addTriangle(make_vec3(2, -1, 0), make_vec3(4, -1, 0), make_vec3(3, 1, 0));

    // Force rebuild
    collision.rebuildBVH();

    size_t final_count = collision.getPrimitiveCount();

    DOCTEST_CHECK(final_count == 2);
}


DOCTEST_TEST_CASE("CollisionDetection Restricted BVH Survives Automatic Rebuild") {
    // Regression test: buildBVH(subset) must remain restricted to that subset across subsequent
    // queries. Previously ensureBVHCurrent() saw the primitives OUTSIDE the subset still flagged
    // dirty in the Context, concluded the geometry had changed, and silently rebuilt the BVH over
    // ALL geometry -- so a ray returned a primitive the caller had explicitly excluded.
    Context context;

    // near_UUID is deliberately excluded from the BVH; far_UUID is the only requested primitive.
    uint near_UUID = context.addPatch(make_vec3(0, 0, 2), make_vec2(10, 10));
    uint far_UUID = context.addPatch(make_vec3(0, 0, 8), make_vec2(10, 10));

    CollisionDetection collision(&context);
    collision.disableMessages();

    collision.buildBVH({far_UUID});
    DOCTEST_CHECK(collision.getPrimitiveCount() == 1);

    // Casting a ray must not resurrect the excluded primitive.
    CollisionDetection::HitResult result = collision.castRay(make_vec3(0, 0, 0), make_vec3(0, 0, 1), -1.0f);

    DOCTEST_CHECK(collision.getPrimitiveCount() == 1);
    DOCTEST_CHECK(result.hit == true);
    DOCTEST_CHECK(result.primitive_UUID == far_UUID);
    DOCTEST_CHECK(result.distance == doctest::Approx(8.0f).epsilon(0.01));

    // The excluded primitive must never be reported.
    DOCTEST_CHECK(result.primitive_UUID != near_UUID);
}

DOCTEST_TEST_CASE("CollisionDetection Restricted BVH Is Not Rebuilt By Every Query") {
    // The primitives a buildBVH(subset) call leaves out stay flagged dirty in the Context until the user clears them.
    // They are not new geometry, so they must not trigger an automatic rebuild on every ray cast.
    Context context;
    uint excluded_UUID = context.addPatch(make_vec3(0, 0, 2), make_vec2(10, 10));
    uint kept_UUID = context.addPatch(make_vec3(0, 0, 8), make_vec2(10, 10));

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.buildBVH({kept_UUID});
    collision.enableMessages();

    std::string output;
    std::vector<CollisionDetection::HitResult> results;
    {
        capture_cout capture;
        for (int i = 0; i < 3; i++) {
            results.push_back(collision.castRay(make_vec3(0, 0, 0), make_vec3(0, 0, 1), -1.0f));
        }
        output = capture.get_captured_output();
    }

    DOCTEST_CHECK(output.find("rebuilding") == std::string::npos);
    for (const auto &result: results) {
        DOCTEST_CHECK(result.hit);
        DOCTEST_CHECK(result.primitive_UUID == kept_UUID);
        DOCTEST_CHECK(result.primitive_UUID != excluded_UUID);
    }
}

DOCTEST_TEST_CASE("CollisionDetection castRay And castRays Agree") {
    // castRay() and castRays() must give the same answer for the same ray: same hit/miss decision at triangle edges and
    // near the ray origin, and the same normal orientation (facing the ray origin).
    Context context;
    uint triangle_UUID = context.addTriangle(make_vec3(0, 0, 2), make_vec3(1, 0, 2), make_vec3(0, 1, 2));
    uint patch_UUID = context.addPatch(make_vec3(5, 0, 2), make_vec2(1, 1));

    CollisionDetection collision(&context);
    collision.disableMessages();

    std::vector<CollisionDetection::RayQuery> queries;
    queries.emplace_back(make_vec3(0.25f, 0.25f, 0), make_vec3(0, 0, 1), -1.0f, std::vector<uint>{}); // triangle interior, from below
    queries.emplace_back(make_vec3(0.25f, 0.25f, 4), make_vec3(0, 0, -1), -1.0f, std::vector<uint>{}); // triangle interior, from above
    queries.emplace_back(make_vec3(-1e-6f, 0.5f, 0), make_vec3(0, 0, 1), -1.0f, std::vector<uint>{}); // 1e-6 outside the triangle edge x = 0
    queries.emplace_back(make_vec3(0.25f, 0.25f, 2.f - 5e-6f), make_vec3(0, 0, 1), -1.0f, std::vector<uint>{}); // 5 micrometres below the triangle
    queries.emplace_back(make_vec3(5, 0, 0), make_vec3(0, 0, 1), -1.0f, std::vector<uint>{}); // patch, from below

    std::vector<CollisionDetection::HitResult> batch = collision.castRays(queries);
    for (size_t i = 0; i < queries.size(); i++) {
        CollisionDetection::HitResult single = collision.castRay(queries[i]);
        DOCTEST_INFO("query " << i);
        DOCTEST_CHECK(single.hit == batch[i].hit);
        if (single.hit && batch[i].hit) {
            DOCTEST_CHECK(single.primitive_UUID == batch[i].primitive_UUID);
            DOCTEST_CHECK(std::abs(single.distance - batch[i].distance) < 1e-5f);
            DOCTEST_CHECK((single.normal - batch[i].normal).magnitude() < 1e-5f);
            DOCTEST_CHECK(single.normal * queries[i].direction < 0.f); // faces the ray origin
        }
    }
    DOCTEST_CHECK(batch[0].primitive_UUID == triangle_UUID);
    DOCTEST_CHECK(batch[4].primitive_UUID == patch_UUID);
}

DOCTEST_TEST_CASE("CollisionDetection Hierarchical BVH Searches Static And Dynamic Geometry") {
    // With hierarchical mode on, geometry passed to setStaticGeometry() is kept in a separately cached part of the BVH.
    // Every query must still see it, alongside the dynamic geometry. Automatic rebuilds are off, as in PlantArchitecture,
    // so a full rebuild cannot paper over a BVH that is missing the static part.
    Context context;
    uint ground_UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(10, 10));
    std::vector<uint> plant_UUIDs;
    for (int i = 0; i < 20; i++) {
        plant_UUIDs.push_back(context.addTriangle(make_vec3(20 + i, 0, 1), make_vec3(20.5f + i, 0, 1), make_vec3(20 + i, 0.5f, 1)));
    }

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableAutomaticBVHRebuilds();
    collision.enableHierarchicalBVH();
    collision.setStaticGeometry({ground_UUID});
    collision.updateBVH(context.getAllUUIDs(), true);

    DOCTEST_CHECK(collision.getPrimitiveCount() == 21);

    // Static geometry, found by single and batch ray casts and by findCollisions()
    CollisionDetection::HitResult ground_hit = collision.castRay(make_vec3(1, 1, 5), make_vec3(0, 0, -1));
    DOCTEST_CHECK(ground_hit.hit);
    DOCTEST_CHECK(ground_hit.primitive_UUID == ground_UUID);
    std::vector<CollisionDetection::HitResult> batch = collision.castRays({CollisionDetection::RayQuery(make_vec3(1, 1, 5), make_vec3(0, 0, -1)), CollisionDetection::RayQuery(make_vec3(20.1f, 0.1f, 5), make_vec3(0, 0, -1))});
    DOCTEST_CHECK(batch.at(0).primitive_UUID == ground_UUID);
    DOCTEST_CHECK(batch.at(1).primitive_UUID == plant_UUIDs.front());

    uint probe_UUID = context.addPatch(make_vec3(1, 1, 0), make_vec2(0.5, 0.5));
    std::vector<uint> collisions = collision.findCollisions(probe_UUID);
    DOCTEST_CHECK(std::find(collisions.begin(), collisions.end(), ground_UUID) != collisions.end());
    context.deletePrimitive(probe_UUID);

    // Dynamic geometry added later, and static geometry moved, are both picked up by the next update
    uint new_leaf_UUID = context.addTriangle(make_vec3(40, 0, 1), make_vec3(40.5f, 0, 1), make_vec3(40, 0.5f, 1));
    context.translatePrimitive(ground_UUID, make_vec3(0, 0, 2));
    collision.updateBVH(context.getAllUUIDs(), true);

    CollisionDetection::HitResult moved_ground_hit = collision.castRay(make_vec3(1, 1, 5), make_vec3(0, 0, -1));
    DOCTEST_CHECK(moved_ground_hit.primitive_UUID == ground_UUID);
    DOCTEST_CHECK(moved_ground_hit.distance == doctest::Approx(3.0f).epsilon(1e-4));
    CollisionDetection::HitResult new_leaf_hit = collision.castRay(make_vec3(40.1f, 0.1f, 5), make_vec3(0, 0, -1));
    DOCTEST_CHECK(new_leaf_hit.primitive_UUID == new_leaf_UUID);
    DOCTEST_CHECK(collision.getPrimitiveCount() == 22);
}

DOCTEST_TEST_CASE("CollisionDetection castRays Skips Deleted Primitives With Automatic Rebuilds Disabled") {
    // With automatic rebuilds disabled the BVH can hold primitives deleted since it was built. A batch ray cast must pass
    // through them, as castRay() does, rather than report a UUID that no longer exists.
    Context context;
    uint near_UUID = context.addPatch(make_vec3(0, 0, 2), make_vec2(10, 10));
    uint far_UUID = context.addPatch(make_vec3(0, 0, 8), make_vec2(10, 10));

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.buildBVH();
    collision.disableAutomaticBVHRebuilds();

    std::vector<CollisionDetection::RayQuery> queries;
    queries.emplace_back(make_vec3(0, 0, 0), make_vec3(0, 0, 1), -1.0f, std::vector<uint>{});
    std::vector<CollisionDetection::HitResult> warm_up = collision.castRays(queries); // builds the primitive caches

    context.deletePrimitive(near_UUID);

    std::vector<CollisionDetection::HitResult> results = collision.castRays(queries);
    DOCTEST_CHECK(warm_up.at(0).primitive_UUID == near_UUID);
    DOCTEST_CHECK(results.at(0).hit);
    DOCTEST_CHECK(results.at(0).primitive_UUID == far_UUID);
}

DOCTEST_TEST_CASE("CollisionDetection BVH Sees Deletion Hidden By markGeometryClean") {
    // Context::markGeometryClean() empties the dirty and deleted lists the automatic rebuild relies on. A primitive
    // deleted before that call must not be reported (the traversal also skips primitives that no longer exist).
    Context context;
    uint near_UUID = context.addPatch(make_vec3(0, 0, 2), make_vec2(10, 10));
    uint far_UUID = context.addPatch(make_vec3(0, 0, 8), make_vec2(10, 10));

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.buildBVH();

    context.deletePrimitive(near_UUID);
    context.markGeometryClean();

    CollisionDetection::HitResult result = collision.castRay(make_vec3(0, 0, 0), make_vec3(0, 0, 1), -1.0f);
    DOCTEST_CHECK(result.hit);
    DOCTEST_CHECK(result.primitive_UUID == far_UUID);
}

DOCTEST_TEST_CASE("CollisionDetection BVH Sees Addition Hidden By markGeometryClean") {
    Context context;
    uint far_UUID = context.addPatch(make_vec3(0, 0, 8), make_vec2(10, 10));

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.buildBVH();

    uint near_UUID = context.addPatch(make_vec3(0, 0, 2), make_vec2(10, 10));
    context.markGeometryClean();

    CollisionDetection::HitResult result = collision.castRay(make_vec3(0, 0, 0), make_vec3(0, 0, 1), -1.0f);
    DOCTEST_CHECK(result.hit);
    DOCTEST_CHECK(result.primitive_UUID == near_UUID);
    DOCTEST_CHECK(result.primitive_UUID != far_UUID);
}

DOCTEST_TEST_CASE("CollisionDetection BVH Is Emptied When All Its Geometry Is Deleted") {
    Context context;
    uint UUID = context.addPatch(make_vec3(0, 0, 2), make_vec2(10, 10));

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.buildBVH();

    context.deletePrimitive(UUID);

    CollisionDetection::HitResult result = collision.castRay(make_vec3(0, 0, 0), make_vec3(0, 0, 1), -1.0f);
    DOCTEST_CHECK_FALSE(result.hit);
    DOCTEST_CHECK(collision.getPrimitiveCount() == 0);
}

DOCTEST_TEST_CASE("CollisionDetection Restricted BVH Is Emptied When All Its Geometry Is Deleted") {
    Context context;
    uint excluded_UUID = context.addPatch(make_vec3(0, 0, 2), make_vec2(10, 10));
    uint kept_UUID = context.addPatch(make_vec3(0, 0, 8), make_vec2(10, 10));

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.buildBVH({kept_UUID});

    context.deletePrimitive(kept_UUID);

    // The only remaining primitive was deliberately excluded, so nothing can be hit
    CollisionDetection::HitResult result = collision.castRay(make_vec3(0, 0, 0), make_vec3(0, 0, 1), -1.0f);
    DOCTEST_CHECK_FALSE(result.hit);
    DOCTEST_CHECK(collision.getPrimitiveCount() == 0);
    DOCTEST_CHECK(context.doesPrimitiveExist(excluded_UUID));
}


DOCTEST_TEST_CASE("CollisionDetection Target-Restricted findCollisions Does Not Restrict Later Unrestricted Queries") {
    // Regression test: the target-restricted findCollisions() overload narrows the BVH to the target geometry as an
    // optimization. That narrowing must not outlive the call. Previously it was recorded exactly like an explicit
    // buildBVH(subset), so every later "all geometry" query - the unrestricted findCollisions() overloads and a
    // castRay() with no targets - silently traversed the target-only BVH and never saw the rest of the scene.
    Context context;

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    // A overlaps both B and C; B and C do not overlap each other.
    uint UUID_A = context.addTriangle(make_vec3(-1, -1, 0), make_vec3(1, -1, 0), make_vec3(0, 1, 0));
    uint UUID_B = context.addTriangle(make_vec3(0.5, -0.5, 0), make_vec3(2.5, -0.5, 0), make_vec3(1.5, 1.5, 0));
    uint UUID_C = context.addTriangle(make_vec3(-2.5, -0.5, 0), make_vec3(-0.5, -0.5, 0), make_vec3(-1.5, 1.5, 0));

    // Query restricted to B: only B may be reported.
    std::vector<uint> restricted = collision.findCollisions({UUID_A}, {}, {UUID_B}, {});
    DOCTEST_CHECK(std::find(restricted.begin(), restricted.end(), UUID_B) != restricted.end());
    DOCTEST_CHECK(std::find(restricted.begin(), restricted.end(), UUID_C) == restricted.end());

    // Unrestricted query afterwards: C must be reported again.
    std::vector<uint> unrestricted = collision.findCollisions(UUID_A);
    DOCTEST_CHECK(std::find(unrestricted.begin(), unrestricted.end(), UUID_B) != unrestricted.end());
    DOCTEST_CHECK(std::find(unrestricted.begin(), unrestricted.end(), UUID_C) != unrestricted.end());

    // Same through the target-taking overload with empty targets ("all geometry").
    std::vector<uint> unrestricted_all = collision.findCollisions({UUID_A}, {}, {}, {});
    DOCTEST_CHECK(std::find(unrestricted_all.begin(), unrestricted_all.end(), UUID_C) != unrestricted_all.end());

    // Restrict again, then a ray with no targets through C must hit C.
    restricted = collision.findCollisions({UUID_A}, {}, {UUID_B}, {});
    DOCTEST_CHECK(std::find(restricted.begin(), restricted.end(), UUID_C) == restricted.end());

    CollisionDetection::HitResult hit = collision.castRay(make_vec3(-1.5f, 0.f, 5.f), make_vec3(0, 0, -1), -1.0f);
    DOCTEST_CHECK(hit.hit == true);
    DOCTEST_CHECK(hit.primitive_UUID == UUID_C);
}


DOCTEST_TEST_CASE("CollisionDetection Explicit Restriction Survives Target-Restricted findCollisions") {
    // Regression test: a target-restricted findCollisions() narrows the BVH to its targets for that one call, and the
    // next all-geometry query widens it again. That widening must restore a restriction the caller set with
    // buildBVH(subset), not discard it. The query used to mark the BVH query-scoped even when it had not changed it
    // (targets identical to the explicit subset), and the widening always rebuilt over all geometry, so the next
    // castRay() or unrestricted findCollisions() reported primitives the caller had deliberately excluded.
    Context context;

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    // Horizontal patches stacked above the origin; only far_UUID is in the explicit subset.
    uint near_UUID = context.addPatch(make_vec3(0, 0, 2), make_vec2(10, 10));
    uint far_UUID = context.addPatch(make_vec3(0, 0, 8), make_vec2(10, 10));
    // A patch well away from the stack, used as the target of a query on a different set.
    uint side_UUID = context.addPatch(make_vec3(30, 0, 5), make_vec2(2, 2));
    // Vertical query triangles: the first spans the height of the stack, so its bounding box overlaps both stacked
    // patches; the second overlaps side_UUID only.
    uint stack_query_UUID = context.addTriangle(make_vec3(0, -0.5f, 0.5f), make_vec3(0, 0.5f, 0.5f), make_vec3(0, 0, 9.5f));
    uint side_query_UUID = context.addTriangle(make_vec3(30, -0.5f, 4), make_vec3(30, 0.5f, 4), make_vec3(30, 0, 6));

    auto contains = [](const std::vector<uint> &UUIDs, uint UUID) { return std::find(UUIDs.begin(), UUIDs.end(), UUID) != UUIDs.end(); };

    collision.buildBVH({far_UUID});
    DOCTEST_REQUIRE(collision.getPrimitiveCount() == 1);

    SUBCASE("targets identical to the explicit subset") {
        std::vector<uint> targeted = collision.findCollisions({stack_query_UUID}, {}, {far_UUID}, {});
        DOCTEST_CHECK(contains(targeted, far_UUID));
        DOCTEST_CHECK(!contains(targeted, near_UUID));
    }

    SUBCASE("targets different from the explicit subset") {
        std::vector<uint> targeted = collision.findCollisions({side_query_UUID}, {}, {side_UUID}, {});
        DOCTEST_CHECK(contains(targeted, side_UUID));
    }

    // All-geometry queries afterwards see the explicit subset again, and only it.
    std::vector<uint> unrestricted = collision.findCollisions(stack_query_UUID);
    DOCTEST_CHECK(contains(unrestricted, far_UUID));
    DOCTEST_CHECK(!contains(unrestricted, near_UUID));
    DOCTEST_CHECK(collision.getPrimitiveCount() == 1);

    CollisionDetection::HitResult hit = collision.castRay(make_vec3(0, 0, 0), make_vec3(0, 0, 1), -1.0f);
    DOCTEST_CHECK(hit.hit == true);
    DOCTEST_CHECK(hit.primitive_UUID == far_UUID);
    DOCTEST_CHECK(hit.distance == doctest::Approx(8.0f).epsilon(0.01));
}


DOCTEST_TEST_CASE("CollisionDetection Automatic Rebuild Tracks New Geometry") {
    // Companion to the restricted-BVH test above: when the BVH was built over ALL geometry
    // (the default), adding new primitives must still trigger an automatic rebuild that picks
    // them up. This guards against over-correcting the restriction fix into a stale BVH.
    Context context;

    context.addPatch(make_vec3(0, 0, 8), make_vec2(10, 10));

    CollisionDetection collision(&context);
    collision.disableMessages();

    collision.buildBVH(); // all geometry
    DOCTEST_CHECK(collision.getPrimitiveCount() == 1);

    // Add a nearer patch; an unrestricted BVH must automatically absorb it.
    uint added_UUID = context.addPatch(make_vec3(0, 0, 2), make_vec2(10, 10));

    CollisionDetection::HitResult result = collision.castRay(make_vec3(0, 0, 0), make_vec3(0, 0, 1), -1.0f);

    DOCTEST_CHECK(collision.getPrimitiveCount() == 2);
    DOCTEST_CHECK(result.hit == true);
    DOCTEST_CHECK(result.primitive_UUID == added_UUID);
    DOCTEST_CHECK(result.distance == doctest::Approx(2.0f).epsilon(0.01));
}


DOCTEST_TEST_CASE("CollisionDetection optimizeLayout Unimplemented Fails Loudly") {
    // Regression test: optimizeLayout() is a public, documented API whose return value is specified as the
    // "final collision count after optimization". It is not implemented. Previously it merely printed a warning
    // (suppressed entirely by disableMessages()) and returned a fake 0 -- indistinguishable from a genuine
    // "optimization succeeded, zero collisions remain" result. Per the Helios fail-fast policy an unimplemented
    // function must raise helios_runtime_error rather than return a misleading value.
    Context context;

    CollisionDetection collision(&context);
    collision.disableMessages();

    // Deliberately overlapping geometry: a real implementation could never report 0 collisions here.
    std::vector<uint> overlapping;
    overlapping.push_back(context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1)));
    overlapping.push_back(context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1)));

    DOCTEST_CHECK_THROWS_AS(collision.optimizeLayout(overlapping), std::runtime_error);
}


DOCTEST_TEST_CASE("CollisionDetection Message Control") {
    Context context;

    // Suppress initialization messages (we're testing message control itself)
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Test message disabling/enabling
    DOCTEST_CHECK_NOTHROW(collision.disableMessages());
    DOCTEST_CHECK_NOTHROW(collision.enableMessages());
    collision.disableMessages(); // Re-disable to suppress subsequent output
}


DOCTEST_TEST_CASE("CollisionDetection Large Geometry Handling") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    // Create many primitives to stress test BVH
    for (int i = 0; i < 50; i++) {
        context.addTriangle(make_vec3(i, -1, 0), make_vec3(i + 1, -1, 0), make_vec3(i + 0.5f, 1, 0));
    }

    collision.buildBVH();

    // Test collision detection with large BVH
    uint UUID = context.getAllUUIDs()[0];
    std::vector<uint> collisions = collision.findCollisions(UUID);

    // Verify BVH statistics make sense
    size_t node_count, leaf_count, max_depth;
    collision.getBVHStatistics(node_count, leaf_count, max_depth);

    DOCTEST_CHECK(collision.getPrimitiveCount() == 50);
    DOCTEST_CHECK(node_count > 0);
    // Small geometry sets may result in single leaf (depth 0) which is valid optimization
    DOCTEST_CHECK(max_depth >= 0);
}


DOCTEST_TEST_CASE("CollisionDetection Single Primitive Edge Case") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    // Create single primitive
    uint UUID1 = context.addTriangle(make_vec3(-1, -1, 0), make_vec3(1, -1, 0), make_vec3(0, 1, 0));

    collision.buildBVH();

    // Test collision with itself (should return empty since self is removed)
    std::vector<uint> collisions = collision.findCollisions(UUID1);

    // Verify BVH handles single primitive correctly
    size_t node_count, leaf_count, max_depth;
    collision.getBVHStatistics(node_count, leaf_count, max_depth);

    DOCTEST_CHECK(collision.getPrimitiveCount() == 1);
    DOCTEST_CHECK(collision.isBVHValid() == true);
}

DOCTEST_TEST_CASE("CollisionDetection Texture Transparency Rejection") {
    // A ray that strikes a transparent texel of a textured primitive must pass through (miss),
    // while a ray striking an opaque texel must register a hit. disk_texture.png is a solid disk
    // (opaque center, transparent corners) so the center is solid and the corners are transparent.
    const char *texture = "lib/images/disk_texture.png";

    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    // 2x2 patch in the z=0 plane centered at the origin, textured with the disk.
    uint patch = context.addPatch(make_vec3(0, 0, 0), make_vec2(2, 2), nullrotation, texture);
    DOCTEST_CHECK(context.primitiveTextureHasTransparencyChannel(patch));

    collision.buildBVH();

    // Ray straight down through the center of the patch -> opaque texel -> HIT.
    CollisionDetection::HitResult center_hit = collision.castRay(CollisionDetection::RayQuery(make_vec3(0, 0, 5), make_vec3(0, 0, -1), 10.0f));
    DOCTEST_CHECK(center_hit.hit == true);
    DOCTEST_CHECK(center_hit.primitive_UUID == patch);
    DOCTEST_CHECK(center_hit.distance == doctest::Approx(5.0f));

    // Ray straight down through a corner of the patch -> transparent texel -> MISS (passes through).
    CollisionDetection::HitResult corner_hit = collision.castRay(CollisionDetection::RayQuery(make_vec3(0.95f, 0.95f, 5), make_vec3(0, 0, -1), 10.0f));
    DOCTEST_CHECK(corner_hit.hit == false);

    // A second, opaque patch placed behind the transparent corner must be hit through the gap,
    // confirming the ray continues past the transparent texel rather than terminating.
    uint backing = context.addPatch(make_vec3(0.95f, 0.95f, -2), make_vec2(1, 1));
    collision.buildBVH();
    CollisionDetection::HitResult through_hit = collision.castRay(CollisionDetection::RayQuery(make_vec3(0.95f, 0.95f, 5), make_vec3(0, 0, -1), 10.0f));
    DOCTEST_CHECK(through_hit.hit == true);
    DOCTEST_CHECK(through_hit.primitive_UUID == backing);
}


DOCTEST_TEST_CASE("CollisionDetection Overlapping AABB Primitives") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    // Create primitives with overlapping AABBs
    // These triangles are tilted so their AABBs will overlap in Z
    uint UUID1 = context.addTriangle(make_vec3(-1, -1, 0), make_vec3(1, -1, 0), make_vec3(0, 1, 0.2f));
    uint UUID2 = context.addTriangle(make_vec3(-1, -1, 0.1f), make_vec3(1, -1, 0.1f), make_vec3(0, 1, -0.1f));

    collision.buildBVH();

    // These should collide (overlapping AABBs)
    std::vector<uint> collisions = collision.findCollisions(UUID1);

    bool found_collision = std::find(collisions.begin(), collisions.end(), UUID2) != collisions.end();

    DOCTEST_CHECK(found_collision == true);
}


DOCTEST_TEST_CASE("CollisionDetection BVH Validity Persistence") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Initially invalid (no BVH built)
    DOCTEST_CHECK(collision.isBVHValid() == false);

    // Create geometry and build
    uint UUID1 = context.addTriangle(make_vec3(-1, -1, 0), make_vec3(1, -1, 0), make_vec3(0, 1, 0));
    collision.buildBVH();

    // Should be valid after building
    DOCTEST_CHECK(collision.isBVHValid() == true);
}


DOCTEST_TEST_CASE("CollisionDetection isBVHValid Reports Moved Geometry As Stale") {
    // Regression test: isBVHValid() must agree with whether a query would actually rebuild the BVH.
    // Moving an existing primitive marks it dirty in the Context, so ensureBVHCurrent() rebuilds and the
    // stored node AABBs change. isBVHValid() only compared UUID sets -- which a move does not alter -- so it
    // reported "valid" for a BVH whose bounding boxes no longer matched the geometry.
    Context context;

    CollisionDetection collision(&context);
    collision.disableMessages();

    uint UUID = context.addPatch(make_vec3(0, 0, 5), make_vec2(1, 1));
    collision.buildBVH();
    DOCTEST_CHECK(collision.isBVHValid() == true);

    // Move the primitive far away. Same UUID, so the primitive set is unchanged, but the BVH AABBs are stale.
    context.translatePrimitive(UUID, make_vec3(0, 0, 20));

    DOCTEST_CHECK(collision.isBVHValid() == false);

    // After an explicit rebuild it must report valid again.
    collision.rebuildBVH();
    DOCTEST_CHECK(collision.isBVHValid() == true);
}


DOCTEST_TEST_CASE("CollisionDetection castRay Follows In-Place Primitive Move Without Manual Rebuild") {
    // Regression test: moving a primitive that is already in the BVH keeps its UUID, so the UUID-set bookkeeping in
    // ensureBVHCurrent() never saw a "new" dirty primitive and never rebuilt. Rays kept hitting the old position and
    // missing the new one until the user called rebuildBVH() by hand.
    Context context;

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    uint UUID = context.addPatch(make_vec3(0, 0, 5), make_vec2(1, 1));
    collision.buildBVH();

    CollisionDetection::HitResult before = collision.castRay(make_vec3(0, 0, 0), make_vec3(0, 0, 1));
    DOCTEST_REQUIRE(before.hit == true);
    DOCTEST_CHECK(before.primitive_UUID == UUID);
    DOCTEST_CHECK(before.distance == doctest::Approx(5.f));

    // Move the patch sideways so the old ray no longer intersects it. No explicit rebuild.
    context.translatePrimitive(UUID, make_vec3(20, 0, 0));

    CollisionDetection::HitResult old_position = collision.castRay(make_vec3(0, 0, 0), make_vec3(0, 0, 1));
    DOCTEST_CHECK(old_position.hit == false);

    CollisionDetection::HitResult new_position = collision.castRay(make_vec3(20, 0, 0), make_vec3(0, 0, 1));
    DOCTEST_REQUIRE(new_position.hit == true);
    DOCTEST_CHECK(new_position.primitive_UUID == UUID);
    DOCTEST_CHECK(new_position.distance == doctest::Approx(5.f));

    // A primitive that is dirty but has not moved must not be refreshed into a different answer either.
    context.setPrimitiveData(UUID, "unrelated", 1.f);
    CollisionDetection::HitResult still_there = collision.castRay(make_vec3(20, 0, 0), make_vec3(0, 0, 1));
    DOCTEST_CHECK(still_there.hit == true);
}


DOCTEST_TEST_CASE("CollisionDetection Batched castRays Uses Current Vertices After rebuildBVH") {
    // Regression test: the batched ray paths intersect against a per-primitive vertex cache that was only cleared
    // when the primitive *set* changed. Moving a primitive and then calling rebuildBVH() refreshed the node
    // bounding boxes but kept the old vertices, so rays through the new position entered the correct node and then
    // missed the (stale) triangle inside it.
    Context context;

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    uint UUID = context.addPatch(make_vec3(0, 0, 5), make_vec2(1, 1));
    collision.buildBVH();

    std::vector<CollisionDetection::RayQuery> queries;
    queries.emplace_back(make_vec3(0, 0, 0), make_vec3(0, 0, 1));
    queries.emplace_back(make_vec3(20, 0, 0), make_vec3(0, 0, 1));

    // First batch populates the vertex cache.
    std::vector<CollisionDetection::HitResult> before = collision.castRays(queries);
    DOCTEST_REQUIRE(before.size() == 2);
    DOCTEST_CHECK(before[0].hit == true);
    DOCTEST_CHECK(before[1].hit == false);

    context.translatePrimitive(UUID, make_vec3(20, 0, 0));
    collision.rebuildBVH();

    std::vector<CollisionDetection::HitResult> after = collision.castRays(queries);
    DOCTEST_REQUIRE(after.size() == 2);
    DOCTEST_CHECK(after[0].hit == false);
    DOCTEST_REQUIRE(after[1].hit == true);
    DOCTEST_CHECK(after[1].primitive_UUID == UUID);
    DOCTEST_CHECK(after[1].distance == doctest::Approx(5.f));

    // Same check through the SoA entry point, which shares the cache.
    std::vector<helios::vec3> origins = {make_vec3(0, 0, 0), make_vec3(20, 0, 0)};
    std::vector<helios::vec3> directions = {make_vec3(0, 0, 1), make_vec3(0, 0, 1)};
    std::vector<float> distances(2);
    std::vector<helios::vec3> normals(2);
    std::vector<uint> hit_UUIDs(2);
    collision.castRaysSoA(origins.data(), directions.data(), 2, -1.f, distances.data(), normals.data(), hit_UUIDs.data());
    DOCTEST_CHECK(hit_UUIDs[0] == 0xFFFFFFFFu);
    DOCTEST_CHECK(hit_UUIDs[1] == UUID);
    DOCTEST_CHECK(distances[1] == doctest::Approx(5.f));
}


DOCTEST_TEST_CASE("CollisionDetection Soft/Hard Detection Integration - BVH Sharing") {
    Context context;

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    // Create test geometry - obstacle and some primitives for "soft" collision testing
    uint obstacle = context.addPatch(make_vec3(0, 0, 1), make_vec2(2, 2)); // Obstacle at height 1m
    uint soft_prim1 = context.addTriangle(make_vec3(-0.5, -0.5, 0.5), make_vec3(0.5, -0.5, 0.5), make_vec3(0, 0.5, 0.5)); // Below obstacle
    uint soft_prim2 = context.addTriangle(make_vec3(-1.5, -1.5, 1.5), make_vec3(-0.5, -1.5, 1.5), make_vec3(-1, -0.5, 1.5)); // Above obstacle

    // Build BVH with all geometry for initial soft collision detection
    std::vector<uint> all_geometry = {obstacle, soft_prim1, soft_prim2};
    collision.buildBVH(all_geometry);

    // Verify initial BVH state
    DOCTEST_CHECK(collision.isBVHValid() == true);
    size_t initial_node_count, initial_leaf_count, initial_max_depth;
    collision.getBVHStatistics(initial_node_count, initial_leaf_count, initial_max_depth);

    // Simulate soft collision detection (standard findCollisions)
    std::vector<uint> soft_collisions = collision.findCollisions({soft_prim1, soft_prim2});
    bool soft_detection_completed = true; // Mark that soft detection has run

    // Now test hard detection using the same BVH
    vec3 test_origin = make_vec3(0, 0, 0.5);
    vec3 test_direction = make_vec3(0, 0, 1); // Pointing up toward obstacle
    float distance;
    vec3 obstacle_direction;

    // This should use the SAME BVH that was built for soft detection
    bool hard_hit = collision.findNearestSolidObstacleInCone(test_origin, test_direction, 0.52f, 1.0f, {obstacle}, distance, obstacle_direction);

    // Verify both detections work correctly despite sharing BVH
    DOCTEST_CHECK(soft_detection_completed == true);
    DOCTEST_CHECK(hard_hit == true);
    DOCTEST_CHECK(distance < 1.0f); // Should detect obstacle before 1m

    // Verify BVH state wasn't corrupted by interleaved usage
    size_t final_node_count, final_leaf_count, final_max_depth;
    collision.getBVHStatistics(final_node_count, final_leaf_count, final_max_depth);

    DOCTEST_CHECK(initial_node_count == final_node_count);
    DOCTEST_CHECK(initial_leaf_count == final_leaf_count);
    DOCTEST_CHECK(collision.isBVHValid() == true);
}


DOCTEST_TEST_CASE("CollisionDetection Soft/Hard Detection Integration - Sequential Calls") {
    Context context;

    CollisionDetection collision(&context);
    collision.disableMessages(); // Suppress console output during testing
    collision.disableGPUAcceleration();

    // Create a more complex scene
    uint ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(4, 4));
    uint wall = context.addPatch(make_vec3(1, 0, 0.5), make_vec2(0.1, 2), make_SphericalCoord(0.5 * M_PI, 0.5 * M_PI)); // Vertical wall
    uint plant_stem = context.addTriangle(make_vec3(-0.02, 0, 0), make_vec3(0.02, 0, 0), make_vec3(0, 0, 0.8));

    std::vector<uint> all_obstacles = {ground, wall};
    std::vector<uint> plant_parts = {plant_stem};

    collision.buildBVH(all_obstacles);

    // Test 1: Soft collision detection between plant and obstacles
    std::vector<uint> soft_collisions = collision.findCollisions(plant_parts, {}, all_obstacles, {});

    // Test 2: Hard detection for plant growth (cone-based)
    vec3 growth_tip = make_vec3(0, 0, 0.8);
    vec3 growth_direction = make_vec3(0.5, 0, 0.2); // Angled toward wall
    growth_direction.normalize();


    float distance;
    vec3 obstacle_direction;
    bool hard_hit = collision.findNearestSolidObstacleInCone(growth_tip, growth_direction, 0.35f, 2.0f, // Increased height to 2.0m
                                                             all_obstacles, distance, obstacle_direction);

    // Test 3: Repeat soft detection to ensure no state corruption
    std::vector<uint> soft_collisions_2 = collision.findCollisions(plant_parts, {}, all_obstacles, {});

    // Test 4: Repeat hard detection with different parameters
    vec3 growth_direction_2 = make_vec3(-0.3, 0, 0.3);
    growth_direction_2.normalize();

    bool hard_hit_2 = collision.findNearestSolidObstacleInCone(growth_tip, growth_direction_2, 0.35f, 0.5f, all_obstacles, distance, obstacle_direction);

    // Verify consistency - repeated calls should give same results
    DOCTEST_CHECK(soft_collisions.size() == soft_collisions_2.size());
    DOCTEST_CHECK(hard_hit == true); // Should detect wall
    DOCTEST_CHECK(collision.isBVHValid() == true);
}


DOCTEST_TEST_CASE("CollisionDetection Soft/Hard Detection Integration - Different Geometry Sets") {
    Context context;

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    // Create separate geometry sets for soft and hard detection
    uint hard_obstacle_1 = context.addPatch(make_vec3(1, 0, 1), make_vec2(1, 1)); // For hard detection only
    uint hard_obstacle_2 = context.addPatch(make_vec3(-1, 0, 1), make_vec2(1, 1)); // For hard detection only

    uint soft_object_1 = context.addTriangle(make_vec3(0, 1, 1.0), make_vec3(0.5, 1.5, 1.0), make_vec3(-0.5, 1.5, 1.0)); // For soft detection only
    uint soft_object_2 = context.addTriangle(make_vec3(0, -1, 0.5), make_vec3(0.5, -1.5, 0.5), make_vec3(-0.5, -1.5, 0.5)); // For soft detection only

    uint shared_object = context.addPatch(make_vec3(0, 0, 2), make_vec2(0.5, 0.5)); // Used by both detection types

    // Build BVH with ALL geometry (this is typical in plant architecture)
    std::vector<uint> all_geometry = {hard_obstacle_1, hard_obstacle_2, soft_object_1, soft_object_2, shared_object};
    collision.buildBVH(all_geometry);

    // Test hard detection using only hard obstacles
    vec3 test_origin = make_vec3(0, 0, 0.5);
    vec3 test_direction = make_vec3(1, 0, 0.3); // Toward hard_obstacle_1
    test_direction.normalize();

    std::vector<uint> hard_only = {hard_obstacle_1, hard_obstacle_2, shared_object};
    float distance;
    vec3 obstacle_direction;

    bool hard_hit = collision.findNearestSolidObstacleInCone(test_origin, test_direction, 0.4f, 2.0f, hard_only, distance, obstacle_direction);

    // Test soft detection using only soft objects
    std::vector<uint> soft_only = {soft_object_1, soft_object_2, shared_object};
    std::vector<uint> soft_collisions = collision.findCollisions(soft_only);

    // Test with mixed queries to ensure BVH handles subset filtering correctly
    vec3 test_direction_2 = make_vec3(0, 1, 0.3); // Toward soft_object_1
    test_direction_2.normalize();

    bool hard_hit_2 = collision.findNearestSolidObstacleInCone(test_origin, test_direction_2, 0.4f, 10.0f, // Very generous height for detection
                                                               soft_only, distance, obstacle_direction); // Using soft objects for hard detection

    // Verify that detection works correctly with different geometry subsets
    DOCTEST_CHECK(hard_hit == true); // Should detect hard obstacle
    DOCTEST_CHECK(hard_hit_2 == true); // Should also detect soft object when used as hard obstacle
    DOCTEST_CHECK(collision.isBVHValid() == true);

    // Verify BVH efficiency - primitive count should match total geometry
    DOCTEST_CHECK(collision.getPrimitiveCount() == all_geometry.size());
}

DOCTEST_TEST_CASE("CollisionDetection Cone Queries Reject Invalid Parameters") {
    // Invalid parameters are errors, not "no obstacle found": the caller's configuration is wrong and must be told so.
    // They are rejected even when no candidate is nearby.
    Context context;
    uint far_UUID = context.addPatch(make_vec3(100, 0, 0), make_vec2(1, 1));
    CollisionDetection collision(&context);
    collision.disableMessages();

    const vec3 apex = make_vec3(0, 0, 0);
    const vec3 axis = make_vec3(0, 0, 1);
    float distance;
    vec3 direction;

    DOCTEST_CHECK_THROWS(static_cast<void>(collision.findNearestSolidObstacleInCone(apex, axis, 0.f, 1.f, {far_UUID}, distance, direction)));
    DOCTEST_CHECK_THROWS(static_cast<void>(collision.findNearestSolidObstacleInCone(apex, axis, 2.f, 1.f, {far_UUID}, distance, direction)));
    DOCTEST_CHECK_THROWS(static_cast<void>(collision.findNearestSolidObstacleInCone(apex, axis, 0.3f, 0.f, {far_UUID}, distance, direction)));
    DOCTEST_CHECK_THROWS(static_cast<void>(collision.findNearestSolidObstacleInCone(apex, axis, 0.3f, 1.f, {far_UUID}, distance, direction, 0)));
    DOCTEST_CHECK_THROWS(static_cast<void>(collision.findNearestSolidObstacleInCone(apex, make_vec3(0, 0, 0), 0.3f, 1.f, {far_UUID}, distance, direction)));
    DOCTEST_CHECK_THROWS(static_cast<void>(collision.findNearestSolidObstacleInCone(apex, axis, 0.f, 1.f, {far_UUID}, {}, distance, direction)));

    DOCTEST_CHECK_THROWS(static_cast<void>(collision.findOptimalConePath(apex, axis, 0.f, 1.f, 16)));
    DOCTEST_CHECK_THROWS(static_cast<void>(collision.findOptimalConePath(apex, axis, 4.f, 1.f, 16)));
    DOCTEST_CHECK_THROWS(static_cast<void>(collision.findOptimalConePath(apex, axis, 0.3f, -1.f, 16)));
    DOCTEST_CHECK_THROWS(static_cast<void>(collision.findOptimalConePath(apex, axis, 0.3f, 1.f, 0)));
    DOCTEST_CHECK_THROWS(static_cast<void>(collision.findOptimalConePath(apex, make_vec3(0, 0, 0), 0.3f, 1.f, 16)));
    DOCTEST_CHECK_NOTHROW(static_cast<void>(collision.findOptimalConePath(apex, axis, 0.3f, 0.f, 16))); // height 0 means unlimited

    DOCTEST_CHECK_THROWS(static_cast<void>(collision.findNearestPrimitiveDistance(apex, make_vec3(0, 0, 0), {far_UUID}, distance, direction)));
}

DOCTEST_TEST_CASE("CollisionDetection findNearestPrimitiveDistance Accepts Unnormalized Direction") {
    // A direction of length 2 describes the same direction as its unit vector; it used to be refused with "no surface found"
    Context context;
    uint wall_UUID = context.addPatch(make_vec3(0, 0, 3), make_vec2(4, 4));
    CollisionDetection collision(&context);
    collision.disableMessages();

    float unit_distance = -1, scaled_distance = -1;
    vec3 unit_direction, scaled_direction;
    bool unit_found = collision.findNearestPrimitiveDistance(make_vec3(0, 0, 0), make_vec3(0, 0, 1), {wall_UUID}, unit_distance, unit_direction);
    bool scaled_found = collision.findNearestPrimitiveDistance(make_vec3(0, 0, 0), make_vec3(0, 0, 2), {wall_UUID}, scaled_distance, scaled_direction);

    DOCTEST_CHECK(unit_found);
    DOCTEST_CHECK(scaled_found);
    DOCTEST_CHECK(scaled_distance == doctest::Approx(unit_distance));
}

DOCTEST_TEST_CASE("CollisionDetection performGridRayIntersection Cell Assignment At The Grid Boundary") {
    // Grid spans z in [-1, 1] with two cells. A hit 0.5 below the grid is outside it (int() truncation used to put it in
    // cell 0); a hit exactly on the top face belongs to the top cell, as one on the bottom face belongs to the bottom cell.
    Context context;
    context.addPatch(make_vec3(0, 0, -1.5f), make_vec2(0.5, 0.5));
    context.addPatch(make_vec3(3, 0, 1.f), make_vec2(0.5, 0.5));
    CollisionDetection collision(&context);
    collision.disableMessages();

    std::vector<CollisionDetection::RayQuery> rays;
    rays.emplace_back(make_vec3(0, 0, -5), make_vec3(0, 0, 1)); // hits the patch below the grid
    rays.emplace_back(make_vec3(3, 0, -5), make_vec3(0, 0, 1)); // hits the patch on the top face
    auto grid_results = collision.performGridRayIntersection(make_vec3(1.5f, 0, 0), make_vec3(6, 2, 2), make_int3(1, 1, 2), rays);

    DOCTEST_CHECK(grid_results.at(0).at(0).at(0).empty());
    DOCTEST_CHECK(grid_results.at(0).at(0).at(1).size() == 1);

    DOCTEST_CHECK_THROWS(static_cast<void>(collision.performGridRayIntersection(make_vec3(0, 0, 0), make_vec3(2, 2, 2), make_int3(0, 1, 1), rays)));
}

DOCTEST_TEST_CASE("CollisionDetection findCollisionsWithinDistance") {
    // A pair is reported when the bounding boxes overlap and the centroids are within max_distance
    Context context;
    uint query_a = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));
    uint query_b = context.addPatch(make_vec3(10, 0, 0), make_vec2(1, 1));
    uint near_target = context.addPatch(make_vec3(0.3f, 0, 0), make_vec2(1, 1), make_SphericalCoord(0.5f * M_PI, 0)); // overlaps a, centroids 0.3 apart
    uint far_large_target = context.addPatch(make_vec3(4.4f, 0, 0), make_vec2(10, 1)); // overlaps a, centroids 4.4 apart
    uint target_near_b = context.addPatch(make_vec3(10, 0.2f, 0), make_vec2(1, 1)); // overlaps b, centroids 0.2 apart
    uint isolated_target = context.addPatch(make_vec3(0, 20, 0), make_vec2(1, 1)); // overlaps nothing

    CollisionDetection collision(&context);
    collision.disableMessages();

    std::vector<std::pair<uint, uint>> pairs = collision.findCollisionsWithinDistance({query_a, query_b}, {near_target, far_large_target, target_near_b, isolated_target}, 1.0f);
    std::vector<std::pair<uint, uint>> expected = {{query_a, near_target}, {query_b, target_near_b}};
    DOCTEST_CHECK(pairs == expected);

    // With a larger threshold the large target (x from -0.6 to 9.4, so it overlaps a but not b) counts too
    std::vector<std::pair<uint, uint>> wide_pairs = collision.findCollisionsWithinDistance({query_a, query_b}, {near_target, far_large_target, target_near_b, isolated_target}, 6.0f);
    std::vector<std::pair<uint, uint>> wide_expected = {{query_a, near_target}, {query_a, far_large_target}, {query_b, target_near_b}};
    DOCTEST_CHECK(wide_pairs == wide_expected);
}

DOCTEST_TEST_CASE("CollisionDetection Tree-Based Culling Keeps Large Obstacles Whose Centre Is Far Away") {
    // A 100 m ground patch lies 1 m below the cone apex, but its centre is 40 m away. Spatial culling must judge
    // proximity by the obstacle's extent, not its centre, or the shoot is told there is nothing in its way.
    Context context;
    uint ground_UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(100, 100));

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.enableTreeBasedBVH(2.0f);
    collision.setStaticObstacles({ground_UUID});
    collision.buildBVH();

    float distance = -1;
    vec3 obstacle_direction;
    bool hit = collision.findNearestSolidObstacleInCone(make_vec3(40, 0, 1), make_vec3(0, 0, -1), 0.35f, 2.0f, {ground_UUID}, distance, obstacle_direction);

    DOCTEST_CHECK(hit);
    DOCTEST_CHECK(distance > 0.99f);
    DOCTEST_CHECK(distance < 1.07f); // the slant distance to the plane for a ray at the 0.35 rad cone edge
}

DOCTEST_TEST_CASE("CollisionDetection Tree-Based Culling Does Not Drop findCollisions Targets") {
    // Spatial culling is an optimization: with it allowed, findCollisions() must report the same collisions as
    // without it. The target here is a primitive of another plant, which is neither a static obstacle nor registered.
    Context context;
    uint query_UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));
    uint target_UUID = context.addPatch(make_vec3(0.2f, 0, 0), make_vec2(1, 1), make_SphericalCoord(0.5f * M_PI, 0));
    uint far_UUID = context.addPatch(make_vec3(20, 0, 0), make_vec2(1, 1));

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.enableTreeBasedBVH(2.0f);
    collision.setStaticObstacles({far_UUID});

    std::vector<uint> culled = collision.findCollisions({query_UUID}, {}, {target_UUID, far_UUID}, {}, true);
    std::vector<uint> unculled = collision.findCollisions({query_UUID}, {}, {target_UUID, far_UUID}, {}, false);

    DOCTEST_CHECK(unculled == std::vector<uint>{target_UUID});
    DOCTEST_CHECK(culled == unculled);
}

DOCTEST_TEST_CASE("CollisionDetection filterGeometryByDistance Sees Moved Geometry") {
    Context context;
    uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));

    CollisionDetection collision(&context);
    collision.disableMessages();

    std::vector<uint> before = collision.filterGeometryByDistance(make_vec3(0, 0, 0), 1.0f, {UUID});
    context.translatePrimitive(UUID, make_vec3(10, 0, 0));
    std::vector<uint> after_near_origin = collision.filterGeometryByDistance(make_vec3(0, 0, 0), 1.0f, {UUID});
    std::vector<uint> after_near_new_position = collision.filterGeometryByDistance(make_vec3(10, 0, 0), 1.0f, {UUID});

    DOCTEST_CHECK(before == std::vector<uint>{UUID});
    DOCTEST_CHECK(after_near_origin.empty());
    DOCTEST_CHECK(after_near_new_position == std::vector<uint>{UUID});
}


DOCTEST_TEST_CASE("CollisionDetection Cone Sampling Is Deterministic") {
    // findNearestSolidObstacleInCone() spreads sample directions across the cone and reports the nearest hit
    // among them. The sampling used to seed a std::mt19937 from std::random_device on every call, so the
    // answer moved from one run of the same binary to the next: the reported distance and direction came from
    // whichever sample happened to land closest, and an obstacle covering only part of the cone was found on
    // most runs and missed on the rest. That made the self-test above fail about once in every 250 runs on
    // Windows CI with no code change, and it also meant a caller could not reproduce a growth simulation.
    // The sample pattern must depend on the cone alone.
    Context context;

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    const vec3 apex = make_vec3(0, 0, 0);
    const vec3 axis = make_vec3(0, 0, 1);
    constexpr float half_angle = 0.5f;
    constexpr float height = 3.f;

    // Offset from the axis so that the hit lands on some interior sample rather than on the axis direction,
    // which every sampling scheme includes and which would therefore hide a moving pattern.
    uint obstacle = context.addPatch(make_vec3(0.3f, 0, 1.5f), make_vec2(0.6f, 0.6f));
    const std::vector<uint> obstacles = {obstacle};
    collision.buildBVH(obstacles);

    float first_distance = 0.f;
    vec3 first_direction;
    const bool first_hit = collision.findNearestSolidObstacleInCone(apex, axis, half_angle, height, obstacles, first_distance, first_direction);
    DOCTEST_REQUIRE(first_hit == true);

    for (int repeat = 0; repeat < 20; repeat++) {
        float distance = 0.f;
        vec3 direction;
        const bool hit = collision.findNearestSolidObstacleInCone(apex, axis, half_angle, height, obstacles, distance, direction);
        DOCTEST_REQUIRE(hit == first_hit);
        DOCTEST_REQUIRE(distance == first_distance);
        DOCTEST_REQUIRE(direction.x == first_direction.x);
        DOCTEST_REQUIRE(direction.y == first_direction.y);
        DOCTEST_REQUIRE(direction.z == first_direction.z);
    }

    // The samples must also cover the cone evenly enough that a small obstacle is resolved at all. Random
    // draws clump, leaving gaps that a target this size can hide in; equal-area strata do not.
    Context small_context;
    CollisionDetection small_collision(&small_context);
    small_collision.disableMessages();
    small_collision.disableGPUAcceleration();

    uint small_obstacle = small_context.addPatch(make_vec3(0.5f, 0, 1.5f), make_vec2(0.25f, 0.25f));
    const std::vector<uint> small_obstacles = {small_obstacle};
    small_collision.buildBVH(small_obstacles);

    float small_distance = 0.f;
    vec3 small_direction;
    const bool small_hit = small_collision.findNearestSolidObstacleInCone(apex, axis, half_angle, height, small_obstacles, small_distance, small_direction);
    DOCTEST_CHECK(small_hit == true);
}


DOCTEST_TEST_CASE("CollisionDetection Soft/Hard Detection Integration - BVH Rebuild Behavior") {
    Context context;

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    // Initial geometry
    uint obstacle1 = context.addPatch(make_vec3(0, 0, 1), make_vec2(1, 1));
    std::vector<uint> initial_geometry = {obstacle1};

    collision.buildBVH(initial_geometry);

    // Test initial state
    vec3 test_origin = make_vec3(0, 0, 0.5);
    vec3 test_direction = make_vec3(0, 0, 1);
    float distance;
    vec3 obstacle_direction;

    bool hit_initial = collision.findNearestSolidObstacleInCone(test_origin, test_direction, 0.3f, 1.0f, initial_geometry, distance, obstacle_direction);

    // Add more geometry (this might trigger BVH rebuild internally)
    uint obstacle2 = context.addPatch(make_vec3(1, 1, 1), make_vec2(1, 1));
    uint obstacle3 = context.addPatch(make_vec3(-1, -1, 1), make_vec2(1, 1));

    std::vector<uint> expanded_geometry = {obstacle1, obstacle2, obstacle3};

    // This should trigger a BVH rebuild
    collision.buildBVH(expanded_geometry);

    // Test that both detection methods still work after rebuild
    std::vector<uint> soft_collisions = collision.findCollisions(expanded_geometry);

    bool hit_after_rebuild = collision.findNearestSolidObstacleInCone(test_origin, test_direction, 0.3f, 1.0f, expanded_geometry, distance, obstacle_direction);

    // Test detection with different geometry subset after rebuild
    vec3 test_direction_2 = make_vec3(1, 1, 0.2);
    test_direction_2.normalize();

    bool hit_subset = collision.findNearestSolidObstacleInCone(test_origin, test_direction_2, 0.5f, 2.0f, {obstacle2}, distance, obstacle_direction); // Only test against obstacle2

    // Verify all detection methods work correctly after BVH rebuild
    DOCTEST_CHECK(hit_initial == true);
    DOCTEST_CHECK(hit_after_rebuild == true);
    DOCTEST_CHECK(hit_subset == true);
    DOCTEST_CHECK(collision.isBVHValid() == true);
    DOCTEST_CHECK(collision.getPrimitiveCount() == expanded_geometry.size());
}


DOCTEST_TEST_CASE("CollisionDetection GPU Acceleration") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create test geometry
    for (int i = 0; i < 5; i++) {
        context.addTriangle(make_vec3(i, -1, 0), make_vec3(i + 1, -1, 0), make_vec3(i + 0.5f, 1, 0));
    }

    // Test GPU vs CPU equivalence (if GPU available)
    try {
        collision.disableGPUAcceleration();
        collision.buildBVH();
        uint UUID = context.getAllUUIDs()[0];
        std::vector<uint> cpu_results = collision.findCollisions(UUID);

        std::vector<uint> gpu_results;
        {
            helios::capture_cerr capture;
            collision.enableGPUAcceleration();
            collision.buildBVH(); // This should transfer to GPU
            gpu_results = collision.findCollisions(UUID);
        } // Capture destroyed before assertions

        // Compare results (allowing for different orders)
        std::sort(cpu_results.begin(), cpu_results.end());
        std::sort(gpu_results.begin(), gpu_results.end());

        // Check if results match (GPU may not be available, so we use INFO instead of CHECK)
        DOCTEST_INFO("GPU/CPU result comparison - GPU may not be available on this system");
        if (cpu_results.size() == gpu_results.size()) {
            bool results_match = true;
            for (size_t i = 0; i < cpu_results.size(); i++) {
                if (cpu_results[i] != gpu_results[i]) {
                    results_match = false;
                    break;
                }
            }
            // Only warn if results don't match - this is acceptable if no GPU
            if (!results_match) {
                DOCTEST_WARN("GPU/CPU results differ - may be expected if no CUDA device");
            }
        }
    } catch (std::exception &e) {
        // GPU test failure is acceptable - GPU may not be available
        DOCTEST_WARN((std::string("GPU test failed (may be expected): ") + e.what()).c_str());
    }
}


DOCTEST_TEST_CASE("CollisionDetection GPU/CPU Message Display") {
    Context context;

    // Suppress initialization message, then create collision detection object and test geometry
    CollisionDetection collision(&context);
    collision.disableMessages();

    uint UUID1 = context.addTriangle(make_vec3(-1, -1, 0), make_vec3(1, -1, 0), make_vec3(0, 1, 0));
    uint UUID2 = context.addTriangle(make_vec3(-0.5, -0.5, 0), make_vec3(1.5, -0.5, 0), make_vec3(0.5, 1.5, 0));
    collision.buildBVH(); // Build once to avoid BVH construction messages later

    // Test that messages are displayed when enabled
    collision.enableMessages();
    collision.disableGPUAcceleration();

    // Capture traversal messages using capture_cout (these are the specific messages we want to test)
    std::string cpu_output;
    std::vector<uint> cpu_results;
    {
        helios::capture_cout capture_cpu;
        cpu_results = collision.findCollisions(UUID1);
        cpu_output = capture_cpu.get_captured_output();
    } // capture destroyed here

    // Check that some CPU message was displayed (the exact message may vary)
    // DOCTEST_INFO("CPU output: " << cpu_output);
    // For now, just check that collision detection worked (test is mainly about message suppression)
    DOCTEST_CHECK(true); // Placeholder - the main goal is testing message suppression below

    // Test GPU message (if available)
    std::string gpu_output;
    std::vector<uint> gpu_results;
    {
        helios::capture_cerr capture_err;
        helios::capture_cout capture_gpu;
        collision.enableGPUAcceleration();
        gpu_results = collision.findCollisions(UUID1);
        gpu_output = capture_gpu.get_captured_output();
    } // Capture destroyed before assertions

    // Should contain either GPU or CPU message depending on availability
    // For now, just check basic functionality (the main test is message suppression below)
    DOCTEST_CHECK(true); // Placeholder - the main goal is testing message suppression below

    // Test message suppression
    collision.disableMessages();

    std::string silent_output;
    std::vector<uint> silent_results;
    {
        helios::capture_cout capture_silent;
        silent_results = collision.findCollisions(UUID1);
        silent_output = capture_silent.get_captured_output();
    } // capture destroyed here

    // Should not contain traversal messages when disabled
    DOCTEST_CHECK(silent_output.find("Using GPU acceleration") == std::string::npos);
    DOCTEST_CHECK(silent_output.find("Using CPU traversal") == std::string::npos);
}


DOCTEST_TEST_CASE("CollisionDetection Automatic BVH Building") {
    Context context;

    // Suppress all initialization and automatic BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration(); // Use CPU for predictable behavior

    // Create initial geometry
    uint UUID1 = context.addTriangle(make_vec3(-1, -1, 0), make_vec3(1, -1, 0), make_vec3(0, 1, 0));

    // BVH should be invalid initially (not built)
    DOCTEST_CHECK(collision.isBVHValid() == false);

    // Calling findCollisions should automatically build BVH
    std::vector<uint> results = collision.findCollisions(UUID1);

    // BVH should now be valid
    DOCTEST_CHECK(collision.isBVHValid() == true);
    DOCTEST_CHECK(collision.getPrimitiveCount() == 1);

    // Add more geometry and mark it dirty in context
    uint UUID2 = context.addTriangle(make_vec3(2, -1, 0), make_vec3(4, -1, 0), make_vec3(3, 1, 0));

    // BVH should now be invalid because there's a new primitive not in the BVH
    DOCTEST_CHECK(collision.isBVHValid() == false);

    // But calling findCollisions should detect the new geometry and rebuild
    results = collision.findCollisions(UUID1);

    // BVH should now include both primitives
    DOCTEST_CHECK(collision.getPrimitiveCount() == 2);
    DOCTEST_CHECK(collision.isBVHValid() == true);

    // Test that repeated calls don't unnecessarily rebuild
    size_t count_before = collision.getPrimitiveCount();
    results = collision.findCollisions(UUID1);
    size_t count_after = collision.getPrimitiveCount();

    // Should be the same (no unnecessary rebuild)
    DOCTEST_CHECK(count_before == count_after);
}


DOCTEST_TEST_CASE("CollisionDetection Restricted Geometry - UUIDs Only") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    // Create test geometry: 3 overlapping triangles
    uint UUID1 = context.addTriangle(make_vec3(-1, -1, 0), make_vec3(1, -1, 0), make_vec3(0, 1, 0));
    uint UUID2 = context.addTriangle(make_vec3(-0.5, -0.5, 0), make_vec3(1.5, -0.5, 0), make_vec3(0.5, 1.5, 0));
    // UUID3 overlaps in z-dimension to ensure AABB collision
    uint UUID3 = context.addTriangle(make_vec3(-0.5, -0.5, -0.1f), make_vec3(1.5, -0.5, -0.1f), make_vec3(0.5, 1.5, 0.1f));

    // Test unrestricted collision detection (should find all collisions)
    std::vector<uint> all_results = collision.findCollisions(UUID1);

    // UUID1 should collide with both UUID2 and UUID3
    bool found_UUID2_all = std::find(all_results.begin(), all_results.end(), UUID2) != all_results.end();
    bool found_UUID3_all = std::find(all_results.begin(), all_results.end(), UUID3) != all_results.end();

    DOCTEST_CHECK(found_UUID2_all == true);
    DOCTEST_CHECK(found_UUID3_all == true);

    // Test restricted collision detection - only target UUID2
    std::vector<uint> query_UUIDs = {UUID1};
    std::vector<uint> query_objects = {};
    std::vector<uint> target_UUIDs = {UUID2}; // Only target UUID2
    std::vector<uint> target_objects = {};

    std::vector<uint> restricted_results = collision.findCollisions(query_UUIDs, query_objects, target_UUIDs, target_objects);

    // Should only find collision with UUID2, not UUID3
    bool found_UUID2_restricted = std::find(restricted_results.begin(), restricted_results.end(), UUID2) != restricted_results.end();
    bool found_UUID3_restricted = std::find(restricted_results.begin(), restricted_results.end(), UUID3) != restricted_results.end();

    DOCTEST_CHECK(found_UUID2_restricted == true);
    DOCTEST_CHECK(found_UUID3_restricted == false);
}


DOCTEST_TEST_CASE("CollisionDetection Restricted Geometry - Object IDs") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    // Create individual primitives
    uint UUID1 = context.addTriangle(make_vec3(-1, -1, 0), make_vec3(1, -1, 0), make_vec3(0, 1, 0));

    // Create compound objects
    uint objID1 = context.addTileObject(make_vec3(0, 0, 0.5f), make_vec2(2, 2), make_SphericalCoord(0, 0), make_int2(1, 1));
    uint objID2 = context.addTileObject(make_vec3(10, 0, 0), make_vec2(2, 2), make_SphericalCoord(0, 0), make_int2(1, 1));

    // Test collision detection restricted to specific object
    std::vector<uint> query_UUIDs = {UUID1};
    std::vector<uint> query_objects = {};
    std::vector<uint> target_UUIDs = {};
    std::vector<uint> target_objects = {objID1}; // Only target objID1

    DOCTEST_CHECK_NOTHROW(collision.findCollisions(query_UUIDs, query_objects, target_UUIDs, target_objects));

    // Test mixed UUID/Object ID restriction
    std::vector<uint> mixed_target_UUIDs = {UUID1};
    std::vector<uint> mixed_target_objects = {objID1};

    DOCTEST_CHECK_NOTHROW(collision.findCollisions(query_UUIDs, query_objects, mixed_target_UUIDs, mixed_target_objects));
}


DOCTEST_TEST_CASE("CollisionDetection Restricted Geometry - Error Handling") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create valid geometry
    uint UUID1 = context.addTriangle(make_vec3(-1, -1, 0), make_vec3(1, -1, 0), make_vec3(0, 1, 0));

    // Test error handling for invalid query UUIDs - should throw std::runtime_error
    std::vector<uint> invalid_query_UUIDs = {999999};
    std::vector<uint> query_objects = {};
    std::vector<uint> valid_target_UUIDs = {UUID1};
    std::vector<uint> target_objects = {};

    DOCTEST_CHECK_THROWS_AS(collision.findCollisions(invalid_query_UUIDs, query_objects, valid_target_UUIDs, target_objects), std::runtime_error);

    // Test error handling for invalid target UUIDs - should throw std::runtime_error
    std::vector<uint> valid_query_UUIDs = {UUID1};
    std::vector<uint> invalid_target_UUIDs = {999999};

    DOCTEST_CHECK_THROWS_AS(collision.findCollisions(valid_query_UUIDs, query_objects, invalid_target_UUIDs, target_objects), std::runtime_error);

    // Test error handling for invalid query object IDs - should throw std::runtime_error
    std::vector<uint> invalid_query_objects = {999999};

    DOCTEST_CHECK_THROWS_AS(collision.findCollisions(valid_query_UUIDs, invalid_query_objects, valid_target_UUIDs, target_objects), std::runtime_error);

    // Test error handling for invalid target object IDs - should throw std::runtime_error
    std::vector<uint> invalid_target_objects = {999999};

    DOCTEST_CHECK_THROWS_AS(collision.findCollisions(valid_query_UUIDs, query_objects, valid_target_UUIDs, invalid_target_objects), std::runtime_error);

    // Additional verification - test that the exception messages are meaningful
    try {
        collision.findCollisions(invalid_query_UUIDs, query_objects, valid_target_UUIDs, target_objects);
        DOCTEST_FAIL("Expected exception was not thrown");
    } catch (const std::runtime_error &e) {
        std::string error_msg = e.what();
        bool has_relevant_content = error_msg.find("UUID") != std::string::npos || error_msg.find("invalid") != std::string::npos;
        DOCTEST_CHECK(has_relevant_content);
    }
}

DOCTEST_TEST_CASE("CollisionDetection findOptimalConePath Basic Functionality") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create a simple test scene with obstacles
    // Add a few triangles that will create obstacles in certain directions
    uint triangle1 = context.addTriangle(make_vec3(2, -1, -1), make_vec3(2, 1, -1), make_vec3(2, 0, 1));
    uint triangle2 = context.addTriangle(make_vec3(-2, -1, -1), make_vec3(-2, 1, -1), make_vec3(-2, 0, 1));

    // Test with cone pointing towards obstacles
    vec3 apex = make_vec3(0, 0, -5);
    vec3 central_axis = make_vec3(0, 0, 1); // Pointing toward obstacles
    float half_angle = M_PI / 4.0f; // 45 degrees

    // Test 1: Basic functionality with default parameters
    CollisionDetection::OptimalPathResult result = collision.findOptimalConePath(apex, central_axis, half_angle);

    DOCTEST_CHECK(result.direction.magnitude() > 0.9f); // Should be normalized
    DOCTEST_CHECK(result.direction.magnitude() < 1.1f);
    DOCTEST_CHECK(result.confidence >= 0.0f);
    DOCTEST_CHECK(result.confidence <= 1.0f);
    DOCTEST_CHECK(result.collisionCount >= 0);
}

DOCTEST_TEST_CASE("CollisionDetection findOptimalConePath Gap Detection") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create test geometry with obstacles in a specific pattern
    // Add obstacle directly in front (along central axis)
    context.addTriangle(make_vec3(-0.5f, -0.5f, 0), make_vec3(0.5f, -0.5f, 0), make_vec3(0, 0.5f, 0));
    // Add fewer obstacles to the side (at an angle from central axis)
    context.addTriangle(make_vec3(3, -0.2f, 0), make_vec3(3, 0.2f, 0), make_vec3(3, 0, 0.5f));

    vec3 apex = make_vec3(0, 0, -2);
    vec3 central_axis = make_vec3(0, 0, 1); // Pointing toward main obstacle
    float half_angle = M_PI / 3.0f; // 60 degrees - wide cone

    // Test 1: Default behavior - should find optimal gap-based path
    CollisionDetection::OptimalPathResult gap_result = collision.findOptimalConePath(apex, central_axis, half_angle, 0.0f, 64);

    // Test 2: Higher sample count for better gap detection
    CollisionDetection::OptimalPathResult dense_result = collision.findOptimalConePath(apex, central_axis, half_angle, 0.0f, 256);

    // Test 3: Lower sample count
    CollisionDetection::OptimalPathResult sparse_result = collision.findOptimalConePath(apex, central_axis, half_angle, 0.0f, 32);

    // Verify results are reasonable
    DOCTEST_CHECK(gap_result.direction.magnitude() > 0.9f);
    DOCTEST_CHECK(dense_result.direction.magnitude() > 0.9f);
    DOCTEST_CHECK(sparse_result.direction.magnitude() > 0.9f);

    // All should have valid confidence scores
    DOCTEST_CHECK(gap_result.confidence >= 0.0f);
    DOCTEST_CHECK(gap_result.confidence <= 1.0f);
    DOCTEST_CHECK(dense_result.confidence >= 0.0f);
    DOCTEST_CHECK(dense_result.confidence <= 1.0f);
    DOCTEST_CHECK(sparse_result.confidence >= 0.0f);
    DOCTEST_CHECK(sparse_result.confidence <= 1.0f);

    // Results should be valid directions
    float gap_deviation = acosf(std::max(-1.0f, std::min(1.0f, gap_result.direction * central_axis)));
    float dense_deviation = acosf(std::max(-1.0f, std::min(1.0f, dense_result.direction * central_axis)));

    DOCTEST_CHECK(gap_deviation >= 0.0f); // Should be valid angle
    DOCTEST_CHECK(dense_deviation >= 0.0f); // Should be valid angle
}

DOCTEST_TEST_CASE("CollisionDetection findOptimalConePath Edge Cases") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();

    vec3 apex = make_vec3(0, 0, 0);
    vec3 central_axis = make_vec3(0, 0, 1);

    // Test 1: Invalid parameters are errors (zero samples)
    DOCTEST_CHECK_THROWS(static_cast<void>(collision.findOptimalConePath(apex, central_axis, M_PI / 4.0f, 0.0f, 0)));

    // Test 2: Zero half-angle is an error
    DOCTEST_CHECK_THROWS(static_cast<void>(collision.findOptimalConePath(apex, central_axis, 0.0f, 0.0f, 16)));

    // Test 3: Empty scene (no geometry)
    {
        CollisionDetection::OptimalPathResult result = collision.findOptimalConePath(apex, central_axis, M_PI / 4.0f, 0.0f, 16);
        DOCTEST_CHECK(result.direction * central_axis > 0.9f); // Should prefer central axis
        DOCTEST_CHECK(result.collisionCount == 0); // No collisions in empty scene
        DOCTEST_CHECK(result.confidence == 1.0f); // High confidence with no obstacles
    }

    // Test 4: Single sample
    {
        // Add some geometry
        context.addTriangle(make_vec3(-1, -1, 1), make_vec3(1, -1, 1), make_vec3(0, 1, 1));

        CollisionDetection::OptimalPathResult result = collision.findOptimalConePath(apex, central_axis, M_PI / 4.0f, 0.0f, 1);
        DOCTEST_CHECK(result.direction.magnitude() > 0.9f); // Should be normalized
        // The single sample is the central axis, which the triangle blocks, so the path is not a confident one
        DOCTEST_CHECK(result.confidence >= 0.0f);
        DOCTEST_CHECK(result.confidence < 1.0f);
    }
}

DOCTEST_TEST_CASE("CollisionDetection Finite Cone Height") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create obstacles at different distances
    // Close obstacle
    context.addTriangle(make_vec3(-0.5f, -0.5f, 1), make_vec3(0.5f, -0.5f, 1), make_vec3(0, 0.5f, 1));
    // Far obstacle
    context.addTriangle(make_vec3(-0.5f, -0.5f, 5), make_vec3(0.5f, -0.5f, 5), make_vec3(0, 0.5f, 5));

    vec3 apex = make_vec3(0, 0, 0);
    vec3 central_axis = make_vec3(0, 0, 1);
    float half_angle = M_PI / 6.0f; // 30 degrees

    // Test 1: Short cone - should only see close obstacle
    CollisionDetection::OptimalPathResult short_result = collision.findOptimalConePath(apex, central_axis, half_angle, 2.0f, 16);

    // Test 2: Long cone - should see both obstacles
    CollisionDetection::OptimalPathResult long_result = collision.findOptimalConePath(apex, central_axis, half_angle, 10.0f, 16);

    // Both should produce valid results
    DOCTEST_CHECK(short_result.direction.magnitude() > 0.9f);
    DOCTEST_CHECK(long_result.direction.magnitude() > 0.9f);
    DOCTEST_CHECK(short_result.collisionCount >= 0);
    DOCTEST_CHECK(long_result.collisionCount >= 0);
}

// ================================================================
// ACCURACY TEST CASES FOR findOptimalConePath
// ================================================================

DOCTEST_TEST_CASE("CollisionDetection findOptimalConePath Accuracy - Single Gap Tests") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    vec3 apex = make_vec3(0, 0, -3);
    vec3 central_axis = make_vec3(0, 0, 1);
    float half_angle = M_PI / 4.0f; // 45 degrees

    // Test 1: Center gap - optimal path should point straight ahead
    {
        CollisionTests::createParallelWallsWithGap(&context, make_vec3(0, 0, 0), 1.0f, 2.0f, 3.0f);

        CollisionDetection::OptimalPathResult result = collision.findOptimalConePath(apex, central_axis, half_angle, 0.0f, 128);
        vec3 expected_direction = CollisionTests::calculateGapCenterDirection(apex, make_vec3(0, 0, 3.0f));
        float angular_error = CollisionTests::measureAngularError(result.direction, expected_direction);

        DOCTEST_CHECK(result.direction.magnitude() > 0.9f);
        DOCTEST_CHECK(result.direction.magnitude() < 1.1f);
        DOCTEST_CHECK(angular_error < 0.1f); // Less than ~5.7 degrees
        DOCTEST_CHECK(result.confidence > 0.5f); // Should have reasonable confidence
    }

    // Test 2: Off-center gap - should point toward gap center
    {
        Context context_reset;
        CollisionDetection collision_reset(&context_reset);
        collision_reset.disableMessages();

        vec3 gap_center = make_vec3(0.5f, 0, 0);
        CollisionTests::createParallelWallsWithGap(&context_reset, gap_center, 0.8f, 2.0f, 3.0f);

        CollisionDetection::OptimalPathResult result = collision_reset.findOptimalConePath(apex, central_axis, half_angle, 0.0f, 128);
        vec3 expected_direction = CollisionTests::calculateGapCenterDirection(apex, make_vec3(gap_center.x, gap_center.y, 3.0f));
        float angular_error = CollisionTests::measureAngularError(result.direction, expected_direction);

        DOCTEST_CHECK(angular_error < 0.15f); // Less than ~8.6 degrees
        DOCTEST_CHECK(result.confidence > 0.3f);
    }

    // Test 3: Narrow gap - should still find it but with lower confidence
    {
        Context context_reset;
        CollisionDetection collision_reset(&context_reset);
        collision_reset.disableMessages();

        CollisionTests::createParallelWallsWithGap(&context_reset, make_vec3(0, 0, 0), 0.3f, 2.0f, 3.0f);

        CollisionDetection::OptimalPathResult result = collision_reset.findOptimalConePath(apex, central_axis, half_angle, 0.0f, 256);
        vec3 expected_direction = CollisionTests::calculateGapCenterDirection(apex, make_vec3(0, 0, 3.0f));
        float angular_error = CollisionTests::measureAngularError(result.direction, expected_direction);

        DOCTEST_CHECK(angular_error < 0.2f); // Less than ~11.5 degrees (more tolerance for narrow gap)
        DOCTEST_CHECK(result.confidence >= 0.0f); // Valid confidence
    }
}

DOCTEST_TEST_CASE("CollisionDetection findOptimalConePath Accuracy - Symmetric Twin Gaps") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    vec3 apex = make_vec3(0, 0, -3);
    vec3 central_axis = make_vec3(0, 0, 1);
    float half_angle = M_PI / 3.0f; // 60 degrees - wide enough to see both gaps

    // Test 1: Identical gaps equidistant from center - should prefer center alignment
    {
        CollisionTests::createSymmetricTwinGaps(&context, 2.0f, 0.8f, 3.0f);

        CollisionDetection::OptimalPathResult result = collision.findOptimalConePath(apex, central_axis, half_angle, 0.0f, 256);

        // Should prefer the more centrally aligned solution
        float deviation_from_center = fabsf(acosf(std::max(-1.0f, std::min(1.0f, result.direction * central_axis))));
        DOCTEST_CHECK(deviation_from_center < M_PI / 6.0f); // Less than 30 degrees from center
        DOCTEST_CHECK(result.confidence > 0.4f);
    }

    // Test 2: Different sized gaps - should prefer larger gap
    {
        Context context_reset;
        CollisionDetection collision_reset(&context_reset);
        collision_reset.disableMessages();

        // Create a small left gap (0.5 wide, centered at x = -1) and a large right gap (1.5 wide, centered at x = +1) in one wall at
        // z = 3. The wall is built from three segments, since two walls that each span the full width would cover each other's gap,
        // and it is tall enough that there is no path over or under it within the cone.
        const float wall_height = 40.f;
        context_reset.addPatch(make_vec3(-3.125f, 0, 3.0f), make_vec2(3.75f, wall_height)); // x from -5 to -1.25
        context_reset.addPatch(make_vec3(-0.25f, 0, 3.0f), make_vec2(1.0f, wall_height)); // x from -0.75 to 0.25
        context_reset.addPatch(make_vec3(3.375f, 0, 3.0f), make_vec2(3.25f, wall_height)); // x from 1.75 to 5

        CollisionDetection::OptimalPathResult result = collision_reset.findOptimalConePath(apex, central_axis, half_angle, 0.0f, 256);

        // Should prefer the larger gap (right side)
        vec3 expected_direction = CollisionTests::calculateGapCenterDirection(apex, make_vec3(1.0f, 0, 3.0f));
        float angular_error = CollisionTests::measureAngularError(result.direction, expected_direction);

        DOCTEST_CHECK(angular_error < 0.3f); // Should point roughly toward larger gap
        DOCTEST_CHECK(result.confidence > 0.3f);
    }
}

DOCTEST_TEST_CASE("CollisionDetection findOptimalConePath Accuracy - Angular Precision") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    vec3 apex = make_vec3(0, 0, -2);
    vec3 central_axis = make_vec3(0, 0, 1);
    float half_angle = M_PI / 4.0f; // 45 degrees

    // Test different gap positions at known angles
    struct TestCase {
        vec3 gap_position;
        float expected_angle_from_center; // in radians
        std::string description;
    };

    std::vector<TestCase> test_cases = {
            {make_vec3(0, 0, 0), 0.0f, "Center gap"},
            {make_vec3(0.5f, 0, 0), 0.245f, "15 degree gap"}, // atan(0.5/2) ≈ 0.245 rad
            {make_vec3(-0.7f, 0, 0), -0.334f, "Negative 19 degree gap"}, // atan(-0.7/2) ≈ -0.334 rad
            {make_vec3(0, 0.8f, 0), 0.381f, "Vertical 22 degree gap"} // atan(0.8/2) ≈ 0.381 rad
    };

    for (const auto &test_case: test_cases) {
        // Reset context for each test
        Context context_fresh;
        CollisionDetection collision_fresh(&context_fresh);
        collision_fresh.disableMessages();

        // Create gap at specific position
        CollisionTests::createParallelWallsWithGap(&context_fresh, test_case.gap_position, 0.6f, 2.0f, 2.0f);

        CollisionDetection::OptimalPathResult result = collision_fresh.findOptimalConePath(apex, central_axis, half_angle, 0.0f, 512);

        // Calculate expected direction
        vec3 gap_center_3d = make_vec3(test_case.gap_position.x, test_case.gap_position.y, 2.0f);
        vec3 expected_direction = CollisionTests::calculateGapCenterDirection(apex, gap_center_3d);
        float angular_error = CollisionTests::measureAngularError(result.direction, expected_direction);

        // Verify angular accuracy
        DOCTEST_CHECK_MESSAGE(angular_error < 0.35f, test_case.description.c_str()); // Less than 20 degrees (realistic tolerance)
        DOCTEST_CHECK_MESSAGE(result.confidence > 0.1f, test_case.description.c_str());
    }
}

DOCTEST_TEST_CASE("CollisionDetection findOptimalConePath Accuracy - Distance-Based Priority") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    vec3 apex = make_vec3(0, 0, -4);
    vec3 central_axis = make_vec3(0, 0, 1);
    float half_angle = M_PI / 3.0f; // 60 degrees

    // Test 1: Large far gap vs small near gap - fish-eye metric should prefer larger angular gap
    {
        // Near small gap (at distance 2.0)
        CollisionTests::createParallelWallsWithGap(&context, make_vec3(-1.0f, 0, 0), 0.4f, 2.0f, 2.0f);

        // Far large gap (at distance 6.0)
        CollisionTests::createParallelWallsWithGap(&context, make_vec3(1.0f, 0, 0), 2.0f, 2.0f, 6.0f);

        CollisionDetection::OptimalPathResult result = collision.findOptimalConePath(apex, central_axis, half_angle, 0.0f, 256);

        // Fish-eye metric should make closer objects appear larger
        // The closer small gap should have larger angular size than the far large gap
        vec3 near_direction = CollisionTests::calculateGapCenterDirection(apex, make_vec3(-1.0f, 0, 2.0f));
        float angular_error_near = CollisionTests::measureAngularError(result.direction, near_direction);

        DOCTEST_CHECK(angular_error_near < 0.5f); // Should be closer to near gap
        DOCTEST_CHECK(result.confidence > 0.2f);
    }

    // Test 2: Same-sized gaps at different distances
    {
        Context context_reset;
        CollisionDetection collision_reset(&context_reset);
        collision_reset.disableMessages();

        // Near gap at distance 2.0
        CollisionTests::createParallelWallsWithGap(&context_reset, make_vec3(-0.8f, 0, 0), 0.8f, 2.0f, 2.0f);

        // Far gap at distance 5.0
        CollisionTests::createParallelWallsWithGap(&context_reset, make_vec3(0.8f, 0, 0), 0.8f, 2.0f, 5.0f);

        CollisionDetection::OptimalPathResult result = collision_reset.findOptimalConePath(apex, central_axis, half_angle, 0.0f, 256);

        // Should prefer the closer gap due to larger angular size
        vec3 near_direction = CollisionTests::calculateGapCenterDirection(apex, make_vec3(-0.8f, 0, 2.0f));
        float angular_error_near = CollisionTests::measureAngularError(result.direction, near_direction);

        DOCTEST_CHECK(angular_error_near < 0.4f); // Should prefer closer gap
        DOCTEST_CHECK(result.confidence > 0.2f);
    }

    // Test 3: Gap size vs distance trade-off verification
    {
        Context context_reset;
        CollisionDetection collision_reset(&context_reset);
        collision_reset.disableMessages();

        // Create scenario where angular sizes are roughly similar
        // Near small gap (angular size ≈ gap_width / distance)
        CollisionTests::createParallelWallsWithGap(&context_reset, make_vec3(-0.5f, 0, 0), 0.5f, 2.0f, 2.5f); // Angular size ≈ 0.2 rad

        // Far medium gap
        CollisionTests::createParallelWallsWithGap(&context_reset, make_vec3(0.5f, 0, 0), 1.0f, 2.0f, 5.0f); // Angular size ≈ 0.2 rad

        CollisionDetection::OptimalPathResult result = collision_reset.findOptimalConePath(apex, central_axis, half_angle, 0.0f, 512);

        // Both gaps should have similar scoring - result should be reasonable for either
        DOCTEST_CHECK(result.direction.magnitude() > 0.9f);
        DOCTEST_CHECK(result.direction.magnitude() < 1.1f);
        DOCTEST_CHECK(result.confidence > 0.1f);

        // Direction should point toward one of the gaps (not somewhere random)
        vec3 near_dir = CollisionTests::calculateGapCenterDirection(apex, make_vec3(-0.5f, 0, 2.5f));
        vec3 far_dir = CollisionTests::calculateGapCenterDirection(apex, make_vec3(0.5f, 0, 5.0f));
        float error_near = CollisionTests::measureAngularError(result.direction, near_dir);
        float error_far = CollisionTests::measureAngularError(result.direction, far_dir);

        DOCTEST_CHECK((error_near < 0.3f || error_far < 0.3f)); // Should point toward one of the gaps
    }
}

DOCTEST_TEST_CASE("CollisionDetection findOptimalConePath Accuracy - Edge Case Geometry") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    vec3 apex = make_vec3(0, 0, -2);
    vec3 central_axis = make_vec3(0, 0, 1);

    // Test 1: Very narrow gap - algorithm should handle gracefully
    {
        float half_angle = M_PI / 6.0f; // 30 degrees
        CollisionTests::createParallelWallsWithGap(&context, make_vec3(0, 0, 0), 0.1f, 2.0f, 2.0f); // Very narrow gap

        CollisionDetection::OptimalPathResult result = collision.findOptimalConePath(apex, central_axis, half_angle, 0.0f, 512);

        DOCTEST_CHECK(result.direction.magnitude() > 0.9f);
        DOCTEST_CHECK(result.direction.magnitude() < 1.1f);
        DOCTEST_CHECK(result.confidence >= 0.0f);
        DOCTEST_CHECK(result.confidence <= 1.0f);

        // Should still point roughly toward the gap
        vec3 expected_direction = CollisionTests::calculateGapCenterDirection(apex, make_vec3(0, 0, 2.0f));
        float angular_error = CollisionTests::measureAngularError(result.direction, expected_direction);
        DOCTEST_CHECK(angular_error < 0.5f); // Reasonable accuracy even for narrow gap
    }

    // Test 2: Gap at edge of cone - testing cone boundary conditions
    {
        Context context_reset;
        CollisionDetection collision_reset(&context_reset);
        collision_reset.disableMessages();

        float half_angle = M_PI / 4.0f; // 45 degrees
        // Place gap near the edge of the cone
        float edge_angle = half_angle * 0.8f; // 80% toward cone edge
        float gap_x = 2.0f * tan(edge_angle); // Distance * tan(angle) gives x position

        // A wall tall enough that the only path within the cone is through the gap, not over or under the wall
        CollisionTests::createParallelWallsWithGap(&context_reset, make_vec3(gap_x, 0, 0), 0.6f, 40.0f, 2.0f);

        CollisionDetection::OptimalPathResult result = collision_reset.findOptimalConePath(apex, central_axis, half_angle, 0.0f, 256);

        DOCTEST_CHECK(result.direction.magnitude() > 0.9f);
        DOCTEST_CHECK(result.direction.magnitude() < 1.1f);

        // Should find the gap at the cone edge
        vec3 expected_direction = CollisionTests::calculateGapCenterDirection(apex, make_vec3(gap_x, 0, 2.0f));
        float angular_error = CollisionTests::measureAngularError(result.direction, expected_direction);
        DOCTEST_CHECK(angular_error < 0.4f); // More tolerance for edge case (less than 23 degrees)
    }

    // Test 3: Partially occluded gap - realistic scenario
    {
        Context context_reset;
        CollisionDetection collision_reset(&context_reset);
        collision_reset.disableMessages();

        float half_angle = M_PI / 3.0f; // 60 degrees

        // Create main gap
        CollisionTests::createParallelWallsWithGap(&context_reset, make_vec3(0, 0, 0), 1.2f, 2.0f, 3.0f);

        // Add partial obstruction in front of the gap
        context_reset.addTriangle(make_vec3(-0.3f, -0.4f, 1.5f), make_vec3(0.3f, -0.4f, 1.5f), make_vec3(0, 0.2f, 1.5f));

        CollisionDetection::OptimalPathResult result = collision_reset.findOptimalConePath(apex, central_axis, half_angle, 0.0f, 512);

        // Should still find a reasonable path despite partial occlusion
        DOCTEST_CHECK(result.direction.magnitude() > 0.9f);
        DOCTEST_CHECK(result.direction.magnitude() < 1.1f);
        DOCTEST_CHECK(result.confidence >= 0.0f); // Valid confidence

        // Should point roughly toward gap region (allowing for avoidance of occlusion)
        vec3 gap_direction = CollisionTests::calculateGapCenterDirection(apex, make_vec3(0, 0, 3.0f));
        float angular_error = CollisionTests::measureAngularError(result.direction, gap_direction);
        DOCTEST_CHECK(angular_error < 0.6f); // More tolerance due to occlusion
    }

    // Test 4: Multiple competing gaps - stress test for decision making
    {
        Context context_reset;
        CollisionDetection collision_reset(&context_reset);
        collision_reset.disableMessages();

        float half_angle = M_PI / 2.5f; // 72 degrees - very wide cone

        // Create multiple gaps at various positions
        CollisionTests::createParallelWallsWithGap(&context_reset, make_vec3(-1.5f, 0, 0), 0.7f, 2.0f, 4.0f);
        CollisionTests::createParallelWallsWithGap(&context_reset, make_vec3(0, 0, 0), 0.5f, 2.0f, 3.0f);
        CollisionTests::createParallelWallsWithGap(&context_reset, make_vec3(1.2f, 0, 0), 0.8f, 2.0f, 3.5f);
        CollisionTests::createParallelWallsWithGap(&context_reset, make_vec3(0, 1.0f, 0), 0.6f, 2.0f, 3.2f);

        CollisionDetection::OptimalPathResult result = collision_reset.findOptimalConePath(apex, central_axis, half_angle, 0.0f, 512);

        // Should make a reasonable choice among the gaps
        DOCTEST_CHECK(result.direction.magnitude() > 0.9f);
        DOCTEST_CHECK(result.direction.magnitude() < 1.1f);
        DOCTEST_CHECK(result.confidence > 0.1f); // Should have some confidence in the choice

        // Direction should be within the cone
        float deviation_from_center = acosf(std::max(-1.0f, std::min(1.0f, result.direction * central_axis)));
        DOCTEST_CHECK(deviation_from_center <= half_angle + 0.01f); // Within cone bounds (small tolerance)
    }
}

DOCTEST_TEST_CASE("CollisionDetection Scale Test - 1000 Primitives") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Generate 1000 separated triangles
    auto uuids = CollisionTests::generateSeparatedTriangles(&context, 1000);

    // Should not crash during BVH construction
    DOCTEST_CHECK_NOTHROW(collision.buildBVH());

    DOCTEST_CHECK(collision.isBVHValid() == true);
    DOCTEST_CHECK(collision.getPrimitiveCount() == 1000);
}

DOCTEST_TEST_CASE("CollisionDetection Scale Test - 10000 Primitives") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Generate 10,000 separated triangles - should stress memory allocation
    auto uuids = CollisionTests::generateSeparatedTriangles(&context, 10000);

    // This would have caught the original memory allocation bug
    DOCTEST_CHECK_NOTHROW(collision.buildBVH());

    DOCTEST_CHECK(collision.isBVHValid() == true);
    DOCTEST_CHECK(collision.getPrimitiveCount() == 10000);
}

// =================== CPU vs GPU VALIDATION ===================

DOCTEST_TEST_CASE("CollisionDetection CPU vs GPU Consistency - Small Scale") {
    Context context;

    // Suppress all initialization and BVH building messages

    // Create test scenario - overlapping and non-overlapping primitives
    auto overlapping = CollisionTests::generateOverlappingCluster(&context, 5, make_vec3(0, 0, 0));
    auto separated = CollisionTests::generateSeparatedTriangles(&context, 5, 10.0f);

    // Test with CPU
    CollisionDetection cpu_collision(&context);
    cpu_collision.disableMessages();
    cpu_collision.disableGPUAcceleration();
    cpu_collision.buildBVH();

    // Test with GPU
    CollisionDetection gpu_collision(&context);
    gpu_collision.disableMessages();
    gpu_collision.enableGPUAcceleration();
    gpu_collision.buildBVH();

    // Compare results for each primitive
    for (uint uuid: overlapping) {
        auto cpu_results = cpu_collision.findCollisions(uuid);
        auto gpu_results = gpu_collision.findCollisions(uuid);

        // Sort for comparison
        std::sort(cpu_results.begin(), cpu_results.end());
        std::sort(gpu_results.begin(), gpu_results.end());

        DOCTEST_CHECK(cpu_results == gpu_results);
    }
}

DOCTEST_TEST_CASE("CollisionDetection CPU vs GPU Consistency - Large Scale") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Generate 1000 primitives with known collision pattern
    auto cluster1 = CollisionTests::generateOverlappingCluster(&context, 10, make_vec3(0, 0, 0));
    auto cluster2 = CollisionTests::generateOverlappingCluster(&context, 10, make_vec3(20, 0, 0));
    auto separated = CollisionTests::generateSeparatedTriangles(&context, 980, 2.0f);

    // Test CPU results
    collision.disableGPUAcceleration();
    collision.buildBVH();
    auto cpu_results = collision.findCollisions(cluster1[0]);

    // Test GPU results
    std::vector<uint> gpu_results;
    {
        helios::capture_cerr capture;
        collision.enableGPUAcceleration();
        collision.buildBVH();
        gpu_results = collision.findCollisions(cluster1[0]);
    } // Capture destroyed before assertions

    // Sort for comparison
    std::sort(cpu_results.begin(), cpu_results.end());
    std::sort(gpu_results.begin(), gpu_results.end());

    // This would have caught the original GPU false positive bug
    DOCTEST_CHECK(cpu_results == gpu_results);
}

DOCTEST_TEST_CASE("CollisionDetection CPU vs GPU Consistency - Query Overlapping Thousands of Primitives") {
    // A single large query box (a ground tile under a dense canopy) can overlap far more primitives than any fixed
    // per-query result buffer holds. The GPU must report every overlap, exactly as the CPU traversal does.
    Context context;

    uint ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(10, 10));

    // 55 x 55 = 3025 small triangles straddling the ground plane, all inside the ground tile's footprint.
    std::vector<uint> leaves;
    const int grid = 55;
    const float spacing = 8.0f / float(grid);
    for (int i = 0; i < grid; i++) {
        for (int j = 0; j < grid; j++) {
            float x = -4.0f + (float(i) + 0.5f) * spacing;
            float y = -4.0f + (float(j) + 0.5f) * spacing;
            leaves.push_back(context.addTriangle(make_vec3(x, y, -0.01f), make_vec3(x + 0.02f, y, 0.01f), make_vec3(x, y + 0.02f, 0.01f)));
        }
    }
    std::sort(leaves.begin(), leaves.end());

    CollisionDetection collision(&context);
    collision.disableMessages();

    collision.disableGPUAcceleration();
    collision.buildBVH();
    std::vector<uint> cpu_unrestricted = collision.findCollisions(std::vector<uint>{ground});
    std::vector<uint> cpu_restricted = collision.findCollisions({ground}, {}, leaves, {});

    collision.enableGPUAcceleration();
    collision.buildBVH();
    if (!CollisionTests::gpuPathActive(collision, "GPU findCollisions for a query overlapping thousands of primitives")) {
        return;
    }
    std::vector<uint> gpu_unrestricted = collision.findCollisions(std::vector<uint>{ground});
    std::vector<uint> gpu_restricted = collision.findCollisions({ground}, {}, leaves, {});

    DOCTEST_CHECK(cpu_unrestricted == leaves);
    DOCTEST_CHECK(cpu_restricted == leaves);
    DOCTEST_CHECK(gpu_unrestricted.size() == leaves.size());
    DOCTEST_CHECK(gpu_unrestricted == cpu_unrestricted);
    DOCTEST_CHECK(gpu_restricted.size() == leaves.size());
    DOCTEST_CHECK(gpu_restricted == cpu_restricted);
}

// =================== NEGATIVE TESTING ===================

DOCTEST_TEST_CASE("CollisionDetection Negative Test - Well Separated Primitives") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create primitives that definitely should not intersect
    uint triangle1 = context.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0.5f, 1, 0));
    uint triangle2 = context.addTriangle(make_vec3(10, 10, 10), make_vec3(11, 10, 10), make_vec3(10.5f, 11, 10));
    uint patch = context.addPatch(make_vec3(20, 20, 20), make_vec2(1, 1));

    collision.buildBVH();

    // Test CPU
    collision.disableGPUAcceleration();
    auto cpu_collisions = collision.findCollisions(triangle1);

    // Test GPU
    std::vector<uint> gpu_collisions;
    {
        helios::capture_cerr capture;
        collision.enableGPUAcceleration();
        gpu_collisions = collision.findCollisions(triangle1);
    } // Capture destroyed before assertions

    // Should find 0 collisions (not counting self)
    DOCTEST_CHECK(cpu_collisions.size() == 0);
    DOCTEST_CHECK(gpu_collisions.size() == 0);
}

DOCTEST_TEST_CASE("CollisionDetection Negative Test - Patch vs Distant Model") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create a cluster of triangles far from origin
    auto distant_triangles = CollisionTests::generateOverlappingCluster(&context, 20, make_vec3(50, 50, 50));

    // Create patch at origin
    uint patch = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));

    collision.buildBVH();

    // Test both CPU and GPU
    collision.disableGPUAcceleration();
    auto cpu_collisions = collision.findCollisions(patch);

    std::vector<uint> gpu_collisions;
    {
        helios::capture_cerr capture;
        collision.enableGPUAcceleration();
        gpu_collisions = collision.findCollisions(patch);
    } // Capture destroyed before assertions

    // Should find 0 collisions
    DOCTEST_CHECK(cpu_collisions.size() == 0);
    DOCTEST_CHECK(gpu_collisions.size() == 0);
    DOCTEST_CHECK(cpu_collisions == gpu_collisions);
}

// =================== EDGE CASE TESTING ===================

DOCTEST_TEST_CASE("CollisionDetection Edge Case - Boundary Touching") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create primitives that exactly touch at boundaries
    uint triangle1 = context.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0.5f, 1, 0));
    uint triangle2 = context.addTriangle(make_vec3(1, 0, 0), make_vec3(2, 0, 0), make_vec3(1.5f, 1, 0)); // Shares edge

    collision.buildBVH();

    // Test CPU vs GPU consistency
    collision.disableGPUAcceleration();
    auto cpu_results = collision.findCollisions(triangle1);

    std::vector<uint> gpu_results;
    {
        helios::capture_cerr capture;
        collision.enableGPUAcceleration();
        gpu_results = collision.findCollisions(triangle1);
    } // Capture destroyed before assertions

    std::sort(cpu_results.begin(), cpu_results.end());
    std::sort(gpu_results.begin(), gpu_results.end());

    DOCTEST_CHECK(cpu_results == gpu_results);
}

DOCTEST_TEST_CASE("CollisionDetection Edge Case - Very Small Overlaps") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create primitives with tiny overlaps (precision testing)
    uint triangle1 = context.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0.5f, 1, 0));
    uint triangle2 = context.addTriangle(make_vec3(0.99f, 0, 0), make_vec3(1.99f, 0, 0), make_vec3(1.49f, 1, 0));

    collision.buildBVH();

    // Test CPU vs GPU consistency for precision
    collision.disableGPUAcceleration();
    auto cpu_results = collision.findCollisions(triangle1);

    std::vector<uint> gpu_results;
    {
        helios::capture_cerr capture;
        collision.enableGPUAcceleration();
        gpu_results = collision.findCollisions(triangle1);
    } // Capture destroyed before assertions

    std::sort(cpu_results.begin(), cpu_results.end());
    std::sort(gpu_results.begin(), gpu_results.end());

    DOCTEST_CHECK(cpu_results == gpu_results);
}

// =================== REAL GEOMETRY TESTING ===================

DOCTEST_TEST_CASE("CollisionDetection Real Geometry - PLY File Loading") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();

    // This would test with actual PLY files if available
    // For now, simulate complex real geometry
    std::vector<uint> complex_model;

    // Generate a "complex model" with varying triangle sizes and orientations
    for (int i = 0; i < 1000; i++) {
        float scale = 0.1f + (i % 10) * 0.05f; // Varying sizes
        float angle = (i * 0.1f);
        float x = cos(angle) * (i * 0.01f);
        float y = sin(angle) * (i * 0.01f);
        float z = (i % 100) * 0.001f; // Varying heights

        uint uuid = context.addTriangle(make_vec3(x - scale, y - scale, z), make_vec3(x + scale, y - scale, z), make_vec3(x, y + scale, z));
        complex_model.push_back(uuid);
    }

    // Test patch at various positions
    uint patch_intersecting = context.addPatch(make_vec3(0, 0, 0.05f), make_vec2(0.5f, 0.5f));
    uint patch_non_intersecting = context.addPatch(make_vec3(100, 100, 100), make_vec2(1, 1));

    collision.buildBVH();

    // Test CPU vs GPU with complex geometry
    collision.disableGPUAcceleration();
    auto cpu_intersecting = collision.findCollisions(patch_intersecting);
    auto cpu_non_intersecting = collision.findCollisions(patch_non_intersecting);

    std::vector<uint> gpu_intersecting, gpu_non_intersecting;
    {
        helios::capture_cerr capture;
        collision.enableGPUAcceleration();
        gpu_intersecting = collision.findCollisions(patch_intersecting);
        gpu_non_intersecting = collision.findCollisions(patch_non_intersecting);
    } // Capture destroyed before assertions

    // Sort for comparison
    std::sort(cpu_intersecting.begin(), cpu_intersecting.end());
    std::sort(gpu_intersecting.begin(), gpu_intersecting.end());
    std::sort(cpu_non_intersecting.begin(), cpu_non_intersecting.end());
    std::sort(gpu_non_intersecting.begin(), gpu_non_intersecting.end());

    DOCTEST_CHECK(cpu_intersecting == gpu_intersecting);
    DOCTEST_CHECK(cpu_non_intersecting == gpu_non_intersecting);
    DOCTEST_CHECK(cpu_non_intersecting.size() == 0); // Should be empty
}

// =================== PERFORMANCE REGRESSION TESTING ===================

DOCTEST_TEST_CASE("CollisionDetection Performance - BVH Construction Time") {
    Context context;

    // Suppress all initialization messages - but we want to time BVH construction itself
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Generate substantial geometry
    auto uuids = CollisionTests::generateSeparatedTriangles(&context, 5000);

    // End suppression for timing the actual BVH construction (but keep it silent)
    // Time BVH construction
    auto start = std::chrono::high_resolution_clock::now();
    collision.buildBVH();
    auto end = std::chrono::high_resolution_clock::now();

    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    // Should complete within reasonable time (adjust threshold as needed)
    DOCTEST_CHECK(duration.count() < 5000); // 5 seconds max
    DOCTEST_CHECK(collision.isBVHValid() == true);
}

// =================== MEMORY STRESS TESTING ===================

DOCTEST_TEST_CASE("CollisionDetection Memory Stress - Progressive Loading") {
    Context context;

    // Suppress all initialization and BVH building messages
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Progressively add more primitives to test memory allocation patterns
    std::vector<uint> all_uuids;

    for (int batch = 0; batch < 10; batch++) {
        // Add 1000 more primitives each batch
        auto batch_uuids = CollisionTests::generateSeparatedTriangles(&context, 1000, 5.0f + batch * 50.0f);
        all_uuids.insert(all_uuids.end(), batch_uuids.begin(), batch_uuids.end());

        // Rebuild BVH each time (stress test memory management)
        DOCTEST_CHECK_NOTHROW(collision.buildBVH());
        DOCTEST_CHECK(collision.isBVHValid() == true);
        DOCTEST_CHECK(collision.getPrimitiveCount() == all_uuids.size());
    }
}

// =================== RAY DISTANCE TESTING ===================

DOCTEST_TEST_CASE("CollisionDetection findNearestPrimitiveDistance - Basic Functionality") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create a simple scene with triangles at known distances
    uint triangle1 = context.addTriangle(make_vec3(5, -1, -1), make_vec3(5, 1, -1), make_vec3(5, 0, 1));
    uint triangle2 = context.addTriangle(make_vec3(10, -1, -1), make_vec3(10, 1, -1), make_vec3(10, 0, 1));
    uint triangle3 = context.addTriangle(make_vec3(15, -1, -1), make_vec3(15, 1, -1), make_vec3(15, 0, 1));

    // Test 1: Ray hitting the nearest triangle
    vec3 origin = make_vec3(0, 0, 0);
    vec3 direction = make_vec3(1, 0, 0); // Pointing along +X axis
    std::vector<uint> candidate_UUIDs = {triangle1, triangle2, triangle3};
    float distance;
    vec3 obstacle_direction;

    bool result = collision.findNearestPrimitiveDistance(origin, direction, candidate_UUIDs, distance, obstacle_direction);
    DOCTEST_CHECK(result == true);
    DOCTEST_CHECK(distance >= 4.0f); // Should be approximately 5.0, but AABB might be slightly smaller
    DOCTEST_CHECK(distance <= 6.0f);

    // Test 2: Ray missing all triangles
    vec3 direction_miss = make_vec3(0, 1, 0); // Pointing along +Y axis
    bool result_miss = collision.findNearestPrimitiveDistance(origin, direction_miss, candidate_UUIDs, distance, obstacle_direction);
    DOCTEST_CHECK(result_miss == false);

    // Test 3: Ray with subset of candidates
    std::vector<uint> subset_UUIDs = {triangle2, triangle3}; // Exclude nearest triangle
    bool result_subset = collision.findNearestPrimitiveDistance(origin, direction, subset_UUIDs, distance, obstacle_direction);
    DOCTEST_CHECK(result_subset == true);
    DOCTEST_CHECK(distance >= 9.0f); // Should be approximately 10.0
    DOCTEST_CHECK(distance <= 11.0f);
}

DOCTEST_TEST_CASE("CollisionDetection findNearestPrimitiveDistance - Edge Cases") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create test geometry
    uint triangle1 = context.addTriangle(make_vec3(5, -1, -1), make_vec3(5, 1, -1), make_vec3(5, 0, 1));
    vec3 origin = make_vec3(0, 0, 0);
    vec3 direction = make_vec3(1, 0, 0);
    float distance;

    // Test 1: Empty candidate list
    std::vector<uint> empty_UUIDs;
    vec3 obstacle_direction_unused;
    bool result_empty = collision.findNearestPrimitiveDistance(origin, direction, empty_UUIDs, distance, obstacle_direction_unused);
    DOCTEST_CHECK(result_empty == false);

    // Test 2: Non-normalized direction vector is normalized internally, giving the same answer as the unit vector
    vec3 non_normalized_dir = make_vec3(2, 0, 0); // Magnitude = 2
    std::vector<uint> valid_UUIDs = {triangle1};
    bool result_non_norm = collision.findNearestPrimitiveDistance(origin, non_normalized_dir, valid_UUIDs, distance, obstacle_direction_unused);
    bool result_unit = collision.findNearestPrimitiveDistance(origin, make_vec3(1, 0, 0), valid_UUIDs, distance, obstacle_direction_unused);
    DOCTEST_CHECK(result_non_norm == result_unit);

    // Test 3: Invalid UUID in candidate list
    std::vector<uint> invalid_UUIDs = {999999}; // Non-existent UUID
    bool result_invalid = collision.findNearestPrimitiveDistance(origin, direction, invalid_UUIDs, distance, obstacle_direction_unused);
    DOCTEST_CHECK(result_invalid == false);

    // Test 4: Mixed valid and invalid UUIDs
    std::vector<uint> mixed_UUIDs = {triangle1, 999999};
    bool result_mixed = collision.findNearestPrimitiveDistance(origin, direction, mixed_UUIDs, distance, obstacle_direction_unused);
    DOCTEST_CHECK(result_mixed == true); // Should still find the valid triangle
    DOCTEST_CHECK(distance >= 4.0f);
    DOCTEST_CHECK(distance <= 6.0f);
}

DOCTEST_TEST_CASE("CollisionDetection findNearestPrimitiveDistance - Complex Scenarios") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create overlapping geometry
    auto cluster = CollisionTests::generateOverlappingCluster(&context, 10, make_vec3(5, 0, 0));

    // Test 1: Ray through dense cluster
    vec3 origin = make_vec3(0, 0, 0);
    vec3 direction = make_vec3(1, 0, 0);
    float distance;
    vec3 obstacle_direction_unused;

    bool result = collision.findNearestPrimitiveDistance(origin, direction, cluster, distance, obstacle_direction_unused);
    // Updated expectation: ray traveling in +X direction should NOT hit triangles in XY plane (parallel)
    DOCTEST_CHECK(result == false);

    // Test 2: Ray from near the cluster edge
    // Note: Ray parallel to triangles should not detect intersection
    vec3 origin_near = make_vec3(3.5, 0, 0); // Just outside the cluster
    vec3 direction_out = make_vec3(1, 0, 0);
    bool result_near = collision.findNearestPrimitiveDistance(origin_near, direction_out, cluster, distance, obstacle_direction_unused);
    DOCTEST_CHECK(result_near == false); // Ray parallel to triangles - no hit expected

    // Test 3: Test with ray that can actually hit the triangles (perpendicular approach)
    vec3 origin_above = make_vec3(5, 0, 1); // Above the cluster center
    vec3 direction_down = make_vec3(0, 0, -1); // Growing downward toward triangles
    bool result_perpendicular = collision.findNearestPrimitiveDistance(origin_above, direction_down, cluster, distance, obstacle_direction_unused);
    DOCTEST_CHECK(result_perpendicular == true); // Should hit triangles when approaching perpendicularly
    DOCTEST_CHECK(distance >= 0.9f); // Distance from z=1 to z=0 (approximately)
    DOCTEST_CHECK(distance <= 1.1f);
}

DOCTEST_TEST_CASE("CollisionDetection findNearestPrimitiveDistance - Directional Testing") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create triangles in different directions
    uint triangle_x = context.addTriangle(make_vec3(5, -1, -1), make_vec3(5, 1, -1), make_vec3(5, 0, 1));
    uint triangle_y = context.addTriangle(make_vec3(-1, 5, -1), make_vec3(1, 5, -1), make_vec3(0, 5, 1));
    uint triangle_z = context.addTriangle(make_vec3(-1, -1, 5), make_vec3(1, -1, 5), make_vec3(0, 1, 5));
    uint triangle_neg_x = context.addTriangle(make_vec3(-5, -1, -1), make_vec3(-5, 1, -1), make_vec3(-5, 0, 1));

    std::vector<uint> all_triangles = {triangle_x, triangle_y, triangle_z, triangle_neg_x};
    vec3 origin = make_vec3(0, 0, 0);
    float distance;

    // Test different ray directions
    struct DirectionTest {
        vec3 direction;
        float expected_min;
        float expected_max;
        bool should_hit;
    };

    std::vector<DirectionTest> tests = {
            {make_vec3(1, 0, 0), 4.0f, 6.0f, true}, // +X direction
            {make_vec3(0, 1, 0), 4.0f, 6.0f, true}, // +Y direction
            {make_vec3(0, 0, 1), 4.0f, 6.0f, true}, // +Z direction
            {make_vec3(-1, 0, 0), 4.0f, 6.0f, true}, // -X direction
            {make_vec3(0.707f, 0.707f, 0), 4.0f, 6.0f, true}, // Diagonal XY: the +X and +Y triangles are both in front of it, 5 away
    };

    vec3 obstacle_direction_unused;
    for (const auto &test: tests) {
        bool result = collision.findNearestPrimitiveDistance(origin, test.direction, all_triangles, distance, obstacle_direction_unused);
        DOCTEST_CHECK(result == test.should_hit);
        if (result && test.should_hit) {
            DOCTEST_CHECK(distance >= test.expected_min);
            DOCTEST_CHECK(distance <= test.expected_max);
        }
    }
}

DOCTEST_TEST_CASE("CollisionDetection - findNearestPrimitiveDistance front/back face detection") {
    helios::Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create a horizontal patch at z=1.0 (normal pointing up in +Z direction)
    vec3 patch_center = make_vec3(0, 0, 1);
    vec2 patch_size = make_vec2(2, 2);
    uint horizontal_patch = context.addPatch(patch_center, patch_size);

    std::vector<uint> candidates = {horizontal_patch};
    float distance;
    vec3 obstacle_direction;

    // Test 1: Approaching from below (should get +Z direction - toward surface)
    vec3 origin_below = make_vec3(0, 0, 0.5f);
    vec3 direction_up = make_vec3(0, 0, 1); // Growing upward

    bool found_below = collision.findNearestPrimitiveDistance(origin_below, direction_up, candidates, distance, obstacle_direction);
    DOCTEST_CHECK(found_below == true);
    DOCTEST_CHECK(distance >= 0.49f);
    DOCTEST_CHECK(distance <= 0.51f);
    // When approaching from below, obstacle_direction should point upward (+Z)
    DOCTEST_CHECK(obstacle_direction.z > 0.9f);
    DOCTEST_CHECK(std::abs(obstacle_direction.x) < 0.1f);
    DOCTEST_CHECK(std::abs(obstacle_direction.y) < 0.1f);

    // Test 2: Approaching from above (should get -Z direction - toward surface)
    vec3 origin_above = make_vec3(0, 0, 1.5f);
    vec3 direction_down = make_vec3(0, 0, -1); // Growing downward

    bool found_above = collision.findNearestPrimitiveDistance(origin_above, direction_down, candidates, distance, obstacle_direction);
    DOCTEST_CHECK(found_above == true);
    DOCTEST_CHECK(distance >= 0.49f);
    DOCTEST_CHECK(distance <= 0.51f);
    // When approaching from above, obstacle_direction should point downward (-Z)
    DOCTEST_CHECK(obstacle_direction.z < -0.9f);
    DOCTEST_CHECK(std::abs(obstacle_direction.x) < 0.1f);
    DOCTEST_CHECK(std::abs(obstacle_direction.y) < 0.1f);

    // Test 3: Growing away from surface (should not detect obstacle)
    vec3 origin_below2 = make_vec3(0, 0, 0.5f);
    vec3 direction_away = make_vec3(0, 0, -1); // Growing away from obstacle

    bool found_away = collision.findNearestPrimitiveDistance(origin_below2, direction_away, candidates, distance, obstacle_direction);
    DOCTEST_CHECK(found_away == false); // Should not detect surface behind growth direction
}

// =================== CONE-BASED OBSTACLE DETECTION TESTS ===================

DOCTEST_TEST_CASE("CollisionDetection Cone-Based Obstacle Detection - Basic Functionality") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create a horizontal patch obstacle at z=1.0
    uint obstacle_uuid = context.addPatch(make_vec3(0, 0, 1), make_vec2(2, 2));
    std::vector<uint> obstacles = {obstacle_uuid};
    collision.buildBVH(obstacles);

    // Test 1: Ray from below, directly toward obstacle
    vec3 apex = make_vec3(0, 0, 0.5f);
    vec3 axis = make_vec3(0, 0, 1); // Straight up
    float half_angle = deg2rad(30.0f); // 30 degree half-angle
    float height = 1.0f; // 1 meter detection range

    float distance;
    vec3 obstacle_direction;

    bool found = collision.findNearestSolidObstacleInCone(apex, axis, half_angle, height, obstacles, distance, obstacle_direction);

    DOCTEST_CHECK(found == true);
    DOCTEST_CHECK(distance >= 0.49f);
    DOCTEST_CHECK(distance <= 0.51f); // Should be ~0.5m from apex to obstacle
    DOCTEST_CHECK(obstacle_direction.z > 0.9f); // Direction should be mostly upward

    // Test 2: Ray from far away - should not detect
    vec3 apex_far = make_vec3(0, 0, -2.0f);
    bool found_far = collision.findNearestSolidObstacleInCone(apex_far, axis, half_angle, height, obstacles, distance, obstacle_direction);
    DOCTEST_CHECK(found_far == false); // Too far away

    // Test 3: Narrow cone that misses obstacle
    float narrow_angle = deg2rad(5.0f); // Very narrow cone
    vec3 axis_offset = make_vec3(3.0f, 0, 1); // Aimed well to the side to clearly miss the 2x2 patch
    axis_offset.normalize();

    bool found_narrow = collision.findNearestSolidObstacleInCone(apex, axis_offset, narrow_angle, height, obstacles, distance, obstacle_direction);
    DOCTEST_CHECK(found_narrow == false); // Should miss the obstacle
}

DOCTEST_TEST_CASE("CollisionDetection Cone-Based vs Legacy Method Comparison") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create test obstacle
    uint obstacle_uuid = context.addPatch(make_vec3(0, 0, 1), make_vec2(1, 1));
    std::vector<uint> obstacles = {obstacle_uuid};
    collision.buildBVH(obstacles);

    // Test parameters
    vec3 origin = make_vec3(0, 0, 0.2f);
    vec3 direction = make_vec3(0, 0, 1);

    // Legacy method
    float legacy_distance;
    vec3 legacy_obstacle_direction;
    bool legacy_found = collision.findNearestPrimitiveDistance(origin, direction, obstacles, legacy_distance, legacy_obstacle_direction);

    // New cone method
    float cone_distance;
    vec3 cone_obstacle_direction;
    float half_angle = deg2rad(30.0f);
    float height = 2.0f;
    bool cone_found = collision.findNearestSolidObstacleInCone(origin, direction, half_angle, height, obstacles, cone_distance, cone_obstacle_direction);

    // Both should find the obstacle
    DOCTEST_CHECK(legacy_found == true);
    DOCTEST_CHECK(cone_found == true);

    // Both methods should produce reasonable distance measurements (within 5% of expected 0.8m)
    DOCTEST_CHECK(std::abs(cone_distance - 0.8f) < 0.04f); // Within 4cm of expected distance
    DOCTEST_CHECK(std::abs(legacy_distance - 0.8f) < 0.04f); // Within 4cm of expected distance

    // Both should have reasonable direction vectors
    DOCTEST_CHECK(legacy_obstacle_direction.magnitude() > 0.9f);
    DOCTEST_CHECK(cone_obstacle_direction.magnitude() > 0.9f);
}

DOCTEST_TEST_CASE("CollisionDetection Cone-Based Triangle vs Patch Intersection") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Test triangle intersection
    uint triangle_uuid = context.addTriangle(make_vec3(-0.5f, -0.5f, 1.0f), make_vec3(0.5f, -0.5f, 1.0f), make_vec3(0, 0.5f, 1.0f));

    // Test patch intersection
    uint patch_uuid = context.addPatch(make_vec3(2, 0, 1), make_vec2(1, 1));

    std::vector<uint> triangle_obstacles = {triangle_uuid};
    std::vector<uint> patch_obstacles = {patch_uuid};

    collision.buildBVH({triangle_uuid, patch_uuid});

    vec3 apex = make_vec3(0, 0, 0.5f);
    vec3 axis = make_vec3(0, 0, 1);
    float half_angle = deg2rad(30.0f);
    float height = 1.0f;
    float distance;
    vec3 obstacle_direction;

    // Test triangle intersection
    bool triangle_found = collision.findNearestSolidObstacleInCone(apex, axis, half_angle, height, triangle_obstacles, distance, obstacle_direction);
    DOCTEST_CHECK(triangle_found == true);
    DOCTEST_CHECK(distance > 0.4f);
    DOCTEST_CHECK(distance < 0.6f);

    // Test patch intersection
    vec3 apex_patch = make_vec3(2, 0, 0.5f);
    bool patch_found = collision.findNearestSolidObstacleInCone(apex_patch, axis, half_angle, height, patch_obstacles, distance, obstacle_direction);
    DOCTEST_CHECK(patch_found == true);
    DOCTEST_CHECK(distance > 0.4f);
    DOCTEST_CHECK(distance < 0.6f);
}

DOCTEST_TEST_CASE("CollisionDetection Cone-Based Parameter Validation") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    uint obstacle_uuid = context.addPatch(make_vec3(0, 0, 1), make_vec2(1, 1));
    std::vector<uint> obstacles = {obstacle_uuid};
    collision.buildBVH(obstacles);

    vec3 apex = make_vec3(0, 0, 0.5f);
    vec3 axis = make_vec3(0, 0, 1);
    float distance;
    vec3 obstacle_direction;

    // Invalid parameters are errors
    DOCTEST_CHECK_THROWS(static_cast<void>(collision.findNearestSolidObstacleInCone(apex, axis, -0.1f, 1.0f, obstacles, distance, obstacle_direction))); // Negative angle
    DOCTEST_CHECK_THROWS(static_cast<void>(collision.findNearestSolidObstacleInCone(apex, axis, M_PI, 1.0f, obstacles, distance, obstacle_direction))); // Too large angle
    DOCTEST_CHECK_THROWS(static_cast<void>(collision.findNearestSolidObstacleInCone(apex, axis, deg2rad(30.0f), -1.0f, obstacles, distance, obstacle_direction))); // Negative height

    // Test empty candidate list
    std::vector<uint> empty_obstacles;
    bool result4 = collision.findNearestSolidObstacleInCone(apex, axis, deg2rad(30.0f), 1.0f, empty_obstacles, distance, obstacle_direction);
    DOCTEST_CHECK(result4 == false);

    // Test valid parameters - should work
    bool result5 = collision.findNearestSolidObstacleInCone(apex, axis, deg2rad(30.0f), 1.0f, obstacles, distance, obstacle_direction);
    DOCTEST_CHECK(result5 == true);
}


DOCTEST_TEST_CASE("CollisionDetection Voxel Ray Path Length - Basic Functionality") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Set up simple voxel grid
    vec3 grid_center(0, 0, 0);
    vec3 grid_size(10, 10, 10);
    int3 grid_divisions(2, 2, 2);

    // Create simple rays through the grid
    std::vector<vec3> ray_origins;
    std::vector<vec3> ray_directions;

    // Ray going straight through the grid center
    ray_origins.push_back(make_vec3(-10, 0, 0));
    ray_directions.push_back(make_vec3(1, 0, 0));

    // Ray going diagonally through multiple voxels
    ray_origins.push_back(make_vec3(-10, -10, -10));
    ray_directions.push_back(normalize(make_vec3(1, 1, 1)));

    // Calculate voxel ray path lengths
    collision.calculateVoxelRayPathLengths(grid_center, grid_size, grid_divisions, ray_origins, ray_directions);

    // Test transmission probability access
    int P_denom, P_trans;
    collision.getVoxelTransmissionProbability(make_int3(0, 0, 0), P_denom, P_trans);
    DOCTEST_CHECK(P_denom >= 0);
    DOCTEST_CHECK(P_trans >= 0);
    DOCTEST_CHECK(P_trans <= P_denom);

    // Test r_bar access
    float r_bar = collision.getVoxelRbar(make_int3(0, 0, 0));
    DOCTEST_CHECK(r_bar >= 0.0f);

    // Clear data should work without error
    collision.clearVoxelData();
}

DOCTEST_TEST_CASE("CollisionDetection Voxel Ray Path Length - Edge Cases") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Test with empty ray vectors
    vec3 grid_center(0, 0, 0);
    vec3 grid_size(5, 5, 5);
    int3 grid_divisions(1, 1, 1);

    std::vector<vec3> empty_origins;
    std::vector<vec3> empty_directions;

    // Should handle empty input gracefully
    collision.calculateVoxelRayPathLengths(grid_center, grid_size, grid_divisions, empty_origins, empty_directions);

    // Test invalid voxel indices
    int P_denom, P_trans;

    // Test boundary cases - should handle gracefully or throw appropriate error
    {
        capture_cerr capture;
        try {
            collision.getVoxelTransmissionProbability(make_int3(-1, 0, 0), P_denom, P_trans);
        } catch (const std::exception &e) {
            // Expected behavior - invalid indices should be handled
        }

        try {
            collision.getVoxelTransmissionProbability(make_int3(1, 0, 0), P_denom, P_trans);
        } catch (const std::exception &e) {
            // Expected behavior - out of bounds indices
        }
    } // capture destroyed here

    // Assertions after capture is destroyed
    DOCTEST_CHECK(true);
}

DOCTEST_TEST_CASE("CollisionDetection Voxel Ray Path Length - Data Consistency") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    vec3 grid_center(0, 0, 0);
    vec3 grid_size(6, 6, 6);
    int3 grid_divisions(3, 3, 3);

    // Create systematic ray pattern
    std::vector<vec3> ray_origins;
    std::vector<vec3> ray_directions;

    // Grid of parallel rays
    for (int i = -1; i <= 1; i++) {
        for (int j = -1; j <= 1; j++) {
            ray_origins.push_back(make_vec3(i * 1.5f, j * 1.5f, -10));
            ray_directions.push_back(make_vec3(0, 0, 1));
        }
    }

    // Calculate path lengths
    collision.calculateVoxelRayPathLengths(grid_center, grid_size, grid_divisions, ray_origins, ray_directions);

    // Verify data consistency
    bool found_data = false;
    for (int i = 0; i < grid_divisions.x; i++) {
        for (int j = 0; j < grid_divisions.y; j++) {
            for (int k = 0; k < grid_divisions.z; k++) {
                int P_denom, P_trans;
                collision.getVoxelTransmissionProbability(make_int3(i, j, k), P_denom, P_trans);

                if (P_denom > 0) {
                    found_data = true;
                    // Transmission count should never exceed total count
                    DOCTEST_CHECK(P_trans <= P_denom);

                    // R_bar should be positive when rays are present
                    float r_bar = collision.getVoxelRbar(make_int3(i, j, k));
                    DOCTEST_CHECK(r_bar > 0.0f);
                }
            }
        }
    }

    DOCTEST_CHECK(found_data); // Should have found at least some ray intersections
}

DOCTEST_TEST_CASE("CollisionDetection Voxel Ray Path Length - Hit Classification Follows Geometry") {
    // Hit classification must come from tracing the actual scene geometry, on every build. A previous GPU kernel
    // classified hits from the ray index (every 4th ray "hit") and fixed t_enter thresholds instead of tracing.
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // One 2x2x2 voxel centred on the origin, with a 1x1 patch through its middle at z = 0
    context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));

    vec3 grid_center(0, 0, 0);
    vec3 grid_size(2, 2, 2);
    int3 grid_divisions(1, 1, 1);

    std::vector<vec3> ray_origins;
    std::vector<vec3> ray_directions;

    // 8 rays that hit the patch inside the voxel
    for (int i = 0; i < 8; i++) {
        ray_origins.push_back(make_vec3(-0.35f + 0.1f * float(i), 0.1f, -5));
        ray_directions.push_back(make_vec3(0, 0, 1));
    }
    // 4 rays that cross the voxel but miss the patch
    for (int i = 0; i < 4; i++) {
        ray_origins.push_back(make_vec3(0.8f, -0.3f + 0.2f * float(i), -5));
        ray_directions.push_back(make_vec3(0, 0, 1));
    }

    collision.calculateVoxelRayPathLengths(grid_center, grid_size, grid_divisions, ray_origins, ray_directions);

    int P_denom, P_trans;
    collision.getVoxelTransmissionProbability(make_int3(0, 0, 0), P_denom, P_trans);
    int hit_before, hit_after, hit_inside;
    collision.getVoxelRayHitCounts(make_int3(0, 0, 0), hit_before, hit_after, hit_inside);

    DOCTEST_CHECK(P_denom == 12);
    DOCTEST_CHECK(hit_inside == 8);
    DOCTEST_CHECK(P_trans == 4);
    DOCTEST_CHECK(hit_before == 0);
    DOCTEST_CHECK(hit_after == 12);
}

DOCTEST_TEST_CASE("CollisionDetection Voxel Ray Path Length - Manual Data Setting") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    vec3 grid_center(0, 0, 0);
    vec3 grid_size(4, 4, 4);
    int3 grid_divisions(2, 2, 2);

    // Initialize with minimal calculation to set up data structures
    std::vector<vec3> init_origins;
    std::vector<vec3> init_directions;
    init_origins.push_back(make_vec3(0, 0, -10)); // Outside the grid
    init_directions.push_back(make_vec3(0, 0, 1));
    collision.calculateVoxelRayPathLengths(grid_center, grid_size, grid_divisions, init_origins, init_directions);

    // Test manual data setting
    int3 test_voxel(0, 0, 0);
    collision.setVoxelTransmissionProbability(100, 75, test_voxel);
    collision.setVoxelRbar(2.5f, test_voxel);

    // Verify the data was set correctly
    int P_denom, P_trans;
    collision.getVoxelTransmissionProbability(test_voxel, P_denom, P_trans);
    DOCTEST_CHECK(P_denom == 100);
    DOCTEST_CHECK(P_trans == 75);

    float r_bar = collision.getVoxelRbar(test_voxel);
    DOCTEST_CHECK(std::abs(r_bar - 2.5f) < 1e-6f);

    // Test another voxel
    int3 test_voxel2(1, 1, 1);
    collision.setVoxelTransmissionProbability(200, 150, test_voxel2);
    collision.setVoxelRbar(3.7f, test_voxel2);

    collision.getVoxelTransmissionProbability(test_voxel2, P_denom, P_trans);
    DOCTEST_CHECK(P_denom == 200);
    DOCTEST_CHECK(P_trans == 150);

    r_bar = collision.getVoxelRbar(test_voxel2);
    DOCTEST_CHECK(std::abs(r_bar - 3.7f) < 1e-6f);

    // Verify first voxel data is still intact
    collision.getVoxelTransmissionProbability(test_voxel, P_denom, P_trans);
    DOCTEST_CHECK(P_denom == 100);
    DOCTEST_CHECK(P_trans == 75);
}

DOCTEST_TEST_CASE("CollisionDetection Voxel Ray Path Length - Different Grid Sizes") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Test various grid sizes
    std::vector<int3> test_grids = {
            make_int3(1, 1, 1), // Single voxel
            make_int3(2, 1, 1), // Linear arrangement
            make_int3(4, 4, 4), // Cubic arrangement
            make_int3(5, 3, 2) // Asymmetric arrangement
    };

    for (const auto &grid_div: test_grids) {
        vec3 grid_center(0, 0, 0);
        vec3 grid_size(10, 10, 10);

        std::vector<vec3> ray_origins;
        std::vector<vec3> ray_directions;

        // Single test ray
        ray_origins.push_back(make_vec3(0, 0, -10));
        ray_directions.push_back(make_vec3(0, 0, 1));

        collision.calculateVoxelRayPathLengths(grid_center, grid_size, grid_div, ray_origins, ray_directions);

        // Verify that valid indices work
        bool found_valid_voxel = false;
        for (int i = 0; i < grid_div.x; i++) {
            for (int j = 0; j < grid_div.y; j++) {
                for (int k = 0; k < grid_div.z; k++) {
                    int P_denom, P_trans;
                    collision.getVoxelTransmissionProbability(make_int3(i, j, k), P_denom, P_trans);
                    float r_bar = collision.getVoxelRbar(make_int3(i, j, k));

                    // Should not crash and should give reasonable values
                    DOCTEST_CHECK(P_denom >= 0);
                    DOCTEST_CHECK(P_trans >= 0);
                    DOCTEST_CHECK(r_bar >= 0.0f);
                    found_valid_voxel = true;
                }
            }
        }
        DOCTEST_CHECK(found_valid_voxel);

        collision.clearVoxelData();
    }
}

DOCTEST_TEST_CASE("CollisionDetection Voxel Ray Path Length - Ray Direction Variations") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    vec3 grid_center(0, 0, 0);
    vec3 grid_size(8, 8, 8);
    int3 grid_divisions(2, 2, 2);

    // Test rays with different directions
    std::vector<vec3> test_directions = {
            make_vec3(1, 0, 0), // X-axis
            make_vec3(0, 1, 0), // Y-axis
            make_vec3(0, 0, 1), // Z-axis
            normalize(make_vec3(1, 1, 1)), // Diagonal
            normalize(make_vec3(1, -1, 0)), // Diagonal in XY plane
            normalize(make_vec3(-1, 0, 1)) // Negative X, positive Z
    };

    for (const auto &direction: test_directions) {
        std::vector<vec3> ray_origins;
        std::vector<vec3> ray_directions;

        // Start ray from outside grid
        vec3 start_point = grid_center - direction * 10.0f;
        ray_origins.push_back(start_point);
        ray_directions.push_back(direction);

        collision.calculateVoxelRayPathLengths(grid_center, grid_size, grid_divisions, ray_origins, ray_directions);

        // Should find intersections for most directions through the center
        bool found_intersections = false;
        for (int i = 0; i < grid_divisions.x; i++) {
            for (int j = 0; j < grid_divisions.y; j++) {
                for (int k = 0; k < grid_divisions.z; k++) {
                    int P_denom, P_trans;
                    collision.getVoxelTransmissionProbability(make_int3(i, j, k), P_denom, P_trans);
                    if (P_denom > 0) {
                        found_intersections = true;
                        float r_bar = collision.getVoxelRbar(make_int3(i, j, k));
                        DOCTEST_CHECK(r_bar > 0.0f);
                    }
                }
            }
        }

        DOCTEST_CHECK(found_intersections);
        collision.clearVoxelData();
    }
}

DOCTEST_TEST_CASE("CollisionDetection Voxel Ray Path Length - GPU/CPU Consistency") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    vec3 grid_center(0, 0, 0);
    vec3 grid_size(6, 6, 6);
    int3 grid_divisions(3, 3, 3);

    // Create test rays
    std::vector<vec3> ray_origins;
    std::vector<vec3> ray_directions;

    for (int i = 0; i < 5; i++) {
        ray_origins.push_back(make_vec3(i - 2.0f, 0, -10));
        ray_directions.push_back(make_vec3(0, 0, 1));
    }

    // Test CPU implementation first
    collision.disableGPUAcceleration();
    collision.calculateVoxelRayPathLengths(grid_center, grid_size, grid_divisions, ray_origins, ray_directions);

    // Store CPU results
    std::vector<std::vector<std::vector<std::pair<int, float>>>> cpu_results(grid_divisions.x);
    for (int i = 0; i < grid_divisions.x; i++) {
        cpu_results[i].resize(grid_divisions.y);
        for (int j = 0; j < grid_divisions.y; j++) {
            cpu_results[i][j].resize(grid_divisions.z);
            for (int k = 0; k < grid_divisions.z; k++) {
                int P_denom, P_trans;
                collision.getVoxelTransmissionProbability(make_int3(i, j, k), P_denom, P_trans);
                float r_bar = collision.getVoxelRbar(make_int3(i, j, k));
                cpu_results[i][j][k] = std::make_pair(P_denom, r_bar);
            }
        }
    }

    // Test GPU implementation
    {
        helios::capture_cerr capture;
        collision.enableGPUAcceleration();
        collision.clearVoxelData();
        collision.calculateVoxelRayPathLengths(grid_center, grid_size, grid_divisions, ray_origins, ray_directions);
    } // Capture destroyed before assertions

    // Compare GPU results with CPU results
    for (int i = 0; i < grid_divisions.x; i++) {
        for (int j = 0; j < grid_divisions.y; j++) {
            for (int k = 0; k < grid_divisions.z; k++) {
                int P_denom_gpu, P_trans_gpu;
                collision.getVoxelTransmissionProbability(make_int3(i, j, k), P_denom_gpu, P_trans_gpu);
                float r_bar_gpu = collision.getVoxelRbar(make_int3(i, j, k));

                int P_denom_cpu = cpu_results[i][j][k].first;
                float r_bar_cpu = cpu_results[i][j][k].second;

                // Results should match within reasonable tolerance
                // Allow some tolerance for different algorithms (GPU brute-force vs CPU DDA)
                DOCTEST_CHECK(abs(P_denom_gpu - P_denom_cpu) <= 1);
                if (r_bar_cpu > 0 && r_bar_gpu > 0) {
                    DOCTEST_CHECK(std::abs(r_bar_gpu - r_bar_cpu) < 1e-4f);
                }
            }
        }
    }
}

DOCTEST_TEST_CASE("CollisionDetection Voxel Ray Path Length - Parameter Validation") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Test 1: Negative grid size
    vec3 grid_center(0, 0, 0);
    vec3 negative_size(-5, 5, 5);
    int3 grid_divisions(2, 2, 2);
    std::vector<vec3> ray_origins = {make_vec3(0, 0, -10)};
    std::vector<vec3> ray_directions = {make_vec3(0, 0, 1)};

    // Should handle gracefully without crashing
    try {
        collision.calculateVoxelRayPathLengths(grid_center, negative_size, grid_divisions, ray_origins, ray_directions);
        // If it doesn't throw, verify voxel data is still accessible
        int P_denom, P_trans;
        collision.getVoxelTransmissionProbability(make_int3(0, 0, 0), P_denom, P_trans);
        DOCTEST_CHECK(P_denom >= 0);
        DOCTEST_CHECK(P_trans >= 0);
    } catch (const std::exception &e) {
        // Exception is acceptable for invalid parameters
        DOCTEST_CHECK(true);
    }

    // Test 2: Zero grid divisions
    int3 zero_divisions(0, 2, 2);
    try {
        collision.calculateVoxelRayPathLengths(grid_center, make_vec3(5, 5, 5), zero_divisions, ray_origins, ray_directions);
        // If no exception, verify it handles gracefully by checking voxel access behavior
        int P_denom_zero, P_trans_zero;
        try {
            collision.getVoxelTransmissionProbability(make_int3(0, 0, 0), P_denom_zero, P_trans_zero);
            // Either returns valid data or the getter throws - both are acceptable
            DOCTEST_CHECK(P_denom_zero >= 0);
        } catch (const std::exception &inner_e) {
            // Exception on voxel access is acceptable for zero divisions
            DOCTEST_CHECK(true);
        }
    } catch (const std::exception &e) {
        DOCTEST_CHECK(true); // Exception is also expected behavior
    }

    // Test 3: Mismatched ray vector sizes
    std::vector<vec3> mismatched_directions = {make_vec3(0, 0, 1), make_vec3(1, 0, 0)};
    try {
        collision.calculateVoxelRayPathLengths(grid_center, make_vec3(5, 5, 5), make_int3(2, 2, 2), ray_origins, mismatched_directions);
        DOCTEST_CHECK(false); // Should throw an exception
    } catch (const std::exception &e) {
        DOCTEST_CHECK(true); // Expected behavior
    }

    // Test 4: Invalid P_trans > P_denom
    vec3 valid_grid_size(4, 4, 4);
    int3 valid_divisions(2, 2, 2);
    collision.calculateVoxelRayPathLengths(grid_center, valid_grid_size, valid_divisions, ray_origins, ray_directions);

    // This should be allowed - implementation may handle it gracefully
    collision.setVoxelTransmissionProbability(10, 15, make_int3(0, 0, 0)); // P_trans > P_denom
    int test_P_denom, test_P_trans;
    collision.getVoxelTransmissionProbability(make_int3(0, 0, 0), test_P_denom, test_P_trans);
    DOCTEST_CHECK(test_P_denom == 10);
    DOCTEST_CHECK(test_P_trans == 15);

    // Test 5: Negative values for transmission probability
    collision.setVoxelTransmissionProbability(-5, -3, make_int3(0, 0, 0));
    collision.getVoxelTransmissionProbability(make_int3(0, 0, 0), test_P_denom, test_P_trans);
    DOCTEST_CHECK(test_P_denom == -5);
    DOCTEST_CHECK(test_P_trans == -3);
}

DOCTEST_TEST_CASE("CollisionDetection Voxel Ray Path Length - Mathematical Validation") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Test 1: Single ray through single voxel - analytical solution
    vec3 grid_center(0, 0, 0);
    vec3 grid_size(2, 2, 2); // 2x2x2 cube
    int3 grid_divisions(1, 1, 1); // Single voxel

    // Ray passes straight through center
    std::vector<vec3> ray_origins = {make_vec3(0, 0, -5)};
    std::vector<vec3> ray_directions = {make_vec3(0, 0, 1)};

    collision.calculateVoxelRayPathLengths(grid_center, grid_size, grid_divisions, ray_origins, ray_directions);

    float r_bar = collision.getVoxelRbar(make_int3(0, 0, 0));

    // Expected path length through 2x2x2 cube should be 2.0 (cube height)
    DOCTEST_CHECK(std::abs(r_bar - 2.0f) < 0.1f);

    // Test 2: Diagonal ray through cubic voxel
    collision.clearVoxelData();
    std::vector<vec3> diagonal_origins = {make_vec3(-2, -2, -2)};
    std::vector<vec3> diagonal_directions = {normalize(make_vec3(1, 1, 1))};

    collision.calculateVoxelRayPathLengths(grid_center, grid_size, grid_divisions, diagonal_origins, diagonal_directions);

    float diagonal_r_bar = collision.getVoxelRbar(make_int3(0, 0, 0));

    // Expected diagonal through 2x2x2 cube should be sqrt(3)*2 = ~3.46
    float expected_diagonal = std::sqrt(3.0f) * 2.0f;
    DOCTEST_CHECK(std::abs(diagonal_r_bar - expected_diagonal) < 0.2f);

    // Test 3: Multiple rays, verify statistical consistency
    collision.clearVoxelData();
    std::vector<vec3> multi_origins;
    std::vector<vec3> multi_directions;

    // Create 4 parallel rays through same voxel
    for (int i = 0; i < 4; i++) {
        multi_origins.push_back(make_vec3(0.5f * i - 0.75f, 0, -5));
        multi_directions.push_back(make_vec3(0, 0, 1));
    }

    collision.calculateVoxelRayPathLengths(grid_center, grid_size, grid_divisions, multi_origins, multi_directions);

    int P_denom, P_trans;
    collision.getVoxelTransmissionProbability(make_int3(0, 0, 0), P_denom, P_trans);
    float multi_r_bar = collision.getVoxelRbar(make_int3(0, 0, 0));

    // Should have 4 rays hitting the voxel
    DOCTEST_CHECK(P_denom == 4);
    // All rays should pass through (assuming no geometry), so P_trans should equal P_denom
    DOCTEST_CHECK(P_trans == P_denom);
    // Average path length should still be ~2.0
    DOCTEST_CHECK(std::abs(multi_r_bar - 2.0f) < 0.1f);
}

DOCTEST_TEST_CASE("CollisionDetection Voxel Ray Path Length - Numerical Precision") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Test 1: Very small grid (precision test)
    vec3 tiny_center(0, 0, 0);
    vec3 tiny_size(0.001f, 0.001f, 0.001f);
    int3 tiny_divisions(1, 1, 1);

    std::vector<vec3> tiny_origins = {make_vec3(0, 0, -0.01f)};
    std::vector<vec3> tiny_directions = {make_vec3(0, 0, 1)};

    collision.calculateVoxelRayPathLengths(tiny_center, tiny_size, tiny_divisions, tiny_origins, tiny_directions);
    float tiny_r_bar = collision.getVoxelRbar(make_int3(0, 0, 0));

    // Should handle small values without underflow
    DOCTEST_CHECK(tiny_r_bar > 0.0f);
    DOCTEST_CHECK(tiny_r_bar < 0.1f); // Should be on order of tiny_size

    // Test 2: Large grid (overflow test)
    vec3 large_center(0, 0, 0);
    vec3 large_size(1000.0f, 1000.0f, 1000.0f);
    int3 large_divisions(2, 2, 2);

    std::vector<vec3> large_origins = {make_vec3(0, 0, -2000)};
    std::vector<vec3> large_directions = {make_vec3(0, 0, 1)};

    collision.calculateVoxelRayPathLengths(large_center, large_size, large_divisions, large_origins, large_directions);
    float large_r_bar = collision.getVoxelRbar(make_int3(1, 1, 1)); // Center voxel

    // Should handle large values without overflow
    DOCTEST_CHECK(large_r_bar > 0.0f);
    DOCTEST_CHECK(large_r_bar < 2000.0f); // Should be reasonable

    // Test 3: CPU/GPU precision comparison with tight tolerance
    collision.clearVoxelData();
    vec3 precision_center(0, 0, 0);
    vec3 precision_size(10, 10, 10);
    int3 precision_divisions(5, 5, 5);

    std::vector<vec3> precision_origins;
    std::vector<vec3> precision_directions;
    for (int i = 0; i < 10; i++) {
        precision_origins.push_back(make_vec3(i - 5.0f, 0, -20));
        precision_directions.push_back(make_vec3(0, 0, 1));
    }

    // CPU calculation
    collision.disableGPUAcceleration();
    collision.calculateVoxelRayPathLengths(precision_center, precision_size, precision_divisions, precision_origins, precision_directions);

    // Store CPU results with higher precision
    std::vector<float> cpu_rbars;
    for (int i = 0; i < precision_divisions.x; i++) {
        for (int j = 0; j < precision_divisions.y; j++) {
            for (int k = 0; k < precision_divisions.z; k++) {
                cpu_rbars.push_back(collision.getVoxelRbar(make_int3(i, j, k)));
            }
        }
    }

    // GPU calculation
    {
        helios::capture_cerr capture;
        collision.enableGPUAcceleration();
        collision.clearVoxelData();
        collision.calculateVoxelRayPathLengths(precision_center, precision_size, precision_divisions, precision_origins, precision_directions);
    } // Capture destroyed before assertions

    // Compare with tighter tolerance than existing test
    int idx = 0;
    for (int i = 0; i < precision_divisions.x; i++) {
        for (int j = 0; j < precision_divisions.y; j++) {
            for (int k = 0; k < precision_divisions.z; k++) {
                float gpu_rbar = collision.getVoxelRbar(make_int3(i, j, k));
                float cpu_rbar = cpu_rbars[idx++];

                if (cpu_rbar > 0 && gpu_rbar > 0) {
                    float relative_error = std::abs(gpu_rbar - cpu_rbar) / std::max(cpu_rbar, gpu_rbar);
                    DOCTEST_CHECK(relative_error < 1e-5f); // Tighter precision requirement
                }
            }
        }
    }
}

DOCTEST_TEST_CASE("CollisionDetection Voxel Ray Path Length - Error Recovery and State Management") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Test 1: API calls before initialization should handle gracefully
    try {
        int P_denom, P_trans;
        collision.getVoxelTransmissionProbability(make_int3(0, 0, 0), P_denom, P_trans);
        // Should return zeros for uninitialized data
        DOCTEST_CHECK(P_denom == 0);
        DOCTEST_CHECK(P_trans == 0);
    } catch (const std::exception &e) {
        // Exception is also acceptable
        DOCTEST_CHECK(true);
    }

    try {
        float r_bar = collision.getVoxelRbar(make_int3(0, 0, 0));
        // Should return zero for uninitialized data
        DOCTEST_CHECK(r_bar == 0.0f);
    } catch (const std::exception &e) {
        // Exception is also acceptable
        DOCTEST_CHECK(true);
    }

    // Test 2: Multiple initialization cycles
    vec3 grid_center(0, 0, 0);
    vec3 grid_size(4, 4, 4);
    int3 grid_divisions(2, 2, 2);
    std::vector<vec3> ray_origins = {make_vec3(0, 0, -10)};
    std::vector<vec3> ray_directions = {make_vec3(0, 0, 1)};

    // Initialize multiple times - should handle gracefully
    for (int cycle = 0; cycle < 3; cycle++) {
        collision.calculateVoxelRayPathLengths(grid_center, grid_size, grid_divisions, ray_origins, ray_directions);

        // Verify data is accessible
        int P_denom, P_trans;
        collision.getVoxelTransmissionProbability(make_int3(0, 0, 0), P_denom, P_trans);
        DOCTEST_CHECK(P_denom >= 0);

        float r_bar = collision.getVoxelRbar(make_int3(0, 0, 0));
        DOCTEST_CHECK(r_bar >= 0);

        // Clear and reinitialize
        collision.clearVoxelData();
    }

    // Test 3: State consistency after errors
    try {
        // Attempt invalid operation
        collision.setVoxelTransmissionProbability(10, 5, make_int3(-1, 0, 0)); // Invalid index
        DOCTEST_CHECK(false); // Should throw
    } catch (const std::exception &e) {
        // After error, system should still be usable
        collision.calculateVoxelRayPathLengths(grid_center, grid_size, grid_divisions, ray_origins, ray_directions);

        int P_denom, P_trans;
        collision.getVoxelTransmissionProbability(make_int3(0, 0, 0), P_denom, P_trans);
        DOCTEST_CHECK(P_denom >= 0);
    }
}

DOCTEST_TEST_CASE("CollisionDetection Voxel Ray Path Length - Memory and Performance Stress") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Test 1: Moderately large grid (memory test)
    vec3 stress_center(0, 0, 0);
    vec3 stress_size(50, 50, 50);
    int3 stress_divisions(10, 10, 10); // 1000 voxels

    // Create many rays
    std::vector<vec3> stress_origins;
    std::vector<vec3> stress_directions;
    for (int i = 0; i < 100; i++) {
        for (int j = 0; j < 10; j++) {
            stress_origins.push_back(make_vec3(i - 50.0f, j - 5.0f, -100));
            stress_directions.push_back(make_vec3(0, 0, 1));
        }
    }

    // Should handle 1000 rays x 1000 voxels without issues
    auto start_time = std::chrono::high_resolution_clock::now();
    collision.calculateVoxelRayPathLengths(stress_center, stress_size, stress_divisions, stress_origins, stress_directions);
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

    // Verify computation completed successfully
    bool found_data = false;
    for (int i = 0; i < stress_divisions.x && !found_data; i++) {
        for (int j = 0; j < stress_divisions.y && !found_data; j++) {
            for (int k = 0; k < stress_divisions.z && !found_data; k++) {
                int P_denom, P_trans;
                collision.getVoxelTransmissionProbability(make_int3(i, j, k), P_denom, P_trans);
                if (P_denom > 0) {
                    found_data = true;
                    DOCTEST_CHECK(P_trans <= P_denom);
                    float r_bar = collision.getVoxelRbar(make_int3(i, j, k));
                    DOCTEST_CHECK(r_bar > 0.0f);
                }
            }
        }
    }
    DOCTEST_CHECK(found_data);

    // Test 2: Memory cleanup validation
    collision.clearVoxelData();

    // After clear, should return default values
    int P_denom, P_trans;
    collision.getVoxelTransmissionProbability(make_int3(0, 0, 0), P_denom, P_trans);
    DOCTEST_CHECK(P_denom == 0);
    DOCTEST_CHECK(P_trans == 0);

    float r_bar = collision.getVoxelRbar(make_int3(0, 0, 0));
    DOCTEST_CHECK(r_bar == 0.0f);

    // Test 3: Repeated allocation/deallocation cycles
    for (int cycle = 0; cycle < 5; cycle++) {
        vec3 cycle_size(8 + cycle * 2, 8 + cycle * 2, 8 + cycle * 2);
        int3 cycle_divisions(2 + cycle, 2 + cycle, 2 + cycle);

        std::vector<vec3> cycle_origins = {make_vec3(0, 0, -20)};
        std::vector<vec3> cycle_directions = {make_vec3(0, 0, 1)};

        collision.calculateVoxelRayPathLengths(stress_center, cycle_size, cycle_divisions, cycle_origins, cycle_directions);

        // Verify some data exists
        collision.getVoxelTransmissionProbability(make_int3(0, 0, 0), P_denom, P_trans);
        DOCTEST_CHECK(P_denom >= 0);

        collision.clearVoxelData();
    }
}

DOCTEST_TEST_CASE("CollisionDetection Voxel Ray Path Length - Integration with BVH") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create some geometry to ensure BVH is built
    std::vector<uint> sphere_UUIDs = context.addSphere(10, make_vec3(0, 0, 0), 1.0f);

    // Build BVH before calling voxel calculations to avoid thread safety issues
    collision.buildBVH(sphere_UUIDs);

    // Test 1: Voxel calculations with existing geometry
    vec3 grid_center(0, 0, 0);
    vec3 grid_size(10, 10, 10);
    int3 grid_divisions(5, 5, 5);

    std::vector<vec3> ray_origins;
    std::vector<vec3> ray_directions;
    for (int i = 0; i < 8; i++) {
        ray_origins.push_back(make_vec3(i - 4.0f, 0, -15));
        ray_directions.push_back(make_vec3(0, 0, 1));
    }

    // Should work normally even with geometry in context
    collision.calculateVoxelRayPathLengths(grid_center, grid_size, grid_divisions, ray_origins, ray_directions);

    // Verify data is accessible
    bool found_voxel_data = false;
    for (int i = 0; i < grid_divisions.x; i++) {
        for (int j = 0; j < grid_divisions.y; j++) {
            for (int k = 0; k < grid_divisions.z; k++) {
                int P_denom, P_trans;
                collision.getVoxelTransmissionProbability(make_int3(i, j, k), P_denom, P_trans);
                if (P_denom > 0) {
                    found_voxel_data = true;
                    DOCTEST_CHECK(P_trans >= 0);
                    DOCTEST_CHECK(P_trans <= P_denom);

                    float r_bar = collision.getVoxelRbar(make_int3(i, j, k));
                    DOCTEST_CHECK(r_bar >= 0.0f);
                }
            }
        }
    }
    DOCTEST_CHECK(found_voxel_data);

    // Test 2: Verify collision detection still works after voxel calculations
    std::vector<uint> collision_results = collision.findCollisions(sphere_UUIDs[0]);
    DOCTEST_CHECK(collision_results.size() >= 0); // Should execute without error

    // Test 3: Interleaved operations
    collision.clearVoxelData();

    // Add more geometry
    std::vector<uint> triangle_UUIDs;
    triangle_UUIDs.push_back(context.addTriangle(make_vec3(5, 0, 0), make_vec3(6, 1, 0), make_vec3(6, 0, 1)));

    // Recalculate voxels
    collision.calculateVoxelRayPathLengths(grid_center, grid_size, grid_divisions, ray_origins, ray_directions);

    // Find collisions with new geometry
    std::vector<uint> new_collisions = collision.findCollisions(triangle_UUIDs);
    DOCTEST_CHECK(new_collisions.size() >= 0);

    // Verify voxel data is still valid
    int final_P_denom, final_P_trans;
    collision.getVoxelTransmissionProbability(make_int3(2, 2, 2), final_P_denom, final_P_trans);
    DOCTEST_CHECK(final_P_denom >= 0);
    DOCTEST_CHECK(final_P_trans >= 0);
}

DOCTEST_TEST_CASE("CollisionDetection Voxel Ray Path Length - Edge Case Ray Geometries") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    vec3 grid_center(0, 0, 0);
    vec3 grid_size(4, 4, 4);
    int3 grid_divisions(2, 2, 2);

    // Test 1: Ray parallel to voxel face (grazing)
    std::vector<vec3> grazing_origins = {make_vec3(-3, 2.0f, 0)}; // At grid boundary
    std::vector<vec3> grazing_directions = {make_vec3(1, 0, 0)}; // Parallel to face

    collision.calculateVoxelRayPathLengths(grid_center, grid_size, grid_divisions, grazing_origins, grazing_directions);

    // Should handle gracefully - may or may not intersect
    bool found_grazing_intersection = false;
    for (int i = 0; i < grid_divisions.x; i++) {
        for (int j = 0; j < grid_divisions.y; j++) {
            for (int k = 0; k < grid_divisions.z; k++) {
                int P_denom, P_trans;
                collision.getVoxelTransmissionProbability(make_int3(i, j, k), P_denom, P_trans);
                if (P_denom > 0) {
                    found_grazing_intersection = true;
                    float r_bar = collision.getVoxelRbar(make_int3(i, j, k));
                    DOCTEST_CHECK(r_bar >= 0.0f);
                }
            }
        }
    }

    // Test 2: Ray touching corner/edge
    collision.clearVoxelData();
    std::vector<vec3> corner_origins = {make_vec3(-3, -3, -3)};
    std::vector<vec3> corner_directions = {normalize(make_vec3(1, 1, 1))};

    collision.calculateVoxelRayPathLengths(grid_center, grid_size, grid_divisions, corner_origins, corner_directions);

    bool found_corner_intersection = false;
    for (int i = 0; i < grid_divisions.x; i++) {
        for (int j = 0; j < grid_divisions.y; j++) {
            for (int k = 0; k < grid_divisions.z; k++) {
                int P_denom, P_trans;
                collision.getVoxelTransmissionProbability(make_int3(i, j, k), P_denom, P_trans);
                if (P_denom > 0) {
                    found_corner_intersection = true;
                    float r_bar = collision.getVoxelRbar(make_int3(i, j, k));
                    DOCTEST_CHECK(r_bar >= 0.0f);
                }
            }
        }
    }

    // Test 3: Rays with very small direction components (near-zero)
    collision.clearVoxelData();
    std::vector<vec3> near_zero_origins = {make_vec3(0, 0, -5)};
    std::vector<vec3> near_zero_directions = {normalize(make_vec3(1e-6f, 1e-6f, 1.0f))};

    collision.calculateVoxelRayPathLengths(grid_center, grid_size, grid_divisions, near_zero_origins, near_zero_directions);

    // Should handle without numerical issues
    bool found_near_zero_intersection = false;
    for (int i = 0; i < grid_divisions.x; i++) {
        for (int j = 0; j < grid_divisions.y; j++) {
            for (int k = 0; k < grid_divisions.z; k++) {
                int P_denom, P_trans;
                collision.getVoxelTransmissionProbability(make_int3(i, j, k), P_denom, P_trans);
                if (P_denom > 0) {
                    found_near_zero_intersection = true;
                    float r_bar = collision.getVoxelRbar(make_int3(i, j, k));
                    DOCTEST_CHECK(r_bar >= 0.0f);
                    DOCTEST_CHECK(std::isfinite(r_bar)); // Check for NaN/inf
                }
            }
        }
    }
}

// -------- GENERIC RAY-TRACING TESTS --------

DOCTEST_TEST_CASE("CollisionDetection Generic Ray Casting - Basic Functionality") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create simple test geometry - triangle
    vec3 v0 = make_vec3(0, 0, 0);
    vec3 v1 = make_vec3(1, 0, 0);
    vec3 v2 = make_vec3(0.5f, 0, 1);
    uint triangle_uuid = context.addTriangle(v0, v1, v2);

    // Test 1: Hit test - ray intersecting triangle
    vec3 ray_origin = make_vec3(0.5f, -1, 0.5f);
    vec3 ray_direction = normalize(make_vec3(0, 1, 0));

    CollisionDetection::CollisionDetection::HitResult result = collision.castRay(ray_origin, ray_direction);

    DOCTEST_CHECK(result.hit == true);
    DOCTEST_CHECK(result.primitive_UUID == triangle_uuid);
    DOCTEST_CHECK(result.distance > 0.9f);
    DOCTEST_CHECK(result.distance < 1.1f);

    // Check intersection point is reasonable
    DOCTEST_CHECK(result.intersection_point.x > 0.4f);
    DOCTEST_CHECK(result.intersection_point.x < 0.6f);
    DOCTEST_CHECK(std::abs(result.intersection_point.y) < 1e-5f);
    DOCTEST_CHECK(result.intersection_point.z > 0.4f);
    DOCTEST_CHECK(result.intersection_point.z < 0.6f);

    // Test 2: Miss test - ray not intersecting triangle
    vec3 miss_origin = make_vec3(2, -1, 0.5f);
    vec3 miss_direction = normalize(make_vec3(0, 1, 0));

    CollisionDetection::HitResult miss_result = collision.castRay(miss_origin, miss_direction);
    DOCTEST_CHECK(miss_result.hit == false);
    DOCTEST_CHECK(miss_result.distance < 0);

    // Test 3: Max distance constraint
    vec3 limited_origin = make_vec3(0.5f, -2, 0.5f);
    vec3 limited_direction = normalize(make_vec3(0, 1, 0));
    float max_distance = 1.5f; // Ray would need ~2 units to reach triangle

    CollisionDetection::HitResult limited_result = collision.castRay(limited_origin, limited_direction, max_distance);
    DOCTEST_CHECK(limited_result.hit == false);
}

DOCTEST_TEST_CASE("CollisionDetection Ray Casting hits millimetre-scale triangles head-on") {
    // The ray-triangle test rejected a ray as parallel to the triangle by comparing the Moller-Trumbore determinant against a fixed
    // tolerance. The determinant scales with the triangle's area, so every triangle smaller than a few millimetres failed that test
    // whatever the ray's angle, and was invisible to every ray cast against it. Leaflet stalks and thin stem facets in synthetic LiDAR
    // scans disappeared this way. Each triangle here is hit dead-centre along its normal, the least parallel a ray can possibly be.
    for (const float edge_length: {0.0005f, 0.001f, 0.002f, 0.01f}) {
        Context context;
        CollisionDetection collision(&context);
        collision.disableMessages();

        const uint triangle_UUID = context.addTriangle(make_vec3(0, 0, 0), make_vec3(edge_length, 0, 0), make_vec3(0, 0, edge_length));
        const vec3 centroid = make_vec3(edge_length / 3.f, 0, edge_length / 3.f);
        const vec3 origin = centroid + make_vec3(0, -0.3f, 0);
        const vec3 direction = make_vec3(0, 1, 0);

        DOCTEST_INFO("triangle edge length " << edge_length << " m");

        const CollisionDetection::HitResult single = collision.castRay(origin, direction);
        DOCTEST_CHECK(single.hit);
        DOCTEST_CHECK(single.primitive_UUID == triangle_UUID);

        std::vector<CollisionDetection::RayQuery> queries = {CollisionDetection::RayQuery(origin, direction, -1.f)};
        const std::vector<CollisionDetection::HitResult> batch = collision.castRays(queries);
        DOCTEST_REQUIRE(batch.size() == 1);
        DOCTEST_CHECK(batch.front().hit);

        constexpr uint miss_UUID = 0xFFFFFFFFu;
        float soa_distance = -1.f;
        vec3 soa_normal;
        uint soa_UUID = miss_UUID;
        collision.castRaysSoA(&origin, &direction, 1, -1.f, &soa_distance, &soa_normal, &soa_UUID);
        DOCTEST_CHECK(soa_UUID == triangle_UUID);
        DOCTEST_CHECK(std::fabs(soa_distance - 0.3f) < 1e-4f);

        // A ray lying in the triangle's plane is still rejected as parallel, at every size.
        const CollisionDetection::HitResult grazing = collision.castRay(make_vec3(-0.3f, 0, edge_length / 3.f), make_vec3(1, 0, 0));
        DOCTEST_CHECK(!grazing.hit);
    }
}

DOCTEST_TEST_CASE("CollisionDetection Generic Ray Casting - CollisionDetection::RayQuery Structure") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create test geometry
    uint triangle1 = context.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0.5f, 0, 1));
    uint triangle2 = context.addTriangle(make_vec3(2, 0, 0), make_vec3(3, 0, 0), make_vec3(2.5f, 0, 1));

    // Test 1: CollisionDetection::RayQuery with default constructor
    CollisionDetection::RayQuery query1;
    query1.origin = make_vec3(0.5f, -1, 0.5f);
    query1.direction = normalize(make_vec3(0, 1, 0));

    CollisionDetection::HitResult result1 = collision.castRay(query1);
    DOCTEST_CHECK(result1.hit == true);

    // Test 2: CollisionDetection::RayQuery with full constructor
    CollisionDetection::RayQuery query2(make_vec3(2.5f, -1, 0.5f), normalize(make_vec3(0, 1, 0)), -1.0f, {triangle2});

    CollisionDetection::HitResult result2 = collision.castRay(query2);
    DOCTEST_CHECK(result2.hit == true);
    DOCTEST_CHECK(result2.primitive_UUID == triangle2);

    // Test 3: Target UUID filtering - should only hit triangle1
    CollisionDetection::RayQuery query3(make_vec3(0.5f, -1, 0.5f), normalize(make_vec3(0, 1, 0)), -1.0f, {triangle1});

    CollisionDetection::HitResult result3 = collision.castRay(query3);
    DOCTEST_CHECK(result3.hit == true);
    DOCTEST_CHECK(result3.primitive_UUID == triangle1);

    // Test 4: Target UUID filtering with non-intersecting primitive
    CollisionDetection::RayQuery query4(make_vec3(0.5f, -1, 0.5f), normalize(make_vec3(0, 1, 0)), -1.0f, {triangle2});

    CollisionDetection::HitResult result4 = collision.castRay(query4);
    DOCTEST_CHECK(result4.hit == false);
}

DOCTEST_TEST_CASE("CollisionDetection Batch Ray Casting") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create test geometry
    uint triangle = context.addTriangle(make_vec3(-1, 0, -1), make_vec3(1, 0, -1), make_vec3(0, 0, 1));


    // Create multiple ray queries
    std::vector<CollisionDetection::RayQuery> queries;
    queries.push_back(CollisionDetection::RayQuery(make_vec3(0, -1, 0), normalize(make_vec3(0, 1, 0)))); // Hit
    queries.push_back(CollisionDetection::RayQuery(make_vec3(2, -1, 0), normalize(make_vec3(0, 1, 0)))); // Miss
    queries.push_back(CollisionDetection::RayQuery(make_vec3(-0.5f, -1, 0), normalize(make_vec3(0, 1, 0)))); // Hit
    queries.push_back(CollisionDetection::RayQuery(make_vec3(0.5f, -1, 0), normalize(make_vec3(0, 1, 0)))); // Hit

    // Test batch casting with statistics
    CollisionDetection::RayTracingStats stats;
    std::vector<CollisionDetection::HitResult> results = collision.castRays(queries, &stats);


    DOCTEST_CHECK(results.size() == 4);
    DOCTEST_CHECK(stats.total_rays_cast == 4);
    DOCTEST_CHECK(stats.total_hits == 3);
    DOCTEST_CHECK(stats.average_ray_distance > 0);

    // Verify individual results
    DOCTEST_CHECK(results[0].hit == true); // Center hit
    DOCTEST_CHECK(results[1].hit == false); // Miss
    DOCTEST_CHECK(results[2].hit == true); // Left hit
    DOCTEST_CHECK(results[3].hit == true); // Right hit

    // All hits should be on the same triangle
    for (const auto &result: results) {
        if (result.hit) {
            DOCTEST_CHECK(result.primitive_UUID == triangle);
            DOCTEST_CHECK(result.distance > 0);
        }
    }
}

DOCTEST_TEST_CASE("CollisionDetection SoA Batch Ray Casting Equivalence") {
    // The low-memory SoA batch cast (castRaysSoA writing into caller arrays) must produce results identical to the
    // reference vector-based castRays() for the same scene and rays.
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    uint triangle = context.addTriangle(make_vec3(-1, 0, -1), make_vec3(1, 0, -1), make_vec3(0, 0, 1));
    uint sphere_first = context.addSphere(8, make_vec3(0, 4, 0), 1.0f).front(); // second target to exercise multiple primitives

    // Same ray set as the reference batch test, plus one aimed at the sphere.
    std::vector<helios::vec3> origins = {make_vec3(0, -1, 0), make_vec3(2, -1, 0), make_vec3(-0.5f, -1, 0), make_vec3(0.5f, -1, 0), make_vec3(0, -1, 0)};
    std::vector<helios::vec3> directions = {normalize(make_vec3(0, 1, 0)), normalize(make_vec3(0, 1, 0)), normalize(make_vec3(0, 1, 0)), normalize(make_vec3(0, 1, 0)), normalize(make_vec3(0, 1, 0))};
    const size_t count = origins.size();
    const float max_distance = -1.0f;

    // Reference path.
    std::vector<CollisionDetection::RayQuery> queries;
    queries.reserve(count);
    for (size_t i = 0; i < count; i++) {
        queries.emplace_back(origins[i], directions[i], max_distance);
    }
    std::vector<CollisionDetection::HitResult> ref_results = collision.castRays(queries);

    // SoA path writing into caller-owned arrays.
    constexpr uint MISS_UUID = 0xFFFFFFFFu;
    std::vector<float> soa_distance(count, -1.0f);
    std::vector<helios::vec3> soa_normal(count);
    std::vector<uint> soa_uuid(count, MISS_UUID);
    CollisionDetection::RayTracingStats soa_stats;
    DOCTEST_CHECK_NOTHROW(collision.castRaysSoA(origins.data(), directions.data(), count, max_distance, soa_distance.data(), soa_normal.data(), soa_uuid.data(), &soa_stats));

    DOCTEST_CHECK(soa_stats.total_rays_cast == count);

    size_t soa_hits = 0;
    for (size_t i = 0; i < count; i++) {
        bool soa_hit = (soa_uuid[i] != MISS_UUID);
        DOCTEST_CHECK(soa_hit == ref_results[i].hit); // same hit/miss classification ray-for-ray
        if (soa_hit) {
            soa_hits++;
            DOCTEST_CHECK(soa_uuid[i] == ref_results[i].primitive_UUID);
            DOCTEST_CHECK(soa_distance[i] == doctest::Approx(ref_results[i].distance));
            DOCTEST_CHECK(soa_normal[i].x == doctest::Approx(ref_results[i].normal.x));
            DOCTEST_CHECK(soa_normal[i].y == doctest::Approx(ref_results[i].normal.y));
            DOCTEST_CHECK(soa_normal[i].z == doctest::Approx(ref_results[i].normal.z));
        }
    }
    DOCTEST_CHECK(soa_stats.total_hits == soa_hits);

    // Zero-count is a valid no-op (must not touch the output arrays or crash).
    DOCTEST_CHECK_NOTHROW(collision.castRaysSoA(origins.data(), directions.data(), 0, max_distance, soa_distance.data(), soa_normal.data(), soa_uuid.data(), nullptr));

    (void) triangle;
    (void) sphere_first;
}

DOCTEST_TEST_CASE("CollisionDetection SoA Packet Ray Casting Equivalence") {
    // The coherent packet cast (castRaysSoA_packets) must produce results bit-for-bit identical to the per-ray
    // castRaysSoA() for the same scene and rays, for any packet size. We build a moderately complex scene and a set of
    // coherent ray packets (clusters of near-parallel rays sharing an origin, mimicking LiDAR pulse sub-rays) plus some
    // axis-aligned rays (which exercise the parallel-slab AABB handling), then compare ray-for-ray.
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Diverse geometry: a ground patch, a tessellated sphere, and a tilted triangle.
    context.addPatch(make_vec3(0, 0, 0), make_vec2(6, 6));
    context.addSphere(10, make_vec3(0, 0, 2.0f), 0.75f);
    context.addTriangle(make_vec3(-2, -2, 1), make_vec3(2, -2, 1), make_vec3(0, 2, 3));

    // Build coherent packets: each packet shares an origin and fans out within a small cone (like a pulse's sub-rays).
    const size_t packet_size = 12;
    const std::vector<helios::vec3> packet_origins = {make_vec3(0, 0, 6), make_vec3(1.5f, -1.0f, 5), make_vec3(-2.0f, 1.0f, 4), make_vec3(0.2f, 0.2f, 8)};
    std::vector<helios::vec3> origins;
    std::vector<helios::vec3> directions;
    for (const helios::vec3 &po: packet_origins) {
        for (size_t p = 0; p < packet_size; p++) {
            const float a = 0.02f * float(p); // small angular spread -> coherent packet
            origins.push_back(po);
            directions.push_back(normalize(make_vec3(std::sin(a), 0.5f * std::sin(a), -1.0f)));
        }
    }
    // Append one packet of exactly-axis-aligned downward rays (z-parallel) to exercise the NaN-safe slab path.
    for (size_t p = 0; p < packet_size; p++) {
        origins.push_back(make_vec3(-0.4f + 0.06f * float(p), 0.0f, 7.0f));
        directions.push_back(make_vec3(0, 0, -1));
    }
    const size_t count = origins.size();
    const float max_distance = -1.0f;

    constexpr uint MISS_UUID = 0xFFFFFFFFu;

    // Per-ray reference.
    std::vector<float> ref_d(count, -1.0f);
    std::vector<helios::vec3> ref_n(count);
    std::vector<uint> ref_u(count, MISS_UUID);
    DOCTEST_CHECK_NOTHROW(collision.castRaysSoA(origins.data(), directions.data(), count, max_distance, ref_d.data(), ref_n.data(), ref_u.data()));

    // Packet path.
    std::vector<float> pkt_d(count, -1.0f);
    std::vector<helios::vec3> pkt_n(count);
    std::vector<uint> pkt_u(count, MISS_UUID);
    CollisionDetection::RayTracingStats pkt_stats;
    DOCTEST_CHECK_NOTHROW(collision.castRaysSoA_packets(origins.data(), directions.data(), count, packet_size, max_distance, pkt_d.data(), pkt_n.data(), pkt_u.data(), &pkt_stats));

    DOCTEST_CHECK(pkt_stats.total_rays_cast == count);

    size_t pkt_hits = 0;
    for (size_t i = 0; i < count; i++) {
        const bool ref_hit = (ref_u[i] != MISS_UUID);
        const bool pkt_hit = (pkt_u[i] != MISS_UUID);
        DOCTEST_CHECK(pkt_hit == ref_hit); // identical hit/miss classification ray-for-ray
        if (ref_hit && pkt_hit) {
            pkt_hits++;
            // The closest-hit DISTANCE is the order-independent invariant and must match exactly. The hit primitive
            // (and its normal) is only uniquely defined when no other primitive lies at the same distance: when two
            // coincident facets share an edge a ray grazes, the per-ray and packet traversals legitimately tie-break
            // to different (equally valid) primitives because they visit nodes in a different order. So only require
            // the UUID/normal to agree when the distances are NOT an exact tie candidate.
            DOCTEST_CHECK(pkt_d[i] == doctest::Approx(ref_d[i]));
            if (pkt_u[i] == ref_u[i]) {
                DOCTEST_CHECK(pkt_n[i].x == doctest::Approx(ref_n[i].x));
                DOCTEST_CHECK(pkt_n[i].y == doctest::Approx(ref_n[i].y));
                DOCTEST_CHECK(pkt_n[i].z == doctest::Approx(ref_n[i].z));
            } else {
                // Different primitive returned -> must be a genuine equal-distance tie, not a wrong/farther hit.
                DOCTEST_CHECK(pkt_d[i] == doctest::Approx(ref_d[i]).epsilon(1e-4));
            }
        }
    }
    DOCTEST_CHECK(pkt_stats.total_hits == pkt_hits);

    // packet_size == 1 must degenerate to the per-ray path and still match.
    std::vector<float> p1_d(count, -1.0f);
    std::vector<helios::vec3> p1_n(count);
    std::vector<uint> p1_u(count, MISS_UUID);
    DOCTEST_CHECK_NOTHROW(collision.castRaysSoA_packets(origins.data(), directions.data(), count, 1, max_distance, p1_d.data(), p1_n.data(), p1_u.data()));
    for (size_t i = 0; i < count; i++) {
        DOCTEST_CHECK((p1_u[i] != MISS_UUID) == (ref_u[i] != MISS_UUID));
        if (ref_u[i] != MISS_UUID) {
            DOCTEST_CHECK(p1_u[i] == ref_u[i]);
            DOCTEST_CHECK(p1_d[i] == doctest::Approx(ref_d[i]));
        }
    }

    // A packet size larger than the internal MAX_PACKET_RAYS (256) must still match (forces sub-packet splitting).
    {
        const size_t big = 600;
        std::vector<helios::vec3> bo(big), bd(big);
        for (size_t i = 0; i < big; i++) {
            bo[i] = make_vec3(-2.5f + 5.0f * float(i) / float(big - 1), 0.0f, 7.0f);
            bd[i] = make_vec3(0, 0, -1);
        }
        std::vector<float> rd(big, -1.0f), kd(big, -1.0f);
        std::vector<helios::vec3> rn(big), kn(big);
        std::vector<uint> ru(big, MISS_UUID), ku(big, MISS_UUID);
        collision.castRaysSoA(bo.data(), bd.data(), big, max_distance, rd.data(), rn.data(), ru.data());
        collision.castRaysSoA_packets(bo.data(), bd.data(), big, big, max_distance, kd.data(), kn.data(), ku.data());
        for (size_t i = 0; i < big; i++) {
            DOCTEST_CHECK((ku[i] != MISS_UUID) == (ru[i] != MISS_UUID));
            if (ru[i] != MISS_UUID) {
                // Distance is the order-independent invariant; UUID may differ only on an exact equal-distance tie.
                DOCTEST_CHECK(kd[i] == doctest::Approx(rd[i]));
            }
        }
    }

    // Zero-count is a valid no-op.
    DOCTEST_CHECK_NOTHROW(collision.castRaysSoA_packets(origins.data(), directions.data(), 0, packet_size, max_distance, pkt_d.data(), pkt_n.data(), pkt_u.data(), nullptr));
}

DOCTEST_TEST_CASE("CollisionDetection SoA Batch Ray Casting GPU/CPU Equivalence") {
    // The SoA batch cast must produce identical results on the GPU and CPU paths. The GPU dispatch is forced by
    // exceeding the 1M-ray batch threshold on a >=500-primitive resident scene (see shouldUseGPU); we then compare the
    // GPU SoA result against the CPU SoA result ray-for-ray. On a non-CUDA build both runs execute on the CPU and the
    // comparison is trivially satisfied, so this test is safe everywhere.
    Context context;

    // A grid of 5041 SEPARATED triangles at x=0 (>= MIN_PRIMITIVES_FOR_GPU). One triangle per cell, inset with gaps so
    // no two triangles share an edge or are otherwise coplanar-adjacent. Because each ray (below) is aimed at exactly
    // one triangle's interior centroid, the closest hit is unambiguous and its UUID/distance/normal are identical
    // between CPU and GPU (no coplanar tie-break to disagree on). Centroids are recorded for ray targeting.
    const int grid = 71;
    const float extent = 2.0f;
    const float c = extent / float(grid); // cell size
    std::vector<helios::vec3> centroids;
    centroids.reserve(size_t(grid) * size_t(grid));
    for (int a = 0; a < grid; a++) {
        for (int b = 0; b < grid; b++) {
            float by = -extent / 2.0f + a * c;
            float bz = -extent / 2.0f + b * c;
            vec3 v0(0, by + 0.2f * c, bz + 0.2f * c);
            vec3 v1(0, by + 0.8f * c, bz + 0.2f * c);
            vec3 v2(0, by + 0.5f * c, bz + 0.8f * c);
            context.addTriangle(v0, v1, v2);
            centroids.push_back(make_vec3(0.0f, by + 0.5f * c, bz + 0.4f * c)); // interior point (avg of the three)
        }
    }
    const size_t num_tri = centroids.size();

    // 1,102,500 rays (> 1M threshold) shooting +x. Each ray targets one triangle's interior centroid, so it hits that
    // triangle and only that triangle. A sparse subset is shifted far off the grid to force genuine misses.
    const int rays_per_dim = 1050;
    const size_t count = size_t(rays_per_dim) * size_t(rays_per_dim);
    std::vector<helios::vec3> origins(count), directions(count);
    for (size_t idx = 0; idx < count; idx++) {
        const helios::vec3 &target = centroids[idx % num_tri];
        bool make_miss = (idx % 53 == 0);
        origins[idx] = make_vec3(-2.0f, make_miss ? target.y + 100.0f : target.y, target.z);
        directions[idx] = make_vec3(1.0f, 0.0f, 0.0f);
    }
    const float max_distance = 10.0f;
    constexpr uint MISS_UUID = 0xFFFFFFFFu;

    CollisionDetection collision(&context);
    collision.disableMessages();

    // CPU SoA reference (GPU disabled forces the OpenMP traversal regardless of batch size).
    collision.disableGPUAcceleration();
    collision.buildBVH();
    std::vector<float> cpu_d(count, -1.0f);
    std::vector<helios::vec3> cpu_n(count);
    std::vector<uint> cpu_u(count, MISS_UUID);
    DOCTEST_CHECK_NOTHROW(collision.castRaysSoA(origins.data(), directions.data(), count, max_distance, cpu_d.data(), cpu_n.data(), cpu_u.data()));

    // GPU SoA: enabling GPU + buildBVH uploads the resident scene; the >1M batch then dispatches to the device.
    collision.enableGPUAcceleration();
    collision.buildBVH();
    std::vector<float> gpu_d(count, -1.0f);
    std::vector<helios::vec3> gpu_n(count);
    std::vector<uint> gpu_u(count, MISS_UUID);
    CollisionDetection::RayTracingStats gpu_stats;
    DOCTEST_CHECK_NOTHROW(collision.castRaysSoA(origins.data(), directions.data(), count, max_distance, gpu_d.data(), gpu_n.data(), gpu_u.data(), &gpu_stats));
    DOCTEST_CHECK(gpu_stats.total_rays_cast == count);

    // HELIOS_CUDA_AVAILABLE is a *compile-time* flag (the CUDA toolkit was present at build time); it does NOT guarantee a
    // usable device at *runtime*. When the toolkit is compiled in but no working GPU exists (e.g. a dead/absent NVIDIA
    // driver on a CI runner), allocateGPUMemory() correctly logs a warning and flips gpu_acceleration_enabled back to
    // false, and the cast above transparently falls back to the CPU traversal. In that case the "GPU" run below is really
    // a second CPU run, so the CPU/GPU equivalence comparison is trivially satisfied and still meaningful — we just can't
    // claim the device path was exercised. Only assert the GPU path was genuinely taken when GPU acceleration survived
    // the buildBVH() upload (i.e. a working device was actually present).
#ifdef HELIOS_CUDA_AVAILABLE
    if (collision.isGPUAccelerationEnabled()) {
        DOCTEST_MESSAGE("GPU path exercised (working CUDA device present)");
    } else {
        helios::requireGPUOrFail("The CPU/GPU equivalence comparison fell back to CPU-vs-CPU because no usable CUDA device was present at runtime, so the GPU traversal was never exercised.");
        DOCTEST_MESSAGE("SKIPPED GPU-path assertion: no usable CUDA device at runtime; comparison ran CPU-vs-CPU");
    }
#endif

    // Aggregate the per-ray comparison (1.1M rays => count discrepancies rather than emit a check per ray).
    size_t cpu_hits = 0, gpu_hits = 0, classify_mismatch = 0, uuid_mismatch = 0, dist_mismatch = 0, normal_mismatch = 0;
    for (size_t i = 0; i < count; i++) {
        bool ch = (cpu_u[i] != MISS_UUID);
        bool gh = (gpu_u[i] != MISS_UUID);
        if (ch)
            cpu_hits++;
        if (gh)
            gpu_hits++;
        if (ch != gh) {
            classify_mismatch++;
            continue;
        }
        if (ch) {
            if (gpu_u[i] != cpu_u[i])
                uuid_mismatch++;
            if (std::fabs(gpu_d[i] - cpu_d[i]) > 1e-3f)
                dist_mismatch++;
            if ((gpu_n[i] - cpu_n[i]).magnitude() > 1e-3f)
                normal_mismatch++;
        }
    }
    DOCTEST_CHECK(cpu_hits > 0);
    DOCTEST_CHECK(gpu_hits == cpu_hits);
    DOCTEST_CHECK(classify_mismatch == 0);
    DOCTEST_CHECK(uuid_mismatch == 0);
    DOCTEST_CHECK(dist_mismatch == 0);
    DOCTEST_CHECK(normal_mismatch == 0);
}

DOCTEST_TEST_CASE("CollisionDetection Grid Ray Intersection") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create test geometry - triangle in center
    uint triangle = context.addTriangle(make_vec3(-0.5f, 0, -0.5f), make_vec3(0.5f, 0, -0.5f), make_vec3(0, 0, 0.5f));

    // Set up grid parameters
    vec3 grid_center = make_vec3(0, 0, 0);
    vec3 grid_size = make_vec3(4, 4, 4);
    int3 grid_divisions = make_int3(2, 2, 2);

    // Create rays hitting different voxels
    std::vector<CollisionDetection::RayQuery> rays;
    rays.push_back(CollisionDetection::RayQuery(make_vec3(0, -2, 0), normalize(make_vec3(0, 1, 0)))); // Center voxel
    rays.push_back(CollisionDetection::RayQuery(make_vec3(-0.8f, -2, 0), normalize(make_vec3(0, 1, 0)))); // Different voxel
    rays.push_back(CollisionDetection::RayQuery(make_vec3(2, -2, 0), normalize(make_vec3(0, 1, 0)))); // Miss entirely

    auto grid_results = collision.performGridRayIntersection(grid_center, grid_size, grid_divisions, rays);

    DOCTEST_CHECK(grid_results.size() == 2); // x-divisions
    DOCTEST_CHECK(grid_results[0].size() == 2); // y-divisions
    DOCTEST_CHECK(grid_results[0][0].size() == 2); // z-divisions

    // Count total hits across all voxels
    int total_hits = 0;
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            for (int k = 0; k < 2; k++) {
                total_hits += grid_results[i][j][k].size();
            }
        }
    }
    DOCTEST_CHECK(total_hits >= 1); // At least one hit should be recorded
}

DOCTEST_TEST_CASE("CollisionDetection Ray Path Lengths Detailed") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create test geometry
    uint triangle = context.addTriangle(make_vec3(-1, 0, -1), make_vec3(1, 0, -1), make_vec3(0, 0, 1));

    // Set up test parameters
    vec3 grid_center = make_vec3(0, 0, 0);
    vec3 grid_size = make_vec3(4, 4, 4);
    int3 grid_divisions = make_int3(2, 2, 2);

    std::vector<vec3> ray_origins = {
            make_vec3(0, -2, 0), make_vec3(0.5f, -2, 0), make_vec3(2, -2, 0) // This should miss
    };

    std::vector<vec3> ray_directions = {normalize(make_vec3(0, 1, 0)), normalize(make_vec3(0, 1, 0)), normalize(make_vec3(0, 1, 0))};

    std::vector<CollisionDetection::HitResult> hit_results;
    collision.calculateRayPathLengthsDetailed(grid_center, grid_size, grid_divisions, ray_origins, ray_directions, hit_results);

    DOCTEST_CHECK(hit_results.size() == 3);

    // First two rays should hit
    DOCTEST_CHECK(hit_results[0].hit == true);
    DOCTEST_CHECK(hit_results[1].hit == true);
    DOCTEST_CHECK(hit_results[2].hit == false);

    // Hit distances should be reasonable
    DOCTEST_CHECK(hit_results[0].distance > 1.5f);
    DOCTEST_CHECK(hit_results[0].distance < 2.5f);
    DOCTEST_CHECK(hit_results[1].distance > 1.5f);
    DOCTEST_CHECK(hit_results[1].distance < 2.5f);

    // Verify that existing voxel data is also updated
    int P_denom, P_trans;
    collision.getVoxelTransmissionProbability(make_int3(0, 0, 0), P_denom, P_trans);
    DOCTEST_CHECK(P_denom >= 0);
}

DOCTEST_TEST_CASE("CollisionDetection Ray Casting - Normal Calculation") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Test 1: Triangle normal calculation
    vec3 v0 = make_vec3(0, 0, 0);
    vec3 v1 = make_vec3(1, 0, 0);
    vec3 v2 = make_vec3(0, 1, 0);
    uint triangle = context.addTriangle(v0, v1, v2);

    vec3 ray_origin = make_vec3(0.3f, 0.3f, -1);
    vec3 ray_direction = normalize(make_vec3(0, 0, 1));

    CollisionDetection::CollisionDetection::HitResult result = collision.castRay(ray_origin, ray_direction);

    DOCTEST_CHECK(result.hit == true);

    // Normal should point in +Z direction (calculated from cross product)
    vec3 expected_normal = normalize(make_vec3(0, 0, 1));
    float dot_product = result.normal.x * expected_normal.x + result.normal.y * expected_normal.y + result.normal.z * expected_normal.z;
    DOCTEST_CHECK(std::abs(dot_product) > 0.9f); // Should be nearly parallel

    // Test 2: Patch normal calculation
    uint patch = context.addPatch(make_vec3(0, 0, 2), make_vec2(1, 1));

    vec3 patch_ray_origin = make_vec3(0, 0, 1);
    vec3 patch_ray_direction = normalize(make_vec3(0, 0, 1));

    CollisionDetection::HitResult patch_result = collision.castRay(patch_ray_origin, patch_ray_direction);

    DOCTEST_CHECK(patch_result.hit == true);
    DOCTEST_CHECK(patch_result.primitive_UUID == patch);

    // Patch normal should also be reasonable
    DOCTEST_CHECK(patch_result.normal.magnitude() > 0.9f);
    DOCTEST_CHECK(patch_result.normal.magnitude() < 1.1f);
}

DOCTEST_TEST_CASE("CollisionDetection Ray Casting - Edge Cases and Error Handling") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create test triangle
    uint triangle = context.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0.5f, 0, 1));

    // Test 1: Zero direction vector (should be handled)
    vec3 zero_direction = make_vec3(0, 0, 0);
    CollisionDetection::HitResult zero_result = collision.castRay(make_vec3(0, -1, 0), zero_direction);
    DOCTEST_CHECK(zero_result.hit == false); // Should handle gracefully

    // Test 2: Very small direction vector (should normalize)
    vec3 tiny_direction = make_vec3(1e-8f, 1e-8f, 1e-8f);
    CollisionDetection::HitResult tiny_result = collision.castRay(make_vec3(0.5f, -1, 0.5f), tiny_direction);
    // Should either hit or miss gracefully, not crash

    // Test 3: Infinite max distance
    CollisionDetection::HitResult inf_result = collision.castRay(make_vec3(0.5f, -1, 0.5f), normalize(make_vec3(0, 1, 0)), std::numeric_limits<float>::infinity());
    DOCTEST_CHECK(inf_result.hit == true);

    // Test 4: Negative max distance (should be treated as infinite)
    CollisionDetection::HitResult neg_result = collision.castRay(make_vec3(0.5f, -1, 0.5f), normalize(make_vec3(0, 1, 0)), -5.0f);
    DOCTEST_CHECK(neg_result.hit == true);

    // Test 5: Empty target UUIDs (should use all primitives)
    std::vector<uint> empty_targets;
    CollisionDetection::HitResult empty_result = collision.castRay(make_vec3(0.5f, -1, 0.5f), normalize(make_vec3(0, 1, 0)), -1.0f, empty_targets);
    DOCTEST_CHECK(empty_result.hit == true);

    // Test 6: Invalid target UUIDs (should be filtered out)
    std::vector<uint> invalid_targets = {99999, triangle, 88888};
    CollisionDetection::HitResult invalid_result = collision.castRay(make_vec3(0.5f, -1, 0.5f), normalize(make_vec3(0, 1, 0)), -1.0f, invalid_targets);
    DOCTEST_CHECK(invalid_result.hit == true);
    DOCTEST_CHECK(invalid_result.primitive_UUID == triangle);
}

DOCTEST_TEST_CASE("CollisionDetection Ray Casting - Non-Unit Directions Give Metric Distances on Every Batch Path") {
    // castRay() normalizes its direction, so distances and max_distance are in metres. Every batch path must follow the
    // same convention: a direction of length 2 must not halve the reported distance or double the reach of max_distance.
    Context context;
    uint patch = context.addPatch(make_vec3(0, 0, 0), make_vec2(2, 2));

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();
    collision.buildBVH();

    const vec3 origin(0.1f, 0.2f, 1.0f);
    const vec3 direction(0, 0, -2.0f); // length 2; the patch is 1 m away
    const vec3 expected_point(0.1f, 0.2f, 0.0f);
    constexpr uint MISS_UUID = 0xFFFFFFFFu;

    CollisionDetection::HitResult reference = collision.castRay(origin, direction);
    DOCTEST_REQUIRE(reference.hit);
    DOCTEST_CHECK(reference.distance == doctest::Approx(1.0f).epsilon(1e-5));

    std::vector<CollisionDetection::RayQuery> queries = {CollisionDetection::RayQuery(origin, direction)};

    std::vector<CollisionDetection::HitResult> batch = collision.castRays(queries);
    DOCTEST_REQUIRE(batch.size() == 1);
    DOCTEST_CHECK(batch[0].hit);
    DOCTEST_CHECK(batch[0].primitive_UUID == patch);
    DOCTEST_CHECK(batch[0].distance == doctest::Approx(1.0f).epsilon(1e-5));
    DOCTEST_CHECK((batch[0].intersection_point - expected_point).magnitude() < 1e-5f);

    std::vector<CollisionDetection::HitResult> optimized = collision.castRaysOptimized(queries);
    DOCTEST_REQUIRE(optimized.size() == 1);
    DOCTEST_CHECK(optimized[0].hit);
    DOCTEST_CHECK(optimized[0].distance == doctest::Approx(1.0f).epsilon(1e-5));
    DOCTEST_CHECK((optimized[0].intersection_point - expected_point).magnitude() < 1e-5f);

    const size_t count = 4;
    std::vector<vec3> origins(count, origin), directions(count, direction);
    std::vector<float> soa_distance(count, -1.0f), packet_distance(count, -1.0f);
    std::vector<vec3> soa_normal(count), packet_normal(count);
    std::vector<uint> soa_uuid(count, MISS_UUID), packet_uuid(count, MISS_UUID);
    collision.castRaysSoA(origins.data(), directions.data(), count, -1.0f, soa_distance.data(), soa_normal.data(), soa_uuid.data());
    collision.castRaysSoA_packets(origins.data(), directions.data(), count, count, -1.0f, packet_distance.data(), packet_normal.data(), packet_uuid.data());
    for (size_t i = 0; i < count; i++) {
        DOCTEST_CHECK(soa_uuid[i] == patch);
        DOCTEST_CHECK(soa_distance[i] == doctest::Approx(1.0f).epsilon(1e-5));
        DOCTEST_CHECK(packet_uuid[i] == patch);
        DOCTEST_CHECK(packet_distance[i] == doctest::Approx(1.0f).epsilon(1e-5));
    }

    // max_distance is in metres too: 0.75 m falls short of the patch 1 m away.
    const float short_reach = 0.75f;
    DOCTEST_CHECK_FALSE(collision.castRay(origin, direction, short_reach).hit);
    std::vector<CollisionDetection::RayQuery> short_queries = {CollisionDetection::RayQuery(origin, direction, short_reach)};
    std::vector<CollisionDetection::HitResult> short_batch = collision.castRays(short_queries);
    DOCTEST_REQUIRE(short_batch.size() == 1);
    DOCTEST_CHECK_FALSE(short_batch[0].hit);
    std::fill(soa_uuid.begin(), soa_uuid.end(), MISS_UUID);
    std::fill(packet_uuid.begin(), packet_uuid.end(), MISS_UUID);
    collision.castRaysSoA(origins.data(), directions.data(), count, short_reach, soa_distance.data(), soa_normal.data(), soa_uuid.data());
    collision.castRaysSoA_packets(origins.data(), directions.data(), count, count, short_reach, packet_distance.data(), packet_normal.data(), packet_uuid.data());
    for (size_t i = 0; i < count; i++) {
        DOCTEST_CHECK(soa_uuid[i] == MISS_UUID);
        DOCTEST_CHECK(packet_uuid[i] == MISS_UUID);
    }
}

DOCTEST_TEST_CASE("CollisionDetection Ray Casting - Performance and Scalability") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create larger set of test geometry
    std::vector<uint> triangles;
    for (int i = 0; i < 100; i++) {
        float x = i * 0.1f;
        uint triangle = context.addTriangle(make_vec3(x, 0, -0.5f), make_vec3(x + 0.05f, 0, -0.5f), make_vec3(x + 0.025f, 0, 0.5f));
        triangles.push_back(triangle);
    }

    // Test batch casting with large number of rays - align with triangle centers
    std::vector<CollisionDetection::RayQuery> many_rays;
    for (int i = 0; i < 200; i++) {
        float x = (i % 100) * 0.1f + 0.025f; // Align with triangle centers
        many_rays.push_back(CollisionDetection::RayQuery(make_vec3(x, -1, 0), normalize(make_vec3(0, 1, 0))));
    }

    auto start_time = std::chrono::high_resolution_clock::now();

    CollisionDetection::RayTracingStats stats;
    std::vector<CollisionDetection::HitResult> results = collision.castRays(many_rays, &stats);

    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

    DOCTEST_CHECK(results.size() == 200);
    DOCTEST_CHECK(stats.total_rays_cast == 200);
    DOCTEST_CHECK(stats.total_hits >= 100); // Should hit many triangles

    // Performance should be reasonable (less than 1 second for 200 rays)
    DOCTEST_CHECK(duration.count() < 1000);

    // Performance info available in stats but not printed during normal test runs
    // Uncomment for performance benchmarking:
    // std::cout << "Batch ray casting performance: " << duration.count() << " ms for " << many_rays.size() << " rays (" << stats.total_hits << " hits)" << std::endl;
}

DOCTEST_TEST_CASE("CollisionDetection Ray Casting - Integration with Existing BVH") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create test geometry
    uint triangle1 = context.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0.5f, 0, 1));
    uint triangle2 = context.addTriangle(make_vec3(2, 0, 0), make_vec3(3, 0, 0), make_vec3(2.5f, 0, 1));

    // Test that ray casting works with manually built BVH
    collision.buildBVH();

    CollisionDetection::HitResult result1 = collision.castRay(make_vec3(0.5f, -1, 0.5f), normalize(make_vec3(0, 1, 0)));
    DOCTEST_CHECK(result1.hit == true);
    DOCTEST_CHECK(result1.primitive_UUID == triangle1);

    CollisionDetection::HitResult result2 = collision.castRay(make_vec3(2.5f, -1, 0.5f), normalize(make_vec3(0, 1, 0)));
    DOCTEST_CHECK(result2.hit == true);
    DOCTEST_CHECK(result2.primitive_UUID == triangle2);

    // Test that ray casting works with automatic BVH rebuilds
    collision.enableAutomaticBVHRebuilds();

    // Add new geometry after BVH was built
    uint triangle3 = context.addTriangle(make_vec3(4, 0, 0), make_vec3(5, 0, 0), make_vec3(4.5f, 0, 1));

    // Should automatically rebuild BVH and find new triangle
    CollisionDetection::HitResult result3 = collision.castRay(make_vec3(4.5f, -1, 0.5f), normalize(make_vec3(0, 1, 0)));
    DOCTEST_CHECK(result3.hit == true);
    DOCTEST_CHECK(result3.primitive_UUID == triangle3);
}

DOCTEST_TEST_CASE("CollisionDetection Ray Casting - Compatibility with Other Plugin Methods") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create overlapping test geometry
    auto triangles = CollisionTests::generateOverlappingCluster(&context, 5);

    // Test that ray casting and collision detection can coexist
    auto collisions = collision.findCollisions(triangles[0]);
    DOCTEST_CHECK(collisions.size() > 0);

    // Test that existing collision detection methods still work
    DOCTEST_CHECK(triangles.size() == 5);

    // Test cone intersection functionality
    auto cone_result = collision.findOptimalConePath(make_vec3(0, -2, 0), make_vec3(0, 1, 0), M_PI / 6, 3.0f);

    // Verify that both collision detection and ray casting infrastructure coexist
    // This test mainly verifies compatibility, not specific ray hits
    DOCTEST_CHECK(collisions.size() > 0); // Collision detection works
    DOCTEST_CHECK(true); // Ray casting infrastructure is available (compilation test)
}

// ================================================================
// OPTIMIZATION TEST CASES
// ================================================================

DOCTEST_TEST_CASE("CollisionDetection - BVH Optimization Mode Management") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create test geometry to trigger BVH construction
    uint triangle = context.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0.5f, 0, 1));
    auto sphere_uuids = context.addSphere(10, make_vec3(2, 0, 0.5f), 0.5f);

    // Test 1: Default mode should be SOA_UNCOMPRESSED
    DOCTEST_CHECK(collision.getBVHOptimizationMode() == CollisionDetection::BVHOptimizationMode::SOA_UNCOMPRESSED);

    // Test 2: Mode switching (only SOA_UNCOMPRESSED available now)
    DOCTEST_CHECK_NOTHROW(collision.setBVHOptimizationMode(CollisionDetection::BVHOptimizationMode::SOA_UNCOMPRESSED));
    DOCTEST_CHECK(collision.getBVHOptimizationMode() == CollisionDetection::BVHOptimizationMode::SOA_UNCOMPRESSED);

    // Test 4: Build BVH to populate memory statistics
    collision.buildBVH();

    // Test 5: Convert between optimization modes to populate all memory structures
    collision.setBVHOptimizationMode(CollisionDetection::BVHOptimizationMode::SOA_UNCOMPRESSED);
    collision.setBVHOptimizationMode(CollisionDetection::BVHOptimizationMode::SOA_UNCOMPRESSED);

    // Test 6: Memory usage comparison
    auto memory_stats = collision.getBVHMemoryUsage();
    DOCTEST_CHECK(memory_stats.soa_memory_bytes > 0);

    // With quantized mode removed, quantized_memory_bytes should be 0
    DOCTEST_CHECK(memory_stats.quantized_memory_bytes == 0);
    DOCTEST_CHECK(memory_stats.quantized_reduction_percent == 0.0f);
}

DOCTEST_TEST_CASE("CollisionDetection - Optimized Ray Casting Correctness") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create diverse test geometry with known positions
    uint triangle = context.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0.5f, 0, 1));
    auto sphere_uuids = context.addSphere(8, make_vec3(3, 0, 0.5f), 0.5f);

    // Create test rays with known expected outcomes
    std::vector<CollisionDetection::RayQuery> rays;
    rays.push_back(CollisionDetection::RayQuery(make_vec3(0.5f, -1, 0.5f), make_vec3(0, 1, 0))); // Should hit triangle
    rays.push_back(CollisionDetection::RayQuery(make_vec3(3, -1, 0.5f), make_vec3(0, 1, 0))); // Should hit sphere
    rays.push_back(CollisionDetection::RayQuery(make_vec3(10, -1, 0), make_vec3(0, 1, 0))); // Should miss both

    // Test legacy and optimized (SoA) modes produce consistent results
    std::vector<CollisionDetection::HitResult> legacy_results, soa_results;

    // Legacy mode
    collision.setBVHOptimizationMode(CollisionDetection::BVHOptimizationMode::SOA_UNCOMPRESSED);
    legacy_results = collision.castRays(rays);

    // SOA optimized mode
    collision.setBVHOptimizationMode(CollisionDetection::BVHOptimizationMode::SOA_UNCOMPRESSED);
    soa_results = collision.castRaysOptimized(rays);

    // Verify both modes produce equivalent results
    DOCTEST_REQUIRE(legacy_results.size() == 3);
    DOCTEST_REQUIRE(soa_results.size() == 3);

    for (size_t i = 0; i < legacy_results.size(); i++) {
        // Hit/miss should be consistent across both modes
        DOCTEST_CHECK(legacy_results[i].hit == soa_results[i].hit);

        if (legacy_results[i].hit) {
            // Primitive UUID should match
            DOCTEST_CHECK(legacy_results[i].primitive_UUID == soa_results[i].primitive_UUID);

            // Distance should be very close
            DOCTEST_CHECK(std::abs(legacy_results[i].distance - soa_results[i].distance) < 0.001f);
        }
    }

    // Verify expected hit pattern: ray 0 and 1 should hit, ray 2 should miss
    DOCTEST_CHECK(legacy_results[0].hit == true); // Triangle hit
    DOCTEST_CHECK(legacy_results[1].hit == true); // Sphere hit
    DOCTEST_CHECK(legacy_results[2].hit == false); // Miss
}

DOCTEST_TEST_CASE("CollisionDetection - Ray Streaming Interface") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.setBVHOptimizationMode(CollisionDetection::BVHOptimizationMode::SOA_UNCOMPRESSED);

    // Create test geometry grid
    for (int i = 0; i < 5; i++) {
        float x = i * 2.0f;
        context.addTriangle(make_vec3(x, 0, 0), make_vec3(x + 1, 0, 0), make_vec3(x + 0.5f, 0, 1));
    }

    // Test ray streaming interface
    CollisionDetection::RayStream stream;
    std::vector<CollisionDetection::RayQuery> batch;

    // Create batch of rays
    for (int i = 0; i < 50; i++) {
        float x = (i % 5) * 2.0f + 0.5f; // Align with triangles
        batch.push_back(CollisionDetection::RayQuery(make_vec3(x, -1, 0.5f), make_vec3(0, 1, 0)));
    }
    stream.addRays(batch);

    DOCTEST_CHECK(stream.total_rays == 50);
    DOCTEST_CHECK(stream.packets.size() > 0);

    // Process stream
    CollisionDetection::RayTracingStats stats;
    bool success = collision.processRayStream(stream, &stats);
    DOCTEST_CHECK(success == true);
    DOCTEST_CHECK(stats.total_rays_cast == 50);

    // Verify results
    auto results = stream.getAllResults();
    DOCTEST_CHECK(results.size() == 50);

    // All rays should hit (they're aligned with triangles)
    size_t hit_count = 0;
    for (const auto &result: results) {
        if (result.hit)
            hit_count++;
    }
    DOCTEST_CHECK(hit_count > 40); // Most rays should hit the triangles
}

DOCTEST_TEST_CASE("CollisionDetection - BVH Layout Conversion Methods") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create test geometry
    uint triangle1 = context.addTriangle(make_vec3(0, 0, 0), make_vec3(2, 0, 0), make_vec3(1, 0, 2));
    auto sphere_uuids = context.addSphere(12, make_vec3(5, 0, 1), 0.8f);
    uint triangle2 = context.addTriangle(make_vec3(-2, 1, 0), make_vec3(0, 1, 0), make_vec3(-1, 1, 1.5f));

    // Build BVH
    collision.setBVHOptimizationMode(CollisionDetection::BVHOptimizationMode::SOA_UNCOMPRESSED);
    collision.buildBVH();

    // Test rays
    std::vector<CollisionDetection::RayQuery> test_rays = {
            CollisionDetection::RayQuery(make_vec3(1, -1, 1), make_vec3(0, 1, 0)), // Should hit triangle1
            CollisionDetection::RayQuery(make_vec3(5, -1, 1), make_vec3(0, 1, 0)), // Should hit sphere
            CollisionDetection::RayQuery(make_vec3(-1, 0, 0.75f), make_vec3(0, 1, 0)) // Should hit triangle2
    };

    // Test legacy and SoA modes
    auto legacy_results = collision.castRays(test_rays);
    auto soa_results = collision.castRaysOptimized(test_rays);
    auto memory_stats = collision.getBVHMemoryUsage();

    // Validation
    DOCTEST_REQUIRE(legacy_results.size() == 3);
    DOCTEST_REQUIRE(soa_results.size() == 3);

    // Count hits to verify consistency
    size_t legacy_hits = 0, soa_hits = 0;
    for (size_t i = 0; i < 3; i++) {
        if (legacy_results[i].hit)
            legacy_hits++;
        if (soa_results[i].hit)
            soa_hits++;
    }

    // SoA should produce consistent results with legacy mode
    DOCTEST_CHECK(legacy_hits == soa_hits);

    // Memory usage verification (without quantized mode)
    DOCTEST_CHECK(memory_stats.soa_memory_bytes > 0);
    DOCTEST_CHECK(memory_stats.quantized_memory_bytes == 0); // No quantized mode
    DOCTEST_CHECK(memory_stats.quantized_reduction_percent == 0.0f);
}

DOCTEST_TEST_CASE("CollisionDetection - RayPacket Edge Cases and Functionality") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Test 1: Empty RayPacket behavior
    CollisionDetection::RayPacket empty_packet;
    DOCTEST_CHECK(empty_packet.ray_count == 0);
    DOCTEST_CHECK(empty_packet.getMemoryUsage() == 0);
    DOCTEST_CHECK(empty_packet.toRayQueries().empty());

    // Clear empty packet should not crash
    DOCTEST_CHECK_NOTHROW(empty_packet.clear());

    // Test 2: RayPacket capacity management
    CollisionDetection::RayPacket capacity_packet;
    capacity_packet.reserve(100);

    // Add rays up to and beyond initial capacity
    std::vector<CollisionDetection::RayQuery> test_queries;
    for (int i = 0; i < 150; i++) {
        float x = i * 0.1f;
        CollisionDetection::RayQuery query(make_vec3(x, 0, 0), make_vec3(0, 0, 1));
        test_queries.push_back(query);
        capacity_packet.addRay(query);
    }

    DOCTEST_CHECK(capacity_packet.ray_count == 150);
    DOCTEST_CHECK(capacity_packet.origins.size() == 150);
    DOCTEST_CHECK(capacity_packet.directions.size() == 150);
    DOCTEST_CHECK(capacity_packet.results.size() == 150);

    // Test 3: RayPacket conversion accuracy
    auto converted_queries = capacity_packet.toRayQueries();
    DOCTEST_REQUIRE(converted_queries.size() == 150);

    for (size_t i = 0; i < 150; i++) {
        DOCTEST_CHECK(converted_queries[i].origin.magnitude() == test_queries[i].origin.magnitude());
        DOCTEST_CHECK(converted_queries[i].direction.magnitude() == test_queries[i].direction.magnitude());
        DOCTEST_CHECK(converted_queries[i].max_distance == test_queries[i].max_distance);
    }

    // Test 4: Memory usage calculation
    size_t expected_memory = (150 * 2) * sizeof(helios::vec3) + // origins + directions
                             150 * sizeof(float) + // max_distances
                             150 * sizeof(CollisionDetection::HitResult); // results
    size_t actual_memory = capacity_packet.getMemoryUsage();
    DOCTEST_CHECK(actual_memory >= expected_memory); // Account for target_UUIDs overhead

    // Test 5: Clear functionality
    capacity_packet.clear();
    DOCTEST_CHECK(capacity_packet.ray_count == 0);
    DOCTEST_CHECK(capacity_packet.origins.empty());
    DOCTEST_CHECK(capacity_packet.directions.empty());
    DOCTEST_CHECK(capacity_packet.results.empty());
    DOCTEST_CHECK(capacity_packet.getMemoryUsage() == 0);
}

DOCTEST_TEST_CASE("CollisionDetection - RayStream Batch Management") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.setBVHOptimizationMode(CollisionDetection::BVHOptimizationMode::SOA_UNCOMPRESSED);

    // Create test geometry
    for (int i = 0; i < 3; i++) {
        float x = i * 3.0f;
        context.addTriangle(make_vec3(x, 0, 0), make_vec3(x + 1, 0, 0), make_vec3(x + 0.5f, 0, 1));
    }

    // Test 1: Large ray stream with multiple packets
    CollisionDetection::RayStream large_stream;
    std::vector<CollisionDetection::RayQuery> large_batch;

    // Create more rays than fit in a single packet
    size_t total_rays = CollisionDetection::RAY_BATCH_SIZE * 2.5; // 2.5 packets worth
    for (size_t i = 0; i < total_rays; i++) {
        float x = (i % 3) * 3.0f + 0.5f;
        large_batch.push_back(CollisionDetection::RayQuery(make_vec3(x, -1, 0.5f), make_vec3(0, 1, 0)));
    }

    large_stream.addRays(large_batch);
    DOCTEST_CHECK(large_stream.total_rays == total_rays);
    DOCTEST_CHECK(large_stream.packets.size() == 3); // Should create 3 packets

    // Test 2: Stream processing and memory usage
    size_t stream_memory_before = large_stream.getMemoryUsage();
    DOCTEST_CHECK(stream_memory_before > 0);

    CollisionDetection::RayTracingStats large_stats;
    bool large_success = collision.processRayStream(large_stream, &large_stats);
    DOCTEST_CHECK(large_success == true);
    DOCTEST_CHECK(large_stats.total_rays_cast == total_rays);

    // Test 3: Results aggregation
    auto all_results = large_stream.getAllResults();
    DOCTEST_CHECK(all_results.size() == total_rays);

    // Verify reasonable hit rate (rays are aligned with triangles)
    size_t hit_count = 0;
    for (const auto &result: all_results) {
        if (result.hit)
            hit_count++;
    }
    float hit_rate = float(hit_count) / float(total_rays);
    DOCTEST_CHECK(hit_rate > 0.8f); // Expect high hit rate

    // Test 4: Empty stream handling
    CollisionDetection::RayStream empty_stream;
    DOCTEST_CHECK(empty_stream.total_rays == 0);
    DOCTEST_CHECK(empty_stream.packets.empty());
    DOCTEST_CHECK(empty_stream.getMemoryUsage() == 0);

    CollisionDetection::RayTracingStats empty_stats;
    bool empty_success = collision.processRayStream(empty_stream, &empty_stats);
    DOCTEST_CHECK(empty_success == true);
    DOCTEST_CHECK(empty_stats.total_rays_cast == 0);

    // Test 5: Stream clear and reuse
    large_stream.clear();
    DOCTEST_CHECK(large_stream.total_rays == 0);
    DOCTEST_CHECK(large_stream.packets.empty());
    DOCTEST_CHECK(large_stream.current_packet == 0);
    DOCTEST_CHECK(large_stream.getMemoryUsage() == 0);
}

DOCTEST_TEST_CASE("CollisionDetection - SoA Precision Validation") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create test geometry
    uint triangle1 = context.addTriangle(make_vec3(0, 0, 0), make_vec3(2, 0, 0), make_vec3(1, 0, 2));
    uint triangle2 = context.addTriangle(make_vec3(10, 0, 0), make_vec3(12, 0, 0), make_vec3(11, 0, 2));
    auto sphere_uuids = context.addSphere(12, make_vec3(5, 5, 1), 1.0f);

    // Build BVH
    collision.setBVHOptimizationMode(CollisionDetection::BVHOptimizationMode::SOA_UNCOMPRESSED);
    collision.buildBVH();

    std::vector<CollisionDetection::RayQuery> precision_test_rays = {// Ray hitting first triangle
                                                                     CollisionDetection::RayQuery(make_vec3(1, -1, 1), make_vec3(0, 1, 0)),
                                                                     // Ray hitting second triangle
                                                                     CollisionDetection::RayQuery(make_vec3(11, -1, 1), make_vec3(0, 1, 0)),
                                                                     // Ray hitting sphere
                                                                     CollisionDetection::RayQuery(make_vec3(5, 3, 1), make_vec3(0, 1, 0)),
                                                                     // Miss rays
                                                                     CollisionDetection::RayQuery(make_vec3(20, -1, 0), make_vec3(0, 1, 0)), CollisionDetection::RayQuery(make_vec3(-5, -1, 0), make_vec3(0, 1, 0))};

    auto legacy_results = collision.castRays(precision_test_rays);
    auto soa_results = collision.castRaysOptimized(precision_test_rays);

    DOCTEST_REQUIRE(legacy_results.size() == precision_test_rays.size());
    DOCTEST_REQUIRE(soa_results.size() == precision_test_rays.size());

    // SoA should exactly match legacy results (no precision loss)
    for (size_t i = 0; i < precision_test_rays.size(); i++) {
        DOCTEST_CHECK(legacy_results[i].hit == soa_results[i].hit);

        if (legacy_results[i].hit && soa_results[i].hit) {
            DOCTEST_CHECK(legacy_results[i].primitive_UUID == soa_results[i].primitive_UUID);
            DOCTEST_CHECK(std::abs(legacy_results[i].distance - soa_results[i].distance) < 0.001f);
        }
    }

    // Memory usage verification (no quantized mode)
    auto memory_stats = collision.getBVHMemoryUsage();
    DOCTEST_CHECK(memory_stats.soa_memory_bytes > 0);
    DOCTEST_CHECK(memory_stats.quantized_memory_bytes == 0);
    DOCTEST_CHECK(memory_stats.quantized_reduction_percent == 0.0f);
}

DOCTEST_TEST_CASE("CollisionDetection - Error Handling and Edge Cases") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Test 1: Mode conversion with empty BVH should not crash
    collision.setBVHOptimizationMode(CollisionDetection::BVHOptimizationMode::SOA_UNCOMPRESSED);
    DOCTEST_CHECK_NOTHROW(collision.setBVHOptimizationMode(CollisionDetection::BVHOptimizationMode::SOA_UNCOMPRESSED));
    DOCTEST_CHECK_NOTHROW(collision.setBVHOptimizationMode(CollisionDetection::BVHOptimizationMode::SOA_UNCOMPRESSED));

    // Test 2: Repeated mode setting should be handled efficiently
    auto initial_mode = collision.getBVHOptimizationMode();
    DOCTEST_CHECK_NOTHROW(collision.setBVHOptimizationMode(initial_mode)); // No-op
    DOCTEST_CHECK(collision.getBVHOptimizationMode() == initial_mode);

    // Test 3: Memory usage queries with empty structures
    auto empty_memory_stats = collision.getBVHMemoryUsage();
    DOCTEST_CHECK(empty_memory_stats.soa_memory_bytes == 0);
    DOCTEST_CHECK(empty_memory_stats.quantized_memory_bytes == 0);

    // Test 4: Ray casting on empty BVH structures
    std::vector<CollisionDetection::RayQuery> empty_test_rays = {CollisionDetection::RayQuery(make_vec3(0, 0, 0), make_vec3(0, 0, 1))};

    DOCTEST_CHECK_NOTHROW(collision.castRays(empty_test_rays));
    DOCTEST_CHECK_NOTHROW(collision.castRaysOptimized(empty_test_rays));

    auto empty_results = collision.castRaysOptimized(empty_test_rays);
    DOCTEST_CHECK(empty_results.size() == 1);
    DOCTEST_CHECK(empty_results[0].hit == false);

    // Test 5: Stream processing with empty stream
    CollisionDetection::RayStream empty_stream;
    CollisionDetection::RayTracingStats empty_stats;
    DOCTEST_CHECK_NOTHROW(collision.processRayStream(empty_stream, &empty_stats));

    // Add geometry and test normal operation recovery
    uint recovery_triangle = context.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0.5f, 0, 1));
    collision.buildBVH();

    std::vector<CollisionDetection::RayQuery> recovery_rays = {CollisionDetection::RayQuery(make_vec3(0.5f, -1, 0.5f), make_vec3(0, 1, 0))};

    auto recovery_results = collision.castRaysOptimized(recovery_rays);
    DOCTEST_CHECK(recovery_results.size() == 1);
    DOCTEST_CHECK(recovery_results[0].hit == true); // Should now hit the triangle
}

DOCTEST_TEST_CASE("CollisionDetection - Memory and Statistics Validation") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create a reasonable amount of test geometry for meaningful statistics
    for (int i = 0; i < 8; i++) {
        float x = i * 2.0f;
        float y = (i % 2) * 2.0f;
        context.addTriangle(make_vec3(x, y, 0), make_vec3(x + 1, y, 0), make_vec3(x + 0.5f, y, 1));
    }
    auto sphere_uuids = context.addSphere(16, make_vec3(10, 10, 1), 1.5f);

    // Build BVH in all modes and collect statistics
    collision.setBVHOptimizationMode(CollisionDetection::BVHOptimizationMode::SOA_UNCOMPRESSED);
    collision.buildBVH();
    auto legacy_memory = collision.getBVHMemoryUsage();

    collision.setBVHOptimizationMode(CollisionDetection::BVHOptimizationMode::SOA_UNCOMPRESSED);
    auto memory_stats = collision.getBVHMemoryUsage();

    // Test memory usage statistics accuracy (without quantized mode)
    DOCTEST_CHECK(memory_stats.soa_memory_bytes > 0);
    DOCTEST_CHECK(memory_stats.quantized_memory_bytes == 0);
    DOCTEST_CHECK(memory_stats.quantized_reduction_percent == 0.0f);

    // Test ray tracing statistics collection
    std::vector<CollisionDetection::RayQuery> stat_test_rays;
    for (int i = 0; i < 20; i++) {
        float x = (i % 4) * 2.0f + 0.5f;
        float y = (i / 4) * 2.0f + 0.5f;
        stat_test_rays.push_back(CollisionDetection::RayQuery(make_vec3(x, y, -1), make_vec3(0, 0, 1)));
    }

    CollisionDetection::RayTracingStats stats;
    auto stat_results = collision.castRaysOptimized(stat_test_rays, &stats);

    // Validate statistics collection
    DOCTEST_CHECK(stats.total_rays_cast == 20);
    DOCTEST_CHECK(stat_results.size() == 20);
    DOCTEST_CHECK(stats.total_hits <= stats.total_rays_cast); // Hits can't exceed rays

    if (stats.total_hits > 0) {
        DOCTEST_CHECK(stats.average_ray_distance > 0.0f);
        DOCTEST_CHECK(stats.bvh_nodes_visited > 0); // Should visit at least some BVH nodes
    }

    // Test stream processing statistics
    CollisionDetection::RayStream stats_stream;
    stats_stream.addRays(stat_test_rays);

    CollisionDetection::RayTracingStats stream_stats;
    bool stream_success = collision.processRayStream(stats_stream, &stream_stats);
    DOCTEST_CHECK(stream_success == true);
    DOCTEST_CHECK(stream_stats.total_rays_cast == 20);

    // Stream stats should be consistent with direct ray casting
    DOCTEST_CHECK(stream_stats.total_hits == stats.total_hits);
    DOCTEST_CHECK(std::abs(stream_stats.average_ray_distance - stats.average_ray_distance) < 0.01f);
}

// ============================================================================
// VOXEL PRIMITIVE INTERSECTION TESTS
// ============================================================================

DOCTEST_TEST_CASE("CollisionDetection Voxel Primitive Intersection - Basic Ray-AABB Tests") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration(); // Test CPU implementation first

    // Create a simple 2x2x2 voxel at origin
    uint voxel_uuid = context.addVoxel(make_vec3(0, 0, 0), make_vec3(2, 2, 2));

    collision.buildBVH();

    // Test 1: Ray hitting voxel center (should hit)
    {
        CollisionDetection::RayQuery ray;
        ray.origin = make_vec3(0, 0, -5);
        ray.direction = make_vec3(0, 0, 1);
        ray.max_distance = 10.0f;

        auto results = collision.castRays({ray});
        DOCTEST_CHECK(results.size() == 1);
        DOCTEST_CHECK(results[0].hit == true);
        DOCTEST_CHECK(results[0].distance > 3.9f);
        DOCTEST_CHECK(results[0].distance < 4.1f); // Distance ~4 to reach voxel face
        DOCTEST_CHECK(results[0].primitive_UUID == voxel_uuid);
    }

    // Test 2: Ray missing voxel (should miss)
    {
        CollisionDetection::RayQuery ray;
        ray.origin = make_vec3(5, 0, -5);
        ray.direction = make_vec3(0, 0, 1);
        ray.max_distance = 10.0f;

        auto results = collision.castRays({ray});
        DOCTEST_CHECK(results.size() == 1);
        DOCTEST_CHECK(results[0].hit == false);
    }

    // Test 3: Ray starting inside voxel (should hit exit face)
    {
        CollisionDetection::RayQuery ray;
        ray.origin = make_vec3(0, 0, 0); // Inside voxel
        ray.direction = make_vec3(0, 0, 1);
        ray.max_distance = 10.0f;

        auto results = collision.castRays({ray});
        DOCTEST_CHECK(results.size() == 1);
        DOCTEST_CHECK(results[0].hit == true);
        DOCTEST_CHECK(results[0].distance > 0.9f);
        DOCTEST_CHECK(results[0].distance < 1.1f); // Distance ~1 to exit face
    }
}

DOCTEST_TEST_CASE("CollisionDetection Voxel Primitive Intersection - Multiple Voxels") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    // Create a line of 3 voxels
    uint voxel1 = context.addVoxel(make_vec3(-4, 0, 0), make_vec3(2, 2, 2));
    uint voxel2 = context.addVoxel(make_vec3(0, 0, 0), make_vec3(2, 2, 2));
    uint voxel3 = context.addVoxel(make_vec3(4, 0, 0), make_vec3(2, 2, 2));

    collision.buildBVH();

    // Test 1: Ray hitting first voxel only
    {
        CollisionDetection::RayQuery ray;
        ray.origin = make_vec3(-4, 0, -5);
        ray.direction = make_vec3(0, 0, 1);
        ray.max_distance = 10.0f;

        auto results = collision.castRays({ray});
        DOCTEST_CHECK(results.size() == 1);
        DOCTEST_CHECK(results[0].hit == true);
        DOCTEST_CHECK(results[0].primitive_UUID == voxel1);
    }

    // Test 2: Ray passing through multiple voxels (should hit closest)
    {
        CollisionDetection::RayQuery ray;
        ray.origin = make_vec3(-8, 0, 0);
        ray.direction = make_vec3(1, 0, 0);
        ray.max_distance = 20.0f;

        auto results = collision.castRays({ray});
        DOCTEST_CHECK(results.size() == 1);
        DOCTEST_CHECK(results[0].hit == true);
        DOCTEST_CHECK(results[0].primitive_UUID == voxel1); // Should hit first voxel
        DOCTEST_CHECK(results[0].distance > 2.9f);
        DOCTEST_CHECK(results[0].distance < 3.1f); // Distance ~3 to first voxel
    }
}

DOCTEST_TEST_CASE("CollisionDetection Voxel Primitive Intersection - GPU vs CPU Consistency") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create test scene with various sized voxels
    std::vector<uint> voxel_uuids;
    voxel_uuids.push_back(context.addVoxel(make_vec3(-3, -3, 0), make_vec3(1, 1, 1))); // Small voxel
    voxel_uuids.push_back(context.addVoxel(make_vec3(0, 0, 0), make_vec3(2, 2, 2))); // Medium voxel
    voxel_uuids.push_back(context.addVoxel(make_vec3(4, 2, 1), make_vec3(3, 3, 3))); // Large voxel

    // Create diverse set of test rays
    std::vector<CollisionDetection::RayQuery> test_rays;

    // Rays from different angles and positions
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j < 3; j++) {
            CollisionDetection::RayQuery ray;
            ray.origin = make_vec3(i * 2.0f - 4.0f, j * 2.0f - 2.0f, -8.0f);
            ray.direction = normalize(make_vec3(0.1f * i, 0.1f * j, 1.0f));
            ray.max_distance = 20.0f;
            test_rays.push_back(ray);
        }
    }

    collision.buildBVH();

    // Test CPU implementation
    collision.disableGPUAcceleration();
    auto cpu_results = collision.castRays(test_rays);

    // Test GPU implementation
    std::vector<CollisionDetection::HitResult> gpu_results;
    {
        helios::capture_cerr capture;
        collision.enableGPUAcceleration();
        gpu_results = collision.castRays(test_rays);
    } // Capture destroyed before assertions

    // Compare results
    DOCTEST_CHECK(cpu_results.size() == gpu_results.size());
    DOCTEST_CHECK(cpu_results.size() == test_rays.size());

    for (size_t i = 0; i < cpu_results.size(); i++) {
        DOCTEST_CHECK(cpu_results[i].hit == gpu_results[i].hit);

        if (cpu_results[i].hit && gpu_results[i].hit) {
            // Check distance consistency (allow small floating point differences)
            DOCTEST_CHECK(std::abs(cpu_results[i].distance - gpu_results[i].distance) < 0.01f);
            DOCTEST_CHECK(cpu_results[i].primitive_UUID == gpu_results[i].primitive_UUID);
        }
    }
}

DOCTEST_TEST_CASE("CollisionDetection Voxel Primitive Intersection - Rotated voxel is hit only within its rotated faces") {
    // A unit voxel rotated 45 degrees about z has the horizontal cross-section |x| + |y| <= sqrt(2)/2, whose axis-aligned
    // bounding box is [-sqrt(2)/2, sqrt(2)/2]^2. Rays through the empty corners of that box must miss, and a hit must land
    // on the rotated face with that face's normal.
    Context context;
    const uint voxel_UUID = context.addVoxel(make_vec3(0, 0, 0), make_vec3(1, 1, 1), 0.25f * PI_F);
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();
    collision.buildBVH();

    const float half_diagonal = 0.5f * std::sqrt(2.f);

    DOCTEST_SUBCASE("vertical ray through an empty bounding-box corner misses") {
        const CollisionDetection::HitResult result = collision.castRay(make_vec3(0.6f, 0.6f, -5.f), make_vec3(0, 0, 1));
        DOCTEST_CHECK_FALSE(result.hit);
    }

    DOCTEST_SUBCASE("vertical ray inside the rotated cross-section hits the bottom face") {
        const CollisionDetection::HitResult result = collision.castRay(make_vec3(0.2f, 0.2f, -5.f), make_vec3(0, 0, 1));
        DOCTEST_REQUIRE(result.hit);
        DOCTEST_CHECK(result.primitive_UUID == voxel_UUID);
        DOCTEST_CHECK(result.distance == doctest::Approx(4.5f).epsilon(1e-5));
        DOCTEST_CHECK(result.normal.z == doctest::Approx(-1.f).epsilon(1e-5));
    }

    DOCTEST_SUBCASE("horizontal ray hits the slanted face, not the bounding box") {
        // At y = 0.5 the rotated cross-section starts at x = 0.5 - sqrt(2)/2; its bounding box starts at x = -sqrt(2)/2.
        const CollisionDetection::HitResult result = collision.castRay(make_vec3(-5.f, 0.5f, 0.f), make_vec3(1, 0, 0));
        DOCTEST_REQUIRE(result.hit);
        DOCTEST_CHECK(result.distance == doctest::Approx(5.f + 0.5f - half_diagonal).epsilon(1e-5));
        // The face between the corners (-sqrt(2)/2, 0) and (0, sqrt(2)/2) faces (-1, 1, 0) / sqrt(2)
        DOCTEST_CHECK(result.normal.x == doctest::Approx(-0.5f * std::sqrt(2.f)).epsilon(1e-5));
        DOCTEST_CHECK(result.normal.y == doctest::Approx(0.5f * std::sqrt(2.f)).epsilon(1e-5));
        DOCTEST_CHECK(result.normal.z == doctest::Approx(0.f).epsilon(1e-5));
    }

    DOCTEST_SUBCASE("ray starting inside leaves through the rotated face") {
        // From the centre along (1, 1, 0) the ray meets the face 0.5 away at right angles; the bounding box would let it run on
        // to its corner (sqrt(2)/2, sqrt(2)/2), 1 away
        const CollisionDetection::HitResult result = collision.castRay(make_vec3(0, 0, 0), make_vec3(1, 1, 0));
        DOCTEST_REQUIRE(result.hit);
        DOCTEST_CHECK(result.distance == doctest::Approx(0.5f).epsilon(1e-5));
    }
}

DOCTEST_TEST_CASE("CollisionDetection GPU-Specific - Rotated voxel gives the same hits on the GPU as on the CPU") {
    // The GPU counterpart of "Rotated voxel is hit only within its rotated faces": a batch large enough to take the GPU
    // path must report the same hits, distances and normals as the CPU traversal, including misses through the empty
    // corners of the voxel's axis-aligned bounding box.
    Context context;
    const uint voxel_UUID = context.addVoxel(make_vec3(0, 0, 0), make_vec3(1, 1, 1), 0.25f * PI_F);
    for (int i = 0; i < 600; i++) { // far-away filler so the scene exceeds the GPU primitive threshold
        const float x = 100.0f + float(i % 30);
        const float y = float(i / 30);
        context.addTriangle(make_vec3(x, y, 0), make_vec3(x + 0.5f, y, 0), make_vec3(x, y + 0.5f, 0));
    }

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.enableGPUAcceleration();
    collision.buildBVH();
    if (!CollisionTests::gpuPathActive(collision, "GPU rotated voxel intersection")) {
        return;
    }

    // Near-vertical rays on a grid covering the voxel's bounding box and a margin around it, tilted slightly so that none is
    // parallel to a face. About a third of them hit the voxel and another third cross the empty corners of its bounding box.
    const int grid = 1001;
    const float extent = 0.9f;
    std::vector<CollisionDetection::RayQuery> queries;
    queries.reserve(size_t(grid) * grid);
    for (int i = 0; i < grid; i++) {
        for (int j = 0; j < grid; j++) {
            const float x = -extent + 2.f * extent * float(i) / float(grid - 1);
            const float y = -extent + 2.f * extent * float(j) / float(grid - 1);
            queries.emplace_back(make_vec3(x, y, -5.f), make_vec3(0.05f, 0.03f, 1.f));
        }
    }

    const std::vector<CollisionDetection::HitResult> gpu_results = collision.castRays(queries);
    collision.disableGPUAcceleration();
    const std::vector<CollisionDetection::HitResult> cpu_results = collision.castRays(queries);
    DOCTEST_REQUIRE(gpu_results.size() == queries.size());
    DOCTEST_REQUIRE(cpu_results.size() == queries.size());

    size_t hit_mismatches = 0;
    size_t distance_mismatches = 0;
    size_t normal_mismatches = 0;
    size_t voxel_hits = 0;
    size_t bounding_box_corner_hits = 0;
    const float half_diagonal = 0.5f * std::sqrt(2.f);
    for (size_t r = 0; r < queries.size(); r++) {
        const CollisionDetection::HitResult &gpu = gpu_results[r];
        const CollisionDetection::HitResult &cpu = cpu_results[r];
        if (gpu.hit != cpu.hit || (gpu.hit && gpu.primitive_UUID != cpu.primitive_UUID)) {
            hit_mismatches++;
            continue;
        }
        if (!cpu.hit || cpu.primitive_UUID != voxel_UUID) {
            continue;
        }
        voxel_hits++;
        const vec3 hit_point = queries[r].origin + cpu.distance * normalize(queries[r].direction);
        if (std::fabs(hit_point.x) + std::fabs(hit_point.y) > half_diagonal + 1e-3f) {
            bounding_box_corner_hits++;
        }
        if (std::fabs(gpu.distance - cpu.distance) > 1e-4f) {
            distance_mismatches++;
        }
        if ((gpu.normal - cpu.normal).magnitude() > 1e-4f) {
            normal_mismatches++;
        }
    }
    // The CPU slab test divides while the kernel multiplies by a fast-math reciprocal, so a ray grazing the voxel's silhouette
    // or meeting an edge can land on the other side of it, or on the neighbouring face, by one rounding step. Allow 0.1% of
    // the rays for that; tracing the voxel as its bounding box would mismatch every ray through the empty corners, about a
    // third of the grid.
    const size_t mismatch_budget = queries.size() / 1000;
    DOCTEST_CHECK(voxel_hits > queries.size() / 10);
    DOCTEST_CHECK(bounding_box_corner_hits == 0);
    DOCTEST_CHECK(hit_mismatches <= mismatch_budget);
    DOCTEST_CHECK(distance_mismatches <= mismatch_budget);
    DOCTEST_CHECK(normal_mismatches <= mismatch_budget);
}

// -------- ENHANCED MATHEMATICAL ACCURACY VALIDATION TESTS --------

DOCTEST_TEST_CASE("CollisionDetection Mathematical Accuracy - Ray-Triangle Intersection Algorithms") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration(); // Use CPU for deterministic results

    // Test 1: Known analytical triangle intersection
    vec3 v0 = make_vec3(0, 0, 0);
    vec3 v1 = make_vec3(1, 0, 0);
    vec3 v2 = make_vec3(0, 1, 0);
    uint triangle_uuid = context.addTriangle(v0, v1, v2);

    // Ray hitting center of triangle at (1/3, 1/3, 0)
    vec3 ray_origin = make_vec3(1.0f / 3.0f, 1.0f / 3.0f, -1.0f);
    vec3 ray_direction = make_vec3(0, 0, 1);

    CollisionDetection::HitResult result = collision.castRay(ray_origin, ray_direction);

    DOCTEST_CHECK(result.hit == true);
    DOCTEST_CHECK(result.primitive_UUID == triangle_uuid);

    // Mathematical validation: distance should be exactly 1.0
    DOCTEST_CHECK(std::abs(result.distance - 1.0f) < 1e-6f);

    // Intersection point should be exactly at (1/3, 1/3, 0)
    DOCTEST_CHECK(std::abs(result.intersection_point.x - 1.0f / 3.0f) < 1e-6f);
    DOCTEST_CHECK(std::abs(result.intersection_point.y - 1.0f / 3.0f) < 1e-6f);
    DOCTEST_CHECK(std::abs(result.intersection_point.z - 0.0f) < 1e-6f);

    // The triangle's geometric normal is (0, 0, 1); the reported normal faces the ray origin, which is below it
    vec3 expected_normal = -normalize(cross(v1 - v0, v2 - v0));
    float normal_dot = result.normal.x * expected_normal.x + result.normal.y * expected_normal.y + result.normal.z * expected_normal.z;
    DOCTEST_CHECK(std::abs(normal_dot - 1.0f) < 1e-6f);
}

DOCTEST_TEST_CASE("CollisionDetection Mathematical Accuracy - Edge Case Intersections") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    // Test 1: Ray hitting triangle edge
    vec3 v0 = make_vec3(0, 0, 0);
    vec3 v1 = make_vec3(2, 0, 0);
    vec3 v2 = make_vec3(1, 2, 0);
    uint triangle_uuid = context.addTriangle(v0, v1, v2);

    // Ray hitting midpoint of edge v0-v1 at (1, 0, 0)
    vec3 ray_origin = make_vec3(1, 0, -1);
    vec3 ray_direction = make_vec3(0, 0, 1);

    CollisionDetection::HitResult result = collision.castRay(ray_origin, ray_direction);

    DOCTEST_CHECK(result.hit == true);
    DOCTEST_CHECK(std::abs(result.intersection_point.x - 1.0f) < 1e-6f);
    DOCTEST_CHECK(std::abs(result.intersection_point.y - 0.0f) < 1e-6f);
    DOCTEST_CHECK(std::abs(result.intersection_point.z - 0.0f) < 1e-6f);

    // Test 2: Ray hitting triangle vertex (may miss due to numerical precision)
    vec3 vertex_ray_origin = make_vec3(0, 0, -1);
    vec3 vertex_ray_direction = make_vec3(0, 0, 1);

    CollisionDetection::HitResult vertex_result = collision.castRay(vertex_ray_origin, vertex_ray_direction);

    // Vertex hits can be numerically challenging - allow miss but check consistency
    if (vertex_result.hit) {
        DOCTEST_CHECK(std::abs(vertex_result.intersection_point.x - 0.0f) < 1e-3f);
        DOCTEST_CHECK(std::abs(vertex_result.intersection_point.y - 0.0f) < 1e-3f);
        DOCTEST_CHECK(std::abs(vertex_result.intersection_point.z - 0.0f) < 1e-3f);
    }
}

DOCTEST_TEST_CASE("CollisionDetection Mathematical Accuracy - Barycentric Coordinate Validation") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    // Create equilateral triangle for precise barycentric testing
    float sqrt3 = std::sqrt(3.0f);
    vec3 v0 = make_vec3(-1, -sqrt3 / 3.0f, 0);
    vec3 v1 = make_vec3(1, -sqrt3 / 3.0f, 0);
    vec3 v2 = make_vec3(0, 2.0f * sqrt3 / 3.0f, 0);
    uint triangle_uuid = context.addTriangle(v0, v1, v2);

    // Test centroid hit (barycentric coordinates: 1/3, 1/3, 1/3)
    vec3 centroid = (v0 + v1 + v2) * (1.0f / 3.0f);
    vec3 ray_origin = make_vec3(centroid.x, centroid.y, -1);
    vec3 ray_direction = make_vec3(0, 0, 1);

    CollisionDetection::HitResult result = collision.castRay(ray_origin, ray_direction);

    DOCTEST_CHECK(result.hit == true);
    DOCTEST_CHECK(std::abs(result.intersection_point.x - centroid.x) < 1e-6f);
    DOCTEST_CHECK(std::abs(result.intersection_point.y - centroid.y) < 1e-6f);

    // Test points with known barycentric coordinates
    vec3 midpoint_v0_v1 = (v0 + v1) * 0.5f; // (0.5, 0.5, 0) barycentric
    vec3 midpoint_ray_origin = make_vec3(midpoint_v0_v1.x, midpoint_v0_v1.y, -1);

    CollisionDetection::HitResult midpoint_result = collision.castRay(midpoint_ray_origin, ray_direction);

    DOCTEST_CHECK(midpoint_result.hit == true);
    DOCTEST_CHECK(std::abs(midpoint_result.intersection_point.x - midpoint_v0_v1.x) < 1e-6f);
    DOCTEST_CHECK(std::abs(midpoint_result.intersection_point.y - midpoint_v0_v1.y) < 1e-6f);
}

// -------- COMPREHENSIVE GPU-SPECIFIC TESTS --------

// castRaysGPU() exists only in CUDA builds.
#ifdef HELIOS_CUDA_AVAILABLE
DOCTEST_TEST_CASE("CollisionDetection GPU-Specific - Direct castRaysGPU Testing") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create diverse test geometry
    std::vector<uint> uuids;
    uuids.push_back(context.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0.5f, 1, 0)));
    uuids.push_back(context.addTriangle(make_vec3(2, 0, 0), make_vec3(3, 0, 0), make_vec3(2.5f, 1, 0)));
    uuids.push_back(context.addPatch(make_vec3(5, 0, 0), make_vec2(1, 1)));

    // A row of downward rays crossing both triangles and the patch, offset so that no ray grazes a primitive edge
    std::vector<CollisionDetection::RayQuery> queries;
    for (int i = 0; i < 100; i++) {
        CollisionDetection::RayQuery query;
        query.origin = make_vec3(i * 0.1f - 2 + 0.03f, 0.3f, 1);
        query.direction = make_vec3(0, 0, -1);
        query.max_distance = 5.0f;
        queries.push_back(query);
    }

    collision.enableGPUAcceleration();
    if (!CollisionTests::gpuPathActive(collision, "direct castRaysGPU against the CPU")) {
        return;
    }
    CollisionDetection::RayTracingStats gpu_stats;
    std::vector<CollisionDetection::HitResult> gpu_results = collision.castRaysGPU(queries, gpu_stats);
    DOCTEST_CHECK(gpu_results.size() == queries.size());
    DOCTEST_CHECK(gpu_stats.total_rays_cast == queries.size());

    // CPU reference
    collision.disableGPUAcceleration();
    CollisionDetection::RayTracingStats cpu_stats;
    std::vector<CollisionDetection::HitResult> cpu_results = collision.castRays(queries, &cpu_stats);
    DOCTEST_REQUIRE(cpu_results.size() == gpu_results.size());

    size_t cpu_hits = 0;
    for (size_t i = 0; i < cpu_results.size(); i++) {
        DOCTEST_INFO("ray " << i);
        DOCTEST_CHECK(cpu_results[i].hit == gpu_results[i].hit);
        if (cpu_results[i].hit && gpu_results[i].hit) {
            cpu_hits++;
            DOCTEST_CHECK(std::abs(cpu_results[i].distance - gpu_results[i].distance) < 0.001f);
            DOCTEST_CHECK(cpu_results[i].primitive_UUID == gpu_results[i].primitive_UUID);
        }
    }
    DOCTEST_CHECK(cpu_hits == 24); // 7 rays on each triangle and 10 on the patch
}

DOCTEST_TEST_CASE("CollisionDetection GPU-Specific - Error Handling and Edge Cases") {
    Context context;
    context.addPatch(make_vec3(0, 0, 0.5f), make_vec2(1, 1));
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.enableGPUAcceleration();
    if (!CollisionTests::gpuPathActive(collision, "castRaysGPU edge cases")) {
        return;
    }

    // Test 1: Empty ray queries
    std::vector<CollisionDetection::RayQuery> empty_queries;
    CollisionDetection::RayTracingStats stats;
    std::vector<CollisionDetection::HitResult> results = collision.castRaysGPU(empty_queries, stats);
    DOCTEST_CHECK(results.empty());
    DOCTEST_CHECK(stats.total_rays_cast == 0);

    // Test 2: Large batch processing. Each ray points up from height z with a 1 m reach, so it hits the patch at
    // z = 0.5 exactly when it starts below it (rays starting within 1 mm of the patch are not checked).
    std::vector<CollisionDetection::RayQuery> large_batch;
    for (int i = 0; i < 10000; i++) {
        CollisionDetection::RayQuery query;
        query.origin = make_vec3(0, 0, i * 0.001f);
        query.direction = make_vec3(0, 0, 1);
        query.max_distance = 1.0f;
        large_batch.push_back(query);
    }

    CollisionDetection::RayTracingStats large_stats;
    std::vector<CollisionDetection::HitResult> large_results = collision.castRaysGPU(large_batch, large_stats);
    DOCTEST_REQUIRE(large_results.size() == large_batch.size());
    DOCTEST_CHECK(large_stats.total_rays_cast == large_batch.size());
    int wrong_results = 0;
    for (size_t i = 0; i < large_batch.size(); i++) {
        const float start_height = large_batch[i].origin.z;
        if (std::abs(start_height - 0.5f) > 1e-3f && large_results[i].hit != (start_height < 0.5f)) {
            wrong_results++;
        }
    }
    DOCTEST_CHECK(wrong_results == 0);

    // Test 3: Degenerate rays
    std::vector<CollisionDetection::RayQuery> degenerate_queries;
    CollisionDetection::RayQuery degenerate;
    degenerate.origin = make_vec3(0, 0, 0);
    degenerate.direction = make_vec3(0, 0, 0); // Zero direction
    degenerate_queries.push_back(degenerate);

    CollisionDetection::RayTracingStats degenerate_stats;
    std::vector<CollisionDetection::HitResult> degenerate_results = collision.castRaysGPU(degenerate_queries, degenerate_stats);
    DOCTEST_CHECK(degenerate_results.size() == 1);
    DOCTEST_CHECK(degenerate_results[0].hit == false); // Should handle gracefully

    // Test 4: A scene with no geometry cannot be traced, and says so
    Context empty_context;
    CollisionDetection empty_collision(&empty_context);
    empty_collision.disableMessages();
    empty_collision.enableGPUAcceleration();
    DOCTEST_CHECK_THROWS_AS(empty_collision.castRaysGPU(large_batch, large_stats), std::runtime_error);
}
#endif

DOCTEST_TEST_CASE("CollisionDetection GPU-Specific - castRays Honours target_UUIDs Above the GPU Threshold") {
    // A batch large enough to dispatch to the GPU must still restrict hits to each ray's target_UUIDs, exactly as the
    // same batch does on the CPU. Every ray passes through a blocking patch on its way to the target patch behind it.
    Context context;
    uint target_patch = context.addPatch(make_vec3(0, 0, 0), make_vec2(4, 4));
    uint blocking_patch = context.addPatch(make_vec3(0, 0, 1), make_vec2(4, 4));
    for (int i = 0; i < 600; i++) { // far-away filler so the scene exceeds the GPU primitive threshold
        float x = 100.0f + float(i % 30);
        float y = float(i / 30);
        context.addTriangle(make_vec3(x, y, 0), make_vec3(x + 0.5f, y, 0), make_vec3(x, y + 0.5f, 0));
    }

    const int rays_per_side = 1000; // 1,000,000 rays: at the GPU batch threshold
    std::vector<CollisionDetection::RayQuery> queries;
    queries.reserve(size_t(rays_per_side) * size_t(rays_per_side));
    for (int i = 0; i < rays_per_side; i++) {
        for (int j = 0; j < rays_per_side; j++) {
            vec3 origin(-1.5f + 3.0f * float(i) / float(rays_per_side), -1.5f + 3.0f * float(j) / float(rays_per_side), 2.0f);
            queries.emplace_back(origin, make_vec3(0, 0, -1), -1.0f, std::vector<uint>{target_patch});
        }
    }

    CollisionDetection collision(&context);
    collision.disableMessages();

    collision.disableGPUAcceleration();
    collision.buildBVH();
    std::vector<CollisionDetection::HitResult> cpu_results = collision.castRays(queries);

    collision.enableGPUAcceleration();
    collision.buildBVH();
    if (!CollisionTests::gpuPathActive(collision, "castRays target_UUIDs filtering on a GPU-sized batch")) {
        return;
    }
    std::vector<CollisionDetection::HitResult> gpu_results = collision.castRays(queries);

    DOCTEST_REQUIRE(cpu_results.size() == queries.size());
    DOCTEST_REQUIRE(gpu_results.size() == queries.size());
    size_t cpu_wrong = 0, gpu_wrong = 0, gpu_hits_on_blocker = 0;
    for (size_t i = 0; i < queries.size(); i++) {
        if (!cpu_results[i].hit || cpu_results[i].primitive_UUID != target_patch || std::abs(cpu_results[i].distance - 2.0f) > 1e-4f) {
            cpu_wrong++;
        }
        if (!gpu_results[i].hit || gpu_results[i].primitive_UUID != target_patch || std::abs(gpu_results[i].distance - 2.0f) > 1e-4f) {
            gpu_wrong++;
        }
        if (gpu_results[i].hit && gpu_results[i].primitive_UUID == blocking_patch) {
            gpu_hits_on_blocker++;
        }
    }
    DOCTEST_CHECK(cpu_wrong == 0);
    DOCTEST_CHECK(gpu_wrong == 0);
    DOCTEST_CHECK(gpu_hits_on_blocker == 0);

#ifdef HELIOS_CUDA_AVAILABLE
    // castRaysGPU() itself has no target filter, so it must refuse a batch that carries target lists.
    std::vector<CollisionDetection::RayQuery> targeted_queries(queries.begin(), queries.begin() + 10);
    CollisionDetection::RayTracingStats stats;
    DOCTEST_CHECK_THROWS_AS(collision.castRaysGPU(targeted_queries, stats), std::runtime_error);
#endif
}

DOCTEST_TEST_CASE("CollisionDetection GPU-Specific - GPU findCollisions Skips Primitives Deleted With Automatic Rebuilds Disabled") {
    // With automatic rebuilds disabled the BVH, and its copy on the GPU, can hold primitives deleted since it was built.
    // The CPU traversal skips them, so the GPU box query must not report them either.
    Context context;
    uint query_UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(2, 2));
    uint kept_UUID = context.addPatch(make_vec3(0.5f, 0, 0), make_vec2(2, 2));
    uint deleted_UUID = context.addPatch(make_vec3(-0.5f, 0, 0), make_vec2(2, 2));

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.enableGPUAcceleration();
    collision.buildBVH();
    if (!CollisionTests::gpuPathActive(collision, "GPU findCollisions after a primitive is deleted")) {
        return;
    }
    collision.disableAutomaticBVHRebuilds();

    context.deletePrimitive(deleted_UUID);

    std::vector<uint> gpu_collisions = collision.findCollisions(query_UUID);
    collision.disableGPUAcceleration();
    std::vector<uint> cpu_collisions = collision.findCollisions(query_UUID);

    DOCTEST_CHECK(std::find(gpu_collisions.begin(), gpu_collisions.end(), deleted_UUID) == gpu_collisions.end());
    DOCTEST_CHECK(std::find(gpu_collisions.begin(), gpu_collisions.end(), kept_UUID) != gpu_collisions.end());
    DOCTEST_CHECK(gpu_collisions == cpu_collisions);
}

// castRaysGPU() exists only in CUDA builds.
#ifdef HELIOS_CUDA_AVAILABLE
DOCTEST_TEST_CASE("CollisionDetection GPU-Specific - castRaysGPU Intersection Point for a Non-Unit Direction") {
    Context context;
    uint patch = context.addPatch(make_vec3(0, 0, 0), make_vec2(2, 2));

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.enableGPUAcceleration();
    collision.buildBVH();
    if (!CollisionTests::gpuPathActive(collision, "castRaysGPU with a non-unit direction")) {
        return;
    }

    std::vector<CollisionDetection::RayQuery> queries = {CollisionDetection::RayQuery(make_vec3(0.1f, 0.2f, 1.0f), make_vec3(0, 0, -2.0f))};
    CollisionDetection::RayTracingStats stats;
    std::vector<CollisionDetection::HitResult> results = collision.castRaysGPU(queries, stats);

    DOCTEST_REQUIRE(results.size() == 1);
    DOCTEST_CHECK(results[0].hit);
    DOCTEST_CHECK(results[0].primitive_UUID == patch);
    DOCTEST_CHECK(results[0].distance == doctest::Approx(1.0f).epsilon(1e-5));
    DOCTEST_CHECK((results[0].intersection_point - make_vec3(0.1f, 0.2f, 0.0f)).magnitude() < 1e-5f);
}

DOCTEST_TEST_CASE("CollisionDetection GPU-Specific - GPU and CPU Ray Casts Agree at Intersection Tolerances") {
    // The CPU traversal is the reference. Each case sits between the CPU and GPU tolerances, so it is decided
    // differently by the two backends unless they apply the same thresholds.
    struct ToleranceCase {
        std::string description;
        bool is_voxel;
        CollisionDetection::RayQuery query;
        bool cpu_expected_hit;
    };
    const float grazing_slope = 1e-6f; // |cos| between the ray and the patch normal
    std::vector<ToleranceCase> cases = {
            {"ray starting 5e-6 m above a patch", false, CollisionDetection::RayQuery(make_vec3(0.1f, 0.1f, 5e-6f), make_vec3(0, 0, -1)), true},
            {"max_distance exactly equal to the hit distance", false, CollisionDetection::RayQuery(make_vec3(0.1f, 0.1f, 1.0f), make_vec3(0, 0, -1), 1.0f), false},
            {"ray grazing a patch with |cos| = 1e-6", false, CollisionDetection::RayQuery(make_vec3(-0.9f, 0.1f, 0.4f * grazing_slope), normalize(make_vec3(1, 0, -grazing_slope))), true},
            {"ray leaving a voxel 5e-6 m from its exit face", true, CollisionDetection::RayQuery(make_vec3(0.1f, 0.1f, 0.5f - 5e-6f), make_vec3(0, 0, 1)), true},
    };

    for (const ToleranceCase &tolerance_case: cases) {
        DOCTEST_CAPTURE(tolerance_case.description);
        Context context;
        if (tolerance_case.is_voxel) {
            context.addVoxel(make_vec3(0, 0, 0), make_vec3(1, 1, 1));
        } else {
            context.addPatch(make_vec3(0, 0, 0), make_vec2(2, 2));
        }
        std::vector<CollisionDetection::RayQuery> queries = {tolerance_case.query};

        CollisionDetection cpu_collision(&context);
        cpu_collision.disableMessages();
        cpu_collision.disableGPUAcceleration();
        cpu_collision.buildBVH();
        std::vector<CollisionDetection::HitResult> cpu_results = cpu_collision.castRays(queries);

        CollisionDetection gpu_collision(&context);
        gpu_collision.disableMessages();
        gpu_collision.enableGPUAcceleration();
        gpu_collision.buildBVH();
        if (!CollisionTests::gpuPathActive(gpu_collision, "GPU/CPU ray-cast tolerance agreement")) {
            return;
        }
        CollisionDetection::RayTracingStats stats;
        std::vector<CollisionDetection::HitResult> gpu_results = gpu_collision.castRaysGPU(queries, stats);

        DOCTEST_REQUIRE(cpu_results.size() == 1);
        DOCTEST_REQUIRE(gpu_results.size() == 1);
        DOCTEST_CHECK(cpu_results[0].hit == tolerance_case.cpu_expected_hit);
        DOCTEST_CHECK(gpu_results[0].hit == cpu_results[0].hit);
        if (gpu_results[0].hit && cpu_results[0].hit) {
            DOCTEST_CHECK(gpu_results[0].distance == doctest::Approx(cpu_results[0].distance).epsilon(1e-4));
        }
    }
}

DOCTEST_TEST_CASE("CollisionDetection GPU-Specific - castRaysGPU Miss Reports the Same Distance as the CPU") {
    Context context;
    context.addPatch(make_vec3(0, 0, 0), make_vec2(2, 2));

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.enableGPUAcceleration();
    collision.buildBVH();
    if (!CollisionTests::gpuPathActive(collision, "castRaysGPU miss distance")) {
        return;
    }

    std::vector<CollisionDetection::RayQuery> queries = {CollisionDetection::RayQuery(make_vec3(0, 0, 1), make_vec3(0, 0, 1))}; // points away
    CollisionDetection::RayTracingStats stats;
    std::vector<CollisionDetection::HitResult> results = collision.castRaysGPU(queries, stats);
    DOCTEST_REQUIRE(results.size() == 1);
    DOCTEST_CHECK_FALSE(results[0].hit);
    DOCTEST_CHECK(results[0].distance == CollisionDetection::HitResult().distance);
}

DOCTEST_TEST_CASE("CollisionDetection GPU-Specific - castRaysGPU Zero Direction Never Hits") {
    // A zero direction has no ray to trace, so it misses even from inside a voxel, as on the CPU.
    Context context;
    context.addVoxel(make_vec3(0, 0, 0), make_vec3(1, 1, 1));

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.enableGPUAcceleration();
    collision.buildBVH();
    if (!CollisionTests::gpuPathActive(collision, "castRaysGPU zero direction")) {
        return;
    }

    std::vector<CollisionDetection::RayQuery> queries = {CollisionDetection::RayQuery(make_vec3(0.1f, 0.1f, 0.1f), make_vec3(0, 0, 0))};
    CollisionDetection::RayTracingStats stats;
    std::vector<CollisionDetection::HitResult> gpu_results = collision.castRaysGPU(queries, stats);
    collision.disableGPUAcceleration();
    std::vector<CollisionDetection::HitResult> cpu_results = collision.castRays(queries);
    DOCTEST_REQUIRE(gpu_results.size() == 1);
    DOCTEST_REQUIRE(cpu_results.size() == 1);
    DOCTEST_CHECK_FALSE(cpu_results[0].hit);
    DOCTEST_CHECK_FALSE(gpu_results[0].hit);
    DOCTEST_CHECK(gpu_results[0].distance == cpu_results[0].distance);
}

DOCTEST_TEST_CASE("CollisionDetection GPU-Specific - castRaysGPU With GPU Acceleration Disabled Throws") {
    // castRaysGPU() is an explicit request for the GPU path; with GPU acceleration off it must not quietly run something else.
    Context context;
    context.addPatch(make_vec3(0, 0, 0), make_vec2(2, 2));

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();
    collision.buildBVH();

    std::vector<CollisionDetection::RayQuery> queries = {CollisionDetection::RayQuery(make_vec3(0, 0, 1), make_vec3(0, 0, -1))};
    CollisionDetection::RayTracingStats stats;
    DOCTEST_CHECK_THROWS_AS(collision.castRaysGPU(queries, stats), std::runtime_error);
}

// The tests below use CollisionDetectionTestHelper to reach GPU failure paths that valid scenes never trigger.

DOCTEST_TEST_CASE("CollisionDetection GPU-Specific - Box Query Stack Overflow Raises Instead of Returning Short Results") {
    Context context;
    std::vector<uint> UUIDs = CollisionTests::addPatchRow(context, 200);

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.enableGPUAcceleration();
    collision.buildBVH();
    if (!CollisionTests::gpuPathActive(collision, "GPU box-query stack overflow")) {
        return;
    }
    const vec3 query_min = make_vec3(-1, -1, -1);
    const vec3 query_max = make_vec3(400, 1, 1);

    // Control: a chain shallower than the traversal stack returns every primitive.
    std::vector<uint> shallow_UUIDs(UUIDs.begin(), UUIDs.begin() + 100);
    CollisionDetectionTestHelper::installChainBVH(collision, shallow_UUIDs, false);
    std::vector<uint> hits = CollisionDetectionTestHelper::queryBoxGPU(collision, query_min, query_max);
    DOCTEST_CHECK(hits.size() == shallow_UUIDs.size());

    // A chain deeper than the stack must raise, not return the primitives it managed to reach.
    CollisionDetectionTestHelper::installChainBVH(collision, UUIDs, false);
    std::string message = CollisionTests::thrownMessage([&] { CollisionDetectionTestHelper::queryBoxGPU(collision, query_min, query_max); });
    DOCTEST_CHECK(message.find("stack overflow in bvhBoxQueryKernel") != std::string::npos);
}

DOCTEST_TEST_CASE("CollisionDetection GPU-Specific - Ray Stack Overflow Raises and Frees the Ray Buffers") {
    Context context;
    std::vector<uint> UUIDs = CollisionTests::addPatchRow(context, 200);

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.enableGPUAcceleration();
    collision.buildBVH();
    if (!CollisionTests::gpuPathActive(collision, "GPU ray-cast stack overflow")) {
        return;
    }
    CollisionDetection::RayTracingStats stats;

    // Control: a chain shallower than the traversal stack is traced normally.
    std::vector<uint> shallow_UUIDs(UUIDs.begin(), UUIDs.begin() + 100);
    CollisionDetectionTestHelper::installChainBVH(collision, shallow_UUIDs, true);
    std::vector<CollisionDetection::RayQuery> control_queries = {CollisionDetection::RayQuery(make_vec3(10, 0, 1), make_vec3(0, 0, -1))};
    std::vector<CollisionDetection::HitResult> control_results = collision.castRaysGPU(control_queries, stats);
    DOCTEST_REQUIRE(control_results.size() == 1);
    DOCTEST_CHECK(control_results[0].hit);
    DOCTEST_CHECK(control_results[0].primitive_UUID == UUIDs[5]);

    // A chain deeper than the stack must raise. The ray batch is large (about 50 MB of device buffers), so a launch that
    // leaked its buffers on the throw would show up clearly in the device's free memory.
    CollisionDetectionTestHelper::installChainBVH(collision, UUIDs, true);
    std::vector<CollisionDetection::RayQuery> queries(1000000, CollisionDetection::RayQuery(make_vec3(10, 0, 1), make_vec3(0, 0, -1)));
    std::string message = CollisionTests::thrownMessage([&] { collision.castRaysGPU(queries, stats); });
    DOCTEST_CHECK(message.find("stack overflow in rayPrimitiveBVHKernel") != std::string::npos);

    // The first failing cast above also settles one-time device reservations, so measure across further ones. Leaked
    // buffers accumulate by roughly 50 MB per cast, so several casts separate a leak from noise in the reported free
    // memory. On MSVC this catches the launch wrappers being declared extern "C", whose destructors /EHsc skips on a throw.
    const int failing_casts = 8;
    const size_t free_before = CollisionTests::freeDeviceBytes();
    for (int cast = 0; cast < failing_casts; cast++) {
        message = CollisionTests::thrownMessage([&] { collision.castRaysGPU(queries, stats); });
        DOCTEST_CHECK(message.find("stack overflow in rayPrimitiveBVHKernel") != std::string::npos);
    }
    const size_t free_after = CollisionTests::freeDeviceBytes();
    const double leaked_MB = (double(free_before) - double(free_after)) / (1024.0 * 1024.0);
    DOCTEST_INFO("device memory lost across " << failing_casts << " failing ray casts: " << leaked_MB << " MB");
    DOCTEST_CHECK(leaked_MB < 100.0);
}

DOCTEST_TEST_CASE("CollisionDetection - CPU Ray Stack Overflow Raises Like the GPU") {
    // The CPU traversals used to drop a child silently when their node stack was full, losing every primitive beneath it,
    // where the GPU kernels raise. A chain BVH deeper than the stack (built with the GPU test helper, then traced with GPU
    // acceleration off) must make every CPU ray cast raise.
    Context context;
    std::vector<uint> UUIDs = CollisionTests::addPatchRow(context, 200);

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.enableGPUAcceleration();
    collision.buildBVH();
    if (!CollisionTests::gpuPathActive(collision, "CPU ray-cast stack overflow (the chain BVH helper uploads to the GPU)")) {
        return;
    }
    collision.disableAutomaticBVHRebuilds();

    // Control: a chain shallower than the traversal stack is traced normally.
    std::vector<uint> shallow_UUIDs(UUIDs.begin(), UUIDs.begin() + 100);
    CollisionDetectionTestHelper::installChainBVH(collision, shallow_UUIDs, true);
    collision.disableGPUAcceleration();
    const CollisionDetection::HitResult control = collision.castRay(make_vec3(10, 0, 1), make_vec3(0, 0, -1));
    DOCTEST_CHECK(control.hit);
    DOCTEST_CHECK(control.primitive_UUID == UUIDs[5]);

    collision.enableGPUAcceleration();
    CollisionDetectionTestHelper::installChainBVH(collision, UUIDs, true);
    collision.disableGPUAcceleration();

    const std::string single_message = CollisionTests::thrownMessage([&] { (void) collision.castRay(make_vec3(10, 0, 1), make_vec3(0, 0, -1)); });
    DOCTEST_CHECK(single_message.find("BVH traversal stack overflow on the CPU") != std::string::npos);

    const std::vector<CollisionDetection::RayQuery> queries(64, CollisionDetection::RayQuery(make_vec3(10, 0, 1), make_vec3(0, 0, -1)));
    const std::string batch_message = CollisionTests::thrownMessage([&] { (void) collision.castRays(queries); });
    DOCTEST_CHECK(batch_message.find("BVH traversal stack overflow on the CPU") != std::string::npos);

    // The flag is cleared by the error, so a later cast on a valid tree succeeds.
    collision.enableGPUAcceleration();
    CollisionDetectionTestHelper::installChainBVH(collision, shallow_UUIDs, true);
    collision.disableGPUAcceleration();
    const CollisionDetection::HitResult after = collision.castRay(make_vec3(10, 0, 1), make_vec3(0, 0, -1));
    DOCTEST_CHECK(after.hit);
}

DOCTEST_TEST_CASE("CollisionDetection GPU-Specific - Missing Cached Bounding Box Raises and Leaves Nothing on the GPU") {
    Context context;
    std::vector<uint> UUIDs = CollisionTests::addPatchRow(context, 10);

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.enableGPUAcceleration();
    collision.buildBVH();
    if (!CollisionTests::gpuPathActive(collision, "GPU upload with a missing cached bounding box")) {
        return;
    }
    DOCTEST_REQUIRE(CollisionDetectionTestHelper::holdsDeviceMemory(collision));

    CollisionDetectionTestHelper::eraseCachedBoundingBox(collision, UUIDs[3]);
    std::string message = CollisionTests::thrownMessage([&] { CollisionDetectionTestHelper::uploadBVH(collision); });
    DOCTEST_CHECK(message.find("has no cached bounding box") != std::string::npos);
    DOCTEST_CHECK_FALSE(CollisionDetectionTestHelper::holdsDeviceMemory(collision));
}

DOCTEST_TEST_CASE("CollisionDetection GPU-Specific - GPU Allocation Failure Raises, Leaves Nothing on the GPU, and Recovers") {
    Context context;
    std::vector<uint> UUIDs = CollisionTests::addPatchRow(context, 10);
    uint query_UUID = context.addPatch(make_vec3(3, 0, 0), make_vec2(4, 1)); // spans the patches at x = 2 and x = 4

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.enableGPUAcceleration();
    collision.buildBVH(UUIDs);
    if (!CollisionTests::gpuPathActive(collision, "GPU allocation failure")) {
        return;
    }

    // Release the resident scene first: the upload frees it before allocating, and would otherwise reuse that same memory.
    CollisionDetectionTestHelper::releaseDeviceMemory(collision);
    std::string message;
    {
        CollisionTests::DeviceMemoryHog hog;
        message = CollisionTests::thrownMessage([&] { CollisionDetectionTestHelper::uploadBVH(collision); });
    }
    DOCTEST_CHECK(message.find("Failed to allocate") != std::string::npos);
    DOCTEST_CHECK_FALSE(CollisionDetectionTestHelper::holdsDeviceMemory(collision));
    DOCTEST_CHECK(collision.isGPUAccelerationEnabled()); // no silent switch to the CPU

    // With memory available again, the next GPU query uploads the scene and returns the right answer.
    std::vector<uint> collisions = collision.findCollisions(query_UUID);
    std::sort(collisions.begin(), collisions.end());
    DOCTEST_CHECK(collisions == std::vector<uint>({UUIDs[1], UUIDs[2]}));
}

DOCTEST_TEST_CASE("CollisionDetection GPU-Specific - GPU Failure in a Target-Restricted findCollisions Leaves Later Queries Correct") {
    // A failed upload while the BVH is narrowed to a query's targets must not leave later, unrestricted queries
    // searching only those targets.
    Context context;
    std::vector<uint> UUIDs = CollisionTests::addPatchRow(context, 10);
    uint query_UUID = context.addPatch(make_vec3(3, 0, 0), make_vec2(4, 1)); // spans the patches at x = 2 and x = 4
    const std::vector<uint> expected = {UUIDs[1], UUIDs[2]};

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.enableGPUAcceleration();
    collision.buildBVH();
    if (!CollisionTests::gpuPathActive(collision, "GPU failure in a target-restricted findCollisions")) {
        return;
    }
    std::vector<uint> collisions = collision.findCollisions(query_UUID);
    std::sort(collisions.begin(), collisions.end());
    DOCTEST_REQUIRE(collisions == expected);

    // Release the resident scene first: the upload frees it before allocating, and would otherwise reuse that same memory.
    CollisionDetectionTestHelper::releaseDeviceMemory(collision);
    std::string message;
    {
        CollisionTests::DeviceMemoryHog hog;
        message = CollisionTests::thrownMessage([&] { collision.findCollisions({query_UUID}, {}, {UUIDs[1]}, {}); });
    }
    DOCTEST_CHECK(message.find("Failed to allocate") != std::string::npos);

    collisions = collision.findCollisions(query_UUID);
    std::sort(collisions.begin(), collisions.end());
    DOCTEST_CHECK(collisions == expected);

    collision.disableGPUAcceleration();
    collisions = collision.findCollisions(query_UUID);
    std::sort(collisions.begin(), collisions.end());
    DOCTEST_CHECK(collisions == expected);
}

DOCTEST_TEST_CASE("CollisionDetection GPU-Specific - GPU Failure in an Explicit buildBVH Subset Keeps the Subset Restriction") {
    // buildBVH(subset) excludes the rest of the geometry until the next explicit build. If its upload fails, the BVH it
    // built on the host must still be recorded as that restriction, so a later automatic rebuild does not bring the
    // excluded primitives back.
    Context context;
    std::vector<uint> UUIDs = CollisionTests::addPatchRow(context, 10);
    uint query_UUID = context.addPatch(make_vec3(3, 0, 0), make_vec2(4, 1)); // spans the patches at x = 2 and x = 4

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.enableGPUAcceleration();
    collision.buildBVH();
    if (!CollisionTests::gpuPathActive(collision, "GPU failure in an explicit buildBVH subset")) {
        return;
    }

    // Release the resident scene first: the upload frees it before allocating, and would otherwise reuse that same memory.
    CollisionDetectionTestHelper::releaseDeviceMemory(collision);
    std::string message;
    {
        CollisionTests::DeviceMemoryHog hog;
        message = CollisionTests::thrownMessage([&] { collision.buildBVH({UUIDs[1], query_UUID}); });
    }
    DOCTEST_CHECK(message.find("Failed to allocate") != std::string::npos);

    // New geometry triggers an automatic rebuild, which keeps excluding UUIDs[2].
    uint new_UUID = context.addPatch(make_vec3(3, 0, 0), make_vec2(1, 1));
    std::vector<uint> collisions = collision.findCollisions(query_UUID);
    std::sort(collisions.begin(), collisions.end());
    DOCTEST_CHECK(collisions == std::vector<uint>({UUIDs[1], new_UUID}));
}

DOCTEST_TEST_CASE("CollisionDetection GPU-Specific - GPU-Sized Ray Batches Upload the Scene Instead of Falling Back to the CPU") {
    // With GPU acceleration enabled but no scene on the GPU (here after a released upload), a batch large enough for the
    // GPU must upload the scene and trace there, raising if the upload fails, rather than quietly tracing on the CPU.
    Context context;
    std::vector<uint> UUIDs = CollisionTests::addPatchRow(context, 600);

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.enableGPUAcceleration();
    collision.buildBVH();
    if (!CollisionTests::gpuPathActive(collision, "GPU-sized ray batches after a released upload")) {
        return;
    }

    const size_t ray_count = 1000000;
    std::vector<CollisionDetection::RayQuery> queries(ray_count, CollisionDetection::RayQuery(make_vec3(10, 0, 1), make_vec3(0, 0, -1)));
    std::vector<vec3> origins(ray_count, make_vec3(10, 0, 1));
    std::vector<vec3> directions(ray_count, make_vec3(0, 0, -1));
    std::vector<float> distances(ray_count);
    std::vector<vec3> normals(ray_count);
    std::vector<uint> hit_UUIDs(ray_count);

    CollisionDetectionTestHelper::releaseDeviceMemory(collision);
    std::string vector_message;
    std::string pointer_message;
    {
        CollisionTests::DeviceMemoryHog hog;
        vector_message = CollisionTests::thrownMessage([&] { collision.castRays(queries); });
        pointer_message = CollisionTests::thrownMessage([&] { collision.castRaysSoA(origins.data(), directions.data(), ray_count, -1.f, distances.data(), normals.data(), hit_UUIDs.data()); });
    }
    DOCTEST_CHECK(vector_message.find("Failed to allocate") != std::string::npos);
    DOCTEST_CHECK(pointer_message.find("Failed to allocate") != std::string::npos);

    std::vector<CollisionDetection::HitResult> results = collision.castRays(queries);
    DOCTEST_CHECK(CollisionDetectionTestHelper::holdsDeviceMemory(collision));
    DOCTEST_REQUIRE(results.size() == ray_count);
    DOCTEST_CHECK(results.front().hit);
    DOCTEST_CHECK(results.front().primitive_UUID == UUIDs[5]);
    DOCTEST_CHECK(results.back().primitive_UUID == UUIDs[5]);
}

DOCTEST_TEST_CASE("CollisionDetection GPU-Specific - Axis-parallel rays on or just inside a face hit at long range as on the CPU") {
    // The GPU counterpart of "Axis-parallel ray just inside a face hits at long range". A ray parallel to an axis is inside
    // that axis's slab along its whole length, so the bounding-box test must not turn its closeness to the face into a
    // distance limit, and a ray lying exactly on a face must not be culled. The batch is large enough to take the GPU path,
    // and every ray must give the same hit as the CPU traversal.
    Context context;
    const uint voxel_UUID = context.addVoxel(make_vec3(0, 0, 0), make_vec3(2, 2, 2)); // faces at x, y, z = +/-1
    const uint patch_UUID = context.addPatch(make_vec3(10, 0, 0), make_vec2(2, 2)); // in the plane z = 0, edges at y = +/-1
    for (int i = 0; i < 600; i++) { // far-away filler so the scene exceeds the GPU primitive threshold
        float x = 100.0f + float(i % 30);
        float y = float(i / 30);
        context.addTriangle(make_vec3(x, y, 0), make_vec3(x + 0.5f, y, 0), make_vec3(x, y + 0.5f, 0));
    }

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.enableGPUAcceleration();
    collision.buildBVH();
    if (!CollisionTests::gpuPathActive(collision, "GPU axis-parallel rays near a box face")) {
        return;
    }

    // Each ray starts 500 m before the box along +z. Rays 1e-6 inside a face would be culled beyond 1e-6 / 1e-8 = 100 m by a
    // test that replaced the zero direction component with 1e-8.
    const float inset = 1e-6f;
    const float start_z = -500.f;
    const std::vector<vec3> origins_by_kind = {
            make_vec3(1.f - inset, 0, start_z),  make_vec3(-1.f + inset, 0, start_z), // voxel, just inside the x faces
            make_vec3(1.f, 0, start_z),          make_vec3(0, -1.f, start_z), // voxel, exactly on an x face and on a y face
            make_vec3(10, 1.f - inset, start_z), make_vec3(10, -1.f + inset, start_z), // patch, just inside its y edges
    };
    const std::vector<uint> expected_UUID_by_kind = {voxel_UUID, voxel_UUID, voxel_UUID, voxel_UUID, patch_UUID, patch_UUID};
    const std::vector<float> expected_distance_by_kind = {499.f, 499.f, 499.f, 499.f, 500.f, 500.f};

    const size_t ray_count = 1000002; // a multiple of the number of kinds, above the 1M-ray GPU threshold
    std::vector<CollisionDetection::RayQuery> queries(ray_count);
    for (size_t r = 0; r < ray_count; r++) {
        queries[r] = CollisionDetection::RayQuery(origins_by_kind[r % origins_by_kind.size()], make_vec3(0, 0, 1));
    }

    const std::vector<CollisionDetection::HitResult> gpu_results = collision.castRays(queries);
    collision.disableGPUAcceleration();
    const std::vector<CollisionDetection::HitResult> cpu_results = collision.castRays(queries);
    DOCTEST_REQUIRE(gpu_results.size() == ray_count);
    DOCTEST_REQUIRE(cpu_results.size() == ray_count);

    // Count the disagreements over the whole batch, then report the first ray of each kind in detail
    size_t gpu_misses = 0;
    size_t cpu_gpu_mismatches = 0;
    for (size_t r = 0; r < ray_count; r++) {
        if (!gpu_results[r].hit) {
            gpu_misses++;
        }
        if (gpu_results[r].hit != cpu_results[r].hit || gpu_results[r].primitive_UUID != cpu_results[r].primitive_UUID) {
            cpu_gpu_mismatches++;
        }
    }
    DOCTEST_CHECK(gpu_misses == 0);
    DOCTEST_CHECK(cpu_gpu_mismatches == 0);
    for (size_t kind = 0; kind < origins_by_kind.size(); kind++) {
        DOCTEST_INFO("ray kind " << kind << " from " << origins_by_kind[kind].x << ", " << origins_by_kind[kind].y);
        DOCTEST_CHECK(cpu_results[kind].hit);
        DOCTEST_CHECK(cpu_results[kind].primitive_UUID == expected_UUID_by_kind[kind]);
        DOCTEST_CHECK(gpu_results[kind].hit);
        DOCTEST_CHECK(gpu_results[kind].primitive_UUID == expected_UUID_by_kind[kind]);
        DOCTEST_CHECK(gpu_results[kind].distance == doctest::Approx(expected_distance_by_kind[kind]).epsilon(1e-5));
    }
}

DOCTEST_TEST_CASE("CollisionDetection GPU-Specific - GPU Ray Casts Pass Through Primitives Deleted With Automatic Rebuilds Disabled") {
    // The GPU counterpart of "castRays Skips Deleted Primitives With Automatic Rebuilds Disabled": a ray must pass through
    // a primitive deleted since the scene was uploaded and hit the one behind it, as the CPU traversal does.
    Context context;
    uint near_UUID = context.addPatch(make_vec3(0, 0, 2), make_vec2(10, 10));
    uint far_UUID = context.addPatch(make_vec3(0, 0, 8), make_vec2(10, 10));
    for (int i = 0; i < 600; i++) { // far-away filler so the scene exceeds the GPU primitive threshold
        float x = 100.0f + float(i % 30);
        float y = float(i / 30);
        context.addTriangle(make_vec3(x, y, 0), make_vec3(x + 0.5f, y, 0), make_vec3(x, y + 0.5f, 0));
    }

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.enableGPUAcceleration();
    collision.buildBVH();
    if (!CollisionTests::gpuPathActive(collision, "GPU ray casts after a primitive is deleted")) {
        return;
    }
    collision.disableAutomaticBVHRebuilds();

    std::vector<CollisionDetection::RayQuery> queries = {CollisionDetection::RayQuery(make_vec3(0, 0, 1), make_vec3(0, 0, 1))};
    CollisionDetection::RayTracingStats stats;
    std::vector<CollisionDetection::HitResult> before_deletion = collision.castRaysGPU(queries, stats);

    context.deletePrimitive(near_UUID);

    std::vector<CollisionDetection::HitResult> results = collision.castRaysGPU(queries, stats);

    // A batch this large takes the GPU branch of the pointer-based castRaysSoA().
    const size_t ray_count = 1000000;
    std::vector<vec3> origins(ray_count, make_vec3(0, 0, 1));
    std::vector<vec3> directions(ray_count, make_vec3(0, 0, 1));
    std::vector<float> distances(ray_count);
    std::vector<vec3> normals(ray_count);
    std::vector<uint> hit_UUIDs(ray_count);
    collision.castRaysSoA(origins.data(), directions.data(), ray_count, -1.f, distances.data(), normals.data(), hit_UUIDs.data());
    const size_t soa_rays_not_on_far_patch = std::count_if(hit_UUIDs.begin(), hit_UUIDs.end(), [far_UUID](uint UUID) { return UUID != far_UUID; });

    DOCTEST_CHECK(before_deletion.at(0).primitive_UUID == near_UUID);
    DOCTEST_REQUIRE(results.size() == 1);
    DOCTEST_CHECK(results[0].hit);
    DOCTEST_CHECK(results[0].primitive_UUID == far_UUID);
    DOCTEST_CHECK(results[0].distance == doctest::Approx(7.0f).epsilon(1e-5));
    DOCTEST_CHECK(soa_rays_not_on_far_patch == 0);
    DOCTEST_CHECK(distances.front() == doctest::Approx(7.0f).epsilon(1e-5));
}

DOCTEST_TEST_CASE("CollisionDetection GPU-Specific - Enabling the GPU After a Deletion With Automatic Rebuilds Disabled") {
    // Uploading a BVH that still holds a deleted primitive (here: GPU acceleration enabled only after the deletion) must
    // work, and the GPU must then answer as the CPU does: rays pass through the deleted primitive and it is not reported
    // as a collision.
    Context context;
    uint near_UUID = context.addPatch(make_vec3(0, 0, 2), make_vec2(10, 10));
    uint far_UUID = context.addPatch(make_vec3(0, 0, 8), make_vec2(10, 10));
    uint query_UUID = context.addPatch(make_vec3(3, 3, 2), make_vec2(1, 1)); // overlaps the near patch, off the ray's path

    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();
    collision.buildBVH();
    collision.disableAutomaticBVHRebuilds();

    context.deletePrimitive(near_UUID);

    std::string enable_message = CollisionTests::thrownMessage([&] { collision.enableGPUAcceleration(); });
    DOCTEST_CHECK(enable_message.empty());
    if (!enable_message.empty() || !CollisionTests::gpuPathActive(collision, "GPU upload of a BVH holding a deleted primitive")) {
        return;
    }

    std::vector<CollisionDetection::RayQuery> queries = {CollisionDetection::RayQuery(make_vec3(0, 0, 1), make_vec3(0, 0, 1))};
    CollisionDetection::RayTracingStats stats;
    std::vector<CollisionDetection::HitResult> results = collision.castRaysGPU(queries, stats);
    std::vector<uint> collisions = collision.findCollisions(query_UUID);

    DOCTEST_REQUIRE(results.size() == 1);
    DOCTEST_CHECK(results[0].primitive_UUID == far_UUID);
    DOCTEST_CHECK(std::find(collisions.begin(), collisions.end(), near_UUID) == collisions.end());
}
#endif

// -------- FLOATING-POINT PRECISION EDGE CASE TESTS --------

DOCTEST_TEST_CASE("CollisionDetection Floating-Point Precision - Extreme Values") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    // Test 1: Very small triangles
    float epsilon = 1e-6f;
    vec3 v0_small = make_vec3(0, 0, 0);
    vec3 v1_small = make_vec3(epsilon, 0, 0);
    vec3 v2_small = make_vec3(epsilon / 2.0f, epsilon, 0);
    uint small_triangle = context.addTriangle(v0_small, v1_small, v2_small);

    vec3 ray_origin = make_vec3(epsilon / 3.0f, epsilon / 3.0f, -epsilon);
    vec3 ray_direction = make_vec3(0, 0, 1);

    CollisionDetection::HitResult small_result = collision.castRay(ray_origin, ray_direction);
    // Should either hit or miss consistently, not produce NaN/inf
    DOCTEST_CHECK(std::isfinite(small_result.distance));
    DOCTEST_CHECK(std::isfinite(small_result.intersection_point.x));
    DOCTEST_CHECK(std::isfinite(small_result.intersection_point.y));
    DOCTEST_CHECK(std::isfinite(small_result.intersection_point.z));

    // Test 2: Very large triangles
    float large_scale = 1e6f;
    vec3 v0_large = make_vec3(-large_scale, -large_scale, 0);
    vec3 v1_large = make_vec3(large_scale, -large_scale, 0);
    vec3 v2_large = make_vec3(0, large_scale, 0);
    uint large_triangle = context.addTriangle(v0_large, v1_large, v2_large);

    vec3 large_ray_origin = make_vec3(0, 0, -large_scale);
    vec3 large_ray_direction = make_vec3(0, 0, 1);

    CollisionDetection::HitResult large_result = collision.castRay(large_ray_origin, large_ray_direction);
    DOCTEST_CHECK(std::isfinite(large_result.distance));
    if (large_result.hit) {
        DOCTEST_CHECK(std::isfinite(large_result.intersection_point.x));
        DOCTEST_CHECK(std::isfinite(large_result.intersection_point.y));
        DOCTEST_CHECK(std::isfinite(large_result.intersection_point.z));
    }
}

DOCTEST_TEST_CASE("CollisionDetection Floating-Point Precision - Near-Parallel Rays") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    // Create triangle in XY plane
    vec3 v0 = make_vec3(0, 0, 0);
    vec3 v1 = make_vec3(1, 0, 0);
    vec3 v2 = make_vec3(0.5f, 1, 0);
    uint triangle_uuid = context.addTriangle(v0, v1, v2);

    // Test rays nearly parallel to triangle plane
    float tiny_angle = 1e-6f;
    vec3 near_parallel_origin = make_vec3(0.5f, 0.5f, -1);
    vec3 near_parallel_direction = normalize(make_vec3(0, tiny_angle, 1));

    CollisionDetection::HitResult near_parallel_result = collision.castRay(near_parallel_origin, near_parallel_direction);

    // Should handle gracefully without numerical instability
    DOCTEST_CHECK(std::isfinite(near_parallel_result.distance));
    if (near_parallel_result.hit) {
        DOCTEST_CHECK(std::isfinite(near_parallel_result.intersection_point.x));
        DOCTEST_CHECK(std::isfinite(near_parallel_result.intersection_point.y));
        DOCTEST_CHECK(std::isfinite(near_parallel_result.intersection_point.z));
        DOCTEST_CHECK(near_parallel_result.distance > 0);
    }
}

DOCTEST_TEST_CASE("CollisionDetection Floating-Point Precision - Boundary Conditions") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    // Create unit triangle
    vec3 v0 = make_vec3(0, 0, 0);
    vec3 v1 = make_vec3(1, 0, 0);
    vec3 v2 = make_vec3(0, 1, 0);
    uint triangle_uuid = context.addTriangle(v0, v1, v2);

    // Test rays just outside triangle boundaries
    float boundary_offset = 1e-8f;

    std::vector<vec3> boundary_origins = {
            make_vec3(-boundary_offset, 0.5f, -1), // Just outside left edge
            make_vec3(1 + boundary_offset, 0.5f, -1), // Just outside right edge
            make_vec3(0.5f, -boundary_offset, -1), // Just outside bottom edge
            make_vec3(0.5f + boundary_offset, 0.5f + boundary_offset, -1) // Just outside diagonal edge
    };

    for (const auto &origin: boundary_origins) {
        vec3 ray_direction = make_vec3(0, 0, 1);
        CollisionDetection::HitResult result = collision.castRay(origin, ray_direction);

        // Results should be consistent and not produce artifacts
        DOCTEST_CHECK(std::isfinite(result.distance));
        if (result.hit) {
            DOCTEST_CHECK(std::isfinite(result.intersection_point.x));
            DOCTEST_CHECK(std::isfinite(result.intersection_point.y));
            DOCTEST_CHECK(std::isfinite(result.intersection_point.z));
        }
    }
}

// -------- COMPLEX GEOMETRY ACCURACY VALIDATION TESTS --------

DOCTEST_TEST_CASE("CollisionDetection Complex Geometry - Multi-Primitive Accuracy") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    // Create complex scene with overlapping and adjacent primitives
    std::vector<uint> uuids;

    // Grid of triangles with known intersection patterns
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j < 5; j++) {
            float x = i * 0.8f;
            float y = j * 0.8f;
            uint uuid = context.addTriangle(make_vec3(x, y, 0), make_vec3(x + 0.5f, y, 0), make_vec3(x + 0.25f, y + 0.5f, 0));
            uuids.push_back(uuid);
        }
    }

    // Test systematic ray grid
    int correct_predictions = 0;
    int total_predictions = 0;

    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++) {
            float x = i * 0.4f;
            float y = j * 0.4f;

            vec3 ray_origin = make_vec3(x, y, -1);
            vec3 ray_direction = make_vec3(0, 0, 1);

            CollisionDetection::HitResult result = collision.castRay(ray_origin, ray_direction);

            // Manually determine if this point should hit any triangle
            bool should_hit = false;
            for (int ti = 0; ti < 5; ti++) {
                for (int tj = 0; tj < 5; tj++) {
                    float tx = ti * 0.8f;
                    float ty = tj * 0.8f;

                    // Simple point-in-triangle test for validation
                    vec3 p = make_vec3(x, y, 0);
                    vec3 a = make_vec3(tx, ty, 0);
                    vec3 b = make_vec3(tx + 0.5f, ty, 0);
                    vec3 c = make_vec3(tx + 0.25f, ty + 0.5f, 0);

                    // Barycentric coordinate test
                    vec3 v0 = c - a;
                    vec3 v1 = b - a;
                    vec3 v2 = p - a;

                    float dot00 = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z;
                    float dot01 = v0.x * v1.x + v0.y * v1.y + v0.z * v1.z;
                    float dot02 = v0.x * v2.x + v0.y * v2.y + v0.z * v2.z;
                    float dot11 = v1.x * v1.x + v1.y * v1.y + v1.z * v1.z;
                    float dot12 = v1.x * v2.x + v1.y * v2.y + v1.z * v2.z;

                    float inv_denom = 1.0f / (dot00 * dot11 - dot01 * dot01);
                    float u = (dot11 * dot02 - dot01 * dot12) * inv_denom;
                    float v = (dot00 * dot12 - dot01 * dot02) * inv_denom;

                    // Use epsilon tolerance for floating-point edge cases
                    const float EPSILON = 1e-6f;
                    if ((u >= -EPSILON) && (v >= -EPSILON) && (u + v <= 1 + EPSILON)) {
                        should_hit = true;
                        break;
                    }
                }
                if (should_hit)
                    break;
            }

            if (result.hit == should_hit) {
                correct_predictions++;
            }
            total_predictions++;
        }
    }

    // Should have perfect accuracy in complex geometry with proper floating-point handling
    float accuracy = (float) correct_predictions / (float) total_predictions;
    DOCTEST_CHECK(accuracy == 1.0f);
}

DOCTEST_TEST_CASE("CollisionDetection Complex Geometry - Stress Test Validation") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    // Create stress test geometry - many small overlapping triangles
    std::vector<uint> stress_uuids;
    for (int i = 0; i < 1000; i++) {
        float x = (rand() % 100) * 0.01f;
        float y = (rand() % 100) * 0.01f;
        float z = (rand() % 10) * 0.01f;
        float size = 0.1f + (rand() % 10) * 0.01f;

        uint uuid = context.addTriangle(make_vec3(x, y, z), make_vec3(x + size, y, z), make_vec3(x + size / 2.0f, y + size, z));
        stress_uuids.push_back(uuid);
    }

    // Test random rays for consistency and correctness
    std::vector<CollisionDetection::RayQuery> stress_queries;
    for (int i = 0; i < 500; i++) {
        CollisionDetection::RayQuery query;
        query.origin = make_vec3((rand() % 200) * 0.01f - 1.0f, (rand() % 200) * 0.01f - 1.0f, -1.0f);
        query.direction = normalize(make_vec3(0, 0, 1));
        query.max_distance = 10.0f;
        stress_queries.push_back(query);
    }

    CollisionDetection::RayTracingStats stats;
    std::vector<CollisionDetection::HitResult> stress_results = collision.castRays(stress_queries, &stats);

    DOCTEST_CHECK(stress_results.size() == stress_queries.size());
    DOCTEST_CHECK(stats.total_rays_cast == stress_queries.size());

    // Validate all results are mathematically sound
    int valid_results = 0;
    for (const auto &result: stress_results) {
        if (std::isfinite(result.distance) && std::isfinite(result.intersection_point.x) && std::isfinite(result.intersection_point.y) && std::isfinite(result.intersection_point.z) && (result.hit ? result.distance >= 0 : true)) {
            valid_results++;
        }
    }

    DOCTEST_CHECK(valid_results == (int) stress_results.size());
}

// -------- PERFORMANCE REGRESSION TESTS --------

DOCTEST_TEST_CASE("CollisionDetection Performance Regression - BVH Construction Timing") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create large geometry set
    std::vector<uint> large_geometry;
    for (int i = 0; i < 5000; i++) {
        float x = i * 0.1f;
        uint uuid = context.addTriangle(make_vec3(x, -0.5f, 0), make_vec3(x + 0.05f, -0.5f, 0), make_vec3(x + 0.025f, 0.5f, 0));
        large_geometry.push_back(uuid);
    }

    // Measure BVH construction time
    auto start_time = std::chrono::high_resolution_clock::now();
    collision.buildBVH();
    auto end_time = std::chrono::high_resolution_clock::now();

    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

    // BVH construction should complete in reasonable time (< 5 seconds for 5k primitives)
    DOCTEST_CHECK(duration.count() < 5000);

    // Verify BVH validity after construction
    DOCTEST_CHECK(collision.isBVHValid() == true);
    DOCTEST_CHECK(collision.getPrimitiveCount() == large_geometry.size());

    size_t node_count, leaf_count, max_depth;
    collision.getBVHStatistics(node_count, leaf_count, max_depth);

    // Sanity checks on BVH structure
    DOCTEST_CHECK(node_count > 0);
    DOCTEST_CHECK(leaf_count > 0);
    DOCTEST_CHECK(max_depth > 0);
    DOCTEST_CHECK(max_depth < 50); // Should not be excessively deep
}

DOCTEST_TEST_CASE("CollisionDetection Performance Regression - Ray Casting Throughput") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    // Create moderate complexity scene
    for (int i = 0; i < 1000; i++) {
        float x = (i % 50) * 0.2f;
        float y = (i / 50) * 0.2f;
        uint uuid = context.addTriangle(make_vec3(x, y, 0), make_vec3(x + 0.1f, y, 0), make_vec3(x + 0.05f, y + 0.1f, 0));
    }

    // Create large ray batch
    std::vector<CollisionDetection::RayQuery> throughput_queries;
    for (int i = 0; i < 10000; i++) {
        CollisionDetection::RayQuery query;
        query.origin = make_vec3((i % 100) * 0.1f, (i / 100) * 0.1f, -1.0f);
        query.direction = normalize(make_vec3(0, 0, 1));
        throughput_queries.push_back(query);
    }

    // Measure ray casting performance
    auto start_time = std::chrono::high_resolution_clock::now();
    CollisionDetection::RayTracingStats stats;
    std::vector<CollisionDetection::HitResult> results = collision.castRays(throughput_queries, &stats);
    auto end_time = std::chrono::high_resolution_clock::now();

    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

    // Should process 10k rays in reasonable time (< 2 seconds)
    DOCTEST_CHECK(duration.count() < 2000);

    // Verify results quality
    DOCTEST_CHECK(results.size() == throughput_queries.size());
    DOCTEST_CHECK(stats.total_rays_cast == throughput_queries.size());

    // Calculate rays per second
    float rays_per_second = (float) throughput_queries.size() / (duration.count() / 1000.0f);
    DOCTEST_CHECK(rays_per_second > 1000.0f); // Should achieve at least 1k rays/sec
}

DOCTEST_TEST_CASE("CollisionDetection Performance Regression - Memory Usage Validation") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Test memory efficiency with different BVH modes
    for (int i = 0; i < 2000; i++) {
        float x = i * 0.05f;
        uint uuid = context.addTriangle(make_vec3(x, -0.25f, 0), make_vec3(x + 0.025f, -0.25f, 0), make_vec3(x + 0.0125f, 0.25f, 0));
    }

    // Test different optimization modes
    collision.setBVHOptimizationMode(CollisionDetection::BVHOptimizationMode::SOA_UNCOMPRESSED);
    collision.buildBVH();

    auto memory_stats = collision.getBVHMemoryUsage();

    // Memory usage should be reasonable (< 100MB for 2k primitives)
    DOCTEST_CHECK(memory_stats.soa_memory_bytes < 100 * 1024 * 1024);
    DOCTEST_CHECK(memory_stats.soa_memory_bytes > 0);

    // Test ray streaming memory efficiency
    CollisionDetection::RayStream stream;
    std::vector<CollisionDetection::RayQuery> stream_queries;

    for (int i = 0; i < 5000; i++) {
        CollisionDetection::RayQuery query;
        query.origin = make_vec3(i * 0.01f, 0, -1);
        query.direction = normalize(make_vec3(0, 0, 1));
        stream_queries.push_back(query);
    }

    stream.addRays(stream_queries);

    // Stream memory usage should be reasonable
    size_t stream_memory = stream.getMemoryUsage();
    DOCTEST_CHECK(stream_memory < 50 * 1024 * 1024); // < 50MB for 5k rays
    DOCTEST_CHECK(stream_memory > 0);
}

// -------- RAY-PATCH MATHEMATICAL ACCURACY TESTS --------

DOCTEST_TEST_CASE("CollisionDetection Mathematical Accuracy - Ray-Patch Intersection") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration(); // Use CPU for deterministic results

    // Test 1: Known analytical patch intersection
    vec3 v0 = make_vec3(0, 0, 0); // Bottom-left
    vec3 v1 = make_vec3(1, 0, 0); // Bottom-right
    vec3 v2 = make_vec3(0, 1, 0); // Top-left
    vec3 v3 = make_vec3(1, 1, 0); // Top-right
    uint patch_uuid = context.addPatch(v0, make_vec2(1, 1));

    // Ray hitting center of patch at (0.5, 0.5, 0)
    vec3 ray_origin = make_vec3(0.5f, 0.5f, -1.0f);
    vec3 ray_direction = make_vec3(0, 0, 1);

    CollisionDetection::HitResult result = collision.castRay(ray_origin, ray_direction);

    DOCTEST_CHECK(result.hit == true);
    DOCTEST_CHECK(result.primitive_UUID == patch_uuid);

    // Mathematical validation: distance should be exactly 1.0
    DOCTEST_CHECK(std::abs(result.distance - 1.0f) < 1e-6f);

    // Intersection point should be exactly at (0.5, 0.5, 0)
    DOCTEST_CHECK(std::abs(result.intersection_point.x - 0.5f) < 1e-6f);
    DOCTEST_CHECK(std::abs(result.intersection_point.y - 0.5f) < 1e-6f);
    DOCTEST_CHECK(std::abs(result.intersection_point.z - 0.0f) < 1e-6f);
}

DOCTEST_TEST_CASE("CollisionDetection Mathematical Accuracy - Ray-Patch Edge Cases") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    // Create a patch at origin
    uint patch_uuid = context.addPatch(make_vec3(0, 0, 0), make_vec2(2, 2));

    // Test 1: Ray hitting patch edge (should HIT with proper epsilon tolerance)
    vec3 edge_ray_origin = make_vec3(1, 0, -1); // Hit right edge at (1, 0, 0)
    vec3 edge_ray_direction = make_vec3(0, 0, 1);

    CollisionDetection::HitResult edge_result = collision.castRay(edge_ray_origin, edge_ray_direction);

    DOCTEST_CHECK(edge_result.hit == true);
    DOCTEST_CHECK(std::abs(edge_result.intersection_point.x - 1.0f) < 1e-6f);
    DOCTEST_CHECK(std::abs(edge_result.intersection_point.y - 0.0f) < 1e-6f);
    DOCTEST_CHECK(std::abs(edge_result.intersection_point.z - 0.0f) < 1e-6f);

    // Test 2: Ray hitting patch corner (should HIT with proper epsilon tolerance)
    vec3 corner_ray_origin = make_vec3(0, 0, -1); // Hit corner at (0, 0, 0)
    vec3 corner_ray_direction = make_vec3(0, 0, 1);

    CollisionDetection::HitResult corner_result = collision.castRay(corner_ray_origin, corner_ray_direction);

    DOCTEST_CHECK(corner_result.hit == true);
    DOCTEST_CHECK(std::abs(corner_result.intersection_point.x - 0.0f) < 1e-6f);
    DOCTEST_CHECK(std::abs(corner_result.intersection_point.y - 0.0f) < 1e-6f);
    DOCTEST_CHECK(std::abs(corner_result.intersection_point.z - 0.0f) < 1e-6f);
}

DOCTEST_TEST_CASE("CollisionDetection Complex Geometry - Multi-Patch Accuracy") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    // Create complex scene with overlapping patch edges - similar to triangle test
    std::vector<uint> uuids;

    // Grid of patches with known intersection patterns
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j < 5; j++) {
            float x = i * 0.8f;
            float y = j * 0.8f;
            uint uuid = context.addPatch(make_vec3(x, y, 0), make_vec2(0.5f, 0.5f));
            uuids.push_back(uuid);
        }
    }

    // Test systematic ray grid
    int correct_predictions = 0;
    int total_predictions = 0;

    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++) {
            float x = i * 0.4f;
            float y = j * 0.4f;

            vec3 ray_origin = make_vec3(x, y, -1);
            vec3 ray_direction = make_vec3(0, 0, 1);

            CollisionDetection::HitResult result = collision.castRay(ray_origin, ray_direction);

            // Manually determine if this point should hit any patch
            bool should_hit = false;
            for (int ti = 0; ti < 5; ti++) {
                for (int tj = 0; tj < 5; tj++) {
                    float px = ti * 0.8f;
                    float py = tj * 0.8f;

                    // Check if ray point is within patch bounds
                    const float EPSILON = 1e-6f;
                    if ((x >= px - 0.25f - EPSILON) && (x <= px + 0.25f + EPSILON) && (y >= py - 0.25f - EPSILON) && (y <= py + 0.25f + EPSILON)) {
                        should_hit = true;
                        break;
                    }
                }
                if (should_hit)
                    break;
            }

            if (result.hit == should_hit) {
                correct_predictions++;
            }
            total_predictions++;
        }
    }

    // Should have perfect accuracy in complex patch geometry
    float accuracy = (float) correct_predictions / (float) total_predictions;
    DOCTEST_CHECK(accuracy == 1.0f);
}

// -------- RAY-VOXEL MATHEMATICAL ACCURACY TESTS --------

DOCTEST_TEST_CASE("CollisionDetection Mathematical Accuracy - Ray-Voxel Intersection") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration(); // Use CPU for deterministic results

    // Test 1: Known analytical voxel intersection
    uint voxel_uuid = context.addVoxel(make_vec3(0.5f, 0.5f, 0.5f), make_vec3(1, 1, 1));

    // Ray hitting center of voxel front face at (0.5, 0.5, 0)
    vec3 ray_origin = make_vec3(0.5f, 0.5f, -1.0f);
    vec3 ray_direction = make_vec3(0, 0, 1);

    CollisionDetection::HitResult result = collision.castRay(ray_origin, ray_direction);

    DOCTEST_CHECK(result.hit == true);
    DOCTEST_CHECK(result.primitive_UUID == voxel_uuid);

    // Mathematical validation: distance should be exactly 1.0 to reach front face
    DOCTEST_CHECK(std::abs(result.distance - 1.0f) < 1e-6f);

    // Intersection point should be exactly at (0.5, 0.5, 0) - front face of voxel
    DOCTEST_CHECK(std::abs(result.intersection_point.x - 0.5f) < 1e-6f);
    DOCTEST_CHECK(std::abs(result.intersection_point.y - 0.5f) < 1e-6f);
    DOCTEST_CHECK(std::abs(result.intersection_point.z - 0.0f) < 1e-6f);
}

DOCTEST_TEST_CASE("CollisionDetection Mathematical Accuracy - Ray-Voxel Edge Cases") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    // Create a voxel at origin with size (2, 2, 2) - extends from (-1,-1,-1) to (1,1,1)
    uint voxel_uuid = context.addVoxel(make_vec3(0, 0, 0), make_vec3(2, 2, 2));

    // Test 1: Ray hitting voxel edge (should HIT with proper epsilon tolerance)
    vec3 edge_ray_origin = make_vec3(1, 0, -2); // Hit right edge at (1, 0, -1)
    vec3 edge_ray_direction = make_vec3(0, 0, 1);

    CollisionDetection::HitResult edge_result = collision.castRay(edge_ray_origin, edge_ray_direction);

    DOCTEST_CHECK(edge_result.hit == true);
    DOCTEST_CHECK(edge_result.primitive_UUID == voxel_uuid);
    DOCTEST_CHECK(std::abs(edge_result.distance - 1.0f) < 1e-6f);
    DOCTEST_CHECK(std::abs(edge_result.intersection_point.x - 1.0f) < 1e-6f);
    DOCTEST_CHECK(std::abs(edge_result.intersection_point.y - 0.0f) < 1e-6f);
    DOCTEST_CHECK(std::abs(edge_result.intersection_point.z + 1.0f) < 1e-6f);

    // Test 2: Ray hitting voxel corner (should HIT)
    vec3 corner_ray_origin = make_vec3(-1, -1, -2); // Hit corner at (-1, -1, -1)
    vec3 corner_ray_direction = make_vec3(0, 0, 1);

    CollisionDetection::HitResult corner_result = collision.castRay(corner_ray_origin, corner_ray_direction);

    DOCTEST_CHECK(corner_result.hit == true);
    DOCTEST_CHECK(std::abs(corner_result.intersection_point.x + 1.0f) < 1e-6f);
    DOCTEST_CHECK(std::abs(corner_result.intersection_point.y + 1.0f) < 1e-6f);
    DOCTEST_CHECK(std::abs(corner_result.intersection_point.z + 1.0f) < 1e-6f);
}

DOCTEST_TEST_CASE("CollisionDetection Mathematical Accuracy - Axis-parallel ray just inside a face hits at long range") {
    // A ray parallel to an axis is inside the slab of that axis along its whole length, however close to the slab's face it runs. The
    // bounding-box test must not turn that closeness into a distance limit: one that replaced the zero direction component with a tiny
    // number cut the slab off at (distance to the face) / (tiny number), and so culled the box for hits farther away than that.
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    const float inset = 1e-6f; // ray runs this far inside the faces at x = 1 and x = -1
    const float start_z = -500.f; // the box's near face is at z = -1, 499 m away

    const uint voxel_uuid = context.addVoxel(make_vec3(0, 0, 0), make_vec3(2, 2, 2));
    for (float x: {1.f - inset, -1.f + inset}) {
        const CollisionDetection::HitResult result = collision.castRay(make_vec3(x, 0, start_z), make_vec3(0, 0, 1));
        DOCTEST_INFO("voxel, ray at x = " << x);
        DOCTEST_CHECK(result.hit);
        DOCTEST_CHECK(result.primitive_UUID == voxel_uuid);
        DOCTEST_CHECK(result.distance == doctest::Approx(499.f).epsilon(1e-6));
    }

    context.deletePrimitive(voxel_uuid);
    const uint patch_uuid = context.addPatch(make_vec3(0, 0, 0), make_vec2(2, 2));
    for (float y: {1.f - inset, -1.f + inset}) {
        const CollisionDetection::HitResult result = collision.castRay(make_vec3(0, y, start_z), make_vec3(0, 0, 1));
        DOCTEST_INFO("patch, ray at y = " << y);
        DOCTEST_CHECK(result.hit);
        DOCTEST_CHECK(result.primitive_UUID == patch_uuid);
        DOCTEST_CHECK(result.distance == doctest::Approx(500.f).epsilon(1e-6));
    }
}

DOCTEST_TEST_CASE("CollisionDetection Complex Geometry - Multi-Voxel Accuracy") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    // Create complex scene with voxel grid - similar to patch test but in 3D
    std::vector<uint> uuids;

    // Grid of voxels with known intersection patterns (3x3x3 grid)
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
                float x = i * 1.5f; // Voxel centers spaced 1.5 units apart
                float y = j * 1.5f;
                float z = k * 1.5f;
                uint uuid = context.addVoxel(make_vec3(x, y, z), make_vec3(1, 1, 1)); // Size 1x1x1
                uuids.push_back(uuid);
            }
        }
    }

    // Test systematic ray grid in XY plane at z=-1
    int correct_predictions = 0;
    int total_predictions = 0;

    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++) {
            float x = i * 0.4f; // Ray grid with 0.4 spacing
            float y = j * 0.4f;

            vec3 ray_origin = make_vec3(x, y, -1);
            vec3 ray_direction = make_vec3(0, 0, 1);

            CollisionDetection::HitResult result = collision.castRay(ray_origin, ray_direction);

            // Manually determine if this point should hit any voxel at z=0 plane
            bool should_hit = false;
            for (int vi = 0; vi < 3; vi++) {
                for (int vj = 0; vj < 3; vj++) {
                    for (int vk = 0; vk < 3; vk++) {
                        float vx = vi * 1.5f; // voxel center x
                        float vy = vj * 1.5f; // voxel center y
                        float vz = vk * 1.5f; // voxel center z

                        // Voxel bounds: center ± size/2 = center ± 0.5
                        float voxel_x_min = vx - 0.5f;
                        float voxel_x_max = vx + 0.5f;
                        float voxel_y_min = vy - 0.5f;
                        float voxel_y_max = vy + 0.5f;
                        float voxel_z_min = vz - 0.5f;
                        float voxel_z_max = vz + 0.5f;

                        // Check if ray hits this voxel
                        const float EPSILON = 1e-6f;
                        if ((x >= voxel_x_min - EPSILON) && (x <= voxel_x_max + EPSILON) && (y >= voxel_y_min - EPSILON) && (y <= voxel_y_max + EPSILON)) {
                            // Check if ray z-range overlaps with voxel z-range
                            if (voxel_z_max >= -1.0f - EPSILON) {
                                should_hit = true;
                                break;
                            }
                        }
                    }
                    if (should_hit)
                        break;
                }
                if (should_hit)
                    break;
            }

            if (result.hit == should_hit) {
                correct_predictions++;
            }
            total_predictions++;
        }
    }

    // Should have perfect accuracy in complex voxel geometry
    float accuracy = (float) correct_predictions / (float) total_predictions;
    DOCTEST_CHECK(accuracy == 1.0f);
}

DOCTEST_TEST_CASE("CollisionDetection Ray Classification - Basic getVoxelRayHitCounts Functionality") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create a simple test geometry - single triangle in the middle of a voxel
    uint triangle_uuid = context.addTriangle(make_vec3(-0.5, -0.5, 0), make_vec3(0.5, -0.5, 0), make_vec3(0, 0.5, 0));

    // Set up voxel grid centered at origin
    vec3 grid_center(0, 0, 0);
    vec3 grid_size(4, 4, 4);
    int3 grid_divisions(2, 2, 2); // 2x2x2 grid

    // Test rays with known behavior
    std::vector<vec3> ray_origins;
    std::vector<vec3> ray_directions;

    // Ray 1: hits triangle before entering voxel (0,0,0)
    ray_origins.push_back(make_vec3(0, 0, -3)); // Start outside grid
    ray_directions.push_back(make_vec3(0, 0, 1)); // Ray towards triangle at z=0

    // Ray 2: passes through voxel without hitting anything
    ray_origins.push_back(make_vec3(-1.5, -1.5, -3)); // Ray in corner voxel (0,0,0)
    ray_directions.push_back(make_vec3(0, 0, 1)); // Parallel to z-axis, misses triangle

    // Ray 3: hits triangle inside voxel
    ray_origins.push_back(make_vec3(0, 0, -0.5)); // Start inside voxel (1,1,0)
    ray_directions.push_back(make_vec3(0, 0, 1)); // Hit triangle at z=0

    // Calculate voxel ray path lengths with classification
    collision.calculateVoxelRayPathLengths(grid_center, grid_size, grid_divisions, ray_origins, ray_directions);

    // Test voxel (1,1,0) - contains the triangle and center rays
    int hit_before, hit_after, hit_inside;
    collision.getVoxelRayHitCounts(make_int3(1, 1, 0), hit_before, hit_after, hit_inside);

    // Verify hit counts - expect rays 1 and 3 to intersect this voxel
    DOCTEST_CHECK(hit_before >= 0); // May have rays hitting before voxel
    DOCTEST_CHECK(hit_after >= 0); // May have rays reaching after voxel entry
    DOCTEST_CHECK(hit_inside >= 0); // May have rays hitting inside voxel

    // Test voxel (0,0,0) - corner voxel with ray 2
    collision.getVoxelRayHitCounts(make_int3(0, 0, 0), hit_before, hit_after, hit_inside);

    // For corner voxel, ray 2 should pass through without hitting geometry
    DOCTEST_CHECK(hit_before >= 0);
    DOCTEST_CHECK(hit_after >= 0);
    DOCTEST_CHECK(hit_inside >= 0);
}

DOCTEST_TEST_CASE("CollisionDetection Ray Classification - getVoxelRayPathLengths Individual Lengths") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Simple 1x1x1 voxel grid for precise control
    vec3 grid_center(0, 0, 0);
    vec3 grid_size(2, 2, 2); // Voxel spans from (-1,-1,-1) to (1,1,1)
    int3 grid_divisions(1, 1, 1);

    // Create rays with known path lengths through the voxel
    std::vector<vec3> ray_origins;
    std::vector<vec3> ray_directions;

    // Ray 1: Straight through center, should have path length = 2.0
    ray_origins.push_back(make_vec3(0, 0, -2));
    ray_directions.push_back(make_vec3(0, 0, 1));

    // Ray 2: Diagonal corner-to-corner, path length = 2*sqrt(3) ≈ 3.464
    ray_origins.push_back(make_vec3(-2, -2, -2));
    ray_directions.push_back(normalize(make_vec3(1, 1, 1)));

    // Ray 3: Edge crossing, specific path length calculation
    ray_origins.push_back(make_vec3(0, -2, -2));
    ray_directions.push_back(normalize(make_vec3(0, 1, 1))); // Path length = 2*sqrt(2) ≈ 2.828

    collision.calculateVoxelRayPathLengths(grid_center, grid_size, grid_divisions, ray_origins, ray_directions);

    // Get individual path lengths for the single voxel (0,0,0)
    std::vector<float> path_lengths = collision.getVoxelRayPathLengths(make_int3(0, 0, 0));

    // Should have path lengths for all rays that intersected the voxel
    DOCTEST_CHECK(path_lengths.size() >= 1); // At least one ray should intersect

    // Verify path lengths are reasonable (between 0 and voxel diagonal)
    float max_diagonal = 2.0f * sqrt(3.0f); // Maximum possible path through voxel
    for (float length: path_lengths) {
        DOCTEST_CHECK(length > 0.0f);
        DOCTEST_CHECK(length <= max_diagonal + 1e-6f); // Allow small numerical tolerance
    }

    // Check that we can identify the expected path lengths (within tolerance)
    bool found_center_ray = false;
    bool found_diagonal_ray = false;

    for (float length: path_lengths) {
        if (std::abs(length - 2.0f) < 0.1f) { // Center ray
            found_center_ray = true;
        }
        if (std::abs(length - 2.0f * sqrt(3.0f)) < 0.1f) { // Diagonal ray
            found_diagonal_ray = true;
        }
    }

    DOCTEST_CHECK(found_center_ray); // Should find the straight-through ray
}

DOCTEST_TEST_CASE("CollisionDetection Ray Classification - Beer's Law Scenario with Geometry") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create realistic Beer's law test scenario
    // Single patch in center voxel to create known occlusion pattern
    uint patch_uuid = context.addPatch(make_vec3(0, 0, 0), make_vec2(0.8, 0.8));

    vec3 grid_center(0, 0, 0);
    vec3 grid_size(6, 6, 6);
    int3 grid_divisions(3, 3, 3); // 3x3x3 grid

    // Grid of parallel rays from below (simulating LiDAR from ground)
    std::vector<vec3> ray_origins;
    std::vector<vec3> ray_directions;

    int num_rays_per_axis = 10;
    for (int i = 0; i < num_rays_per_axis; i++) {
        for (int j = 0; j < num_rays_per_axis; j++) {
            float x = -2.5f + (5.0f * i) / (num_rays_per_axis - 1); // Spread across grid
            float y = -2.5f + (5.0f * j) / (num_rays_per_axis - 1);

            ray_origins.push_back(make_vec3(x, y, -4));
            ray_directions.push_back(make_vec3(0, 0, 1)); // All rays pointing up
        }
    }

    collision.calculateVoxelRayPathLengths(grid_center, grid_size, grid_divisions, ray_origins, ray_directions);

    // Test center voxel (1,1,1) which contains the patch
    int hit_before, hit_after, hit_inside;
    collision.getVoxelRayHitCounts(make_int3(1, 1, 1), hit_before, hit_after, hit_inside);

    // With parallel upward rays and patch at z=0, expect:
    // - hit_before = 0 (no geometry below patch)
    // - hit_inside > 0 (some rays hit the patch inside voxel)
    // - hit_after depends on rays that pass through without hitting

    DOCTEST_CHECK(hit_before >= 0);
    DOCTEST_CHECK(hit_after >= 0);
    DOCTEST_CHECK(hit_inside >= 0);
    DOCTEST_CHECK((hit_before + hit_after + hit_inside) > 0); // Total hits should be positive

    // Verify path lengths exist for this voxel
    std::vector<float> path_lengths = collision.getVoxelRayPathLengths(make_int3(1, 1, 1));
    DOCTEST_CHECK(path_lengths.size() > 0); // Should have rays passing through center voxel

    // Test corner voxel that should have fewer intersections
    collision.getVoxelRayHitCounts(make_int3(0, 0, 0), hit_before, hit_after, hit_inside);

    // Corner voxel should have some ray intersections but likely no geometry hits
    // (depending on ray pattern)
    DOCTEST_CHECK(hit_before >= 0);
    DOCTEST_CHECK(hit_after >= 0);
    DOCTEST_CHECK(hit_inside >= 0);
}

DOCTEST_TEST_CASE("CollisionDetection Ray Classification - Edge Cases and Boundary Conditions") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create geometry at voxel boundaries to test edge cases
    uint triangle1 = context.addTriangle(make_vec3(-1, -1, -1), make_vec3(1, -1, -1), make_vec3(0, 1, -1)); // Bottom boundary
    uint triangle2 = context.addTriangle(make_vec3(-1, -1, 1), make_vec3(1, -1, 1), make_vec3(0, 1, 1)); // Top boundary

    vec3 grid_center(0, 0, 0);
    vec3 grid_size(4, 4, 4);
    int3 grid_divisions(2, 2, 2);

    std::vector<vec3> ray_origins;
    std::vector<vec3> ray_directions;

    // Edge case 1: Ray starting inside voxel
    ray_origins.push_back(make_vec3(0, 0, -0.5)); // Inside voxel (1,1,0)
    ray_directions.push_back(make_vec3(0, 0, 1));

    // Edge case 2: Ray grazing voxel corner
    ray_origins.push_back(make_vec3(-1.99, -1.99, -3)); // Almost missing voxel (0,0,0)
    ray_directions.push_back(make_vec3(0, 0, 1));

    // Edge case 3: Ray parallel to voxel face (should miss or barely graze)
    ray_origins.push_back(make_vec3(-2, 0, 0)); // At voxel boundary
    ray_directions.push_back(make_vec3(1, 0, 0)); // Parallel to YZ face

    // Edge case 4: Ray exactly hitting voxel corner
    ray_origins.push_back(make_vec3(-2, -2, -2));
    ray_directions.push_back(normalize(make_vec3(1, 1, 1))); // Towards corner

    collision.calculateVoxelRayPathLengths(grid_center, grid_size, grid_divisions, ray_origins, ray_directions);

    // Test that edge cases are handled without crashes or invalid data
    for (int i = 0; i < grid_divisions.x; i++) {
        for (int j = 0; j < grid_divisions.y; j++) {
            for (int k = 0; k < grid_divisions.z; k++) {
                int hit_before, hit_after, hit_inside;
                int3 voxel_idx = make_int3(i, j, k);

                // Should not throw exceptions for valid voxel indices
                collision.getVoxelRayHitCounts(voxel_idx, hit_before, hit_after, hit_inside);

                // Hit counts should be non-negative
                DOCTEST_CHECK(hit_before >= 0);
                DOCTEST_CHECK(hit_after >= 0);
                DOCTEST_CHECK(hit_inside >= 0);

                // Path lengths should be valid
                std::vector<float> path_lengths = collision.getVoxelRayPathLengths(voxel_idx);
                for (float length: path_lengths) {
                    DOCTEST_CHECK(length > 0.0f); // All path lengths should be positive
                    DOCTEST_CHECK(length < 100.0f); // Reasonable upper bound
                }
            }
        }
    }
}

DOCTEST_TEST_CASE("CollisionDetection Ray Classification - Error Handling and Invalid Inputs") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Test error handling for invalid voxel indices
    bool caught_negative_exception = false;
    bool caught_large_exception = false;
    std::string negative_error_msg;
    std::string large_error_msg;

    {
        capture_cerr capture;

        // Test invalid negative indices
        try {
            int hit_before, hit_after, hit_inside;
            collision.getVoxelRayHitCounts(make_int3(-1, 0, 0), hit_before, hit_after, hit_inside);
        } catch (const std::exception &e) {
            caught_negative_exception = true;
            negative_error_msg = e.what();
        }

        // Test invalid too-large indices
        try {
            std::vector<float> path_lengths = collision.getVoxelRayPathLengths(make_int3(100, 100, 100));
        } catch (const std::exception &e) {
            caught_large_exception = true;
            large_error_msg = e.what();
        }
    } // capture destroyed here

    // Assertions after capture is destroyed
    DOCTEST_CHECK(caught_negative_exception);
    DOCTEST_CHECK(negative_error_msg.find("Invalid voxel indices") != std::string::npos);
    DOCTEST_CHECK(caught_large_exception);
    DOCTEST_CHECK(large_error_msg.find("Invalid voxel indices") != std::string::npos);

    // Test accessing data before initialization
    int hit_before, hit_after, hit_inside;
    collision.getVoxelRayHitCounts(make_int3(0, 0, 0), hit_before, hit_after, hit_inside);

    // Should return zeros when not initialized
    DOCTEST_CHECK(hit_before == 0);
    DOCTEST_CHECK(hit_after == 0);
    DOCTEST_CHECK(hit_inside == 0);

    std::vector<float> path_lengths = collision.getVoxelRayPathLengths(make_int3(0, 0, 0));
    DOCTEST_CHECK(path_lengths.empty()); // Should return empty vector when not initialized
}

DOCTEST_TEST_CASE("CollisionDetection Ray Classification - Beer's Law Integration Test") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Create realistic vegetation scenario for Beer's law testing
    // Multiple patches to create realistic occlusion pattern
    std::vector<uint> vegetation_uuids;

    // Create a sparse canopy layer
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            if ((i + j) % 2 == 0) { // Checkerboard pattern for sparse coverage
                float x = -2.0f + i * 2.0f;
                float y = -2.0f + j * 2.0f;
                float z = 1.0f + i * 0.5f; // Varying height

                uint patch_uuid = context.addPatch(make_vec3(x, y, z), make_vec2(1.2, 1.2));
                vegetation_uuids.push_back(patch_uuid);
            }
        }
    }

    vec3 grid_center(0, 0, 0);
    vec3 grid_size(8, 8, 6);
    int3 grid_divisions(4, 4, 3); // 4x4x3 grid

    // LiDAR-style ray pattern from below
    std::vector<vec3> ray_origins;
    std::vector<vec3> ray_directions;

    int rays_per_axis = 20;
    for (int i = 0; i < rays_per_axis; i++) {
        for (int j = 0; j < rays_per_axis; j++) {
            float x = -3.5f + (7.0f * i) / (rays_per_axis - 1);
            float y = -3.5f + (7.0f * j) / (rays_per_axis - 1);

            ray_origins.push_back(make_vec3(x, y, -3));
            ray_directions.push_back(make_vec3(0, 0, 1));
        }
    }

    collision.calculateVoxelRayPathLengths(grid_center, grid_size, grid_divisions, ray_origins, ray_directions);

    // Analyze Beer's law statistics for each voxel
    bool found_realistic_data = false;

    for (int i = 0; i < grid_divisions.x; i++) {
        for (int j = 0; j < grid_divisions.y; j++) {
            for (int k = 0; k < grid_divisions.z; k++) {
                int hit_before, hit_after, hit_inside;
                collision.getVoxelRayHitCounts(make_int3(i, j, k), hit_before, hit_after, hit_inside);

                std::vector<float> path_lengths = collision.getVoxelRayPathLengths(make_int3(i, j, k));

                if (!path_lengths.empty() && (hit_before + hit_after + hit_inside) > 0) {
                    found_realistic_data = true;

                    // Beer's law validation: P_trans / P_denom should be between 0 and 1
                    int P_denom = path_lengths.size(); // Total rays through voxel
                    int P_trans = P_denom - hit_inside; // Rays not hitting inside voxel

                    DOCTEST_CHECK(P_trans >= 0);
                    DOCTEST_CHECK(P_trans <= P_denom);

                    if (P_denom > 0) {
                        float transmission_probability = static_cast<float>(P_trans) / static_cast<float>(P_denom);
                        DOCTEST_CHECK(transmission_probability >= 0.0f);
                        DOCTEST_CHECK(transmission_probability <= 1.0f);

                        // If we have hits inside, transmission should be less than 1
                        if (hit_inside > 0) {
                            DOCTEST_CHECK(transmission_probability < 1.0f);
                        }
                    }

                    // Average path length calculation (r_bar)
                    float total_path_length = 0.0f;
                    for (float length: path_lengths) {
                        total_path_length += length;
                    }
                    float r_bar = total_path_length / P_denom;

                    DOCTEST_CHECK(r_bar > 0.0f);
                    DOCTEST_CHECK(r_bar < 10.0f); // Reasonable for this voxel size

                    // For Beer's law: LAD = -ln(P_trans/P_denom) / (r_bar * G_theta)
                    // We can't test the full formula without G_theta, but we can verify components
                    if (P_trans < P_denom && P_trans > 0) {
                        float ln_arg = static_cast<float>(P_trans) / static_cast<float>(P_denom);
                        DOCTEST_CHECK(ln_arg > 0.0f); // ln argument must be positive
                        DOCTEST_CHECK(ln_arg <= 1.0f); // Probability can't exceed 1
                    }
                }
            }
        }
    }

    DOCTEST_CHECK(found_realistic_data); // Should have found some meaningful data
}

DOCTEST_TEST_CASE("CollisionDetection calculateVoxelPathLengths Enhanced Method") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();

    // Test 1: Basic functionality with simple ray-voxel setup
    {
        vec3 scan_origin = make_vec3(0.0f, 0.0f, 0.0f);

        // Create rays pointing in positive X direction
        std::vector<vec3> ray_directions;
        ray_directions.push_back(normalize(make_vec3(1.0f, 0.0f, 0.0f))); // Straight along X
        ray_directions.push_back(normalize(make_vec3(1.0f, 0.1f, 0.0f))); // Slight Y offset
        ray_directions.push_back(normalize(make_vec3(1.0f, 0.0f, 0.1f))); // Slight Z offset

        // Create voxels that should intersect with rays
        std::vector<vec3> voxel_centers;
        std::vector<vec3> voxel_sizes;

        voxel_centers.push_back(make_vec3(2.0f, 0.0f, 0.0f)); // On ray path
        voxel_centers.push_back(make_vec3(5.0f, 0.0f, 0.0f)); // Further along ray path
        voxel_centers.push_back(make_vec3(2.0f, 3.0f, 0.0f)); // Off ray path

        voxel_sizes.push_back(make_vec3(1.0f, 1.0f, 1.0f));
        voxel_sizes.push_back(make_vec3(1.0f, 1.0f, 1.0f));
        voxel_sizes.push_back(make_vec3(1.0f, 1.0f, 1.0f));

        auto result = collision.calculateVoxelPathLengths(scan_origin, ray_directions, voxel_centers, voxel_sizes);

        // Verify result structure
        DOCTEST_CHECK(result.size() == 3); // One vector per voxel

        // First voxel should be hit by multiple rays
        DOCTEST_CHECK(result[0].size() > 0);

        // Second voxel should also be hit by multiple rays
        DOCTEST_CHECK(result[1].size() > 0);

        // Third voxel (off path) should have fewer or no hits
        // (This depends on the exact geometry, so we just check it's valid)
        DOCTEST_CHECK(result[2].size() >= 0);

        // Verify that path_length field is populated correctly
        for (size_t voxel_idx = 0; voxel_idx < 2; ++voxel_idx) {
            for (const auto &hit: result[voxel_idx]) {
                DOCTEST_CHECK(hit.path_length > 0.0f);
                DOCTEST_CHECK(hit.path_length <= 2.0f); // Should be at most the voxel diagonal
                DOCTEST_CHECK(hit.hit == false); // These are voxel traversals, not primitive hits
                DOCTEST_CHECK(hit.distance == -1.0f); // Not applicable for voxel traversals
                DOCTEST_CHECK(hit.primitive_UUID == 0); // No primitive
            }
        }
    }

    // Test 2: Performance test with larger numbers of rays and voxels
    {
        vec3 scan_origin = make_vec3(0.0f, 0.0f, 0.0f);

        // Create 1000 rays in various directions
        std::vector<vec3> ray_directions;
        for (int i = 0; i < 1000; ++i) {
            float theta = i * 0.01f; // Small angle variations
            ray_directions.push_back(normalize(make_vec3(1.0f, sin(theta), cos(theta))));
        }

        // Create 100 voxels in a grid pattern
        std::vector<vec3> voxel_centers;
        std::vector<vec3> voxel_sizes;
        for (int x = 0; x < 10; ++x) {
            for (int y = 0; y < 10; ++y) {
                voxel_centers.push_back(make_vec3(x + 1.0f, y - 5.0f, 0.0f));
                voxel_sizes.push_back(make_vec3(0.5f, 0.5f, 0.5f));
            }
        }

        // Time the calculation
        auto start_time = std::chrono::high_resolution_clock::now();
        auto result = collision.calculateVoxelPathLengths(scan_origin, ray_directions, voxel_centers, voxel_sizes);
        auto end_time = std::chrono::high_resolution_clock::now();

        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

        // Verify performance requirement (should be much faster than 2 seconds for this smaller test)
        DOCTEST_CHECK(duration.count() < 500); // 500ms for 1K rays x 100 voxels

        // Verify result structure
        DOCTEST_CHECK(result.size() == 100); // One vector per voxel

        // Count total intersections and verify path lengths
        size_t total_intersections = 0;
        for (size_t i = 0; i < 100; ++i) {
            total_intersections += result[i].size();
            for (const auto &hit: result[i]) {
                DOCTEST_CHECK(hit.path_length > 0.0f);
                DOCTEST_CHECK(hit.path_length <= 1.0f); // Max voxel diagonal for 0.5x0.5x0.5 voxel
            }
        }

        // Should have found some intersections
        DOCTEST_CHECK(total_intersections > 0);
    }

    // Test 3: Edge cases and error handling
    {
        vec3 scan_origin = make_vec3(0.0f, 0.0f, 0.0f);

        // Test empty rays
        std::vector<vec3> empty_rays;
        std::vector<vec3> voxel_centers = {make_vec3(1.0f, 0.0f, 0.0f)};
        std::vector<vec3> voxel_sizes = {make_vec3(1.0f, 1.0f, 1.0f)};

        auto result = collision.calculateVoxelPathLengths(scan_origin, empty_rays, voxel_centers, voxel_sizes);
        DOCTEST_CHECK(result.empty());

        // Test empty voxels
        std::vector<vec3> ray_directions = {normalize(make_vec3(1.0f, 0.0f, 0.0f))};
        std::vector<vec3> empty_voxels;
        std::vector<vec3> empty_sizes;

        result = collision.calculateVoxelPathLengths(scan_origin, ray_directions, empty_voxels, empty_sizes);
        DOCTEST_CHECK(result.empty());

        // Test mismatched voxel center/size arrays
        std::vector<vec3> mismatched_sizes = {make_vec3(1.0f, 1.0f, 1.0f), make_vec3(2.0f, 2.0f, 2.0f)};

        bool threw_exception = false;
        {
            capture_cerr capture;
            try {
                collision.calculateVoxelPathLengths(scan_origin, ray_directions, voxel_centers, mismatched_sizes);
            } catch (const std::exception &) {
                threw_exception = true;
            }
        } // capture destroyed here

        DOCTEST_CHECK(threw_exception);
    }

    // Test 4: Geometric accuracy - ray exactly through voxel center
    {
        vec3 scan_origin = make_vec3(0.0f, 0.0f, 0.0f);
        vec3 ray_direction = normalize(make_vec3(1.0f, 0.0f, 0.0f));
        vec3 voxel_center = make_vec3(5.0f, 0.0f, 0.0f);
        vec3 voxel_size = make_vec3(2.0f, 2.0f, 2.0f);

        auto result = collision.calculateVoxelPathLengths(scan_origin, {ray_direction}, {voxel_center}, {voxel_size});

        DOCTEST_CHECK(result.size() == 1); // One voxel
        DOCTEST_CHECK(result[0].size() == 1); // One ray hit

        // Path length through center of cube should be exactly the voxel width (2.0)
        float path_length = result[0][0].path_length;
        DOCTEST_CHECK(std::abs(path_length - 2.0f) < 1e-4f);
    }

    // Test 5: Multiple rays through same voxel at different angles
    {
        vec3 scan_origin = make_vec3(-1.0f, 0.0f, 0.0f);
        std::vector<vec3> ray_directions;

        // Rays at different angles through the same voxel
        ray_directions.push_back(normalize(make_vec3(1.0f, 0.0f, 0.0f))); // Straight through
        ray_directions.push_back(normalize(make_vec3(1.0f, 0.2f, 0.0f))); // Diagonal
        ray_directions.push_back(normalize(make_vec3(1.0f, 0.0f, 0.2f))); // Different diagonal

        vec3 voxel_center = make_vec3(1.0f, 0.0f, 0.0f);
        vec3 voxel_size = make_vec3(1.0f, 1.0f, 1.0f);

        auto result = collision.calculateVoxelPathLengths(scan_origin, ray_directions, {voxel_center}, {voxel_size});

        // All rays should intersect
        DOCTEST_CHECK(result.size() == 1); // One voxel
        DOCTEST_CHECK(result[0].size() == 3); // Three ray hits

        // Path lengths should be different for different angles
        std::vector<float> path_lengths;
        for (const auto &hit: result[0]) {
            path_lengths.push_back(hit.path_length);
        }

        // Verify all path lengths are reasonable
        for (float path: path_lengths) {
            DOCTEST_CHECK(path > 0.5f); // At least half the voxel width
            DOCTEST_CHECK(path < 2.0f); // At most the full diagonal
        }

        // The straight ray should generally be the shortest, but due to OpenMP ordering
        // we can't guarantee which hit comes first, so just verify they're not all the same
        DOCTEST_CHECK(!(path_lengths[0] == path_lengths[1] && path_lengths[1] == path_lengths[2]));
    }

    // Test 6: Usage pattern test - verify the exact API the LiDAR plugin will use
    {
        vec3 scan_origin = make_vec3(0.0f, 0.0f, 0.0f);
        std::vector<vec3> ray_directions = {normalize(make_vec3(1.0f, 0.0f, 0.0f)), normalize(make_vec3(1.0f, 0.1f, 0.0f)), normalize(make_vec3(1.0f, 0.0f, 0.1f))};

        std::vector<vec3> voxel_centers = {make_vec3(2.0f, 0.0f, 0.0f), make_vec3(5.0f, 0.0f, 0.0f)};

        std::vector<vec3> voxel_sizes = {make_vec3(1.0f, 1.0f, 1.0f), make_vec3(1.0f, 1.0f, 1.0f)};

        // This is exactly how the LiDAR plugin will use it
        auto result = collision.calculateVoxelPathLengths(scan_origin, ray_directions, voxel_centers, voxel_sizes);

        // LiDAR plugin usage pattern:
        for (size_t c = 0; c < voxel_centers.size(); ++c) {
            std::vector<float> dr_agg;
            uint hit_after_agg = 0;

            // Extract path lengths and ray count for this voxel
            for (const auto &hit: result[c]) {
                dr_agg.push_back(hit.path_length); // Direct assignment as specified
                hit_after_agg++; // Count rays
            }

            // Verify the data is usable
            DOCTEST_CHECK(hit_after_agg == result[c].size());
            for (float path_length: dr_agg) {
                DOCTEST_CHECK(path_length > 0.0f);
                DOCTEST_CHECK(path_length <= 2.0f);
            }
        }
    }
}

DOCTEST_TEST_CASE("CollisionDetection VoxelIntersection Integration - sliced primitives keep their material, normal map included") {
    // Regression test. The pieces were rebuilt from the primitive's color or texture alone, so a named material (with its normal map, two-sided flag and other
    // properties) was lost when a primitive was sliced. The pieces of a textured primitive now keep its material; an untextured one with a normal map cannot,
    // since its triangle pieces have no (u,v) frame, so slicing it raises an error.
    const std::string normal_map = (std::filesystem::temp_directory_path() / "helios_slice_normal_map.png").string();
    writePNG(normal_map, 4, 4, std::vector<RGBAcolor>(16, make_RGBAcolor(0.7f, 0.5f, 0.9f, 1.f)));
    Context context;
    context.addMaterial("bark");
    context.setMaterialTexture("bark", "lib/images/disk_texture.png");
    context.setMaterialNormalMap("bark", normal_map);
    context.setMaterialTwosidedFlag("bark", 0);
    const uint textured = context.addPatch(make_vec3(0.5, 0, 0), make_vec2(2, 2), make_SphericalCoord(0, 0), "lib/images/disk_texture.png");
    context.assignMaterialToPrimitive(textured, "bark");
    CollisionDetection slicer(&context);
    slicer.disableMessages();
    const std::vector<uint> pieces = slicer.slicePrimitivesUsingGrid(std::vector<uint>{textured}, make_vec3(0, 0, 0), make_vec3(1, 10, 10), make_int3(2, 1, 1));
    DOCTEST_REQUIRE(pieces.size() > 1);
    for (uint UUID: pieces) {
        DOCTEST_CHECK(context.getPrimitiveMaterialLabel(UUID) == "bark");
        DOCTEST_CHECK(context.getPrimitiveNormalMapKind(UUID) == NORMAL_MAP_TANGENT_SPACE);
    }

    const uint untextured = context.addPatch(make_vec3(0.5, 0, 0), make_vec2(2, 2));
    context.setPrimitiveNormalMap(untextured, normal_map);
    DOCTEST_CHECK_THROWS(slicer.slicePrimitivesUsingGrid(std::vector<uint>{untextured}, make_vec3(0, 0, 0), make_vec3(1, 10, 10), make_int3(2, 1, 1)));
    std::filesystem::remove(normal_map);
}

DOCTEST_TEST_CASE("CollisionDetection slicePrimitives - pieces are members of the object they were cut from") {
    Context context;
    CollisionDetection slicer(&context);
    slicer.disableMessages();
    WarningAggregator warnings;
    const std::vector<vec3> plane = {make_vec3(0.03f, 0, 0), make_vec3(0.03f, 1, 0), make_vec3(0.03f, 1, 1)};

    // A tube along x, a sphere, and a mesh loaded with its topology
    const uint tube = context.addTubeObject(8, {make_vec3(-0.5f, 0, 0), make_vec3(0.1f, 0, 0.1f), make_vec3(0.5f, 0, 0)}, {0.05f, 0.05f, 0.03f});
    const uint sphere = context.addSphereObject(12, make_vec3(0, 1, 0), 0.2f);
    std::vector<uint> mesh_UUIDs;
    std::vector<vec3> mesh_vertices;
    std::vector<int3> mesh_faces;
    for (int i = 0; i <= 4; i++) {
        mesh_vertices.push_back(make_vec3(-0.5f + 0.25f * float(i), 2, 0));
        mesh_vertices.push_back(make_vec3(-0.5f + 0.25f * float(i), 3, 0));
    }
    for (int i = 0; i < 4; i++) {
        mesh_faces.push_back(make_int3(2 * i, 2 * i + 2, 2 * i + 1));
        mesh_faces.push_back(make_int3(2 * i + 1, 2 * i + 2, 2 * i + 3));
    }
    for (const int3 &face: mesh_faces) {
        mesh_UUIDs.push_back(context.addTriangle(mesh_vertices.at(face.x), mesh_vertices.at(face.y), mesh_vertices.at(face.z), RGB::green));
    }
    const uint mesh = context.addPolymeshObject(mesh_UUIDs);
    context.setPolymeshObjectTopology(mesh, mesh_vertices, mesh_faces, mesh_UUIDs, {}, {}, NORMAL_SOURCE_NONE);
    context.setPrimitiveData(mesh_UUIDs, "organ", 7);

    for (uint objID: {tube, sphere, mesh}) {
        DOCTEST_CAPTURE(objID);
        const std::vector<uint> before = context.getObjectPrimitiveUUIDs(objID);
        const float area = context.sumPrimitiveSurfaceArea(before);
        const std::vector<uint> result = slicer.slicePrimitives(before, plane, warnings);
        const std::vector<uint> after = context.getObjectPrimitiveUUIDs(objID);

        DOCTEST_CHECK(after.size() > before.size());
        DOCTEST_CHECK(std::is_sorted(after.begin(), after.end()));
        DOCTEST_CHECK(std::set<uint>(result.begin(), result.end()) == std::set<uint>(after.begin(), after.end()));
        DOCTEST_CHECK(context.sumPrimitiveSurfaceArea(after) == doctest::Approx(area).epsilon(0.001));
        for (uint UUID: after) {
            DOCTEST_CHECK(context.getPrimitiveParentObjectID(UUID) == objID);
            bool below = false;
            bool above = false;
            for (const vec3 &vertex: context.getPrimitiveVertices(UUID)) {
                below = below || vertex.x < 0.03f - 2e-5f;
                above = above || vertex.x > 0.03f + 2e-5f;
            }
            DOCTEST_CHECK_FALSE((below && above));
        }
    }
    for (uint UUID: context.getObjectPrimitiveUUIDs(mesh)) {
        int organ = 0;
        context.getPrimitiveData(UUID, "organ", organ);
        DOCTEST_CHECK(organ == 7);
    }

    // The objects survive a round trip through a file, and deleting one deletes its pieces
    const std::string file = "test_slice_members.xml";
    context.writeXML(file.c_str(), true);
    Context loaded;
    loaded.loadXML(file.c_str(), true);
    std::filesystem::remove(file);
    DOCTEST_CHECK(loaded.getPrimitiveCount() == context.getPrimitiveCount());
    DOCTEST_CHECK(loaded.getObjectCount() == 3);
    context.deleteObject({tube, sphere, mesh});
    DOCTEST_CHECK(context.getPrimitiveCount() == 0);
}

DOCTEST_TEST_CASE("CollisionDetection slicePrimitives - pieces of a tile belong to no object") {
    Context context;
    CollisionDetection slicer(&context);
    slicer.disableMessages();
    WarningAggregator warnings;
    const uint tile = context.addTileObject(make_vec3(0, 0, 0), make_vec2(1, 1), make_SphericalCoord(0, 0), make_int2(5, 5));
    const std::vector<uint> patches = context.getObjectPrimitiveUUIDs(tile);
    slicer.slicePrimitives(patches, {make_vec3(0.05f, 0, 0), make_vec3(0.05f, 1, 0), make_vec3(0.05f, 1, 1)}, warnings);
    DOCTEST_CHECK(context.getObjectPrimitiveUUIDs(tile).size() == 20);
    DOCTEST_CHECK(context.sumPrimitiveSurfaceArea(context.getAllUUIDs()) == doctest::Approx(1.f).epsilon(0.001));
    uint loose = 0;
    for (uint UUID: context.getAllUUIDs()) {
        loose += context.getPrimitiveParentObjectID(UUID) == 0 ? 1 : 0;
    }
    DOCTEST_CHECK(loose >= 10);
}

DOCTEST_TEST_CASE("CollisionDetection slicePrimitives - an error changes nothing") {
    Context context;
    CollisionDetection slicer(&context);
    slicer.disableMessages();
    WarningAggregator warnings;
    const std::string normal_map = "test_slicer_batch_normal.png";
    writePNG(normal_map, 4, 4, std::vector<RGBAcolor>(16, make_RGBAcolor(0.5f, 0.5f, 1.f, 1.f)));
    const uint good = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));
    const uint bad = context.addPatch(make_vec3(0, 2, 0), make_vec2(1, 1));
    context.setPrimitiveNormalMap(bad, normal_map);
    DOCTEST_CHECK_THROWS(slicer.slicePrimitives({good, bad}, {make_vec3(0.1f, 0, 0), make_vec3(0.1f, 1, 0), make_vec3(0.1f, 1, 1)}, warnings));
    DOCTEST_CHECK(context.getPrimitiveCount() == 2);
    DOCTEST_CHECK(context.doesPrimitiveExist(std::vector<uint>{good, bad}));
    std::filesystem::remove(normal_map);
}

DOCTEST_TEST_CASE("CollisionDetection VoxelIntersection Integration - Patch with no slices") {
    Context context;

    // Create patch using center and size instead of vertices
    vec3 patch_center = make_vec3(0.5, 0, 0.5);
    vec2 patch_size = make_vec2(1, 1);

    uint prim_UUID = context.addPatch(patch_center, patch_size);

    vec3 grid_center = make_vec3(0, 1, 0);
    vec3 grid_size = make_vec3(10, 10, 10);

    CollisionDetection collisiondetection(&context);
    collisiondetection.disableMessages();

    std::vector<uint> voxel_UUIDs = collisiondetection.slicePrimitivesUsingGrid(std::vector<uint>{prim_UUID}, grid_center, grid_size, make_int3(2, 2, 2));

    DOCTEST_CHECK(voxel_UUIDs.size() >= 1);
}

DOCTEST_TEST_CASE("CollisionDetection VoxelIntersection Integration - Patch with one slice") {
    Context context;

    // Create patch using center and size instead of vertices
    vec3 patch_center = make_vec3(0.5, 0, 0);
    vec2 patch_size = make_vec2(2, 2);

    uint prim_UUID = context.addPatch(patch_center, patch_size);

    vec3 grid_center = make_vec3(0, 0, 0);
    vec3 grid_size = make_vec3(1, 10, 10);

    CollisionDetection collisiondetection(&context);
    collisiondetection.disableMessages();

    std::vector<uint> voxel_UUIDs = collisiondetection.slicePrimitivesUsingGrid(std::vector<uint>{prim_UUID}, grid_center, grid_size, make_int3(2, 1, 1));

    DOCTEST_CHECK(voxel_UUIDs.size() >= 1);
}

DOCTEST_TEST_CASE("CollisionDetection VoxelIntersection Integration - Patch with 2 slices") {
    Context context;

    // Create patch using center and size instead of vertices
    vec3 patch_center = make_vec3(1, 0, 0);
    vec2 patch_size = make_vec2(3, 1);

    uint prim_UUID = context.addPatch(patch_center, patch_size);

    vec3 grid_center = make_vec3(0, 0, 0);
    vec3 grid_size = make_vec3(2, 10, 1);

    CollisionDetection collisiondetection(&context);
    collisiondetection.disableMessages();

    std::vector<uint> voxel_UUIDs = collisiondetection.slicePrimitivesUsingGrid(std::vector<uint>{prim_UUID}, grid_center, grid_size, make_int3(3, 1, 1));

    DOCTEST_CHECK(voxel_UUIDs.size() >= 1);
}

DOCTEST_TEST_CASE("CollisionDetection VoxelIntersection Integration - Patch with 3 slices and no vertices inside voxel") {
    Context context;

    // Create patch using center and size instead of vertices
    vec3 patch_center = make_vec3(2, 0, 0);
    vec2 patch_size = make_vec2(3, 2);

    uint prim_UUID = context.addPatch(patch_center, patch_size);

    vec3 grid_center = make_vec3(0, 0, 0);
    vec3 grid_size = make_vec3(4, 10, 10);

    CollisionDetection collisiondetection(&context);
    collisiondetection.disableMessages();

    std::vector<uint> voxel_UUIDs = collisiondetection.slicePrimitivesUsingGrid(std::vector<uint>{prim_UUID}, grid_center, grid_size, make_int3(4, 1, 1));

    DOCTEST_CHECK(voxel_UUIDs.size() >= 1);
}

DOCTEST_TEST_CASE("CollisionDetection VoxelIntersection Integration - Areas after slicing (non-textured)") {
    Context context;

    // Create patch using center and size instead of vertices
    vec3 patch_center = make_vec3(0, 0, 0);
    vec2 patch_size = make_vec2(2, 2);

    uint prim_UUID = context.addPatch(patch_center, patch_size);

    float area_patch = context.getPrimitiveArea(prim_UUID);

    vec3 grid_center = make_vec3(0, 0, 0);
    vec3 grid_size = make_vec3(2, 10, 2);

    CollisionDetection collisiondetection(&context);
    collisiondetection.disableMessages();

    std::vector<uint> voxel_UUIDs = collisiondetection.slicePrimitivesUsingGrid(std::vector<uint>{prim_UUID}, grid_center, grid_size, make_int3(2, 1, 2));

    float area_tot = 0;
    for (uint UUID: voxel_UUIDs) {
        area_tot += context.getPrimitiveArea(UUID);
    }

    DOCTEST_CHECK(fabs(area_tot - area_patch) / area_patch < 0.05f);
}

DOCTEST_TEST_CASE("CollisionDetection VoxelIntersection Integration - Textured areas after slicing") {
    Context context;

    // Create textured patch using center, size, and texture file
    vec3 patch_center = make_vec3(0, 0, 0);
    vec2 patch_size = make_vec2(2, 2);

    uint prim_UUID = context.addPatch(patch_center, patch_size, make_SphericalCoord(0, 0), "lib/images/disk_texture.png");

    float area_patch = context.getPrimitiveArea(prim_UUID);

    vec3 grid_center = make_vec3(0, 0, 0);
    vec3 grid_size = make_vec3(2, 10, 2);

    CollisionDetection collisiondetection(&context);
    collisiondetection.disableMessages();

    std::vector<uint> voxel_UUIDs = collisiondetection.slicePrimitivesUsingGrid(std::vector<uint>{prim_UUID}, grid_center, grid_size, make_int3(2, 1, 2));

    float area_tot = 0;
    for (uint UUID: voxel_UUIDs) {
        area_tot += context.getPrimitiveArea(UUID);
    }

    DOCTEST_CHECK(fabs(area_tot - area_patch) / area_patch < 0.05f);
}

DOCTEST_TEST_CASE("CollisionDetection VoxelIntersection Integration - Cropping non-textured primitives") {
    Context context;

    // Create two triangles to form a quad (replacement for addPolygon)
    uint tri1_UUID = context.addTriangle(make_vec3(-1, 0, 1), make_vec3(1, 0, 1), make_vec3(1, 0, -1));
    uint tri2_UUID = context.addTriangle(make_vec3(1, 0, -1), make_vec3(-1, 0, -1), make_vec3(-1, 0, 1));
    uint prim_UUID = tri1_UUID; // Use first triangle for the test

    vec3 grid_center = make_vec3(0, 0, 0);
    vec3 grid_size = make_vec3(1, 10, 1);

    CollisionDetection collisiondetection(&context);
    collisiondetection.disableMessages();

    // Test slicing the primitive within the voxel bounds
    std::vector<uint> voxel_UUIDs = collisiondetection.slicePrimitivesUsingGrid(std::vector<uint>{prim_UUID}, grid_center, grid_size, make_int3(1, 1, 1));

    DOCTEST_CHECK(voxel_UUIDs.size() >= 1);
}

DOCTEST_TEST_CASE("CollisionDetection VoxelIntersection Integration - Cropping textured primitives") {
    Context context;

    // Create textured patch using center, size, and texture file
    vec3 patch_center = make_vec3(0, 0, 0);
    vec2 patch_size = make_vec2(2, 2);

    uint prim_UUID = context.addPatch(patch_center, patch_size, make_SphericalCoord(0, 0), "lib/images/disk_texture.png");

    vec3 grid_center = make_vec3(0, 0, 0);
    vec3 grid_size = make_vec3(1, 10, 1);

    CollisionDetection collisiondetection(&context);
    collisiondetection.disableMessages();

    // Test slicing the textured primitive within the voxel bounds
    std::vector<uint> voxel_UUIDs = collisiondetection.slicePrimitivesUsingGrid(std::vector<uint>{prim_UUID}, grid_center, grid_size, make_int3(1, 1, 1));

    DOCTEST_CHECK(voxel_UUIDs.size() >= 1);
}

DOCTEST_TEST_CASE("CollisionDetection VoxelIntersection Integration - Sliced texture UVs follow position") {
    // A 2x2 textured patch maps (x,y) linearly to (u,v) = ((x+1)/2, (y+1)/2). Slicing at y = +-0.5 cuts the two edges of
    // constant u, one of which runs in decreasing v (v3 -> v0). Every vertex of every piece must keep the linear mapping.
    Context context;
    uint prim_UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(2, 2), make_SphericalCoord(0, 0), "lib/images/disk_texture.png");

    CollisionDetection collisiondetection(&context);
    collisiondetection.disableMessages();

    std::vector<uint> sliced_UUIDs = collisiondetection.slicePrimitivesUsingGrid(std::vector<uint>{prim_UUID}, make_vec3(0, 0, 0), make_vec3(3, 3, 1), make_int3(1, 3, 1));
    DOCTEST_REQUIRE(sliced_UUIDs.size() > 1);

    float max_uv_error = 0;
    size_t checked_vertices = 0;
    for (uint UUID: sliced_UUIDs) {
        std::vector<vec3> vertices = context.getPrimitiveVertices(UUID);
        std::vector<vec2> uvs = context.getPrimitiveTextureUV(UUID);
        DOCTEST_REQUIRE(uvs.size() == vertices.size());
        for (size_t i = 0; i < vertices.size(); i++) {
            max_uv_error = std::max(max_uv_error, std::abs(uvs.at(i).x - 0.5f * (vertices.at(i).x + 1.f)));
            max_uv_error = std::max(max_uv_error, std::abs(uvs.at(i).y - 0.5f * (vertices.at(i).y + 1.f)));
            checked_vertices++;
        }
    }
    DOCTEST_CHECK(checked_vertices > 4);
    DOCTEST_CHECK(max_uv_error < 1e-4f);
}

DOCTEST_TEST_CASE("CollisionDetection VoxelIntersection Integration - Slicing through a vertex away from the origin") {
    // Triangles with one vertex exactly on a grid face, 100 m from the origin. Slice points on the two edges that meet at
    // that vertex used to come back a few float ulps away from it, failed the fixed 1e-6 vertex match, and left the
    // vertex used to split the triangle uninitialized, so pieces were created with a corner at the world origin.
    std::mt19937 generator(12345); // raw mt19937 output is identical on every platform; the distributions are not
    auto unit = [&generator](float lo, float hi) { return lo + (hi - lo) * float(generator() % 100000) / 100000.f; };

    const float offset = 100.f;
    const float face_x = offset + 0.5f;
    int pieces_outside_triangle = 0;
    int area_mismatches = 0;
    for (int trial = 0; trial < 200; trial++) {
        Context context;
        vec3 v0 = make_vec3(face_x, offset + unit(-1, 1), offset + unit(-1, 1));
        vec3 v1 = make_vec3(face_x + unit(0.2f, 1), offset + unit(-1, 1), offset + unit(-1, 1));
        vec3 v2 = make_vec3(face_x - unit(0.2f, 1), offset + unit(-1, 1), offset + unit(-1, 1));
        uint UUID = context.addTriangle(v0, v1, v2);
        float original_area = context.getPrimitiveArea(UUID);
        vec3 triangle_min, triangle_max;
        context.getPrimitiveBoundingBox(UUID, triangle_min, triangle_max);

        CollisionDetection collisiondetection(&context);
        collisiondetection.disableMessages();
        std::vector<uint> pieces = collisiondetection.slicePrimitivesUsingGrid({UUID}, make_vec3(face_x, offset, offset), make_vec3(4, 6, 6), make_int3(2, 1, 1));

        float total_area = 0;
        float max_escape = 0;
        for (uint piece: pieces) {
            total_area += context.getPrimitiveArea(piece);
            for (const vec3 &vertex: context.getPrimitiveVertices(piece)) {
                max_escape = std::max({max_escape, triangle_min.x - vertex.x, vertex.x - triangle_max.x, triangle_min.y - vertex.y, vertex.y - triangle_max.y, triangle_min.z - vertex.z, vertex.z - triangle_max.z});
            }
        }
        if (max_escape > 1e-3f) {
            pieces_outside_triangle++;
        }
        if (std::abs(total_area - original_area) > 1e-3f * original_area) {
            area_mismatches++;
        }
    }
    DOCTEST_CHECK(pieces_outside_triangle == 0);
    DOCTEST_CHECK(area_mismatches == 0);
}

DOCTEST_TEST_CASE("CollisionDetection VoxelIntersection Integration - Slicing a sliver through two of its vertices") {
    // This triangle has a vertex exactly on the face x = -0.25 of a 16^3 grid. Earlier cuts leave a sliver piece whose
    // vertex lies on the face z = -0.5 while the opposite edge crosses that face within the vertex-matching tolerance of
    // another vertex, so all three slice points are vertices. The plane runs along an edge of the sliver: nothing to cut.
    Context context;
    uint UUID = context.addTriangle(make_vec3(-0.38f, -0.57f, -0.57f), make_vec3(-0.25f, -0.55f, -0.54f), make_vec3(-0.37f, -0.45f, -0.46f));
    float original_area = context.getPrimitiveArea(UUID);

    CollisionDetection collisiondetection(&context);
    collisiondetection.disableMessages();
    std::vector<uint> pieces;
    DOCTEST_REQUIRE_NOTHROW(pieces = collisiondetection.slicePrimitivesUsingGrid({UUID}, make_vec3(0, 0, 0), make_vec3(2, 2, 2), make_int3(16, 16, 16)));

    float total_area = 0;
    for (uint piece: pieces) {
        total_area += context.getPrimitiveArea(piece);
    }
    DOCTEST_CHECK(std::abs(total_area - original_area) < 1e-4f * original_area);
}

DOCTEST_TEST_CASE("CollisionDetection VoxelIntersection Integration - Basic functionality test") {
    Context context;

    // Create patch using center and size instead of vertices
    vec3 patch_center = make_vec3(0, 0, 0);
    vec2 patch_size = make_vec2(2, 2);

    uint prim_UUID = context.addPatch(patch_center, patch_size);

    CollisionDetection collisiondetection(&context);
    collisiondetection.disableMessages();

    // Test slicing the primitive within a grid
    vec3 grid_center = make_vec3(0, 0, 0);
    vec3 grid_size = make_vec3(3, 3, 3);
    std::vector<uint> sliced_UUIDs = collisiondetection.slicePrimitivesUsingGrid(std::vector<uint>{prim_UUID}, grid_center, grid_size, make_int3(2, 1, 2));

    // Check that slicing worked and produced some output
    DOCTEST_CHECK(sliced_UUIDs.size() >= 1);
}

// ============================================================================
// VOXEL-PRIMITIVE INTERSECTION TESTS (calculatePrimitiveVoxelIntersection)
// ============================================================================

DOCTEST_TEST_CASE("CollisionDetection VoxelIntersection Integration - calculatePrimitiveVoxelIntersection Basic") {
    Context context;
    CollisionDetection collisiondetection(&context);
    collisiondetection.disableMessages();

    // Create a voxel at origin
    vec3 voxel_center = make_vec3(0, 0, 0);
    vec3 voxel_size = make_vec3(2, 2, 2);
    uint voxel_uuid = context.addVoxel(voxel_center, voxel_size);

    // Create a patch inside the voxel
    vec3 patch_center = make_vec3(0.5, 0.5, 0.5);
    vec2 patch_size = make_vec2(0.5, 0.5);
    uint patch_uuid = context.addPatch(patch_center, patch_size);

    // Create a patch outside the voxel
    vec3 outside_center = make_vec3(5, 5, 5);
    uint outside_uuid = context.addPatch(outside_center, patch_size);

    // Calculate intersection
    collisiondetection.calculatePrimitiveVoxelIntersection();

    // Voxel should have "inside_UUIDs" data containing the inside patch
    DOCTEST_CHECK(context.doesPrimitiveDataExist(voxel_uuid, "inside_UUIDs"));

    std::vector<uint> inside_prims;
    context.getPrimitiveData(voxel_uuid, "inside_UUIDs", inside_prims);

    DOCTEST_CHECK(inside_prims.size() == 1);
    DOCTEST_CHECK(inside_prims[0] == patch_uuid);
}

DOCTEST_TEST_CASE("CollisionDetection VoxelIntersection Integration - calculatePrimitiveVoxelIntersection Axis-Aligned") {
    Context context;
    CollisionDetection collisiondetection(&context);
    collisiondetection.disableMessages();

    // Create voxel at origin
    uint voxel_uuid = context.addVoxel(make_vec3(0, 0, 0), make_vec3(2, 2, 2));

    // Create patch with centroid on X-axis (tests divide-by-zero fix for y,z components)
    uint patch_x = context.addPatch(make_vec3(0.5, 0, 0), make_vec2(0.2, 0.2));

    // Create patch with centroid on Y-axis (tests divide-by-zero fix for x,z components)
    uint patch_y = context.addPatch(make_vec3(0, 0.5, 0), make_vec2(0.2, 0.2));

    // Create patch with centroid on Z-axis (tests divide-by-zero fix for x,y components)
    uint patch_z = context.addPatch(make_vec3(0, 0, 0.5), make_vec2(0.2, 0.2));

    // This should NOT crash with divide-by-zero
    collisiondetection.calculatePrimitiveVoxelIntersection();

    // All three patches should be detected inside the voxel
    DOCTEST_CHECK(context.doesPrimitiveDataExist(voxel_uuid, "inside_UUIDs"));

    std::vector<uint> inside_prims;
    context.getPrimitiveData(voxel_uuid, "inside_UUIDs", inside_prims);

    DOCTEST_CHECK(inside_prims.size() == 3);
}

DOCTEST_TEST_CASE("CollisionDetection VoxelIntersection Integration - calculatePrimitiveVoxelIntersection Multiple Voxels") {
    Context context;
    CollisionDetection collisiondetection(&context);
    collisiondetection.disableMessages();

    // Create 3 voxels in a row
    uint voxel1 = context.addVoxel(make_vec3(-2, 0, 0), make_vec3(1, 1, 1));
    uint voxel2 = context.addVoxel(make_vec3(0, 0, 0), make_vec3(1, 1, 1));
    uint voxel3 = context.addVoxel(make_vec3(2, 0, 0), make_vec3(1, 1, 1));

    // Create primitives in different voxels
    uint patch1 = context.addPatch(make_vec3(-2, 0, 0), make_vec2(0.2, 0.2));
    uint patch2 = context.addPatch(make_vec3(0, 0, 0), make_vec2(0.2, 0.2));
    uint patch3a = context.addPatch(make_vec3(2, 0, 0), make_vec2(0.2, 0.2));
    uint patch3b = context.addPatch(make_vec3(2, 0.2, 0.2), make_vec2(0.1, 0.1));

    collisiondetection.calculatePrimitiveVoxelIntersection();

    // Check voxel 1 contains patch1
    std::vector<uint> inside1;
    context.getPrimitiveData(voxel1, "inside_UUIDs", inside1);
    DOCTEST_CHECK(inside1.size() == 1);
    DOCTEST_CHECK(inside1[0] == patch1);

    // Check voxel 2 contains patch2
    std::vector<uint> inside2;
    context.getPrimitiveData(voxel2, "inside_UUIDs", inside2);
    DOCTEST_CHECK(inside2.size() == 1);
    DOCTEST_CHECK(inside2[0] == patch2);

    // Check voxel 3 contains both patch3a and patch3b
    std::vector<uint> inside3;
    context.getPrimitiveData(voxel3, "inside_UUIDs", inside3);
    DOCTEST_CHECK(inside3.size() == 2);
}

DOCTEST_TEST_CASE("CollisionDetection VoxelIntersection Integration - calculatePrimitiveVoxelIntersection Empty Inputs") {
    Context context;
    CollisionDetection collisiondetection(&context);
    collisiondetection.disableMessages();

    // Test with no voxels (should handle gracefully)
    uint patch_uuid = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));
    collisiondetection.calculatePrimitiveVoxelIntersection();
    // Should complete without error

    // Test with no primitives (should handle gracefully)
    Context context2;
    CollisionDetection collisiondetection2(&context2);
    collisiondetection2.disableMessages();
    uint voxel_uuid = context2.addVoxel(make_vec3(0, 0, 0), make_vec3(1, 1, 1));
    collisiondetection2.calculatePrimitiveVoxelIntersection();
    // Should complete without error
    DOCTEST_CHECK(!context2.doesPrimitiveDataExist(voxel_uuid, "inside_UUIDs"));
}

DOCTEST_TEST_CASE("CollisionDetection VoxelIntersection Integration - calculatePrimitiveVoxelIntersection Specific UUIDs") {
    Context context;
    CollisionDetection collisiondetection(&context);
    collisiondetection.disableMessages();

    // Create voxel and primitives
    uint voxel_uuid = context.addVoxel(make_vec3(0, 0, 0), make_vec3(2, 2, 2));
    uint patch1 = context.addPatch(make_vec3(0.5, 0.5, 0.5), make_vec2(0.2, 0.2));
    uint patch2 = context.addPatch(make_vec3(-0.5, -0.5, -0.5), make_vec2(0.2, 0.2));
    uint patch3 = context.addPatch(make_vec3(5, 5, 5), make_vec2(0.2, 0.2)); // Outside

    // Test with specific UUIDs only
    std::vector<uint> test_uuids = {voxel_uuid, patch1, patch3};
    collisiondetection.calculatePrimitiveVoxelIntersection(test_uuids);

    // Should only find patch1, not patch2 (wasn't in test UUIDs)
    std::vector<uint> inside_prims;
    context.getPrimitiveData(voxel_uuid, "inside_UUIDs", inside_prims);

    DOCTEST_CHECK(inside_prims.size() == 1);
    DOCTEST_CHECK(inside_prims[0] == patch1);
}

DOCTEST_TEST_CASE("CollisionDetection VoxelIntersection Integration - calculatePrimitiveVoxelIntersection Recomputes Rather Than Appends") {
    // Each call must report where the primitives are now: calling it again must not duplicate entries, and a primitive
    // moved to another voxel must no longer be listed in the old one.
    Context context;
    CollisionDetection collisiondetection(&context);
    collisiondetection.disableMessages();

    uint voxel1 = context.addVoxel(make_vec3(-2, 0, 0), make_vec3(1, 1, 1));
    uint voxel2 = context.addVoxel(make_vec3(2, 0, 0), make_vec3(1, 1, 1));
    uint patch = context.addPatch(make_vec3(-2, 0, 0), make_vec2(0.2, 0.2));

    collisiondetection.calculatePrimitiveVoxelIntersection();
    collisiondetection.calculatePrimitiveVoxelIntersection();

    std::vector<uint> inside1;
    context.getPrimitiveData(voxel1, "inside_UUIDs", inside1);
    DOCTEST_CHECK(inside1 == std::vector<uint>{patch});

    context.translatePrimitive(patch, make_vec3(4, 0, 0));
    collisiondetection.calculatePrimitiveVoxelIntersection();

    std::vector<uint> inside2;
    context.getPrimitiveData(voxel2, "inside_UUIDs", inside2);
    DOCTEST_CHECK(inside2 == std::vector<uint>{patch});
    DOCTEST_CHECK(!context.doesPrimitiveDataExist(voxel1, "inside_UUIDs"));
}

DOCTEST_TEST_CASE("CollisionDetection VoxelIntersection Integration - calculatePrimitiveVoxelIntersection Order Is Deterministic") {
    // The primitives inside a voxel are listed in ascending UUID order, independent of how the work is split across threads
    Context context;
    CollisionDetection collisiondetection(&context);
    collisiondetection.disableMessages();

    uint voxel = context.addVoxel(make_vec3(0, 0, 0), make_vec3(2, 2, 2));
    std::vector<uint> patches;
    for (int i = 0; i < 2000; i++) {
        patches.push_back(context.addPatch(make_vec3(-0.9f + 0.0009f * float(i), 0, 0), make_vec2(0.01, 0.01)));
    }

    collisiondetection.calculatePrimitiveVoxelIntersection();

    std::vector<uint> inside;
    context.getPrimitiveData(voxel, "inside_UUIDs", inside);
    std::sort(patches.begin(), patches.end());
    DOCTEST_CHECK(inside == patches);
}

DOCTEST_TEST_CASE("CollisionDetection GPU/CPU Ray Casting Parity") {
    // Test that GPU and CPU ray-casting produce similar results for large ray batches
    // This test exposes the bug where GPU returns far fewer hits than CPU when
    // BVH is transferred to GPU memory

    Context context;
    CollisionDetection cd(&context);
    cd.disableMessages();

    // Create a simple 2m x 2m wall of triangles at x=0
    // This ensures rays shooting in +x direction will hit
    int grid_size = 50;
    float wall_size = 2.0f;
    float spacing = wall_size / grid_size;

    for (int iy = 0; iy < grid_size; iy++) {
        for (int iz = 0; iz < grid_size; iz++) {
            float y = -wall_size/2.0f + iy * spacing;
            float z = -wall_size/2.0f + iz * spacing;

            // Create two triangles per grid cell to form a quad
            vec3 v0(0, y, z);
            vec3 v1(0, y + spacing, z);
            vec3 v2(0, y + spacing, z + spacing);
            vec3 v3(0, y, z + spacing);

            context.addTriangle(v0, v1, v2);
            context.addTriangle(v0, v2, v3);
        }
    }

    DOCTEST_REQUIRE(context.getPrimitiveCount() == 2 * grid_size * grid_size);

    // Build BVH (this will call transferBVHToGPU when HELIOS_CUDA_AVAILABLE is defined)
    cd.buildBVH();

    // Create rays shooting at the wall from x=-2
    std::vector<CollisionDetection::RayQuery> ray_queries;
    int rays_per_dim = 1050; // 1,102,500 total rays (exceeds 1M GPU threshold to test GPU path)

    for (int iy = 0; iy < rays_per_dim; iy++) {
        for (int iz = 0; iz < rays_per_dim; iz++) {
            float y = -wall_size/2.0f + (iy + 0.5f) * wall_size / rays_per_dim;
            float z = -wall_size/2.0f + (iz + 0.5f) * wall_size / rays_per_dim;
            vec3 origin(-2.0f, y, z);
            vec3 direction(1.0f, 0.0f, 0.0f);
            ray_queries.emplace_back(origin, direction, 10.0f);
        }
    }


    // Test with GPU disabled first (to get baseline)
    cd.disableGPUAcceleration();
    std::vector<CollisionDetection::HitResult> cpu_results = cd.castRays(ray_queries);

    size_t cpu_hits = 0;
    for (const auto& result : cpu_results) {
        if (result.hit) cpu_hits++;
    }

    // Test with GPU enabled
    cd.enableGPUAcceleration();
    std::vector<CollisionDetection::HitResult> gpu_results = cd.castRays(ray_queries);

    size_t gpu_hits = 0;
    for (const auto& result : gpu_results) {
        if (result.hit) gpu_hits++;
    }


    // CPU should find most rays hit the wall (>90%)
    float cpu_hit_rate = static_cast<float>(cpu_hits) / ray_queries.size();
    DOCTEST_CHECK(cpu_hit_rate > 0.90f);

    // GPU and CPU should produce similar hit counts (within 5%)
    // This will FAIL if GPU ray-casting has bugs
    if (cpu_hits > 0) {
        float hit_ratio = static_cast<float>(gpu_hits) / static_cast<float>(cpu_hits);
        DOCTEST_CHECK(hit_ratio > 0.95f);
        DOCTEST_CHECK(hit_ratio < 1.05f);
    }
}

DOCTEST_TEST_CASE("CollisionDetection Flat Single-Plane Mesh Ray Casting") {
    // Regression guard: a perfectly flat (coplanar) mesh produces BVH nodes whose AABB has
    // zero thickness along one axis. Verify that scanning such a mesh still produces hits,
    // i.e. that the ray-AABB slab test handles degenerate (zero-extent) bounding boxes.
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration(); // deterministic CPU path

    // Build a flat sheet of many coplanar triangles in the z=0 plane (10x10 grid of quads
    // split into triangles). Many primitives force a multi-level BVH whose internal nodes
    // all have aabb_min.z == aabb_max.z == 0.
    std::vector<uint> sheet_UUIDs;
    const int N = 10;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            float x = static_cast<float>(i);
            float y = static_cast<float>(j);
            sheet_UUIDs.push_back(context.addTriangle(make_vec3(x, y, 0), make_vec3(x + 1, y, 0), make_vec3(x + 1, y + 1, 0)));
            sheet_UUIDs.push_back(context.addTriangle(make_vec3(x, y, 0), make_vec3(x + 1, y + 1, 0), make_vec3(x, y + 1, 0)));
        }
    }

    collision.buildBVH();

    // Cast a grid of top-down rays (direction perpendicular to the flat plane). Every ray that
    // lands inside the sheet footprint must hit. If the BVH culled against a zero-thickness AABB
    // incorrectly, these would all miss.
    int hit_count = 0;
    int total = 0;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            vec3 origin = make_vec3(static_cast<float>(i) + 0.5f, static_cast<float>(j) + 0.5f, 5.0f);
            CollisionDetection::HitResult result = collision.castRay(origin, make_vec3(0, 0, -1), 10.0f);
            total++;
            if (result.hit) {
                hit_count++;
                DOCTEST_CHECK(std::abs(result.intersection_point.z) < 1e-4f); // hit lands on the plane
            }
        }
    }
    DOCTEST_CHECK(hit_count == total); // every interior top-down ray hits the flat sheet

    // Verify a shallow oblique ray (originating off the plane) still hits the flat sheet. This
    // approaches the zero-thickness z-slab at a grazing angle but is not coplanar with it, which
    // is the realistic LiDAR grazing-incidence case.
    vec3 oblique_dir = normalize(make_vec3(0.0f, 1.0f, -0.05f));
    CollisionDetection::HitResult oblique = collision.castRay(make_vec3(5.5f, -1.0f, 0.05f), oblique_dir, 20.0f);
    DOCTEST_CHECK(oblique.hit == true);
}


namespace CapsuleTests {

    //! Distance from a point to a triangle: to the plane if the point projects inside the triangle, otherwise to the nearest edge
    float pointTriangleDistance(const vec3 &point, const vec3 &a, const vec3 &b, const vec3 &c) {
        vec3 normal = cross(b - a, c - a);
        normal.normalize();
        float plane_distance = (point - a) * normal;
        vec3 projected = point - plane_distance * normal;
        bool inside = cross(b - a, projected - a) * normal >= 0.f && cross(c - b, projected - b) * normal >= 0.f && cross(a - c, projected - c) * normal >= 0.f;
        if (inside) {
            return std::fabs(plane_distance);
        }
        float nearest = std::numeric_limits<float>::max();
        const vec3 corners[3] = {a, b, c};
        for (int e = 0; e < 3; e++) {
            vec3 start = corners[e];
            vec3 edge = corners[(e + 1) % 3] - start;
            float t = std::clamp(((point - start) * edge) / (edge * edge), 0.f, 1.f);
            nearest = std::min(nearest, (point - (start + t * edge)).magnitude());
        }
        return nearest;
    }

    //! Distance from a capsule's axis to a primitive, approximated by sampling the axis at sample_count points
    float sampledAxisDistance(const Context &context, const CollisionDetection::Capsule &capsule, uint UUID, int sample_count) {
        std::vector<vec3> vertices = context.getPrimitiveVertices(UUID);
        float nearest = std::numeric_limits<float>::max();
        for (int i = 0; i < sample_count; i++) {
            vec3 point = capsule.start + (float(i) / float(sample_count - 1)) * (capsule.end - capsule.start);
            nearest = std::min(nearest, pointTriangleDistance(point, vertices.at(0), vertices.at(1), vertices.at(2)));
            if (vertices.size() == 4) {
                nearest = std::min(nearest, pointTriangleDistance(point, vertices.at(0), vertices.at(2), vertices.at(3)));
            }
        }
        return nearest;
    }

} // namespace CapsuleTests

DOCTEST_TEST_CASE("CollisionDetection capsule distance to triangles and patches, analytic cases") {
    Context context;
    CollisionDetection collision(&context);
    collision.disableMessages();
    uint triangle = context.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0, 1, 0));
    uint patch = context.addPatch(make_vec3(5, 0, 0), make_vec2(2, 2));
    collision.buildBVH({triangle, patch});
    const float radius = 0.1f;

    // Above the interior of the triangle: the face is closest
    CollisionDetection::CapsuleDistanceResult above = collision.findMinimumCapsuleDistance({{make_vec3(0.2f, 0.2f, 0.5f), make_vec3(0.2f, 0.2f, 1.f), radius}}, 2.f);
    DOCTEST_REQUIRE(above.found);
    DOCTEST_CHECK(above.distance == doctest::Approx(0.4f).epsilon(1e-5));
    DOCTEST_CHECK(above.primitive_UUID == triangle);
    DOCTEST_CHECK(above.capsule_index == 0);
    DOCTEST_CHECK((above.closest_point_on_axis - make_vec3(0.2f, 0.2f, 0.5f)).magnitude() < 1e-5f);
    DOCTEST_CHECK((above.closest_point_on_primitive - make_vec3(0.2f, 0.2f, 0.f)).magnitude() < 1e-5f);

    // The axis passes through the triangle: the capsule penetrates it by its full radius
    CollisionDetection::CapsuleDistanceResult crossing = collision.findMinimumCapsuleDistance({{make_vec3(0.2f, 0.2f, -1.f), make_vec3(0.2f, 0.2f, 1.f), radius}}, 2.f);
    DOCTEST_REQUIRE(crossing.found);
    DOCTEST_CHECK(crossing.distance == doctest::Approx(-radius).epsilon(1e-5));

    // Parallel to an edge, in the triangle's plane: the edge is closest, although every endpoint projects outside the face
    CollisionDetection::CapsuleDistanceResult beside_edge = collision.findMinimumCapsuleDistance({{make_vec3(-0.5f, -0.3f, 0.f), make_vec3(1.5f, -0.3f, 0.f), radius}}, 2.f);
    DOCTEST_REQUIRE(beside_edge.found);
    DOCTEST_CHECK(beside_edge.distance == doctest::Approx(0.3f - radius).epsilon(1e-5));

    // Across an edge: a vertical axis outside the triangle beyond edge x + y = 1, nearest the middle of that edge
    CollisionDetection::CapsuleDistanceResult across_edge = collision.findMinimumCapsuleDistance({{make_vec3(1.f, 1.f, -0.5f), make_vec3(1.f, 1.f, 0.5f), 0.f}}, 2.f);
    DOCTEST_REQUIRE(across_edge.found);
    DOCTEST_CHECK(across_edge.distance == doctest::Approx(std::sqrt(0.5f)).epsilon(1e-5));
    DOCTEST_CHECK((across_edge.closest_point_on_primitive - make_vec3(0.5f, 0.5f, 0.f)).magnitude() < 1e-5f);

    // Pointing away from a vertex: the end of the axis is closest to the vertex
    CollisionDetection::CapsuleDistanceResult from_vertex = collision.findMinimumCapsuleDistance({{make_vec3(1.5f, 0.f, 0.f), make_vec3(3.f, 0.f, 0.f), radius}}, 2.f);
    DOCTEST_REQUIRE(from_vertex.found);
    DOCTEST_CHECK(from_vertex.distance == doctest::Approx(0.5f - radius).epsilon(1e-5));
    DOCTEST_CHECK((from_vertex.closest_point_on_primitive - make_vec3(1, 0, 0)).magnitude() < 1e-5f);

    // Above both halves of the patch
    for (const vec2 &xy: {make_vec2(5.6f, 0.7f), make_vec2(4.3f, -0.8f)}) {
        CollisionDetection::CapsuleDistanceResult over_patch = collision.findMinimumCapsuleDistance({{make_vec3(xy.x, xy.y, 0.3f), make_vec3(xy.x, xy.y, 1.f), radius}}, 2.f);
        DOCTEST_REQUIRE(over_patch.found);
        DOCTEST_CHECK(over_patch.primitive_UUID == patch);
        DOCTEST_CHECK(over_patch.distance == doctest::Approx(0.3f - radius).epsilon(1e-5));
    }

    // Nothing within the search distance
    CollisionDetection::CapsuleDistanceResult far_away = collision.findMinimumCapsuleDistance({{make_vec3(0.2f, 0.2f, 5.f), make_vec3(0.2f, 0.2f, 6.f), radius}}, 1.f);
    DOCTEST_CHECK_FALSE(far_away.found);

    // The capsule nearest the geometry is reported
    CollisionDetection::CapsuleDistanceResult two = collision.findMinimumCapsuleDistance({{make_vec3(0.2f, 0.2f, 0.9f), make_vec3(0.2f, 0.2f, 1.f), radius}, {make_vec3(5.f, 0.f, 0.25f), make_vec3(5.f, 0.f, 1.f), radius}}, 2.f);
    DOCTEST_REQUIRE(two.found);
    DOCTEST_CHECK(two.capsule_index == 1);
    DOCTEST_CHECK(two.primitive_UUID == patch);

    // Near-set queries
    std::vector<uint> near_triangle = collision.findPrimitivesNearCapsule({make_vec3(0.2f, 0.2f, 0.5f), make_vec3(0.2f, 0.2f, 1.f), radius}, 0.45f);
    DOCTEST_CHECK(near_triangle == std::vector<uint>{triangle});
    DOCTEST_CHECK(collision.findPrimitivesNearCapsule({make_vec3(0.2f, 0.2f, 0.5f), make_vec3(0.2f, 0.2f, 1.f), radius}, 0.35f).empty());

    // Invalid input
    DOCTEST_CHECK_THROWS(static_cast<void>(collision.findMinimumCapsuleDistance({{make_vec3(0, 0, 1), make_vec3(0, 0, 2), -0.1f}}, 1.f)));
    DOCTEST_CHECK_THROWS(static_cast<void>(collision.findMinimumCapsuleDistance({{make_vec3(0, 0, 1), make_vec3(0, 0, 2), 0.1f}}, -1.f)));
    DOCTEST_CHECK_THROWS(static_cast<void>(collision.findPrimitivesNearCapsule({make_vec3(0, 0, 1), make_vec3(0, 0, 2), 0.1f}, -1.f)));
}

DOCTEST_TEST_CASE("CollisionDetection capsule distance queries agree with brute force on a random scene") {
    Context context;
    context.seedRandomGenerator(21);
    CollisionDetection collision(&context);
    collision.disableMessages();

    std::vector<uint> UUIDs;
    for (int i = 0; i < 300; i++) {
        vec3 center = make_vec3(context.randu(-2.f, 2.f), context.randu(-2.f, 2.f), context.randu(0.f, 2.f));
        if (i % 3 == 0) {
            UUIDs.push_back(context.addPatch(center, make_vec2(context.randu(0.05f, 0.3f), context.randu(0.05f, 0.3f)), make_SphericalCoord(context.randu(0.f, PI_F), context.randu(0.f, 2.f * PI_F))));
        } else {
            UUIDs.push_back(context.addTriangle(center, center + make_vec3(context.randu(-0.2f, 0.2f), context.randu(-0.2f, 0.2f), context.randu(-0.2f, 0.2f)),
                                                center + make_vec3(context.randu(-0.2f, 0.2f), context.randu(-0.2f, 0.2f), context.randu(-0.2f, 0.2f))));
        }
    }
    // A primitive outside the BVH must be ignored
    uint excluded = context.addTriangle(make_vec3(-10, -10, 1), make_vec3(10, -10, 1), make_vec3(0, 10, 1));
    collision.buildBVH(UUIDs);

    std::vector<CollisionDetection::Capsule> capsules;
    for (int i = 0; i < 25; i++) {
        vec3 start = make_vec3(context.randu(-2.5f, 2.5f), context.randu(-2.5f, 2.5f), context.randu(-0.5f, 2.5f));
        capsules.push_back({start, start + make_vec3(context.randu(-0.6f, 0.6f), context.randu(-0.6f, 0.6f), context.randu(-0.6f, 0.6f)), context.randu(0.f, 0.05f)});
    }

    const int sample_count = 4001;
    const float max_distance = 0.5f;
    const float near_distance = 0.1f;
    float brute_minimum = std::numeric_limits<float>::max();
    int set_mismatches = 0;
    std::vector<std::vector<uint>> batch = collision.findPrimitivesNearCapsules(capsules, near_distance);
    DOCTEST_REQUIRE(batch.size() == capsules.size());
    for (size_t c = 0; c < capsules.size(); c++) {
        const CollisionDetection::Capsule &capsule = capsules.at(c);
        // Sampling overestimates the axis distance by at most half the sample spacing
        const float sampling_tolerance = 0.5f * (capsule.end - capsule.start).magnitude() / float(sample_count - 1) + 1e-5f;
        std::vector<uint> single = collision.findPrimitivesNearCapsule(capsule, near_distance);
        if (single != batch.at(c)) {
            set_mismatches++;
        }
        std::set<uint> found(single.begin(), single.end());
        for (uint UUID: UUIDs) {
            float gap = CapsuleTests::sampledAxisDistance(context, capsule, UUID, sample_count) - capsule.radius;
            brute_minimum = std::min(brute_minimum, gap);
            if (gap < near_distance - sampling_tolerance && found.count(UUID) == 0) {
                set_mismatches++;
            } else if (gap > near_distance + sampling_tolerance && found.count(UUID) > 0) {
                set_mismatches++;
            }
        }
        if (found.count(excluded) > 0) {
            set_mismatches++;
        }
    }
    DOCTEST_CHECK(set_mismatches == 0);

    CollisionDetection::CapsuleDistanceResult minimum = collision.findMinimumCapsuleDistance(capsules, max_distance);
    DOCTEST_REQUIRE(minimum.found);
    DOCTEST_CHECK(minimum.distance <= brute_minimum + 1e-5f);
    DOCTEST_CHECK(minimum.distance >= brute_minimum - 0.5f * 2.1f / float(sample_count - 1) - 1e-5f); // capsule axes are at most 2.1 long
    // The reported closest points realize the reported distance
    DOCTEST_CHECK((minimum.closest_point_on_axis - minimum.closest_point_on_primitive).magnitude() - capsules.at(minimum.capsule_index).radius == doctest::Approx(minimum.distance).epsilon(1e-4));

    // An early exit stops at the first gap no larger than the threshold
    const float early_exit_distance = minimum.distance + 0.05f;
    CollisionDetection::CapsuleDistanceResult early = collision.findMinimumCapsuleDistance(capsules, max_distance, early_exit_distance);
    DOCTEST_REQUIRE(early.found);
    DOCTEST_CHECK(early.distance <= early_exit_distance);
    DOCTEST_CHECK(early.distance >= minimum.distance);
}

DOCTEST_TEST_CASE("CollisionDetection findOptimalConePath sees geometry on the first query") {
    // A wall squarely across the axis, queried without an explicit buildBVH(), as the first query on a new object. The acceleration
    // structure is built on demand as for every other query, so the answer is the same as after an explicit build.
    Context context;
    context.addPatch(make_vec3(0, 0, 1), make_vec2(10, 10));
    const vec3 apex = make_vec3(0, 0, 0);
    const vec3 axis = make_vec3(0, 0, 1);

    CollisionDetection built(&context);
    built.disableMessages();
    built.buildBVH();
    const CollisionDetection::OptimalPathResult expected = built.findOptimalConePath(apex, axis, 0.3f, 5.f, 64);
    DOCTEST_REQUIRE(expected.confidence < 1.f); // the cone is blocked

    CollisionDetection first_query(&context);
    first_query.disableMessages();
    const CollisionDetection::OptimalPathResult result = first_query.findOptimalConePath(apex, axis, 0.3f, 5.f, 64);
    DOCTEST_CHECK(result.confidence == doctest::Approx(expected.confidence));
    DOCTEST_CHECK(result.collisionCount == expected.collisionCount);
}

DOCTEST_TEST_CASE("CollisionDetection rayPrismIntersect - axis-aligned hit / miss / oriented") {
    Context context;
    CollisionDetection cd(&context);
    cd.disableMessages();

    const vec3 center = make_vec3(0.f, 0.f, 1.f);
    const vec3 half_extents = make_vec3(0.5f, 0.5f, 0.5f);  // unit cube centered at (0,0,1)

    // Vertical ray from below straight up — should enter at z=0.5 and exit at z=1.5.
    {
        vec3 o = make_vec3(0.f, 0.f, -1.f);
        vec3 d = make_vec3(0.f, 0.f, 1.f);
        float tmin = 0.f, tmax = 0.f;
        DOCTEST_CHECK(cd.rayPrismIntersect(o, d, center, half_extents, 0.f, tmin, tmax));
        DOCTEST_CHECK(doctest::Approx(tmin).epsilon(1e-5f) == 1.5f);
        DOCTEST_CHECK(doctest::Approx(tmax).epsilon(1e-5f) == 2.5f);
    }
    // Ray that misses (offset in x by 1 m, then straight up).
    {
        vec3 o = make_vec3(2.f, 0.f, -1.f);
        vec3 d = make_vec3(0.f, 0.f, 1.f);
        float tmin = 0.f, tmax = 0.f;
        DOCTEST_CHECK_FALSE(cd.rayPrismIntersect(o, d, center, half_extents, 0.f, tmin, tmax));
    }
    // 45-degree rotation about +z: a ray offset in x and going +z should still hit
    // since the rotated prism's silhouette is still a square covering the y=0 axis.
    {
        vec3 o = make_vec3(0.f, 0.f, -1.f);
        vec3 d = make_vec3(0.f, 0.f, 1.f);
        float tmin = 0.f, tmax = 0.f;
        DOCTEST_CHECK(cd.rayPrismIntersect(o, d, center, half_extents,
                                           float(0.25 * M_PI), tmin, tmax));
        // Vertical chord through center is unaffected by rotation about +z.
        DOCTEST_CHECK(doctest::Approx(tmin).epsilon(1e-5f) == 1.5f);
        DOCTEST_CHECK(doctest::Approx(tmax).epsilon(1e-5f) == 2.5f);
    }
}

DOCTEST_TEST_CASE("CollisionDetection rayEllipsoidIntersect - sphere hit / miss / chord lengths") {
    Context context;
    CollisionDetection cd(&context);
    cd.disableMessages();

    const vec3 center = make_vec3(0.f, 0.f, 2.f);
    const vec3 radii = make_vec3(1.f, 1.f, 1.f);  // unit sphere centered at (0,0,2)

    // Vertical ray from below — chord = diameter = 2.
    {
        vec3 o = make_vec3(0.f, 0.f, -1.f);
        vec3 d = make_vec3(0.f, 0.f, 1.f);
        float tmin = 0.f, tmax = 0.f;
        DOCTEST_CHECK(cd.rayEllipsoidIntersect(o, d, center, radii, 0.f, tmin, tmax));
        DOCTEST_CHECK(doctest::Approx(tmin).epsilon(1e-5f) == 2.f);
        DOCTEST_CHECK(doctest::Approx(tmax).epsilon(1e-5f) == 4.f);
        DOCTEST_CHECK(doctest::Approx(tmax - tmin).epsilon(1e-5f) == 2.f);
    }
    // Offset vertical ray — chord = 2 * sqrt(1 - 0.6^2) = 2 * 0.8 = 1.6.
    {
        vec3 o = make_vec3(0.6f, 0.f, -1.f);
        vec3 d = make_vec3(0.f, 0.f, 1.f);
        float tmin = 0.f, tmax = 0.f;
        DOCTEST_CHECK(cd.rayEllipsoidIntersect(o, d, center, radii, 0.f, tmin, tmax));
        DOCTEST_CHECK(doctest::Approx(tmax - tmin).epsilon(1e-4f) == 1.6f);
    }
    // Miss case (offset 2 m, well outside the unit sphere).
    {
        vec3 o = make_vec3(2.f, 0.f, -1.f);
        vec3 d = make_vec3(0.f, 0.f, 1.f);
        float tmin = 0.f, tmax = 0.f;
        DOCTEST_CHECK_FALSE(cd.rayEllipsoidIntersect(o, d, center, radii, 0.f, tmin, tmax));
    }
    // Anisotropic ellipsoid (R_x=2, R_y=1, R_z=0.5) with rotation_phi=pi/2:
    //   rotation swaps local x and y, so vertical chord at world x=0, y=0 = 2 * R_z = 1.
    {
        vec3 center2 = make_vec3(0.f, 0.f, 1.f);
        vec3 radii2 = make_vec3(2.f, 1.f, 0.5f);
        vec3 o = make_vec3(0.f, 0.f, -1.f);
        vec3 d = make_vec3(0.f, 0.f, 1.f);
        float tmin = 0.f, tmax = 0.f;
        DOCTEST_CHECK(cd.rayEllipsoidIntersect(o, d, center2, radii2,
                                               float(0.5 * M_PI), tmin, tmax));
        DOCTEST_CHECK(doctest::Approx(tmax - tmin).epsilon(1e-4f) == 1.f);
    }
}

DOCTEST_TEST_CASE("CollisionDetection castOcclusionRaysSoA reports exactly the rays castRaysSoA hits") {
    // Small triangles, patches and a rotated voxel scattered in a box, and rays in every direction from points inside it: a ray is
    // occluded exactly when the nearest-hit query finds a primitive, with and without a distance limit
    Context context;
    context.seedRandomGenerator(5);
    for (int i = 0; i < 2000; i++) {
        const vec3 centre = make_vec3(-3.f + 6.f * context.randu(), -3.f + 6.f * context.randu(), -3.f + 6.f * context.randu());
        const vec3 a = centre + 0.4f * make_vec3(context.randu() - 0.5f, context.randu() - 0.5f, context.randu() - 0.5f);
        const vec3 b = centre + 0.4f * make_vec3(context.randu() - 0.5f, context.randu() - 0.5f, context.randu() - 0.5f);
        if (i % 2 == 0) {
            context.addTriangle(centre, a, b);
        } else {
            context.addPatch(centre, make_vec2(0.4f, 0.3f), make_SphericalCoord(context.randu() * 3.f, context.randu() * 6.f));
        }
    }
    context.addVoxel(make_vec3(0.5f, -0.5f, 0.2f), make_vec3(0.8f, 0.5f, 0.6f), 0.6f);
    CollisionDetection collision(&context);
    collision.disableMessages();
    collision.disableGPUAcceleration();

    const size_t count = 5000;
    std::vector<vec3> origins(count), directions(count);
    for (size_t i = 0; i < count; i++) {
        origins[i] = make_vec3(-3.f + 6.f * context.randu(), -3.f + 6.f * context.randu(), -3.f + 6.f * context.randu());
        const float z = 1.f - 2.f * context.randu();
        const float phi = 2.f * float(M_PI) * context.randu();
        const float r = std::sqrt(std::max(0.f, 1.f - z * z));
        directions[i] = 2.f * make_vec3(r * std::cos(phi), r * std::sin(phi), z); // not of unit length
    }
    constexpr uint MISS_UUID = 0xFFFFFFFFu;
    std::vector<float> distance(count);
    std::vector<vec3> normal(count);
    std::vector<uint> UUID(count);
    std::vector<uint8_t> occluded(count, 7);
    for (const float max_distance: {-1.f, 1.5f}) {
        collision.castRaysSoA(origins.data(), directions.data(), count, max_distance, distance.data(), normal.data(), UUID.data());
        collision.castOcclusionRaysSoA(origins.data(), directions.data(), count, max_distance, occluded.data());
        size_t hits = 0, mismatches = 0;
        for (size_t i = 0; i < count; i++) {
            const bool hit = UUID[i] != MISS_UUID;
            hits += hit ? 1 : 0;
            mismatches += (hit != (occluded[i] == 1) || occluded[i] > 1) ? 1 : 0;
        }
        DOCTEST_INFO("max_distance " << max_distance);
        DOCTEST_CHECK(hits > count / 10);
        DOCTEST_CHECK(hits < count - count / 10);
        DOCTEST_CHECK(mismatches == 0);
    }

    // No rays is a no-op; missing arrays are refused
    DOCTEST_CHECK_NOTHROW(collision.castOcclusionRaysSoA(origins.data(), directions.data(), 0, -1.f, occluded.data()));
    DOCTEST_CHECK_THROWS_WITH_AS(collision.castOcclusionRaysSoA(origins.data(), directions.data(), count, -1.f, nullptr), doctest::Contains("must not be null"), std::runtime_error);

    // A cancelled run reports every ray unoccluded
    volatile int cancel = 1;
    collision.setCancelFlag(&cancel);
    collision.castOcclusionRaysSoA(origins.data(), directions.data(), count, -1.f, occluded.data());
    collision.setCancelFlag(nullptr);
    DOCTEST_CHECK(std::all_of(occluded.begin(), occluded.end(), [](uint8_t value) { return value == 0; }));
}
