/** \file "CollisionDetection.cpp" Source file for collision detection plugin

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
#include <atomic>
#include <functional>
#include <limits>
#include <queue>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef HELIOS_CUDA_AVAILABLE
#include <cuda_runtime.h>
#endif

using namespace helios;
using namespace helios::collision;

#ifdef HELIOS_CUDA_AVAILABLE
// GPU BVH node structure (must match the one in .cu file)
struct GPUBVHNode {
    float3 aabb_min, aabb_max;
    unsigned int left_child, right_child;
    unsigned int primitive_start, primitive_count;
    unsigned int is_leaf, padding;
};

// External CUDA functions
void launchBVHBoxQueryCount(void *d_nodes, unsigned int *d_primitive_indices, void *d_primitive_aabb_min, void *d_primitive_aabb_max, const float *h_query_aabb_min, const float *h_query_aabb_max, int num_queries, unsigned int *h_hit_counts);
void launchBVHBoxQueryFill(void *d_nodes, unsigned int *d_primitive_indices, void *d_primitive_aabb_min, void *d_primitive_aabb_max, const float *h_query_aabb_min, const float *h_query_aabb_max, int num_queries,
                           const unsigned long long *h_hit_offsets, unsigned long long total_hits, unsigned int *h_hits);
void launchMarkPrimitivesDeleted(int *d_primitive_types, const unsigned int *h_positions, int count);
bool probeCollisionDetectionKernels();
// Warp-efficient GPU kernels
void launchWarpEfficientBVH(void *h_bvh_soa_gpu, unsigned int *h_primitive_indices, int primitive_count, float *h_primitive_aabb_min, float *h_primitive_aabb_max, float *h_ray_origins, float *h_ray_directions, float *h_ray_max_distances,
                            int num_rays, unsigned int *h_results, unsigned int *h_result_counts, int max_results_per_ray);

// Helper function to convert helios::vec3 to float3
inline float3 heliosVecToFloat3(const helios::vec3 &v) {
    return make_float3(v.x, v.y, v.z);
}
#endif

CollisionDetection::CollisionDetection(helios::Context *a_context) {

    if (a_context == nullptr) {
        helios_runtime_error("ERROR (CollisionDetection::CollisionDetection): Context is null");
    }

    context = a_context;
    printmessages = true;

#ifdef HELIOS_CUDA_AVAILABLE
    gpu_acceleration_enabled = isGPUAvailable();
#else
    gpu_acceleration_enabled = false;
#endif

    // Initialize GPU memory pointers
    d_bvh_nodes = nullptr;
    d_primitive_indices = nullptr;
    d_primitive_aabb_min = nullptr;
    d_primitive_aabb_max = nullptr;
    d_primitive_types = nullptr;
    d_primitive_vertices = nullptr;
    d_vertex_offsets = nullptr;
    d_mask_data = nullptr;
    d_mask_offsets = nullptr;
    d_mask_sizes = nullptr;
    d_mask_IDs = nullptr;
    d_uv_data = nullptr;
    d_uv_IDs = nullptr;
    d_gpu_has_masks = false;
    d_gpu_node_count = 0;
    d_gpu_primitive_count = 0;
    d_gpu_total_vertex_count = 0;
    gpu_memory_allocated = false;
    bvh_generation = 0;
    gpu_resident_bvh_generation = 0;
    gpu_deletion_check_revision = std::numeric_limits<uint64_t>::max();

    // Initialize BVH caching variables
    bvh_dirty = true;
    soa_dirty = true; // SoA needs initial build
    automatic_bvh_rebuilds = true; // Default: allow automatic rebuilds
    context_primitive_count_at_build = 0;
    geometry_revision_at_last_check = std::numeric_limits<uint64_t>::max(); // no check has been made yet
    primitive_count_at_last_check = 0;

    // Initialize hierarchical BVH variables
    hierarchical_bvh_enabled = false;
    static_bvh_valid = false;

    // Initialize tree-based BVH variables
    tree_based_bvh_enabled = false;
    tree_isolation_distance = 5.0f; // Default 5 meter isolation distance
    obstacle_spatial_grid_initialized = false;

// Issue warning if OpenMP not available
#ifndef _OPENMP
    static bool openmp_warning_issued = false;
    if (printmessages && !openmp_warning_issued) {
        std::cout << "WARNING (CollisionDetection): OpenMP not available. Using serial CPU implementation. "
                  << "Performance will be significantly slower. Consider installing OpenMP for parallel execution." << std::endl;
        openmp_warning_issued = true;
    }
#endif

    // Initialize grid parameters
    grid_center = make_vec3(0, 0, 0);
    grid_size = make_vec3(1, 1, 1);
    grid_divisions = helios::make_int3(1, 1, 1);

    // Initialize voxel data parameters
    voxel_data_initialized = false;
    voxel_grid_center = make_vec3(0, 0, 0);
    voxel_grid_size = make_vec3(1, 1, 1);
    voxel_grid_divisions = helios::make_int3(1, 1, 1);
    use_flat_arrays = false; // Default to false, enabled during initialization

    // Initialize spatial optimization parameters
    max_collision_distance = 10.0f; // Default 10 meter maximum distance
}

CollisionDetection::~CollisionDetection() {
#ifdef HELIOS_CUDA_AVAILABLE
    freeGPUMemory();
#endif
}

std::vector<uint> CollisionDetection::findCollisions(uint UUID, bool allow_spatial_culling) {
    return findCollisions(std::vector<uint>{UUID}, allow_spatial_culling);
}

std::vector<uint> CollisionDetection::findCollisions(const std::vector<uint> &UUIDs, bool allow_spatial_culling) {

    helios::WarningAggregator warnings;
    warnings.setEnabled(printmessages);

    if (UUIDs.empty()) {
        warnings.addWarning("no_uuids_provided", "No UUIDs provided");
        warnings.report(std::cerr);
        return {};
    }

    // Validate UUIDs - throw exception if any are invalid
    std::vector<uint> valid_UUIDs;
    for (uint uuid: UUIDs) {
        if (context->doesPrimitiveExist(uuid)) {
            valid_UUIDs.push_back(uuid);
        } else {
            helios_runtime_error("ERROR (CollisionDetection::findCollisions): Invalid UUID " + std::to_string(uuid) + " provided");
        }
    }

    // Automatically rebuild BVH if geometry has changed or BVH is empty
    ensureBVHCurrent();

    return findOverlappingPrimitives(valid_UUIDs);
}

std::vector<uint> CollisionDetection::findCollisions(const std::vector<uint> &primitive_UUIDs, const std::vector<uint> &object_IDs, bool allow_spatial_culling) {

    helios::WarningAggregator warnings;
    warnings.setEnabled(printmessages);

    if (primitive_UUIDs.empty() && object_IDs.empty()) {
        warnings.addWarning("no_inputs_provided", "No UUIDs or object IDs provided");
        warnings.report(std::cerr);
        return {};
    }

    // Expand object IDs to their constituent primitive UUIDs
    std::vector<uint> all_test_UUIDs = primitive_UUIDs;

    for (uint ObjID: object_IDs) {
        if (!context->doesObjectExist(ObjID)) {
            helios_runtime_error("ERROR (CollisionDetection::findCollisions): Object ID " + std::to_string(ObjID) + " does not exist");
        }

        std::vector<uint> object_UUIDs = context->getObjectPrimitiveUUIDs(ObjID);
        all_test_UUIDs.insert(all_test_UUIDs.end(), object_UUIDs.begin(), object_UUIDs.end());
    }

    return findCollisions(all_test_UUIDs, allow_spatial_culling);
}

std::vector<uint> CollisionDetection::findCollisions(const std::vector<uint> &query_UUIDs, const std::vector<uint> &query_object_IDs, const std::vector<uint> &target_UUIDs, const std::vector<uint> &target_object_IDs, bool allow_spatial_culling) {

    helios::WarningAggregator warnings;
    warnings.setEnabled(printmessages);

    if (query_UUIDs.empty() && query_object_IDs.empty()) {
        warnings.addWarning("no_query_inputs", "No query UUIDs or object IDs provided");
        warnings.report(std::cerr);
        return {};
    }

    // Expand query objects to their constituent primitive UUIDs
    std::vector<uint> all_query_UUIDs = query_UUIDs;

    for (uint ObjID: query_object_IDs) {
        if (!context->doesObjectExist(ObjID)) {
            helios_runtime_error("ERROR (CollisionDetection::findCollisions): Query object ID " + std::to_string(ObjID) + " does not exist");
        }

        std::vector<uint> object_UUIDs = context->getObjectPrimitiveUUIDs(ObjID);
        all_query_UUIDs.insert(all_query_UUIDs.end(), object_UUIDs.begin(), object_UUIDs.end());
    }

    // Validate query UUIDs
    if (!validateUUIDs(all_query_UUIDs)) {
        helios_runtime_error("ERROR (CollisionDetection::findCollisions): One or more invalid query UUIDs provided");
    }

    // Build restricted BVH if target geometry is specified
    std::unordered_set<uint> target_filter; // when non-empty, the BVH holds more than the targets and hits are filtered to these

    if (target_UUIDs.empty() && target_object_IDs.empty()) {
        // Use all geometry in context as target
        ensureBVHCurrent();
    } else {
        // Build restricted BVH with only target geometry
        std::vector<uint> all_target_UUIDs = target_UUIDs;

        for (uint ObjID: target_object_IDs) {
            if (!context->doesObjectExist(ObjID)) {
                helios_runtime_error("ERROR (CollisionDetection::findCollisions): Target object ID " + std::to_string(ObjID) + " does not exist");
            }

            std::vector<uint> object_UUIDs = context->getObjectPrimitiveUUIDs(ObjID);
            all_target_UUIDs.insert(all_target_UUIDs.end(), object_UUIDs.begin(), object_UUIDs.end());
        }

        // OPTIMIZATION: with tree-based culling, drop targets that cannot collide with any query primitive because their
        // bounding box does not overlap the bounding box of the whole query. This only narrows the search; it never
        // changes which collisions are reported.
        if (tree_based_bvh_enabled && allow_spatial_culling && !all_query_UUIDs.empty() && !all_target_UUIDs.empty()) {
            vec3 query_min, query_max;
            context->getPrimitiveBoundingBox(all_query_UUIDs, query_min, query_max);

            std::vector<uint> overlapping_targets;
            for (uint target_UUID: all_target_UUIDs) {
                if (!context->doesPrimitiveExist(target_UUID)) {
                    overlapping_targets.push_back(target_UUID); // left for the validation below to report
                    continue;
                }
                vec3 target_min, target_max;
                context->getPrimitiveBoundingBox(target_UUID, target_min, target_max);
                if (target_min.x <= query_max.x && target_max.x >= query_min.x && target_min.y <= query_max.y && target_max.y >= query_min.y && target_min.z <= query_max.z && target_max.z >= query_min.z) {
                    overlapping_targets.push_back(target_UUID);
                }
            }
            all_target_UUIDs = overlapping_targets;
            if (all_target_UUIDs.empty()) {
                // No target can be reached. Returning here matters: an empty target list below would leave the BVH as
                // it is and search whatever geometry it currently holds.
                warnings.report(std::cerr);
                return {};
            }
        }

        // Validate target UUIDs
        if (!all_target_UUIDs.empty() && !validateUUIDs(all_target_UUIDs)) {
            helios_runtime_error("ERROR (CollisionDetection::findCollisions): One or more invalid target UUIDs provided");
        }

        // When automatic rebuilds keep the BVH current and it already holds every target, search it as it is and keep
        // only the hits on targets. Narrowing the BVH to the targets instead costs a rebuild now and another one (over
        // all geometry) at the next query that needs everything. With automatic rebuilds disabled the BVH may be stale,
        // so the targets are rebuilt below as before, which picks up their current positions.
        if (automatic_bvh_rebuilds && !all_target_UUIDs.empty()) {
            ensureBVHCurrent();
            const bool bvh_holds_all_targets = !bvh_nodes.empty() && std::all_of(all_target_UUIDs.begin(), all_target_UUIDs.end(), [this](uint UUID) { return last_bvh_geometry.find(UUID) != last_bvh_geometry.end(); });
            if (bvh_holds_all_targets) {
                target_filter.insert(all_target_UUIDs.begin(), all_target_UUIDs.end());
            }
        }

        // Build BVH with only the target geometry (with caching). This narrowing is scoped to this query: it is
        // recorded as query-scoped so that the next query needing all geometry (an unrestricted findCollisions(),
        // a castRay() with no targets, ...) widens the BVH again instead of inheriting the target-only BVH.
        if (!all_target_UUIDs.empty() && target_filter.empty()) {
            // A BVH that already holds exactly the targets is left alone (the same test updateBVH() returns early on),
            // and must not be marked query-scoped either: that would let the next all-geometry query widen away an
            // explicit buildBVH(subset) restriction over these same primitives.
            const std::set<uint> target_geometry(all_target_UUIDs.begin(), all_target_UUIDs.end());
            if (bvh_dirty || target_geometry != last_bvh_geometry) {
                if (!bvh_restriction_query_scoped) {
                    // Remember an explicit restriction this query is about to replace, so that widening restores it.
                    query_scope_restores_explicit_restriction = bvh_geometry_restricted;
                    explicit_excluded_geometry_before_query = bvh_geometry_restricted ? bvh_excluded_geometry : std::set<uint>();
                }
                // Marked after the update in every case: updateBVH() may have narrowed the BVH through the incremental
                // path, which does not go through buildBVH() and so does not record the restriction itself. That
                // includes an update that throws after narrowing (a failed GPU upload), so that the next all-geometry
                // query still widens the BVH.
                try {
                    updateBVH(all_target_UUIDs, false); // Use caching logic instead of direct rebuild
                } catch (...) {
                    bvh_restriction_query_scoped = true;
                    throw;
                }
                bvh_restriction_query_scoped = true;
            }
        }
    }

    std::vector<uint> all_collisions = findOverlappingPrimitives(all_query_UUIDs);

    // Keep only hits on targets when the BVH holds more than the targets
    if (!target_filter.empty()) {
        all_collisions.erase(std::remove_if(all_collisions.begin(), all_collisions.end(), [&target_filter](uint hit) { return target_filter.find(hit) == target_filter.end(); }), all_collisions.end());
    }

    warnings.report(std::cerr);
    return all_collisions;
}

void CollisionDetection::buildBVH(const std::vector<uint> &UUIDs) {

    // Create warning aggregator
    helios::WarningAggregator warnings;
    warnings.setEnabled(printmessages);

    std::vector<uint> primitives_to_include;

    if (UUIDs.empty()) {
        // Include all primitives in context
        primitives_to_include = context->getAllUUIDs();
    } else {
        primitives_to_include = UUIDs;
    }


    if (primitives_to_include.empty()) {
        // Nothing to build over (e.g., all geometry was deleted). Clear the BVH rather than keep the previous one.
        warnings.addWarning("no_primitives_for_bvh", "No primitives found to build BVH");
        warnings.report(std::cerr);
        clearBVH();
        bvh_geometry_restricted = false;
        bvh_restriction_query_scoped = false;
        bvh_excluded_geometry.clear();
        return;
    }

    // Validate UUIDs - throw exception if any are invalid (only when specific UUIDs are provided)
    std::vector<uint> valid_primitives;
    if (!UUIDs.empty()) {
        // When specific UUIDs are provided, they must all be valid
        for (uint uuid: primitives_to_include) {
            if (context->doesPrimitiveExist(uuid)) {
                valid_primitives.push_back(uuid);
            } else {
                helios_runtime_error("ERROR (CollisionDetection::buildBVH): Invalid UUID " + std::to_string(uuid) + " provided");
            }
        }
    } else {
        // When no specific UUIDs provided (use all), filter out invalid ones
        for (uint uuid: primitives_to_include) {
            if (context->doesPrimitiveExist(uuid)) {
                valid_primitives.push_back(uuid);
            } else {
                warnings.addWarning("invalid_uuid_skipped", "Skipping invalid UUID " + std::to_string(uuid));
            }
        }

        if (valid_primitives.empty()) {
            warnings.addWarning("no_valid_primitives_after_filtering", "No valid primitives found after filtering");
            warnings.report(std::cerr);
            clearBVH();
            bvh_geometry_restricted = false;
            bvh_restriction_query_scoped = false;
            bvh_excluded_geometry.clear();
            return;
        }
    }

    primitives_to_include = valid_primitives;

    // Check if the primitive set has actually changed before clearing cache
    std::set<uint> new_primitive_set(primitives_to_include.begin(), primitives_to_include.end());
    std::set<uint> old_primitive_set(primitive_indices.begin(), primitive_indices.end());

    bool primitive_set_changed = (new_primitive_set != old_primitive_set);

    if (primitive_set_changed) {
        // The ray-cast cache is keyed by UUID and its entries stay valid when a primitive leaves the BVH, so switching
        // between restricted and unrestricted builds keeps it; the dense cache built from it reads any missing BVH
        // primitive from the Context. Only entries for primitives that no longer exist are dropped. (Entries for moved
        // primitives are dropped individually below.)
        for (auto it = primitive_cache.begin(); it != primitive_cache.end();) {
            if (context->doesPrimitiveExist(it->first)) {
                ++it;
            } else {
                it = primitive_cache.erase(it);
            }
        }
    }

    // Clear existing BVH
    bvh_nodes.clear();
    primitive_indices.clear();

    // Copy primitives to indices array
    primitive_indices = primitives_to_include;

    // Pre-allocate BVH nodes to avoid excessive resizing
    // For N primitives, we need at most 2*N-1 nodes for a complete binary tree
    size_t max_nodes = std::max(size_t(1), 2 * primitives_to_include.size());
    bvh_nodes.clear();
    bvh_nodes.resize(max_nodes); // Pre-allocate ALL nodes at once to avoid any resizing
    next_available_node_index = 1; // Track next available node (0 is root)

    // OPTIMIZATION: Pre-cache bounding boxes with dirty flagging to avoid repeated expensive calculations
    // Only clear cache for primitives that no longer exist or are dirty
    std::unordered_set<uint> current_primitives(primitives_to_include.begin(), primitives_to_include.end());

    // Remove cached entries for primitives that no longer exist
    auto cache_it = primitive_aabbs_cache.begin();
    while (cache_it != primitive_aabbs_cache.end()) {
        if (current_primitives.find(cache_it->first) == current_primitives.end()) {
            primitive_transform_fingerprints.erase(cache_it->first);
            cache_it = primitive_aabbs_cache.erase(cache_it);
        } else {
            ++cache_it;
        }
    }

    // Refresh the bounding box of every primitive whose geometry changed since it was last recorded. A primitive
    // that was moved, rotated or scaled keeps its UUID and stays in primitive_aabbs_cache, so without this its stale
    // build-time AABB would be reused forever and the BVH would bound the geometry's OLD position. The comparison is
    // against a fingerprint of the recorded transformation matrix rather than the Context dirty flag: the flag is
    // sticky until the user clears it and is also raised by non-geometric edits, so it would force a recompute of
    // every primitive on every build, while the fingerprint identifies exactly the primitives that moved.
    bool static_geometry_changed = false; // whether a primitive of the cached static subtree needs a new bounding box
    for (uint UUID: primitives_to_include) {
        if (!context->doesPrimitiveExist(UUID)) {
            continue; // Skip invalid primitive
        }

        uint64_t current_transform_fingerprint = 0;
        const bool moved = primitiveTransformChanged(UUID, current_transform_fingerprint);
        const bool needs_update = moved || (primitive_aabbs_cache.find(UUID) == primitive_aabbs_cache.end()) || (dirty_primitive_cache.find(UUID) != dirty_primitive_cache.end());

        if (needs_update && static_geometry_cache.find(UUID) != static_geometry_cache.end()) {
            static_geometry_changed = true;
        }
        if (needs_update) {
            vec3 aabb_min, aabb_max;
            context->getPrimitiveBoundingBox(UUID, aabb_min, aabb_max);
            primitive_aabbs_cache[UUID] = {aabb_min, aabb_max};
            primitive_transform_fingerprints[UUID] = current_transform_fingerprint;
            dirty_primitive_cache.erase(UUID); // Mark as clean
        }
        if (moved) {
            // The ray-cast vertex cache holds this primitive's vertices at the position it had when first cached.
            // Drop just this entry so the next ray cast re-reads the current vertices; the rest of the cache is kept.
            primitive_cache.erase(UUID);
        }
    }

    // In hierarchical mode, primitives given to setStaticGeometry() go in a separately cached subtree that is rebuilt
    // only when the static geometry changes; the rest (the dynamic geometry) is rebuilt every time.
    std::vector<uint> static_primitives;
    std::vector<uint> dynamic_primitives;
    if (hierarchical_bvh_enabled && !static_geometry_cache.empty()) {
        for (uint UUID: primitives_to_include) {
            if (static_geometry_cache.find(UUID) != static_geometry_cache.end()) {
                static_primitives.push_back(UUID);
            } else {
                dynamic_primitives.push_back(UUID);
            }
        }
    }

    if (!static_primitives.empty() && !dynamic_primitives.empty()) {
        assembleHierarchicalBVH(static_primitives, dynamic_primitives, static_geometry_changed);
    } else {
        // Build BVH recursively starting from root
        buildBVHRecursive(0, 0, primitive_indices.size(), 0);

        // Resize to actual nodes used (much more efficient than shrink_to_fit)
        bvh_nodes.resize(next_available_node_index);
    }
    bvh_generation++;

    // Clear any stale optimized structures since we just rebuilt the BVH
    // They will be rebuilt on demand by ensureOptimizedBVH() when needed
    bvh_nodes_soa.clear();
    bvh_nodes_soa.node_count = 0;

    // The dense, BVH-leaf-ordered primitive cache is keyed by primitive_indices order, which buildBVHRecursive
    // just reordered (even if the primitive set is unchanged and primitive_cache was kept). Drop it so the next
    // ray cast rebuilds it in the new order via ensurePrimitiveCacheCurrent().
    primitive_cache_dense.clear();

    // Update internal tracking - record what we have processed
    // This allows us to avoid redundant rebuilds until user marks geometry clean
    std::vector<uint> context_deleted_uuids = context->getDeletedUUIDs();

    // Track ALL primitives that are now in the BVH, not just dirty ones
    // This ensures isBVHValid() works correctly when new geometry is added
    last_processed_uuids.clear();
    last_processed_uuids.insert(primitives_to_include.begin(), primitives_to_include.end());

    last_processed_deleted_uuids.clear();
    last_processed_deleted_uuids.insert(context_deleted_uuids.begin(), context_deleted_uuids.end());

    // Update BVH geometry tracking for caching
    last_bvh_geometry.clear();
    last_bvh_geometry.insert(primitives_to_include.begin(), primitives_to_include.end());

    // Record whether this build was restricted to a caller-specified subset, and which primitives that subset
    // deliberately left out. ensureBVHCurrent() consults these so an automatic rebuild keeps excluding exactly the
    // same primitives instead of silently widening the BVH to all geometry.
    bvh_geometry_restricted = !UUIDs.empty();
    bvh_restriction_query_scoped = false; // a query that narrows the BVH re-marks it after this returns
    bvh_excluded_geometry.clear();
    if (bvh_geometry_restricted) {
        for (uint uuid: context->getAllUUIDs()) {
            if (new_primitive_set.find(uuid) == new_primitive_set.end()) {
                bvh_excluded_geometry.insert(uuid);
            }
        }
    }

    // Context primitive count this build accounts for, so ensureBVHCurrent() notices geometry added or deleted even after
    // Context::markGeometryClean() has emptied the dirty and deleted lists
    context_primitive_count_at_build = context->getPrimitiveCount();

    bvh_dirty = false;
    soa_dirty = true; // SoA needs rebuild after BVH change

    // Transfer to GPU if acceleration is enabled. This comes after the bookkeeping above so that, if the upload fails,
    // the records still describe the host BVH just built and later queries rebuild or widen it correctly.
#ifdef HELIOS_CUDA_AVAILABLE
    if (gpu_acceleration_enabled) {
        transferBVHToGPU();
    }
#endif

    // Report aggregated warnings
    warnings.report(std::cerr);
}

void CollisionDetection::clearBVH() {
    bvh_nodes.clear();
    primitive_indices.clear();
    primitive_cache.clear();
    primitive_cache_dense.clear();
    bvh_nodes_soa.clear();
    bvh_nodes_soa.node_count = 0;
#ifdef HELIOS_CUDA_AVAILABLE
    freeGPUMemory(); // the device copy would otherwise keep answering findCollisions() with the old geometry
#endif

    last_processed_uuids.clear();
    last_bvh_geometry.clear();
    std::vector<uint> context_deleted_uuids = context->getDeletedUUIDs();
    last_processed_deleted_uuids.clear();
    last_processed_deleted_uuids.insert(context_deleted_uuids.begin(), context_deleted_uuids.end());
    context_primitive_count_at_build = context->getPrimitiveCount();

    bvh_dirty = false;
    soa_dirty = true;
}

void CollisionDetection::rebuildBVH() {
    markBVHDirty();
    buildBVH();
}

void CollisionDetection::disableAutomaticBVHRebuilds() {
    automatic_bvh_rebuilds = false;
}

void CollisionDetection::enableAutomaticBVHRebuilds() {
    automatic_bvh_rebuilds = true;
}

void CollisionDetection::enableHierarchicalBVH() {
    hierarchical_bvh_enabled = true;
    static_bvh_valid = false; // Force rebuild of static BVH
    bvh_dirty = true; // the next update must rebuild so the static/dynamic split takes effect
}

void CollisionDetection::disableHierarchicalBVH() {
    hierarchical_bvh_enabled = false;
    // Clear static BVH data
    static_bvh_nodes.clear();
    static_bvh_primitives.clear();
    static_bvh_valid = false;
    last_static_bvh_geometry.clear();
}

void CollisionDetection::buildBVHSubtree(const std::vector<uint> &UUIDs, std::vector<BVHNode> &nodes, std::vector<uint> &primitives) {
    // buildBVHRecursive() works on the member arrays, which the caller (buildBVH()) overwrites afterwards anyway
    primitive_indices = UUIDs;
    bvh_nodes.assign(std::max(size_t(1), 2 * UUIDs.size()), BVHNode());
    next_available_node_index = 1;
    buildBVHRecursive(0, 0, primitive_indices.size(), 0);
    bvh_nodes.resize(next_available_node_index);

    nodes = std::move(bvh_nodes);
    primitives = std::move(primitive_indices);
    bvh_nodes.clear();
    primitive_indices.clear();
}

void CollisionDetection::assembleHierarchicalBVH(const std::vector<uint> &static_primitives, const std::vector<uint> &dynamic_primitives, bool static_geometry_changed) {
    // Rebuild the static subtree only if its geometry changed: a different set of static primitives, or one of them
    // moved (or was newly cached) since the subtree was built
    const std::set<uint> static_set(static_primitives.begin(), static_primitives.end());
    if (!static_bvh_valid || static_geometry_changed || static_set != last_static_bvh_geometry) {
        buildBVHSubtree(static_primitives, static_bvh_nodes, static_bvh_primitives);
        static_bvh_valid = true;
        last_static_bvh_geometry = static_set;
    }

    std::vector<BVHNode> dynamic_nodes;
    std::vector<uint> dynamic_primitive_order;
    buildBVHSubtree(dynamic_primitives, dynamic_nodes, dynamic_primitive_order);

    // Splice both subtrees into the single node array that every query traverses: node 0 is a new root whose children
    // are the static subtree (nodes 1..S) and the dynamic subtree (nodes S+1..). Child indices of internal nodes are
    // offset to their new positions, and the dynamic leaves' primitive ranges are offset past the static primitives.
    const uint static_node_offset = 1;
    const uint dynamic_node_offset = 1 + static_cast<uint>(static_bvh_nodes.size());
    const uint dynamic_primitive_offset = static_cast<uint>(static_bvh_primitives.size());

    bvh_nodes.clear();
    bvh_nodes.reserve(1 + static_bvh_nodes.size() + dynamic_nodes.size());

    BVHNode root;
    root.is_leaf = false;
    root.left_child = static_node_offset;
    root.right_child = dynamic_node_offset;
    const BVHNode &static_root = static_bvh_nodes.front();
    const BVHNode &dynamic_root = dynamic_nodes.front();
    root.aabb_min = make_vec3(std::min(static_root.aabb_min.x, dynamic_root.aabb_min.x), std::min(static_root.aabb_min.y, dynamic_root.aabb_min.y), std::min(static_root.aabb_min.z, dynamic_root.aabb_min.z));
    root.aabb_max = make_vec3(std::max(static_root.aabb_max.x, dynamic_root.aabb_max.x), std::max(static_root.aabb_max.y, dynamic_root.aabb_max.y), std::max(static_root.aabb_max.z, dynamic_root.aabb_max.z));
    bvh_nodes.push_back(root);

    for (BVHNode node: static_bvh_nodes) {
        if (!node.is_leaf) {
            node.left_child += static_node_offset;
            node.right_child += static_node_offset;
        }
        bvh_nodes.push_back(node);
    }
    for (BVHNode node: dynamic_nodes) {
        if (node.is_leaf) {
            node.primitive_start += dynamic_primitive_offset;
        } else {
            node.left_child += dynamic_node_offset;
            node.right_child += dynamic_node_offset;
        }
        bvh_nodes.push_back(node);
    }

    primitive_indices = static_bvh_primitives;
    primitive_indices.insert(primitive_indices.end(), dynamic_primitive_order.begin(), dynamic_primitive_order.end());
    next_available_node_index = bvh_nodes.size();
}

void CollisionDetection::buildStaticBVH() {
    if (!hierarchical_bvh_enabled) {
        helios_runtime_error("ERROR (CollisionDetection::buildStaticBVH): Hierarchical BVH is not enabled. Call enableHierarchicalBVH() first.");
    }
    // Rebuild now, with the static subtree rebuilt from the current static geometry
    static_bvh_valid = false;
    if (bvh_geometry_restricted && !bvh_restriction_query_scoped) {
        rebuildBVHExcluding(bvh_excluded_geometry);
    } else {
        buildBVH();
    }
}

void CollisionDetection::updateBVH(const std::vector<uint> &UUIDs, bool force_rebuild) {
    // Convert input to set for efficient comparison
    std::set<uint> requested_geometry(UUIDs.begin(), UUIDs.end());

    // Check if geometry has changed significantly
    bool geometry_changed = (requested_geometry != last_bvh_geometry) || bvh_dirty;

    if (!geometry_changed && !force_rebuild) {
        return;
    }

    // Determine if we need a full rebuild or can do incremental update
    if (force_rebuild || bvh_nodes.empty()) {
        // Full rebuild required
        buildBVH(UUIDs);
    } else {
        // Check how much geometry has changed
        std::set<uint> added_geometry, removed_geometry;

        // Find added geometry (in requested but not in last_bvh_geometry)
        std::set_difference(requested_geometry.begin(), requested_geometry.end(), last_bvh_geometry.begin(), last_bvh_geometry.end(), std::inserter(added_geometry, added_geometry.begin()));

        // Find removed geometry (in last_bvh_geometry but not in requested)
        std::set_difference(last_bvh_geometry.begin(), last_bvh_geometry.end(), requested_geometry.begin(), requested_geometry.end(), std::inserter(removed_geometry, removed_geometry.begin()));

        // If more than 20% of geometry changed, do full rebuild, otherwise incremental
        size_t total_change = added_geometry.size() + removed_geometry.size();
        size_t current_size = std::max(last_bvh_geometry.size(), requested_geometry.size());

        // For plant growth, we want to favor incremental updates since they're mostly additions
        // Use a more aggressive threshold that considers the type of changes
        bool mostly_additions = (removed_geometry.size() < added_geometry.size() * 0.1f); // <10% removals
        float change_threshold = mostly_additions ? 0.5f : 0.2f; // Higher threshold for growth scenarios

        if (current_size == 0 || (float(total_change) / float(current_size)) > change_threshold) {
            buildBVH(UUIDs);
        } else {
            // Implement incremental update by selective insertion/removal
            incrementalUpdateBVH(added_geometry, removed_geometry, requested_geometry);
        }
    }

    // Update tracking
    last_bvh_geometry = requested_geometry;
    bvh_dirty = false;
    soa_dirty = true; // SoA needs rebuild after BVH change
}

void CollisionDetection::setStaticGeometry(const std::vector<uint> &UUIDs) {
    static_geometry_cache.clear();
    static_geometry_cache.insert(UUIDs.begin(), UUIDs.end());
}

void CollisionDetection::ensureBVHCurrent() {
    // If automatic rebuilds are disabled, skip all automatic updates
    if (!automatic_bvh_rebuilds) {
        return;
    }

    // If BVH is completely empty, build it with all geometry (or, if an explicit buildBVH(subset) left it empty because
    // its subset has since been deleted, with everything outside that subset's exclusions)
    if (bvh_nodes.empty()) {
        if (bvh_geometry_restricted && !bvh_restriction_query_scoped) {
            if (context->getPrimitiveCount() != context_primitive_count_at_build) {
                rebuildBVHExcluding(bvh_excluded_geometry);
            }
            return;
        }
        if (printmessages) {
            std::cout << "Building initial BVH..." << std::endl;
        }
        buildBVH();
        return;
    }

    // Every caller of this function needs the BVH to cover all Context geometry. If the BVH is currently narrowed
    // to the targets of an earlier target-restricted findCollisions() call, it is too narrow for this query and
    // must be widened, or everything outside those targets would silently go unreported. An explicit
    // buildBVH(subset) restriction is different: that is the caller's decision and is kept (handled below), and if the
    // query replaced one, widening restores it rather than rebuilding over all geometry.
    if (bvh_restriction_query_scoped) {
        if (printmessages) {
            std::cout << "BVH is restricted to the targets of an earlier query, rebuilding over the geometry it replaced..." << std::endl;
        }
        if (query_scope_restores_explicit_restriction) {
            rebuildBVHExcluding(explicit_excluded_geometry_before_query);
        } else {
            buildBVH();
        }
        return;
    }

    // Fast path: no primitive was modified, deleted or created since the last check, so the BVH is as current as it was
    // then. This skips the scan of every dirty primitive below, which otherwise runs on every query: new geometry stays
    // flagged dirty until the user calls Context::markGeometryClean().
    const uint64_t geometry_revision = context->getGeometryRevision();
    const size_t primitive_count = context->getPrimitiveCount();
    if (geometry_revision == geometry_revision_at_last_check && primitive_count == primitive_count_at_last_check) {
        return;
    }

    // Use two-level dirty tracking pattern (similar to Visualizer plugin)
    // Get dirty UUIDs from Context (but don't clear them - that's for the user)
    std::vector<uint> context_dirty_uuids = context->getDirtyUUIDs(false); // Don't include deleted
    std::vector<uint> context_deleted_uuids = context->getDeletedUUIDs();

    // Convert to sets for efficient comparison
    std::set<uint> current_dirty(context_dirty_uuids.begin(), context_dirty_uuids.end());
    std::set<uint> current_deleted(context_deleted_uuids.begin(), context_deleted_uuids.end());

    // Check if there are new changes since our last processing
    bool has_new_dirty = false;
    bool has_new_deleted = false;

    // Check for new dirty UUIDs we haven't processed, and for primitives already in the BVH whose geometry was
    // modified in place since the build. The second case cannot be told from the UUID sets alone: a translated,
    // rotated or scaled primitive keeps its UUID, and buildBVH() records every BVH member in last_processed_uuids,
    // so only a change in its transformation matrix reveals that the stored node bounds no longer contain it.
    for (uint uuid: current_dirty) {
        // A primitive that a buildBVH(subset) call deliberately left out is not new geometry, even though its dirty
        // flag stays set until the user clears it; counting it would rebuild the BVH on every query.
        if (bvh_geometry_restricted && bvh_excluded_geometry.find(uuid) != bvh_excluded_geometry.end()) {
            continue;
        }
        if (last_processed_uuids.find(uuid) == last_processed_uuids.end()) {
            has_new_dirty = true;
            break;
        }
        uint64_t current_transform_fingerprint = 0;
        if (primitive_transform_fingerprints.find(uuid) != primitive_transform_fingerprints.end() && context->doesPrimitiveExist(uuid) && primitiveTransformChanged(uuid, current_transform_fingerprint)) {
            has_new_dirty = true;
            break;
        }
    }

    // Check for new deleted UUIDs we haven't processed
    for (uint uuid: current_deleted) {
        if (last_processed_deleted_uuids.find(uuid) == last_processed_deleted_uuids.end()) {
            has_new_deleted = true;
            break;
        }
    }

    // Geometry added or deleted before a Context::markGeometryClean() call leaves no trace in the dirty and deleted lists,
    // but it still changes the primitive count. (A primitive moved in place before that call cannot be detected without
    // checking every primitive on every query; see the CollisionDetection documentation.)
    const bool primitive_count_changed = context->getPrimitiveCount() != context_primitive_count_at_build;

    // Only rebuild if there are genuinely new changes since our last processing
    if (has_new_dirty || has_new_deleted || primitive_count_changed) {
        if (printmessages) {
            std::cout << "Geometry has changed since last BVH build, rebuilding..." << std::endl;
        }

        if (bvh_geometry_restricted) {
            // The BVH was built over a caller-specified subset. Rebuilding over all Context geometry would silently
            // resurrect primitives the caller deliberately excluded, so carry the existing subset forward. Geometry
            // added to the Context since that build is still absorbed (callers rely on new primitives appearing
            // automatically); only the primitives that were explicitly excluded stay excluded. Deleted primitives
            // are dropped.
            rebuildBVHExcluding(bvh_excluded_geometry);
        } else {
            buildBVH(); // This will update our internal tracking
        }
    }

    // Note: We do NOT call context->markGeometryClean() here
    // That should only be done by the user after all plugins have processed the changes

    geometry_revision_at_last_check = context->getGeometryRevision();
    primitive_count_at_last_check = context->getPrimitiveCount();
}

void CollisionDetection::rebuildBVHExcluding(const std::set<uint> &excluded_geometry) {
    // Copied first: the argument may be bvh_excluded_geometry itself, which buildBVH() recomputes from the primitives it
    // is given and would otherwise forget the original exclusions once new geometry is absorbed.
    const std::set<uint> preserved_exclusions = excluded_geometry;

    std::vector<uint> rebuild_geometry;
    for (uint uuid: context->getAllUUIDs()) {
        if (preserved_exclusions.find(uuid) == preserved_exclusions.end()) {
            rebuild_geometry.push_back(uuid);
        }
    }

    if (rebuild_geometry.empty()) {
        // Every primitive outside the exclusions has been deleted. Clear the BVH but keep the restriction, so the
        // excluded primitives are not brought back by a later automatic rebuild.
        clearBVH();
        bvh_excluded_geometry = preserved_exclusions;
        bvh_geometry_restricted = true;
        return;
    }

    buildBVH(rebuild_geometry); // This will update our internal tracking
    bvh_excluded_geometry = preserved_exclusions;
    bvh_geometry_restricted = true;
}

bool CollisionDetection::primitiveTransformChanged(uint UUID, uint64_t &current_fingerprint) const {
    float transform[16];
    context->getPrimitiveTransformationMatrix(UUID, transform);

    // FNV-1a over the bytes of the matrix. Each step is a bijection of the running hash, so two matrices that differ in
    // a single byte always hash differently; matrices differing in several bytes share a hash with probability about
    // 2^-64. A bitwise comparison also counts -0 and +0 as a change, which costs at most one unnecessary AABB refresh.
    constexpr uint64_t FNV_offset_basis = 14695981039346656037ull;
    constexpr uint64_t FNV_prime = 1099511628211ull;
    uint64_t hash = FNV_offset_basis;
    const auto *bytes = reinterpret_cast<const unsigned char *>(transform);
    for (size_t i = 0; i < sizeof(transform); i++) {
        hash ^= bytes[i];
        hash *= FNV_prime;
    }
    current_fingerprint = hash;

    const auto recorded = primitive_transform_fingerprints.find(UUID);
    if (recorded == primitive_transform_fingerprints.end()) {
        return true;
    }
    return recorded->second != current_fingerprint;
}

bool CollisionDetection::isBVHValid() const {
    if (bvh_nodes.empty()) {
        return false;
    }

    // Check if there are new primitives in the context that aren't in our BVH. Primitives that a restricted
    // buildBVH() deliberately excluded are absent by design, so their absence is not staleness.
    std::vector<uint> all_context_uuids = context->getAllUUIDs();
    for (uint uuid: all_context_uuids) {
        if (bvh_excluded_geometry.find(uuid) != bvh_excluded_geometry.end()) {
            continue; // deliberately excluded by a restricted build
        }
        if (last_processed_uuids.find(uuid) == last_processed_uuids.end()) {
            return false; // Found a primitive that's not in our BVH
        }
    }

    // Check for geometry that has been modified in place (moved, rotated, scaled) since the BVH was built. Such a
    // primitive keeps its UUID, so the UUID-set comparisons above cannot detect it, but its bounding box has moved
    // and the stored node AABBs no longer bound it. Comparing the cached build-time AABB against the primitive's
    // current bounding box measures staleness directly, rather than relying on Context dirty flags (which this
    // plugin deliberately never clears, and which are set for freshly-added geometry too).
    for (uint uuid: primitive_indices) {
        auto cached = primitive_aabbs_cache.find(uuid);
        if (cached == primitive_aabbs_cache.end()) {
            continue; // no cached AABB to compare against
        }
        vec3 current_min, current_max;
        context->getPrimitiveBoundingBox(uuid, current_min, current_max);
        if (!approxSame(cached->second.first, current_min, 1e-6f) || !approxSame(cached->second.second, current_max, 1e-6f)) {
            return false; // a primitive in our BVH has moved since the build
        }
    }

    // Check for deleted UUIDs we haven't processed
    std::vector<uint> context_deleted_uuids = context->getDeletedUUIDs();
    for (uint uuid: context_deleted_uuids) {
        if (last_processed_deleted_uuids.find(uuid) == last_processed_deleted_uuids.end()) {
            return false; // Found new deleted UUID we haven't processed
        }
    }

    // Check if any primitives in our BVH have been deleted
    for (uint uuid: primitive_indices) {
        if (!context->doesPrimitiveExist(uuid)) {
            return false; // A primitive in our BVH no longer exists
        }
    }

    return true; // BVH is current with respect to geometry changes
}

void CollisionDetection::enableGPUAcceleration() {
#ifdef HELIOS_CUDA_AVAILABLE
    if (!isGPUAvailable()) {
        if (printmessages) {
            std::cerr << "WARNING: GPU acceleration requested but no usable GPU is available (no CUDA device, a device that cannot run this build's kernels, or HELIOS_NO_GPU is set). Using CPU-only mode." << std::endl;
        }
        gpu_acceleration_enabled = false;
        return;
    }
    gpu_acceleration_enabled = true;
    if (!bvh_nodes.empty()) {
        transferBVHToGPU();
    }
#else
    if (printmessages) {
        std::cerr << "WARNING: GPU acceleration requested but CUDA not available. Ignoring request." << std::endl;
    }
#endif
}

void CollisionDetection::disableGPUAcceleration() {
    gpu_acceleration_enabled = false;
#ifdef HELIOS_CUDA_AVAILABLE
    freeGPUMemory();
#endif
}

bool CollisionDetection::isGPUAccelerationEnabled() const {
    return gpu_acceleration_enabled;
}

bool CollisionDetection::isGPUAvailable() {
    static bool checked = false;
    static bool available = false;
    if (checked) {
        return available;
    }
    checked = true;

#ifdef HELIOS_CUDA_AVAILABLE
    // Allow forcing the CPU path for headless/CI simulation, mirroring the radiation plugin.
    const char *no_gpu = std::getenv("HELIOS_NO_GPU");
    if (no_gpu && std::string(no_gpu) != "0") {
        available = false;
        return available;
    }
    // A device must also be able to run this build's kernels and accept an allocation; a GPU that is visible but busy
    // (exclusive-process mode) or lacks a kernel image for its architecture would otherwise fail every GPU call.
    int deviceCount = 0;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);
    if (err != cudaSuccess) {
        cudaGetLastError(); // answered by the return value; do not leave it as the thread's last CUDA error
    }
    available = (err == cudaSuccess && deviceCount > 0 && probeCollisionDetectionKernels());
#else
    available = false;
#endif
    return available;
}

void CollisionDetection::disableMessages() {
    printmessages = false;
}

void CollisionDetection::enableMessages() {
    printmessages = true;
}

void CollisionDetection::setCancelFlag(volatile int *flag) {
    cancel_flag = flag;
}

size_t CollisionDetection::getPrimitiveCount() const {
    return primitive_indices.size();
}

void CollisionDetection::getBVHStatistics(size_t &node_count, size_t &leaf_count, size_t &max_depth) const {

    node_count = bvh_nodes.size();
    leaf_count = 0;
    max_depth = 0;

    // Simple traversal to count leaves and find max depth
    std::function<void(uint, size_t)> traverse = [&](uint node_idx, size_t depth) {
        if (node_idx >= bvh_nodes.size())
            return;

        const BVHNode &node = bvh_nodes[node_idx];
        max_depth = std::max(max_depth, depth);

        if (node.is_leaf) {
            leaf_count++;
        } else {
            if (node.left_child != 0xFFFFFFFF) {
                traverse(node.left_child, depth + 1);
            }
            if (node.right_child != 0xFFFFFFFF) {
                traverse(node.right_child, depth + 1);
            }
        }
    };

    if (!bvh_nodes.empty()) {
        traverse(0, 0);
    }
}

void CollisionDetection::calculateAABB(const std::vector<uint> &primitives, vec3 &aabb_min, vec3 &aabb_max) const {

    if (primitives.empty()) {
        aabb_min = make_vec3(0, 0, 0);
        aabb_max = make_vec3(0, 0, 0);
        return;
    }

    // Find first valid primitive for initialization
    size_t first_valid = 0;
    while (first_valid < primitives.size() && !context->doesPrimitiveExist(primitives[first_valid])) {
        first_valid++;
    }
    if (first_valid >= primitives.size()) {
        // No valid primitives found
        aabb_min = make_vec3(0, 0, 0);
        aabb_max = make_vec3(0, 0, 0);
        return;
    }

    // Initialize with first valid primitive's bounding box
    context->getPrimitiveBoundingBox(primitives[first_valid], aabb_min, aabb_max);

    // Expand to include all remaining valid primitives
    for (size_t i = first_valid + 1; i < primitives.size(); i++) {
        if (!context->doesPrimitiveExist(primitives[i])) {
            continue; // Skip invalid primitive
        }
        vec3 prim_min, prim_max;
        context->getPrimitiveBoundingBox(primitives[i], prim_min, prim_max);

        aabb_min.x = std::min(aabb_min.x, prim_min.x);
        aabb_min.y = std::min(aabb_min.y, prim_min.y);
        aabb_min.z = std::min(aabb_min.z, prim_min.z);

        aabb_max.x = std::max(aabb_max.x, prim_max.x);
        aabb_max.y = std::max(aabb_max.y, prim_max.y);
        aabb_max.z = std::max(aabb_max.z, prim_max.z);
    }
}

void CollisionDetection::buildBVHRecursive(uint node_index, size_t primitive_start, size_t primitive_count, int depth) {

    // Node should already be pre-allocated
    if (node_index >= bvh_nodes.size()) {
        throw std::runtime_error("CollisionDetection: BVH recursive access exceeded pre-allocated capacity");
    }

    // Bounds check for primitive_indices access
    if (primitive_start + primitive_count > primitive_indices.size()) {
        throw std::runtime_error("CollisionDetection: BVH primitive bounds check failed - primitive_start(" + std::to_string(primitive_start) + ") + primitive_count(" + std::to_string(primitive_count) + ") > primitive_indices.size(" +
                                 std::to_string(primitive_indices.size()) + ")");
    }

    BVHNode &node = bvh_nodes[node_index];

    // Calculate bounding box for this node using cached AABBs
    if (primitive_count == 0) {
        node.aabb_min = make_vec3(0, 0, 0);
        node.aabb_max = make_vec3(0, 0, 0);
    } else {
        // Initialize with first primitive's cached AABB
        uint first_uuid = primitive_indices[primitive_start];
        auto it = primitive_aabbs_cache.find(first_uuid);
        if (it == primitive_aabbs_cache.end()) {
            // Handle missing primitive - use zero bounds
            node.aabb_min = make_vec3(0, 0, 0);
            node.aabb_max = make_vec3(0, 0, 0);
            return;
        }
        const auto &first_cached_aabb = it->second;
        node.aabb_min = first_cached_aabb.first;
        node.aabb_max = first_cached_aabb.second;

        // Expand to include all primitives in this node
        for (size_t i = 1; i < primitive_count; i++) {
            uint uuid = primitive_indices[primitive_start + i];
            auto it = primitive_aabbs_cache.find(uuid);
            if (it == primitive_aabbs_cache.end()) {
                continue; // Skip missing primitive
            }
            const auto &cached_aabb = it->second;
            node.aabb_min.x = std::min(node.aabb_min.x, cached_aabb.first.x);
            node.aabb_min.y = std::min(node.aabb_min.y, cached_aabb.first.y);
            node.aabb_min.z = std::min(node.aabb_min.z, cached_aabb.first.z);

            node.aabb_max.x = std::max(node.aabb_max.x, cached_aabb.second.x);
            node.aabb_max.y = std::max(node.aabb_max.y, cached_aabb.second.y);
            node.aabb_max.z = std::max(node.aabb_max.z, cached_aabb.second.z);
        }
    }

    // Stopping criteria - make this a leaf. The leaf-size threshold is the primary stop; the depth cap is only a
    // backstop against pathological inputs. A binned-SAH builder produces well-balanced trees, so the previous
    // very-shallow large-scene cap (depth 6 -> up to thousands of primitives per leaf) is no longer needed.
    const int MAX_PRIMITIVES_PER_LEAF = 8;
    const int MAX_DEPTH = 64; // backstop only; SAH + leaf threshold normally stop far sooner

    if (primitive_count <= static_cast<size_t>(MAX_PRIMITIVES_PER_LEAF) || depth >= MAX_DEPTH) {
        // Make leaf node
        node.is_leaf = true;
        node.primitive_start = primitive_start;
        node.primitive_count = primitive_count;
        node.left_child = 0xFFFFFFFF;
        node.right_child = 0xFFFFFFFF;
        return;
    }

    // ---- Binned Surface Area Heuristic (SAH) split ----
    // Standard approach (PBRT): for each axis, bin primitive centroids over the node's centroid bounds, accumulate
    // per-bin counts and AABBs, then evaluate the SAH cost C(split) = SA(left)*N_left + SA(right)*N_right at each of
    // the (NUM_BINS-1) bin boundaries. Pick the axis+boundary with the lowest cost. Falls back to a median split when
    // the centroid bounds are degenerate (all centroids coincident on every axis).
    constexpr int NUM_BINS = 16;

    auto centroid_of = [&](uint uuid, vec3 &out) -> bool {
        auto it = primitive_aabbs_cache.find(uuid);
        if (it == primitive_aabbs_cache.end()) {
            return false;
        }
        out = (it->second.first + it->second.second) * 0.5f;
        return true;
    };

    // Centroid bounds of this node's primitives.
    vec3 centroid_min = make_vec3(std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max());
    vec3 centroid_max = make_vec3(-std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max());
    for (size_t i = 0; i < primitive_count; i++) {
        vec3 c;
        if (!centroid_of(primitive_indices[primitive_start + i], c)) {
            continue;
        }
        centroid_min.x = std::min(centroid_min.x, c.x);
        centroid_min.y = std::min(centroid_min.y, c.y);
        centroid_min.z = std::min(centroid_min.z, c.z);
        centroid_max.x = std::max(centroid_max.x, c.x);
        centroid_max.y = std::max(centroid_max.y, c.y);
        centroid_max.z = std::max(centroid_max.z, c.z);
    }
    const vec3 centroid_extent = centroid_max - centroid_min;

    auto surface_area = [](const vec3 &mn, const vec3 &mx) -> float {
        const vec3 d = mx - mn;
        if (d.x < 0.f || d.y < 0.f || d.z < 0.f) {
            return 0.f; // empty
        }
        return 2.0f * (d.x * d.y + d.y * d.z + d.z * d.x);
    };

    int split_axis = -1;
    float best_cost = std::numeric_limits<float>::max();
    int best_bin_boundary = -1; // primitives with bin < boundary go left

    // Evaluate each axis whose centroid extent is non-degenerate.
    for (int axis = 0; axis < 3; axis++) {
        const float axis_extent = (axis == 0) ? centroid_extent.x : (axis == 1) ? centroid_extent.y : centroid_extent.z;
        if (axis_extent <= 0.f) {
            continue; // all centroids share this coordinate; no useful split on this axis
        }
        const float axis_min = (axis == 0) ? centroid_min.x : (axis == 1) ? centroid_min.y : centroid_min.z;
        const float scale = float(NUM_BINS) / axis_extent;

        int bin_counts[NUM_BINS] = {0};
        vec3 bin_min[NUM_BINS];
        vec3 bin_max[NUM_BINS];
        for (int b = 0; b < NUM_BINS; b++) {
            bin_min[b] = make_vec3(std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max());
            bin_max[b] = make_vec3(-std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max());
        }

        // Bin every primitive by its centroid coordinate on this axis.
        for (size_t i = 0; i < primitive_count; i++) {
            const uint uuid = primitive_indices[primitive_start + i];
            auto it = primitive_aabbs_cache.find(uuid);
            if (it == primitive_aabbs_cache.end()) {
                continue;
            }
            const vec3 c = (it->second.first + it->second.second) * 0.5f;
            const float c_axis = (axis == 0) ? c.x : (axis == 1) ? c.y : c.z;
            int bin = int((c_axis - axis_min) * scale);
            if (bin < 0)
                bin = 0;
            if (bin >= NUM_BINS)
                bin = NUM_BINS - 1;
            bin_counts[bin]++;
            const vec3 &pmin = it->second.first;
            const vec3 &pmax = it->second.second;
            bin_min[bin].x = std::min(bin_min[bin].x, pmin.x);
            bin_min[bin].y = std::min(bin_min[bin].y, pmin.y);
            bin_min[bin].z = std::min(bin_min[bin].z, pmin.z);
            bin_max[bin].x = std::max(bin_max[bin].x, pmax.x);
            bin_max[bin].y = std::max(bin_max[bin].y, pmax.y);
            bin_max[bin].z = std::max(bin_max[bin].z, pmax.z);
        }

        // Prefix (left) and suffix (right) sweeps to get count + AABB on each side of every boundary.
        int left_count[NUM_BINS];
        float left_area[NUM_BINS];
        vec3 acc_min = make_vec3(std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max());
        vec3 acc_max = make_vec3(-std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max());
        int running = 0;
        for (int b = 0; b < NUM_BINS; b++) {
            if (bin_counts[b] > 0) {
                acc_min.x = std::min(acc_min.x, bin_min[b].x);
                acc_min.y = std::min(acc_min.y, bin_min[b].y);
                acc_min.z = std::min(acc_min.z, bin_min[b].z);
                acc_max.x = std::max(acc_max.x, bin_max[b].x);
                acc_max.y = std::max(acc_max.y, bin_max[b].y);
                acc_max.z = std::max(acc_max.z, bin_max[b].z);
            }
            running += bin_counts[b];
            left_count[b] = running;
            left_area[b] = (running > 0) ? surface_area(acc_min, acc_max) : 0.f;
        }

        acc_min = make_vec3(std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max());
        acc_max = make_vec3(-std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max());
        running = 0;
        // Boundary b separates bins [0..b] (left) from [b+1..NUM_BINS-1] (right), b in [0, NUM_BINS-2].
        for (int b = NUM_BINS - 1; b >= 1; b--) {
            if (bin_counts[b] > 0) {
                acc_min.x = std::min(acc_min.x, bin_min[b].x);
                acc_min.y = std::min(acc_min.y, bin_min[b].y);
                acc_min.z = std::min(acc_min.z, bin_min[b].z);
                acc_max.x = std::max(acc_max.x, bin_max[b].x);
                acc_max.y = std::max(acc_max.y, bin_max[b].y);
                acc_max.z = std::max(acc_max.z, bin_max[b].z);
            }
            running += bin_counts[b];
            const int right_count = running;
            const float right_area = (right_count > 0) ? surface_area(acc_min, acc_max) : 0.f;
            const int lc = left_count[b - 1];
            if (lc == 0 || right_count == 0) {
                continue; // degenerate (all on one side); not a valid split
            }
            const float cost = left_area[b - 1] * float(lc) + right_area * float(right_count);
            if (cost < best_cost) {
                best_cost = cost;
                split_axis = axis;
                best_bin_boundary = b - 1; // primitives in bins [0..best_bin_boundary] go left
            }
        }
    }

    size_t split_index;
    if (split_axis < 0) {
        // No valid SAH split found (e.g. all centroids coincident). Fall back to a median split along the longest
        // spatial extent so construction still makes progress deterministically.
        vec3 extent = node.aabb_max - node.aabb_min;
        int median_axis = 0;
        if (extent.y > extent.x)
            median_axis = 1;
        if (extent.z > (median_axis == 0 ? extent.x : extent.y))
            median_axis = 2;
        std::sort(primitive_indices.begin() + primitive_start, primitive_indices.begin() + primitive_start + primitive_count, [&](uint a, uint b) {
            vec3 ca, cb;
            const bool oka = centroid_of(a, ca);
            const bool okb = centroid_of(b, cb);
            if (!oka || !okb) {
                return a < b;
            }
            const float va = (median_axis == 0) ? ca.x : (median_axis == 1) ? ca.y : ca.z;
            const float vb = (median_axis == 0) ? cb.x : (median_axis == 1) ? cb.y : cb.z;
            if (va == vb) {
                return a < b; // stable tiebreaker -> deterministic build
            }
            return va < vb;
        });
        split_index = primitive_count / 2;
    } else {
        // Partition primitives by the chosen axis+boundary. std::partition keeps construction O(n) per node (no full
        // sort). A stable tiebreaker is not needed for partition determinism, but the bin assignment is a pure
        // function of geometry so the partition is deterministic for a fixed primitive set.
        const float axis_min = (split_axis == 0) ? centroid_min.x : (split_axis == 1) ? centroid_min.y : centroid_min.z;
        const float axis_extent = (split_axis == 0) ? centroid_extent.x : (split_axis == 1) ? centroid_extent.y : centroid_extent.z;
        const float scale = float(NUM_BINS) / axis_extent;
        const int boundary = best_bin_boundary;
        auto mid = std::partition(primitive_indices.begin() + primitive_start, primitive_indices.begin() + primitive_start + primitive_count, [&](uint uuid) {
            vec3 c;
            if (!centroid_of(uuid, c)) {
                return true; // keep missing-AABB primitives on the left
            }
            const float c_axis = (split_axis == 0) ? c.x : (split_axis == 1) ? c.y : c.z;
            int bin = int((c_axis - axis_min) * scale);
            if (bin < 0)
                bin = 0;
            if (bin >= NUM_BINS)
                bin = NUM_BINS - 1;
            return bin <= boundary;
        });
        split_index = size_t(std::distance(primitive_indices.begin() + primitive_start, mid));
        // Guard against a partition that put everything on one side (floating-point edge case): fall back to median.
        if (split_index == 0 || split_index == primitive_count) {
            split_index = primitive_count / 2;
        }
    }

    // Allocate child nodes from pre-allocated array (no resizing needed)
    uint left_child_index = next_available_node_index++;
    uint right_child_index = next_available_node_index++;

    // Ensure we don't exceed pre-allocated capacity
    if (right_child_index >= bvh_nodes.size()) {
        throw std::runtime_error("CollisionDetection: BVH node allocation exceeded pre-calculated capacity");
    }

    // Re-get the node reference after potential reallocation
    BVHNode &updated_node = bvh_nodes[node_index];
    updated_node.left_child = left_child_index;
    updated_node.right_child = right_child_index;
    updated_node.is_leaf = false;
    updated_node.primitive_start = 0;
    updated_node.primitive_count = 0;

    // Recursively build child nodes
    buildBVHRecursive(left_child_index, primitive_start, split_index, depth + 1);
    buildBVHRecursive(right_child_index, primitive_start + split_index, primitive_count - split_index, depth + 1);
}

std::vector<uint> CollisionDetection::traverseBVH_CPU(const vec3 &query_aabb_min, const vec3 &query_aabb_max) {

    std::vector<uint> results;

    if (bvh_nodes.empty()) {
        return results;
    }

    // Stack-based traversal to avoid recursion
    std::vector<uint> node_stack;
    node_stack.push_back(0); // Start with root node

    while (!node_stack.empty()) {
        uint node_idx = node_stack.back();
        node_stack.pop_back();

        if (node_idx >= bvh_nodes.size())
            continue;

        const BVHNode &node = bvh_nodes[node_idx];

        // Test if query AABB intersects node AABB
        if (!aabbIntersect(query_aabb_min, query_aabb_max, node.aabb_min, node.aabb_max)) {
            continue;
        }

        if (node.is_leaf) {
            // Check each primitive in this leaf for intersection
            for (uint i = 0; i < node.primitive_count; i++) {
                uint primitive_id = primitive_indices[node.primitive_start + i];

                // Get this primitive's AABB
                if (!context->doesPrimitiveExist(primitive_id)) {
                    continue; // Skip invalid primitive
                }
                vec3 prim_min, prim_max;
                context->getPrimitiveBoundingBox(primitive_id, prim_min, prim_max);

                // Only add to results if AABBs actually intersect
                if (aabbIntersect(query_aabb_min, query_aabb_max, prim_min, prim_max)) {
                    results.push_back(primitive_id);
                }
            }
        } else {
            // Add child nodes to stack for processing
            if (node.left_child != 0xFFFFFFFF) {
                node_stack.push_back(node.left_child);
            }
            if (node.right_child != 0xFFFFFFFF) {
                node_stack.push_back(node.right_child);
            }
        }
    }

    return results;
}

#ifdef HELIOS_CUDA_AVAILABLE
void CollisionDetection::traverseBVH_GPU(const std::vector<float> &query_aabb_min, const std::vector<float> &query_aabb_max, std::vector<size_t> &hit_offsets, std::vector<uint> &hits) {

    ensureBVHResidentOnGPU();

    const size_t num_queries = query_aabb_min.size() / 3;
    if (num_queries > static_cast<size_t>(std::numeric_limits<int>::max())) {
        helios_runtime_error("ERROR (CollisionDetection::findCollisions): " + std::to_string(num_queries) + " query primitives exceed the GPU batch limit of " + std::to_string(std::numeric_limits<int>::max()) + ".");
    }

    // Count pass, then exact-size fill pass: no per-query cap, so no collision is ever dropped.
    std::vector<unsigned int> hit_counts(num_queries);
    launchBVHBoxQueryCount(d_bvh_nodes, d_primitive_indices, d_primitive_aabb_min, d_primitive_aabb_max, query_aabb_min.data(), query_aabb_max.data(), static_cast<int>(num_queries), hit_counts.data());

    hit_offsets.assign(num_queries + 1, 0);
    std::vector<unsigned long long> fill_offsets(num_queries);
    for (size_t q = 0; q < num_queries; q++) {
        fill_offsets[q] = hit_offsets[q];
        hit_offsets[q + 1] = hit_offsets[q] + hit_counts[q];
    }

    hits.resize(hit_offsets.back());
    launchBVHBoxQueryFill(d_bvh_nodes, d_primitive_indices, d_primitive_aabb_min, d_primitive_aabb_max, query_aabb_min.data(), query_aabb_max.data(), static_cast<int>(num_queries), fill_offsets.data(), hits.size(), hits.data());
}

void CollisionDetection::ensureBVHResidentOnGPU() {
    // The device copy must be the current BVH. A failed upload leaves nothing resident, and a rebuild made while GPU
    // acceleration was disabled leaves an older BVH resident, so upload again in either case.
    if (!gpu_memory_allocated || gpu_resident_bvh_generation != bvh_generation) {
        transferBVHToGPU();
    }
    if (!gpu_memory_allocated) {
        helios_runtime_error("ERROR (CollisionDetection): GPU acceleration is enabled but the BVH could not be made resident on the GPU because it is empty. Build the BVH over some geometry, or call disableGPUAcceleration() to use the CPU.");
    }
}

void CollisionDetection::markDeletedPrimitivesOnGPU() {
    // With automatic rebuilds disabled the resident scene can hold primitives deleted since it was uploaded. The CPU
    // traversals pass through those, so mark them on the device for rays to do the same. Every deletion advances the
    // Context geometry revision (markGeometryClean() does not reset it), so the scan only runs after a change.
    const uint64_t geometry_revision = context->getGeometryRevision();
    if (geometry_revision == gpu_deletion_check_revision) {
        return;
    }
    std::vector<unsigned int> deleted_positions;
    for (size_t i = 0; i < primitive_indices.size(); i++) {
        if (!context->doesPrimitiveExist(primitive_indices[i])) {
            deleted_positions.push_back(static_cast<unsigned int>(i));
        }
    }
    launchMarkPrimitivesDeleted(d_primitive_types, deleted_positions.data(), static_cast<int>(deleted_positions.size()));
    gpu_deletion_check_revision = geometry_revision;
}
#endif

std::vector<uint> CollisionDetection::findOverlappingPrimitives(const std::vector<uint> &query_UUIDs) {

    std::vector<uint> all_collisions;
    if (bvh_nodes.empty() || query_UUIDs.empty()) {
        return all_collisions;
    }

#ifdef HELIOS_CUDA_AVAILABLE
    if (gpu_acceleration_enabled) {
        // All query boxes go to the GPU in one batch.
        std::vector<float> query_aabb_min(query_UUIDs.size() * 3);
        std::vector<float> query_aabb_max(query_UUIDs.size() * 3);
        for (size_t q = 0; q < query_UUIDs.size(); q++) {
            vec3 aabb_min, aabb_max;
            context->getPrimitiveBoundingBox(query_UUIDs[q], aabb_min, aabb_max);
            query_aabb_min[q * 3] = aabb_min.x;
            query_aabb_min[q * 3 + 1] = aabb_min.y;
            query_aabb_min[q * 3 + 2] = aabb_min.z;
            query_aabb_max[q * 3] = aabb_max.x;
            query_aabb_max[q * 3 + 1] = aabb_max.y;
            query_aabb_max[q * 3 + 2] = aabb_max.z;
        }

        std::vector<size_t> hit_offsets;
        std::vector<uint> hits;
        traverseBVH_GPU(query_aabb_min, query_aabb_max, hit_offsets, hits);

        // The resident BVH can hold primitives deleted since it was uploaded (automatic rebuilds disabled); skip them, as
        // traverseBVH_CPU() does.
        all_collisions.reserve(hits.size());
        for (size_t q = 0; q < query_UUIDs.size(); q++) {
            for (size_t k = hit_offsets[q]; k < hit_offsets[q + 1]; k++) {
                if (hits[k] != query_UUIDs[q] && context->doesPrimitiveExist(hits[k])) {
                    all_collisions.push_back(hits[k]);
                }
            }
        }
    } else
#endif
    {
        for (uint UUID: query_UUIDs) {
            vec3 aabb_min, aabb_max;
            context->getPrimitiveBoundingBox(UUID, aabb_min, aabb_max);

            std::vector<uint> collisions = traverseBVH_CPU(aabb_min, aabb_max);

            // Remove the query UUID from results
            collisions.erase(std::remove(collisions.begin(), collisions.end(), UUID), collisions.end());
            all_collisions.insert(all_collisions.end(), collisions.begin(), collisions.end());
        }
    }

    // Remove duplicates
    std::sort(all_collisions.begin(), all_collisions.end());
    all_collisions.erase(std::unique(all_collisions.begin(), all_collisions.end()), all_collisions.end());

    return all_collisions;
}

bool CollisionDetection::aabbIntersect(const vec3 &min1, const vec3 &max1, const vec3 &min2, const vec3 &max2) {
    return (min1.x <= max2.x && max1.x >= min2.x) && (min1.y <= max2.y && max1.y >= min2.y) && (min1.z <= max2.z && max1.z >= min2.z);
}

bool CollisionDetection::rayAABBIntersect(const vec3 &origin, const vec3 &direction, const vec3 &aabb_min, const vec3 &aabb_max, float &t_min, float &t_max) const {

    t_min = 0.0f;
    t_max = std::numeric_limits<float>::max();

    // Check intersection with each pair of parallel planes (X, Y, Z)
    for (int i = 0; i < 3; i++) {
        float dir_component = (i == 0) ? direction.x : (i == 1) ? direction.y : direction.z;
        float orig_component = (i == 0) ? origin.x : (i == 1) ? origin.y : origin.z;
        float min_component = (i == 0) ? aabb_min.x : (i == 1) ? aabb_min.y : aabb_min.z;
        float max_component = (i == 0) ? aabb_max.x : (i == 1) ? aabb_max.y : aabb_max.z;

        if (std::abs(dir_component) < 1e-9f) {
            // Ray is parallel to the slab
            if (orig_component < min_component || orig_component > max_component) {
                return false; // Ray is outside the slab and parallel to it
            }
        } else {
            // Compute intersection t values with the two planes
            float t1 = (min_component - orig_component) / dir_component;
            float t2 = (max_component - orig_component) / dir_component;

            // Make sure t1 is the near intersection and t2 is the far intersection
            if (t1 > t2) {
                std::swap(t1, t2);
            }

            // Update the overall near and far intersection parameters
            t_min = std::max(t_min, t1);
            t_max = std::min(t_max, t2);

            // If the near intersection is farther than the far intersection, no intersection
            if (t_min > t_max) {
                return false;
            }
        }
    }

    // Ray intersects AABB if t_min <= t_max and the intersection is in front of ray origin
    return t_max >= 0.0f;
}

bool CollisionDetection::rayPrismIntersect(const vec3 &origin, const vec3 &direction,
                                           const vec3 &center, const vec3 &half_extents,
                                           float rotation_phi, float &t_min, float &t_max) const {
    // Transform ray into the prism's local frame: rotate by -rotation_phi about +z,
    // then translate so the prism center is at the origin. AABB extents in local frame
    // are simply +/- half_extents.
    const float cphi = std::cos(rotation_phi);
    const float sphi = std::sin(rotation_phi);

    const float ox = origin.x - center.x;
    const float oy = origin.y - center.y;
    const float oz = origin.z - center.z;
    const vec3 origin_local(cphi * ox + sphi * oy, -sphi * ox + cphi * oy, oz);

    const vec3 dir_local(cphi * direction.x + sphi * direction.y,
                         -sphi * direction.x + cphi * direction.y,
                         direction.z);

    const vec3 aabb_min(-half_extents.x, -half_extents.y, -half_extents.z);
    const vec3 aabb_max(half_extents.x, half_extents.y, half_extents.z);

    return rayAABBIntersect(origin_local, dir_local, aabb_min, aabb_max, t_min, t_max);
}

bool CollisionDetection::rayEllipsoidIntersect(const vec3 &origin, const vec3 &direction,
                                               const vec3 &center, const vec3 &radii,
                                               float rotation_phi, float &t_min, float &t_max) const {
    if (radii.x <= 0.f || radii.y <= 0.f || radii.z <= 0.f) {
        return false;
    }

    // Bring the ray into the ellipsoid-local frame (rotate about +z, then translate),
    // and rescale by 1/radii so the ellipsoid becomes a unit sphere centered at the origin.
    const float cphi = std::cos(rotation_phi);
    const float sphi = std::sin(rotation_phi);

    const float ox = origin.x - center.x;
    const float oy = origin.y - center.y;
    const float oz = origin.z - center.z;
    const vec3 origin_local(cphi * ox + sphi * oy, -sphi * ox + cphi * oy, oz);

    const vec3 dir_local(cphi * direction.x + sphi * direction.y,
                         -sphi * direction.x + cphi * direction.y,
                         direction.z);

    const vec3 o_s(origin_local.x / radii.x, origin_local.y / radii.y, origin_local.z / radii.z);
    const vec3 d_s(dir_local.x / radii.x, dir_local.y / radii.y, dir_local.z / radii.z);

    // Quadratic: |o_s + t * d_s|^2 = 1
    const float A = d_s.x * d_s.x + d_s.y * d_s.y + d_s.z * d_s.z;
    if (A < 1e-20f) {
        return false;  // direction is zero
    }
    const float B = 2.f * (o_s.x * d_s.x + o_s.y * d_s.y + o_s.z * d_s.z);
    const float C = o_s.x * o_s.x + o_s.y * o_s.y + o_s.z * o_s.z - 1.f;

    const float disc = B * B - 4.f * A * C;
    if (disc < 0.f) {
        return false;
    }
    const float sqrt_disc = std::sqrt(disc);
    const float inv_2A = 0.5f / A;
    float t0 = (-B - sqrt_disc) * inv_2A;
    float t1 = (-B + sqrt_disc) * inv_2A;
    if (t0 > t1) {
        std::swap(t0, t1);
    }
    // Half-line: require t1 >= 0 to count as an intersection in front of the origin.
    if (t1 < 0.f) {
        return false;
    }
    // Clamp t_min to 0 (consistent with rayAABBIntersect's half-line convention).
    t_min = std::max(0.f, t0);
    t_max = t1;
    return true;
}

bool CollisionDetection::coneAABBIntersect(const Cone &cone, const vec3 &aabb_min, const vec3 &aabb_max) {
    // Check if apex is inside AABB
    if (cone.apex.x >= aabb_min.x && cone.apex.x <= aabb_max.x && cone.apex.y >= aabb_min.y && cone.apex.y <= aabb_max.y && cone.apex.z >= aabb_min.z && cone.apex.z <= aabb_max.z) {
        return true; // Apex is inside AABB, definite intersection
    }

    // Early rejection using bounding sphere around AABB
    vec3 box_center = 0.5f * (aabb_min + aabb_max);
    vec3 box_half_extents = 0.5f * (aabb_max - aabb_min);
    float box_radius = box_half_extents.magnitude();

    // For infinite cone, check if any AABB corner is inside the cone
    if (cone.height <= 0.0f) {
        // Check all 8 corners of the AABB
        for (int i = 0; i < 8; i++) {
            vec3 corner = make_vec3((i & 1) ? aabb_max.x : aabb_min.x, (i & 2) ? aabb_max.y : aabb_min.y, (i & 4) ? aabb_max.z : aabb_min.z);

            // Vector from apex to corner
            vec3 apex_to_corner = corner - cone.apex;
            float distance_along_axis = apex_to_corner * cone.axis;

            // Point must be in front of apex
            if (distance_along_axis > 0) {
                // Check if point is within cone angle
                float cos_angle = distance_along_axis / apex_to_corner.magnitude();
                if (cos_angle >= cosf(cone.half_angle)) {
                    return true; // This corner is inside the cone
                }
            }
        }

        // Check if cone axis intersects AABB
        // Use ray-AABB intersection with cone axis as ray
        float t_min = 0.0f;
        float t_max = std::numeric_limits<float>::max();

        for (int i = 0; i < 3; i++) {
            float axis_component = (i == 0) ? cone.axis.x : (i == 1) ? cone.axis.y : cone.axis.z;
            float apex_component = (i == 0) ? cone.apex.x : (i == 1) ? cone.apex.y : cone.apex.z;
            float min_component = (i == 0) ? aabb_min.x : (i == 1) ? aabb_min.y : aabb_min.z;
            float max_component = (i == 0) ? aabb_max.x : (i == 1) ? aabb_max.y : aabb_max.z;

            if (std::abs(axis_component) < 1e-6f) {
                // Ray is parallel to slab
                if (apex_component < min_component || apex_component > max_component) {
                    return false; // Ray is outside slab
                }
            } else {
                // Compute intersection t values
                float t1 = (min_component - apex_component) / axis_component;
                float t2 = (max_component - apex_component) / axis_component;

                if (t1 > t2)
                    std::swap(t1, t2);

                t_min = std::max(t_min, t1);
                t_max = std::min(t_max, t2);

                if (t_min > t_max) {
                    return false; // No intersection
                }
            }
        }

        // If we get here, the cone axis intersects the AABB
        // But for narrow cones, we need to check if the AABB is within the cone angle
        if (t_min >= 0 && t_max >= 0) {
            // Check if the intersection region on the axis is within the cone angle
            // Find the closest point on the axis within the intersection region
            float t_check = std::max(0.0f, t_min);
            vec3 axis_point = cone.apex + cone.axis * t_check;

            // Find the closest point in the AABB to this axis point
            vec3 closest_in_box = make_vec3(std::max(aabb_min.x, std::min(axis_point.x, aabb_max.x)), std::max(aabb_min.y, std::min(axis_point.y, aabb_max.y)), std::max(aabb_min.z, std::min(axis_point.z, aabb_max.z)));

            // Check if this closest point is within the cone
            vec3 apex_to_point = closest_in_box - cone.apex;
            float distance_along_axis = apex_to_point * cone.axis;

            if (distance_along_axis > 0) {
                float distance_to_point = apex_to_point.magnitude();
                if (distance_to_point > 0) {
                    float cos_angle = distance_along_axis / distance_to_point;
                    if (cos_angle >= cosf(cone.half_angle)) {
                        return true;
                    }
                }
            }
        }
    } else {
        // Finite cone case
        // Check if any AABB corner is inside the finite cone
        for (int i = 0; i < 8; i++) {
            vec3 corner = make_vec3((i & 1) ? aabb_max.x : aabb_min.x, (i & 2) ? aabb_max.y : aabb_min.y, (i & 4) ? aabb_max.z : aabb_min.z);

            // Vector from apex to corner
            vec3 apex_to_corner = corner - cone.apex;
            float distance_along_axis = apex_to_corner * cone.axis;

            // Check if point is within cone height and in front of apex
            if (distance_along_axis > 0 && distance_along_axis <= cone.height) {
                // Check if point is within cone angle
                float cos_angle = distance_along_axis / apex_to_corner.magnitude();
                if (cos_angle >= cosf(cone.half_angle)) {
                    return true; // This corner is inside the cone
                }
            }
        }

        // Also need to check if cone base intersects AABB
        vec3 base_center = cone.apex + cone.axis * cone.height;
        float base_radius = cone.height * tanf(cone.half_angle);

        // Simple sphere-AABB check for cone base
        vec3 closest_point = make_vec3(std::max(aabb_min.x, std::min(base_center.x, aabb_max.x)), std::max(aabb_min.y, std::min(base_center.y, aabb_max.y)), std::max(aabb_min.z, std::min(base_center.z, aabb_max.z)));

        float dist_sq = (closest_point - base_center).magnitude();
        if (dist_sq <= base_radius) {
            return true; // Base circle intersects AABB
        }
    }

    // More sophisticated tests could be added here for edge cases
    // For now, return false if no intersection found
    return false;
}

bool CollisionDetection::coneAABBIntersectFast(const Cone &cone, const vec3 &aabb_min, const vec3 &aabb_max) {
    // Fast-path cone-AABB intersection optimized for high-throughput filtering
    // Uses aggressive early rejection to eliminate 99%+ of geometry with minimal computation

    // Fast rejection test 1: Check if apex is inside AABB (very common case, worth checking first)
    if (cone.apex.x >= aabb_min.x && cone.apex.x <= aabb_max.x && cone.apex.y >= aabb_min.y && cone.apex.y <= aabb_max.y && cone.apex.z >= aabb_min.z && cone.apex.z <= aabb_max.z) {
        return true; // Apex inside AABB - definite intersection
    }

    // Fast rejection test 2: Behind-apex test (eliminates geometry behind cone)
    vec3 box_center = 0.5f * (aabb_min + aabb_max);
    vec3 apex_to_center = box_center - cone.apex;
    float distance_along_axis = apex_to_center * cone.axis;

    if (distance_along_axis <= 0.0f) {
        return false; // AABB is completely behind cone apex
    }

    // Fast rejection test 3: Height test for finite cones
    if (cone.height > 0.0f && distance_along_axis > cone.height) {
        // Box center is beyond cone height, but we need to check if any part of box is within height
        vec3 box_half_extents = 0.5f * (aabb_max - aabb_min);
        float box_radius = box_half_extents.magnitude();
        if (distance_along_axis - box_radius > cone.height) {
            return false; // Entire AABB is beyond cone height
        }
    }

    // Fast rejection test 4: Cone angle bounding sphere test (fast approximation)
    float max_distance = (cone.height > 0.0f) ? cone.height : distance_along_axis;
    float max_radius_at_distance = max_distance * tanf(cone.half_angle);

    // Find closest point on cone axis to box center
    vec3 axis_point = cone.apex + cone.axis * distance_along_axis;
    float distance_from_axis = (box_center - axis_point).magnitude();

    // Conservative bounding sphere test
    vec3 box_half_extents = 0.5f * (aabb_max - aabb_min);
    float box_radius = box_half_extents.magnitude();

    if (distance_from_axis > max_radius_at_distance + box_radius) {
        return false; // AABB is completely outside cone's maximum radius
    }

    // If we get here, AABB might intersect cone - fall back to precise test
    // This should only happen for a small percentage of AABBs
    return coneAABBIntersect(cone, aabb_min, aabb_max);
}

// -------- RASTERIZATION-BASED COLLISION DETECTION IMPLEMENTATION --------

int CollisionDetection::calculateOptimalBinCount(float cone_half_angle, int geometry_count) {
    // Target: ~1 degree angular resolution, scaled by cone size
    float base_resolution = M_PI / 180.0f; // 1 degree in radians
    float cone_solid_angle = 2.0f * M_PI * (1.0f - cosf(cone_half_angle));
    int optimal_bins = (int) (cone_solid_angle / (base_resolution * base_resolution));

    // Clamp based on geometry complexity and performance
    int min_bins = 64; // Always enough resolution for gap detection
    int max_bins = std::min(1024, geometry_count * 4); // Don't exceed geometry complexity

    return std::clamp(optimal_bins, min_bins, max_bins);
}

std::vector<uint> CollisionDetection::filterPrimitivesParallel(const Cone &cone, const std::vector<uint> &primitive_uuids) {
    std::vector<uint> filtered_uuids;

    if (primitive_uuids.empty()) {
        return filtered_uuids;
    }

    // Reserve space for result vector
    filtered_uuids.reserve(primitive_uuids.size() / 10); // Estimate ~10% will pass filter

#ifdef _OPENMP
    // Use thread-local vectors to avoid synchronization overhead
    const int num_threads = omp_get_max_threads();
    std::vector<std::vector<uint>> thread_results(num_threads);

    // Pre-allocate thread-local storage
    for (int i = 0; i < num_threads; i++) {
        thread_results[i].reserve(primitive_uuids.size() / (num_threads * 10));
    }

// Always parallelize AABB filtering (high value, low overhead)
#pragma omp parallel
    {
        int thread_id = omp_get_thread_num();
        std::vector<uint> &local_results = thread_results[thread_id];

#pragma omp for nowait
        for (int i = 0; i < static_cast<int>(primitive_uuids.size()); i++) {
            uint uuid = primitive_uuids[i];

            // Get primitive vertices and calculate AABB
            if (context->doesPrimitiveExist(uuid)) {
                std::vector<vec3> vertices = context->getPrimitiveVertices(uuid);
                if (!vertices.empty()) {
                    // Calculate AABB from vertices
                    vec3 aabb_min = vertices[0];
                    vec3 aabb_max = vertices[0];
                    for (const vec3 &vertex: vertices) {
                        aabb_min = make_vec3(std::min(aabb_min.x, vertex.x), std::min(aabb_min.y, vertex.y), std::min(aabb_min.z, vertex.z));
                        aabb_max = make_vec3(std::max(aabb_max.x, vertex.x), std::max(aabb_max.y, vertex.y), std::max(aabb_max.z, vertex.z));
                    }

                    // Use fast cone-AABB intersection test
                    if (coneAABBIntersectFast(cone, aabb_min, aabb_max)) {
                        local_results.push_back(uuid);
                    }
                }
            }
        }
    }

    // Merge results from all threads
    size_t total_count = 0;
    for (const auto &thread_result: thread_results) {
        total_count += thread_result.size();
    }

    filtered_uuids.reserve(total_count);
    for (const auto &thread_result: thread_results) {
        filtered_uuids.insert(filtered_uuids.end(), thread_result.begin(), thread_result.end());
    }
#else
    // Serial fallback when OpenMP is not available
    for (size_t i = 0; i < primitive_uuids.size(); i++) {
        uint uuid = primitive_uuids[i];

        // Get primitive vertices and calculate AABB
        if (context->doesPrimitiveExist(uuid)) {
            std::vector<vec3> vertices = context->getPrimitiveVertices(uuid);
            if (!vertices.empty()) {
                // Calculate AABB from vertices
                vec3 aabb_min = vertices[0];
                vec3 aabb_max = vertices[0];
                for (const vec3 &vertex: vertices) {
                    aabb_min = make_vec3(std::min(aabb_min.x, vertex.x), std::min(aabb_min.y, vertex.y), std::min(aabb_min.z, vertex.z));
                    aabb_max = make_vec3(std::max(aabb_max.x, vertex.x), std::max(aabb_max.y, vertex.y), std::max(aabb_max.z, vertex.z));
                }

                // Use fast cone-AABB intersection test
                if (coneAABBIntersectFast(cone, aabb_min, aabb_max)) {
                    filtered_uuids.push_back(uuid);
                }
            }
        }
    }
#endif

    return filtered_uuids;
}

float CollisionDetection::cartesianToSphericalCone(const vec3 &vector, const vec3 &cone_axis, float &theta, float &phi) {
    float distance = vector.magnitude();
    if (distance < 1e-6f) {
        theta = 0.0f;
        phi = 0.0f;
        return 0.0f;
    }

    vec3 normalized_vector = vector / distance;

    // Calculate phi (polar angle from cone axis)
    float cos_phi = normalized_vector * cone_axis;
    phi = acosf(std::clamp(cos_phi, -1.0f, 1.0f));

    // Calculate theta (azimuthal angle around cone axis)
    // Create orthonormal basis from cone axis
    vec3 up = (abs(cone_axis.z) < 0.999f) ? make_vec3(0, 0, 1) : make_vec3(1, 0, 0);
    vec3 right = cross(cone_axis, up);
    right.normalize();
    vec3 forward = cross(right, cone_axis);

    // Project vector onto perpendicular plane
    vec3 projected = normalized_vector - cone_axis * cos_phi;
    if (projected.magnitude() > 1e-6f) {
        projected.normalize();
        float cos_theta = projected * right;
        float sin_theta = projected * forward;
        theta = atan2f(sin_theta, cos_theta);
        if (theta < 0.0f)
            theta += 2.0f * M_PI; // Ensure [0, 2π]
    } else {
        theta = 0.0f; // Vector is along cone axis
    }

    return distance;
}

bool CollisionDetection::sphericalCoordsToBinIndices(float theta, float phi, const AngularBins &bins, int &theta_bin, int &phi_bin) {
    // Check if angles are within valid cone range
    if (phi < 0.0f || theta < 0.0f || theta >= 2.0f * M_PI) {
        return false;
    }

    // Map to bin indices
    theta_bin = (int) (theta * bins.theta_divisions / (2.0f * M_PI));
    phi_bin = (int) (phi * bins.phi_divisions / M_PI); // Assume phi range is [0, PI] for full sphere

    // Clamp to valid ranges
    theta_bin = std::clamp(theta_bin, 0, bins.theta_divisions - 1);
    phi_bin = std::clamp(phi_bin, 0, bins.phi_divisions - 1);

    return true;
}

void CollisionDetection::projectGeometryToBins(const Cone &cone, const std::vector<uint> &filtered_uuids, AngularBins &bins) {
    bins.clear();

    const int PARALLEL_THRESHOLD = 500; // Empirically determined threshold

    if (filtered_uuids.size() > PARALLEL_THRESHOLD) {
// Conditional parallel projection for large geometry sets
#ifdef _OPENMP
        const int num_threads = omp_get_max_threads();
        std::vector<AngularBins> thread_bins(num_threads, AngularBins(bins.theta_divisions, bins.phi_divisions));

#pragma omp parallel
        {
            int thread_id = omp_get_thread_num();
            AngularBins &local_bins = thread_bins[thread_id];

#pragma omp for nowait
            for (int i = 0; i < static_cast<int>(filtered_uuids.size()); i++) {
                uint uuid = filtered_uuids[i];

                if (context->doesPrimitiveExist(uuid)) {
                    std::vector<vec3> vertices = context->getPrimitiveVertices(uuid);

                    // Project each vertex to spherical coordinates
                    for (const vec3 &vertex: vertices) {
                        vec3 apex_to_vertex = vertex - cone.apex;
                        float distance = apex_to_vertex.magnitude();

                        if (distance > 1e-6f) {
                            float theta, phi;
                            cartesianToSphericalCone(apex_to_vertex, cone.axis, theta, phi);

                            // Skip if outside cone angle
                            if (phi <= cone.half_angle) {
                                int theta_bin, phi_bin;
                                if (sphericalCoordsToBinIndices(theta, phi, local_bins, theta_bin, phi_bin)) {
                                    local_bins.setCovered(theta_bin, phi_bin, distance);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Merge thread-local bins into global bins
        for (const auto &thread_bin: thread_bins) {
            for (int theta = 0; theta < bins.theta_divisions; theta++) {
                for (int phi = 0; phi < bins.phi_divisions; phi++) {
                    if (thread_bin.isCovered(theta, phi)) {
                        int index = theta * bins.phi_divisions + phi;
                        float thread_depth = thread_bin.depth_values[index];
                        bins.setCovered(theta, phi, thread_depth);
                    }
                }
            }
        }
#else
        // Fallback to serial if OpenMP not available
        projectGeometryToBinsSerial(cone, filtered_uuids, bins);
#endif
    } else {
        // Serial projection for small geometry sets
        projectGeometryToBinsSerial(cone, filtered_uuids, bins);
    }
}

void CollisionDetection::projectGeometryToBinsSerial(const Cone &cone, const std::vector<uint> &filtered_uuids, AngularBins &bins) {
    for (uint uuid: filtered_uuids) {
        if (context->doesPrimitiveExist(uuid)) {
            std::vector<vec3> vertices = context->getPrimitiveVertices(uuid);

            // Project each vertex to spherical coordinates
            for (const vec3 &vertex: vertices) {
                vec3 apex_to_vertex = vertex - cone.apex;
                float distance = apex_to_vertex.magnitude();

                if (distance > 1e-6f) {
                    float theta, phi;
                    cartesianToSphericalCone(apex_to_vertex, cone.axis, theta, phi);

                    // Skip if outside cone angle
                    if (phi <= cone.half_angle) {
                        int theta_bin, phi_bin;
                        if (sphericalCoordsToBinIndices(theta, phi, bins, theta_bin, phi_bin)) {
                            bins.setCovered(theta_bin, phi_bin, distance);
                        }
                    }
                }
            }
        }
    }
}

std::vector<CollisionDetection::Gap> CollisionDetection::findGapsInCoverageMap(const AngularBins &bins, const Cone &cone) {
    std::vector<Gap> gaps;

    // Connected component analysis to find contiguous free regions
    std::vector<std::vector<bool>> visited(bins.theta_divisions, std::vector<bool>(bins.phi_divisions, false));

    for (int theta = 0; theta < bins.theta_divisions; theta++) {
        for (int phi = 0; phi < bins.phi_divisions; phi++) {
            if (!bins.isCovered(theta, phi) && !visited[theta][phi]) {
                // Found start of new gap - flood fill to find full extent
                Gap gap = floodFillGap(bins, theta, phi, visited, cone);

                // Only keep gaps meeting minimum size thresholds
                const float MIN_GAP_SIZE_STERADIANS = 0.01f; // Minimum gap size
                if (gap.angular_size > MIN_GAP_SIZE_STERADIANS) {
                    gaps.push_back(gap);
                }
            }
        }
    }

    // Sort gaps by angular size (largest first)
    std::sort(gaps.begin(), gaps.end(), [](const Gap &a, const Gap &b) { return a.angular_size > b.angular_size; });

    return gaps;
}

CollisionDetection::Gap CollisionDetection::floodFillGap(const AngularBins &bins, int start_theta, int start_phi, std::vector<std::vector<bool>> &visited, const Cone &cone) {
    Gap gap;
    std::queue<std::pair<int, int>> queue;
    queue.push({start_theta, start_phi});

    float total_solid_angle = 0;
    vec3 weighted_center(0, 0, 0);

    while (!queue.empty()) {
        auto [theta, phi] = queue.front();
        queue.pop();

        if (visited[theta][phi] || bins.isCovered(theta, phi))
            continue;
        visited[theta][phi] = true;

        // Calculate solid angle contribution of this bin
        float bin_solid_angle = calculateBinSolidAngle(theta, phi, bins, cone.half_angle);
        total_solid_angle += bin_solid_angle;

        // Accumulate weighted center direction
        vec3 bin_direction = binIndicesToCartesian(theta, phi, bins, cone);
        weighted_center = weighted_center + bin_direction * bin_solid_angle;

        // Add unoccupied neighbors to queue
        addUnoccupiedNeighbors(theta, phi, bins, visited, queue);
    }

    gap.angular_size = total_solid_angle;
    gap.center_direction = weighted_center.magnitude() > 1e-6f ? weighted_center.normalize() : cone.axis;

    return gap;
}

float CollisionDetection::calculateBinSolidAngle(int theta_bin, int phi_bin, const AngularBins &bins, float cone_half_angle) {
    // Calculate solid angle of a single bin
    float theta_step = 2.0f * M_PI / bins.theta_divisions;
    float phi_step = cone_half_angle / bins.phi_divisions;

    // For small angles, solid angle ≈ θ_step × φ_step × sin(φ)
    float phi = (phi_bin + 0.5f) * phi_step;
    return theta_step * phi_step * sinf(phi);
}

vec3 CollisionDetection::binIndicesToCartesian(int theta_bin, int phi_bin, const AngularBins &bins, const Cone &cone) {
    // Convert bin indices back to cartesian direction
    float theta = (theta_bin + 0.5f) * 2.0f * M_PI / bins.theta_divisions;
    float phi = (phi_bin + 0.5f) * cone.half_angle / bins.phi_divisions;

    // Create orthonormal basis from cone axis (same as in cartesianToSphericalCone)
    vec3 up = (abs(cone.axis.z) < 0.999f) ? make_vec3(0, 0, 1) : make_vec3(1, 0, 0);
    vec3 right = cross(cone.axis, up);
    right.normalize();
    vec3 forward = cross(right, cone.axis);

    // Convert spherical to cartesian
    float sin_phi = sinf(phi);
    float cos_phi = cosf(phi);
    float sin_theta = sinf(theta);
    float cos_theta = cosf(theta);

    vec3 direction = cone.axis * cos_phi + (right * cos_theta + forward * sin_theta) * sin_phi;
    return direction.normalize();
}

void CollisionDetection::addUnoccupiedNeighbors(int theta, int phi, const AngularBins &bins, std::vector<std::vector<bool>> &visited, std::queue<std::pair<int, int>> &queue) {
    // Add 4-connected neighbors (up, down, left, right in bin space)
    const int neighbors[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};

    for (int i = 0; i < 4; i++) {
        int new_theta = theta + neighbors[i][0];
        int new_phi = phi + neighbors[i][1];

        // Handle theta wraparound (circular)
        if (new_theta < 0)
            new_theta += bins.theta_divisions;
        if (new_theta >= bins.theta_divisions)
            new_theta -= bins.theta_divisions;

        // Check phi bounds (no wraparound)
        if (new_phi >= 0 && new_phi < bins.phi_divisions) {
            if (!visited[new_theta][new_phi] && !bins.isCovered(new_theta, new_phi)) {
                queue.push({new_theta, new_phi});
            }
        }
    }
}

// -------- MAIN RASTERIZED FINDOPTIMALCONEPATH IMPLEMENTATION --------

void CollisionDetection::validateConeQuery(const std::string &caller, const vec3 &axis, float half_angle, float max_half_angle, float height, bool zero_height_means_unlimited, int sample_count) const {
    const std::string prefix = "ERROR (CollisionDetection::" + caller + "): ";
    if (!(axis.magnitude() > 0.f) || !std::isfinite(axis.x) || !std::isfinite(axis.y) || !std::isfinite(axis.z)) {
        helios_runtime_error(prefix + "Cone axis must be a finite, non-zero vector.");
    }
    if (!(half_angle > 0.f && half_angle <= max_half_angle)) {
        helios_runtime_error(prefix + "Cone half-angle must be greater than 0 and at most " + std::to_string(max_half_angle) + " radians (got " + std::to_string(half_angle) + ").");
    }
    const bool height_valid = zero_height_means_unlimited ? (height >= 0.f) : (height > 0.f);
    if (!height_valid || !std::isfinite(height)) {
        helios_runtime_error(prefix + "Cone height must be " + std::string(zero_height_means_unlimited ? "zero (unlimited) or positive" : "positive") + " (got " + std::to_string(height) + ").");
    }
    if (sample_count <= 0) {
        helios_runtime_error(prefix + "Number of sample rays must be positive (got " + std::to_string(sample_count) + ").");
    }
}

CollisionDetection::OptimalPathResult CollisionDetection::findOptimalConePath(const vec3 &apex, const vec3 &centralAxis, float half_angle, float height, int initialSamples) {

    validateConeQuery("findOptimalConePath", centralAxis, half_angle, float(M_PI), height, true, initialSamples);

    OptimalPathResult result;
    result.direction = centralAxis;
    result.direction.normalize();
    result.collisionCount = 0;
    result.confidence = 0.0f;

    // Build or refresh the acceleration structure as the other queries do. Without this, the first query on a new object (or
    // one after clearBVH()) found no nodes and reported a clear path without casting a ray.
    ensureBVHCurrent();

    if (bvh_nodes.empty()) {
        // No geometry to collide with, central axis is optimal
        result.confidence = 1.0f;
        return result;
    }

    // Use original fish-eye camera gap detection algorithm
    std::vector<Gap> detected_gaps = detectGapsInCone(apex, centralAxis, half_angle, height, initialSamples);

    if (detected_gaps.empty()) {
        // No gaps found, fall back to central axis
        // if (printmessages) {
        //     std::cerr << "WARNING: No gaps detected in cone, using central axis" << std::endl;
        // }
        result.confidence = 0.1f;
        return result;
    }

    // Score gaps using fish-eye metric
    scoreGapsByFishEyeMetric(detected_gaps, centralAxis);

    // Find optimal direction toward highest-scoring gap
    result.direction = findOptimalGapDirection(detected_gaps, centralAxis);

    // Count collisions along optimal direction for reporting using modern ray-tracing
    float max_distance = (height > 0.0f) ? height : -1.0f;
    HitResult direction_hit = castRay(apex, result.direction, max_distance);
    result.collisionCount = direction_hit.hit ? 1 : 0;

    // Calculate confidence based on gap quality
    if (!detected_gaps.empty()) {
        // Higher confidence for larger, well-defined gaps
        const Gap &best_gap = detected_gaps[0]; // Assuming first is best after sorting
        result.confidence = std::min(1.0f, best_gap.angular_size * 10.0f); // Scale angular size to confidence
    }

    return result;
}

#ifdef HELIOS_CUDA_AVAILABLE
void CollisionDetection::allocateGPUMemory() {
    if (gpu_memory_allocated) {
        freeGPUMemory(); // Clean up existing allocation
    }

    if (bvh_nodes.empty() || primitive_indices.empty()) {
        return; // Nothing to allocate
    }

    // Initialize pointers to nullptr for safety
    d_bvh_nodes = nullptr;
    d_primitive_indices = nullptr;

    // GPU acceleration is only ever enabled when a usable GPU was found, so reaching this means the device went away.
    if (!isGPUAvailable()) {
        helios_runtime_error("ERROR (CollisionDetection::allocateGPUMemory): GPU acceleration is enabled but no usable GPU is available. Call disableGPUAcceleration() to use the CPU.");
    }

    // Calculate sizes
    size_t bvh_size = bvh_nodes.size() * sizeof(GPUBVHNode);
    size_t indices_size = primitive_indices.size() * sizeof(uint);

    // Validate sizes are reasonable
    if (bvh_size == 0 || indices_size == 0) {
        helios_runtime_error("ERROR: Invalid BVH or primitive data sizes for GPU allocation");
    }

    // Allocate BVH nodes
    cudaError_t err = cudaMalloc(&d_bvh_nodes, bvh_size);
    if (err != cudaSuccess) {
        d_bvh_nodes = nullptr;
        helios_runtime_error("ERROR (CollisionDetection::allocateGPUMemory): Failed to allocate " + std::to_string(bvh_size) + " bytes of GPU memory for the BVH nodes (" + cudaGetErrorString(err) +
                             "). Free GPU memory or call disableGPUAcceleration() to use the CPU.");
    }

    // Allocate primitive indices
    err = cudaMalloc((void **) &d_primitive_indices, indices_size);
    if (err != cudaSuccess) {
        cudaFree(d_bvh_nodes);
        d_bvh_nodes = nullptr;
        d_primitive_indices = nullptr;
        helios_runtime_error("ERROR (CollisionDetection::allocateGPUMemory): Failed to allocate " + std::to_string(indices_size) + " bytes of GPU memory for the primitive indices (" + cudaGetErrorString(err) +
                             "). Free GPU memory or call disableGPUAcceleration() to use the CPU.");
    }

    // Mark as allocated only after both allocations succeeded
    gpu_memory_allocated = true;
}
#endif

#ifdef HELIOS_CUDA_AVAILABLE
void CollisionDetection::freeGPUMemory() {
    if (!gpu_memory_allocated)
        return;

    if (d_bvh_nodes) {
        cudaFree(d_bvh_nodes);
        d_bvh_nodes = nullptr;
    }

    if (d_primitive_indices) {
        cudaFree(d_primitive_indices);
        d_primitive_indices = nullptr;
    }

    if (d_primitive_aabb_min) {
        cudaFree(d_primitive_aabb_min);
        d_primitive_aabb_min = nullptr;
    }
    if (d_primitive_aabb_max) {
        cudaFree(d_primitive_aabb_max);
        d_primitive_aabb_max = nullptr;
    }

    if (d_primitive_types) {
        cudaFree(d_primitive_types);
        d_primitive_types = nullptr;
    }

    if (d_primitive_vertices) {
        cudaFree(d_primitive_vertices);
        d_primitive_vertices = nullptr;
    }

    if (d_vertex_offsets) {
        cudaFree(d_vertex_offsets);
        d_vertex_offsets = nullptr;
    }

    if (d_mask_data) {
        cudaFree(d_mask_data);
        d_mask_data = nullptr;
    }
    if (d_mask_offsets) {
        cudaFree(d_mask_offsets);
        d_mask_offsets = nullptr;
    }
    if (d_mask_sizes) {
        cudaFree(d_mask_sizes);
        d_mask_sizes = nullptr;
    }
    if (d_mask_IDs) {
        cudaFree(d_mask_IDs);
        d_mask_IDs = nullptr;
    }
    if (d_uv_data) {
        cudaFree(d_uv_data);
        d_uv_data = nullptr;
    }
    if (d_uv_IDs) {
        cudaFree(d_uv_IDs);
        d_uv_IDs = nullptr;
    }
    d_gpu_has_masks = false;

    d_gpu_node_count = 0;
    d_gpu_primitive_count = 0;
    d_gpu_total_vertex_count = 0;

    gpu_memory_allocated = false;
}
#endif

#ifdef HELIOS_CUDA_AVAILABLE
void CollisionDetection::transferBVHToGPU() {
    if (!gpu_acceleration_enabled) {
        return;
    }

    // Always reallocate GPU memory to handle size changes
    if (gpu_memory_allocated) {
        freeGPUMemory();
    }
    if (bvh_nodes.empty()) {
        return; // nothing to make resident; the old scene has been released above
    }
    allocateGPUMemory();

    // If any step below throws, release everything uploaded so far, so that a partly resident scene is never used.
    struct FreeDeviceSceneOnThrow {
        CollisionDetection *collision;
        bool upload_complete = false;
        ~FreeDeviceSceneOnThrow() {
            if (!upload_complete) {
                collision->freeGPUMemory();
            }
        }
    } free_on_throw{this};

    // Verify allocation succeeded
    if (!gpu_memory_allocated || d_bvh_nodes == nullptr || d_primitive_indices == nullptr) {
        helios_runtime_error("ERROR: Failed to allocate GPU memory for BVH transfer");
    }

    // Convert CPU BVH to GPU format
    std::vector<GPUBVHNode> gpu_nodes(bvh_nodes.size());
    for (size_t i = 0; i < bvh_nodes.size(); i++) {
        const BVHNode &cpu_node = bvh_nodes[i];
        GPUBVHNode &gpu_node = gpu_nodes[i];

        gpu_node.aabb_min = heliosVecToFloat3(cpu_node.aabb_min);
        gpu_node.aabb_max = heliosVecToFloat3(cpu_node.aabb_max);
        gpu_node.left_child = cpu_node.left_child;
        gpu_node.right_child = cpu_node.right_child;
        gpu_node.primitive_start = cpu_node.primitive_start;
        gpu_node.primitive_count = cpu_node.primitive_count;
        gpu_node.is_leaf = cpu_node.is_leaf ? 1 : 0;
        gpu_node.padding = 0;
    }

    // Transfer to GPU
    cudaError_t err = cudaMemcpy(d_bvh_nodes, gpu_nodes.data(), gpu_nodes.size() * sizeof(GPUBVHNode), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        helios_runtime_error("CUDA error transferring BVH nodes: " + std::string(cudaGetErrorString(err)));
    }

    err = cudaMemcpy(d_primitive_indices, primitive_indices.data(), primitive_indices.size() * sizeof(uint), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        helios_runtime_error("CUDA error transferring primitive indices: " + std::string(cudaGetErrorString(err)));
    }

    // Primitive bounding boxes in BVH order, resident for the box queries of findCollisions().
    std::vector<float3> primitive_aabb_min(primitive_indices.size());
    std::vector<float3> primitive_aabb_max(primitive_indices.size());
    for (size_t i = 0; i < primitive_indices.size(); i++) {
        const auto cached_aabb = primitive_aabbs_cache.find(primitive_indices[i]);
        if (cached_aabb == primitive_aabbs_cache.end()) {
            helios_runtime_error("ERROR (CollisionDetection::transferBVHToGPU): Primitive " + std::to_string(primitive_indices[i]) + " is in the BVH but has no cached bounding box. Rebuild the BVH with buildBVH().");
        }
        primitive_aabb_min[i] = heliosVecToFloat3(cached_aabb->second.first);
        primitive_aabb_max[i] = heliosVecToFloat3(cached_aabb->second.second);
    }
    const size_t primitive_aabb_size = primitive_indices.size() * sizeof(float3);
    if ((err = cudaMalloc(&d_primitive_aabb_min, primitive_aabb_size)) != cudaSuccess) {
        helios_runtime_error("CUDA error allocating GPU primitive bounding boxes: " + std::string(cudaGetErrorString(err)));
    }
    if ((err = cudaMalloc(&d_primitive_aabb_max, primitive_aabb_size)) != cudaSuccess) {
        helios_runtime_error("CUDA error allocating GPU primitive bounding boxes: " + std::string(cudaGetErrorString(err)));
    }
    if ((err = cudaMemcpy(d_primitive_aabb_min, primitive_aabb_min.data(), primitive_aabb_size, cudaMemcpyHostToDevice)) != cudaSuccess) {
        helios_runtime_error("CUDA error transferring primitive bounding boxes: " + std::string(cudaGetErrorString(err)));
    }
    if ((err = cudaMemcpy(d_primitive_aabb_max, primitive_aabb_max.data(), primitive_aabb_size, cudaMemcpyHostToDevice)) != cudaSuccess) {
        helios_runtime_error("CUDA error transferring primitive bounding boxes: " + std::string(cudaGetErrorString(err)));
    }

    // Upload the full scene geometry (primitive types, packed vertices, vertex offsets) so it stays resident on the
    // device across many chunked ray casts. Previously every GPU ray batch re-extracted and re-uploaded all of this;
    // making it resident is what keeps chunked synthetic scans from re-uploading the scene once per chunk.
    std::vector<int> primitive_types;
    std::vector<float> primitive_vertices_xyz; // flat xyz, 4 vertices (12 floats) per primitive
    std::vector<unsigned int> vertex_offsets;
    std::vector<unsigned char> mask_data;
    std::vector<unsigned int> mask_offsets;
    std::vector<int> mask_sizes;
    std::vector<int> mask_IDs;
    std::vector<float> uv_data;
    std::vector<int> uv_IDs;
    buildGPUGeometrySoA(primitive_types, primitive_vertices_xyz, vertex_offsets, mask_data, mask_offsets, mask_sizes, mask_IDs, uv_data, uv_IDs);

    d_gpu_node_count = static_cast<int>(bvh_nodes.size());
    d_gpu_primitive_count = static_cast<int>(primitive_indices.size());
    d_gpu_total_vertex_count = static_cast<int>(primitive_vertices_xyz.size() / 3);

    const size_t types_size = primitive_types.size() * sizeof(int);
    const size_t vertices_size = primitive_vertices_xyz.size() * sizeof(float); // == total_vertex_count * sizeof(float3)
    const size_t offsets_size = vertex_offsets.size() * sizeof(unsigned int);

    if ((err = cudaMalloc(&d_primitive_types, types_size)) != cudaSuccess) {
        helios_runtime_error("CUDA error allocating GPU primitive types: " + std::string(cudaGetErrorString(err)));
    }
    if ((err = cudaMalloc(&d_primitive_vertices, vertices_size)) != cudaSuccess) {
        helios_runtime_error("CUDA error allocating GPU primitive vertices: " + std::string(cudaGetErrorString(err)));
    }
    if ((err = cudaMalloc(&d_vertex_offsets, offsets_size)) != cudaSuccess) {
        helios_runtime_error("CUDA error allocating GPU vertex offsets: " + std::string(cudaGetErrorString(err)));
    }

    if ((err = cudaMemcpy(d_primitive_types, primitive_types.data(), types_size, cudaMemcpyHostToDevice)) != cudaSuccess) {
        helios_runtime_error("CUDA error transferring primitive types: " + std::string(cudaGetErrorString(err)));
    }
    if ((err = cudaMemcpy(d_primitive_vertices, primitive_vertices_xyz.data(), vertices_size, cudaMemcpyHostToDevice)) != cudaSuccess) {
        helios_runtime_error("CUDA error transferring primitive vertices: " + std::string(cudaGetErrorString(err)));
    }
    if ((err = cudaMemcpy(d_vertex_offsets, vertex_offsets.data(), offsets_size, cudaMemcpyHostToDevice)) != cudaSuccess) {
        helios_runtime_error("CUDA error transferring vertex offsets: " + std::string(cudaGetErrorString(err)));
    }

    // Upload the texture-transparency SoA so the kernel can reject hits on transparent texels (parity with the CPU
    // isHitTexelOpaque path). The per-primitive mask_IDs/uv arrays always upload (one int per primitive, cheap); the
    // potentially-large mask pixel data and per-mask metadata only upload when at least one primitive has a mask.
    d_gpu_has_masks = !mask_offsets.empty();

    const size_t mask_IDs_size = mask_IDs.size() * sizeof(int);
    const size_t uv_data_size = uv_data.size() * sizeof(float);
    const size_t uv_IDs_size = uv_IDs.size() * sizeof(int);
    if ((err = cudaMalloc(&d_mask_IDs, mask_IDs_size)) != cudaSuccess) {
        helios_runtime_error("CUDA error allocating GPU mask IDs: " + std::string(cudaGetErrorString(err)));
    }
    if ((err = cudaMalloc(&d_uv_data, uv_data_size)) != cudaSuccess) {
        helios_runtime_error("CUDA error allocating GPU UV data: " + std::string(cudaGetErrorString(err)));
    }
    if ((err = cudaMalloc(&d_uv_IDs, uv_IDs_size)) != cudaSuccess) {
        helios_runtime_error("CUDA error allocating GPU UV IDs: " + std::string(cudaGetErrorString(err)));
    }
    if ((err = cudaMemcpy(d_mask_IDs, mask_IDs.data(), mask_IDs_size, cudaMemcpyHostToDevice)) != cudaSuccess) {
        helios_runtime_error("CUDA error transferring mask IDs: " + std::string(cudaGetErrorString(err)));
    }
    if ((err = cudaMemcpy(d_uv_data, uv_data.data(), uv_data_size, cudaMemcpyHostToDevice)) != cudaSuccess) {
        helios_runtime_error("CUDA error transferring UV data: " + std::string(cudaGetErrorString(err)));
    }
    if ((err = cudaMemcpy(d_uv_IDs, uv_IDs.data(), uv_IDs_size, cudaMemcpyHostToDevice)) != cudaSuccess) {
        helios_runtime_error("CUDA error transferring UV IDs: " + std::string(cudaGetErrorString(err)));
    }

    if (d_gpu_has_masks) {
        const size_t mask_data_size = mask_data.size() * sizeof(unsigned char);
        const size_t mask_offsets_size = mask_offsets.size() * sizeof(unsigned int);
        const size_t mask_sizes_size = mask_sizes.size() * sizeof(int);
        if ((err = cudaMalloc(&d_mask_data, mask_data_size)) != cudaSuccess) {
            helios_runtime_error("CUDA error allocating GPU mask data: " + std::string(cudaGetErrorString(err)));
        }
        if ((err = cudaMalloc(&d_mask_offsets, mask_offsets_size)) != cudaSuccess) {
            helios_runtime_error("CUDA error allocating GPU mask offsets: " + std::string(cudaGetErrorString(err)));
        }
        if ((err = cudaMalloc(&d_mask_sizes, mask_sizes_size)) != cudaSuccess) {
            helios_runtime_error("CUDA error allocating GPU mask sizes: " + std::string(cudaGetErrorString(err)));
        }
        if ((err = cudaMemcpy(d_mask_data, mask_data.data(), mask_data_size, cudaMemcpyHostToDevice)) != cudaSuccess) {
            helios_runtime_error("CUDA error transferring mask data: " + std::string(cudaGetErrorString(err)));
        }
        if ((err = cudaMemcpy(d_mask_offsets, mask_offsets.data(), mask_offsets_size, cudaMemcpyHostToDevice)) != cudaSuccess) {
            helios_runtime_error("CUDA error transferring mask offsets: " + std::string(cudaGetErrorString(err)));
        }
        if ((err = cudaMemcpy(d_mask_sizes, mask_sizes.data(), mask_sizes_size, cudaMemcpyHostToDevice)) != cudaSuccess) {
            helios_runtime_error("CUDA error transferring mask sizes: " + std::string(cudaGetErrorString(err)));
        }
    }

    gpu_resident_bvh_generation = bvh_generation;
    gpu_deletion_check_revision = std::numeric_limits<uint64_t>::max(); // not yet checked for deleted primitives
    free_on_throw.upload_complete = true;
}

void CollisionDetection::buildGPUGeometrySoA(std::vector<int> &primitive_types, std::vector<float> &primitive_vertices_xyz, std::vector<unsigned int> &vertex_offsets, std::vector<unsigned char> &mask_data, std::vector<unsigned int> &mask_offsets,
                                             std::vector<int> &mask_sizes, std::vector<int> &mask_IDs, std::vector<float> &uv_data, std::vector<int> &uv_IDs) {
    // Pack each primitive (in primitive_indices/BVH order) into exactly 4 vertices so vertex_offset == i*4. Triangles
    // use 3 vertices + 1 pad, patches use 4, voxels store [min, max, pad, pad]. This mirrors the packing the kernel
    // expects (CollisionDetection.cu rayPrimitiveBVHKernel) and the convention castRaysGPU previously built inline.
    const size_t nprim = primitive_indices.size();
    primitive_types.assign(nprim, 0);
    vertex_offsets.assign(nprim, 0);
    primitive_vertices_xyz.clear();
    primitive_vertices_xyz.reserve(nprim * 4 * 3);

    // Texture-transparency SoA, mirroring the CPU isHitTexelOpaque() path so a GPU ray passes through transparent texels.
    // Masks are de-duplicated by texture file (many leaf patches share one PNG), so mask_offsets/mask_sizes index a small
    // set of distinct masks while mask_IDs is per-primitive. uv_data carries 4 vec2 per primitive (xy floats, padded);
    // uv_IDs[i] >= 0 marks a primitive that has explicit per-vertex UVs (else parametric for patches, opaque for triangles).
    mask_data.clear();
    mask_offsets.clear();
    mask_sizes.clear();
    mask_IDs.assign(nprim, -1);
    uv_data.assign(nprim * 4 * 2, 0.f);
    uv_IDs.assign(nprim, -1);
    std::map<std::string, int> texture_to_mask_idx; // texture file -> index into mask_offsets/mask_sizes

    helios::WarningAggregator primitive_vertex_warnings;
    primitive_vertex_warnings.setEnabled(printmessages);

    auto push_vertex = [&](const helios::vec3 &v) {
        primitive_vertices_xyz.push_back(v.x);
        primitive_vertices_xyz.push_back(v.y);
        primitive_vertices_xyz.push_back(v.z);
    };
    auto push_zero = [&]() { push_vertex(make_vec3(0, 0, 0)); };

    unsigned int vertex_index = 0;
    for (size_t i = 0; i < nprim; i++) {
        vertex_offsets[i] = vertex_index;

        const uint UUID = primitive_indices[i];
        if (!context->doesPrimitiveExist(UUID)) {
            // Deleted since the BVH was built (automatic rebuilds disabled). -1 is GPU_PRIMITIVE_TYPE_DELETED in
            // CollisionDetection.cu: rays pass through it, as the CPU traversal passes through deleted primitives.
            primitive_types[i] = -1;
            for (int v = 0; v < 4; v++) {
                push_zero();
            }
            vertex_index += 4;
            continue;
        }
        PrimitiveType ptype = context->getPrimitiveType(UUID);
        primitive_types[i] = static_cast<int>(ptype);

        // Texture transparency: only patches/triangles carry a mask. De-duplicate the flattened mask by texture file.
        if ((ptype == PRIMITIVE_TYPE_PATCH || ptype == PRIMITIVE_TYPE_TRIANGLE) && context->primitiveTextureHasTransparencyChannel(UUID)) {
            const std::string texfile = context->getPrimitiveTextureFile(UUID);
            auto cached = texture_to_mask_idx.find(texfile);
            int mask_idx;
            if (cached != texture_to_mask_idx.end()) {
                mask_idx = cached->second;
            } else {
                const std::vector<std::vector<bool>> *trans = context->getPrimitiveTextureTransparencyData(UUID);
                helios::int2 tex_size = context->getPrimitiveTextureSize(UUID);
                mask_idx = static_cast<int>(mask_offsets.size());
                mask_offsets.push_back(static_cast<unsigned int>(mask_data.size()));
                mask_sizes.push_back(tex_size.x);
                mask_sizes.push_back(tex_size.y);
                // Flatten row-major [y][x] (row 0 = top) into bytes, matching the kernel's offset + y*width + x lookup.
                for (int y = 0; y < tex_size.y; y++) {
                    for (int x = 0; x < tex_size.x; x++) {
                        mask_data.push_back((trans != nullptr && y < static_cast<int>(trans->size()) && x < static_cast<int>((*trans)[y].size()) && (*trans)[y][x]) ? 1u : 0u);
                    }
                }
                texture_to_mask_idx[texfile] = mask_idx;
            }
            mask_IDs[i] = mask_idx;

            // Store per-vertex UVs when present (patch needs 4, triangle needs 3) so the kernel reproduces the CPU
            // interpolation. Missing/short UV sets leave uv_IDs[i] = -1 (patch falls back to parametric, triangle to solid).
            std::vector<vec2> uv = context->getPrimitiveTextureUV(UUID);
            const size_t need = (ptype == PRIMITIVE_TYPE_PATCH) ? 4 : 3;
            if (uv.size() >= need) {
                for (size_t v = 0; v < need; v++) {
                    uv_data[i * 8 + v * 2 + 0] = uv[v].x;
                    uv_data[i * 8 + v * 2 + 1] = uv[v].y;
                }
                uv_IDs[i] = 1;
            }
        }

        std::vector<vec3> vertices = context->getPrimitiveVertices(UUID);

        if (ptype == PRIMITIVE_TYPE_TRIANGLE) {
            if (vertices.size() >= 3) {
                for (int v = 0; v < 3; v++) {
                    push_vertex(vertices[v]);
                }
                push_zero(); // pad to 4
            } else {
                primitive_vertex_warnings.addWarning("triangle_wrong_vertex_count", "Triangle primitive " + std::to_string(primitive_indices[i]) + " has " + std::to_string(vertices.size()) + " vertices");
                for (int v = 0; v < 4; v++) {
                    push_zero();
                }
            }
        } else if (ptype == PRIMITIVE_TYPE_PATCH) {
            if (vertices.size() >= 4) {
                for (int v = 0; v < 4; v++) {
                    push_vertex(vertices[v]);
                }
            } else {
                primitive_vertex_warnings.addWarning("patch_wrong_vertex_count", "Patch primitive " + std::to_string(primitive_indices[i]) + " has " + std::to_string(vertices.size()) + " vertices");
                for (int v = 0; v < 4; v++) {
                    push_zero();
                }
            }
        } else if (ptype == PRIMITIVE_TYPE_VOXEL) {
            // A voxel may be rotated about z, so it is stored as an oriented box, as the CPU intersectCachedPrimitive() reads
            // it: v0 = vertex 0 and v1 = the opposite corner (vertex 6), and v2, v3 = the unit x and y axes along the edges
            // from vertex 0 to vertices 1 and 3. The kernel takes z as their cross product. A zero-length edge (a voxel scaled
            // to nothing) stores a zero axis, which the kernel treats as a voxel that cannot be hit.
            if (vertices.size() == 8) {
                auto unitEdge = [](const vec3 &edge) {
                    const float edge_length = edge.magnitude();
                    return (edge_length == 0.f) ? make_vec3(0, 0, 0) : make_vec3(edge.x / edge_length, edge.y / edge_length, edge.z / edge_length);
                };
                push_vertex(vertices[0]);
                push_vertex(vertices[6]);
                push_vertex(unitEdge(vertices[1] - vertices[0]));
                push_vertex(unitEdge(vertices[3] - vertices[0]));
            } else {
                primitive_vertex_warnings.addWarning("voxel_wrong_vertex_count", "Voxel primitive " + std::to_string(primitive_indices[i]) + " has " + std::to_string(vertices.size()) + " vertices");
                for (int v = 0; v < 4; v++) {
                    push_zero();
                }
            }
        } else {
            for (int v = 0; v < 4; v++) {
                push_zero();
            }
        }
        vertex_index += 4;
    }

    primitive_vertex_warnings.report(std::cerr);
}
#endif

void CollisionDetection::markBVHDirty() {
    // Clear internal tracking so BVH will be rebuilt on next access
    last_processed_uuids.clear();
    last_processed_deleted_uuids.clear();
    last_bvh_geometry.clear();
    bvh_dirty = true;

    // The recorded subset is gone, so there is nothing left to keep excluding; drop the restriction along with it
    // (rebuildBVH() calls this before an unrestricted buildBVH(), which must rebuild over all geometry).
    bvh_geometry_restricted = false;
    bvh_restriction_query_scoped = false;
    query_scope_restores_explicit_restriction = false;
    explicit_excluded_geometry_before_query.clear();
    bvh_excluded_geometry.clear();

    // Note: Don't clear primitive_cache here. buildBVH() clears it when the primitive set changes and evicts the
    // individual entries of primitives whose transformation matrix changed, so the rest of the cache stays valid.

    // Free GPU memory since BVH will be rebuilt
#ifdef HELIOS_CUDA_AVAILABLE
    freeGPUMemory();
#endif
}

void CollisionDetection::incrementalUpdateBVH(const std::set<uint> &added_geometry, const std::set<uint> &removed_geometry, const std::set<uint> &final_geometry) {

    // Validate new geometries exist first
    for (uint uuid: added_geometry) {
        if (!context->doesPrimitiveExist(uuid)) {
            if (printmessages) {
                std::cerr << "Warning: Added primitive " << uuid << " does not exist, falling back to full rebuild" << std::endl;
            }
            std::vector<uint> final_primitives(final_geometry.begin(), final_geometry.end());
            buildBVH(final_primitives);
            return;
        }
    }

    // For plant growth scenarios, most changes are additions (new leaves/branches)
    // We can optimize for this by caching primitive AABBs and selective reconstruction

    // Update primitive AABB cache for new primitives
    for (uint uuid: added_geometry) {
        updatePrimitiveAABBCache(uuid);
    }

    // Remove old primitives from cache
    for (uint uuid: removed_geometry) {
        primitive_aabbs_cache.erase(uuid);
    }

    // For incremental updates, we use a two-stage approach:
    // 1. If the number of changes is small relative to tree size, do targeted insertion
    // 2. Otherwise, do optimized rebuild with cached AABBs

    size_t total_changes = added_geometry.size() + removed_geometry.size();
    size_t current_size = final_geometry.size();

    // If changes are very small (<5% of tree), try targeted insertion
    if (current_size > 0 && !bvh_nodes.empty() && (float(total_changes) / float(current_size)) < 0.05f) {
        // For very small changes, targeted insertion can be beneficial
        bool insertion_successful = true;

        // Remove primitives from primitive_indices
        if (!removed_geometry.empty()) {
            primitive_indices.erase(std::remove_if(primitive_indices.begin(), primitive_indices.end(), [&removed_geometry](uint uuid) { return removed_geometry.find(uuid) != removed_geometry.end(); }), primitive_indices.end());
        }

        // Add new primitives to primitive_indices
        for (uint uuid: added_geometry) {
            primitive_indices.push_back(uuid);
        }

        // For small changes, rebuild only affected subtrees by invalidating nodes
        // This is more efficient than full rebuild for tiny changes
        if (insertion_successful && total_changes < 50) {
            if (printmessages) {
                std::cout << "Using targeted tree update for " << total_changes << " changes" << std::endl;
            }

            // Mark BVH as needing rebalance but keep existing structure where possible
            // For now, we do a fast rebuild since true incremental tree rebalancing
            // requires complex algorithms that may not be worth the complexity
            optimizedRebuildBVH(final_geometry);
            return;
        }
    }

    // Fall back to optimized full rebuild using cached AABBs
    std::vector<uint> final_primitives(final_geometry.begin(), final_geometry.end());
    buildBVH(final_primitives);

    // Update tracking
    last_bvh_geometry = final_geometry;
    bvh_dirty = false;
    soa_dirty = true; // SoA needs rebuild after BVH change
}

bool CollisionDetection::validateUUIDs(const std::vector<uint> &UUIDs) const {
    helios::WarningAggregator warnings;
    warnings.setEnabled(printmessages);

    bool all_valid = true;
    for (uint UUID: UUIDs) {
        if (!context->doesPrimitiveExist(UUID)) {
            warnings.addWarning("primitive_uuid_not_exist", "Primitive UUID " + std::to_string(UUID) + " does not exist - skipping");
            all_valid = false;
        }
    }

    warnings.report(std::cerr);
    return all_valid;
}

void CollisionDetection::calculateGridIntersection(const vec3 &grid_center, const vec3 &grid_size, const helios::int3 &grid_divisions, const std::vector<uint> &UUIDs) {
    // Use slicePrimitivesUsingGrid to populate grid_cells
    std::vector<uint> uuids_to_process = UUIDs.empty() ? context->getAllUUIDs() : UUIDs;

    // Filter to only non-voxel primitives
    std::vector<uint> planar_primitives;
    for (uint uuid: uuids_to_process) {
        if (context->getPrimitiveType(uuid) != PRIMITIVE_TYPE_VOXEL) {
            planar_primitives.push_back(uuid);
        }
    }

    // This will populate grid_cells
    slicePrimitivesUsingGrid(planar_primitives, grid_center, grid_size, grid_divisions);
}

std::vector<std::vector<std::vector<std::vector<uint>>>> CollisionDetection::getGridCells() {
    return grid_cells;
}

std::vector<uint> CollisionDetection::getGridIntersections(int i, int j, int k) {
    if (i < 0 || i >= static_cast<int>(grid_cells.size()) || j < 0 || j >= static_cast<int>(grid_cells[i].size()) || k < 0 || k >= static_cast<int>(grid_cells[i][j].size())) {
        helios_runtime_error("ERROR (CollisionDetection::getGridIntersections): Grid indices out of bounds");
    }
    return grid_cells[i][j][k];
}

int CollisionDetection::optimizeLayout(const std::vector<uint> &UUIDs, float learning_rate, int max_iterations) {
    // Not implemented. Previously this printed a warning (silenced entirely by disableMessages()) and returned 0,
    // which is indistinguishable from a successful optimization that eliminated every collision. Returning a fake
    // value from an unimplemented function hides the failure from callers, so fail loudly instead.
    helios_runtime_error("ERROR (CollisionDetection::optimizeLayout): Layout optimization is not implemented. This function currently performs no optimization and has no meaningful collision count to return. Remove the call, or implement "
                         "the optimization; collisions can be counted in the meantime with findCollisions().");
    return 0; // unreachable; helios_runtime_error always throws
}

bool CollisionDetection::findNearestPrimitiveDistance(const vec3 &origin, const vec3 &direction, const std::vector<uint> &candidate_UUIDs, float &distance, vec3 &obstacle_direction) {

    helios::WarningAggregator warnings;
    warnings.setEnabled(printmessages);

    // Any non-zero direction is accepted and normalized; a zero or non-finite one has no direction to search along
    const float dir_magnitude = direction.magnitude();
    if (!(dir_magnitude > 0.f) || !std::isfinite(dir_magnitude)) {
        helios_runtime_error("ERROR (CollisionDetection::findNearestPrimitiveDistance): Direction must be a finite, non-zero vector.");
    }
    const vec3 unit_direction = direction / dir_magnitude;

    if (candidate_UUIDs.empty()) {
        warnings.addWarning("no_candidate_uuids", "No candidate UUIDs provided");
        warnings.report(std::cerr);
        return false;
    }

    // Filter out invalid UUIDs
    std::vector<uint> valid_candidates;
    for (uint uuid: candidate_UUIDs) {
        if (context->doesPrimitiveExist(uuid)) {
            valid_candidates.push_back(uuid);
        } else {
            warnings.addWarning("invalid_candidate_uuid", "Skipping invalid UUID " + std::to_string(uuid));
        }
    }


    if (valid_candidates.empty()) {
        warnings.addWarning("no_valid_candidates", "No valid candidate UUIDs after filtering");
        warnings.report(std::cerr);
        return false;
    }

    float nearest_distance_found = std::numeric_limits<float>::max();
    vec3 nearest_obstacle_direction;
    bool found_forward_surface = false;

    // Check each candidate primitive to find the nearest "forward-facing" surface
    for (uint primitive_id: valid_candidates) {
        // Get primitive normal and a point on the surface using Context methods
        vec3 surface_normal = context->getPrimitiveNormal(primitive_id);
        std::vector<vec3> vertices = context->getPrimitiveVertices(primitive_id);

        if (vertices.empty()) {
            continue; // Skip if no vertices
        }

        // Use first vertex as a point on the plane
        vec3 point_on_plane = vertices[0];

        // Calculate distance from origin to the plane
        vec3 to_origin = origin - point_on_plane;
        float distance_to_plane = to_origin * surface_normal;

        // Distance is the absolute value
        float surface_distance = std::abs(distance_to_plane);

        // The direction from origin to closest point on surface
        vec3 surface_direction;
        if (distance_to_plane > 0) {
            // Origin is on the positive side of the normal - direction to surface is -normal
            surface_direction = -surface_normal;
        } else {
            // Origin is on the negative side of the normal - direction to surface is +normal
            surface_direction = surface_normal;
        }

        // Check if this surface is "in front" using dot product
        float dot_product = surface_direction * unit_direction;

        if (dot_product > 0.0f) { // Surface is in front of origin
            if (surface_distance < nearest_distance_found) {
                nearest_distance_found = surface_distance;
                nearest_obstacle_direction = surface_direction;
                found_forward_surface = true;
            }
        }
    }

    if (found_forward_surface) {
        distance = nearest_distance_found;
        obstacle_direction = nearest_obstacle_direction;
        warnings.report(std::cerr);
        return true;
    }

    warnings.report(std::cerr);
    return false;
}

std::vector<uint> CollisionDetection::filterPrimitivesWithinReach(const vec3 &point, float reach, const std::vector<uint> &UUIDs) const {
    std::vector<uint> within_reach;
    for (uint UUID: UUIDs) {
        if (!context->doesPrimitiveExist(UUID)) {
            continue;
        }
        // Distance from the point to the nearest point of the primitive's bounding box, so that a large primitive is
        // judged by its extent rather than by its centre
        vec3 aabb_min, aabb_max;
        context->getPrimitiveBoundingBox(UUID, aabb_min, aabb_max);
        vec3 nearest_point = make_vec3(std::clamp(point.x, aabb_min.x, aabb_max.x), std::clamp(point.y, aabb_min.y, aabb_max.y), std::clamp(point.z, aabb_min.z, aabb_max.z));
        if ((nearest_point - point).magnitude() <= reach) {
            within_reach.push_back(UUID);
        }
    }
    return within_reach;
}

bool CollisionDetection::findNearestSolidObstacleInCone(const vec3 &apex, const vec3 &axis, float half_angle, float height, const std::vector<uint> &candidate_UUIDs, float &distance, vec3 &obstacle_direction, int num_rays) {

    helios::WarningAggregator warnings;
    warnings.setEnabled(printmessages);

    validateConeQuery("findNearestSolidObstacleInCone", axis, half_angle, float(M_PI / 2.0), height, false, num_rays);

    // Only candidates whose bounding box comes within the cone height of the apex can be hit by a ray of that length
    std::vector<uint> effective_candidates = filterPrimitivesWithinReach(apex, height, candidate_UUIDs);

    if (effective_candidates.empty()) {
        return false; // No obstacles within detection range - normal for outer branches
    }

    // Ensure BVH is current
    ensureBVHCurrent();

    // Check if BVH is empty
    if (bvh_nodes.empty()) {
        return false; // No geometry to collide with
    }

    // Generate ray directions within the cone
    std::vector<vec3> ray_directions = sampleDirectionsInCone(apex, axis, half_angle, num_rays);

    float nearest_distance = std::numeric_limits<float>::max();
    vec3 nearest_direction;
    bool found_obstacle = false;

    // Use modern batch ray-casting for better performance
    std::vector<RayQuery> ray_queries;
    ray_queries.reserve(ray_directions.size());

    for (const vec3 &ray_dir: ray_directions) {
        ray_queries.emplace_back(apex, ray_dir, height, effective_candidates);
    }

    // Cast all rays in batch - automatically selects CPU/GPU based on count
    RayTracingStats ray_stats;
    std::vector<HitResult> hit_results = castRays(ray_queries, &ray_stats);

    // Find the nearest obstacle from all ray results
    for (size_t i = 0; i < hit_results.size(); ++i) {
        const HitResult &result = hit_results[i];

        if (result.hit && result.distance < nearest_distance) {
            nearest_distance = result.distance;
            nearest_direction = ray_directions[i];
            found_obstacle = true;
        }
    }

    if (found_obstacle) {
        distance = nearest_distance;
        obstacle_direction = nearest_direction;
        warnings.report(std::cerr);
        return true;
    }

    warnings.report(std::cerr);
    return false;
}

bool CollisionDetection::findNearestSolidObstacleInCone(const vec3 &apex, const vec3 &axis, float half_angle, float height, const std::vector<uint> &candidate_UUIDs, const std::vector<uint> &plant_primitives, float &distance,
                                                        vec3 &obstacle_direction, int num_rays) {

    helios::WarningAggregator warnings;
    warnings.setEnabled(printmessages);

    validateConeQuery("findNearestSolidObstacleInCone", axis, half_angle, float(M_PI / 2.0), height, false, num_rays);

    // Only candidates whose bounding box comes within the cone height of the apex can be hit by a ray of that length
    std::vector<uint> effective_candidates = filterPrimitivesWithinReach(apex, height, candidate_UUIDs);

    if (effective_candidates.empty()) {
        return false; // No obstacles within detection range - normal for outer branches
    }

    // Ensure BVH is current
    ensureBVHCurrent();

    // Check if BVH is empty
    if (bvh_nodes.empty()) {
        return false; // No geometry to collide with
    }

    // Generate ray directions within the cone
    std::vector<vec3> ray_directions = sampleDirectionsInCone(apex, axis, half_angle, num_rays);

    float nearest_distance = std::numeric_limits<float>::max();
    vec3 nearest_direction;
    bool found_obstacle = false;

    // Use modern batch ray-casting for better performance
    std::vector<RayQuery> ray_queries;
    ray_queries.reserve(ray_directions.size());

    for (const vec3 &ray_dir: ray_directions) {
        ray_queries.emplace_back(apex, ray_dir, height, effective_candidates);
    }

    // Cast all rays in batch - automatically selects CPU/GPU based on count
    RayTracingStats ray_stats;
    std::vector<HitResult> hit_results = castRays(ray_queries, &ray_stats);

    // Find the nearest obstacle from all ray results
    for (size_t i = 0; i < hit_results.size(); ++i) {
        const HitResult &result = hit_results[i];

        if (result.hit && result.distance < nearest_distance) {
            nearest_distance = result.distance;
            nearest_direction = ray_directions[i];
            found_obstacle = true;
        }
    }

    if (found_obstacle) {
        distance = nearest_distance;
        obstacle_direction = nearest_direction;
        warnings.report(std::cerr);
        return true;
    }

    warnings.report(std::cerr);
    return false;
}

// -------- CAPSULE PROXIMITY QUERIES --------

// The exact segment/triangle distance queries are declared in CollisionGeometry.h so that other plug-ins (e.g. the fruit-branch contact resolution of PlantArchitecture) can use them without a BVH.
namespace helios {
    namespace collision {

    //! Closest points between segments p1-q1 and p2-q2, returning their squared distance
    /**
     * Minimizes |(p1 + s d1) - (p2 + t d2)|^2 over s, t in [0,1]: the unconstrained minimum in s is clamped, t follows from it, and if t has to be clamped s is recomputed for that t.
     * Zero-length segments are treated as points.
     */
    float closestPointsOnSegments(const vec3 &p1, const vec3 &q1, const vec3 &p2, const vec3 &q2, vec3 &closest1, vec3 &closest2) {
        const vec3 d1 = q1 - p1;
        const vec3 d2 = q2 - p2;
        const vec3 r = p1 - p2;
        const float length1_squared = d1 * d1;
        const float length2_squared = d2 * d2;
        const float degenerate_length_squared = 1e-20f;
        float s = 0;
        float t = 0;
        if (length1_squared <= degenerate_length_squared && length2_squared > degenerate_length_squared) {
            t = clamp((d2 * r) / length2_squared, 0.f, 1.f);
        } else if (length1_squared > degenerate_length_squared && length2_squared <= degenerate_length_squared) {
            s = clamp(-(d1 * r) / length1_squared, 0.f, 1.f);
        } else if (length1_squared > degenerate_length_squared) {
            const float d1_dot_d2 = d1 * d2;
            const float d1_dot_r = d1 * r;
            const float d2_dot_r = d2 * r;
            const float denominator = length1_squared * length2_squared - d1_dot_d2 * d1_dot_d2;
            // For (nearly) parallel segments any s gives the line distance; s = 0 is used and t clamped below
            if (denominator > 1e-6f * length1_squared * length2_squared) {
                s = clamp((d1_dot_d2 * d2_dot_r - d1_dot_r * length2_squared) / denominator, 0.f, 1.f);
            }
            t = (d1_dot_d2 * s + d2_dot_r) / length2_squared;
            if (t < 0.f) {
                t = 0.f;
                s = clamp(-d1_dot_r / length1_squared, 0.f, 1.f);
            } else if (t > 1.f) {
                t = 1.f;
                s = clamp((d1_dot_d2 - d1_dot_r) / length1_squared, 0.f, 1.f);
            }
        }
        closest1 = p1 + s * d1;
        closest2 = p2 + t * d2;
        const vec3 separation = closest1 - closest2;
        return separation * separation;
    }

    //! Closest point of triangle abc to point p, found from the Voronoi region of the triangle (vertex, edge or face) that p projects into
    vec3 closestPointOnTriangle(const vec3 &p, const vec3 &a, const vec3 &b, const vec3 &c) {
        const vec3 ab = b - a;
        const vec3 ac = c - a;
        const vec3 ap = p - a;
        const float ab_ap = ab * ap;
        const float ac_ap = ac * ap;
        if (ab_ap <= 0.f && ac_ap <= 0.f) {
            return a;
        }
        const vec3 bp = p - b;
        const float ab_bp = ab * bp;
        const float ac_bp = ac * bp;
        if (ab_bp >= 0.f && ac_bp <= ab_bp) {
            return b;
        }
        const float area_c = ab_ap * ac_bp - ab_bp * ac_ap;
        if (area_c <= 0.f && ab_ap >= 0.f && ab_bp <= 0.f) {
            return a + (ab_ap / (ab_ap - ab_bp)) * ab;
        }
        const vec3 cp = p - c;
        const float ab_cp = ab * cp;
        const float ac_cp = ac * cp;
        if (ac_cp >= 0.f && ab_cp <= ac_cp) {
            return c;
        }
        const float area_b = ab_cp * ac_ap - ab_ap * ac_cp;
        if (area_b <= 0.f && ac_ap >= 0.f && ac_cp <= 0.f) {
            return a + (ac_ap / (ac_ap - ac_cp)) * ac;
        }
        const float area_a = ab_bp * ac_cp - ab_cp * ac_bp;
        if (area_a <= 0.f && (ac_bp - ab_bp) >= 0.f && (ab_cp - ac_cp) >= 0.f) {
            return b + ((ac_bp - ab_bp) / ((ac_bp - ab_bp) + (ab_cp - ac_cp))) * (c - b);
        }
        const float area_total = area_a + area_b + area_c;
        if (area_total <= 0.f) {
            // Zero-area triangle not caught by the vertex and edge regions: its nearest point lies on one of its edges
            vec3 nearest = a;
            float nearest_distance_squared = std::numeric_limits<float>::max();
            const vec3 corners[3] = {a, b, c};
            for (int edge = 0; edge < 3; edge++) {
                vec3 on_point, on_edge;
                const float distance_squared = closestPointsOnSegments(p, p, corners[edge], corners[(edge + 1) % 3], on_point, on_edge);
                if (distance_squared < nearest_distance_squared) {
                    nearest_distance_squared = distance_squared;
                    nearest = on_edge;
                }
            }
            return nearest;
        }
        return a + (area_b / area_total) * ab + (area_c / area_total) * ac;
    }

    //! Closest points between segment p-q and triangle abc, returning their squared distance
    /**
     * If the segment crosses the triangle the distance is zero. Otherwise the closest pair joins a segment endpoint to the triangle, or the segment to one of the triangle's edges.
     */
    float closestPointsSegmentTriangle(const vec3 &p, const vec3 &q, const vec3 &a, const vec3 &b, const vec3 &c, vec3 &on_segment, vec3 &on_triangle) {
        const vec3 normal = cross(b - a, c - a);
        const float p_height = (p - a) * normal;
        const float q_height = (q - a) * normal;
        if (p_height != q_height && ((p_height <= 0.f && q_height >= 0.f) || (p_height >= 0.f && q_height <= 0.f))) {
            const vec3 crossing = p + (p_height / (p_height - q_height)) * (q - p);
            if (cross(b - a, crossing - a) * normal >= 0.f && cross(c - b, crossing - b) * normal >= 0.f && cross(a - c, crossing - c) * normal >= 0.f) {
                on_segment = crossing;
                on_triangle = crossing;
                return 0.f;
            }
        }

        float nearest_distance_squared = std::numeric_limits<float>::max();
        for (const vec3 &endpoint: {p, q}) {
            const vec3 nearest = closestPointOnTriangle(endpoint, a, b, c);
            const vec3 separation = endpoint - nearest;
            if (separation * separation < nearest_distance_squared) {
                nearest_distance_squared = separation * separation;
                on_segment = endpoint;
                on_triangle = nearest;
            }
        }
        const vec3 corners[3] = {a, b, c};
        for (int edge = 0; edge < 3; edge++) {
            vec3 segment_point, edge_point;
            const float distance_squared = closestPointsOnSegments(p, q, corners[edge], corners[(edge + 1) % 3], segment_point, edge_point);
            if (distance_squared < nearest_distance_squared) {
                nearest_distance_squared = distance_squared;
                on_segment = segment_point;
                on_triangle = edge_point;
            }
        }
        return nearest_distance_squared;
    }

    } // namespace collision
} // namespace helios

namespace {

    //! Euclidean distance between two axis-aligned boxes (zero if they overlap)
    float aabbSeparation(const vec3 &min1, const vec3 &max1, const vec3 &min2, const vec3 &max2) {
        const float dx = std::max({0.f, min2.x - max1.x, min1.x - max2.x});
        const float dy = std::max({0.f, min2.y - max1.y, min1.y - max2.y});
        const float dz = std::max({0.f, min2.z - max1.z, min1.z - max2.z});
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    }

    //! Closest points between a segment and a cached triangle or patch (split into two triangles), returning their squared distance. Returns false if the primitive is of another type.
    bool closestPointsSegmentPrimitive(const vec3 &p, const vec3 &q, PrimitiveType type, const std::vector<vec3> &vertices, float &distance_squared, vec3 &on_segment, vec3 &on_primitive) {
        if (vertices.empty()) {
            // A BVH leaf whose primitive was deleted from the Context (see rebuildDensePrimitiveCache())
            distance_squared = std::numeric_limits<float>::max();
            return true;
        }
        if (type == PRIMITIVE_TYPE_TRIANGLE) {
            distance_squared = closestPointsSegmentTriangle(p, q, vertices.at(0), vertices.at(1), vertices.at(2), on_segment, on_primitive);
            return true;
        } else if (type == PRIMITIVE_TYPE_PATCH) {
            distance_squared = closestPointsSegmentTriangle(p, q, vertices.at(0), vertices.at(1), vertices.at(2), on_segment, on_primitive);
            vec3 second_on_segment, second_on_primitive;
            const float second_distance_squared = closestPointsSegmentTriangle(p, q, vertices.at(0), vertices.at(2), vertices.at(3), second_on_segment, second_on_primitive);
            if (second_distance_squared < distance_squared) {
                distance_squared = second_distance_squared;
                on_segment = second_on_segment;
                on_primitive = second_on_primitive;
            }
            return true;
        }
        return false;
    }

} // namespace

void CollisionDetection::prepareCapsuleQuery(const std::vector<Capsule> &capsules, float distance, const char *caller) {
    if (!std::isfinite(distance) || distance < 0.f) {
        helios_runtime_error("ERROR (CollisionDetection::" + std::string(caller) + "): The search distance must be finite and non-negative, but was " + std::to_string(distance) + ".");
    }
    for (size_t i = 0; i < capsules.size(); i++) {
        const Capsule &capsule = capsules.at(i);
        if (!std::isfinite(capsule.radius) || capsule.radius < 0.f) {
            helios_runtime_error("ERROR (CollisionDetection::" + std::string(caller) + "): Capsule " + std::to_string(i) + " has radius " + std::to_string(capsule.radius) + "; a capsule radius must be finite and non-negative.");
        }
        if (!std::isfinite(capsule.start.x) || !std::isfinite(capsule.start.y) || !std::isfinite(capsule.start.z) || !std::isfinite(capsule.end.x) || !std::isfinite(capsule.end.y) || !std::isfinite(capsule.end.z)) {
            helios_runtime_error("ERROR (CollisionDetection::" + std::string(caller) + "): Capsule " + std::to_string(i) + " has a non-finite axis endpoint.");
        }
    }
    ensureBVHCurrent();
    if (!bvh_nodes.empty()) {
        ensurePrimitiveCacheCurrent();
    }
}


CollisionDetection::CapsuleDistanceResult CollisionDetection::findMinimumCapsuleDistance(const std::vector<Capsule> &capsules, float max_distance, float early_exit_distance) {
    prepareCapsuleQuery(capsules, max_distance, "findMinimumCapsuleDistance");

    CapsuleDistanceResult result;
    if (bvh_nodes.empty()) {
        return result;
    }
    // Branch and bound: a node is skipped once its box is farther from the capsule's axis than the best gap found so far allows
    float best_gap = max_distance;
    std::vector<uint> node_stack;
    for (uint capsule_index = 0; capsule_index < capsules.size(); capsule_index++) {
        const Capsule &capsule = capsules.at(capsule_index);
        const vec3 axis_min = make_vec3(std::min(capsule.start.x, capsule.end.x), std::min(capsule.start.y, capsule.end.y), std::min(capsule.start.z, capsule.end.z));
        const vec3 axis_max = make_vec3(std::max(capsule.start.x, capsule.end.x), std::max(capsule.start.y, capsule.end.y), std::max(capsule.start.z, capsule.end.z));

        node_stack.assign(1, 0);
        while (!node_stack.empty()) {
            const BVHNode &node = bvh_nodes[node_stack.back()];
            node_stack.pop_back();
            if (aabbSeparation(axis_min, axis_max, node.aabb_min, node.aabb_max) - capsule.radius > best_gap) {
                continue;
            }
            if (!node.is_leaf) {
                if (node.left_child == 0xFFFFFFFF || node.right_child == 0xFFFFFFFF) {
                    for (uint child: {node.left_child, node.right_child}) {
                        if (child != 0xFFFFFFFF) {
                            node_stack.push_back(child);
                        }
                    }
                    continue;
                }
                // Visit the nearer child first so that it can tighten the bound before the farther one is tested
                const float left_separation = aabbSeparation(axis_min, axis_max, bvh_nodes[node.left_child].aabb_min, bvh_nodes[node.left_child].aabb_max);
                const float right_separation = aabbSeparation(axis_min, axis_max, bvh_nodes[node.right_child].aabb_min, bvh_nodes[node.right_child].aabb_max);
                if (left_separation < right_separation) {
                    node_stack.push_back(node.right_child);
                    node_stack.push_back(node.left_child);
                } else {
                    node_stack.push_back(node.left_child);
                    node_stack.push_back(node.right_child);
                }
                continue;
            }
            for (uint i = node.primitive_start; i < node.primitive_start + node.primitive_count; i++) {
                const CachedPrimitive &primitive = primitive_cache_dense[i];
                float distance_squared;
                vec3 on_axis, on_primitive;
                if (!closestPointsSegmentPrimitive(capsule.start, capsule.end, primitive.type, primitive.vertices, distance_squared, on_axis, on_primitive)) {
                    helios_runtime_error("ERROR (CollisionDetection::findMinimumCapsuleDistance): Primitive " + std::to_string(primitive_indices[i]) + " in the BVH is neither a triangle nor a patch. Capsule distance queries support triangles and patches only.");
                }
                if (distance_squared == std::numeric_limits<float>::max()) {
                    continue;
                }
                const float gap = std::sqrt(distance_squared) - capsule.radius;
                if (gap < best_gap || (!result.found && gap <= best_gap)) {
                    best_gap = gap;
                    result.found = true;
                    result.distance = gap;
                    result.capsule_index = capsule_index;
                    result.primitive_UUID = primitive_indices[i];
                    result.closest_point_on_axis = on_axis;
                    result.closest_point_on_primitive = on_primitive;
                    if (gap <= early_exit_distance) {
                        return result;
                    }
                }
            }
        }
    }
    return result;
}

std::vector<uint> CollisionDetection::collectPrimitivesNearCapsule(const Capsule &capsule, float distance, bool &found_unsupported_primitive) const {
    std::vector<uint> UUIDs;
    if (bvh_nodes.empty()) {
        return UUIDs;
    }
    const float reach = distance + capsule.radius;
    const vec3 axis_min = make_vec3(std::min(capsule.start.x, capsule.end.x), std::min(capsule.start.y, capsule.end.y), std::min(capsule.start.z, capsule.end.z));
    const vec3 axis_max = make_vec3(std::max(capsule.start.x, capsule.end.x), std::max(capsule.start.y, capsule.end.y), std::max(capsule.start.z, capsule.end.z));

    std::vector<uint> node_stack(1, 0);
    while (!node_stack.empty()) {
        const BVHNode &node = bvh_nodes[node_stack.back()];
        node_stack.pop_back();
        if (aabbSeparation(axis_min, axis_max, node.aabb_min, node.aabb_max) > reach) {
            continue;
        }
        if (!node.is_leaf) {
            for (uint child: {node.left_child, node.right_child}) {
                if (child != 0xFFFFFFFF) {
                    node_stack.push_back(child);
                }
            }
            continue;
        }
        for (uint i = node.primitive_start; i < node.primitive_start + node.primitive_count; i++) {
            const CachedPrimitive &primitive = primitive_cache_dense[i];
            float distance_squared;
            vec3 on_axis, on_primitive;
            if (!closestPointsSegmentPrimitive(capsule.start, capsule.end, primitive.type, primitive.vertices, distance_squared, on_axis, on_primitive)) {
                found_unsupported_primitive = true;
                continue;
            }
            if (distance_squared <= reach * reach) {
                UUIDs.push_back(primitive_indices[i]);
            }
        }
    }
    std::sort(UUIDs.begin(), UUIDs.end());
    return UUIDs;
}

std::vector<uint> CollisionDetection::findPrimitivesNearCapsule(const Capsule &capsule, float distance) {
    prepareCapsuleQuery({capsule}, distance, "findPrimitivesNearCapsule");
    bool found_unsupported_primitive = false;
    std::vector<uint> UUIDs = collectPrimitivesNearCapsule(capsule, distance, found_unsupported_primitive);
    if (found_unsupported_primitive) {
        helios_runtime_error("ERROR (CollisionDetection::findPrimitivesNearCapsule): The BVH holds a primitive near the capsule that is neither a triangle nor a patch. Capsule distance queries support triangles and patches only.");
    }
    return UUIDs;
}

std::vector<std::vector<uint>> CollisionDetection::findPrimitivesNearCapsules(const std::vector<Capsule> &capsules, float distance) {
    prepareCapsuleQuery(capsules, distance, "findPrimitivesNearCapsules");
    std::vector<std::vector<uint>> UUIDs(capsules.size());
    std::vector<char> found_unsupported_primitive(capsules.size(), 0);
#pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < int(capsules.size()); i++) {
        bool unsupported = false;
        UUIDs[i] = collectPrimitivesNearCapsule(capsules[i], distance, unsupported);
        found_unsupported_primitive[i] = unsupported ? 1 : 0;
    }
    if (std::find(found_unsupported_primitive.begin(), found_unsupported_primitive.end(), 1) != found_unsupported_primitive.end()) {
        helios_runtime_error("ERROR (CollisionDetection::findPrimitivesNearCapsules): The BVH holds a primitive near a capsule that is neither a triangle nor a patch. Capsule distance queries support triangles and patches only.");
    }
    return UUIDs;
}


std::vector<helios::vec3> CollisionDetection::sampleDirectionsInCone(const vec3 &apex, const vec3 &central_axis, float half_angle, int num_samples) {

    std::vector<vec3> directions;
    directions.reserve(num_samples);

    if (num_samples <= 0 || half_angle <= 0.0f) {
        return directions;
    }

    // Normalize the central axis
    vec3 axis = central_axis;
    axis.normalize();

    // Create an orthonormal basis with the central axis as the primary axis
    vec3 u, v;
    if (std::abs(axis.z) < 0.9f) {
        u = cross(axis, make_vec3(0, 0, 1));
    } else {
        u = cross(axis, make_vec3(1, 0, 0));
    }
    u.normalize();
    v = cross(axis, u);
    v.normalize();

    // Deterministic low-discrepancy sampling of the spherical cap subtended by the cone. The pattern is a
    // function of the cone geometry alone, so repeating a query against unchanged geometry always gives the
    // same answer. This previously seeded a std::mt19937 from std::random_device on every call, which made
    // findNearestSolidObstacleInCone() nondeterministic from one run to the next: an obstacle covering only
    // a thin sliver of the cone was found on most runs and missed on the rest, and no seeding by the caller
    // could pin it down.
    const float cos_half_angle = cosf(half_angle);

    // Golden angle, pi*(3-sqrt(5)). Successive samples advance in azimuth by an irrational fraction of a
    // turn, so the spiral never closes on itself and the cap fills evenly for any number of samples.
    constexpr float golden_angle = 2.39996322972865332f;

    for (int sample = 0; sample < num_samples; sample++) {

        // Equal-area strata along the axis: cos(theta) is spread uniformly over [cos(half_angle), 1], which
        // is what makes the directions uniform over the cap rather than bunched around the axis.
        const float stratum_center = (static_cast<float>(sample) + 0.5f) / static_cast<float>(num_samples);
        const float cos_theta = 1.0f - stratum_center * (1.0f - cos_half_angle);
        const float sin_theta = sqrtf(std::max(0.0f, 1.0f - cos_theta * cos_theta));
        const float phi = golden_angle * static_cast<float>(sample);

        const vec3 local_direction = make_vec3(sin_theta * cosf(phi), sin_theta * sinf(phi), cos_theta);
        vec3 world_direction = u * local_direction.x + v * local_direction.y + axis * local_direction.z;
        world_direction.normalize();

        directions.push_back(world_direction);
    }

    return directions;
}


// -------- SPATIAL GRID OPTIMIZATION --------

std::vector<uint> CollisionDetection::getCandidatesUsingSpatialGrid(const Cone &cone, const vec3 &apex, const vec3 &central_axis, float half_angle, float height) {
    // Get cone AABB for grid cell determination
    vec3 cone_base = apex + central_axis * height;
    float cone_base_radius = height * tan(half_angle);

    vec3 cone_aabb_min = vec3(std::min(apex.x, cone_base.x - cone_base_radius), std::min(apex.y, cone_base.y - cone_base_radius), std::min(apex.z, cone_base.z - cone_base_radius));
    vec3 cone_aabb_max = vec3(std::max(apex.x, cone_base.x + cone_base_radius), std::max(apex.y, cone_base.y + cone_base_radius), std::max(apex.z, cone_base.z + cone_base_radius));

    // Use BVH primitive indices approach for better performance
    std::vector<uint> all_primitives;
    if (!primitive_indices.empty()) {
        all_primitives = primitive_indices; // Use BVH primitive indices
    } else {
        // Fallback: get all primitives from context (slower)
        all_primitives = context->getAllUUIDs();
    }

    // Use existing filterPrimitivesParallel method with cone object
    return filterPrimitivesParallel(cone, all_primitives);
}

// -------- HYBRID BVH + RASTERIZATION METHODS --------

std::vector<uint> CollisionDetection::getCandidatePrimitivesInCone(const vec3 &apex, const vec3 &central_axis, float half_angle, float height) {
    std::vector<uint> candidates;

    // Create cone object for filtering
    Cone cone{apex, central_axis, half_angle, height};

    // OPTIMIZATION: Use spatial grid to avoid O(N) scaling with tree count
    candidates = getCandidatesUsingSpatialGrid(cone, apex, central_axis, half_angle, height);

    return candidates;
}


// -------- GAP DETECTION IMPLEMENTATION --------

std::vector<CollisionDetection::Gap> CollisionDetection::detectGapsInCone(const vec3 &apex, const vec3 &central_axis, float half_angle, float height, int num_samples) {

    std::vector<Gap> gaps;

    // Generate dense ray samples within the cone
    std::vector<vec3> sample_directions = sampleDirectionsInCone(apex, central_axis, half_angle, num_samples);

    if (sample_directions.empty()) {
        return gaps;
    }

    // Build ray sample data using modern ray-tracing API
    std::vector<RaySample> ray_samples;
    ray_samples.reserve(sample_directions.size());

    float max_distance = (height > 0.0f) ? height : -1.0f;

    // Use batch ray casting for better performance
    std::vector<RayQuery> ray_queries;
    ray_queries.reserve(sample_directions.size());

    for (const vec3 &direction: sample_directions) {
        ray_queries.emplace_back(apex, direction, max_distance);
    }

    // Cast all rays in batch - automatically selects CPU/GPU based on count
    RayTracingStats ray_stats;
    std::vector<HitResult> hit_results = castRays(ray_queries, &ray_stats);

    // Process results to build ray samples
    for (size_t i = 0; i < hit_results.size(); ++i) {
        RaySample sample;
        sample.direction = sample_directions[i];

        if (hit_results[i].hit) {
            sample.distance = hit_results[i].distance;
            sample.is_free = false;
        } else {
            sample.distance = (max_distance > 0.0f) ? max_distance : 1000.0f;
            sample.is_free = true;
        }

        ray_samples.push_back(sample);
    }


    // Use a more sophisticated gap detection approach based on contiguous free regions
    // First, sort samples by angular position relative to central axis to identify contiguous regions
    std::vector<std::pair<float, size_t>> angular_positions;
    for (size_t i = 0; i < ray_samples.size(); ++i) {
        if (ray_samples[i].is_free) {
            // Calculate angular position in cone-relative coordinates
            float dot_product = ray_samples[i].direction * central_axis;
            dot_product = std::max(-1.0f, std::min(1.0f, dot_product));
            float angular_from_center = acosf(dot_product);
            angular_positions.push_back({angular_from_center, i});
        }
    }

    if (angular_positions.empty()) {
        return gaps; // No free samples
    }

    // Sort by angular position
    std::sort(angular_positions.begin(), angular_positions.end());

    // Find contiguous free regions (gaps) with minimum size threshold
    std::vector<bool> processed(ray_samples.size(), false);
    float min_gap_angular_size = half_angle * 0.05f; // 5% of cone angle minimum gap size

    for (size_t start = 0; start < angular_positions.size(); ++start) {
        size_t start_idx = angular_positions[start].second;
        if (processed[start_idx])
            continue;

        Gap new_gap;
        new_gap.sample_indices.push_back(start_idx);
        processed[start_idx] = true;

        // Extend gap by finding nearby free samples using k-nearest neighbor approach
        std::vector<float> distances_to_start;
        for (size_t j = 0; j < ray_samples.size(); ++j) {
            if (j != start_idx && ray_samples[j].is_free && !processed[j]) {
                float dot_product = ray_samples[start_idx].direction * ray_samples[j].direction;
                dot_product = std::max(-1.0f, std::min(1.0f, dot_product));
                float angular_distance = acosf(dot_product);
                distances_to_start.push_back(angular_distance);
            } else {
                distances_to_start.push_back(999.0f); // Large value for excluded samples
            }
        }

        // Add nearby samples to gap using adaptive threshold
        float sample_density = 2.0f * half_angle / sqrtf((float) num_samples);
        float adaptive_threshold = sample_density * 3.0f; // 3x sample spacing for connection

        for (size_t j = 0; j < ray_samples.size(); ++j) {
            if (j != start_idx && ray_samples[j].is_free && !processed[j] && distances_to_start[j] < adaptive_threshold) {
                new_gap.sample_indices.push_back(j);
                processed[j] = true;
            }
        }

        // Only keep gaps that meet minimum size requirements
        if (new_gap.sample_indices.size() >= 5) { // Require at least 5 samples for a valid gap
            gaps.push_back(new_gap);
        }
    }

    // Calculate gap properties
    for (Gap &gap: gaps) {
        // Calculate gap center direction (average of constituent directions)
        vec3 center(0, 0, 0);
        for (int idx: gap.sample_indices) {
            center = center + ray_samples[idx].direction;
        }
        center = center / (float) gap.sample_indices.size();
        center.normalize();
        gap.center_direction = center;

        // Calculate angular size
        std::vector<RaySample> gap_samples;
        for (int idx: gap.sample_indices) {
            gap_samples.push_back(ray_samples[idx]);
        }
        gap.angular_size = calculateGapAngularSize(gap_samples, central_axis);

        // Calculate angular distance from central axis
        float dot_product = gap.center_direction * central_axis;
        dot_product = std::max(-1.0f, std::min(1.0f, dot_product));
        gap.angular_distance = acosf(dot_product);
    }

    // OPTIMIZATION: Spatial filtering - remove gaps that are too far from central axis
    // This reduces the number of gaps passed to the expensive scoring function
    if (gaps.size() > 10) {
        float max_angular_distance = half_angle * 0.8f; // Only consider gaps within 80% of cone angle

        auto it = std::remove_if(gaps.begin(), gaps.end(), [max_angular_distance](const Gap &gap) { return gap.angular_distance > max_angular_distance; });

        gaps.erase(it, gaps.end());

        // If filtering removed too many gaps, keep at least the closest ones
        if (gaps.size() < 3 && gaps.size() > 0) {
            // Sort by angular distance and keep the closest ones
            std::partial_sort(gaps.begin(), gaps.begin() + std::min(size_t(3), gaps.size()), gaps.end(), [](const Gap &a, const Gap &b) { return a.angular_distance < b.angular_distance; });
        }
    }

    return gaps;
}


float CollisionDetection::calculateGapAngularSize(const std::vector<RaySample> &gap_samples, const vec3 &central_axis) {

    if (gap_samples.empty()) {
        return 0.0f;
    }

    // Find the angular extent of the gap by finding min/max angles
    float min_angle = M_PI;
    float max_angle = 0.0f;

    for (const RaySample &sample: gap_samples) {
        float dot_product = sample.direction * central_axis;
        dot_product = std::max(-1.0f, std::min(1.0f, dot_product));
        float angle = acosf(dot_product);

        min_angle = std::min(min_angle, angle);
        max_angle = std::max(max_angle, angle);
    }

    // Simple approximation: angular size as solid angle
    float angular_width = max_angle - min_angle;

    // Convert to approximate solid angle (steradians)
    // This is a rough approximation: solid_angle ≈ π * (angular_width)^2
    float solid_angle = M_PI * angular_width * angular_width;

    return solid_angle;
}

void CollisionDetection::scoreGapsByFishEyeMetric(std::vector<Gap> &gaps, const vec3 &central_axis) {

    // Early exit for small gap counts - full sort is fine
    if (gaps.size() <= 10) {
        for (Gap &gap: gaps) {
            // Fish-eye metric: prefer larger gaps closer to central axis
            // Gap size component (logarithmic scaling for larger gaps)
            float size_score = log(1.0f + gap.angular_size * 100.0f); // Scale up angular size
            // Distance penalty (exponential penalty for gaps far from center)
            float distance_penalty = exp(gap.angular_distance * 2.0f);
            // Combined score (higher is better)
            gap.score = size_score / distance_penalty;
        }
        // Sort gaps by score (highest first)
        std::sort(gaps.begin(), gaps.end(), [](const Gap &a, const Gap &b) { return a.score > b.score; });
        return;
    }

    // OPTIMIZATION: For large gap counts, use partial sorting
    // We only need the top 3-5 gaps for collision avoidance
    const size_t max_gaps_needed = std::min(size_t(5), gaps.size());

    // Calculate scores for all gaps
    for (Gap &gap: gaps) {
        // Fish-eye metric: prefer larger gaps closer to central axis

        // Gap size component (logarithmic scaling for larger gaps)
        float size_score = log(1.0f + gap.angular_size * 100.0f); // Scale up angular size

        // Distance penalty (exponential penalty for gaps far from center)
        float distance_penalty = exp(gap.angular_distance * 2.0f);

        // Combined score (higher is better)
        gap.score = size_score / distance_penalty;
    }

    // Use partial_sort to get only the top N gaps - O(n log k) instead of O(n log n)
    std::partial_sort(gaps.begin(), gaps.begin() + max_gaps_needed, gaps.end(), [](const Gap &a, const Gap &b) { return a.score > b.score; });

    // Resize to keep only the top gaps to avoid processing unnecessary gaps later
    gaps.resize(max_gaps_needed);
}

helios::vec3 CollisionDetection::findOptimalGapDirection(const std::vector<Gap> &gaps, const vec3 &central_axis) {

    if (gaps.empty()) {
        // No gaps found, return central axis
        vec3 result = central_axis;
        result.normalize();
        return result;
    }

    // Return direction toward the highest-scoring gap
    const Gap &best_gap = gaps[0];
    return best_gap.center_direction;
}

// -------- SPATIAL OPTIMIZATION METHODS --------

std::vector<std::pair<uint, uint>> CollisionDetection::findCollisionsWithinDistance(const std::vector<uint> &query_UUIDs, const std::vector<uint> &target_UUIDs, float max_distance) {

    std::vector<std::pair<uint, uint>> collision_pairs;
    if (query_UUIDs.empty() || target_UUIDs.empty()) {
        return collision_pairs;
    }

    auto centroidOf = [this](uint UUID) {
        const std::vector<vec3> vertices = context->getPrimitiveVertices(UUID);
        vec3 centroid = make_vec3(0, 0, 0);
        for (const vec3 &vertex: vertices) {
            centroid = centroid + vertex;
        }
        return centroid / float(vertices.size());
    };

    // Target centroids, computed on every call so that geometry moved since an earlier call is seen where it is now
    std::unordered_map<uint, vec3> target_centroids;
    for (uint target_id: target_UUIDs) {
        target_centroids[target_id] = centroidOf(target_id);
    }

    // For each query primitive, the targets it collides with (overlapping bounding boxes) come from one BVH search
    // against all targets; those within max_distance (centroid to centroid) are reported. Pairs are ordered by query,
    // then by target UUID.
    for (uint query_id: query_UUIDs) {
        const vec3 query_centroid = centroidOf(query_id);
        const std::vector<uint> colliding_targets = findCollisions(std::vector<uint>{query_id}, {}, target_UUIDs, {}, false);
        for (uint target_id: colliding_targets) {
            if (target_id == query_id) {
                continue; // Skip self-collision
            }
            if ((query_centroid - target_centroids.at(target_id)).magnitude() <= max_distance) {
                collision_pairs.emplace_back(query_id, target_id);
            }
        }
    }

    return collision_pairs;
}

void CollisionDetection::setMaxCollisionDistance(float distance) {
    if (distance <= 0.0f) {
        helios_runtime_error("ERROR (CollisionDetection::setMaxCollisionDistance): Distance must be positive");
    }

    max_collision_distance = distance;
}

float CollisionDetection::getMaxCollisionDistance() const {
    return max_collision_distance;
}

std::vector<uint> CollisionDetection::filterGeometryByDistance(const helios::vec3 &query_center, float max_radius, const std::vector<uint> &candidate_UUIDs) {

    std::vector<uint> filtered_UUIDs;

    // Get list of candidates (either provided or all primitives)
    std::vector<uint> candidates;
    if (candidate_UUIDs.empty()) {
        candidates = context->getAllUUIDs();
    } else {
        candidates = candidate_UUIDs;
    }

    // Filter candidates by distance
    for (uint candidate_id: candidates) {
        // Skip if primitive doesn't exist
        if (!context->doesPrimitiveExist(candidate_id)) {
            continue;
        }

        // Primitive centroid, computed fresh: PlantArchitecture moves geometry in place between calls
        std::vector<vec3> vertices = context->getPrimitiveVertices(candidate_id);
        if (vertices.empty())
            continue;

        vec3 centroid = make_vec3(0, 0, 0);
        for (const vec3 &vertex: vertices) {
            centroid = centroid + vertex;
        }
        centroid = centroid / float(vertices.size());

        // Check distance from query center
        float distance = (query_center - centroid).magnitude();
        if (distance <= max_radius) {
            filtered_UUIDs.push_back(candidate_id);
        }
    }

    return filtered_UUIDs;
}

bool CollisionDetection::isGeometryWithinDistance(const helios::vec3 &point, float distance) {

    if (!(distance >= 0.f)) {
        helios_runtime_error("ERROR (CollisionDetection::isGeometryWithinDistance): The distance must not be negative, but " + std::to_string(distance) + " was given.");
    }

    ensureBVHCurrent();

    auto isBoxWithinDistance = [&point, distance](const helios::vec3 &box_min, const helios::vec3 &box_max) {
        const float dx = std::max({box_min.x - point.x, 0.f, point.x - box_max.x});
        const float dy = std::max({box_min.y - point.y, 0.f, point.y - box_max.y});
        const float dz = std::max({box_min.z - point.z, 0.f, point.z - box_max.z});
        return dx * dx + dy * dy + dz * dz <= distance * distance;
    };

    std::vector<uint> pending;
    if (!bvh_nodes.empty()) {
        pending.push_back(0);
    }
    while (!pending.empty()) {
        const BVHNode &node = bvh_nodes.at(pending.back());
        pending.pop_back();
        if (!isBoxWithinDistance(node.aabb_min, node.aabb_max)) {
            continue;
        }
        if (!node.is_leaf) {
            for (uint child: {node.left_child, node.right_child}) {
                if (child != 0xFFFFFFFF) {
                    pending.push_back(child);
                }
            }
            continue;
        }
        for (uint i = 0; i < node.primitive_count; i++) {
            const uint UUID = primitive_indices.at(node.primitive_start + i);
            if (!context->doesPrimitiveExist(UUID)) {
                continue;
            }
            helios::vec3 box_min, box_max;
            context->getPrimitiveBoundingBox(UUID, box_min, box_max);
            if (isBoxWithinDistance(box_min, box_max)) {
                return true;
            }
        }
    }
    return false;
}

// -------- VOXEL RAY PATH LENGTH CALCULATIONS --------

void CollisionDetection::calculateVoxelRayPathLengths(const vec3 &grid_center, const vec3 &grid_size, const helios::int3 &grid_divisions, const std::vector<vec3> &ray_origins, const std::vector<vec3> &ray_directions) {

    helios::WarningAggregator warnings;
    warnings.setEnabled(printmessages);

    if (ray_origins.size() != ray_directions.size()) {
        helios_runtime_error("ERROR (CollisionDetection::calculateVoxelRayPathLengths): ray_origins and ray_directions vectors must have same size");
    }

    if (ray_origins.empty()) {
        warnings.addWarning("no_rays_provided", "No rays provided");
        warnings.report(std::cerr);
        return;
    }

    // Initialize voxel data structures for the given grid
    initializeVoxelData(grid_center, grid_size, grid_divisions);

    // Ensure BVH, primitive cache and SoA layout are built before the parallel section
    // This prevents thread-safety issues when multiple threads try to build them
    prepareForRayCasting();

    // CPU only: there is no GPU implementation of the voxel path-length calculation
    calculateVoxelRayPathLengths_CPU(ray_origins, ray_directions);

    warnings.report(std::cerr);
}

void CollisionDetection::setVoxelTransmissionProbability(int P_denom, int P_trans, const helios::int3 &ijk) {
    if (!validateVoxelIndices(ijk)) {
        helios_runtime_error("ERROR (CollisionDetection::setVoxelTransmissionProbability): Invalid voxel indices");
    }

    if (!voxel_data_initialized) {
        helios_runtime_error("ERROR (CollisionDetection::setVoxelTransmissionProbability): Voxel data not initialized. Call calculateVoxelRayPathLengths first.");
    }

    if (use_flat_arrays) {
        size_t flat_idx = flatIndex(ijk);
        voxel_ray_counts_flat[flat_idx] = P_denom;
        voxel_transmitted_flat[flat_idx] = P_trans;
    } else {
        voxel_ray_counts[ijk.x][ijk.y][ijk.z] = P_denom;
        voxel_transmitted[ijk.x][ijk.y][ijk.z] = P_trans;
    }
}

void CollisionDetection::getVoxelTransmissionProbability(const helios::int3 &ijk, int &P_denom, int &P_trans) const {
    if (!validateVoxelIndices(ijk)) {
        helios_runtime_error("ERROR (CollisionDetection::getVoxelTransmissionProbability): Invalid voxel indices");
    }

    if (!voxel_data_initialized) {
        P_denom = 0;
        P_trans = 0;
        return;
    }

    if (use_flat_arrays) {
        size_t flat_idx = flatIndex(ijk);
        P_denom = voxel_ray_counts_flat[flat_idx];
        P_trans = voxel_transmitted_flat[flat_idx];
    } else {
        P_denom = voxel_ray_counts[ijk.x][ijk.y][ijk.z];
        P_trans = voxel_transmitted[ijk.x][ijk.y][ijk.z];
    }
}

void CollisionDetection::setVoxelRbar(float r_bar, const helios::int3 &ijk) {
    if (!validateVoxelIndices(ijk)) {
        helios_runtime_error("ERROR (CollisionDetection::setVoxelRbar): Invalid voxel indices");
    }

    if (!voxel_data_initialized) {
        helios_runtime_error("ERROR (CollisionDetection::setVoxelRbar): Voxel data not initialized. Call calculateVoxelRayPathLengths first.");
    }

    if (use_flat_arrays) {
        size_t flat_idx = flatIndex(ijk);
        // Store r_bar * ray_count so that getVoxelRbar returns the correct value when it divides
        int ray_count = voxel_ray_counts_flat[flat_idx];
        if (ray_count == 0) {
            ray_count = 1; // Set to 1 to avoid division by zero
            voxel_ray_counts_flat[flat_idx] = 1;
        }
        voxel_path_lengths_flat[flat_idx] = r_bar * static_cast<float>(ray_count);
    } else {
        // Store r_bar * ray_count so that getVoxelRbar returns the correct value when it divides
        int ray_count = voxel_ray_counts[ijk.x][ijk.y][ijk.z];
        if (ray_count == 0) {
            ray_count = 1; // Set to 1 to avoid division by zero
            voxel_ray_counts[ijk.x][ijk.y][ijk.z] = 1;
        }
        voxel_path_lengths[ijk.x][ijk.y][ijk.z] = r_bar * static_cast<float>(ray_count);
    }
}

float CollisionDetection::getVoxelRbar(const helios::int3 &ijk) const {
    if (!validateVoxelIndices(ijk)) {
        helios_runtime_error("ERROR (CollisionDetection::getVoxelRbar): Invalid voxel indices");
    }

    if (!voxel_data_initialized) {
        return 0.0f;
    }

    if (use_flat_arrays) {
        size_t flat_idx = flatIndex(ijk);
        int ray_count = voxel_ray_counts_flat[flat_idx];
        if (ray_count == 0) {
            return 0.0f;
        }
        // If this was set directly via setVoxelRbar, return it as-is
        // If this accumulated from ray calculations, compute the average
        return voxel_path_lengths_flat[flat_idx] / static_cast<float>(ray_count);
    } else {
        int ray_count = voxel_ray_counts[ijk.x][ijk.y][ijk.z];
        if (ray_count == 0) {
            return 0.0f;
        }
        // If this was set directly via setVoxelRbar, return it as-is
        // If this accumulated from ray calculations, compute the average
        return voxel_path_lengths[ijk.x][ijk.y][ijk.z] / static_cast<float>(ray_count);
    }
}

void CollisionDetection::getVoxelRayHitCounts(const helios::int3 &ijk, int &hit_before, int &hit_after, int &hit_inside) const {
    if (!validateVoxelIndices(ijk)) {
        helios_runtime_error("ERROR (CollisionDetection::getVoxelRayHitCounts): Invalid voxel indices");
    }

    if (!voxel_data_initialized) {
        hit_before = 0;
        hit_after = 0;
        hit_inside = 0;
        return;
    }

    if (use_flat_arrays) {
        size_t flat_idx = flatIndex(ijk);
        hit_before = voxel_hit_before_flat[flat_idx];
        hit_after = voxel_hit_after_flat[flat_idx];
        hit_inside = voxel_hit_inside_flat[flat_idx];
    } else {
        hit_before = voxel_hit_before[ijk.x][ijk.y][ijk.z];
        hit_after = voxel_hit_after[ijk.x][ijk.y][ijk.z];
        hit_inside = voxel_hit_inside[ijk.x][ijk.y][ijk.z];
    }
}

std::vector<float> CollisionDetection::getVoxelRayPathLengths(const helios::int3 &ijk) const {
    if (!validateVoxelIndices(ijk)) {
        helios_runtime_error("ERROR (CollisionDetection::getVoxelRayPathLengths): Invalid voxel indices");
    }

    if (!voxel_data_initialized) {
        return std::vector<float>();
    }

    if (use_flat_arrays) {
        // Use flat array structure with offsets
        size_t flat_idx = flatIndex(ijk);

        // Bounds checking for flat array access
        if (flat_idx >= voxel_individual_path_offsets.size() || flat_idx >= voxel_individual_path_counts.size()) {
            return std::vector<float>();
        }

        size_t offset = voxel_individual_path_offsets[flat_idx];
        size_t count = voxel_individual_path_counts[flat_idx];

        // Additional bounds checking for the data array
        if (count == 0 || offset + count > voxel_individual_path_lengths_flat.size()) {
            return std::vector<float>();
        }

        std::vector<float> result;
        result.reserve(count);

        for (size_t i = 0; i < count; ++i) {
            result.push_back(voxel_individual_path_lengths_flat[offset + i]);
        }

        return result;
    } else {
        return voxel_individual_path_lengths[ijk.x][ijk.y][ijk.z];
    }
}

void CollisionDetection::clearVoxelData() {
    voxel_ray_counts.clear();
    voxel_transmitted.clear();
    voxel_path_lengths.clear();
    voxel_hit_before.clear();
    voxel_hit_after.clear();
    voxel_hit_inside.clear();
    voxel_individual_path_lengths.clear();
    voxel_data_initialized = false;

    if (printmessages) {
        std::cout << "Voxel data cleared." << std::endl;
    }
}

// -------- VOXEL RAY PATH LENGTH HELPER METHODS --------

void CollisionDetection::initializeVoxelData(const vec3 &grid_center, const vec3 &grid_size, const helios::int3 &grid_divisions) {

    // Check if we need to reinitialize (grid parameters changed)
    bool need_reinit = !voxel_data_initialized || (grid_center - voxel_grid_center).magnitude() > 1e-6 || (grid_size - voxel_grid_size).magnitude() > 1e-6 || grid_divisions.x != voxel_grid_divisions.x || grid_divisions.y != voxel_grid_divisions.y ||
                       grid_divisions.z != voxel_grid_divisions.z;

    if (!need_reinit) {
        // Just clear existing data but keep structure
        if (use_flat_arrays) {
            // Clear flat arrays
            size_t total_voxels = static_cast<size_t>(grid_divisions.x) * grid_divisions.y * grid_divisions.z;
            std::fill(voxel_ray_counts_flat.begin(), voxel_ray_counts_flat.end(), 0);
            std::fill(voxel_transmitted_flat.begin(), voxel_transmitted_flat.end(), 0);
            std::fill(voxel_path_lengths_flat.begin(), voxel_path_lengths_flat.end(), 0.0f);
            std::fill(voxel_hit_before_flat.begin(), voxel_hit_before_flat.end(), 0);
            std::fill(voxel_hit_after_flat.begin(), voxel_hit_after_flat.end(), 0);
            std::fill(voxel_hit_inside_flat.begin(), voxel_hit_inside_flat.end(), 0);

            // Clear individual path lengths
            voxel_individual_path_lengths_flat.clear();
            std::fill(voxel_individual_path_offsets.begin(), voxel_individual_path_offsets.end(), 0);
            std::fill(voxel_individual_path_counts.begin(), voxel_individual_path_counts.end(), 0);
        } else {
            // Clear nested vectors
            for (int i = 0; i < grid_divisions.x; i++) {
                for (int j = 0; j < grid_divisions.y; j++) {
                    for (int k = 0; k < grid_divisions.z; k++) {
                        voxel_ray_counts[i][j][k] = 0;
                        voxel_transmitted[i][j][k] = 0;
                        voxel_path_lengths[i][j][k] = 0.0f;
                        voxel_hit_before[i][j][k] = 0;
                        voxel_hit_after[i][j][k] = 0;
                        voxel_hit_inside[i][j][k] = 0;
                        voxel_individual_path_lengths[i][j][k].clear();
                    }
                }
            }
        }
        return;
    }

    // Store grid parameters
    voxel_grid_center = grid_center;
    voxel_grid_size = grid_size;
    voxel_grid_divisions = grid_divisions;

    // Enable flat arrays for better performance
    use_flat_arrays = true;

    if (use_flat_arrays) {
        // Initialize optimized flat arrays (Structure-of-Arrays)
        size_t total_voxels = static_cast<size_t>(grid_divisions.x) * grid_divisions.y * grid_divisions.z;

        voxel_ray_counts_flat.assign(total_voxels, 0);
        voxel_transmitted_flat.assign(total_voxels, 0);
        voxel_path_lengths_flat.assign(total_voxels, 0.0f);
        voxel_hit_before_flat.assign(total_voxels, 0);
        voxel_hit_after_flat.assign(total_voxels, 0);
        voxel_hit_inside_flat.assign(total_voxels, 0);

        // Individual path lengths with dynamic storage
        voxel_individual_path_lengths_flat.clear();
        voxel_individual_path_offsets.assign(total_voxels, 0);
        voxel_individual_path_counts.assign(total_voxels, 0);

        // Reserve reasonable initial capacity for individual paths
        voxel_individual_path_lengths_flat.reserve(total_voxels * 10); // Average 10 paths per voxel

    } else {
        // Fallback to nested vectors for compatibility
        voxel_ray_counts.resize(grid_divisions.x);
        voxel_transmitted.resize(grid_divisions.x);
        voxel_path_lengths.resize(grid_divisions.x);
        voxel_hit_before.resize(grid_divisions.x);
        voxel_hit_after.resize(grid_divisions.x);
        voxel_hit_inside.resize(grid_divisions.x);
        voxel_individual_path_lengths.resize(grid_divisions.x);

        for (int i = 0; i < grid_divisions.x; i++) {
            voxel_ray_counts[i].resize(grid_divisions.y);
            voxel_transmitted[i].resize(grid_divisions.y);
            voxel_path_lengths[i].resize(grid_divisions.y);
            voxel_hit_before[i].resize(grid_divisions.y);
            voxel_hit_after[i].resize(grid_divisions.y);
            voxel_hit_inside[i].resize(grid_divisions.y);
            voxel_individual_path_lengths[i].resize(grid_divisions.y);

            for (int j = 0; j < grid_divisions.y; j++) {
                voxel_ray_counts[i][j].resize(grid_divisions.z, 0);
                voxel_transmitted[i][j].resize(grid_divisions.z, 0);
                voxel_path_lengths[i][j].resize(grid_divisions.z, 0.0f);
                voxel_hit_before[i][j].resize(grid_divisions.z, 0);
                voxel_hit_after[i][j].resize(grid_divisions.z, 0);
                voxel_hit_inside[i][j].resize(grid_divisions.z, 0);
                voxel_individual_path_lengths[i][j].resize(grid_divisions.z);
            }
        }
    }

    voxel_data_initialized = true;
}

bool CollisionDetection::validateVoxelIndices(const helios::int3 &ijk) const {
    return (ijk.x >= 0 && ijk.x < voxel_grid_divisions.x && ijk.y >= 0 && ijk.y < voxel_grid_divisions.y && ijk.z >= 0 && ijk.z < voxel_grid_divisions.z);
}

void CollisionDetection::calculateVoxelAABB(const helios::int3 &ijk, vec3 &voxel_min, vec3 &voxel_max) const {
    vec3 voxel_size = make_vec3(voxel_grid_size.x / static_cast<float>(voxel_grid_divisions.x), voxel_grid_size.y / static_cast<float>(voxel_grid_divisions.y), voxel_grid_size.z / static_cast<float>(voxel_grid_divisions.z));

    vec3 grid_min = voxel_grid_center - 0.5f * voxel_grid_size;

    voxel_min = grid_min + make_vec3(static_cast<float>(ijk.x) * voxel_size.x, static_cast<float>(ijk.y) * voxel_size.y, static_cast<float>(ijk.z) * voxel_size.z);

    voxel_max = voxel_min + voxel_size;
}

std::vector<std::pair<helios::int3, float>> CollisionDetection::traverseVoxelGrid(const vec3 &ray_origin, const vec3 &ray_direction) const {
    std::vector<std::pair<helios::int3, float>> traversed_voxels;

    // Grid bounds
    vec3 grid_min = voxel_grid_center - 0.5f * voxel_grid_size;
    vec3 grid_max = voxel_grid_center + 0.5f * voxel_grid_size;
    vec3 voxel_size = make_vec3(voxel_grid_size.x / static_cast<float>(voxel_grid_divisions.x), voxel_grid_size.y / static_cast<float>(voxel_grid_divisions.y), voxel_grid_size.z / static_cast<float>(voxel_grid_divisions.z));

    // Test if ray intersects grid at all
    float t_grid_min, t_grid_max;
    if (!rayAABBIntersect(ray_origin, ray_direction, grid_min, grid_max, t_grid_min, t_grid_max)) {
        return traversed_voxels; // Empty - ray doesn't hit grid
    }

    // Ensure intersection is in forward direction
    if (t_grid_max <= 1e-6) {
        return traversed_voxels; // Grid is behind ray
    }

    // Clamp t_grid_min to 0 if ray starts inside grid
    t_grid_min = std::max(0.0f, t_grid_min);

    // Fast path for single voxel grids
    if (voxel_grid_divisions.x == 1 && voxel_grid_divisions.y == 1 && voxel_grid_divisions.z == 1) {
        float path_length = t_grid_max - t_grid_min;
        if (path_length > 1e-6f) {
            traversed_voxels.emplace_back(helios::make_int3(0, 0, 0), path_length);
        }
        return traversed_voxels;
    }

    // Starting position in grid space
    vec3 start_pos = ray_origin + t_grid_min * ray_direction;

    // Convert to voxel indices (clamped to grid bounds)
    helios::int3 current_voxel;
    current_voxel.x = static_cast<int>(std::floor((start_pos.x - grid_min.x) / voxel_size.x));
    current_voxel.y = static_cast<int>(std::floor((start_pos.y - grid_min.y) / voxel_size.y));
    current_voxel.z = static_cast<int>(std::floor((start_pos.z - grid_min.z) / voxel_size.z));

    // Clamp to grid bounds
    current_voxel.x = std::max(0, std::min(current_voxel.x, voxel_grid_divisions.x - 1));
    current_voxel.y = std::max(0, std::min(current_voxel.y, voxel_grid_divisions.y - 1));
    current_voxel.z = std::max(0, std::min(current_voxel.z, voxel_grid_divisions.z - 1));

    // DDA algorithm parameters
    helios::int3 step;
    vec3 t_delta, t_max;

    // Set up stepping direction and delta t values
    for (int i = 0; i < 3; i++) {
        float dir_comp = (i == 0) ? ray_direction.x : (i == 1) ? ray_direction.y : ray_direction.z;
        float size_comp = (i == 0) ? voxel_size.x : (i == 1) ? voxel_size.y : voxel_size.z;
        float grid_min_comp = (i == 0) ? grid_min.x : (i == 1) ? grid_min.y : grid_min.z;
        float start_comp = (i == 0) ? start_pos.x : (i == 1) ? start_pos.y : start_pos.z;
        int current_comp = (i == 0) ? current_voxel.x : (i == 1) ? current_voxel.y : current_voxel.z;
        int max_comp = (i == 0) ? voxel_grid_divisions.x : (i == 1) ? voxel_grid_divisions.y : voxel_grid_divisions.z;

        if (std::abs(dir_comp) < 1e-8f) {
            // Ray is parallel to this axis
            if (i == 0) {
                step.x = 0;
                t_delta.x = 1e30f; // Large value
                t_max.x = 1e30f;
            } else if (i == 1) {
                step.y = 0;
                t_delta.y = 1e30f;
                t_max.y = 1e30f;
            } else {
                step.z = 0;
                t_delta.z = 1e30f;
                t_max.z = 1e30f;
            }
        } else {
            // Calculate step direction and delta t
            if (i == 0) {
                step.x = (dir_comp > 0) ? 1 : -1;
                t_delta.x = std::abs(size_comp / dir_comp);

                if (step.x > 0) {
                    t_max.x = t_grid_min + (grid_min_comp + (current_comp + 1) * size_comp - start_comp) / dir_comp;
                } else {
                    t_max.x = t_grid_min + (grid_min_comp + current_comp * size_comp - start_comp) / dir_comp;
                }
            } else if (i == 1) {
                step.y = (dir_comp > 0) ? 1 : -1;
                t_delta.y = std::abs(size_comp / dir_comp);

                if (step.y > 0) {
                    t_max.y = t_grid_min + (grid_min_comp + (current_comp + 1) * size_comp - start_comp) / dir_comp;
                } else {
                    t_max.y = t_grid_min + (grid_min_comp + current_comp * size_comp - start_comp) / dir_comp;
                }
            } else {
                step.z = (dir_comp > 0) ? 1 : -1;
                t_delta.z = std::abs(size_comp / dir_comp);

                if (step.z > 0) {
                    t_max.z = t_grid_min + (grid_min_comp + (current_comp + 1) * size_comp - start_comp) / dir_comp;
                } else {
                    t_max.z = t_grid_min + (grid_min_comp + current_comp * size_comp - start_comp) / dir_comp;
                }
            }
        }
    }

    // Traverse the grid
    float current_t = t_grid_min;

    while (validateVoxelIndices(current_voxel) && current_t < t_grid_max) {
        // Calculate path length through this voxel
        float next_t = std::min({t_max.x, t_max.y, t_max.z, t_grid_max});
        float path_length = next_t - current_t;

        if (path_length > 1e-6f) {
            traversed_voxels.emplace_back(current_voxel, path_length);
        }

        // Move to next voxel
        if (next_t >= t_grid_max) {
            break; // Reached end of grid
        }

        // Determine which axis to step along
        if (t_max.x <= t_max.y && t_max.x <= t_max.z) {
            current_voxel.x += step.x;
            t_max.x += t_delta.x;
        } else if (t_max.y <= t_max.z) {
            current_voxel.y += step.y;
            t_max.y += t_delta.y;
        } else {
            current_voxel.z += step.z;
            t_max.z += t_delta.z;
        }

        current_t = next_t;
    }

    return traversed_voxels;
}

void CollisionDetection::calculateVoxelRayPathLengths_CPU(const std::vector<vec3> &ray_origins, const std::vector<vec3> &ray_directions) {


    auto start_time = std::chrono::high_resolution_clock::now();

    // Performance profiling variables
    std::atomic<long long> total_raycast_time(0);
    std::atomic<int> raycast_count(0);

    // NOTE: BVH currency should be ensured by caller before calling this function
    // to avoid rebuilding BVH on every batch of rays

    const int num_rays = static_cast<int>(ray_origins.size());

    // PERFORMANCE OPTIMIZATION: Use thread-local storage to eliminate atomic operations
    const int total_voxels = voxel_grid_divisions.x * voxel_grid_divisions.y * voxel_grid_divisions.z;

    // Pre-compute grid bounds for early culling
    vec3 grid_min = voxel_grid_center - 0.5f * voxel_grid_size;
    vec3 grid_max = voxel_grid_center + 0.5f * voxel_grid_size;

#ifdef _OPENMP
    const int num_threads = omp_get_max_threads();

    // Thread-local accumulation arrays to eliminate atomic operations
    std::vector<std::vector<int>> thread_ray_counts(num_threads, std::vector<int>(total_voxels, 0));
    std::vector<std::vector<float>> thread_path_lengths(num_threads, std::vector<float>(total_voxels, 0.0f));
    std::vector<std::vector<int>> thread_hit_before(num_threads, std::vector<int>(total_voxels, 0));
    std::vector<std::vector<int>> thread_hit_after(num_threads, std::vector<int>(total_voxels, 0));
    std::vector<std::vector<int>> thread_hit_inside(num_threads, std::vector<int>(total_voxels, 0));
    std::vector<std::vector<int>> thread_transmitted(num_threads, std::vector<int>(total_voxels, 0));
    std::vector<std::vector<std::vector<float>>> thread_individual_paths(num_threads, std::vector<std::vector<float>>(total_voxels));

// Use OpenMP for parallel processing with thread-local accumulation
#pragma omp parallel for schedule(dynamic)
    for (int ray_idx = 0; ray_idx < num_rays; ray_idx++) {
        const int thread_id = omp_get_thread_num();
        const vec3 &ray_origin = ray_origins[ray_idx];
        const vec3 &ray_direction = ray_directions[ray_idx];

        // Early culling: Skip rays that don't intersect the grid at all
        float t_grid_min, t_grid_max;
        if (!rayAABBIntersect(ray_origin, ray_direction, grid_min, grid_max, t_grid_min, t_grid_max) || t_grid_max <= 1e-6) {
            continue; // Skip this ray entirely
        }

        // Use DDA traversal to get only intersected voxels
        auto traversed_voxels = traverseVoxelGrid(ray_origin, ray_direction);

        // Only perform expensive ray classification for rays that actually intersect the grid
        if (traversed_voxels.empty()) {
            continue; // Skip rays that don't traverse any voxels
        }

        // Perform ray classification once per ray (outside voxel loop for efficiency)
        auto raycast_start = std::chrono::high_resolution_clock::now();
        // The BVH was brought up to date before the loop; castRay() would re-check the whole Context on every ray
        HitResult hit = castRayOnCurrentBVH(ray_origin, ray_direction, -1.0f, {});
        auto raycast_end = std::chrono::high_resolution_clock::now();

        // Profile raycast performance
        total_raycast_time += std::chrono::duration_cast<std::chrono::microseconds>(raycast_end - raycast_start).count();
        raycast_count++;

        float hit_distance = hit.hit ? hit.distance : 1e30f; // Large value if no hit

        // Process each intersected voxel
        for (const auto &voxel_data: traversed_voxels) {
            const helios::int3 &voxel_idx = voxel_data.first;
            float path_length = voxel_data.second;

            // Calculate voxel bounds for ray classification
            vec3 voxel_min, voxel_max;
            calculateVoxelAABB(voxel_idx, voxel_min, voxel_max);

            // Get t_min and t_max for this voxel
            float t_min, t_max;
            rayAABBIntersect(ray_origin, ray_direction, voxel_min, voxel_max, t_min, t_max);

            // Ensure valid intersection
            if (t_min < 0)
                t_min = 0;

            // Perform ray classification for Beer's law calculations
            bool hit_before = false;
            bool hit_after = false;
            bool hit_inside = false;

            if (hit.hit) {
                // Classify the hit based on where it occurs relative to voxel
                if (hit_distance < t_min) {
                    // Hit occurs before entering voxel
                    hit_before = true;
                } else if (hit_distance >= t_min && hit_distance <= t_max) {
                    // Hit occurs inside voxel
                    hit_inside = true;
                    hit_after = true; // Also count as hit_after since it's after entering
                } else {
                    // Hit occurs after exiting voxel
                    hit_after = true;
                }
            } else {
                // No geometry hit - ray is transmitted through entire scene
                hit_after = true; // Consider this as reaching the voxel
            }

            // PERFORMANCE OPTIMIZATION: Use thread-local accumulation (no synchronization!)
            size_t flat_idx = flatIndex(voxel_idx);

            // All operations are now thread-local - no atomic operations needed!
            thread_ray_counts[thread_id][flat_idx]++;
            thread_path_lengths[thread_id][flat_idx] += path_length;

            if (hit_before) {
                thread_hit_before[thread_id][flat_idx]++;
            }
            if (hit_after) {
                thread_hit_after[thread_id][flat_idx]++;
            }
            if (hit_inside) {
                thread_hit_inside[thread_id][flat_idx]++;
            } else {
                thread_transmitted[thread_id][flat_idx]++;
            }

            // Store individual path lengths in thread-local storage (no critical section!)
            thread_individual_paths[thread_id][flat_idx].push_back(path_length);
        }
    }

    // PERFORMANCE OPTIMIZATION: Reduction phase - combine thread-local results
    // This single reduction eliminates hundreds of thousands of atomic operations!
    for (int thread_id = 0; thread_id < num_threads; ++thread_id) {
        for (int voxel_idx = 0; voxel_idx < total_voxels; ++voxel_idx) {
            voxel_ray_counts_flat[voxel_idx] += thread_ray_counts[thread_id][voxel_idx];
            voxel_path_lengths_flat[voxel_idx] += thread_path_lengths[thread_id][voxel_idx];
            voxel_hit_before_flat[voxel_idx] += thread_hit_before[thread_id][voxel_idx];
            voxel_hit_after_flat[voxel_idx] += thread_hit_after[thread_id][voxel_idx];
            voxel_hit_inside_flat[voxel_idx] += thread_hit_inside[thread_id][voxel_idx];
            voxel_transmitted_flat[voxel_idx] += thread_transmitted[thread_id][voxel_idx];
        }
    }

    // Post-process for flat array storage - aggregate individual paths from thread-local storage
    if (use_flat_arrays) {
        // Consolidate individual path lengths into flat storage with proper offsets
        voxel_individual_path_lengths_flat.clear();

        // Calculate total size needed from all threads
        size_t total_paths = 0;
        for (int thread_id = 0; thread_id < num_threads; ++thread_id) {
            for (int voxel_idx = 0; voxel_idx < total_voxels; ++voxel_idx) {
                total_paths += thread_individual_paths[thread_id][voxel_idx].size();
            }
        }
        voxel_individual_path_lengths_flat.reserve(total_paths);

        // Build flat array and offsets by aggregating from all threads
        size_t current_offset = 0;
        for (int voxel_idx = 0; voxel_idx < total_voxels; ++voxel_idx) {
            voxel_individual_path_offsets[voxel_idx] = current_offset;
            size_t voxel_path_count = 0;

            // Aggregate paths from all threads for this voxel
            for (int thread_id = 0; thread_id < num_threads; ++thread_id) {
                for (float path_length: thread_individual_paths[thread_id][voxel_idx]) {
                    voxel_individual_path_lengths_flat.push_back(path_length);
                    voxel_path_count++;
                }
            }

            voxel_individual_path_counts[voxel_idx] = voxel_path_count;
            current_offset += voxel_path_count;
        }
    }
#else
    // Serial fallback when OpenMP is not available
    const int num_threads = 1;
    const int thread_id = 0;

    // Direct accumulation arrays for serial processing
    std::vector<int> serial_ray_counts(total_voxels, 0);
    std::vector<float> serial_path_lengths(total_voxels, 0.0f);
    std::vector<int> serial_hit_before(total_voxels, 0);
    std::vector<int> serial_hit_after(total_voxels, 0);
    std::vector<int> serial_hit_inside(total_voxels, 0);
    std::vector<int> serial_transmitted(total_voxels, 0);
    std::vector<std::vector<float>> serial_individual_paths(total_voxels);

    // Serial processing without OpenMP pragmas
    for (int ray_idx = 0; ray_idx < num_rays; ray_idx++) {
        const vec3 &ray_origin = ray_origins[ray_idx];
        const vec3 &ray_direction = ray_directions[ray_idx];

        // Early culling: Skip rays that don't intersect the grid at all
        float t_grid_min, t_grid_max;
        if (!rayAABBIntersect(ray_origin, ray_direction, grid_min, grid_max, t_grid_min, t_grid_max) || t_grid_max <= 1e-6) {
            continue; // Skip this ray entirely
        }

        // Use DDA traversal to get only intersected voxels
        auto traversed_voxels = traverseVoxelGrid(ray_origin, ray_direction);

        // Only perform expensive ray classification for rays that actually intersect the grid
        if (traversed_voxels.empty()) {
            continue; // Skip rays that don't traverse any voxels
        }

        // Perform ray classification once per ray (outside voxel loop for efficiency)
        auto raycast_start = std::chrono::high_resolution_clock::now();
        // The BVH was brought up to date before the loop; castRay() would re-check the whole Context on every ray
        HitResult hit = castRayOnCurrentBVH(ray_origin, ray_direction, -1.0f, {});
        auto raycast_end = std::chrono::high_resolution_clock::now();

        // Profile raycast performance
        total_raycast_time += std::chrono::duration_cast<std::chrono::microseconds>(raycast_end - raycast_start).count();
        raycast_count++;

        float hit_distance = hit.hit ? hit.distance : 1e30f; // Large value if no hit

        // Process each intersected voxel
        for (const auto &voxel_data: traversed_voxels) {
            const helios::int3 &voxel_idx = voxel_data.first;
            float path_length = voxel_data.second;

            // Calculate voxel bounds for ray classification
            vec3 voxel_min, voxel_max;
            calculateVoxelAABB(voxel_idx, voxel_min, voxel_max);

            // Get t_min and t_max for this voxel
            float t_min, t_max;
            rayAABBIntersect(ray_origin, ray_direction, voxel_min, voxel_max, t_min, t_max);

            // Ensure valid intersection
            if (t_min < 0)
                t_min = 0;

            // Perform ray classification for Beer's law calculations
            bool hit_before = false;
            bool hit_after = false;
            bool hit_inside = false;

            if (hit.hit) {
                // Classify the hit based on where it occurs relative to voxel
                if (hit_distance < t_min) {
                    // Hit occurs before entering voxel
                    hit_before = true;
                } else if (hit_distance >= t_min && hit_distance <= t_max) {
                    // Hit occurs inside voxel
                    hit_inside = true;
                    hit_after = true; // Also count as hit_after since it's after entering
                } else {
                    // Hit occurs after exiting voxel
                    hit_after = true;
                }
            } else {
                // No geometry hit - ray is transmitted through entire scene
                hit_after = true; // Consider this as reaching the voxel
            }

            // Direct accumulation for serial processing
            size_t flat_idx = flatIndex(voxel_idx);

            serial_ray_counts[flat_idx]++;
            serial_path_lengths[flat_idx] += path_length;

            if (hit_before) {
                serial_hit_before[flat_idx]++;
            }
            if (hit_after) {
                serial_hit_after[flat_idx]++;
            }
            if (hit_inside) {
                serial_hit_inside[flat_idx]++;
            } else {
                serial_transmitted[flat_idx]++;
            }

            // Store individual path lengths for serial processing
            serial_individual_paths[flat_idx].push_back(path_length);
        }
    }

    // Direct assignment from serial arrays to final storage
    for (int voxel_idx = 0; voxel_idx < total_voxels; ++voxel_idx) {
        voxel_ray_counts_flat[voxel_idx] += serial_ray_counts[voxel_idx];
        voxel_path_lengths_flat[voxel_idx] += serial_path_lengths[voxel_idx];
        voxel_hit_before_flat[voxel_idx] += serial_hit_before[voxel_idx];
        voxel_hit_after_flat[voxel_idx] += serial_hit_after[voxel_idx];
        voxel_hit_inside_flat[voxel_idx] += serial_hit_inside[voxel_idx];
        voxel_transmitted_flat[voxel_idx] += serial_transmitted[voxel_idx];
    }

    // Post-process for flat array storage - aggregate individual paths from serial storage
    if (use_flat_arrays) {
        // Consolidate individual path lengths into flat storage with proper offsets
        voxel_individual_path_lengths_flat.clear();

        // Calculate total size needed
        size_t total_paths = 0;
        for (int voxel_idx = 0; voxel_idx < total_voxels; ++voxel_idx) {
            total_paths += serial_individual_paths[voxel_idx].size();
        }
        voxel_individual_path_lengths_flat.reserve(total_paths);

        // Build flat array and offsets
        size_t current_offset = 0;
        for (int voxel_idx = 0; voxel_idx < total_voxels; ++voxel_idx) {
            voxel_individual_path_offsets[voxel_idx] = current_offset;
            size_t voxel_path_count = serial_individual_paths[voxel_idx].size();

            // Copy paths to flat array
            for (float path_length: serial_individual_paths[voxel_idx]) {
                voxel_individual_path_lengths_flat.push_back(path_length);
            }

            voxel_individual_path_counts[voxel_idx] = voxel_path_count;
            current_offset += voxel_path_count;
        }
    }
#endif

    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

    // Performance profiling output
    long long avg_raycast_time = raycast_count > 0 ? total_raycast_time.load() / raycast_count.load() : 0;
    //
    // if (printmessages) {
    //     // Report some statistics
    //     int total_ray_voxel_intersections = 0;
    //     if (use_flat_arrays) {
    //         // Sum from flat arrays
    //         for (size_t i = 0; i < voxel_ray_counts_flat.size(); i++) {
    //             total_ray_voxel_intersections += voxel_ray_counts_flat[i];
    //         }
    //     } else {
    //         // Sum from nested vectors
    //         for (int i = 0; i < voxel_grid_divisions.x; i++) {
    //             for (int j = 0; j < voxel_grid_divisions.y; j++) {
    //                 for (int k = 0; k < voxel_grid_divisions.z; k++) {
    //                     total_ray_voxel_intersections += voxel_ray_counts[i][j][k];
    //                 }
    //             }
    //         }
    //     }
    // }
}

void CollisionDetection::ensureOptimizedBVH() {
    // Convert standard BVH to Structure-of-Arrays format for optimal cache performance
    // Only rebuild if BVH structure has actually changed OR SoA is explicitly dirty
    if (soa_dirty || bvh_nodes_soa.node_count != bvh_nodes.size() || bvh_nodes_soa.aabb_mins.empty()) {

        if (bvh_nodes.empty()) {
            bvh_nodes_soa.clear();
            bvh_nodes_soa.node_count = 0;
            return;
        }

        size_t node_count = bvh_nodes.size();

        // OPTIMIZATION 1: Pre-allocate all arrays to exact size (no reserve+push_back)
        bvh_nodes_soa.node_count = node_count;
        bvh_nodes_soa.aabb_mins.resize(node_count);
        bvh_nodes_soa.aabb_maxs.resize(node_count);
        bvh_nodes_soa.left_children.resize(node_count);
        bvh_nodes_soa.right_children.resize(node_count);
        bvh_nodes_soa.primitive_starts.resize(node_count);
        bvh_nodes_soa.primitive_counts.resize(node_count);
        bvh_nodes_soa.is_leaf_flags.resize(node_count);
        bvh_nodes_soa.compact_nodes.resize(node_count);
        if (node_count >= BVHNodesSoA::INVALID_CHILD) {
            helios_runtime_error("ERROR (CollisionDetection::ensureOptimizedBVH): The BVH has " + std::to_string(node_count) + " nodes, more than the " + std::to_string(BVHNodesSoA::INVALID_CHILD - 1) + " its compact layout can index.");
        }

        // OPTIMIZATION 2: Direct assignment instead of push_back (much faster)
        for (size_t i = 0; i < node_count; ++i) {
            const BVHNode &node = bvh_nodes[i];

            BVHNodesSoA::CompactNode &compact = bvh_nodes_soa.compact_nodes[i];
            compact.aabb_min[0] = node.aabb_min.x;
            compact.aabb_min[1] = node.aabb_min.y;
            compact.aabb_min[2] = node.aabb_min.z;
            compact.aabb_max[0] = node.aabb_max.x;
            compact.aabb_max[1] = node.aabb_max.y;
            compact.aabb_max[2] = node.aabb_max.z;
            if (node.is_leaf) {
                if (node.primitive_count >= BVHNodesSoA::LEAF_BIT) {
                    helios_runtime_error("ERROR (CollisionDetection::ensureOptimizedBVH): A BVH leaf holds " + std::to_string(node.primitive_count) + " primitives, more than its compact layout can count.");
                }
                compact.first = node.primitive_start;
                compact.second = node.primitive_count | BVHNodesSoA::LEAF_BIT;
            } else {
                compact.first = node.left_child;
                compact.second = (node.right_child < node_count) ? node.right_child : BVHNodesSoA::INVALID_CHILD;
            }

            // Hot data: frequently accessed during traversal
            bvh_nodes_soa.aabb_mins[i] = node.aabb_min;
            bvh_nodes_soa.aabb_maxs[i] = node.aabb_max;
            bvh_nodes_soa.left_children[i] = node.left_child;
            bvh_nodes_soa.right_children[i] = node.right_child;

            // Cold data: accessed less frequently
            bvh_nodes_soa.primitive_starts[i] = node.primitive_start;
            bvh_nodes_soa.primitive_counts[i] = node.primitive_count;
            bvh_nodes_soa.is_leaf_flags[i] = node.is_leaf ? 1 : 0;
        }

        // Mark SoA as clean after successful conversion
        soa_dirty = false;
    }
}

void CollisionDetection::updatePrimitiveAABBCache(uint uuid) {
    // Check if primitive exists
    if (!context->doesPrimitiveExist(uuid)) {
        return;
    }

    try {
        // Get primitive vertices to compute AABB
        std::vector<vec3> vertices = context->getPrimitiveVertices(uuid);
        if (vertices.empty()) {
            return;
        }

        // Compute AABB from vertices
        vec3 aabb_min = vertices[0];
        vec3 aabb_max = vertices[0];

        for (const vec3 &vertex: vertices) {
            aabb_min.x = std::min(aabb_min.x, vertex.x);
            aabb_min.y = std::min(aabb_min.y, vertex.y);
            aabb_min.z = std::min(aabb_min.z, vertex.z);

            aabb_max.x = std::max(aabb_max.x, vertex.x);
            aabb_max.y = std::max(aabb_max.y, vertex.y);
            aabb_max.z = std::max(aabb_max.z, vertex.z);
        }

        // Store in cache
        primitive_aabbs_cache[uuid] = std::make_pair(aabb_min, aabb_max);

    } catch (const std::exception &e) {
        if (printmessages) {
            std::cerr << "Warning: Failed to cache AABB for primitive " << uuid << ": " << e.what() << std::endl;
        }
    }
}

void CollisionDetection::optimizedRebuildBVH(const std::set<uint> &final_geometry) {
    // Convert to vector for buildBVH compatibility
    std::vector<uint> final_primitives(final_geometry.begin(), final_geometry.end());

    // Ensure all primitive AABBs are cached
    for (uint uuid: final_geometry) {
        if (primitive_aabbs_cache.find(uuid) == primitive_aabbs_cache.end()) {
            updatePrimitiveAABBCache(uuid);
        }
    }

    if (printmessages) {
        std::cout << "Optimized rebuild with " << final_primitives.size() << " primitives (using cached AABBs)" << std::endl;
    }

    // Use regular buildBVH but with pre-cached AABBs for efficiency
    buildBVH(final_primitives);

    // Update tracking
    last_bvh_geometry = final_geometry;
    bvh_dirty = false;
    soa_dirty = true; // SoA needs rebuild after BVH change
}

// -------- TREE-BASED BVH IMPLEMENTATION --------

void CollisionDetection::enableTreeBasedBVH(float isolation_distance) {
    tree_based_bvh_enabled = true;
    tree_isolation_distance = isolation_distance;
}

void CollisionDetection::disableTreeBasedBVH() {
    tree_based_bvh_enabled = false;
    tree_bvh_map.clear();
    object_to_tree_map.clear();
}

bool CollisionDetection::isTreeBasedBVHEnabled() const {
    return tree_based_bvh_enabled;
}

void CollisionDetection::initializeObstacleSpatialGrid() {
    if (static_obstacle_primitives.empty() || obstacle_spatial_grid_initialized) {
        return;
    }

    // Set cell size to be roughly the static obstacle distance for optimal performance
    obstacle_spatial_grid.cell_size = 20.0f; // Slightly larger than MAX_STATIC_OBSTACLE_DISTANCE
    obstacle_spatial_grid.grid_cells.clear();

    // Insert each static obstacle into every grid cell its bounding box overlaps, so that a large obstacle (e.g., the
    // ground) is found from anywhere above it and not only from near its centre
    for (uint obstacle_prim: static_obstacle_primitives) {
        if (context->doesPrimitiveExist(obstacle_prim)) {
            helios::vec3 min_corner, max_corner;
            context->getPrimitiveBoundingBox(obstacle_prim, min_corner, max_corner);

            const auto min_grid_x = static_cast<int32_t>(std::floor(min_corner.x / obstacle_spatial_grid.cell_size));
            const auto max_grid_x = static_cast<int32_t>(std::floor(max_corner.x / obstacle_spatial_grid.cell_size));
            const auto min_grid_y = static_cast<int32_t>(std::floor(min_corner.y / obstacle_spatial_grid.cell_size));
            const auto max_grid_y = static_cast<int32_t>(std::floor(max_corner.y / obstacle_spatial_grid.cell_size));
            for (int32_t grid_x = min_grid_x; grid_x <= max_grid_x; ++grid_x) {
                for (int32_t grid_y = min_grid_y; grid_y <= max_grid_y; ++grid_y) {
                    int64_t grid_key = (static_cast<int64_t>(grid_x) << 32) | static_cast<uint32_t>(grid_y);
                    obstacle_spatial_grid.grid_cells[grid_key].push_back(obstacle_prim);
                }
            }
        }
    }

    obstacle_spatial_grid_initialized = true;
}

std::vector<uint> CollisionDetection::ObstacleSpatialGrid::getRelevantObstacles(const helios::vec3 &position, float radius) const {
    std::vector<uint> relevant_obstacles;

    // Calculate the range of grid cells to search
    int32_t min_grid_x = static_cast<int32_t>(std::floor((position.x - radius) / cell_size));
    int32_t max_grid_x = static_cast<int32_t>(std::floor((position.x + radius) / cell_size));
    int32_t min_grid_y = static_cast<int32_t>(std::floor((position.y - radius) / cell_size));
    int32_t max_grid_y = static_cast<int32_t>(std::floor((position.y + radius) / cell_size));

    // Search all relevant grid cells
    for (int32_t grid_x = min_grid_x; grid_x <= max_grid_x; ++grid_x) {
        for (int32_t grid_y = min_grid_y; grid_y <= max_grid_y; ++grid_y) {
            int64_t grid_key = (static_cast<int64_t>(grid_x) << 32) | static_cast<uint32_t>(grid_y);

            auto cell_it = grid_cells.find(grid_key);
            if (cell_it != grid_cells.end()) {
                // Add all obstacles from this cell (could add distance filtering here if needed)
                relevant_obstacles.insert(relevant_obstacles.end(), cell_it->second.begin(), cell_it->second.end());
            }
        }
    }

    // An obstacle spanning several of the searched cells was collected once per cell
    std::sort(relevant_obstacles.begin(), relevant_obstacles.end());
    relevant_obstacles.erase(std::unique(relevant_obstacles.begin(), relevant_obstacles.end()), relevant_obstacles.end());

    return relevant_obstacles;
}

void CollisionDetection::registerTree(uint tree_object_id, const std::vector<uint> &tree_primitives) {
    if (!tree_based_bvh_enabled) {
        if (printmessages) {
            std::cout << "WARNING: Tree registration ignored - tree-based BVH not enabled" << std::endl;
        }
        return;
    }

    // Calculate tree spatial bounds
    vec3 tree_center(0, 0, 0);
    vec3 aabb_min(1e30f, 1e30f, 1e30f);
    vec3 aabb_max(-1e30f, -1e30f, -1e30f);

    for (uint prim_uuid: tree_primitives) {
        if (context->doesPrimitiveExist(prim_uuid)) {
            vec3 prim_min, prim_max;
            context->getPrimitiveBoundingBox(prim_uuid, prim_min, prim_max);

            aabb_min.x = std::min(aabb_min.x, prim_min.x);
            aabb_min.y = std::min(aabb_min.y, prim_min.y);
            aabb_min.z = std::min(aabb_min.z, prim_min.z);

            aabb_max.x = std::max(aabb_max.x, prim_max.x);
            aabb_max.y = std::max(aabb_max.y, prim_max.y);
            aabb_max.z = std::max(aabb_max.z, prim_max.z);
        }
    }

    tree_center = (aabb_min + aabb_max) * 0.5f;
    float tree_radius = (aabb_max - aabb_min).magnitude() * 0.5f;

    // Create or update tree BVH entry
    TreeBVH &tree_bvh = tree_bvh_map[tree_object_id];
    tree_bvh.tree_object_id = tree_object_id;
    tree_bvh.tree_center = tree_center;
    tree_bvh.tree_radius = tree_radius;
    tree_bvh.primitive_indices = tree_primitives;

    // Update object-to-tree mapping
    for (uint prim_uuid: tree_primitives) {
        object_to_tree_map[prim_uuid] = tree_object_id;
    }
}

void CollisionDetection::setStaticObstacles(const std::vector<uint> &obstacle_primitives) {
    static_obstacle_primitives.clear();

    // Validate and store static obstacles
    for (uint prim_uuid: obstacle_primitives) {
        if (context->doesPrimitiveExist(prim_uuid)) {
            static_obstacle_primitives.push_back(prim_uuid);
        }
    }

    // Initialize spatial grid for fast obstacle lookup
    obstacle_spatial_grid_initialized = false;
    initializeObstacleSpatialGrid();
}

std::vector<uint> CollisionDetection::getRelevantGeometryForTree(const helios::vec3 &query_position, const std::vector<uint> &query_primitives, float max_distance) {
    std::vector<uint> relevant_geometry;

    if (!tree_based_bvh_enabled) {
        // If tree-based BVH is disabled, return empty to signal using all geometry
        return relevant_geometry;
    }

    // Use spatial grid for fast static obstacle lookup if available
    const float MAX_STATIC_OBSTACLE_DISTANCE = max_distance; // Use collision detection distance for static obstacles

    if (obstacle_spatial_grid_initialized && !static_obstacle_primitives.empty()) {
        // Fast spatial grid lookup - O(1) instead of O(N), then the precise distance check within the returned cells
        std::vector<uint> candidate_obstacles = obstacle_spatial_grid.getRelevantObstacles(query_position, MAX_STATIC_OBSTACLE_DISTANCE);
        relevant_geometry = filterPrimitivesWithinReach(query_position, MAX_STATIC_OBSTACLE_DISTANCE, candidate_obstacles);
    } else {
        // Fallback to linear search if spatial grid not available
        relevant_geometry = filterPrimitivesWithinReach(query_position, MAX_STATIC_OBSTACLE_DISTANCE, static_obstacle_primitives);
    }

    // Find which tree this query belongs to
    uint source_tree_id = 0;
    if (!query_primitives.empty()) {
        // Use the first query primitive to identify source tree
        auto it = object_to_tree_map.find(query_primitives[0]);
        if (it != object_to_tree_map.end()) {
            source_tree_id = it->second;
        }
    }

    // If we couldn't identify the source tree, find the closest tree to query position
    if (source_tree_id == 0) {
        float min_distance = 1e30f;
        for (const auto &tree_pair: tree_bvh_map) {
            const TreeBVH &tree = tree_pair.second;
            float distance = (query_position - tree.tree_center).magnitude();
            if (distance < min_distance) {
                min_distance = distance;
                source_tree_id = tree.tree_object_id;
            }
        }
    }

    // Add geometry from source tree and nearby trees within interaction distance
    for (const auto &tree_pair: tree_bvh_map) {
        const TreeBVH &tree = tree_pair.second;
        uint tree_id = tree_pair.first;

        if (tree_id == source_tree_id) {
            // Always include source tree's own geometry
            for (uint prim_uuid: tree.primitive_indices) {
                if (context->doesPrimitiveExist(prim_uuid)) {
                    relevant_geometry.push_back(prim_uuid);
                }
            }
        } else {
            // Check if other trees are within interaction distance
            float distance = (query_position - tree.tree_center).magnitude();
            float interaction_threshold = tree_isolation_distance + tree.tree_radius;

            if (distance < interaction_threshold) {
                // Include nearby tree's geometry
                for (uint prim_uuid: tree.primitive_indices) {
                    if (context->doesPrimitiveExist(prim_uuid)) {
                        relevant_geometry.push_back(prim_uuid);
                    }
                }
            }
        }
    }

    return relevant_geometry;
}
