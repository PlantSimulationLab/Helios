/** \file "CollisionDetection.h" Primary header file for collision detection plugin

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

#ifndef COLLISION_DETECTION_H
#define COLLISION_DETECTION_H

#include <queue>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include "Context.h"

/**
 * \brief Class for GPU-accelerated collision detection and spatial queries in Helios
 *
 * The CollisionDetection class provides efficient algorithms for:
 * 1. Primitive/CompoundObject collision detection using BVH acceleration
 * 2. Cone intersection queries from arbitrary points
 * 3. Grid-based intersection queries
 * 4. Layout optimization to minimize collisions
 */
class CollisionDetection {
public:
    // -------- CONE COLLISION STRUCTURES --------

    /**
     * \brief Structure representing a cone for collision detection
     */
    struct Cone {
        helios::vec3 apex; //!< Cone apex/tip position
        helios::vec3 axis; //!< Normalized axis direction (apex to base)
        float half_angle; //!< Half-angle of cone in radians
        float height; //!< Height of cone (0 = infinite)
    };

    /**
     * \brief A capsule: the set of points within a radius of a line segment (the capsule's axis), e.g. a model of a robot link or a branch
     */
    struct Capsule {
        helios::vec3 start; //!< Start of the axis
        helios::vec3 end; //!< End of the axis (may equal start, giving a sphere)
        float radius; //!< Radius about the axis (may be zero, giving a line segment)
    };

    /**
     * \brief Result of \ref CollisionDetection::findMinimumCapsuleDistance()
     */
    struct CapsuleDistanceResult {
        bool found = false; //!< False if no primitive lies within the search distance; the other fields are then not set
        float distance = 0; //!< Gap between the capsule's surface and the primitive: the axis-to-primitive distance minus the radius. Negative when they overlap, and equal to minus the radius when the axis touches the primitive.
        uint capsule_index = 0; //!< Index of the capsule in the query vector
        uint primitive_UUID = 0; //!< UUID of the nearest primitive
        helios::vec3 closest_point_on_axis; //!< Point on the capsule's axis nearest the primitive
        helios::vec3 closest_point_on_primitive; //!< Point on the primitive nearest the capsule's axis
    };

    /**
     * \brief Angular bin structure for rasterization-based collision detection
     */
    struct AngularBins {
        int theta_divisions; //!< Number of azimuthal divisions (around cone axis)
        int phi_divisions; //!< Number of polar divisions (from apex to cone edge)
        float angular_resolution; //!< Steradians per bin

        // Coverage data using packed bits for memory efficiency
        std::vector<uint8_t> coverage_bits; //!< Packed coverage bits [theta][phi]
        std::vector<float> depth_values; //!< Depth values for covered bins only

        AngularBins(int theta_div, int phi_div) : theta_divisions(theta_div), phi_divisions(phi_div) {
            int total_bins = theta_div * phi_div;
            coverage_bits.resize((total_bins + 7) / 8, 0); // Packed bits
            depth_values.resize(total_bins, std::numeric_limits<float>::max());
            angular_resolution = (2.0f * M_PI) / float(theta_div * phi_div);
        }

        // Fast bit operations for coverage testing
        bool isCovered(int theta, int phi) const {
            int index = theta * phi_divisions + phi;
            return coverage_bits[index >> 3] & (1 << (index & 7));
        }

        void setCovered(int theta, int phi, float depth) {
            int index = theta * phi_divisions + phi;
            coverage_bits[index >> 3] |= (1 << (index & 7));
            depth_values[index] = std::min(depth_values[index], depth);
        }

        void clear() {
            std::fill(coverage_bits.begin(), coverage_bits.end(), 0);
            std::fill(depth_values.begin(), depth_values.end(), std::numeric_limits<float>::max());
        }
    };

    // -------- GENERIC RAY-TRACING STRUCTURES --------

    /**
     * \brief Structure representing a ray query for generic ray-tracing operations
     */
    struct RayQuery {
        helios::vec3 origin; //!< Ray origin point
        helios::vec3 direction; //!< Ray direction vector (need not be unit length; it is normalized before tracing, and a zero vector never hits)
        float max_distance; //!< Maximum ray distance in metres along the ray (negative = infinite)
        std::vector<uint> target_UUIDs; //!< Target primitive UUIDs (empty = all primitives)

        RayQuery() : origin(0, 0, 0), direction(0, 0, 1), max_distance(-1.0f) {
        }
        RayQuery(const helios::vec3 &ray_origin, const helios::vec3 &ray_direction, float max_dist = -1.0f, const std::vector<uint> &targets = {}) : origin(ray_origin), direction(ray_direction), max_distance(max_dist), target_UUIDs(targets) {
        }
    };

    /**
     * \brief Structure representing the result of a ray-primitive intersection
     */
    struct HitResult {
        bool hit; //!< True if ray intersected with a primitive
        float distance; //!< Distance in metres from the ray origin to the intersection point (only valid if hit = true; -1 on a miss)
        uint primitive_UUID; //!< UUID of intersected primitive (only valid if hit = true)
        helios::vec3 intersection_point; //!< World coordinates of intersection (only valid if hit = true)
        helios::vec3 normal; //!< Unit surface normal at intersection, oriented to face the ray origin (only valid if hit = true)
        float path_length; //!< Unobstructed path length through voxel (t_max - max(0, t_min)) for LiDAR processing

        HitResult() : hit(false), distance(-1.0f), primitive_UUID(0), intersection_point(0, 0, 0), normal(0, 0, 0), path_length(0.0f) {
        }
    };

    /**
     * \brief Structure for batch ray-tracing statistics
     */
    struct RayTracingStats {
        size_t total_rays_cast; //!< Total number of rays processed
        size_t total_hits; //!< Total number of ray-primitive intersections
        size_t bvh_nodes_visited; //!< Total BVH nodes visited during traversal
        float average_ray_distance; //!< Average distance of successful ray hits

        RayTracingStats() : total_rays_cast(0), total_hits(0), bvh_nodes_visited(0), average_ray_distance(0.0f) {
        }
    };

    /**
     * \brief Ray streaming for efficient GPU processing
     * Processes multiple rays simultaneously for better GPU utilization
     */
    static constexpr size_t WARP_SIZE = 32; //!< CUDA warp size for optimal batching
    static constexpr size_t RAY_BATCH_SIZE = 1024; //!< Optimal batch size for ray processing

    /**
     * \brief Optimized ray packet for streaming processing
     * Organizes ray data in Structure-of-Arrays format for better memory access
     */
    struct RayPacket {
        // Ray data (Structure-of-Arrays layout)
        std::vector<helios::vec3> origins; //!< Ray origin points (contiguous)
        std::vector<helios::vec3> directions; //!< Ray direction vectors (contiguous)
        std::vector<float> max_distances; //!< Maximum ray distances (contiguous)
        std::vector<std::vector<uint>> target_UUIDs; //!< Target primitive UUIDs per ray

        // Results (output)
        std::vector<HitResult> results; //!< Intersection results (output)

        size_t ray_count = 0; //!< Number of rays in this packet

        RayPacket() = default;

        /**
         * \brief Initialize packet with specified capacity
         */
        void reserve(size_t capacity) {
            origins.reserve(capacity);
            directions.reserve(capacity);
            max_distances.reserve(capacity);
            target_UUIDs.reserve(capacity);
            results.reserve(capacity);
        }

        /**
         * \brief Add a ray to the packet
         */
        void addRay(const RayQuery &query) {
            origins.push_back(query.origin);
            directions.push_back(query.direction);
            max_distances.push_back(query.max_distance);
            target_UUIDs.push_back(query.target_UUIDs);
            results.emplace_back(); // Initialize empty result
            ray_count++;
        }

        /**
         * \brief Clear all data
         */
        void clear() {
            origins.clear();
            directions.clear();
            max_distances.clear();
            target_UUIDs.clear();
            results.clear();
            ray_count = 0;
        }

        /**
         * \brief Convert packet back to individual RayQuery objects
         */
        [[nodiscard]] std::vector<RayQuery> toRayQueries() const {
            std::vector<RayQuery> queries;
            queries.reserve(ray_count);
            for (size_t i = 0; i < ray_count; ++i) {
                queries.emplace_back(origins[i], directions[i], max_distances[i], target_UUIDs[i]);
            }
            return queries;
        }

        /**
         * \brief Get memory usage of the packet
         */
        [[nodiscard]] size_t getMemoryUsage() const {
            size_t base_memory = (origins.size() + directions.size()) * sizeof(helios::vec3) + max_distances.size() * sizeof(float) + results.size() * sizeof(HitResult);

            // Add memory for target UUIDs
            for (const auto &targets: target_UUIDs) {
                base_memory += targets.size() * sizeof(uint);
            }

            return base_memory;
        }
    };

    /**
     * \brief Streaming ray tracer interface
     * Enables efficient batch processing of ray packets
     */
    struct RayStream {
        std::vector<RayPacket> packets; //!< Collection of ray packets
        size_t current_packet = 0; //!< Current packet being processed
        size_t total_rays = 0; //!< Total rays across all packets

        /**
         * \brief Add rays to the stream, automatically batching into packets
         */
        void addRays(const std::vector<RayQuery> &queries) {
            for (const auto &query: queries) {
                // Create new packet if current one is full
                if (packets.empty() || packets.back().ray_count >= RAY_BATCH_SIZE) {
                    packets.emplace_back();
                    packets.back().reserve(RAY_BATCH_SIZE);
                }

                packets.back().addRay(query);
                total_rays++;
            }
        }

        /**
         * \brief Get all results from processed packets
         */
        [[nodiscard]] std::vector<HitResult> getAllResults() const {
            std::vector<HitResult> all_results;
            all_results.reserve(total_rays);

            for (const auto &packet: packets) {
                all_results.insert(all_results.end(), packet.results.begin(), packet.results.end());
            }

            return all_results;
        }

        /**
         * \brief Clear the stream
         */
        void clear() {
            packets.clear();
            current_packet = 0;
            total_rays = 0;
        }

        /**
         * \brief Get total memory usage of the stream
         */
        [[nodiscard]] size_t getMemoryUsage() const {
            size_t total_memory = 0;
            for (const auto &packet: packets) {
                total_memory += packet.getMemoryUsage();
            }
            return total_memory;
        }
    };

    /**
     * \brief Structure representing the result of optimal cone path detection
     */
    struct OptimalPathResult {
        helios::vec3 direction; //!< Optimal direction vector (normalized)
        int collisionCount; //!< Number of collisions along this path
        float confidence; //!< Confidence score (0-1)
    };

    /**
     * \brief Constructor for CollisionDetection class
     * \param[in] context Pointer to the Helios context
     */
    explicit CollisionDetection(helios::Context *context);

    /**
     * \brief Destructor for CollisionDetection class
     */
    ~CollisionDetection();

    //! CollisionDetection owns raw CUDA device pointers that its destructor frees, so an implicitly-generated copy
    //! would double-free them (both objects would hold the same pointers with gpu_memory_allocated true) and an
    //! implicitly-generated assignment would orphan the target's buffers (overwriting live pointers and clearing the
    //! flag, after which freeGPUMemory() skips them). Copy and move are deleted; hold instances by pointer or reference.
    CollisionDetection(const CollisionDetection &) = delete;
    CollisionDetection &operator=(const CollisionDetection &) = delete;
    CollisionDetection(CollisionDetection &&) = delete;
    CollisionDetection &operator=(CollisionDetection &&) = delete;

    // -------- PRIMITIVE/OBJECT COLLISION DETECTION --------

    /**
     * \brief Find all primitives/objects that collide with a given primitive
     * \param[in] UUID Unique identifier of the query primitive
     * \param[in] allow_spatial_culling If true, use tree-based BVH spatial culling for efficiency (default: true)
     * \return Vector of UUIDs that intersect with the query primitive
     */
    std::vector<uint> findCollisions(uint UUID, bool allow_spatial_culling = true);

    /**
     * \brief Find all primitives/objects that collide with any of the given primitives
     * \param[in] UUIDs Vector of query primitive UUIDs
     * \param[in] allow_spatial_culling If true, use tree-based BVH spatial culling for efficiency (default: true)
     * \return Vector of UUIDs that intersect with any of the query primitives
     */
    std::vector<uint> findCollisions(const std::vector<uint> &UUIDs, bool allow_spatial_culling = true);

    /**
     * \brief Find collisions between primitives and compound objects
     * \param[in] primitive_UUIDs Vector of primitive UUIDs to test
     * \param[in] object_IDs Vector of compound object IDs to test against
     * \param[in] allow_spatial_culling If true, use tree-based BVH spatial culling for efficiency (default: true)
     * \return Vector of UUIDs that intersect
     */
    std::vector<uint> findCollisions(const std::vector<uint> &primitive_UUIDs, const std::vector<uint> &object_IDs, bool allow_spatial_culling = true);

    /**
     * \brief Find collisions restricting both query and target geometry
     * \param[in] query_UUIDs Vector of primitive UUIDs to test for collisions
     * \param[in] query_object_IDs Vector of object IDs to test for collisions
     * \param[in] target_UUIDs Vector of primitive UUIDs to test against (empty = all primitives)
     * \param[in] target_object_IDs Vector of object IDs to test against (empty = all objects)
     * \param[in] allow_spatial_culling If true, use tree-based BVH spatial culling for efficiency (default: true)
     * \return Vector of UUIDs from the target set that intersect with any query primitive
     */
    std::vector<uint> findCollisions(const std::vector<uint> &query_UUIDs, const std::vector<uint> &query_object_IDs, const std::vector<uint> &target_UUIDs, const std::vector<uint> &target_object_IDs, bool allow_spatial_culling = true);

    // -------- GENERIC RAY-TRACING INTERFACE --------

    /**
     * \brief Cast a single ray and return detailed intersection information
     * \param[in] ray_query Ray parameters (origin, direction, max distance, target UUIDs)
     * \return HitResult containing intersection details
     */
    HitResult castRay(const RayQuery &ray_query);

    /**
     * \brief Cast a single ray with simplified parameters
     * \param[in] origin Ray origin point
     * \param[in] direction Ray direction vector (need not be unit length; distances are measured in metres along it)
     * \param[in] max_distance Maximum ray distance in metres (negative = infinite)
     * \param[in] target_UUIDs Target primitive UUIDs (empty = all primitives)
     * \return HitResult containing intersection details
     */
    HitResult castRay(const helios::vec3 &origin, const helios::vec3 &direction, float max_distance = -1.0f, const std::vector<uint> &target_UUIDs = {});

    /**
     * \brief Cast multiple rays in batch for improved performance
     *
     * Large batches (at least one million rays on a scene of at least 500 primitives) are traced on the GPU when GPU
     * acceleration is enabled, unless any ray carries \ref RayQuery::target_UUIDs, in which case the batch is traced on
     * the CPU. Both backends return the same results.
     *
     * \param[in] ray_queries Vector of ray parameters
     * \param[out] stats Optional ray-tracing statistics
     * \return Vector of HitResult corresponding to each input ray
     */
    std::vector<HitResult> castRays(const std::vector<RayQuery> &ray_queries, RayTracingStats *stats = nullptr);

    /**
     * \brief Cast a batch of rays supplied as Structure-of-Arrays and write results directly into caller-owned arrays.
     *
     * This is a low-memory alternative to \ref castRays(const std::vector<RayQuery>&, RayTracingStats*) for very large
     * batches. It takes the ray origins and directions as plain contiguous arrays and writes the per-ray results into
     * caller-provided output arrays, avoiding the intermediate \ref RayQuery input vector and \ref HitResult output vector
     * (which together cost ~96 bytes/ray of transient storage, including an unused per-ray target list). All rays share a
     * single \p max_distance; per-ray target filtering is not supported on this path (use \ref castRays for that).
     *
     * A ray that misses every primitive is signalled by writing \p out_primitive_UUID = 0xFFFFFFFF for that ray; on a miss
     * \p out_distance and \p out_normal are left unspecified (callers must check the UUID sentinel before using them). The
     * BVH and primitive cache are ensured current internally, but automatic BVH rebuilds are NOT toggled here — when issuing
     * many batched calls over static geometry, the caller should disable automatic rebuilds and \ref buildBVH once around the
     * whole batch (see \ref disableAutomaticBVHRebuilds).
     *
     * \param[in] origins Array of ray origins (length \p count).
     * \param[in] directions Array of ray directions (length \p count; need not be pre-normalized, since distances are measured in metres along the normalized direction).
     * \param[in] count Number of rays.
     * \param[in] max_distance Maximum ray distance in metres shared by all rays (negative = infinite).
     * \param[out] out_distance Array (length \p count) receiving the hit distance for each ray (valid only where out_primitive_UUID != 0xFFFFFFFF).
     * \param[out] out_normal Array (length \p count) receiving the surface normal at the hit (valid only where out_primitive_UUID != 0xFFFFFFFF).
     * \param[out] out_primitive_UUID Array (length \p count) receiving the hit primitive UUID, or 0xFFFFFFFF for a miss.
     * \param[out] stats Optional ray-tracing statistics.
     */
    void castRaysSoA(const helios::vec3 *origins, const helios::vec3 *directions, size_t count, float max_distance, float *out_distance, helios::vec3 *out_normal, uint *out_primitive_UUID, RayTracingStats *stats = nullptr);

    //! Whether each ray of a batch meets any primitive within a distance (an occlusion, or shadow-ray, query)
    /**
     * The same rays, BVH, transparency and \p max_distance as \ref castRaysSoA, but each ray stops at the first primitive it meets
     * rather than searching for the nearest, which makes the query faster where most rays are blocked. A ray is occluded exactly when
     * castRaysSoA() would report a hit for it. On the GPU, which has no early-exit kernel, the nearest hit is found and reduced to yes
     * or no. A run cancelled through \ref setCancelFlag reports the rays not yet traced as unoccluded.
     * \param[in] origins Array of ray origins (length \p count).
     * \param[in] directions Array of ray directions (length \p count; need not be normalized).
     * \param[in] count Number of rays.
     * \param[in] max_distance Maximum ray distance in metres shared by all rays (negative = infinite).
     * \param[out] out_occluded Array (length \p count) receiving 1 for a ray that meets a primitive and 0 for one that does not.
     */
    void castOcclusionRaysSoA(const helios::vec3 *origins, const helios::vec3 *directions, size_t count, float max_distance, uint8_t *out_occluded);

    //! Coherent (packet) variant of \ref castRaysSoA that exploits intra-packet ray coherence.
    /**
     * Identical inputs, outputs, and closest-hit semantics as \ref castRaysSoA, but the \p count rays are processed in
     * contiguous packets of \p packet_size rays (the final packet may be smaller). Rays within a packet are traversed
     * against a single shared BVH stack: each node is fetched and descended once for the whole packet (visited if ANY
     * member ray's own AABB test passes, using that ray's running closest-hit distance), and each leaf primitive is
     * fetched once and tested against every member ray. This amortizes node/primitive memory traffic and traversal
     * control flow across the packet, which is a large win for highly coherent packets such as a LiDAR pulse's
     * sub-rays (shared origin, sub-degree direction cone).
     *
     * Results are bit-for-bit identical to the per-ray path: a node is never skipped for a ray that would have visited
     * it alone, so each ray finds the same closest hit. Intended for the CPU path; callers may pass any packet_size
     * (1 degenerates to the per-ray traversal). Per-ray target filtering is not supported.
     *
     * \param[in] origins Array of ray origins (length \p count), grouped so rays [g*packet_size, (g+1)*packet_size) form packet g.
     * \param[in] directions Array of ray directions (length \p count; need not be pre-normalized).
     * \param[in] count Number of rays.
     * \param[in] packet_size Number of contiguous rays per packet (>=1).
     * \param[in] max_distance Maximum ray distance shared by all rays (negative = infinite).
     * \param[out] out_distance Array (length \p count) receiving per-ray hit distance (valid where out_primitive_UUID != 0xFFFFFFFF).
     * \param[out] out_normal Array (length \p count) receiving per-ray surface normal (valid where out_primitive_UUID != 0xFFFFFFFF).
     * \param[out] out_primitive_UUID Array (length \p count) receiving per-ray hit primitive UUID, or 0xFFFFFFFF for a miss.
     * \param[out] stats Optional ray-tracing statistics.
     */
    void castRaysSoA_packets(const helios::vec3 *origins, const helios::vec3 *directions, size_t count, size_t packet_size, float max_distance, float *out_distance, helios::vec3 *out_normal, uint *out_primitive_UUID,
                             RayTracingStats *stats = nullptr);

    // -------- OPTIMIZATION METHODS --------

    /**
     * \brief BVH optimization modes for performance improvements
     */
    enum class BVHOptimizationMode {
        SOA_UNCOMPRESSED //!< Structure-of-Arrays, full precision
    };

    /**
     * \brief Set BVH optimization mode for performance improvements
     * \param[in] mode Optimization mode (SOA_UNCOMPRESSED)
     */
    void setBVHOptimizationMode(BVHOptimizationMode mode);

    /**
     * \brief Get current BVH optimization mode
     * \return Current optimization mode
     */
    BVHOptimizationMode getBVHOptimizationMode() const;

    /**
     * \brief Cast rays using optimized Structure-of-Arrays BVH layout
     * \param[in] ray_queries Vector of ray parameters
     * \param[out] stats Optional ray-tracing statistics
     * \return Vector of HitResult corresponding to each input ray
     */
    std::vector<HitResult> castRaysOptimized(const std::vector<RayQuery> &ray_queries, RayTracingStats *stats = nullptr);

#ifdef HELIOS_CUDA_AVAILABLE
    /**
     * \brief Cast rays using GPU acceleration with warp-efficient kernels
     * \param[in] ray_queries Vector of ray queries to process; none may carry \ref RayQuery::target_UUIDs
     * \param[out] stats Ray-tracing performance statistics
     * \return Vector of HitResult with optimal GPU performance
     * \note This method is only available when CUDA is enabled during compilation. It throws if GPU acceleration is
     * disabled or if any query has target UUIDs; \ref castRays(const std::vector<RayQuery>&, RayTracingStats*) handles both cases.
     */
    std::vector<HitResult> castRaysGPU(const std::vector<RayQuery> &ray_queries, RayTracingStats &stats);
#endif

    /**
     * \brief Cast ray packets using streaming interface for optimal GPU utilization
     * \param[in] ray_stream Ray stream containing batched ray packets
     * \param[out] stats Optional ray-tracing statistics
     * \return True if all packets processed successfully
     */
    bool processRayStream(RayStream &ray_stream, RayTracingStats *stats = nullptr);

    /**
     * \brief Get memory usage statistics for different BVH layouts
     * \return Structure containing memory usage for each optimization mode
     */
    struct MemoryUsageStats {
        size_t soa_memory_bytes = 0;
        size_t quantized_memory_bytes = 0;
        float quantized_reduction_percent = 0.0f; // Reduction vs SoA
    };
    MemoryUsageStats getBVHMemoryUsage() const;

    /**
     * \brief Perform grid-based ray intersection for voxel operations
     * \param[in] grid_center Center point of the 3D grid
     * \param[in] grid_size Size of the grid in x, y, z dimensions
     * \param[in] grid_divisions Number of divisions in x, y, z dimensions
     * \param[in] ray_queries Vector of rays to intersect with the grid
     * \return 4D vector indexed as [i][j][k][hit_index] containing HitResult objects for each hit in each voxel
     * \note A hit on a face shared by two cells belongs to the upper cell, except on the grid's top face, which belongs to
     * the top cell. Hits outside the grid are not reported.
     */
    std::vector<std::vector<std::vector<std::vector<HitResult>>>> performGridRayIntersection(const helios::vec3 &grid_center, const helios::vec3 &grid_size, const helios::int3 &grid_divisions, const std::vector<RayQuery> &ray_queries);

    /**
     * \brief Calculate ray path lengths through individual voxels for LiDAR processing
     * \param[in] scan_origin Single vec3 LiDAR scanner position
     * \param[in] ray_directions Vector of normalized ray directions (10K-10M rays)
     * \param[in] voxel_centers Vector of voxel center positions (8-1000 voxels)
     * \param[in] voxel_sizes Vector of voxel dimensions (width,height,depth)
     * \return Vector of HitResult vectors, one per voxel, with path_length populated for each ray intersection
     *
     * This method extends performGridRayIntersection to handle individual voxels with specific centers and sizes.
     * Uses ray-AABB intersection with path_length = t_max - max(0, t_min) for each intersection.
     */
    std::vector<std::vector<HitResult>> calculateVoxelPathLengths(const helios::vec3 &scan_origin, const std::vector<helios::vec3> &ray_directions, const std::vector<helios::vec3> &voxel_centers, const std::vector<helios::vec3> &voxel_sizes);

    /**
     * \brief Enhanced ray path length calculations with detailed statistics
     * \param[in] grid_center Center point of the 3D voxel grid
     * \param[in] grid_size Size of the grid in x, y, z dimensions
     * \param[in] grid_divisions Number of divisions in x, y, z dimensions
     * \param[in] ray_origins Vector of ray origin points
     * \param[in] ray_directions Vector of ray direction vectors (should be normalized)
     * \param[out] hit_results Vector of detailed hit results for each ray
     */
    void calculateRayPathLengthsDetailed(const helios::vec3 &grid_center, const helios::vec3 &grid_size, const helios::int3 &grid_divisions, const std::vector<helios::vec3> &ray_origins, const std::vector<helios::vec3> &ray_directions,
                                         std::vector<HitResult> &hit_results);

    // -------- CONE INTERSECTION QUERIES --------

    /**
     * \brief Find the radial direction through a cone toward the largest gap
     * \param[in] apex Cone apex position
     * \param[in] centralAxis Central axis of the cone
     * \param[in] half_angle Half-angle of cone in radians, in (0, pi]
     * \param[in] height Height of cone (0 = infinite); must not be negative
     * \param[in] initialSamples Number of initial uniform samples (default: 256)
     * \return OptimalPathResult containing the optimal direction and collision count
     */
    OptimalPathResult findOptimalConePath(const helios::vec3 &apex, const helios::vec3 &centralAxis, float half_angle, float height = 0.0f, int initialSamples = 256);


    // -------- GRID-BASED INTERSECTION --------

    /**
     * \brief Calculate which primitives fall within a 3D grid
     * \param[in] grid_center Center point of the 3D grid
     * \param[in] grid_size Size of the grid in x, y, z dimensions
     * \param[in] grid_divisions Number of divisions in x, y, z dimensions
     * \param[in] UUIDs Optional vector of specific UUIDs to test (empty = all primitives)
     */
    void calculateGridIntersection(const helios::vec3 &grid_center, const helios::vec3 &grid_size, const helios::int3 &grid_divisions, const std::vector<uint> &UUIDs = {});

    /**
     * \brief Get all grid cells and their contained primitives
     * \return 3D vector indexed as [i][j][k] containing UUIDs in each cell
     */
    std::vector<std::vector<std::vector<std::vector<uint>>>> getGridCells();

    /**
     * \brief Get primitives in a specific grid cell
     * \param[in] i Grid cell index in x-dimension
     * \param[in] j Grid cell index in y-dimension
     * \param[in] k Grid cell index in z-dimension
     * \return Vector of UUIDs in the specified grid cell
     */
    std::vector<uint> getGridIntersections(int i, int j, int k);

    // -------- PRIMITIVE SLICING OPERATIONS --------

    /**
     * \brief Slice a primitive (patch or triangle) into multiple triangles using a planar face
     * \param[in] UUID Primitive UUID to slice
     * \param[in] voxel_face_vertices Vector of ≥3 points defining the slicing plane
     * \param[in] warnings Warning aggregator for collecting non-fatal warnings
     * \return Vector of new triangle UUIDs created by slicing
     * \note The triangles become members of the compound object the primitive belonged to, except a tile, whose members can only be patches: theirs belong to no object.
     */
    std::vector<uint> slicePrimitive(uint UUID, const std::vector<helios::vec3> &voxel_face_vertices, helios::WarningAggregator &warnings);

    /**
     * \brief Slice many primitives (patches or triangles) using one planar face
     *
     * Gives the same triangles as calling \ref slicePrimitive() for each primitive, but updates each compound object once, which is much faster for the primitives of a large mesh. If a primitive cannot be
     * sliced, an error is raised and none of them is changed.
     * \param[in] UUIDs Primitives to slice, without duplicates
     * \param[in] voxel_face_vertices Vector of ≥3 points defining the slicing plane
     * \param[in] warnings Warning aggregator for collecting non-fatal warnings
     * \return UUIDs of the triangles created, and of the primitives the plane does not cut
     */
    std::vector<uint> slicePrimitives(const std::vector<uint> &UUIDs, const std::vector<helios::vec3> &voxel_face_vertices, helios::WarningAggregator &warnings);

    /**
     * \brief Slice primitives along a regular 3D grid
     * \param[in] UUIDs Primitives to slice
     * \param[in] grid_center Center of voxel grid
     * \param[in] grid_size Grid dimensions (x, y, z)
     * \param[in] grid_divisions Grid cells (x, y, z)
     * \return All resulting triangle UUIDs (sliced + unmodified)
     * \note Creates "cell_ID" primitive data (-1 for outside grid)
     * \note Populates internal grid_cells structure
     */
    std::vector<uint> slicePrimitivesUsingGrid(const std::vector<uint> &UUIDs, const helios::vec3 &grid_center, const helios::vec3 &grid_size, const helios::int3 &grid_divisions);

    /**
     * \brief Calculate voxel-primitive intersections using OpenMP parallelization
     * \param[in] UUIDs Optional primitive UUIDs (empty = all primitives)
     * \note Requires actual voxel primitives in Context
     * \note A primitive is inside a voxel when its centroid lies within the voxel's (axis-aligned) box. A centroid on a face
     * shared by two voxels is assigned to only one of them.
     * \note Sets "inside_UUIDs" primitive data (ascending UUIDs) on each voxel that contains a primitive, replacing the
     * result of any earlier call; the data is removed from voxels that contain none.
     * \note Uses OpenMP for CPU parallel execution
     */
    void calculatePrimitiveVoxelIntersection(const std::vector<uint> &UUIDs = {});

    // -------- GEOMETRIC UTILITY FUNCTIONS --------

    /**
     * \brief Compare floats with dual tolerance (absolute + relative)
     * \param[in] a First value
     * \param[in] b Second value
     * \param[in] absTol Absolute tolerance
     * \param[in] relTol Relative tolerance
     * \return True if |a-b| ≤ absTol OR |a-b|/max(|a|,|b|) ≤ relTol
     */
    bool approxSame(float a, float b, float absTol, float relTol) const;

    /**
     * \brief Compare vec3's element-wise with absolute tolerance
     */
    bool approxSame(const helios::vec3 &a, const helios::vec3 &b, float absTol) const;

    /**
     * \brief Interpolate UV texture coordinates to slice point
     * \param[in] p1 First edge vertex position
     * \param[in] uv1 First edge vertex UV
     * \param[in] p2 Second edge vertex position
     * \param[in] uv2 Second edge vertex UV
     * \param[in] ps Slice point position on edge
     * \return Interpolated UV coordinates at slice point
     */
    helios::vec2 interpolate_texture_UV_to_slice_point(const helios::vec3 &p1, const helios::vec2 &uv1, const helios::vec3 &p2, const helios::vec2 &uv2, const helios::vec3 &ps) const;

    /**
     * \brief Make the triangles a planar face cuts a primitive into, leaving the primitive itself in place
     * \param[in] UUID Primitive UUID to cut
     * \param[in] voxel_face_vertices Vector of ≥3 points defining the slicing plane
     * \param[in] warnings Warning aggregator for collecting non-fatal warnings
     * \return UUIDs of the triangles, which belong to no object, or only UUID if the plane does not cut the primitive
     */
    std::vector<uint> cutPrimitive(uint UUID, const std::vector<helios::vec3> &voxel_face_vertices, helios::WarningAggregator &warnings);

    // -------- VOXEL RAY PATH LENGTH CALCULATIONS --------

    /**
     * \brief Calculate ray path lengths and transmission statistics for a voxel grid
     * \param[in] grid_center Center point of the 3D voxel grid
     * \param[in] grid_size Size of the grid in x, y, z dimensions
     * \param[in] grid_divisions Number of divisions in x, y, z dimensions
     * \param[in] ray_origins Vector of ray origin points
     * \param[in] ray_directions Vector of ray direction vectors (should be normalized)
     */
    void calculateVoxelRayPathLengths(const helios::vec3 &grid_center, const helios::vec3 &grid_size, const helios::int3 &grid_divisions, const std::vector<helios::vec3> &ray_origins, const std::vector<helios::vec3> &ray_directions);

    /**
     * \brief Set transmission probability counts for a voxel
     * \param[in] P_denom Number of rays that reached this voxel (denominator)
     * \param[in] P_trans Number of rays that were transmitted through this voxel (numerator)
     * \param[in] ijk Voxel indices (i,j,k)
     */
    void setVoxelTransmissionProbability(int P_denom, int P_trans, const helios::int3 &ijk);

    /**
     * \brief Get transmission probability counts for a voxel
     * \param[in] ijk Voxel indices (i,j,k)
     * \param[out] P_denom Number of rays that reached this voxel
     * \param[out] P_trans Number of rays that were transmitted through this voxel
     */
    void getVoxelTransmissionProbability(const helios::int3 &ijk, int &P_denom, int &P_trans) const;

    /**
     * \brief Set average ray propagation distance for a voxel
     * \param[in] r_bar Average ray propagation distance in meters
     * \param[in] ijk Voxel indices (i,j,k)
     */
    void setVoxelRbar(float r_bar, const helios::int3 &ijk);

    /**
     * \brief Get average ray propagation distance for a voxel
     * \param[in] ijk Voxel indices (i,j,k)
     * \return Average ray propagation distance in meters
     */
    float getVoxelRbar(const helios::int3 &ijk) const;

    /**
     * \brief Get ray classification counts for a voxel (for Beer's law calculations)
     * \param[in] ijk Voxel indices (i,j,k)
     * \param[out] hit_before Number of rays that hit geometry BEFORE entering the voxel
     * \param[out] hit_after Number of rays that hit geometry AFTER entering the voxel
     * \param[out] hit_inside Number of rays that hit geometry INSIDE the voxel
     */
    void getVoxelRayHitCounts(const helios::int3 &ijk, int &hit_before, int &hit_after, int &hit_inside) const;

    /**
     * \brief Get individual ray path lengths for a voxel (for Beer's law calculations)
     * \param[in] ijk Voxel indices (i,j,k)
     * \return Vector of individual path lengths for rays that passed through the voxel
     */
    std::vector<float> getVoxelRayPathLengths(const helios::int3 &ijk) const;

    /**
     * \brief Clear all voxel ray statistics data
     */
    void clearVoxelData();

    // -------- FEATURE 4: COLLISION MINIMIZATION --------

    /**
     * \brief Optimize layout of primitives/objects to minimize collisions
     *
     * \note NOT YET IMPLEMENTED. Calling this function always throws a runtime error rather than returning a
     * misleading collision count. To count collisions for the current (unmodified) layout, use \ref findCollisions().
     *
     * \param[in] UUIDs Vector of primitive/object UUIDs to optimize
     * \param[in] learning_rate Step size for optimization algorithm
     * \param[in] max_iterations Maximum number of optimization iterations
     * \return Final collision count after optimization
     */
    int optimizeLayout(const std::vector<uint> &UUIDs, float learning_rate = 0.01f, int max_iterations = 1000);

    // -------- SPATIAL OPTIMIZATION --------

    /**
     * \brief Find collisions within a specified distance threshold
     * \param[in] query_UUIDs Vector of primitive UUIDs to test for collisions
     * \param[in] target_UUIDs Vector of primitive UUIDs to test against
     * \param[in] max_distance Maximum distance between the centroids of a colliding pair
     * \return Pairs (query, target) whose bounding boxes overlap and whose centroids are at most max_distance apart,
     * ordered by query (in the order given), then by target UUID
     */
    std::vector<std::pair<uint, uint>> findCollisionsWithinDistance(const std::vector<uint> &query_UUIDs, const std::vector<uint> &target_UUIDs, float max_distance);

    /**
     * \brief Set maximum distance for collision detection queries
     * \param[in] distance Maximum distance threshold (meters)
     */
    void setMaxCollisionDistance(float distance);

    /**
     * \brief Get current maximum collision distance
     * \return Current maximum distance threshold
     */
    [[nodiscard]] float getMaxCollisionDistance() const;

    /**
     * \brief Filter geometry by spatial proximity for efficient collision detection
     * \param[in] query_center Center point for spatial filtering
     * \param[in] max_radius Maximum radius for including geometry
     * \param[in] candidate_UUIDs Optional list of candidate UUIDs (empty = all geometry)
     * \return Vector of UUIDs within the specified radius
     */
    std::vector<uint> filterGeometryByDistance(const helios::vec3 &query_center, float max_radius, const std::vector<uint> &candidate_UUIDs = {});

    /**
     * \brief Determine the distance to the nearest primitive in any direction, filtered by direction component
     * \param[in] origin Origin location from which to search
     * \param[in] direction Direction vector used to filter "forward" surfaces (dot product > 0); normalized internally, must be non-zero
     * \param[in] candidate_UUIDs Vector of primitive UUIDs to consider for intersection
     * \param[out] distance Distance to the nearest primitive (only valid if return is true)
     * \param[out] obstacle_direction Direction from origin to nearest obstacle (only valid if return is true)
     * \return True if a primitive is found that is "in front" of the direction vector, false otherwise
     *
     * This method finds the nearest solid surface in any direction from the origin point, but only
     * considers surfaces that are "in front" of the growth direction. A surface is considered "in front"
     * if the vector from origin to the closest point on the surface has a positive dot product with
     * the input direction vector.
     */
    bool findNearestPrimitiveDistance(const helios::vec3 &origin, const helios::vec3 &direction, const std::vector<uint> &candidate_UUIDs, float &distance, helios::vec3 &obstacle_direction);

    /**
     * \brief Find the nearest solid obstacle within a cone using ray casting
     * \param[in] apex Cone apex position
     * \param[in] axis Central axis of the cone (normalized)
     * \param[in] half_angle Half-angle of cone in radians, in (0, pi/2]
     * \param[in] height Maximum detection distance (cone height); must be positive
     * \param[in] candidate_UUIDs Vector of primitive UUIDs to consider as solid obstacles
     * \param[out] distance Distance to nearest obstacle (only valid if return is true)
     * \param[out] obstacle_direction Direction from apex to nearest obstacle (only valid if return is true)
     * \param[in] num_rays Number of rays to cast for detection (default: 64)
     * \return True if a solid obstacle is found within the cone, false otherwise
     *
     * This method casts rays within a cone to find the nearest solid obstacle. Unlike the soft
     * collision avoidance, this uses a smaller cone angle and returns the exact distance to the
     * nearest primitive surface using accurate ray-primitive intersection tests.
     */
    bool findNearestSolidObstacleInCone(const helios::vec3 &apex, const helios::vec3 &axis, float half_angle, float height, const std::vector<uint> &candidate_UUIDs, float &distance, helios::vec3 &obstacle_direction, int num_rays = 64);

    //! Find nearest solid obstacle in cone with tree identification for per-tree BVH optimization
    /**
     * \brief Find the nearest solid obstacle within a cone-shaped detection volume with tree identification
     *
     * This method is optimized for per-tree BVH systems by identifying the querying tree through
     * plant primitive UUIDs, enabling efficient spatial filtering of collision candidates.
     *
     * \param[in] apex Location of the cone apex (plant growth point)
     * \param[in] axis Central axis direction of the cone (growth direction, normalized)
     * \param[in] half_angle Half-angle of the cone in radians, in (0, pi/2]
     * \param[in] height Height of the cone (detection distance); must be positive
     * \param[in] candidate_UUIDs Vector of obstacle primitive UUIDs to check for collisions
     * \param[in] plant_primitives Vector of plant primitive UUIDs to identify the querying tree
     * \param[out] distance Distance to the nearest obstacle surface
     * \param[out] obstacle_direction Direction vector from apex toward the nearest obstacle point
     * \param[in] num_rays Number of rays to cast within the cone for sampling
     * \return True if an obstacle was found within the cone, false otherwise
     */
    bool findNearestSolidObstacleInCone(const helios::vec3 &apex, const helios::vec3 &axis, float half_angle, float height, const std::vector<uint> &candidate_UUIDs, const std::vector<uint> &plant_primitives, float &distance,
                                        helios::vec3 &obstacle_direction, int num_rays = 64);

    // -------- CAPSULE PROXIMITY QUERIES --------

    /**
     * \brief Find the smallest gap between a set of capsules and the primitives in the BVH
     *
     * The gap is measured exactly, between the capsule's surface and the primitive's triangle or patch geometry, unlike \ref findCollisions() and \ref findCollisionsWithinDistance(), which compare bounding
     * boxes or centroids. The search targets are the primitives the BVH was built over (see \ref buildBVH()), as for \ref castRays(). Texture transparency is ignored: a primitive counts as its full
     * polygon.
     *
     * \param[in] capsules Capsules to measure from.
     * \param[in] max_distance Largest gap to search for (meters). Primitives farther than this from every capsule are not found.
     * \param[in] early_exit_distance [optional] Stop as soon as a gap no larger than this is found, returning that gap rather than the smallest. By default the true minimum is returned. Useful for a boolean
     * clearance test, e.g. "is anything within 2 cm".
     * \return The smallest gap found and where it occurs; \ref CapsuleDistanceResult::found is false if no primitive lies within \a max_distance of any capsule.
     * \note Throws an error if a capsule radius or \a max_distance is negative or not finite, or if the BVH holds a primitive that is not a triangle or patch.
     */
    [[nodiscard]] CapsuleDistanceResult findMinimumCapsuleDistance(const std::vector<Capsule> &capsules, float max_distance, float early_exit_distance = -std::numeric_limits<float>::max());

    /**
     * \brief Find every primitive in the BVH whose gap to a capsule's surface is at most a given distance
     *
     * The gap is measured exactly; see \ref findMinimumCapsuleDistance().
     * \param[in] capsule Capsule to measure from.
     * \param[in] distance Largest gap (meters). Zero finds the primitives that touch or overlap the capsule.
     * \return UUIDs of the primitives within \a distance of the capsule, in ascending order.
     * \note Throws an error if the capsule radius or \a distance is negative or not finite, or if the BVH holds a primitive that is not a triangle or patch.
     */
    [[nodiscard]] std::vector<uint> findPrimitivesNearCapsule(const Capsule &capsule, float distance);

    /**
     * \brief Find, for each of several capsules, every primitive in the BVH whose gap to the capsule's surface is at most a given distance
     *
     * As \ref findPrimitivesNearCapsule(), for many capsules at once; the capsules are processed in parallel when OpenMP is available.
     * \param[in] capsules Capsules to measure from.
     * \param[in] distance Largest gap (meters).
     * \return For each capsule, in order, the UUIDs of the primitives within \a distance of it, in ascending order.
     */
    [[nodiscard]] std::vector<std::vector<uint>> findPrimitivesNearCapsules(const std::vector<Capsule> &capsules, float distance);


    // -------- BVH MANAGEMENT --------

    /**
     * \brief Build or rebuild the BVH acceleration structure
     * \param[in] UUIDs Optional vector of specific UUIDs to include (empty = all primitives)
     */
    void buildBVH(const std::vector<uint> &UUIDs = {});

    /**
     * \brief Efficiently update BVH with new geometry (avoids full rebuild when possible)
     * \param[in] UUIDs Vector of UUIDs to include in BVH
     * \param[in] force_rebuild Force complete rebuild even if geometry hasn't changed significantly
     */
    void updateBVH(const std::vector<uint> &UUIDs, bool force_rebuild = false);

    /**
     * \brief Mark specific geometry as static (will be cached for efficiency)
     * \param[in] UUIDs Vector of primitive UUIDs that represent static obstacles
     * \note Has an effect only in hierarchical mode (\ref enableHierarchicalBVH()): the BVH then keeps these primitives in a
     * separately cached subtree that is rebuilt only when they change, while the rest of the geometry is rebuilt as usual.
     * Static primitives are still found by every query.
     */
    void setStaticGeometry(const std::vector<uint> &UUIDs);

    /**
     * \brief Force a complete rebuild of the BVH
     */
    void rebuildBVH();

    /**
     * \brief Disable automatic BVH rebuilds (caller must manually manage rebuilds)
     */
    void disableAutomaticBVHRebuilds();

    /**
     * \brief Enable automatic BVH rebuilds (default behavior)
     */
    void enableAutomaticBVHRebuilds();

    /**
     * \brief Enable hierarchical BVH with separate static and dynamic geometry
     * \note Primitives given to \ref setStaticGeometry() are kept in a subtree that each BVH build reuses unless that
     * geometry changed, so rebuilding after growth only rebuilds the dynamic geometry. Takes effect at the next BVH build.
     */
    void enableHierarchicalBVH();

    /**
     * \brief Disable hierarchical BVH (use single unified BVH)
     */
    void disableHierarchicalBVH();

    /**
     * \brief Build static BVH for obstacles and non-growing geometry
     *
     * Rebuilds the BVH now, with the static subtree rebuilt from the geometry set by setStaticGeometry(). Not normally
     * needed: each BVH build rebuilds the static subtree whenever the static geometry has changed.
     * \note Requires hierarchical mode (\ref enableHierarchicalBVH()).
     */
    void buildStaticBVH();

    /**
     * \brief Enable tree-based BVH isolation for spatially separated trees
     * \param[in] isolation_distance Spatial distance threshold for tree isolation
     *
     * When enabled, creates separate BVHs for each tree object that are spatially
     * separated by at least isolation_distance. This provides linear scaling for
     * scenarios with multiple non-interacting trees.
     */
    void enableTreeBasedBVH(float isolation_distance = 5.0f);

    /**
     * \brief Disable tree-based BVH isolation
     */
    void disableTreeBasedBVH();

    /**
     * \brief Check if tree-based BVH isolation is enabled
     * \return True if tree-based BVH is enabled, false otherwise
     */
    [[nodiscard]] bool isTreeBasedBVHEnabled() const;

    /**
     * \brief Initialize spatial grid for fast static obstacle lookups
     */
    void initializeObstacleSpatialGrid();

    /**
     * \brief Register a tree object for per-tree BVH isolation
     * \param[in] tree_object_id Object ID of the tree
     * \param[in] tree_primitives Primitive UUIDs belonging to this tree
     *
     * Associates primitives with a specific tree for isolated collision detection.
     * Should be called before plant growth begins.
     */
    void registerTree(uint tree_object_id, const std::vector<uint> &tree_primitives);

    /**
     * \brief Set static obstacle geometry for per-tree collision detection
     * \param[in] obstacle_primitives Primitive UUIDs that represent static obstacles
     *
     * These primitives will be included in ALL tree collision detection queries.
     * Should include ground, buildings, and other permanent obstacles.
     */
    void setStaticObstacles(const std::vector<uint> &obstacle_primitives);

    /**
     * \brief Get relevant geometry for tree-based collision detection
     * \param[in] query_position Position of the collision query
     * \param[in] query_primitives Primitives making the query (to identify source tree)
     * \return Vector of primitive UUIDs that should be considered for collision
     *
     * Returns geometry that includes:
     * - Static obstacles (always relevant)
     * - Source tree's own geometry
     * - Nearby trees within interaction distance
     */
    std::vector<uint> getRelevantGeometryForTree(const helios::vec3 &query_position, const std::vector<uint> &query_primitives = {}, float max_distance = 15.0f);

    /**
     * \brief Check if BVH is valid and up-to-date
     * \return True if BVH is valid, false otherwise
     */
    [[nodiscard]] bool isBVHValid() const;

    // -------- GPU ACCELERATION CONTROL --------

    /**
     * \brief Enable GPU acceleration for collision detection
     */
    void enableGPUAcceleration();

    /**
     * \brief Disable GPU acceleration (use CPU-only algorithms)
     */
    void disableGPUAcceleration();

    /**
     * \brief Check if GPU acceleration is enabled
     * \return True if GPU acceleration is enabled
     */
    [[nodiscard]] bool isGPUAccelerationEnabled() const;

    /**
     * \brief Check whether a CUDA-capable GPU is available for acceleration.
     *
     * Returns true only if the plugin was compiled with CUDA support, at least one CUDA
     * device is present at runtime and can run the plugin's kernels and accept a device
     * allocation, and the GPU path is not disabled via the HELIOS_NO_GPU environment
     * variable. The result is cached after the first call.
     *
     * Note: this reports GPU capability. Whether a given calculation actually uses the GPU
     * also depends on batch size and scene complexity (see shouldUseGPU). Use
     * isGPUAccelerationEnabled() to query whether GPU acceleration is currently toggled on.
     *
     * \return True if a usable GPU is available.
     */
    [[nodiscard]] static bool isGPUAvailable();

    // -------- UTILITY METHODS --------

    /**
     * \brief Disable console output messages
     */
    void disableMessages();

    /**
     * \brief Enable console output messages
     */
    void enableMessages();

    /**
     * \brief Register an external cancellation flag polled during ray casting.
     *
     * When the pointed-to int is non-zero, the parallel ray loop in castRaysSoA()
     * skips its remaining work (each thread short-circuits its assigned chunk), so
     * a long synthetic scan can be aborted mid-trace. The flag is owned by the
     * caller, may be written from another thread while this trace runs, and must
     * outlive the trace. It is a single-word
     * 0->1 monotonic flag, read via volatile so the loop re-reads it each tick;
     * pass nullptr to clear. The per-ray read is effectively free.
     */
    void setCancelFlag(volatile int *flag);

    /**
     * \brief Get the number of primitives in the BVH
     * \return Number of primitives
     */
    [[nodiscard]] size_t getPrimitiveCount() const;

    /**
     * \brief Get BVH statistics
     * \param[out] node_count Number of nodes in BVH
     * \param[out] leaf_count Number of leaf nodes in BVH
     * \param[out] max_depth Maximum depth of BVH
     */
    void getBVHStatistics(size_t &node_count, size_t &leaf_count, size_t &max_depth) const;

    /**
     * \brief Test if a ray intersects an oriented rectangular prism (OBB).
     *
     * The prism is described in a local frame whose third axis is locked to world `+z`;
     * the only orientation degree of freedom is a horizontal rotation `rotation_phi` about
     * `+z` from world `+x` to the prism's local `+x` axis. This matches the
     * `CrownEnvelope` representation produced by the simplecanopy plug-in.
     *
     * \param[in] origin Ray origin (world coordinates).
     * \param[in] direction Ray direction (need not be unit; t-values are in `direction`-length units).
     * \param[in] center World-space center of the prism.
     * \param[in] half_extents Half-sizes (a_x, a_y, a_z) along the prism's local axes.
     * \param[in] rotation_phi Rotation about world `+z`, in radians.
     * \param[out] t_min Entry parameter along the ray (in `direction` units).
     * \param[out] t_max Exit parameter along the ray.
     * \return True if the ray intersects the prism.
     */
    [[nodiscard]] bool rayPrismIntersect(const helios::vec3 &origin, const helios::vec3 &direction,
                                         const helios::vec3 &center, const helios::vec3 &half_extents,
                                         float rotation_phi, float &t_min, float &t_max) const;

    /**
     * \brief Test if a ray intersects an oriented ellipsoid.
     *
     * Same local-frame convention as \ref rayPrismIntersect(), with the third axis world `+z`;
     * a single horizontal rotation `rotation_phi` about `+z` aligns the local frame with world.
     * In the local frame the surface is `(x/r_x)^2 + (y/r_y)^2 + (z/r_z)^2 = 1`.
     *
     * \param[in] origin Ray origin (world coordinates).
     * \param[in] direction Ray direction (need not be unit).
     * \param[in] center World-space center of the ellipsoid.
     * \param[in] radii Semi-axes (r_x, r_y, r_z) along the local axes.
     * \param[in] rotation_phi Rotation about world `+z`, in radians.
     * \param[out] t_min Entry parameter along the ray.
     * \param[out] t_max Exit parameter along the ray.
     * \return True if the ray intersects the ellipsoid.
     */
    [[nodiscard]] bool rayEllipsoidIntersect(const helios::vec3 &origin, const helios::vec3 &direction,
                                             const helios::vec3 &center, const helios::vec3 &radii,
                                             float rotation_phi, float &t_min, float &t_max) const;

    /**
     * \brief Self-test routine to verify plugin functionality
     * \return 0 if all tests pass, non-zero otherwise
     */
    static int selfTest(int argc, char **argv);

private:
    //! Test-only accessor for private state
    /**
     * Defined in the plug-in's selfTest.cpp for the self-tests; it is not part of the public API.
     */
    friend class CollisionDetectionTestHelper;

    //! Pointer to the Helios context
    helios::Context *context;

    //! Flag to enable/disable GPU acceleration
    bool gpu_acceleration_enabled;

    //! Flag to enable/disable console messages
    bool printmessages;

    //! External cancellation flag polled during ray casting (nullptr = none).
    //! See setCancelFlag(); owned by the caller, read via volatile in castRaysSoA.
    volatile int *cancel_flag = nullptr;

    //! Set by a CPU BVH traversal whose node stack filled up, which can happen only for a malformed tree. Traversals run
    //! inside OpenMP regions, where an exception cannot propagate, so they set this flag and the caller raises the error
    //! after the region with throwIfTraversalStackOverflowed().
    std::atomic<bool> traversal_stack_overflowed{false};

    // -------- THREAD-SAFE PRIMITIVE CACHE --------

    /**
     * \brief Cached primitive data for thread-safe intersection tests
     */
    struct CachedPrimitive {
        helios::PrimitiveType type;
        std::vector<helios::vec3> vertices;

        //! UUID of the primitive this entry caches. Stored so the dense, BVH-ordered cache
        //! (\ref primitive_cache_dense) can report the hit primitive_UUID without a reverse lookup.
        uint UUID = 0xFFFFFFFFu;

        //! Pointer to the texture transparency mask (row-major [y][x], true=opaque), or nullptr if the
        //! primitive has no texture transparency channel. Owned by the Context's Texture objects.
        const std::vector<std::vector<bool>> *transparency_mask = nullptr;
        //! Texture resolution in pixels (x=width, y=height); only meaningful when transparency_mask != nullptr.
        helios::int2 texture_size = helios::make_int2(0, 0);
        //! Primitive texture (u,v) coordinates; empty means the default 0..1 mapping is used.
        std::vector<helios::vec2> uv;

        CachedPrimitive() : type(helios::PRIMITIVE_TYPE_TRIANGLE) {
        }
        CachedPrimitive(helios::PrimitiveType t, const std::vector<helios::vec3> &v) : type(t), vertices(v) {
        }
    };

    //! Cache of primitive data for thread-safe access (maps primitive_id -> cached data).
    //! Used by the cold/fallback intersection paths; the hot BVH-leaf loop uses
    //! \ref primitive_cache_dense instead to avoid a hash lookup per primitive test.
    std::unordered_map<uint, CachedPrimitive> primitive_cache;

    //! Dense, BVH-leaf-ordered primitive cache aligned 1:1 with \ref primitive_indices: slot i caches
    //! the primitive primitive_indices[i]. The SoA BVH leaves store contiguous [primitive_start,
    //! primitive_start+primitive_count) ranges into this vector, so the hot traversal loop indexes it
    //! directly (no unordered_map lookup). Rebuilt in lockstep with primitive_cache by buildPrimitiveCache().
    std::vector<CachedPrimitive> primitive_cache_dense;

    /**
     * \brief Build primitive cache for thread-safe ray casting
     */
    void buildPrimitiveCache();

    /**
     * \brief Read one primitive's vertices (and texture transparency data) from the Context into \ref primitive_cache
     * \param[in] UUID Primitive to cache; must exist in the Context
     */
    void cachePrimitive(uint UUID);

    /**
     * \brief Build the cache entry for one primitive from the Context, without storing it
     * \param[in] UUID Primitive to read; must exist in the Context
     * \return Cache entry holding the primitive's type, vertices and texture transparency data
     */
    [[nodiscard]] CachedPrimitive makeCachedPrimitive(uint UUID) const;

    /**
     * \brief Rebuild the dense, BVH-leaf-ordered primitive cache (\ref primitive_cache_dense) from the UUID-keyed
     * \ref primitive_cache to match the current \ref primitive_indices ordering.
     *
     * Must be called whenever primitive_indices is (re)ordered. Cheap: copies already-cached entries, no Context reads.
     */
    void rebuildDensePrimitiveCache();

    /**
     * \brief Ensure both the UUID-keyed and dense primitive caches are current before a ray cast.
     *
     * Builds the full cache on first use; otherwise rebuilds only the dense ordering if it is out of sync with
     * primitive_indices (e.g. after a BVH rebuild over an unchanged primitive set).
     */
    void ensurePrimitiveCacheCurrent();

    /**
     * \brief Thread-safe primitive intersection method using cached data
     */
    HitResult intersectPrimitiveThreadSafe(const helios::vec3 &origin, const helios::vec3 &direction, uint primitive_id, float max_distance);

    /**
     * \brief Thread-safe primitive intersection against a dense-cache slot (hot path).
     *
     * Identical geometry/transparency/normal logic to \ref intersectPrimitiveThreadSafe, but takes the
     * already-resolved \ref CachedPrimitive by reference (indexed from \ref primitive_cache_dense) so the
     * per-primitive unordered_map lookup is eliminated from the innermost BVH-leaf loop. The hit
     * primitive_UUID is taken from cached.UUID.
     */
    HitResult intersectCachedPrimitive(const helios::vec3 &origin, const helios::vec3 &direction, const CachedPrimitive &cached, float max_distance) const;

    /**
     * \brief Test whether a hit point lies on an opaque texel of a textured primitive.
     *
     * Mirrors the texture-transparency handling of the OptiX ray tracer: a ray that strikes a
     * transparent texel of a textured primitive should pass through (be treated as a miss) so that
     * geometry behind it can be hit. Returns true when the primitive has no transparency mask, or
     * when the hit lands on a solid (opaque) texel.
     *
     * \param[in] cached Cached primitive data (must contain transparency_mask/texture_size/uv when textured).
     * \param[in] hit_point World-space intersection point on the primitive.
     * \return True if the texel at the hit point is opaque (or the primitive has no transparency mask).
     */
    [[nodiscard]] bool isHitTexelOpaque(const CachedPrimitive &cached, const helios::vec3 &hit_point) const;

    /**
     * \brief Fast triangle intersection test (thread-safe)
     */
    bool triangleIntersect(const helios::vec3 &origin, const helios::vec3 &direction, const helios::vec3 &v0, const helios::vec3 &v1, const helios::vec3 &v2, float &distance) const;

    bool patchIntersect(const helios::vec3 &origin, const helios::vec3 &direction, const helios::vec3 &v0, const helios::vec3 &v1, const helios::vec3 &v2, const helios::vec3 &v3, float &distance) const;

    // -------- BVH DATA STRUCTURES --------

    /**
     * \brief Original BVH node structure for CPU storage (legacy support)
     */
    struct BVHNode {
        helios::vec3 aabb_min; //!< Minimum corner of axis-aligned bounding box
        helios::vec3 aabb_max; //!< Maximum corner of axis-aligned bounding box
        uint left_child; //!< Index of left child node (0xFFFFFFFF if leaf)
        uint right_child; //!< Index of right child node (0xFFFFFFFF if leaf)
        uint primitive_start; //!< Starting index in primitive_indices array
        uint primitive_count; //!< Number of primitives in this node (0 for internal nodes)
        bool is_leaf; //!< True if this is a leaf node

        BVHNode() : aabb_min(0, 0, 0), aabb_max(0, 0, 0), left_child(0xFFFFFFFF), right_child(0xFFFFFFFF), primitive_start(0), primitive_count(0), is_leaf(false) {
        }
    };

    /**
     * \brief Structure-of-Arrays (SoA) BVH layout for optimized memory access
     * Improves cache efficiency and enables vectorization
     */
    struct BVHNodesSoA {
        // Hot data: frequently accessed during traversal (cache-friendly grouping)
        std::vector<helios::vec3> aabb_mins; //!< All AABB minimum corners (contiguous)
        std::vector<helios::vec3> aabb_maxs; //!< All AABB maximum corners (contiguous)
        std::vector<uint32_t> left_children; //!< All left child indices (contiguous)
        std::vector<uint32_t> right_children; //!< All right child indices (contiguous)

        // Cold data: accessed less frequently (separate for better cache utilization)
        std::vector<uint32_t> primitive_starts; //!< Starting indices in primitive array
        std::vector<uint32_t> primitive_counts; //!< Number of primitives per leaf node
        std::vector<uint8_t> is_leaf_flags; //!< Leaf node flags (packed to single bytes)

        //! One node in 32 bytes, so that the per-ray traversal fetches a node in a single memory access
        struct CompactNode {
            float aabb_min[3];
            //! Left child of an internal node, or the first primitive slot of a leaf
            uint32_t first;
            float aabb_max[3];
            //! Right child of an internal node (INVALID_CHILD for none), or the primitive count of a leaf with LEAF_BIT set
            uint32_t second;
        };
        //! Bit of CompactNode::second marking a leaf
        static constexpr uint32_t LEAF_BIT = 0x80000000u;
        //! CompactNode::second of an internal node without a valid right child; not below node_count, so it fails the bounds check
        static constexpr uint32_t INVALID_CHILD = 0x7FFFFFFFu;
        //! The same nodes as the arrays above, one CompactNode each
        std::vector<CompactNode> compact_nodes;

        // Metadata
        size_t node_count = 0; //!< Total number of nodes

        BVHNodesSoA() = default;

        /**
         * \brief Initialize SoA structure with specified capacity
         */
        void reserve(size_t capacity) {
            aabb_mins.reserve(capacity);
            aabb_maxs.reserve(capacity);
            left_children.reserve(capacity);
            right_children.reserve(capacity);
            primitive_starts.reserve(capacity);
            primitive_counts.reserve(capacity);
            is_leaf_flags.reserve(capacity);
            compact_nodes.reserve(capacity);
        }

        /**
         * \brief Clear all data
         */
        void clear() {
            aabb_mins.clear();
            aabb_maxs.clear();
            left_children.clear();
            right_children.clear();
            primitive_starts.clear();
            primitive_counts.clear();
            is_leaf_flags.clear();
            compact_nodes.clear();
            node_count = 0;
        }

        /**
         * \brief Get memory usage in bytes
         */
        [[nodiscard]] size_t getMemoryUsage() const {
            return (aabb_mins.size() + aabb_maxs.size()) * sizeof(helios::vec3) + (left_children.size() + right_children.size() + primitive_starts.size() + primitive_counts.size()) * sizeof(uint32_t) + is_leaf_flags.size() * sizeof(uint8_t);
        }
    };


    //! Vector of BVH nodes (linearized tree structure) - LEGACY
    std::vector<BVHNode> bvh_nodes;

    //! Index tracking for pre-allocated BVH node array
    size_t next_available_node_index;

    //! Structure-of-Arrays BVH layout
    BVHNodesSoA bvh_nodes_soa;

    //! Current optimization mode
    BVHOptimizationMode bvh_optimization_mode = BVHOptimizationMode::SOA_UNCOMPRESSED;

    //! Primitive indices sorted by BVH construction
    std::vector<uint> primitive_indices;

    //! Cached primitive bounding boxes (optimization for BVH construction)
    std::unordered_map<uint, std::pair<helios::vec3, helios::vec3>> primitive_aabbs_cache;

    //! Fingerprint of the transformation matrix of each BVH primitive as it was when its bounding box was last computed.
    //! Every Helios primitive's world-space geometry is a function of its transformation matrix alone, so a changed
    //! fingerprint tells whether a primitive has been moved, rotated or scaled in place since the last build. Context
    //! dirty flags cannot answer that: they are sticky until the user clears them, and are also set for non-geometric
    //! edits such as primitive data or color. A 64-bit hash is kept rather than the 16-element matrix because this record
    //! exists for every BVH primitive (see primitiveTransformChanged()). Used by \ref ensureBVHCurrent() to trigger a
    //! rebuild and by \ref buildBVH() to refresh the bounding box and evict the stale \ref primitive_cache entry.
    std::unordered_map<uint, uint64_t> primitive_transform_fingerprints;

    /**
     * \brief Check whether a primitive's geometry has changed since its transformation matrix was last recorded
     * \param[in] UUID Primitive to check
     * \param[out] current_fingerprint Fingerprint of the primitive's current transformation matrix (always filled in)
     * \return True if the primitive has no recorded fingerprint, or its current fingerprint differs from the record
     */
    [[nodiscard]] bool primitiveTransformChanged(uint UUID, uint64_t &current_fingerprint) const;

    //! OPTIMIZATION: Cache validity tracking to avoid rebuilding unchanged primitive AABBs
    std::unordered_set<uint> dirty_primitive_cache;

    //! Grid intersection results [i][j][k] = vector of UUIDs
    std::vector<std::vector<std::vector<std::vector<uint>>>> grid_cells;

    //! Grid parameters
    helios::vec3 grid_center;
    helios::vec3 grid_size;
    helios::int3 grid_divisions;

    // -------- VOXEL RAY STATISTICS DATA --------

    //! Voxel ray count statistics [i][j][k] = number of rays reaching voxel (P_denom)
    std::vector<std::vector<std::vector<int>>> voxel_ray_counts;

    //! Voxel transmission count statistics [i][j][k] = number of rays transmitted (P_trans)
    std::vector<std::vector<std::vector<int>>> voxel_transmitted;

    //! Voxel cumulative ray path lengths [i][j][k] = sum of path lengths for r_bar calculation
    std::vector<std::vector<std::vector<float>>> voxel_path_lengths;

    //! Voxel ray classification counts [i][j][k] = rays hit before entering voxel
    std::vector<std::vector<std::vector<int>>> voxel_hit_before;

    //! Voxel ray classification counts [i][j][k] = rays hit after entering voxel
    std::vector<std::vector<std::vector<int>>> voxel_hit_after;

    //! Voxel ray classification counts [i][j][k] = rays hit inside voxel
    std::vector<std::vector<std::vector<int>>> voxel_hit_inside;

    //! Individual ray path lengths [i][j][k] = vector of individual path lengths
    std::vector<std::vector<std::vector<std::vector<float>>>> voxel_individual_path_lengths;

    // -------- OPTIMIZED FLAT ARRAY DATA (Structure-of-Arrays) --------

    //! Flat array storage for voxel statistics (cache-friendly layout)
    std::vector<int> voxel_ray_counts_flat;
    std::vector<int> voxel_transmitted_flat;
    std::vector<float> voxel_path_lengths_flat;
    std::vector<int> voxel_hit_before_flat;
    std::vector<int> voxel_hit_after_flat;
    std::vector<int> voxel_hit_inside_flat;

    //! Individual path lengths stored as flat arrays with offset indexing
    std::vector<float> voxel_individual_path_lengths_flat;
    std::vector<size_t> voxel_individual_path_offsets; // Start offset for each voxel
    std::vector<size_t> voxel_individual_path_counts; // Count for each voxel

    //! Flag to use optimized flat arrays instead of nested vectors
    bool use_flat_arrays;

    //! Flag to track if voxel data structures are initialized
    bool voxel_data_initialized;

    //! Current voxel grid parameters (for validation)
    helios::vec3 voxel_grid_center;
    helios::vec3 voxel_grid_size;
    helios::int3 voxel_grid_divisions;

    // -------- SPATIAL OPTIMIZATION DATA --------

    //! Maximum distance for collision detection queries (meters)
    float max_collision_distance;

    // -------- GPU MEMORY POINTERS --------

    //! GPU memory for BVH nodes
    void *d_bvh_nodes;

    //! GPU memory for primitive indices
    uint *d_primitive_indices;

    //! GPU memory for primitive bounding-box minimum/maximum corners in BVH order (float3 each; void* keeps CUDA types out of
    //! this header). Resident for the box queries of findCollisions().
    void *d_primitive_aabb_min;
    void *d_primitive_aabb_max;

    //! GPU memory for per-primitive type codes (resident scene geometry, uploaded once per BVH build)
    int *d_primitive_types;

    //! GPU memory for packed primitive vertices (4 float3 per primitive; stored as void* to keep CUDA types out of this header)
    void *d_primitive_vertices;

    //! GPU memory for per-primitive vertex offsets into d_primitive_vertices
    uint *d_vertex_offsets;

    //! GPU texture-transparency buffers (resident scene geometry, uploaded alongside the geometry SoA). Mirror the layout
    //! used by the radiation plugin so the kernel can reject ray hits that land on a transparent texel, matching the CPU
    //! isHitTexelOpaque() path. All null / zero-count when no primitive in the scene has a transparency channel.
    //! Flattened mask bytes for every distinct mask, contiguous (1=opaque, 0=transparent), row 0 = top of image
    void *d_mask_data;
    //! Per-mask start index into d_mask_data
    uint *d_mask_offsets;
    //! Per-mask width/height (2 ints per mask: [k*2]=width, [k*2+1]=height)
    int *d_mask_sizes;
    //! Per-primitive mask index (-1 = no transparency mask)
    int *d_mask_IDs;
    //! Per-primitive UV coordinates, 4 vec2 per primitive (pos*4 + vertex); stored as void* to keep CUDA types out of the header
    void *d_uv_data;
    //! Per-primitive UV flag (-1 = use parametric UV, >=0 = custom UV present)
    int *d_uv_IDs;
    //! True when any primitive in the resident scene has a transparency mask (else the mask buffers are skipped)
    bool d_gpu_has_masks;

    //! Cached descriptors of the resident GPU geometry (valid only while gpu_memory_allocated)
    int d_gpu_node_count;
    int d_gpu_primitive_count;
    int d_gpu_total_vertex_count;

    //! GPU memory allocated flag
    bool gpu_memory_allocated;

    //! Incremented whenever the host BVH (bvh_nodes/primitive_indices) changes
    uint64_t bvh_generation;

    //! Value of bvh_generation when the BVH now resident on the GPU was uploaded
    uint64_t gpu_resident_bvh_generation;

    //! Context geometry revision at which the resident scene was last checked for deleted primitives (max = not checked)
    uint64_t gpu_deletion_check_revision;

    //! Internal tracking of processed UUIDs to avoid redundant BVH rebuilds
    std::set<uint> last_processed_uuids;

    //! Internal tracking of deleted UUIDs that we've already handled
    std::set<uint> last_processed_deleted_uuids;

    //! Context primitive count when the BVH was last built, to detect geometry added or deleted while the Context's
    //! dirty and deleted lists were cleared by Context::markGeometryClean()
    size_t context_primitive_count_at_build;

    //! Context geometry revision and primitive count when ensureBVHCurrent() last checked for changes; if both are
    //! unchanged it returns without scanning the dirty list
    uint64_t geometry_revision_at_last_check;
    size_t primitive_count_at_last_check;

    //! Cache for static geometry (obstacles, fixed structures)
    std::set<uint> static_geometry_cache;

    //! Last built BVH geometry set (for cache validation)
    std::set<uint> last_bvh_geometry;

    //! True when the BVH was built over a caller-specified subset of the Context geometry rather than over all
    //! primitives. An automatic rebuild triggered by \ref ensureBVHCurrent() must then keep honoring that
    //! restriction; rebuilding over all geometry would silently resurrect primitives the caller explicitly
    //! excluded. Set by buildBVH() according to whether an explicit UUID list was supplied.
    bool bvh_geometry_restricted = false;

    //! Primitives that existed in the Context but were deliberately left out of the last restricted buildBVH() call.
    //! An automatic rebuild keeps excluding exactly these, while still absorbing primitives added to the Context
    //! afterwards (which the caller never had the chance to exclude). Empty when the BVH is unrestricted.
    std::set<uint> bvh_excluded_geometry;

    //! True when the current restriction was imposed by a query (the target-taking \ref findCollisions() overload
    //! narrows the BVH to its targets as an optimization) rather than by an explicit \ref buildBVH() call with a UUID
    //! list. A query-scoped restriction is an implementation detail of that one call: the next query that needs all
    //! geometry must widen the BVH again, whereas an explicit restriction is a caller decision that \ref
    //! ensureBVHCurrent() preserves. Cleared by buildBVH(), set by the restricting query after it narrows the BVH.
    bool bvh_restriction_query_scoped = false;

    //! True when the query-scoped restriction replaced an explicit \ref buildBVH() restriction, whose exclusions are then
    //! held in \ref explicit_excluded_geometry_before_query. Widening restores that restriction instead of rebuilding over
    //! all geometry, so a targeted query cannot silently discard a subset the caller chose. Set by the restricting query.
    bool query_scope_restores_explicit_restriction = false;

    //! Exclusions of the explicit restriction that a target-restricted \ref findCollisions() replaced when it narrowed the
    //! BVH to its targets. Only meaningful while \ref bvh_restriction_query_scoped and
    //! \ref query_scope_restores_explicit_restriction are both true.
    std::set<uint> explicit_excluded_geometry_before_query;

    /**
     * \brief Rebuild the BVH over all Context geometry except the given primitives, keeping it recorded as a restriction
     *
     * Primitives added to the Context after the exclusions were recorded are included. If every remaining primitive is
     * excluded, the BVH is cleared and the exclusions are kept.
     * \param[in] excluded_geometry Primitives to keep out of the BVH
     */
    void rebuildBVHExcluding(const std::set<uint> &excluded_geometry);

    /**
     * \brief Empty the BVH and its caches (including the GPU copy) and record the current Context state as processed
     * \note Does not change the restriction state (bvh_geometry_restricted, bvh_excluded_geometry); callers set it.
     */
    void clearBVH();

    //! Flag to track if BVH needs rebuilding
    bool bvh_dirty;

    //! Flag to track if SoA structures need rebuilding
    bool soa_dirty;

    //! Flag to control automatic BVH rebuilds (default: true)
    bool automatic_bvh_rebuilds;

    //! Flag to skip BVH currency checks during batch operations (performance optimization)
    mutable bool batch_mode_skip_bvh_check;

    // -------- HIERARCHICAL BVH DATA STRUCTURES --------

    //! Flag to enable hierarchical BVH (separate static/dynamic BVHs)
    bool hierarchical_bvh_enabled;

    //! Static BVH nodes (persistent obstacles like ground, buildings)
    std::vector<BVHNode> static_bvh_nodes;

    //! Static BVH primitives
    std::vector<uint> static_bvh_primitives;

    //! Flag indicating if static BVH is built and valid
    bool static_bvh_valid;

    //! Last geometry set used for static BVH
    std::set<uint> last_static_bvh_geometry;

    /**
     * \brief Build a standalone BVH over the given primitives (root at index 0)
     * \param[in] UUIDs Primitives to build over; their bounding boxes must be in primitive_aabbs_cache
     * \param[out] nodes BVH nodes, with child indices relative to this array
     * \param[out] primitives Primitive UUIDs in the order the leaves reference
     * \note Uses the member BVH arrays as scratch space; only called from buildBVH(), which overwrites them afterwards.
     */
    void buildBVHSubtree(const std::vector<uint> &UUIDs, std::vector<BVHNode> &nodes, std::vector<uint> &primitives);

    /**
     * \brief Assemble the hierarchical BVH: the cached static subtree and a freshly built dynamic subtree under one root
     * \param[in] static_primitives Primitives of this build that were given to setStaticGeometry()
     * \param[in] dynamic_primitives All other primitives of this build
     * \param[in] static_geometry_changed Whether any static primitive's bounding box changed since the static subtree was built
     */
    void assembleHierarchicalBVH(const std::vector<uint> &static_primitives, const std::vector<uint> &dynamic_primitives, bool static_geometry_changed);

    // -------- TREE-BASED BVH DATA STRUCTURES --------

    // Forward declaration
    struct TreeBVH;

    //! Flag to enable per-tree BVH isolation for better scaling
    bool tree_based_bvh_enabled;

    //! Spatial distance threshold for tree isolation (objects closer than this interact)
    float tree_isolation_distance;

    //! Cache of object-to-tree mappings for efficient lookup
    std::unordered_map<uint, uint> object_to_tree_map;

    //! Static obstacle primitives (always included in collision detection)
    std::vector<uint> static_obstacle_primitives;

    //! Spatial hash grid for fast static obstacle lookups to avoid O(N) distance checks
    struct ObstacleSpatialGrid {
        float cell_size;
        std::unordered_map<int64_t, std::vector<uint>> grid_cells;

        [[nodiscard]] int64_t getGridKey(float x, float y) const {
            auto grid_x = static_cast<int32_t>(std::floor(x / cell_size));
            auto grid_y = static_cast<int32_t>(std::floor(y / cell_size));
            return (static_cast<int64_t>(grid_x) << 32) | static_cast<uint32_t>(grid_y);
        }

        [[nodiscard]] std::vector<uint> getRelevantObstacles(const helios::vec3 &position, float radius) const;
    };

    mutable ObstacleSpatialGrid obstacle_spatial_grid;
    bool obstacle_spatial_grid_initialized;

    // -------- GAP DETECTION DATA STRUCTURES --------

    /**
     * \brief Structure representing a ray sample for gap detection
     */
    struct RaySample {
        helios::vec3 direction; //!< Normalized ray direction
        float distance; //!< Distance to first collision (-1 if no collision)
        bool is_free; //!< True if ray is unobstructed within cone height
    };

    /**
     * \brief Structure representing a detected gap (free space region)
     */
    struct Gap {
        helios::vec3 center_direction; //!< Direction toward gap center
        float angular_size; //!< Angular size in steradians
        float angular_distance; //!< Angular distance from cone centerline
        float score; //!< Fish-eye metric score
        std::vector<int> sample_indices; //!< Indices of ray samples in this gap
    };

    /**
     * \brief Spatial hash grid for efficient gap detection
     */
    struct SpatialHashGrid {
        struct Cell {
            std::vector<size_t> sample_indices; //!< Indices of samples in this cell
        };

        std::vector<std::vector<Cell>> grid; //!< 2D grid for spherical coordinates
        int theta_resolution; //!< Number of theta divisions
        int phi_resolution; //!< Number of phi divisions
        float theta_step; //!< Angular step size in theta
        float phi_step; //!< Angular step size in phi

        explicit SpatialHashGrid(int theta_res = 32, int phi_res = 16) : theta_resolution(theta_res), phi_resolution(phi_res) {
            grid.resize(theta_resolution);
            for (auto &row: grid) {
                row.resize(phi_resolution);
            }
            theta_step = M_PI / theta_resolution;
            phi_step = 2.0f * M_PI / phi_resolution;
        }

        void clear() {
            for (auto &row: grid) {
                for (auto &cell: row) {
                    cell.sample_indices.clear();
                }
            }
        }

        [[nodiscard]] std::pair<int, int> getGridIndex(const helios::vec3 &direction) const {
            // Convert direction to spherical coordinates
            float theta = acosf(std::max(-1.0f, std::min(1.0f, direction.z)));
            float phi = atan2f(direction.y, direction.x);
            if (phi < 0)
                phi += 2.0f * M_PI;

            int theta_idx = std::min((int) (theta / theta_step), theta_resolution - 1);
            int phi_idx = std::min((int) (phi / phi_step), phi_resolution - 1);

            return {theta_idx, phi_idx};
        }

        void addSample(size_t sample_idx, const helios::vec3 &direction) {
            auto [theta_idx, phi_idx] = getGridIndex(direction);
            grid[theta_idx][phi_idx].sample_indices.push_back(sample_idx);
        }

        [[nodiscard]] std::vector<size_t> getNearbyIndices(const helios::vec3 &direction, int radius = 1) const {
            auto [center_theta, center_phi] = getGridIndex(direction);
            std::vector<size_t> nearby_indices;

            for (int dt = -radius; dt <= radius; dt++) {
                for (int dp = -radius; dp <= radius; dp++) {
                    int theta_idx = center_theta + dt;
                    int phi_idx = (center_phi + dp + phi_resolution) % phi_resolution;

                    if (theta_idx >= 0 && theta_idx < theta_resolution) {
                        const auto &cell = grid[theta_idx][phi_idx];
                        nearby_indices.insert(nearby_indices.end(), cell.sample_indices.begin(), cell.sample_indices.end());
                    }
                }
            }

            return nearby_indices;
        }
    };

    /**
     * \brief Tree-based BVH structure for spatial isolation
     */
    struct TreeBVH {
        uint tree_object_id; //!< Object ID of the tree
        helios::vec3 tree_center; //!< Spatial center of the tree
        float tree_radius; //!< Spatial radius of the tree
        std::vector<BVHNode> nodes; //!< BVH nodes for this tree
        std::vector<uint> primitive_indices; //!< Primitive indices for this tree
        BVHNodesSoA soa_structure; //!< Optimized SoA structure for this tree
        bool soa_dirty; //!< Whether SoA structure needs rebuilding

        TreeBVH() : tree_object_id(0), tree_center(0, 0, 0), tree_radius(0), soa_dirty(true) {
        }

        void clear() {
            nodes.clear();
            primitive_indices.clear();
            soa_structure = BVHNodesSoA();
            soa_dirty = true;
        }
    };

    //! Map from tree object ID to tree-specific BVH
    std::unordered_map<uint, TreeBVH> tree_bvh_map;

    // -------- PRIVATE HELPER METHODS --------

    /**
     * \brief Ensure BVH is current by rebuilding if geometry has changed
     *
     * This method automatically checks if the Context geometry is dirty
     * and rebuilds the BVH as needed. It replaces manual BVH management.
     * A rebuild is triggered by primitives added to or deleted from the Context since the last build, and by
     * primitives already in the BVH that were translated, rotated or scaled in place (detected by comparing each
     * dirty primitive's transformation matrix against \ref primitive_transform_fingerprints).
     */
    void ensureBVHCurrent();

    /**
     * \brief Calculate axis-aligned bounding box for a set of primitives
     * \param[in] primitives Vector of primitive UUIDs
     * \param[out] aabb_min Minimum corner of bounding box
     * \param[out] aabb_max Maximum corner of bounding box
     */
    void calculateAABB(const std::vector<uint> &primitives, helios::vec3 &aabb_min, helios::vec3 &aabb_max) const;

    /**
     * \brief Recursively builds the BVH (Bounding Volume Hierarchy) for the given primitives.
     *
     * This function initializes and processes BVH nodes for efficient collision detection
     * or spatial queries, using recursive subdivision based on a surface area heuristic.
     *
     * \param[in] node_index Index of the current BVH node being processed
     * \param[in] primitive_start Starting index of the primitives for the current node
     * \param[in] primitive_count Number of primitives to consider for the current node
     * \param[in] depth Current depth of the recursion
     */
    void buildBVHRecursive(uint node_index, size_t primitive_start, size_t primitive_count, int depth);

    /**
     * \brief Traverse BVH on CPU to find intersecting primitives
     * \param[in] query_aabb_min Minimum corner of query bounding box
     * \param[in] query_aabb_max Maximum corner of query bounding box
     * \return Vector of intersecting primitive UUIDs
     */
    std::vector<uint> traverseBVH_CPU(const helios::vec3 &query_aabb_min, const helios::vec3 &query_aabb_max);

    /**
     * \brief Check the arguments of a capsule query and bring the BVH and its primitive cache up to date
     * \param[in] capsules Capsules of the query
     * \param[in] distance Search distance of the query
     * \param[in] caller Name of the public method, for error messages
     */
    void prepareCapsuleQuery(const std::vector<Capsule> &capsules, float distance, const char *caller);

    /**
     * \brief Collect, in ascending order, the BVH primitives within a gap of \a distance of a capsule. Requires prepareCapsuleQuery() first; reads only, so it may run in parallel.
     * \param[in] capsule Capsule to measure from
     * \param[in] distance Largest gap
     * \param[out] found_unsupported_primitive Set to true if a primitive near the capsule is neither a triangle nor a patch (left unchanged otherwise)
     * \return UUIDs of the primitives found
     */
    [[nodiscard]] std::vector<uint> collectPrimitivesNearCapsule(const Capsule &capsule, float distance, bool &found_unsupported_primitive) const;

#ifdef HELIOS_CUDA_AVAILABLE
    /**
     * \brief Traverse the resident BVH on the GPU for a batch of query boxes, in one count launch and one fill launch
     * \param[in] query_aabb_min Minimum corners of the query boxes, xyz per query
     * \param[in] query_aabb_max Maximum corners of the query boxes, xyz per query
     * \param[out] hit_offsets Start of each query's hits in \p hits; holds one entry per query plus a final entry equal to hits.size()
     * \param[out] hits UUIDs of the primitives whose bounding boxes overlap each query box, grouped by query
     * \note This method is only available when CUDA is enabled during compilation
     */
    void traverseBVH_GPU(const std::vector<float> &query_aabb_min, const std::vector<float> &query_aabb_max, std::vector<size_t> &hit_offsets, std::vector<uint> &hits);
#endif

    /**
     * \brief Find the primitives in the current BVH whose bounding boxes overlap those of the query primitives
     * \param[in] query_UUIDs UUIDs of existing query primitives
     * \return Sorted, de-duplicated UUIDs of the overlapping primitives; a query primitive is never reported against itself
     */
    std::vector<uint> findOverlappingPrimitives(const std::vector<uint> &query_UUIDs);

    /**
     * \brief Test if two AABBs intersect
     * \param[in] min1 Minimum corner of first AABB
     * \param[in] max1 Maximum corner of first AABB
     * \param[in] min2 Minimum corner of second AABB
     * \param[in] max2 Maximum corner of second AABB
     * \return True if AABBs intersect
     */
    bool aabbIntersect(const helios::vec3 &min1, const helios::vec3 &max1, const helios::vec3 &min2, const helios::vec3 &max2);

    /**
     * \brief Test if a ray intersects an AABB
     * \param[in] origin Ray origin point
     * \param[in] direction Ray direction vector (normalized)
     * \param[in] aabb_min Minimum corner of AABB
     * \param[in] aabb_max Maximum corner of AABB
     * \param[out] t_min Near intersection parameter (if intersects)
     * \param[out] t_max Far intersection parameter (if intersects)
     * \return True if ray intersects AABB
     */
    bool rayAABBIntersect(const helios::vec3 &origin, const helios::vec3 &direction, const helios::vec3 &aabb_min, const helios::vec3 &aabb_max, float &t_min, float &t_max) const;

    /**
     * \brief Test if a cone intersects an AABB
     * \param[in] cone Cone to test
     * \param[in] aabb_min Minimum corner of AABB
     * \param[in] aabb_max Maximum corner of AABB
     * \return True if cone and AABB intersect
     */
    bool coneAABBIntersect(const Cone &cone, const helios::vec3 &aabb_min, const helios::vec3 &aabb_max);

    /**
     * \brief Fast cone-AABB intersection test optimized for high-throughput filtering
     * \param[in] cone Cone to test
     * \param[in] aabb_min Minimum corner of AABB
     * \param[in] aabb_max Maximum corner of AABB
     * \return True if cone and AABB intersect
     * \note This version uses aggressive early rejection for 99%+ geometry elimination
     */
    bool coneAABBIntersectFast(const Cone &cone, const helios::vec3 &aabb_min, const helios::vec3 &aabb_max);

    /**
     * \brief Test if a cone intersects an AABB
     * \param[in] cone_origin Origin point of the cone
     * \param[in] cone_direction Direction vector of the cone (normalized)
     * \param[in] cone_angle Half-angle of the cone in radians
     * \param[in] max_distance Maximum distance to test
     * \param[in] aabb_min Minimum corner of AABB
     * \param[in] aabb_max Maximum corner of AABB
     * \return True if cone intersects AABB
     */
    bool coneAABBIntersect(const helios::vec3 &cone_origin, const helios::vec3 &cone_direction, float cone_angle, float max_distance, const helios::vec3 &aabb_min, const helios::vec3 &aabb_max);


    /**
     * \brief Generate uniform sample directions within a cone
     *
     * The directions are laid out on a deterministic equal-area spiral over the spherical cap subtended by the cone, so the same cone always yields the same
     * set of directions and cone queries are reproducible from one run to the next.
     *
     * \param[in] apex Cone apex position
     * \param[in] central_axis Central axis direction (normalized)
     * \param[in] half_angle Half-angle of cone in radians
     * \param[in] num_samples Number of directions to generate
     * \return Vector of normalized direction vectors
     */
    std::vector<helios::vec3> sampleDirectionsInCone(const helios::vec3 &apex, const helios::vec3 &central_axis, float half_angle, int num_samples);

    // -------- GAP DETECTION HELPER METHODS --------

    /**
     * \brief Detect gaps (free space regions) within a cone using dense ray sampling
     * \param[in] apex Cone apex position
     * \param[in] central_axis Central axis direction (normalized)
     * \param[in] half_angle Half-angle of cone in radians
     * \param[in] height Maximum distance to sample (0 = infinite)
     * \param[in] num_samples Number of ray samples to generate
     * \return Vector of detected gaps
     */
    std::vector<Gap> detectGapsInCone(const helios::vec3 &apex, const helios::vec3 &central_axis, float half_angle, float height, int num_samples);


    /**
     * \brief Get candidate primitives within cone region using BVH culling
     * \param[in] apex Cone apex position
     * \param[in] central_axis Central axis direction (normalized)
     * \param[in] half_angle Half-angle of cone in radians
     * \param[in] height Maximum distance to sample
     * \return Vector of primitive UUIDs that could intersect the cone
     */
    std::vector<uint> getCandidatePrimitivesInCone(const helios::vec3 &apex, const helios::vec3 &central_axis, float half_angle, float height);

    /**
     * \brief Get candidate primitives using spatial grid optimization
     * \param[in] cone Cone object for filtering
     * \param[in] apex Cone apex position
     * \param[in] central_axis Central axis direction (normalized)
     * \param[in] half_angle Half-angle of cone in radians
     * \param[in] height Maximum distance to sample
     * \return Vector of primitive UUIDs that could intersect the cone
     */
    std::vector<uint> getCandidatesUsingSpatialGrid(const Cone &cone, const helios::vec3 &apex, const helios::vec3 &central_axis, float half_angle, float height);

    /**
     * \brief Calculate angular size (solid angle) of a gap in steradians
     * \param[in] gap_samples Vector of ray samples that form the gap
     * \param[in] central_axis Central axis for reference
     * \return Angular size in steradians
     */
    float calculateGapAngularSize(const std::vector<RaySample> &gap_samples, const helios::vec3 &central_axis);

    /**
     * \brief Score gaps using fish-eye metric (gap size vs angular distance)
     * \param[in,out] gaps Vector of gaps to score
     * \param[in] central_axis Central axis for angular distance calculation
     */
    void scoreGapsByFishEyeMetric(std::vector<Gap> &gaps, const helios::vec3 &central_axis);

    /**
     * \brief Find optimal direction toward the highest-scoring gap
     * \param[in] gaps Vector of detected and scored gaps
     * \param[in] central_axis Fallback direction if no gaps found
     * \return Direction toward optimal gap center
     */
    helios::vec3 findOptimalGapDirection(const std::vector<Gap> &gaps, const helios::vec3 &central_axis);

    // -------- VOXEL RAY PATH LENGTH HELPER METHODS --------

    /**
     * \brief Initialize voxel data structures for given grid parameters
     * \param[in] grid_center Center of voxel grid
     * \param[in] grid_size Size of voxel grid
     * \param[in] grid_divisions Number of divisions in each dimension
     */
    void initializeVoxelData(const helios::vec3 &grid_center, const helios::vec3 &grid_size, const helios::int3 &grid_divisions);

    /**
     * \brief CPU implementation of voxel ray path length calculations
     * \param[in] ray_origins Vector of ray origin points
     * \param[in] ray_directions Vector of ray direction vectors
     */
    void calculateVoxelRayPathLengths_CPU(const std::vector<helios::vec3> &ray_origins, const std::vector<helios::vec3> &ray_directions);

    /**
     * \brief Validate voxel grid indices
     * \param[in] ijk Voxel indices to validate
     * \return True if indices are valid
     */
    bool validateVoxelIndices(const helios::int3 &ijk) const;

    /**
     * \brief Calculate voxel AABB from grid parameters and indices
     * \param[in] ijk Voxel indices
     * \param[out] voxel_min Minimum corner of voxel AABB
     * \param[out] voxel_max Maximum corner of voxel AABB
     */
    void calculateVoxelAABB(const helios::int3 &ijk, helios::vec3 &voxel_min, helios::vec3 &voxel_max) const;

    /**
     * \brief Traverse voxel grid along ray using DDA algorithm
     * \param[in] ray_origin Ray origin point
     * \param[in] ray_direction Ray direction vector (normalized)
     * \return Vector of (voxel_index, path_length) pairs for intersected voxels
     */
    std::vector<std::pair<helios::int3, float>> traverseVoxelGrid(const helios::vec3 &ray_origin, const helios::vec3 &ray_direction) const;

    /**
     * \brief Convert 3D voxel indices to flat array index
     * \param[in] i X index
     * \param[in] j Y index
     * \param[in] k Z index
     * \return Flat array index
     */
    inline size_t flatIndex(int i, int j, int k) const {
        return static_cast<size_t>(i) * static_cast<size_t>(voxel_grid_divisions.y) * static_cast<size_t>(voxel_grid_divisions.z) + static_cast<size_t>(j) * static_cast<size_t>(voxel_grid_divisions.z) + static_cast<size_t>(k);
    }

    /**
     * \brief Convert 3D voxel indices to flat array index (int3 version)
     * \param[in] ijk Voxel indices
     * \return Flat array index
     */
    inline size_t flatIndex(const helios::int3 &ijk) const {
        return flatIndex(ijk.x, ijk.y, ijk.z);
    }

#ifdef HELIOS_CUDA_AVAILABLE
    /**
     * \brief Allocate GPU memory for BVH
     */
    void allocateGPUMemory();

    /**
     * \brief Free GPU memory
     */
    void freeGPUMemory();

    /**
     * \brief Transfer BVH data from CPU to GPU
     */
    void transferBVHToGPU();

    /**
     * \brief Make sure the current BVH is resident on the GPU, uploading it if nothing or an older BVH is resident
     * \note Raises helios_runtime_error() if the upload fails or the BVH is empty. Call only with GPU acceleration enabled.
     */
    void ensureBVHResidentOnGPU();

    /**
     * \brief Mark primitives of the resident scene that have been deleted from the Context, so that GPU rays pass through them
     * \note Call after ensureBVHResidentOnGPU() and before a GPU ray launch. The scan of the BVH runs only if the Context
     * geometry revision has changed since the last check.
     */
    void markDeletedPrimitivesOnGPU();

    /**
     * \brief Build the GPU-resident geometry arrays (types, packed vertices, offsets) for the current BVH.
     *
     * Walks primitive_indices (preserving BVH order) and packs each primitive into 4 vertices (padded). Vertices
     * are emitted as a flat xyz float array (12 floats per primitive) so this declaration stays free of CUDA types;
     * the caller reinterprets the buffer as float3[] for the device upload.
     *
     * Also emits the per-primitive texture-transparency arrays (masks de-duplicated by texture file) used to reject ray
     * hits on transparent texels on the device, mirroring the CPU isHitTexelOpaque() path. When no primitive has a
     * transparency channel, the mask/uv arrays are emitted with all-(-1) IDs and empty mask data.
     *
     * \param[out] primitive_types Per-primitive type code (length = primitive_indices.size())
     * \param[out] primitive_vertices_xyz Flat packed vertices (length = primitive_indices.size()*4*3)
     * \param[out] vertex_offsets Per-primitive starting vertex index (length = primitive_indices.size())
     * \param[out] mask_data Flattened mask bytes for every distinct mask (1=opaque, 0=transparent), row 0 = top
     * \param[out] mask_offsets Per-mask start index into mask_data
     * \param[out] mask_sizes Per-mask width/height (2 ints per mask)
     * \param[out] mask_IDs Per-primitive mask index (-1 = no transparency mask)
     * \param[out] uv_data Per-primitive UVs, 4 vec2 per primitive flattened as xy floats (length = nprim*4*2)
     * \param[out] uv_IDs Per-primitive UV flag (-1 = parametric UV, >=0 = custom UV present)
     */
    void buildGPUGeometrySoA(std::vector<int> &primitive_types, std::vector<float> &primitive_vertices_xyz, std::vector<unsigned int> &vertex_offsets, std::vector<unsigned char> &mask_data, std::vector<unsigned int> &mask_offsets,
                             std::vector<int> &mask_sizes, std::vector<int> &mask_IDs, std::vector<float> &uv_data, std::vector<int> &uv_IDs);
#endif

    /**
     * \brief Shared GPU-dispatch predicate used by both castRays() and castRaysSoA().
     *
     * Returns true when GPU acceleration is enabled, the ray batch is large enough to amortize the launch, and the scene
     * is complex enough. Always false on a non-CUDA build. A caller taking the GPU path then makes the scene resident
     * with ensureBVHResidentOnGPU(). Keeping this in one place ensures the vector and SoA cast paths never drift in how
     * they choose GPU vs CPU.
     *
     * \param[in] ray_count Number of rays in the batch
     * \return True if the GPU path should be used for this batch
     */
    [[nodiscard]] bool shouldUseGPU(size_t ray_count) const;

    /**
     * \brief Mark BVH as dirty (needs rebuilding)
     */
    void markBVHDirty();

    /**
     * \brief Perform incremental BVH update for small geometry changes
     * \param[in] added_geometry Set of primitive UUIDs to add
     * \param[in] removed_geometry Set of primitive UUIDs to remove
     * \param[in] final_geometry Final set of all geometry after changes
     */
    void incrementalUpdateBVH(const std::set<uint> &added_geometry, const std::set<uint> &removed_geometry, const std::set<uint> &final_geometry);

    /**
     * \brief Update primitive AABB cache for a single primitive
     * \param[in] uuid Primitive UUID to cache AABB for
     */
    void updatePrimitiveAABBCache(uint uuid);

    /**
     * \brief Perform optimized BVH rebuild using cached primitive AABBs
     * \param[in] final_geometry Set of all geometry to include in BVH
     */
    void optimizedRebuildBVH(const std::set<uint> &final_geometry);

    /**
     * \brief Validate that all required primitives exist in context
     * \param[in] UUIDs Vector of UUIDs to validate
     * \return True if all UUIDs are valid
     */
    bool validateUUIDs(const std::vector<uint> &UUIDs) const;


    /**
     * \brief Process ray batch using CPU (sequential processing)
     * \param[in] ray_queries Input ray queries
     * \param[out] results Output hit results
     * \param[out] stats Ray tracing statistics
     */
    void castRaysCPU(const std::vector<RayQuery> &ray_queries, std::vector<HitResult> &results, RayTracingStats &stats);

#ifdef HELIOS_CUDA_AVAILABLE
    /**
     * \brief Process ray batch using GPU (parallel processing)
     * \param[in] ray_queries Input ray queries
     * \param[out] results Output hit results
     * \param[out] stats Ray tracing statistics
     */
    void castRaysGPU(const std::vector<RayQuery> &ray_queries, std::vector<HitResult> &results, RayTracingStats &stats);
#endif

    // -------- OPTIMIZED RAY TRACING PRIVATE METHODS --------

    /**
     * \brief Convert BVH between different layout formats
     */
    void convertBVHLayout(BVHOptimizationMode from_mode, BVHOptimizationMode to_mode);
    void ensureOptimizedBVH(); // Populate optimized BVH structures on demand

    /**
     * \brief Optimized ray casting implementations for different BVH layouts
     */
    std::vector<HitResult> castRaysSoA(const std::vector<RayQuery> &ray_queries, RayTracingStats &stats);

    /**
     * \brief Traverse the SoA BVH with one ray
     * \param[in] query Ray to cast (its target list is honored)
     * \param[in,out] stats Statistics to add to
     * \param[in] stop_at_first_hit If true, return the first hit found rather than the nearest (for occlusion queries)
     * \return The nearest hit, or with stop_at_first_hit a hit, or no hit
     */
    HitResult castRaySoATraversal(const RayQuery &query, RayTracingStats &stats, bool stop_at_first_hit = false);

    /**
     * \brief Raise an error if a CPU BVH traversal since the last call filled its node stack, and clear the flag
     * \param[in] caller Name of the public method that ran the traversals, for the error message
     */
    void throwIfTraversalStackOverflowed(const std::string &caller);

    /**
     * \brief Coherent packet traversal of rays [begin, end) against the SoA BVH (shared stack).
     *
     * Traverses a contiguous group of rays together: each node is fetched/descended once for the packet (visited if any
     * member ray's AABB test passes, using that ray's running closest distance) and each leaf primitive is fetched once
     * and tested against every member ray. Produces results bit-identical to per-ray \ref castRaySoATraversal. Writes
     * per-ray outputs at indices [begin, end). See \ref castRaysSoA_packets.
     */
    void castPacketSoATraversal(const helios::vec3 *origins, const helios::vec3 *directions, size_t begin, size_t end, float max_distance, float *out_distance, helios::vec3 *out_normal, uint *out_primitive_UUID, RayTracingStats &stats);

    /**
     * \brief Cast a single ray against the BVH as it currently stands, without checking the Context for geometry changes
     * \param[in] origin Ray origin point
     * \param[in] direction Ray direction vector (normalized internally)
     * \param[in] max_distance Maximum ray distance (negative = infinite)
     * \param[in] target_UUIDs Primitives to test against (empty = all geometry in the BVH)
     * \return HitResult for the nearest intersection
     * \note castRay() calls prepareForRayCasting() and then this. Loops casting many rays call prepareForRayCasting() once
     * and then this per ray: it may rebuild the BVH and its caches, so it must not run inside a parallel region.
     */
    HitResult castRayOnCurrentBVH(const helios::vec3 &origin, const helios::vec3 &direction, float max_distance, const std::vector<uint> &target_UUIDs);

    /**
     * \brief Bring the BVH, the primitive caches and the SoA BVH layout up to date for ray casting
     * \note Not thread-safe: call once before casting rays, never from inside a parallel region.
     */
    void prepareForRayCasting();

    /**
     * \brief Keep the primitives whose bounding box comes within a given distance of a point
     * \param[in] point Query point
     * \param[in] reach Maximum distance from the point to the nearest point of a primitive's bounding box
     * \param[in] UUIDs Candidate primitive UUIDs; UUIDs of primitives that no longer exist are dropped
     * \return The candidates within reach, in their original order
     */
    [[nodiscard]] std::vector<uint> filterPrimitivesWithinReach(const helios::vec3 &point, float reach, const std::vector<uint> &UUIDs) const;

    /**
     * \brief Raise an error if a cone query's parameters are invalid
     * \param[in] caller Name of the calling method, for the error message
     * \param[in] axis Cone axis; must be finite and non-zero
     * \param[in] half_angle Cone half-angle in radians; must be in (0, max_half_angle]
     * \param[in] max_half_angle Largest half-angle the caller supports
     * \param[in] height Cone height; must be positive, or zero when zero_height_means_unlimited
     * \param[in] zero_height_means_unlimited Whether a height of 0 is the caller's "unlimited" value
     * \param[in] sample_count Number of sample rays; must be positive
     */
    void validateConeQuery(const std::string &caller, const helios::vec3 &axis, float half_angle, float max_half_angle, float height, bool zero_height_means_unlimited, int sample_count) const;

    /**
     * \brief Optimized AABB intersection tests
     */
    inline bool aabbIntersectSoA(const helios::vec3 &ray_origin, const helios::vec3 &ray_direction, float max_distance, size_t node_index) const;

    /**
     * \brief Ray entry distance (t_near, clamped >=0) into a SoA BVH node's AABB; +inf on miss.
     *
     * Used to order the two children of an internal node for near-first traversal so the farther subtree can be
     * pruned by the running closest-hit distance.
     */
    float aabbEntryDistanceSoA(const helios::vec3 &ray_origin, const helios::vec3 &ray_direction, size_t node_index) const;

    /**
     * \brief Basic ray-AABB intersection test
     * Used by the basic BVH traversal for early miss detection
     */
    bool rayAABBIntersect(const helios::vec3 &ray_origin, const helios::vec3 &ray_direction, const helios::vec3 &aabb_min, const helios::vec3 &aabb_max) const;


    // -------- RASTERIZATION-BASED COLLISION DETECTION --------

    /**
     * \brief Calculate optimal bin count for angular discretization
     * \param[in] cone_half_angle Cone half-angle in radians
     * \param[in] geometry_count Number of potentially intersecting primitives
     * \return Optimal number of bins for both theta and phi divisions
     */
    int calculateOptimalBinCount(float cone_half_angle, int geometry_count);

    /**
     * \brief Filter primitives using fast cone-AABB intersection with OpenMP parallelization
     * \param[in] cone Cone to test against
     * \param[in] primitive_uuids All primitive UUIDs to test
     * \return Vector of UUIDs that intersect the cone
     */
    std::vector<uint> filterPrimitivesParallel(const Cone &cone, const std::vector<uint> &primitive_uuids);

    /**
     * \brief Project geometry to angular bins using spherical coordinates
     * \param[in] cone Cone parameters for projection
     * \param[in] filtered_uuids Primitives that passed cone-AABB filter
     * \param[out] bins Angular bins to populate with coverage data
     */
    void projectGeometryToBins(const Cone &cone, const std::vector<uint> &filtered_uuids, AngularBins &bins);

    /**
     * \brief Find gaps in coverage map using flood-fill algorithm
     * \param[in] bins Angular bins with coverage data
     * \param[in] cone Cone parameters for scoring
     * \return Vector of gaps sorted by quality score
     */
    std::vector<Gap> findGapsInCoverageMap(const AngularBins &bins, const Cone &cone);

    /**
     * \brief Convert spherical coordinates to bin indices
     * \param[in] theta Azimuthal angle (0 to 2*PI)
     * \param[in] phi Polar angle (0 to cone_half_angle)
     * \param[in] bins Angular bin structure
     * \param[out] theta_bin Theta bin index
     * \param[out] phi_bin Phi bin index
     * \return True if angles are within valid cone range
     */
    bool sphericalCoordsToBinIndices(float theta, float phi, const AngularBins &bins, int &theta_bin, int &phi_bin);

    /**
     * \brief Convert 3D cartesian vector to spherical coordinates relative to cone axis
     * \param[in] vector 3D vector from cone apex
     * \param[in] cone_axis Normalized cone axis direction
     * \param[out] theta Azimuthal angle (0 to 2*PI)
     * \param[out] phi Polar angle (0 to PI)
     * \return Distance from cone apex
     */
    float cartesianToSphericalCone(const helios::vec3 &vector, const helios::vec3 &cone_axis, float &theta, float &phi);

    /**
     * \brief Serial version of geometry projection for small geometry sets or OpenMP fallback
     * \param[in] cone Cone parameters for projection
     * \param[in] filtered_uuids Primitives that passed cone-AABB filter
     * \param[out] bins Angular bins to populate with coverage data
     */
    void projectGeometryToBinsSerial(const Cone &cone, const std::vector<uint> &filtered_uuids, AngularBins &bins);

    /**
     * \brief Flood-fill algorithm to find contiguous gap regions
     * \param[in] bins Angular bins with coverage data
     * \param[in] start_theta Starting theta bin index
     * \param[in] start_phi Starting phi bin index
     * \param[in,out] visited Visited bins tracking array
     * \param[in] cone Cone parameters for gap scoring
     * \return Gap object representing the found contiguous region
     */
    Gap floodFillGap(const AngularBins &bins, int start_theta, int start_phi, std::vector<std::vector<bool>> &visited, const Cone &cone);

    /**
     * \brief Calculate solid angle of a single angular bin
     * \param[in] theta_bin Theta bin index
     * \param[in] phi_bin Phi bin index
     * \param[in] bins Angular bin structure
     * \param[in] cone_half_angle Cone half-angle in radians
     * \return Solid angle in steradians
     */
    float calculateBinSolidAngle(int theta_bin, int phi_bin, const AngularBins &bins, float cone_half_angle);

    /**
     * \brief Convert bin indices to cartesian direction vector
     * \param[in] theta_bin Theta bin index
     * \param[in] phi_bin Phi bin index
     * \param[in] bins Angular bin structure
     * \param[in] cone Cone parameters
     * \return Normalized direction vector
     */
    helios::vec3 binIndicesToCartesian(int theta_bin, int phi_bin, const AngularBins &bins, const Cone &cone);

    /**
     * \brief Add unoccupied neighboring bins to flood-fill queue
     * \param[in] theta Current theta bin index
     * \param[in] phi Current phi bin index
     * \param[in] bins Angular bin structure
     * \param[in] visited Visited bins tracking array
     * \param[in,out] queue Flood-fill queue
     */
    void addUnoccupiedNeighbors(int theta, int phi, const AngularBins &bins, std::vector<std::vector<bool>> &visited, std::queue<std::pair<int, int>> &queue);
};

#endif
