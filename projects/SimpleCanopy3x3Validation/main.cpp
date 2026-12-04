// SimpleCanopy3x3Validation
//
// End-to-end validation of the simplecanopy plug-in against a leaf-resolved
// radiation simulation. A 3x3 grid of ellipsoidal crowns of varied sizes is
// generated with canopygenerator; the radiation plug-in computes per-leaf
// absorbed direct and diffuse PAR; per-crown aggregates (Q_abs, f_sun) are
// compared against the simplecanopy plug-in in both PER_CROWN_SILHOUETTE and
// CANOPY_WIDE sampling modes.
//
// The radiation simulation uses two bands so we can recover the direct and
// diffuse components separately:
//   - "PAR_total": Q0_direct + Q0_diffuse
//   - "PAR_direct": Q0_direct only (used to compute f_sun via the per-leaf
//                   ratio (PAR / |n.s|) > threshold heuristic, following
//                   the convention in samples/tutorial11)

#include "CanopyGenerator.h"
#include "PlantArchitecture.h"
#include "RadiationModel.h"
#include "SimpleCanopyModel.h"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace helios;

int main(int argc, char **argv) {

    // Optional command-line arguments: [ground_extent_m] [seed]
    //   ground_extent_m: full width of the ground tile under open BC (default 10 m).
    //   seed:            seeds the leaf placement and the radiation Monte Carlo so the
    //                    reference scene is identical across runs (default 1).
    const float ground_extent_open = (argc > 1) ? std::stof(argv[1]) : 10.f;
    const uint random_seed = (argc > 2) ? uint(std::stoul(argv[2])) : 1u;

    // ============================================================
    // USER INPUTS
    // ============================================================

    // Sun direction (toward the sun). Default zenith = 45 deg, azimuth aligned
    // with the +x axis. Vary to test different shadowing regimes.
    const float sun_zenith_deg = 45.f;
    const float sun_azimuth_deg = 0.f;

    // Above-canopy fluxes (W/m^2). Q0_direct is the flux on a plane
    // perpendicular to the sun direction; Q0_diffuse is the flux on a
    // horizontal plane above the canopy.
    const float Q0_direct = 800.f;
    const float Q0_diffuse = 200.f;

    // Grid layout. Tight spacing forces real inter-crown shadowing at oblique
    // sun angles.
    const float grid_spacing = 1.3f;
    const float grid_center_z = 1.0f;          // crown centers' z; ground is at z=0

    // Periodic boundary toggle.
    //   - false: open canopy. Rays leaving the 3x3 grid laterally just escape.
    //            simplecanopy uses LateralBC::DISCARD. radiation plug-in has no
    //            periodic BC enforced. Large ground tile blocks upwelling from
    //            outside the canopy area.
    //   - true:  periodic canopy. The 3x3 grid is treated as one tile of an
    //            infinite tiling. simplecanopy uses LateralBC::PERIODIC with a
    //            footprint matching the grid extent. radiation plug-in calls
    //            enforcePeriodicBoundary("xy"). Ground is set to the footprint
    //            so the radiation plug-in's periodic copy of the ground tiles
    //            seamlessly.
    const bool enable_periodic_BC = false;

    // Canopy footprint: the 3x3 grid spans 3*grid_spacing in each direction
    // (each tile is grid_spacing wide, with the center crown at origin).
    const float footprint_Lx = 3.f * grid_spacing;
    const float footprint_Ly = 3.f * grid_spacing;

    // Ground tile sizing (full width, passed to context.addTile as make_vec2).
    // For open BC the ground extends past the canopy (default 10 m, set by the
    // first command-line argument). With black leaves and soil the result does not
    // depend on this size: the radiation plug-in supplies no diffuse sky to rays
    // leaving below the horizon, so past the ground edge is as dark as the ground.
    // For periodic BC
    // the ground footprint must match the canopy footprint so the radiation
    // plug-in's periodic tiling lines up seamlessly with the leaf periodicity.
    const float ground_extent = enable_periodic_BC ? footprint_Lx : ground_extent_open;
    const int2  ground_subdiv = enable_periodic_BC ? make_int2(8, 8) : make_int2(10, 10);

    // Leaf properties
    const float leaf_area_density = 2.f;       // m^2 leaf / m^3 crown volume
    const std::string leaf_angle_distribution = "spherical";   // -> G = 0.5
    const vec2 leaf_size = make_vec2(0.05f, 0.05f);            // 5 cm x 5 cm
    const int2 leaf_subdivisions = make_int2(3, 3);

    // Radiation MC: rays per primitive launch direction. Keep modest because
    // we run several bands and we have ~tens of thousands of leaf primitives.
    const int direct_rays = 1000;
    const int diffuse_rays = 5000;

    // simplecanopy launcher sample counts.
    const int simplecanopy_per_crown_rays = 50000;
    const int simplecanopy_per_crown_bins = 60;
    const int simplecanopy_canopy_wide_direct_rays = 300000;
    const int simplecanopy_canopy_wide_diffuse_rays = 60000;
    const int simplecanopy_diffuse_N_zenith = 9;
    const int simplecanopy_diffuse_N_azimuth = 12;

    // ============================================================
    // STEP 1: Build the 3x3 grid of ellipsoidal crowns
    // ============================================================
    Context context;
    context.seedRandomGenerator(random_seed);
    CanopyGenerator cgen(&context);
    cgen.disableMessages();
    cgen.seedRandomGenerator(random_seed);
    std::cout << "Ground extent " << ground_extent << " m, seed " << random_seed << ".\n";

    // Crown radii vary across the grid so the test exercises heterogeneity.
    // Stored row-major (j*3 + i). Units = m.
    const vec3 crown_radii_grid[9] = {
        make_vec3(0.45f, 0.45f, 0.50f),   make_vec3(0.55f, 0.55f, 0.60f),   make_vec3(0.40f, 0.40f, 0.45f),
        make_vec3(0.60f, 0.55f, 0.55f),   make_vec3(0.70f, 0.65f, 0.65f),   make_vec3(0.50f, 0.45f, 0.50f),
        make_vec3(0.45f, 0.50f, 0.50f),   make_vec3(0.55f, 0.50f, 0.55f),   make_vec3(0.50f, 0.55f, 0.50f),
    };

    std::vector<vec3>  crown_centers(9);   // world-space centers
    std::vector<vec3>  crown_radii(9);
    std::vector<std::vector<uint>> per_plant_leaf_UUIDs(9);

    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 3; ++i) {
            const int k = j * 3 + i;
            const vec3 radii = crown_radii_grid[k];
            const vec3 center = make_vec3(
                (float(i) - 1.f) * grid_spacing,
                (float(j) - 1.f) * grid_spacing,
                grid_center_z);
            crown_centers[k] = center;
            crown_radii[k]   = radii;

            // CanopyGenerator builds a 1x1 sub-canopy at this position with one
            // ellipsoidal crown of the requested radii.
            SphericalCrownsCanopyParameters params;
            params.canopy_origin = make_vec3(center.x, center.y, center.z - radii.z);  // bottom-center
            params.canopy_rotation = 0.f;
            params.crown_radius = radii;
            params.leaf_area_density = leaf_area_density;
            params.leaf_angle_distribution = leaf_angle_distribution;
            params.leaf_size = leaf_size;
            params.leaf_subdivisions = leaf_subdivisions;
            params.canopy_configuration = "uniform";
            params.plant_spacing = make_vec2(grid_spacing, grid_spacing);
            params.plant_count = make_int2(1, 1);

            // Snapshot the flattened-leaf list before the build so we can take
            // a delta after. CanopyGenerator::UUID_leaf is resized but not
            // cleared on every buildCanopy call (resize(1) preserves element 0
            // when going from size N to size 1), so getLeafUUIDs() returns the
            // *accumulated* list across all builds. The delta isolates this
            // plant's leaves.
            std::vector<uint> leaves_before = cgen.getLeafUUIDs();
            cgen.buildCanopy(params);
            std::vector<uint> leaves_after = cgen.getLeafUUIDs();
            for (size_t idx = leaves_before.size(); idx < leaves_after.size(); ++idx) {
                per_plant_leaf_UUIDs[k].push_back(leaves_after[idx]);
            }
        }
    }

    // Tag every leaf with its plantID for post-processing.
    for (int k = 0; k < 9; ++k) {
        context.setPrimitiveData(per_plant_leaf_UUIDs[k], "plant_id_simplecanopy", uint(k));
    }

    // Per-crown leaf area total (one-sided, for the per-leaf-area sunlit/shaded
    // partition test below).
    std::vector<float> leaf_area_total_per_crown(9, 0.f);
    for (int k = 0; k < 9; ++k) {
        for (uint u : per_plant_leaf_UUIDs[k]) {
            leaf_area_total_per_crown[k] += context.getPrimitiveArea(u);
        }
    }

    // ============================================================
    // STEP 2: Add a large ground tile (single-sided, faces up).
    // ============================================================
    std::vector<uint> ground_UUIDs = context.addTile(
        make_vec3(0.f, 0.f, 0.f),
        make_vec2(ground_extent, ground_extent),
        nullrotation,
        ground_subdiv);
    context.setPrimitiveData(ground_UUIDs, "twosided_flag", uint(0));

    std::cout << "Built 3x3 ellipsoidal crowns with "
              << context.getPrimitiveCount() << " total primitives.\n";

    // ============================================================
    // STEP 3: Run the radiation plug-in (leaf-resolved ground truth)
    // ============================================================
    const SphericalCoord sun_spc = make_SphericalCoord(
        0.5f * float(M_PI) - deg2rad(sun_zenith_deg),   // elevation = 90 - zenith
        deg2rad(sun_azimuth_deg));
    const vec3 sun_dir = sphere2cart(sun_spc);     // unit vector toward the sun
    const float cos_theta_s = std::max(0.f, sun_dir.z);

    RadiationModel radiation(&context);
    radiation.disableMessages();

    const uint sun_source = radiation.addCollimatedRadiationSource(sun_dir);

    // Two bands: total (direct + diffuse) and direct-only. The direct-only
    // band gives us the per-leaf direct flux needed for the sunlit/shaded
    // classification.
    radiation.addRadiationBand("PAR_total");
    radiation.disableEmission("PAR_total");
    radiation.setSourceFlux(sun_source, "PAR_total", Q0_direct);
    radiation.setDiffuseRadiationFlux("PAR_total", Q0_diffuse);
    radiation.setScatteringDepth("PAR_total", 0);    // black leaves => no scattering
    radiation.setDirectRayCount("PAR_total", direct_rays);
    radiation.setDiffuseRayCount("PAR_total", diffuse_rays);

    radiation.addRadiationBand("PAR_direct");
    radiation.disableEmission("PAR_direct");
    radiation.setSourceFlux(sun_source, "PAR_direct", Q0_direct);
    radiation.setDiffuseRadiationFlux("PAR_direct", 0.f);
    radiation.setScatteringDepth("PAR_direct", 0);
    radiation.setDirectRayCount("PAR_direct", direct_rays);

    if (enable_periodic_BC) {
        radiation.enforcePeriodicBoundary("xy");
    }

    radiation.updateGeometry();

    std::cout << "Running radiation plug-in (PAR_total + PAR_direct)...\n";
    const std::vector<std::string> bands_to_run = {"PAR_total", "PAR_direct"};
    radiation.runBand(bands_to_run);

    // Diagnostic: per-crown G(sun) and effective LAD computed from the actual
    // leaf geometry. Useful for cross-checking the assumptions that go into
    // simplecanopy via env.G_zenith and env.leaf_area_density.
    std::cout << "\nDiagnostic: per-crown geometry as seen by the radiation plug-in\n";
    std::cout << "  crown   leaf_area    G(sun)   LAD(eff)   ellipsoid_volume\n";
    for (int k = 0; k < 9; ++k) {
        double Gw = 0.0;
        double area_sum = 0.0;
        for (uint u : per_plant_leaf_UUIDs[k]) {
            const vec3 n = context.getPrimitiveNormal(u);
            const float a = context.getPrimitiveArea(u);
            Gw += double(std::fabs(n * sun_dir)) * double(a);
            area_sum += double(a);
        }
        const double G_sun = (area_sum > 0.0) ? Gw / area_sum : 0.5;
        const double V_ell = (4.0 / 3.0) * M_PI
                             * double(crown_radii[k].x) * double(crown_radii[k].y) * double(crown_radii[k].z);
        std::cout << "   " << std::setw(2) << k << "    "
                  << std::fixed << std::setprecision(3) << std::setw(8) << area_sum << "    "
                  << std::setw(5) << std::setprecision(3) << G_sun << "    "
                  << std::setw(6) << std::setprecision(3) << (area_sum / V_ell) << "    "
                  << std::setw(7) << std::setprecision(3) << V_ell << "\n";
    }

    // ============================================================
    // STEP 4: Aggregate radiation plug-in results per crown.
    //   Q_abs_total_C   = Σ flux_total[u] * area[u]   (W on the crown)
    //   Q_abs_direct_C  = Σ flux_direct[u] * area[u]
    //   Q_abs_diffuse_C = Q_abs_total_C - Q_abs_direct_C
    //   f_sun_C         = (sum of areas with PAR_direct/PARmax > 0.5)
    //                     / (total leaf area)        [tutorial11 convention]
    // ============================================================
    std::vector<double> Q_abs_total_3d  (9, 0.0);
    std::vector<double> Q_abs_direct_3d (9, 0.0);
    std::vector<double> sunlit_area_3d  (9, 0.0);
    std::vector<double> total_area_3d   (9, 0.0);
    // Per-unit-leaf-area sunlit/shaded absorbed flux uses simplecanopy's
    // binary-partition convention: all direct beam is attributed to the
    // sunlit population (f_sun · A_leaf), and the diffuse component is
    // split between the populations by the actual mean diffuse flux on
    // each (using the threshold-based classification of which leaves are
    // 'sunlit' vs 'shaded').
    std::vector<double> shaded_area_3d   (9, 0.0);     // sum area over shaded leaves
    std::vector<double> Q_abs_diff_sun_num_3d(9, 0.0); // sum (f_tot - f_dir) * area over sunlit leaves
    std::vector<double> Q_abs_diff_shd_num_3d(9, 0.0); // sum (f_tot - f_dir) * area over shaded leaves
    // Diagnostic-only leaf-normal stats.
    std::vector<double> abs_nz_sun_num_3d   (9, 0.0); // sum |n.z| * area over sunlit leaves
    std::vector<double> abs_nz_shd_num_3d   (9, 0.0); // sum |n.z| * area over shaded leaves
    std::vector<double> abs_ns_sun_num_3d   (9, 0.0); // sum |n.s| * area over sunlit leaves
    std::vector<double> abs_ns_shd_num_3d   (9, 0.0); // sum |n.s| * area over shaded leaves

    for (int k = 0; k < 9; ++k) {
        for (uint u : per_plant_leaf_UUIDs[k]) {
            const float area = context.getPrimitiveArea(u);
            float f_tot = 0.f, f_dir = 0.f;
            context.getPrimitiveData(u, "radiation_flux_PAR_total", f_tot);
            context.getPrimitiveData(u, "radiation_flux_PAR_direct", f_dir);
            Q_abs_total_3d[k]  += double(f_tot) * double(area);
            Q_abs_direct_3d[k] += double(f_dir) * double(area);

            // Sunlit classification: per-leaf direct flux normalized by the
            // fully-sunlit max for a leaf of this normal. Threshold 0.5.
            const vec3 normal = context.getPrimitiveNormal(u);
            const float par_max = std::fabs(normal * sun_dir) * Q0_direct;
            const float fsun_leaf = (par_max > 1e-6f) ? (f_dir / par_max) : 0.f;
            const float f_diff_leaf = f_tot - f_dir;   // per-leaf diffuse-only flux
            const double abs_nz = double(std::fabs(normal.z));
            const double abs_ns = double(std::fabs(normal * sun_dir));
            if (fsun_leaf > 0.5f) {
                sunlit_area_3d[k] += double(area);
                Q_abs_diff_sun_num_3d[k] += double(f_diff_leaf) * double(area);
                abs_nz_sun_num_3d[k] += abs_nz * double(area);
                abs_ns_sun_num_3d[k] += abs_ns * double(area);
            } else {
                shaded_area_3d[k] += double(area);
                Q_abs_diff_shd_num_3d[k] += double(f_diff_leaf) * double(area);
                abs_nz_shd_num_3d[k] += abs_nz * double(area);
                abs_ns_shd_num_3d[k] += abs_ns * double(area);
            }
            total_area_3d[k] += double(area);
        }
    }
    std::vector<double> Q_abs_diffuse_3d(9), f_sun_3d(9);
    std::vector<double> Q_abs_sunlit_3d(9), Q_abs_shaded_3d(9);
    for (int k = 0; k < 9; ++k) {
        Q_abs_diffuse_3d[k] = Q_abs_total_3d[k] - Q_abs_direct_3d[k];
        f_sun_3d[k] = (total_area_3d[k] > 0.0)
                          ? sunlit_area_3d[k] / total_area_3d[k]
                          : 1.0;
        // 3D-MC reference for Q_abs_sunlit / Q_abs_shaded uses the same
        // leaf-area-weighted binary partition as simplecanopy's CrownResult:
        //   - sunlit leaf area  = f_sun · A_leaf   (threshold-based)
        //   - ALL direct beam (Q_abs_direct_3d) is attributed to the sunlit
        //     population, regardless of which individual leaves actually
        //     received it. The 0.5-threshold classification is "soft" in
        //     the per-leaf 3D data (a 'shaded' leaf can still receive some
        //     direct), but for the simplecanopy-style per-population mean
        //     we want the total per population, not the per-leaf mean.
        //   - Diffuse is split between sunlit and shaded by the actual
        //     per-population mean from the 3D-MC data (which captures the
        //     ~20% asymmetry that simplecanopy currently misses).
        const double sunlit_area = sunlit_area_3d[k];
        const double shaded_area = shaded_area_3d[k];
        const double q_dir_per_sun = (sunlit_area > 1e-12)
                                         ? Q_abs_direct_3d[k] / sunlit_area : 0.0;
        const double q_diff_per_sun = (sunlit_area > 1e-12)
                                          ? Q_abs_diff_sun_num_3d[k] / sunlit_area : 0.0;
        const double q_diff_per_shd = (shaded_area > 1e-12)
                                          ? Q_abs_diff_shd_num_3d[k] / shaded_area : 0.0;
        Q_abs_sunlit_3d[k] = q_dir_per_sun + q_diff_per_sun;
        Q_abs_shaded_3d[k] = q_diff_per_shd;
    }

    // ============================================================
    // STEP 5: Inject the same envelope geometry into simplecanopy
    //         and run both sampling modes.
    // ============================================================
    // simplecanopy currently requires a non-null PlantArchitecture pointer in
    // its constructor even when envelopes are injected directly via
    // setCrownEnvelope; we keep an empty instance around for that purpose only.
    PlantArchitecture pa_unused(&context);

    auto run_simplecanopy = [&](SamplingMode mode,
                                 std::vector<double> &Q_dir,
                                 std::vector<double> &Q_dif,
                                 std::vector<double> &fsun,
                                 std::vector<double> &Q_sun,
                                 std::vector<double> &Q_shd) {
        SimpleCanopyModel scm(&context, &pa_unused);
        scm.disableMessages();
        scm.setSamplingMode(mode);
        scm.setDiffuseQuadrature(simplecanopy_diffuse_N_zenith,
                                  simplecanopy_diffuse_N_azimuth);
        scm.setCanopyWideRays(simplecanopy_canopy_wide_direct_rays);
        scm.setCanopyWideDiffuseRays(simplecanopy_canopy_wide_diffuse_rays);

        // Lateral boundary: open (DISCARD) or periodic (PERIODIC) to match the
        // radiation plug-in's enforcePeriodicBoundary("xy") configuration.
        // Only takes effect in CANOPY_WIDE mode; PER_CROWN_SILHOUETTE doesn't
        // use the lateral BC at all (each crown is isolated by definition).
        if (enable_periodic_BC) {
            scm.setLateralBC(LateralBC::PERIODIC);
            scm.setCanopyFootprint(footprint_Lx, footprint_Ly);
        } else {
            scm.setLateralBC(LateralBC::DISCARD);
        }

        for (int k = 0; k < 9; ++k) {
            CrownEnvelope env;
            env.plantID = uint(k);
            env.center = crown_centers[k];
            env.half_extents = crown_radii[k];
            env.rotation_phi = 0.f;
            env.shape = EnvelopeShape::ELLIPSOID;
            env.leaf_area_total = leaf_area_total_per_crown[k];
            env.leaf_area_density = leaf_area_density;
            env.G_zenith = 0.5f;            // spherical leaf-angle distribution
            env.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
            env.valid = true;
            scm.setCrownEnvelope(env);
        }

        // PER_CROWN_SILHOUETTE needs path-length distributions at the direct
        // sun direction. CANOPY_WIDE generates its own ray events on the fly
        // (but a call here is harmless).
        if (mode == SamplingMode::PER_CROWN_SILHOUETTE) {
            scm.computePathLengthDistributions(sun_dir,
                                                 simplecanopy_per_crown_rays,
                                                 simplecanopy_per_crown_bins);
        }
        scm.setBand("PAR", 0.f, 0.f, 0.f);
        scm.run("PAR", sun_dir, Q0_direct, Q0_diffuse);

        Q_dir.assign(9, 0.0);
        Q_dif.assign(9, 0.0);
        fsun.assign(9, 0.0);
        Q_sun.assign(9, 0.0);
        Q_shd.assign(9, 0.0);
        for (int k = 0; k < 9; ++k) {
            CrownResult r = scm.getCrownResult(uint(k));
            Q_dir[k] = r.Q_abs_direct;
            Q_dif[k] = r.Q_abs_diffuse;
            fsun[k]  = r.f_sun;
            Q_sun[k] = r.Q_abs_sunlit;
            Q_shd[k] = r.Q_abs_shaded;
        }
    };

    std::cout << "Running simplecanopy (PER_CROWN_SILHOUETTE)...\n";
    std::vector<double> Q_dir_pc, Q_dif_pc, fsun_pc, Qsun_pc, Qshd_pc;
    run_simplecanopy(SamplingMode::PER_CROWN_SILHOUETTE,
                     Q_dir_pc, Q_dif_pc, fsun_pc, Qsun_pc, Qshd_pc);


    std::cout << "Running simplecanopy (CANOPY_WIDE)...\n";
    std::vector<double> Q_dir_cw, Q_dif_cw, fsun_cw, Qsun_cw, Qshd_cw;
    run_simplecanopy(SamplingMode::CANOPY_WIDE,
                     Q_dir_cw, Q_dif_cw, fsun_cw, Qsun_cw, Qshd_cw);

    // ============================================================
    // STEP 6: Print comparison table.
    // ============================================================
    auto rel_err = [](double a, double b) -> double {
        const double denom = std::max(std::fabs(b), 1e-12);
        return (a - b) / denom * 100.0;
    };

    std::cout << "\n========================================================================\n";
    std::cout << "Validation: simplecanopy vs leaf-resolved radiation plug-in\n";
    std::cout << "  sun zenith = " << sun_zenith_deg << " deg, azimuth = " << sun_azimuth_deg
              << " deg  (cos theta_s = " << cos_theta_s << ")\n";
    std::cout << "  Q0_direct = " << Q0_direct << " W/m^2, Q0_diffuse = " << Q0_diffuse << " W/m^2\n";
    std::cout << "  grid spacing = " << grid_spacing << " m, leaf area density = "
              << leaf_area_density << " m^2/m^3\n";
    std::cout << "  lateral BC   = "
              << (enable_periodic_BC ? "PERIODIC" : "DISCARD (open canopy)")
              << "  (footprint = " << footprint_Lx << " x " << footprint_Ly << " m)\n";
    std::cout << "========================================================================\n";

    // Q_abs_direct and f_sun: both modes are valid against this 3x3 grid at a
    // sun zenith where crown-to-crown direct shadowing is negligible.
    // Q_abs_diffuse and the per-population fluxes are not meaningful for
    // PER_CROWN_SILHOUETTE here — that mode treats each crown as isolated
    // (no inter-crown shadowing of sky directions), which over-predicts
    // diffuse on any crown with neighbors. Those quantities show
    // CANOPY_WIDE only against the 3D-MC reference.
    std::cout << "\nPer-crown Q_abs_direct  (W)        [both modes]\n";
    std::cout << "  crown    R_xyz (m)       3D-MC      perCrown  (% err)    canopyW  (% err)\n";
    for (int k = 0; k < 9; ++k) {
        std::cout << "  " << std::setw(2) << k
                  << "   (" << std::fixed << std::setprecision(2)
                  << crown_radii[k].x << "," << crown_radii[k].y << "," << crown_radii[k].z << ")  "
                  << std::setw(10) << std::setprecision(3) << Q_abs_direct_3d[k]
                  << "  " << std::setw(10) << Q_dir_pc[k]
                  << " (" << std::setw(6) << std::setprecision(1)
                  << rel_err(Q_dir_pc[k], Q_abs_direct_3d[k]) << "%)"
                  << "  " << std::setw(10) << std::setprecision(3) << Q_dir_cw[k]
                  << " (" << std::setw(6) << std::setprecision(1)
                  << rel_err(Q_dir_cw[k], Q_abs_direct_3d[k]) << "%)\n";
    }

    std::cout << "\nPer-crown f_sun  (sunlit leaf-area fraction)       [both modes]\n";
    std::cout << "  crown    R_xyz (m)       3D-MC      perCrown  (abs err)  canopyW  (abs err)\n";
    for (int k = 0; k < 9; ++k) {
        std::cout << "  " << std::setw(2) << k
                  << "   (" << std::fixed << std::setprecision(2)
                  << crown_radii[k].x << "," << crown_radii[k].y << "," << crown_radii[k].z << ")  "
                  << std::setw(10) << std::setprecision(3) << f_sun_3d[k]
                  << "  " << std::setw(10) << fsun_pc[k]
                  << " (" << std::showpos << std::setw(6) << std::setprecision(3)
                  << (fsun_pc[k] - f_sun_3d[k]) << ")" << std::noshowpos
                  << "  " << std::setw(10) << std::setprecision(3) << fsun_cw[k]
                  << " (" << std::showpos << std::setw(6) << std::setprecision(3)
                  << (fsun_cw[k] - f_sun_3d[k]) << ")" << std::noshowpos << "\n";
    }

    std::cout << "\nPer-crown Q_abs_diffuse  (W)        [canopyW only]\n";
    std::cout << "  crown    R_xyz (m)       3D-MC       canopyW  (% err)\n";
    for (int k = 0; k < 9; ++k) {
        std::cout << "  " << std::setw(2) << k
                  << "   (" << std::fixed << std::setprecision(2)
                  << crown_radii[k].x << "," << crown_radii[k].y << "," << crown_radii[k].z << ")  "
                  << std::setw(10) << std::setprecision(3) << Q_abs_diffuse_3d[k]
                  << "  " << std::setw(10) << Q_dif_cw[k]
                  << " (" << std::setw(6) << std::setprecision(1)
                  << rel_err(Q_dif_cw[k], Q_abs_diffuse_3d[k]) << "%)\n";
    }

    // Per-unit-leaf-area absorbed flux on sunlit / shaded leaves. Units match
    // the band's source units (W/m^2 here).
    std::cout << "\nPer-crown Q_abs_sunlit  (W/m^2 of sunlit leaf area)   [canopyW only]\n";
    std::cout << "  crown    R_xyz (m)       3D-MC       canopyW  (% err)\n";
    for (int k = 0; k < 9; ++k) {
        std::cout << "  " << std::setw(2) << k
                  << "   (" << std::fixed << std::setprecision(2)
                  << crown_radii[k].x << "," << crown_radii[k].y << "," << crown_radii[k].z << ")  "
                  << std::setw(10) << std::setprecision(3) << Q_abs_sunlit_3d[k]
                  << "  " << std::setw(10) << Qsun_cw[k]
                  << " (" << std::setw(6) << std::setprecision(1)
                  << rel_err(Qsun_cw[k], Q_abs_sunlit_3d[k]) << "%)\n";
    }

    std::cout << "\nPer-crown Q_abs_shaded  (W/m^2 of shaded leaf area)   [canopyW only]\n";
    std::cout << "  crown    R_xyz (m)       3D-MC       canopyW  (% err)\n";
    for (int k = 0; k < 9; ++k) {
        std::cout << "  " << std::setw(2) << k
                  << "   (" << std::fixed << std::setprecision(2)
                  << crown_radii[k].x << "," << crown_radii[k].y << "," << crown_radii[k].z << ")  "
                  << std::setw(10) << std::setprecision(3) << Q_abs_shaded_3d[k]
                  << "  " << std::setw(10) << Qshd_cw[k]
                  << " (" << std::setw(6) << std::setprecision(1)
                  << rel_err(Qshd_cw[k], Q_abs_shaded_3d[k]) << "%)\n";
    }

    // Canopy totals.
    double sum_dir_3d = 0.0, sum_dir_pc = 0.0, sum_dir_cw = 0.0;
    double sum_dif_3d = 0.0, sum_dif_cw = 0.0;
    for (int k = 0; k < 9; ++k) {
        sum_dir_3d += Q_abs_direct_3d[k];   sum_dir_pc += Q_dir_pc[k];   sum_dir_cw += Q_dir_cw[k];
        sum_dif_3d += Q_abs_diffuse_3d[k];  sum_dif_cw += Q_dif_cw[k];
    }
    std::cout << "\nCanopy totals (W)\n";
    std::cout << "             3D-MC       perCrown   (% err)    canopyW    (% err)\n";
    std::cout << "  Q_dir  " << std::setw(10) << std::setprecision(3) << sum_dir_3d
              << "  " << std::setw(10) << sum_dir_pc
              << " (" << std::setw(6) << std::setprecision(1) << rel_err(sum_dir_pc, sum_dir_3d) << "%)"
              << "  " << std::setw(10) << std::setprecision(3) << sum_dir_cw
              << " (" << std::setw(6) << std::setprecision(1) << rel_err(sum_dir_cw, sum_dir_3d) << "%)\n";
    std::cout << "  Q_dif  " << std::setw(10) << std::setprecision(3) << sum_dif_3d
              << "  " << std::setw(10) << "   --   "
              << "           "
              << "  " << std::setw(10) << std::setprecision(3) << sum_dif_cw
              << " (" << std::setw(6) << std::setprecision(1) << rel_err(sum_dif_cw, sum_dif_3d) << "%)\n";

    // ============================================================
    // Diagnostic: per-population (sunlit/shaded) diffuse-only flux and
    // leaf-normal orientation statistics in the 3D-MC reference.
    //
    // simplecanopy assumes uniform diffuse over all leaves
    //   q_diff_uniform = Q_abs_diffuse / total_leaf_area
    // We print the 3D-MC equivalents:
    //   q_diff_sun_3d  = (sum (f_tot - f_dir)·area over sunlit) / sunlit_area
    //   q_diff_shd_3d  = (sum (f_tot - f_dir)·area over shaded) / shaded_area
    //   q_diff_unif_3d = Q_abs_diffuse_3d / total_area
    // If these three are nearly equal, the uniform-diffuse assumption is fine
    // and the residual error must come from leaf-normal orientation bias on
    // the sunlit/shaded populations (also printed).
    // ============================================================
    std::cout << "\nDiagnostic: per-population diffuse-only flux (3D-MC)\n";
    std::cout << "  crown   q_diff_sun  q_diff_shd  q_diff_unif    ratio_shd/sun\n";
    for (int k = 0; k < 9; ++k) {
        const double q_diff_sun = (sunlit_area_3d[k] > 1e-12)
                                      ? Q_abs_diff_sun_num_3d[k] / sunlit_area_3d[k] : 0.0;
        const double q_diff_shd = (shaded_area_3d[k] > 1e-12)
                                      ? Q_abs_diff_shd_num_3d[k] / shaded_area_3d[k] : 0.0;
        const double q_diff_unif = (total_area_3d[k] > 1e-12)
                                       ? Q_abs_diffuse_3d[k] / total_area_3d[k] : 0.0;
        const double ratio = (q_diff_sun > 1e-12) ? q_diff_shd / q_diff_sun : 0.0;
        std::cout << "  " << std::setw(2) << k << "    "
                  << std::setw(8) << std::fixed << std::setprecision(2) << q_diff_sun
                  << "    " << std::setw(8) << q_diff_shd
                  << "    " << std::setw(8) << q_diff_unif
                  << "         " << std::setw(5) << std::setprecision(3) << ratio << "\n";
    }

    std::cout << "\nDiagnostic: per-population leaf-normal orientation (3D-MC)\n";
    std::cout << "  crown   <|n.z|>_sun  <|n.z|>_shd   <|n.s|>_sun  <|n.s|>_shd\n";
    for (int k = 0; k < 9; ++k) {
        const double nz_sun = (sunlit_area_3d[k] > 1e-12)
                                  ? abs_nz_sun_num_3d[k] / sunlit_area_3d[k] : 0.0;
        const double nz_shd = (shaded_area_3d[k] > 1e-12)
                                  ? abs_nz_shd_num_3d[k] / shaded_area_3d[k] : 0.0;
        const double ns_sun = (sunlit_area_3d[k] > 1e-12)
                                  ? abs_ns_sun_num_3d[k] / sunlit_area_3d[k] : 0.0;
        const double ns_shd = (shaded_area_3d[k] > 1e-12)
                                  ? abs_ns_shd_num_3d[k] / shaded_area_3d[k] : 0.0;
        std::cout << "  " << std::setw(2) << k << "      "
                  << std::setw(6) << std::fixed << std::setprecision(3) << nz_sun
                  << "       " << std::setw(6) << nz_shd
                  << "       " << std::setw(6) << ns_sun
                  << "       " << std::setw(6) << ns_shd << "\n";
    }

    return 0;
}
