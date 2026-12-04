// SimpleCanopySingleCrownDiag
//
// Diagnostic for the Q_abs_diffuse systematic bias in simplecanopy's
// CANOPY_WIDE mode. Builds a single isolated ellipsoidal crown over a
// very large ground tile and compares simplecanopy's Q_abs_diffuse to:
//   (a) the leaf-resolved radiation plug-in (3D-MC reference)
//   (b) an analytical estimate Q_C = ∑_d (Q0/π)·S(d)·P_l(d)·sinθ·Δθ·Δφ
//       evaluated with simplecanopy's own quadrature, computed
//       analytically (silhouette + path-length-integral closed forms for
//       an ellipsoid + uniform-LAD Beer's law).
//
// If (a) and (b) disagree → either MC convergence on the 3D side, or a
// definitional/convention bug in simplecanopy. If they agree but
// simplecanopy's run() result differs → bug in the run() path.

#include "CanopyGenerator.h"
#include "PlantArchitecture.h"
#include "RadiationModel.h"
#include "SimpleCanopyModel.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace helios;

int main() {

    // --- USER INPUTS ---
    const float Q0_direct = 0.f;     // diffuse-only test
    const float Q0_diffuse = 200.f;  // W/m^2 on horizontal plane

    const vec3 crown_radii = make_vec3(2.f, 2.f, 2.f);  // big sphere for clearest test
    const float leaf_area_density = 0.5f;
    const std::string lad = "spherical";                       // G = 0.5
    const vec2 leaf_size = make_vec2(0.02f, 0.02f);  // 2cm to reduce envelope overflow
    const int2 leaf_subdivisions = make_int2(2, 2);

    const float ground_extent = 1000.f;      // large to block essentially all upwelling escape
    const int2  ground_subdiv = make_int2(50, 50);
    const vec3  crown_center  = make_vec3(0.f, 0.f, 3.0f);   // ensure crown fully above ground

    const int direct_rays = 1;               // unused (Q0_direct = 0)
    const int diffuse_rays = 20000;          // 3D-MC diffuse ray count per primitive
    const int simplecanopy_diffuse_N_rays = 100000;   // CW diffuse rays per direction
    const int simplecanopy_diffuse_N_zenith = 18;     // doubled for tighter quadrature
    const int simplecanopy_diffuse_N_azimuth = 24;

    // --- BUILD CONTEXT ---
    Context context;
    CanopyGenerator cgen(&context);
    cgen.disableMessages();

    SphericalCrownsCanopyParameters params;
    params.canopy_origin = make_vec3(crown_center.x, crown_center.y,
                                      crown_center.z - crown_radii.z);
    params.canopy_rotation = 0.f;
    params.crown_radius = crown_radii;
    params.leaf_area_density = leaf_area_density;
    params.leaf_angle_distribution = lad;
    params.leaf_size = leaf_size;
    params.leaf_subdivisions = leaf_subdivisions;
    params.canopy_configuration = "uniform";
    params.plant_spacing = make_vec2(3.f, 3.f);
    params.plant_count = make_int2(1, 1);

    std::vector<uint> leaves_before = cgen.getLeafUUIDs();
    cgen.buildCanopy(params);
    std::vector<uint> leaves_after = cgen.getLeafUUIDs();
    std::vector<uint> leaf_UUIDs;
    for (size_t idx = leaves_before.size(); idx < leaves_after.size(); ++idx) {
        leaf_UUIDs.push_back(leaves_after[idx]);
    }
    float leaf_area_total = 0.f;
    for (uint u : leaf_UUIDs) leaf_area_total += context.getPrimitiveArea(u);

    // Diagnostic: measure actual leaf bounding box vs analytical ellipsoid.
    {
        float xmin = 1e9, xmax = -1e9, ymin = 1e9, ymax = -1e9, zmin = 1e9, zmax = -1e9;
        for (uint u : leaf_UUIDs) {
            std::vector<vec3> verts = context.getPrimitiveVertices(u);
            for (const vec3 &v : verts) {
                xmin = std::min(xmin, v.x); xmax = std::max(xmax, v.x);
                ymin = std::min(ymin, v.y); ymax = std::max(ymax, v.y);
                zmin = std::min(zmin, v.z); zmax = std::max(zmax, v.z);
            }
        }
        std::cout << "  leaf bbox half-extents (vs envelope half-ext):\n";
        std::cout << "    x: " << 0.5f * (xmax - xmin) << " (vs " << crown_radii.x << ")\n";
        std::cout << "    y: " << 0.5f * (ymax - ymin) << " (vs " << crown_radii.y << ")\n";
        std::cout << "    z: " << 0.5f * (zmax - zmin) << " (vs " << crown_radii.z << ")\n";
    }

    std::vector<uint> ground = context.addTile(
        make_vec3(0.f, 0.f, 0.f), make_vec2(ground_extent, ground_extent),
        nullrotation, ground_subdiv);
    context.setPrimitiveData(ground, "twosided_flag", uint(0));

    std::cout << "Single-crown diagnostic\n";
    std::cout << "  crown radii    = (" << crown_radii.x << ", " << crown_radii.y
              << ", " << crown_radii.z << ") m\n";
    std::cout << "  leaf area      = " << leaf_area_total << " m^2 ("
              << leaf_UUIDs.size() << " leaf primitives)\n";
    std::cout << "  LAD            = " << lad << " (G = 0.5)\n";
    std::cout << "  c = G·a        = " << 0.5f * leaf_area_density << " /m\n";
    std::cout << "  Q0_diffuse     = " << Q0_diffuse << " W/m^2 (horizontal)\n";

    // --- 3D-MC REFERENCE ---
    RadiationModel radiation(&context);
    radiation.disableMessages();
    radiation.addRadiationBand("PAR");
    radiation.disableEmission("PAR");
    radiation.setDiffuseRadiationFlux("PAR", Q0_diffuse);
    radiation.setScatteringDepth("PAR", 0);   // no scattering, no soil reflection
    // Make leaves perfectly absorbing in this band (rho=tau=0 by default? let's force it)
    // Also set ground reflectance to 0 explicitly.
    context.setPrimitiveData(leaf_UUIDs, "reflectivity_PAR", 0.f);
    context.setPrimitiveData(leaf_UUIDs, "transmissivity_PAR", 0.f);
    radiation.setDiffuseRayCount("PAR", diffuse_rays);
    radiation.updateGeometry();
    radiation.runBand("PAR");

    double Q_abs_diffuse_3d = 0.0;
    for (uint u : leaf_UUIDs) {
        float f = 0.f;
        context.getPrimitiveData(u, "radiation_flux_PAR", f);
        Q_abs_diffuse_3d += double(f) * double(context.getPrimitiveArea(u));
    }

    // --- SIMPLECANOPY CANOPY_WIDE ---
    PlantArchitecture pa_unused(&context);
    SimpleCanopyModel scm(&context, &pa_unused);
    scm.disableMessages();
    scm.setSamplingMode(SamplingMode::CANOPY_WIDE);
    scm.setLateralBC(LateralBC::DISCARD);
    scm.setDiffuseQuadrature(simplecanopy_diffuse_N_zenith,
                              simplecanopy_diffuse_N_azimuth);
    scm.setCanopyWideDiffuseRays(simplecanopy_diffuse_N_rays);
    scm.setCanopyWideRays(simplecanopy_diffuse_N_rays);

    CrownEnvelope env;
    env.plantID = 0;
    env.center = crown_center;
    env.half_extents = crown_radii;
    env.rotation_phi = 0.f;
    env.shape = EnvelopeShape::ELLIPSOID;
    env.leaf_area_total = leaf_area_total;
    env.leaf_area_density = leaf_area_density;
    env.G_zenith = 0.5f;
    env.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
    env.valid = true;
    scm.setCrownEnvelope(env);

    scm.setBand("PAR", 0.f, 0.f, 0.f);
    // Sun-direction is irrelevant for diffuse-only test; choose anything.
    const vec3 sun_dir_dummy = make_vec3(0.f, 0.707f, 0.707f);
    scm.run("PAR", sun_dir_dummy, Q0_direct, Q0_diffuse);
    CrownResult r = scm.getCrownResult(0u);
    const double Q_abs_diffuse_scm = r.Q_abs_diffuse;

    // --- ANALYTICAL REFERENCE ---
    // For a uniform-LAD ellipsoid sampled by parallel rays from direction d,
    // the chord-length PDF is p(r) = 2r/r_max(d)^2 on [0, r_max(d)], with
    //   r_max(d) = 2 * sqrt(a² sx² + b² sy² + c² sz²),
    //   silhouette S(d) = π * sqrt((b·c·sx)² + (a·c·sy)² + (a·b·sz)²).
    // Per-direction absorbed:
    //   Q_C(d) = (Q0/π) · S(d) · P_l(d) · sin θ · Δθ · Δφ
    //   P_l(d) = E_r[1 − exp(−c·r)],  c = G(d)·a (G = 0.5 for spherical LAD)
    // P_l for p(r) = 2r/r_max²:
    //   P_l = 1 − (2/r_max²) · ∫₀^r_max r · exp(-c·r) dr
    //       = 1 − (2/(c·r_max)²) · [1 − exp(-c·r_max)·(1 + c·r_max)]
    // Sum over the same midpoint quadrature simplecanopy uses, with the
    // SAME (N_zenith, N_azimuth).
    const float a_x = crown_radii.x, a_y = crown_radii.y, a_z = crown_radii.z;
    const float c_const = 0.5f * leaf_area_density;
    const float d_theta = float(0.5 * M_PI) / float(simplecanopy_diffuse_N_zenith);
    const float d_phi   = float(2.0 * M_PI) / float(simplecanopy_diffuse_N_azimuth);
    double Q_abs_diffuse_analytic = 0.0;
    for (int it = 0; it < simplecanopy_diffuse_N_zenith; ++it) {
        const float theta = (float(it) + 0.5f) * d_theta;
        const float sin_t = std::sin(theta);
        const float cos_t = std::cos(theta);
        for (int ip = 0; ip < simplecanopy_diffuse_N_azimuth; ++ip) {
            const float phi = (float(ip) + 0.5f) * d_phi;
            const float sx = sin_t * std::cos(phi);
            const float sy = sin_t * std::sin(phi);
            const float sz = cos_t;
            const float r_max = 2.f * std::sqrt(a_x*a_x*sx*sx + a_y*a_y*sy*sy + a_z*a_z*sz*sz);
            const float S = float(M_PI) * std::sqrt(
                (a_y*a_z*sx) * (a_y*a_z*sx) +
                (a_x*a_z*sy) * (a_x*a_z*sy) +
                (a_x*a_y*sz) * (a_x*a_y*sz));
            const float cr = c_const * r_max;
            // P_l = 1 - (2/cr^2) * (1 - exp(-cr)*(1 + cr))
            float P_l = 0.f;
            if (cr < 1e-4f) {
                P_l = (2.f / 3.f) * cr - 0.25f * cr * cr;  // Taylor
            } else {
                P_l = 1.f - (2.f / (cr * cr)) * (1.f - std::exp(-cr) * (1.f + cr));
            }
            const float dQ = (Q0_diffuse / float(M_PI)) * S * P_l * sin_t * d_theta * d_phi;
            Q_abs_diffuse_analytic += double(dQ);
        }
    }

    // --- REPORT ---
    auto rel_err = [](double a, double b) {
        return (a - b) / std::max(std::fabs(b), 1e-12) * 100.0;
    };
    std::cout << "\n  Q_abs_diffuse (W):\n";
    std::cout << "    3D-MC (radiation plug-in) : " << std::fixed << std::setprecision(4)
              << Q_abs_diffuse_3d << "\n";
    std::cout << "    simplecanopy CW           : " << Q_abs_diffuse_scm
              << "  (" << std::setprecision(2) << rel_err(Q_abs_diffuse_scm, Q_abs_diffuse_3d)
              << "%)\n";
    std::cout << "    analytical (same quadrat) : " << std::setprecision(4)
              << Q_abs_diffuse_analytic
              << "  (" << std::setprecision(2) << rel_err(Q_abs_diffuse_analytic, Q_abs_diffuse_3d)
              << "%)\n";

    return 0;
}
