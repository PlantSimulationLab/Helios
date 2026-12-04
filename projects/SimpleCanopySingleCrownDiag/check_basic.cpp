// Basic sanity check: 3D-MC diffuse for trivial geometries.

#include "Context.h"
#include "RadiationModel.h"

#include <iomanip>
#include <iostream>
#include <vector>

using namespace helios;

int main() {
    const float Q0 = 200.f;   // W/m^2 horizontal diffuse flux

    // Test 1: ground only, very large
    {
        Context ctx;
        std::vector<uint> ground = ctx.addTile(
            make_vec3(0, 0, 0), make_vec2(100.f, 100.f), nullrotation,
            make_int2(50, 50));
        ctx.setPrimitiveData(ground, "twosided_flag", uint(0));
        ctx.setPrimitiveData(ground, "reflectivity_PAR", 0.f);
        ctx.setPrimitiveData(ground, "transmissivity_PAR", 0.f);

        RadiationModel rad(&ctx);
        rad.disableMessages();
        rad.addRadiationBand("PAR");
        rad.disableEmission("PAR");
        rad.setDiffuseRadiationFlux("PAR", Q0);
        rad.setScatteringDepth("PAR", 0);
        rad.setDiffuseRayCount("PAR", 50000);
        rad.updateGeometry();
        rad.runBand("PAR");

        double Q_abs = 0.0;
        double A_total = 0.0;
        for (uint u : ground) {
            float f = 0.f;
            ctx.getPrimitiveData(u, "radiation_flux_PAR", f);
            const float a = ctx.getPrimitiveArea(u);
            Q_abs += double(f) * double(a);
            A_total += double(a);
        }
        const double expected = Q0 * A_total;
        std::cout << "Test 1: Ground-only diffuse absorption\n";
        std::cout << "  A_ground = " << A_total << " m^2\n";
        std::cout << "  Q_abs    = " << Q_abs << " W\n";
        std::cout << "  Expected = " << expected << " W\n";
        std::cout << "  ratio    = " << (Q_abs / expected) << "  ("
                  << std::setprecision(3) << (Q_abs/expected - 1.) * 100. << "%)\n\n";
    }

    // Test 2: single horizontal patch above ground; sky should give Q0 * A on top.
    {
        Context ctx;
        // Tiny horizontal patch.
        uint patch = ctx.addPatch(make_vec3(0, 0, 5.f), make_vec2(0.1f, 0.1f),
                                    nullrotation);
        ctx.setPrimitiveData(patch, "twosided_flag", uint(1));
        ctx.setPrimitiveData(patch, "reflectivity_PAR", 0.f);
        ctx.setPrimitiveData(patch, "transmissivity_PAR", 0.f);
        // Very large ground far below.
        std::vector<uint> ground = ctx.addTile(
            make_vec3(0, 0, 0), make_vec2(100.f, 100.f), nullrotation,
            make_int2(10, 10));
        ctx.setPrimitiveData(ground, "twosided_flag", uint(0));
        ctx.setPrimitiveData(ground, "reflectivity_PAR", 0.f);

        RadiationModel rad(&ctx);
        rad.disableMessages();
        rad.addRadiationBand("PAR");
        rad.disableEmission("PAR");
        rad.setDiffuseRadiationFlux("PAR", Q0);
        rad.setScatteringDepth("PAR", 0);
        rad.setDiffuseRayCount("PAR", 200000);
        rad.updateGeometry();
        rad.runBand("PAR");

        float f = 0.f;
        ctx.getPrimitiveData(patch, "radiation_flux_PAR", f);
        const float A = ctx.getPrimitiveArea(patch);
        const double Q_abs = double(f) * double(A);
        const double expected = Q0 * A;
        std::cout << "Test 2: Single horizontal two-sided patch above ground\n";
        std::cout << "  A      = " << A << " m^2\n";
        std::cout << "  flux   = " << f << " W/m^2\n";
        std::cout << "  Q_abs  = " << Q_abs << " W\n";
        std::cout << "  Q0*A   = " << expected << " W\n";
        std::cout << "  ratio  = " << (Q_abs / expected) << "  ("
                  << std::setprecision(3) << (Q_abs/expected - 1.) * 100. << "%)\n\n";
    }

    // Test 3: vertical patch above ground; expect Q0 * A / 2 absorption (top face sees half the sky)
    {
        Context ctx;
        SphericalCoord rot_vertical = make_SphericalCoord(0.5f * float(M_PI), 0.f);
        uint patch = ctx.addPatch(make_vec3(0, 0, 5.f), make_vec2(0.1f, 0.1f),
                                    rot_vertical);
        ctx.setPrimitiveData(patch, "twosided_flag", uint(1));
        ctx.setPrimitiveData(patch, "reflectivity_PAR", 0.f);
        ctx.setPrimitiveData(patch, "transmissivity_PAR", 0.f);
        std::vector<uint> ground = ctx.addTile(
            make_vec3(0, 0, 0), make_vec2(100.f, 100.f), nullrotation,
            make_int2(10, 10));
        ctx.setPrimitiveData(ground, "twosided_flag", uint(0));
        ctx.setPrimitiveData(ground, "reflectivity_PAR", 0.f);

        RadiationModel rad(&ctx);
        rad.disableMessages();
        rad.addRadiationBand("PAR");
        rad.disableEmission("PAR");
        rad.setDiffuseRadiationFlux("PAR", Q0);
        rad.setScatteringDepth("PAR", 0);
        rad.setDiffuseRayCount("PAR", 200000);
        rad.updateGeometry();
        rad.runBand("PAR");

        float f = 0.f;
        ctx.getPrimitiveData(patch, "radiation_flux_PAR", f);
        const float A = ctx.getPrimitiveArea(patch);
        const double Q_abs = double(f) * double(A);
        // For a vertical two-sided leaf above ground in isotropic sky:
        // Each face sees half the sky. Per face: ∫ L · cos α dΩ over half hemisphere
        // where α is angle between ray and face normal. Total absorbed per face = Q0·A·(1/π)·(π/2) = Q0·A/2.
        // Both faces combined = Q0·A.
        // Actually wait: top hemisphere sky has flux Q0 on horizontal. A vertical leaf
        // sees flux Q0·A / 2 on each side (since each side sees half the sky hemisphere).
        // Total absorbed = Q0·A.
        const double expected = Q0 * A;
        std::cout << "Test 3: Single vertical two-sided patch above ground\n";
        std::cout << "  A      = " << A << " m^2\n";
        std::cout << "  flux   = " << f << " W/m^2\n";
        std::cout << "  Q_abs  = " << Q_abs << " W\n";
        std::cout << "  Q0*A   = " << expected << " W  (=expected for vertical 2-sided in isotropic sky)\n";
        std::cout << "  ratio  = " << (Q_abs / expected) << "  ("
                  << std::setprecision(3) << (Q_abs/expected - 1.) * 100. << "%)\n";
    }

    return 0;
}
