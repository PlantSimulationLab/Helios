// SimpleCanopyPlantValidation
//
// Validation of the simplecanopy plug-in on real PlantArchitecture plants. Unlike
// SimpleCanopy3x3Validation, whose crowns are ellipsoids filled uniformly with
// leaves and whose exact envelopes are handed to simplecanopy, here simplecanopy
// fits its own envelope to each plant (fitCrownEnvelopes), so the comparison
// measures the error of representing a real crown as one homogeneous envelope.
//
// Reference: the leaf-resolved radiation plug-in with black leaves and soil, run
// in two bands (direct only, diffuse only). Per plant we compare absorbed direct
// and diffuse power on leaves, the sunlit leaf-area fraction, and the mean
// absorbed flux on sunlit and shaded leaf area. Sunlit leaves in the reference are
// those receiving more than half the direct flux of an unshaded leaf of the same
// orientation (the convention of SimpleCanopy3x3Validation).
//
// Usage:
//   ./SimpleCanopyPlantValidation model age_days nx ny spacing_x spacing_y
//                                 [periodic=0] [leaves_only=0] [sun_zenith_deg=45] [seed=1] [sizing=2.5] [rows=0]
//   model        PlantArchitecture library model, e.g. almond, bean, grapevine_VSP
//   periodic     1 = periodic lateral boundaries over the nx·sx by ny·sy footprint
//   leaves_only  1 = delete stems, fruit and flowers before the reference run, so the
//                reference contains only the leaves that simplecanopy models
//   sizing       envelope sizing: a number is the percentile trim (EnvelopeSizing::PERCENTILE_TRIM),
//                'moment' selects EnvelopeSizing::MOMENT_MATCHED
//   rows         x or y = fit one envelope per row (fitGroupEnvelopes), with rows running along
//                that axis; 0 = one envelope per plant

#include "PlantArchitecture.h"
#include "RadiationModel.h"
#include "SimpleCanopyModel.h"

#include <iomanip>
#include <iostream>

using namespace helios;

namespace {

// Moves every plant primitive whose centroid lies outside the periodic unit cell [-Lx/2, Lx/2] x
// [-Ly/2, Ly/2] back into it by whole periods. The radiation plug-in takes its periodic domain from
// the bounding box of all geometry, so plants overhanging the cell would otherwise widen the period
// beyond the plant layout and leave gaps between neighboring cells. Wrapping single primitives rather
// than whole objects limits the remaining overhang to about one primitive. Returns the shift applied
// to each moved primitive.
std::vector<std::pair<uint, vec3>> wrapPrimitivesIntoCell(Context &context, PlantArchitecture &plantarchitecture, const std::vector<uint> &plantIDs, float Lx, float Ly) {
    std::vector<std::pair<uint, vec3>> shifts;
    for (uint plantID : plantIDs) {
        std::vector<uint> objIDs;
        for (uint objID : plantarchitecture.getAllPlantObjectIDs(plantID)) {
            if (context.doesObjectExist(objID)) {
                objIDs.push_back(objID);
            }
        }
        for (uint UUID : context.getObjectPrimitiveUUIDs(objIDs)) {
            const std::vector<vec3> vertices = context.getPrimitiveVertices(UUID);
            vec3 centroid = make_vec3(0.f, 0.f, 0.f);
            for (const vec3 &vertex : vertices) {
                centroid = centroid + vertex;
            }
            centroid = centroid / float(vertices.size());
            const vec3 shift = make_vec3(-Lx * std::round(centroid.x / Lx), -Ly * std::round(centroid.y / Ly), 0.f);
            if (shift.x != 0.f || shift.y != 0.f) {
                context.translatePrimitive(UUID, shift);
                shifts.emplace_back(UUID, shift);
            }
        }
    }
    return shifts;
}

// Reports the periodic period the radiation plug-in will use, relative to the intended unit cell.
void reportPeriodicDomain(Context &context, float Lx, float Ly) {
    vec2 xbounds, ybounds, zbounds;
    context.getDomainBoundingBox(xbounds, ybounds, zbounds);
    std::cout << "Periodic domain " << xbounds.y - xbounds.x << " x " << ybounds.y - ybounds.x << " m for a " << Lx << " x " << Ly << " m unit cell.\n";
}

// Fraction of the leaf area in leaf_UUIDs whose primitive centroid lies inside the envelope.
double leafAreaFractionInside(Context &context, const std::vector<uint> &leaf_UUIDs, const CrownEnvelope &envelope) {
    const float cphi = std::cos(envelope.rotation_phi);
    const float sphi = std::sin(envelope.rotation_phi);
    double area_total = 0.0, area_inside = 0.0;
    for (uint UUID : leaf_UUIDs) {
        const float area = context.getPrimitiveArea(UUID);
        const std::vector<vec3> vertices = context.getPrimitiveVertices(UUID);
        vec3 centroid = make_vec3(0.f, 0.f, 0.f);
        for (const vec3 &vertex : vertices) {
            centroid = centroid + vertex;
        }
        const vec3 offset = centroid / float(vertices.size()) - envelope.center;
        const float u = (cphi * offset.x + sphi * offset.y) / envelope.half_extents.x;
        const float v = (-sphi * offset.x + cphi * offset.y) / envelope.half_extents.y;
        const float w = offset.z / envelope.half_extents.z;
        const bool inside = (envelope.shape == EnvelopeShape::ELLIPSOID) ? (u * u + v * v + w * w <= 1.f) : (std::fabs(u) <= 1.f && std::fabs(v) <= 1.f && std::fabs(w) <= 1.f);
        area_total += area;
        if (inside) {
            area_inside += area;
        }
    }
    return (area_total > 0.0) ? area_inside / area_total : 0.0;
}

struct PlantFluxes {
    double leaf_area = 0.0;
    double Q_direct = 0.0;   // absorbed direct power on leaves (W)
    double Q_diffuse = 0.0;  // absorbed diffuse power on leaves (W)
    double f_sun = 0.0;      // sunlit fraction of leaf area
    double q_sunlit = 0.0;   // mean absorbed flux on sunlit leaf area (W/m^2)
    double q_shaded = 0.0;   // mean absorbed flux on shaded leaf area (W/m^2)
};

std::string percentError(double value, double reference) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(1) << std::showpos;
    if (std::fabs(reference) > 1e-12) {
        out << 100.0 * (value - reference) / reference << "%";
    } else {
        out << "n/a";
    }
    return out.str();
}

}  // namespace

int main(int argc, char **argv) {

    if (argc < 7) {
        std::cerr << "Usage: " << argv[0]
                  << " model age_days nx ny spacing_x spacing_y [periodic=0] [leaves_only=0] [sun_zenith_deg=45] [seed=1] [sizing=2.5] [rows=0]\n";
        return 1;
    }
    const std::string model = argv[1];
    const float age_days = std::stof(argv[2]);
    const int2 plant_count = make_int2(std::stoi(argv[3]), std::stoi(argv[4]));
    const vec2 plant_spacing = make_vec2(std::stof(argv[5]), std::stof(argv[6]));
    const bool periodic = (argc > 7) && std::stoi(argv[7]) != 0;
    const bool leaves_only = (argc > 8) && std::stoi(argv[8]) != 0;
    const float sun_zenith_deg = (argc > 9) ? std::stof(argv[9]) : 45.f;
    const uint seed = (argc > 10) ? uint(std::stoul(argv[10])) : 1u;
    const std::string sizing_arg = (argc > 11) ? argv[11] : "2.5";
    const bool moment_matched = (sizing_arg == "moment");
    const float trim_pct = moment_matched ? 0.f : std::stof(sizing_arg);
    const std::string rows_arg = (argc > 12) ? argv[12] : "0";
    if (rows_arg != "0" && rows_arg != "x" && rows_arg != "y") {
        std::cerr << "rows must be 0, x or y (got '" << rows_arg << "').\n";
        return 1;
    }
    const bool rows = (rows_arg != "0");

    const float sun_azimuth_deg = 0.f;
    const float Q0_direct = 800.f;   // perpendicular to the sun direction (W/m^2)
    const float Q0_diffuse = 200.f;  // on a horizontal plane (W/m^2)

    const int direct_rays = 100;
    const int diffuse_rays = 1000;

    const int canopy_wide_direct_rays = 1000000;
    const int canopy_wide_diffuse_rays = 200000;
    const int diffuse_N_zenith = 9;
    const int diffuse_N_azimuth = 12;

    const float footprint_Lx = float(plant_count.x) * plant_spacing.x;
    const float footprint_Ly = float(plant_count.y) * plant_spacing.y;

    std::cout << "Model " << model << ", age " << age_days << " d, " << plant_count.x << " x " << plant_count.y
              << " plants at " << plant_spacing.x << " x " << plant_spacing.y << " m, "
              << (periodic ? "periodic" : "open") << " boundaries, " << (leaves_only ? "leaves only" : "all organs")
              << ", sun zenith " << sun_zenith_deg << " deg, seed " << seed << ", envelopes " << (moment_matched ? std::string("moment-matched") : "trimmed " + sizing_arg + "%") << (rows ? " per row" : " per plant") << ".\n";

    // ============================================================
    // Build the plants
    // ============================================================
    Context context;
    context.seedRandomGenerator(seed);
    PlantArchitecture plantarchitecture(&context);
    plantarchitecture.disableMessages();
    plantarchitecture.loadPlantModelFromLibrary(model);
    const std::vector<uint> plantIDs =
        plantarchitecture.buildPlantCanopyFromLibrary(nullorigin, plant_spacing, plant_count, age_days);

    std::vector<std::vector<uint>> leaf_UUIDs(plantIDs.size());
    size_t woody_object_count = 0;
    for (size_t p = 0; p < plantIDs.size(); ++p) {
        const std::vector<uint> leaf_objIDs = plantarchitecture.getPlantLeafObjectIDs(plantIDs[p]);
        leaf_UUIDs[p] = context.getObjectPrimitiveUUIDs(leaf_objIDs);
        if (leaves_only) {
            const std::vector<uint> all_objIDs = plantarchitecture.getAllPlantObjectIDs(plantIDs[p]);
            const std::set<uint> leaf_set(leaf_objIDs.begin(), leaf_objIDs.end());
            std::vector<uint> nonleaf_objIDs;
            for (uint objID : all_objIDs) {
                if (leaf_set.count(objID) == 0) {
                    nonleaf_objIDs.push_back(objID);
                }
            }
            woody_object_count += nonleaf_objIDs.size();
            context.deleteObject(nonleaf_objIDs);
        }
    }
    if (leaves_only) {
        std::cout << "Deleted " << woody_object_count << " non-leaf objects.\n";
    }

    // Group plants into rows by their base position across the row axis.
    std::vector<std::vector<uint>> row_groups;
    if (rows) {
        const bool rows_along_x = (rows_arg == "x");
        const float across_spacing = rows_along_x ? plant_spacing.y : plant_spacing.x;
        std::map<int, std::vector<uint>> by_row;
        for (uint plantID : plantIDs) {
            const vec3 base = plantarchitecture.getPlantBasePosition(plantID);
            by_row[int(std::lround((rows_along_x ? base.y : base.x) / across_spacing))].push_back(plantID);
        }
        for (auto &row : by_row) {
            row_groups.push_back(row.second);
        }
        std::cout << "Grouped plants into " << row_groups.size() << " rows along " << (rows_along_x ? "x" : "y") << ".\n";
    }

    // Ground: the periodic unit cell, or the footprint plus a 10 m margin.
    const vec2 ground_size = periodic ? make_vec2(footprint_Lx, footprint_Ly) : make_vec2(footprint_Lx + 10.f, footprint_Ly + 10.f);
    const std::vector<uint> ground_UUIDs = context.addTile(nullorigin, ground_size, nullrotation, make_int2(10, 10));
    context.setPrimitiveData(ground_UUIDs, "twosided_flag", uint(0));

    std::cout << "Scene has " << context.getPrimitiveCount() << " primitives.\n";

    // ============================================================
    // Leaf-resolved reference
    // ============================================================
    // Wrap overhanging plant parts into the unit cell for the periodic reference; they are moved back
    // before simplecanopy fits its envelopes to whole plants.
    std::vector<std::pair<uint, vec3>> wrap_shifts;
    if (periodic) {
        wrap_shifts = wrapPrimitivesIntoCell(context, plantarchitecture, plantIDs, footprint_Lx, footprint_Ly);
        std::cout << "Wrapped " << wrap_shifts.size() << " primitives into the periodic unit cell. ";
        reportPeriodicDomain(context, footprint_Lx, footprint_Ly);
    }
    const vec3 sun_dir = sphere2cart(make_SphericalCoord(0.5f * float(M_PI) - deg2rad(sun_zenith_deg), deg2rad(sun_azimuth_deg)));

    RadiationModel radiation(&context);
    radiation.disableMessages();
    const uint sun_source = radiation.addCollimatedRadiationSource(sun_dir);

    radiation.addRadiationBand("direct");
    radiation.disableEmission("direct");
    radiation.setSourceFlux(sun_source, "direct", Q0_direct);
    radiation.setDiffuseRadiationFlux("direct", 0.f);
    radiation.setScatteringDepth("direct", 0);
    radiation.setDirectRayCount("direct", direct_rays);

    radiation.addRadiationBand("diffuse");
    radiation.disableEmission("diffuse");
    radiation.setSourceFlux(sun_source, "diffuse", 0.f);
    radiation.setDiffuseRadiationFlux("diffuse", Q0_diffuse);
    radiation.setScatteringDepth("diffuse", 0);
    radiation.setDiffuseRayCount("diffuse", diffuse_rays);

    if (periodic) {
        radiation.enforcePeriodicBoundary("xy");
    }
    radiation.updateGeometry();
    radiation.runBand(std::vector<std::string>{"direct", "diffuse"});

    std::vector<PlantFluxes> reference(plantIDs.size());
    for (size_t p = 0; p < plantIDs.size(); ++p) {
        PlantFluxes &ref = reference[p];
        double sunlit_area = 0.0, Q_diffuse_sunlit = 0.0, Q_diffuse_shaded = 0.0;
        for (uint UUID : leaf_UUIDs[p]) {
            const double area = context.getPrimitiveArea(UUID);
            float flux_direct = 0.f, flux_diffuse = 0.f;
            context.getPrimitiveData(UUID, "radiation_flux_direct", flux_direct);
            context.getPrimitiveData(UUID, "radiation_flux_diffuse", flux_diffuse);
            ref.leaf_area += area;
            ref.Q_direct += double(flux_direct) * area;
            ref.Q_diffuse += double(flux_diffuse) * area;
            const float unshaded_direct = std::fabs(context.getPrimitiveNormal(UUID) * sun_dir) * Q0_direct;
            if (unshaded_direct > 1e-6f && flux_direct > 0.5f * unshaded_direct) {
                sunlit_area += area;
                Q_diffuse_sunlit += double(flux_diffuse) * area;
            } else {
                Q_diffuse_shaded += double(flux_diffuse) * area;
            }
        }
        const double shaded_area = ref.leaf_area - sunlit_area;
        ref.f_sun = (ref.leaf_area > 0.0) ? sunlit_area / ref.leaf_area : 0.0;
        // All direct beam is attributed to sunlit leaf area, as in simplecanopy's CrownResult.
        ref.q_sunlit = (sunlit_area > 0.0) ? (ref.Q_direct + Q_diffuse_sunlit) / sunlit_area : 0.0;
        ref.q_shaded = (shaded_area > 0.0) ? Q_diffuse_shaded / shaded_area : 0.0;
    }

    for (const auto &wrap_shift : wrap_shifts) {
        context.translatePrimitive(wrap_shift.first, -1.f * wrap_shift.second);
    }

    // ============================================================
    // simplecanopy with fitted envelopes
    // ============================================================
    auto run_simplecanopy = [&](EnvelopeShape shape, std::vector<CrownEnvelope> &envelopes) {
        SimpleCanopyModel simplecanopy(&context, &plantarchitecture);
        simplecanopy.disableMessages();
        simplecanopy.setEnvelopeSizing(moment_matched ? EnvelopeSizing::MOMENT_MATCHED : EnvelopeSizing::PERCENTILE_TRIM);
        if (rows) {
            simplecanopy.fitGroupEnvelopes(row_groups, shape, trim_pct);
        } else {
            simplecanopy.fitCrownEnvelopes(plantIDs, shape, trim_pct);
        }
        simplecanopy.setSamplingMode(SamplingMode::CANOPY_WIDE);
        simplecanopy.setCanopyWideRays(canopy_wide_direct_rays);
        simplecanopy.setCanopyWideDiffuseRays(canopy_wide_diffuse_rays);
        simplecanopy.setDiffuseQuadrature(diffuse_N_zenith, diffuse_N_azimuth);
        if (periodic) {
            simplecanopy.setLateralBC(LateralBC::PERIODIC);
            simplecanopy.setCanopyFootprint(footprint_Lx, footprint_Ly);
        }
        simplecanopy.setBand("PAR", 0.f, 0.f, 0.f);
        simplecanopy.run("PAR", sun_dir, Q0_direct, Q0_diffuse);

        std::vector<PlantFluxes> result(plantIDs.size());
        envelopes.resize(plantIDs.size());
        for (size_t p = 0; p < plantIDs.size(); ++p) {
            const CrownResult crown = simplecanopy.getCrownResult(plantIDs[p]);
            envelopes[p] = simplecanopy.getCrownEnvelope(plantIDs[p]);
            result[p].leaf_area = envelopes[p].leaf_area_total;
            result[p].Q_direct = crown.Q_abs_direct;
            result[p].Q_diffuse = crown.Q_abs_diffuse;
            result[p].f_sun = crown.f_sun;
            result[p].q_sunlit = crown.Q_abs_sunlit;
            result[p].q_shaded = crown.Q_abs_shaded;
        }
        return result;
    };

    std::vector<CrownEnvelope> envelopes_ellipsoid, envelopes_prism;
    const std::vector<PlantFluxes> ellipsoid = run_simplecanopy(EnvelopeShape::ELLIPSOID, envelopes_ellipsoid);
    const std::vector<PlantFluxes> prism = run_simplecanopy(EnvelopeShape::RECT_PRISM, envelopes_prism);

    // ============================================================
    // Report
    // ============================================================
    std::cout << std::fixed;
    std::cout << "\nFitted envelopes (ellipsoid | rect prism); 'inside' = fraction of the plant's leaf area whose centroid lies in its envelope\n";
    std::cout << "  plant  leaf_area   half_extents (m)            LAD    inside | half_extents (m)            LAD    inside\n";
    for (size_t p = 0; p < plantIDs.size(); ++p) {
        const CrownEnvelope &e = envelopes_ellipsoid[p];
        const CrownEnvelope &r = envelopes_prism[p];
        std::cout << "  " << std::setw(5) << plantIDs[p] << "  " << std::setprecision(3) << std::setw(8) << reference[p].leaf_area << "   (" << std::setprecision(2) << e.half_extents.x << ", "
                  << e.half_extents.y << ", " << e.half_extents.z << ")  " << std::setw(6) << std::setprecision(3) << e.leaf_area_density << "  " << std::setprecision(2)
                  << leafAreaFractionInside(context, leaf_UUIDs[p], e) << "  | (" << r.half_extents.x << ", " << r.half_extents.y << ", " << r.half_extents.z << ")  " << std::setw(6)
                  << std::setprecision(3) << r.leaf_area_density << "  " << std::setprecision(2) << leafAreaFractionInside(context, leaf_UUIDs[p], r) << "\n";
    }

    struct Quantity {
        const char *name;
        double PlantFluxes::*member;
        bool absolute_error;  // report absolute instead of relative error
    };
    const Quantity quantities[] = {
        {"Q_abs_direct (W)", &PlantFluxes::Q_direct, false}, {"Q_abs_diffuse (W)", &PlantFluxes::Q_diffuse, false}, {"f_sun", &PlantFluxes::f_sun, true},
        {"Q_abs_sunlit (W/m^2 sunlit leaf)", &PlantFluxes::q_sunlit, false}, {"Q_abs_shaded (W/m^2 shaded leaf)", &PlantFluxes::q_shaded, false},
    };
    for (const Quantity &quantity : quantities) {
        std::cout << "\n" << quantity.name << "\n";
        std::cout << "  plant    reference    ellipsoid  (error)      prism  (error)\n";
        for (size_t p = 0; p < plantIDs.size(); ++p) {
            const double ref = reference[p].*quantity.member;
            const double ell = ellipsoid[p].*quantity.member;
            const double pri = prism[p].*quantity.member;
            std::cout << "  " << std::setw(5) << plantIDs[p] << "  " << std::setprecision(3) << std::setw(11) << ref << "  " << std::setw(11) << ell << "  (";
            if (quantity.absolute_error) {
                std::cout << std::showpos << std::setprecision(3) << ell - ref << std::noshowpos;
            } else {
                std::cout << percentError(ell, ref);
            }
            std::cout << ")  " << std::setw(9) << pri << "  (";
            if (quantity.absolute_error) {
                std::cout << std::showpos << std::setprecision(3) << pri - ref << std::noshowpos;
            } else {
                std::cout << percentError(pri, ref);
            }
            std::cout << ")\n";
        }
    }

    double ref_dir = 0, ref_dif = 0, ell_dir = 0, ell_dif = 0, pri_dir = 0, pri_dif = 0;
    for (size_t p = 0; p < plantIDs.size(); ++p) {
        ref_dir += reference[p].Q_direct;
        ref_dif += reference[p].Q_diffuse;
        ell_dir += ellipsoid[p].Q_direct;
        ell_dif += ellipsoid[p].Q_diffuse;
        pri_dir += prism[p].Q_direct;
        pri_dif += prism[p].Q_diffuse;
    }
    std::cout << "\nCanopy totals (W)     reference    ellipsoid  (error)      prism  (error)\n";
    std::cout << "  Q_abs_direct   " << std::setprecision(1) << std::setw(12) << ref_dir << " " << std::setw(12) << ell_dir << "  (" << percentError(ell_dir, ref_dir) << ") " << std::setw(10) << pri_dir << "  ("
              << percentError(pri_dir, ref_dir) << ")\n";
    std::cout << "  Q_abs_diffuse  " << std::setw(12) << ref_dif << " " << std::setw(12) << ell_dif << "  (" << percentError(ell_dif, ref_dif) << ") " << std::setw(10) << pri_dif << "  ("
              << percentError(pri_dif, ref_dif) << ")\n";

    return 0;
}
