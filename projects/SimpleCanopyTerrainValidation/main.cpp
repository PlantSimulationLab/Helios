// SimpleCanopyTerrainValidation
//
// simplecanopy on uneven terrain, compared with the leaf-resolved radiation plug-in.
//
// The terrain is a triangulated height field z(x, y) = slope·x + A·sin(2πx/λ)·cos(2πy/λ), extending
// well beyond the plants, which are built at the terrain height under each trunk (leaves only).
// Leaves and ground are black; the sky is isotropic over the upper hemisphere. For one sun direction
// the absorbed direct and diffuse radiation and the sunlit leaf-area fraction of every plant are
// compared, for simplecanopy with the terrain (setTerrain) and with the default flat ground.
//
// Usage:
//   ./SimpleCanopyTerrainValidation model age_days nx ny spacing [slope_deg=10] [amplitude=1.5]
//                                   [wavelength=20] [sun_zenith_deg=50] [sun_azimuth_deg=90] [seed=1]
//                                   [rho_leaf=0] [tau_leaf=0] [rho_soil=0]
//   The slope rises towards +x; azimuth is the compass bearing of the sun (90 = east, the +x side).
//   With rho_soil > 0 the reference is also run over a black ground (same launch), and the
//   difference, the absorbed soil-reflected radiation, is compared with simplecanopy's Q_abs_soil,
//   from the terrain and from the flat-ground default (ground area = the terrain's plan area).

#include "PlantArchitecture.h"
#include "RadiationModel.h"
#include "SimpleCanopyModel.h"

#include <iomanip>
#include <iostream>

using namespace helios;

namespace {

struct PlantFluxes {
    double Q_direct = 0.0;
    double Q_diffuse = 0.0;
    double f_sun = 0.0;
    double Q_soil = 0.0;  // absorbed soil-reflected radiation
};

std::string percentError(double value, double reference) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(1) << std::showpos << 100.0 * (value - reference) / reference << "%";
    return out.str();
}

} // namespace

int main(int argc, char **argv) {

    if (argc < 6) {
        std::cerr << "Usage: " << argv[0] << " model age_days nx ny spacing [slope_deg=10] [amplitude=1.5] [wavelength=20] [sun_zenith_deg=50] [sun_azimuth_deg=90] [seed=1] [rho_leaf=0] [tau_leaf=0] [rho_soil=0]\n";
        return 1;
    }
    const std::string model = argv[1];
    const float age_days = std::stof(argv[2]);
    const int2 plant_count = make_int2(std::stoi(argv[3]), std::stoi(argv[4]));
    const float spacing = std::stof(argv[5]);
    const float slope = std::tan(deg2rad((argc > 6) ? std::stof(argv[6]) : 10.f));
    const float amplitude = (argc > 7) ? std::stof(argv[7]) : 1.5f;
    const float wavelength = (argc > 8) ? std::stof(argv[8]) : 20.f;
    const float sun_zenith = deg2rad((argc > 9) ? std::stof(argv[9]) : 50.f);
    const float sun_azimuth = deg2rad((argc > 10) ? std::stof(argv[10]) : 90.f);
    const uint seed = (argc > 11) ? uint(std::stoul(argv[11])) : 1u;
    const float rho_leaf = (argc > 12) ? std::stof(argv[12]) : 0.f;
    const float tau_leaf = (argc > 13) ? std::stof(argv[13]) : 0.f;
    const float rho_soil = (argc > 14) ? std::stof(argv[14]) : 0.f;
    const bool scattering = rho_leaf > 0.f || tau_leaf > 0.f || rho_soil > 0.f;

    const float Q0_direct = 800.f;   // perpendicular to the sun
    const float Q0_diffuse = 200.f;  // on a horizontal surface
    const vec3 sun_dir = make_vec3(std::sin(sun_zenith) * std::sin(sun_azimuth), std::sin(sun_zenith) * std::cos(sun_azimuth), std::cos(sun_zenith));

    auto terrainHeight = [&](float x, float y) {
        return slope * x + amplitude * std::sin(2.f * float(M_PI) * x / wavelength) * std::cos(2.f * float(M_PI) * y / wavelength);
    };

    Context context;
    context.seedRandomGenerator(seed);

    // Terrain: a height field extending 25 m beyond the plants, in 1 m cells of two triangles.
    const float half_extent = 0.5f * spacing * float(std::max(plant_count.x, plant_count.y)) + 25.f;
    const int cells = int(std::ceil(2.f * half_extent));
    const float cell = 2.f * half_extent / float(cells);
    std::vector<uint> terrain_UUIDs;
    for (int i = 0; i < cells; ++i) {
        for (int j = 0; j < cells; ++j) {
            const float x0 = -half_extent + float(i) * cell, y0 = -half_extent + float(j) * cell;
            const vec3 v00 = make_vec3(x0, y0, terrainHeight(x0, y0));
            const vec3 v10 = make_vec3(x0 + cell, y0, terrainHeight(x0 + cell, y0));
            const vec3 v01 = make_vec3(x0, y0 + cell, terrainHeight(x0, y0 + cell));
            const vec3 v11 = make_vec3(x0 + cell, y0 + cell, terrainHeight(x0 + cell, y0 + cell));
            terrain_UUIDs.push_back(context.addTriangle(v00, v10, v11));
            terrain_UUIDs.push_back(context.addTriangle(v00, v11, v01));
        }
    }
    context.setPrimitiveData(terrain_UUIDs, "twosided_flag", uint(0));

    // Plants at the terrain height under each trunk, leaves only.
    PlantArchitecture plantarchitecture(&context);
    plantarchitecture.disableMessages();
    plantarchitecture.loadPlantModelFromLibrary(model);
    std::vector<uint> plantIDs;
    for (int i = 0; i < plant_count.x; ++i) {
        for (int j = 0; j < plant_count.y; ++j) {
            const float x = (float(i) - 0.5f * float(plant_count.x - 1)) * spacing;
            const float y = (float(j) - 0.5f * float(plant_count.y - 1)) * spacing;
            plantIDs.push_back(plantarchitecture.buildPlantInstanceFromLibrary(make_vec3(x, y, terrainHeight(x, y)), age_days));
        }
    }
    std::vector<std::vector<uint>> leaf_UUIDs(plantIDs.size());
    for (size_t p = 0; p < plantIDs.size(); ++p) {
        const std::vector<uint> leaf_objIDs = plantarchitecture.getPlantLeafObjectIDs(plantIDs[p]);
        leaf_UUIDs[p] = context.getObjectPrimitiveUUIDs(leaf_objIDs);
        const std::set<uint> leaf_set(leaf_objIDs.begin(), leaf_objIDs.end());
        std::vector<uint> nonleaf_objIDs;
        for (uint objID : plantarchitecture.getAllPlantObjectIDs(plantIDs[p])) {
            if (leaf_set.count(objID) == 0 && context.doesObjectExist(objID)) {
                nonleaf_objIDs.push_back(objID);
            }
        }
        context.deleteObject(nonleaf_objIDs);
    }

    std::cout << "Model " << model << ", " << plant_count.x << " x " << plant_count.y << " plants at " << spacing << " m on terrain with slope " << rad2deg(std::atan(slope)) << " deg rising to +x and "
              << amplitude << " m undulations of wavelength " << wavelength << " m; sun zenith " << rad2deg(sun_zenith) << " deg, azimuth " << rad2deg(sun_azimuth) << " deg. " << terrain_UUIDs.size()
              << " terrain triangles, " << context.getPrimitiveCount() << " primitives.\n";

    // ============================================================
    // Leaf-resolved reference
    // ============================================================
    // Bands "direct" and "diffuse" over the reflecting ground; with soil reflection also "direct_black"
    // and "diffuse_black" over a black ground, for the soil-reflected part.
    std::vector<std::string> bands = {"direct", "diffuse"};
    if (rho_soil > 0.f) {
        bands.push_back("direct_black");
        bands.push_back("diffuse_black");
    }
    std::vector<uint> all_leaves;
    for (const std::vector<uint> &plant_leaves : leaf_UUIDs) {
        all_leaves.insert(all_leaves.end(), plant_leaves.begin(), plant_leaves.end());
    }
    for (const std::string &band : bands) {
        context.setPrimitiveData(all_leaves, ("reflectivity_" + band).c_str(), rho_leaf);
        context.setPrimitiveData(all_leaves, ("transmissivity_" + band).c_str(), tau_leaf);
        context.setPrimitiveData(terrain_UUIDs, ("reflectivity_" + band).c_str(), (band.find("black") == std::string::npos) ? rho_soil : 0.f);
    }
    std::vector<PlantFluxes> reference(plantIDs.size());
    {
        RadiationModel radiation(&context);
        radiation.disableMessages();
        const uint sun_source = radiation.addCollimatedRadiationSource(sun_dir);
        for (const std::string &band : bands) {
            const bool direct_band = band.rfind("direct", 0) == 0;
            radiation.addRadiationBand(band);
            radiation.disableEmission(band);
            radiation.setSourceFlux(sun_source, band, direct_band ? Q0_direct : 0.f);
            radiation.setDiffuseRadiationFlux(band, direct_band ? 0.f : Q0_diffuse);
            radiation.setScatteringDepth(band, scattering ? 4 : 0);
            radiation.setDirectRayCount(band, 100);
            radiation.setDiffuseRayCount(band, direct_band ? (scattering ? 300 : 100) : 1000);
        }
        radiation.updateGeometry();
        radiation.runBand(bands);

        for (size_t p = 0; p < plantIDs.size(); ++p) {
            double area_total = 0.0, sunlit_area = 0.0;
            for (uint UUID : leaf_UUIDs[p]) {
                const double area = context.getPrimitiveArea(UUID);
                float direct = 0.f, diffuse = 0.f;
                context.getPrimitiveData(UUID, "radiation_flux_direct", direct);
                context.getPrimitiveData(UUID, "radiation_flux_diffuse", diffuse);
                reference[p].Q_direct += double(direct) * area;
                reference[p].Q_diffuse += double(diffuse) * area;
                if (rho_soil > 0.f) {
                    float direct_black = 0.f, diffuse_black = 0.f;
                    context.getPrimitiveData(UUID, "radiation_flux_direct_black", direct_black);
                    context.getPrimitiveData(UUID, "radiation_flux_diffuse_black", diffuse_black);
                    reference[p].Q_soil += double(direct + diffuse - direct_black - diffuse_black) * area;
                }
                const float unshaded = std::fabs(context.getPrimitiveNormal(UUID) * sun_dir) * Q0_direct;
                if (unshaded > 1e-6f && direct > 0.5f * (1.f - rho_leaf - tau_leaf) * unshaded) {
                    sunlit_area += area;
                }
                area_total += area;
            }
            reference[p].f_sun = sunlit_area / area_total;
        }
    }

    // ============================================================
    // simplecanopy with and without the terrain
    // ============================================================
    auto runSimpleCanopy = [&](bool with_terrain) {
        SimpleCanopyModel simplecanopy(&context, &plantarchitecture);
        simplecanopy.disableMessages();
        simplecanopy.fitCrownEnvelopes(plantIDs, EnvelopeShape::ELLIPSOID);
        simplecanopy.setSamplingMode(SamplingMode::CANOPY_WIDE);
        simplecanopy.setCanopyWideRays(1000000);
        simplecanopy.setCanopyWideDiffuseRays(100000);
        simplecanopy.setDiffuseQuadrature(9, 12);
        if (with_terrain) {
            simplecanopy.setTerrain(terrain_UUIDs);
        } else {
            simplecanopy.setGroundArea(4.f * half_extent * half_extent);
        }
        simplecanopy.setBand("PAR", rho_leaf, tau_leaf, rho_soil);
        simplecanopy.run("PAR", sun_dir, Q0_direct, Q0_diffuse);
        std::vector<PlantFluxes> result(plantIDs.size());
        for (size_t p = 0; p < plantIDs.size(); ++p) {
            const CrownResult crown = simplecanopy.getCrownResult(plantIDs[p]);
            result[p] = {crown.Q_abs_direct, crown.Q_abs_diffuse, crown.f_sun, crown.Q_abs_soil};
        }
        return result;
    };
    const std::vector<PlantFluxes> with_terrain = runSimpleCanopy(true);
    const std::vector<PlantFluxes> flat_ground = runSimpleCanopy(false);

    // ============================================================
    // Report
    // ============================================================
    std::cout << std::fixed << "\n  plant   base z |  direct (W): reference  terrain (error)  flat (error) |  diffuse (W): reference  terrain (error)  flat (error) |  f_sun: reference terrain flat\n";
    PlantFluxes reference_total, terrain_total, flat_total;
    for (size_t p = 0; p < plantIDs.size(); ++p) {
        const PlantFluxes &r = reference[p], &t = with_terrain[p], &f = flat_ground[p];
        std::cout << "  " << std::setw(5) << plantIDs[p] << "  " << std::setw(6) << std::setprecision(2) << plantarchitecture.getPlantBasePosition(plantIDs[p]).z << " | " << std::setprecision(1) << std::setw(10) << r.Q_direct
                  << std::setw(9) << t.Q_direct << " (" << percentError(t.Q_direct, r.Q_direct) << ")" << std::setw(8) << f.Q_direct << " (" << percentError(f.Q_direct, r.Q_direct) << ") | " << std::setw(10) << r.Q_diffuse
                  << std::setw(9) << t.Q_diffuse << " (" << percentError(t.Q_diffuse, r.Q_diffuse) << ")" << std::setw(8) << f.Q_diffuse << " (" << percentError(f.Q_diffuse, r.Q_diffuse) << ") |  " << std::setprecision(3)
                  << r.f_sun << "  " << t.f_sun << "  " << f.f_sun << "\n";
        reference_total.Q_direct += r.Q_direct;
        reference_total.Q_diffuse += r.Q_diffuse;
        terrain_total.Q_direct += t.Q_direct;
        terrain_total.Q_diffuse += t.Q_diffuse;
        flat_total.Q_direct += f.Q_direct;
        flat_total.Q_diffuse += f.Q_diffuse;
    }
    std::cout << "\nCanopy totals (W)   reference   terrain (error)   flat ground (error)\n";
    std::cout << "  direct   " << std::setprecision(1) << std::setw(12) << reference_total.Q_direct << std::setw(10) << terrain_total.Q_direct << " (" << percentError(terrain_total.Q_direct, reference_total.Q_direct) << ")"
              << std::setw(10) << flat_total.Q_direct << " (" << percentError(flat_total.Q_direct, reference_total.Q_direct) << ")\n";
    std::cout << "  diffuse  " << std::setw(12) << reference_total.Q_diffuse << std::setw(10) << terrain_total.Q_diffuse << " (" << percentError(terrain_total.Q_diffuse, reference_total.Q_diffuse) << ")"
              << std::setw(10) << flat_total.Q_diffuse << " (" << percentError(flat_total.Q_diffuse, reference_total.Q_diffuse) << ")\n";
    if (rho_soil > 0.f) {
        // The reference's direct and diffuse include soil-reflected radiation; compare the totals.
        std::cout << "\nSoil-reflected radiation absorbed by the leaves (W): reference | terrain (error) | flat ground (error)\n";
        double reference_soil = 0.0, terrain_soil = 0.0, flat_soil = 0.0, reference_all = 0.0, terrain_all = 0.0, flat_all = 0.0;
        for (size_t p = 0; p < plantIDs.size(); ++p) {
            const PlantFluxes &r = reference[p], &t = with_terrain[p], &f = flat_ground[p];
            std::cout << "  " << std::setw(5) << plantIDs[p] << "  " << std::setprecision(1) << std::setw(8) << r.Q_soil << " | " << std::setw(8) << t.Q_soil << " (" << percentError(t.Q_soil, r.Q_soil) << ") | " << std::setw(8)
                      << f.Q_soil << " (" << percentError(f.Q_soil, r.Q_soil) << ")\n";
            reference_soil += r.Q_soil;
            terrain_soil += t.Q_soil;
            flat_soil += f.Q_soil;
            reference_all += r.Q_direct + r.Q_diffuse;
            terrain_all += t.Q_direct + t.Q_diffuse + t.Q_soil;
            flat_all += f.Q_direct + f.Q_diffuse + f.Q_soil;
        }
        std::cout << "  total  " << std::setw(8) << reference_soil << " | " << std::setw(8) << terrain_soil << " (" << percentError(terrain_soil, reference_soil) << ") | " << std::setw(8) << flat_soil << " ("
                  << percentError(flat_soil, reference_soil) << ")\n";
        std::cout << "All absorbed radiation (W): reference " << reference_all << ", terrain " << terrain_all << " (" << percentError(terrain_all, reference_all) << "), flat ground " << flat_all << " ("
                  << percentError(flat_all, reference_all) << ")\n";
    }
    return 0;
}
