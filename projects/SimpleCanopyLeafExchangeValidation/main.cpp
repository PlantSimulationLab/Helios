// SimpleCanopyLeafExchangeValidation
//
// Per-plant photosynthesis, transpiration and leaf temperature from simplecanopy's sunlit and
// shaded proxy leaves, compared with the same leaf-level plug-ins run on every leaf.
//
// Both pipelines use the same plants, weather and leaf models:
//   - boundary-layer conductance (Pohlhausen), stomatal conductance (BMF, default coefficients),
//     energy balance and photosynthesis (Farquhar, default coefficients);
//   - PAR and NIR with leaf and soil scattering, and longwave.
// The reference gets its radiation from the leaf-resolved radiation plug-in (PAR, NIR and an
// emitting LW band). simplecanopy runs PAR and NIR with its scattering model and its longwave
// estimate (runLongwave), writing absorbed flux per unit leaf area to two proxy leaves per plant,
// and the leaf-level plug-ins are run on the proxies only. Stomatal conductance, energy balance and
// longwave are iterated three times in both.
//
// A light-only diagnostic follows: with temperature and conductances held fixed, the photosynthesis
// light response A(Q) is tabulated on probe patches, and canopy photosynthesis is computed from it
// leaf by leaf (exact), with the reference leaves lumped into sunlit and shaded classes or into
// light bins, with simplecanopy's sunlit and shaded classes, and with a sunlit-leaf light PDF built
// from the crown's leaf normals (the absorption kernel of Bailey, AFM 2021 presentation).
//
// The canopy is periodic, sun at the equinox at the equator (as in SimpleCanopyDiurnalValidation),
// rows along y, leaves only.
//
// Usage:
//   ./SimpleCanopyLeafExchangeValidation model age_days nx ny row_spacing plant_spacing [hour=12] [row_bearing_deg=0] [seed=1] [leaf_subdivisions=0] [hedge_half_width=0] [hedge_top=0] [ground_dT=0]
// ground_dT sets the ground surface temperature relative to the air (K); simplecanopy's longwave is then
// run both with the ground as its own longwave source and with the ground lumped with the leaves (one
// surroundings temperature), for comparison.
// hedge_half_width, hedge_top > 0 hedge the rows: every leaf with any part farther than hedge_half_width (m)
// from its plant's row line, or higher than hedge_top (m), is removed, as by a hedging cut of the
// canopy walls and top.
// leaf_subdivisions > 0 replaces the library's leaf subdivision count (elements per leaf = its square):
// with too few elements per leaf, partly shaded leaves average their light and the leaf-resolved
// photosynthesis is biased high (Bailey and Kent 2021, in silico Plants 3:diab023).

#include "BoundaryLayerConductanceModel.h"
#include "EnergyBalanceModel.h"
#include "PhotosynthesisModel.h"
#include "PlantArchitecture.h"
#include "RadiationModel.h"
#include "SimpleCanopyModel.h"
#include "StomatalConductanceModel.h"

#include <iomanip>
#include <iostream>

using namespace helios;

namespace {

// Moves every plant primitive whose centroid lies outside the periodic unit cell [-Lx/2, Lx/2] x
// [-Ly/2, Ly/2] back into it by whole periods, so that the radiation plug-in's periodic domain (the
// bounding box of all geometry) matches the plant layout.
void wrapPrimitivesIntoCell(Context &context, const std::vector<uint> &UUIDs, float Lx, float Ly) {
    for (uint UUID : UUIDs) {
        const std::vector<vec3> vertices = context.getPrimitiveVertices(UUID);
        vec3 centroid = make_vec3(0.f, 0.f, 0.f);
        for (const vec3 &vertex : vertices) {
            centroid = centroid + vertex;
        }
        centroid = centroid / float(vertices.size());
        const vec3 shift = make_vec3(-Lx * std::round(centroid.x / Lx), -Ly * std::round(centroid.y / Ly), 0.f);
        if (shift.x != 0.f || shift.y != 0.f) {
            context.translatePrimitive(UUID, shift);
        }
    }
}

// Clear-sky direct normal irradiance (Meinel and Meinel 1976), W/m^2.
float directNormalIrradiance(float zenith_rad) {
    const float air_mass = 1.f / std::cos(zenith_rad);
    return 1361.f * std::pow(0.7f, std::pow(air_mass, 0.678f));
}

struct PlantExchange {
    double leaf_area = 0.0;
    double net_photosynthesis = 0.0;  // umol/s
    double transpiration = 0.0;       // mol/s
    double temperature = 0.0;         // K, leaf-area weighted
    double absorbed_shortwave = 0.0;  // W, PAR + NIR
};

// Weighted one-dimensional k-means (Lloyd's algorithm). Returns the weighted mean and total weight
// of each of the k clusters of the (value, weight) pairs.
std::vector<std::pair<double, double>> kMeans1D(std::vector<std::pair<double, double>> values, int k) {
    std::sort(values.begin(), values.end());
    double total_weight = 0.0;
    for (const auto &value : values) {
        total_weight += value.second;
    }
    std::vector<double> centers(k);
    {
        double cumulative = 0.0;
        int next = 0;
        for (const auto &value : values) {
            cumulative += value.second;
            while (next < k && cumulative >= (next + 0.5) / k * total_weight) {
                centers[next++] = value.first;
            }
        }
        while (next < k) {
            centers[next++] = values.back().first;
        }
    }
    std::vector<std::pair<double, double>> clusters(k);
    for (int iteration = 0; iteration < 100; ++iteration) {
        std::vector<double> sum(k, 0.0), weight(k, 0.0);
        for (const auto &value : values) {
            int nearest = 0;
            for (int c = 1; c < k; ++c) {
                if (std::fabs(value.first - centers[c]) < std::fabs(value.first - centers[nearest])) {
                    nearest = c;
                }
            }
            sum[nearest] += value.first * value.second;
            weight[nearest] += value.second;
        }
        for (int c = 0; c < k; ++c) {
            if (weight[c] > 0.0) {
                centers[c] = sum[c] / weight[c];
            }
            clusters[c] = {centers[c], weight[c]};
        }
    }
    return clusters;
}

std::string percentError(double value, double reference) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(1) << std::showpos << 100.0 * (value - reference) / reference << "%";
    return out.str();
}

} // namespace

int main(int argc, char **argv) {

    if (argc < 7) {
        std::cerr << "Usage: " << argv[0] << " model age_days nx ny row_spacing plant_spacing [hour=12] [row_bearing_deg=0] [seed=1] [leaf_subdivisions=0] [hedge_half_width=0] [hedge_top=0] [ground_dT=0]\n";
        return 1;
    }
    const std::string model = argv[1];
    const float age_days = std::stof(argv[2]);
    const int2 plant_count = make_int2(std::stoi(argv[3]), std::stoi(argv[4]));
    const float row_spacing = std::stof(argv[5]);
    const float plant_spacing = std::stof(argv[6]);
    const int hour = (argc > 7) ? std::stoi(argv[7]) : 12;
    const float row_bearing_deg = (argc > 8) ? std::stof(argv[8]) : 0.f;
    const uint seed = (argc > 9) ? uint(std::stoul(argv[9])) : 1u;
    const uint leaf_subdivisions = (argc > 10) ? uint(std::stoul(argv[10])) : 0u;
    const float hedge_half_width = (argc > 11) ? std::stof(argv[11]) : 0.f;
    const float hedge_top = (argc > 12) ? std::stof(argv[12]) : 0.f;
    const float ground_dT = (argc > 13) ? std::stof(argv[13]) : 0.f;

    // Weather and optical properties.
    const float air_temperature = 303.f;
    const float air_humidity = 0.4f;
    const float wind_speed = 2.f;
    const float air_CO2 = 400.f;
    const float diffuse_shortwave = 100.f;  // on a horizontal surface, W/m^2
    const float PAR_fraction = 0.46f;
    const float rho_PAR = 0.10f, tau_PAR = 0.05f, rho_soil_PAR = 0.15f;
    const float rho_NIR = 0.45f, tau_NIR = 0.40f, rho_soil_NIR = 0.30f;
    const float leaf_emissivity = 0.97f;
    const float ground_emissivity = 0.95f;
    const float sky_emissivity = 0.8f;
    const float sigma = 5.670374e-8f;
    const float sky_longwave = sky_emissivity * sigma * std::pow(air_temperature, 4.f);
    const int iterations = 3;

    // Sun at the equinox at the equator; rows along y with compass bearing row_bearing_deg.
    const float hour_angle_deg = 15.f * float(hour - 12);
    const float zenith = deg2rad(std::fabs(hour_angle_deg));
    const float relative_bearing = deg2rad(((hour < 12) ? 90.f : 270.f) - row_bearing_deg);
    const vec3 sun_dir = make_vec3(std::sin(zenith) * std::sin(relative_bearing), std::sin(zenith) * std::cos(relative_bearing), std::cos(zenith));
    const float DNI = directNormalIrradiance(zenith);
    const float PAR_direct = PAR_fraction * DNI, NIR_direct = (1.f - PAR_fraction) * DNI;
    const float PAR_diffuse = PAR_fraction * diffuse_shortwave, NIR_diffuse = (1.f - PAR_fraction) * diffuse_shortwave;

    const vec2 spacing_xy = make_vec2(row_spacing, plant_spacing);
    const float footprint_Lx = float(plant_count.x) * row_spacing;
    const float footprint_Ly = float(plant_count.y) * plant_spacing;

    std::cout << "Model " << model << ", age " << age_days << " d, " << plant_count.x << " rows x " << plant_count.y << " plants at " << row_spacing << " x " << plant_spacing << " m, hour " << hour
              << ", rows at bearing " << row_bearing_deg << " deg, seed " << seed << ".\n";
    std::cout << "Sun zenith " << rad2deg(zenith) << " deg; PAR " << PAR_direct << " + " << PAR_diffuse << ", NIR " << NIR_direct << " + " << NIR_diffuse << " W/m^2 (direct normal + diffuse), sky LW "
              << sky_longwave << " W/m^2.\n";

    // ============================================================
    // Plants (leaves only) and ground
    // ============================================================
    Context context;
    context.seedRandomGenerator(seed);
    PlantArchitecture plantarchitecture(&context);
    plantarchitecture.disableMessages();
    plantarchitecture.loadPlantModelFromLibrary(model);
    if (leaf_subdivisions > 0) {
        std::map<std::string, ShootParameters> shoot_parameters = plantarchitecture.getCurrentShootParameters();
        for (auto &shoot : shoot_parameters) {
            shoot.second.phytomer_parameters.leaf.prototype.subdivisions = leaf_subdivisions;
        }
        plantarchitecture.updateCurrentShootParameters(shoot_parameters);
        std::cout << "Leaves subdivided into " << leaf_subdivisions << " x " << leaf_subdivisions << " elements.\n";
    }
    std::map<std::string, float> build_parameters;
    if (model.rfind("grapevine", 0) == 0) {
        build_parameters["vine_spacing"] = plant_spacing;
    }
    const std::vector<uint> plantIDs = plantarchitecture.buildPlantCanopyFromLibrary(nullorigin, spacing_xy, plant_count, age_days, 1.f, build_parameters);

    // Hedging: remove the leaves that a cut of the canopy walls and top would take.
    if (hedge_half_width > 0.f || hedge_top > 0.f) {
        double area_before = 0.0, area_removed = 0.0;
        for (uint plantID : plantIDs) {
            const float row_x = plantarchitecture.getPlantBasePosition(plantID).x;
            std::vector<uint> cut_objIDs;
            for (uint objID : plantarchitecture.getPlantLeafObjectIDs(plantID)) {
                bool outside = false;
                for (uint UUID : context.getObjectPrimitiveUUIDs(objID)) {
                    for (const vec3 &vertex : context.getPrimitiveVertices(UUID)) {
                        if ((hedge_half_width > 0.f && std::fabs(vertex.x - row_x) > hedge_half_width) || (hedge_top > 0.f && vertex.z > hedge_top)) {
                            outside = true;
                        }
                    }
                }
                const double area = context.getObjectArea(objID);
                area_before += area;
                if (outside) {
                    area_removed += area;
                    cut_objIDs.push_back(objID);
                }
            }
            context.deleteObject(cut_objIDs);
        }
        std::cout << "Hedged to +/-" << hedge_half_width << " m across the row and " << hedge_top << " m high: removed " << std::setprecision(3) << 100.0 * area_removed / area_before << "% of the leaf area.\n";
    }

    std::vector<std::vector<uint>> leaf_UUIDs(plantIDs.size());
    std::vector<uint> all_leaves;
    for (size_t p = 0; p < plantIDs.size(); ++p) {
        std::vector<uint> leaf_objIDs = plantarchitecture.getPlantLeafObjectIDs(plantIDs[p]);
        leaf_objIDs.erase(std::remove_if(leaf_objIDs.begin(), leaf_objIDs.end(), [&](uint objID) { return !context.doesObjectExist(objID); }), leaf_objIDs.end());
        leaf_UUIDs[p] = context.getObjectPrimitiveUUIDs(leaf_objIDs);
        all_leaves.insert(all_leaves.end(), leaf_UUIDs[p].begin(), leaf_UUIDs[p].end());
        const std::set<uint> leaf_set(leaf_objIDs.begin(), leaf_objIDs.end());
        std::vector<uint> nonleaf_objIDs;
        for (uint objID : plantarchitecture.getAllPlantObjectIDs(plantIDs[p])) {
            if (leaf_set.count(objID) == 0 && context.doesObjectExist(objID)) {
                nonleaf_objIDs.push_back(objID);
            }
        }
        context.deleteObject(nonleaf_objIDs);
    }

    const std::vector<uint> ground_UUIDs = context.addTile(nullorigin, make_vec2(footprint_Lx, footprint_Ly), nullrotation, make_int2(10, 10));
    context.setPrimitiveData(ground_UUIDs, "twosided_flag", uint(0));
    context.setPrimitiveData(ground_UUIDs, "reflectivity_PAR", rho_soil_PAR);
    context.setPrimitiveData(ground_UUIDs, "reflectivity_NIR", rho_soil_NIR);
    context.setPrimitiveData(ground_UUIDs, "emissivity_LW", ground_emissivity);
    context.setPrimitiveData(ground_UUIDs, "reflectivity_LW", 1.f - ground_emissivity);
    const float ground_temperature = air_temperature + ground_dT;
    context.setPrimitiveData(ground_UUIDs, "temperature", ground_temperature);

    context.setPrimitiveData(all_leaves, "reflectivity_PAR", rho_PAR);
    context.setPrimitiveData(all_leaves, "transmissivity_PAR", tau_PAR);
    context.setPrimitiveData(all_leaves, "reflectivity_NIR", rho_NIR);
    context.setPrimitiveData(all_leaves, "transmissivity_NIR", tau_NIR);
    context.setPrimitiveData(all_leaves, "emissivity_LW", leaf_emissivity);
    context.setPrimitiveData(all_leaves, "reflectivity_LW", 1.f - leaf_emissivity);

    auto setLeafInputs = [&](const std::vector<uint> &UUIDs) {
        context.setPrimitiveData(UUIDs, "air_temperature", air_temperature);
        context.setPrimitiveData(UUIDs, "air_humidity", air_humidity);
        context.setPrimitiveData(UUIDs, "wind_speed", wind_speed);
        context.setPrimitiveData(UUIDs, "air_CO2", air_CO2);
        context.setPrimitiveData(UUIDs, "temperature", air_temperature);
    };
    setLeafInputs(all_leaves);

    double leaf_area_total = 0.0;
    for (uint UUID : all_leaves) {
        leaf_area_total += context.getPrimitiveArea(UUID);
    }
    std::cout << "Leaf area index " << std::setprecision(3) << leaf_area_total / double(footprint_Lx * footprint_Ly) << ", " << all_leaves.size() << " leaf primitives.\n";

    // simplecanopy fits its envelopes to whole plants, before they are wrapped into the cell.
    SimpleCanopyModel simplecanopy(&context, &plantarchitecture);
    simplecanopy.disableMessages();
    simplecanopy.fitCrownEnvelopes(plantIDs, EnvelopeShape::ELLIPSOID);
    simplecanopy.setSamplingMode(SamplingMode::CANOPY_WIDE);
    simplecanopy.setCanopyWideRays(1000000);
    simplecanopy.setCanopyWideDiffuseRays(100000);
    simplecanopy.setDiffuseQuadrature(9, 12);
    simplecanopy.setLateralBC(LateralBC::PERIODIC);
    simplecanopy.setCanopyFootprint(footprint_Lx, footprint_Ly);
    simplecanopy.setBand("PAR", rho_PAR, tau_PAR, rho_soil_PAR);
    simplecanopy.setBand("NIR", rho_NIR, tau_NIR, rho_soil_NIR);

    wrapPrimitivesIntoCell(context, all_leaves, footprint_Lx, footprint_Ly);

    BLConductanceModel boundarylayer(&context);
    boundarylayer.disableMessages();
    StomatalConductanceModel stomatal(&context);
    stomatal.disableMessages();
    EnergyBalanceModel energybalance(&context);
    energybalance.disableMessages();
    energybalance.addRadiationBand(std::vector<std::string>{"PAR", "NIR", "LW"});
    PhotosynthesisModel photosynthesis(&context);
    photosynthesis.disableMessages();

    // ============================================================
    // Leaf-resolved reference
    // ============================================================
    {
        RadiationModel radiation(&context);
        radiation.disableMessages();
        const uint sun_source = radiation.addCollimatedRadiationSource(sun_dir);
        // Black direct-only PAR band, to tell sunlit from shaded leaves.
        radiation.addRadiationBand("PARdir");
        radiation.disableEmission("PARdir");
        radiation.setSourceFlux(sun_source, "PARdir", PAR_direct);
        radiation.setDiffuseRadiationFlux("PARdir", 0.f);
        radiation.setScatteringDepth("PARdir", 0);
        radiation.setDirectRayCount("PARdir", 100);
        for (const char *band : {"PAR", "NIR"}) {
            radiation.addRadiationBand(band);
            radiation.disableEmission(band);
            radiation.setScatteringDepth(band, 4);
            radiation.setDirectRayCount(band, 100);
            radiation.setDiffuseRayCount(band, 300);
        }
        radiation.setSourceFlux(sun_source, "PAR", PAR_direct);
        radiation.setDiffuseRadiationFlux("PAR", PAR_diffuse);
        radiation.setSourceFlux(sun_source, "NIR", NIR_direct);
        radiation.setDiffuseRadiationFlux("NIR", NIR_diffuse);
        radiation.addRadiationBand("LW");
        radiation.setSourceFlux(sun_source, "LW", 0.f);
        radiation.setDiffuseRadiationFlux("LW", sky_longwave);
        radiation.setScatteringDepth("LW", 2);
        radiation.setDiffuseRayCount("LW", 300);
        radiation.enforcePeriodicBoundary("xy");
        radiation.updateGeometry();

        radiation.runBand(std::vector<std::string>{"PAR", "NIR", "PARdir"});
        for (int iteration = 0; iteration < iterations; ++iteration) {
            radiation.runBand("LW");
            boundarylayer.run(all_leaves);
            stomatal.run(all_leaves);
            energybalance.run(all_leaves);
        }
        photosynthesis.run(all_leaves);
    }

    struct ReferenceLeaf {
        float PAR;
        double area;
        bool sunlit;
    };
    std::vector<ReferenceLeaf> reference_leaves;
    std::vector<PlantExchange> reference(plantIDs.size());
    for (size_t p = 0; p < plantIDs.size(); ++p) {
        for (uint UUID : leaf_UUIDs[p]) {
            const double area = context.getPrimitiveArea(UUID);
            float A = 0.f, latent = 0.f, T = 0.f, PAR = 0.f, NIR = 0.f;
            context.getPrimitiveData(UUID, "net_photosynthesis", A);
            context.getPrimitiveData(UUID, "latent_flux", latent);
            context.getPrimitiveData(UUID, "temperature", T);
            context.getPrimitiveData(UUID, "radiation_flux_PAR", PAR);
            context.getPrimitiveData(UUID, "radiation_flux_NIR", NIR);
            reference[p].leaf_area += area;
            reference[p].net_photosynthesis += double(A) * area;
            reference[p].transpiration += double(latent) * area / 44000.0;
            reference[p].temperature += double(T) * area;
            reference[p].absorbed_shortwave += double(PAR + NIR) * area;
            float PAR_unscattered_direct = 0.f;
            context.getPrimitiveData(UUID, "radiation_flux_PARdir", PAR_unscattered_direct);
            const float unshaded = std::fabs(context.getPrimitiveNormal(UUID) * sun_dir) * PAR_direct;
            reference_leaves.push_back({PAR, area, unshaded > 1e-6f && PAR_unscattered_direct > 0.5f * unshaded});
        }
        reference[p].temperature /= reference[p].leaf_area;
    }

    // ============================================================
    // simplecanopy with proxy leaves
    // ============================================================
    simplecanopy.createProxyLeaves();
    const std::vector<uint> proxies = simplecanopy.getAllProxyLeafUUIDs();
    setLeafInputs(proxies);

    std::vector<PlantExchange> shortwave(plantIDs.size());
    simplecanopy.run("PAR", sun_dir, PAR_direct, PAR_diffuse);
    for (size_t p = 0; p < plantIDs.size(); ++p) {
        shortwave[p].absorbed_shortwave = simplecanopy.getCrownResult(plantIDs[p]).Q_abs_crown;
    }
    simplecanopy.run("NIR", sun_dir, NIR_direct, NIR_diffuse);
    for (size_t p = 0; p < plantIDs.size(); ++p) {
        shortwave[p].absorbed_shortwave += simplecanopy.getCrownResult(plantIDs[p]).Q_abs_crown;
    }

    // Leaf-level models on the proxies. With a separate ground, the ground is its own longwave source;
    // lumped, it is part of the surroundings at the leaves' mean temperature.
    auto runProxies = [&](bool separate_ground) {
        setLeafInputs(proxies);
        float surroundings_temperature = air_temperature;
        for (int iteration = 0; iteration < iterations; ++iteration) {
            if (separate_ground) {
                simplecanopy.runLongwave("LW", sun_dir, sky_longwave, surroundings_temperature, ground_temperature, leaf_emissivity, ground_emissivity);
            } else {
                simplecanopy.runLongwave("LW", sun_dir, sky_longwave, surroundings_temperature, surroundings_temperature, leaf_emissivity, 1.f);
            }
            boundarylayer.run(proxies);
            stomatal.run(proxies);
            energybalance.run(proxies);
            photosynthesis.run(proxies);
            // The leaves around a leaf are at the canopy's mean leaf temperature.
            double weighted_temperature = 0.0, area = 0.0;
            for (uint plantID : plantIDs) {
                const PlantLeafExchange exchange = simplecanopy.getPlantLeafExchange(plantID);
                weighted_temperature += double(exchange.mean_leaf_temperature) * exchange.leaf_area;
                area += exchange.leaf_area;
            }
            surroundings_temperature = float(weighted_temperature / area);
        }
        std::vector<PlantExchange> result = shortwave;
        for (size_t p = 0; p < plantIDs.size(); ++p) {
            const PlantLeafExchange exchange = simplecanopy.getPlantLeafExchange(plantIDs[p]);
            result[p].leaf_area = exchange.leaf_area;
            result[p].net_photosynthesis = exchange.net_photosynthesis;
            result[p].transpiration = exchange.transpiration;
            result[p].temperature = exchange.mean_leaf_temperature;
        }
        return result;
    };
    const std::vector<PlantExchange> lumped = runProxies(false);
    const std::vector<PlantExchange> modeled = runProxies(true);
    {
        double reference_T = 0.0, lumped_T = 0.0, modeled_T = 0.0, reference_E = 0.0, lumped_E = 0.0, modeled_E = 0.0;
        double reference_area = 0.0, model_area = 0.0;
        for (size_t p = 0; p < plantIDs.size(); ++p) {
            reference_T += reference[p].temperature * reference[p].leaf_area;
            lumped_T += lumped[p].temperature * lumped[p].leaf_area;
            modeled_T += modeled[p].temperature * modeled[p].leaf_area;
            reference_E += reference[p].transpiration;
            lumped_E += lumped[p].transpiration;
            modeled_E += modeled[p].transpiration;
            reference_area += reference[p].leaf_area;
            model_area += modeled[p].leaf_area;
        }
        reference_T /= reference_area;
        lumped_T /= model_area;
        modeled_T /= model_area;
        std::cout << "\nLongwave from the ground (ground " << ground_temperature << " K, air " << air_temperature << " K): mean leaf T reference " << std::fixed << std::setprecision(2) << reference_T
                  << " K | ground lumped with leaves " << lumped_T << " (" << std::showpos << lumped_T - reference_T << std::noshowpos << ") | ground separate " << modeled_T << " ("
                  << std::showpos << modeled_T - reference_T << std::noshowpos << ");  transpiration " << percentError(lumped_E, reference_E) << " | " << percentError(modeled_E, reference_E) << "\n";
    }

    // Proxy-leaf state of the first plant.
    {
        const ProxyLeaves proxy = simplecanopy.getProxyLeaves(plantIDs.front());
        std::cout << "\nProxy leaves of plant " << plantIDs.front() << " (sunlit / shaded):\n";
        for (const char *label : {"radiation_flux_PAR", "radiation_flux_NIR", "radiation_flux_LW", "boundarylayer_conductance", "moisture_conductance", "temperature", "net_photosynthesis", "latent_flux"}) {
            float sunlit = 0.f, shaded = 0.f;
            context.getPrimitiveData(proxy.sunlit_UUID, label, sunlit);
            context.getPrimitiveData(proxy.shaded_UUID, label, shaded);
            std::cout << "  " << std::setw(26) << label << "  " << std::setprecision(4) << sunlit << " / " << shaded << "\n";
        }
        std::cout << "  sunlit leaf area fraction " << std::setprecision(3) << simplecanopy.getCrownResult(plantIDs.front()).f_sun << "\n";
    }

    // ============================================================
    // Report
    // ============================================================
    std::cout << std::fixed << "\nPer plant: reference | simplecanopy (error)\n";
    std::cout << "  plant  shortwave absorbed (W)          net photosynthesis (umol/s)       transpiration (mmol/s)            mean leaf T (K)\n";
    PlantExchange reference_total, modeled_total;
    for (size_t p = 0; p < plantIDs.size(); ++p) {
        const PlantExchange &r = reference[p];
        const PlantExchange &m = modeled[p];
        std::cout << "  " << std::setw(5) << plantIDs[p] << "  " << std::setprecision(1) << std::setw(8) << r.absorbed_shortwave << " | " << std::setw(8) << m.absorbed_shortwave << " (" << percentError(m.absorbed_shortwave, r.absorbed_shortwave)
                  << ")    " << std::setw(8) << r.net_photosynthesis << " | " << std::setw(8) << m.net_photosynthesis << " (" << percentError(m.net_photosynthesis, r.net_photosynthesis) << ")    " << std::setprecision(2) << std::setw(7)
                  << 1000.0 * r.transpiration << " | " << std::setw(7) << 1000.0 * m.transpiration << " (" << percentError(m.transpiration, r.transpiration) << ")    " << std::setw(7) << r.temperature << " | " << std::setw(7)
                  << m.temperature << " (" << std::showpos << m.temperature - r.temperature << std::noshowpos << ")\n";
        reference_total.absorbed_shortwave += r.absorbed_shortwave;
        modeled_total.absorbed_shortwave += m.absorbed_shortwave;
        reference_total.net_photosynthesis += r.net_photosynthesis;
        modeled_total.net_photosynthesis += m.net_photosynthesis;
        reference_total.transpiration += r.transpiration;
        modeled_total.transpiration += m.transpiration;
        reference_total.temperature += r.temperature * r.leaf_area;
        modeled_total.temperature += m.temperature * m.leaf_area;
        reference_total.leaf_area += r.leaf_area;
        modeled_total.leaf_area += m.leaf_area;
    }
    std::cout << "\nCanopy totals: reference | simplecanopy (error)\n";
    std::cout << "  shortwave absorbed   " << std::setprecision(1) << reference_total.absorbed_shortwave << " | " << modeled_total.absorbed_shortwave << " W (" << percentError(modeled_total.absorbed_shortwave, reference_total.absorbed_shortwave) << ")\n";
    std::cout << "  net photosynthesis   " << reference_total.net_photosynthesis << " | " << modeled_total.net_photosynthesis << " umol/s (" << percentError(modeled_total.net_photosynthesis, reference_total.net_photosynthesis) << ")\n";
    std::cout << "  transpiration        " << std::setprecision(2) << 1000.0 * reference_total.transpiration << " | " << 1000.0 * modeled_total.transpiration << " mmol/s ("
              << percentError(modeled_total.transpiration, reference_total.transpiration) << ")\n";
    std::cout << "  mean leaf T          " << reference_total.temperature / reference_total.leaf_area << " | " << modeled_total.temperature / modeled_total.leaf_area << " K ("
              << std::showpos << modeled_total.temperature / modeled_total.leaf_area - reference_total.temperature / reference_total.leaf_area << std::noshowpos << ")\n";

    // ============================================================
    // Light-only diagnostic of the light aggregation
    // ============================================================
    {
        // Light response A(Q) at fixed temperature, conductances and CO2.
        float Q_max = 0.f;
        for (const ReferenceLeaf &leaf : reference_leaves) {
            Q_max = std::max(Q_max, leaf.PAR);
        }
        Q_max = std::max(Q_max, PAR_direct + PAR_diffuse) * 1.05f;
        const int N_curve = 401;
        std::vector<uint> probes;
        for (int i = 0; i < N_curve; ++i) {
            probes.push_back(context.addPatch(make_vec3(0.f, 0.f, -10.f), make_vec2(0.01f, 0.01f)));
        }
        for (int i = 0; i < N_curve; ++i) {
            context.setPrimitiveData(probes[i], "radiation_flux_PAR", Q_max * float(i) / float(N_curve - 1));
        }
        context.setPrimitiveData(probes, "temperature", air_temperature);
        context.setPrimitiveData(probes, "moisture_conductance", 0.3f);
        context.setPrimitiveData(probes, "boundarylayer_conductance", 1.5f);
        context.setPrimitiveData(probes, "air_CO2", air_CO2);
        photosynthesis.run(probes);
        std::vector<double> A_curve(N_curve);
        for (int i = 0; i < N_curve; ++i) {
            float A = 0.f;
            context.getPrimitiveData(probes[i], "net_photosynthesis", A);
            A_curve[i] = A;
        }
        auto lightResponse = [&](double Q) {
            const double x = std::min(std::max(Q / Q_max * (N_curve - 1), 0.0), double(N_curve - 1) - 1e-9);
            const int i = int(x);
            return A_curve[i] + (x - i) * (A_curve[i + 1] - A_curve[i]);
        };
        auto lumped = [&](const std::vector<std::pair<double, double>> &classes) {
            double A = 0.0;
            for (const auto &c : classes) {
                A += lightResponse(c.first) * c.second;
            }
            return A;
        };
        auto classMeans = [](const std::vector<std::pair<double, double>> &values) {
            double sum = 0.0, weight = 0.0;
            for (const auto &value : values) {
                sum += value.first * value.second;
                weight += value.second;
            }
            return std::make_pair(weight > 0.0 ? sum / weight : 0.0, weight);
        };

        // Reference: every leaf, and the leaves lumped.
        double A_exact = 0.0;
        std::vector<std::pair<double, double>> all_leaves_Q, sunlit_Q, shaded_Q;
        for (const ReferenceLeaf &leaf : reference_leaves) {
            A_exact += lightResponse(leaf.PAR) * leaf.area;
            all_leaves_Q.push_back({leaf.PAR, leaf.area});
            (leaf.sunlit ? sunlit_Q : shaded_Q).push_back({leaf.PAR, leaf.area});
        }
        const auto reference_sunlit = classMeans(sunlit_Q);
        const auto reference_shaded = classMeans(shaded_Q);

        // Bins placed where A(Q) is close to linear (Bailey, AFM 2021): split at the knee Q_k where the
        // initial slope meets the plateau, Q_k = A_max / (dA/dQ at Q = 0).
        double A_max = 0.0;
        for (double A : A_curve) {
            A_max = std::max(A_max, A);
        }
        const double initial_slope = (A_curve[2] - A_curve[0]) / (2.0 * Q_max / (N_curve - 1));
        const double Q_knee = A_max / initial_slope;
        auto binned = [&](const std::vector<std::pair<double, double>> &values, const std::vector<double> &edges) {
            std::vector<std::pair<double, double>> bins(edges.size() + 1, {0.0, 0.0});
            for (const auto &value : values) {
                size_t b = 0;
                while (b < edges.size() && value.first >= edges[b]) {
                    ++b;
                }
                bins[b].first += value.first * value.second;
                bins[b].second += value.second;
            }
            for (auto &bin : bins) {
                if (bin.second > 0.0) {
                    bin.first /= bin.second;
                }
            }
            return lumped(bins);
        };
        // simplecanopy: the proxies' classes, and a sunlit PDF from each crown's leaf normals.
        double A_sc_two = 0.0, A_sc_kernel = 0.0, A_sc_kernel_two_bins = 0.0, A_sc_kernel_three_bins = 0.0;
        // Closed-form kernels (Bailey, AFM 2021): sunlit leaves as above; shaded leaves with the 1D diffuse
        // profile Q = q_top·exp(−x·l), l uniform in [0, 1] (log-uniform PDF), q_top = zeta·Q0,diffuse the
        // absorption of a leaf at the top of the canopy, and x set so the mean equals the shaded proxy's flux.
        double A_closed_exact = 0.0, A_closed_three_bins = 0.0;
        double sc_sunlit_area = 0.0;
        const float zeta = 1.f - rho_PAR - tau_PAR;
        for (size_t p = 0; p < plantIDs.size(); ++p) {
            const PlantLeafExchange exchange = simplecanopy.getPlantLeafExchange(plantIDs[p]);
            const ProxyLeaves proxy = simplecanopy.getProxyLeaves(plantIDs[p]);
            float Q_sunlit = 0.f, Q_shaded = 0.f;
            context.getPrimitiveData(proxy.sunlit_UUID, "radiation_flux_PAR", Q_sunlit);
            context.getPrimitiveData(proxy.shaded_UUID, "radiation_flux_PAR", Q_shaded);
            const double sunlit_area = exchange.sunlit_leaf_area;
            const double shaded_area = exchange.leaf_area - sunlit_area;
            sc_sunlit_area += sunlit_area;
            A_sc_two += lightResponse(Q_sunlit) * sunlit_area + lightResponse(Q_shaded) * shaded_area;

            // Sunlit leaf j absorbs zeta·Q0·|n_j·s| of unscattered beam plus the sunlit leaves' common
            // diffuse and scattered share, Q_sunlit − zeta·Q0·G.
            double G = 0.0, area = 0.0;
            for (uint UUID : leaf_UUIDs[p]) {
                const double a = context.getPrimitiveArea(UUID);
                G += a * std::fabs(context.getPrimitiveNormal(UUID) * sun_dir);
                area += a;
            }
            G /= area;
            const double common = Q_sunlit - zeta * PAR_direct * G;
            std::vector<std::pair<double, double>> kernel;
            for (uint UUID : leaf_UUIDs[p]) {
                const double a = context.getPrimitiveArea(UUID) / area * sunlit_area;
                kernel.push_back({common + zeta * PAR_direct * std::fabs(context.getPrimitiveNormal(UUID) * sun_dir), a});
            }
            double A_kernel = 0.0;
            for (const auto &value : kernel) {
                A_kernel += lightResponse(value.first) * value.second;
            }
            A_sc_kernel += A_kernel + lightResponse(Q_shaded) * shaded_area;
            A_sc_kernel_two_bins += lumped(kMeans1D(kernel, 2)) + lightResponse(Q_shaded) * shaded_area;
            A_sc_kernel_three_bins += lumped(kMeans1D(kernel, 3)) + lightResponse(Q_shaded) * shaded_area;

            const double q_top = zeta * PAR_diffuse;
            std::vector<std::pair<double, double>> shaded_kernel;
            const double ratio = Q_shaded / q_top;
            if (ratio < 0.999) {
                // Solve (1 − exp(−x))/x = ratio for x by bisection.
                double x_low = 1e-6, x_high = 200.0;
                for (int iteration = 0; iteration < 100; ++iteration) {
                    const double x_mid = 0.5 * (x_low + x_high);
                    ((-std::expm1(-x_mid) / x_mid) > ratio ? x_low : x_high) = x_mid;
                }
                const double x = 0.5 * (x_low + x_high);
                const int N_depth = 400;
                for (int k = 0; k < N_depth; ++k) {
                    shaded_kernel.push_back({q_top * std::exp(-x * (k + 0.5) / N_depth), shaded_area / N_depth});
                }
            } else {
                shaded_kernel.push_back({Q_shaded, shaded_area});  // more than the sky gives: no spread
            }
            std::vector<std::pair<double, double>> all_kernel = kernel;
            all_kernel.insert(all_kernel.end(), shaded_kernel.begin(), shaded_kernel.end());
            for (const auto &value : all_kernel) {
                A_closed_exact += lightResponse(value.first) * value.second;
            }
            A_closed_three_bins += binned(all_kernel, {0.5 * Q_knee, 1.5 * Q_knee});
        }

        const double reference_area = reference_sunlit.second + reference_shaded.second;

        // The closed-form kernels from the reference's own sunlit fraction and class means.
        double A_closed_reference_exact = 0.0, A_closed_reference_three_bins = 0.0;
        {
            double G = 0.0, area = 0.0;
            std::vector<std::pair<double, double>> normals_projection;
            for (uint UUID : all_leaves) {
                const double a = context.getPrimitiveArea(UUID);
                const double projection = std::fabs(context.getPrimitiveNormal(UUID) * sun_dir);
                G += a * projection;
                area += a;
                normals_projection.push_back({projection, a});
            }
            G /= area;
            const float zeta_PAR = 1.f - rho_PAR - tau_PAR;
            std::vector<std::pair<double, double>> pdf;
            const double common = reference_sunlit.first - zeta_PAR * PAR_direct * G;
            for (const auto &value : normals_projection) {
                pdf.push_back({common + zeta_PAR * PAR_direct * value.first, value.second / area * reference_sunlit.second});
            }
            const double q_top = zeta_PAR * PAR_diffuse;
            const double ratio = reference_shaded.first / q_top;
            if (ratio < 0.999) {
                double x_low = 1e-6, x_high = 200.0;
                for (int iteration = 0; iteration < 100; ++iteration) {
                    const double x_mid = 0.5 * (x_low + x_high);
                    ((-std::expm1(-x_mid) / x_mid) > ratio ? x_low : x_high) = x_mid;
                }
                const double x = 0.5 * (x_low + x_high);
                for (int k = 0; k < 400; ++k) {
                    pdf.push_back({q_top * std::exp(-x * (k + 0.5) / 400.0), reference_shaded.second / 400.0});
                }
            } else {
                pdf.push_back(reference_shaded);
            }
            for (const auto &value : pdf) {
                A_closed_reference_exact += lightResponse(value.first) * value.second;
            }
            A_closed_reference_three_bins = binned(pdf, {0.5 * Q_knee, 1.5 * Q_knee});
        }
        std::cout << "\nLight-only diagnostic (T " << air_temperature << " K, gs 0.3, gb 1.5 mol/m^2/s): canopy net photosynthesis (umol/s), error vs. every leaf\n";
        std::cout << "  sunlit leaf area fraction: reference " << std::setprecision(3) << reference_sunlit.second / reference_area << ", simplecanopy " << sc_sunlit_area / reference_area << "\n";
        std::cout << "  mean PAR (W/m^2) sunlit / shaded: reference " << std::setprecision(1) << reference_sunlit.first << " / " << reference_shaded.first << "\n";
        auto row = [&](const char *label, double A) {
            std::cout << "  " << std::setw(58) << std::left << label << std::right << std::setprecision(1) << std::setw(9) << A << "  (" << percentError(A, A_exact) << ")\n";
        };
        row("reference, every leaf", A_exact);
        row("reference, sunlit + shaded at class means", lumped({reference_sunlit, reference_shaded}));
        row("reference, sunlit in 2 light bins + shaded", lumped(kMeans1D(sunlit_Q, 2)) + lumped({reference_shaded}));
        row("reference, sunlit in 3 light bins + shaded", lumped(kMeans1D(sunlit_Q, 3)) + lumped({reference_shaded}));
        row("reference, sunlit in 2 bins + shaded in 2 bins", lumped(kMeans1D(sunlit_Q, 2)) + lumped(kMeans1D(shaded_Q, 2)));
        row("reference, all leaves in 3 light bins", lumped(kMeans1D(all_leaves_Q, 3)));
        std::cout << "  light-response knee Q_k " << std::setprecision(1) << Q_knee << " W/m^2 PAR (A_max " << A_max << " umol/m^2/s)\n";
        row("reference, all leaves in 2 bins split at Q_k", binned(all_leaves_Q, {Q_knee}));
        row("reference, all leaves in 3 bins split at 0.5 and 1.5 Q_k", binned(all_leaves_Q, {0.5 * Q_knee, 1.5 * Q_knee}));
        row("reference, all leaves in 3 bins split at 0.25 and Q_k", binned(all_leaves_Q, {0.25 * Q_knee, Q_knee}));
        row("reference, all leaves in 4 bins split at 0.25, 0.5 and Q_k", binned(all_leaves_Q, {0.25 * Q_knee, 0.5 * Q_knee, Q_knee}));
        row("closed-form kernels from reference f_sun and class means, exact", A_closed_reference_exact);
        row("closed-form kernels from reference, 3 bins at 0.5 and 1.5 Q_k", A_closed_reference_three_bins);
        row("simplecanopy, sunlit + shaded proxies", A_sc_two);
        row("simplecanopy, sunlit kernel (every normal) + shaded", A_sc_kernel);
        row("simplecanopy, sunlit kernel in 2 bins + shaded", A_sc_kernel_two_bins);
        row("simplecanopy, sunlit kernel in 3 bins + shaded", A_sc_kernel_three_bins);
        row("simplecanopy, closed-form sunlit + diffuse kernels, exact", A_closed_exact);
        row("simplecanopy, closed-form kernels, 3 bins at 0.5 and 1.5 Q_k", A_closed_three_bins);
    }

    return 0;
}
