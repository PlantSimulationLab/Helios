// SimpleCanopyFixtureGenerator
//
// Writes the leaf-resolved reference that the simplecanopy self-test compares against
// (plugins/simplecanopy/tests/fixtures/simplecanopy_fixture.txt), so that the comparison runs
// without a GPU.
//
// For each scene, the plants are grown from the plant library with every leaf subdivided into
// leaf_subdivisions x leaf_subdivisions elements (Bailey and Kent 2021). On these leaves:
//   - the radiation plug-in (PAR, NIR, emitting LW band) and the boundary-layer conductance, stomatal
//     conductance (BMF), energy balance and photosynthesis (Farquhar) plug-ins give the reference
//     per-plant absorbed shortwave, net photosynthesis, transpiration and mean leaf temperature;
//   - simplecanopy fits its crown envelopes. Each envelope is written with its leaf projection
//     function G tabulated over zenith and azimuth and its effective leaf length, so that the
//     self-test can inject it (LeafAngleDistribution::TABULATED) without the leaves: plant growth is
//     not reproducible across platforms (std:: random distributions differ between standard
//     libraries), and the leaves are too large to store.
// simplecanopy's own errors with the fitted envelopes, at the self-test's settings, are written as
// comments for comparison with the self-test's.
//
// The fixture records the Helios version and commit and the radiation backend. The reference depends
// on the leaf-level plug-ins as they were at that commit: regenerate it after changing their models or
// defaults, or simplecanopy's envelope fitting.
//
// Usage (from the build directory):
//   ./SimpleCanopyFixtureGenerator <output_directory> [leaf_subdivisions=10]

#include "BoundaryLayerConductanceModel.h"
#include "EnergyBalanceModel.h"
#include "PhotosynthesisModel.h"
#include "PlantArchitecture.h"
#include "RadiationModel.h"
#include "SimpleCanopyModel.h"
#include "StomatalConductanceModel.h"

#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>

using namespace helios;

namespace {

// Weather, optics and model settings shared by all scenes.
constexpr float air_temperature = 303.f;
constexpr float air_humidity = 0.4f;
constexpr float wind_speed = 2.f;
constexpr float air_CO2 = 400.f;
constexpr float ground_dT = 10.f;           // ground surface temperature above the air (K)
constexpr float diffuse_shortwave = 100.f;  // on a horizontal surface, W/m^2
constexpr float PAR_fraction = 0.46f;
constexpr float rho_PAR = 0.10f, tau_PAR = 0.05f, rho_soil_PAR = 0.15f;
constexpr float rho_NIR = 0.45f, tau_NIR = 0.40f, rho_soil_NIR = 0.30f;
constexpr float leaf_emissivity = 0.97f;
constexpr float ground_emissivity = 0.95f;
constexpr float sky_emissivity = 0.8f;
constexpr float stefan_boltzmann = 5.670374e-8f;
constexpr int iterations = 5;  // longwave, conductances and energy balance
constexpr uint direct_rays = 100, diffuse_rays = 300, scattering_depth = 4, longwave_scattering_depth = 2;
// simplecanopy settings, also used by the self-test.
constexpr uint canopy_wide_rays = 100000, canopy_wide_diffuse_rays = 10000;
constexpr int diffuse_N_zenith = 6, diffuse_N_azimuth = 8;
constexpr uint G_N_zenith = 19, G_N_azimuth = 36;

struct Scene {
    std::string name;
    std::string model;
    float age_days;
    int2 plant_count;
    float row_spacing, plant_spacing;
    float hour;                         // solar time; sun at the equinox at the equator, rows along y
    float hedge_half_width, hedge_top;  // m, 0 for no hedging
    uint seed;
};

const std::vector<Scene> scenes = {
        {"almond", "almond", 1200.f, make_int2(1, 1), 3.5f, 3.5f, 10.f, 0.f, 0.f, 1u},
        {"grapevine_VSP_hedged", "grapevine_VSP", 365.f, make_int2(3, 3), 3.f, 2.f, 10.f, 0.3f, 1.8f, 1u},
        {"bean", "bean", 50.f, make_int2(3, 4), 0.75f, 0.5f, 10.f, 0.f, 0.f, 1u},
};

// Moves every primitive whose centroid lies outside the periodic unit cell [-Lx/2, Lx/2] x
// [-Ly/2, Ly/2] back into it by whole periods.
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

vec3 sunDirection(float hour) {
    const float hour_angle_deg = 15.f * (hour - 12.f);
    const float zenith = deg2rad(std::fabs(hour_angle_deg));
    const float bearing = deg2rad((hour < 12.f) ? 90.f : 270.f);
    return make_vec3(std::sin(zenith) * std::sin(bearing), std::sin(zenith) * std::cos(bearing), std::cos(zenith));
}

struct PlantResult {
    double leaf_area = 0.0;           // m^2
    double absorbed_shortwave = 0.0;  // W, PAR + NIR
    double net_photosynthesis = 0.0;  // umol/s
    double transpiration = 0.0;       // mol/s
    double temperature = 0.0;         // K, leaf-area weighted
};

struct SceneResult {
    std::vector<PlantResult> reference, simplecanopy;
    std::vector<CrownEnvelope> envelopes;  // with tabulated G and leaf length
    std::string backend_name;
};

std::string percentError(double value, double reference) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(1) << std::showpos << 100.0 * (value - reference) / reference << "%";
    return out.str();
}

SceneResult runScene(const Scene &scene, uint leaf_subdivisions) {
    SceneResult result;
    Context context;
    context.seedRandomGenerator(scene.seed);
    PlantArchitecture plantarchitecture(&context);
    plantarchitecture.disableMessages();
    plantarchitecture.loadPlantModelFromLibrary(scene.model);
    std::map<std::string, ShootParameters> shoot_parameters = plantarchitecture.getCurrentShootParameters();
    for (auto &shoot : shoot_parameters) {
        shoot.second.phytomer_parameters.leaf.prototype.subdivisions = leaf_subdivisions;
    }
    plantarchitecture.updateCurrentShootParameters(shoot_parameters);
    std::map<std::string, float> build_parameters;
    if (scene.model.rfind("grapevine", 0) == 0) {
        build_parameters["vine_spacing"] = scene.plant_spacing;
    }
    const std::vector<uint> plantIDs =
            plantarchitecture.buildPlantCanopyFromLibrary(nullorigin, make_vec2(scene.row_spacing, scene.plant_spacing), scene.plant_count, scene.age_days, 1.f, build_parameters);

    // Leaves only; hedging removes every leaf with any part beyond the cut.
    std::vector<std::vector<uint>> leaves(plantIDs.size());
    std::vector<uint> all_leaves;
    for (size_t p = 0; p < plantIDs.size(); ++p) {
        const float row_x = plantarchitecture.getPlantBasePosition(plantIDs[p]).x;
        std::vector<uint> kept_objIDs, deleted_objIDs;
        for (uint objID : plantarchitecture.getPlantLeafObjectIDs(plantIDs[p])) {
            bool cut = false;
            for (uint UUID : context.getObjectPrimitiveUUIDs(objID)) {
                for (const vec3 &vertex : context.getPrimitiveVertices(UUID)) {
                    if ((scene.hedge_half_width > 0.f && std::fabs(vertex.x - row_x) > scene.hedge_half_width) || (scene.hedge_top > 0.f && vertex.z > scene.hedge_top)) {
                        cut = true;
                    }
                }
            }
            (cut ? deleted_objIDs : kept_objIDs).push_back(objID);
        }
        const std::set<uint> kept(kept_objIDs.begin(), kept_objIDs.end());
        for (uint objID : plantarchitecture.getAllPlantObjectIDs(plantIDs[p])) {
            if (kept.count(objID) == 0 && context.doesObjectExist(objID)) {
                deleted_objIDs.push_back(objID);
            }
        }
        std::sort(deleted_objIDs.begin(), deleted_objIDs.end());
        deleted_objIDs.erase(std::unique(deleted_objIDs.begin(), deleted_objIDs.end()), deleted_objIDs.end());
        context.deleteObject(deleted_objIDs);
        leaves[p] = context.getObjectPrimitiveUUIDs(kept_objIDs);
        all_leaves.insert(all_leaves.end(), leaves[p].begin(), leaves[p].end());
    }
    const float Lx = float(scene.plant_count.x) * scene.row_spacing;
    const float Ly = float(scene.plant_count.y) * scene.plant_spacing;
    const vec3 sun_dir = sunDirection(scene.hour);
    const float DNI = directNormalIrradiance(std::acos(sun_dir.z));
    const float sky_longwave = sky_emissivity * stefan_boltzmann * std::pow(air_temperature, 4.f);
    const float ground_temperature = air_temperature + ground_dT;

    // simplecanopy fits its envelopes to whole plants, before they are wrapped into the periodic cell.
    SimpleCanopyModel simplecanopy(&context, &plantarchitecture);
    simplecanopy.disableMessages();
    simplecanopy.fitCrownEnvelopes(plantIDs, EnvelopeShape::ELLIPSOID);
    simplecanopy.setSamplingMode(SamplingMode::CANOPY_WIDE);
    simplecanopy.setCanopyWideRays(canopy_wide_rays);
    simplecanopy.setCanopyWideDiffuseRays(canopy_wide_diffuse_rays);
    simplecanopy.setDiffuseQuadrature(diffuse_N_zenith, diffuse_N_azimuth);
    simplecanopy.setLateralBC(LateralBC::PERIODIC);
    simplecanopy.setCanopyFootprint(Lx, Ly);
    simplecanopy.setBand("PAR", rho_PAR, tau_PAR, rho_soil_PAR);
    simplecanopy.setBand("NIR", rho_NIR, tau_NIR, rho_soil_NIR);
    simplecanopy.createProxyLeaves();
    for (uint plantID : plantIDs) {
        CrownEnvelope envelope = simplecanopy.getCrownEnvelope(plantID);
        envelope.leaf_angle_distribution = LeafAngleDistribution::TABULATED;
        envelope.tabulated_G_N_azimuth = G_N_azimuth;
        for (uint i = 0; i < G_N_zenith; ++i) {
            const float zenith = deg2rad(90.f * float(i) / float(G_N_zenith - 1));
            for (uint j = 0; j < G_N_azimuth; ++j) {
                const float azimuth = 2.f * float(M_PI) * float(j) / float(G_N_azimuth);
                envelope.tabulated_G.push_back(simplecanopy.getCrownG(plantID, make_vec3(std::sin(zenith) * std::cos(azimuth), std::sin(zenith) * std::sin(azimuth), std::cos(zenith))));
            }
        }
        const uint proxy_UUID = simplecanopy.getProxyLeaves(plantID).sunlit_UUID;
        context.getPrimitiveData(proxy_UUID, "object_length", envelope.leaf_length);
        context.getPrimitiveData(proxy_UUID, "leaf_length", envelope.leaf_ellipse_length);
        context.getPrimitiveData(proxy_UUID, "leaf_width", envelope.leaf_ellipse_width);
        envelope.leaf_inclination = std::acos(std::min(1.f, std::fabs(context.getPrimitiveNormal(proxy_UUID).z)));
        result.envelopes.push_back(envelope);
    }

    wrapPrimitivesIntoCell(context, all_leaves, Lx, Ly);
    const std::vector<uint> ground_UUIDs = context.addTile(nullorigin, make_vec2(Lx, Ly), nullrotation, make_int2(10, 10));
    context.setPrimitiveData(ground_UUIDs, "twosided_flag", uint(0));
    context.setPrimitiveData(ground_UUIDs, "reflectivity_PAR", rho_soil_PAR);
    context.setPrimitiveData(ground_UUIDs, "reflectivity_NIR", rho_soil_NIR);
    context.setPrimitiveData(ground_UUIDs, "emissivity_LW", ground_emissivity);
    context.setPrimitiveData(ground_UUIDs, "reflectivity_LW", 1.f - ground_emissivity);
    context.setPrimitiveData(ground_UUIDs, "temperature", ground_temperature);

    context.setPrimitiveData(all_leaves, "reflectivity_PAR", rho_PAR);
    context.setPrimitiveData(all_leaves, "transmissivity_PAR", tau_PAR);
    context.setPrimitiveData(all_leaves, "reflectivity_NIR", rho_NIR);
    context.setPrimitiveData(all_leaves, "transmissivity_NIR", tau_NIR);
    context.setPrimitiveData(all_leaves, "emissivity_LW", leaf_emissivity);
    context.setPrimitiveData(all_leaves, "reflectivity_LW", 1.f - leaf_emissivity);
    const std::vector<uint> proxies = simplecanopy.getAllProxyLeafUUIDs();
    for (const std::vector<uint> *UUIDs : {static_cast<const std::vector<uint> *>(&all_leaves), &proxies}) {
        context.setPrimitiveData(*UUIDs, "air_temperature", air_temperature);
        context.setPrimitiveData(*UUIDs, "air_humidity", air_humidity);
        context.setPrimitiveData(*UUIDs, "wind_speed", wind_speed);
        context.setPrimitiveData(*UUIDs, "air_CO2", air_CO2);
        context.setPrimitiveData(*UUIDs, "temperature", air_temperature);
    }

    BLConductanceModel boundarylayer(&context);
    boundarylayer.disableMessages();
    StomatalConductanceModel stomatal(&context);
    stomatal.disableMessages();
    EnergyBalanceModel energybalance(&context);
    energybalance.disableMessages();
    energybalance.addRadiationBand(std::vector<std::string>{"PAR", "NIR", "LW"});
    PhotosynthesisModel photosynthesis(&context);
    photosynthesis.disableMessages();

    // Leaf-resolved reference, on the leaves and the ground only (not the proxy leaves).
    {
        RadiationModel radiation(&context);
        radiation.disableMessages();
        result.backend_name = radiation.getBackendName();
        const uint sun_source = radiation.addCollimatedRadiationSource(sun_dir);
        for (const char *band : {"PAR", "NIR"}) {
            radiation.addRadiationBand(band);
            radiation.disableEmission(band);
            radiation.setScatteringDepth(band, scattering_depth);
            radiation.setDirectRayCount(band, direct_rays);
            radiation.setDiffuseRayCount(band, diffuse_rays);
        }
        radiation.setSourceFlux(sun_source, "PAR", PAR_fraction * DNI);
        radiation.setDiffuseRadiationFlux("PAR", PAR_fraction * diffuse_shortwave);
        radiation.setSourceFlux(sun_source, "NIR", (1.f - PAR_fraction) * DNI);
        radiation.setDiffuseRadiationFlux("NIR", (1.f - PAR_fraction) * diffuse_shortwave);
        radiation.addRadiationBand("LW");
        radiation.setSourceFlux(sun_source, "LW", 0.f);
        radiation.setDiffuseRadiationFlux("LW", sky_longwave);
        radiation.setScatteringDepth("LW", longwave_scattering_depth);
        radiation.setDiffuseRayCount("LW", diffuse_rays);
        radiation.enforcePeriodicBoundary("xy");
        std::vector<uint> radiation_UUIDs = all_leaves;
        radiation_UUIDs.insert(radiation_UUIDs.end(), ground_UUIDs.begin(), ground_UUIDs.end());
        radiation.updateGeometry(radiation_UUIDs);

        radiation.runBand(std::vector<std::string>{"PAR", "NIR"});
        for (int iteration = 0; iteration < iterations; ++iteration) {
            radiation.runBand("LW");
            boundarylayer.run(all_leaves);
            stomatal.run(all_leaves);
            energybalance.run(all_leaves);
        }
        photosynthesis.run(all_leaves);
    }
    result.reference.resize(plantIDs.size());
    for (size_t p = 0; p < plantIDs.size(); ++p) {
        PlantResult &r = result.reference[p];
        for (uint UUID : leaves[p]) {
            const double area = context.getPrimitiveArea(UUID);
            float A = 0.f, latent = 0.f, T = 0.f, PAR = 0.f, NIR = 0.f;
            context.getPrimitiveData(UUID, "net_photosynthesis", A);
            context.getPrimitiveData(UUID, "latent_flux", latent);
            context.getPrimitiveData(UUID, "temperature", T);
            context.getPrimitiveData(UUID, "radiation_flux_PAR", PAR);
            context.getPrimitiveData(UUID, "radiation_flux_NIR", NIR);
            r.leaf_area += area;
            r.absorbed_shortwave += double(PAR + NIR) * area;
            r.net_photosynthesis += double(A) * area;
            r.transpiration += double(latent) * area / 44000.0;
            r.temperature += double(T) * area;
        }
        r.temperature /= r.leaf_area;
    }

    // simplecanopy with its fitted envelopes, as the self-test runs it with the injected ones.
    result.simplecanopy.resize(plantIDs.size());
    simplecanopy.run("PAR", sun_dir, PAR_fraction * DNI, PAR_fraction * diffuse_shortwave);
    for (size_t p = 0; p < plantIDs.size(); ++p) {
        result.simplecanopy[p].absorbed_shortwave = simplecanopy.getCrownResult(plantIDs[p]).Q_abs_crown;
    }
    simplecanopy.run("NIR", sun_dir, (1.f - PAR_fraction) * DNI, (1.f - PAR_fraction) * diffuse_shortwave);
    float leaf_temperature = air_temperature;
    for (int iteration = 0; iteration < iterations; ++iteration) {
        simplecanopy.runLongwave("LW", sun_dir, sky_longwave, leaf_temperature, ground_temperature, leaf_emissivity, ground_emissivity);
        boundarylayer.run(proxies);
        stomatal.run(proxies);
        energybalance.run(proxies);
        photosynthesis.run(proxies);
        double weighted_temperature = 0.0, area = 0.0;
        for (uint plantID : plantIDs) {
            const PlantLeafExchange exchange = simplecanopy.getPlantLeafExchange(plantID);
            weighted_temperature += double(exchange.mean_leaf_temperature) * exchange.leaf_area;
            area += exchange.leaf_area;
        }
        leaf_temperature = float(weighted_temperature / area);
    }
    for (size_t p = 0; p < plantIDs.size(); ++p) {
        const PlantLeafExchange exchange = simplecanopy.getPlantLeafExchange(plantIDs[p]);
        PlantResult &m = result.simplecanopy[p];
        m.absorbed_shortwave += simplecanopy.getCrownResult(plantIDs[p]).Q_abs_crown;
        m.leaf_area = exchange.leaf_area;
        m.net_photosynthesis = exchange.net_photosynthesis;
        m.transpiration = exchange.transpiration;
        m.temperature = exchange.mean_leaf_temperature;
    }
    return result;
}

std::string commandOutput(const std::string &command) {
    std::string output;
    FILE *pipe = popen(command.c_str(), "r");
    if (pipe == nullptr) {
        helios_runtime_error("ERROR (SimpleCanopyFixtureGenerator): could not run \"" + command + "\".");
    }
    std::array<char, 256> buffer{};
    while (fgets(buffer.data(), int(buffer.size()), pipe) != nullptr) {
        output += buffer.data();
    }
    pclose(pipe);
    while (!output.empty() && (output.back() == '\n' || output.back() == '\r')) {
        output.pop_back();
    }
    return output;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <output_directory> [leaf_subdivisions=10]\n";
        return 1;
    }
    const std::filesystem::path output_directory = argv[1];
    const uint leaf_subdivisions = (argc > 2) ? uint(std::stoul(argv[2])) : 10u;
    std::filesystem::create_directories(output_directory);

    const std::string source_directory = std::filesystem::path(__FILE__).parent_path().string();
    const std::string version = commandOutput("grep -m1 '^# \\[' \"" + source_directory + "/../../doc/CHANGELOG.md\"");
    const std::string commit = commandOutput("git -C \"" + source_directory + "\" rev-parse --short HEAD");
    const std::string dirty = commandOutput("git -C \"" + source_directory + "\" status --porcelain --untracked-files=no");

    std::ostringstream fixture;
    fixture << std::setprecision(7);
    std::string backend_name;
    for (const Scene &scene : scenes) {
        std::cout << "Scene " << scene.name << " with " << leaf_subdivisions << " x " << leaf_subdivisions << " leaf subdivisions... " << std::flush;
        const SceneResult result = runScene(scene, leaf_subdivisions);
        backend_name = result.backend_name;
        std::cout << "done.\n";

        const vec3 sun_dir = sunDirection(scene.hour);
        const float DNI = directNormalIrradiance(std::acos(sun_dir.z));
        fixture << "\nscene " << scene.name << "\n";
        fixture << "# " << scene.model << ", age " << scene.age_days << " d, " << scene.plant_count.x << " rows x " << scene.plant_count.y << " plants at " << scene.row_spacing << " x "
                << scene.plant_spacing << " m, seed " << scene.seed << ", solar time " << scene.hour << " h";
        if (scene.hedge_half_width > 0.f || scene.hedge_top > 0.f) {
            fixture << ", hedged to +/-" << scene.hedge_half_width << " m across the row and " << scene.hedge_top << " m high";
        }
        fixture << "\n";
        fixture << "footprint " << float(scene.plant_count.x) * scene.row_spacing << " " << float(scene.plant_count.y) * scene.plant_spacing << "\n";
        fixture << "sun_direction " << sun_dir.x << " " << sun_dir.y << " " << sun_dir.z << "\n";
        fixture << "shortwave_PAR " << PAR_fraction * DNI << " " << PAR_fraction * diffuse_shortwave << "\n";
        fixture << "shortwave_NIR " << (1.f - PAR_fraction) * DNI << " " << (1.f - PAR_fraction) * diffuse_shortwave << "\n";
        fixture << "# envelope: plant index, shape (0 rectangular prism, 1 ellipsoid), center (m), half extents (m), rotation about z (rad), leaf area (m^2),\n"
                   "# leaf area density (m^2/m^3), effective leaf length (m), effective leaf ellipse length and width (m), leaf inclination (rad).\n"
                   "# G: plant index, then G at zenith angles from 0 to 90 deg (rows) and\n"
                   "# azimuths from +x towards +y (columns).\n";
        for (size_t p = 0; p < result.envelopes.size(); ++p) {
            const CrownEnvelope &e = result.envelopes[p];
            fixture << "envelope " << p << " " << (e.shape == EnvelopeShape::ELLIPSOID ? 1 : 0) << " " << e.center.x << " " << e.center.y << " " << e.center.z << " " << e.half_extents.x << " "
                    << e.half_extents.y << " " << e.half_extents.z << " " << e.rotation_phi << " " << e.leaf_area_total << " " << e.leaf_area_density << " " << e.leaf_length << " " << e.leaf_ellipse_length << " " << e.leaf_ellipse_width << " "
                    << e.leaf_inclination << "\n";
            fixture << "G " << p << std::setprecision(5);
            for (float G : e.tabulated_G) {
                fixture << " " << G;
            }
            fixture << std::setprecision(7) << "\n";
        }
        fixture << "# reference: plant index, leaf area (m^2), absorbed PAR+NIR (W), net photosynthesis (umol/s), transpiration (mol/s), mean leaf temperature (K)\n";
        PlantResult reference_total, model_total;
        for (size_t p = 0; p < result.reference.size(); ++p) {
            const PlantResult &r = result.reference[p];
            fixture << std::setprecision(9) << "reference " << p << " " << r.leaf_area << " " << r.absorbed_shortwave << " " << r.net_photosynthesis << " " << r.transpiration << " " << r.temperature << std::setprecision(7) << "\n";
            for (auto [total, plant] : {std::make_pair(&reference_total, &result.reference[p]), std::make_pair(&model_total, &result.simplecanopy[p])}) {
                total->leaf_area += plant->leaf_area;
                total->absorbed_shortwave += plant->absorbed_shortwave;
                total->net_photosynthesis += plant->net_photosynthesis;
                total->transpiration += plant->transpiration;
                total->temperature += plant->temperature * plant->leaf_area;
            }
        }
        const double temperature_error = model_total.temperature / model_total.leaf_area - reference_total.temperature / reference_total.leaf_area;
        std::ostringstream summary;
        summary << "absorbed shortwave " << percentError(model_total.absorbed_shortwave, reference_total.absorbed_shortwave) << ", net photosynthesis "
                << percentError(model_total.net_photosynthesis, reference_total.net_photosynthesis) << ", transpiration " << percentError(model_total.transpiration, reference_total.transpiration)
                << ", mean leaf temperature " << std::fixed << std::setprecision(2) << std::showpos << temperature_error << " K";
        fixture << "# simplecanopy with the fitted envelopes at generation, scene totals: " << summary.str() << "\n";
        fixture << "# simplecanopy_errors: the same as relative errors of absorbed shortwave, net photosynthesis and transpiration, and the leaf temperature error (K)\n";
        fixture << "simplecanopy_errors " << model_total.absorbed_shortwave / reference_total.absorbed_shortwave - 1.0 << " " << model_total.net_photosynthesis / reference_total.net_photosynthesis - 1.0
                << " " << model_total.transpiration / reference_total.transpiration - 1.0 << " " << temperature_error << "\n";
        fixture << std::defaultfloat << std::setprecision(7) << "end_scene\n";
        std::cout << "  simplecanopy vs reference: " << summary.str() << "\n";
    }

    std::ofstream file(output_directory / "simplecanopy_fixture.txt");
    file << std::setprecision(7);
    file << "# Leaf-resolved reference for the simplecanopy self-test, written by projects/SimpleCanopyFixtureGenerator.\n";
    file << "# Helios " << version.substr(std::min<size_t>(2, version.size())) << ", commit " << commit << (dirty.empty() ? "" : " with uncommitted changes") << "; radiation backend " << backend_name
         << ".\n";
    file << "# Leaves subdivided into " << leaf_subdivisions << " x " << leaf_subdivisions << " elements; radiation: " << direct_rays << " direct and " << diffuse_rays
         << " diffuse rays per element, scattering depth " << scattering_depth << " (LW " << longwave_scattering_depth << "), periodic in x and y.\n";
    file << "# Leaf models: BLConductanceModel, StomatalConductanceModel (BMF, default coefficients), EnergyBalanceModel, PhotosynthesisModel (Farquhar, default\n";
    file << "# coefficients); longwave, conductances and energy balance iterated `iterations` times, then photosynthesis. Sun at the equinox at the equator,\n";
    file << "# clear-sky direct beam (Meinel and Meinel 1976), rows along y. Ground: flat, at ground_temperature.\n";
    file << "# The reference depends on the leaf-level plug-ins as they were at that commit, and the envelopes on simplecanopy's fitting: regenerate\n";
    file << "# the fixture after changing either.\n";
    file << "air_temperature " << air_temperature << "\n";
    file << "air_humidity " << air_humidity << "\n";
    file << "wind_speed " << wind_speed << "\n";
    file << "air_CO2 " << air_CO2 << "\n";
    file << "ground_temperature " << air_temperature + ground_dT << "\n";
    file << "leaf_optics_PAR " << rho_PAR << " " << tau_PAR << "\n";
    file << "leaf_optics_NIR " << rho_NIR << " " << tau_NIR << "\n";
    file << "soil_reflectivity_PAR " << rho_soil_PAR << "\n";
    file << "soil_reflectivity_NIR " << rho_soil_NIR << "\n";
    file << "leaf_emissivity " << leaf_emissivity << "\n";
    file << "ground_emissivity " << ground_emissivity << "\n";
    file << "sky_longwave " << sky_emissivity * stefan_boltzmann * std::pow(air_temperature, 4.f) << "\n";
    file << "iterations " << iterations << "\n";
    file << "# simplecanopy settings (canopy-wide sampling, periodic lateral boundaries, ellipsoidal envelopes with the default sizing)\n";
    file << "canopy_wide_rays " << canopy_wide_rays << "\n";
    file << "canopy_wide_diffuse_rays " << canopy_wide_diffuse_rays << "\n";
    file << "diffuse_quadrature " << diffuse_N_zenith << " " << diffuse_N_azimuth << "\n";
    file << "G_table " << G_N_zenith << " " << G_N_azimuth << "\n";
    file << fixture.str();
    std::cout << "Wrote " << (output_directory / "simplecanopy_fixture.txt").string() << "\n";
    return 0;
}
