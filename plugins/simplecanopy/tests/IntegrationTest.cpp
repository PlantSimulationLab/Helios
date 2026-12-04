// Integration tests: the leaf-level plug-ins (boundary-layer conductance, stomatal conductance, energy
// balance, photosynthesis) run on simplecanopy's proxy leaves. Compiled into simplecanopy_tests only,
// so the simplecanopy library itself does not depend on these plug-ins.
//
// The last test compares per-plant results with a leaf-resolved reference stored in
// tests/fixtures/simplecanopy_fixture.txt, written by projects/SimpleCanopyFixtureGenerator (see its
// header for the provenance and when to regenerate it).

#include "SimpleCanopyModel.h"

#include "BoundaryLayerConductanceModel.h"
#include "EnergyBalanceModel.h"
#include "PhotosynthesisModel.h"
#include "StomatalConductanceModel.h"

#include <doctest.h>

#include <array>
#include <cmath>
#include <fstream>
#include <random>
#include <sstream>
#include <vector>

using namespace helios;

namespace {

constexpr float air_temperature = 303.f;
constexpr float leaf_emissivity = 0.97f;
constexpr float ground_emissivity = 0.95f;
constexpr float stefan_boltzmann = 5.670374e-8f;

// Two crowns of 0.02 m leaves with random orientations in axis-aligned ellipsoids, 3 m apart, with
// simplecanopy fit to them and proxy leaves created. Leaf optics are set on the leaves, so the proxies
// inherit them through the leaves' material.
struct ProxyScene {
    Context context;
    PlantArchitecture plantarchitecture{&context};
    SimpleCanopyModel simplecanopy{&context, &plantarchitecture};
    std::vector<uint> plantIDs{4001u, 4002u};

    ProxyScene() {
        simplecanopy.disableMessages();
        std::mt19937 rng(41u);
        std::uniform_real_distribution<float> unit(-1.f, 1.f);
        std::uniform_real_distribution<float> azimuth(0.f, float(2.0 * M_PI));
        std::uniform_real_distribution<float> zenith(0.f, float(0.5 * M_PI));
        for (size_t p = 0; p < plantIDs.size(); ++p) {
            const vec3 center = make_vec3(3.f * float(p), 0.f, 1.5f);
            const vec3 radii = make_vec3(0.8f, 0.8f, 0.6f);
            std::vector<uint> leaves;
            while (leaves.size() < 3000) {
                const vec3 offset = make_vec3(unit(rng), unit(rng), unit(rng));
                if (offset.x * offset.x + offset.y * offset.y + offset.z * offset.z > 1.f) continue;
                const vec3 position = center + make_vec3(offset.x * radii.x, offset.y * radii.y, offset.z * radii.z);
                leaves.push_back(context.addPatch(position, make_vec2(0.02f, 0.02f), make_SphericalCoord(zenith(rng), azimuth(rng))));
            }
            DOCTEST_REQUIRE(simplecanopy.fitCrownEnvelopeFromUUIDs(plantIDs[p], leaves, EnvelopeShape::ELLIPSOID).valid);
        }
        simplecanopy.setSamplingMode(SamplingMode::CANOPY_WIDE);
        simplecanopy.setCanopyWideRays(40000);
        simplecanopy.setCanopyWideDiffuseRays(8000);
        simplecanopy.setDiffuseQuadrature(6, 8);
        simplecanopy.setGroundArea(100.f);
        simplecanopy.setBand("PAR", 0.10f, 0.05f, 0.15f);
        simplecanopy.setBand("NIR", 0.45f, 0.40f, 0.30f);
        simplecanopy.createProxyLeaves();
    }

    std::vector<uint> proxies() const {
        return simplecanopy.getAllProxyLeafUUIDs();
    }

    void setWeather() {
        const std::vector<uint> UUIDs = proxies();
        context.setPrimitiveData(UUIDs, "air_temperature", air_temperature);
        context.setPrimitiveData(UUIDs, "air_humidity", 0.4f);
        context.setPrimitiveData(UUIDs, "wind_speed", 2.f);
        context.setPrimitiveData(UUIDs, "air_CO2", 400.f);
        context.setPrimitiveData(UUIDs, "temperature", air_temperature);
    }

    // Shortwave from simplecanopy, then the leaf models iterated with simplecanopy's longwave, the
    // surrounding leaves taken at the canopy's mean leaf temperature. With photosynthesis_first, the
    // photosynthesis model runs before the stomatal model each iteration (models that need A, e.g. BWB). With
    // canopy_airspace, the energy balance's single-layer canopy airspace model sets the air around the proxies.
    void runCoupled(const vec3 &sun_direction, float shortwave_direct, float shortwave_diffuse, float ground_temperature, StomatalConductanceModel &stomatal,
                    bool photosynthesis_first = false, bool canopy_airspace = false) {
        setWeather();
        simplecanopy.run("PAR", sun_direction, 0.45f * shortwave_direct, 0.45f * shortwave_diffuse);
        simplecanopy.run("NIR", sun_direction, 0.55f * shortwave_direct, 0.55f * shortwave_diffuse);
        BLConductanceModel boundarylayer(&context);
        boundarylayer.disableMessages();
        EnergyBalanceModel energybalance(&context);
        energybalance.disableMessages();
        energybalance.addRadiationBand(std::vector<std::string>{"PAR", "NIR", "LW"});
        energybalance.optionalOutputPrimitiveData("net_radiation_flux");
        if (canopy_airspace) {
            context.setGlobalData("air_temperature_reference", air_temperature);
            context.setGlobalData("air_humidity_reference", 0.4f);
            context.setGlobalData("wind_speed_reference", 2.f);
            energybalance.enableCanopyAirspaceModel(proxies(), {}, 2.1f, 4.f, 2.f, 1);
            energybalance.setCanopyAirspaceGroundHeight(0.f);
        }
        PhotosynthesisModel photosynthesis(&context);
        photosynthesis.disableMessages();

        const std::vector<uint> UUIDs = proxies();
        const float sky_longwave = 0.8f * stefan_boltzmann * std::pow(air_temperature, 4.f);
        float leaf_temperature = air_temperature;
        for (int iteration = 0; iteration < 4; ++iteration) {
            simplecanopy.runLongwave("LW", sun_direction, sky_longwave, leaf_temperature, ground_temperature, leaf_emissivity, ground_emissivity);
            boundarylayer.run(UUIDs);
            if (photosynthesis_first) {
                photosynthesis.run(UUIDs);
            }
            stomatal.run(UUIDs);
            energybalance.run(UUIDs);
            photosynthesis.run(UUIDs);
            double weighted_temperature = 0.0, area = 0.0;
            for (uint plantID : plantIDs) {
                const PlantLeafExchange exchange = simplecanopy.getPlantLeafExchange(plantID);
                weighted_temperature += double(exchange.mean_leaf_temperature) * exchange.leaf_area;
                area += exchange.leaf_area;
            }
            leaf_temperature = float(weighted_temperature / area);
        }
    }

    float data(uint UUID, const char *label) {
        float value = 0.f;
        context.getPrimitiveData(UUID, label, value);
        return value;
    }
};

const vec3 noon_sun = normalize(make_vec3(0.5f, 0.2f, 1.f));

} // namespace

DOCTEST_TEST_CASE("SimpleCanopyModel integration - leaf models on the proxies, daytime") {
    ProxyScene scene;
    StomatalConductanceModel stomatal(&scene.context);
    stomatal.disableMessages();
    scene.runCoupled(noon_sun, 800.f, 150.f, air_temperature, stomatal);

    for (uint plantID : scene.plantIDs) {
        const ProxyLeaves proxy = scene.simplecanopy.getProxyLeaves(plantID);
        for (uint UUID : {proxy.sunlit_UUID, proxy.shaded_UUID}) {
            // The energy balance used the absorbed radiation simplecanopy wrote, longwave included, with
            // each proxy emitting from both faces at its own temperature.
            const float T = scene.data(UUID, "temperature");
            const float absorbed = scene.data(UUID, "radiation_flux_PAR") + scene.data(UUID, "radiation_flux_NIR") + scene.data(UUID, "radiation_flux_LW");
            const float emitted = 2.f * leaf_emissivity * stefan_boltzmann * std::pow(T, 4.f);
            DOCTEST_CHECK(scene.data(UUID, "net_radiation_flux") == doctest::Approx(absorbed - emitted).epsilon(0.01));
            DOCTEST_CHECK(scene.data(UUID, "boundarylayer_conductance") > 0.f);
            DOCTEST_CHECK(scene.data(UUID, "moisture_conductance") > 0.f);
            DOCTEST_CHECK(scene.data(UUID, "latent_flux") > 0.f);
            DOCTEST_CHECK(std::fabs(T - air_temperature) < 8.f);
        }
        // Sunlit leaves absorb more, so they are warmer and photosynthesize more than shaded leaves.
        DOCTEST_CHECK(scene.data(proxy.sunlit_UUID, "temperature") > scene.data(proxy.shaded_UUID, "temperature"));
        DOCTEST_CHECK(scene.data(proxy.sunlit_UUID, "net_photosynthesis") > scene.data(proxy.shaded_UUID, "net_photosynthesis"));
        DOCTEST_CHECK(scene.data(proxy.sunlit_UUID, "net_photosynthesis") > 5.f);

        // The plant totals are the class values times the class leaf areas.
        const PlantLeafExchange exchange = scene.simplecanopy.getPlantLeafExchange(plantID);
        const float shaded_area = exchange.leaf_area - exchange.sunlit_leaf_area;
        DOCTEST_CHECK(exchange.net_photosynthesis
                      == doctest::Approx(scene.data(proxy.sunlit_UUID, "net_photosynthesis") * exchange.sunlit_leaf_area + scene.data(proxy.shaded_UUID, "net_photosynthesis") * shaded_area));
        DOCTEST_CHECK(exchange.latent_flux == doctest::Approx(scene.data(proxy.sunlit_UUID, "latent_flux") * exchange.sunlit_leaf_area + scene.data(proxy.shaded_UUID, "latent_flux") * shaded_area));
        DOCTEST_CHECK(exchange.transpiration > 0.f);
    }
}

DOCTEST_TEST_CASE("SimpleCanopyModel integration - canopy airspace on the proxies") {
    // The proxies exchange heat and water vapor with a single canopy airspace node. Without a soil node, that node is
    // a conductance-weighted mean of the leaves and the reference air, so its temperature lies between them, and the
    // transpiring leaves humidify it.
    ProxyScene scene;
    StomatalConductanceModel stomatal(&scene.context);
    stomatal.disableMessages();
    scene.runCoupled(noon_sun, 800.f, 150.f, air_temperature, stomatal, false, true);

    float T_canopy_air = 0.f, RH_canopy_air = 0.f;
    uint iterations = 0;
    scene.context.getGlobalData("canopy_air_temperature", T_canopy_air);
    scene.context.getGlobalData("canopy_air_humidity", RH_canopy_air);
    scene.context.getGlobalData("canopy_airspace_iterations", iterations);
    DOCTEST_CHECK(iterations < 50);

    float T_min = air_temperature, T_max = air_temperature;
    for (uint UUID : scene.proxies()) {
        const float T = scene.data(UUID, "temperature");
        T_min = std::fmin(T_min, T);
        T_max = std::fmax(T_max, T);
        DOCTEST_CHECK(scene.data(UUID, "air_temperature") == doctest::Approx(T_canopy_air));
        DOCTEST_CHECK(scene.data(UUID, "represented_leaf_area") > 0.f);
    }
    DOCTEST_CHECK(T_max - T_min > 1.f);
    DOCTEST_CHECK(T_canopy_air > T_min);
    DOCTEST_CHECK(T_canopy_air < T_max);
    DOCTEST_CHECK(RH_canopy_air > 0.4f);
}

DOCTEST_TEST_CASE("SimpleCanopyModel integration - Graefe boundary-layer conductance of the proxies") {
    // With the "Graefe" model, which takes each leaf's ellipse and inclination, a crown of identical leaves at one
    // inclination must give its proxies the conductance of its leaves. The leaves are 6 x 3 cm tiles tilted 40 degrees
    // about their long axis, at random azimuths, so with no wind direction they all have the same conductance.
    Context context;
    PlantArchitecture plantarchitecture(&context);
    SimpleCanopyModel simplecanopy(&context, &plantarchitecture);
    simplecanopy.disableMessages();
    std::mt19937 rng(61u);
    std::uniform_real_distribution<float> unit(-0.5f, 0.5f);
    std::uniform_real_distribution<float> azimuth(0.f, float(2.0 * M_PI));
    std::vector<uint> leaves;
    for (int i = 0; i < 600; ++i) {
        const uint objID = context.addTileObject(nullorigin, make_vec2(0.06f, 0.03f), nullrotation, make_int2(2, 1));
        context.rotateObject(objID, deg2rad(40.f), "x");
        context.rotateObject(objID, azimuth(rng), "z");
        context.translateObject(objID, make_vec3(unit(rng), unit(rng), 1.f + unit(rng)));
        const std::vector<uint> UUIDs = context.getObjectPrimitiveUUIDs(objID);
        leaves.insert(leaves.end(), UUIDs.begin(), UUIDs.end());
    }
    DOCTEST_REQUIRE(simplecanopy.fitCrownEnvelopeFromUUIDs(4101u, leaves, EnvelopeShape::ELLIPSOID).valid);
    simplecanopy.createProxyLeaves();
    const ProxyLeaves proxy = simplecanopy.getProxyLeaves(4101u);

    std::vector<uint> UUIDs = leaves;
    UUIDs.push_back(proxy.sunlit_UUID);
    UUIDs.push_back(proxy.shaded_UUID);
    context.setPrimitiveData(UUIDs, "air_temperature", air_temperature);
    context.setPrimitiveData(UUIDs, "wind_speed", 0.2f);
    for (const float leaf_temperature : {air_temperature + 5.f, air_temperature - 2.f}) {
        context.setPrimitiveData(UUIDs, "temperature", leaf_temperature);
        BLConductanceModel boundarylayer(&context);
        boundarylayer.disableMessages();
        boundarylayer.setBoundaryLayerModel(UUIDs, "Graefe");
        boundarylayer.run(UUIDs);
        float leaf_front = 0.f, leaf_back = 0.f;
        context.getPrimitiveData(leaves.front(), "boundarylayer_conductance_front", leaf_front);
        context.getPrimitiveData(leaves.front(), "boundarylayer_conductance_back", leaf_back);
        for (uint UUID : {proxy.sunlit_UUID, proxy.shaded_UUID}) {
            float proxy_front = 0.f, proxy_back = 0.f;
            context.getPrimitiveData(UUID, "boundarylayer_conductance_front", proxy_front);
            context.getPrimitiveData(UUID, "boundarylayer_conductance_back", proxy_back);
            DOCTEST_CHECK(proxy_front == doctest::Approx(leaf_front).epsilon(1e-3));
            DOCTEST_CHECK(proxy_back == doctest::Approx(leaf_back).epsilon(1e-3));
        }
    }
}

DOCTEST_TEST_CASE("SimpleCanopyModel integration - a warm ground heats the proxy leaves") {
    ProxyScene cool;
    StomatalConductanceModel cool_stomatal(&cool.context);
    cool_stomatal.disableMessages();
    cool.runCoupled(noon_sun, 800.f, 150.f, air_temperature, cool_stomatal);

    ProxyScene warm;
    StomatalConductanceModel warm_stomatal(&warm.context);
    warm_stomatal.disableMessages();
    warm.runCoupled(noon_sun, 800.f, 150.f, air_temperature + 15.f, warm_stomatal);

    for (size_t p = 0; p < cool.plantIDs.size(); ++p) {
        const PlantLeafExchange cool_exchange = cool.simplecanopy.getPlantLeafExchange(cool.plantIDs[p]);
        const PlantLeafExchange warm_exchange = warm.simplecanopy.getPlantLeafExchange(warm.plantIDs[p]);
        DOCTEST_CHECK(warm_exchange.mean_leaf_temperature > cool_exchange.mean_leaf_temperature + 0.1f);
        DOCTEST_CHECK(warm_exchange.transpiration > cool_exchange.transpiration);
    }
}

DOCTEST_TEST_CASE("SimpleCanopyModel integration - leaf models on the proxies, night") {
    // With the sun below the horizon there is no shortwave and every leaf is in the sunlit class. Under a
    // clear sky the leaves lose longwave, so they are cooler than the air, and they respire.
    ProxyScene scene;
    StomatalConductanceModel stomatal(&scene.context);
    stomatal.disableMessages();
    scene.runCoupled(make_vec3(0.f, 0.f, -1.f), 0.f, 0.f, air_temperature, stomatal);

    for (uint plantID : scene.plantIDs) {
        const PlantLeafExchange exchange = scene.simplecanopy.getPlantLeafExchange(plantID);
        DOCTEST_CHECK(exchange.sunlit_leaf_area == doctest::Approx(exchange.leaf_area));
        DOCTEST_CHECK(exchange.net_photosynthesis < 0.f);
        DOCTEST_CHECK(exchange.mean_leaf_temperature < air_temperature);
        DOCTEST_CHECK(exchange.mean_leaf_temperature > air_temperature - 5.f);
    }
}

DOCTEST_TEST_CASE("SimpleCanopyModel integration - Ball-Woodrow-Berry stomatal model on the proxies") {
    // BWB takes the net photosynthesis of each proxy, so photosynthesis runs before stomatal conductance.
    ProxyScene scene;
    StomatalConductanceModel stomatal(&scene.context);
    stomatal.disableMessages();
    stomatal.setModelCoefficients(BWBcoefficients());
    scene.runCoupled(noon_sun, 800.f, 150.f, air_temperature, stomatal, true);

    for (uint plantID : scene.plantIDs) {
        const ProxyLeaves proxy = scene.simplecanopy.getProxyLeaves(plantID);
        // BWB conductance increases with net photosynthesis.
        DOCTEST_CHECK(scene.data(proxy.sunlit_UUID, "moisture_conductance") > scene.data(proxy.shaded_UUID, "moisture_conductance"));
        const PlantLeafExchange exchange = scene.simplecanopy.getPlantLeafExchange(plantID);
        DOCTEST_CHECK(exchange.net_photosynthesis > 0.f);
        DOCTEST_CHECK(exchange.transpiration > 0.f);
        DOCTEST_CHECK(std::fabs(exchange.mean_leaf_temperature - air_temperature) < 8.f);
    }
}

namespace {

// One scene of the leaf-resolved fixture.
struct FixtureScene {
    std::string name;
    vec2 footprint;
    vec3 sun_direction;
    vec2 shortwave_PAR, shortwave_NIR;  // direct normal, diffuse on a horizontal surface (W/m^2)
    std::vector<CrownEnvelope> envelopes;
    struct Reference {
        double leaf_area, absorbed_shortwave, net_photosynthesis, transpiration, temperature;
    };
    std::vector<Reference> reference;
    std::array<double, 4> simplecanopy_errors{};  // at generation: shortwave, photosynthesis, transpiration (relative), temperature (K)
    bool has_errors = false;
};

struct Fixture {
    std::map<std::string, std::vector<float>> settings;
    std::vector<FixtureScene> scenes;

    float setting(const std::string &key, size_t index = 0) const {
        auto it = settings.find(key);
        if (it == settings.end() || it->second.size() <= index) {
            helios_runtime_error("ERROR (simplecanopy fixture): setting \"" + key + "\" is missing.");
        }
        return it->second[index];
    }
};

Fixture readFixture() {
    const std::filesystem::path path = resolveFilePath("plugins/simplecanopy/tests/fixtures/simplecanopy_fixture.txt");
    std::ifstream file(path);
    if (!file.is_open()) {
        helios_runtime_error("ERROR (simplecanopy fixture): could not open " + path.string() + ".");
    }
    Fixture fixture;
    FixtureScene *scene = nullptr;
    uint G_N_azimuth = 0;
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::istringstream in(line);
        std::string key;
        in >> key;
        if (key == "scene") {
            fixture.scenes.emplace_back();
            scene = &fixture.scenes.back();
            in >> scene->name;
            G_N_azimuth = uint(fixture.setting("G_table", 1));
        } else if (key == "end_scene") {
            scene = nullptr;
        } else if (scene == nullptr) {
            float value;
            while (in >> value) {
                fixture.settings[key].push_back(value);
            }
        } else if (key == "footprint") {
            in >> scene->footprint.x >> scene->footprint.y;
        } else if (key == "sun_direction") {
            in >> scene->sun_direction.x >> scene->sun_direction.y >> scene->sun_direction.z;
        } else if (key == "shortwave_PAR") {
            in >> scene->shortwave_PAR.x >> scene->shortwave_PAR.y;
        } else if (key == "shortwave_NIR") {
            in >> scene->shortwave_NIR.x >> scene->shortwave_NIR.y;
        } else if (key == "envelope") {
            size_t index;
            int shape;
            CrownEnvelope envelope;
            in >> index >> shape >> envelope.center.x >> envelope.center.y >> envelope.center.z >> envelope.half_extents.x >> envelope.half_extents.y >> envelope.half_extents.z
                    >> envelope.rotation_phi >> envelope.leaf_area_total >> envelope.leaf_area_density >> envelope.leaf_length >> envelope.leaf_ellipse_length >> envelope.leaf_ellipse_width
                    >> envelope.leaf_inclination;
            if (in.fail()) {
                helios_runtime_error("ERROR (simplecanopy fixture): the envelope line \"" + line
                                     + "\" has too few values. The fixture predates the leaf ellipse and inclination columns; regenerate it with projects/SimpleCanopyFixtureGenerator.");
            }
            envelope.plantID = uint(index) + 1;
            envelope.shape = (shape == 1) ? EnvelopeShape::ELLIPSOID : EnvelopeShape::RECT_PRISM;
            envelope.leaf_angle_distribution = LeafAngleDistribution::TABULATED;
            envelope.tabulated_G_N_azimuth = G_N_azimuth;
            scene->envelopes.push_back(envelope);
        } else if (key == "G") {
            size_t index;
            in >> index;
            float G;
            while (in >> G) {
                scene->envelopes.at(index).tabulated_G.push_back(G);
            }
        } else if (key == "simplecanopy_errors") {
            for (double &error : scene->simplecanopy_errors) {
                in >> error;
            }
            scene->has_errors = true;
        } else if (key == "reference") {
            size_t index;
            FixtureScene::Reference reference{};
            in >> index >> reference.leaf_area >> reference.absorbed_shortwave >> reference.net_photosynthesis >> reference.transpiration >> reference.temperature;
            scene->reference.push_back(reference);
        } else {
            helios_runtime_error("ERROR (simplecanopy fixture): unknown line \"" + line + "\" in scene " + scene->name + ".");
        }
        if (in.fail() && !in.eof()) {
            helios_runtime_error("ERROR (simplecanopy fixture): could not read the line \"" + line + "\".");
        }
    }
    return fixture;
}

} // namespace

DOCTEST_TEST_CASE("SimpleCanopyModel integration - leaf-resolved reference fixture") {
    // Each scene's errors against the leaf-resolved reference must stay within these margins of the errors
    // simplecanopy had when the fixture was generated (stored in the fixture). The margins are several times
    // the Monte Carlo noise of simplecanopy's ray sampling, which differs between platforms. A change that
    // moves simplecanopy's accuracy either way fails; if it is intended, regenerate the fixture
    // (projects/SimpleCanopyFixtureGenerator).
    constexpr std::array<double, 4> margins = {0.01, 0.015, 0.01, 0.03};  // shortwave, photosynthesis, transpiration (relative), temperature (K)
    constexpr std::array<const char *, 4> quantities = {"absorbed shortwave", "net photosynthesis", "transpiration", "mean leaf temperature"};

    const Fixture fixture = readFixture();
    DOCTEST_REQUIRE(fixture.scenes.size() == 3);
    for (const FixtureScene &scene : fixture.scenes) {
        DOCTEST_INFO("scene " << scene.name);
        DOCTEST_REQUIRE(scene.envelopes.size() == scene.reference.size());
        Context context;
        PlantArchitecture plantarchitecture(&context);
        SimpleCanopyModel simplecanopy(&context, &plantarchitecture);
        simplecanopy.disableMessages();
        for (const CrownEnvelope &envelope : scene.envelopes) {
            simplecanopy.setCrownEnvelope(envelope);
        }
        simplecanopy.setSamplingMode(SamplingMode::CANOPY_WIDE);
        simplecanopy.setCanopyWideRays(uint(fixture.setting("canopy_wide_rays")));
        simplecanopy.setCanopyWideDiffuseRays(uint(fixture.setting("canopy_wide_diffuse_rays")));
        simplecanopy.setDiffuseQuadrature(int(fixture.setting("diffuse_quadrature", 0)), int(fixture.setting("diffuse_quadrature", 1)));
        simplecanopy.setLateralBC(LateralBC::PERIODIC);
        simplecanopy.setCanopyFootprint(scene.footprint.x, scene.footprint.y);
        simplecanopy.setBand("PAR", fixture.setting("leaf_optics_PAR", 0), fixture.setting("leaf_optics_PAR", 1), fixture.setting("soil_reflectivity_PAR"));
        simplecanopy.setBand("NIR", fixture.setting("leaf_optics_NIR", 0), fixture.setting("leaf_optics_NIR", 1), fixture.setting("soil_reflectivity_NIR"));
        simplecanopy.createProxyLeaves();
        const std::vector<uint> proxies = simplecanopy.getAllProxyLeafUUIDs();
        const float air_temperature = fixture.setting("air_temperature");
        context.setPrimitiveData(proxies, "air_temperature", air_temperature);
        context.setPrimitiveData(proxies, "air_humidity", fixture.setting("air_humidity"));
        context.setPrimitiveData(proxies, "wind_speed", fixture.setting("wind_speed"));
        context.setPrimitiveData(proxies, "air_CO2", fixture.setting("air_CO2"));
        context.setPrimitiveData(proxies, "temperature", air_temperature);

        std::vector<double> absorbed_shortwave(scene.envelopes.size(), 0.0);
        simplecanopy.run("PAR", scene.sun_direction, scene.shortwave_PAR.x, scene.shortwave_PAR.y);
        for (const CrownEnvelope &envelope : scene.envelopes) {
            absorbed_shortwave[envelope.plantID - 1] = simplecanopy.getCrownResult(envelope.plantID).Q_abs_crown;
        }
        simplecanopy.run("NIR", scene.sun_direction, scene.shortwave_NIR.x, scene.shortwave_NIR.y);
        for (const CrownEnvelope &envelope : scene.envelopes) {
            absorbed_shortwave[envelope.plantID - 1] += simplecanopy.getCrownResult(envelope.plantID).Q_abs_crown;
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
        float leaf_temperature = air_temperature;
        for (int iteration = 0; iteration < int(fixture.setting("iterations")); ++iteration) {
            simplecanopy.runLongwave("LW", scene.sun_direction, fixture.setting("sky_longwave"), leaf_temperature, fixture.setting("ground_temperature"), fixture.setting("leaf_emissivity"),
                                     fixture.setting("ground_emissivity"));
            boundarylayer.run(proxies);
            stomatal.run(proxies);
            energybalance.run(proxies);
            photosynthesis.run(proxies);
            double weighted_temperature = 0.0, area = 0.0;
            for (const CrownEnvelope &envelope : scene.envelopes) {
                const PlantLeafExchange exchange = simplecanopy.getPlantLeafExchange(envelope.plantID);
                weighted_temperature += double(exchange.mean_leaf_temperature) * exchange.leaf_area;
                area += exchange.leaf_area;
            }
            leaf_temperature = float(weighted_temperature / area);
        }

        double reference_shortwave = 0.0, reference_A = 0.0, reference_E = 0.0, reference_T = 0.0, reference_area = 0.0;
        double model_shortwave = 0.0, model_A = 0.0, model_E = 0.0, model_T = 0.0, model_area = 0.0;
        for (const CrownEnvelope &envelope : scene.envelopes) {
            const FixtureScene::Reference &reference = scene.reference.at(envelope.plantID - 1);
            const PlantLeafExchange exchange = simplecanopy.getPlantLeafExchange(envelope.plantID);
            reference_shortwave += reference.absorbed_shortwave;
            reference_A += reference.net_photosynthesis;
            reference_E += reference.transpiration;
            reference_T += reference.temperature * reference.leaf_area;
            reference_area += reference.leaf_area;
            model_shortwave += absorbed_shortwave[envelope.plantID - 1];
            model_A += exchange.net_photosynthesis;
            model_E += exchange.transpiration;
            model_T += double(exchange.mean_leaf_temperature) * exchange.leaf_area;
            model_area += exchange.leaf_area;
        }
        // The envelopes carry the plants' leaf area.
        DOCTEST_CHECK(model_area == doctest::Approx(reference_area).epsilon(1e-3));
        DOCTEST_REQUIRE(scene.has_errors);
        const std::array<double, 4> errors = {model_shortwave / reference_shortwave - 1.0, model_A / reference_A - 1.0, model_E / reference_E - 1.0,
                                              model_T / model_area - reference_T / reference_area};
        for (size_t q = 0; q < errors.size(); ++q) {
            DOCTEST_INFO(quantities[q] << " error " << errors[q] << ", at generation " << scene.simplecanopy_errors[q]);
            DOCTEST_CHECK(std::fabs(errors[q] - scene.simplecanopy_errors[q]) < margins[q]);
        }
    }
}
