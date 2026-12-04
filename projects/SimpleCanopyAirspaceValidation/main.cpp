// SimpleCanopyAirspaceValidation
//
// The energy balance's single-layer canopy airspace model run on simplecanopy's sunlit and shaded proxy leaves,
// compared with the same airspace model run on every leaf of the leaf-resolved canopy.
//
// Scene, weather and leaf models are those of SimpleCanopyLeafExchangeValidation: a periodic PlantArchitecture
// canopy (leaves only), sun at the equinox at the equator, rows along y; boundary-layer conductance (Pohlhausen),
// stomatal conductance (BMF), energy balance and photosynthesis (Farquhar), iterated three times with longwave.
// The reference gets PAR, NIR and longwave from the leaf-resolved radiation plug-in; simplecanopy from its own
// scattering model and runLongwave.
//
// For each wind speed and humidity (looped in-process, so the shortwave is computed once):
//   R0                every leaf, air prescribed (the reference air temperature, humidity and wind on every leaf)
//   R1                every leaf, canopy airspace, ground at z = 0
//   R1lowest          every leaf, canopy airspace, ground taken at the lowest leaf (the energy balance default without
//                     ground primitives; the behaviour of every canopy before heights were measured from the ground)
//   S0                proxies, air prescribed
//   S1                proxies, canopy airspace, ground at z = 0
//   S1w               S1 with every proxy weighted by its own surface area (before 'represented_leaf_area')
//   S1star            proxies, air prescribed at R1's canopy air temperature and humidity, and wind as S1 put on the
//                     proxies (the profile at the crown center): isolates the proxies' leaf exchange from the coupling
//   S1star_windplant  as S1star, both proxies of a plant at the effective wind of that plant's leaves in R1
//   S1star_windclass  as S1star, the sunlit (shaded) proxy at the effective wind of the plant's sunlit (shaded) leaves
//                     in R1
// The effective wind of a set of leaves is the one giving their area-mean boundary-layer conductance, which goes as
// sqrt(u) (Pohlhausen): (sum A sqrt(u) / sum A)^2. Sunlit reference leaves are those the direct beam reaches, from a
// black direct-only PAR band.
//
// Canopy height = top of the leaves; LAI = leaf area / footprint; the reference height is z_ref_above m above the
// canopy top; no soil node (simplecanopy does not compute the radiation absorbed by the soil).
//
// simplecanopy's longwave is evaluated once: what a proxy absorbs is affine in the black-body exitance of the
// surrounding leaves, so two runLongwave calls give each proxy's coefficients, which every iteration then applies.
//
// mode = uniformwind runs only R0 and S0 (air prescribed, no airspace), with the given wind on every leaf, at the
// in-canopy wind speeds the airspace model produces and at reference-height ones: it separates the effect of the
// wind level on the proxies' error from the effect of the coupling.
//
// One CSV row per (condition, variant) is appended to out_csv, with the leaf-area-weighted mean temperature of sunlit
// and shaded leaves and the standard deviation of leaf temperature (for the proxies, of their two classes).
//
// bl_model = Graefe uses the "Graefe" boundary-layer conductance model (free, forced and mixed convection of inclined
// elliptical leaves) instead of "Pohlhausen". Every leaf's equivalent ellipse (BLConductanceModel::getLeafEllipse) is
// computed from its geometry before the leaves are wrapped into the periodic cell (wrapping moves primitives one by one,
// which would split a leaf straddling the cell edge) and given as primitive data leaf_length / leaf_width. The proxies
// get their crown's effective ellipse and inclination from SimpleCanopyModel::createProxyLeaves.
//
// Usage:
//   ./SimpleCanopyAirspaceValidation model age_days nx ny row_spacing plant_spacing hour [seed=1] [leaf_subdivisions=10] [hedge_half_width=0] [hedge_top=0] [z_ref_above=2] [out_csv=airspace_benchmark.csv] [mode=airspace|uniformwind] [bl_model=Pohlhausen|Graefe]

#include "BoundaryLayerConductanceModel.h"
#include "EnergyBalanceModel.h"
#include "PhotosynthesisModel.h"
#include "PlantArchitecture.h"
#include "RadiationModel.h"
#include "SimpleCanopyModel.h"
#include "StomatalConductanceModel.h"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>

using namespace helios;

namespace {

// Moves every primitive whose centroid lies outside the periodic unit cell [-Lx/2, Lx/2] x [-Ly/2, Ly/2] back
// into it by whole periods, so that the radiation plug-in's periodic domain matches the plant layout.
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

struct Weather {
    float wind_speed;
    float air_humidity;
};

// Canopy totals of one run.
struct CanopyResult {
    std::string variant;
    float ground_height = std::numeric_limits<float>::quiet_NaN();  // ground height given to the airspace model (m); NaN if not used
    double net_photosynthesis = 0.0;                                 // umol/s
    double transpiration = 0.0;                                      // mol/s
    double leaf_temperature = 0.0;                                   // K, leaf-area weighted
    float canopy_air_temperature = 0.f;
    float canopy_air_humidity = 0.f;
    float aerodynamic_resistance = 0.f;
    float stability_parameter = 0.f;
    uint iterations = 0;
    double sunlit_temperature = std::numeric_limits<double>::quiet_NaN();   // K, leaf-area weighted
    double shaded_temperature = std::numeric_limits<double>::quiet_NaN();   // K, leaf-area weighted
    double temperature_std = std::numeric_limits<double>::quiet_NaN();      // K, leaf-area weighted
};

// Leaf-area-weighted sums of leaf temperature for one class of leaves.
struct TemperatureSum {
    double area = 0.0, area_T = 0.0, area_T2 = 0.0;
    void add(double leaf_area, double T) {
        area += leaf_area;
        area_T += leaf_area * T;
        area_T2 += leaf_area * T * T;
    }
    void add(const TemperatureSum &other) {
        area += other.area;
        area_T += other.area_T;
        area_T2 += other.area_T2;
    }
    double mean() const {
        return area_T / area;
    }
    double std() const {
        return std::sqrt(std::max(0.0, area_T2 / area - mean() * mean()));
    }
};

// Effective wind speed of a set of leaves for the boundary-layer conductance: sums of A and A*sqrt(u).
struct WindSum {
    double area = 0.0;
    double area_sqrt_wind = 0.0;
    void add(double leaf_area, float wind) {
        area += leaf_area;
        area_sqrt_wind += leaf_area * std::sqrt(double(wind));
    }
    float effective() const {
        const double mean_sqrt = area_sqrt_wind / area;
        return float(mean_sqrt * mean_sqrt);
    }
};

void readAirspace(Context &context, CanopyResult &result) {
    context.getGlobalData("canopy_air_temperature", result.canopy_air_temperature);
    context.getGlobalData("canopy_air_humidity", result.canopy_air_humidity);
    context.getGlobalData("aerodynamic_resistance", result.aerodynamic_resistance);
    context.getGlobalData("canopy_stability_parameter", result.stability_parameter);
    context.getGlobalData("canopy_airspace_iterations", result.iterations);
}

double secondsSince(const std::chrono::steady_clock::time_point &start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 8) {
        std::cerr << "Usage: " << argv[0]
                  << " model age_days nx ny row_spacing plant_spacing hour [seed=1] [leaf_subdivisions=10] [hedge_half_width=0] [hedge_top=0] [z_ref_above=2] [out_csv=airspace_benchmark.csv]\n";
        return 1;
    }
    const auto start_time = std::chrono::steady_clock::now();
    const std::string model = argv[1];
    const float age_days = std::stof(argv[2]);
    const int2 plant_count = make_int2(std::stoi(argv[3]), std::stoi(argv[4]));
    const float row_spacing = std::stof(argv[5]);
    const float plant_spacing = std::stof(argv[6]);
    const int hour = std::stoi(argv[7]);
    const uint seed = (argc > 8) ? uint(std::stoul(argv[8])) : 1u;
    const uint leaf_subdivisions = (argc > 9) ? uint(std::stoul(argv[9])) : 10u;
    const float hedge_half_width = (argc > 10) ? std::stof(argv[10]) : 0.f;
    const float hedge_top = (argc > 11) ? std::stof(argv[11]) : 0.f;
    const float z_ref_above = (argc > 12) ? std::stof(argv[12]) : 2.f;
    const std::string out_csv = (argc > 13) ? argv[13] : "airspace_benchmark.csv";
    const std::string mode = (argc > 14) ? argv[14] : "airspace";
    if (mode != "airspace" && mode != "uniformwind") {
        std::cerr << "mode must be 'airspace' or 'uniformwind', not '" << mode << "'.\n";
        return 1;
    }
    const bool uniform_wind_mode = (mode == "uniformwind");
    const std::string bl_model = (argc > 15) ? argv[15] : "Pohlhausen";
    if (bl_model != "Pohlhausen" && bl_model != "Graefe") {
        std::cerr << "bl_model must be 'Pohlhausen' or 'Graefe', not '" << bl_model << "'.\n";
        return 1;
    }
    const bool graefe = (bl_model == "Graefe");

    // In uniformwind mode, 0.07, 0.28 and 0.7 m/s are the effective in-canopy leaf winds of the airspace runs at reference winds 0.5, 2 and 5 m/s (bean).
    const std::vector<Weather> conditions = uniform_wind_mode ? std::vector<Weather>{{0.07f, 0.2f}, {0.07f, 0.6f}, {0.28f, 0.2f}, {0.28f, 0.6f}, {0.7f, 0.2f}, {0.7f, 0.6f}, {2.f, 0.2f}, {2.f, 0.6f}, {5.f, 0.2f}, {5.f, 0.6f}}
                                                              : std::vector<Weather>{{0.5f, 0.2f}, {0.5f, 0.6f}, {2.f, 0.2f}, {2.f, 0.6f}, {5.f, 0.2f}, {5.f, 0.6f}};

    // Weather and optical properties (as SimpleCanopyLeafExchangeValidation).
    const float air_temperature = 303.f;
    const float air_CO2 = 400.f;
    const float diffuse_shortwave = 100.f;
    const float PAR_fraction = 0.46f;
    const float rho_PAR = 0.10f, tau_PAR = 0.05f, rho_soil_PAR = 0.15f;
    const float rho_NIR = 0.45f, tau_NIR = 0.40f, rho_soil_NIR = 0.30f;
    const float leaf_emissivity = 0.97f;
    const float ground_emissivity = 0.95f;
    const float sigma = 5.670374e-8f;
    const float sky_longwave = 0.8f * sigma * std::pow(air_temperature, 4.f);
    const int iterations = 3;
    const float airspace_tolerance_K = 1e-3f;
    const float ground_height = 0.f;

    const float hour_angle_deg = 15.f * float(hour - 12);
    const float zenith = deg2rad(std::fabs(hour_angle_deg));
    const float relative_bearing = deg2rad((hour < 12) ? 90.f : 270.f);
    const vec3 sun_dir = make_vec3(std::sin(zenith) * std::sin(relative_bearing), std::sin(zenith) * std::cos(relative_bearing), std::cos(zenith));
    const float DNI = directNormalIrradiance(zenith);
    const float PAR_direct = PAR_fraction * DNI, NIR_direct = (1.f - PAR_fraction) * DNI;
    const float PAR_diffuse = PAR_fraction * diffuse_shortwave, NIR_diffuse = (1.f - PAR_fraction) * diffuse_shortwave;

    const float footprint_Lx = float(plant_count.x) * row_spacing;
    const float footprint_Ly = float(plant_count.y) * plant_spacing;

    // ============================================================
    // Plants (leaves only) and ground
    // ============================================================
    Context context;
    context.seedRandomGenerator(seed);
    PlantArchitecture plantarchitecture(&context);
    plantarchitecture.disableMessages();
    plantarchitecture.loadPlantModelFromLibrary(model);
    {
        std::map<std::string, ShootParameters> shoot_parameters = plantarchitecture.getCurrentShootParameters();
        for (auto &shoot : shoot_parameters) {
            shoot.second.phytomer_parameters.leaf.prototype.subdivisions = leaf_subdivisions;
        }
        plantarchitecture.updateCurrentShootParameters(shoot_parameters);
    }
    std::map<std::string, float> build_parameters;
    if (model.rfind("grapevine", 0) == 0) {
        build_parameters["vine_spacing"] = plant_spacing;
    }
    const std::vector<uint> plantIDs = plantarchitecture.buildPlantCanopyFromLibrary(nullorigin, make_vec2(row_spacing, plant_spacing), plant_count, age_days, 1.f, build_parameters);

    if (hedge_half_width > 0.f || hedge_top > 0.f) {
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
                if (outside) {
                    cut_objIDs.push_back(objID);
                }
            }
            context.deleteObject(cut_objIDs);
        }
    }

    std::vector<std::vector<uint>> leaf_UUIDs(plantIDs.size());
    std::vector<uint> all_leaves;
    for (size_t p = 0; p < plantIDs.size(); ++p) {
        std::vector<uint> leaf_objIDs = plantarchitecture.getPlantLeafObjectIDs(plantIDs[p]);
        leaf_objIDs.erase(std::remove_if(leaf_objIDs.begin(), leaf_objIDs.end(), [&](uint objID) { return !context.doesObjectExist(objID); }), leaf_objIDs.end());
        leaf_UUIDs[p] = context.getObjectPrimitiveUUIDs(leaf_objIDs);
        if (graefe) {
            for (uint objID : leaf_objIDs) {
                const BLConductanceModel::LeafEllipse ellipse = BLConductanceModel::getLeafEllipse(&context, context.getObjectPrimitiveUUIDs(objID));
                context.setPrimitiveData(context.getObjectPrimitiveUUIDs(objID), "leaf_length", ellipse.length);
                context.setPrimitiveData(context.getObjectPrimitiveUUIDs(objID), "leaf_width", ellipse.width);
            }
        }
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
    context.setPrimitiveData(ground_UUIDs, "temperature", air_temperature);

    context.setPrimitiveData(all_leaves, "reflectivity_PAR", rho_PAR);
    context.setPrimitiveData(all_leaves, "transmissivity_PAR", tau_PAR);
    context.setPrimitiveData(all_leaves, "reflectivity_NIR", rho_NIR);
    context.setPrimitiveData(all_leaves, "transmissivity_NIR", tau_NIR);
    context.setPrimitiveData(all_leaves, "emissivity_LW", leaf_emissivity);
    context.setPrimitiveData(all_leaves, "reflectivity_LW", 1.f - leaf_emissivity);

    double leaf_area_total = 0.0;
    for (uint UUID : all_leaves) {
        leaf_area_total += context.getPrimitiveArea(UUID);
    }
    const float LAI = float(leaf_area_total / double(footprint_Lx * footprint_Ly));
    vec2 xbounds, ybounds, zbounds;
    context.getDomainBoundingBox(all_leaves, xbounds, ybounds, zbounds);
    const float canopy_height = zbounds.y - ground_height;
    const float lowest_leaf = zbounds.x;
    const float reference_height = canopy_height + z_ref_above;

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

    std::cout << "Model " << model << ", age " << age_days << " d, " << plant_count.x << " x " << plant_count.y << " plants at " << row_spacing << " x " << plant_spacing << " m, hour " << hour << ": LAI "
              << LAI << ", " << all_leaves.size() << " leaf primitives between " << lowest_leaf << " and " << zbounds.y << " m, reference height " << reference_height << " m.\n";

    BLConductanceModel boundarylayer(&context);
    boundarylayer.disableMessages();
    if (graefe) {
        boundarylayer.setBoundaryLayerModel(all_leaves, "Graefe");
    }
    std::cout << "Boundary-layer conductance model " << bl_model << ".\n";
    StomatalConductanceModel stomatal(&context);
    stomatal.disableMessages();
    PhotosynthesisModel photosynthesis(&context);
    photosynthesis.disableMessages();

    auto setLeafInputs = [&](const std::vector<uint> &UUIDs, float T_air, float RH_air, float wind) {
        context.setPrimitiveData(UUIDs, "air_temperature", T_air);
        context.setPrimitiveData(UUIDs, "air_humidity", RH_air);
        context.setPrimitiveData(UUIDs, "wind_speed", wind);
        context.setPrimitiveData(UUIDs, "air_CO2", air_CO2);
        context.setPrimitiveData(UUIDs, "temperature", air_temperature);
    };
    auto setReference = [&](const Weather &weather) {
        context.setGlobalData("air_temperature_reference", air_temperature);
        context.setGlobalData("air_humidity_reference", weather.air_humidity);
        context.setGlobalData("wind_speed_reference", weather.wind_speed);
    };
    // Energy balance for one run. ground: NaN = airspace off; +inf = airspace with the default ground.
    const float default_ground = std::numeric_limits<float>::infinity();
    const float no_airspace = std::numeric_limits<float>::quiet_NaN();
    auto makeEnergyBalance = [&](const std::vector<uint> &UUIDs, float ground) {
        auto energybalance = std::make_unique<EnergyBalanceModel>(&context);
        energybalance->disableMessages();
        energybalance->addRadiationBand(std::vector<std::string>{"PAR", "NIR", "LW"});
        if (!std::isnan(ground)) {
            energybalance->enableCanopyAirspaceModel(UUIDs, {}, canopy_height, reference_height, LAI, 1);
            energybalance->setCanopyAirspaceConvergence(airspace_tolerance_K, 200);
            if (std::isfinite(ground)) {
                energybalance->setCanopyAirspaceGroundHeight(ground);
            }
        }
        return energybalance;
    };

    std::vector<std::vector<CanopyResult>> results(conditions.size());
    // Effective wind of each plant's leaves in R1, for all, sunlit and shaded leaves, per condition.
    struct PlantWinds {
        float all, sunlit, shaded;
    };
    std::vector<std::vector<PlantWinds>> reference_winds(conditions.size(), std::vector<PlantWinds>(plantIDs.size()));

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

        std::vector<std::vector<char>> leaf_sunlit(plantIDs.size());
        for (size_t p = 0; p < plantIDs.size(); ++p) {
            for (uint UUID : leaf_UUIDs[p]) {
                float PAR_unscattered_direct = 0.f;
                context.getPrimitiveData(UUID, "radiation_flux_PARdir", PAR_unscattered_direct);
                const float unshaded = std::fabs(context.getPrimitiveNormal(UUID) * sun_dir) * PAR_direct;
                leaf_sunlit[p].push_back(unshaded > 1e-6f && PAR_unscattered_direct > 0.5f * unshaded);
            }
        }

        auto runReference = [&](const std::string &variant, const Weather &weather, float ground) {
            setLeafInputs(all_leaves, air_temperature, weather.air_humidity, weather.wind_speed);
            setReference(weather);
            auto energybalance = makeEnergyBalance(all_leaves, ground);
            for (int iteration = 0; iteration < iterations; ++iteration) {
                radiation.runBand("LW");
                boundarylayer.run(all_leaves);
                stomatal.run(all_leaves);
                energybalance->run(all_leaves);
            }
            photosynthesis.run(all_leaves);
            CanopyResult result;
            result.variant = variant;
            result.ground_height = std::isnan(ground) ? no_airspace : (std::isfinite(ground) ? ground : lowest_leaf);
            double area_sum = 0.0;
            TemperatureSum sunlit_T, shaded_T;
            for (size_t p = 0; p < plantIDs.size(); ++p) {
                for (size_t i = 0; i < leaf_UUIDs[p].size(); ++i) {
                    const uint UUID = leaf_UUIDs[p][i];
                    const double area = context.getPrimitiveArea(UUID);
                    float A = 0.f, latent = 0.f, T = 0.f;
                    context.getPrimitiveData(UUID, "net_photosynthesis", A);
                    context.getPrimitiveData(UUID, "latent_flux", latent);
                    context.getPrimitiveData(UUID, "temperature", T);
                    result.net_photosynthesis += double(A) * area;
                    result.transpiration += double(latent) * area / 44000.0;
                    result.leaf_temperature += double(T) * area;
                    area_sum += area;
                    (leaf_sunlit[p][i] ? sunlit_T : shaded_T).add(area, T);
                }
            }
            result.leaf_temperature /= area_sum;
            TemperatureSum all_T = sunlit_T;
            all_T.add(shaded_T);
            result.sunlit_temperature = sunlit_T.mean();
            result.shaded_temperature = shaded_T.mean();
            result.temperature_std = all_T.std();
            if (!std::isnan(ground)) {
                readAirspace(context, result);
            }
            return result;
        };

        for (size_t c = 0; c < conditions.size(); ++c) {
            results[c].push_back(runReference("R0", conditions[c], no_airspace));
            if (uniform_wind_mode) {
                std::cout << "  reference u " << conditions[c].wind_speed << " RH " << conditions[c].air_humidity << " done at " << std::fixed << std::setprecision(0) << secondsSince(start_time) << " s\n" << std::flush;
                continue;
            }
            results[c].push_back(runReference("R1lowest", conditions[c], default_ground));
            results[c].push_back(runReference("R1", conditions[c], ground_height));
            // The wind the airspace model put on each leaf in R1, which is the last reference run.
            for (size_t p = 0; p < plantIDs.size(); ++p) {
                WindSum all, sunlit, shaded;
                for (size_t i = 0; i < leaf_UUIDs[p].size(); ++i) {
                    const uint UUID = leaf_UUIDs[p][i];
                    float wind = 0.f;
                    context.getPrimitiveData(UUID, "wind_speed", wind);
                    const double area = context.getPrimitiveArea(UUID);
                    all.add(area, wind);
                    (leaf_sunlit[p][i] ? sunlit : shaded).add(area, wind);
                }
                reference_winds[c][p] = {all.effective(), sunlit.effective(), shaded.effective()};
            }
            std::cout << "  reference u " << conditions[c].wind_speed << " RH " << conditions[c].air_humidity << " done at " << std::fixed << std::setprecision(0) << secondsSince(start_time) << " s\n" << std::flush;
        }
    }

    // ============================================================
    // simplecanopy with proxy leaves
    // ============================================================
    simplecanopy.createProxyLeaves();
    const std::vector<uint> proxies = simplecanopy.getAllProxyLeafUUIDs();
    if (graefe) {
        // createProxyLeaves() gave the proxies the crowns' leaf ellipse and inclination.
        for (size_t p = 0; p < plantIDs.size(); ++p) {
            const uint UUID = simplecanopy.getProxyLeaves(plantIDs[p]).sunlit_UUID;
            float length = 0.f, width = 0.f;
            context.getPrimitiveData(UUID, "leaf_length", length);
            context.getPrimitiveData(UUID, "leaf_width", width);
            std::cout << "  plant " << plantIDs[p] << " proxy ellipse " << std::setprecision(3) << length << " x " << width << " m, inclination "
                      << rad2deg(std::acos(context.getPrimitiveNormal(UUID).z)) << " deg\n";
        }
        boundarylayer.setBoundaryLayerModel(proxies, "Graefe");
    }
    simplecanopy.run("PAR", sun_dir, PAR_direct, PAR_diffuse);
    simplecanopy.run("NIR", sun_dir, NIR_direct, NIR_diffuse);
    std::vector<float> represented_leaf_area(proxies.size());
    for (size_t i = 0; i < proxies.size(); ++i) {
        context.getPrimitiveData(proxies[i], "represented_leaf_area", represented_leaf_area[i]);
    }

    // Longwave absorbed by each proxy = offset + slope * sigma T_leaf^4 for the leaves around it, from two runLongwave
    // passes with the surrounding leaves at two temperatures.
    std::vector<float> longwave_offset(proxies.size()), longwave_slope(proxies.size());
    {
        const float T_low = 250.f;
        std::vector<float> flux_low(proxies.size()), flux_air(proxies.size());
        simplecanopy.runLongwave("LW", sun_dir, sky_longwave, T_low, air_temperature, leaf_emissivity, ground_emissivity);
        for (size_t i = 0; i < proxies.size(); ++i) {
            context.getPrimitiveData(proxies[i], "radiation_flux_LW", flux_low[i]);
        }
        simplecanopy.runLongwave("LW", sun_dir, sky_longwave, air_temperature, air_temperature, leaf_emissivity, ground_emissivity);
        const float exitance_low = sigma * std::pow(T_low, 4.f);
        const float exitance_air = sigma * std::pow(air_temperature, 4.f);
        for (size_t i = 0; i < proxies.size(); ++i) {
            context.getPrimitiveData(proxies[i], "radiation_flux_LW", flux_air[i]);
            longwave_slope[i] = (flux_air[i] - flux_low[i]) / (exitance_air - exitance_low);
            longwave_offset[i] = flux_low[i] - longwave_slope[i] * exitance_low;
        }
    }
    auto applyLongwave = [&](float surroundings_temperature) {
        const float exitance = sigma * std::pow(surroundings_temperature, 4.f);
        for (size_t i = 0; i < proxies.size(); ++i) {
            context.setPrimitiveData(proxies[i], "radiation_flux_LW", longwave_offset[i] + longwave_slope[i] * exitance);
        }
    };
    std::cout << "  simplecanopy shortwave and longwave views done at " << std::fixed << std::setprecision(0) << secondsSince(start_time) << " s\n" << std::flush;

    // Air prescribed on the proxies, for the S1star variants.
    struct AirOverride {
        float temperature;
        float humidity;
        std::vector<float> wind_speed;  // per proxy
    };
    auto runProxies = [&](const std::string &variant, const Weather &weather, float ground, bool area_weighted, const AirOverride *air_override) {
        if (area_weighted) {
            context.clearPrimitiveData(proxies, "represented_leaf_area");
        } else {
            for (size_t i = 0; i < proxies.size(); ++i) {
                context.setPrimitiveData(proxies[i], "represented_leaf_area", represented_leaf_area[i]);
            }
        }
        if (air_override != nullptr) {
            setLeafInputs(proxies, air_override->temperature, air_override->humidity, weather.wind_speed);
            for (size_t i = 0; i < proxies.size(); ++i) {
                context.setPrimitiveData(proxies[i], "wind_speed", air_override->wind_speed[i]);
            }
        } else {
            setLeafInputs(proxies, air_temperature, weather.air_humidity, weather.wind_speed);
        }
        setReference(weather);
        auto energybalance = makeEnergyBalance(proxies, ground);
        float surroundings_temperature = air_temperature;
        for (int iteration = 0; iteration < iterations; ++iteration) {
            applyLongwave(surroundings_temperature);
            boundarylayer.run(proxies);
            stomatal.run(proxies);
            energybalance->run(proxies);
            photosynthesis.run(proxies);
            double weighted_temperature = 0.0, area = 0.0;
            for (uint plantID : plantIDs) {
                const PlantLeafExchange exchange = simplecanopy.getPlantLeafExchange(plantID);
                weighted_temperature += double(exchange.mean_leaf_temperature) * exchange.leaf_area;
                area += exchange.leaf_area;
            }
            surroundings_temperature = float(weighted_temperature / area);
        }
        CanopyResult result;
        result.variant = variant;
        result.ground_height = std::isnan(ground) ? no_airspace : ground;
        double area_sum = 0.0;
        TemperatureSum sunlit_T, shaded_T;
        for (uint plantID : plantIDs) {
            const PlantLeafExchange exchange = simplecanopy.getPlantLeafExchange(plantID);
            result.net_photosynthesis += exchange.net_photosynthesis;
            result.transpiration += exchange.transpiration;
            result.leaf_temperature += double(exchange.mean_leaf_temperature) * exchange.leaf_area;
            area_sum += exchange.leaf_area;
            const ProxyLeaves proxy = simplecanopy.getProxyLeaves(plantID);
            float T_sunlit = 0.f, T_shaded = 0.f;
            context.getPrimitiveData(proxy.sunlit_UUID, "temperature", T_sunlit);
            context.getPrimitiveData(proxy.shaded_UUID, "temperature", T_shaded);
            sunlit_T.add(exchange.sunlit_leaf_area, T_sunlit);
            shaded_T.add(exchange.leaf_area - exchange.sunlit_leaf_area, T_shaded);
        }
        result.leaf_temperature /= area_sum;
        TemperatureSum all_T = sunlit_T;
        all_T.add(shaded_T);
        result.sunlit_temperature = sunlit_T.mean();
        result.shaded_temperature = shaded_T.mean();
        result.temperature_std = all_T.std();
        if (!std::isnan(ground)) {
            readAirspace(context, result);
        }
        return result;
    };

    for (size_t c = 0; c < conditions.size(); ++c) {
        const Weather &weather = conditions[c];
        if (uniform_wind_mode) {
            results[c].push_back(runProxies("S0", weather, no_airspace, false, nullptr));
            continue;
        }
        // A copy: the push_backs below reallocate results[c].
        const CanopyResult R1 = results[c][2];
        results[c].push_back(runProxies("S0", weather, no_airspace, false, nullptr));
        results[c].push_back(runProxies("S1", weather, ground_height, false, nullptr));

        AirOverride proxy_wind{R1.canopy_air_temperature, R1.canopy_air_humidity, {}};
        for (uint UUID : proxies) {
            float wind = 0.f;
            context.getPrimitiveData(UUID, "wind_speed", wind);
            proxy_wind.wind_speed.push_back(wind);
        }
        results[c].push_back(runProxies("S1w", weather, ground_height, true, nullptr));
        results[c].push_back(runProxies("S1star", weather, no_airspace, false, &proxy_wind));

        AirOverride plant_wind{R1.canopy_air_temperature, R1.canopy_air_humidity, std::vector<float>(proxies.size())};
        AirOverride class_wind = plant_wind;
        std::cout << "\n  u " << weather.wind_speed << " RH " << weather.air_humidity << ": effective wind (m/s) plant | sunlit leaves | shaded leaves (R1)  vs  sunlit proxy | shaded proxy (S1)\n";
        for (size_t p = 0; p < plantIDs.size(); ++p) {
            const ProxyLeaves proxy = simplecanopy.getProxyLeaves(plantIDs[p]);
            for (size_t i = 0; i < proxies.size(); ++i) {
                if (proxies[i] == proxy.sunlit_UUID) {
                    plant_wind.wind_speed[i] = reference_winds[c][p].all;
                    class_wind.wind_speed[i] = reference_winds[c][p].sunlit;
                } else if (proxies[i] == proxy.shaded_UUID) {
                    plant_wind.wind_speed[i] = reference_winds[c][p].all;
                    class_wind.wind_speed[i] = reference_winds[c][p].shaded;
                }
            }
            float proxy_sunlit_wind = 0.f, proxy_shaded_wind = 0.f;
            for (size_t i = 0; i < proxies.size(); ++i) {
                if (proxies[i] == proxy.sunlit_UUID) {
                    proxy_sunlit_wind = proxy_wind.wind_speed[i];
                } else if (proxies[i] == proxy.shaded_UUID) {
                    proxy_shaded_wind = proxy_wind.wind_speed[i];
                }
            }
            std::cout << "    plant " << plantIDs[p] << ": " << std::setprecision(3) << reference_winds[c][p].all << " | " << reference_winds[c][p].sunlit << " | " << reference_winds[c][p].shaded << "  vs  "
                      << proxy_sunlit_wind << " | " << proxy_shaded_wind << "\n";
        }
        results[c].push_back(runProxies("S1star_windplant", weather, no_airspace, false, &plant_wind));
        results[c].push_back(runProxies("S1star_windclass", weather, no_airspace, false, &class_wind));
    }
    std::cout << "\nsimplecanopy runs done at " << std::fixed << std::setprecision(0) << secondsSince(start_time) << " s\n";

    // ============================================================
    // Output
    // ============================================================
    const bool write_header = !std::ifstream(out_csv).good();
    std::ofstream csv(out_csv, std::ios::app);
    if (write_header) {
        csv << "model,age_days,nx,ny,hour,LAI,canopy_height,lowest_leaf,z_ref,wind_speed,air_humidity,variant,ground_height,A_umol_s,E_mol_s,T_leaf_K,T_ac_K,RH_ac,r_a_s_m,zeta,iterations,T_sunlit_K,T_shaded_K,T_std_K\n";
    }
    for (size_t c = 0; c < conditions.size(); ++c) {
        std::cout << "\nu " << conditions[c].wind_speed << " m/s, RH " << conditions[c].air_humidity << "\n";
        std::cout << "  variant           ground(m)   A(umol/s)   E(mmol/s)   T_leaf(K)   T_ac-Tref(K)   RH_ac   r_a(s/m)   zeta   iters   T_sun(K)  T_shade(K)  T_std(K)\n";
        for (const CanopyResult &r : results[c]) {
            csv << model << "," << age_days << "," << plant_count.x << "," << plant_count.y << "," << hour << "," << LAI << "," << canopy_height << "," << lowest_leaf << "," << reference_height << ","
                << conditions[c].wind_speed << "," << conditions[c].air_humidity << "," << r.variant << "," << r.ground_height << "," << r.net_photosynthesis << "," << r.transpiration << "," << r.leaf_temperature
                << "," << r.canopy_air_temperature << "," << r.canopy_air_humidity << "," << r.aerodynamic_resistance << "," << r.stability_parameter << "," << r.iterations << "," << r.sunlit_temperature << "," << r.shaded_temperature << "," << r.temperature_std << "\n";
            const bool has_air = r.iterations > 0;
            std::cout << "  " << std::left << std::setw(17) << r.variant << std::right << std::fixed << std::setprecision(2) << std::setw(10) << r.ground_height << std::setw(12) << r.net_photosynthesis
                      << std::setw(12) << std::setprecision(3) << 1000.0 * r.transpiration << std::setw(12) << std::setprecision(2) << r.leaf_temperature << std::setw(15)
                      << (has_air ? r.canopy_air_temperature - air_temperature : 0.f) << std::setw(8) << (has_air ? r.canopy_air_humidity : 0.f) << std::setw(11) << r.aerodynamic_resistance << std::setw(7)
                      << r.stability_parameter << std::setw(8) << r.iterations << std::setw(11) << r.sunlit_temperature << std::setw(12) << r.shaded_temperature << std::setw(10) << r.temperature_std << "\n";
        }
    }
    std::cout << "\nTotal " << std::fixed << std::setprecision(0) << secondsSince(start_time) << " s\n";
    return 0;
}
