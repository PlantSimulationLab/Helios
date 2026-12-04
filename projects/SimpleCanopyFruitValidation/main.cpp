// SimpleCanopyFruitValidation
//
// Fruit temperature from simplecanopy's fruit probes, compared with a fruit-resolved reference.
//
// Reference: the radiation plug-in on every leaf and every fruit primitive (PAR and NIR with leaf, fruit and
// soil scattering, an emitting LW band, and a black direct-only PAR band that measures how much of each fruit
// the sun reaches). Leaves get their temperature from the leaf-level plug-ins as in
// SimpleCanopyLeafExchangeValidation. Each fruit is then one lumped body: its absorbed radiation per unit
// surface area is the area-weighted mean over its primitives, and one energy balance per fruit (Sphere
// boundary layer, no evaporation) gives its temperature. Leaf and fruit temperatures feed back on the
// longwave, iterated three times.
//
// simplecanopy: envelopes fit to the leaves; one fruit probe per fruit (addFruitProbesFromPlant, the same
// fruit bodies as the reference); PAR and NIR with scattering, runLongwave; the same leaf-level plug-ins on
// the leaf proxies, and the boundary layer (Sphere) and energy balance on the fruit proxies. Then again with
// probes placed from a height x depth distribution fitted to the actual fruit positions
// (addFruitProbesFromDistribution), the route for assimilating field fruit counts.
//
// Canopy periodic, sun at the equinox at the equator, rows along y. Leaves and fruit only (wood removed).
//
// Usage:
//   ./SimpleCanopyFruitValidation model age_days nx ny row_spacing plant_spacing [hour=12] [row_bearing_deg=0] [seed=1] [ground_dT=0] [N_height=5] [N_depth=3]

#include "BoundaryLayerConductanceModel.h"
#include "CollisionDetection.h"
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

float directNormalIrradiance(float zenith_rad) {
    const float air_mass = 1.f / std::cos(zenith_rad);
    return 1361.f * std::pow(0.7f, std::pow(air_mass, 0.678f));
}

vec3 primitiveCentroid(Context &context, uint UUID) {
    const std::vector<vec3> vertices = context.getPrimitiveVertices(UUID);
    vec3 centroid = make_vec3(0.f, 0.f, 0.f);
    for (const vec3 &vertex : vertices) {
        centroid = centroid + vertex;
    }
    return centroid / float(vertices.size());
}

vec3 periodicShift(const vec3 &point, float Lx, float Ly) {
    return make_vec3(-Lx * std::round(point.x / Lx), -Ly * std::round(point.y / Ly), 0.f);
}

std::string percentError(double value, double reference) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(1) << std::showpos << 100.0 * (value - reference) / reference << "%";
    return out.str();
}

// Relative height (0 bottom, 1 top) and depth (0 side surface, 1 axis) of a point in an envelope, as defined by
// FruitDistribution. Values outside [0, 1] mean the point is outside the envelope.
void relativeHeightDepth(const CrownEnvelope &env, const vec3 &point, float &height, float &depth) {
    const vec3 d = point - env.center;
    const float c = std::cos(env.rotation_phi), s = std::sin(env.rotation_phi);
    const float x = (c * d.x + s * d.y) / env.half_extents.x;
    const float y = (-s * d.x + c * d.y) / env.half_extents.y;
    const float z = d.z / env.half_extents.z;
    height = 0.5f * (z + 1.f);
    if (env.shape == EnvelopeShape::ELLIPSOID) {
        const float section = std::sqrt(std::max(0.f, 1.f - z * z));
        const float r = std::sqrt(x * x + y * y);
        depth = (section > 1e-6f) ? 1.f - r / section : -1.f;
    } else {
        depth = 1.f - std::max(std::fabs(x), std::fabs(y));
    }
}

struct FruitResult {
    double weight = 0.0;
    double temperature = 0.0;     // K
    double shortwave = 0.0;       // W/m^2 of fruit surface, PAR + NIR
    double diffuse_part = 0.0;    // W/m^2, shortwave minus the unscattered beam
    double longwave = 0.0;        // W/m^2
    double sunlit = 0.0;          // sunlit fraction (reference: lit projected fraction; simplecanopy: probability)
    double z = 0.0;
};

} // namespace

int main(int argc, char **argv) {

    if (argc < 7) {
        std::cerr << "Usage: " << argv[0] << " model age_days nx ny row_spacing plant_spacing [hour=12] [row_bearing_deg=0] [seed=1] [ground_dT=0] [N_height=5] [N_depth=3]\n";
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
    const float ground_dT = (argc > 10) ? std::stof(argv[10]) : 0.f;
    const uint N_height = (argc > 11) ? uint(std::stoul(argv[11])) : 5u;
    const uint N_depth = (argc > 12) ? uint(std::stoul(argv[12])) : 3u;

    // Weather and optical properties (leaves as in SimpleCanopyLeafExchangeValidation).
    const float air_temperature = 303.f;
    const float air_humidity = 0.4f;
    const float wind_speed = 2.f;
    const float air_CO2 = 400.f;
    const float diffuse_shortwave = 100.f;
    const float PAR_fraction = 0.46f;
    const float rho_PAR = 0.10f, tau_PAR = 0.05f, rho_soil_PAR = 0.15f;
    const float rho_NIR = 0.45f, tau_NIR = 0.40f, rho_soil_NIR = 0.30f;
    const float leaf_emissivity = 0.97f;
    const float ground_emissivity = 0.95f;
    const float sky_emissivity = 0.8f;
    // Fruit: opaque; dark berries absorb more than apples.
    const bool grape = model.rfind("grapevine", 0) == 0;
    const float fruit_alpha_PAR = grape ? 0.92f : 0.85f;
    const float fruit_alpha_NIR = grape ? 0.55f : 0.40f;
    const float fruit_emissivity = 0.95f;
    const float sigma = 5.670374e-8f;
    const float sky_longwave = sky_emissivity * sigma * std::pow(air_temperature, 4.f);
    const int iterations = 3;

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
              << ", rows at bearing " << row_bearing_deg << " deg, seed " << seed << ", ground dT " << ground_dT << " K.\n";
    std::cout << "Sun zenith " << rad2deg(zenith) << " deg; PAR " << PAR_direct << " + " << PAR_diffuse << ", NIR " << NIR_direct << " + " << NIR_diffuse << " W/m^2.\n";

    // ============================================================
    // Plants (leaves and fruit) and ground
    // ============================================================
    Context context;
    context.seedRandomGenerator(seed);
    PlantArchitecture plantarchitecture(&context);
    plantarchitecture.disableMessages();
    plantarchitecture.loadPlantModelFromLibrary(model);
    std::map<std::string, float> build_parameters;
    if (grape) {
        build_parameters["vine_spacing"] = plant_spacing;
    }
    const std::vector<uint> plantIDs = plantarchitecture.buildPlantCanopyFromLibrary(nullorigin, spacing_xy, plant_count, age_days, 1.f, build_parameters);

    std::vector<std::vector<uint>> leaf_UUIDs(plantIDs.size());
    std::vector<uint> all_leaves;
    for (size_t p = 0; p < plantIDs.size(); ++p) {
        const std::vector<uint> leaf_objIDs = plantarchitecture.getPlantLeafObjectIDs(plantIDs[p]);
        const std::vector<uint> fruit_objIDs = plantarchitecture.getPlantFruitObjectIDs(plantIDs[p]);
        leaf_UUIDs[p] = context.getObjectPrimitiveUUIDs(leaf_objIDs);
        all_leaves.insert(all_leaves.end(), leaf_UUIDs[p].begin(), leaf_UUIDs[p].end());
        std::set<uint> keep(leaf_objIDs.begin(), leaf_objIDs.end());
        keep.insert(fruit_objIDs.begin(), fruit_objIDs.end());
        std::vector<uint> other_objIDs;
        for (uint objID : plantarchitecture.getAllPlantObjectIDs(plantIDs[p])) {
            if (keep.count(objID) == 0 && context.doesObjectExist(objID)) {
                other_objIDs.push_back(objID);
            }
        }
        context.deleteObject(other_objIDs);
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

    auto setAirInputs = [&](Context &ctx, const std::vector<uint> &UUIDs) {
        ctx.setPrimitiveData(UUIDs, "air_temperature", air_temperature);
        ctx.setPrimitiveData(UUIDs, "air_humidity", air_humidity);
        ctx.setPrimitiveData(UUIDs, "wind_speed", wind_speed);
        ctx.setPrimitiveData(UUIDs, "air_CO2", air_CO2);
        ctx.setPrimitiveData(UUIDs, "temperature", air_temperature);
    };
    setAirInputs(context, all_leaves);

    // simplecanopy: envelopes fit to the leaves and one probe per fruit, before the geometry is wrapped into the cell.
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
    simplecanopy.setFruitAbsorptivity("PAR", fruit_alpha_PAR);
    simplecanopy.setFruitAbsorptivity("NIR", fruit_alpha_NIR);
    simplecanopy.setFruitAbsorptivity("LW", fruit_emissivity);

    struct ReferenceFruit {
        uint plant_index;
        std::vector<uint> UUIDs;
        double area;
        vec3 center;  // unwrapped
        float diameter;
    };
    std::vector<ReferenceFruit> fruits;
    std::vector<uint> all_fruit_UUIDs;
    size_t fruit_outward = 0, fruit_primitives = 0;
    for (size_t p = 0; p < plantIDs.size(); ++p) {
        if (plantarchitecture.getPlantFruitObjectIDs(plantIDs[p]).empty()) {
            continue;
        }
        simplecanopy.addFruitProbesFromPlant(plantIDs[p]);
        for (const FruitProbe &probe : simplecanopy.getFruitProbes(plantIDs[p])) {
            ReferenceFruit fruit{uint(p), probe.source_UUIDs, 0.0, probe.position, probe.diameter};
            for (uint UUID : probe.source_UUIDs) {
                fruit.area += context.getPrimitiveArea(UUID);
                ++fruit_primitives;
                if (context.getPrimitiveNormal(UUID) * (primitiveCentroid(context, UUID) - probe.position) > 0.f) {
                    ++fruit_outward;
                }
            }
            all_fruit_UUIDs.insert(all_fruit_UUIDs.end(), probe.source_UUIDs.begin(), probe.source_UUIDs.end());
            fruits.push_back(fruit);
        }
    }
    if (fruits.empty()) {
        std::cerr << "No fruit on any plant at this age.\n";
        return 1;
    }
    {
        double diameter_sum = 0.0;
        for (const ReferenceFruit &fruit : fruits) {
            diameter_sum += fruit.diameter;
        }
        double leaf_area_total = 0.0;
        for (uint UUID : all_leaves) {
            leaf_area_total += context.getPrimitiveArea(UUID);
        }
        std::cout << "Fruit objects " << [&]() { size_t n = 0; for (uint plantID : plantIDs) n += plantarchitecture.getPlantFruitObjectIDs(plantID).size(); return n; }() << ". Leaf area index " << std::setprecision(3) << leaf_area_total / double(footprint_Lx * footprint_Ly) << "; " << fruits.size() << " fruit (mean diameter " << 100.0 * diameter_sum / double(fruits.size())
                  << " cm), " << std::setprecision(4) << 100.0 * double(fruit_outward) / double(fruit_primitives) << "% of fruit primitive normals point outward.\n";
    }
    // Fruit surfaces are closed and treated as one-sided, which needs outward normals.
    if (double(fruit_outward) < 0.99 * double(fruit_primitives)) {
        std::cerr << "Fruit meshes do not have outward normals; one-sided fruit would absorb from the inside.\n";
        return 1;
    }
    context.setPrimitiveData(all_fruit_UUIDs, "twosided_flag", uint(0));
    // A user-assigned material's two-sided flag takes precedence over the primitive data: make the fruit materials
    // one-sided, provided no leaf shares them.
    {
        std::set<std::string> fruit_materials, leaf_materials;
        for (uint UUID : all_fruit_UUIDs) {
            if (context.getPrimitiveTwosidedFlag(UUID) != 0) {
                fruit_materials.insert(context.getPrimitiveMaterialLabel(UUID));
            }
        }
        for (uint UUID : all_leaves) {
            leaf_materials.insert(context.getPrimitiveMaterialLabel(UUID));
        }
        for (const std::string &material : fruit_materials) {
            if (leaf_materials.count(material) > 0) {
                std::cerr << "Fruit material " << material << " is shared with leaves; cannot make it one-sided.\n";
                return 1;
            }
            std::cout << "Fruit material " << material << " was two-sided; set to one-sided.\n";
            context.setMaterialTwosidedFlag(material, 0);
        }
        for (uint UUID : all_fruit_UUIDs) {
            if (context.getPrimitiveTwosidedFlag(UUID) != 0) {
                std::cerr << "Fruit primitive " << UUID << " is still two-sided.\n";
                return 1;
            }
        }
    }
    context.setPrimitiveData(all_fruit_UUIDs, "reflectivity_PAR", 1.f - fruit_alpha_PAR);
    context.setPrimitiveData(all_fruit_UUIDs, "transmissivity_PAR", 0.f);
    context.setPrimitiveData(all_fruit_UUIDs, "reflectivity_NIR", 1.f - fruit_alpha_NIR);
    context.setPrimitiveData(all_fruit_UUIDs, "transmissivity_NIR", 0.f);
    context.setPrimitiveData(all_fruit_UUIDs, "emissivity_LW", fruit_emissivity);
    context.setPrimitiveData(all_fruit_UUIDs, "reflectivity_LW", 1.f - fruit_emissivity);
    context.setPrimitiveData(all_fruit_UUIDs, "temperature", air_temperature);

    // Wrap leaves per primitive and fruit per fruit into the periodic cell.
    for (uint UUID : all_leaves) {
        const vec3 shift = periodicShift(primitiveCentroid(context, UUID), footprint_Lx, footprint_Ly);
        if (shift.x != 0.f || shift.y != 0.f) {
            context.translatePrimitive(UUID, shift);
        }
    }
    for (const ReferenceFruit &fruit : fruits) {
        const vec3 shift = periodicShift(fruit.center, footprint_Lx, footprint_Ly);
        if (shift.x != 0.f || shift.y != 0.f) {
            context.translatePrimitive(fruit.UUIDs, shift);
        }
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

    // Lumped fruit bodies for the reference energy balance, in their own Context.
    Context fruit_context;
    std::vector<uint> lumped_UUIDs;
    for (const ReferenceFruit &fruit : fruits) {
        const uint UUID = fruit_context.addPatch(nullorigin, make_vec2(0.01f, 0.01f));
        fruit_context.setPrimitiveData(UUID, "object_length", fruit.diameter);
        lumped_UUIDs.push_back(UUID);
    }
    fruit_context.setPrimitiveData(lumped_UUIDs, "twosided_flag", uint(0));
    fruit_context.setPrimitiveData(lumped_UUIDs, "moisture_conductance", 0.f);
    fruit_context.setPrimitiveData(lumped_UUIDs, "emissivity_LW", fruit_emissivity);
    setAirInputs(fruit_context, lumped_UUIDs);
    BLConductanceModel fruit_boundarylayer(&fruit_context);
    fruit_boundarylayer.disableMessages();
    fruit_boundarylayer.setBoundaryLayerModel(lumped_UUIDs, "Sphere");
    EnergyBalanceModel fruit_energybalance(&fruit_context);
    fruit_energybalance.disableMessages();
    fruit_energybalance.addRadiationBand(std::vector<std::string>{"PAR", "NIR", "LW"});

    // ============================================================
    // Fruit-resolved reference
    // ============================================================
    std::vector<FruitResult> reference(fruits.size());
    double reference_leaf_temperature = 0.0;
    // The reference is cached per set of arguments, so that simplecanopy can be rerun without the radiation model.
    std::string cache_name = "reference";
    for (int a = 1; a < argc && a <= 10; ++a) {
        cache_name += std::string("_") + argv[a];
    }
    cache_name += ".txt";
    bool cached = false;
    {
        std::ifstream cache(cache_name);
        size_t N = 0;
        if (cache >> N >> reference_leaf_temperature && N == fruits.size()) {
            for (FruitResult &r : reference) {
                cache >> r.weight >> r.temperature >> r.shortwave >> r.diffuse_part >> r.longwave >> r.sunlit >> r.z;
            }
            cached = bool(cache);
        }
    }
    if (cached) {
        std::cout << "Reference read from " << cache_name << ".\n";
    } else {
        RadiationModel radiation(&context);
        radiation.disableMessages();
        const uint sun_source = radiation.addCollimatedRadiationSource(sun_dir);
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
        std::vector<uint> geometry = all_leaves;
        geometry.insert(geometry.end(), all_fruit_UUIDs.begin(), all_fruit_UUIDs.end());
        geometry.insert(geometry.end(), ground_UUIDs.begin(), ground_UUIDs.end());
        radiation.updateGeometry(geometry);

        radiation.runBand(std::vector<std::string>{"PAR", "NIR", "PARdir"});
        auto fruitMean = [&](const ReferenceFruit &fruit, const char *label) {
            double sum = 0.0;
            for (uint UUID : fruit.UUIDs) {
                float value = 0.f;
                context.getPrimitiveData(UUID, label, value);
                sum += double(value) * context.getPrimitiveArea(UUID);
            }
            return sum / fruit.area;
        };
        std::vector<double> fruit_PAR(fruits.size()), fruit_NIR(fruits.size()), fruit_PARdir(fruits.size());
        for (size_t f = 0; f < fruits.size(); ++f) {
            fruit_PAR[f] = fruitMean(fruits[f], "radiation_flux_PAR");
            fruit_NIR[f] = fruitMean(fruits[f], "radiation_flux_NIR");
            fruit_PARdir[f] = fruitMean(fruits[f], "radiation_flux_PARdir");
            fruit_context.setPrimitiveData(lumped_UUIDs[f], "radiation_flux_PAR", float(fruit_PAR[f]));
            fruit_context.setPrimitiveData(lumped_UUIDs[f], "radiation_flux_NIR", float(fruit_NIR[f]));
        }
        for (int iteration = 0; iteration < iterations; ++iteration) {
            radiation.runBand("LW");
            boundarylayer.run(all_leaves);
            stomatal.run(all_leaves);
            energybalance.run(all_leaves);
            for (size_t f = 0; f < fruits.size(); ++f) {
                fruit_context.setPrimitiveData(lumped_UUIDs[f], "radiation_flux_LW", float(fruitMean(fruits[f], "radiation_flux_LW")));
            }
            fruit_boundarylayer.run(lumped_UUIDs);
            fruit_energybalance.run(lumped_UUIDs);
            for (size_t f = 0; f < fruits.size(); ++f) {
                float T = 0.f;
                fruit_context.getPrimitiveData(lumped_UUIDs[f], "temperature", T);
                context.setPrimitiveData(fruits[f].UUIDs, "temperature", T);
            }
        }
        for (size_t f = 0; f < fruits.size(); ++f) {
            FruitResult &r = reference[f];
            r.weight = 1.0;
            float T = 0.f, LW = 0.f;
            fruit_context.getPrimitiveData(lumped_UUIDs[f], "temperature", T);
            fruit_context.getPrimitiveData(lumped_UUIDs[f], "radiation_flux_LW", LW);
            r.temperature = T;
            r.longwave = LW;
            r.shortwave = fruit_PAR[f] + fruit_NIR[f];
            // The black PARdir band is the unscattered beam on the fruit; an unshaded sphere gets a quarter of the beam.
            r.sunlit = fruit_PARdir[f] / (0.25 * PAR_direct);
            r.diffuse_part = r.shortwave - fruit_PARdir[f] * (fruit_alpha_PAR + fruit_alpha_NIR * NIR_direct / PAR_direct);
            r.z = fruits[f].center.z;
        }
        double weighted = 0.0, area = 0.0;
        for (uint UUID : all_leaves) {
            float T = 0.f;
            context.getPrimitiveData(UUID, "temperature", T);
            weighted += double(T) * context.getPrimitiveArea(UUID);
            area += context.getPrimitiveArea(UUID);
        }
        reference_leaf_temperature = weighted / area;
        std::ofstream cache(cache_name);
        cache << std::setprecision(9) << reference.size() << " " << reference_leaf_temperature << "\n";
        for (const FruitResult &r : reference) {
            cache << r.weight << " " << r.temperature << " " << r.shortwave << " " << r.diffuse_part << " " << r.longwave << " " << r.sunlit << " " << r.z << "\n";
        }
    }

    // ============================================================
    // simplecanopy
    // ============================================================
    simplecanopy.createProxyLeaves();
    const std::vector<uint> leaf_proxies = simplecanopy.getAllProxyLeafUUIDs();

    // Runs the leaf proxies and the current fruit probes; returns per-probe results in probe order over plantIDs.
    auto runSimpleCanopy = [&](double &mean_leaf_temperature) {
        const std::vector<uint> fruit_proxies = simplecanopy.getAllFruitProxyUUIDs();
        setAirInputs(context, leaf_proxies);
        setAirInputs(context, fruit_proxies);
        context.setPrimitiveData(fruit_proxies, "moisture_conductance", 0.f);
        boundarylayer.setBoundaryLayerModel(fruit_proxies, "Sphere");
        simplecanopy.run("PAR", sun_dir, PAR_direct, PAR_diffuse);
        simplecanopy.run("NIR", sun_dir, NIR_direct, NIR_diffuse);
        float surroundings_temperature = air_temperature;
        for (int iteration = 0; iteration < iterations; ++iteration) {
            simplecanopy.runLongwave("LW", sun_dir, sky_longwave, surroundings_temperature, ground_temperature, leaf_emissivity, ground_emissivity);
            boundarylayer.run(leaf_proxies);
            stomatal.run(leaf_proxies);
            energybalance.run(leaf_proxies);
            photosynthesis.run(leaf_proxies);
            boundarylayer.run(fruit_proxies);
            energybalance.run(fruit_proxies);
            double weighted_temperature = 0.0, area = 0.0;
            for (uint plantID : plantIDs) {
                const PlantLeafExchange exchange = simplecanopy.getPlantLeafExchange(plantID);
                weighted_temperature += double(exchange.mean_leaf_temperature) * exchange.leaf_area;
                area += exchange.leaf_area;
            }
            surroundings_temperature = float(weighted_temperature / area);
        }
        mean_leaf_temperature = surroundings_temperature;

        std::vector<FruitResult> results;
        for (uint plantID : plantIDs) {
            const std::vector<FruitProbe> probes = simplecanopy.getFruitProbes(plantID);
            const std::vector<FruitProbeState> states = probes.empty() ? std::vector<FruitProbeState>{} : simplecanopy.getFruitProbeStates(plantID);
            for (size_t i = 0; i < probes.size(); ++i) {
                const double p = states[i].sunlit_probability;
                float PAR_sun = 0.f, PAR_shade = 0.f, NIR_sun = 0.f, NIR_shade = 0.f, LW = 0.f;
                context.getPrimitiveData(probes[i].sunlit_UUID, "radiation_flux_PAR", PAR_sun);
                context.getPrimitiveData(probes[i].shaded_UUID, "radiation_flux_PAR", PAR_shade);
                context.getPrimitiveData(probes[i].sunlit_UUID, "radiation_flux_NIR", NIR_sun);
                context.getPrimitiveData(probes[i].shaded_UUID, "radiation_flux_NIR", NIR_shade);
                context.getPrimitiveData(probes[i].shaded_UUID, "radiation_flux_LW", LW);
                FruitResult r;
                r.weight = states[i].weight;
                // Lit fraction of the fruit: the sun past the leaves, on the part other fruit do not hide.
                r.sunlit = p * states[i].sun_fruit_transmittance;
                r.temperature = p * states[i].temperature_sunlit + (1.0 - p) * states[i].temperature_shaded;
                r.shortwave = p * (PAR_sun + NIR_sun) + (1.0 - p) * (PAR_shade + NIR_shade);
                r.diffuse_part = PAR_shade + NIR_shade;
                r.longwave = LW;
                r.z = probes[i].position.z;
                results.push_back(r);
            }
        }
        return results;
    };

    auto summarize = [&](const std::vector<FruitResult> &results, const char *name, const std::vector<FruitResult> *ref) {
        double w = 0.0, T = 0.0, SW = 0.0, D = 0.0, LW = 0.0, s = 0.0;
        for (const FruitResult &r : results) {
            w += r.weight;
            T += r.weight * r.temperature;
            SW += r.weight * r.shortwave;
            D += r.weight * r.diffuse_part;
            LW += r.weight * r.longwave;
            s += r.weight * r.sunlit;
        }
        T /= w;
        SW /= w;
        D /= w;
        LW /= w;
        s /= w;
        std::cout << std::fixed << std::setprecision(2) << "  " << std::setw(26) << std::left << name << std::right << " T " << T - air_temperature << " K above air | sunlit " << std::setprecision(3) << s
                  << " | SW " << std::setprecision(1) << SW << " (non-beam " << D << ") | LW " << LW << " W/m^2";
        if (ref != nullptr) {
            double wr = 0.0, Tr = 0.0, SWr = 0.0;
            for (const FruitResult &r : *ref) {
                wr += r.weight;
                Tr += r.weight * r.temperature;
                SWr += r.weight * r.shortwave;
            }
            std::cout << "  [dT " << std::showpos << std::setprecision(2) << T - Tr / wr << std::noshowpos << " K, SW " << percentError(SW, SWr / wr) << "]";
        }
        std::cout << "\n";
    };
    // Fraction of fruit more than dT above the air; simplecanopy fruit are a sunlit/shaded mixture.
    auto exceedance = [&](const std::vector<FruitResult> &results, double dT) {
        double w = 0.0, above = 0.0;
        for (const FruitResult &r : results) {
            w += r.weight;
            above += (r.temperature > air_temperature + dT) ? r.weight : 0.0;
        }
        return above / w;
    };

    double probe_leaf_temperature = 0.0;
    const std::vector<FruitResult> probe_results = runSimpleCanopy(probe_leaf_temperature);
    // Proxy state of the first fruit probe.
    for (uint plantID : plantIDs) {
        const std::vector<FruitProbe> probes = simplecanopy.getFruitProbes(plantID);
        if (probes.empty()) continue;
        std::cout << "\nFruit proxies of the first probe of plant " << plantID << " (sunlit / shaded), diameter " << probes.front().diameter << " m:\n";
        for (const char *label : {"radiation_flux_PAR", "radiation_flux_NIR", "radiation_flux_LW", "emissivity_LW", "boundarylayer_conductance", "moisture_conductance", "object_length", "temperature", "sensible_flux", "latent_flux"}) {
            float sunlit = -999.f, shaded = -999.f;
            if (context.doesPrimitiveDataExist(probes.front().sunlit_UUID, label)) context.getPrimitiveData(probes.front().sunlit_UUID, label, sunlit);
            if (context.doesPrimitiveDataExist(probes.front().shaded_UUID, label)) context.getPrimitiveData(probes.front().shaded_UUID, label, shaded);
            std::cout << "  " << std::setw(26) << label << "  " << sunlit << " / " << shaded << "\n";
        }
        std::cout << "  twosided flag " << context.getPrimitiveTwosidedFlag(probes.front().sunlit_UUID) << ", material " << context.getPrimitiveMaterialLabel(probes.front().sunlit_UUID) << "\n";
        break;
    }
    // Exceedance from the sunlit/shaded mixture.
    auto probeExceedance = [&](double dT) {
        double w = 0.0, above = 0.0;
        for (uint plantID : plantIDs) {
            if (simplecanopy.getFruitProbes(plantID).empty()) continue;
            const PlantFruitTemperature fruit = simplecanopy.getPlantFruitTemperature(plantID);
            w += fruit.fruit_count;
            above += fruit.fruit_count * simplecanopy.getFruitFractionAbove(plantID, float(air_temperature + dT));
        }
        return above / w;
    };
    // Mean fraction of the fruit's sunward area not hidden by other fruit, from the geometry probes.
    double mean_fruit_transmittance = 0.0;
    {
        double weight = 0.0;
        for (uint plantID : plantIDs) {
            if (simplecanopy.getFruitProbes(plantID).empty()) continue;
            for (const FruitProbeState &state : simplecanopy.getFruitProbeStates(plantID)) {
                mean_fruit_transmittance += state.weight * state.sun_fruit_transmittance;
                weight += state.weight;
            }
        }
        mean_fruit_transmittance /= weight;
    }
    std::vector<double> probe_exceedance;
    for (double dT : {2.0, 5.0, 10.0}) {
        probe_exceedance.push_back(probeExceedance(dT));
    }

    // Distribution fitted to the actual fruit positions, relative to each plant's envelope.
    std::vector<FruitResult> distribution_results;
    double distribution_leaf_temperature = 0.0, outside_fraction = 0.0;
    {
        std::map<uint, FruitDistribution> distributions;
        std::map<uint, uint> counts;
        size_t outside = 0;
        for (const ReferenceFruit &fruit : fruits) {
            const uint plantID = plantIDs[fruit.plant_index];
            FruitDistribution &distribution = distributions[plantID];
            if (distribution.fraction.empty()) {
                distribution.N_height = N_height;
                distribution.N_depth = N_depth;
                distribution.fraction.assign(N_height * N_depth, 0.f);
            }
            float h = 0.f, d = 0.f;
            relativeHeightDepth(simplecanopy.getCrownEnvelope(plantID), fruit.center, h, d);
            if (h < 0.f || h > 1.f || d < 0.f) {
                ++outside;
            }
            const uint ih = uint(std::clamp(int(h * float(N_height)), 0, int(N_height) - 1));
            const uint jd = uint(std::clamp(int(d * float(N_depth)), 0, int(N_depth) - 1));
            distribution.fraction[ih * N_depth + jd] += 1.f;
            ++counts[plantID];
        }
        outside_fraction = double(outside) / double(fruits.size());
        // Mean fruit diameter per plant.
        std::map<uint, double> diameter;
        for (const ReferenceFruit &fruit : fruits) {
            diameter[plantIDs[fruit.plant_index]] += fruit.diameter;
        }
        simplecanopy.clearFruitProbes();
        for (const auto &kv : distributions) {
            simplecanopy.addFruitProbesFromDistribution(kv.first, kv.second, 300, float(diameter[kv.first] / counts[kv.first]), kv.first, float(mean_fruit_transmittance));
        }
        distribution_results = runSimpleCanopy(distribution_leaf_temperature);
        // Each plant's probes stand for its fruit count.
        size_t index = 0;
        for (uint plantID : plantIDs) {
            const size_t N = simplecanopy.getFruitProbes(plantID).size();
            for (size_t i = 0; i < N; ++i) {
                distribution_results[index++].weight = double(counts[plantID]) / double(N);
            }
        }
    }

    // ============================================================
    // Lit fraction of each fruit's projected disk with leaves only, other fruit only, and both (ray casts from
    // 16 points on the fruit's sunward surface, followed across the periodic cell boundaries).
    // ============================================================
    std::vector<double> lit_leaves(fruits.size()), lit_fruit(fruits.size()), lit_both(fruits.size());
    if (sun_dir.z > 1e-3f) {
        vec3 lo, hi;
        std::vector<uint> geometry = all_leaves;
        geometry.insert(geometry.end(), all_fruit_UUIDs.begin(), all_fruit_UUIDs.end());
        context.getPrimitiveBoundingBox(geometry, lo, hi);
        const float z_top = hi.z + 0.01f;
        vec3 e1 = cross(sun_dir, make_vec3(0.f, 1.f, 0.f));
        if (e1.magnitude() < 1e-3f) e1 = cross(sun_dir, make_vec3(1.f, 0.f, 0.f));
        e1.normalize();
        const vec3 e2 = cross(sun_dir, e1);
        const int N_points = 16;
        auto litFraction = [&](const std::vector<uint> &targets, std::vector<double> &lit) {
            CollisionDetection collision(&context);
            collision.disableMessages();
            collision.buildBVH(targets);
            std::vector<vec3> origins;
            for (const ReferenceFruit &fruit : fruits) {
                const vec3 center = fruit.center + periodicShift(fruit.center, footprint_Lx, footprint_Ly);
                const float r = 0.5f * fruit.diameter;
                for (int k = 0; k < N_points; ++k) {
                    // Fibonacci points on the unit disk.
                    const float rho = std::sqrt((float(k) + 0.5f) / float(N_points));
                    const float angle = float(k) * 2.39996323f;
                    const float u = rho * std::cos(angle), v = rho * std::sin(angle);
                    origins.push_back(center + r * (u * e1 + v * e2) + (r * std::sqrt(std::max(0.f, 1.f - u * u - v * v)) + 1e-4f) * sun_dir);
                }
            }
            std::vector<bool> blocked(origins.size(), false);
            std::vector<size_t> active(origins.size());
            for (size_t i = 0; i < active.size(); ++i) active[i] = i;
            for (int segment = 0; segment < 50 && !active.empty(); ++segment) {
                std::vector<CollisionDetection::RayQuery> queries;
                std::vector<float> lengths;
                for (size_t i : active) {
                    // Wrap the origin into the cell and trace to the cell's side or the canopy top.
                    vec3 &o = origins[i];
                    o = o + periodicShift(o, footprint_Lx, footprint_Ly);
                    float t = (z_top - o.z) / sun_dir.z;
                    if (std::fabs(sun_dir.x) > 1e-6f) t = std::min(t, ((sun_dir.x > 0.f ? 0.5f : -0.5f) * footprint_Lx - o.x) / sun_dir.x);
                    if (std::fabs(sun_dir.y) > 1e-6f) t = std::min(t, ((sun_dir.y > 0.f ? 0.5f : -0.5f) * footprint_Ly - o.y) / sun_dir.y);
                    t = std::max(t, 0.f);
                    queries.emplace_back(o, sun_dir, t);
                    lengths.push_back(t);
                }
                const std::vector<CollisionDetection::HitResult> hits = collision.castRays(queries);
                std::vector<size_t> next;
                for (size_t q = 0; q < active.size(); ++q) {
                    const size_t i = active[q];
                    if (hits[q].hit) {
                        blocked[i] = true;
                        continue;
                    }
                    origins[i] = origins[i] + (lengths[q] + 1e-5f) * sun_dir;
                    if (origins[i].z < z_top) next.push_back(i);
                }
                active = next;
            }
            for (size_t f = 0; f < fruits.size(); ++f) {
                int unblocked = 0;
                for (int k = 0; k < N_points; ++k) unblocked += blocked[f * N_points + k] ? 0 : 1;
                lit[f] = double(unblocked) / N_points;
            }
        };
        litFraction(all_leaves, lit_leaves);
        litFraction(all_fruit_UUIDs, lit_fruit);
        litFraction(geometry, lit_both);
    }
    {
        double l = 0.0, fr = 0.0, b = 0.0, product = 0.0;
        for (size_t f = 0; f < fruits.size(); ++f) {
            l += lit_leaves[f];
            fr += lit_fruit[f];
            b += lit_both[f];
            product += lit_leaves[f] * lit_fruit[f];
        }
        const double N = double(fruits.size());
        std::cout << "\nReference lit fraction of the fruit (ray casts): leaves only " << std::setprecision(3) << l / N << ", other fruit only " << fr / N << ", both " << b / N
                  << " (product of the two " << product / N << ").\n";
    }

    // ============================================================
    // Report
    // ============================================================
    std::cout << "\nMean leaf temperature above air: reference " << std::fixed << std::setprecision(2) << reference_leaf_temperature - air_temperature << " K, simplecanopy " << probe_leaf_temperature - air_temperature
              << " K.\n";
    std::cout << "Fruit (count-weighted means; sunlit = lit fraction of the projected fruit / sun probability):\n";
    summarize(reference, "reference", nullptr);
    summarize(probe_results, "probes at fruit", &reference);
    std::cout << "  (probes: sun on the fruit not hidden by other fruit " << std::setprecision(3) << mean_fruit_transmittance << ", used as the fruit transmittance of the distribution probes)\n";
    std::cout << "  " << std::setw(26) << std::left << "probes from distribution" << std::right << " (" << N_height << " height x " << N_depth << " depth bins; " << std::setprecision(1)
              << 100.0 * outside_fraction << "% of fruit outside the leaf envelope)\n";
    summarize(distribution_results, "", &reference);

    std::cout << "\nFraction of fruit warmer than air by:        2 K     5 K    10 K\n";
    std::cout << "  reference                            " << std::setprecision(3);
    for (double dT : {2.0, 5.0, 10.0}) {
        std::cout << std::setw(8) << exceedance(reference, dT);
    }
    std::cout << "\n  probes (sunlit/shaded mixture)       ";
    for (double value : probe_exceedance) {
        std::cout << std::setw(8) << value;
    }
    std::cout << "\n  probes (expected T per fruit)        ";
    for (double dT : {2.0, 5.0, 10.0}) {
        std::cout << std::setw(8) << exceedance(probe_results, dT);
    }
    std::cout << "\n";

    // By height: quintiles of fruit height over all fruit.
    {
        std::vector<double> heights;
        for (const FruitResult &r : reference) {
            heights.push_back(r.z);
        }
        std::sort(heights.begin(), heights.end());
        const int N_bins = 5;
        std::vector<double> edges;
        for (int b = 0; b <= N_bins; ++b) {
            edges.push_back(heights[std::min(heights.size() - 1, size_t(double(b) / N_bins * double(heights.size() - 1)))]);
        }
        auto binOf = [&](double z) {
            int b = 0;
            while (b < N_bins - 1 && z > edges[b + 1]) ++b;
            return b;
        };
        auto binned = [&](const std::vector<FruitResult> &results, std::vector<double> &T, std::vector<double> &s, std::vector<double> &SW) {
            std::vector<double> w(N_bins, 0.0);
            T.assign(N_bins, 0.0);
            s.assign(N_bins, 0.0);
            SW.assign(N_bins, 0.0);
            for (const FruitResult &r : results) {
                const int b = binOf(r.z);
                w[b] += r.weight;
                T[b] += r.weight * r.temperature;
                s[b] += r.weight * r.sunlit;
                SW[b] += r.weight * r.shortwave;
            }
            for (int b = 0; b < N_bins; ++b) {
                if (w[b] > 0.0) {
                    T[b] = T[b] / w[b] - air_temperature;
                    s[b] /= w[b];
                    SW[b] /= w[b];
                }
            }
        };
        std::vector<double> Tr, sr, SWr, Tp, sp, SWp, Td, sd, SWd;
        binned(reference, Tr, sr, SWr);
        binned(probe_results, Tp, sp, SWp);
        binned(distribution_results, Td, sd, SWd);
        std::cout << "\nBy fruit height (quintiles of the reference fruit): T above air (K), sunlit, SW (W/m^2) — reference | probes | distribution\n";
        for (int b = 0; b < N_bins; ++b) {
            std::cout << "  z " << std::setprecision(2) << edges[b] << "-" << edges[b + 1] << " m:  T " << Tr[b] << " | " << Tp[b] << " | " << Td[b] << "   sunlit " << std::setprecision(3) << sr[b] << " | " << sp[b]
                      << " | " << sd[b] << "   SW " << std::setprecision(0) << SWr[b] << " | " << SWp[b] << " | " << SWd[b] << "\n";
        }
    }
    return 0;
}
