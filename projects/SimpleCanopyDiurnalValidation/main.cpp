// SimpleCanopyDiurnalValidation
//
// Replicates the diurnal VSP-vineyard protocol of Ponce de León et al. (2025, Agric. For.
// Meteorol. 373:110706, Case 4) with simplecanopy in place of the 1-D binomial model:
// equinox (declination 0) at the equator, hourly sun positions 07:00-17:00, direct beam
// only, black leaves, periodic lateral boundaries, and four row orientations (N-S, NE-SW,
// E-W, NW-SE). Rows run along y, so each orientation is applied by rotating the sun path.
//
// The leaf-resolved radiation plug-in is the reference. simplecanopy is run with three
// envelope rules:
//   paper     one rectangular prism per vine, as in the paper: width = widest leaf extent
//             across the row, height = lowest to highest leaf, length = plant spacing along
//             the row (so the prisms of a row touch and form a continuous hedgerow)
//   trim      fitted ellipsoid, 2.5% percentile trim (simplecanopy default)
//   moment    fitted ellipsoid, EnvelopeSizing::MOMENT_MATCHED
//   hedge     one rectangular prism per vine spanning the plant spacing along the row like
//             'paper', but centered on the area-weighted mean leaf position with width and
//             height moment-matched (half extent sqrt(3) times the leaf-position standard
//             deviation) instead of set by the outermost leaves
// G is always taken from the actual leaves at each sun direction, as in the paper (Eq. 21).
//
// Absorbed diffuse power under an isotropic sky (upper hemisphere) is compared once, since it does
// not depend on the hour or the row orientation.
//
// Hourly absorbed direct power is reported for each rule, with daily totals weighted by a
// clear-sky direct normal irradiance (Meinel), Willmott's index of agreement and NRMSE.
//
// Usage:
//   ./SimpleCanopyDiurnalValidation model age_days nx ny row_spacing plant_spacing [leaves_only=1] [seed=1] [stats_only=0] [diffuse_only=0]
//                                 [rho_leaf=0] [tau_leaf=0] [rho_soil=0] [quick=0]
// diffuse_only = 1 skips the hourly direct-beam comparison.
// rho_leaf, tau_leaf, rho_soil set the leaf and soil optical properties of both bands (black by
// default); with any of them non-zero the reference scatters (4 iterations) and the comparison is of
// total absorbed radiation, including scattered and soil-reflected radiation.
// quick = 1 compares the hours 07, 09, 11 and 12 for N-S and E-W rows only.
// stats_only = 1 prints the envelopes and leaf-distribution statistics and skips the radiation runs.
// For grapevine models the vine_spacing build parameter is set to plant_spacing.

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

struct Orientation {
    const char *name;
    float row_bearing_deg;  // compass bearing of the row axis, clockwise from north
};

// Clear-sky direct normal irradiance (Meinel and Meinel 1976), W/m^2.
float directNormalIrradiance(float zenith_rad) {
    const float air_mass = 1.f / std::cos(zenith_rad);
    return 1361.f * std::pow(0.7f, std::pow(air_mass, 0.678f));
}

// Willmott's index of agreement d.
double indexOfAgreement(const std::vector<double> &predicted, const std::vector<double> &observed) {
    double observed_mean = 0.0;
    for (double o : observed) {
        observed_mean += o;
    }
    observed_mean /= double(observed.size());
    double numerator = 0.0, denominator = 0.0;
    for (size_t i = 0; i < observed.size(); ++i) {
        numerator += (predicted[i] - observed[i]) * (predicted[i] - observed[i]);
        const double spread = std::fabs(predicted[i] - observed_mean) + std::fabs(observed[i] - observed_mean);
        denominator += spread * spread;
    }
    return (denominator > 0.0) ? 1.0 - numerator / denominator : 1.0;
}

// Root-mean-square error normalized by the mean observation.
double normalizedRMSE(const std::vector<double> &predicted, const std::vector<double> &observed) {
    double squared_error = 0.0, observed_mean = 0.0;
    for (size_t i = 0; i < observed.size(); ++i) {
        squared_error += (predicted[i] - observed[i]) * (predicted[i] - observed[i]);
        observed_mean += observed[i];
    }
    observed_mean /= double(observed.size());
    return std::sqrt(squared_error / double(observed.size())) / observed_mean;
}

} // namespace

int main(int argc, char **argv) {

    if (argc < 7) {
        std::cerr << "Usage: " << argv[0] << " model age_days nx ny row_spacing plant_spacing [leaves_only=1] [seed=1] [stats_only=0] [diffuse_only=0] [rho_leaf=0] [tau_leaf=0] [rho_soil=0] [quick=0]\n";
        return 1;
    }
    const std::string model = argv[1];
    const float age_days = std::stof(argv[2]);
    const int2 plant_count = make_int2(std::stoi(argv[3]), std::stoi(argv[4]));
    const float row_spacing = std::stof(argv[5]);
    const float plant_spacing = std::stof(argv[6]);
    const bool leaves_only = (argc <= 7) || std::stoi(argv[7]) != 0;
    const uint seed = (argc > 8) ? uint(std::stoul(argv[8])) : 1u;
    const bool stats_only = (argc > 9) && std::stoi(argv[9]) != 0;
    const bool diffuse_only = (argc > 10) && std::stoi(argv[10]) != 0;
    const float rho_leaf = (argc > 11) ? std::stof(argv[11]) : 0.f;
    const float tau_leaf = (argc > 12) ? std::stof(argv[12]) : 0.f;
    const float rho_soil = (argc > 13) ? std::stof(argv[13]) : 0.f;
    const bool quick = (argc > 14) && std::stoi(argv[14]) != 0;
    const bool scattering = rho_leaf > 0.f || tau_leaf > 0.f || rho_soil > 0.f;
    const uint scattering_depth = scattering ? 4u : 0u;
    // During the direct-beam runs the diffuse quadrature only matters for the upward soil-reflection
    // pass, so it is kept minimal unless the soil reflects.
    const int soil_pass_rays = (rho_soil > 0.f) ? 20000 : 1000;
    const int2 soil_pass_quadrature = (rho_soil > 0.f) ? make_int2(6, 8) : make_int2(1, 4);
    const int diffuse_rays = 1000;
    const int canopy_wide_diffuse_rays = 200000;

    const int direct_rays = 100;
    const int canopy_wide_direct_rays = 1000000;
    const std::vector<int> hours = quick ? std::vector<int>{7, 9, 11, 12} : std::vector<int>{7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17};
    const std::vector<Orientation> orientations = quick ? std::vector<Orientation>{{"N-S", 0.f}, {"E-W", 90.f}}
                                                        : std::vector<Orientation>{{"N-S", 0.f}, {"NE-SW", 45.f}, {"E-W", 90.f}, {"NW-SE", 135.f}};

    // Rows run along y, so x spacing is the row spacing.
    const vec2 spacing_xy = make_vec2(row_spacing, plant_spacing);
    const float footprint_Lx = float(plant_count.x) * row_spacing;
    const float footprint_Ly = float(plant_count.y) * plant_spacing;

    std::cout << "Model " << model << ", age " << age_days << " d, " << plant_count.x << " rows x " << plant_count.y << " plants, row spacing " << row_spacing << " m, plant spacing "
              << plant_spacing << " m, periodic, " << (leaves_only ? "leaves only" : "all organs") << ", seed " << seed << ".\n";

    // ============================================================
    // Build the plants
    // ============================================================
    Context context;
    context.seedRandomGenerator(seed);
    PlantArchitecture plantarchitecture(&context);
    plantarchitecture.disableMessages();
    plantarchitecture.loadPlantModelFromLibrary(model);
    std::map<std::string, float> build_parameters;
    if (model.rfind("grapevine", 0) == 0) {
        build_parameters["vine_spacing"] = plant_spacing;
    }
    const std::vector<uint> plantIDs = plantarchitecture.buildPlantCanopyFromLibrary(nullorigin, spacing_xy, plant_count, age_days, 1.f, build_parameters);

    std::vector<std::vector<uint>> leaf_UUIDs(plantIDs.size());
    size_t nonleaf_object_count = 0;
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
            nonleaf_object_count += nonleaf_objIDs.size();
            context.deleteObject(nonleaf_objIDs);
        }
    }
    if (leaves_only) {
        std::cout << "Deleted " << nonleaf_object_count << " non-leaf objects.\n";
    }

    double leaf_area_total = 0.0;
    for (const std::vector<uint> &plant_leaves : leaf_UUIDs) {
        for (uint UUID : plant_leaves) {
            leaf_area_total += context.getPrimitiveArea(UUID);
        }
    }
    std::cout << "Leaf area index " << std::setprecision(3) << leaf_area_total / double(footprint_Lx * footprint_Ly) << ".\n";

    const std::vector<uint> ground_UUIDs = context.addTile(nullorigin, make_vec2(footprint_Lx, footprint_Ly), nullrotation, make_int2(10, 10));
    context.setPrimitiveData(ground_UUIDs, "twosided_flag", uint(0));
    for (const char *band : {"direct", "diffuse"}) {
        context.setPrimitiveData(ground_UUIDs, (std::string("reflectivity_") + band).c_str(), rho_soil);
        for (const std::vector<uint> &plant_leaves : leaf_UUIDs) {
            context.setPrimitiveData(plant_leaves, (std::string("reflectivity_") + band).c_str(), rho_leaf);
            context.setPrimitiveData(plant_leaves, (std::string("transmissivity_") + band).c_str(), tau_leaf);
        }
    }
    std::cout << "Leaf reflectivity " << rho_leaf << ", transmissivity " << tau_leaf << ", soil reflectivity " << rho_soil << ".\n";
    std::cout << "Scene has " << context.getPrimitiveCount() << " primitives.\n";

    // ============================================================
    // Sun directions: equinox at the equator. The sun rises due east and sets due west,
    // with zenith angle equal to the hour angle. In the row frame (+y along the row, +x
    // at bearing row_bearing + 90), a horizontal unit vector at compass bearing b is
    // (sin(b - row_bearing), cos(b - row_bearing)).
    // ============================================================
    auto sunDirection = [](int hour, float row_bearing_deg) {
        const float hour_angle_deg = 15.f * float(hour - 12);
        const float zenith = deg2rad(std::fabs(hour_angle_deg));
        const float sun_bearing_deg = (hour < 12) ? 90.f : 270.f;
        const float relative_bearing = deg2rad(sun_bearing_deg - row_bearing_deg);
        return make_vec3(std::sin(zenith) * std::sin(relative_bearing), std::sin(zenith) * std::cos(relative_bearing), std::cos(zenith));
    };

    // ============================================================
    // Envelopes. Fit first so that each model caches the leaves it uses for G, then
    // replace the geometry for the paper's prism rule.
    // ============================================================
    const char *rule_names[] = {"paper", "trim", "moment", "hedge"};
    const int rule_count = 4;
    std::vector<std::unique_ptr<SimpleCanopyModel>> models;
    for (int rule = 0; rule < rule_count; ++rule) {
        auto simplecanopy = std::make_unique<SimpleCanopyModel>(&context, &plantarchitecture);
        simplecanopy->disableMessages();
        simplecanopy->setEnvelopeSizing(rule == 1 ? EnvelopeSizing::PERCENTILE_TRIM : EnvelopeSizing::MOMENT_MATCHED);
        const EnvelopeShape shape = (rule == 0 || rule == 3) ? EnvelopeShape::RECT_PRISM : EnvelopeShape::ELLIPSOID;
        simplecanopy->fitCrownEnvelopes(plantIDs, shape, 2.5f);
        if (rule == 0) {
            for (size_t p = 0; p < plantIDs.size(); ++p) {
                vec3 lower = make_vec3(1e30f, 1e30f, 1e30f);
                vec3 upper = make_vec3(-1e30f, -1e30f, -1e30f);
                for (uint UUID : leaf_UUIDs[p]) {
                    for (const vec3 &vertex : context.getPrimitiveVertices(UUID)) {
                        lower = make_vec3(std::min(lower.x, vertex.x), std::min(lower.y, vertex.y), std::min(lower.z, vertex.z));
                        upper = make_vec3(std::max(upper.x, vertex.x), std::max(upper.y, vertex.y), std::max(upper.z, vertex.z));
                    }
                }
                CrownEnvelope envelope = simplecanopy->getCrownEnvelope(plantIDs[p]);
                const vec3 base = plantarchitecture.getPlantBasePosition(plantIDs[p]);
                envelope.center = make_vec3(0.5f * (lower.x + upper.x), base.y, 0.5f * (lower.z + upper.z));
                envelope.half_extents = make_vec3(0.5f * (upper.x - lower.x), 0.5f * plant_spacing, 0.5f * (upper.z - lower.z));
                envelope.rotation_phi = 0.f;
                envelope.leaf_area_density = envelope.leaf_area_total / (8.f * envelope.half_extents.x * envelope.half_extents.y * envelope.half_extents.z);
                simplecanopy->setCrownEnvelope(envelope);
            }
        } else if (rule == 3) {
            for (size_t p = 0; p < plantIDs.size(); ++p) {
                double area_sum = 0.0, mean_x = 0.0, mean_z = 0.0;
                std::vector<vec3> centroids;
                std::vector<double> areas;
                for (uint UUID : leaf_UUIDs[p]) {
                    const std::vector<vec3> vertices = context.getPrimitiveVertices(UUID);
                    vec3 centroid = make_vec3(0.f, 0.f, 0.f);
                    for (const vec3 &vertex : vertices) {
                        centroid = centroid + vertex;
                    }
                    centroid = centroid / float(vertices.size());
                    const double area = context.getPrimitiveArea(UUID);
                    centroids.push_back(centroid);
                    areas.push_back(area);
                    area_sum += area;
                    mean_x += area * centroid.x;
                    mean_z += area * centroid.z;
                }
                mean_x /= area_sum;
                mean_z /= area_sum;
                double variance_x = 0.0, variance_z = 0.0;
                for (size_t i = 0; i < centroids.size(); ++i) {
                    variance_x += areas[i] * (centroids[i].x - mean_x) * (centroids[i].x - mean_x);
                    variance_z += areas[i] * (centroids[i].z - mean_z) * (centroids[i].z - mean_z);
                }
                CrownEnvelope envelope = simplecanopy->getCrownEnvelope(plantIDs[p]);
                const vec3 base = plantarchitecture.getPlantBasePosition(plantIDs[p]);
                envelope.center = make_vec3(float(mean_x), base.y, float(mean_z));
                envelope.half_extents = make_vec3(float(std::sqrt(3.0 * variance_x / area_sum)), 0.5f * plant_spacing, float(std::sqrt(3.0 * variance_z / area_sum)));
                envelope.rotation_phi = 0.f;
                envelope.leaf_area_density = envelope.leaf_area_total / (8.f * envelope.half_extents.x * envelope.half_extents.y * envelope.half_extents.z);
                simplecanopy->setCrownEnvelope(envelope);
            }
        }
        simplecanopy->setSamplingMode(SamplingMode::CANOPY_WIDE);
        simplecanopy->setCanopyWideRays(canopy_wide_direct_rays);
        simplecanopy->setCanopyWideDiffuseRays(soil_pass_rays);
        simplecanopy->setDiffuseQuadrature(soil_pass_quadrature.x, soil_pass_quadrature.y);
        simplecanopy->setLateralBC(LateralBC::PERIODIC);
        simplecanopy->setCanopyFootprint(footprint_Lx, footprint_Ly);
        simplecanopy->setBand("direct", rho_leaf, tau_leaf, rho_soil);
        models.push_back(std::move(simplecanopy));
    }

    std::cout << std::fixed << "\nEnvelopes of plant " << plantIDs.front() << " (half extents, m; leaf area density, m^2/m^3)\n";
    for (int rule = 0; rule < rule_count; ++rule) {
        const CrownEnvelope envelope = models[rule]->getCrownEnvelope(plantIDs.front());
        std::cout << "  " << std::setw(6) << rule_names[rule] << "  (" << std::setprecision(2) << envelope.half_extents.x << ", " << envelope.half_extents.y << ", " << envelope.half_extents.z << ")  "
                  << std::setprecision(2) << envelope.leaf_area_density << "\n";
    }

    // Spread of leaf area across the row for plant 0: area-weighted percentiles of the
    // distance of leaf centroids from the trunk, across the row (|x|) and above ground (z).
    {
        const vec3 base = plantarchitecture.getPlantBasePosition(plantIDs.front());
        std::vector<std::pair<float, double>> across, height;
        double area_sum = 0.0;
        for (uint UUID : leaf_UUIDs.front()) {
            const std::vector<vec3> vertices = context.getPrimitiveVertices(UUID);
            vec3 centroid = make_vec3(0.f, 0.f, 0.f);
            for (const vec3 &vertex : vertices) {
                centroid = centroid + vertex;
            }
            centroid = centroid / float(vertices.size());
            const double area = context.getPrimitiveArea(UUID);
            across.emplace_back(std::fabs(centroid.x - base.x), area);
            height.emplace_back(centroid.z - base.z, area);
            area_sum += area;
        }
        auto percentile = [area_sum](std::vector<std::pair<float, double>> values, double fraction) {
            std::sort(values.begin(), values.end());
            double cumulative = 0.0;
            for (const auto &value : values) {
                cumulative += value.second;
                if (cumulative >= fraction * area_sum) {
                    return value.first;
                }
            }
            return values.back().first;
        };
        std::cout << "Leaf area of plant " << plantIDs.front() << " by distance from the trunk across the row (m): 50% " << std::setprecision(2) << percentile(across, 0.5) << ", 90% "
                  << percentile(across, 0.9) << ", 97.5% " << percentile(across, 0.975) << ", max " << percentile(across, 1.0) << "\n";
        std::cout << "Leaf area of plant " << plantIDs.front() << " by height (m): 2.5% " << percentile(height, 0.025) << ", 50% " << percentile(height, 0.5) << ", 97.5% " << percentile(height, 0.975)
                  << ", min/max " << percentile(height, 0.0) << " / " << percentile(height, 1.0) << "\n";
    }

    // Radial distribution of leaf area within each moment-matched ellipsoid. With rho the
    // normalized radius (rho = 1 on the envelope surface), leaf area spread uniformly through
    // the ellipsoid has E[rho^4]/E[rho^2]^2 = 25/21 = 1.190 and 12.5% of its area within
    // rho = 0.5; a hollow crown falls below both, a centrally packed one above.
    std::cout << "Radial leaf distribution in the moment-matched ellipsoid (uniform fill: kurtosis 1.190, inner 12.5%, outside 0%)\n";
    std::cout << "  plant  kurtosis  area_rho<0.5  area_rho>1\n";
    for (size_t p = 0; p < plantIDs.size(); ++p) {
        const CrownEnvelope envelope = models[2]->getCrownEnvelope(plantIDs[p]);
        const float cphi = std::cos(envelope.rotation_phi);
        const float sphi = std::sin(envelope.rotation_phi);
        double area_sum = 0.0, rho2_sum = 0.0, rho4_sum = 0.0, inner_area = 0.0, outside_area = 0.0;
        for (uint UUID : leaf_UUIDs[p]) {
            const std::vector<vec3> vertices = context.getPrimitiveVertices(UUID);
            vec3 centroid = make_vec3(0.f, 0.f, 0.f);
            for (const vec3 &vertex : vertices) {
                centroid = centroid + vertex;
            }
            const vec3 offset = centroid / float(vertices.size()) - envelope.center;
            const double u = (cphi * offset.x + sphi * offset.y) / envelope.half_extents.x;
            const double v = (-sphi * offset.x + cphi * offset.y) / envelope.half_extents.y;
            const double w = offset.z / envelope.half_extents.z;
            const double rho2 = u * u + v * v + w * w;
            const double area = context.getPrimitiveArea(UUID);
            area_sum += area;
            rho2_sum += area * rho2;
            rho4_sum += area * rho2 * rho2;
            if (rho2 < 0.25) {
                inner_area += area;
            }
            if (rho2 > 1.0) {
                outside_area += area;
            }
        }
        const double mean_rho2 = rho2_sum / area_sum;
        std::cout << "  " << std::setw(5) << plantIDs[p] << "  " << std::setprecision(3) << std::setw(8) << (rho4_sum / area_sum) / (mean_rho2 * mean_rho2) << "  " << std::setw(12) << std::setprecision(1)
                  << 100.0 * inner_area / area_sum << "%  " << std::setw(9) << 100.0 * outside_area / area_sum << "%\n";
    }
    if (stats_only) {
        return 0;
    }

    // The envelopes are fit, so plants can now be wrapped into the unit cell for the reference.
    const size_t wrapped_count = wrapPrimitivesIntoCell(context, plantarchitecture, plantIDs, footprint_Lx, footprint_Ly).size();
    std::cout << "Wrapped " << wrapped_count << " primitives into the periodic unit cell. ";
    reportPeriodicDomain(context, footprint_Lx, footprint_Ly);

    // ============================================================
    // Leaf-resolved reference: a direct band with the sun moved for each hour, and a diffuse band.
    // ============================================================
    RadiationModel radiation(&context);
    radiation.disableMessages();
    const uint sun_source = radiation.addCollimatedRadiationSource(make_vec3(0.f, 0.f, 1.f));
    radiation.addRadiationBand("direct");
    radiation.disableEmission("direct");
    radiation.setSourceFlux(sun_source, "direct", 1.f);
    radiation.setDiffuseRadiationFlux("direct", 0.f);
    radiation.setScatteringDepth("direct", scattering_depth);
    radiation.setDirectRayCount("direct", direct_rays);
    radiation.setDiffuseRayCount("direct", scattering ? 300 : 100);
    radiation.addRadiationBand("diffuse");
    radiation.disableEmission("diffuse");
    radiation.setSourceFlux(sun_source, "diffuse", 0.f);
    radiation.setDiffuseRadiationFlux("diffuse", 1.f);
    radiation.setScatteringDepth("diffuse", scattering_depth);
    radiation.setDiffuseRayCount("diffuse", diffuse_rays);
    radiation.enforcePeriodicBoundary("xy");
    radiation.updateGeometry();

    std::vector<uint> all_leaf_UUIDs;
    for (const std::vector<uint> &plant_leaves : leaf_UUIDs) {
        all_leaf_UUIDs.insert(all_leaf_UUIDs.end(), plant_leaves.begin(), plant_leaves.end());
    }

    // ============================================================
    // Diffuse: isotropic sky, 1 W/m^2 on a horizontal plane.
    // ============================================================
    {
        radiation.runBand("diffuse");
        std::vector<double> reference_plant(plantIDs.size(), 0.0);
        double reference_total = 0.0;
        for (size_t p = 0; p < plantIDs.size(); ++p) {
            for (uint UUID : leaf_UUIDs[p]) {
                float flux = 0.f;
                context.getPrimitiveData(UUID, "radiation_flux_diffuse", flux);
                reference_plant[p] += double(flux) * context.getPrimitiveArea(UUID);
            }
            reference_total += reference_plant[p];
        }
        double ground_absorbed = 0.0;
        for (uint UUID : ground_UUIDs) {
            float flux = 0.f;
            context.getPrimitiveData(UUID, "radiation_flux_diffuse", flux);
            ground_absorbed += double(flux) * context.getPrimitiveArea(UUID);
        }
        const double closure = (reference_total + ground_absorbed) / double(footprint_Lx * footprint_Ly);

        std::cout << "\nAbsorbed diffuse power on leaves per unit horizontal diffuse irradiance (m^2), isotropic sky\n";
        std::cout << "  reference " << std::setprecision(3) << reference_total << " (closure " << closure << ")\n";
        std::cout << "  rule        canopy (error)   plant error RMS / max\n";
        for (int rule = 0; rule < rule_count; ++rule) {
            models[rule]->setCanopyWideDiffuseRays(canopy_wide_diffuse_rays);
            models[rule]->setDiffuseQuadrature(9, 12);
            models[rule]->setBand("diffuse", rho_leaf, tau_leaf, rho_soil);
            models[rule]->run("diffuse", make_vec3(0.f, 0.f, 1.f), 0.f, 1.f);
            double total = 0.0, squared_error = 0.0, max_error = 0.0;
            for (size_t p = 0; p < plantIDs.size(); ++p) {
                const double plant = models[rule]->getCrownResult(plantIDs[p]).Q_abs_crown;
                total += plant;
                const double relative_error = (plant - reference_plant[p]) / reference_plant[p];
                squared_error += relative_error * relative_error;
                max_error = std::max(max_error, std::fabs(relative_error));
            }
            std::cout << "  " << std::setw(8) << rule_names[rule] << "  " << std::setw(9) << std::setprecision(3) << total << " (" << std::showpos << std::setprecision(1) << 100.0 * (total - reference_total) / reference_total
                      << "%)" << std::noshowpos << "   " << 100.0 * std::sqrt(squared_error / double(plantIDs.size())) << "% / " << 100.0 * max_error << "%\n";
            models[rule]->setCanopyWideDiffuseRays(soil_pass_rays);
            models[rule]->setDiffuseQuadrature(soil_pass_quadrature.x, soil_pass_quadrature.y);
        }
    }
    if (diffuse_only) {
        return 0;
    }

    std::cout << "\nAbsorbed direct power on leaves per unit direct normal irradiance (m^2), and error of each envelope rule\n";
    for (const Orientation &orientation : orientations) {
        std::cout << "\nRows " << orientation.name << "\n  hour  zenith   reference";
        for (int rule = 0; rule < rule_count; ++rule) {
            std::cout << "  " << std::setw(10) << rule_names[rule] << " (error)";
        }
        std::cout << "   f_sun reference";
        for (int rule = 0; rule < rule_count; ++rule) {
            std::cout << " / " << rule_names[rule];
        }
        std::cout << "   reference closure\n";
        std::vector<double> reference_hourly;
        std::vector<std::vector<double>> model_hourly(rule_count);
        double reference_daily = 0.0;
        std::vector<double> model_daily(rule_count, 0.0);
        for (int hour : hours) {
            const vec3 sun_dir = sunDirection(hour, orientation.row_bearing_deg);
            const float zenith = std::acos(sun_dir.z);
            const float irradiance = directNormalIrradiance(zenith);

            radiation.setSourcePosition(sun_source, sun_dir);
            radiation.runBand("direct");
            double reference = 0.0, sunlit_area = 0.0;
            for (uint UUID : all_leaf_UUIDs) {
                float flux = 0.f;
                context.getPrimitiveData(UUID, "radiation_flux_direct", flux);
                const double area = context.getPrimitiveArea(UUID);
                reference += double(flux) * area;
                const float unshaded = std::fabs(context.getPrimitiveNormal(UUID) * sun_dir);
                // A sunlit leaf absorbs (1 - rho - tau) of the unshaded beam, plus scattered radiation.
                if (unshaded > 1e-6f && flux > 0.5f * (1.f - rho_leaf - tau_leaf) * unshaded) {
                    sunlit_area += area;
                }
            }
            // Energy closure of the periodic reference: leaves plus ground must absorb the
            // beam falling on the unit cell, footprint area times cos(zenith).
            double ground_absorbed = 0.0;
            for (uint UUID : ground_UUIDs) {
                float flux = 0.f;
                context.getPrimitiveData(UUID, "radiation_flux_direct", flux);
                ground_absorbed += double(flux) * context.getPrimitiveArea(UUID);
            }
            const double closure = (reference + ground_absorbed) / (double(footprint_Lx * footprint_Ly) * std::cos(zenith));
            reference_hourly.push_back(reference * irradiance);
            reference_daily += reference * irradiance;

            std::vector<double> model_values(rule_count), model_fsun(rule_count);
            for (int rule = 0; rule < rule_count; ++rule) {
                models[rule]->run("direct", sun_dir, 1.f, 0.f);
                double absorbed = 0.0, sunlit = 0.0, area = 0.0;
                for (uint plantID : plantIDs) {
                    const CrownResult crown = models[rule]->getCrownResult(plantID);
                    const double plant_area = models[rule]->getCrownEnvelope(plantID).leaf_area_total;
                    absorbed += crown.Q_abs_crown;
                    sunlit += crown.f_sun * plant_area;
                    area += plant_area;
                }
                model_values[rule] = absorbed;
                model_fsun[rule] = sunlit / area;
                model_hourly[rule].push_back(absorbed * irradiance);
                model_daily[rule] += absorbed * irradiance;
            }

            std::cout << "  " << std::setw(4) << hour << "  " << std::setw(6) << std::setprecision(1) << rad2deg(zenith) << "  " << std::setw(10) << std::setprecision(3) << reference;
            for (int rule = 0; rule < rule_count; ++rule) {
                const double error_pct = 100.0 * (model_values[rule] - reference) / reference;
                std::cout << "  " << std::setw(10) << std::setprecision(3) << model_values[rule] << " (" << std::showpos << std::setw(6) << std::setprecision(1) << error_pct << std::noshowpos << ")";
            }
            std::cout << "   " << std::setprecision(3) << sunlit_area / leaf_area_total;
            for (int rule = 0; rule < rule_count; ++rule) {
                std::cout << " / " << model_fsun[rule];
            }
            std::cout << "   " << std::setprecision(3) << closure << "\n";
        }
        std::cout << "  daily total error (DNI-weighted):";
        for (int rule = 0; rule < rule_count; ++rule) {
            std::cout << "  " << rule_names[rule] << " " << std::showpos << std::setprecision(1) << 100.0 * (model_daily[rule] - reference_daily) / reference_daily << "%" << std::noshowpos;
        }
        std::cout << "\n  hourly index of agreement / NRMSE (DNI-weighted):";
        for (int rule = 0; rule < rule_count; ++rule) {
            std::cout << "  " << rule_names[rule] << " " << std::setprecision(3) << indexOfAgreement(model_hourly[rule], reference_hourly) << " / " << normalizedRMSE(model_hourly[rule], reference_hourly);
        }
        std::cout << "\n";
    }

    return 0;
}
