/** \file "SimpleCanopyModel.cpp" Implementation of the SimpleCanopy plug-in.

    Copyright (C) 2016-2026 Brian Bailey
*/

#include "SimpleCanopyModel.h"

#include <algorithm>
#include <array>
#include <functional>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <tuple>
#include <unordered_map>

using namespace helios;

namespace {

// Closed-form eigendecomposition of a symmetric 2x2 matrix
//   M = [[a, b], [b, c]]
// Returns eigenvalues (lambda1 >= lambda2) and the rotation angle phi
// of the eigenvector associated with lambda1, measured from world +x.
void eigen2x2Symmetric(float a, float b, float c, float &lambda1, float &lambda2, float &phi) {
    const float trace = a + c;
    const float det = a * c - b * b;
    const float disc = std::max(0.f, 0.25f * (a - c) * (a - c) + b * b);
    const float r = std::sqrt(disc);
    lambda1 = 0.5f * trace + r;
    lambda2 = 0.5f * trace - r;
    if (std::fabs(b) < 1e-12f && std::fabs(a - c) < 1e-12f) {
        phi = 0.f;  // matrix is a scalar multiple of identity; orientation arbitrary
    } else {
        // eigenvector for lambda1 satisfies (a - lambda1) v_x + b v_y = 0
        // => v = (b, lambda1 - a)
        phi = std::atan2(lambda1 - a, b);
    }
    (void) det;
}

// Compute the (low, high) area-weighted percentile of `values` with corresponding
// `weights`. `trim_pct_low` is in [0, 50); `trim_pct_high` = 100 - trim_pct_low.
// Returns true on success. Values & weights are NOT modified by the caller, but
// this function sorts a local working copy.
bool weightedPercentile(const std::vector<float> &values,
                        const std::vector<float> &weights,
                        float trim_pct_low,
                        float &out_low,
                        float &out_high) {
    if (values.empty() || values.size() != weights.size()) {
        return false;
    }
    const size_t N = values.size();
    std::vector<std::pair<float, float>> pairs(N);
    double w_total = 0.0;
    for (size_t i = 0; i < N; ++i) {
        pairs[i] = {values[i], weights[i]};
        w_total += weights[i];
    }
    if (w_total <= 0.0) {
        return false;
    }
    std::sort(pairs.begin(), pairs.end(),
              [](const std::pair<float, float> &a, const std::pair<float, float> &b) {
                  return a.first < b.first;
              });

    const double w_low = trim_pct_low * 0.01 * w_total;
    const double w_high = (1.0 - trim_pct_low * 0.01) * w_total;

    double w_running = 0.0;
    out_low = pairs.front().first;
    out_high = pairs.back().first;
    bool got_low = false, got_high = false;
    // Both percentiles within the same pass.
    for (size_t i = 0; i < N; ++i) {
        const double w_prev = w_running;
        w_running += pairs[i].second;
        if (!got_low && w_running >= w_low) {
            // Linear interpolation between pairs[i-1] and pairs[i] if i>0.
            if (i == 0 || pairs[i].second <= 0.0) {
                out_low = pairs[i].first;
            } else {
                const double frac = (w_low - w_prev) / pairs[i].second;
                out_low = (float) ((1.0 - frac) * pairs[i - 1].first + frac * pairs[i].first);
            }
            got_low = true;
        }
        if (!got_high && w_running >= w_high) {
            if (i == 0 || pairs[i].second <= 0.0) {
                out_high = pairs[i].first;
            } else {
                const double frac = (w_high - w_prev) / pairs[i].second;
                out_high = (float) ((1.0 - frac) * pairs[i - 1].first + frac * pairs[i].first);
            }
            got_high = true;
        }
        if (got_low && got_high) {
            break;
        }
    }
    return true;
}

}  // namespace

namespace {

// G(θ) on a 1° grid of zenith angle θ ∈ [0°, 90°] for an azimuthally uniform leaf inclination density
// g(θ_L), θ_L ∈ [0, π/2], from the Ross kernel
//   ψ(θ, θ_L) = cos θ cos θ_L                                              if cot θ cot θ_L >= 1,
//             = cos θ cos θ_L (2φ_t/π − 1) + (2/π) sin θ sin θ_L sin φ_t       otherwise,
// with φ_t = acos(−cot θ cot θ_L). The density is normalized numerically, so it need not be.
std::array<float, 91> tabulateG(const std::function<double(double)> &inclination_density) {
    constexpr int N_leaf = 4000;
    std::vector<double> theta_L(N_leaf), weight(N_leaf);
    double weight_sum = 0.0;
    for (int k = 0; k < N_leaf; ++k) {
        theta_L[k] = (k + 0.5) * 0.5 * M_PI / N_leaf;
        weight[k] = inclination_density(theta_L[k]);
        weight_sum += weight[k];
    }
    std::array<float, 91> table{};
    for (int i = 0; i < 91; ++i) {
        const double theta = double(i) * M_PI / 180.0;
        double G = 0.0;
        for (int k = 0; k < N_leaf; ++k) {
            const double cot_product = (std::sin(theta) > 1e-12) ? (std::cos(theta) / std::sin(theta)) * (std::cos(theta_L[k]) / std::sin(theta_L[k]))
                                                                 : std::numeric_limits<double>::infinity();
            double psi;
            if (cot_product >= 1.0) {
                psi = std::cos(theta) * std::cos(theta_L[k]);
            } else {
                const double phi_t = std::acos(-cot_product);
                psi = std::cos(theta) * std::cos(theta_L[k]) * (2.0 * phi_t / M_PI - 1.0) + 2.0 / M_PI * std::sin(theta) * std::sin(theta_L[k]) * std::sin(phi_t);
            }
            G += weight[k] * psi;
        }
        table[i] = float(G / weight_sum);
    }
    return table;
}

// G of a CrownEnvelope::tabulated_G table for the direction `unit` (normalized), interpolated
// linearly in zenith angle and (periodically) in azimuth.
float interpolateTabulatedG(const std::vector<float> &table, uint N_azimuth, const vec3 &unit) {
    const vec3 upward = (unit.z < 0.f) ? -1.f * unit : unit;
    const int N_zenith = int(table.size() / N_azimuth);
    const float zenith_position = float(std::acos(std::min(1.f, upward.z)) / (0.5 * M_PI)) * float(N_zenith - 1);
    const int i = std::min(N_zenith - 2, int(zenith_position));
    const float fz = zenith_position - float(i);
    float azimuth = std::atan2(upward.y, upward.x);
    if (azimuth < 0.f) {
        azimuth += float(2.0 * M_PI);
    }
    const float azimuth_position = azimuth / float(2.0 * M_PI) * float(N_azimuth);
    const int j = std::min(int(N_azimuth) - 1, int(azimuth_position));
    const int j_next = (j + 1) % int(N_azimuth);
    const float fa = (N_azimuth > 1) ? azimuth_position - float(j) : 0.f;
    auto at = [&](int zenith_node, int azimuth_node) { return table[size_t(zenith_node) * N_azimuth + size_t(azimuth_node)]; };
    const float lower = at(i, j) + fa * (at(i, j_next) - at(i, j));
    const float upper = at(i + 1, j) + fa * (at(i + 1, j_next) - at(i + 1, j));
    return lower + fz * (upper - lower);
}

float interpolateG(const std::array<float, 91> &table, float cos_zenith) {
    const float theta_deg = float(std::acos(std::min(1.f, std::fabs(cos_zenith))) * 180.0 / M_PI);
    const int i = std::min(89, int(theta_deg));
    const float f = theta_deg - float(i);
    return table[i] + f * (table[i + 1] - table[i]);
}

// Leaf inclination density of a de Wit (1965) distribution.
double deWitDensity(LeafAngleDistribution distribution, double theta_L) {
    switch (distribution) {
        case LeafAngleDistribution::SPHERICAL: return std::sin(theta_L);
        case LeafAngleDistribution::PLANOPHILE: return 1.0 + std::cos(2.0 * theta_L);
        case LeafAngleDistribution::ERECTOPHILE: return 1.0 - std::cos(2.0 * theta_L);
        case LeafAngleDistribution::PLAGIOPHILE: return 1.0 - std::cos(4.0 * theta_L);
        case LeafAngleDistribution::EXTREMOPHILE: return 1.0 + std::cos(4.0 * theta_L);
        case LeafAngleDistribution::UNIFORM: return 1.0;
        default:
            helios_runtime_error("ERROR (SimpleCanopyModel): leaf-angle distribution is not a de Wit distribution.");
    }
    return 0.0;
}

// Leaf inclination density of a Beta distribution in the plantarchitecture parameterization:
// θ_L/(π/2) ~ Beta(ν, μ) (unnormalized).
std::function<double(double)> betaDensity(float Beta_mu_inclination, float Beta_nu_inclination) {
    if (!(Beta_mu_inclination > 0.f) || !(Beta_nu_inclination > 0.f)) {
        helios_runtime_error("ERROR (SimpleCanopyModel): the Beta leaf inclination parameters must be positive (got mu = "
                             + std::to_string(Beta_mu_inclination) + ", nu = " + std::to_string(Beta_nu_inclination) + ").");
    }
    return [=](double theta_L) {
        const double b = theta_L / (0.5 * M_PI);
        return std::pow(b, double(Beta_nu_inclination) - 1.0) * std::pow(1.0 - b, double(Beta_mu_inclination) - 1.0);
    };
}

} // namespace

float leafAngleDistributionG(LeafAngleDistribution distribution, float cos_zenith) {
    if (distribution == LeafAngleDistribution::FROM_LEAVES || distribution == LeafAngleDistribution::BETA || distribution == LeafAngleDistribution::TABULATED) {
        helios_runtime_error("ERROR (leafAngleDistributionG): the distribution must be one of de Wit's. G of FROM_LEAVES comes from "
                             "the leaves, of TABULATED from its table, and of a Beta distribution from leafAngleBetaDistributionG().");
    }
    static const std::map<LeafAngleDistribution, std::array<float, 91>> tables = [] {
        std::map<LeafAngleDistribution, std::array<float, 91>> t;
        for (LeafAngleDistribution d : {LeafAngleDistribution::SPHERICAL, LeafAngleDistribution::PLANOPHILE, LeafAngleDistribution::ERECTOPHILE,
                                        LeafAngleDistribution::PLAGIOPHILE, LeafAngleDistribution::EXTREMOPHILE, LeafAngleDistribution::UNIFORM}) {
            t[d] = tabulateG([d](double theta_L) { return deWitDensity(d, theta_L); });
        }
        return t;
    }();
    return interpolateG(tables.at(distribution), cos_zenith);
}

float leafAngleBetaDistributionG(float Beta_mu_inclination, float Beta_nu_inclination, float cos_zenith) {
    return interpolateG(tabulateG(betaDensity(Beta_mu_inclination, Beta_nu_inclination)), cos_zenith);
}

SimpleCanopyModel::SimpleCanopyModel(Context *context_ptr, PlantArchitecture *plantarchitecture_ptr)
    : context_ptr_(context_ptr), plantarchitecture_ptr_(plantarchitecture_ptr),
      collision_(context_ptr) {
    if (context_ptr_ == nullptr) {
        helios_runtime_error("ERROR (SimpleCanopyModel): Context pointer is null.");
    }
    if (plantarchitecture_ptr_ == nullptr) {
        helios_runtime_error("ERROR (SimpleCanopyModel): PlantArchitecture pointer is null.");
    }
    collision_.disableMessages();
}

void SimpleCanopyModel::disableMessages() {
    messages_enabled_ = false;
}

void SimpleCanopyModel::enableMessages() {
    messages_enabled_ = true;
}

SimpleCanopyModel::LeafCache SimpleCanopyModel::collectLeafSamples(uint plantID) const {
    // Leaves deleted from the Context (e.g. by trimming the plant) stay in PlantArchitecture's lists.
    std::vector<uint> leaf_objIDs = plantarchitecture_ptr_->getPlantLeafObjectIDs(plantID);
    leaf_objIDs.erase(std::remove_if(leaf_objIDs.begin(), leaf_objIDs.end(), [this](uint objID) { return !context_ptr_->doesObjectExist(objID); }), leaf_objIDs.end());
    if (leaf_objIDs.empty()) {
        return LeafCache{};
    }
    std::vector<uint> leaf_UUIDs = context_ptr_->getObjectPrimitiveUUIDs(leaf_objIDs);
    return collectLeafSamplesFromUUIDs(leaf_UUIDs);
}

SimpleCanopyModel::LeafCache
SimpleCanopyModel::collectLeafSamplesFromUUIDs(const std::vector<uint> &leaf_UUIDs) const {
    LeafCache cache;
    cache.samples.reserve(leaf_UUIDs.size());
    std::unordered_map<uint, float> object_length_by_parent;
    std::unordered_map<uint, BLConductanceModel::LeafEllipse> ellipse_by_parent;

    for (uint UUID : leaf_UUIDs) {
        if (!context_ptr_->doesPrimitiveExist(UUID)) {
            continue;
        }
        const float area = context_ptr_->getPrimitiveArea(UUID);
        if (!std::isfinite(area) || area <= 0.f) {
            continue;
        }
        const vec3 normal = context_ptr_->getPrimitiveNormal(UUID);
        const std::vector<vec3> verts = context_ptr_->getPrimitiveVertices(UUID);
        if (verts.empty()) {
            continue;
        }
        vec3 centroid = make_vec3(0.f, 0.f, 0.f);
        for (const auto &v : verts) {
            centroid = centroid + v;
        }
        centroid = centroid / float(verts.size());

        // Characteristic length as BLConductanceModel takes it: "object_length" if set and
        // positive, otherwise the square root of the parent object's area, or of the primitive's.
        float characteristic_length = 0.f;
        if (context_ptr_->doesPrimitiveDataExist(UUID, "object_length") && context_ptr_->getPrimitiveDataType("object_length") == HELIOS_TYPE_FLOAT) {
            context_ptr_->getPrimitiveData(UUID, "object_length", characteristic_length);
        }
        if (characteristic_length <= 0.f) {
            const uint parent = context_ptr_->getPrimitiveParentObjectID(UUID);
            if (parent != 0 && context_ptr_->doesObjectExist(parent)) {
                auto it_length = object_length_by_parent.find(parent);
                if (it_length == object_length_by_parent.end()) {
                    it_length = object_length_by_parent.emplace(parent, std::sqrt(context_ptr_->getObjectArea(parent))).first;
                }
                characteristic_length = it_length->second;
            } else {
                characteristic_length = std::sqrt(area);
            }
        }

        // Leaf ellipse as the "Graefe" boundary-layer conductance model takes it: "leaf_length" and "leaf_width" if
        // given, otherwise the equivalent ellipse of the parent object (the whole leaf), or of the primitive.
        float ellipse_length = 0.f, ellipse_width = 0.f;
        if (context_ptr_->doesPrimitiveDataExist(UUID, "leaf_length") && context_ptr_->doesPrimitiveDataExist(UUID, "leaf_width")
            && context_ptr_->getPrimitiveDataType("leaf_length") == HELIOS_TYPE_FLOAT && context_ptr_->getPrimitiveDataType("leaf_width") == HELIOS_TYPE_FLOAT) {
            context_ptr_->getPrimitiveData(UUID, "leaf_length", ellipse_length);
            context_ptr_->getPrimitiveData(UUID, "leaf_width", ellipse_width);
        } else {
            const uint parent = context_ptr_->getPrimitiveParentObjectID(UUID);
            BLConductanceModel::LeafEllipse ellipse{};
            if (parent != 0 && context_ptr_->doesObjectExist(parent)) {
                auto it_ellipse = ellipse_by_parent.find(parent);
                if (it_ellipse == ellipse_by_parent.end()) {
                    it_ellipse = ellipse_by_parent.emplace(parent, BLConductanceModel::getLeafEllipse(context_ptr_, context_ptr_->getObjectPrimitiveUUIDs(parent))).first;
                }
                ellipse = it_ellipse->second;
            } else {
                ellipse = BLConductanceModel::getLeafEllipse(context_ptr_, {UUID});
            }
            ellipse_length = ellipse.length;
            ellipse_width = ellipse.width;
        }

        LeafSample s;
        s.centroid = centroid;
        s.normal = normal;
        s.area = area;
        s.characteristic_length = characteristic_length;
        s.ellipse_length = ellipse_length;
        s.ellipse_width = ellipse_width;
        cache.samples.push_back(s);
        cache.area_total += area;
        if (cache.samples.size() == 1) {
            cache.representative_UUID = UUID;
        }
    }

    return cache;
}

bool SimpleCanopyModel::fitOneEnvelope(uint plantID, const LeafCache &cache, EnvelopeShape shape,
                                       float trim_percentile_pct, CrownEnvelope &env) const {
    if (cache.samples.size() < 4 || cache.area_total <= 0.f) {
        return false;
    }

    // Area-weighted horizontal mean of leaf centroids.
    double sum_w = 0.0;
    double mean_x = 0.0, mean_y = 0.0, mean_z = 0.0;
    for (const auto &s : cache.samples) {
        sum_w += s.area;
        mean_x += double(s.area) * s.centroid.x;
        mean_y += double(s.area) * s.centroid.y;
        mean_z += double(s.area) * s.centroid.z;
    }
    if (sum_w <= 0.0) {
        return false;
    }
    mean_x /= sum_w;
    mean_y /= sum_w;
    mean_z /= sum_w;

    // 2x2 area-weighted horizontal covariance.
    double cxx = 0.0, cxy = 0.0, cyy = 0.0;
    for (const auto &s : cache.samples) {
        const double dx = double(s.centroid.x) - mean_x;
        const double dy = double(s.centroid.y) - mean_y;
        cxx += double(s.area) * dx * dx;
        cxy += double(s.area) * dx * dy;
        cyy += double(s.area) * dy * dy;
    }
    cxx /= sum_w;
    cxy /= sum_w;
    cyy /= sum_w;

    float lam1 = 0.f, lam2 = 0.f, phi = 0.f;
    eigen2x2Symmetric(float(cxx), float(cxy), float(cyy), lam1, lam2, phi);

    // Trim percentile sanity.
    const float trim = std::max(0.f, std::min(trim_percentile_pct, 49.9f));

    // Project leaf centroids onto PCA frame axes (e1 = (cos phi, sin phi), e2 = (-sin phi, cos phi)).
    const float cphi = std::cos(phi);
    const float sphi = std::sin(phi);

    std::vector<float> u_vals, v_vals, z_vals, w_vals;
    u_vals.reserve(cache.samples.size());
    v_vals.reserve(cache.samples.size());
    z_vals.reserve(cache.samples.size());
    w_vals.reserve(cache.samples.size());
    for (const auto &s : cache.samples) {
        const float dx = s.centroid.x - float(mean_x);
        const float dy = s.centroid.y - float(mean_y);
        const float u = cphi * dx + sphi * dy;
        const float v = -sphi * dx + cphi * dy;
        const float z = s.centroid.z;
        u_vals.push_back(u);
        v_vals.push_back(v);
        z_vals.push_back(z);
        w_vals.push_back(s.area);
    }

    float u_center, v_center, z_center, u_half, v_half, z_half;
    if (envelope_sizing_ == EnvelopeSizing::MOMENT_MATCHED) {
        // Center on the area-weighted mean and size each axis so that leaf area spread
        // uniformly through the envelope has the leaves' variance along that axis. The
        // variance of a uniform solid along an axis is half_extent²/5 for an ellipsoid
        // and half_extent²/3 for a rectangular prism.
        const double variance_factor = (shape == EnvelopeShape::ELLIPSOID) ? 5.0 : 3.0;
        double var_u = 0.0, var_v = 0.0, var_z = 0.0;
        for (size_t i = 0; i < u_vals.size(); ++i) {
            const double dz = double(z_vals[i]) - mean_z;
            var_u += double(w_vals[i]) * double(u_vals[i]) * double(u_vals[i]);
            var_v += double(w_vals[i]) * double(v_vals[i]) * double(v_vals[i]);
            var_z += double(w_vals[i]) * dz * dz;
        }
        u_center = 0.f;
        v_center = 0.f;
        z_center = float(mean_z);
        u_half = std::max(float(std::sqrt(variance_factor * var_u / sum_w)), 1e-6f);
        v_half = std::max(float(std::sqrt(variance_factor * var_v / sum_w)), 1e-6f);
        z_half = std::max(float(std::sqrt(variance_factor * var_z / sum_w)), 1e-6f);
    } else {
        float u_lo, u_hi, v_lo, v_hi, z_lo, z_hi;
        if (!weightedPercentile(u_vals, w_vals, trim, u_lo, u_hi)) return false;
        if (!weightedPercentile(v_vals, w_vals, trim, v_lo, v_hi)) return false;
        if (!weightedPercentile(z_vals, w_vals, trim, z_lo, z_hi)) return false;

        u_center = 0.5f * (u_lo + u_hi);
        v_center = 0.5f * (v_lo + v_hi);
        z_center = 0.5f * (z_lo + z_hi);
        u_half = std::max(0.5f * (u_hi - u_lo), 1e-6f);
        v_half = std::max(0.5f * (v_hi - v_lo), 1e-6f);
        z_half = std::max(0.5f * (z_hi - z_lo), 1e-6f);
    }

    // Translate the PCA-frame center back into world coordinates.
    const float center_world_x = float(mean_x) + cphi * u_center - sphi * v_center;
    const float center_world_y = float(mean_y) + sphi * u_center + cphi * v_center;

    env.plantID = plantID;
    env.center = make_vec3(center_world_x, center_world_y, z_center);
    env.rotation_phi = phi;
    env.shape = shape;
    env.leaf_area_total = cache.area_total;

    if (shape == EnvelopeShape::RECT_PRISM) {
        env.half_extents = make_vec3(u_half, v_half, z_half);
        const float V_env = 8.f * u_half * v_half * z_half;
        env.leaf_area_density = (V_env > 0.f) ? cache.area_total / V_env : 0.f;
    } else {
        // ELLIPSOID: the half-extents become semi-axes (under PERCENTILE_TRIM, the ellipsoid
        // inscribed in the PCA-trimmed box).
        env.half_extents = make_vec3(u_half, v_half, z_half);
        const float V_env = (4.f / 3.f) * float(M_PI) * u_half * v_half * z_half;
        env.leaf_area_density = (V_env > 0.f) ? cache.area_total / V_env : 0.f;
    }

    // Cached G for sun = +z: area-weighted |n . z|.
    double Gw = 0.0;
    for (const auto &s : cache.samples) {
        Gw += double(s.area) * std::fabs(s.normal.z);
    }
    env.G_zenith = (cache.area_total > 0.f) ? float(Gw / double(cache.area_total)) : 0.5f;
    env.valid = true;

    (void) lam1;
    (void) lam2;
    return true;
}

void SimpleCanopyModel::fitCrownEnvelopes(EnvelopeShape shape, float trim_percentile_pct) {
    const std::vector<uint> plantIDs = plantarchitecture_ptr_->getAllPlantIDs();
    if (plantIDs.empty()) {
        if (messages_enabled_) {
            std::cout << "WARNING (SimpleCanopyModel::fitCrownEnvelopes): no plants found in PlantArchitecture instance." << std::endl;
        }
        return;
    }
    invalidateAll();
    fitCrownEnvelopes(plantIDs, shape, trim_percentile_pct);
}

void SimpleCanopyModel::fitCrownEnvelopes(const std::vector<uint> &plantIDs,
                                          EnvelopeShape shape, float trim_percentile_pct) {
    if (plantIDs.empty()) {
        if (messages_enabled_) {
            std::cout << "WARNING (SimpleCanopyModel::fitCrownEnvelopes): empty plantIDs list; nothing to fit." << std::endl;
        }
        return;
    }

    const std::vector<uint> all_plantIDs = plantarchitecture_ptr_->getAllPlantIDs();

    size_t fit_count = 0;
    for (uint plantID : plantIDs) {
        if (std::find(all_plantIDs.begin(), all_plantIDs.end(), plantID) == all_plantIDs.end()) {
            helios_runtime_error("ERROR (SimpleCanopyModel::fitCrownEnvelopes): plant ID "
                                 + std::to_string(plantID)
                                 + " is not registered with the bound PlantArchitecture instance.");
        }
        requireNotGrouped(plantID, "fitCrownEnvelopes");

        LeafCache cache = collectLeafSamples(plantID);
        if (cache.samples.size() < 4) {
            if (messages_enabled_) {
                std::cout << "WARNING (SimpleCanopyModel::fitCrownEnvelopes): plant " << plantID
                          << " has fewer than 4 leaf primitives (" << cache.samples.size()
                          << "); skipping." << std::endl;
            }
            // Drop any stale entries for this plant since the fit failed.
            envelopes_.erase(plantID);
            leaf_cache_.erase(plantID);
            path_length_.erase(plantID);
            continue;
        }
        CrownEnvelope env;
        if (!fitOneEnvelope(plantID, cache, shape, trim_percentile_pct, env)) {
            if (messages_enabled_) {
                std::cout << "WARNING (SimpleCanopyModel::fitCrownEnvelopes): envelope fit failed for plant "
                          << plantID << "." << std::endl;
            }
            envelopes_.erase(plantID);
            leaf_cache_.erase(plantID);
            path_length_.erase(plantID);
            continue;
        }
        leaf_cache_[plantID] = std::move(cache);
        envelopes_[plantID] = env;
        // Path-length data of the previous envelope no longer applies.
        path_length_.erase(plantID);
        ++fit_count;
    }

    if (messages_enabled_) {
        std::cout << "SimpleCanopyModel: fit " << fit_count << " of " << plantIDs.size()
                  << " requested plant envelopes." << std::endl;
    }
}

CrownEnvelope SimpleCanopyModel::fitCrownEnvelopeFromUUIDs(uint plantID,
                                                           const std::vector<uint> &leaf_UUIDs,
                                                           EnvelopeShape shape,
                                                           float trim_percentile_pct) {
    requireNotGrouped(plantID, "fitCrownEnvelopeFromUUIDs");
    LeafCache cache = collectLeafSamplesFromUUIDs(leaf_UUIDs);
    CrownEnvelope env;
    env.plantID = plantID;
    if (cache.samples.size() < 4) {
        if (messages_enabled_) {
            std::cout << "WARNING (SimpleCanopyModel::fitCrownEnvelopeFromUUIDs): plant " << plantID
                      << " has fewer than 4 leaf primitives (" << cache.samples.size()
                      << "); envelope marked invalid." << std::endl;
        }
        return env;
    }
    if (!fitOneEnvelope(plantID, cache, shape, trim_percentile_pct, env)) {
        if (messages_enabled_) {
            std::cout << "WARNING (SimpleCanopyModel::fitCrownEnvelopeFromUUIDs): envelope fit "
                         "failed for plant " << plantID << "." << std::endl;
        }
        return env;
    }
    leaf_cache_[plantID] = std::move(cache);
    envelopes_[plantID] = env;
    // Path-length data of the previous envelope no longer applies.
    path_length_.erase(plantID);
    return env;
}

void SimpleCanopyModel::fitGroupEnvelopes(const std::vector<std::vector<uint>> &plant_groups,
                                          EnvelopeShape shape, float trim_percentile_pct) {
    const std::vector<uint> all_plantIDs = plantarchitecture_ptr_->getAllPlantIDs();

    // Validate every group before changing any state.
    std::set<uint> seen;
    for (const std::vector<uint> &group : plant_groups) {
        if (group.empty()) {
            helios_runtime_error("ERROR (SimpleCanopyModel::fitGroupEnvelopes): a plant group is empty.");
        }
        for (uint plantID : group) {
            if (std::find(all_plantIDs.begin(), all_plantIDs.end(), plantID) == all_plantIDs.end()) {
                helios_runtime_error("ERROR (SimpleCanopyModel::fitGroupEnvelopes): plant ID " + std::to_string(plantID)
                                     + " is not registered with the bound PlantArchitecture instance.");
            }
            if (!seen.insert(plantID).second) {
                helios_runtime_error("ERROR (SimpleCanopyModel::fitGroupEnvelopes): plant ID " + std::to_string(plantID)
                                     + " appears in more than one group (or twice in one group).");
            }
        }
    }
    for (const std::vector<uint> &group : plant_groups) {
        requireWholeGroupsRefit(group, "fitGroupEnvelopes");
    }

    size_t fit_count = 0;
    for (const std::vector<uint> &group : plant_groups) {
        std::vector<LeafCache> caches;
        caches.reserve(group.size());
        for (uint plantID : group) {
            caches.push_back(collectLeafSamples(plantID));
        }
        if (fitAndStoreGroup(group, caches, shape, trim_percentile_pct, "fitGroupEnvelopes").valid) {
            ++fit_count;
        }
    }

    if (messages_enabled_) {
        std::cout << "SimpleCanopyModel: fit " << fit_count << " of " << plant_groups.size()
                  << " requested plant-group envelopes." << std::endl;
    }
}

CrownEnvelope SimpleCanopyModel::fitGroupEnvelopeFromUUIDs(const std::vector<uint> &plantIDs,
                                                           const std::vector<std::vector<uint>> &leaf_UUIDs_per_plant,
                                                           EnvelopeShape shape, float trim_percentile_pct) {
    if (plantIDs.empty()) {
        helios_runtime_error("ERROR (SimpleCanopyModel::fitGroupEnvelopeFromUUIDs): plantIDs is empty.");
    }
    if (leaf_UUIDs_per_plant.size() != plantIDs.size()) {
        helios_runtime_error("ERROR (SimpleCanopyModel::fitGroupEnvelopeFromUUIDs): got " + std::to_string(leaf_UUIDs_per_plant.size())
                             + " leaf UUID lists for " + std::to_string(plantIDs.size()) + " plants; give one list per plant.");
    }
    const std::set<uint> unique_IDs(plantIDs.begin(), plantIDs.end());
    if (unique_IDs.size() != plantIDs.size()) {
        helios_runtime_error("ERROR (SimpleCanopyModel::fitGroupEnvelopeFromUUIDs): plantIDs contains a duplicate plant ID.");
    }
    std::vector<LeafCache> caches;
    caches.reserve(plantIDs.size());
    for (const std::vector<uint> &leaf_UUIDs : leaf_UUIDs_per_plant) {
        caches.push_back(collectLeafSamplesFromUUIDs(leaf_UUIDs));
    }
    return fitAndStoreGroup(plantIDs, caches, shape, trim_percentile_pct, "fitGroupEnvelopeFromUUIDs");
}

CrownEnvelope SimpleCanopyModel::fitAndStoreGroup(const std::vector<uint> &plantIDs, const std::vector<LeafCache> &caches,
                                                  EnvelopeShape shape, float trim_percentile_pct, const std::string &caller) {
    requireWholeGroupsRefit(plantIDs, caller);
    for (uint plantID : plantIDs) {
        invalidate(plantID);
    }

    const uint key = plantIDs.front();
    LeafCache combined;
    for (const LeafCache &cache : caches) {
        if (!cache.samples.empty()) {
            combined.representative_UUID = cache.representative_UUID;
            break;
        }
    }
    std::vector<std::pair<uint, float>> members;
    members.reserve(plantIDs.size());
    for (size_t i = 0; i < plantIDs.size(); ++i) {
        combined.samples.insert(combined.samples.end(), caches[i].samples.begin(), caches[i].samples.end());
        combined.area_total += caches[i].area_total;
        members.emplace_back(plantIDs[i], caches[i].area_total);
    }

    CrownEnvelope env;
    env.plantID = key;
    if (combined.samples.size() < 4 || !fitOneEnvelope(key, combined, shape, trim_percentile_pct, env)) {
        if (messages_enabled_) {
            std::cout << "WARNING (SimpleCanopyModel::" << caller << "): envelope fit failed for the plant group starting with plant "
                      << key << " (" << combined.samples.size() << " leaf primitives)." << std::endl;
        }
        env.valid = false;
        return env;
    }

    envelopes_[key] = env;
    leaf_cache_[key] = std::move(combined);
    if (plantIDs.size() > 1) {
        for (uint plantID : plantIDs) {
            group_of_plant_[plantID] = key;
        }
        group_members_[key] = std::move(members);
    }
    return env;
}

void SimpleCanopyModel::setEnvelopeSizing(EnvelopeSizing sizing) {
    envelope_sizing_ = sizing;
}

EnvelopeSizing SimpleCanopyModel::getEnvelopeSizing() const {
    return envelope_sizing_;
}

uint SimpleCanopyModel::envelopeKey(uint plantID) const {
    auto it = group_of_plant_.find(plantID);
    return (it != group_of_plant_.end()) ? it->second : plantID;
}

void SimpleCanopyModel::requireNotGrouped(uint plantID, const std::string &caller) const {
    auto it = group_of_plant_.find(plantID);
    if (it != group_of_plant_.end()) {
        helios_runtime_error("ERROR (SimpleCanopyModel::" + caller + "): plant ID " + std::to_string(plantID)
                             + " belongs to the plant group fit under plant ID " + std::to_string(it->second)
                             + ". Call invalidate() on it first to drop the group.");
    }
}

void SimpleCanopyModel::requireWholeGroupsRefit(const std::vector<uint> &plantIDs, const std::string &caller) const {
    // A plant may already belong to a group only if that whole group is being refit.
    for (uint plantID : plantIDs) {
        auto it = group_of_plant_.find(plantID);
        if (it == group_of_plant_.end()) {
            continue;
        }
        for (const auto &member : group_members_.at(it->second)) {
            if (std::find(plantIDs.begin(), plantIDs.end(), member.first) == plantIDs.end()) {
                helios_runtime_error("ERROR (SimpleCanopyModel::" + caller + "): plant ID " + std::to_string(plantID)
                                     + " belongs to a plant group that also contains plant " + std::to_string(member.first)
                                     + ", which is not in the new group. Call invalidate() on the existing group first.");
            }
        }
    }
}

void SimpleCanopyModel::expandGroupResults() {
    for (const auto &group : group_members_) {
        auto it = crown_results_.find(group.first);
        if (it == crown_results_.end()) {
            continue;
        }
        const CrownResult group_result = it->second;
        const float group_leaf_area = envelopes_.at(group.first).leaf_area_total;
        for (const auto &member : group.second) {
            const float share = (group_leaf_area > 0.f) ? member.second / group_leaf_area : 0.f;
            CrownResult result = group_result;
            result.plantID = member.first;
            result.silhouette_area *= share;
            result.ground_footprint *= share;
            result.Q_abs_direct *= share;
            result.Q_abs_diffuse *= share;
            result.Q_abs_soil *= share;
            result.Q_abs_crown *= share;
            crown_results_[member.first] = result;
        }
    }
}

void SimpleCanopyModel::setCrownEnvelope(const CrownEnvelope &env) {
    requireNotGrouped(env.plantID, "setCrownEnvelope");
    CrownEnvelope copy = env;
    copy.valid = true;
    if (copy.leaf_angle_distribution == LeafAngleDistribution::FROM_LEAVES) {
        auto it_cache = leaf_cache_.find(copy.plantID);
        if (it_cache == leaf_cache_.end() || it_cache->second.area_total <= 0.f) {
            helios_runtime_error("ERROR (SimpleCanopyModel::setCrownEnvelope): plant ID " + std::to_string(copy.plantID)
                                 + " has no fitted leaves to take G from. Set the envelope's leaf_angle_distribution "
                                   "(e.g. LeafAngleDistribution::SPHERICAL), or fit the envelope to the plant's leaves first.");
        }
    } else if (copy.leaf_angle_distribution == LeafAngleDistribution::TABULATED) {
        const std::vector<float> &table = copy.tabulated_G;
        const uint N_azimuth = copy.tabulated_G_N_azimuth;
        if (N_azimuth == 0 || table.size() % N_azimuth != 0 || table.size() / N_azimuth < 2) {
            helios_runtime_error("ERROR (SimpleCanopyModel::setCrownEnvelope): the tabulated_G of plant ID " + std::to_string(copy.plantID) + " has "
                                 + std::to_string(table.size()) + " values, which is not a whole number (at least 2) of rows of tabulated_G_N_azimuth = "
                                 + std::to_string(N_azimuth) + " values.");
        }
        const size_t N_zenith = table.size() / N_azimuth;
        for (float G : table) {
            if (!std::isfinite(G) || G < 0.f) {
                helios_runtime_error("ERROR (SimpleCanopyModel::setCrownEnvelope): the tabulated_G of plant ID " + std::to_string(copy.plantID)
                                     + " has a negative or non-finite value.");
            }
        }
        // Mean over the hemisphere, (1/2π) ∫∫ G sinθ dθ dφ, by the trapezoidal rule in zenith angle.
        const double d_theta = 0.5 * M_PI / double(N_zenith - 1);
        double mean = 0.0;
        for (size_t i = 0; i < N_zenith; ++i) {
            double row_mean = 0.0;
            for (uint j = 0; j < N_azimuth; ++j) {
                row_mean += table[i * N_azimuth + j];
            }
            row_mean /= double(N_azimuth);
            const double weight = (i == 0 || i == N_zenith - 1) ? 0.5 : 1.0;
            mean += weight * row_mean * std::sin(double(i) * d_theta) * d_theta;
        }
        if (std::fabs(mean - 0.5) > 0.02) {
            helios_runtime_error("ERROR (SimpleCanopyModel::setCrownEnvelope): the tabulated_G of plant ID " + std::to_string(copy.plantID) + " averages "
                                 + std::to_string(mean) + " over the hemisphere, but G of any leaf-angle distribution averages 0.5. Check the table's "
                                   "layout (zenith rows from 0 to 90 degrees, tabulated_G_N_azimuth values each).");
        }
        double zenith_G = 0.0;
        for (uint j = 0; j < N_azimuth; ++j) {
            zenith_G += table[j];
        }
        copy.G_zenith = float(zenith_G / double(N_azimuth));
    } else {
        const LeafAngleDistribution distribution = copy.leaf_angle_distribution;
        const std::array<float, 91> table = (distribution == LeafAngleDistribution::BETA)
                                                ? tabulateG(betaDensity(copy.Beta_mu_inclination, copy.Beta_nu_inclination))
                                                : tabulateG([distribution](double theta_L) { return deWitDensity(distribution, theta_L); });
        distribution_G_[copy.plantID] = table;
        copy.G_zenith = table[0];
    }
    envelopes_[copy.plantID] = copy;
    // Path-length data for this plantID becomes stale.
    path_length_.erase(copy.plantID);
}

CrownEnvelope SimpleCanopyModel::getCrownEnvelope(uint plantID) const {
    auto it = envelopes_.find(envelopeKey(plantID));
    if (it == envelopes_.end()) {
        helios_runtime_error("ERROR (SimpleCanopyModel::getCrownEnvelope): plant ID "
                             + std::to_string(plantID)
                             + " has no fitted envelope. Call fitCrownEnvelopes() first.");
    }
    return it->second;
}

float SimpleCanopyModel::getCrownG(uint plantID, const vec3 &direction) const {
    const uint key = envelopeKey(plantID);
    if (envelopes_.find(key) == envelopes_.end()) {
        helios_runtime_error("ERROR (SimpleCanopyModel::getCrownG): plant ID " + std::to_string(plantID) + " has no envelope. Fit or set one first.");
    }
    if (!(direction.magnitude() > 0.f)) {
        helios_runtime_error("ERROR (SimpleCanopyModel::getCrownG): the direction must be non-zero.");
    }
    return computeG(key, normalize(direction));
}

std::vector<CrownEnvelope> SimpleCanopyModel::getAllCrownEnvelopes() const {
    std::vector<CrownEnvelope> out;
    out.reserve(envelopes_.size());
    for (const auto &kv : envelopes_) {
        out.push_back(kv.second);
    }
    return out;
}

void SimpleCanopyModel::invalidate(uint plantID) {
    const uint key = envelopeKey(plantID);
    auto group_it = group_members_.find(key);
    if (group_it != group_members_.end()) {
        for (const auto &member : group_it->second) {
            group_of_plant_.erase(member.first);
            crown_results_.erase(member.first);
        }
        group_members_.erase(group_it);
    }
    envelopes_.erase(key);
    leaf_cache_.erase(key);
    path_length_.erase(key);
    crown_results_.erase(key);
}

void SimpleCanopyModel::invalidateAll() {
    group_of_plant_.clear();
    group_members_.clear();
    envelopes_.clear();
    leaf_cache_.clear();
    path_length_.clear();
    crown_results_.clear();
    last_canopy_Q_abs_per_ground_ = 0.f;
}

void SimpleCanopyModel::buildSamplingBasis(const vec3 &sun_unit_hat, vec3 &u_basis,
                                           vec3 &v_basis) {
    const vec3 ref = (std::fabs(sun_unit_hat.z) < 0.99f) ? make_vec3(0.f, 0.f, 1.f)
                                                         : make_vec3(1.f, 0.f, 0.f);
    u_basis = cross(ref, sun_unit_hat);
    u_basis = u_basis / std::max(u_basis.magnitude(), 1e-6f);
    v_basis = cross(sun_unit_hat, u_basis);
    v_basis = v_basis / std::max(v_basis.magnitude(), 1e-6f);
}

SimpleCanopyModel::PathLengthData
SimpleCanopyModel::computePathLengthDataForCrown(uint plantID, const vec3 &sun_unit_hat,
                                                 const vec3 &u_basis, const vec3 &v_basis,
                                                 int N_rays, int N_bins) const {
    const CrownEnvelope &env = envelopes_.at(plantID);

    // PCA-frame basis vectors of the envelope in world coordinates.
    const float c_phi = std::cos(env.rotation_phi);
    const float s_phi = std::sin(env.rotation_phi);
    const vec3 e1 = make_vec3(c_phi, s_phi, 0.f);
    const vec3 e2 = make_vec3(-s_phi, c_phi, 0.f);
    const vec3 e3 = make_vec3(0.f, 0.f, 1.f);

    // Project the 8 OBB corners onto (u_basis, v_basis); take 2D AABB.
    float umin = std::numeric_limits<float>::infinity();
    float umax = -std::numeric_limits<float>::infinity();
    float vmin = std::numeric_limits<float>::infinity();
    float vmax = -std::numeric_limits<float>::infinity();
    for (int sxi = -1; sxi <= 1; sxi += 2) {
        for (int syi = -1; syi <= 1; syi += 2) {
            for (int szi = -1; szi <= 1; szi += 2) {
                const vec3 corner = float(sxi) * env.half_extents.x * e1
                                   + float(syi) * env.half_extents.y * e2
                                   + float(szi) * env.half_extents.z * e3;
                const float pu = corner.x * u_basis.x + corner.y * u_basis.y +
                                 corner.z * u_basis.z;
                const float pv = corner.x * v_basis.x + corner.y * v_basis.y +
                                 corner.z * v_basis.z;
                umin = std::min(umin, pu);
                umax = std::max(umax, pu);
                vmin = std::min(vmin, pv);
                vmax = std::max(vmax, pv);
            }
        }
    }

    // Pad the sampling rectangle by 5%.
    const float pad = 0.05f;
    const float u_center = 0.5f * (umin + umax);
    const float v_center = 0.5f * (vmin + vmax);
    const float u_half = 0.5f * (umax - umin) * (1.f + pad);
    const float v_half = 0.5f * (vmax - vmin) * (1.f + pad);
    const float sampling_area = (2.f * u_half) * (2.f * v_half);

    const float diag = 2.f * std::sqrt(env.half_extents.x * env.half_extents.x +
                                        env.half_extents.y * env.half_extents.y +
                                        env.half_extents.z * env.half_extents.z);
    const float chord_max = diag * 1.0001f;
    const float bin_width = chord_max / float(N_bins);

    const vec3 plane_origin = env.center + 5.f * diag * sun_unit_hat;
    const vec3 ray_dir = -1.f * sun_unit_hat;

    // Use a deterministic per-(plantID, sun) seed for reproducibility.
    const uint32_t seed = 12345u + plantID
                          + uint32_t(std::round(1000.f * sun_unit_hat.x))
                          + uint32_t(std::round(1000.f * sun_unit_hat.y))
                          + uint32_t(std::round(1000.f * sun_unit_hat.z));
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> jitter(-1.f, 1.f);

    std::vector<int> bin_counts(N_bins, 0);
    int hits = 0;

    for (int i = 0; i < N_rays; ++i) {
        const float du = u_center + u_half * jitter(rng);
        const float dv = v_center + v_half * jitter(rng);
        const vec3 origin = plane_origin + du * u_basis + dv * v_basis;

        float t_min = 0.f, t_max = 0.f;
        bool hit = false;
        if (env.shape == EnvelopeShape::RECT_PRISM) {
            hit = collision_.rayPrismIntersect(origin, ray_dir, env.center, env.half_extents,
                                               env.rotation_phi, t_min, t_max);
        } else {
            hit = collision_.rayEllipsoidIntersect(origin, ray_dir, env.center, env.half_extents,
                                                   env.rotation_phi, t_min, t_max);
        }
        if (!hit) continue;
        const float chord = std::max(0.f, t_max - t_min);
        int bin = int(std::floor(chord / bin_width));
        if (bin < 0) bin = 0;
        if (bin >= N_bins) bin = N_bins - 1;
        bin_counts[bin] += 1;
        ++hits;
    }

    PathLengthData out;
    out.N_rays_launched = N_rays;
    out.N_rays_hit = hits;
    out.sun_direction = sun_unit_hat;
    out.bin_edges.resize(N_bins + 1);
    for (int b = 0; b <= N_bins; ++b) {
        out.bin_edges[b] = float(b) * bin_width;
    }
    out.pdf.assign(N_bins, 0.f);
    if (hits > 0) {
        out.silhouette_area = (float(hits) / float(N_rays)) * sampling_area;
        const float inv = 1.f / (float(hits) * bin_width);
        for (int b = 0; b < N_bins; ++b) {
            out.pdf[b] = float(bin_counts[b]) * inv;
        }
    } else {
        out.silhouette_area = 0.f;
    }
    return out;
}

SimpleCanopyModel::CanopyRays
SimpleCanopyModel::computeCanopyWideRayEvents(const vec3 &sun_unit_hat,
                                              const vec3 &u_basis, const vec3 &v_basis,
                                              int N_rays, bool radiation_from_terrain) const {
    CanopyRays out;
    out.sun_direction = sun_unit_hat;
    out.N_rays_launched = (N_rays > 0) ? N_rays : 0;

    if (envelopes_.empty() || N_rays < 1) {
        out.per_ray.assign(out.N_rays_launched, std::vector<RayEvent>{});
        out.ray_origin.assign(out.N_rays_launched, helios::make_vec3(0.f, 0.f, 0.f));
        return out;
    }

    // Compute the canopy center first; projections below are taken relative to it so
    // that (u_center, v_center) describe a delta from `plane_origin`, mirroring the
    // per-crown helper's pattern (env.center-relative corners + plane_origin = env.center + …).
    // For LateralBC::PERIODIC the canopy center is forced to (footprint_center, mean_z)
    // so the sampling rectangle is centered on the periodic tile, not on the
    // envelope cloud (which might be biased relative to the user-declared tile).
    vec3 canopy_center_world = make_vec3(0.f, 0.f, 0.f);
    for (const auto &kv : envelopes_) {
        canopy_center_world = canopy_center_world + kv.second.center;
    }
    canopy_center_world = canopy_center_world / float(envelopes_.size());
    if (lateral_bc_ == LateralBC::PERIODIC) {
        canopy_center_world.x = canopy_footprint_center_.x;
        canopy_center_world.y = canopy_footprint_center_.y;
    }

    // Ray sampling region:
    //   - DISCARD: rectangle in (u_basis, v_basis), relative to canopy_center_world, that is
    //     the AABB of every envelope's 8 OBB corners, padded 5 %.
    //   - PERIODIC: the footprint (the periodic unit cell) itself. Each ray passes through a
    //     uniformly distributed point of the footprint at the canopy's mean height, so the
    //     rays cover exactly one cell, of projected area Lx·Ly·|cos θ|, for any direction.
    //     (The (u, v) bounding rectangle of the projected footprint is a parallelogram's AABB,
    //     which covers more than one cell when the direction is not aligned with the footprint.)
    // Both branches also track max_diag (largest envelope diagonal) for plane_origin.
    float umin = std::numeric_limits<float>::infinity();
    float umax = -std::numeric_limits<float>::infinity();
    float vmin = std::numeric_limits<float>::infinity();
    float vmax = -std::numeric_limits<float>::infinity();
    float max_diag = 0.f;

    for (const auto &kv : envelopes_) {
        const CrownEnvelope &env = kv.second;
        const float c_phi = std::cos(env.rotation_phi);
        const float s_phi = std::sin(env.rotation_phi);
        const vec3 e1 = make_vec3(c_phi, s_phi, 0.f);
        const vec3 e2 = make_vec3(-s_phi, c_phi, 0.f);
        const vec3 e3 = make_vec3(0.f, 0.f, 1.f);
        const vec3 env_offset = env.center - canopy_center_world;

        // Only used for the DISCARD sampling rectangle.
        if (lateral_bc_ == LateralBC::DISCARD) {
            for (int sxi = -1; sxi <= 1; sxi += 2) {
                for (int syi = -1; syi <= 1; syi += 2) {
                    for (int szi = -1; szi <= 1; szi += 2) {
                        const vec3 corner_rel = env_offset
                                                + float(sxi) * env.half_extents.x * e1
                                                + float(syi) * env.half_extents.y * e2
                                                + float(szi) * env.half_extents.z * e3;
                        const float pu = corner_rel.x * u_basis.x + corner_rel.y * u_basis.y
                                         + corner_rel.z * u_basis.z;
                        const float pv = corner_rel.x * v_basis.x + corner_rel.y * v_basis.y
                                         + corner_rel.z * v_basis.z;
                        umin = std::min(umin, pu);
                        umax = std::max(umax, pu);
                        vmin = std::min(vmin, pv);
                        vmax = std::max(vmax, pv);
                    }
                }
            }
        }

        const float diag = 2.f * std::sqrt(env.half_extents.x * env.half_extents.x
                                            + env.half_extents.y * env.half_extents.y
                                            + env.half_extents.z * env.half_extents.z);
        if (diag > max_diag) max_diag = diag;
    }

    const bool periodic = (lateral_bc_ == LateralBC::PERIODIC);
    const float pad = 0.05f;
    const float u_center = periodic ? 0.f : 0.5f * (umin + umax);
    const float v_center = periodic ? 0.f : 0.5f * (vmin + vmax);
    const float u_half = periodic ? 0.f : 0.5f * (umax - umin) * (1.f + pad);
    const float v_half = periodic ? 0.f : 0.5f * (vmax - vmin) * (1.f + pad);
    out.sampling_area = periodic ? canopy_footprint_Lx_ * canopy_footprint_Ly_ * std::fabs(sun_unit_hat.z)
                                 : (2.f * u_half) * (2.f * v_half);

    // Place ray origins on a plane far enough upstream of the canopy center along
    // the sun direction that every envelope is fully "downstream" of the plane.
    // The per-crown helper uses `5·diag` above the single crown's center, which
    // is fine for one crown but fails for a canopy-wide launch when some
    // envelopes are displaced laterally enough that their projection onto
    // sun_unit_hat puts them ABOVE canopy_center along the sun direction.
    //
    // Letting d = env.center - canopy_center, the constraint "envelope is
    // downstream of the plane" is
    //   plane_distance > d · sun_unit_hat              (center is downstream)
    // so we must drive plane_distance past the maximum positive projection over
    // all envelopes, plus a half-diagonal margin so the entire body is downstream:
    //   plane_distance = 5·(max_upstream_offset + max_diag).
    // (u_center, v_center) below are deltas relative to canopy_center_world.
    float max_upstream_offset = 0.f;
    for (const auto &kv : envelopes_) {
        const vec3 d = kv.second.center - canopy_center_world;
        const float along = d.x * sun_unit_hat.x + d.y * sun_unit_hat.y + d.z * sun_unit_hat.z;
        if (along > max_upstream_offset) max_upstream_offset = along;
    }

    // Periodic ghost-tile count, auto-computed from the ray zenith and canopy height.
    const int N_ghost = periodicGhostCount(sun_unit_hat);

    // The plane_origin must clear every envelope AND its ghost copies along the
    // sun direction. The lateral ghost shifts contribute to the sun-direction
    // projection in proportion to |sun_hat.x| and |sun_hat.y|.
    float ghost_along_sun = 0.f;
    if (lateral_bc_ == LateralBC::PERIODIC && N_ghost > 0) {
        ghost_along_sun = float(N_ghost) * (std::fabs(canopy_footprint_Lx_ * sun_unit_hat.x)
                                            + std::fabs(canopy_footprint_Ly_ * sun_unit_hat.y));
    }
    const float plane_distance = 5.f * (max_upstream_offset + max_diag + ghost_along_sun);
    const vec3 plane_origin = canopy_center_world + plane_distance * sun_unit_hat;
    const vec3 ray_dir = -1.f * sun_unit_hat;

    // Snapshot envelopes (plus periodic ghost copies) for cache-friendly iteration in
    // the inner loop.
    const std::vector<EnvSnapshot> snap = buildEnvelopeSnapshots(N_ghost);

    out.per_ray.assign(N_rays, std::vector<RayEvent>{});
    out.ray_origin.assign(N_rays, make_vec3(0.f, 0.f, 0.f));

    // Seed depends on sun direction so different sun directions get different ray sets.
    const uint32_t base_seed = 67890u
                               + uint32_t(std::round(1000.f * sun_unit_hat.x))
                               + uint32_t(std::round(1000.f * sun_unit_hat.y))
                               + uint32_t(std::round(1000.f * sun_unit_hat.z));

    int hits_total = 0;

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        int local_hits = 0;

#ifdef _OPENMP
#pragma omp for
#endif
        for (int i = 0; i < N_rays; ++i) {
            // Per-ray independent PRNG so results are reproducible regardless of thread count.
            std::mt19937 rng(base_seed + uint32_t(i) * 2654435761u);
            std::uniform_real_distribution<float> jitter(-1.f, 1.f);

            vec3 origin;
            if (periodic) {
                const float dx = 0.5f * canopy_footprint_Lx_ * jitter(rng);
                const float dy = 0.5f * canopy_footprint_Ly_ * jitter(rng);
                origin = plane_origin + make_vec3(dx, dy, 0.f);
            } else {
                const float du = u_center + u_half * jitter(rng);
                const float dv = v_center + v_half * jitter(rng);
                origin = plane_origin + du * u_basis + dv * v_basis;
            }
            out.ray_origin[i] = origin;

            std::vector<RayEvent> &events = out.per_ray[i];
            events.reserve(4);  // most rays touch 0-2 crowns; reserve a small cushion.

            for (const EnvSnapshot &s : snap) {
                float t_in = 0.f, t_out = 0.f;
                bool hit = false;
                if (s.shape == EnvelopeShape::RECT_PRISM) {
                    hit = collision_.rayPrismIntersect(origin, ray_dir, s.center, s.half_extents,
                                                       s.rotation_phi, t_in, t_out);
                } else {
                    hit = collision_.rayEllipsoidIntersect(origin, ray_dir, s.center,
                                                           s.half_extents, s.rotation_phi,
                                                           t_in, t_out);
                }
                if (!hit) continue;
                if (t_out <= t_in) continue;  // grazing / numerical zero-length chord.
                events.push_back({s.plantID, t_in, t_out});
            }

            if (!events.empty()) {
                std::sort(events.begin(), events.end(),
                          [](const RayEvent &a, const RayEvent &b) { return a.t_in < b.t_in; });
                ++local_hits;
            }
        }

#ifdef _OPENMP
#pragma omp atomic
#endif
        hits_total += local_hits;
    }

    out.N_rays_hit = hits_total;
    if (!terrain_UUIDs_.empty()) {
        clipRaysToTerrain(out, ray_dir, radiation_from_terrain);
    }
    return out;
}

void SimpleCanopyModel::setTerrain(const std::vector<uint> &terrain_UUIDs) {
    for (uint UUID : terrain_UUIDs) {
        if (!context_ptr_->doesPrimitiveExist(UUID)) {
            helios_runtime_error("ERROR (SimpleCanopyModel::setTerrain): terrain primitive " + std::to_string(UUID) + " does not exist.");
        }
    }
    terrain_UUIDs_ = terrain_UUIDs;
    terrain_index_of_.clear();
    terrain_normals_.resize(terrain_UUIDs_.size());
    for (size_t i = 0; i < terrain_UUIDs_.size(); ++i) {
        terrain_index_of_[terrain_UUIDs_[i]] = int(i);
        const vec3 normal = context_ptr_->getPrimitiveNormal(terrain_UUIDs_[i]);
        terrain_normals_[i] = (normal.z < 0.f) ? -1.f * normal : normal;
    }
    terrain_sun_grid_.clear();
}

void SimpleCanopyModel::castTerrainRays(const std::vector<vec3> &origins, const std::vector<vec3> &directions,
                                        std::vector<float> &distance, std::vector<int> &terrain_index) const {
    std::vector<CollisionDetection::RayQuery> queries;
    queries.reserve(origins.size());
    for (size_t i = 0; i < origins.size(); ++i) {
        queries.emplace_back(origins[i], directions[i]);
    }
    const std::vector<CollisionDetection::HitResult> hits = collision_.castRays(queries);
    distance.assign(origins.size(), std::numeric_limits<float>::infinity());
    terrain_index.assign(origins.size(), -1);
    for (size_t i = 0; i < hits.size(); ++i) {
        if (!hits[i].hit) continue;
        auto it = terrain_index_of_.find(hits[i].primitive_UUID);
        if (it == terrain_index_of_.end()) {
            helios_runtime_error("ERROR (SimpleCanopyModel): a terrain ray hit primitive " + std::to_string(hits[i].primitive_UUID)
                                 + ", which is not part of the terrain; the terrain ray-casting structure is out of date.");
        }
        distance[i] = hits[i].distance;
        terrain_index[i] = it->second;
    }
}

void SimpleCanopyModel::clipRaysToTerrain(CanopyRays &rays, const vec3 &ray_direction, bool radiation_from_terrain) const {
    const size_t N = rays.per_ray.size();
    const float inf = std::numeric_limits<float>::infinity();
    // The launch plane may lie below terrain (e.g. under an overhang, or for directions near the
    // horizon), so the terrain is looked for both ahead of each ray origin and behind it.
    std::vector<float> ahead, behind;
    std::vector<int> ahead_index, behind_index;
    castTerrainRays(rays.ray_origin, std::vector<vec3>(N, ray_direction), ahead, ahead_index);
    castTerrainRays(rays.ray_origin, std::vector<vec3>(N, -1.f * ray_direction), behind, behind_index);

    rays.terrain_index.assign(N, -1);
    rays.terrain_t_start.assign(N, 0.f);
    rays.terrain_t_end.assign(N, inf);

    if (!radiation_from_terrain) {
        // Sky radiation travelling down: blocked if terrain lies between the sky and the origin,
        // otherwise it travels until it reaches the terrain.
        for (size_t i = 0; i < N; ++i) {
            if (std::isfinite(behind[i])) {
                rays.terrain_t_start[i] = inf;
            } else {
                rays.terrain_t_end[i] = ahead[i];
                rays.terrain_index[i] = ahead_index[i];
            }
        }
        return;
    }

    // Radiation reflected by the terrain. Moving along the ray, a crossing of the terrain (a height
    // field) leaves the ground if the ray direction points to the side of the surface's upward normal.
    // Every stretch of the ray from a crossing that leaves the ground to the next crossing (which enters
    // it) carries the radiance of the surface it leaves; over undulating terrain a ray can cross several
    // hills, so all crossings up to the last crown along the ray are found.
    auto leavesGround = [&](int index) { return index >= 0 && ray_direction * terrain_normals_[index] > 0.f; };
    struct Crossing {
        float t;
        int index;
    };
    std::vector<std::vector<Crossing>> crossings(N);
    std::vector<float> t_last(N, -inf);
    std::vector<size_t> active;
    for (size_t i = 0; i < N; ++i) {
        for (const RayEvent &ev : rays.per_ray[i]) {
            t_last[i] = std::max(t_last[i], ev.t_out);
        }
        if (!rays.per_ray[i].empty() && std::isfinite(ahead[i]) && ahead[i] < t_last[i]) {
            crossings[i].push_back({ahead[i], ahead_index[i]});
            active.push_back(i);
        }
    }
    constexpr float offset = 1e-4f;
    for (int round = 0; round < 64 && !active.empty(); ++round) {
        std::vector<vec3> restart(active.size());
        for (size_t k = 0; k < active.size(); ++k) {
            restart[k] = rays.ray_origin[active[k]] + (crossings[active[k]].back().t + offset) * ray_direction;
        }
        std::vector<float> next;
        std::vector<int> next_index;
        castTerrainRays(restart, std::vector<vec3>(restart.size(), ray_direction), next, next_index);
        std::vector<size_t> still_active;
        for (size_t k = 0; k < active.size(); ++k) {
            const size_t i = active[k];
            if (!std::isfinite(next[k])) continue;
            const float t = crossings[i].back().t + offset + next[k];
            crossings[i].push_back({t, next_index[k]});
            if (t < t_last[i]) {
                still_active.push_back(i);
            }
        }
        active.swap(still_active);
    }

    for (size_t i = 0; i < N; ++i) {
        // Segments [start, end) with their source primitive.
        std::vector<std::tuple<float, float, int>> segments;
        bool in_air = std::isfinite(behind[i]) && leavesGround(behind_index[i]);
        float start = 0.f;
        int source = in_air ? behind_index[i] : -1;
        for (const Crossing &crossing : crossings[i]) {
            if (leavesGround(crossing.index)) {
                in_air = true;
                start = crossing.t;
                source = crossing.index;
            } else if (in_air) {
                segments.emplace_back(start, crossing.t, source);
                in_air = false;
            }
        }
        if (in_air) {
            segments.emplace_back(start, inf, source);
        }
        if (segments.empty()) {
            rays.terrain_t_start[i] = inf;  // no terrain behind any crown on the ray: no reflected radiation
            continue;
        }
        rays.terrain_t_start[i] = std::get<0>(segments.front());
        rays.terrain_t_end[i] = std::get<1>(segments.front());
        rays.terrain_index[i] = std::get<2>(segments.front());
        // Further segments are walked as rays of their own, with the same sampling weight.
        for (size_t k = 1; k < segments.size(); ++k) {
            rays.per_ray.push_back(rays.per_ray[i]);
            rays.ray_origin.push_back(rays.ray_origin[i]);
            rays.terrain_t_start.push_back(std::get<0>(segments[k]));
            rays.terrain_t_end.push_back(std::get<1>(segments[k]));
            rays.terrain_index.push_back(std::get<2>(segments[k]));
        }
    }
}

void SimpleCanopyModel::buildTerrainSunGrids(const vec3 &sun_unit_hat) {
    terrain_sun_grid_.clear();
    if (terrain_UUIDs_.empty() || sun_unit_hat.z <= 1e-6f) {
        return;
    }
    const int n = terrain_sun_grid_n_;
    std::vector<vec3> origins;
    std::vector<uint> keys;
    for (const auto &kv : envelopes_) {
        const CrownEnvelope &env = kv.second;
        const float horizontal = std::max(env.half_extents.x, env.half_extents.y);
        TerrainSunGrid grid;
        grid.lower = env.center - make_vec3(horizontal, horizontal, env.half_extents.z);
        grid.cell = make_vec3(2.f * horizontal, 2.f * horizontal, 2.f * env.half_extents.z) / float(n - 1);
        terrain_sun_grid_[kv.first] = grid;
        for (int k = 0; k < n; ++k) {
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    origins.push_back(grid.lower + make_vec3(float(i) * grid.cell.x, float(j) * grid.cell.y, float(k) * grid.cell.z));
                }
            }
        }
        keys.push_back(kv.first);
    }
    std::vector<float> distance;
    std::vector<int> index;
    castTerrainRays(origins, std::vector<vec3>(origins.size(), sun_unit_hat), distance, index);
    size_t node = 0;
    for (uint key : keys) {
        TerrainSunGrid &grid = terrain_sun_grid_.at(key);
        grid.lit.resize(size_t(n) * n * n);
        for (float &lit : grid.lit) {
            lit = std::isfinite(distance[node++]) ? 0.f : 1.f;
        }
    }
}

float SimpleCanopyModel::terrainSunlit(uint plantID, const vec3 &P) const {
    if (terrain_sun_grid_.empty()) {
        return 1.f;
    }
    const TerrainSunGrid &grid = terrain_sun_grid_.at(plantID);
    const int n = terrain_sun_grid_n_;
    // Trilinear interpolation between the grid nodes, clamped to the grid.
    float f[3];
    int i0[3];
    const float coordinate[3] = {(P.x - grid.lower.x) / grid.cell.x, (P.y - grid.lower.y) / grid.cell.y, (P.z - grid.lower.z) / grid.cell.z};
    for (int a = 0; a < 3; ++a) {
        const float c = std::min(std::max(coordinate[a], 0.f), float(n - 1) - 1e-4f);
        i0[a] = int(c);
        f[a] = c - float(i0[a]);
    }
    float value = 0.f;
    for (int dz = 0; dz <= 1; ++dz) {
        for (int dy = 0; dy <= 1; ++dy) {
            for (int dx = 0; dx <= 1; ++dx) {
                const float w = (dx ? f[0] : 1.f - f[0]) * (dy ? f[1] : 1.f - f[1]) * (dz ? f[2] : 1.f - f[2]);
                value += w * grid.lit[size_t((i0[2] + dz) * n + (i0[1] + dy)) * n + (i0[0] + dx)];
            }
        }
    }
    return value;
}

int SimpleCanopyModel::periodicGhostCount(const vec3 &direction_unit_hat) const {
    if (lateral_bc_ != LateralBC::PERIODIC) {
        return 0;
    }
    // A ray at zenith θ entering at the top of a canopy of height H travels H·tan θ
    // horizontally; that distance spans ceil(H·tan θ / min(Lx,Ly))+1 tiles. Upward rays
    // (soil-reflected radiation) use the angle from the nadir.
    const float cos_t = std::min(std::max(std::fabs(direction_unit_hat.z), 1e-6f), 1.f);
    const float tan_t = std::sqrt(std::max(0.f, 1.f - cos_t * cos_t)) / cos_t;
    // Use total z-extent of envelopes' AABB as a rough canopy height.
    float zmin = std::numeric_limits<float>::infinity();
    float zmax = -std::numeric_limits<float>::infinity();
    for (const auto &kv : envelopes_) {
        zmin = std::min(zmin, kv.second.center.z - kv.second.half_extents.z);
        zmax = std::max(zmax, kv.second.center.z + kv.second.half_extents.z);
    }
    const float H_canopy = std::max(0.f, zmax - zmin);
    const float min_L = std::min(canopy_footprint_Lx_, canopy_footprint_Ly_);
    int N_ghost = (min_L > 0.f) ? int(std::ceil(H_canopy * tan_t / min_L)) + 1 : 1;
    if (N_ghost > 32) N_ghost = 32;   // safety cap; 32^2 = 1024 ghosts per envelope
    return N_ghost;
}

std::vector<SimpleCanopyModel::EnvSnapshot> SimpleCanopyModel::buildEnvelopeSnapshots(int N_ghost) const {
    // Under LateralBC::PERIODIC, each real envelope is duplicated at lateral offsets
    // (n·Lx, m·Ly, 0) for n, m ∈ [-N_ghost, +N_ghost]. All ghosts share their parent's
    // plantID so events from ghost copies aggregate into the parent crown.
    std::vector<EnvSnapshot> snap;
    if (lateral_bc_ == LateralBC::PERIODIC) {
        const int side = 2 * N_ghost + 1;
        snap.reserve(envelopes_.size() * size_t(side) * size_t(side));
        for (const auto &kv : envelopes_) {
            const CrownEnvelope &env = kv.second;
            for (int n = -N_ghost; n <= N_ghost; ++n) {
                for (int m = -N_ghost; m <= N_ghost; ++m) {
                    const vec3 ghost_center = env.center
                        + make_vec3(float(n) * canopy_footprint_Lx_,
                                    float(m) * canopy_footprint_Ly_, 0.f);
                    snap.push_back({env.plantID, env.shape, ghost_center,
                                    env.half_extents, env.rotation_phi});
                }
            }
        }
    } else {
        snap.reserve(envelopes_.size());
        for (const auto &kv : envelopes_) {
            const CrownEnvelope &env = kv.second;
            snap.push_back({env.plantID, env.shape, env.center, env.half_extents,
                            env.rotation_phi});
        }
    }
    return snap;
}

SimpleCanopyModel::SunOccluderGrid
SimpleCanopyModel::buildSunOccluderGrid(const vec3 &sun_unit_hat,
                                        const std::map<uint, float> &c_sun_by_plant) const {
    SunOccluderGrid grid;
    grid.sun_unit_hat = sun_unit_hat;
    buildSamplingBasis(sun_unit_hat, grid.u_basis, grid.v_basis);
    grid.snapshots = buildEnvelopeSnapshots(periodicGhostCount(sun_unit_hat));

    const size_t N_snap = grid.snapshots.size();
    grid.c_sun.resize(N_snap);
    if (N_snap == 0) {
        grid.cell_start.assign(1, 0u);
        return grid;
    }

    // Projected (u, v) bounding rectangle of each snapshot: the projection of its 8
    // OBB corners, which also bounds an inscribed ellipsoid.
    std::vector<float> su_min(N_snap), su_max(N_snap), sv_min(N_snap), sv_max(N_snap);
    float u_lo = std::numeric_limits<float>::infinity();
    float u_hi = -std::numeric_limits<float>::infinity();
    float v_lo = std::numeric_limits<float>::infinity();
    float v_hi = -std::numeric_limits<float>::infinity();
    double width_sum = 0.0;
    for (size_t i = 0; i < N_snap; ++i) {
        const EnvSnapshot &s = grid.snapshots[i];
        grid.c_sun[i] = c_sun_by_plant.at(s.plantID);
        const vec3 e1 = make_vec3(std::cos(s.rotation_phi), std::sin(s.rotation_phi), 0.f);
        const vec3 e2 = make_vec3(-std::sin(s.rotation_phi), std::cos(s.rotation_phi), 0.f);
        const vec3 e3 = make_vec3(0.f, 0.f, 1.f);
        su_min[i] = sv_min[i] = std::numeric_limits<float>::infinity();
        su_max[i] = sv_max[i] = -std::numeric_limits<float>::infinity();
        for (int sxi = -1; sxi <= 1; sxi += 2) {
            for (int syi = -1; syi <= 1; syi += 2) {
                for (int szi = -1; szi <= 1; szi += 2) {
                    const vec3 corner = s.center + float(sxi) * s.half_extents.x * e1
                                        + float(syi) * s.half_extents.y * e2
                                        + float(szi) * s.half_extents.z * e3;
                    const float pu = corner * grid.u_basis;
                    const float pv = corner * grid.v_basis;
                    su_min[i] = std::min(su_min[i], pu);
                    su_max[i] = std::max(su_max[i], pu);
                    sv_min[i] = std::min(sv_min[i], pv);
                    sv_max[i] = std::max(sv_max[i], pv);
                }
            }
        }
        u_lo = std::min(u_lo, su_min[i]);
        u_hi = std::max(u_hi, su_max[i]);
        v_lo = std::min(v_lo, sv_min[i]);
        v_hi = std::max(v_hi, sv_max[i]);
        width_sum += 0.5 * (double(su_max[i] - su_min[i]) + double(sv_max[i] - sv_min[i]));
    }

    // Cells about the size of a typical projected envelope, so each query tests only the
    // few envelopes that can cover its point. Capped at 1024 cells per side.
    constexpr int max_cells_per_side = 1024;
    float cell_size = std::max(float(width_sum / double(N_snap)), 1e-6f);
    cell_size = std::max(cell_size, (u_hi - u_lo) / float(max_cells_per_side));
    cell_size = std::max(cell_size, (v_hi - v_lo) / float(max_cells_per_side));
    grid.u_min = u_lo;
    grid.v_min = v_lo;
    grid.cell_size = cell_size;
    grid.N_u = std::max(1, int(std::ceil((u_hi - u_lo) / cell_size)));
    grid.N_v = std::max(1, int(std::ceil((v_hi - v_lo) / cell_size)));

    auto cell_range = [&](size_t i, int &iu0, int &iu1, int &iv0, int &iv1) {
        iu0 = std::clamp(int((su_min[i] - u_lo) / cell_size), 0, grid.N_u - 1);
        iu1 = std::clamp(int((su_max[i] - u_lo) / cell_size), 0, grid.N_u - 1);
        iv0 = std::clamp(int((sv_min[i] - v_lo) / cell_size), 0, grid.N_v - 1);
        iv1 = std::clamp(int((sv_max[i] - v_lo) / cell_size), 0, grid.N_v - 1);
    };

    // Two-pass bucket fill: count items per cell, prefix-sum, then place.
    const size_t N_cells = size_t(grid.N_u) * size_t(grid.N_v);
    std::vector<uint> counts(N_cells, 0u);
    for (size_t i = 0; i < N_snap; ++i) {
        int iu0, iu1, iv0, iv1;
        cell_range(i, iu0, iu1, iv0, iv1);
        for (int iv = iv0; iv <= iv1; ++iv) {
            for (int iu = iu0; iu <= iu1; ++iu) {
                ++counts[size_t(iv) * size_t(grid.N_u) + size_t(iu)];
            }
        }
    }
    grid.cell_start.assign(N_cells + 1, 0u);
    for (size_t k = 0; k < N_cells; ++k) {
        grid.cell_start[k + 1] = grid.cell_start[k] + counts[k];
    }
    grid.cell_items.resize(grid.cell_start[N_cells]);
    std::vector<uint> fill(grid.cell_start.begin(), grid.cell_start.end() - 1);
    for (size_t i = 0; i < N_snap; ++i) {
        int iu0, iu1, iv0, iv1;
        cell_range(i, iu0, iu1, iv0, iv1);
        for (int iv = iv0; iv <= iv1; ++iv) {
            for (int iu = iu0; iu <= iu1; ++iu) {
                grid.cell_items[fill[size_t(iv) * size_t(grid.N_u) + size_t(iu)]++] = uint(i);
            }
        }
    }
    return grid;
}

float SimpleCanopyModel::sunOpticalDepth(const SunOccluderGrid &grid, const vec3 &P) const {
    // Every point on the half-line P + t·sun_unit_hat projects to the same (u, v), so
    // only envelopes whose projection covers P's cell can lie on it.
    const float pu = P * grid.u_basis;
    const float pv = P * grid.v_basis;
    const int iu = int(std::floor((pu - grid.u_min) / grid.cell_size));
    const int iv = int(std::floor((pv - grid.v_min) / grid.cell_size));
    if (iu < 0 || iu >= grid.N_u || iv < 0 || iv >= grid.N_v) {
        return 0.f;
    }
    const size_t k = size_t(iv) * size_t(grid.N_u) + size_t(iu);

    float tau = 0.f;
    for (uint item = grid.cell_start[k]; item < grid.cell_start[k + 1]; ++item) {
        const uint i = grid.cell_items[item];
        const EnvSnapshot &s = grid.snapshots[i];
        // Both intersectors clamp t_min to 0, so [t_min, t_max] is the part of the
        // envelope ahead of P (P may lie inside it).
        float t_min = 0.f, t_max = 0.f;
        const bool hit = (s.shape == EnvelopeShape::RECT_PRISM)
            ? collision_.rayPrismIntersect(P, grid.sun_unit_hat, s.center, s.half_extents,
                                           s.rotation_phi, t_min, t_max)
            : collision_.rayEllipsoidIntersect(P, grid.sun_unit_hat, s.center, s.half_extents,
                                               s.rotation_phi, t_min, t_max);
        if (hit && t_max > t_min) {
            tau += grid.c_sun[i] * (t_max - t_min);
        }
    }
    return tau;
}

void SimpleCanopyModel::computePathLengthDistributions(const vec3 &sun_direction,
                                                       int N_rays, int N_bins) {
    if (envelopes_.empty()) {
        if (messages_enabled_) {
            std::cout << "WARNING (SimpleCanopyModel::computePathLengthDistributions): no fitted "
                         "envelopes; call fitCrownEnvelopes() first." << std::endl;
        }
        return;
    }
    if (N_rays < 1) {
        helios_runtime_error("ERROR (SimpleCanopyModel::computePathLengthDistributions): N_rays "
                             "must be >= 1.");
    }
    if (N_bins < 1) {
        helios_runtime_error("ERROR (SimpleCanopyModel::computePathLengthDistributions): N_bins "
                             "must be >= 1.");
    }

    const float sun_mag = sun_direction.magnitude();
    if (sun_mag < 1e-6f) {
        helios_runtime_error("ERROR (SimpleCanopyModel::computePathLengthDistributions): "
                             "sun_direction has zero magnitude.");
    }
    const vec3 s_hat = sun_direction / sun_mag;

    vec3 u_basis, v_basis;
    buildSamplingBasis(s_hat, u_basis, v_basis);

    std::vector<uint> plantIDs;
    plantIDs.reserve(envelopes_.size());
    for (const auto &kv : envelopes_) {
        plantIDs.push_back(kv.first);
    }

    std::vector<PathLengthData> outputs(plantIDs.size());

#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int idx = 0; idx < (int) plantIDs.size(); ++idx) {
        outputs[idx] = computePathLengthDataForCrown(plantIDs[idx], s_hat, u_basis, v_basis,
                                                    N_rays, N_bins);
    }

    // Replace all path-length data, so none is left for plants that no longer have envelopes.
    path_length_.clear();
    for (size_t i = 0; i < plantIDs.size(); ++i) {
        path_length_[plantIDs[i]] = std::move(outputs[i]);
    }

    if (messages_enabled_) {
        std::cout << "SimpleCanopyModel: computed path-length distributions for "
                  << plantIDs.size() << " crowns (N_rays=" << N_rays << ", N_bins="
                  << N_bins << ")." << std::endl;
    }
}

std::vector<float> SimpleCanopyModel::getPathLengthPDF(uint plantID) const {
    auto it = path_length_.find(envelopeKey(plantID));
    if (it == path_length_.end()) {
        helios_runtime_error("ERROR (SimpleCanopyModel::getPathLengthPDF): plant ID "
                             + std::to_string(plantID)
                             + " has no path-length data. Call computePathLengthDistributions() first.");
    }
    return it->second.pdf;
}

std::vector<float> SimpleCanopyModel::getPathLengthBinEdges(uint plantID) const {
    auto it = path_length_.find(envelopeKey(plantID));
    if (it == path_length_.end()) {
        helios_runtime_error("ERROR (SimpleCanopyModel::getPathLengthBinEdges): plant ID "
                             + std::to_string(plantID)
                             + " has no path-length data. Call computePathLengthDistributions() first.");
    }
    return it->second.bin_edges;
}

double SimpleCanopyModel::walkDiffuseRays(const CanopyRays &rays, const vec3 &source_unit, float weight,
                                          const std::vector<float> &c_per_crown,
                                          const std::unordered_map<uint, size_t> &id_index,
                                          const SunOccluderGrid *sun_occluders,
                                          std::vector<double> &Q_accum, std::vector<double> &Q_sunlit_accum,
                                          const std::vector<float> *ray_scale) const {
    const vec3 ray_dir = -1.f * source_unit;  // matches the launcher
    double intercepted_total = 0.0;

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<double> Q_local(Q_accum.size(), 0.0);
        std::vector<double> Q_sunlit_local(Q_accum.size(), 0.0);
        double intercepted_local_total = 0.0;

#ifdef _OPENMP
#pragma omp for nowait
#endif
        for (int ri = 0; ri < (int) rays.per_ray.size(); ++ri) {
            const std::vector<RayEvent> &events = rays.per_ray[ri];
            if (events.empty()) continue;
            const double ray_weight = (ray_scale != nullptr) ? double(weight) * double((*ray_scale)[ri]) : double(weight);
            if (ray_weight == 0.0) continue;

            const bool clip = !rays.terrain_t_start.empty();
            double tau_up = 0.0;
            for (RayEvent ev : events) {
                if (clip) {
                    // Only the part of the ray between the terrain surfaces carries radiation.
                    ev.t_in = std::max(ev.t_in, rays.terrain_t_start[ri]);
                    ev.t_out = std::min(ev.t_out, rays.terrain_t_end[ri]);
                    if (ev.t_out <= ev.t_in) continue;
                }
                const size_t idx = id_index.at(ev.plantID);
                const double c = c_per_crown[idx];
                const double dr = ev.t_out - ev.t_in;
                // Periodic images are credited to their parent crown (see RayEvent).
                const double intercepted = ray_weight * std::exp(-tau_up) * -std::expm1(-c * dr);
                Q_local[idx] += intercepted;
                intercepted_local_total += intercepted;
                if (sun_occluders == nullptr) {
                    // No direct beam: every leaf is treated as sunlit by convention.
                    Q_sunlit_local[idx] += intercepted;
                } else {
                    // Sunlit share of the chord's interception: 5-point composite Simpson's rule on
                    // ξ ∈ [0, dr] of c·exp(−c·ξ)·exp(−τ_sun(P(ξ))), with τ_sun ray-cast from each
                    // node along the sun direction through every crown.
                    const vec3 ray_origin = rays.ray_origin[ri];
                    constexpr int K_simpson = 5;
                    double k_vals[K_simpson];
                    for (int k_idx = 0; k_idx < K_simpson; ++k_idx) {
                        const double u = double(k_idx) / double(K_simpson - 1);
                        const vec3 P_k = ray_origin + float(ev.t_in + u * dr) * ray_dir;
                        k_vals[k_idx] = c * std::exp(-c * u * dr) * std::exp(-double(sunOpticalDepth(*sun_occluders, P_k))) * double(terrainSunlit(ev.plantID, P_k));
                    }
                    Q_sunlit_local[idx] += ray_weight * std::exp(-tau_up) * (dr / 12.0)
                                           * (k_vals[0] + 4.0 * k_vals[1] + 2.0 * k_vals[2] + 4.0 * k_vals[3] + k_vals[4]);
                }
                tau_up += c * dr;
            }
        }

#ifdef _OPENMP
#pragma omp critical
#endif
        {
            for (size_t k = 0; k < Q_accum.size(); ++k) {
                Q_accum[k] += Q_local[k];
                Q_sunlit_accum[k] += Q_sunlit_local[k];
            }
            intercepted_total += intercepted_local_total;
        }
    }
    return intercepted_total;
}

SimpleCanopyModel::OpticalCrownSet SimpleCanopyModel::buildOpticalCrownSet() const {
    OpticalCrownSet set;
    set.crowns.reserve(envelopes_.size());
    set.z_low = std::numeric_limits<float>::infinity();
    set.z_high = -std::numeric_limits<float>::infinity();
    for (const auto &kv : envelopes_) {
        const CrownEnvelope &env = kv.second;
        set.crowns.push_back({kv.first, env.shape, env.center, env.half_extents, env.rotation_phi, env.leaf_area_density});
        set.z_low = std::min(set.z_low, env.center.z - env.half_extents.z);
        set.z_high = std::max(set.z_high, env.center.z + env.half_extents.z);
    }
    return set;
}

double SimpleCanopyModel::pointOpticalDepth(const OpticalCrownSet &set, const vec3 &origin, const vec3 &direction, const float *G_per_crown, float t_limit) const {
    // Chord of the half-line through a crown, up to distance t_limit (where the path meets terrain).
    auto chord = [&](const OpticalCrown &crown, const vec3 &center) {
        float t_min = 0.f, t_max = 0.f;
        const bool hit = (crown.shape == EnvelopeShape::RECT_PRISM)
                             ? collision_.rayPrismIntersect(origin, direction, center, crown.half_extents, crown.rotation_phi, t_min, t_max)
                             : collision_.rayEllipsoidIntersect(origin, direction, center, crown.half_extents, crown.rotation_phi, t_min, t_max);
        return hit ? std::max(0.f, std::min(t_max, t_limit) - t_min) : 0.f;
    };
    const size_t N_crowns = set.crowns.size();

    double tau = 0.0;
    if (lateral_bc_ != LateralBC::PERIODIC) {
        for (size_t k = 0; k < N_crowns; ++k) {
            const OpticalCrown &crown = set.crowns[k];
            tau += double(G_per_crown[k]) * crown.leaf_area_density * chord(crown, crown.center);
        }
        return tau;
    }

    const float Lx = canopy_footprint_Lx_;
    const float Ly = canopy_footprint_Ly_;
    const vec2 cell_origin = make_vec2(canopy_footprint_center_.x - 0.5f * Lx, canopy_footprint_center_.y - 0.5f * Ly);
    constexpr double tau_negligible = 20.0;
    // Path length to the top or bottom of the canopy layer, capped at 64 cells horizontally.
    float t_end = 64.f * std::max(Lx, Ly);
    if (direction.z > 1e-6f) {
        t_end = std::min(t_end, (set.z_high - origin.z) / direction.z);
    } else if (direction.z < -1e-6f) {
        t_end = std::min(t_end, (set.z_low - origin.z) / direction.z);
    }
    t_end = std::max(t_end, 0.f);

    // 2D grid traversal (Amanatides and Woo 1987) of the cells under the path.
    const float gx = (origin.x - cell_origin.x) / Lx;
    const float gy = (origin.y - cell_origin.y) / Ly;
    int cell_x = int(std::floor(gx));
    int cell_y = int(std::floor(gy));
    const int step_x = (direction.x > 0.f) ? 1 : -1;
    const int step_y = (direction.y > 0.f) ? 1 : -1;
    const float inf = std::numeric_limits<float>::infinity();
    const float t_delta_x = (std::fabs(direction.x) > 1e-9f) ? Lx / std::fabs(direction.x) : inf;
    const float t_delta_y = (std::fabs(direction.y) > 1e-9f) ? Ly / std::fabs(direction.y) : inf;
    float t_next_x = (std::fabs(direction.x) > 1e-9f) ? ((step_x > 0 ? (float(cell_x) + 1.f - gx) : (gx - float(cell_x))) * t_delta_x) : inf;
    float t_next_y = (std::fabs(direction.y) > 1e-9f) ? ((step_y > 0 ? (float(cell_y) + 1.f - gy) : (gy - float(cell_y))) * t_delta_y) : inf;

    std::vector<std::pair<int, int>> tested;
    float t_cell = 0.f;
    while (true) {
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                const std::pair<int, int> cell{cell_x + dx, cell_y + dy};
                if (std::find(tested.begin(), tested.end(), cell) != tested.end()) continue;
                tested.push_back(cell);
                // Crowns belong to the central cell (0, 0); this cell holds their images.
                const vec3 offset = make_vec3(float(cell.first) * Lx, float(cell.second) * Ly, 0.f);
                for (size_t k = 0; k < N_crowns; ++k) {
                    const OpticalCrown &crown = set.crowns[k];
                    tau += double(G_per_crown[k]) * crown.leaf_area_density * chord(crown, crown.center + offset);
                }
            }
        }
        if (tau > tau_negligible || t_cell >= t_end) break;
        if (t_next_x < t_next_y) {
            t_cell = t_next_x;
            t_next_x += t_delta_x;
            cell_x += step_x;
        } else {
            t_cell = t_next_y;
            t_next_y += t_delta_y;
            cell_y += step_y;
        }
        if (t_cell >= t_end) break;
    }
    return tau;
}

std::map<uint, float> SimpleCanopyModel::computeRecollisionProbabilities() const {
    // Sample points per crown; each point is traced along one isotropic direction. The
    // standard error of p is below 0.005.
    constexpr int N_samples = 10000;
    // G is tabulated over the upper hemisphere (G(Ω) = G(−Ω)) for the sampled directions.
    constexpr int N_zenith = 9;
    constexpr int N_azimuth = 12;

    const OpticalCrownSet set = buildOpticalCrownSet();
    const size_t N_crowns = set.crowns.size();
    std::vector<std::array<float, N_zenith * N_azimuth>> G_table(N_crowns);
    for (size_t k = 0; k < N_crowns; ++k) {
        for (int iz = 0; iz < N_zenith; ++iz) {
            const float theta = (float(iz) + 0.5f) * float(0.5 * M_PI) / float(N_zenith);
            for (int ia = 0; ia < N_azimuth; ++ia) {
                const float phi = (float(ia) + 0.5f) * float(2.0 * M_PI) / float(N_azimuth);
                G_table[k][iz * N_azimuth + ia] = computeG(set.crowns[k].key, make_vec3(std::sin(theta) * std::cos(phi), std::sin(theta) * std::sin(phi), std::cos(theta)));
            }
        }
    }
    auto tabulatedGIndex = [&](const vec3 &direction) {
        const vec3 upper = (direction.z < 0.f) ? -1.f * direction : direction;
        const float theta = std::acos(std::min(1.f, std::max(0.f, upper.z)));
        float phi = std::atan2(upper.y, upper.x);
        if (phi < 0.f) phi += float(2.0 * M_PI);
        const int iz = std::min(N_zenith - 1, int(theta / (float(0.5 * M_PI) / float(N_zenith))));
        const int ia = std::min(N_azimuth - 1, int(phi / (float(2.0 * M_PI) / float(N_azimuth))));
        return iz * N_azimuth + ia;
    };

    std::map<uint, float> recollision;
    std::vector<double> p_values(N_crowns, 0.0);
    for (size_t k = 0; k < N_crowns; ++k) {
        const OpticalCrown &crown = set.crowns[k];
        std::mt19937 rng(24680u + crown.key);
        std::uniform_real_distribution<float> unit(-1.f, 1.f);
        const float cphi = std::cos(crown.rotation_phi);
        const float sphi = std::sin(crown.rotation_phi);
        std::vector<vec3> points(N_samples), directions(N_samples);
        for (int i = 0; i < N_samples; ++i) {
            // Uniform point in the envelope: rejection sampling of the unit ball for ellipsoids.
            vec3 local;
            do {
                local = make_vec3(unit(rng), unit(rng), unit(rng));
            } while (crown.shape == EnvelopeShape::ELLIPSOID && local * local > 1.f);
            const float lx = local.x * crown.half_extents.x;
            const float ly = local.y * crown.half_extents.y;
            points[i] = crown.center + make_vec3(cphi * lx - sphi * ly, sphi * lx + cphi * ly, local.z * crown.half_extents.z);
            // Isotropic direction.
            const float mu = unit(rng);
            const float azimuth = float(M_PI) * (unit(rng) + 1.f);
            const float sin_t = std::sqrt(std::max(0.f, 1.f - mu * mu));
            directions[i] = make_vec3(sin_t * std::cos(azimuth), sin_t * std::sin(azimuth), mu);
        }
        // Scattered radiation that reaches the terrain leaves the canopy.
        std::vector<float> t_limit(N_samples, std::numeric_limits<float>::infinity());
        if (!terrain_UUIDs_.empty()) {
            std::vector<int> unused;
            castTerrainRays(points, directions, t_limit, unused);
        }
        double sum = 0.0;
#ifdef _OPENMP
#pragma omp parallel reduction(+ : sum)
#endif
        {
            std::vector<float> G_direction(N_crowns);
#ifdef _OPENMP
#pragma omp for
#endif
            for (int i = 0; i < N_samples; ++i) {
                const int index = tabulatedGIndex(directions[i]);
                for (size_t c = 0; c < N_crowns; ++c) {
                    G_direction[c] = G_table[c][index];
                }
                sum += -std::expm1(-pointOpticalDepth(set, points[i], directions[i], G_direction.data(), t_limit[i]));
            }
        }
        p_values[k] = sum / double(N_samples);
    }
    for (size_t k = 0; k < N_crowns; ++k) {
        recollision[set.crowns[k].key] = float(p_values[k]);
    }
    return recollision;
}

void SimpleCanopyModel::walkGroundSource(float uniform_radiance, const std::vector<float> *terrain_radiance, const SunOccluderGrid *sun_occluders,
                                         const std::vector<uint> &plantIDs, const std::unordered_map<uint, size_t> &id_index,
                                         std::vector<double> &Q_accum, std::vector<double> &Q_sunlit_accum) const {
    const bool terrain = !terrain_UUIDs_.empty();
    // Flat ground is seen over the lower hemisphere. Uneven terrain can be above a crown as well as
    // below it (an uphill slope, the far side of a hollow), so its radiation is collected over the whole
    // sphere of directions, each ray carrying the radiance of the terrain primitive it leaves.
    const float d_theta = float(0.5 * M_PI) / float(diffuse_N_zenith_);
    const float d_phi = float(2.0 * M_PI) / float(diffuse_N_azimuth_);
    const int N_zenith = terrain ? 2 * diffuse_N_zenith_ : diffuse_N_zenith_;
    for (int it = 0; it < N_zenith; ++it) {
        const float theta = (float(it) + 0.5f) * d_theta;  // from the nadir
        const float sin_t = std::sin(theta);
        const float cos_t = std::cos(theta);
        for (int ip = 0; ip < diffuse_N_azimuth_; ++ip) {
            const float phi = (float(ip) + 0.5f) * d_phi;
            // Unit vector pointing towards the ground source.
            const vec3 source_unit = make_vec3(sin_t * std::cos(phi), sin_t * std::sin(phi), -cos_t);
            vec3 u_basis, v_basis;
            buildSamplingBasis(source_unit, u_basis, v_basis);
            const CanopyRays rays = computeCanopyWideRayEvents(source_unit, u_basis, v_basis, canopy_wide_diffuse_N_rays_, terrain);
            if (rays.N_rays_launched == 0) continue;
            const float w = rays.sampling_area / float(rays.N_rays_launched);

            std::vector<float> c_per_crown(plantIDs.size(), 0.f);
            for (size_t k = 0; k < plantIDs.size(); ++k) {
                c_per_crown[k] = computeG(plantIDs[k], source_unit) * envelopes_.at(plantIDs[k]).leaf_area_density;
            }
            if (terrain) {
                std::vector<float> ray_radiance(rays.per_ray.size(), 0.f);
                for (size_t r = 0; r < ray_radiance.size(); ++r) {
                    const int index = rays.terrain_index[r];
                    if (index >= 0) {
                        ray_radiance[r] = (terrain_radiance != nullptr) ? (*terrain_radiance)[index] : uniform_radiance;
                    }
                }
                walkDiffuseRays(rays, source_unit, w * sin_t * d_theta * d_phi, c_per_crown, id_index, sun_occluders, Q_accum, Q_sunlit_accum, &ray_radiance);
            } else {
                walkDiffuseRays(rays, source_unit, uniform_radiance * w * sin_t * d_theta * d_phi, c_per_crown, id_index, sun_occluders, Q_accum, Q_sunlit_accum);
            }
        }
    }
}

void SimpleCanopyModel::setBand(const std::string &label, float rho_leaf, float tau_leaf,
                                float rho_soil) {
    if (rho_leaf < 0.f || tau_leaf < 0.f || rho_soil < 0.f || rho_soil > 1.f
        || rho_leaf + tau_leaf > 1.f) {
        helios_runtime_error("ERROR (SimpleCanopyModel::setBand): rho_leaf and tau_leaf must be "
                             "in [0, 1] with rho_leaf + tau_leaf <= 1; rho_soil must be in [0, 1].");
    }
    SimpleCanopyBandProperties props;
    props.rho_leaf = rho_leaf;
    props.tau_leaf = tau_leaf;
    props.rho_soil = rho_soil;
    bands_[label] = props;
}

void SimpleCanopyModel::setGroundArea(float A_ground) {
    ground_area_override_ = A_ground;
}

void SimpleCanopyModel::setDiffuseQuadrature(int N_zenith, int N_azimuth) {
    if (N_zenith < 1 || N_azimuth < 1) {
        helios_runtime_error("ERROR (SimpleCanopyModel::setDiffuseQuadrature): N_zenith and "
                             "N_azimuth must be >= 1.");
    }
    diffuse_N_zenith_ = N_zenith;
    diffuse_N_azimuth_ = N_azimuth;
}

void SimpleCanopyModel::setDiffuseRays(int N_rays, int N_bins) {
    if (N_rays < 1 || N_bins < 1) {
        helios_runtime_error("ERROR (SimpleCanopyModel::setDiffuseRays): N_rays and N_bins must "
                             "be >= 1.");
    }
    diffuse_N_rays_ = N_rays;
    diffuse_N_bins_ = N_bins;
}

void SimpleCanopyModel::setSamplingMode(SamplingMode mode) {
    sampling_mode_ = mode;
}

SamplingMode SimpleCanopyModel::getSamplingMode() const {
    return sampling_mode_;
}

void SimpleCanopyModel::setCanopyWideRays(int N_rays_canopy) {
    if (N_rays_canopy < 1) {
        helios_runtime_error("ERROR (SimpleCanopyModel::setCanopyWideRays): N_rays_canopy must "
                             "be >= 1.");
    }
    canopy_wide_N_rays_ = N_rays_canopy;
}

void SimpleCanopyModel::setCanopyWideDiffuseRays(int N_rays_canopy_diffuse) {
    if (N_rays_canopy_diffuse < 1) {
        helios_runtime_error("ERROR (SimpleCanopyModel::setCanopyWideDiffuseRays): "
                             "N_rays_canopy_diffuse must be >= 1.");
    }
    canopy_wide_diffuse_N_rays_ = N_rays_canopy_diffuse;
}

void SimpleCanopyModel::setLateralBC(LateralBC bc) {
    fruit_view_table_.clear();
    lateral_bc_ = bc;
}

LateralBC SimpleCanopyModel::getLateralBC() const {
    return lateral_bc_;
}

void SimpleCanopyModel::setCanopyFootprint(float Lx, float Ly, vec2 center_xy) {
    fruit_view_table_.clear();
    if (Lx <= 0.f || Ly <= 0.f) {
        helios_runtime_error("ERROR (SimpleCanopyModel::setCanopyFootprint): Lx and Ly must be > 0.");
    }
    canopy_footprint_Lx_ = Lx;
    canopy_footprint_Ly_ = Ly;
    canopy_footprint_center_ = center_xy;
    canopy_footprint_set_ = true;
}

vec2 SimpleCanopyModel::getCanopyFootprint(float &Lx, float &Ly) const {
    Lx = canopy_footprint_Lx_;
    Ly = canopy_footprint_Ly_;
    return canopy_footprint_center_;
}

float SimpleCanopyModel::computeG(uint plantID, const vec3 &sun_dir_unit) const {
    auto it_env = envelopes_.find(plantID);
    if (it_env != envelopes_.end() && it_env->second.leaf_angle_distribution == LeafAngleDistribution::TABULATED) {
        return interpolateTabulatedG(it_env->second.tabulated_G, it_env->second.tabulated_G_N_azimuth, sun_dir_unit);
    }
    if (it_env != envelopes_.end() && it_env->second.leaf_angle_distribution != LeafAngleDistribution::FROM_LEAVES) {
        return interpolateG(distribution_G_.at(plantID), sun_dir_unit.z);
    }
    auto it_cache = leaf_cache_.find(plantID);
    if (it_cache == leaf_cache_.end() || it_cache->second.area_total <= 0.f) {
        helios_runtime_error("ERROR (SimpleCanopyModel::computeG): plant ID " + std::to_string(plantID)
                             + " has neither fitted leaves nor a leaf-angle distribution to take G from.");
    }
    const LeafCache &cache = it_cache->second;
    double Gw = 0.0;
    for (const auto &s : cache.samples) {
        const float dot_ns = s.normal.x * sun_dir_unit.x + s.normal.y * sun_dir_unit.y + s.normal.z * sun_dir_unit.z;
        Gw += double(s.area) * std::fabs(dot_ns);
    }
    return float(Gw / double(cache.area_total));
}

float SimpleCanopyModel::integratePathLengthFromData(const PathLengthData &pld, float c) {
    if (pld.pdf.empty() || pld.bin_edges.size() != pld.pdf.size() + 1) {
        return 0.f;
    }
    // P_l = Σ_b pdf[b] · [1 − exp(−c · r_center[b])] · bin_width[b]
    float sum = 0.f;
    for (size_t b = 0; b < pld.pdf.size(); ++b) {
        const float r_center = 0.5f * (pld.bin_edges[b] + pld.bin_edges[b + 1]);
        const float bin_width = pld.bin_edges[b + 1] - pld.bin_edges[b];
        const float x = c * r_center;
        // Use Taylor expansion when c·r is tiny to avoid 1 − ~1 cancellation.
        const float one_minus_exp = (x < 1e-3f)
                                        ? (x - 0.5f * x * x + (1.f / 6.f) * x * x * x)
                                        : (1.f - std::exp(-x));
        sum += pld.pdf[b] * one_minus_exp * bin_width;
    }
    return sum;
}

float SimpleCanopyModel::integratePathLength(uint plantID, float c) const {
    auto it = path_length_.find(plantID);
    if (it == path_length_.end()) {
        return 0.f;
    }
    return integratePathLengthFromData(it->second, c);
}

float SimpleCanopyModel::integrateFsunFromData(const PathLengthData &pld, float c) {
    if (pld.pdf.empty() || pld.bin_edges.size() != pld.pdf.size() + 1) {
        return 1.f;  // degenerate; treat all leaves as sunlit
    }
    if (c <= 0.f) {
        return 1.f;  // no leaves → every leaf is unshaded
    }
    // Leaf-area-weighted f_sun. See the sunlit fraction in doc/SimpleCanopyModel.dox (Section SCResults) for
    // the derivation. Per-chord sunlit fraction K(r) = (1−exp(−c·r))/(c·r); the
    // leaf-area-weighted mean is
    //   f_sun = E_{p_D}[c·r · K(r)] / E_{p_D}[c·r]
    //         = E_{p_D}[1 − exp(−c·r)] / E_{p_D}[c·r]
    //         = P_l / (c · <r>),
    // where <r> = E_{p_D}[r]. This corresponds literally to
    //   (sunlit leaf area in crown) / (total leaf area in crown)
    // for parallel rays through a uniform-LAD crown.
    //
    // Note: This is NOT Bailey 2025 AFM Eq. 8/10, which uses chord-probability
    // weighting (E_{p_D}[K(r)] directly). The two definitions agree for a
    // homogeneous canopy (single chord length) but differ by a few percent on
    // a sphere or ellipsoid.
    float num = 0.f;  // P_l
    float den = 0.f;  // c · <r>
    for (size_t b = 0; b < pld.pdf.size(); ++b) {
        const float r_center = 0.5f * (pld.bin_edges[b] + pld.bin_edges[b + 1]);
        const float bin_width = pld.bin_edges[b + 1] - pld.bin_edges[b];
        const float x = c * r_center;
        const float one_minus_exp = (x < 1e-3f)
                                        ? (x - 0.5f * x * x + (1.f / 6.f) * x * x * x)
                                        : (1.f - std::exp(-x));
        num += pld.pdf[b] * one_minus_exp * bin_width;
        den += pld.pdf[b] * (c * r_center) * bin_width;
    }
    if (den <= 1e-12f) {
        return 1.f;  // chord distribution has no mass at positive r → degenerate
    }
    return num / den;
}

float SimpleCanopyModel::integrateFdiffSunFromData(const PathLengthData &pld,
                                                    float c_sun, float kd_eff) {
    if (pld.pdf.empty() || pld.bin_edges.size() != pld.pdf.size() + 1) {
        return 1.f;
    }
    if (c_sun <= 0.f) {
        return 1.f;  // no leaves → no shaded leaves; all diffuse on the (empty) sunlit set
    }
    // F_diff_sun = E_r[ψ(kd_eff+c_sun, r)] / E_r[ψ(kd_eff, r)], with
    // ψ(z, L) = (1 − exp(−z·L)) / z, expectation over the chord-length PDF.
    // ψ is implemented via the 1−exp form with a Taylor expansion near zero
    // to avoid cancellation.
    const float z_num = kd_eff + c_sun;
    const float z_den = (kd_eff > 0.f) ? kd_eff : 0.f;
    auto psi = [](float z, float r) -> float {
        if (r <= 0.f) return 0.f;
        if (z <= 0.f) return r;  // limit: ψ(0, r) = r
        const float x = z * r;
        const float one_minus_exp = (x < 1e-3f)
                                        ? (x - 0.5f * x * x + (1.f / 6.f) * x * x * x)
                                        : (1.f - std::exp(-x));
        return one_minus_exp / z;
    };
    float num = 0.f;
    float den = 0.f;
    for (size_t b = 0; b < pld.pdf.size(); ++b) {
        const float r_center = 0.5f * (pld.bin_edges[b] + pld.bin_edges[b + 1]);
        const float bin_width = pld.bin_edges[b + 1] - pld.bin_edges[b];
        const float w = pld.pdf[b] * bin_width;
        num += w * psi(z_num, r_center);
        den += w * psi(z_den, r_center);
    }
    if (den <= 1e-12f) {
        return 1.f;
    }
    return num / den;
}

float SimpleCanopyModel::analyticGroundFootprint(const CrownEnvelope &env) {
    // Rotation is about world +z, so it doesn't change the horizontal-projection area.
    if (env.shape == EnvelopeShape::RECT_PRISM) {
        return 4.f * env.half_extents.x * env.half_extents.y;
    }
    // ELLIPSOID: horizontal cross-section is an ellipse with semi-axes (a_x, a_y).
    return float(M_PI) * env.half_extents.x * env.half_extents.y;
}

void SimpleCanopyModel::run(const std::string &bandlabel, const vec3 &sun_direction,
                            float Q0_direct, float Q0_diffuse) {
    if (envelopes_.empty()) {
        helios_runtime_error("ERROR (SimpleCanopyModel::run): no fitted crown envelopes. Call "
                             "fitCrownEnvelopes() (or setCrownEnvelope) first.");
    }
    auto band_it = bands_.find(bandlabel);
    if (band_it == bands_.end()) {
        helios_runtime_error("ERROR (SimpleCanopyModel::run): band '" + bandlabel
                             + "' is not registered. Call setBand() first.");
    }
    const SimpleCanopyBandProperties &band = band_it->second;

    const float sun_mag = sun_direction.magnitude();
    if (sun_mag < 1e-6f) {
        helios_runtime_error("ERROR (SimpleCanopyModel::run): sun_direction has zero magnitude.");
    }
    const vec3 s_hat = sun_direction / sun_mag;

    // cos(theta_s) using s_hat.z (theta_s measured from world +z). A sun at or below the horizon
    // gives no direct beam in either sampling mode.
    const float cos_theta_s = std::max(0.f, s_hat.z);
    // PER_CROWN_SILHOUETTE traces the direct beam from the path-length data of each envelope.
    const bool per_crown_beam = sampling_mode_ == SamplingMode::PER_CROWN_SILHOUETTE && Q0_direct > 0.f && cos_theta_s > 1e-6f;
    if (per_crown_beam) {
        for (const auto &kv : envelopes_) {
            auto it_pl = path_length_.find(kv.first);
            if (it_pl == path_length_.end()) {
                helios_runtime_error("ERROR (SimpleCanopyModel::run): plant ID " + std::to_string(kv.first)
                                     + " has no path-length data for its current envelope. Call "
                                       "computePathLengthDistributions(sun_direction, ...) after fitting, refitting or injecting envelopes.");
            }
            // Verify the cached path-length data was computed at the same sun direction.
            const vec3 &stored = it_pl->second.sun_direction;
            const float align = stored.x * s_hat.x + stored.y * s_hat.y + stored.z * s_hat.z;
            if (align < 0.9998f) {  // ~1.15° tolerance
                helios_runtime_error("ERROR (SimpleCanopyModel::run): the stored path-length data "
                                     "for plant ID " + std::to_string(kv.first)
                                     + " was computed for a different sun direction. Recompute "
                                       "path-length distributions at the current sun_direction.");
            }
        }
    }

    // LateralBC::PERIODIC requires a footprint to know what to tile. Fail fast
    // here rather than letting the launcher silently fall back to DISCARD.
    if (sampling_mode_ == SamplingMode::CANOPY_WIDE
        && lateral_bc_ == LateralBC::PERIODIC
        && !canopy_footprint_set_) {
        helios_runtime_error("ERROR (SimpleCanopyModel::run): LateralBC::PERIODIC was selected "
                             "but no canopy footprint has been set. Call setCanopyFootprint(Lx, Ly, "
                             "center_xy) before run().");
    }

    const bool scattering = band.rho_leaf > 0.f || band.tau_leaf > 0.f || band.rho_soil > 0.f;
    if (scattering && sampling_mode_ == SamplingMode::PER_CROWN_SILHOUETTE) {
        helios_runtime_error("ERROR (SimpleCanopyModel::run): band '" + bandlabel + "' has leaf or soil "
                             "scattering (rho_leaf, tau_leaf or rho_soil > 0), which is only implemented "
                             "for SamplingMode::CANOPY_WIDE. Call setSamplingMode(SamplingMode::CANOPY_WIDE), "
                             "or register the band with all three properties set to 0 for black leaves and soil.");
    }
    // Terrain blocks light and reflects it (see setTerrain); its rays are cast against a BVH of the
    // terrain primitives, rebuilt here so that geometry added since does not enter it.
    const bool terrain = !terrain_UUIDs_.empty();
    if (terrain) {
        if (sampling_mode_ != SamplingMode::CANOPY_WIDE) {
            helios_runtime_error("ERROR (SimpleCanopyModel::run): terrain is only supported in SamplingMode::CANOPY_WIDE.");
        }
        if (lateral_bc_ == LateralBC::PERIODIC) {
            helios_runtime_error("ERROR (SimpleCanopyModel::run): terrain is not supported with LateralBC::PERIODIC. Use "
                                 "LateralBC::DISCARD with a terrain that extends around the canopy.");
        }
        for (uint UUID : terrain_UUIDs_) {
            if (!context_ptr_->doesPrimitiveExist(UUID)) {
                helios_runtime_error("ERROR (SimpleCanopyModel::run): terrain primitive " + std::to_string(UUID)
                                     + " no longer exists. Call setTerrain() again.");
            }
        }
        collision_.buildBVH(terrain_UUIDs_);
    }

    // Ground area that receives the radiation reflected by the soil (flat ground, no terrain).
    float A_soil = 0.f;
    if (band.rho_soil > 0.f && !terrain) {
        if (lateral_bc_ == LateralBC::PERIODIC) {
            A_soil = canopy_footprint_Lx_ * canopy_footprint_Ly_;
        } else if (ground_area_override_ > 0.f) {
            A_soil = ground_area_override_;
        } else if (canopy_footprint_set_) {
            A_soil = canopy_footprint_Lx_ * canopy_footprint_Ly_;
        } else {
            helios_runtime_error("ERROR (SimpleCanopyModel::run): band '" + bandlabel + "' has rho_soil > 0, "
                                 "but with LateralBC::DISCARD the ground area that reflects radiation back "
                                 "into the canopy is unknown. Call setGroundArea() or setCanopyFootprint(), "
                                 "or set rho_soil to 0.");
        }
    }

    // Leaf scattering albedo and, with leaf scattering, each crown's recollision probability.
    const float omega = band.rho_leaf + band.tau_leaf;
    std::map<uint, float> recollision;
    if (omega > 0.f) {
        recollision = computeRecollisionProbabilities();
    }

    if (Q0_direct > 0.f && cos_theta_s <= 1e-6f && messages_enabled_) {
        std::cout << "WARNING (SimpleCanopyModel::run): sun is at or below the horizon; "
                     "direct-beam absorbed flux is zero." << std::endl;
    }
    // Which leaves are sunlit is a property of the sun's position, not of the band's direct flux:
    // in CANOPY_WIDE mode leaves are classified whenever the sun is above the horizon, so a band
    // without direct radiation (or longwave) is split between the same sunlit and shaded leaves.
    // In PER_CROWN_SILHOUETTE mode the classification needs the direct-beam path-length data.
    const bool sunlit_classified = (sampling_mode_ == SamplingMode::CANOPY_WIDE) ? (cos_theta_s > 1e-6f) : per_crown_beam;

    crown_results_.clear();
    canopy_wide_fsun_num_.clear();
    canopy_wide_fsun_den_.clear();
    canopy_wide_Q_diff_sunlit_.clear();
    canopy_wide_Q_soil_sunlit_.clear();
    last_band_label_ = bandlabel;

    // -------- Pre-populate per-crown bookkeeping (mode-independent) --------
    for (const auto &kv : envelopes_) {
        const uint plantID = kv.first;
        const CrownEnvelope &env = kv.second;

        CrownResult res;
        res.plantID = plantID;
        res.G = computeG(plantID, s_hat);
        res.ground_footprint = analyticGroundFootprint(env);
        res.LAI = (res.ground_footprint > 0.f && env.leaf_area_total > 0.f)
                      ? env.leaf_area_total / res.ground_footprint
                      : 0.f;
        crown_results_[plantID] = res;
    }

    // Power reaching the ground area and power intercepted by the crowns, for the soil pass.
    double incident_direct = 0.0, intercepted_direct = 0.0;
    double incident_diffuse = 0.0, intercepted_diffuse = 0.0;

    // -------- Direct beam dispatch --------
    if (per_crown_beam) {
        // Per-crown silhouette histogram. Each crown is treated as isolated;
        // upstream attenuation by other crowns is ignored.
        for (auto &kv : crown_results_) {
            const uint plantID = kv.first;
            CrownResult &res = kv.second;
            const CrownEnvelope &env = envelopes_.at(plantID);

            auto pl_it = path_length_.find(plantID);
            if (pl_it == path_length_.end()) continue;
            const float c = res.G * env.leaf_area_density;
            res.P_l = integratePathLengthFromData(pl_it->second, c);
            res.silhouette_area = pl_it->second.silhouette_area;
            // Q0_direct is the perpendicular-to-sun flux above the canopy, so the
            // power intercepted by the crown's projected silhouette is just
            // Q0_direct * S(θ_s); no cos(θ_s) factor (intercepted power on the
            // silhouette is already perpendicular flux × silhouette area).
            res.Q_abs_direct = Q0_direct * res.silhouette_area * res.P_l;
        }
    } else if (sunlit_classified && sampling_mode_ == SamplingMode::CANOPY_WIDE) {
        // Phase 5c: canopy-wide launcher with per-ray upstream Beer-Lambert attenuation.
        //   τ_j = Σ_{i<j} G_{Cᵢ} · a_{Cᵢ} · Δrᵢ            (upstream optical depth)
        //   dQ_{Cⱼ,ray} = Q0_perp · w · exp(−τ_j) · (1 − exp(−c_{Cⱼ}·Δrⱼ))
        // where Q0_perp = Q0_direct is the perpendicular-to-sun flux above the
        // canopy and w = sampling_area / N_rays is the perpendicular-projected
        // area per ray (no cos(θ_s) here — w already captures the projected area).
        // Per-crown absorbed flux is the sum of dQ_{Cⱼ,ray} over all rays through Cⱼ.
        vec3 u_basis, v_basis;
        buildSamplingBasis(s_hat, u_basis, v_basis);
        const CanopyRays rays = computeCanopyWideRayEvents(s_hat, u_basis, v_basis,
                                                            canopy_wide_N_rays_);

        if (rays.N_rays_launched > 0) {
            const float w = rays.sampling_area / float(rays.N_rays_launched);

            // Build dense plantID → index and per-crown c = G·a tables for the hot loop.
            // Using unordered_map for the plantID → index lookup keeps inner-loop cost ~O(1).
            std::vector<uint> plantIDs;
            plantIDs.reserve(crown_results_.size());
            for (const auto &rkv : crown_results_) plantIDs.push_back(rkv.first);
            std::unordered_map<uint, size_t> id_index;
            id_index.reserve(plantIDs.size() * 2);
            std::vector<float> c_per_crown(plantIDs.size(), 0.f);
            for (size_t k = 0; k < plantIDs.size(); ++k) {
                id_index.emplace(plantIDs[k], k);
                const CrownEnvelope &env = envelopes_.at(plantIDs[k]);
                c_per_crown[k] = crown_results_.at(plantIDs[k]).G * env.leaf_area_density;
            }

            // Per crown, in units of the beam power per ray Q0·w: the unscattered beam
            // intercepted (absorption follows from it in the finalization below).
            std::vector<double> intercepted_accum(plantIDs.size(), 0.0);
            std::vector<long long> hits_accum(plantIDs.size(), 0);
            // For leaf-area-weighted f_sun in canopy-wide mode we need
            //   f_sun_C = (Σ exp(-τ_up) · (1 − exp(-c·Δr)))  /  (Σ c·Δr)
            // accumulated over rays through C. The numerator is the unscattered beam
            // intercepted by C; the denominator `cdr_sum_C = Σ c·Δr` is accumulated here.
            std::vector<double> cdr_sum_accum(plantIDs.size(), 0.0);

#ifdef _OPENMP
#pragma omp parallel
#endif
            {
                std::vector<double> intercepted_local(plantIDs.size(), 0.0);
                std::vector<long long> hits_local(plantIDs.size(), 0);
                std::vector<double> cdr_local(plantIDs.size(), 0.0);

#ifdef _OPENMP
#pragma omp for nowait
#endif
                for (int ri = 0; ri < (int) rays.per_ray.size(); ++ri) {
                    const std::vector<RayEvent> &events = rays.per_ray[ri];
                    if (events.empty()) continue;

                    const bool clip = !rays.terrain_t_start.empty();
                    double tau_up = 0.0;
                    for (const RayEvent &ev : events) {
                        const size_t idx = id_index.at(ev.plantID);
                        const double c = c_per_crown[idx];
                        // The crown's leaf area along the ray counts towards f_sun whether or not
                        // the terrain shades it; only the part the beam reaches intercepts.
                        const double cdr = c * double(ev.t_out - ev.t_in);
                        const double reached = clip ? std::max(0.0, double(std::min(ev.t_out, rays.terrain_t_end[ri])) - double(std::max(ev.t_in, rays.terrain_t_start[ri])))
                                                    : double(ev.t_out - ev.t_in);
                        // Periodic images are credited to their parent crown (see RayEvent).
                        intercepted_local[idx] += std::exp(-tau_up) * -std::expm1(-c * reached);
                        hits_local[idx] += 1;
                        cdr_local[idx] += cdr;
                        tau_up += c * reached;
                    }
                }

#ifdef _OPENMP
#pragma omp critical
#endif
                {
                    for (size_t k = 0; k < plantIDs.size(); ++k) {
                        intercepted_accum[k] += intercepted_local[k];
                        hits_accum[k] += hits_local[k];
                        cdr_sum_accum[k] += cdr_local[k];
                    }
                }
            }

            const double beam_per_ray = double(Q0_direct) * double(w);
            incident_direct = beam_per_ray * double(rays.N_rays_launched);

            // Write back per-crown results. Q_abs_direct holds the intercepted beam until the
            // finalization below. silhouette_area_C = w · hits_C; P_l is back-derived for
            // diagnostic continuity with the Phase 3 idiom Q_intercepted = Q0·S·P_l.
            // canopy_wide_fsun_num / canopy_wide_fsun_den gives the leaf-area-weighted sunlit
            // fraction below.
            for (size_t k = 0; k < plantIDs.size(); ++k) {
                const uint pid = plantIDs[k];
                CrownResult &res = crown_results_[pid];
                res.silhouette_area = w * float(hits_accum[k]);
                res.Q_abs_direct = float(beam_per_ray * intercepted_accum[k]);
                intercepted_direct += beam_per_ray * intercepted_accum[k];
                // Stash f_sun bookkeeping in canopy_wide_fsun_* (cleared each run).
                canopy_wide_fsun_num_[pid] = intercepted_accum[k];
                canopy_wide_fsun_den_[pid] = cdr_sum_accum[k];
                res.P_l = (res.silhouette_area > 1e-12f) ? float(double(w) * intercepted_accum[k] / double(res.silhouette_area)) : 0.f;
            }
        }
    }

    // CANOPY_WIDE with a direct beam splits each crown's absorbed diffuse and soil-reflected
    // radiation between its sunlit and shaded leaves. Whether a leaf is sunlit depends on the
    // sun-direction path through every crown (and periodic image), not only its own, so bin all
    // envelopes along the sun direction once for the hemisphere loops.
    SunOccluderGrid sun_occluders;
    if (sampling_mode_ == SamplingMode::CANOPY_WIDE && sunlit_classified && (Q0_diffuse > 0.f || band.rho_soil > 0.f)) {
        std::map<uint, float> c_sun_by_plant;
        for (const auto &kv : envelopes_) {
            c_sun_by_plant[kv.first] = computeG(kv.first, s_hat) * kv.second.leaf_area_density;
        }
        sun_occluders = buildSunOccluderGrid(s_hat, c_sun_by_plant);
    }
    const SunOccluderGrid *sun_occluders_ptr = (sampling_mode_ == SamplingMode::CANOPY_WIDE && sunlit_classified) ? &sun_occluders : nullptr;
    // Terrain shadow of the sun around each crown, for the same sunlit probabilities.
    if (terrain && sunlit_classified) {
        buildTerrainSunGrids(s_hat);
    } else {
        terrain_sun_grid_.clear();
    }

    // -------- Diffuse hemisphere integration (isotropic sky, L_d = Q0_diffuse / π) --------
    if (Q0_diffuse > 0.f) {
        std::vector<uint> plantIDs;
        plantIDs.reserve(envelopes_.size());
        for (const auto &kv : envelopes_) plantIDs.push_back(kv.first);

        // Dense plantID → index for the CANOPY_WIDE branch's hot loop.
        std::unordered_map<uint, size_t> id_index_diffuse;
        if (sampling_mode_ == SamplingMode::CANOPY_WIDE) {
            id_index_diffuse.reserve(plantIDs.size() * 2);
            for (size_t k = 0; k < plantIDs.size(); ++k) {
                id_index_diffuse.emplace(plantIDs[k], k);
            }
        }

        const float d_theta = float(0.5 * M_PI) / float(diffuse_N_zenith_);
        const float d_phi = float(2.0 * M_PI) / float(diffuse_N_azimuth_);
        const float inv_pi = 1.f / float(M_PI);

        for (int it = 0; it < diffuse_N_zenith_; ++it) {
            const float theta = (float(it) + 0.5f) * d_theta;
            const float sin_t = std::sin(theta);
            const float cos_t = std::cos(theta);

            for (int ip = 0; ip < diffuse_N_azimuth_; ++ip) {
                const float phi = (float(ip) + 0.5f) * d_phi;
                const vec3 sky_unit = make_vec3(sin_t * std::cos(phi),
                                                sin_t * std::sin(phi),
                                                cos_t);
                vec3 u_basis, v_basis;
                buildSamplingBasis(sky_unit, u_basis, v_basis);

                std::vector<float> dQ_diffuse(plantIDs.size(), 0.f);

                if (sampling_mode_ == SamplingMode::PER_CROWN_SILHOUETTE) {
                    // Per sky direction: compute path-length data for every crown in parallel.
#ifdef _OPENMP
#pragma omp parallel for
#endif
                    for (int idx = 0; idx < (int) plantIDs.size(); ++idx) {
                        const uint pid = plantIDs[idx];
                        const CrownEnvelope &env = envelopes_.at(pid);
                        const PathLengthData pld =
                            computePathLengthDataForCrown(pid, sky_unit, u_basis, v_basis,
                                                          diffuse_N_rays_, diffuse_N_bins_);
                        const float G_sky = computeG(pid, sky_unit);
                        const float c_sky = G_sky * env.leaf_area_density;
                        const float P_l_sky = integratePathLengthFromData(pld, c_sky);
                        // Hemisphere integrand contribution:
                        //   dQ = (Q0_diffuse / π) · S(sky) · P_l(sky) · sin(θ) · Δθ · Δφ
                        dQ_diffuse[idx] = (Q0_diffuse * inv_pi) * pld.silhouette_area
                                          * P_l_sky * sin_t * d_theta * d_phi;
                    }
                } else {
                    // CANOPY_WIDE diffuse (Phase 5d): single canopy-wide launch per sky
                    // direction, walking per-ray events with upstream attenuation (see
                    // walkDiffuseRays). The unscattered radiation intercepted is
                    //   dQ_{Cⱼ,ray} = (Q0_diffuse/π) · w · sin(θ)·Δθ·Δφ
                    //                 · exp(−τ_up) · (1 − exp(−G_{Cⱼ}·a_{Cⱼ}·Δrⱼ)).
                    // The sunlit share of each chord's absorption weights points on the chord
                    // by their sun-direction optical depth (see sunOpticalDepth).
                    const CanopyRays rays = computeCanopyWideRayEvents(
                        sky_unit, u_basis, v_basis, canopy_wide_diffuse_N_rays_);
                    if (rays.N_rays_launched > 0) {
                        const float w = rays.sampling_area / float(rays.N_rays_launched);
                        const float weight = (Q0_diffuse * inv_pi) * w * sin_t * d_theta * d_phi;

                        // Cache c = G·a per crown at this sky direction.
                        std::vector<float> c_per_crown(plantIDs.size(), 0.f);
                        for (size_t k = 0; k < plantIDs.size(); ++k) {
                            const uint pid_k = plantIDs[k];
                            c_per_crown[k] = computeG(pid_k, sky_unit) * envelopes_.at(pid_k).leaf_area_density;
                        }

                        std::vector<double> Q_accum(plantIDs.size(), 0.0);
                        std::vector<double> Q_sunlit_accum(plantIDs.size(), 0.0);
                        intercepted_diffuse += walkDiffuseRays(rays, sky_unit, weight, c_per_crown, id_index_diffuse,
                                                               sun_occluders_ptr, Q_accum, Q_sunlit_accum);
                        incident_diffuse += double(weight) * double(rays.N_rays_launched);

                        for (size_t k = 0; k < plantIDs.size(); ++k) {
                            dQ_diffuse[k] = float(Q_accum[k]);
                            canopy_wide_Q_diff_sunlit_[plantIDs[k]] += Q_sunlit_accum[k];
                        }
                    }
                }

                for (size_t idx = 0; idx < plantIDs.size(); ++idx) {
                    crown_results_[plantIDs[idx]].Q_abs_diffuse += dQ_diffuse[idx];
                }
            }
        }
    }

    // -------- Soil reflection (one bounce, CANOPY_WIDE) --------
    // Radiation reaching the ground is reflected with rho_soil as an isotropic upward source of
    // radiance rho_soil·E_ground/π, taken as uniform over the ground area, and traced back up
    // through the crowns over the lower hemisphere with the sky quadrature. Radiation that the
    // canopy reflects back down from this pass, and further soil bounces, are neglected.
    // Of the scattered radiation that escapes the crowns, half goes down to the ground.
    // Radiance of the flat ground, or of each terrain primitive, for the fruit probes.
    float fruit_ground_radiance = 0.f;
    std::vector<float> fruit_terrain_radiance;
    double escaped_down = 0.0;
    if (band.rho_soil > 0.f) {
        for (const auto &kv : crown_results_) {
            const auto it_p = recollision.find(kv.first);
            const double p = (it_p != recollision.end()) ? it_p->second : 0.0;
            const double intercepted = double(kv.second.Q_abs_direct) + double(kv.second.Q_abs_diffuse);
            escaped_down += 0.5 * intercepted * omega * (1.0 - p) / (1.0 - p * omega);
        }
    }
    if (band.rho_soil > 0.f && (Q0_direct > 0.f || Q0_diffuse > 0.f) && !terrain) {
        // Under PERIODIC the rays tile the footprint exactly, so the incident power is summed
        // over the same rays as the intercepted power. Otherwise the rays sample only the crowns
        // and the rest of the ground area is fully lit.
        const double incident = (lateral_bc_ == LateralBC::PERIODIC)
                                    ? incident_direct + incident_diffuse
                                    : (double(Q0_direct) * cos_theta_s + double(Q0_diffuse)) * double(A_soil);
        const double ground_power = incident - intercepted_direct - intercepted_diffuse + escaped_down;
        if (ground_power < 0.0) {
            helios_runtime_error("ERROR (SimpleCanopyModel::run): the crowns remove more radiation than falls on "
                                 "the ground area of " + std::to_string(A_soil) + " m^2 used for soil reflection. "
                                 "Set a ground area (setGroundArea) that contains the canopy and its shadow.");
        }
        const float upward_radiance = band.rho_soil * float(ground_power / double(A_soil)) / float(M_PI);
        fruit_ground_radiance = upward_radiance;

        std::vector<uint> plantIDs;
        plantIDs.reserve(envelopes_.size());
        std::unordered_map<uint, size_t> id_index;
        id_index.reserve(envelopes_.size() * 2);
        for (const auto &kv : envelopes_) {
            id_index.emplace(kv.first, plantIDs.size());
            plantIDs.push_back(kv.first);
        }
        std::vector<double> Q_soil_accum(plantIDs.size(), 0.0);
        std::vector<double> Q_soil_sunlit_accum(plantIDs.size(), 0.0);
        walkGroundSource(upward_radiance, nullptr, sun_occluders_ptr, plantIDs, id_index, Q_soil_accum, Q_soil_sunlit_accum);
        for (size_t k = 0; k < plantIDs.size(); ++k) {
            crown_results_[plantIDs[k]].Q_abs_soil = float(Q_soil_accum[k]);
            canopy_wide_Q_soil_sunlit_[plantIDs[k]] = Q_soil_sunlit_accum[k];
        }
    } else if (band.rho_soil > 0.f && (Q0_direct > 0.f || Q0_diffuse > 0.f) && terrain) {
        // Terrain: the irradiance of each terrain primitive is the direct beam and sky radiation that
        // reach its center past the terrain and the crowns (unscattered), plus a share of the scattered
        // radiation escaping down from the crowns, given in proportion to the radiation the crowns took
        // from the primitive. Each primitive reflects rho_soil of it as a Lambertian surface, of radiance
        // rho_soil·E/π, and the reflected radiation is traced through the crowns over the whole
        // sphere of directions, each ray carrying the radiance of the terrain primitive it leaves.
        std::vector<uint> plantIDs;
        plantIDs.reserve(envelopes_.size());
        std::unordered_map<uint, size_t> id_index;
        id_index.reserve(envelopes_.size() * 2);
        for (const auto &kv : envelopes_) {
            id_index.emplace(kv.first, plantIDs.size());
            plantIDs.push_back(kv.first);
        }

        const size_t N_terrain = terrain_UUIDs_.size();
        std::vector<vec3> centers(N_terrain), normals(N_terrain);
        for (size_t i = 0; i < N_terrain; ++i) {
            const std::vector<vec3> vertices = context_ptr_->getPrimitiveVertices(terrain_UUIDs_[i]);
            vec3 center = make_vec3(0.f, 0.f, 0.f);
            for (const vec3 &vertex : vertices) {
                center = center + vertex;
            }
            vec3 normal = context_ptr_->getPrimitiveNormal(terrain_UUIDs_[i]);
            if (normal.z < 0.f) {
                normal = -1.f * normal;
            }
            normals[i] = normal;
            centers[i] = center / float(vertices.size()) + 1e-3f * normal;
        }

        // Optical depth through the crowns from a point along a direction (no periodic images).
        auto crownDepth = [&](const vec3 &origin, const vec3 &direction, const std::vector<float> &c_per_crown) {
            double depth = 0.0;
            for (size_t k = 0; k < plantIDs.size(); ++k) {
                const CrownEnvelope &env = envelopes_.at(plantIDs[k]);
                float t_min = 0.f, t_max = 0.f;
                const bool hit = (env.shape == EnvelopeShape::RECT_PRISM)
                                     ? collision_.rayPrismIntersect(origin, direction, env.center, env.half_extents, env.rotation_phi, t_min, t_max)
                                     : collision_.rayEllipsoidIntersect(origin, direction, env.center, env.half_extents, env.rotation_phi, t_min, t_max);
                if (hit && t_max > t_min) {
                    depth += double(c_per_crown[k]) * double(t_max - t_min);
                }
            }
            return depth;
        };

        std::vector<double> irradiance(N_terrain, 0.0), irradiance_open(N_terrain, 0.0);
        auto addSource = [&](const vec3 &toward_source, double radiance_weight) {
            std::vector<float> distance;
            std::vector<int> unused;
            castTerrainRays(centers, std::vector<vec3>(N_terrain, toward_source), distance, unused);
            std::vector<float> c_per_crown(plantIDs.size());
            for (size_t k = 0; k < plantIDs.size(); ++k) {
                c_per_crown[k] = computeG(plantIDs[k], toward_source) * envelopes_.at(plantIDs[k]).leaf_area_density;
            }
#ifdef _OPENMP
#pragma omp parallel for
#endif
            for (int i = 0; i < int(N_terrain); ++i) {
                const double cosine = normals[i] * toward_source;
                if (cosine <= 0.0 || std::isfinite(distance[i])) continue;
                const double open = radiance_weight * cosine;
                irradiance_open[i] += open;
                irradiance[i] += open * std::exp(-crownDepth(centers[i], toward_source, c_per_crown));
            }
        };
        if (Q0_direct > 0.f && cos_theta_s > 1e-6f) {
            addSource(s_hat, Q0_direct);
        }
        if (Q0_diffuse > 0.f) {
            const float d_theta = float(0.5 * M_PI) / float(diffuse_N_zenith_);
            const float d_phi = float(2.0 * M_PI) / float(diffuse_N_azimuth_);
            for (int it = 0; it < diffuse_N_zenith_; ++it) {
                const float theta = (float(it) + 0.5f) * d_theta;
                for (int ip = 0; ip < diffuse_N_azimuth_; ++ip) {
                    const float phi = (float(ip) + 0.5f) * d_phi;
                    const vec3 sky_unit = make_vec3(std::sin(theta) * std::cos(phi), std::sin(theta) * std::sin(phi), std::cos(theta));
                    addSource(sky_unit, Q0_diffuse / M_PI * std::sin(theta) * d_theta * d_phi);
                }
            }
        }
        double crown_shadow = 0.0;
        for (size_t i = 0; i < N_terrain; ++i) {
            crown_shadow += (irradiance_open[i] - irradiance[i]) * context_ptr_->getPrimitiveArea(terrain_UUIDs_[i]);
        }
        std::vector<float> upward_radiance(N_terrain);
        for (size_t i = 0; i < N_terrain; ++i) {
            const double escaped = (crown_shadow > 0.0) ? escaped_down * (irradiance_open[i] - irradiance[i]) / crown_shadow : 0.0;
            upward_radiance[i] = band.rho_soil * float((irradiance[i] + escaped) / M_PI);
        }

        std::vector<double> Q_soil_accum(plantIDs.size(), 0.0);
        std::vector<double> Q_soil_sunlit_accum(plantIDs.size(), 0.0);
        walkGroundSource(0.f, &upward_radiance, sun_occluders_ptr, plantIDs, id_index, Q_soil_accum, Q_soil_sunlit_accum);
        fruit_terrain_radiance = upward_radiance;
        for (size_t k = 0; k < plantIDs.size(); ++k) {
            crown_results_[plantIDs[k]].Q_abs_soil = float(Q_soil_accum[k]);
            canopy_wide_Q_soil_sunlit_[plantIDs[k]] = Q_soil_sunlit_accum[k];
        }
    }

    // -------- Ground view for longwave (runLongwave) --------
    ground_view_.clear();
    ground_view_sunlit_.clear();
    if (ground_view_requested_) {
        std::vector<uint> plantIDs;
        std::unordered_map<uint, size_t> id_index;
        for (const auto &kv : envelopes_) {
            id_index.emplace(kv.first, plantIDs.size());
            plantIDs.push_back(kv.first);
        }
        std::vector<double> view(plantIDs.size(), 0.0), view_sunlit(plantIDs.size(), 0.0);
        // A Lambertian ground of unit exitance has radiance 1/π.
        walkGroundSource(float(1.0 / M_PI), nullptr, sun_occluders_ptr, plantIDs, id_index, view, view_sunlit);
        for (size_t k = 0; k < plantIDs.size(); ++k) {
            ground_view_[plantIDs[k]] = view[k];
            ground_view_sunlit_[plantIDs[k]] = view_sunlit[k];
        }
    }

    // -------- Sunlit/shaded fraction and per-leaf-area fluxes (Phase 4 / 5f) --------
    // Both modes use the leaf-area-weighted definition of f_sun. See
    // the sunlit fraction in doc/SimpleCanopyModel.dox (Section SCResults) for derivation.
    //   PER_CROWN_SILHOUETTE: f_sun = P_l / (c · <r>) via integrateFsunFromData on the
    //                         stored path-length PDF for plant `pid`.
    //   CANOPY_WIDE        : f_sun = canopy_wide_fsun_num_[pid] / canopy_wide_fsun_den_[pid],
    //                         populated during the direct-beam ray walk. The numerator is
    //                         Σ exp(-τ_up) · (1 - exp(-c·Δr)); the denominator is Σ c·Δr,
    //                         both accumulated over rays through crown `pid`.
    // When leaves are not classified (sun below the horizon, or no direct beam in
    // PER_CROWN_SILHOUETTE mode), f_sun = 1 by convention.
    for (auto &kv : crown_results_) {
        const uint pid = kv.first;
        CrownResult &res = kv.second;
        const CrownEnvelope &env = envelopes_.at(pid);

        if (per_crown_beam) {
            auto pl_it = path_length_.find(pid);
            if (pl_it != path_length_.end()) {
                const float c = res.G * env.leaf_area_density;
                res.f_sun = integrateFsunFromData(pl_it->second, c);
            } else {
                res.f_sun = 1.f;
            }
        } else if (sunlit_classified && sampling_mode_ == SamplingMode::CANOPY_WIDE) {
            auto num_it = canopy_wide_fsun_num_.find(pid);
            auto den_it = canopy_wide_fsun_den_.find(pid);
            if (num_it != canopy_wide_fsun_num_.end()
                && den_it != canopy_wide_fsun_den_.end()
                && den_it->second > 1e-12) {
                res.f_sun = float(num_it->second / den_it->second);
            } else {
                res.f_sun = 1.f;
            }
        } else {
            res.f_sun = 1.f;
        }
        res.f_sun = std::min(1.f, std::max(0.f, res.f_sun));
        res.f_shade = 1.f - res.f_sun;
    }

    // -------- Finalize per-crown totals + canopy aggregate --------
    // Per-unit-leaf-area sunlit / shaded fluxes mirror the two-big-leaf
    // partition of de Pury & Farquhar 1997, adapted to a finite crown:
    //   - All direct beam is attributed to the sunlit population, of area
    //     (f_sun · A_leaf).
    //   - The crown's absorbed diffuse Q_abs_diffuse is split between
    //     sunlit and shaded populations by the fraction F_diff_sun, which
    //     is integrated over the sun-direction chord-length distribution:
    //       F_diff_sun = E_r[ψ(kd_eff + c_sun, r)] / E_r[ψ(kd_eff, r)]
    //     with kd_eff ≈ G_zenith · a (exact for spherical LAD) and
    //     c_sun = G(sun) · a. See integrateFdiffSunFromData for details.
    //
    // For CANOPY_WIDE mode, the sun-direction chord-length PDF is
    // computed on demand here (path_length_ is not pre-populated in that
    // mode). PER_CROWN_SILHOUETTE mode uses the user-supplied PDF.
    for (auto &kv : crown_results_) {
        const uint pid = kv.first;
        CrownResult &res = kv.second;
        // Until here Q_abs_direct, Q_abs_diffuse and Q_abs_soil hold the unscattered radiation
        // that the crown intercepts. Its leaves absorb (1 − ω) of it at the first collision and,
        // over all collisions, (1 − ω)/(1 − p·ω) (spectral invariants).
        const auto it_p = recollision.find(pid);
        res.recollision_probability = (it_p != recollision.end()) ? it_p->second : 0.f;
        const float first_collision = 1.f - omega;
        const float all_collisions = first_collision / (1.f - res.recollision_probability * omega);
        const float intercepted_direct_C = res.Q_abs_direct;
        const float intercepted_diffuse_C = res.Q_abs_diffuse;
        const float intercepted_soil_C = res.Q_abs_soil;
        res.Q_abs_direct = all_collisions * intercepted_direct_C;
        res.Q_abs_diffuse = all_collisions * intercepted_diffuse_C;
        res.Q_abs_soil = all_collisions * intercepted_soil_C;

        res.Q_abs_crown = res.Q_abs_direct + res.Q_abs_diffuse + res.Q_abs_soil;
        res.Q_intercepted = (res.silhouette_area > 0.f)
                                ? res.Q_abs_crown / res.silhouette_area
                                : 0.f;

        const CrownEnvelope &env = envelopes_.at(pid);
        if (env.leaf_area_total <= 0.f) {
            res.Q_abs_sunlit = 0.f;
            res.Q_abs_shaded = 0.f;
            continue;
        }

        const float sunlit_leaf_area = res.f_sun * env.leaf_area_total;
        const float shaded_leaf_area = (1.f - res.f_sun) * env.leaf_area_total;

        // Decide how much of the intercepted diffuse falls on sunlit leaves.
        //   - CANOPY_WIDE: use the per-direction sunlit-intercepted-diffuse
        //     accumulator (canopy_wide_Q_diff_sunlit_), which integrates the
        //     within-chord sun-direction-aware interception profile. This is
        //     the most physically accurate option available.
        //   - PER_CROWN_SILHOUETTE: fall back to the 1D big-leaf F_diff_sun
        //     formula along the stored sun-direction chord PDF. Mode is by
        //     design isolated-crown anyway, so the approximation is consistent
        //     with the rest of that mode's assumptions.
        //   - Leaves not classified: every leaf is treated as sunlit (Q_diff_shd = 0).
        float Q_diff_sun = 0.f;
        if (!sunlit_classified) {
            Q_diff_sun = intercepted_diffuse_C;
        } else if (sampling_mode_ == SamplingMode::CANOPY_WIDE) {
            auto it_sun = canopy_wide_Q_diff_sunlit_.find(pid);
            Q_diff_sun = (it_sun != canopy_wide_Q_diff_sunlit_.end())
                             ? float(it_sun->second) : 0.f;
            // Clamp to [0, intercepted diffuse] for robustness against MC noise that
            // could nudge the per-chord integral slightly above the total.
            Q_diff_sun = std::max(0.f, std::min(intercepted_diffuse_C, Q_diff_sun));
        } else {
            // PER_CROWN_SILHOUETTE: 1D big-leaf F_diff_sun along sun-direction PDF.
            auto pl_it = path_length_.find(pid);
            const float c_sun = res.G * env.leaf_area_density;
            const float kd_eff = env.G_zenith * env.leaf_area_density;
            const float F_diff_sun = (pl_it != path_length_.end() && c_sun > 0.f)
                ? integrateFdiffSunFromData(pl_it->second, c_sun, kd_eff)
                : 1.f;
            Q_diff_sun = F_diff_sun * intercepted_diffuse_C;
        }
        // Soil-reflected radiation intercepted by sunlit leaves; the whole unscattered beam is
        // intercepted by sunlit leaves, and without a direct beam every leaf is sunlit.
        float Q_soil_sun = intercepted_soil_C;
        if (sunlit_classified && sampling_mode_ == SamplingMode::CANOPY_WIDE) {
            auto it_soil = canopy_wide_Q_soil_sunlit_.find(pid);
            Q_soil_sun = (it_soil != canopy_wide_Q_soil_sunlit_.end()) ? float(it_soil->second) : 0.f;
            Q_soil_sun = std::max(0.f, std::min(intercepted_soil_C, Q_soil_sun));
        }
        // Sunlit leaves absorb the first-collision share of what they intercept. Radiation
        // absorbed after recollision is spread over the crown's leaves, so it is shared by leaf area.
        const float intercepted_total = intercepted_direct_C + intercepted_diffuse_C + intercepted_soil_C;
        const float Q_sunlit_total = first_collision * (intercepted_direct_C + Q_diff_sun + Q_soil_sun)
                                     + (all_collisions - first_collision) * intercepted_total * res.f_sun;
        const float Q_shaded_total = res.Q_abs_crown - Q_sunlit_total;
        res.Q_abs_sunlit = (sunlit_leaf_area > 1e-12f) ? Q_sunlit_total / sunlit_leaf_area : 0.f;
        res.Q_abs_shaded = (shaded_leaf_area > 1e-12f) ? Q_shaded_total / shaded_leaf_area : 0.f;
    }

    // Proxy leaves carry the sunlit and shaded absorbed flux per unit leaf area of this band.
    if (write_proxy_radiation_) {
        const std::string flux_label = "radiation_flux_" + bandlabel;
        for (const auto &kv : proxy_leaves_) {
            auto it = crown_results_.find(kv.first);
            if (it == crown_results_.end()) {
                helios_runtime_error("ERROR (SimpleCanopyModel::run): proxy leaves exist for envelope " + std::to_string(kv.first)
                                     + ", which no longer has an envelope. Call createProxyLeaves() again after refitting or invalidating envelopes.");
            }
            context_ptr_->setPrimitiveData(kv.second.sunlit_UUID, flux_label.c_str(), it->second.Q_abs_sunlit);
            context_ptr_->setPrimitiveData(kv.second.shaded_UUID, flux_label.c_str(), it->second.Q_abs_shaded);
            proxy_sunlit_fraction_[kv.first] = it->second.f_sun;
            // The leaf area each proxy stands in for, so that the energy balance's canopy airspace model weights the
            // proxies as the crown's sunlit and shaded leaves.
            const float crown_leaf_area = envelopes_.at(kv.first).leaf_area_total;
            context_ptr_->setPrimitiveData(kv.second.sunlit_UUID, "represented_leaf_area", it->second.f_sun * crown_leaf_area);
            context_ptr_->setPrimitiveData(kv.second.shaded_UUID, "represented_leaf_area", (1.f - it->second.f_sun) * crown_leaf_area);
        }
    }

    // Plants fit as a group share one internal result; report one per plant.
    expandGroupResults();

    // Fruit probes: radiation absorbed per unit fruit surface area, in the sun and in the shade. The leaves around
    // a fruit scatter radiation as Lambertian surfaces: of what a leaf intercepts, it absorbs (1 − ω) and scatters
    // ω, so a leaf absorbing Q per unit leaf area has an exitance ω/(1 − ω)·Q/2 from each face. They are sunlit
    // with the fruit's own sunlit probability.
    if (write_proxy_radiation_ && !fruit_probes_.empty()) {
        if (sampling_mode_ != SamplingMode::CANOPY_WIDE) {
            helios_runtime_error("ERROR (SimpleCanopyModel::run): fruit probes require SamplingMode::CANOPY_WIDE.");
        }
        const float absorptivity = requireFruitAbsorptivity(bandlabel, "run");
        if (omega >= 1.f) {
            helios_runtime_error("ERROR (SimpleCanopyModel::run): fruit probes require leaves that absorb (rho_leaf + tau_leaf < 1) in band '" + bandlabel + "'.");
        }
        const bool sun_up = cos_theta_s > 1e-6f;
        std::vector<float> sun_visible, sun_fruit, sky, ground, leaves, neighbors;
        computeFruitViews(s_hat, sun_up, fruit_ground_radiance, fruit_terrain_radiance.empty() ? nullptr : &fruit_terrain_radiance, sun_visible, sun_fruit, sky, ground, leaves,
                          neighbors);
        fruit_sunlit_probability_ = sun_visible;
        fruit_sun_transmittance_ = sun_fruit;
        const std::string flux_label = "radiation_flux_" + bandlabel;
        for (size_t i = 0; i < fruit_probes_.size(); ++i) {
            const FruitProbe &probe = fruit_probes_[i];
            const CrownResult &result = crown_results_.at(probe.plantID);
            const float p = sun_visible[i];
            const float leaf_absorbed = sun_up ? p * result.Q_abs_sunlit + (1.f - p) * result.Q_abs_shaded
                                               : result.f_sun * result.Q_abs_sunlit + (1.f - result.f_sun) * result.Q_abs_shaded;
            const float leaf_exitance = 0.5f * omega / (1.f - omega) * leaf_absorbed;
            // A sphere intercepts the beam over a quarter of its surface, of which other fruit hide part.
            const float beam = sun_up ? 0.25f * Q0_direct * sun_fruit[i] : 0.f;
            // The other fruit around it receive about the same irradiance as the fruit itself (in expectation over
            // the sun on it) and reflect (1 - absorptivity) of it as Lambertian surfaces.
            const float irradiance = Q0_diffuse * sky[i] + ground[i] + leaf_exitance * leaves[i];
            const float neighbor_exitance = (1.f - absorptivity) * (irradiance + p * beam);
            const float shaded = absorptivity * (irradiance + neighbor_exitance * neighbors[i]);
            const float sunlit = shaded + absorptivity * beam;
            context_ptr_->setPrimitiveData(probe.sunlit_UUID, flux_label.c_str(), sunlit);
            context_ptr_->setPrimitiveData(probe.shaded_UUID, flux_label.c_str(), shaded);
        }
    }

    float A_ground = ground_area_override_;
    if (A_ground <= 0.f) {
        A_ground = 0.f;
        for (const auto &rkv : crown_results_) {
            A_ground += rkv.second.ground_footprint;
        }
    }
    float Q_total = 0.f;
    for (const auto &rkv : crown_results_) {
        Q_total += rkv.second.Q_abs_crown;
    }
    last_canopy_Q_abs_per_ground_ = (A_ground > 0.f) ? Q_total / A_ground : 0.f;

    if (messages_enabled_) {
        std::cout << "SimpleCanopyModel: ran band '" << bandlabel << "' for "
                  << crown_results_.size() << " crowns. Canopy-mean absorbed flux = "
                  << last_canopy_Q_abs_per_ground_ << " (per-ground-area units, A_ground = "
                  << A_ground << " m^2)." << std::endl;
    }
}

CrownResult SimpleCanopyModel::getCrownResult(uint plantID) const {
    auto it = crown_results_.find(plantID);
    if (it == crown_results_.end()) {
        helios_runtime_error("ERROR (SimpleCanopyModel::getCrownResult): plant ID "
                             + std::to_string(plantID)
                             + " has no result. Call run() first.");
    }
    return it->second;
}

void SimpleCanopyModel::createProxyLeaves() {
    if (envelopes_.empty()) {
        helios_runtime_error("ERROR (SimpleCanopyModel::createProxyLeaves): no crown envelopes. Fit envelopes first.");
    }
    for (const auto &kv : proxy_leaves_) {
        for (uint UUID : {kv.second.sunlit_UUID, kv.second.shaded_UUID}) {
            if (context_ptr_->doesPrimitiveExist(UUID)) {
                context_ptr_->deletePrimitive(UUID);
            }
        }
    }
    proxy_leaves_.clear();
    proxy_sunlit_fraction_.clear();

    for (const auto &kv : envelopes_) {
        auto it_cache = leaf_cache_.find(kv.first);
        const bool has_leaves = it_cache != leaf_cache_.end() && !it_cache->second.samples.empty();
        float effective_length = kv.second.leaf_length;
        float ellipse_length = kv.second.leaf_ellipse_length;
        float ellipse_width = kv.second.leaf_ellipse_width;
        float inclination = kv.second.leaf_inclination;
        if ((ellipse_length > 0.f) != (ellipse_width > 0.f)) {
            helios_runtime_error("ERROR (SimpleCanopyModel::createProxyLeaves): envelope " + std::to_string(kv.first)
                                 + " sets only one of leaf_ellipse_length and leaf_ellipse_width. Set both to override the leaf ellipse, or neither to take it from the fitted leaves.");
        }
        std::string material;
        if (has_leaves) {
            const LeafCache &cache = it_cache->second;
            if (!context_ptr_->doesPrimitiveExist(cache.representative_UUID)) {
                helios_runtime_error("ERROR (SimpleCanopyModel::createProxyLeaves): the leaves that envelope " + std::to_string(kv.first)
                                     + " was fit to no longer exist. Refit the envelope.");
            }
            material = context_ptr_->getPrimitiveMaterialLabel(cache.representative_UUID);
            if (!(effective_length > 0.f)) {
                // Effective length: boundary-layer conductance scales as sqrt(1/L), so L_eff is the
                // length whose sqrt(1/L) is the leaf-area-weighted mean over the leaves.
                double leaf_area = 0.0, weighted_inverse_sqrt_length = 0.0;
                for (const LeafSample &sample : cache.samples) {
                    leaf_area += sample.area;
                    weighted_inverse_sqrt_length += sample.area / std::sqrt(double(sample.characteristic_length));
                }
                const double inverse_sqrt_length = weighted_inverse_sqrt_length / leaf_area;
                effective_length = float(1.0 / (inverse_sqrt_length * inverse_sqrt_length));
            }
            // Effective leaf ellipse for the "Graefe" model: its length is the effective length of the ellipse lengths,
            // as above, and its aspect ratio the leaf-area-weighted mean.
            if (!(ellipse_length > 0.f) || !(ellipse_width > 0.f)) {
                double leaf_area = 0.0, weighted_inverse_sqrt_length = 0.0, weighted_aspect_ratio = 0.0;
                for (const LeafSample &sample : cache.samples) {
                    leaf_area += sample.area;
                    weighted_inverse_sqrt_length += sample.area / std::sqrt(double(sample.ellipse_length));
                    weighted_aspect_ratio += sample.area * double(sample.ellipse_length) / double(sample.ellipse_width);
                }
                const double inverse_sqrt_length = weighted_inverse_sqrt_length / leaf_area;
                ellipse_length = float(1.0 / (inverse_sqrt_length * inverse_sqrt_length));
                ellipse_width = float(double(ellipse_length) * leaf_area / weighted_aspect_ratio);
            }
            if (inclination < 0.f) {
                double leaf_area = 0.0, weighted_inclination = 0.0;
                for (const LeafSample &sample : cache.samples) {
                    leaf_area += sample.area;
                    weighted_inclination += sample.area * std::acos(std::min(1.0, std::fabs(double(sample.normal.z))));
                }
                inclination = float(weighted_inclination / leaf_area);
            }
        } else if (!(effective_length > 0.f) || !(ellipse_length > 0.f) || !(ellipse_width > 0.f) || inclination < 0.f) {
            helios_runtime_error("ERROR (SimpleCanopyModel::createProxyLeaves): envelope " + std::to_string(kv.first)
                                 + " has no fitted leaves to take the leaves' dimensions and inclination from. Set the envelope's leaf_length, leaf_ellipse_length, "
                                   "leaf_ellipse_width and leaf_inclination, or fit the envelope to the plant's leaves.");
        }
        if (!(ellipse_width <= ellipse_length) || !(inclination <= 0.5f * float(M_PI) + 1e-6f)) {
            helios_runtime_error("ERROR (SimpleCanopyModel::createProxyLeaves): envelope " + std::to_string(kv.first) + " has a leaf ellipse of " + std::to_string(ellipse_length) + " x "
                                 + std::to_string(ellipse_width) + " m and a leaf inclination of " + std::to_string(inclination)
                                 + " rad. The ellipse width must not exceed its length, and the inclination must be in [0, pi/2].");
        }

        // A patch of 1 cm^2 with the aspect ratio of the leaf ellipse and its long axis along x, tilted about that axis.
        const float aspect_ratio = ellipse_length / ellipse_width;
        const vec2 proxy_size = make_vec2(0.01f * std::sqrt(aspect_ratio), 0.01f / std::sqrt(aspect_ratio));
        ProxyLeaves proxy;
        for (uint *proxy_UUID : {&proxy.sunlit_UUID, &proxy.shaded_UUID}) {
            *proxy_UUID = context_ptr_->addPatch(kv.second.center, proxy_size);
            context_ptr_->rotatePrimitive(*proxy_UUID, inclination, kv.second.center, make_vec3(1.f, 0.f, 0.f));
            if (has_leaves) {
                context_ptr_->assignMaterialToPrimitive(*proxy_UUID, material);
            }
            context_ptr_->setPrimitiveData(*proxy_UUID, "twosided_flag", uint(1));
            context_ptr_->setPrimitiveData(*proxy_UUID, "object_length", effective_length);
            context_ptr_->setPrimitiveData(*proxy_UUID, "leaf_length", ellipse_length);
            context_ptr_->setPrimitiveData(*proxy_UUID, "leaf_width", ellipse_width);
        }
        proxy_leaves_[kv.first] = proxy;
    }
}

ProxyLeaves SimpleCanopyModel::getProxyLeaves(uint plantID) const {
    auto it = proxy_leaves_.find(envelopeKey(plantID));
    if (it == proxy_leaves_.end()) {
        helios_runtime_error("ERROR (SimpleCanopyModel::getProxyLeaves): plant ID " + std::to_string(plantID)
                             + " has no proxy leaves. Call createProxyLeaves() first.");
    }
    return it->second;
}

std::vector<uint> SimpleCanopyModel::getAllProxyLeafUUIDs() const {
    std::vector<uint> UUIDs;
    UUIDs.reserve(2 * proxy_leaves_.size());
    for (const auto &kv : proxy_leaves_) {
        UUIDs.push_back(kv.second.sunlit_UUID);
        UUIDs.push_back(kv.second.shaded_UUID);
    }
    return UUIDs;
}

void SimpleCanopyModel::runLongwave(const std::string &bandlabel, const vec3 &sun_direction, float sky_irradiance, float leaf_temperature,
                                    float ground_temperature, float leaf_emissivity, float ground_emissivity) {
    if (proxy_leaves_.empty() && fruit_probes_.empty()) {
        helios_runtime_error("ERROR (SimpleCanopyModel::runLongwave): there are no proxy leaves or fruit probes to write to. Call createProxyLeaves() or add fruit probes first.");
    }
    if (sampling_mode_ != SamplingMode::CANOPY_WIDE) {
        helios_runtime_error("ERROR (SimpleCanopyModel::runLongwave): longwave requires SamplingMode::CANOPY_WIDE.");
    }
    if (!(leaf_emissivity > 0.f && leaf_emissivity <= 1.f) || !(ground_emissivity > 0.f && ground_emissivity <= 1.f) || !(sky_irradiance >= 0.f)
        || !(leaf_temperature > 0.f) || !(ground_temperature > 0.f)) {
        helios_runtime_error("ERROR (SimpleCanopyModel::runLongwave): emissivities must be in (0, 1], sky_irradiance >= 0 "
                             "and temperatures > 0 K.");
    }
    constexpr float sigma = 5.670374e-8f;
    const float ground_emission = ground_emissivity * sigma * std::pow(ground_temperature, 4.f);
    const float leaf_emission = sigma * std::pow(leaf_temperature, 4.f);
    const std::string flux_label = "radiation_flux_" + bandlabel;
    const std::string emissivity_label = "emissivity_" + bandlabel;

    // Fruit probes: the sky, the ground and black leaves at leaf_temperature over the sphere of directions,
    // per unit fruit surface area; the same in the sun and in the shade.
    if (!fruit_probes_.empty()) {
        const float fruit_emissivity = requireFruitAbsorptivity(bandlabel, "runLongwave");
        std::vector<float> sun_visible, sun_fruit, sky, ground, leaves, neighbors;
        computeFruitViews(make_vec3(0.f, 0.f, 1.f), false, ground_emission / float(M_PI), nullptr, sun_visible, sun_fruit, sky, ground, leaves, neighbors);
        for (size_t i = 0; i < fruit_probes_.size(); ++i) {
            // Other fruit, like the leaves, are taken as black bodies at leaf_temperature.
            const float absorbed = fruit_emissivity * (sky_irradiance * sky[i] + ground[i] + leaf_emission * (leaves[i] + neighbors[i]));
            for (uint UUID : {fruit_probes_[i].sunlit_UUID, fruit_probes_[i].shaded_UUID}) {
                context_ptr_->setPrimitiveData(UUID, flux_label.c_str(), absorbed);
                context_ptr_->setPrimitiveData(UUID, emissivity_label.c_str(), fruit_emissivity);
            }
        }
    }
    if (proxy_leaves_.empty()) {
        return;
    }

    // Sky and ground views per unit leaf area of each class: a unit isotropic sky and a ground of unit
    // exitance, with black leaves and soil. The results of the user's last run are restored afterwards.
    const std::string sky_band = "__simplecanopy_longwave_sky__";
    const auto saved_results = crown_results_;
    const std::string saved_band_label = last_band_label_;
    const float saved_canopy_Q = last_canopy_Q_abs_per_ground_;
    bands_[sky_band] = SimpleCanopyBandProperties{};
    write_proxy_radiation_ = false;
    ground_view_requested_ = true;
    try {
        run(sky_band, sun_direction, 0.f, 1.f);
    } catch (...) {
        write_proxy_radiation_ = true;
        ground_view_requested_ = false;
        bands_.erase(sky_band);
        throw;
    }
    write_proxy_radiation_ = true;
    ground_view_requested_ = false;
    bands_.erase(sky_band);

    struct ClassViews {
        float sky_sunlit, sky_shaded, ground_sunlit, ground_shaded;
    };
    std::map<uint, ClassViews> views;
    for (const auto &kv : proxy_leaves_) {
        const CrownResult &result = crown_results_.at(kv.first);
        const float leaf_area = envelopes_.at(kv.first).leaf_area_total;
        const double sunlit_area = double(result.f_sun) * leaf_area;
        const double shaded_area = double(leaf_area) - sunlit_area;
        const double ground_total = ground_view_.at(kv.first);
        const double ground_sunlit = std::max(0.0, std::min(ground_total, ground_view_sunlit_.at(kv.first)));
        views[kv.first] = {result.Q_abs_sunlit, result.Q_abs_shaded, (sunlit_area > 1e-12) ? float(ground_sunlit / sunlit_area) : 0.f,
                           (shaded_area > 1e-12) ? float((ground_total - ground_sunlit) / shaded_area) : 0.f};
    }
    crown_results_ = saved_results;
    last_band_label_ = saved_band_label;
    last_canopy_Q_abs_per_ground_ = saved_canopy_Q;

    auto absorbed = [&](float q_sky, float q_ground) {
        // The rest of the view, out of the two faces' worth, sees other leaves (Monte Carlo noise can
        // push the sum of the views marginally past 2).
        const float q_leaves = std::max(0.f, 2.f - q_sky - q_ground);
        return leaf_emissivity * (q_sky * sky_irradiance + q_ground * ground_emission + q_leaves * leaf_emission);
    };
    for (const auto &kv : proxy_leaves_) {
        const ClassViews &v = views.at(kv.first);
        context_ptr_->setPrimitiveData(kv.second.sunlit_UUID, flux_label.c_str(), absorbed(v.sky_sunlit, v.ground_sunlit));
        context_ptr_->setPrimitiveData(kv.second.shaded_UUID, flux_label.c_str(), absorbed(v.sky_shaded, v.ground_shaded));
        context_ptr_->setPrimitiveData(kv.second.sunlit_UUID, emissivity_label.c_str(), leaf_emissivity);
        context_ptr_->setPrimitiveData(kv.second.shaded_UUID, emissivity_label.c_str(), leaf_emissivity);
    }
}

PlantLeafExchange SimpleCanopyModel::getPlantLeafExchange(uint plantID) const {
    const uint key = envelopeKey(plantID);
    auto it_proxy = proxy_leaves_.find(key);
    if (it_proxy == proxy_leaves_.end()) {
        helios_runtime_error("ERROR (SimpleCanopyModel::getPlantLeafExchange): plant ID " + std::to_string(plantID)
                             + " has no proxy leaves. Call createProxyLeaves() first.");
    }
    auto it_fraction = proxy_sunlit_fraction_.find(key);
    if (it_fraction == proxy_sunlit_fraction_.end()) {
        helios_runtime_error("ERROR (SimpleCanopyModel::getPlantLeafExchange): the proxy leaves of plant ID " + std::to_string(plantID)
                             + " have no sunlit leaf area yet. Call run() after createProxyLeaves().");
    }

    // A plant in a group gets its leaf-area share of the group.
    float leaf_area = envelopes_.at(key).leaf_area_total;
    auto it_group = group_members_.find(key);
    if (it_group != group_members_.end()) {
        for (const auto &member : it_group->second) {
            if (member.first == plantID) {
                leaf_area = member.second;
            }
        }
    }

    auto read = [&](uint UUID, const char *label) {
        if (!context_ptr_->doesPrimitiveDataExist(UUID, label)) {
            helios_runtime_error(std::string("ERROR (SimpleCanopyModel::getPlantLeafExchange): proxy leaf ") + std::to_string(UUID) + " has no primitive data \""
                                 + label + "\". Run the energy balance and photosynthesis models on getAllProxyLeafUUIDs() first.");
        }
        float value = 0.f;
        context_ptr_->getPrimitiveData(UUID, label, value);
        return value;
    };

    PlantLeafExchange exchange;
    exchange.leaf_area = leaf_area;
    exchange.sunlit_leaf_area = it_fraction->second * leaf_area;
    const float shaded_leaf_area = leaf_area - exchange.sunlit_leaf_area;
    const uint sunlit = it_proxy->second.sunlit_UUID;
    const uint shaded = it_proxy->second.shaded_UUID;
    exchange.net_photosynthesis = read(sunlit, "net_photosynthesis") * exchange.sunlit_leaf_area + read(shaded, "net_photosynthesis") * shaded_leaf_area;
    exchange.latent_flux = read(sunlit, "latent_flux") * exchange.sunlit_leaf_area + read(shaded, "latent_flux") * shaded_leaf_area;
    exchange.sensible_flux = read(sunlit, "sensible_flux") * exchange.sunlit_leaf_area + read(shaded, "sensible_flux") * shaded_leaf_area;
    exchange.transpiration = exchange.latent_flux / 44000.f;
    exchange.mean_leaf_temperature = (leaf_area > 0.f)
                                         ? (read(sunlit, "temperature") * exchange.sunlit_leaf_area + read(shaded, "temperature") * shaded_leaf_area) / leaf_area
                                         : 0.f;
    return exchange;
}

void SimpleCanopyModel::addFruitProbe(uint plantID, const vec3 &position, float diameter, float weight, std::vector<uint> source_UUIDs, float fruit_transmittance) {
    FruitProbe probe;
    probe.plantID = plantID;
    probe.position = position;
    probe.diameter = diameter;
    probe.weight = weight;
    probe.source_UUIDs = std::move(source_UUIDs);
    probe.fruit_transmittance = fruit_transmittance;
    for (uint UUID : probe.source_UUIDs) {
        fruit_probe_of_UUID_[UUID] = int(fruit_probes_.size());
    }
    fruit_view_table_.clear();
    // The proxy stands for a closed surface: radiation and heat are per unit fruit surface area, through one face.
    // A material's two-sided flag takes precedence over primitive data, and a new patch can share the material of
    // other primitives, so the proxies get a one-sided material of their own.
    const std::string material = "simplecanopy_fruit_proxy";
    if (!context_ptr_->doesMaterialExist(material)) {
        context_ptr_->addMaterial(material);
    }
    context_ptr_->setMaterialTwosidedFlag(material, 0);
    for (uint *proxy_UUID : {&probe.sunlit_UUID, &probe.shaded_UUID}) {
        *proxy_UUID = context_ptr_->addPatch(position, make_vec2(0.01f, 0.01f));
        context_ptr_->assignMaterialToPrimitive(*proxy_UUID, material);
        context_ptr_->setPrimitiveData(*proxy_UUID, "twosided_flag", uint(0));
        context_ptr_->setPrimitiveData(*proxy_UUID, "object_length", diameter);
    }
    fruit_probes_.push_back(std::move(probe));
    fruit_sunlit_probability_.push_back(0.f);
    fruit_sun_transmittance_.push_back(1.f);
}

void SimpleCanopyModel::addFruitProbesFromPlant(uint plantID, uint max_probes, uint seed) {
    std::vector<uint> fruit_objIDs = plantarchitecture_ptr_->getPlantFruitObjectIDs(plantID);
    fruit_objIDs.erase(std::remove_if(fruit_objIDs.begin(), fruit_objIDs.end(), [&](uint objID) { return !context_ptr_->doesObjectExist(objID); }), fruit_objIDs.end());
    if (fruit_objIDs.empty()) {
        helios_runtime_error("ERROR (SimpleCanopyModel::addFruitProbesFromPlant): plant " + std::to_string(plantID) + " has no fruit.");
    }

    // Each fruit object is split into its connected parts (primitives that share a vertex). A closed part (every edge
    // shared by two faces) is one fruit, such as a berry of a grape cluster. Open parts, such as a calyx or a stem, are
    // not fruit of their own: they belong to the nearest closed part of the object. An object with no closed part
    // (a pod or a panicle) is one fruit.
    struct FruitBody {
        std::vector<uint> UUIDs;  // all primitives of the fruit, including its open parts
        double area = 0.0;        // area of its closed surface (of the whole object if it has none)
        vec3 centroid = make_vec3(0.f, 0.f, 0.f);
    };
    std::vector<FruitBody> bodies;
    for (uint objID : fruit_objIDs) {
        const std::vector<uint> UUIDs = context_ptr_->getObjectPrimitiveUUIDs(objID);
        // Primitives store their own transforms, so a vertex shared by two primitives can differ in its last bits:
        // vertices within a small tolerance (relative to the object's size) are welded.
        vec3 object_min, object_max;
        context_ptr_->getObjectBoundingBox(objID, object_min, object_max);
        const float tolerance = std::max(1e-9f, 1e-4f * (object_max - object_min).magnitude());
        std::vector<vec3> welded;
        std::map<std::array<int64_t, 3>, std::vector<int>> vertex_cells;
        auto weld = [&](const vec3 &vertex) {
            const std::array<int64_t, 3> cell{int64_t(std::floor(vertex.x / tolerance)), int64_t(std::floor(vertex.y / tolerance)), int64_t(std::floor(vertex.z / tolerance))};
            for (int64_t dx = -1; dx <= 1; ++dx) {
                for (int64_t dy = -1; dy <= 1; ++dy) {
                    for (int64_t dz = -1; dz <= 1; ++dz) {
                        auto it = vertex_cells.find({cell[0] + dx, cell[1] + dy, cell[2] + dz});
                        if (it == vertex_cells.end()) continue;
                        for (int index : it->second) {
                            if ((welded[index] - vertex).magnitude() <= tolerance) {
                                return index;
                            }
                        }
                    }
                }
            }
            welded.push_back(vertex);
            vertex_cells[cell].push_back(int(welded.size()) - 1);
            return int(welded.size()) - 1;
        };
        std::vector<std::vector<int>> faces(UUIDs.size());
        std::vector<double> areas(UUIDs.size());
        std::vector<vec3> centers(UUIDs.size());
        for (size_t i = 0; i < UUIDs.size(); ++i) {
            const std::vector<vec3> vertices = context_ptr_->getPrimitiveVertices(UUIDs[i]);
            vec3 center = make_vec3(0.f, 0.f, 0.f);
            for (const vec3 &vertex : vertices) {
                faces[i].push_back(weld(vertex));
                center = center + vertex;
            }
            centers[i] = center / float(vertices.size());
            areas[i] = context_ptr_->getPrimitiveArea(UUIDs[i]);
        }
        std::vector<int> parent(faces.size());
        for (size_t i = 0; i < parent.size(); ++i) {
            parent[i] = int(i);
        }
        auto root = [&](int i) {
            while (parent[i] != i) {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            return i;
        };
        std::map<int, int> face_of_vertex;
        for (size_t i = 0; i < faces.size(); ++i) {
            for (int vertex : faces[i]) {
                auto inserted = face_of_vertex.emplace(vertex, int(i));
                if (!inserted.second) {
                    parent[root(int(i))] = root(inserted.first->second);
                }
            }
        }
        std::map<int, std::vector<int>> parts;
        for (size_t i = 0; i < faces.size(); ++i) {
            parts[root(int(i))].push_back(int(i));
        }

        auto makeBody = [&](const std::vector<int> &part) {
            FruitBody body;
            for (int face : part) {
                body.UUIDs.push_back(UUIDs[face]);
                body.area += areas[face];
                body.centroid = body.centroid + float(areas[face]) * centers[face];
            }
            body.centroid = (body.area > 0.0) ? body.centroid / float(body.area) : centers[part.front()];
            return body;
        };
        std::vector<FruitBody> closed, open;
        for (const auto &part : parts) {
            std::map<std::pair<int, int>, int> edge_count;
            for (int face : part.second) {
                const std::vector<int> &f = faces[face];
                for (size_t k = 0; k < f.size(); ++k) {
                    edge_count[std::minmax(f[k], f[(k + 1) % f.size()])]++;
                }
            }
            bool is_closed = true;
            for (const auto &edge : edge_count) {
                if (edge.second != 2) {
                    is_closed = false;
                    break;
                }
            }
            (is_closed ? closed : open).push_back(makeBody(part.second));
        }
        if (closed.empty()) {
            std::vector<int> all(faces.size());
            for (size_t i = 0; i < all.size(); ++i) {
                all[i] = int(i);
            }
            bodies.push_back(makeBody(all));
            continue;
        }
        for (const FruitBody &part : open) {
            size_t nearest = 0;
            for (size_t c = 1; c < closed.size(); ++c) {
                if ((closed[c].centroid - part.centroid).magnitude() < (closed[nearest].centroid - part.centroid).magnitude()) {
                    nearest = c;
                }
            }
            closed[nearest].UUIDs.insert(closed[nearest].UUIDs.end(), part.UUIDs.begin(), part.UUIDs.end());
        }
        bodies.insert(bodies.end(), closed.begin(), closed.end());
    }

    // Every fruit of the plant shades the probes, whether or not it is chosen as a probe.
    for (const FruitBody &body : bodies) {
        for (uint UUID : body.UUIDs) {
            fruit_occluder_UUIDs_.push_back(UUID);
            fruit_occluder_plant_[UUID] = plantID;
            fruit_probe_of_UUID_[UUID] = -1;
        }
    }
    fruit_collision_valid_ = false;

    std::vector<size_t> chosen(bodies.size());
    for (size_t i = 0; i < chosen.size(); ++i) {
        chosen[i] = i;
    }
    float weight = 1.f;
    if (max_probes > 0 && bodies.size() > max_probes) {
        std::mt19937 rng(seed);
        std::shuffle(chosen.begin(), chosen.end(), rng);
        chosen.resize(max_probes);
        std::sort(chosen.begin(), chosen.end());
        weight = float(bodies.size()) / float(max_probes);
    }
    for (size_t index : chosen) {
        FruitBody &body = bodies[index];
        if (!(body.area > 0.0)) {
            helios_runtime_error("ERROR (SimpleCanopyModel::addFruitProbesFromPlant): a fruit of plant " + std::to_string(plantID) + " has zero surface area.");
        }
        const vec3 centroid = body.centroid;
        // A sphere of the fruit's surface area A has diameter sqrt(A/π).
        const float diameter = float(std::sqrt(body.area / M_PI));
        addFruitProbe(plantID, centroid, diameter, weight, std::move(body.UUIDs), 1.f);
    }
}

void SimpleCanopyModel::addFruitProbes(uint plantID, const std::vector<vec3> &positions, float diameter, float fruit_transmittance) {
    if (!(diameter > 0.f)) {
        helios_runtime_error("ERROR (SimpleCanopyModel::addFruitProbes): the fruit diameter must be > 0.");
    }
    if (!(fruit_transmittance > 0.f && fruit_transmittance <= 1.f)) {
        helios_runtime_error("ERROR (SimpleCanopyModel::addFruitProbes): the fruit transmittance must be in (0, 1].");
    }
    for (const vec3 &position : positions) {
        addFruitProbe(plantID, position, diameter, 1.f, {}, fruit_transmittance);
    }
}

void SimpleCanopyModel::addFruitProbesFromDistribution(uint plantID, const FruitDistribution &distribution, uint N_probes, float diameter, uint seed, float fruit_transmittance) {
    const std::string caller = "ERROR (SimpleCanopyModel::addFruitProbesFromDistribution): ";
    auto it_env = envelopes_.find(envelopeKey(plantID));
    if (it_env == envelopes_.end()) {
        helios_runtime_error(caller + "plant " + std::to_string(plantID) + " has no crown envelope. Fit or set its envelope first.");
    }
    if (distribution.N_height == 0 || distribution.N_depth == 0 || distribution.fraction.size() != size_t(distribution.N_height) * distribution.N_depth) {
        helios_runtime_error(caller + "the distribution must have N_height, N_depth > 0 and N_height x N_depth fractions.");
    }
    if (N_probes == 0 || !(diameter > 0.f)) {
        helios_runtime_error(caller + "N_probes and the fruit diameter must be > 0.");
    }
    if (!(fruit_transmittance > 0.f && fruit_transmittance <= 1.f)) {
        helios_runtime_error(caller + "the fruit transmittance must be in (0, 1].");
    }
    std::vector<double> cumulative(distribution.fraction.size());
    double total = 0.0;
    for (size_t b = 0; b < distribution.fraction.size(); ++b) {
        if (!(distribution.fraction[b] >= 0.f)) {
            helios_runtime_error(caller + "the fractions must be non-negative.");
        }
        total += distribution.fraction[b];
        cumulative[b] = total;
    }
    if (!(total > 0.0)) {
        helios_runtime_error(caller + "the fractions sum to zero.");
    }

    const CrownEnvelope &env = it_env->second;
    const float cphi = std::cos(env.rotation_phi);
    const float sphi = std::sin(env.rotation_phi);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    constexpr int max_attempts = 1000000;
    for (uint n = 0; n < N_probes; ++n) {
        const size_t bin = std::min(cumulative.size() - 1, size_t(std::upper_bound(cumulative.begin(), cumulative.end(), unit(rng) * total) - cumulative.begin()));
        const double h0 = double(bin / distribution.N_depth) / distribution.N_height;
        const double h1 = double(bin / distribution.N_depth + 1) / distribution.N_height;
        const double d0 = double(bin % distribution.N_depth) / distribution.N_depth;
        const double d1 = double(bin % distribution.N_depth + 1) / distribution.N_depth;
        // Relative horizontal radius r = 1 − depth, in [r_inner, r_outer].
        const double r_inner = 1.0 - d1;
        const double r_outer = 1.0 - d0;

        // A point uniform by volume within the bin, in the envelope's unit frame.
        vec3 local;
        int attempts = 0;
        if (env.shape == EnvelopeShape::ELLIPSOID) {
            // The horizontal section at relative height z ∈ [−1, 1] has area ∝ 1 − z².
            double z = 0.0;
            do {
                if (++attempts > max_attempts) {
                    helios_runtime_error(caller + "could not place a probe in a height bin of the distribution.");
                }
                z = 2.0 * (h0 + (h1 - h0) * unit(rng)) - 1.0;
            } while (unit(rng) >= 1.0 - z * z);
            const double r = std::sqrt(r_inner * r_inner + (r_outer * r_outer - r_inner * r_inner) * unit(rng));
            const double azimuth = 2.0 * M_PI * unit(rng);
            const double section = std::sqrt(std::max(0.0, 1.0 - z * z));
            local = make_vec3(float(r * section * std::cos(azimuth)), float(r * section * std::sin(azimuth)), float(z));
        } else {
            const double z = 2.0 * (h0 + (h1 - h0) * unit(rng)) - 1.0;
            double x = 0.0, y = 0.0, r = 0.0;
            do {
                if (++attempts > max_attempts) {
                    helios_runtime_error(caller + "could not place a probe in a depth bin of the distribution.");
                }
                x = 2.0 * unit(rng) - 1.0;
                y = 2.0 * unit(rng) - 1.0;
                r = std::max(std::fabs(x), std::fabs(y));
            } while (r < r_inner || r > r_outer);
            local = make_vec3(float(x), float(y), float(z));
        }
        const float lx = local.x * env.half_extents.x;
        const float ly = local.y * env.half_extents.y;
        const vec3 position = env.center + make_vec3(cphi * lx - sphi * ly, sphi * lx + cphi * ly, local.z * env.half_extents.z);
        addFruitProbe(plantID, position, diameter, 1.f, {}, fruit_transmittance);
    }
}

void SimpleCanopyModel::setFruitShadingDistance(float distance) {
    if (!(distance > 0.f)) {
        helios_runtime_error("ERROR (SimpleCanopyModel::setFruitShadingDistance): the distance must be > 0.");
    }
    fruit_shading_distance_ = distance;
    fruit_view_table_.clear();
}

void SimpleCanopyModel::setFruitAbsorptivity(const std::string &bandlabel, float absorptivity) {
    if (!(absorptivity >= 0.f && absorptivity <= 1.f)) {
        helios_runtime_error("ERROR (SimpleCanopyModel::setFruitAbsorptivity): the absorptivity must be in [0, 1].");
    }
    fruit_absorptivity_[bandlabel] = absorptivity;
}

float SimpleCanopyModel::requireFruitAbsorptivity(const std::string &bandlabel, const std::string &caller) const {
    auto it = fruit_absorptivity_.find(bandlabel);
    if (it == fruit_absorptivity_.end()) {
        helios_runtime_error("ERROR (SimpleCanopyModel::" + caller + "): fruit probes exist but band '" + bandlabel
                             + "' has no fruit absorptivity. Call setFruitAbsorptivity() for it.");
    }
    return it->second;
}

std::vector<FruitProbe> SimpleCanopyModel::getFruitProbes(uint plantID) const {
    std::vector<FruitProbe> probes;
    for (const FruitProbe &probe : fruit_probes_) {
        if (probe.plantID == plantID) {
            probes.push_back(probe);
        }
    }
    return probes;
}

std::vector<uint> SimpleCanopyModel::getAllFruitProxyUUIDs() const {
    std::vector<uint> UUIDs;
    UUIDs.reserve(2 * fruit_probes_.size());
    for (const FruitProbe &probe : fruit_probes_) {
        UUIDs.push_back(probe.sunlit_UUID);
        UUIDs.push_back(probe.shaded_UUID);
    }
    return UUIDs;
}

std::vector<FruitProbeState> SimpleCanopyModel::getFruitProbeStates(uint plantID) const {
    std::vector<FruitProbeState> states;
    for (size_t i = 0; i < fruit_probes_.size(); ++i) {
        const FruitProbe &probe = fruit_probes_[i];
        if (probe.plantID != plantID) continue;
        FruitProbeState state;
        state.position = probe.position;
        state.diameter = probe.diameter;
        state.weight = probe.weight;
        state.sunlit_probability = fruit_sunlit_probability_[i];
        state.sun_fruit_transmittance = fruit_sun_transmittance_[i];
        for (const auto &proxy : {std::make_pair(probe.sunlit_UUID, &state.temperature_sunlit), std::make_pair(probe.shaded_UUID, &state.temperature_shaded)}) {
            if (!context_ptr_->doesPrimitiveDataExist(proxy.first, "temperature")) {
                helios_runtime_error("ERROR (SimpleCanopyModel::getFruitProbeStates): the fruit proxies of plant " + std::to_string(plantID)
                                     + " have no \"temperature\". Run the energy balance on the fruit proxies (getAllFruitProxyUUIDs) first.");
            }
            context_ptr_->getPrimitiveData(proxy.first, "temperature", *proxy.second);
        }
        states.push_back(state);
    }
    return states;
}

PlantFruitTemperature SimpleCanopyModel::getPlantFruitTemperature(uint plantID) const {
    const std::vector<FruitProbeState> states = getFruitProbeStates(plantID);
    if (states.empty()) {
        helios_runtime_error("ERROR (SimpleCanopyModel::getPlantFruitTemperature): plant " + std::to_string(plantID) + " has no fruit probes.");
    }
    double count = 0.0, sunlit = 0.0, temperature = 0.0, sunlit_temperature = 0.0, shaded_temperature = 0.0;
    for (const FruitProbeState &state : states) {
        const double p = state.sunlit_probability;
        count += state.weight;
        sunlit += state.weight * p;
        temperature += state.weight * (p * state.temperature_sunlit + (1.0 - p) * state.temperature_shaded);
        sunlit_temperature += state.weight * p * state.temperature_sunlit;
        shaded_temperature += state.weight * (1.0 - p) * state.temperature_shaded;
    }
    PlantFruitTemperature result;
    result.fruit_count = float(count);
    result.sunlit_fraction = float(sunlit / count);
    result.mean_temperature = float(temperature / count);
    result.mean_sunlit_temperature = (sunlit > 0.0) ? float(sunlit_temperature / sunlit) : 0.f;
    result.mean_shaded_temperature = (count - sunlit > 0.0) ? float(shaded_temperature / (count - sunlit)) : 0.f;
    return result;
}

float SimpleCanopyModel::getFruitFractionAbove(uint plantID, float temperature_threshold) const {
    const std::vector<FruitProbeState> states = getFruitProbeStates(plantID);
    if (states.empty()) {
        helios_runtime_error("ERROR (SimpleCanopyModel::getFruitFractionAbove): plant " + std::to_string(plantID) + " has no fruit probes.");
    }
    double count = 0.0, above = 0.0;
    for (const FruitProbeState &state : states) {
        const double p = state.sunlit_probability;
        count += state.weight;
        above += state.weight * ((state.temperature_sunlit > temperature_threshold ? p : 0.0) + (state.temperature_shaded > temperature_threshold ? 1.0 - p : 0.0));
    }
    return float(above / count);
}

void SimpleCanopyModel::removeFruitProbes(const std::function<bool(uint)> &remove) {
    std::vector<FruitProbe> kept;
    std::vector<float> kept_probability, kept_sun_transmittance;
    for (size_t i = 0; i < fruit_probes_.size(); ++i) {
        const FruitProbe &probe = fruit_probes_[i];
        if (remove(probe.plantID)) {
            for (uint UUID : {probe.sunlit_UUID, probe.shaded_UUID}) {
                if (context_ptr_->doesPrimitiveExist(UUID)) {
                    context_ptr_->deletePrimitive(UUID);
                }
            }
        } else {
            kept.push_back(probe);
            kept_probability.push_back(fruit_sunlit_probability_[i]);
            kept_sun_transmittance.push_back(fruit_sun_transmittance_[i]);
        }
    }
    fruit_probes_ = std::move(kept);
    fruit_sunlit_probability_ = std::move(kept_probability);
    fruit_sun_transmittance_ = std::move(kept_sun_transmittance);

    // The fruit of removed plants no longer shade, and the remaining probes are renumbered.
    std::vector<uint> kept_occluders;
    std::unordered_map<uint, uint> kept_occluder_plant;
    for (uint UUID : fruit_occluder_UUIDs_) {
        const uint plantID = fruit_occluder_plant_.at(UUID);
        if (!remove(plantID)) {
            kept_occluders.push_back(UUID);
            kept_occluder_plant[UUID] = plantID;
        }
    }
    fruit_occluder_UUIDs_ = std::move(kept_occluders);
    fruit_occluder_plant_ = std::move(kept_occluder_plant);
    fruit_probe_of_UUID_.clear();
    for (uint UUID : fruit_occluder_UUIDs_) {
        fruit_probe_of_UUID_[UUID] = -1;
    }
    for (size_t i = 0; i < fruit_probes_.size(); ++i) {
        for (uint UUID : fruit_probes_[i].source_UUIDs) {
            fruit_probe_of_UUID_[UUID] = int(i);
        }
    }
    fruit_collision_valid_ = false;
    fruit_view_table_.clear();
}

void SimpleCanopyModel::clearFruitProbes() {
    removeFruitProbes([](uint) { return true; });
}

void SimpleCanopyModel::traceFruitTransmittance(const std::vector<vec3> &directions, int N_points, std::vector<float> &transmittance) {
    const size_t N = fruit_probes_.size();
    const size_t N_directions = directions.size();
    transmittance.assign(N * N_directions, 1.f);
    std::vector<size_t> traced;  // probes made from plant geometry
    for (size_t i = 0; i < N; ++i) {
        if (fruit_probes_[i].source_UUIDs.empty()) {
            std::fill(transmittance.begin() + i * N_directions, transmittance.begin() + (i + 1) * N_directions, fruit_probes_[i].fruit_transmittance);
        } else {
            traced.push_back(i);
        }
    }
    if (traced.empty() || fruit_occluder_UUIDs_.empty()) {
        return;
    }
    for (uint UUID : fruit_occluder_UUIDs_) {
        if (!context_ptr_->doesPrimitiveExist(UUID)) {
            helios_runtime_error("ERROR (SimpleCanopyModel): a fruit primitive (UUID " + std::to_string(UUID)
                                 + ") of a plant with fruit probes no longer exists. Clear the fruit probes and add them again after changing the fruit.");
        }
    }
    if (!fruit_collision_valid_) {
        fruit_collision_ = std::make_unique<CollisionDetection>(context_ptr_);
        fruit_collision_->disableMessages();
        fruit_collision_->buildBVH(fruit_occluder_UUIDs_);
        fruit_collision_valid_ = true;
    }
    vec3 occluder_min, occluder_max;
    context_ptr_->getPrimitiveBoundingBox(fruit_occluder_UUIDs_, occluder_min, occluder_max);

    // Under periodic boundaries, the fruit of the neighboring images: tracing from origin − offset against the
    // fruit is tracing from origin against the fruit shifted by +offset.
    std::vector<vec3> offsets{make_vec3(0.f, 0.f, 0.f)};
    if (lateral_bc_ == LateralBC::PERIODIC) {
        for (int n = -1; n <= 1; ++n) {
            for (int m = -1; m <= 1; ++m) {
                if (n != 0 || m != 0) {
                    offsets.push_back(make_vec3(float(n) * canopy_footprint_Lx_, float(m) * canopy_footprint_Ly_, 0.f));
                }
            }
        }
    }
    auto distanceToOccluders = [&](const vec3 &point) {
        const float dx = std::max({occluder_min.x - point.x, 0.f, point.x - occluder_max.x});
        const float dy = std::max({occluder_min.y - point.y, 0.f, point.y - occluder_max.y});
        const float dz = std::max({occluder_min.z - point.z, 0.f, point.z - occluder_max.z});
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    };

    for (size_t d = 0; d < N_directions; ++d) {
        const vec3 direction = directions[d];
        vec3 e1 = cross(direction, make_vec3(0.f, 0.f, 1.f));
        if (e1.magnitude() < 1e-3f) {
            e1 = cross(direction, make_vec3(1.f, 0.f, 0.f));
        }
        e1.normalize();
        const vec3 e2 = cross(direction, e1);

        // Rays from points on each fruit's projected disk, lifted to its surface facing the direction.
        struct Ray {
            size_t sample;  // traced probe index * N_points + point
            bool own_image; // traced against the unshifted fruit, where the probe's own primitives are skipped
            vec3 origin;
            float remaining;
        };
        std::vector<Ray> rays;
        for (size_t t = 0; t < traced.size(); ++t) {
            const FruitProbe &probe = fruit_probes_[traced[t]];
            const float radius = 0.5f * probe.diameter;
            for (int k = 0; k < N_points; ++k) {
                // Fibonacci points on the unit disk.
                const float rho = std::sqrt((float(k) + 0.5f) / float(N_points));
                const float angle = float(k) * 2.39996323f;
                const float u = rho * std::cos(angle), v = rho * std::sin(angle);
                const vec3 point = probe.position + radius * (u * e1 + v * e2) + radius * std::sqrt(std::max(0.f, 1.f - u * u - v * v)) * direction;
                for (size_t o = 0; o < offsets.size(); ++o) {
                    const vec3 origin = point - offsets[o];
                    if (distanceToOccluders(origin) <= fruit_shading_distance_) {
                        rays.push_back({t * size_t(N_points) + size_t(k), o == 0, origin, fruit_shading_distance_});
                    }
                }
            }
        }
        std::vector<char> blocked(traced.size() * size_t(N_points), 0);
        // A ray that meets its own fruit (a fruit is not exactly a sphere) continues past it.
        for (int pass = 0; pass < 8 && !rays.empty(); ++pass) {
            std::vector<CollisionDetection::RayQuery> queries;
            queries.reserve(rays.size());
            for (const Ray &ray : rays) {
                queries.emplace_back(ray.origin, direction, ray.remaining);
            }
            const std::vector<CollisionDetection::HitResult> hits = fruit_collision_->castRays(queries);
            std::vector<Ray> continuing;
            for (size_t r = 0; r < rays.size(); ++r) {
                if (!hits[r].hit) continue;
                const size_t t = rays[r].sample / size_t(N_points);
                auto it = fruit_probe_of_UUID_.find(hits[r].primitive_UUID);
                const bool own = rays[r].own_image && it != fruit_probe_of_UUID_.end() && it->second == int(traced[t]);
                if (!own) {
                    blocked[rays[r].sample] = 1;
                    continue;
                }
                const float step = hits[r].distance + 1e-4f * fruit_probes_[traced[t]].diameter;
                if (step < rays[r].remaining) {
                    continuing.push_back({rays[r].sample, true, rays[r].origin + step * direction, rays[r].remaining - step});
                }
            }
            rays = std::move(continuing);
        }
        for (size_t t = 0; t < traced.size(); ++t) {
            int unblocked = 0;
            for (int k = 0; k < N_points; ++k) {
                unblocked += blocked[t * size_t(N_points) + size_t(k)] ? 0 : 1;
            }
            transmittance[traced[t] * N_directions + d] = float(unblocked) / float(N_points);
        }
    }
}

void SimpleCanopyModel::computeFruitViews(const vec3 &sun_unit_hat, bool sun_up, float uniform_ground_radiance, const std::vector<float> *terrain_radiance,
                                          std::vector<float> &sun_visible, std::vector<float> &sun_fruit, std::vector<float> &sky, std::vector<float> &ground,
                                          std::vector<float> &leaves, std::vector<float> &neighbors) {
    const size_t N = fruit_probes_.size();
    const bool terrain = !terrain_UUIDs_.empty();
    const OpticalCrownSet set = buildOpticalCrownSet();
    for (const FruitProbe &probe : fruit_probes_) {
        if (envelopes_.find(envelopeKey(probe.plantID)) == envelopes_.end()) {
            helios_runtime_error("ERROR (SimpleCanopyModel): plant " + std::to_string(probe.plantID)
                                 + " has fruit probes but no crown envelope. Fit or set its envelope, or clear its fruit probes.");
        }
    }
    std::vector<vec3> positions(N);
    for (size_t i = 0; i < N; ++i) {
        positions[i] = fruit_probes_[i].position;
    }

    // Optical depth through the crowns from every probe along one direction, up to the terrain.
    std::vector<float> G(set.crowns.size());
    std::vector<double> tau(N);
    std::vector<float> distance;
    std::vector<int> terrain_index;
    auto trace = [&](const vec3 &direction) {
        for (size_t k = 0; k < set.crowns.size(); ++k) {
            G[k] = computeG(set.crowns[k].key, direction);
        }
        if (terrain) {
            castTerrainRays(positions, std::vector<vec3>(N, direction), distance, terrain_index);
        } else {
            distance.assign(N, std::numeric_limits<float>::infinity());
            terrain_index.assign(N, -1);
        }
#ifdef _OPENMP
#pragma omp parallel for
#endif
        for (int i = 0; i < int(N); ++i) {
            tau[i] = pointOpticalDepth(set, positions[i], direction, G.data(), distance[i]);
        }
    };

    // The sun: past the leaves with probability exp(−τ), on the part of the fruit other fruit do not hide.
    sun_visible.assign(N, 0.f);
    sun_fruit.assign(N, 0.f);
    if (sun_up) {
        trace(sun_unit_hat);
        for (size_t i = 0; i < N; ++i) {
            sun_visible[i] = std::isfinite(distance[i]) ? 0.f : float(std::exp(-tau[i]));
        }
        traceFruitTransmittance({sun_unit_hat}, 16, sun_fruit);
    }

    // Midpoint quadrature over the whole sphere of directions.
    const int N_zenith = 2 * diffuse_N_zenith_;
    const float d_theta = float(M_PI) / float(N_zenith);
    const float d_phi = float(2.0 * M_PI) / float(diffuse_N_azimuth_);
    std::vector<vec3> directions;
    std::vector<float> solid_angles;
    for (int it = 0; it < N_zenith; ++it) {
        const float theta = (float(it) + 0.5f) * d_theta;  // from the zenith
        for (int ip = 0; ip < diffuse_N_azimuth_; ++ip) {
            const float phi = (float(ip) + 0.5f) * d_phi;
            directions.push_back(make_vec3(std::sin(theta) * std::cos(phi), std::sin(theta) * std::sin(phi), std::cos(theta)));
            solid_angles.push_back(std::sin(theta) * d_theta * d_phi);
        }
    }
    // Shading by other fruit in each direction depends only on the geometry, so it is kept between runs.
    if (fruit_view_table_.size() != N * directions.size() || fruit_view_table_N_zenith_ != diffuse_N_zenith_ || fruit_view_table_N_azimuth_ != diffuse_N_azimuth_) {
        traceFruitTransmittance(directions, 4, fruit_view_table_);
        fruit_view_table_N_zenith_ = diffuse_N_zenith_;
        fruit_view_table_N_azimuth_ = diffuse_N_azimuth_;
    }

    // A sphere intercepts radiance L from a solid angle dΩ over its projected area, a quarter of its surface:
    // L·dΩ/4 per unit surface area. In each direction other fruit hide a fraction 1 − T_f of the fruit, and
    // beyond them the leaves a fraction 1 − exp(−τ) of the rest.
    sky.assign(N, 0.f);
    ground.assign(N, 0.f);
    leaves.assign(N, 0.f);
    neighbors.assign(N, 0.f);
    for (size_t q = 0; q < directions.size(); ++q) {
        const vec3 &direction = directions[q];
        const float solid_angle = solid_angles[q];
        trace(direction);
        for (size_t i = 0; i < N; ++i) {
            const float fruit_transmittance = fruit_view_table_[i * directions.size() + q];
            const float transmittance = float(std::exp(-tau[i]));
            // Unit exitance (sky of unit horizontal irradiance, leaves, other fruit) is radiance 1/π.
            neighbors[i] += 0.25f * solid_angle * (1.f - fruit_transmittance) / float(M_PI);
            leaves[i] += 0.25f * solid_angle * fruit_transmittance * (1.f - transmittance) / float(M_PI);
            const float open = 0.25f * solid_angle * fruit_transmittance * transmittance;
            if (terrain_index[i] >= 0) {
                const float radiance = (terrain_radiance != nullptr) ? (*terrain_radiance)[terrain_index[i]] : uniform_ground_radiance;
                ground[i] += open * radiance;
            } else if (direction.z > 0.f) {
                sky[i] += open / float(M_PI);
            } else if (!terrain) {
                ground[i] += open * uniform_ground_radiance;
            }
        }
    }
}

float SimpleCanopyModel::getCrownSunlitFraction_alt(uint plantID) const {
    auto it = crown_results_.find(plantID);
    if (it == crown_results_.end()) {
        helios_runtime_error("ERROR (SimpleCanopyModel::getCrownSunlitFraction_alt): plant ID "
                             + std::to_string(plantID)
                             + " has no result. Call run() first.");
    }
    const CrownResult &res = it->second;
    // Bailey 2025 Eq. 11: f_sun = f_abs / L_p.
    // Under the convention that Q0_direct is the perpendicular-to-sun flux above
    // the canopy (so Q_abs_direct = Q0_direct · S(θ_s) · P_l):
    //   f_abs   = Q_abs_direct / (Q0_horiz · A_ground_C)
    //           = Q_abs_direct / (Q0_direct · cos(θ_s) · A_ground_C)
    //           = S(θ_s) · P_l / (cos(θ_s) · A_ground_C)
    //   L_p     = G · LAI / cos(θ_s) = G · (leaf_area_total / A_ground) / cos(θ_s)
    //   f_sun   = f_abs / L_p = S(θ_s) · P_l / (G · leaf_area_total)
    // The cos(θ_s) factors in f_abs and L_p cancel, so this getter is independent
    // of the sun direction beyond what's already baked into S(θ_s) and P_l.
    const uint key = envelopeKey(plantID);
    auto env_it = envelopes_.find(key);
    if (env_it == envelopes_.end()) {
        return 0.f;
    }
    // A grouped plant's silhouette area is its leaf-area share of the group's, so divide
    // by its own leaf area.
    float leaf_area = env_it->second.leaf_area_total;
    auto group_it = group_members_.find(key);
    if (group_it != group_members_.end()) {
        for (const auto &member : group_it->second) {
            if (member.first == plantID) {
                leaf_area = member.second;
            }
        }
    }
    if (leaf_area <= 0.f || res.G <= 0.f) {
        return 1.f;
    }
    const float f_sun_alt = (res.silhouette_area * res.P_l)
                           / (res.G * leaf_area);
    return std::min(1.f, std::max(0.f, f_sun_alt));
}

std::vector<uint> SimpleCanopyModel::getPlantIDsWithResults() const {
    std::vector<uint> out;
    out.reserve(crown_results_.size());
    for (const auto &kv : crown_results_) {
        out.push_back(kv.first);
    }
    return out;
}

float SimpleCanopyModel::getCanopyAbsorbedPerGroundArea() const {
    return last_canopy_Q_abs_per_ground_;
}

float SimpleCanopyModel::getSilhouetteArea(uint plantID) const {
    auto it = path_length_.find(envelopeKey(plantID));
    if (it == path_length_.end()) {
        helios_runtime_error("ERROR (SimpleCanopyModel::getSilhouetteArea): plant ID "
                             + std::to_string(plantID)
                             + " has no path-length data. Call computePathLengthDistributions() first.");
    }
    return it->second.silhouette_area;
}
