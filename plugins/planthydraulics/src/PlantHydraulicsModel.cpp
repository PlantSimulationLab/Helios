/** \file "PlantHydraulicsModel.cpp" Primary source file for plant hydraulics plug-in.

Copyright (C) 2016-2026 Brian Bailey

    This library is free software; you can redistribute it and/or
    modify it under the terms of the GNU Lesser General Public
    License as published by the Free Software Foundation; either
    version 2.1 of the License, or (at your option) any later version.

    This library is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
    Lesser General Public License for more details.

    SPDX-License-Identifier: LGPL-2.1-or-later

*/

#include "PlantHydraulicsModel.h"
#include "unordered_set"

using namespace std;
using namespace helios;

std::vector<float> linspace(double begin, double end, int n) {
    std::vector<float> result;
    if (n <= 0)
        return result;
    if (n == 1) {
        result.emplace_back(static_cast<float>(begin));
        return result;
    }

    double step = (end - begin) / (n - 1);
    for (int i = 0; i < n; i++) {
        result.emplace_back(static_cast<float>(begin + i * step));
    }
    return result;
}

float invertPVCurve(const HydraulicCapacitance &coeffs, float leaf_water_potential) {
    // simple inverted map of relative water content w to water potential psi
    std::vector<float> wis = linspace(0.02, 1.0, 50);
    std::vector<vec2> points(wis.size());
    for (int wi = 0; wi < 50; wi++) {
        points.at(wi).y = wis.at(wi);
        points.at(wi).x = computeWaterPotential(coeffs, wis.at(wi));
    }
    float leaf_relative_water_content = interp1(points, leaf_water_potential);

    return leaf_relative_water_content;
}


float computeOsmoticPotential(const HydraulicCapacitance &coeffs, float relative_water_content) {
    float pi_o = coeffs.osmotic_potential_at_full_turgor; // MPa
    float w = relative_water_content; // -
    float pi = pi_o / w;
    return pi;
}

float computeTurgorPressure(const HydraulicCapacitance &coeffs, float relative_water_content) {
    float pi_o = coeffs.osmotic_potential_at_full_turgor; // MPa
    float w_tlp = coeffs.relative_water_content_at_turgor_loss; // -
    float epsilon = coeffs.cell_wall_elasticity_exponent; // -
    float w = relative_water_content; // -
    float P = -pi_o * powf(max(0.f, (w - w_tlp) / (1.f - w_tlp)), epsilon);
    return P;
}

float computeWaterPotential(const HydraulicCapacitance &coeffs, float relative_water_content) {
    float pi_o = coeffs.osmotic_potential_at_full_turgor; // MPa
    float w_tlp = coeffs.relative_water_content_at_turgor_loss; // -
    float epsilon = coeffs.cell_wall_elasticity_exponent; // -
    float w = relative_water_content; // -
    float P = -pi_o * powf(max(0.f, (w - w_tlp) / (1.f - w_tlp)), epsilon);
    float pi = pi_o / w;
    float psi = P + pi;
    return psi;
}

float computeWaterPotential(float turgor_presure, float osmotic_potential) {
    return min(turgor_presure + osmotic_potential, 0.f);
}

float computeConductance(const HydraulicConductance &coeffs, float water_potential, float temperature) {
    float psi = water_potential; // MPa
    float T = temperature; // K
    float Ksat = coeffs.saturated_conductance; // mol/m2/s/MPa
    float a = coeffs.potential_at_half_saturated; // MPa
    float b = coeffs.sensitivity; // -
    float K;
    if (a == 0.f || b == 0.f) {
        K = Ksat;
    } else {
        K = Ksat / (1.f + pow(fabs(psi / a), b));
    }

    if (coeffs.temperature_dependence) {
        K *= powf(T / 298.15f, 7.f);
    }

    if (std::isnan(K) || K < 0.f) {
        helios_runtime_error("ERROR (PlantHydraulicsModel): A hydraulic conductance evaluated to " + std::to_string(K) + " mol/m^2/s/MPa (saturated conductance " + std::to_string(Ksat) + " mol/m^2/s/MPa, water potential " + std::to_string(psi) +
                             " MPa, temperature " + std::to_string(T) + " K), but it must be a non-negative number. Check the root, stem, and leaf hydraulic conductances set in PlantHydraulicsModelCoefficients, and the primitive data the water potentials are computed from (e.g., \"latent_flux\").");
    }
    return K;
}

float computeCapacitance(const HydraulicCapacitance &coeffs, float relative_water_content) {
    float C = coeffs.fixed_constant_capacitance;
    float Wsat = coeffs.saturated_specific_water_content;
    if (C > 0.f) {
        return C; // mol/m2/MPa
    }
    float w = relative_water_content; // -
    float h = 0.001;
    float f0 = computeWaterPotential(coeffs, w - h);
    float f1 = computeWaterPotential(coeffs, w);
    float f2 = computeWaterPotential(coeffs, w + h);
    float dpsidw = (f2 - f0) / (2.f * h);
    C = Wsat / dpsidw; // mol/m2/MPa
    return C;
}

//! Driest relative water content the time-stepped leaf solution can reach
static constexpr float minimum_relative_water_content = 0.02f;

//! Advance the relative water content of a leaf by one implicit (backward Euler) step of its water balance
/**
 * Solves W_sat*(w_new - w)/dt = K_leaf(psi_new)*(psi_stem - psi_new) - E for w_new, where psi_new is the leaf water potential at w_new. An explicit step is unstable once it is longer than about twice the
 * leaf's time constant, W_sat/(K_leaf*dpsi/dw), which is a fraction of a second for a leaf of ordinary conductance; this step approaches the steady state of the leaf however long it is.
 *
 * The leaf dries or fills toward the first steady state in the direction it is moving. With a vulnerability curve there can be a second one, much drier, which is unstable; the solution is therefore searched
 * for outward from the present water content rather than over the whole range.
 * \return Relative water content at the end of the step
 */
static float advanceLeafWaterContent(const HydraulicConductance &conductance, const HydraulicCapacitance &capacitance, float relative_water_content, float stem_water_potential, float transpiration, float leaf_temperature, float dt) {
    const double step_factor = double(dt) / capacitance.saturated_specific_water_content;
    // Rate at which the leaf gains water (mol/m2/s) at a given relative water content
    auto netInflow = [&](double w) {
        const float turgor_pressure = computeTurgorPressure(capacitance, float(w));
        const float water_potential = computeWaterPotential(turgor_pressure, computeOsmoticPotential(capacitance, float(w)));
        return double(computeConductance(conductance, water_potential, leaf_temperature)) * (double(stem_water_potential) - water_potential) - transpiration;
    };

    const double w_start = relative_water_content;
    const double explicit_change = step_factor * netInflow(w_start);
    if (explicit_change == 0.) {
        return relative_water_content;
    }
    const double direction = (explicit_change > 0.) ? 1. : -1.;
    const double w_limit = (explicit_change > 0.) ? 1. : double(minimum_relative_water_content);
    const double range = std::fabs(w_limit - w_start);

    // Amount by which a change of the water content, taken in the direction the leaf is moving, exceeds what the inflow at its end supplies. It is negative at no change, and zero at the solution.
    auto excess = [&](double change) { return change - direction * step_factor * netInflow(w_start + direction * change); };

    // Search outward from a small change until the solution is passed
    double lower = 0.;
    double upper = std::min({range, std::fabs(explicit_change), 1e-5});
    while (upper < range && excess(upper) < 0.) {
        lower = upper;
        upper = std::min(range, 1.6 * upper);
    }
    if (upper >= range && excess(range) < 0.) {
        return float(w_limit); // full, or as dry as the model allows
    }
    while (upper - lower > 1e-8) {
        const double middle = 0.5 * (lower + upper);
        (excess(middle) < 0. ? lower : upper) = middle;
    }
    return float(w_start + direction * 0.5 * (lower + upper));
}

float computeCapacitance(const HydraulicCapacitance &coeffs) {
    float C = coeffs.fixed_constant_capacitance; // mol/m2/MPa
    if (C > 0.f) {
        return C;
    }

    helios_runtime_error("PlantHydraulicsModel::computeCapacitance Data fixed_constant_capacitance in HydraulicCapacitance not set for overloaded function computeCapacitance(). Set data value or provide relative_water_content and temperature to "
                         "computeCapacitance().");
    return 0; // never reaches here, but avoids compiler warning
}


PlantHydraulicsModel::PlantHydraulicsModel(helios::Context *a_context) {
    context = a_context;
}

void PlantHydraulicsModel::setModelCoefficients(const PlantHydraulicsModelCoefficients &modelcoefficients) {
    modelcoeffs = modelcoefficients;
    modelcoeffs_map.clear();
}

void PlantHydraulicsModel::setModelCoefficients(const PlantHydraulicsModelCoefficients &modelcoefficients, const std::vector<uint> &UUIDs) {
    for (uint UUID: UUIDs) {
        modelcoeffs_map[UUID] = modelcoefficients;
    }
}

void PlantHydraulicsModel::setModelCoefficientsFromLibrary(const std::string &species) {
    PlantHydraulicsModelCoefficients coeffs;
    coeffs = getModelCoefficientsFromLibrary(species);
    modelcoeffs = coeffs;
    modelcoeffs_map.clear();
}

void PlantHydraulicsModel::setModelCoefficientsFromLibrary(const std::string &species, const uint UUID) {
    PlantHydraulicsModelCoefficients coeffs;
    coeffs = getModelCoefficientsFromLibrary(species);
    modelcoeffs_map[UUID] = coeffs;
}

void PlantHydraulicsModel::setModelCoefficientsFromLibrary(const std::string &species, const std::vector<uint> &UUIDs) {
    PlantHydraulicsModelCoefficients coeffs;
    coeffs = getModelCoefficientsFromLibrary(species);
    for (uint UUID: UUIDs) {
        modelcoeffs_map[UUID] = coeffs;
    }
}


PlantHydraulicsModelCoefficients PlantHydraulicsModel::getModelCoefficientsFromLibrary(const std::string &species) {
    PlantHydraulicsModelCoefficients coeffs;
    bool defaultSpecies = false;
    const std::string &s = species;
    if (s == "Walnut" || s == "walnut") {
        coeffs.setLeafHydraulicCapacitance(-1.6386, 0.7683, 2.f);
    } else if (s == "PistachioFemale" || s == "pistachiofemale" || s == "pistachio_female" || s == "Pistachio_Female" || s == "Pistachio_female" || s == "pistachio" || s == "Pistachio") {
        coeffs.setLeafHydraulicCapacitance(-3.096, 0.7652, 2.f);
    } else if (s == "Elderberry" || s == "elderberry" || s == "blue_elderberry") {
        coeffs.setLeafHydraulicCapacitance(-2.011, 0.8135, 2.f);
    } else if (s == "Western_Redbud" || s == "western_redbud" || s == "Redbud" || s == "redbud") {
        coeffs.setLeafHydraulicCapacitance(-2.1963, 0.8872, 1.5);
    } else {
        std::cout << "WARNING (PlantHydraulicsModel::getModelCoefficientsFromLibrary): unknown species " << s << ". Returning default (Walnut)." << std::endl;
        defaultSpecies = true;
    }
    if (!defaultSpecies) {
        std::cout << "Returning Hydraulic Model Coefficients for " << s << std::endl;
    }
    return coeffs;
}


PlantHydraulicsModelCoefficients PlantHydraulicsModel::getModelCoefficients(uint UUID) {
    PlantHydraulicsModelCoefficients modelCoefficients = modelcoeffs_map[UUID];
    return modelCoefficients;
}

float PlantHydraulicsModel::getOrInitializePrimitiveData(uint UUID, const std::string &primitive_data_label, float default_value, bool message_flag) {
    float primitive_data;
    if (context->doesPrimitiveDataExist(UUID, primitive_data_label.c_str())) {
        context->getPrimitiveData(UUID, primitive_data_label.c_str(), primitive_data);
    } else {
        primitive_data = default_value;
        std::string message = "PlantHydraulicsModel::run: Primitive data " + primitive_data_label + " not found, using default value %f\n";
        if (message_flag)
            printf(message.c_str(), primitive_data);
    }
    return primitive_data;
}

int PlantHydraulicsModel::adjustTimestep(float time_step, float min_time_step, float max_time_step, float gradient, float gradient_upper_bound) {
    // Adpative Timestepper
    if (gradient > gradient_upper_bound) {
        time_step *= gradient_upper_bound / gradient; // Reduce timestep if gradient too large
    } else if (gradient < gradient_upper_bound * 0.1) {
        time_step *= 1.1; // Increase timestep if gradient is small
    }

    time_step = std::max(min_time_step, std::min(time_step, max_time_step));
    return int(time_step);
}

void PlantHydraulicsModel::updateRootAndStemWaterPotentialsOfPlant(const std::vector<uint> &UUIDs, int timespan, int timestep) {
    float canopy_transpiration, K_root, K_stem, K_leaf, C_root, C_stem, leaf_water_potential, leaf_transpiration, leaf_temperature, J11, J12, J21, J22, F1, F2, det, delta_psi, delta_psi_root, delta_psi_stem;

    int plantID = getPlantID(UUIDs);

    if (soilWaterPotentialsByPlantID.find(plantID) == soilWaterPotentialsByPlantID.end()) {
        soilWaterPotentialsByPlantID[plantID] = -0.001;
    }

    if (stemWaterPotentialsByPlantID.find(plantID) == stemWaterPotentialsByPlantID.end()) {
        stemWaterPotentialsByPlantID[plantID] = -0.001;
    }

    if (rootWaterPotentialsByPlantID.find(plantID) == rootWaterPotentialsByPlantID.end()) {
        rootWaterPotentialsByPlantID[plantID] = -0.001;
    }


    float soil_water_potential = soilWaterPotentialsByPlantID.at(plantID);
    float stem_water_potential = stemWaterPotentialsByPlantID.at(plantID);
    float root_water_potential = rootWaterPotentialsByPlantID.at(plantID);
    bool steadystate = true;
    if (timespan != 0) {
        steadystate = false;
    }
    float stem_temperature = getOrInitializePrimitiveData(UUIDs.front(), "air_temperature", 298.15f, false);
    float root_temperature = stem_temperature - 5.f;

    // Plant-level transpiration is the leaf-area-weighted MEAN of the per-leaf latent flux (W/m^2), consistent with the
    // per-unit-leaf-area hydraulic conductances (mol/m^2/s/MPa). Using the area-weighted sum (W) would make the stem and
    // root water potential drops scale with the total leaf area of the plant.
    context->calculatePrimitiveDataAreaWeightedMean(UUIDs, "latent_flux", canopy_transpiration); // W/m^2
    canopy_transpiration /= 44000.f; // W/m^2 -> mol/m^2/s

    // Steady State Solution is assumed if time step is not specified/equal to 0.f
    if (steadystate) {
        K_root = computeConductance(modelcoeffs.RootHydraulicConductance, root_water_potential, root_temperature);
        K_stem = computeConductance(modelcoeffs.StemHydraulicConductance, stem_water_potential, stem_temperature);
        root_water_potential = soil_water_potential - canopy_transpiration / K_root;
        stem_water_potential = root_water_potential - canopy_transpiration / K_stem;

        rootWaterPotentialsByPlantID.at(plantID) = root_water_potential;
        stemWaterPotentialsByPlantID.at(plantID) = stem_water_potential;
    } else {
        // Non-steady-state solution
        if (timestep <= 0) {
            helios_runtime_error("ERROR (PlantHydraulicsModel::run): The timestep must be greater than zero for a time-stepped simulation (timespan > 0), but a timestep of " + std::to_string(timestep) + " seconds was given.");
        }
        float dt_min = 10;
        float dt_max = 500.0;
        float delta_psi_max = 0.01;
        int max_iter = 100;
        float tol = 1e-5;
        // The step size starts at the given timestep and is then adapted. Time advances by the step actually integrated, and the
        // last step is shortened to end exactly at the timespan.
        float adaptive_dt = float(timestep);
        float elapsed_time = 0.f;
        while (elapsed_time < float(timespan)) {
            const float dt = std::min(adaptive_dt, float(timespan) - elapsed_time);
            // Forward Euler
            //  Fin = K_root * (soil_water_potential - root_water_potential);
            //  Fout = K_stem * (root_water_potential - stem_water_potential);
            //  delta_psi_root = dt / C_root * (Fin - Fout);
            //  root_water_potential += delta_psi_root;
            //
            //  Fin = K_stem * (root_water_potential - stem_water_potential);
            //  Fout = canopy_transpiration;
            //  delta_psi_stem = dt / C_stem * (Fin - Fout);
            //  stem_water_potential += delta_psi_stem;

            // Backward Euler
            float root_water_potential_new = root_water_potential;
            float stem_water_potential_new = stem_water_potential;

            for (int iter = 0; iter < max_iter; ++iter) {
                K_root = computeConductance(modelcoeffs.RootHydraulicConductance, root_water_potential, root_temperature);
                C_root = computeCapacitance(modelcoeffs.RootHydraulicCapacitance);
                K_stem = computeConductance(modelcoeffs.StemHydraulicConductance, stem_water_potential, stem_temperature);
                C_stem = computeCapacitance(modelcoeffs.StemHydraulicCapacitance);

                // F  : C psi/dt = Fin - Fout = Kpsi/dx - Kpsi/dx
                // F1 : C_root dpsi_root/dt = K_root(psi_soil-psi_root) - K_stem(psi_root-psi_stem)
                // F2:  C_stem dpsi_stem/dt = K_stem(psi_root-psi_stem) - E

                // Residuals (F)
                F1 = C_root / dt * (root_water_potential_new - root_water_potential) - K_root * (soil_water_potential - root_water_potential_new) + K_stem * (root_water_potential_new - stem_water_potential_new);

                F2 = C_stem / dt * (stem_water_potential_new - stem_water_potential) - K_stem * (root_water_potential_new - stem_water_potential_new) + canopy_transpiration;

                // Jacobian (partial F / partial psi)
                J11 = C_root / dt + K_root + K_stem;
                J12 = -K_stem;
                J21 = -K_stem;
                J22 = C_stem / dt + K_stem;

                // delta psi = inv(J) * -F
                // inv(J) = 1/det(J) * [J22 -J12; -J21 J11]
                // delta psi = 1/det(J) * [J22 -J12; -J21 J11] * [-F1 -F2]
                det = J11 * J22 - J12 * J21;
                delta_psi_root = (-F1 * J22 + -F2 * -J12) / det;
                delta_psi_stem = (-F1 * -J21 + -F2 * J11) / det;

                root_water_potential_new += delta_psi_root;
                stem_water_potential_new += delta_psi_stem;

                if (fabs(delta_psi_root) < tol && fabs(delta_psi_stem) < tol) {
                    break;
                }
            }

            delta_psi = max(fabs(root_water_potential_new - root_water_potential), fabs(stem_water_potential_new - stem_water_potential));

            root_water_potential = root_water_potential_new;
            stem_water_potential = stem_water_potential_new;

            elapsed_time += dt;

            // Adaptive timestepper: reduce the next step if the change was large, increase it if the change was small
            adaptive_dt = float(adjustTimestep(adaptive_dt, dt_min, dt_max, delta_psi, delta_psi_max));
        }

        rootWaterPotentialsByPlantID.at(plantID) = root_water_potential;
        stemWaterPotentialsByPlantID.at(plantID) = stem_water_potential;
    }
}

void PlantHydraulicsModel::updateLeafWaterPotentialsOfPlant(const std::vector<uint> &UUIDs, int timespan, int timestep) {
    float K_leaf, leaf_water_potential, leaf_transpiration, leaf_relative_water_content, leaf_temperature, leaf_osmotic_content, leaf_area, C_leaf, leaf_water_potential_old, stem_water_potential, leaf_turgor_pressure, leaf_osmotic_potential,
            delta_psi, root_water_potential;
    float default_leaf_osmotic_content = 0.2; // mol/m2
    bool steadystate = (timespan == 0);
    float dt_min = 10;
    float dt_max = 500.0;
    float delta_psi_max = 0.01;
    float lambdaw = 44000.f;

    // Root and stem conductances of the plant, at its current root and stem water potentials and the same temperatures as in updateRootAndStemWaterPotentialsOfPlant(), for the whole-plant
    // (soil-to-leaf) conductance K_plant of each leaf
    const bool write_plant_conductance = plantConductanceOutputRequested() && !UUIDs.empty();
    float K_root_plant = 0.f, K_stem_plant = 0.f, soil_water_potential_plant = 0.f;
    bool write_soil_water_potential = false; // only a soil water potential set with setSoilWaterPotentialOfPlant(), so that a value set directly as primitive data is not replaced by the placeholder
    if (write_plant_conductance) {
        const int plantID = getPlantID(UUIDs.front());
        const float stem_temperature = getOrInitializePrimitiveData(UUIDs.front(), "air_temperature", 298.15f, false);
        const float root_temperature = stem_temperature - 5.f;
        K_root_plant = computeConductance(modelcoeffs.RootHydraulicConductance, rootWaterPotentialsByPlantID.at(plantID), root_temperature);
        K_stem_plant = computeConductance(modelcoeffs.StemHydraulicConductance, stemWaterPotentialsByPlantID.at(plantID), stem_temperature);
        soil_water_potential_plant = soilWaterPotentialsByPlantID.at(plantID);
        write_soil_water_potential = soilWaterPotentialSetByUser.count(plantID) > 0;
    }

    if (steadystate) {
        for (uint i = 0; i < UUIDs.size(); i++) {
            auto it = modelcoeffs_map.find(UUIDs.at(i));
            const PlantHydraulicsModelCoefficients &coeffs = (it == modelcoeffs_map.end()) ? modelcoeffs : it->second;

            stem_water_potential = stemWaterPotentialsByPlantID.at(getPlantID(UUIDs.at(i)));
            leaf_water_potential = getOrInitializePrimitiveData(UUIDs.at(i), "water_potential", -0.001, false);
            leaf_transpiration = getOrInitializePrimitiveData(UUIDs.at(i), "latent_flux", 0.f, false);
            leaf_temperature = getOrInitializePrimitiveData(UUIDs.at(i), "temperature", 300.f, false);
            leaf_transpiration /= lambdaw; // W/m2 -> mol/m2/s
            K_leaf = computeConductance(coeffs.LeafHydraulicConductance, leaf_water_potential, leaf_temperature);
            leaf_water_potential = stem_water_potential - leaf_transpiration / K_leaf;

            leaf_relative_water_content = invertPVCurve(coeffs.LeafHydraulicCapacitance, leaf_water_potential);
            leaf_relative_water_content = helios::clamp(leaf_relative_water_content, 0.02f, 1.f);
            leaf_turgor_pressure = computeTurgorPressure(coeffs.LeafHydraulicCapacitance, leaf_relative_water_content);
            leaf_osmotic_potential = leaf_water_potential - leaf_turgor_pressure;

            context->setPrimitiveData(UUIDs.at(i), "water_potential", leaf_water_potential);
            context->setPrimitiveData(UUIDs.at(i), "turgor_pressure", leaf_turgor_pressure);
            context->setPrimitiveData(UUIDs.at(i), "osmotic_potential", leaf_osmotic_potential);
            context->setPrimitiveData(UUIDs.at(i), "relative_water_content", leaf_relative_water_content);
            if (write_plant_conductance) {
                context->setPrimitiveData(UUIDs.at(i), "plant_hydraulic_conductance", computePlantConductance(K_root_plant, K_stem_plant, K_leaf));
                if (write_soil_water_potential) {
                    context->setPrimitiveData(UUIDs.at(i), "soil_water_potential", soil_water_potential_plant);
                }
            }
        }
    } else {
        // Non-steady-state
        if (timestep <= 0) {
            helios_runtime_error("ERROR (PlantHydraulicsModel::run): The timestep must be greater than zero for a time-stepped simulation (timespan > 0), but a timestep of " + std::to_string(timestep) + " seconds was given.");
        }
        for (uint i = 0; i < UUIDs.size(); i++) {
            auto it = modelcoeffs_map.find(UUIDs.at(i));
            const PlantHydraulicsModelCoefficients &coeffs = (it == modelcoeffs_map.end()) ? modelcoeffs : it->second;

            leaf_transpiration = getOrInitializePrimitiveData(UUIDs.at(i), "latent_flux", 0.f, false);
            leaf_temperature = getOrInitializePrimitiveData(UUIDs.at(i), "temperature", 300.f, false);
            leaf_osmotic_content = getOrInitializePrimitiveData(UUIDs.at(i), "osmotic_content", default_leaf_osmotic_content, false);
            leaf_relative_water_content = getOrInitializePrimitiveData(UUIDs.at(i), "relative_water_content", 1.0f, false);
            leaf_water_potential = getOrInitializePrimitiveData(UUIDs.at(i), "water_potential", -0.001, false);
            stem_water_potential = stemWaterPotentialsByPlantID.at(getPlantID(UUIDs.at(i)));

            leaf_transpiration /= 44000.f; // W/m2 to mol/m2/s
            // The step size starts at the given timestep for every leaf and is then adapted. Time advances by the step actually
            // integrated, and the last step is shortened to end exactly at the timespan.
            float adaptive_dt = float(timestep);
            float elapsed_time = 0.f;
            leaf_relative_water_content = helios::clamp(leaf_relative_water_content, minimum_relative_water_content, 1.f);
            while (elapsed_time < float(timespan)) {
                const float dt = std::min(adaptive_dt, float(timespan) - elapsed_time);
                leaf_water_potential_old = leaf_water_potential;
                const float relative_water_content_old = leaf_relative_water_content;
                leaf_relative_water_content = advanceLeafWaterContent(coeffs.LeafHydraulicConductance, coeffs.LeafHydraulicCapacitance, leaf_relative_water_content, stem_water_potential, leaf_transpiration, leaf_temperature, dt);
                leaf_turgor_pressure = computeTurgorPressure(coeffs.LeafHydraulicCapacitance, leaf_relative_water_content);
                leaf_osmotic_potential = computeOsmoticPotential(coeffs.LeafHydraulicCapacitance, leaf_relative_water_content);
                leaf_water_potential = computeWaterPotential(leaf_turgor_pressure, leaf_osmotic_potential);
                // printf("pi: %f + P: %f = %f\n",leaf_osmotic_potential,leaf_turgor_pressure,leaf_water_potential);
                delta_psi = fabs(leaf_water_potential - leaf_water_potential_old);

                // The stem water potential and the transpiration are held through the run, so a leaf that no longer changes over a step has settled for the rest of it
                if (leaf_relative_water_content == relative_water_content_old) {
                    break;
                }

                elapsed_time += dt;
                adaptive_dt = float(adjustTimestep(adaptive_dt, dt_min, dt_max, delta_psi, delta_psi_max));
            }
            K_leaf = computeConductance(coeffs.LeafHydraulicConductance, leaf_water_potential, leaf_temperature); // mol/m2/s/MPa
            C_leaf = computeCapacitance(coeffs.LeafHydraulicCapacitance, leaf_relative_water_content); // mol/m2/MPa

            context->setPrimitiveData(UUIDs.at(i), "turgor_pressure", leaf_turgor_pressure);
            context->setPrimitiveData(UUIDs.at(i), "osmotic_potential", leaf_osmotic_potential);
            context->setPrimitiveData(UUIDs.at(i), "relative_water_content", leaf_relative_water_content);
            context->setPrimitiveData(UUIDs.at(i), "water_potential", leaf_water_potential);
            if (OutputConductance) {
                context->setPrimitiveData(UUIDs.at(i), "hydraulic_conductance", K_leaf);
            }
            if (OutputCapacitance) {
                context->setPrimitiveData(UUIDs.at(i), "hydraulic_capacitance", C_leaf);
            }
            if (write_plant_conductance) {
                context->setPrimitiveData(UUIDs.at(i), "plant_hydraulic_conductance", computePlantConductance(K_root_plant, K_stem_plant, K_leaf));
                if (write_soil_water_potential) {
                    context->setPrimitiveData(UUIDs.at(i), "soil_water_potential", soil_water_potential_plant);
                }
            }
        }
    }
}

void PlantHydraulicsModel::outputConductancePrimitiveData(bool toggle) {
    OutputConductance = toggle;
}

void PlantHydraulicsModel::outputPlantConductancePrimitiveData(bool toggle) {
    OutputPlantConductance = toggle;
}

bool PlantHydraulicsModel::plantConductanceOutputRequested() const {
    if (OutputPlantConductance) {
        return true;
    }
    if (context->doesGlobalDataExist("buckley2026_stomatal_model_enabled") && context->getGlobalDataType("buckley2026_stomatal_model_enabled") == helios::HELIOS_TYPE_INT) {
        int buckley_enabled = 0;
        context->getGlobalData("buckley2026_stomatal_model_enabled", buckley_enabled);
        return buckley_enabled == 1;
    }
    return false;
}

float PlantHydraulicsModel::computePlantConductance(float K_root, float K_stem, float K_leaf) {
    // computeConductance() has already rejected negative and NaN conductances
    if (K_root == 0.f || K_stem == 0.f || K_leaf == 0.f) {
        return 0.f; // a closed element in the soil-to-leaf path
    }
    return 1.f / (1.f / K_root + 1.f / K_stem + 1.f / K_leaf);
}

void PlantHydraulicsModel::outputCapacitancePrimitiveData(bool toggle) {
    OutputCapacitance = toggle;
}

void PlantHydraulicsModel::groupPrimitivesIntoPlantObject(const std::vector<uint> &UUIDs) {
    if (!UUIDs.empty()) {
        bool found = false;
        for (auto UUID: UUIDs) {
            uint parentID = context->getPrimitiveParentObjectID(UUID);
            if (parentID != 0u && context->doesObjectDataExist(parentID, "plantID")) {
                std::stringstream ss;
                ss << "(PlantHydraulicsModel::groupPrimitivesIntoPlantObject): UUID " << UUID << " already has parent object data 'plantID'; cannot re-group into new plant object.";
                helios_runtime_error(ss.str());
            }
        }

        int plantID = context->addPolymeshObject(UUIDs);
        context->setPrimitiveData(UUIDs, "plantID", plantID);
    }
}

int PlantHydraulicsModel::getPlantID(uint UUID) {
    int plantID;
    bool found = false;
    uint parentID = context->getPrimitiveParentObjectID(UUID);

    if (parentID != 0u && context->doesObjectDataExist(parentID, "plantID")) {
        context->getObjectData(parentID, "plantID", plantID);
        found = true;
    } else if (context->doesPrimitiveDataExist(UUID, "plantID")) {
        context->getPrimitiveData(UUID, "plantID", plantID);
        found = true;
    }

    if (!found) {
        std::stringstream ss;
        ss << "(PlantHydraulicsModel::getPlantID): UUID " << UUID << " has no parent object data or primitive data 'plantID'.";
        helios_runtime_error(ss.str());
    }

    return plantID;
}

int PlantHydraulicsModel::getPlantID(const std::vector<uint> &UUIDs) {
    if (UUIDs.empty()) {
        helios_runtime_error("ERROR (PlantHydraulicsModel::getPlantID): the list of primitive UUIDs is empty, so there is no plant to look up.");
    }
    int plantIDfront;
    int plantIDback;
    int plantID;
    plantIDfront = getPlantID(UUIDs.front());
    plantIDback = getPlantID(UUIDs.back());
    if (plantIDfront == plantIDback) {
        plantID = plantIDfront;
        return plantID;
    }

    std::stringstream ss;
    ss << "(PlantHydraulicsModel::getPlantID): UUIDs do not share the same plantID. First primitive plantID: " << plantIDfront << ", last primitive plantID: " << plantIDback << ".";
    helios_runtime_error(ss.str());
    return 0; // This should never be reached, but avoids compiler warning
}

std::vector<uint> PlantHydraulicsModel::getPrimitivesByPlantID(const int plantID) {
    std::vector<uint> leafUUIDs;

    // From object data
    auto allUUIDs = context->getAllUUIDs();
    auto objectIDs = context->getUniquePrimitiveParentObjectIDs(allUUIDs);

    for (uint objID: objectIDs) {
        if (objID != 0u && context->doesObjectDataExist(objID, "plantID")) {
            int objPlantID;
            context->getObjectData(objID, "plantID", objPlantID);
            if (objPlantID == plantID) {
                auto objectUUIDs = context->getObjectPrimitiveUUIDs(objID);
                leafUUIDs.insert(leafUUIDs.end(), objectUUIDs.begin(), objectUUIDs.end());
            }
        }
    }

    // From primitive data
    for (uint UUID: allUUIDs) {
        if (context->doesPrimitiveDataExist(UUID, "plantID")) {
            int primPlantID;
            context->getPrimitiveData(UUID, "plantID", primPlantID);
            if (primPlantID == plantID) {
                leafUUIDs.push_back(UUID);
            }
        }
    }

    // Deduplicate UUIDs
    std::sort(leafUUIDs.begin(), leafUUIDs.end());
    auto it = std::unique(leafUUIDs.begin(), leafUUIDs.end());
    leafUUIDs.erase(it, leafUUIDs.end());

    return leafUUIDs;
}

std::map<int, std::vector<uint>> PlantHydraulicsModel::getPrimitivesByPlantIDs(const std::vector<int> &plantIDs) {
    std::map<int, std::vector<uint>> byPlant;
    for (int plantID: plantIDs)
        byPlant[plantID];

    // Same sources as getPrimitivesByPlantID(), but one pass over the Context for all plants
    auto allUUIDs = context->getAllUUIDs();
    auto objectIDs = context->getUniquePrimitiveParentObjectIDs(allUUIDs);
    for (uint objID: objectIDs) {
        if (objID != 0u && context->doesObjectDataExist(objID, "plantID")) {
            int objPlantID;
            context->getObjectData(objID, "plantID", objPlantID);
            auto it = byPlant.find(objPlantID);
            if (it != byPlant.end()) {
                auto objectUUIDs = context->getObjectPrimitiveUUIDs(objID);
                it->second.insert(it->second.end(), objectUUIDs.begin(), objectUUIDs.end());
            }
        }
    }
    for (uint UUID: allUUIDs) {
        if (context->doesPrimitiveDataExist(UUID, "plantID")) {
            int primPlantID;
            context->getPrimitiveData(UUID, "plantID", primPlantID);
            auto it = byPlant.find(primPlantID);
            if (it != byPlant.end())
                it->second.push_back(UUID);
        }
    }
    for (auto &kv: byPlant) {
        std::sort(kv.second.begin(), kv.second.end());
        kv.second.erase(std::unique(kv.second.begin(), kv.second.end()), kv.second.end());
    }
    return byPlant;
}

std::vector<int> PlantHydraulicsModel::getUniquePlantIDs(const std::vector<uint> &UUIDs) {
    std::vector<int> plantIDs;
    int plantID;

    for (auto UUID: UUIDs) {
        bool found = false;
        uint parentID = context->getPrimitiveParentObjectID(UUID);

        if (parentID != 0u && context->doesObjectDataExist(parentID, "plantID")) {
            context->getObjectData(parentID, "plantID", plantID);
            found = true;
        } else if (context->doesPrimitiveDataExist(UUID, "plantID")) {
            context->getPrimitiveData(UUID, "plantID", plantID);
            found = true;
        }

        if (!found) {
            std::stringstream ss;
            ss << "(PlantHydraulicsModel::getUniquePlantIDs): UUID " << UUID << " has no parent object data or primitive data 'plantID'.";
            helios_runtime_error(ss.str());
        }

        if (std::find(plantIDs.begin(), plantIDs.end(), plantID) == plantIDs.end()) {
            plantIDs.emplace_back(plantID);
        }
    }

    return plantIDs;
}

float PlantHydraulicsModel::getStemWaterPotential(uint UUID) {
    uint plantID = getPlantID(UUID);
    return stemWaterPotentialsByPlantID.at(plantID);
}

float PlantHydraulicsModel::getStemWaterPotential(const std::vector<uint> &UUIDs) {
    uint plantID = getPlantID(UUIDs);
    return stemWaterPotentialsByPlantID.at(plantID);
}

float PlantHydraulicsModel::getStemWaterPotentialOfPlant(uint plantID) {
    return stemWaterPotentialsByPlantID.at(plantID);
}

float PlantHydraulicsModel::getRootWaterPotential(uint UUID) {
    uint plantID = getPlantID(UUID);
    return rootWaterPotentialsByPlantID.at(plantID);
}

float PlantHydraulicsModel::getRootWaterPotential(const std::vector<uint> &UUIDs) {
    uint plantID = getPlantID(UUIDs);
    return rootWaterPotentialsByPlantID.at(plantID);
}


float PlantHydraulicsModel::getRootWaterPotentialOfPlant(uint plantID) {
    return rootWaterPotentialsByPlantID.at(plantID);
}

float PlantHydraulicsModel::getSoilWaterPotential(uint UUID) {
    uint plantID = getPlantID(UUID);
    return soilWaterPotentialsByPlantID.at(plantID);
}

float PlantHydraulicsModel::getSoilWaterPotential(const std::vector<uint> &UUIDs) {
    uint plantID = getPlantID(UUIDs);
    return soilWaterPotentialsByPlantID.at(plantID);
}

float PlantHydraulicsModel::getSoilWaterPotentialOfPlant(uint plantID) {
    return soilWaterPotentialsByPlantID.at(plantID);
}

void PlantHydraulicsModel::setSoilWaterPotentialOfPlant(uint plantID, float soil_water_potential) {
    soilWaterPotentialsByPlantID[plantID] = soil_water_potential;
    soilWaterPotentialSetByUser.insert(plantID);
}

std::vector<uint> PlantHydraulicsModel::getPrimitivesWithoutPlantID(std::vector<uint> UUIDs) {
    std::vector<uint> PrimitivesWithoutPlantID;

    for (auto UUID: UUIDs) {
        bool found = false;
        uint parentID = context->getPrimitiveParentObjectID(UUID);

        if (parentID != 0u && context->doesObjectDataExist(parentID, "plantID")) {
            found = true;
        } else if (context->doesPrimitiveDataExist(UUID, "plantID")) {
            found = true;
        }

        if (!found) {
            PrimitivesWithoutPlantID.emplace_back(UUID);
        }
    }
    return PrimitivesWithoutPlantID;
}

void PlantHydraulicsModel::run(int timespan, int timestep) {
    auto UUIDs = context->getAllUUIDs();

    groupPrimitivesIntoPlantObject(getPrimitivesWithoutPlantID(UUIDs));

    plantIDs = getUniquePlantIDs(UUIDs);

    const auto byPlant = getPrimitivesByPlantIDs(plantIDs);
    for (int plantID: plantIDs) {
        const std::vector<uint> &leavesOfPlant = byPlant.at(plantID);
        updateRootAndStemWaterPotentialsOfPlant(leavesOfPlant, timespan, timestep);
        updateLeafWaterPotentialsOfPlant(leavesOfPlant, timespan, timestep);
    }

    plantIDs.clear();
}

void PlantHydraulicsModel::run(const uint UUID, int timespan, int timestep) {
    std::vector<uint> leavesOfPlant = {UUID};
    groupPrimitivesIntoPlantObject(leavesOfPlant);
    plantIDs = getUniquePlantIDs({UUID});


    updateRootAndStemWaterPotentialsOfPlant(leavesOfPlant, timespan, timestep);
    updateLeafWaterPotentialsOfPlant(leavesOfPlant, timespan, timestep);

    plantIDs.clear();
}

void PlantHydraulicsModel::run(const std::vector<uint> &UUIDs, int timespan, int timestep) {
    if (UUIDs.empty()) {
        std::cout << "(PlantHydraulicsModel::run): UUIDs is empty. Exiting. " << std::endl;
        return;
    }
    groupPrimitivesIntoPlantObject(getPrimitivesWithoutPlantID(UUIDs));

    plantIDs = getUniquePlantIDs(UUIDs);

    const auto byPlant = getPrimitivesByPlantIDs(plantIDs); // one Context pass for all plants (was one per plant)
    for (int plantID: plantIDs) {
        const std::vector<uint> &leavesOfPlant = byPlant.at(plantID);
        updateRootAndStemWaterPotentialsOfPlant(leavesOfPlant, timespan, timestep);
        updateLeafWaterPotentialsOfPlant(leavesOfPlant, timespan, timestep);
    }

    plantIDs.clear();
}

std::vector<std::vector<std::vector<float>>> PlantHydraulicsModel::meshgrid(const std::vector<float> &x, const std::vector<float> &y) {
    std::vector<std::vector<float>> xGrid;
    std::vector<std::vector<float>> yGrid;
    size_t nx = x.size();
    size_t ny = y.size();

    xGrid.resize(ny, std::vector<float>(nx));
    yGrid.resize(ny, std::vector<float>(nx));

    for (size_t i = 0; i < ny; ++i) {
        for (size_t j = 0; j < nx; ++j) {
            xGrid[i][j] = x[j];
            yGrid[i][j] = y[i];
        }
    }
    return {xGrid, yGrid};
}
