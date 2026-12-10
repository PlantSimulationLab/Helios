/** \file "NitrogenModel.cpp" Nitrogen model calculations for the PlantArchitecture plugin.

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

#include "PlantArchitecture.h"

using namespace helios;

namespace {

    //! Nitrogen one leaf wants this timestep (g N), with what is needed to turn it into a per-area change
    struct LeafNitrogenDemand {
        Shoot *shoot;
        uint leaf_objID;
        float area; //!< one-sided leaf area (m^2)
        float demand_gN;
    };

    //! Share the plant's available pool across a set of leaves in proportion to their demand
    /**
     * \return The fraction of the leaves' combined demand that the pool covered (1 when there was no demand).
     */
    float supplyLeafDemand(PlantInstance &plant, const std::vector<LeafNitrogenDemand> &leaves, float total_demand_gN) {
        if (total_demand_gN <= 0) {
            return 1.f;
        }
        const float supplied_gN = std::min(total_demand_gN, std::max(0.f, plant.available_nitrogen_pool_gN));
        const float fraction_supplied = supplied_gN / total_demand_gN;
        for (const LeafNitrogenDemand &leaf: leaves) {
            leaf.shoot->leaf_nitrogen_gN_m2[leaf.leaf_objID] += fraction_supplied * leaf.demand_gN / leaf.area;
        }
        plant.available_nitrogen_pool_gN -= supplied_gN;
        return fraction_supplied;
    }

    //! Nitrogen per area (g N/m^2) a senescing leaf is shed with: what it held above the minimum when senescence began, less the resorbed fraction
    float senescentLeafFinalNitrogen(const NitrogenParameters &N_params, float N_area_at_onset) {
        if (N_area_at_onset <= N_params.minimum_leaf_N_area) {
            return N_area_at_onset;
        }
        return N_params.minimum_leaf_N_area + (1.f - N_params.leaf_remobilization_efficiency) * (N_area_at_onset - N_params.minimum_leaf_N_area);
    }

    //! Whether the leaves on one petiole of a phytomer are still expanding toward full size
    bool leavesStillExpanding(const Phytomer &phytomer, uint petiole_index) {
        return petiole_index < phytomer.current_leaf_scale_factor.size() && phytomer.current_leaf_scale_factor.at(petiole_index) < 1.f;
    }

    //! Saturating response, from 0 in darkness toward 1 in bright light, of leaf protein synthesis to the PAR a leaf absorbs per day (Pao et al. 2019)
    float leafLightSaturation(const NitrogenParameters &N_params, float daily_PAR_mol_m2_d) {
        const float Q = std::max(0.f, daily_PAR_mol_m2_d);
        return Q / (Q + N_params.leaf_N_light_half_saturation);
    }

    //! Nitrogen per area (g N/m^2) a leaf builds toward at a running mean absorbed PAR per day: minimum_leaf_N_area in darkness, approaching target_leaf_N_area in bright light
    float lightNitrogenTarget(const NitrogenParameters &N_params, float mean_daily_PAR_mol_m2_d) {
        return N_params.minimum_leaf_N_area + (N_params.target_leaf_N_area - N_params.minimum_leaf_N_area) * leafLightSaturation(N_params, mean_daily_PAR_mol_m2_d);
    }

    //! Reject light-dependent leaf nitrogen parameters that cannot describe a plant
    void validateLightNitrogenParameters(const NitrogenParameters &N_params, uint plantID) {
        const std::string plant = " for plant " + std::to_string(plantID) + ".";
        if (!(N_params.leaf_N_light_half_saturation > 0)) {
            helios_runtime_error("ERROR (PlantArchitecture::advanceTime): NitrogenParameters::leaf_N_light_half_saturation (" + std::to_string(N_params.leaf_N_light_half_saturation) + ") must be positive" + plant);
        }
        if (!(N_params.leaf_light_history_time_constant > 0)) {
            helios_runtime_error("ERROR (PlantArchitecture::advanceTime): NitrogenParameters::leaf_light_history_time_constant (" + std::to_string(N_params.leaf_light_history_time_constant) + ") must be positive" + plant);
        }
        if (!(N_params.leaf_N_shade_export_rate >= 0)) {
            helios_runtime_error("ERROR (PlantArchitecture::advanceTime): NitrogenParameters::leaf_N_shade_export_rate (" + std::to_string(N_params.leaf_N_shade_export_rate) + ") must be non-negative" + plant);
        }
        if (!(N_params.minimum_leaf_N_area >= 0) || !(N_params.target_leaf_N_area >= N_params.minimum_leaf_N_area)) {
            helios_runtime_error("ERROR (PlantArchitecture::advanceTime): with NitrogenParameters::light_dependent_leaf_N, target_leaf_N_area (" + std::to_string(N_params.target_leaf_N_area) +
                                 ") must be at least minimum_leaf_N_area (" + std::to_string(N_params.minimum_leaf_N_area) + "), which must be non-negative" + plant);
        }
    }

} // namespace

// ==================== Enable/Disable Methods ==================== //

void PlantArchitecture::enableNitrogenModel() {
    nitrogen_model_enabled = true;
}

void PlantArchitecture::disableNitrogenModel() {
    nitrogen_model_enabled = false;
}

bool PlantArchitecture::isNitrogenModelEnabled() const {
    return nitrogen_model_enabled;
}

// ==================== Parameter Setters ==================== //

void PlantArchitecture::setPlantNitrogenParameters(uint plantID, const NitrogenParameters &params) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::setPlantNitrogenParameters): Plant ID " + std::to_string(plantID) + " does not exist.");
    }
    plant_instances.at(plantID).nitrogen_parameters = params;
}

void PlantArchitecture::setPlantNitrogenParameters(const std::vector<uint> &plantIDs, const NitrogenParameters &params) {
    for (uint plantID: plantIDs) {
        setPlantNitrogenParameters(plantID, params);
    }
}

// ==================== Initialization Methods ==================== //

void PlantArchitecture::initializeNitrogenPools(float initial_leaf_N_area) {
    for (auto &[plantID, plant_instance]: plant_instances) {
        initializePlantNitrogenPools(plantID, initial_leaf_N_area);
    }
}

void PlantArchitecture::initializePlantNitrogenPools(uint plantID, float initial_leaf_N_area) {
    // Validate inputs
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::initializePlantNitrogenPools): Plant with ID of " + std::to_string(plantID) + " does not exist.");
    }
    if (initial_leaf_N_area < 0) {
        helios_runtime_error("ERROR (PlantArchitecture::initializePlantNitrogenPools): Initial leaf N content per area must be >= 0.");
    }

    PlantInstance &plant = plant_instances.at(plantID);

    // Initialize plant-level pools to zero
    plant.root_nitrogen_pool_gN = 0;
    plant.available_nitrogen_pool_gN = 0;
    plant.cumulative_N_uptake_gN = 0;
    plant.unmet_fruit_N_demand_gN = 0;
    plant.fruit_nitrogen_pool_gN = 0;

    // Initialize per-leaf nitrogen content (area basis) based on current leaf areas
    for (auto &shoot: plant.shoot_tree) {
        // Clear existing leaf N pools for this shoot
        shoot->leaf_nitrogen_gN_m2.clear();
        shoot->leaf_N_unmet_demand_gN.clear();
        shoot->leaf_N_area_basis_m2.clear();
        shoot->leaf_N_at_senescence_onset.clear();

        for (auto &phytomer: shoot->phytomers) {
            // Iterate through all leaves in this phytomer (2D vector structure)
            for (uint petiole_idx = 0; petiole_idx < phytomer->leaf_objIDs.size(); petiole_idx++) {
                for (uint leaf_idx = 0; leaf_idx < phytomer->leaf_objIDs.at(petiole_idx).size(); leaf_idx++) {
                    uint leaf_objID = phytomer->leaf_objIDs.at(petiole_idx).at(leaf_idx);

                    if (!context_ptr->doesObjectExist(leaf_objID)) {
                        continue;
                    }

                    // Get current leaf area
                    float leaf_area = getLeafBladeArea(leaf_objID);

                    // Initialize leaf N content per area (g N/m²)
                    shoot->leaf_nitrogen_gN_m2[leaf_objID] = initial_leaf_N_area;
                    shoot->leaf_N_area_basis_m2[leaf_objID] = leaf_area;
                    // Written now, rather than at the next advanceTime(), so that plug-ins reading leaf nitrogen (LeafOptics, PhotosynthesisModel) see the initialized value
                    context_ptr->setObjectData(leaf_objID, "leaf_nitrogen_gN_m2", initial_leaf_N_area);

                    // Track total N added (for cumulative uptake)
                    float total_N_added = initial_leaf_N_area * leaf_area;
                    plant.cumulative_N_uptake_gN += total_N_added;
                }
            }
        }
    }
}

// ==================== Nitrogen Application ==================== //

void PlantArchitecture::addPlantNitrogen(uint plantID, float amount_gN) {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::addPlantNitrogen): Plant ID " + std::to_string(plantID) + " does not exist.");
    }
    if (amount_gN < 0) {
        helios_runtime_error("ERROR (PlantArchitecture::addPlantNitrogen): Nitrogen amount must be >= 0.");
    }

    PlantInstance &plant = plant_instances.at(plantID);
    const NitrogenParameters &N_params = plant.nitrogen_parameters;

    // Split between root and available pools
    float root_N = amount_gN * N_params.root_allocation_fraction;
    float available_N = amount_gN * (1.0f - N_params.root_allocation_fraction);

    plant.root_nitrogen_pool_gN += root_N;
    plant.available_nitrogen_pool_gN += available_N;
    plant.cumulative_N_uptake_gN += amount_gN;
}

void PlantArchitecture::addPlantNitrogen(const std::vector<uint> &plantIDs, float amount_gN) {
    for (uint plantID: plantIDs) {
        addPlantNitrogen(plantID, amount_gN);
    }
}

float PlantArchitecture::getPlantAvailableNitrogen(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantAvailableNitrogen): Plant ID " + std::to_string(plantID) + " does not exist.");
    }
    return plant_instances.at(plantID).available_nitrogen_pool_gN;
}

float PlantArchitecture::getPlantFruitNitrogen(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantFruitNitrogen): Plant ID " + std::to_string(plantID) + " does not exist.");
    }
    return plant_instances.at(plantID).fruit_nitrogen_pool_gN;
}

float PlantArchitecture::getPlantRootNitrogen(uint plantID) const {
    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantRootNitrogen): Plant ID " + std::to_string(plantID) + " does not exist.");
    }
    return plant_instances.at(plantID).root_nitrogen_pool_gN;
}

// ==================== Leaf Light History (Light-Dependent Leaf Nitrogen) ==================== //

void PlantArchitecture::accumulateLeafPAR(float duration_hours) {
    if (!(duration_hours > 0)) {
        helios_runtime_error("ERROR (PlantArchitecture::accumulateLeafPAR): duration_hours (" + std::to_string(duration_hours) + ") must be positive.");
    }

    // Absorbed PAR in W/m^2 to mol/m^2 over the interval, with the 4.57 umol/J the Photosynthesis plugin uses for the same data.
    const float mol_m2_per_W_m2 = 4.57e-6f * 3600.f * duration_hours;
    bool flux_type_checked = false;

    if (!nitrogen_model_enabled) {
        return; // nothing would use the light, and it would be counted as a single advance's worth when the model is turned on
    }

    for (auto &[plantID, plant]: plant_instances) {
        if (!plant.nitrogen_parameters.light_dependent_leaf_N) {
            continue;
        }
        bool plant_has_leaves = false;
        bool plant_has_PAR = false;
        for (auto &shoot: plant.shoot_tree) {
            for (auto &phytomer: shoot->phytomers) {
                for (const auto &petiole_leaves: phytomer->leaf_objIDs) {
                    for (uint leaf_objID: petiole_leaves) {
                        if (!context_ptr->doesObjectExist(leaf_objID)) {
                            continue;
                        }
                        plant_has_leaves = true;

                        // Area-weighted over the blade: a petiolule is not part of the area the leaf's nitrogen is expressed per (getLeafBladeArea()).
                        const std::vector<uint> UUIDs = context_ptr->getObjectPrimitiveUUIDs(leaf_objID);
                        std::vector<uint> petiolule_UUIDs = context_ptr->filterPrimitivesByData(UUIDs, "object_label", "petiolule");
                        std::sort(petiolule_UUIDs.begin(), petiolule_UUIDs.end());
                        float flux_area = 0;
                        float area = 0;
                        for (uint UUID: UUIDs) {
                            if (!context_ptr->doesPrimitiveDataExist(UUID, "radiation_flux_PAR") || std::binary_search(petiolule_UUIDs.begin(), petiolule_UUIDs.end(), UUID)) {
                                continue;
                            }
                            if (!flux_type_checked) {
                                if (context_ptr->getPrimitiveDataType("radiation_flux_PAR") != HELIOS_TYPE_FLOAT) {
                                    helios_runtime_error("ERROR (PlantArchitecture::accumulateLeafPAR): Primitive data \"radiation_flux_PAR\" must be of type float (absorbed PAR in W/m^2).");
                                }
                                flux_type_checked = true;
                            }
                            float flux;
                            context_ptr->getPrimitiveData(UUID, "radiation_flux_PAR", flux);
                            const float primitive_area = context_ptr->getPrimitiveArea(UUID);
                            flux_area += std::max(0.f, flux) * primitive_area;
                            area += primitive_area;
                        }
                        if (area <= 0) {
                            continue; // no light data on this leaf, e.g. grown since the radiation model was last updated
                        }
                        plant_has_PAR = true;
                        shoot->leaf_PAR_accumulated_mol_m2[leaf_objID] += flux_area / area * mol_m2_per_W_m2;
                    }
                }
            }
        }

        if (plant_has_leaves && !plant_has_PAR) {
            helios_runtime_error("ERROR (PlantArchitecture::accumulateLeafPAR): Plant " + std::to_string(plantID) +
                                 " uses light-dependent leaf nitrogen, but none of its leaves carries \"radiation_flux_PAR\" primitive data. Run the radiation model with a band labelled \"PAR\", or "
                                 "set \"radiation_flux_PAR\" (absorbed PAR, W/m^2) on the leaf primitives, before calling accumulateLeafPAR().");
        }
        plant.PAR_accumulated_hours += duration_hours;
    }
}

void PlantArchitecture::updateLeafLightHistory(const std::vector<uint> &plantIDs, float elapsed_days) {
    for (uint plantID: plantIDs) {
        PlantInstance &plant = plant_instances.at(plantID);
        const NitrogenParameters &N_params = plant.nitrogen_parameters;

        // Light collected for a plant that does not use it is discarded, so it is not counted later as one advance's worth if the option is turned on.
        auto discardCollectedLight = [&plant]() {
            for (auto &shoot: plant.shoot_tree) {
                shoot->leaf_PAR_accumulated_mol_m2.clear();
            }
            plant.PAR_accumulated_hours = 0;
        };
        if (!N_params.light_dependent_leaf_N) {
            discardCollectedLight();
            continue;
        }
        validateLightNitrogenParameters(N_params, plantID);
        if (elapsed_days <= 0) {
            continue;
        }
        bool plant_has_leaves = false;
        for (const auto &shoot: plant.shoot_tree) {
            for (const auto &phytomer: shoot->phytomers) {
                for (const auto &petiole_leaves: phytomer->leaf_objIDs) {
                    for (uint leaf_objID: petiole_leaves) {
                        plant_has_leaves = plant_has_leaves || context_ptr->doesObjectExist(leaf_objID);
                    }
                }
            }
        }
        if (!plant_has_leaves) {
            discardCollectedLight(); // a leafless plant, such as a dormant deciduous one, needs no light
            continue;
        }
        if (plant.PAR_accumulated_hours <= 0) {
            helios_runtime_error("ERROR (PlantArchitecture::advanceTime): Plant " + std::to_string(plantID) +
                                 " uses light-dependent leaf nitrogen (NitrogenParameters::light_dependent_leaf_N), but no absorbed PAR was collected since it was last advanced. Call "
                                 "accumulateLeafPAR() after each radiation calculation between calls to advanceTime().");
        }

        // The PAR a leaf absorbed per day over this advance drives its accumulation rate, and a running mean of it -- an exponentially weighted mean with time constant tau, the
        // same memory first-order protein turnover gives (Pao et al. 2019) -- sets its target. Leaf nitrogen follows the light of the past week or two, not of the moment
        // (Niinemets & Keenan 2012; Prieto et al. 2012).
        const float weight = 1.f - std::exp(-elapsed_days / N_params.leaf_light_history_time_constant);
        struct UnobservedLeaf {
            Shoot *shoot;
            uint leaf_objID;
        };
        std::vector<UnobservedLeaf> unobserved;
        float daily_PAR_area = 0;
        float mean_PAR_area = 0;
        float observed_area = 0;
        for (auto &shoot: plant.shoot_tree) {
            for (auto &phytomer: shoot->phytomers) {
                for (const auto &petiole_leaves: phytomer->leaf_objIDs) {
                    for (uint leaf_objID: petiole_leaves) {
                        if (!context_ptr->doesObjectExist(leaf_objID)) {
                            continue;
                        }
                        const auto collected = shoot->leaf_PAR_accumulated_mol_m2.find(leaf_objID);
                        if (collected == shoot->leaf_PAR_accumulated_mol_m2.end()) {
                            unobserved.push_back({shoot.get(), leaf_objID});
                            continue;
                        }
                        const float daily_PAR = collected->second / elapsed_days;
                        shoot->leaf_daily_PAR_mol_m2_d[leaf_objID] = daily_PAR;
                        const auto [mean, first_observation] = shoot->leaf_mean_daily_PAR_mol_m2_d.emplace(leaf_objID, daily_PAR);
                        if (!first_observation) {
                            mean->second += (daily_PAR - mean->second) * weight;
                        }
                        const float area = getLeafBladeArea(leaf_objID);
                        daily_PAR_area += daily_PAR * area;
                        mean_PAR_area += mean->second * area;
                        observed_area += area;
                    }
                }
            }
        }

        // A leaf with no light this advance -- grown since the radiation model was last updated -- is given the plant's area-weighted mean light if it has no history of its own,
        // and keeps its own running mean if it has.
        for (const UnobservedLeaf &leaf: unobserved) {
            const auto mean = leaf.shoot->leaf_mean_daily_PAR_mol_m2_d.find(leaf.leaf_objID);
            if (mean != leaf.shoot->leaf_mean_daily_PAR_mol_m2_d.end()) {
                leaf.shoot->leaf_daily_PAR_mol_m2_d[leaf.leaf_objID] = mean->second;
            } else if (observed_area > 0) {
                leaf.shoot->leaf_daily_PAR_mol_m2_d[leaf.leaf_objID] = daily_PAR_area / observed_area;
                leaf.shoot->leaf_mean_daily_PAR_mol_m2_d[leaf.leaf_objID] = mean_PAR_area / observed_area;
            }
        }

        discardCollectedLight();
    }
}

float PlantArchitecture::leafLightNitrogenTarget(const PlantInstance &plant, const Shoot &shoot, uint leaf_objID) const {
    const NitrogenParameters &N_params = plant.nitrogen_parameters;
    if (!N_params.light_dependent_leaf_N) {
        return -1.f;
    }
    const auto mean = shoot.leaf_mean_daily_PAR_mol_m2_d.find(leaf_objID);
    if (mean == shoot.leaf_mean_daily_PAR_mol_m2_d.end()) {
        return -1.f;
    }
    float target = lightNitrogenTarget(N_params, mean->second);
    // A fully expanded leaf moved into more light cannot build much beyond what it was built for: its thickness, and so the room for chloroplasts, was fixed as it expanded
    // (Oguchi et al. 2003). Moving into shade has no such limit.
    const auto cap = shoot.leaf_N_light_cap_gN_m2.find(leaf_objID);
    if (cap != shoot.leaf_N_light_cap_gN_m2.end()) {
        target = std::min(target, cap->second);
    }
    return target;
}

void PlantArchitecture::exportShadedLeafNitrogen(const std::vector<uint> &plantIDs, float dt) {
    for (uint plantID: plantIDs) {
        PlantInstance &plant = plant_instances.at(plantID);
        const NitrogenParameters &N_params = plant.nitrogen_parameters;
        if (!N_params.light_dependent_leaf_N) {
            continue;
        }

        // A leaf holding more nitrogen than its light now supports -- typically one overtopped by newer leaves -- degrades photosynthetic protein faster than it makes it, and
        // the nitrogen returns to the plant whether or not the plant is short of it (Pons et al. 2001; Pao et al. 2019). Released to the available pool, it is allocated in
        // this same step to leaves below their own targets, which builds the decline of nitrogen per area down a canopy.
        const float release_fraction = 1.f - std::exp(-N_params.leaf_N_shade_export_rate * dt);
        for (auto &shoot: plant.shoot_tree) {
            for (auto &phytomer: shoot->phytomers) {
                for (const auto &petiole_leaves: phytomer->leaf_objIDs) {
                    for (uint leaf_objID: petiole_leaves) {
                        if (shoot->leaf_N_at_senescence_onset.count(leaf_objID) > 0) {
                            continue; // a senescing leaf already resorbs on its own schedule
                        }
                        const auto leaf_N = shoot->leaf_nitrogen_gN_m2.find(leaf_objID);
                        const auto area_basis = shoot->leaf_N_area_basis_m2.find(leaf_objID);
                        if (leaf_N == shoot->leaf_nitrogen_gN_m2.end() || area_basis == shoot->leaf_N_area_basis_m2.end() || !context_ptr->doesObjectExist(leaf_objID)) {
                            continue;
                        }
                        // Compare the target with what the leaf holds over its current area: a leaf that has grown since its nitrogen was last stated holds the same
                        // nitrogen spread over more area (the dilution accumulateLeafNitrogen() would otherwise apply only after this step).
                        const float leaf_area = getLeafBladeArea(leaf_objID);
                        if (leaf_area <= 0) {
                            continue;
                        }
                        if (area_basis->second > 0) {
                            leaf_N->second *= area_basis->second / leaf_area;
                        }
                        area_basis->second = leaf_area;
                        const float target = leafLightNitrogenTarget(plant, *shoot, leaf_objID);
                        if (target < 0 || leaf_N->second <= target) {
                            continue;
                        }
                        const float released_N_area = (leaf_N->second - target) * release_fraction;
                        leaf_N->second -= released_N_area;
                        plant.available_nitrogen_pool_gN += released_N_area * leaf_area;
                    }
                }
            }
        }
    }
}

// ==================== Leaf Senescence ==================== //

void PlantArchitecture::senesceLeafNitrogen(const std::vector<uint> &plantIDs, float dt) {
    for (uint plantID: plantIDs) {
        PlantInstance &plant = plant_instances.at(plantID);
        const NitrogenParameters &N_params = plant.nitrogen_parameters;
        if (N_params.leaf_senescence_duration_fraction < 0 || N_params.stress_senescence_advance_fraction < 0 || N_params.leaf_senescence_duration_fraction + N_params.stress_senescence_advance_fraction > 1.f) {
            helios_runtime_error("ERROR (PlantArchitecture::senesceLeafNitrogen): NitrogenParameters::leaf_senescence_duration_fraction (" + std::to_string(N_params.leaf_senescence_duration_fraction) +
                                 ") and stress_senescence_advance_fraction (" + std::to_string(N_params.stress_senescence_advance_fraction) + ") must be non-negative and sum to at most 1 for plant " +
                                 std::to_string(plantID) + ".");
        }

        // A leaf does not keep its nitrogen until the day it is shed: it senesces over the last part of its life,
        // resorbing leaf_remobilization_efficiency of its nitrogen above the minimum and yellowing as it does, which
        // is why the oldest leaves of a plant are the palest. Nitrogen stress brings senescence forward, so a starved
        // plant sheds the nitrogen of its oldest leaves to its young ones sooner.
        const float lifespan = plant.max_leaf_lifespan;
        const float onset_fraction = 1.f - N_params.leaf_senescence_duration_fraction - N_params.stress_senescence_advance_fraction * (1.f - std::clamp(plant.nitrogen_stress_factor, 0.f, 1.f));
        const float onset_age = onset_fraction * lifespan;

        for (auto &shoot: plant.shoot_tree) {
            for (auto &phytomer: shoot->phytomers) {
                if (phytomer->age < onset_age) {
                    continue;
                }
                // Senescence ends when the leaf is shed at max_leaf_lifespan: the rest of what it resorbs is spread
                // evenly over the time it has left.
                const float time_remaining = lifespan - phytomer->age;
                const float fraction_this_step = (time_remaining > dt) ? dt / time_remaining : 1.f;
                for (const auto &petiole_leaves: phytomer->leaf_objIDs) {
                    for (uint leaf_objID: petiole_leaves) {
                        const auto leaf_N = shoot->leaf_nitrogen_gN_m2.find(leaf_objID);
                        const auto area_basis = shoot->leaf_N_area_basis_m2.find(leaf_objID);
                        if (leaf_N == shoot->leaf_nitrogen_gN_m2.end() || area_basis == shoot->leaf_N_area_basis_m2.end()) {
                            continue;
                        }
                        const float N_area_at_onset = shoot->leaf_N_at_senescence_onset.emplace(leaf_objID, leaf_N->second).first->second;
                        const float resorbed_N_area = std::max(0.f, leaf_N->second - senescentLeafFinalNitrogen(N_params, N_area_at_onset)) * fraction_this_step;
                        leaf_N->second -= resorbed_N_area;
                        plant.available_nitrogen_pool_gN += resorbed_N_area * area_basis->second;
                    }
                }
            }
        }
    }
}

// ==================== Leaf Nitrogen Accumulation (Rate-Limited, Area Basis) ==================== //

void PlantArchitecture::accumulateLeafNitrogen(const std::vector<uint> &plantIDs, float dt) {
    for (uint plantID: plantIDs) {
        PlantInstance &plant = plant_instances.at(plantID);
        const NitrogenParameters &N_params = plant.nitrogen_parameters;
        const float max_N_area_this_step = N_params.max_N_accumulation_rate * dt;

        // Newly acquired nitrogen goes to the leaves that are still expanding ("nitrogen taken up from roots is
        // allocated to new leaves", Hikosaka 2005), and a mature leaf below its target is topped up only from what
        // they leave over. Within each group the supply is shared in proportion to demand, as APSIM's relative
        // allocation does. Handing the pool out in storage order until it ran dry -- which is what this replaced --
        // gave a limited supply to the oldest leaves on the plant and left every new leaf with none: the reverse of
        // the pattern plants show, where nitrogen is mobile and a shortage yellows the oldest leaves first.
        std::vector<LeafNitrogenDemand> expanding_leaves;
        std::vector<LeafNitrogenDemand> mature_leaves;
        float expanding_demand_gN = 0;
        float mature_demand_gN = 0;

        for (auto &shoot: plant.shoot_tree) {
            shoot->leaf_N_unmet_demand_gN.clear();
            for (auto &phytomer: shoot->phytomers) {
                for (uint petiole_idx = 0; petiole_idx < phytomer->leaf_objIDs.size(); petiole_idx++) {
                    const bool expanding = leavesStillExpanding(*phytomer, petiole_idx);
                    for (uint leaf_objID: phytomer->leaf_objIDs.at(petiole_idx)) {
                        if (!context_ptr->doesObjectExist(leaf_objID)) {
                            continue;
                        }

                        // Every leaf is tracked, including a new one and one that receives nothing this step.
                        float &leaf_N_area = shoot->leaf_nitrogen_gN_m2[leaf_objID];

                        const float leaf_area = getLeafBladeArea(leaf_objID);
                        if (leaf_area <= 0) {
                            continue; // no area to hold nitrogen (prevents division by zero)
                        }

                        // Nitrogen is tracked per unit area but held as a mass, so a leaf that has grown since its
                        // nitrogen was last stated holds the same nitrogen spread over more area. Carrying the per-area
                        // value onto the new area instead created nitrogen from nothing -- most of the nitrogen an
                        // expanding leaf appeared to gain -- and let a starved canopy green up with no supply at all.
                        const auto area_basis = shoot->leaf_N_area_basis_m2.find(leaf_objID);
                        if (area_basis != shoot->leaf_N_area_basis_m2.end() && area_basis->second > 0) {
                            leaf_N_area *= area_basis->second / leaf_area;
                        }
                        shoot->leaf_N_area_basis_m2[leaf_objID] = leaf_area;
                        const float current_N_area = leaf_N_area;
                        if (shoot->leaf_N_at_senescence_onset.count(leaf_objID) > 0) {
                            continue; // a senescing leaf exports nitrogen; it does not take any up
                        }

                        // With light-dependent leaf nitrogen, the leaf builds toward the target its light supports, at a rate its light drives: protein synthesis rises with the
                        // light a leaf absorbs, saturating (Bertheloot et al. 2011; Pao et al. 2019), so a shaded leaf fills more slowly and levels off lower.
                        float leaf_target_N_area = N_params.target_leaf_N_area;
                        float leaf_max_N_area_this_step = max_N_area_this_step;
                        if (N_params.light_dependent_leaf_N) {
                            const auto mean_PAR = shoot->leaf_mean_daily_PAR_mol_m2_d.find(leaf_objID);
                            if (mean_PAR == shoot->leaf_mean_daily_PAR_mol_m2_d.end()) {
                                continue; // no light history yet: it takes up nitrogen from the next advance on
                            }
                            if (expanding) {
                                shoot->leaf_expanding_with_light_history.insert(leaf_objID);
                            } else if (shoot->leaf_expanding_with_light_history.erase(leaf_objID) > 0) {
                                // The most a leaf that has just stopped expanding can build toward is its target now. A leaf already fully expanded when its light was
                                // first recorded is not capped: its light while it expanded is unknown, and one day's light would be a poor stand-in for it.
                                shoot->leaf_N_light_cap_gN_m2.emplace(leaf_objID, lightNitrogenTarget(N_params, mean_PAR->second));
                            }
                            leaf_target_N_area = leafLightNitrogenTarget(plant, *shoot, leaf_objID);
                            const auto daily_PAR = shoot->leaf_daily_PAR_mol_m2_d.find(leaf_objID);
                            leaf_max_N_area_this_step *= leafLightSaturation(N_params, daily_PAR != shoot->leaf_daily_PAR_mol_m2_d.end() ? daily_PAR->second : mean_PAR->second);
                        }

                        // A leaf takes up nitrogen as its blade is built, so an expanding leaf asks for all it needs to hold its target on the area it has
                        // reached. Capping it at max_N_accumulation_rate as well left new leaves diluted by their own growth, far below the target, and filling
                        // over a week or more after they had finished expanding, however plentiful the supply. Only a mature leaf filling up is rate-limited.
                        const float N_area_shortfall = std::max(0.0f, leaf_target_N_area - current_N_area);
                        const float N_area_demand = expanding ? N_area_shortfall : std::min(N_area_shortfall, leaf_max_N_area_this_step);
                        if (N_area_demand <= 0) {
                            continue;
                        }

                        const LeafNitrogenDemand demand{shoot.get(), leaf_objID, leaf_area, N_area_demand * leaf_area};
                        if (expanding) {
                            expanding_leaves.push_back(demand);
                            expanding_demand_gN += demand.demand_gN;
                        } else {
                            mature_leaves.push_back(demand);
                            mature_demand_gN += demand.demand_gN;
                        }
                    }
                }
            }
        }

        // What the pool cannot give a leaf, expanding or mature, is recorded for remobilizeNitrogen() to supply from
        // older leaves.
        const float expanding_fraction_supplied = supplyLeafDemand(plant, expanding_leaves, expanding_demand_gN);
        if (expanding_fraction_supplied < 1.f) {
            for (const LeafNitrogenDemand &leaf: expanding_leaves) {
                leaf.shoot->leaf_N_unmet_demand_gN[leaf.leaf_objID] = (1.f - expanding_fraction_supplied) * leaf.demand_gN;
            }
        }
        const float mature_fraction_supplied = supplyLeafDemand(plant, mature_leaves, mature_demand_gN);
        if (mature_fraction_supplied < 1.f) {
            for (const LeafNitrogenDemand &leaf: mature_leaves) {
                leaf.shoot->leaf_N_unmet_demand_gN[leaf.leaf_objID] = (1.f - mature_fraction_supplied) * leaf.demand_gN;
            }
        }
    }
}

// ==================== Nitrogen Remobilization (Area Basis) ==================== //

void PlantArchitecture::remobilizeNitrogen(const std::vector<uint> &plantIDs, float dt) {
    for (uint plantID: plantIDs) {
        PlantInstance &plant = plant_instances.at(plantID);
        const NitrogenParameters &N_params = plant.nitrogen_parameters;

        // Remobilization answers a shortfall: what uptake could not give the leaves this step, and fruit growth the
        // pool could not cover. A plant that is not short of nitrogen remobilizes nothing. It is not gated on a leaf
        // reaching a fixed fraction of its lifespan: under nitrogen limitation mature leaves export to younger ones
        // during vegetative growth (Masclaux-Daubresse et al. 2010), and that fraction of a lifespan most library
        // plants leave effectively infinite would otherwise never be reached.
        //
        // Mature leaves are the sources, oldest first -- the leaves a shortage yellows first. Release is first-order
        // in time: each can give up at most leaf_remobilization_rate * dt of its nitrogen above the minimum this
        // step, so the amount moved follows elapsed time rather than the number of steps taken.
        //
        // With light-dependent leaf nitrogen the order is by light rather than age: the leaves the plant gives up first are its most shaded, and nitrogen moves only toward
        // better-lit leaves. Which leaves lose nitrogen under shortage is set by their light relative to the rest of the plant (Pons et al. 2001; Boonman et al. 2007); in a
        // canopy age and shade go together, which is what the order by age stands in for. "Precedence" below is the leaf's age, or minus its running mean light.
        struct LeafNitrogenSource {
            Shoot *shoot;
            uint leaf_objID;
            float area;
            float precedence; //!< sources of higher precedence are drawn on first, and only by sinks of lower precedence
            float available_gN;
        };
        struct MatureLeafNitrogenSink {
            Shoot *shoot;
            uint leaf_objID;
            float area;
            float precedence;
            float demand_gN;
        };
        const bool by_light = N_params.light_dependent_leaf_N;
        const float release_fraction = std::clamp(N_params.leaf_remobilization_rate * dt, 0.f, 1.f);
        std::vector<LeafNitrogenSource> sources;
        std::vector<LeafNitrogenDemand> expanding_sinks;
        std::vector<MatureLeafNitrogenSink> mature_sinks;
        float expanding_unmet_gN = 0;
        float mature_unmet_gN = 0;
        for (auto &shoot: plant.shoot_tree) {
            for (auto &phytomer: shoot->phytomers) {
                for (uint petiole_idx = 0; petiole_idx < phytomer->leaf_objIDs.size(); petiole_idx++) {
                    const bool expanding = leavesStillExpanding(*phytomer, petiole_idx);
                    for (uint leaf_objID: phytomer->leaf_objIDs.at(petiole_idx)) {
                        if (!context_ptr->doesObjectExist(leaf_objID)) {
                            continue;
                        }
                        const float leaf_area = getLeafBladeArea(leaf_objID);
                        if (leaf_area <= 0) {
                            continue;
                        }
                        float precedence = phytomer->age;
                        if (by_light) {
                            const auto mean_PAR = shoot->leaf_mean_daily_PAR_mol_m2_d.find(leaf_objID);
                            if (mean_PAR == shoot->leaf_mean_daily_PAR_mol_m2_d.end()) {
                                continue; // no light history yet, so neither a sink (it had no demand) nor a source that can be ranked
                            }
                            precedence = -mean_PAR->second;
                        }

                        const auto unmet = shoot->leaf_N_unmet_demand_gN.find(leaf_objID);
                        if (unmet != shoot->leaf_N_unmet_demand_gN.end() && unmet->second > 0) {
                            if (expanding) {
                                expanding_sinks.push_back({shoot.get(), leaf_objID, leaf_area, unmet->second});
                                expanding_unmet_gN += unmet->second;
                            } else {
                                mature_sinks.push_back({shoot.get(), leaf_objID, leaf_area, precedence, unmet->second});
                                mature_unmet_gN += unmet->second;
                            }
                        }

                        if (expanding) {
                            continue;
                        }
                        const auto leaf_N = shoot->leaf_nitrogen_gN_m2.find(leaf_objID);
                        if (leaf_N == shoot->leaf_nitrogen_gN_m2.end()) {
                            continue;
                        }
                        const float available_gN = release_fraction * std::max(0.0f, leaf_N->second - N_params.minimum_leaf_N_area) * leaf_area;
                        if (available_gN > 0) {
                            sources.push_back({shoot.get(), leaf_objID, leaf_area, precedence, available_gN});
                        }
                    }
                }
            }
        }

        const float fruit_unmet_gN = plant.unmet_fruit_N_demand_gN;
        plant.unmet_fruit_N_demand_gN = 0;
        if (expanding_unmet_gN + fruit_unmet_gN + mature_unmet_gN <= 0 || sources.empty()) {
            continue;
        }
        std::stable_sort(sources.begin(), sources.end(), [](const LeafNitrogenSource &a, const LeafNitrogenSource &b) { return a.precedence > b.precedence; });

        // Expanding leaves and fruit are served first, from any mature leaf. What is collected is delivered in
        // proportion to unmet demand (capped at max_N_accumulation_rate * dt per unit area for mature leaves only). The fruit's
        // share is added to the plant's fruit nitrogen.
        const float growing_unmet_gN = expanding_unmet_gN + fruit_unmet_gN;
        if (growing_unmet_gN > 0) {
            float remaining_gN = growing_unmet_gN;
            float collected_gN = 0;
            for (LeafNitrogenSource &source: sources) {
                if (remaining_gN <= 0) {
                    break;
                }
                const float withdrawn_gN = std::min(source.available_gN, remaining_gN);
                source.shoot->leaf_nitrogen_gN_m2[source.leaf_objID] -= withdrawn_gN / source.area;
                source.available_gN -= withdrawn_gN;
                collected_gN += withdrawn_gN;
                remaining_gN -= withdrawn_gN;
            }
            const float delivered_fraction = collected_gN / growing_unmet_gN;
            plant.fruit_nitrogen_pool_gN += delivered_fraction * fruit_unmet_gN;
            for (const LeafNitrogenDemand &sink: expanding_sinks) {
                sink.shoot->leaf_nitrogen_gN_m2[sink.leaf_objID] += delivered_fraction * sink.demand_gN / sink.area;
            }
        }

        // A fully expanded leaf below target -- typically one that expanded while the plant had nothing to give it,
        // and was diluted by its own growth -- keeps drawing on what the sources have left, youngest leaf first, and
        // only from leaves older than itself. Nitrogen therefore moves up the canopy, toward the young leaves where
        // nitrogen per area is highest in the field (Bertheloot et al. 2008), and never back down, as it would if
        // every starved leaf could take from every other.
        // With light-dependent leaf nitrogen it is the best-lit leaf first, and only from leaves more shaded than itself.
        std::stable_sort(mature_sinks.begin(), mature_sinks.end(), [](const MatureLeafNitrogenSink &a, const MatureLeafNitrogenSink &b) { return a.precedence < b.precedence; });
        for (const MatureLeafNitrogenSink &sink: mature_sinks) {
            float remaining_gN = sink.demand_gN;
            for (LeafNitrogenSource &source: sources) {
                if (remaining_gN <= 0 || source.precedence <= sink.precedence) {
                    break; // sources are in order of precedence, so none of the rest precedes this sink
                }
                const float withdrawn_gN = std::min(source.available_gN, remaining_gN);
                if (withdrawn_gN <= 0) {
                    continue;
                }
                source.shoot->leaf_nitrogen_gN_m2[source.leaf_objID] -= withdrawn_gN / source.area;
                source.available_gN -= withdrawn_gN;
                sink.shoot->leaf_nitrogen_gN_m2[sink.leaf_objID] += withdrawn_gN / sink.area;
                remaining_gN -= withdrawn_gN;
            }
        }
    }
}

// ==================== Nitrogen Stress Factor Calculation (Area Basis) ==================== //

void PlantArchitecture::updateNitrogenStressFactor(const std::vector<uint> &plantIDs) {
    for (uint plantID: plantIDs) {
        PlantInstance &plant = plant_instances.at(plantID);
        const NitrogenParameters &N_params = plant.nitrogen_parameters;

        // Calculate area-weighted average leaf N content per area across all leaves
        float total_N = 0; // Total nitrogen (g N)
        float total_area = 0; // Total leaf area (m²)
        int num_leaves = 0;
        // With light-dependent leaf nitrogen each leaf is measured against its own target: a shade leaf at the lower nitrogen its light supports is not short of nitrogen.
        const bool by_light = N_params.light_dependent_leaf_N;
        float total_target_N = 0; // nitrogen the leaves would hold at their light-dependent targets (g N)
        float light_N = 0; // nitrogen of the leaves that have a light-dependent target (g N)
        int num_light_leaves = 0;

        for (auto &shoot: plant.shoot_tree) {
            for (auto &phytomer: shoot->phytomers) {
                for (uint petiole_idx = 0; petiole_idx < phytomer->leaf_objIDs.size(); petiole_idx++) {
                    for (uint leaf_idx = 0; leaf_idx < phytomer->leaf_objIDs.at(petiole_idx).size(); leaf_idx++) {
                        uint leaf_objID = phytomer->leaf_objIDs.at(petiole_idx).at(leaf_idx);

                        if (!context_ptr->doesObjectExist(leaf_objID)) {
                            continue;
                        }

                        if (!shoot->leaf_nitrogen_gN_m2.count(leaf_objID)) {
                            continue;
                        }

                        float leaf_N_area = shoot->leaf_nitrogen_gN_m2.at(leaf_objID); // g N/m²
                        float leaf_area = getLeafBladeArea(leaf_objID); // m²

                        // Write leaf nitrogen per area to object data for visualization
                        context_ptr->setObjectData(leaf_objID, "leaf_nitrogen_gN_m2", leaf_N_area);

                        if (by_light) {
                            const float target = leafLightNitrogenTarget(plant, *shoot, leaf_objID);
                            if (target >= 0) {
                                context_ptr->setObjectData(leaf_objID, "leaf_nitrogen_target_gN_m2", target);
                                context_ptr->setObjectData(leaf_objID, "leaf_mean_daily_PAR_mol_m2_d", shoot->leaf_mean_daily_PAR_mol_m2_d.at(leaf_objID));
                                total_target_N += target * leaf_area;
                                light_N += leaf_N_area * leaf_area;
                                num_light_leaves++;
                            }
                        }

                        total_N += leaf_N_area * leaf_area; // g N
                        total_area += leaf_area; // m²
                        num_leaves++;
                    }
                }
            }
        }

        if (num_leaves == 0 || total_area == 0) {
            continue; // No leaves to evaluate
        }

        // Calculate average leaf N content per area (g N/m²)
        float avg_leaf_N_area = total_N / total_area;

        // Calculate stress factor: simple ratio
        float stress_factor = std::min(1.0f, avg_leaf_N_area / N_params.target_leaf_N_area);
        if (by_light) {
            if (num_light_leaves == 0) {
                continue; // no leaf has a light history yet
            }
            stress_factor = (total_target_N > 0) ? std::min(1.0f, light_N / total_target_N) : 1.f; // targets of zero (dark leaves, minimum_leaf_N_area = 0) are always met
        }

        // Clamp to [0, 1]
        stress_factor = std::clamp(stress_factor, 0.0f, 1.0f);

        plant.nitrogen_stress_factor = stress_factor;

        // Write SINGLE output to plant object data
        std::vector<uint> plant_objIDs = getAllPlantObjectIDs(plantID);
        if (!plant_objIDs.empty()) {
            context_ptr->setObjectData(plant_objIDs, "nitrogen_stress_factor", stress_factor);
        }
    }
}

// ==================== Fruit Nitrogen Removal (Area Basis) ==================== //

void PlantArchitecture::removeFruitNitrogen(const std::vector<uint> &plantIDs) {
    for (uint plantID: plantIDs) {
        PlantInstance &plant = plant_instances.at(plantID);
        const NitrogenParameters &N_params = plant.nitrogen_parameters;
        plant.unmet_fruit_N_demand_gN = 0;

        // ---- Pass A: aggregate per-plant fruit nitrogen demand ----
        float total_fruit_demand_gN = 0;
        for (auto &shoot: plant.shoot_tree) {
            for (auto &phytomer: shoot->phytomers) {
                for (auto &petiole: phytomer->floral_buds) {
                    for (auto &fbud: petiole) {
                        if (fbud.state != BUD_FRUITING) {
                            continue; // Not a fruit
                        }

                        // Check if fruit grew this timestep
                        float scale_increment = fbud.current_fruit_scale_factor - fbud.previous_fruit_scale_factor;
                        if (scale_increment <= 0) {
                            continue; // No growth
                        }

                        // Calculate fruit area increment
                        float fruit_area_increment = 0;
                        for (uint fruit_objID: fbud.inflorescence_objIDs) {
                            if (!context_ptr->doesObjectExist(fruit_objID)) {
                                continue;
                            }
                            float current_fruit_area = context_ptr->getObjectArea(fruit_objID);
                            float mature_fruit_area = current_fruit_area / (fbud.current_fruit_scale_factor * fbud.current_fruit_scale_factor);
                            float area_increment = mature_fruit_area * (fbud.current_fruit_scale_factor * fbud.current_fruit_scale_factor - fbud.previous_fruit_scale_factor * fbud.previous_fruit_scale_factor);
                            fruit_area_increment += area_increment;
                        }

                        if (fruit_area_increment > 0) {
                            total_fruit_demand_gN += fruit_area_increment * N_params.fruit_N_area;
                        }
                    }
                }
            }
        }

        if (total_fruit_demand_gN <= 0) {
            continue; // No fruit growth this timestep
        }

        // ---- Deduct from available pool first (supply-limited) ----
        float pool_supply_gN = std::min(total_fruit_demand_gN, plant.available_nitrogen_pool_gN);
        plant.available_nitrogen_pool_gN -= pool_supply_gN;
        plant.fruit_nitrogen_pool_gN += pool_supply_gN;
        if (plant.available_nitrogen_pool_gN < 0) {
            plant.available_nitrogen_pool_gN = 0; // Safety clamp
        }
        // Whatever the pool could not cover is drawn from mature leaves by remobilizeNitrogen(), which meets it
        // together with the unmet demand of expanding leaves and at the same first-order rate. Demand even the
        // leaves cannot meet is absorbed, as the pool's shortfall always has been.
        plant.unmet_fruit_N_demand_gN = total_fruit_demand_gN - pool_supply_gN;
    }
}

// ==================== Resorption Before Leaf Shedding ==================== //

void PlantArchitecture::resorbLeafNitrogen(PlantInstance &plant, Shoot &shoot, const Phytomer &phytomer) {
    // A leaf reaching the end of its life has, by then, resorbed leaf_remobilization_efficiency of the nitrogen it
    // held above minimum_leaf_N_area when it began to senesce (senesceLeafNitrogen()). Whatever of that remains --
    // all of it for a leaf shed before it began senescing, part of it when a long time step overshoots the lifespan --
    // is returned here, and the rest leaves with the leaf.
    const NitrogenParameters &N_params = plant.nitrogen_parameters;
    for (const auto &petiole_leaves: phytomer.leaf_objIDs) {
        for (uint leaf_objID: petiole_leaves) {
            const auto leaf_N = shoot.leaf_nitrogen_gN_m2.find(leaf_objID);
            if (leaf_N == shoot.leaf_nitrogen_gN_m2.end()) {
                continue;
            }
            const auto onset = shoot.leaf_N_at_senescence_onset.find(leaf_objID);
            const float N_area_at_onset = (onset != shoot.leaf_N_at_senescence_onset.end()) ? onset->second : leaf_N->second;
            // The area at which the leaf's nitrogen per area was last stated, not its current area: a leaf can
            // grow in the step it is shed, before that growth has diluted its nitrogen per area, and the current
            // area would count nitrogen the leaf never held.
            const auto area_basis = shoot.leaf_N_area_basis_m2.find(leaf_objID);
            if (area_basis != shoot.leaf_N_area_basis_m2.end()) {
                plant.available_nitrogen_pool_gN += std::max(0.f, leaf_N->second - senescentLeafFinalNitrogen(N_params, N_area_at_onset)) * std::max(0.f, area_basis->second);
            }
            shoot.leaf_nitrogen_gN_m2.erase(leaf_N);
            shoot.leaf_N_unmet_demand_gN.erase(leaf_objID);
            shoot.leaf_N_area_basis_m2.erase(leaf_objID);
            shoot.leaf_N_at_senescence_onset.erase(leaf_objID);
            shoot.leaf_PAR_accumulated_mol_m2.erase(leaf_objID);
            shoot.leaf_daily_PAR_mol_m2_d.erase(leaf_objID);
            shoot.leaf_mean_daily_PAR_mol_m2_d.erase(leaf_objID);
            shoot.leaf_N_light_cap_gN_m2.erase(leaf_objID);
            shoot.leaf_expanding_with_light_history.erase(leaf_objID);
        }
    }
}
