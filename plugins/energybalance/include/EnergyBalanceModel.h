/** \file "EnergyBalanceModel.h" Primary header file for energy balance model.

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

#ifndef ENERGYBALANCEMODEL
#define ENERGYBALANCEMODEL

#include "Context.h"

// -- constants -- //

//! specific heat capacity of air at constant pressure, J mol⁻¹ K⁻¹
constexpr float cp_air_mol = 29.25f;
//! latent heat of vaporization of water at 300 K, J mol⁻¹
constexpr float lambda_mol = 44000.f;
//! von Karman constant, dimensionless
constexpr float von_Karman_constant = 0.41f;
//! Gas constant, J mol⁻¹ K⁻¹
constexpr float R = 8.314462618f;
//! Ratio of the boundary-layer conductance to water vapor to that to heat, used when only the conductance to heat is known. Water vapor diffuses more readily than heat, so the conductance to it is larger.
constexpr float moisture_conductance_ratio = 1.08f;

//! Marks a function compiled for both the host and, in a CUDA translation unit, the device
#ifdef __CUDACC__
#define ENERGYBALANCE_HOST_DEVICE __host__ __device__
#else
#define ENERGYBALANCE_HOST_DEVICE
#endif

//! Saturation vapor pressure of water, Pa, at temperature \p T_K in kelvin
ENERGYBALANCE_HOST_DEVICE inline float esat_Pa(float T_K) {
    float Tc = T_K - 273.15f;
    // This is Clausius-Clapeyron equation (See Campbell and Norman pp. 41 Eq. 3.8).  Note that temperature must be in Kelvin, and result is in Pascals
    return 611.0f * expf(17.502f * Tc / (Tc + 240.97f));
}

//! Energy balance model class
/** This model computes surface temperatures based on a local energy balance */
class EnergyBalanceModel {
public:
    //! Constructor
    /**
     * \param[in] context Pointer to the Helios context
     */
    EnergyBalanceModel(helios::Context *context);

    //! Self-test
    /**
     * \return 0 if test was successful, 1 if test failed.
     */
    static int selfTest(int argc = 0, char **argv = nullptr);

    //! Enable standard output from this plug-in (default)
    void enableMessages();

    //! Disable standard output from this plug-in
    void disableMessages();

    //! Function to run the energy balance model for all primitives in the Context
    void run();

    //! Function to run the dynamic /non steady state energy balance model for one timestep of length "dt" seconds
    /**
     * \param[in] dt Time step in seconds.
     */
    void run(float dt);

    //! Function to run the energy balance model for a select set of primitives
    /**
     * \param[in] UUIDs Unique universal identifiers (UUIDs) for primitives that should be included in energy balance calculations. All other primitives will be skipped by the model.
     */
    void run(const std::vector<uint> &UUIDs);

    //! Function to run the energy balance model for a select set of primitives for one timestep of length "dt" seconds
    /**
     * \param[in] UUIDs  Unique universal identifiers (UUIDs) for primitives that should be included in energy balance calculations. All other primitives will be skipped by the model.
     * \param[in] dt Time step in seconds.
     */
    void run(const std::vector<uint> &UUIDs, float dt);

    //! Add the label of a radiation band in the RadiationModel plug-in that should be used in calculation of the absorbed all-wave radiation flux
    /**
     * \param[in] band Name of radiation band (e.g., PAR, NIR, LW, etc.)
     */
    void addRadiationBand(const char *band);

    //! Add the labels of radiation bands in the RadiationModel plug-in that should be used in calculation of the absorbed all-wave radiation flux
    /**
     * \param[in] bands Vector of names of radiation bands (e.g., PAR, NIR, LW, etc.)
     */
    void addRadiationBand(const std::vector<std::string> &bands);

    //! Enable the air energy balance model, which computes the average air temperature and water vapor mole fraction based on the energy balance of the air layer in the canopy
    /**
     * Calling this version of enableAirEnergyBalance() will compute the canopy height based on a bounding box of all primitives in the Context, or the UUIDs based to evaluateAirEnergyBalance().
     * It also assumes that the reference height for ambient air temperature, humidity, and wind speed is at the canopy top.
     * This routine sets primitive data 'air_temperature' and 'air_humidity' to the average air temperature and humidity in the canopy for all primitives.
     */
    void enableAirEnergyBalance();

    //! Enable the air energy balance model, which computes the average air temperature and water vapor mole fraction based on the energy balance of the air layer in the canopy
    /**
     * This routine sets primitive data 'air_temperature' and 'air_humidity' to the average air temperature and humidity in the canopy for all primitives.
     * \param[in] canopy_height_m Height of the canopy in meters.
     * \param[in] reference_height_m Height at which the ambient air temperature, humidity, and wind speed are measured in meters.
     */
    void enableAirEnergyBalance(float canopy_height_m, float reference_height_m);

    //! Advance the air energy balance over time for all primitives in the Context
    /**
     * \param[in] dt_sec Time step in seconds.
     * \param[in] time_advance_sec Total time to advance the model in seconds (T must be greater than or equal to dt).
     */
    void evaluateAirEnergyBalance(float dt_sec, float time_advance_sec);

    //! Advance the air energy balance over time for primitives specified by UUIDs
    /**
     * \param[in] UUIDs Universal unique identifiers for primitives that should be included in the air energy balance calculations.
     * \param[in] dt_sec Time step in seconds.
     * \param[in] time_advance_sec Total time to advance the model in seconds (T must be greater than or equal to dt).
     */
    void evaluateAirEnergyBalance(const std::vector<uint> &UUIDs, float dt_sec, float time_advance_sec);

    //! Enable the canopy airspace model, which resolves within-canopy air temperature and humidity from a resistance network
    /**
     * This model computes the within-canopy (aerodynamic) air temperature \f$T_{ac}\f$ and vapor pressure \f$e_{ac}\f$ that surround leaves, allowing the canopy to feed back on the air that drives its own transpiration. The canopy airspace is
     * discretized into \p num_layers vertical layers of equal leaf area index, each of which exchanges sensible heat and water vapor with the leaves it contains, with its neighboring layers, and (for the bottom and top layers) with the soil
     * surface and the above-canopy reference air. Setting \p num_layers to 1 yields a single within-canopy node whose neighbors are the reference air above and the soil below.
     *
     * Unlike \ref enableAirEnergyBalance(), this model imposes the measured above-canopy air temperature and humidity as a fixed boundary condition at the canopy top rather than evolving a prognostic atmospheric boundary layer. It is therefore
     * appropriate for canopies subject to advection and mesoscale forcing (e.g., an orchard block) where the assumption of an infinite horizontal canopy does not hold.
     *
     * When enabled, \ref run() iterates the surface energy balance and the airspace solution to convergence, since leaf temperature and the airspace state are mutually dependent. Because the model solves for a steady state, it is not
     * compatible with the dynamic (non-steady-state) forms of \ref run() that take a timestep argument.
     *
     * This routine sets primitive data 'air_temperature', 'air_humidity', and 'wind_speed' for all primitives in \p canopy_UUIDs and \p ground_UUIDs, and adds 'boundarylayer_conductance_out' to the optional outputs because the airspace solution
     * requires it.
     *
     * The soil exchanges sensible heat and water vapor with the lowest airspace layer through the same boundary-layer and moisture conductances its own surface energy balance uses, so that the heat and water released by the soil are exactly
     * what the airspace receives. Ground primitives without 'boundarylayer_conductance' primitive data use the bare-soil conductance of Kustas and Norman (1999) rather than the flat-plate relation used for other primitives; a value
     * set by the user or by the boundary-layer conductance plug-in takes precedence. Soil evaporation is governed by the 'moisture_conductance' and 'surface_humidity' primitive data of the ground primitives. Soil fluxes are averaged
     * over the area of the ground primitives, which are taken to represent the soil surface beneath the whole canopy footprint.
     *
     * The above-canopy boundary condition is read from global data 'air_temperature_reference', 'air_humidity_reference', and 'wind_speed_reference' if present, and otherwise falls back to this model's default values.
     *
     * Each canopy primitive exchanges heat and water vapor with the airspace in proportion to its one-sided leaf area, which is its surface area unless it carries the primitive data 'represented_leaf_area' (m²). That label lets one
     * primitive stand in for many leaves, such as the sunlit and shaded proxy leaves of the simple canopy plug-in, which must then exchange with the airspace as the leaf area they represent. Either every canopy primitive or none
     * must carry it. With representative primitives and no ground primitives, the ground height should be set with \ref setCanopyAirspaceGroundHeight(), and a single layer should be used, since their heights do not describe the
     * vertical distribution of the leaves.
     *
     * All heights are measured from the ground: the canopy height, the reference height, and the heights of the primitives that set the within-canopy wind profile and the layer boundaries. The ground height is the
     * area-weighted mean height of the ground primitives, or, without ground primitives, the height of the lowest canopy primitive unless it is set with \ref setCanopyAirspaceGroundHeight().
     *
     * \param[in] canopy_UUIDs Universal unique identifiers for canopy (leaf) primitives that exchange heat and moisture with the canopy airspace.
     * \param[in] ground_UUIDs Universal unique identifiers for ground primitives forming the soil node beneath the canopy. May be empty, in which case there is no exchange with the soil surface.
     * \param[in] canopy_height_m Height of the top of the canopy above the ground in meters.
     * \param[in] reference_height_m Height above the ground at which the above-canopy air temperature, humidity, and wind speed are measured in meters. Must be greater than the canopy height.
     * \param[in] leaf_area_index One-sided leaf area index of the canopy on a ground-area basis (m² leaf area per m² ground area).
     * \param[in] num_layers Number of vertical canopy airspace layers of equal leaf area index. A value of 1 gives a single within-canopy node.
     */
    void enableCanopyAirspaceModel(const std::vector<uint> &canopy_UUIDs, const std::vector<uint> &ground_UUIDs, float canopy_height_m, float reference_height_m, float leaf_area_index, uint num_layers);

    //! Set the height of the ground used by the canopy airspace model
    /**
     * The canopy airspace model measures all heights from the ground. By default the ground height is the area-weighted mean height of the ground primitives given to \ref enableCanopyAirspaceModel(), or, if there are none, the
     * height of the lowest canopy primitive, which is the ground only for foliage that reaches it. Set the ground height when there are no ground primitives and the lowest canopy primitive is above the ground, such as for a tree
     * canopy or for primitives that represent leaves rather than resolve them. The value takes precedence over the ground primitives, and persists across calls to \ref enableCanopyAirspaceModel() until
     * \ref disableCanopyAirspaceModel() is called.
     * \param[in] ground_height_m Height of the ground surface in meters, in the same vertical coordinate as the primitive vertices.
     */
    void setCanopyAirspaceGroundHeight(float ground_height_m);

    //! Disable the canopy airspace model
    /**
     * Subsequent calls to \ref run() will perform a single surface energy balance pass using whatever 'air_temperature' and 'air_humidity' primitive data are currently set.
     */
    void disableCanopyAirspaceModel();

    //! Set convergence criteria for the canopy airspace model iteration
    /**
     * \param[in] tolerance_K Convergence tolerance for canopy airspace temperature in Kelvin. Iteration stops when the maximum change in any layer's air temperature falls below this value. Default is 0.01 K.
     * \param[in] max_iterations Maximum number of iterations of the coupled surface energy balance and airspace solution. Default is 50.
     */
    void setCanopyAirspaceConvergence(float tolerance_K, uint max_iterations);

    //! Enable Monin-Obukhov stability corrections to turbulent transport in the canopy airspace model
    /**
     * When enabled (the default), the aerodynamic resistance between the canopy top and the reference height and the eddy diffusivity at the canopy top are corrected for atmospheric stability using the Obukhov length implied by the
     * sensible and latent heat fluxes leaving the canopy. Unstable conditions (canopy warmer than the reference air) enhance turbulent exchange, and stable conditions suppress it.
     */
    void enableCanopyAirspaceStabilityCorrection();

    //! Disable Monin-Obukhov stability corrections in the canopy airspace model, so that turbulent transport assumes neutral stability
    void disableCanopyAirspaceStabilityCorrection();

    //! Add optional output primitive data values to the Context
    /**
     * \param[in] label Name of primitive data (e.g., vapor_pressure_deficit)
     */
    void optionalOutputPrimitiveData(const char *label);

#ifdef HELIOS_CUDA_AVAILABLE
    //! Enable GPU acceleration for energy balance calculations
    /**
     * Attempts to enable GPU acceleration. If GPU is not available at runtime,
     * this will have no effect and CPU mode will be used.
     */
    void enableGPUAcceleration();

    //! Disable GPU acceleration and force CPU mode
    /**
     * Forces the use of OpenMP CPU implementation even if GPU is available.
     * Useful for testing, benchmarking, or when CPU performance is preferred.
     */
    void disableGPUAcceleration();

    //! Check if GPU acceleration is currently enabled
    /**
     * \return True if GPU acceleration is enabled and available, false otherwise
     */
    bool isGPUAccelerationEnabled() const;
#endif

    //! Print a report detailing usage of default input values for all primitives in the Context
    void printDefaultValueReport() const;

    //! Print a report detailing usage of default input values based on a subset of primitive UUIDs
    /**
     * \param[in] UUIDs Universal unique identifiers for report
     */
    void printDefaultValueReport(const std::vector<uint> &UUIDs) const;

private:
    //! Per-primitive inputs to the surface energy balance, gathered from the Context. Element u of each vector corresponds to element u of the UUID vector they were gathered for.
    struct SurfaceEnergyBalanceInputs {
        std::vector<float> To; //!< Surface temperature at the start of the timestep, which is also the initial guess for the solution (K)
        std::vector<float> R; //!< Absorbed radiation flux summed over all bands (W/m^2)
        std::vector<float> Qother; //!< Other surface flux (W/m^2)
        std::vector<float> eps; //!< Emissivity of the emitting band
        std::vector<float> Ta; //!< Air temperature (K)
        std::vector<float> ea; //!< Air vapor pressure (Pa)
        std::vector<float> pressure; //!< Atmospheric pressure (Pa)
        std::vector<float> gH; //!< Boundary-layer conductance to heat summed over all faces (mol/m^2-s)
        std::vector<float> gbv_front; //!< Boundary-layer conductance to water vapor of the front face, the face the primitive normal points out of (mol/m^2-s). For a one-sided primitive, that of its only face.
        std::vector<float> gbv_back; //!< Boundary-layer conductance to water vapor of the back face (mol/m^2-s). For a one-sided primitive, that of its only face.
        std::vector<float> gS; //!< Moisture (stomatal) conductance (mol/m^2-s)
        std::vector<uint> Nsides; //!< Number of faces exchanging heat
        std::vector<float> stomatal_sidedness; //!< Fraction of stomata on the front face
        std::vector<float> heatcapacity; //!< Heat capacity (J/m^2-K)
        std::vector<float> surfacehumidity; //!< Relative humidity at the evaporating surface
    };

    void evaluateSurfaceEnergyBalance(const std::vector<uint> &UUIDs, float dt);

    //! Read the surface energy balance inputs for each primitive from the Context, substituting defaults for missing data
    /**
     * \param[in] UUIDs Universal unique identifiers for primitives included in the surface energy balance.
     * \param[out] inputs Gathered inputs, one element per UUID.
     */
    void gatherSurfaceEnergyBalanceInputs(const std::vector<uint> &UUIDs, SurfaceEnergyBalanceInputs &inputs);

    //! Solve the surface energy balance for surface temperature, on the GPU if enabled and otherwise on the CPU
    /**
     * Non-finite solutions are replaced by the default surface temperature.
     * \param[in] inputs Gathered surface energy balance inputs.
     * \param[in] dt Timestep in seconds (zero for steady state).
     * \param[out] T Surface temperature of each primitive (K).
     */
    void solveSurfaceTemperatures(const SurfaceEnergyBalanceInputs &inputs, float dt, std::vector<float> &T);

    //! Write surface temperature, sensible and latent fluxes, and any requested optional output to the Context
    /**
     * \param[in] UUIDs Universal unique identifiers the inputs were gathered for.
     * \param[in] inputs Gathered surface energy balance inputs.
     * \param[in] T Surface temperature of each primitive (K).
     * \param[in] dt Timestep in seconds (zero for steady state).
     */
    void writeSurfaceEnergyBalanceOutputs(const std::vector<uint> &UUIDs, const SurfaceEnergyBalanceInputs &inputs, const std::vector<float> &T, float dt);

    //! Solve the coupled surface energy balance and canopy airspace state to convergence
    /**
     * \param[in] UUIDs Universal unique identifiers for primitives included in the surface energy balance.
     */
    void evaluateCanopyAirspace(const std::vector<uint> &UUIDs);

    //! Assign canopy primitives to vertical airspace layers containing equal leaf area
    /**
     * Layer 0 is the bottom layer and layer (num_layers-1) is the top layer. Primitives are sorted by the height of their centroid above the ground and divided such that each layer contains an equal one-sided leaf area.
     */
    void assignCanopyAirspaceLayers();

    //! Get the one-sided leaf area that each canopy airspace primitive exchanges with the airspace
    /**
     * This is the primitive data 'represented_leaf_area' if the canopy primitives carry it, and otherwise the primitive surface area. Throws if only some canopy primitives carry the label, if any value is negative, or if the
     * total is not positive.
     * \return Leaf area of each primitive in canopy_airspace_UUIDs, in m².
     */
    [[nodiscard]] std::vector<float> getCanopyAirspaceLeafAreas() const;

    //! Write the within-canopy wind speed profile to primitive data 'wind_speed'
    /**
     * Applies the exponential within-canopy profile of Cionco (1972), U(z) = U(h_c)*exp[-a*(1-z/h_c)], where the attenuation coefficient a is one half of the leaf area index.
     * \param[in] wind_speed_canopy_top_m_s Wind speed at the top of the canopy in m/s.
     */
    void updateCanopyWindProfile(float wind_speed_canopy_top_m_s);

    //! Calculate aerodynamic resistance above the canopy following Perrier (1975), with Monin-Obukhov stability corrections
    /**
     * \param[in] wind_speed_reference_m_s Wind speed at the reference height in m/s.
     * \param[in] inverse_obukhov_length_per_m Inverse of the Obukhov length in 1/m. Zero gives neutral stability, negative values are unstable, and positive values are stable.
     * \param[out] friction_velocity_m_s Friction velocity above the canopy in m/s.
     * \return Aerodynamic resistance between the canopy top and the reference height in s/m.
     */
    [[nodiscard]] float calculateAerodynamicResistance(float wind_speed_reference_m_s, float inverse_obukhov_length_per_m, float &friction_velocity_m_s) const;

    //! Calculate the inverse Obukhov length consistent with the virtual temperature difference between the canopy-top air and the reference air
    /**
     * The aerodynamic resistance and friction velocity themselves depend on stability, so the Obukhov length is found by fixed-point iteration with the temperature difference held fixed. The resulting stability parameter at the
     * reference height is limited to the range over which the stability functions are applicable.
     * \param[in] wind_speed_reference_m_s Wind speed at the reference height in m/s.
     * \param[in] virtual_temperature_difference_K Virtual temperature of the canopy-top air minus that of the reference air in Kelvin. Positive values are unstable.
     * \param[in] air_temperature_K Reference air temperature in Kelvin.
     * \return Inverse of the Obukhov length in 1/m.
     */
    [[nodiscard]] float calculateInverseObukhovLength(float wind_speed_reference_m_s, float virtual_temperature_difference_K, float air_temperature_K) const;

    //! Integrated Monin-Obukhov stability correction for momentum
    /**
     * Uses Paulson (1970) with the Businger-Dyer coefficients for unstable conditions and Beljaars and Holtslag (1991) for stable conditions.
     * \param[in] zeta Stability parameter, the height above the displacement height divided by the Obukhov length.
     * \return Stability correction for momentum.
     */
    [[nodiscard]] static float calculateStabilityCorrectionMomentum(float zeta);

    //! Integrated Monin-Obukhov stability correction for heat and water vapor
    /**
     * Uses Paulson (1970) with the Businger-Dyer coefficients for unstable conditions and Beljaars and Holtslag (1991) for stable conditions.
     * \param[in] zeta Stability parameter, the height above the displacement height divided by the Obukhov length.
     * \return Stability correction for heat.
     */
    [[nodiscard]] static float calculateStabilityCorrectionHeat(float zeta);

    //! Dimensionless temperature gradient of Monin-Obukhov similarity theory
    /**
     * This is the stability function from which \ref calculateStabilityCorrectionHeat() is integrated, so that the eddy diffusivity for heat is the neutral value divided by this function.
     * \param[in] zeta Stability parameter, the height above the displacement height divided by the Obukhov length.
     * \return Dimensionless temperature gradient, equal to 1 for neutral stability.
     */
    [[nodiscard]] static float calculateStabilityFunctionHeat(float zeta);

    //! Calculate the boundary-layer conductance to heat of a bare soil surface following Kustas and Norman (1999)
    /**
     * Used by default for ground primitives of the canopy airspace model that have no 'boundarylayer_conductance' primitive data. This is the same expression as the "Ground" model of the boundary-layer conductance plug-in.
     * \param[in] wind_speed_m_s Wind speed near the soil surface in m/s.
     * \return Boundary-layer conductance to heat in mol/m^2-s.
     */
    [[nodiscard]] static float calculateGroundBoundaryLayerConductance(float wind_speed_m_s);

    //! Flag indicating whether the canopy airspace model is enabled
    bool canopy_airspace_enabled = false;

    //! Canopy primitives exchanging heat and moisture with the canopy airspace
    std::vector<uint> canopy_airspace_UUIDs;

    //! Ground primitives forming the soil node beneath the canopy airspace
    std::vector<uint> canopy_airspace_ground_UUIDs;

    //! Number of vertical canopy airspace layers
    uint canopy_airspace_layer_count = 1;

    //! One-sided leaf area index of the canopy on a ground-area basis
    float canopy_airspace_LAI = 0.f;

    //! Convergence tolerance for canopy airspace temperature, Kelvin
    float canopy_airspace_tolerance_K = 0.01f;

    //! Maximum number of canopy airspace iterations
    uint canopy_airspace_max_iterations = 50;

    //! Flag indicating whether Monin-Obukhov stability corrections are applied to turbulent transport in the canopy airspace model
    bool canopy_airspace_stability_correction = true;

    //! Limits on the stability parameter at the reference height, within which the stability functions are applied. The stable limit follows the Community Land Model (Oleson et al. 2013), beyond which the surface layer is effectively decoupled.
    static constexpr float canopy_airspace_stability_parameter_min = -100.f;
    static constexpr float canopy_airspace_stability_parameter_max = 2.f;

    //! Index of the airspace layer containing each primitive in canopy_airspace_UUIDs
    std::vector<uint> canopy_airspace_layer_index;

    //! Height of the ground, from which canopy heights are measured, meters
    float canopy_airspace_ground_height_m = 0.f;

    //! Flag indicating whether the ground height was set by the user rather than taken from the ground or lowest canopy primitives
    bool canopy_airspace_ground_height_user_set = false;

    //! Ground height set by the user with setCanopyAirspaceGroundHeight, meters
    float canopy_airspace_ground_height_user_m = 0.f;

    //! Height of the midpoint of each canopy airspace layer above the ground, meters
    std::vector<float> canopy_airspace_layer_midpoint_m;

    //! Height of the upper boundary of each canopy airspace layer above the ground, meters
    std::vector<float> canopy_airspace_layer_top_m;

    //! Flag indicating whether layer assignment is current
    bool canopy_airspace_layers_assigned = false;

#ifdef HELIOS_CUDA_AVAILABLE
    //! GPU implementation of the surface temperature solution using CUDA
    void solveSurfaceTemperatures_GPU(const SurfaceEnergyBalanceInputs &inputs, float dt, std::vector<float> &T);

    //! Check if GPU is available at runtime and initialize
    void initializeGPUAcceleration();
#endif

    //! CPU implementation of the surface temperature solution using OpenMP
    void solveSurfaceTemperatures_CPU(const SurfaceEnergyBalanceInputs &inputs, float dt, std::vector<float> &T);

    //! Copy of a pointer to the context
    helios::Context *context;

#ifdef HELIOS_CUDA_AVAILABLE
    //! Flag to enable/disable GPU acceleration
    bool gpu_acceleration_enabled = false;
#endif

    //! Default surface temperature if it was not specified in the context
    float temperature_default;

    //! Default wind speed if it was not specified in the context
    float wind_speed_default;

    //! Default air temperature if it was not specified in the context
    float air_temperature_default;

    //! Default air relative humidity if it was not specified in the context
    float air_humidity_default;

    //! Default air pressure if it was not specified in the context
    float pressure_default;

    //! Default stomatal conductance if it was not specified in the context
    float gS_default;

    //! Default heat capacity if it was not specified in the context
    float heatcapacity_default;

    //! Default "other" flux if it was not specified in the context
    float Qother_default;

    //! Default surface humidity if it was not specified in the context
    float surface_humidity_default;

    bool air_energy_balance_enabled;

    //! Dimensions of the canopy (x, y, z) in meters
    helios::vec3 canopy_dimensions;

    float canopy_height_m = 0.f;
    float reference_height_m = 0.f;

    //! Flag controlling whether messages are printed to standard output
    bool message_flag;

    //! Names of radiation bands to be included in absorbed all-wave radiation flux
    std::vector<std::string> radiation_bands;

    //! Names of additional primitive data to add to the Context
    std::vector<std::string> output_prim_data;
};

#endif
