/** \file "LeafOptics.h" Primary header file for PROSPECT leaf optics model.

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

#include "Context.h"

//! LeafOptics model class
/** Prospect-D & PRO based computation of spectral total reflectance and transmittance with dimension reduction */

struct LeafOpticsProperties {

    float numberlayers = 1.5;
    float brownpigments = 0.f;
    float chlorophyllcontent = 30.f; // µg.cm-2
    float carotenoidcontent = 7.f; // µg.cm-2
    float anthocyancontent = 1; // µg.cm-2
    float watermass = 0.015f; // g.cm-2
    float drymass = 0.006f; // g.cm-2 (leaf mass per area; the PROSPECT calibration datasets ANGERS and LOPEX average about 0.005)
    float protein = 0.f; // g.cm-2
    float carbonconstituents = 0.f; // g.cm-2

    // === Fluspect-B SIF parameters (optional) ===
    // These are used by the radiation plugin's SIF (solar-induced fluorescence)
    // pipeline when it is active. They are ignored by the pure reflectance/
    // transmittance PROSPECT calculation performed by LeafOptics. When
    // LeafOptics::run() is called, it writes these values alongside the PROSPECT
    // parameters to global data keyed by the spectrum label so that the radiation
    // model can look them up per primitive.

    //! Violaxanthin-to-zeaxanthin conversion state, [0, 1]. 0 = dark-adapted
    //! (all violaxanthin), 1 = light-stressed (all zeaxanthin). Drives the carotenoid
    //! absorption term in Fluspect-B. Static per leaf-type; users wanting dynamic
    //! V2Z should call LeafOptics::run() again with an updated value.
    float V2Z = 0.f;

    //! Intrinsic fluorescence quantum efficiency scalar. Defaults to 1 so the final
    //! Fluspect emission is scaled by the radiation plugin's own per-leaf Phi_F
    //! (van der Tol 2014). Users with a calibrated fqe can set it here, and the
    //! radiation pipeline multiplies Phi_F × fqe at emission time.
    float fqe = 1.f;

    // Default values for Prospect-D
    // float N=1.5;  float CHL= 30.0 ;  float CAR = 10.0;  float ANT = 1.0; float Brown=0.0; float EWT= 0.015; float LMA = 0.009;

    // Default values for Prospect-PRO
    //  float N=1.5;  float CHL= 40.0 ;  float CAR = 10.0;  float ANT = 0.5; float Brown=0.0; float EWT= 0.015; float pro = 0.001; float carbon = 0.009;

    LeafOpticsProperties() {};

    LeafOpticsProperties(float chlorophyllcontent, float carotenoidcontent, float anthocyancontent, float watermass, float drymass, float protein, float carbonconstituents) :
        chlorophyllcontent(chlorophyllcontent), carotenoidcontent(carotenoidcontent), anthocyancontent(anthocyancontent), watermass(watermass), drymass(drymass), protein(protein), carbonconstituents(carbonconstituents) {
    }
};

//! Parameters for nitrogen-based automatic leaf optics calculation
/**
 * When passed to LeafOptics::run(), chlorophyll and carotenoid content are automatically
 * computed from leaf nitrogen data ("leaf_nitrogen_gN_m2" object data). All other PROSPECT
 * parameters use the values specified in this structure.
 *
 * The conversion from nitrogen to chlorophyll follows:
 * - Cab (ug/cm2) = N_area (g/m2) * 100 * f_photosynthetic * N_to_Cab_coefficient
 * - Car (ug/cm2) = Cab * Car_to_Cab_ratio
 *
 * Adaptive binning groups leaves by nitrogen content to limit the number of unique spectra,
 * improving computational efficiency in radiation calculations.
 */
struct LeafOpticsProperties_Nauto {

    // === Nitrogen-to-pigment conversion coefficients ===

    //! Fraction of leaf nitrogen in photosynthetic machinery [0-1]
    float f_photosynthetic = 0.50f;

    //! Chlorophyll per unit photosynthetic nitrogen (g chlorophyll per g N)
    /** Cab (ug/cm2) = N_area (g/m2) * 100 * f_photosynthetic * N_to_Cab_coefficient. Only the product with f_photosynthetic matters: the defaults give 0.20 g chlorophyll per g leaf N,
     * a model assumption rather than a measured value; plausible values of the product range from about 0.10 (sun leaves) to 0.30 (shade leaves). See the LeafOptics documentation. */
    float N_to_Cab_coefficient = 0.40f;

    //! Carotenoid to chlorophyll ratio
    /** Car = Cab * Car_to_Cab_ratio */
    float Car_to_Cab_ratio = 0.25f;

    // === Fixed PROSPECT parameters (not derived from nitrogen) ===

    float numberlayers = 1.5f; //!< Leaf structure parameter (N)
    float anthocyancontent = 1.0f; //!< Anthocyanin content (ug/cm2)
    float brownpigments = 0.0f; //!< Brown pigment content (senescence indicator)
    float watermass = 0.015f; //!< Equivalent water thickness (g/cm2)
    float drymass = 0.006f; //!< Leaf mass per area (g/cm2)
    float protein = 0.0f; //!< Protein content (g/cm2) - for PROSPECT-PRO
    float carbonconstituents = 0.0f; //!< Carbon constituents (g/cm2) - for PROSPECT-PRO

    // === Fluspect-B SIF parameters (optional, fixed per bin) ===
    float V2Z = 0.f;   //!< Violaxanthin-zeaxanthin conversion state, [0, 1]. See LeafOpticsProperties.
    float fqe = 1.f;   //!< Intrinsic fluorescence quantum efficiency scalar. See LeafOpticsProperties.

    // === Adaptive binning configuration ===

    //! Number of spectrum bins
    /** Bin centres are spaced evenly across the nitrogen range the leaves span; a single bin is used when every leaf holds the same nitrogen */
    uint num_bins = 20;

    //! Relative nitrogen change threshold for reassignment (0 disables it)
    /** Leaf must change by this fraction of its bin centre to be considered for reassignment. Off by default: with bins evenly spaced a
     * relative threshold can hold leaves at high nitrogen several bins away from the one that represents them. */
    float reassignment_threshold = 0.0f;

    //! Minimum absolute nitrogen change for reassignment (g/m2)
    /** Hysteresis: a leaf is reassigned only once it has moved this far from its bin centre, and its new bin must be closer by at least half of it, so a leaf
     * hovering on a bin boundary does not flicker between two spectra */
    float min_reassignment_change = 0.05f;
};

class LeafOptics {
public:
    //! Constructor
    LeafOptics(helios::Context *a_context);

    //! Self-test
    /**
     * \return 0 if test was successful, 1 if test failed
     */
    static int selfTest(int argc = 0, char **argv = nullptr);

    //! Run the LeafOptics model to generate reflectivity and transmissivity spectra, create associated global data, and assign to specified primitives.
    /**
     * \param[in] UUIDs UUIDs for primitives that will be assigned the generated reflectivity and transmissivity spectra.
     * \param[in] leafproperties LeafOptics properties.
     * \param[in] label label of spectra that will be created. This label will be appended to "leaf_reflectivity_" and "leaf_transmissivity_" (e.g., "leaf_reflectivity_bean" if the label is "bean").
     * \note A primitive carrying the primitive data "spectral_class_map" (a class map, as PlantArchitecture records for leaves whose texture has one) is given a spectral texture whose classes are derived from these properties, as described in \ref
     * LeafOpticsClassMaps.
     */
    void run(const std::vector<uint> &UUIDs, const LeafOpticsProperties &leafproperties, const std::string &label);

    //! Run the LeafOptics model to generate reflectivity and transmissivity spectra and create associated global data
    /**
     * \param[in] leafproperties LeafOptics properties.
     * \param[in] label label of spectra that will be created. This label will be appended to "leaf_reflectivity_" and "leaf_transmissivity_" (e.g., "leaf_reflectivity_bean" if the label is "bean").
     */
    void run(const LeafOpticsProperties &leafproperties, const std::string &label);

    //! Run the LeafOptics model and assign the spectra to a named material, so that every primitive using the material has them
    /**
     * The spectra are created as global data as by run(), and their labels are set once on the material as the material data "reflectivity_spectrum", "transmissivity_spectrum" and "fluspect_spectrum", which the radiation model reads
     * for every primitive of the material, ahead of primitive data with the same labels. For a large canopy this takes much less memory than setting the labels on each primitive.
     * \param[in] material_label Label of a named material (see Context::addMaterial()). Automatic materials (labels beginning with "__auto_", and the default material) are shared by every primitive of the same color or texture and are refused; a "__copy_" material, a primitive's own copy of a named material, is accepted.
     * \param[in] leafproperties LeafOptics properties.
     * \param[in] label label of spectra that will be created. This label will be appended to "leaf_reflectivity_" and "leaf_transmissivity_" (e.g., "leaf_reflectivity_bean" if the label is "bean").
     * \note Spectral textures from class maps (\ref LeafOpticsClassMaps) and the optional output primitive data are per primitive, so they are not made here; use run() with the primitives' UUIDs for them.
     */
    void runOnMaterial(const std::string &material_label, const LeafOpticsProperties &leafproperties, const std::string &label);

    //! LeafOptics model kernel
    /**
     * \param[in] numberlayers number of layers in the leaf
     * \param[in] Chlorophyllcontent chlorophyll content in the leaf
     * \param[in] carotenoidcontent carotenoid content in the leaf
     * \param[in] anthocyancontent anthocyan content in the leaf
     * \param[in] brownpigments brown pigment content in the leaf
     * \param[in] watermass water mass in the leaf
     * \param[in] drymass dry mass in the leaf
     * \param[in] protein protein content in the leaf
     * \param[in] carbonconstituents carbon constituents in the leaf
     * \param[out] reflectivities_fit reflectivities of the leaf at each of the 2101 wavelengths. Any existing contents are overwritten.
     * \param[out] transmissivities_fit transmissivities of the leaf at each of the 2101 wavelengths. Any existing contents are overwritten.
     */
    void PROSPECT(float numberlayers, float Chlorophyllcontent, float carotenoidcontent, float anthocyancontent, float brownpigments, float watermass, float drymass, float protein, float carbonconstituents, std::vector<float> &reflectivities_fit,
                  std::vector<float> &transmissivities_fit);

    //! Get the leaf spectra
    /**
     * \param[in] leafproperties LeafOptics properties.
     * \param[out] reflectivities_fit reflectivities of the leaf. Any existing contents are overwritten.
     * \param[out] transmissivities_fit transmissivities of the leaf. Any existing contents are overwritten.
     * \note Throws a runtime error if numberlayers is less than 1 or if any constituent content is negative.
     */
    void getLeafSpectra(const LeafOpticsProperties &leafproperties, std::vector<helios::vec2> &reflectivities_fit, std::vector<helios::vec2> &transmissivities_fit);

    //! Set leaf optical properties for a set of primitives
    /**
     * \param[in] UUIDs UUIDs for primitives for which optical properties should be set.
     * \param[in] leafproperties LeafOptics properties.
     */
    void setProperties(const std::vector<uint> &UUIDs, const LeafOpticsProperties &leafproperties);

    //! Get PROSPECT parameters from reflectivity spectrum for a set of primitives
    /**
     * \param[in] UUIDs UUIDs for primitives to query. For each primitive, this method retrieves the "reflectivity_spectrum" primitive data and checks if it matches a spectrum generated by this LeafOptics instance. If a match is found, the
     * corresponding PROSPECT model parameters are assigned as primitive data using the same labels as setProperties() ("chlorophyll", "carotenoid", "anthocyanin", "brown", "water", "drymass", "protein", "cellulose"). Primitives without matching
     * spectra are silently skipped.
     */
    void getPropertiesFromSpectrum(const std::vector<uint> &UUIDs);

    //! Get PROSPECT parameters from reflectivity spectrum for a single primitive
    /**
     * \param[in] UUID UUID for primitive to query. This method retrieves the "reflectivity_spectrum" primitive data and checks if it matches a spectrum generated by this LeafOptics instance. If a match is found, the corresponding PROSPECT model
     * parameters are assigned as primitive data using the same labels as setProperties() ("chlorophyll", "carotenoid", "anthocyanin", "brown", "water", "drymass", "protein", "cellulose"). If no matching spectrum is found, the primitive is silently
     * skipped.
     */
    void getPropertiesFromSpectrum(uint UUID);

    //! Get leaf optical properties from the built-in species library
    /**
     * \param[in] species Name of the species to retrieve properties for (e.g., "default"). Species names are case-insensitive.
     * \param[out] leafproperties LeafOpticsProperties struct to be populated with the species-specific properties. It is left unchanged if the species is not in the library, which raises an error listing the species that are.
     */
    void getPropertiesFromLibrary(const std::string &species, LeafOpticsProperties &leafproperties);

    //! Disable command-line output messages from this plug-in
    void disableMessages();

    //! Enable command-line output messages from this plug-in
    void enableMessages();

    //! Add optional primitive data output
    /**
     * \param[in] label Label of the primitive data to output. Available labels: "chlorophyll", "carotenoid", "anthocyanin", "brown", "water", "drymass", "protein", "cellulose".
     */
    void optionalOutputPrimitiveData(const char *label);

    //! Run nitrogen-based leaf optics for the specified primitives
    /**
     * Computes leaf optical properties based on nitrogen content. Groups primitives by parent
     * object, reads "leaf_nitrogen_gN_m2" from each object, and assigns spectra accordingly.
     *
     * Behavior depends on call sequence:
     * - First call: Creates adaptive spectrum bins based on nitrogen distribution, generates
     *   PROSPECT spectra for each bin, assigns primitives to bins.
     * - Subsequent calls: New primitives assigned to nearest existing bin, removed primitives
     *   untracked, existing primitives checked for nitrogen changes and reassigned if threshold exceeded.
     *
     * All primitives belonging to the same parent object receive the same spectrum.
     *
     * \param[in] UUIDs Primitive UUIDs of leaf surfaces
     * \param[in] params Nitrogen-auto parameters specifying conversion coefficients, fixed PROSPECT values, and binning configuration
     *
     * \note Requires "leaf_nitrogen_gN_m2" object data to be set on each leaf object (typically by PlantArchitecture::NitrogenModel)
     * \note A primitive carrying the primitive data "spectral_class_map" is given a spectral texture whose classes are derived from its bin's properties, as described in \ref LeafOpticsClassMaps.
     */
    void run(const std::vector<uint> &UUIDs, const LeafOpticsProperties_Nauto &params);

    //! Give each leaf the spectra for the value of one of its object data
    /**
     * Groups the primitives by parent object and reads a whole-number object data value from each object, such as the "leaf_texture_stage" that PlantArchitecture writes for leaves that change appearance as they age. Each primitive gets the spectra calculated from the properties at that index, labelled as for run(const std::vector<uint> &, const LeafOpticsProperties &, const std::string &) with the label <code>label_value</code>, such as "leaf_reflectivity_leaf_stage_2".
     * Call it again after the object data changes, such as after each time step, to give primitives the spectra for their new value and to give new primitives their spectra.
     * \param[in] UUIDs Primitive UUIDs of leaf surfaces. Every one must belong to an object with the object data.
     * \param[in] object_data_label Label of the object data, which must be of type int or uint.
     * \param[in] properties PROSPECT properties for each value of the object data, starting from 0. Every value present must have an entry.
     * \param[in] label Label from which the labels of the spectra are made.
     * \note A primitive cannot be given spectra both by this method and by run(const std::vector<uint> &, const LeafOpticsProperties_Nauto &), which would overwrite each other's spectra, so an error is raised if a primitive given spectra by one is passed to the other.
     */
    void runFromObjectData(const std::vector<uint> &UUIDs, const std::string &object_data_label, const std::vector<LeafOpticsProperties> &properties, const std::string &label);

    //! Give each leaf the spectra of its own species, for plants of the PlantArchitecture library
    /**
     * Reads the object data "leaf_optics_species" of each primitive's parent object, which the plants of the PlantArchitecture library carry on their leaves, and gives the primitives the spectra calculated
     * from that entry of the species library (see getPropertiesFromLibrary()), as run(const std::vector<uint> &, const LeafOpticsProperties &, const std::string &) does with the species as label.
     * Without this the radiation model gives such leaves the same spectra by default. Calling it adds what needs the leaf optics model: spectra for the classes of a leaf with a class map, and the
     * properties that chlorophyll fluorescence is calculated from.
     * \param[in] UUIDs Primitive UUIDs of leaf surfaces. Every one must belong to an object with the object data.
     */
    void runFromLeafSpecies(const std::vector<uint> &UUIDs);

    //! Update nitrogen-based spectra for currently tracked primitives
    /**
     * Efficient update method for when nitrogen values have changed but no leaves have been added.
     * Re-reads nitrogen from parent objects and reassigns primitives if the change exceeds configured
     * thresholds. If the nitrogen of a leaf has moved outside the range of the existing bins, the bins
     * are rebuilt over the present nitrogen values, as run() does. Leaves that have been deleted since
     * are no longer tracked.
     *
     * This is equivalent to calling run() with the same UUIDs but faster since it skips
     * primitive grouping and the search for new leaves.
     *
     * \note Nitrogen mode must be active (run() called with LeafOpticsProperties_Nauto)
     */
    void updateNitrogenBasedSpectra();

private:
    std::vector<float> R_spec_normal, R_spec_diffuse, wave_length, Rtotal, Ttotal;

    //!  400...2500 nm fixed wavelength range of input spectra specifying refractive index,...,absorption_drymass
    const uint nw = 2101;

    //! Copy of a pointer to the context
    helios::Context *context;
    //! Map to track spectrum labels and their corresponding PROSPECT parameters
    std::map<std::string, LeafOpticsProperties> spectrum_parameters_map;

    //! A class of a leaf class map, relative to the leaf's own properties
    struct LeafClassDefinition {
        float chlorophyll_scale; //!< Factor on the leaf's chlorophyll and carotenoid contents
        float visible_reflectance_scale; //!< Factor on its visible reflectance (below 700 nm, blending to 1 at 750 nm)
    };

    //! Class definitions of each class map read so far, keyed by the class map's path
    std::map<std::string, std::vector<LeafClassDefinition>> class_map_definitions;

    //! Properties each class palette was last built from, keyed by palette label, so that a palette's spectra are recomputed only when the properties change
    std::map<std::string, LeafOpticsProperties> class_palette_properties;

    //! The primitives carrying the primitive data "spectral_class_map", grouped by class map, with each class map's definitions read and checked
    /**
     * Raises an error, before anything is changed, if a class map or its class definitions cannot be used.
     */
    std::map<std::string, std::vector<uint>> collectClassMaps(const std::vector<uint> &UUIDs);

    //! Read and check the class definitions in the XML file beside a class map
    const std::vector<LeafClassDefinition> &classDefinitions(const std::string &class_map_file);

    //! Give primitives grouped by class map (from collectClassMaps()) spectral textures whose class spectra are derived from the given properties
    void assignClassMapSpectra(const std::map<std::string, std::vector<uint>> &UUIDs_by_class_map, const LeafOpticsProperties &properties, const std::string &label);
    //! Built-in species library containing PROSPECT-D parameters for common plant species
    std::map<std::string, LeafOpticsProperties> species_library;
    //! Initialize the species library with PROSPECT-D parameters from LOPEX93 dataset
    void initializeSpeciesLibrary();
    //! Default input values for grasses (*_g) and non-grasses (estimated medians from Lopex and Angers datasets)
    //! These are used for gap-filling for primitives with missing input values
    float chlorophyll_default = 43.0; //! Total chlorophyll (micro_g/cm^2)
    float chlorophyll_default_grass = 57.0;
    float carotenoid2chlorophyll = 0.23; //! Carotenoid to Chlorophyll ratio
    float carotenoid2chlorophyll_grass = 0.21;
    float anthocyanin2carotenoid = 0.06; //! Anthocyanin to Carotenoid  ratio
    float anthocyanin2carotenoid_grass = 0.006;
    float drymass2chlorophyll = 1.2669e-04; //! Leaf mass per area to Chlorophyll ratio
    float drymass2chlorophyll_grass = 9.2196e-05;
    float watercontent = 0.9; //!  water content

    //
    std::vector<float> refractiveindex, absorption_chlorophyll, absorption_carotenoid, absorption_anthocyanin, absorption_brown, absorption_water, absorption_drymass;
    std::vector<float> absorption_protein, absorption_carbonconstituents;
    std::vector<float> Rcof, Tcof;
    //  std::vector<float> R_spec_normal, R_spec_diffuse, wave_length;

    //! Validate PROSPECT input parameters, throwing if any value is unphysical
    /**
     * \param[in] leafproperties LeafOptics properties to validate.
     * \note Throws a runtime error if the structure parameter is less than 1 or if any constituent content is negative.
     */
    void validateProperties(const LeafOpticsProperties &leafproperties);

    float transmittance(double k);
    // Computes the diffuse transmittance through an elementary layer

    void surface(float degree, std::vector<float> &reflectivities);
    // Computes surface reflectances for normal and diffuse light incidence

    bool message_flag = true;

    //! Names of additional primitive data to add to the Context
    std::vector<std::string> output_prim_data;

    // === Nitrogen mode state ===

    //! Flag indicating nitrogen-based automatic mode is active
    bool nitrogen_mode_active = false;

    //! Stored parameters for nitrogen mode
    LeafOpticsProperties_Nauto nitrogen_params;

    //! Structure representing a spectrum bin for nitrogen-based mode
    struct SpectrumBin {
        float N_center; //!< Bin center nitrogen value (g/m2)
        std::string spectrum_label; //!< Label suffix (e.g., "Nauto_0")
    };

    //! Bins for nitrogen-based spectrum assignment
    std::vector<SpectrumBin> nitrogen_bins;

    //! Structure tracking object assignment to spectrum bins
    struct ObjectAssignment {
        uint bin_index; //!< Current bin assignment
        float N_at_assignment; //!< Nitrogen when assigned (for change detection)
        std::vector<uint> primitive_UUIDs; //!< All primitives in this object
    };

    //! Map from object ID to its bin assignment (objID -> assignment)
    std::map<uint, ObjectAssignment> object_assignments;

    //! Reverse lookup from primitive UUID to parent object ID
    std::map<uint, uint> primitive_to_object;

    //! Primitives given spectra by runFromObjectData(), so that run() with LeafOpticsProperties_Nauto does not also give them spectra
    std::set<uint> object_data_mode_UUIDs;

    // === Nitrogen mode helper methods ===

    //! Convert nitrogen concentration to PROSPECT parameters
    LeafOpticsProperties computePropertiesFromNitrogen(float N_area_gN_m2, const LeafOpticsProperties_Nauto &params);

    //! Group primitive UUIDs by their parent object ID
    std::map<uint, std::vector<uint>> groupPrimitivesByObject(const std::vector<uint> &UUIDs);

    //! Create adaptive bins based on nitrogen value distribution
    void createAdaptiveBins(const std::vector<float> &nitrogen_values);

    //! Find the nearest bin index for a given nitrogen value
    uint findNearestBin(float N_value);

    //! Check whether any nitrogen value lies outside the range spanned by the current bins
    /**
     * A value beyond the outermost bin centers by more than half the mean bin spacing cannot be
     * represented by the existing bins, and would otherwise be clamped to an extreme bin.
     */
    bool nitrogenOutsideBinRange(const std::vector<float> &nitrogen_values);

    //! Assign every object to its nearest bin and rebuild the object and primitive tracking maps
    void assignObjectsToNearestBins(const std::map<uint, std::vector<uint>> &object_groups, const std::map<uint, float> &object_nitrogen);

    //! Check if an object should be reassigned based on nitrogen change
    bool shouldReassign(float current_N, uint current_bin);

    //! Check if moving to a new bin represents significant improvement (hysteresis)
    bool isSignificantImprovement(float current_N, uint old_bin, uint new_bin);

    //! Assign spectrum labels to primitives based on bin index
    void assignSpectrumToPrimitives(const std::vector<uint> &UUIDs, uint bin_index);
};
