/** \file "SimpleCanopyModel.h" Primary header file for SimpleCanopy plug-in.

    Copyright (C) 2016-2026 Brian Bailey

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, version 2.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.
*/

#ifndef HELIOS_SIMPLECANOPYMODEL_H
#define HELIOS_SIMPLECANOPYMODEL_H

#include "BoundaryLayerConductanceModel.h"
#include "CollisionDetection.h"
#include "Context.h"
#include "PlantArchitecture.h"

#include <map>
#include <string>
#include <vector>

//! Shape of the crown envelope used to bound each plant.
enum class EnvelopeShape {
    RECT_PRISM,  //!< Axis-aligned-in-PCA-frame oriented box (vertical axis = +z).
    ELLIPSOID    //!< Axis-aligned-in-PCA-frame ellipsoid (vertical semi-axis = +z).
};

//! Rule used to size a fitted crown envelope from the leaf positions.
/**
 * `PERCENTILE_TRIM` (default) takes the half-extent along each envelope axis as half the
 * distance between the (trim, 100 − trim) area-weighted percentiles of the leaf centroids,
 * and centers the envelope between them. The trim percentile is a free parameter, and the
 * envelope volume (and so the absorbed radiation) is sensitive to it.
 *
 * `MOMENT_MATCHED` centers the envelope on the area-weighted mean leaf position and sizes
 * each axis so that leaf area spread uniformly through the envelope has the same variance
 * along that axis as the actual leaves: semi-axis `sqrt(5·σ²)` for an ellipsoid and
 * half-extent `sqrt(3·σ²)` for a rectangular prism. It has no free parameter, but it is not
 * robust to stray leaves far from the crown, which inflate the variance.
 */
enum class EnvelopeSizing {
    PERCENTILE_TRIM,  //!< Half-extents from trimmed leaf-position percentiles.
    MOMENT_MATCHED    //!< Half-extents from leaf-position variance about the mean.
};

//! Ray-sampling strategy used by \ref SimpleCanopyModel::run.
/**
 * `PER_CROWN_SILHOUETTE` (default) treats every crown as isolated: each crown gets
 * its own silhouette sampler and a per-crown path-length PDF, and shading between crowns
 * is ignored. Leaf and soil scattering, terrain and \ref SimpleCanopyModel::runLongwave
 * are not available in this mode.
 *
 * `CANOPY_WIDE` launches a single set of rays over the whole canopy and walks the
 * envelopes each ray crosses in order, so upstream crowns attenuate the flux reaching
 * downstream ones (Beer's law). It agrees with `PER_CROWN_SILHOUETTE` when crowns do not
 * shade each other.
 */
enum class SamplingMode {
    PER_CROWN_SILHOUETTE,  //!< Per-crown silhouette sampler; no inter-crown shadowing.
    CANOPY_WIDE            //!< Canopy-wide launcher with upstream attenuation.
};

//! Lateral boundary condition used by the `CANOPY_WIDE` sampling mode.
/**
 * `DISCARD` (default) lets rays that exit the canopy footprint laterally simply leave
 * — appropriate for scenes of isolated trees in an open field. `PERIODIC` tiles the
 * canopy footprint horizontally so rays wrap around (matches the boundary convention
 * used by the `radiation` plug-in for row-crop scenes). `PERIODIC` requires a footprint
 * set with \ref SimpleCanopyModel::setCanopyFootprint.
 */
enum class LateralBC {
    DISCARD,
    PERIODIC
};

//! Optical properties of a single radiation band.
/**
 * Used by \ref SimpleCanopyModel::setBand to register a band for absorption calculation.
 * Leaf reflectivity and transmissivity set how leaves scatter the band, and soil reflectivity
 * sets how much of the radiation reaching the ground is reflected back up into the canopy.
 */
struct SimpleCanopyBandProperties {
    float rho_leaf = 0.f;  //!< Leaf reflectivity in this band, in [0, 1].
    float tau_leaf = 0.f;  //!< Leaf transmissivity in this band, in [0, 1].
    float rho_soil = 0.f;  //!< Soil reflectivity in this band, in [0, 1].
};

//! Sunlit and shaded proxy leaf primitives standing in for the leaves of one crown.
/**
 * Created by \ref SimpleCanopyModel::createProxyLeaves. Each proxy is a small two-sided patch that
 * carries the absorbed radiation per unit leaf area of its class, so that the leaf-level plug-ins
 * (boundary-layer conductance, stomatal conductance, energy balance, photosynthesis) can be run on
 * two primitives per crown instead of on every leaf.
 */
struct ProxyLeaves {
    uint sunlit_UUID = 0;  //!< Proxy for the crown's sunlit leaves.
    uint shaded_UUID = 0;  //!< Proxy for the crown's shaded leaves.
};

//! Leaf gas exchange and temperature of one plant, scaled up from its proxy leaves.
/**
 * Returned by \ref SimpleCanopyModel::getPlantLeafExchange. Each flux is the proxy's flux per unit
 * leaf area times the plant's sunlit or shaded leaf area, summed over the two classes.
 */
struct PlantLeafExchange {
    float leaf_area = 0.f;               //!< One-sided leaf area of the plant (m^2).
    float sunlit_leaf_area = 0.f;        //!< Sunlit part of `leaf_area` (m^2).
    float net_photosynthesis = 0.f;      //!< Net CO2 assimilation of the plant (µmol s⁻¹).
    float latent_flux = 0.f;             //!< Latent heat flux from the plant's leaves (W).
    float sensible_flux = 0.f;           //!< Sensible heat flux from the plant's leaves (W).
    float transpiration = 0.f;           //!< Transpiration of the plant, latent_flux / 44000 J mol⁻¹ (mol s⁻¹).
    float mean_leaf_temperature = 0.f;   //!< Leaf-area-weighted mean leaf temperature (K).
};

//! Placement of a crown's fruit, as the fraction of its fruit in bins of relative height and depth within the envelope.
/**
 * Used by \ref SimpleCanopyModel::addFruitProbesFromDistribution to place fruit probes where fruit is known
 * (or assumed) to be, for example from fruit counts by canopy zone. Relative height runs from 0 at the bottom of
 * the envelope to 1 at its top. Relative depth runs from 0 at the envelope's side surface to 1 on its vertical
 * axis, measured across the horizontal section of the envelope at that height: for an ellipsoid, one minus the
 * point's radius relative to the radius of the section's ellipse; for a rectangular prism, one minus the larger
 * of its two relative horizontal distances from the axis. Within a bin, fruit is spread uniformly by volume,
 * and over all azimuths.
 *
 * `fraction` holds `N_height × N_depth` values, row-major by height: the value for height bin i (from the bottom)
 * and depth bin j (from the surface) is `fraction[i * N_depth + j]`. The values must be non-negative; they are
 * normalized to sum to one.
 */
struct FruitDistribution {
    uint N_height = 1;            //!< Number of equal bins of relative height, from the bottom of the envelope.
    uint N_depth = 1;             //!< Number of equal bins of relative depth, from the envelope's side surface.
    std::vector<float> fraction;  //!< Fraction of the fruit in each bin (row-major by height; normalized to sum to one).
};

//! A point at which simplecanopy estimates the radiation and temperature of a fruit.
/**
 * Each probe stands for one fruit, or for `weight` fruit when the fruit of a plant were subsampled, of
 * the given diameter, treated as a sphere. It carries two proxy primitives on which the leaf-level plug-ins
 * are run: one for the fruit if it is in the sun, one for the fruit if it is shaded (see
 * \ref SimpleCanopyModel::addFruitProbesFromPlant).
 */
struct FruitProbe {
    uint plantID = 0;                                    //!< Plant the fruit belongs to.
    helios::vec3 position = helios::make_vec3(0, 0, 0);  //!< Center of the fruit.
    float diameter = 0.f;                                //!< Diameter of the sphere standing for the fruit (m).
    float weight = 1.f;                                  //!< Number of fruit the probe stands for.
    std::vector<uint> source_UUIDs;                      //!< Primitives of the fruit, for probes made from plant geometry (empty otherwise).
    //! Fraction of the fruit's view, in every direction, not blocked by other fruit, for probes without fruit geometry.
    /**
     * Fruit borne in compact clusters (grape bunches) shade one another. For probes made from plant geometry
     * (\ref SimpleCanopyModel::addFruitProbesFromPlant) this is computed for each direction by tracing rays against the
     * other fruit, and this value is not used; for other probes it is given when they are added (1: no shading by fruit).
     */
    float fruit_transmittance = 1.f;
    uint sunlit_UUID = 0;                                //!< Proxy primitive for the fruit in the sun.
    uint shaded_UUID = 0;                                //!< Proxy primitive for the fruit in the shade.
};

//! Radiation and temperature of one fruit probe.
/**
 * Returned by \ref SimpleCanopyModel::getFruitProbeStates. The fruit is in the sun with probability
 * `sunlit_probability`, at temperature `temperature_sunlit`, and otherwise in the shade at
 * `temperature_shaded`.
 */
struct FruitProbeState {
    helios::vec3 position = helios::make_vec3(0, 0, 0);  //!< Center of the fruit.
    float diameter = 0.f;                                //!< Diameter of the fruit (m).
    float weight = 1.f;                                  //!< Number of fruit the probe stands for.
    float sunlit_probability = 0.f;                      //!< Probability that the sun is visible from the fruit past the leaves, from the last \ref SimpleCanopyModel::run with a direct beam.
    float sun_fruit_transmittance = 1.f;                 //!< Fraction of the fruit's sunward projected area not shaded by other fruit, from the last \ref SimpleCanopyModel::run.
    float temperature_sunlit = 0.f;                      //!< Temperature of the fruit in the sun (K), from its sunlit proxy.
    float temperature_shaded = 0.f;                      //!< Temperature of the fruit in the shade (K), from its shaded proxy.
};

//! Fruit temperature of one plant, from its fruit probes.
/**
 * Returned by \ref SimpleCanopyModel::getPlantFruitTemperature. Means are over fruit (weighted by
 * FruitProbe::weight), each fruit being in the sun with its probe's sunlit probability.
 */
struct PlantFruitTemperature {
    float fruit_count = 0.f;               //!< Number of fruit, the sum of the probes' weights.
    float sunlit_fraction = 0.f;           //!< Expected fraction of the fruit that are in the sun.
    float mean_temperature = 0.f;          //!< Mean fruit temperature (K).
    float mean_sunlit_temperature = 0.f;   //!< Mean temperature of the fruit in the sun (K); 0 if no fruit can be in the sun.
    float mean_shaded_temperature = 0.f;   //!< Mean temperature of the fruit in the shade (K); 0 if every fruit is in the sun.
};

//! Leaf-angle distribution of a crown, which sets its projection function G.
/**
 * `FROM_LEAVES` takes G in every direction from the leaves the envelope was fit to (the area-weighted
 * mean of |n·Ω| over the leaf normals), which is exact for those leaves. The other values are
 * azimuthally uniform leaf inclination distributions g(θ_L), θ_L the zenith angle of the leaf normal
 * in [0, π/2], for envelopes injected with \ref SimpleCanopyModel::setCrownEnvelope without leaves.
 * Their G(θ) is the Ross (1981) projection integrated over g(θ_L).
 *
 * `BETA` is a Beta distribution in the parameterization used by the plantarchitecture plug-in and
 * \c helios::sample_Beta_distribution: θ_L/(π/2) ~ Beta(ν, μ), with mean inclination
 * (π/2)·ν/(μ + ν), set by `CrownEnvelope::Beta_mu_inclination` (μ) and `Beta_nu_inclination` (ν).
 * For example (μ, ν) = (2.770, 1.172) is planophile and (1.101, 1.930) close to spherical.
 *
 * The rest are the distributions of de Wit (1965): spherical sin θ_L (G = 0.5 in every direction),
 * planophile (2/π)(1 + cos 2θ_L), erectophile (2/π)(1 − cos 2θ_L), plagiophile (2/π)(1 − cos 4θ_L),
 * extremophile (2/π)(1 + cos 4θ_L) and uniform 2/π.
 */
enum class LeafAngleDistribution {
    FROM_LEAVES,   //!< G from the leaves the envelope was fit to.
    BETA,          //!< Beta distribution of inclination (CrownEnvelope::Beta_mu_inclination, Beta_nu_inclination).
    SPHERICAL,     //!< Spherical (G = 0.5).
    PLANOPHILE,    //!< Mostly horizontal leaves.
    ERECTOPHILE,   //!< Mostly vertical leaves.
    PLAGIOPHILE,   //!< Mostly oblique (45°) leaves.
    EXTREMOPHILE,  //!< Mostly horizontal or vertical leaves.
    UNIFORM,       //!< Leaf inclination uniformly distributed.
    TABULATED      //!< G given as a table over direction (CrownEnvelope::tabulated_G).
};

//! Projection function G of a de Wit leaf-angle distribution for a direction of zenith angle θ.
/**
 * \param[in] distribution A de Wit distribution (not `FROM_LEAVES`, `BETA` or `TABULATED`; see \ref leafAngleBetaDistributionG).
 * \param[in] cos_zenith Cosine of the direction's zenith angle; G depends on its magnitude only.
 * \return G, the mean projection of unit leaf area on a plane perpendicular to the direction.
 */
[[nodiscard]] float leafAngleDistributionG(LeafAngleDistribution distribution, float cos_zenith);

//! Projection function G of a Beta leaf inclination distribution for a direction of zenith angle θ.
/**
 * Uses the parameterization of the plantarchitecture plug-in: θ_L/(π/2) ~ Beta(ν, μ), with mean
 * inclination (π/2)·ν/(μ + ν) (see \ref LeafAngleDistribution).
 * \param[in] Beta_mu_inclination First parameter μ of the Beta distribution, > 0.
 * \param[in] Beta_nu_inclination Second parameter ν of the Beta distribution, > 0.
 * \param[in] cos_zenith Cosine of the direction's zenith angle; G depends on its magnitude only.
 * \return G, the mean projection of unit leaf area on a plane perpendicular to the direction.
 */
[[nodiscard]] float leafAngleBetaDistributionG(float Beta_mu_inclination, float Beta_nu_inclination, float cos_zenith);

//! Per-crown radiation result emitted by \ref SimpleCanopyModel::run.
struct CrownResult {
    uint plantID = 0;              //!< Plant the result belongs to.
    float G = 0.5f;                //!< Area-weighted G at the sun direction used in run().
    float silhouette_area = 0.f;   //!< S(θ_s) — projected silhouette at sun direction (m²).
    float ground_footprint = 0.f;  //!< S(0) — horizontal projection at vertical sun (m²).
    float LAI = 0.f;               //!< Per-plant LAI = leaf_area_total / ground_footprint.
    float P_l = 0.f;               //!< Fraction of the direct beam crossing the silhouette that the crown's leaves intercept, before scattering; in canopy-wide mode it includes shading by upstream crowns.
    float Q_abs_direct = 0.f;      //!< Absorbed radiation from the direct beam, including beam radiation scattered by leaves.
    float Q_abs_diffuse = 0.f;     //!< Absorbed radiation from the diffuse sky, including sky radiation scattered by leaves.
    float Q_abs_soil = 0.f;        //!< Absorbed radiation reflected up by the soil (beam and sky).
    float Q_abs_crown = 0.f;       //!< Total absorbed radiation, the sum of Q_abs_direct, Q_abs_diffuse and Q_abs_soil.
    float Q_intercepted = 0.f;     //!< Q_abs_crown / silhouette_area at the direct sun direction.
    float recollision_probability = 0.f;  //!< Probability that radiation scattered by the crown's leaves hits a leaf again (0 without leaf scattering).

    //! Sunlit leaf-area fraction, weighted by leaf area along each sun-direction path.
    /**
     * This is the definition of Bailey (2025) Eq. 11 (absorbed beam fraction over projected
     * leaf area), not the equally weighted path average of Eqs. 8 and 10. It is 1 when the sun
     * is at or below the horizon.
     */
    float f_sun = 0.f;
    //! Shaded leaf-area fraction = 1 − f_sun (cached for convenience).
    float f_shade = 1.f;
    //! Absorbed flux per unit *sunlit* leaf area (W m⁻² or µmol m⁻² s⁻¹).
    //! Sunlit leaves absorb all of the unscattered direct beam, plus the share of scattered,
    //! diffuse and soil-reflected radiation that reaches them.
    float Q_abs_sunlit = 0.f;
    //! Absorbed flux per unit *shaded* leaf area: their share of the scattered, diffuse and
    //! soil-reflected radiation.
    float Q_abs_shaded = 0.f;
};

//! Per-plant crown envelope geometry produced by SimpleCanopyModel::fitCrownEnvelopes.
/**
 * The envelope is described in a local "PCA-frame" whose third axis is locked to world +z
 * (so only a single horizontal rotation `phi` is needed). `half_extents` are the half-sizes
 * along the two horizontal principal axes and the vertical axis. For ellipsoid shapes these
 * are the semi-axes (R_x, R_y, V).
 */
struct CrownEnvelope {
    uint plantID = 0;                 //!< plantID this envelope belongs to.
    helios::vec3 center = helios::make_vec3(0, 0, 0);  //!< World-space center of envelope.
    helios::vec3 half_extents = helios::make_vec3(0, 0, 0); //!< (a_x, a_y, a_z) in PCA-frame.
    float rotation_phi = 0.f;         //!< Rotation about +z from world-x to PCA-frame x-axis (radians).
    EnvelopeShape shape = EnvelopeShape::RECT_PRISM;  //!< Envelope shape: rectangular prism or ellipsoid.
    float leaf_area_total = 0.f;      //!< Sum of single-sided leaf primitive areas (m^2).
    float leaf_area_density = 0.f;    //!< a = leaf_area_total / V_envelope (m^2 m^-3).
    float G_zenith = 0.5f;            //!< G for a vertical direction (from the leaves, or from leaf_angle_distribution).
    //! Leaf-angle distribution that sets G. Fit envelopes take G from their leaves; an envelope injected
    //! with \ref SimpleCanopyModel::setCrownEnvelope for a plant without fitted leaves must name a distribution.
    LeafAngleDistribution leaf_angle_distribution = LeafAngleDistribution::FROM_LEAVES;
    float Beta_mu_inclination = 0.f;  //!< First Beta parameter μ of leaf inclination, for LeafAngleDistribution::BETA.
    float Beta_nu_inclination = 0.f;  //!< Second Beta parameter ν of leaf inclination, for LeafAngleDistribution::BETA.
    //! G over the upper hemisphere of directions, for LeafAngleDistribution::TABULATED.
    /**
     * Row-major, `tabulated_G_N_azimuth` values per zenith angle: zenith angles evenly spaced from 0 to 90°
     * inclusive, azimuths evenly spaced from 0 (towards +x, increasing towards +y) over 360°, so the value for
     * zenith node i and azimuth node j is `tabulated_G[i * tabulated_G_N_azimuth + j]`. G of a downward
     * direction is that of the opposite direction. G is interpolated linearly between the nodes, and must
     * average 1/2 over the hemisphere, as every leaf-angle distribution does.
     */
    std::vector<float> tabulated_G;
    uint tabulated_G_N_azimuth = 1;  //!< Azimuths per zenith angle in tabulated_G (1 for G independent of azimuth).
    //! Effective leaf length (m) given to the proxy leaves (\ref SimpleCanopyModel::createProxyLeaves) for the boundary-layer
    //! conductance. 0 takes it from the fitted leaves; an envelope without fitted leaves must set it to have proxy leaves.
    float leaf_length = 0.f;
    //! Length (m) of the effective leaf ellipse given to the proxy leaves as primitive data "leaf_length", for the "Graefe"
    //! boundary-layer conductance model. 0 takes it from the fitted leaves; an envelope without fitted leaves must set it to have proxy leaves.
    float leaf_ellipse_length = 0.f;
    //! Width (m) of the effective leaf ellipse given to the proxy leaves as primitive data "leaf_width". 0 takes it from the
    //! fitted leaves; an envelope without fitted leaves must set it, no larger than leaf_ellipse_length, to have proxy leaves.
    float leaf_ellipse_width = 0.f;
    //! Inclination (rad) of the proxy leaves, the angle of their normal from vertical, in [0, pi/2]. Negative takes the
    //! leaf-area-weighted mean inclination of the fitted leaves; an envelope without fitted leaves must set it to have proxy leaves.
    float leaf_inclination = -1.f;
    bool valid = false;               //!< True if fit succeeded for this plant.
};

//! Geometric-binomial / path-length-based simplified canopy radiation model.
/**
 * Computes per-crown sunlit / shaded leaf-area fractions and absorbed radiation fluxes
 * based on path-length distributions through fitted crown envelopes, following the
 * geometric binomial model of Ponce de Leon et al. 2025 (rect prism) and Ponce de Leon
 * et al. 2026 (ellipsoid), and the sunlit-fraction model of Bailey 2025. See the plug-in
 * documentation page for usage.
 */
class SimpleCanopyModel {
public:
    //! Construct the model bound to a Context and a PlantArchitecture instance.
    SimpleCanopyModel(helios::Context *context_ptr, PlantArchitecture *plantarchitecture_ptr);

    //! Suppress informational console messages.
    void disableMessages();

    //! Enable informational console messages (default).
    void enableMessages();

    //! Fit a crown envelope to an arbitrary list of leaf primitive UUIDs.
    /**
     * Convenience entry that bypasses PlantArchitecture lookups. The provided UUIDs are
     * treated as the leaf primitives belonging to a single plant identified by `plantID`.
     * The resulting envelope is stored internally and is also returned. Useful for testing
     * and for fitting envelopes to canopies built outside the plantarchitecture plug-in.
     *
     * \param[in] plantID Identifier under which to store the fitted envelope.
     * \param[in] leaf_UUIDs Primitive UUIDs that compose the leaf set.
     * \param[in] shape Envelope shape (RECT_PRISM or ELLIPSOID).
     * \param[in] trim_percentile_pct Percentile trim, in percent (only used with
     *            `EnvelopeSizing::PERCENTILE_TRIM`).
     * \return The fitted CrownEnvelope; check `.valid` to confirm the fit succeeded.
     */
    CrownEnvelope fitCrownEnvelopeFromUUIDs(uint plantID, const std::vector<uint> &leaf_UUIDs,
                                            EnvelopeShape shape, float trim_percentile_pct = 2.5f);

    //! Fit a crown envelope to every plant currently registered in the PlantArchitecture instance.
    /**
     * Clears any previously fitted envelopes before refitting all plants.
     *
     * \param[in] shape Envelope shape to fit (RECT_PRISM or ELLIPSOID).
     * \param[in] trim_percentile_pct Percentile (in percent, e.g. 2.5) trimmed from each end
     *            of the area-weighted leaf-centroid distribution along each axis, only used with
     *            `EnvelopeSizing::PERCENTILE_TRIM` (see \ref setEnvelopeSizing). The half-extent
     *            is taken as half the distance between the (trim_pct, 100-trim_pct) percentiles.
     *            0 reproduces the un-trimmed axis-aligned bounding box.
     */
    void fitCrownEnvelopes(EnvelopeShape shape, float trim_percentile_pct = 2.5f);

    //! Fit crown envelopes for a specified subset of plant IDs.
    /**
     * Each plantID must be known to the bound PlantArchitecture instance. The fit is
     * **additive**: envelopes for plants not in `plantIDs` are left untouched (call
     * \ref invalidate or \ref invalidateAll first if you want a clean slate). Pass a
     * one-element vector to fit a single plant.
     *
     * \param[in] plantIDs Subset of plant IDs to (re)fit.
     * \param[in] shape Envelope shape (RECT_PRISM or ELLIPSOID).
     * \param[in] trim_percentile_pct Percentile trim per axis, in percent (only used with
     *            `EnvelopeSizing::PERCENTILE_TRIM`).
     */
    void fitCrownEnvelopes(const std::vector<uint> &plantIDs, EnvelopeShape shape,
                           float trim_percentile_pct = 2.5f);

    //! Fit one shared envelope to each group of plants, such as the plants of a row.
    /**
     * Each group's envelope is fit to the combined leaves of all of its plants, so plants
     * whose foliage intermingles (a hedgerow, or closely spaced row-crop plants) are
     * represented by one continuous volume instead of overlapping per-plant envelopes.
     * \ref run still reports a \ref CrownResult for every plant: absorbed power, silhouette
     * area and ground footprint are divided among the group's plants in proportion to
     * their leaf area, and the sunlit fraction and per-leaf-area fluxes are those of the
     * whole group.
     *
     * The envelope is stored under the first plant ID of the group, which is its
     * `CrownEnvelope::plantID`; \ref getCrownEnvelope returns it for any plant of the
     * group. Like \ref fitCrownEnvelopes, the fit is additive.
     *
     * \param[in] plant_groups Groups of plant IDs known to the bound PlantArchitecture
     *            instance. Each group must be non-empty and no plant may appear twice.
     * \param[in] shape Envelope shape (RECT_PRISM or ELLIPSOID).
     * \param[in] trim_percentile_pct Percentile trim per axis, in percent (only used with
     *            `EnvelopeSizing::PERCENTILE_TRIM`).
     * \note Throws helios_runtime_error if a plant already belongs to a group that is not
     *       being refit as a whole; call \ref invalidate on it first.
     */
    void fitGroupEnvelopes(const std::vector<std::vector<uint>> &plant_groups, EnvelopeShape shape,
                           float trim_percentile_pct = 2.5f);

    //! Fit one shared envelope to the leaves of several plants given as primitive UUIDs.
    /**
     * Same as \ref fitGroupEnvelopes for a single group, but the leaves of each plant are
     * supplied directly, bypassing PlantArchitecture.
     *
     * \param[in] plantIDs Identifiers of the plants in the group (the first one keys the envelope).
     * \param[in] leaf_UUIDs_per_plant Leaf primitive UUIDs of each plant, in the order of `plantIDs`.
     * \param[in] shape Envelope shape (RECT_PRISM or ELLIPSOID).
     * \param[in] trim_percentile_pct Percentile trim per axis, in percent (only used with
     *            `EnvelopeSizing::PERCENTILE_TRIM`).
     * \return The fitted CrownEnvelope; check `.valid` to confirm the fit succeeded.
     */
    CrownEnvelope fitGroupEnvelopeFromUUIDs(const std::vector<uint> &plantIDs,
                                            const std::vector<std::vector<uint>> &leaf_UUIDs_per_plant,
                                            EnvelopeShape shape, float trim_percentile_pct = 2.5f);

    //! Select how envelopes are sized by subsequent fits.
    /**
     * Applies to \ref fitCrownEnvelopes, \ref fitCrownEnvelopeFromUUIDs, \ref fitGroupEnvelopes
     * and \ref fitGroupEnvelopeFromUUIDs called afterwards; envelopes already fit are not
     * changed. Default `EnvelopeSizing::PERCENTILE_TRIM`. Under `MOMENT_MATCHED` the trim
     * percentile argument of the fitting methods is not used.
     */
    void setEnvelopeSizing(EnvelopeSizing sizing);

    //! Get the envelope sizing rule set by \ref setEnvelopeSizing.
    [[nodiscard]] EnvelopeSizing getEnvelopeSizing() const;

    //! Get the envelope for a single plant.
    /**
     * For a plant fit as part of a group (\ref fitGroupEnvelopes) this is the group's
     * shared envelope.
     *
     * \param[in] plantID Plant identifier used by PlantArchitecture.
     * \return CrownEnvelope for that plant.
     * \note Throws helios_runtime_error if the plant has not been fit.
     */
    [[nodiscard]] CrownEnvelope getCrownEnvelope(uint plantID) const;

    //! Leaf projection function G of a plant's envelope for a direction.
    /**
     * G is the mean projection of unit leaf area onto a plane perpendicular to the direction, from the
     * fitted leaves or the envelope's leaf-angle distribution.
     *
     * \param[in] plantID Plant whose envelope to use.
     * \param[in] direction Direction (need not be normalized; its sign does not matter).
     * \return G for the direction.
     */
    [[nodiscard]] float getCrownG(uint plantID, const helios::vec3 &direction) const;

    //! Get all fitted crown envelopes.
    [[nodiscard]] std::vector<CrownEnvelope> getAllCrownEnvelopes() const;

    //! Inject a fully specified envelope for a plant, bypassing the leaf-based fit.
    /**
     * Useful for tests, or when the user already knows the envelope geometry and wants
     * to skip leaf-vertex PCA fitting. The provided envelope is stored under its
     * `plantID` field (overwriting any existing entry for that ID). Marked `valid = true`
     * automatically.
     *
     * G comes from `env.leaf_angle_distribution`: `LeafAngleDistribution::FROM_LEAVES` uses the
     * leaves of an envelope previously fit for the same plant ID (e.g. to reshape a fit envelope),
     * and throws if there is none; any other distribution sets G, and `env.G_zenith` is set from it.
     * `LeafAngleDistribution::BETA` requires positive `Beta_mu_inclination` and `Beta_nu_inclination`.
     *
     * \param[in] env Envelope to inject. `env.plantID` is used as the key.
     */
    void setCrownEnvelope(const CrownEnvelope &env);

    //! Compute the path-length probability density `p(r, θ)` for every fitted crown.
    /**
     * For each fitted crown, rays are launched uniformly across the envelope's oriented
     * silhouette projected onto the plane perpendicular to `sun_direction`. The
     * single-crown chord (`t_max − t_min`) of every ray that hits the envelope is binned
     * into a histogram on `[0, D_max]`. The histogram is normalized to a PDF on its bins.
     *
     * The silhouette area `S(θ) = (hits / N_rays) · A_sampling_box` is also stored and
     * accessible via \ref getSilhouetteArea.
     *
     * Needed before \ref run with a direct beam in `SamplingMode::PER_CROWN_SILHOUETTE`, for the
     * same sun direction; not used in `SamplingMode::CANOPY_WIDE`.
     *
     * Re-running this method replaces all previous path-length data. Fitting, refitting or
     * injecting an envelope discards that envelope's data, so call this method again afterwards.
     *
     * \param[in] sun_direction Unit vector pointing TOWARDS the sun (rays propagate in `-sun_direction`).
     * \param[in] N_rays Number of rays sampled per crown.
     * \param[in] N_bins Number of histogram bins on `[0, D_max]`.
     */
    void computePathLengthDistributions(const helios::vec3 &sun_direction,
                                        int N_rays = 10000, int N_bins = 50);

    //! Get the path-length PDF for a single plant (length `N_bins`, sums*Δr to 1).
    [[nodiscard]] std::vector<float> getPathLengthPDF(uint plantID) const;

    //! Get the bin edges used by \ref getPathLengthPDF (length `N_bins + 1`, units m).
    [[nodiscard]] std::vector<float> getPathLengthBinEdges(uint plantID) const;

    //! Get the projected silhouette area `S(θ)` for a plant's envelope (m²).
    [[nodiscard]] float getSilhouetteArea(uint plantID) const;

    //! Register a radiation band with leaf and soil optical properties.
    /**
     * Bands are keyed by an arbitrary string label (e.g. "PAR", "NIR"). Re-registering
     * an existing label overwrites it. Used by \ref run to look up the optical properties
     * for the requested band. Leaf and soil scattering (any non-zero property) require
     * `SamplingMode::CANOPY_WIDE`; see \ref run.
     *
     * \param[in] label Band label.
     * \param[in] rho_leaf Leaf reflectivity, in [0, 1].
     * \param[in] tau_leaf Leaf transmissivity, in [0, 1], with rho_leaf + tau_leaf <= 1.
     * \param[in] rho_soil Soil reflectivity, in [0, 1].
     */
    void setBand(const std::string &label, float rho_leaf, float tau_leaf, float rho_soil);

    //! Set the diffuse-hemisphere quadrature grid resolution.
    /**
     * `N_zenith` × `N_azimuth` directions are used to numerically integrate the diffuse
     * absorbed flux over the upper hemisphere. Defaults: 7 × 8 = 56 directions.
     * Mid-point rule is used in both dimensions.
     */
    void setDiffuseQuadrature(int N_zenith, int N_azimuth);

    //! Set the ray-trace settings used internally for each diffuse sky direction.
    /**
     * Each sky direction in the diffuse quadrature launches `N_rays` rays per crown into
     * an `N_bins`-bin path-length histogram. Defaults: 2000 rays, 40 bins per direction.
     * Only used in `SamplingMode::PER_CROWN_SILHOUETTE` (see \ref setCanopyWideDiffuseRays).
     * These are kept smaller than the direct-beam settings because the hemisphere
     * integration itself averages out per-direction noise.
     */
    void setDiffuseRays(int N_rays, int N_bins);

    //! Set the ground area used by soil reflection and by the per-ground-area output.
    /**
     * Under `LateralBC::DISCARD` without terrain, soil reflection (`rho_soil > 0`) needs the
     * area of ground that reflects radiation back into the canopy; it should contain the
     * canopy and its shadow. \ref getCanopyAbsorbedPerGroundArea divides by this area; if it
     * is never set (or set to `A_ground <= 0`), it divides by the sum of the crowns'
     * horizontal footprints instead.
     */
    void setGroundArea(float A_ground);

    //! Select the ray-sampling strategy used by \ref run.
    /**
     * Defaults to `SamplingMode::PER_CROWN_SILHOUETTE`. `SamplingMode::CANOPY_WIDE` adds
     * shading between crowns and is required for scattering, terrain and longwave.
     * Affects subsequent `run()` calls; results from prior runs are kept until the next run.
     */
    void setSamplingMode(SamplingMode mode);

    //! Get the currently selected sampling mode.
    [[nodiscard]] SamplingMode getSamplingMode() const;

    //! Set the number of rays launched by the canopy-wide sampler for direct beam.
    /**
     * Only used when \ref setSamplingMode is `CANOPY_WIDE`. Defaults to 200000.
     * Larger values reduce Monte-Carlo noise at the cost of run time; the per-crown
     * sampler's `N_rays` argument to \ref computePathLengthDistributions is unused
     * in canopy-wide mode.
     */
    void setCanopyWideRays(int N_rays_canopy);

    //! Set the number of rays launched per diffuse sky direction in canopy-wide mode.
    /**
     * Only used when \ref setSamplingMode is `CANOPY_WIDE` and `Q0_diffuse > 0`.
     * Defaults to 50000. Each of the `N_zenith × N_azimuth` sky directions
     * (see \ref setDiffuseQuadrature) launches this many rays; the hemisphere
     * integration averages per-direction noise so this can be smaller than the
     * direct-beam value.
     */
    void setCanopyWideDiffuseRays(int N_rays_canopy_diffuse);

    //! Select the lateral boundary condition for the canopy-wide sampler.
    /**
     * Defaults to `LateralBC::DISCARD` (rays that exit the canopy footprint
     * laterally simply leave). `LateralBC::PERIODIC` tiles the canopy
     * horizontally so a ray exiting one side enters the opposite side at the
     * same lateral offset, modeling an infinitely repeating canopy (the
     * convention used by the `radiation` plug-in's `enforcePeriodicBoundary`
     * for row-crop scenes).
     *
     * If `LateralBC::PERIODIC` is selected, the canopy footprint must be set
     * via \ref setCanopyFootprint before calling \ref run; otherwise `run`
     * will throw.
     *
     * Implementation: PERIODIC duplicates every fitted envelope at lateral
     * offsets `(±n·Lx, ±m·Ly)` (Approach A — ghost envelopes) so the existing
     * ray-OBB inner loop handles tiling without ray-wrapping logic. The number
     * of ghost layers is computed automatically from the sun zenith and
     * canopy height so the periodicity is correct even at oblique sun.
     */
    void setLateralBC(LateralBC bc);

    //! Get the currently selected lateral boundary condition.
    [[nodiscard]] LateralBC getLateralBC() const;

    //! Set the canopy footprint for `LateralBC::PERIODIC` tiling.
    /**
     * The footprint is a rectangular tile of width `Lx` (along world `+x`) by
     * `Ly` (along world `+y`) centered at `center_xy` in the horizontal plane.
     * Required when `setLateralBC(LateralBC::PERIODIC)` is selected; ignored
     * in `DISCARD` mode but harmless to set.
     *
     * \param[in] Lx Footprint width along world `+x`, must be > 0.
     * \param[in] Ly Footprint width along world `+y`, must be > 0.
     * \param[in] center_xy World-space (x, y) center of the footprint. Defaults
     *                      to the origin.
     */
    void setCanopyFootprint(float Lx, float Ly, helios::vec2 center_xy = helios::make_vec2(0.f, 0.f));

    //! Get the configured canopy footprint (returns Lx, Ly via out-params; center via return).
    /**
     * \param[out] Lx Width along world `+x` (0 if unset).
     * \param[out] Ly Width along world `+y` (0 if unset).
     * \return Footprint center in the (x, y) plane.
     */
    helios::vec2 getCanopyFootprint(float &Lx, float &Ly) const;

    //! Run canopy radiation (direct beam + isotropic diffuse) for the registered band.
    /**
     * The model must already have:
     *  - At least one fitted (or injected) crown envelope.
     *  - A registered band with the given label.
     *  - In `SamplingMode::PER_CROWN_SILHOUETTE` with a direct beam (`Q0_direct > 0`) and the sun above
     *    the horizon: path-length distributions for every envelope, computed via
     *    \ref computePathLengthDistributions at the SAME sun direction (within ~1°).
     *
     * With the sun at or below the horizon no direct beam is absorbed, and every leaf is sunlit by
     * convention (`f_sun = 1`).
     *
     * In `SamplingMode::PER_CROWN_SILHOUETTE`, for each crown C the direct branch computes
     * \code
     *   G_C            = area-weighted projection of leaf normals onto sun direction
     *   P_l_C          = ∫ p(r, θ)_C [1 − exp(−G_C · a_C · r)] dr
     *   Q_abs_direct_C = Q0_direct · S(θ_s)_C · P_l_C        (Q0_direct ⟂ to sun)
     * \endcode
     *
     * The diffuse branch (`Q0_diffuse > 0`) integrates an isotropic sky over an
     * `N_zenith × N_azimuth` mid-point quadrature (see \ref setDiffuseQuadrature,
     * \ref setDiffuseRays), accumulating per crown
     * `(Q0_diffuse / π) · S(sky) · P_l(sky) · sin(θ) · Δθ · Δφ`.
     *
     * `Q_abs_crown = Q_abs_direct + Q_abs_diffuse + Q_abs_soil`. The sunlit-leaf-area fraction
     * `f_sun` is then evaluated and per-leaf-area sunlit / shaded fluxes are stored
     * in the per-plant table accessible via \ref getCrownResult.
     *
     * Scattering (`SamplingMode::CANOPY_WIDE` only) follows spectral invariant theory
     * (Smolander and Stenberg 2005; Huang et al. 2007): of the unscattered radiation `i0`
     * that a crown intercepts, the crown absorbs `i0·(1 − ω)/(1 − p·ω)`, with `ω = rho_leaf + tau_leaf`
     * the leaf scattering albedo and `p` the crown's recollision probability
     * (`CrownResult::recollision_probability`): the probability that scattered radiation hits a
     * leaf again before leaving the canopy, estimated by tracing isotropic directions from points
     * throughout the crown's envelope through all envelopes. Sunlit
     * leaves absorb the first-collision share of what they intercept; radiation absorbed after
     * recollision is shared by leaf area. Of the scattered radiation that escapes the crowns, half
     * goes down to the ground. Radiation reaching the ground is reflected once with `rho_soil` as an
     * isotropic upward source and traced back up through the crowns (`Q_abs_soil`). The ground area for this is the canopy footprint under
     * `LateralBC::PERIODIC`, otherwise the area set with \ref setGroundArea (or the footprint).
     * With `rho_leaf = tau_leaf = rho_soil = 0` the leaves are black and nothing is scattered.
     *
     * \note Throws if scattering is requested in `SamplingMode::PER_CROWN_SILHOUETTE`, or if
     *       `rho_soil > 0` under `LateralBC::DISCARD` without a ground area.
     *
     * \param[in] bandlabel Band registered via \ref setBand.
     * \param[in] sun_direction Unit vector pointing TOWARDS the sun.
     * \param[in] Q0_direct Direct-beam radiation flux perpendicular to the sun direction
     *                      above the canopy (W m⁻² or µmol m⁻² s⁻¹).
     * \param[in] Q0_diffuse Diffuse flux on a horizontal surface above the canopy.
     */
    void run(const std::string &bandlabel, const helios::vec3 &sun_direction,
             float Q0_direct, float Q0_diffuse = 0.f);

    //! Get the radiation result for a single plant.
    [[nodiscard]] CrownResult getCrownResult(uint plantID) const;

    //! Set the terrain (ground surface) the canopy stands on.
    /**
     * The terrain is a mesh of Context primitives, such as a triangulated height field; it may be
     * uneven and need not be horizontal. In `SamplingMode::CANOPY_WIDE` it blocks light: sun and sky
     * rays stop where they reach it, so hills shade crowns and hide the sky below a crown's local
     * horizon, and it ends the paths of scattered radiation. With `rho_soil > 0` it is also the
     * surface that reflects radiation back up into the crowns: each terrain primitive receives the
     * direct and diffuse radiation that reaches it past the crowns and the terrain, plus scattered
     * radiation escaping the crowns, and reflects `rho_soil` of it as a Lambertian surface, reaching
     * the crowns from every direction in which they see the ground.
     * The terrain must extend far enough around the canopy to contain the crowns' shadows. Pass an
     * empty vector to remove the terrain (the ground is then the flat, horizontal default).
     * \param[in] terrain_UUIDs Primitives forming the terrain surface (a single-valued height field).
     * \note Terrain is not supported with `LateralBC::PERIODIC`; \ref run throws in that case.
     */
    void setTerrain(const std::vector<uint> &terrain_UUIDs);

    //! Create a sunlit and a shaded proxy leaf primitive for every crown envelope.
    /**
     * Each proxy is a two-sided patch of 1 cm² at the envelope center, with the material of the crown's
     * leaves, set up so that \c BLConductanceModel gives it the boundary-layer conductance of the crown's
     * leaves with any of its models:
     * - primitive data `"object_length"` is the crown's effective leaf length, the length L_eff for which
     *   sqrt(1/L_eff) is the leaf-area-weighted mean of sqrt(1/L) over the leaves, with L taken as the
     *   boundary-layer conductance plug-in takes it (the length scale of the "Pohlhausen" model);
     * - primitive data `"leaf_length"` and `"leaf_width"` are the crown's effective leaf ellipse, for the
     *   "Graefe" model: the ellipse of the leaves as \c BLConductanceModel::getLeafEllipse gives it, with
     *   the length L_eff of the ellipse lengths defined as above and the leaf-area-weighted mean aspect ratio;
     * - the proxy has the aspect ratio of that ellipse, and is tilted about its long axis to the
     *   leaf-area-weighted mean inclination of the leaves, which sets the free convection of the
     *   "Graefe" and "InclinedPlate" models. The long axis is horizontal and along x, so a wind direction
     *   given to the boundary-layer conductance plug-in sees the proxies at a fixed azimuth.
     * The envelope's leaf_length, leaf_ellipse_length, leaf_ellipse_width and leaf_inclination override the
     * values from the leaves. Plants fit as a group share the group's proxies. Calling it again replaces the
     * previous proxies.
     *
     * After proxies exist, every \ref run writes the sunlit and shaded absorbed flux per unit leaf
     * area of its band to the proxies as `"radiation_flux_<band>"`, and \ref runLongwave does the same
     * for longwave. Inputs of the leaf-level plug-ins (air temperature, humidity, wind speed, CO2,
     * model coefficients) must be set on the proxy UUIDs as on leaves.
     * \note An envelope without fitted leaves must have `CrownEnvelope::leaf_length`,
     *       `CrownEnvelope::leaf_ellipse_length`, `CrownEnvelope::leaf_ellipse_width` and
     *       `CrownEnvelope::leaf_inclination` set; the method throws otherwise.
     */
    void createProxyLeaves();

    //! Get the proxy leaves of a plant (the group's proxies for a plant fit as part of a group).
    [[nodiscard]] ProxyLeaves getProxyLeaves(uint plantID) const;

    //! Get the UUIDs of all proxy leaves, sunlit and shaded, for running the leaf-level plug-ins.
    [[nodiscard]] std::vector<uint> getAllProxyLeafUUIDs() const;

    //! Write absorbed longwave radiation to the proxy leaves.
    /**
     * Each leaf class (sunlit, shaded) of a crown sees part of the sky, part of the ground and, through
     * the rest of its view, other leaves. With `q_sky` the sky irradiance a leaf of the class intercepts
     * per unit leaf area under a unit isotropic sky (both faces) and `q_ground` the same for a ground of
     * unit exitance (computed like the diffuse sky and the soil reflection, with black leaves, including
     * the terrain if set), the longwave absorbed per unit leaf area is
     * `leaf_emissivity·[q_sky·sky_irradiance + q_ground·ground_emissivity·σ·T_ground⁴ + (2 − q_sky − q_ground)·σ·T_leaf⁴]`.
     * Other leaves are taken as black bodies at `leaf_temperature` (e.g. the canopy's mean leaf temperature),
     * and longwave reflected by the ground is neglected. The result is written to the proxies as
     * `"radiation_flux_<bandlabel>"`, with `"emissivity_<bandlabel>"` set to `leaf_emissivity` for the energy
     * balance's emission. The sunlit/shaded split uses `sun_direction`. The results of the last
     * \ref run are left unchanged. Requires `SamplingMode::CANOPY_WIDE`.
     *
     * \param[in] bandlabel Longwave band label used by the energy balance (e.g. "LW").
     * \param[in] sun_direction Unit vector towards the sun, as passed to \ref run.
     * \param[in] sky_irradiance Longwave irradiance of the sky on a horizontal surface (W m⁻²).
     * \param[in] leaf_temperature Temperature of the leaves around a leaf (K).
     * \param[in] ground_temperature Temperature of the ground surface (K).
     * \param[in] leaf_emissivity Leaf emissivity, in (0, 1].
     * \param[in] ground_emissivity Ground emissivity, in (0, 1].
     */
    void runLongwave(const std::string &bandlabel, const helios::vec3 &sun_direction, float sky_irradiance, float leaf_temperature,
                     float ground_temperature, float leaf_emissivity, float ground_emissivity);

    //! Scale the proxy leaves' gas exchange and temperature up to a plant.
    /**
     * Reads `"net_photosynthesis"`, `"latent_flux"`, `"sensible_flux"` and `"temperature"` from the
     * plant's proxies (written by \c PhotosynthesisModel and \c EnergyBalanceModel) and weights them by
     * the plant's sunlit and shaded leaf areas from the last \ref run. A plant fit as part of a group
     * gets its leaf-area share of the group's fluxes.
     * \note Throws if the proxies do not exist or lack any of these labels.
     */
    [[nodiscard]] PlantLeafExchange getPlantLeafExchange(uint plantID) const;

    //! Add a fruit probe for each fruit of a plant, from the fruit geometry of the plant architecture plug-in.
    /**
     * Each fruit object of the plant is split into its connected parts (primitives that share vertices). Each closed
     * part (every edge shared by two faces) is one fruit, so that a grape cluster, built as one object of separate
     * berries, gives one probe per berry; open parts such as a calyx or a stem belong to the nearest closed part of
     * the object, and an object with no closed part (a pod, a panicle) is one fruit. A fruit is treated as a sphere of
     * the surface area A of its closed part (diameter `sqrt(A/π)`), centered on that part's area-weighted centroid;
     * FruitProbe::source_UUIDs lists all of its primitives. If the fruit geometry changes (for example as the plant
     * grows), clear the probes and add them again.
     *
     * A fruit probe is a point at which simplecanopy estimates the radiation a fruit absorbs, so that the
     * leaf-level plug-ins can estimate its temperature. Each probe gets two proxy primitives (one-sided 1 cm
     * patches at the fruit's center, with `"object_length"` set to its diameter), one for the fruit in the sun
     * and one in the shade. Every \ref run in `SamplingMode::CANOPY_WIDE` then writes to them the radiation
     * absorbed per unit fruit surface area as `"radiation_flux_<band>"`, and \ref runLongwave writes longwave.
     * Run \c BLConductanceModel (with the "Sphere" model), \c EnergyBalanceModel and so on on the proxies
     * (\ref getAllFruitProxyUUIDs), then read the result with \ref getPlantFruitTemperature or
     * \ref getFruitProbeStates.
     *
     * The fruit of every plant added this way shade one another: from each probe, rays are traced against them (the
     * fruit's own primitives excepted, up to the distance set with \ref setFruitShadingDistance), giving for each
     * direction the fraction of the fruit's projected area that other fruit do not hide. The fruit do not shade the leaves.
     *
     * \param[in] plantID Plant whose fruit to add; it must have a crown envelope by the time \ref run is called.
     * \param[in] max_probes If non-zero and the plant has more fruit than this, a random subset of this many
     *                       fruit is used, each probe standing for an equal share of the plant's fruit (FruitProbe::weight).
     * \param[in] seed Seed for choosing the subset.
     * \note Throws if the model was constructed without a PlantArchitecture pointer, or if the plant has no fruit.
     */
    void addFruitProbesFromPlant(uint plantID, uint max_probes = 0, uint seed = 0);

    //! Add fruit probes at given positions, such as fruit located in images or a point cloud.
    /**
     * See \ref addFruitProbesFromPlant for what a probe is and how it is used.
     * \param[in] plantID Plant (crown envelope) the fruit belong to; its leaves set the scattered radiation the fruit receive.
     * \param[in] positions Centers of the fruit.
     * \param[in] diameter Diameter of the fruit (m), > 0.
     * \param[in] fruit_transmittance Fraction of each fruit's view, in every direction, not blocked by other fruit, in (0, 1] (see FruitProbe::fruit_transmittance).
     */
    void addFruitProbes(uint plantID, const std::vector<helios::vec3> &positions, float diameter, float fruit_transmittance = 1.f);

    //! Add fruit probes placed at random in a plant's crown envelope according to a fruit distribution.
    /**
     * The probes are placed in the envelope the plant has now (see \ref FruitDistribution); they do not move
     * if the envelope is refit later. See \ref addFruitProbesFromPlant for what a probe is and how it is used.
     * \param[in] plantID Plant whose envelope the fruit are placed in.
     * \param[in] distribution Fraction of the fruit in each bin of relative height and depth.
     * \param[in] N_probes Number of probes to place, > 0.
     * \param[in] diameter Diameter of the fruit (m), > 0.
     * \param[in] seed Seed for placing the probes.
     * \param[in] fruit_transmittance Fraction of each fruit's view, in every direction, not blocked by other fruit, in (0, 1] (see FruitProbe::fruit_transmittance).
     * \note Throws if the plant has no crown envelope, or if the distribution is malformed.
     */
    void addFruitProbesFromDistribution(uint plantID, const FruitDistribution &distribution, uint N_probes, float diameter, uint seed = 0, float fruit_transmittance = 1.f);

    //! Set the distance up to which fruit shade fruit probes made from plant geometry.
    /**
     * Rays from a probe toward each direction are traced against the other fruit up to this distance (default 1 m),
     * which covers the fruit of a cluster and of nearby clusters; farther fruit are left to the canopy-scale treatment
     * (they do not shade). Under `LateralBC::PERIODIC` the fruit of neighboring periodic images are included.
     * \param[in] distance Distance (m), > 0.
     */
    void setFruitShadingDistance(float distance);

    //! Set the absorptivity of the fruit surface in a band.
    /**
     * Required for every band \ref run or \ref runLongwave is called with while fruit probes exist. For a
     * longwave band it is also the fruit's emissivity.
     * \param[in] bandlabel Band label (it need not be registered with \ref setBand, e.g. a longwave band).
     * \param[in] absorptivity Fraction of the incident radiation the fruit absorbs, in [0, 1].
     */
    void setFruitAbsorptivity(const std::string &bandlabel, float absorptivity);

    //! Get the fruit probes of a plant.
    [[nodiscard]] std::vector<FruitProbe> getFruitProbes(uint plantID) const;

    //! Get the UUIDs of the proxy primitives of every fruit probe, sunlit and shaded, for running the leaf-level plug-ins.
    [[nodiscard]] std::vector<uint> getAllFruitProxyUUIDs() const;

    //! Get the sunlit probability and the temperatures of each fruit probe of a plant.
    /**
     * \note Throws if the proxies have no `"temperature"` (run the energy balance on them first).
     */
    [[nodiscard]] std::vector<FruitProbeState> getFruitProbeStates(uint plantID) const;

    //! Get the fruit temperature of a plant from its fruit probes.
    /**
     * \note Throws if the plant has no fruit probes or their proxies have no `"temperature"`.
     */
    [[nodiscard]] PlantFruitTemperature getPlantFruitTemperature(uint plantID) const;

    //! Get the expected fraction of a plant's fruit whose temperature is above a threshold.
    /**
     * Each fruit counts as above the threshold with the probability that it is in the sun if its sunlit
     * temperature is above it, plus the probability that it is shaded if its shaded temperature is above it.
     * Useful with time-and-temperature thresholds such as for fruit sunburn.
     * \param[in] plantID Plant with fruit probes.
     * \param[in] temperature_threshold Temperature threshold (K).
     */
    [[nodiscard]] float getFruitFractionAbove(uint plantID, float temperature_threshold) const;

    //! Remove every fruit probe and delete its proxy primitives.
    void clearFruitProbes();

    //! Alternate sunlit-fraction definition (Bailey 2025 Eq. 11): `f_sun_alt = f_abs / L_p`.
    /**
     * `f_abs = Q_abs_direct / (Q0_direct · cos(θ_s) · A_ground_C)` is the direct-beam fraction
     * absorbed by the crown over its own ground footprint, and
     * `L_p = G · LAI / cos(θ_s)` is the projected LAI along the slant path. Returns the
     * value from the most recent `run()` call.
     *
     * `CrownResult::f_sun` has the same definition but is evaluated from other sampled
     * quantities, so the two differ slightly.
     */
    [[nodiscard]] float getCrownSunlitFraction_alt(uint plantID) const;

    //! Get all plant IDs that have a radiation result.
    [[nodiscard]] std::vector<uint> getPlantIDsWithResults() const;

    //! Get the canopy-wide absorbed flux per unit ground area from the last \ref run call.
    [[nodiscard]] float getCanopyAbsorbedPerGroundArea() const;

    //! Drop the cached envelope and leaf-cache entries for a single plant.
    /**
     * Call this after modifying the geometry of `plantID` in PlantArchitecture
     * (e.g. after `advanceTime`). A subsequent call to `fitCrownEnvelopes`
     * will re-fit the dropped plants. If the plant belongs to a group fit with
     * \ref fitGroupEnvelopes, the whole group's envelope and results are dropped.
     */
    void invalidate(uint plantID);

    //! Drop all cached envelope and leaf-cache state.
    void invalidateAll();

    //! Self-test entry point (used by tests/TestMain.cpp).
    static int selfTest(int argc = 0, char **argv = nullptr);

private:
    //! Per-leaf-primitive properties cached for fast re-evaluation of G(sun_dir) later.
    struct LeafSample {
        helios::vec3 centroid;  //!< Area-weighted centroid of the primitive.
        helios::vec3 normal;    //!< Unit normal of the primitive.
        float area = 0.f;       //!< One-sided primitive area (m^2).
        float characteristic_length = 0.f;  //!< Leaf length used for boundary-layer conductance (m).
        float ellipse_length = 0.f;  //!< Length of the leaf's equivalent ellipse, as the "Graefe" boundary-layer conductance model takes it (m).
        float ellipse_width = 0.f;   //!< Width of the leaf's equivalent ellipse (m).
    };

    //! Per-plant leaf cache populated during fitCrownEnvelopes.
    struct LeafCache {
        std::vector<LeafSample> samples;
        float area_total = 0.f;
        uint representative_UUID = 0;  //!< A leaf primitive whose material the proxy leaves take (valid when samples is not empty).
    };

    //! Per-plant path-length distribution populated during computePathLengthDistributions.
    struct PathLengthData {
        std::vector<float> pdf;        //!< Length N_bins, normalized so Σ pdf[b]·Δr = 1.
        std::vector<float> bin_edges;  //!< Length N_bins+1.
        float silhouette_area = 0.f;   //!< S(θ) projected silhouette area, m².
        int N_rays_launched = 0;
        int N_rays_hit = 0;
        helios::vec3 sun_direction;    //!< sun direction used to produce this data.
    };

    //! Single ray-envelope intersection event used by the canopy-wide launcher (Phase 5a).
    /**
     * Each `RayEvent` records the entry and exit chord parameters of one ray through
     * one envelope. `t_in < t_out`; `t_out - t_in` is the chord length through that
     * crown. Distances are along the ray direction `-sun_unit_hat`.
     *
     * Under `LateralBC::PERIODIC` the launcher emits events for both real envelopes
     * and their periodic images, all under the parent's plantID. The rays are launched
     * over one projected unit cell, so by periodicity what a ray deposits in an image
     * equals what the parent crown receives from the matching ray launched over a
     * neighboring cell; image events are therefore credited to the parent crown.
     */
    struct RayEvent {
        uint plantID = 0;
        float t_in = 0.f;
        float t_out = 0.f;
    };

    //! Per-ray event lists produced by `computeCanopyWideRayEvents` (Phase 5a).
    /**
     * `per_ray[i]` is the list of (plantID, t_in, t_out) events for ray `i`, sorted
     * by `t_in` ascending (upstream-to-downstream relative to the sun). Rays that
     * hit no envelope are present in `per_ray` as empty vectors so callers can map
     * ray index → sampling rectangle position. `sampling_area / N_rays_launched`
     * is the per-ray "area weight" needed to convert hit counts into projected
     * silhouette areas.
     */
    struct CanopyRays {
        std::vector<std::vector<RayEvent>> per_ray;
        //! Per-ray origin in world coordinates (sampling-plane point above the canopy).
        //! Same size as `per_ray`. Ray direction is `-sun_direction` for every ray.
        std::vector<helios::vec3> ray_origin;
        float sampling_area = 0.f;     //!< Area of the 2D sampling rectangle (m²).
        //! With terrain: per ray, the terrain primitive the ray leaves (upward rays, from the terrain
        //! surface) or reaches (downward rays), or -1 if it meets no terrain. Empty without terrain.
        std::vector<int> terrain_index;
        //! With terrain: per ray, the part [t_start, t_end] of the ray that radiation travels, between
        //! the terrain surfaces. Events keep their full chords (a crown's leaf area along the ray, sunlit
        //! or not); interception and attenuation use only the part inside this interval.
        std::vector<float> terrain_t_start;
        std::vector<float> terrain_t_end;
        int N_rays_launched = 0;
        int N_rays_hit = 0;            //!< Rays that hit at least one envelope.
        helios::vec3 sun_direction = helios::make_vec3(0.f, 0.f, 1.f);
    };

    //! One envelope instance traced by the canopy-wide ray casts.
    /**
     * Under `LateralBC::PERIODIC` each real envelope is duplicated at lateral offsets
     * (n·Lx, m·Ly, 0); the copies share their parent's plantID. Under `LateralBC::DISCARD`
     * there is one instance per envelope.
     */
    struct EnvSnapshot {
        uint plantID;
        EnvelopeShape shape;
        helios::vec3 center;
        helios::vec3 half_extents;
        float rotation_phi;
    };

    //! Envelopes binned on a 2D grid in the plane perpendicular to the sun direction.
    /**
     * Built once per `run()` so the sun-direction optical depth from any point in the
     * canopy can be evaluated by testing only the envelopes whose projections cover that
     * point (see \ref sunOpticalDepth). Cell `(iu, iv)` holds the indices
     * `cell_items[cell_start[k]] ... cell_items[cell_start[k+1] - 1]` with `k = iv·N_u + iu`.
     */
    struct SunOccluderGrid {
        helios::vec3 sun_unit_hat = helios::make_vec3(0.f, 0.f, 1.f);
        helios::vec3 u_basis = helios::make_vec3(1.f, 0.f, 0.f);
        helios::vec3 v_basis = helios::make_vec3(0.f, 1.f, 0.f);
        std::vector<EnvSnapshot> snapshots;
        std::vector<float> c_sun;        //!< G(sun)·a of each snapshot's crown, 1/m.
        float u_min = 0.f;
        float v_min = 0.f;
        float cell_size = 1.f;
        int N_u = 0;
        int N_v = 0;
        std::vector<uint> cell_start;    //!< Length N_u·N_v + 1.
        std::vector<uint> cell_items;    //!< Snapshot indices, grouped by cell.
    };

    helios::Context *context_ptr_;
    PlantArchitecture *plantarchitecture_ptr_;
    //! Envelope intersection tests, and ray casts against the terrain's BVH (which mutate its caches).
    mutable CollisionDetection collision_;

    //! Terrain primitives (see setTerrain), and the index of each in terrain_UUIDs_.
    std::vector<uint> terrain_UUIDs_;
    std::unordered_map<uint, int> terrain_index_of_;
    //! Unit normal of each terrain primitive, oriented upward (z >= 0).
    std::vector<helios::vec3> terrain_normals_;
    //! Per crown (envelope key), terrain shadow of the sun on a small grid of points spanning the
    //! envelope's bounding box: 1 where the sun is visible past the terrain, 0 where it is not.
    struct TerrainSunGrid {
        helios::vec3 lower;
        helios::vec3 cell;
        std::vector<float> lit;  //!< n x n x n values, x fastest.
    };
    static constexpr int terrain_sun_grid_n_ = 5;
    std::map<uint, TerrainSunGrid> terrain_sun_grid_;
    bool messages_enabled_ = true;

    std::map<uint, CrownEnvelope> envelopes_;
    std::map<uint, LeafCache> leaf_cache_;
    std::map<uint, PathLengthData> path_length_;

    std::map<std::string, SimpleCanopyBandProperties> bands_;
    float ground_area_override_ = 0.f;

    //! Proxy leaves per envelope key (see createProxyLeaves).
    std::map<uint, ProxyLeaves> proxy_leaves_;
    //! G(θ) on a 1° grid of zenith angle for envelopes injected with a leaf-angle distribution.
    std::map<uint, std::array<float, 91>> distribution_G_;
    //! Sunlit leaf-area fraction per envelope key from the last run, for scaling the proxies up.
    std::map<uint, float> proxy_sunlit_fraction_;
    //! When false, run() does not write to the proxies (used internally by runLongwave).
    bool write_proxy_radiation_ = true;
    //! When true, run() also traces a ground of unit exitance through the crowns and stores, per
    //! envelope key, the ground radiation intercepted by all and by sunlit leaves (for runLongwave).
    bool ground_view_requested_ = false;
    std::map<uint, double> ground_view_;
    std::map<uint, double> ground_view_sunlit_;

    //! Fruit probes, in the order they were added (see addFruitProbesFromPlant).
    std::vector<FruitProbe> fruit_probes_;
    //! Sunlit probability of each fruit probe from the last run (0 with the sun down).
    std::vector<float> fruit_sunlit_probability_;
    //! Fruit absorptivity per band (setFruitAbsorptivity).
    std::map<std::string, float> fruit_absorptivity_;
    //! Fraction of each probe's sunward projected area not shaded by other fruit, from the last run.
    std::vector<float> fruit_sun_transmittance_;
    //! Primitives of all fruit of the plants added with addFruitProbesFromPlant, which shade the probes.
    std::vector<uint> fruit_occluder_UUIDs_;
    //! Plant of each occluding fruit primitive.
    std::unordered_map<uint, uint> fruit_occluder_plant_;
    //! Probe made from each occluding fruit primitive (-1 for fruit not chosen as a probe).
    std::unordered_map<uint, int> fruit_probe_of_UUID_;
    //! Ray caster over fruit_occluder_UUIDs_, built when needed.
    std::unique_ptr<CollisionDetection> fruit_collision_;
    bool fruit_collision_valid_ = false;
    float fruit_shading_distance_ = 1.f;
    //! Fruit transmittance of each probe over the sphere quadrature of computeFruitViews (probe-major), and the quadrature it was made for.
    std::vector<float> fruit_view_table_;
    int fruit_view_table_N_zenith_ = 0;
    int fruit_view_table_N_azimuth_ = 0;

    //! Every crown envelope, as traced from a point by pointOpticalDepth.
    struct OpticalCrown {
        uint key;
        EnvelopeShape shape;
        helios::vec3 center;
        helios::vec3 half_extents;
        float rotation_phi;
        float leaf_area_density;
    };
    struct OpticalCrownSet {
        std::vector<OpticalCrown> crowns;
        float z_low = 0.f;   //!< Bottom of the lowest envelope.
        float z_high = 0.f;  //!< Top of the highest envelope.
    };
    [[nodiscard]] OpticalCrownSet buildOpticalCrownSet() const;

    //! Optical depth from `origin` along unit `direction` through every crown (and its periodic images), up to distance `t_limit`.
    /**
     * `G_per_crown[k]` is G of `set.crowns[k]` along the direction. Under `LateralBC::PERIODIC` the horizontal
     * projection of the path is walked cell by cell (with each cell's neighbors, for crowns that overhang their
     * cell) until the path leaves the canopy layer or the optical depth makes further interception negligible.
     */
    [[nodiscard]] double pointOpticalDepth(const OpticalCrownSet &set, const helios::vec3 &origin, const helios::vec3 &direction, const float *G_per_crown,
                                           float t_limit) const;

    //! Add one fruit probe and its proxy primitives.
    void addFruitProbe(uint plantID, const helios::vec3 &position, float diameter, float weight, std::vector<uint> source_UUIDs, float fruit_transmittance);

    //! Remove the fruit probes of the plants for which `remove` is true, deleting their proxies.
    void removeFruitProbes(const std::function<bool(uint)> &remove);

    //! Views of the fruit probes over the sphere of directions (per unit fruit surface area, sphere projection 1/4).
    /**
     * For each probe: `sun_visible` the probability that the sun is visible (0 if `sun_up` is false);
     * `sky` the irradiance absorbed by a black fruit under an isotropic sky of unit horizontal irradiance;
     * `ground` the irradiance from the ground, whose radiance is `uniform_ground_radiance` (flat ground, seen
     * over the lower hemisphere) or `(*terrain_radiance)[i]` for terrain primitive i (seen wherever a ray
     * meets the terrain); `leaves` the irradiance from leaves of unit exitance filling the rest of the view not hidden by
     * other fruit; `neighbors` the irradiance from other fruit of unit exitance. Every term but `neighbors` is weighted by
     * the fraction of the fruit that other fruit do not hide in each direction, and `sun_fruit` is that fraction for the sun.
     */
    void computeFruitViews(const helios::vec3 &sun_unit_hat, bool sun_up, float uniform_ground_radiance, const std::vector<float> *terrain_radiance,
                           std::vector<float> &sun_visible, std::vector<float> &sun_fruit, std::vector<float> &sky, std::vector<float> &ground, std::vector<float> &leaves,
                           std::vector<float> &neighbors);

    //! Fraction of each probe's projected area facing each direction that other fruit do not hide (probe-major, N_points rays per probe and direction).
    void traceFruitTransmittance(const std::vector<helios::vec3> &directions, int N_points, std::vector<float> &transmittance);

    //! Fruit absorptivity in a band, throwing (naming `caller`) if it was not set.
    [[nodiscard]] float requireFruitAbsorptivity(const std::string &bandlabel, const std::string &caller) const;

    EnvelopeSizing envelope_sizing_ = EnvelopeSizing::PERCENTILE_TRIM;

    // Plant groups sharing one envelope (fitGroupEnvelopes). envelopes_, leaf_cache_,
    // path_length_ and the internal crown results are keyed by the group's first plant
    // ID; group_of_plant_ maps every member (including the first) to that key, and
    // group_members_ lists the members of each group with their own leaf area.
    std::map<uint, uint> group_of_plant_;
    std::map<uint, std::vector<std::pair<uint, float>>> group_members_;

    int diffuse_N_zenith_ = 7;
    int diffuse_N_azimuth_ = 8;
    int diffuse_N_rays_ = 2000;
    int diffuse_N_bins_ = 40;

    SamplingMode sampling_mode_ = SamplingMode::PER_CROWN_SILHOUETTE;
    int canopy_wide_N_rays_ = 200000;
    int canopy_wide_diffuse_N_rays_ = 50000;
    LateralBC lateral_bc_ = LateralBC::DISCARD;

    // Canopy footprint for LateralBC::PERIODIC tiling. Set via setCanopyFootprint.
    // canopy_footprint_set_ tracks whether the user has provided a footprint
    // (required when lateral_bc_ == PERIODIC; checked at run() time).
    bool canopy_footprint_set_ = false;
    float canopy_footprint_Lx_ = 0.f;
    float canopy_footprint_Ly_ = 0.f;
    helios::vec2 canopy_footprint_center_ = helios::make_vec2(0.f, 0.f);

    std::map<uint, CrownResult> crown_results_;
    std::string last_band_label_;
    float last_canopy_Q_abs_per_ground_ = 0.f;

    // Canopy-wide leaf-area-weighted f_sun bookkeeping (Phase 5f). Populated by
    // run() in CANOPY_WIDE mode during the direct-beam pass and consumed by the
    // sunlit-fraction finalization step. Cleared at the start of every run().
    //   f_sun_C = canopy_wide_fsun_num_[C] / canopy_wide_fsun_den_[C]
    //   numerator   = Σ_rays·through·C  exp(-τ_up) · (1 − exp(-c·Δr))
    //   denominator = Σ_rays·through·C  c · Δr
    std::map<uint, double> canopy_wide_fsun_num_;
    std::map<uint, double> canopy_wide_fsun_den_;

    //! Per-crown sunlit-absorbed-diffuse bookkeeping (CANOPY_WIDE diffuse loop).
    //! Accumulates, for each ray event through crown C, the sunlit fraction of
    //! the chord's absorbed diffuse on sunlit leaves, weighting each point P on the
    //! chord by its sunlit probability exp(−τ_sun(P)), where τ_sun is the
    //! sun-direction optical depth through all crowns (see \ref sunOpticalDepth).
    //! Consumed in the sunlit/shaded finalization to set Q_abs_sunlit /
    //! Q_abs_shaded without recourse to the 1D big-leaf F_diff_sun formula.
    std::map<uint, double> canopy_wide_Q_diff_sunlit_;

    //! Per-crown soil-reflected radiation intercepted by sunlit leaves (CANOPY_WIDE soil pass).
    std::map<uint, double> canopy_wide_Q_soil_sunlit_;

    //! G of a crown along a direction: from its leaves (area-weighted |n·Ω|), or from the
    //! envelope's leaf-angle distribution. Throws if neither is available.
    [[nodiscard]] float computeG(uint plantID, const helios::vec3 &sun_dir_unit) const;

    //! Integrate the stored path-length PDF for plantID against [1 − exp(−c·r)] dr.
    [[nodiscard]] float integratePathLength(uint plantID, float c) const;

    //! Integrate a supplied path-length data structure against [1 − exp(−c·r)] dr.
    [[nodiscard]] static float integratePathLengthFromData(const PathLengthData &pld, float c);

    //! Integrate a path-length data structure against the sunlit-fraction kernel
    //! `(1 − exp(−c·r)) / (c·r)` from Bailey 2025 Eq. 8.
    //! Returns 1 if c <= 0 or all chords are zero (degenerate crown).
    [[nodiscard]] static float integrateFsunFromData(const PathLengthData &pld, float c);

    //! Fraction of absorbed diffuse on sunlit leaves, integrated over a chord-length
    //! distribution along the sun direction.
    /**
     * Adapts the two-big-leaf diffuse partition (de Pury & Farquhar 1997) to a finite
     * crown envelope: within a sun-aligned chord of length r, leaves are uniformly
     * distributed along the chord, the local sunlit indicator at depth ξ is
     * exp(−c_sun·ξ), and the diffuse-absorption-rate at depth ξ is
     * kd_eff·exp(−kd_eff·ξ). The fraction of absorbed diffuse on sunlit leaves
     * within the chord is
     *   ψ(kd_eff + c_sun, r) / ψ(kd_eff, r),
     * with ψ(z, L) = (1 − exp(−z·L)) / z. Averaged over the chord-length PDF this is
     *   F_diff_sun = E_r[ψ(kd_eff + c_sun, r)] / E_r[ψ(kd_eff, r)].
     * Returns 1 if c_sun <= 0 (no leaves) or the PDF is empty/degenerate.
     *
     * \param[in] pld    Path-length PDF along the sun direction.
     * \param[in] c_sun  Sun-direction extinction G(sun)·a, units 1/m.
     * \param[in] kd_eff Effective diffuse extinction, units 1/m.
     */
    [[nodiscard]] static float integrateFdiffSunFromData(const PathLengthData &pld,
                                                          float c_sun, float kd_eff);

    //! Analytic vertical-sun ground footprint S(0) of an envelope.
    [[nodiscard]] static float analyticGroundFootprint(const CrownEnvelope &env);

    //! Compute the per-crown path-length data for one (plantID, sun_unit) pair without storing it.
    //!
    //! `u_basis` and `v_basis` must form an orthonormal basis in the plane perpendicular
    //! to `sun_unit_hat`. Used by both `computePathLengthDistributions` (stores) and the
    //! diffuse hemisphere integration in `run()` (does not store).
    [[nodiscard]] PathLengthData computePathLengthDataForCrown(
        uint plantID, const helios::vec3 &sun_unit_hat,
        const helios::vec3 &u_basis, const helios::vec3 &v_basis,
        int N_rays, int N_bins) const;

    //! Canopy-wide ray launcher for multi-crown shadow interactions (Phase 5a).
    /**
     * Samples `N_rays` rays uniformly over a 2D rectangle that covers the projection
     * of every fitted envelope onto the plane perpendicular to `sun_unit_hat`, then
     * intersects each ray against every envelope using
     * `CollisionDetection::rayPrismIntersect` / `rayEllipsoidIntersect`. Per-ray hits
     * are sorted by `t_in` (upstream-to-downstream).
     *
     * `u_basis` and `v_basis` must form an orthonormal basis in the plane perpendicular
     * to `sun_unit_hat` (use \ref buildSamplingBasis).
     *
     * Brute-force `O(N_rays · N_crowns)` — fine for the canopy sizes targeted by
     * this plug-in. Returns an empty `CanopyRays` (zero rays launched) if no
     * envelopes have been fit.
     */
    [[nodiscard]] CanopyRays computeCanopyWideRayEvents(
        const helios::vec3 &sun_unit_hat,
        const helios::vec3 &u_basis, const helios::vec3 &v_basis,
        int N_rays, bool radiation_from_terrain = false) const;

    //! Number of periodic image rings needed for rays along `direction_unit_hat`.
    /**
     * A ray at zenith θ crossing a canopy of height H travels H·tan θ horizontally, which
     * spans `ceil(H·tan θ / min(Lx, Ly)) + 1` tiles (capped at 32). Returns 0 unless
     * `LateralBC::PERIODIC` is selected.
     */
    [[nodiscard]] int periodicGhostCount(const helios::vec3 &direction_unit_hat) const;

    //! Snapshot every envelope, plus `N_ghost` rings of periodic images of each.
    [[nodiscard]] std::vector<EnvSnapshot> buildEnvelopeSnapshots(int N_ghost) const;

    //! Bin all envelopes (with periodic images for the sun direction) on a sun-plane grid.
    /**
     * \param[in] sun_unit_hat Unit vector pointing towards the sun.
     * \param[in] c_sun_by_plant G(sun)·a for every crown, keyed by plantID.
     */
    [[nodiscard]] SunOccluderGrid buildSunOccluderGrid(const helios::vec3 &sun_unit_hat,
                                                       const std::map<uint, float> &c_sun_by_plant) const;

    //! Optical depth along the sun direction from point `P` to above the canopy.
    /**
     * Sums `G(sun)·a·Δr` over the part of every envelope (and periodic image) that lies on
     * the half-line `P + t·sun_unit_hat`, `t >= 0`, including the crown containing `P`.
     * The probability that a leaf at `P` is sunlit is `exp(−sunOpticalDepth(grid, P))`.
     */
    [[nodiscard]] float sunOpticalDepth(const SunOccluderGrid &grid, const helios::vec3 &P) const;

    //! Walk the canopy-wide rays of one diffuse (sky or soil) direction.
    /**
     * Adds the unscattered radiation that each crown segment intercepts to `Q_accum`, and the
     * part intercepted by sunlit leaves to `Q_sunlit_accum`, weighting points on the chord by
     * `exp(−τ_sun)` from `sun_occluders` and the terrain's shadow (all of it when `sun_occluders` is
     * null). `ray_scale`, if given, multiplies `weight` per ray (the radiance of each ray's terrain
     * source in the soil pass). Returns the
     * power intercepted by all crowns, which is removed from the radiation reaching the ground.
     */
    double walkDiffuseRays(const CanopyRays &rays, const helios::vec3 &source_unit, float weight,
                           const std::vector<float> &c_per_crown,
                           const std::unordered_map<uint, size_t> &id_index,
                           const SunOccluderGrid *sun_occluders,
                           std::vector<double> &Q_accum, std::vector<double> &Q_sunlit_accum,
                           const std::vector<float> *ray_scale = nullptr) const;

    //! Cast rays against the terrain: distance to each ray's first terrain hit (infinity if it misses
    //! the terrain) and the hit primitive's index in terrain_UUIDs_ (-1 if it misses).
    void castTerrainRays(const std::vector<helios::vec3> &origins, const std::vector<helios::vec3> &directions,
                         std::vector<float> &distance, std::vector<int> &terrain_index) const;

    //! Find the part of each canopy-wide ray that radiation travels, and the terrain primitive, in
    //! CanopyRays::terrain_t_start, terrain_t_end and terrain_index.
    /**
     * Sky radiation (`radiation_from_terrain` false) travels down from the sky until it reaches the
     * terrain, and is blocked if terrain lies between the sky and the ray origin. Radiation reflected
     * by the terrain (`radiation_from_terrain` true), in any direction, starts where the ray leaves the
     * terrain surface (the source primitive) and ends where it meets the terrain again.
     */
    void clipRaysToTerrain(CanopyRays &rays, const helios::vec3 &ray_direction, bool radiation_from_terrain) const;

    //! Build terrain_sun_grid_ for the sun direction (empty without terrain or with the sun down).
    void buildTerrainSunGrids(const helios::vec3 &sun_unit_hat);

    //! Fraction of the sun visible past the terrain at P inside crown `plantID` (1 without terrain).
    [[nodiscard]] float terrainSunlit(uint plantID, const helios::vec3 &P) const;

    //! Trace radiation leaving the ground (a Lambertian surface) through the crowns.
    /**
     * Flat ground (no terrain) has radiance `uniform_radiance` and is seen over the lower hemisphere.
     * Terrain is seen over the whole sphere of directions, each ray carrying the radiance of the
     * terrain primitive it leaves: `(*terrain_radiance)[index]`, or `uniform_radiance` if
     * `terrain_radiance` is null. Adds the radiation each crown intercepts to `Q_accum`, and the part
     * intercepted by sunlit leaves to `Q_sunlit_accum` (see walkDiffuseRays).
     */
    void walkGroundSource(float uniform_radiance, const std::vector<float> *terrain_radiance, const SunOccluderGrid *sun_occluders,
                          const std::vector<uint> &plantIDs, const std::unordered_map<uint, size_t> &id_index,
                          std::vector<double> &Q_accum, std::vector<double> &Q_sunlit_accum) const;

    //! Recollision probability of each crown's scattered radiation.
    /**
     * The probability that radiation scattered by a leaf of the crown is intercepted by a leaf
     * again, in any crown, before it leaves the canopy (Smolander and Stenberg 2005). It is
     * estimated as the mean of `1 − exp(−τ)` over points distributed uniformly through the
     * envelope and isotropic directions, with τ the optical depth from the point through all
     * envelopes (and periodic images). For a homogeneous layer this equals `1 − i_D/L`.
     */
    [[nodiscard]] std::map<uint, float> computeRecollisionProbabilities() const;

    //! Build a 2D orthonormal basis (u, v) in the plane perpendicular to `sun_unit_hat`.
    static void buildSamplingBasis(const helios::vec3 &sun_unit_hat,
                                   helios::vec3 &u_basis, helios::vec3 &v_basis);

    //! Collect leaf primitive samples for a single plant. Returns the cache.
    LeafCache collectLeafSamples(uint plantID) const;

    //! Collect leaf primitive samples from an arbitrary UUID list (test/utility path).
    LeafCache collectLeafSamplesFromUUIDs(const std::vector<uint> &leaf_UUIDs) const;

    //! Fit one envelope from a populated leaf cache. Updates `env` in place.
    /**
     * \return true on success, false if leaf cache is too small / degenerate.
     */
    bool fitOneEnvelope(uint plantID, const LeafCache &cache, EnvelopeShape shape,
                        float trim_percentile_pct, CrownEnvelope &env) const;

    //! Key under which a plant's envelope and internal results are stored: the first
    //! plant of its group, or the plant itself if it was fit on its own.
    [[nodiscard]] uint envelopeKey(uint plantID) const;

    //! Throw if `plantID` belongs to a plant group, naming the calling method.
    void requireNotGrouped(uint plantID, const std::string &caller) const;

    //! Throw if a plant in `plantIDs` belongs to a group with members outside `plantIDs`.
    void requireWholeGroupsRefit(const std::vector<uint> &plantIDs, const std::string &caller) const;

    //! Fit one envelope to the combined leaves of a group and store it under plantIDs[0].
    //! Returns the envelope; `.valid` is false if the fit failed (nothing is stored).
    CrownEnvelope fitAndStoreGroup(const std::vector<uint> &plantIDs, const std::vector<LeafCache> &caches,
                                   EnvelopeShape shape, float trim_percentile_pct, const std::string &caller);

    //! Replace each group's internal result with one result per member plant,
    //! dividing extensive quantities by leaf-area share.
    void expandGroupResults();
};

#endif  // HELIOS_SIMPLECANOPYMODEL_H
