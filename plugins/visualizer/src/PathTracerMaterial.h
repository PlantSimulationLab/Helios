/** \file "PathTracerMaterial.h" Surface materials of the Visualizer's path tracer (internal header).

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

#ifndef HELIOS_VISUALIZER_PATHTRACERMATERIAL_H
#define HELIOS_VISUALIZER_PATHTRACERMATERIAL_H

#include "Context.h"

namespace helios {

    //! How a surface reflects and transmits light, apart from its color
    /**
     * Every surface is a thin sheet, the same on both faces: a glossy dielectric coat (GGX microfacets with the Fresnel reflectance of a dielectric) over
     * a diffuse layer that reflects part of the light that passes the coat back to the side it came from and transmits part to the other
     * side. The defaults of this struct give a matte (Lambertian) surface; the defaults for Context material data are set by
     * \ref pathTracerMaterialFromContext().
     */
    struct PathTracerMaterial {
        //! Roughness of the coat, from 0 (mirror-like) to 1; the GGX width is its square. Values below 0.03 are treated as 0.03.
        float roughness = 0.5f;
        //! Strength of the coat's reflection, from 0 to 1: its reflectance at normal incidence is 0.08 times this (0.5 gives 0.04, that of a refractive index of 1.5), and its reflectance at other angles follows Fresnel's equations for the matching
        //! refractive index. 0 gives no coat.
        float specular = 0.f;
        //! Fraction of the light reaching the diffuse layer that it transmits to the other side rather than reflects, from 0 to 1
        float transmission = 0.f;
        //! Whether \ref transmission_color gives the color of transmitted light; otherwise the surface's color does
        bool transmission_color_set = false;
        //! Linear color of transmitted light, (r, g, b) in (x, y, z), each from 0 to 1
        vec3 transmission_color = make_vec3(1, 1, 1);
    };

    //! Read the material of a Context primitive from its material data
    /**
     * Labels, all optional:
     * - "render_roughness" (float, 0 to 1, default 0.5)
     * - "render_specular" (float, 0 to 1, default 0.5)
     * - "render_transmission" (float, 0 to 1, default 0)
     * - "render_transmission_color" (vec3, sRGB-encoded as other Helios colors are, each component 0 to 1; default: the primitive's color)
     * \param[in] context Context holding the primitive.
     * \param[in] UUID Primitive whose material is read.
     * \return The material, with the defaults above for absent labels.
     * \note Raises an error naming the material and label for data of the wrong type or out of range, and for transmission on a voxel,
     * which is a closed box rather than a thin sheet.
     */
    [[nodiscard]] PathTracerMaterial pathTracerMaterialFromContext(const Context *context, uint UUID);

    //! The material at one surface point, seen from one direction: evaluation and sampling of its scattering
    /**
     * Directions are unit vectors pointing away from the surface. A direction on the viewed side of the surface is reflected light, one
     * on the other side transmitted light. The viewed face is that of the facet; the side of a direction is told by the normal of the
     * smooth surface the facet stands for, which is the facet normal unless vertex normals give another. Values include the cosine
     * factor, so the light a direction contributes is value times incoming radiance.
     *
     * The diffuse lobes are weighted by (1 - E(mu_o)) (1 - E(mu_i)) / (1 - E_avg), where E is the coat's directional reflectance and
     * E_avg its cosine-weighted mean: what the coat does not reflect reaches the diffuse layer, and the scattering stays reciprocal.
     * With diffuse and transmitted albedos summing to 1 the surface conserves energy exactly (to the accuracy of the tabulated E).
     */
    class PathTracerBSDF {
    public:
        //! Set up the scattering of a surface point
        /**
         * \param[in] material Material of the surface.
         * \param[in] albedo Linear color of the surface at the point, (r, g, b) in (x, y, z).
         * \param[in] facet_normal Unit normal of the facet (either orientation). The viewer sees the face of the facet it is in front of.
         * \param[in] smooth_normal Unit normal of the smooth surface the facet stands for (interpolated from vertex normals), on the same side as facet_normal; the facet normal itself for a
         * surface shaded as facets. It is the normal of the surface as far as scattering goes: light arriving from its side of the viewed face is reflected, light arriving from the other side is
         * transmitted, whichever side of the flat facet that is. It is bent toward the facet normal where the viewer, in front of the facet, would be behind it.
         * \param[in] shading_normal Unit normal used for shading: the smooth normal, tilted by a normal map if there is one, on the same side as facet_normal; the opposite face uses its negation.
         * Where a map tilts it, the scattering is softened toward the smooth surface's own terminator (Chiang, Li and Burley 2019), and it is bent toward the smooth normal where the viewer would
         * be behind it.
         * \param[in] outgoing Unit direction toward the viewer (opposite to the arriving ray).
         */
        PathTracerBSDF(const PathTracerMaterial &material, const vec3 &albedo, const vec3 &facet_normal, const vec3 &smooth_normal, const vec3 &shading_normal, const vec3 &outgoing);

        //! Set up the scattering of a point of a surface shaded as facets: the smooth normal is the facet normal
        PathTracerBSDF(const PathTracerMaterial &material, const vec3 &albedo, const vec3 &facet_normal, const vec3 &shading_normal, const vec3 &outgoing);

        //! Scattering toward one incoming direction
        /**
         * \param[in] incoming Unit direction from which light arrives.
         * \param[out] pdf Density per steradian with which \ref sample() produces this direction.
         * \return f times the absolute cosine between the incoming direction and the shading normal, per color channel.
         */
        [[nodiscard]] vec3 evaluate(const vec3 &incoming, float &pdf) const;

        //! Sample an incoming direction
        /**
         * \param[in] u_lobe Uniform random number in [0,1) choosing the lobe.
         * \param[in] u1 First uniform random number in [0,1) placing the direction.
         * \param[in] u2 Second uniform random number in [0,1).
         * \param[out] incoming Sampled direction.
         * \param[out] weight Value of \ref evaluate() for it divided by its density; zero if no direction was produced.
         * \param[out] pdf Density of the direction, as \ref evaluate() gives it.
         * \return False if the surface scatters nothing or the sampled direction is invalid (weight is then zero).
         */
        bool sample(float u_lobe, float u1, float u2, vec3 &incoming, vec3 &weight, float &pdf) const;

        //! Facet normal on the side of the outgoing direction
        [[nodiscard]] vec3 frontNormal() const {
            return front;
        }

        //! Normal of the smooth surface on the side of the outgoing direction: light from directions on its side is reflected, from the other side transmitted
        [[nodiscard]] vec3 surfaceNormal() const {
            return surface;
        }

    private:
        vec3 front; //!< facet normal on the outgoing side
        vec3 surface; //!< smooth normal on the outgoing side (the facet normal of a surface shaded as facets), which separates reflection from transmission
        vec3 shading; //!< shading normal on the outgoing side
        vec3 outgoing;
        float mu_o; //!< cosine of the outgoing direction with the shading normal
        float alpha; //!< GGX width
        float f0; //!< reflectance of the coat at normal incidence
        vec3 diffuse_albedo; //!< albedo of diffuse reflection
        vec3 transmitted_albedo; //!< albedo of diffuse transmission
        float coat_out; //!< 1 - E(mu_o)
        float diffuse_normalization; //!< 1 / (1 - E_avg)
        float specular_probability, diffuse_probability, transmission_probability; //!< lobe selection probabilities

        bool has_shading_normal = false; //!< whether the shading normal differs from the smooth normal (a normal map), which turns on the terminator softening

        [[nodiscard]] float specularPdf(const vec3 &incoming) const;
        //! Shadow-terminator factor for a face with the given smooth and shading normals (1 without a separate shading normal)
        [[nodiscard]] float terminatorSoftening(const vec3 &face_surface, const vec3 &face_shading, const vec3 &incoming) const;
        [[nodiscard]] float specularValue(const vec3 &incoming) const;
        [[nodiscard]] float coatTransmittance(float mu) const;
    };

    //! Internals of the material model, exposed for testing
    namespace pathtracer_material {
        //! Directional reflectance of the coat (GGX with Smith height-correlated masking and dielectric Fresnel reflectance) at a cosine, from the precomputed table
        [[nodiscard]] float coatAlbedo(float mu, float alpha, float f0);
        //! Cosine-weighted mean of \ref coatAlbedo() over the hemisphere, 2 times the integral of E(mu) mu over mu in [0,1]
        [[nodiscard]] float coatAlbedoAverage(float alpha, float f0);
        //! Directional reflectance of the coat estimated by sampling with the given number of samples per axis (for checking the table)
        [[nodiscard]] float coatAlbedoReference(float mu, float alpha, float f0, uint samples_per_axis);
        //! GGX width for a roughness, with the lower limit applied
        [[nodiscard]] float alphaOfRoughness(float roughness);

        //! Number of cosine, roughness and specular nodes of the coat albedo table
        constexpr int COAT_TABLE_MU_COUNT = 64;
        constexpr int COAT_TABLE_ROUGHNESS_COUNT = 32;
        constexpr int COAT_TABLE_SPECULAR_COUNT = 9;

        //! The coat albedo table, for a GPU backend, which interpolates the same values
        /**
         * \param[out] values Directional reflectance at node (m, r, s), at index (s * COAT_TABLE_ROUGHNESS_COUNT + r) * COAT_TABLE_MU_COUNT + m.
         * \param[out] averages Cosine-weighted mean at node (r, s), at index s * COAT_TABLE_ROUGHNESS_COUNT + r.
         */
        void coatAlbedoTables(std::vector<float> &values, std::vector<float> &averages);
    } // namespace pathtracer_material

} // namespace helios

#endif
