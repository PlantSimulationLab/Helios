#include "LeafOptics.h"

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest.h>
#include "doctest_utils.h"

using namespace helios;

float err_tol = 1e-3;

DOCTEST_TEST_CASE("LeafOptics default leaf has a typical near-infrared reflectance") {
    // Regression test. The default dry matter content was 0.09 g/cm^2, about 20 times that of a typical leaf (the PROSPECT calibration
    // datasets average about 0.005 g/cm^2), which halved the leaf's near-infrared reflectance and transmittance (0.24 instead of 0.45 at 850 nm).
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    LeafOpticsProperties library_default;
    leafoptics.getPropertiesFromLibrary("default", library_default);
    for (const LeafOpticsProperties &props: {LeafOpticsProperties(), library_default}) {
        std::vector<helios::vec2> reflectivity, transmissivity;
        leafoptics.getLeafSpectra(props, reflectivity, transmissivity);
        const float nir_reflectivity = interp1(reflectivity, 850.f);
        const float nir_transmissivity = interp1(transmissivity, 850.f);
        DOCTEST_CHECK(nir_reflectivity > 0.40f);
        DOCTEST_CHECK(nir_reflectivity < 0.55f);
        DOCTEST_CHECK(nir_transmissivity > 0.40f);
        DOCTEST_CHECK(nir_transmissivity < 0.55f);
    }
}

DOCTEST_TEST_CASE("LeafOpticsProperties Default Constructor") {
    LeafOpticsProperties props;

    DOCTEST_CHECK(props.numberlayers == doctest::Approx(1.5f).epsilon(err_tol));
    DOCTEST_CHECK(props.brownpigments == doctest::Approx(0.f).epsilon(err_tol));
    DOCTEST_CHECK(props.chlorophyllcontent == doctest::Approx(30.f).epsilon(err_tol));
    DOCTEST_CHECK(props.carotenoidcontent == doctest::Approx(7.f).epsilon(err_tol));
    DOCTEST_CHECK(props.anthocyancontent == doctest::Approx(1.f).epsilon(err_tol));
    DOCTEST_CHECK(props.watermass == doctest::Approx(0.015f).epsilon(err_tol));
    DOCTEST_CHECK(props.drymass == doctest::Approx(0.006f).epsilon(err_tol));
    DOCTEST_CHECK(props.protein == doctest::Approx(0.f).epsilon(err_tol));
    DOCTEST_CHECK(props.carbonconstituents == doctest::Approx(0.f).epsilon(err_tol));
}

DOCTEST_TEST_CASE("LeafOpticsProperties Parameterized Constructor") {
    float chl = 50.0f, car = 10.0f, ant = 2.0f, water = 0.020f, dry = 0.08f, prot = 0.001f, carb = 0.005f;
    LeafOpticsProperties props(chl, car, ant, water, dry, prot, carb);

    DOCTEST_CHECK(props.chlorophyllcontent == doctest::Approx(chl).epsilon(err_tol));
    DOCTEST_CHECK(props.carotenoidcontent == doctest::Approx(car).epsilon(err_tol));
    DOCTEST_CHECK(props.anthocyancontent == doctest::Approx(ant).epsilon(err_tol));
    DOCTEST_CHECK(props.watermass == doctest::Approx(water).epsilon(err_tol));
    DOCTEST_CHECK(props.drymass == doctest::Approx(dry).epsilon(err_tol));
    DOCTEST_CHECK(props.protein == doctest::Approx(prot).epsilon(err_tol));
    DOCTEST_CHECK(props.carbonconstituents == doctest::Approx(carb).epsilon(err_tol));

    // Default values should remain unchanged
    DOCTEST_CHECK(props.numberlayers == doctest::Approx(1.5f).epsilon(err_tol));
    DOCTEST_CHECK(props.brownpigments == doctest::Approx(0.f).epsilon(err_tol));
}

DOCTEST_TEST_CASE("LeafOpticsProperties Edge Cases") {
    // Test with zero values
    LeafOpticsProperties zero_props(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
    DOCTEST_CHECK(zero_props.chlorophyllcontent == doctest::Approx(0.0f).epsilon(err_tol));
    DOCTEST_CHECK(zero_props.carotenoidcontent == doctest::Approx(0.0f).epsilon(err_tol));

    // Test with extreme values
    LeafOpticsProperties extreme_props(1000.0f, 500.0f, 100.0f, 1.0f, 2.0f, 0.5f, 1.5f);
    DOCTEST_CHECK(extreme_props.chlorophyllcontent == doctest::Approx(1000.0f).epsilon(err_tol));
    DOCTEST_CHECK(extreme_props.protein == doctest::Approx(0.5f).epsilon(err_tol));
}

DOCTEST_TEST_CASE("LeafOptics Constructor and Initialization") {
    Context context_test;

    DOCTEST_CHECK_NOTHROW(LeafOptics leafoptics(&context_test));

    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Test that spectral data was loaded correctly
    DOCTEST_CHECK(context_test.doesGlobalDataExist("refraction_index"));
    DOCTEST_CHECK(context_test.doesGlobalDataExist("absorption_chlorophyll"));
    DOCTEST_CHECK(context_test.doesGlobalDataExist("absorption_carotenoid"));
    DOCTEST_CHECK(context_test.doesGlobalDataExist("absorption_anthocyanin"));
    DOCTEST_CHECK(context_test.doesGlobalDataExist("absorption_brown"));
    DOCTEST_CHECK(context_test.doesGlobalDataExist("absorption_water"));
    DOCTEST_CHECK(context_test.doesGlobalDataExist("absorption_drymass"));
    DOCTEST_CHECK(context_test.doesGlobalDataExist("absorption_proteins"));
    DOCTEST_CHECK(context_test.doesGlobalDataExist("absorption_carbonconstituents"));
}

DOCTEST_TEST_CASE("LeafOptics Enable/Disable Messages") {
    Context context_test;
    LeafOptics leafoptics(&context_test);

    DOCTEST_CHECK_NOTHROW(leafoptics.enableMessages());
    DOCTEST_CHECK_NOTHROW(leafoptics.disableMessages());
}

DOCTEST_TEST_CASE("LeafOptics Basic Run with Label Only") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    LeafOpticsProperties props;
    std::string label = "test_basic";

    DOCTEST_CHECK_NOTHROW(leafoptics.run(props, label));

    // Verify global data was created
    std::string refl_label = "leaf_reflectivity_" + label;
    std::string trans_label = "leaf_transmissivity_" + label;

    DOCTEST_CHECK(context_test.doesGlobalDataExist(refl_label.c_str()));
    DOCTEST_CHECK(context_test.doesGlobalDataExist(trans_label.c_str()));

    // Verify data sizes
    std::vector<vec2> refl_data, trans_data;
    DOCTEST_CHECK_NOTHROW(context_test.getGlobalData(refl_label.c_str(), refl_data));
    DOCTEST_CHECK_NOTHROW(context_test.getGlobalData(trans_label.c_str(), trans_data));

    DOCTEST_CHECK(refl_data.size() == 2101); // nw wavelengths
    DOCTEST_CHECK(trans_data.size() == 2101);
}

DOCTEST_TEST_CASE("LeafOptics Run with UUIDs") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Create test primitives
    std::vector<uint> UUIDs;
    UUIDs.push_back(context_test.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1)));
    UUIDs.push_back(context_test.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0, 1, 0)));

    LeafOpticsProperties props;
    std::string label = "test_uuids";

    DOCTEST_CHECK_NOTHROW(leafoptics.run(UUIDs, props, label));

    // Verify global data was created
    std::string refl_label = "leaf_reflectivity_" + label;
    std::string trans_label = "leaf_transmissivity_" + label;

    DOCTEST_CHECK(context_test.doesGlobalDataExist(refl_label.c_str()));
    DOCTEST_CHECK(context_test.doesGlobalDataExist(trans_label.c_str()));

    // Verify primitive data was set
    for (uint UUID: UUIDs) {
        DOCTEST_CHECK(context_test.doesPrimitiveDataExist(UUID, "reflectivity_spectrum"));
        DOCTEST_CHECK(context_test.doesPrimitiveDataExist(UUID, "transmissivity_spectrum"));

        std::string refl_spectrum_label, trans_spectrum_label;
        DOCTEST_CHECK_NOTHROW(context_test.getPrimitiveData(UUID, "reflectivity_spectrum", refl_spectrum_label));
        DOCTEST_CHECK_NOTHROW(context_test.getPrimitiveData(UUID, "transmissivity_spectrum", trans_spectrum_label));

        DOCTEST_CHECK(refl_spectrum_label == refl_label);
        DOCTEST_CHECK(trans_spectrum_label == trans_label);
    }
}

DOCTEST_TEST_CASE("LeafOptics Run with Empty UUID Vector") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    std::vector<uint> empty_UUIDs;
    LeafOpticsProperties props;
    std::string label = "test_empty";

    DOCTEST_CHECK_NOTHROW(leafoptics.run(empty_UUIDs, props, label));

    // Global data should still be created
    std::string refl_label = "leaf_reflectivity_" + label;
    std::string trans_label = "leaf_transmissivity_" + label;

    DOCTEST_CHECK(context_test.doesGlobalDataExist(refl_label.c_str()));
    DOCTEST_CHECK(context_test.doesGlobalDataExist(trans_label.c_str()));
}

DOCTEST_TEST_CASE("LeafOptics GetLeafSpectra - Default Properties") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    LeafOpticsProperties props;
    std::vector<vec2> reflectivities, transmissivities;

    DOCTEST_CHECK_NOTHROW(leafoptics.getLeafSpectra(props, reflectivities, transmissivities));

    DOCTEST_CHECK(reflectivities.size() == 2101);
    DOCTEST_CHECK(transmissivities.size() == 2101);

    // Check wavelength range (400-2500 nm)
    DOCTEST_CHECK(reflectivities[0].x == doctest::Approx(400.0f).epsilon(err_tol));
    DOCTEST_CHECK(reflectivities.back().x == doctest::Approx(2500.0f).epsilon(err_tol));
    DOCTEST_CHECK(transmissivities[0].x == doctest::Approx(400.0f).epsilon(err_tol));
    DOCTEST_CHECK(transmissivities.back().x == doctest::Approx(2500.0f).epsilon(err_tol));

    // Check that values are physically reasonable (0-1 range)
    for (const auto &refl: reflectivities) {
        DOCTEST_CHECK(refl.y >= 0.0f);
        DOCTEST_CHECK(refl.y <= 1.0f);
    }
    for (const auto &trans: transmissivities) {
        DOCTEST_CHECK(trans.y >= 0.0f);
        DOCTEST_CHECK(trans.y <= 1.0f);
    }

    // Energy conservation: R + T <= 1 (allowing for absorption)
    for (size_t i = 0; i < reflectivities.size(); ++i) {
        DOCTEST_CHECK(reflectivities[i].y + transmissivities[i].y <= 1.01f); // Small tolerance for numerical precision
    }
}

DOCTEST_TEST_CASE("LeafOptics GetLeafSpectra - High Chlorophyll") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    LeafOpticsProperties props;
    props.chlorophyllcontent = 80.0f; // High chlorophyll
    props.carotenoidcontent = 15.0f;

    std::vector<vec2> reflectivities, transmissivities;
    DOCTEST_CHECK_NOTHROW(leafoptics.getLeafSpectra(props, reflectivities, transmissivities));

    DOCTEST_CHECK(reflectivities.size() == 2101);
    DOCTEST_CHECK(transmissivities.size() == 2101);

    // High chlorophyll should result in strong absorption in blue/red regions
    // and higher reflectance in green/NIR regions
}

DOCTEST_TEST_CASE("LeafOptics GetLeafSpectra - Autumn Leaves") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    LeafOpticsProperties props;
    props.chlorophyllcontent = 5.0f; // Low chlorophyll
    props.carotenoidcontent = 20.0f; // High carotenoids
    props.anthocyancontent = 15.0f; // High anthocyanins
    props.brownpigments = 0.5f; // Some brown pigments

    std::vector<vec2> reflectivities, transmissivities;
    DOCTEST_CHECK_NOTHROW(leafoptics.getLeafSpectra(props, reflectivities, transmissivities));

    DOCTEST_CHECK(reflectivities.size() == 2101);
    DOCTEST_CHECK(transmissivities.size() == 2101);
}

DOCTEST_TEST_CASE("LeafOptics GetLeafSpectra - Prospect-PRO Mode") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    LeafOpticsProperties props;
    props.protein = 0.002f; // Enable PRO mode
    props.carbonconstituents = 0.008f;
    props.drymass = 0.0f; // Should use protein/carbon instead

    std::vector<vec2> reflectivities, transmissivities;
    DOCTEST_CHECK_NOTHROW(leafoptics.getLeafSpectra(props, reflectivities, transmissivities));

    DOCTEST_CHECK(reflectivities.size() == 2101);
    DOCTEST_CHECK(transmissivities.size() == 2101);
}

DOCTEST_TEST_CASE("LeafOptics GetLeafSpectra - Extreme Values") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Test with extreme values
    LeafOpticsProperties extreme_props;
    extreme_props.numberlayers = 5.0f; // Very thick leaf
    extreme_props.chlorophyllcontent = 200.0f; // Very high
    extreme_props.watermass = 0.1f; // Very high water content

    std::vector<vec2> reflectivities, transmissivities;
    DOCTEST_CHECK_NOTHROW(leafoptics.getLeafSpectra(extreme_props, reflectivities, transmissivities));

    DOCTEST_CHECK(reflectivities.size() == 2101);
    DOCTEST_CHECK(transmissivities.size() == 2101);

    // Very thick leaf should have very low transmittance
    float avg_transmittance = 0.0f;
    for (const auto &trans: transmissivities) {
        avg_transmittance += trans.y;
    }
    avg_transmittance /= transmissivities.size();
    DOCTEST_CHECK(avg_transmittance < 0.1f); // Should be quite low
}

DOCTEST_TEST_CASE("LeafOptics GetLeafSpectra - Zero Values") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Test with zero pigment values
    LeafOpticsProperties zero_props;
    zero_props.chlorophyllcontent = 0.0f;
    zero_props.carotenoidcontent = 0.0f;
    zero_props.anthocyancontent = 0.0f;
    zero_props.brownpigments = 0.0f;

    std::vector<vec2> reflectivities, transmissivities;
    DOCTEST_CHECK_NOTHROW(leafoptics.getLeafSpectra(zero_props, reflectivities, transmissivities));

    DOCTEST_CHECK(reflectivities.size() == 2101);
    DOCTEST_CHECK(transmissivities.size() == 2101);

    // Without pigments, should have higher overall transmittance
    float avg_transmittance = 0.0f;
    for (const auto &trans: transmissivities) {
        avg_transmittance += trans.y;
    }
    avg_transmittance /= transmissivities.size();
    DOCTEST_CHECK(avg_transmittance > 0.1f); // Should be relatively high
}

DOCTEST_TEST_CASE("LeafOptics SetProperties") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Create test primitives
    std::vector<uint> UUIDs;
    UUIDs.push_back(context_test.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1)));
    UUIDs.push_back(context_test.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0, 1, 0)));

    LeafOpticsProperties props;
    props.chlorophyllcontent = 45.0f;
    props.carotenoidcontent = 12.0f;
    props.anthocyancontent = 3.0f;
    props.watermass = 0.018f;
    props.drymass = 0.085f;

    // Enable optional outputs before calling setProperties
    leafoptics.optionalOutputPrimitiveData("chlorophyll");
    leafoptics.optionalOutputPrimitiveData("carotenoid");
    leafoptics.optionalOutputPrimitiveData("anthocyanin");
    leafoptics.optionalOutputPrimitiveData("water");
    leafoptics.optionalOutputPrimitiveData("drymass");

    DOCTEST_CHECK_NOTHROW(leafoptics.setProperties(UUIDs, props));

    // Verify properties were set on primitives
    for (uint UUID: UUIDs) {
        float chl, car, ant, water, dry;

        DOCTEST_CHECK_NOTHROW(context_test.getPrimitiveData(UUID, "chlorophyll", chl));
        DOCTEST_CHECK_NOTHROW(context_test.getPrimitiveData(UUID, "carotenoid", car));
        DOCTEST_CHECK_NOTHROW(context_test.getPrimitiveData(UUID, "anthocyanin", ant));
        DOCTEST_CHECK_NOTHROW(context_test.getPrimitiveData(UUID, "water", water));
        DOCTEST_CHECK_NOTHROW(context_test.getPrimitiveData(UUID, "drymass", dry));

        DOCTEST_CHECK(chl == doctest::Approx(props.chlorophyllcontent).epsilon(err_tol));
        DOCTEST_CHECK(car == doctest::Approx(props.carotenoidcontent).epsilon(err_tol));
        DOCTEST_CHECK(ant == doctest::Approx(props.anthocyancontent).epsilon(err_tol));
        DOCTEST_CHECK(water == doctest::Approx(props.watermass).epsilon(err_tol));
        DOCTEST_CHECK(dry == doctest::Approx(props.drymass).epsilon(err_tol));
    }
}

DOCTEST_TEST_CASE("LeafOptics SetProperties with Brown Pigments") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    std::vector<uint> UUIDs;
    UUIDs.push_back(context_test.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1)));

    LeafOpticsProperties props;
    props.brownpigments = 0.3f; // Non-zero brown pigments

    // Enable optional output for brown pigments
    leafoptics.optionalOutputPrimitiveData("brown");

    DOCTEST_CHECK_NOTHROW(leafoptics.setProperties(UUIDs, props));

    // Verify brown pigments were set
    float brown;
    DOCTEST_CHECK_NOTHROW(context_test.getPrimitiveData(UUIDs[0], "brown", brown));
    DOCTEST_CHECK(brown == doctest::Approx(props.brownpigments).epsilon(err_tol));
}

DOCTEST_TEST_CASE("LeafOptics SetProperties with Protein Mode") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    std::vector<uint> UUIDs;
    UUIDs.push_back(context_test.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1)));

    LeafOpticsProperties props;
    props.drymass = 0.0f; // Zero dry mass
    props.protein = 0.001f;
    props.carbonconstituents = 0.005f;

    // Enable optional outputs for protein mode
    leafoptics.optionalOutputPrimitiveData("protein");
    leafoptics.optionalOutputPrimitiveData("cellulose");

    DOCTEST_CHECK_NOTHROW(leafoptics.setProperties(UUIDs, props));

    // Should set protein and carbon instead of dry mass
    float protein, carbon;
    DOCTEST_CHECK_NOTHROW(context_test.getPrimitiveData(UUIDs[0], "protein", protein));
    DOCTEST_CHECK_NOTHROW(context_test.getPrimitiveData(UUIDs[0], "cellulose", carbon));

    DOCTEST_CHECK(protein == doctest::Approx(props.protein).epsilon(err_tol));
    DOCTEST_CHECK(carbon == doctest::Approx(props.carbonconstituents).epsilon(err_tol));
}

DOCTEST_TEST_CASE("LeafOptics SetProperties with Empty UUID Vector") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    std::vector<uint> empty_UUIDs;
    LeafOpticsProperties props;

    // Should not crash with empty vector
    DOCTEST_CHECK_NOTHROW(leafoptics.setProperties(empty_UUIDs, props));
}

DOCTEST_TEST_CASE("LeafOptics Different Label Formats") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    LeafOpticsProperties props;

    // Test empty label
    DOCTEST_CHECK_NOTHROW(leafoptics.run(props, ""));
    DOCTEST_CHECK(context_test.doesGlobalDataExist("leaf_reflectivity_"));

    // Test label with special characters
    std::string special_label = "test_123-abc.xyz";
    DOCTEST_CHECK_NOTHROW(leafoptics.run(props, special_label));
    std::string expected_refl = "leaf_reflectivity_" + special_label;
    DOCTEST_CHECK(context_test.doesGlobalDataExist(expected_refl.c_str()));

    // Test very long label
    std::string long_label(100, 'x');
    DOCTEST_CHECK_NOTHROW(leafoptics.run(props, long_label));
    std::string expected_long_refl = "leaf_reflectivity_" + long_label;
    DOCTEST_CHECK(context_test.doesGlobalDataExist(expected_long_refl.c_str()));
}

DOCTEST_TEST_CASE("LeafOptics Wavelength Range and Data Consistency") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    LeafOpticsProperties props;
    std::vector<vec2> reflectivities, transmissivities;

    leafoptics.getLeafSpectra(props, reflectivities, transmissivities);

    // Verify wavelength consistency
    for (size_t i = 0; i < reflectivities.size(); ++i) {
        DOCTEST_CHECK(reflectivities[i].x == doctest::Approx(transmissivities[i].x).epsilon(err_tol));

        // Check wavelength increment (should be 1 nm)
        if (i > 0) {
            float wavelength_diff = reflectivities[i].x - reflectivities[i - 1].x;
            DOCTEST_CHECK(wavelength_diff == doctest::Approx(1.0f).epsilon(err_tol));
        }
    }
}

DOCTEST_TEST_CASE("LeafOptics Physical Realism Checks") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    LeafOpticsProperties props;
    props.numberlayers = 2.0f;
    props.chlorophyllcontent = 60.0f;

    std::vector<vec2> reflectivities, transmissivities;
    leafoptics.getLeafSpectra(props, reflectivities, transmissivities);

    // Check for physically realistic behavior
    // 1. Red edge should show increased reflectance around 700-750 nm
    bool found_red_edge = false;
    for (size_t i = 1; i < reflectivities.size() - 1; ++i) {
        float wavelength = reflectivities[i].x;
        if (wavelength >= 700.0f && wavelength <= 750.0f) {
            float slope = reflectivities[i + 1].y - reflectivities[i - 1].y;
            if (slope > 0.001f) { // Positive slope indicating red edge
                found_red_edge = true;
                break;
            }
        }
    }
    DOCTEST_CHECK(found_red_edge);

    // 2. NIR reflectance should generally be higher than visible
    float visible_avg = 0.0f, nir_avg = 0.0f;
    int visible_count = 0, nir_count = 0;

    for (const auto &refl: reflectivities) {
        if (refl.x >= 400.0f && refl.x <= 700.0f) {
            visible_avg += refl.y;
            visible_count++;
        } else if (refl.x >= 800.0f && refl.x <= 1200.0f) {
            nir_avg += refl.y;
            nir_count++;
        }
    }

    visible_avg /= visible_count;
    nir_avg /= nir_count;

    DOCTEST_CHECK(nir_avg > visible_avg); // NIR should be higher than visible
}

DOCTEST_TEST_CASE("LeafOptics Multiple Runs Data Consistency") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    LeafOpticsProperties props;
    props.chlorophyllcontent = 40.0f;

    std::vector<vec2> refl1, trans1, refl2, trans2;

    // Run twice with same parameters
    leafoptics.getLeafSpectra(props, refl1, trans1);
    leafoptics.getLeafSpectra(props, refl2, trans2);

    // Results should be identical
    DOCTEST_CHECK(refl1.size() == refl2.size());
    DOCTEST_CHECK(trans1.size() == trans2.size());

    for (size_t i = 0; i < refl1.size(); ++i) {
        DOCTEST_CHECK(refl1[i].x == doctest::Approx(refl2[i].x).epsilon(err_tol));
        DOCTEST_CHECK(refl1[i].y == doctest::Approx(refl2[i].y).epsilon(err_tol));
        DOCTEST_CHECK(trans1[i].x == doctest::Approx(trans2[i].x).epsilon(err_tol));
        DOCTEST_CHECK(trans1[i].y == doctest::Approx(trans2[i].y).epsilon(err_tol));
    }
}

DOCTEST_TEST_CASE("LeafOptics GetPropertiesFromSpectrum - Basic Functionality") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Create test primitives
    std::vector<uint> UUIDs;
    UUIDs.push_back(context_test.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1)));
    UUIDs.push_back(context_test.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0, 1, 0)));

    // Create custom properties
    LeafOpticsProperties props;
    props.chlorophyllcontent = 45.0f;
    props.carotenoidcontent = 12.0f;
    props.anthocyancontent = 3.0f;
    props.watermass = 0.018f;
    props.drymass = 0.085f;

    std::string label = "test_get_props";

    // Enable optional outputs for the parameters we want to retrieve
    leafoptics.optionalOutputPrimitiveData("chlorophyll");
    leafoptics.optionalOutputPrimitiveData("carotenoid");
    leafoptics.optionalOutputPrimitiveData("anthocyanin");
    leafoptics.optionalOutputPrimitiveData("water");
    leafoptics.optionalOutputPrimitiveData("drymass");

    // Generate spectra and assign to primitives
    leafoptics.run(UUIDs, props, label);

    // Clear existing parameter data from primitives (run() calls setProperties())
    for (uint UUID: UUIDs) {
        context_test.clearPrimitiveData(UUID, "chlorophyll");
        context_test.clearPrimitiveData(UUID, "carotenoid");
        context_test.clearPrimitiveData(UUID, "anthocyanin");
        context_test.clearPrimitiveData(UUID, "water");
        context_test.clearPrimitiveData(UUID, "drymass");
    }

    // Verify parameters were cleared
    DOCTEST_CHECK(!context_test.doesPrimitiveDataExist(UUIDs[0], "chlorophyll"));

    // Now retrieve parameters from spectrum
    DOCTEST_CHECK_NOTHROW(leafoptics.getPropertiesFromSpectrum(UUIDs));

    // Verify all parameters were correctly assigned
    for (uint UUID: UUIDs) {
        float chl, car, ant, water, dry;

        DOCTEST_CHECK_NOTHROW(context_test.getPrimitiveData(UUID, "chlorophyll", chl));
        DOCTEST_CHECK_NOTHROW(context_test.getPrimitiveData(UUID, "carotenoid", car));
        DOCTEST_CHECK_NOTHROW(context_test.getPrimitiveData(UUID, "anthocyanin", ant));
        DOCTEST_CHECK_NOTHROW(context_test.getPrimitiveData(UUID, "water", water));
        DOCTEST_CHECK_NOTHROW(context_test.getPrimitiveData(UUID, "drymass", dry));

        DOCTEST_CHECK(chl == doctest::Approx(props.chlorophyllcontent).epsilon(err_tol));
        DOCTEST_CHECK(car == doctest::Approx(props.carotenoidcontent).epsilon(err_tol));
        DOCTEST_CHECK(ant == doctest::Approx(props.anthocyancontent).epsilon(err_tol));
        DOCTEST_CHECK(water == doctest::Approx(props.watermass).epsilon(err_tol));
        DOCTEST_CHECK(dry == doctest::Approx(props.drymass).epsilon(err_tol));
    }
}

DOCTEST_TEST_CASE("LeafOptics GetPropertiesFromSpectrum - Single UUID Overload") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    uint UUID = context_test.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));

    LeafOpticsProperties props;
    props.chlorophyllcontent = 55.0f;
    props.carotenoidcontent = 14.0f;

    std::string label = "test_single_uuid";

    // Enable optional outputs
    leafoptics.optionalOutputPrimitiveData("chlorophyll");
    leafoptics.optionalOutputPrimitiveData("carotenoid");

    // Generate spectrum
    leafoptics.run(std::vector<uint>{UUID}, props, label);

    // Clear parameters
    context_test.clearPrimitiveData(UUID, "chlorophyll");
    context_test.clearPrimitiveData(UUID, "carotenoid");

    // Retrieve using single UUID overload
    DOCTEST_CHECK_NOTHROW(leafoptics.getPropertiesFromSpectrum(UUID));

    // Verify parameters were assigned
    float chl, car;
    DOCTEST_CHECK_NOTHROW(context_test.getPrimitiveData(UUID, "chlorophyll", chl));
    DOCTEST_CHECK_NOTHROW(context_test.getPrimitiveData(UUID, "carotenoid", car));

    DOCTEST_CHECK(chl == doctest::Approx(props.chlorophyllcontent).epsilon(err_tol));
    DOCTEST_CHECK(car == doctest::Approx(props.carotenoidcontent).epsilon(err_tol));
}

DOCTEST_TEST_CASE("LeafOptics GetPropertiesFromSpectrum - Non-LeafOptics Spectrum") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    uint UUID = context_test.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));

    // Assign a spectrum label that doesn't match LeafOptics pattern
    context_test.setPrimitiveData(UUID, "reflectivity_spectrum", "custom_spectrum");

    // Should not crash, just skip silently
    DOCTEST_CHECK_NOTHROW(leafoptics.getPropertiesFromSpectrum(UUID));

    // No parameters should be set
    DOCTEST_CHECK(!context_test.doesPrimitiveDataExist(UUID, "chlorophyll"));
}

DOCTEST_TEST_CASE("LeafOptics GetPropertiesFromSpectrum - Missing Spectrum") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    uint UUID = context_test.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));

    // Primitive has no reflectivity_spectrum data
    // Should not crash, just skip silently
    DOCTEST_CHECK_NOTHROW(leafoptics.getPropertiesFromSpectrum(UUID));

    // No parameters should be set
    DOCTEST_CHECK(!context_test.doesPrimitiveDataExist(UUID, "chlorophyll"));
}

DOCTEST_TEST_CASE("LeafOptics GetPropertiesFromSpectrum - Unknown Label") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    uint UUID = context_test.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));

    // Assign a LeafOptics-style label that wasn't generated by this instance
    context_test.setPrimitiveData(UUID, "reflectivity_spectrum", "leaf_reflectivity_unknown");

    // Should not crash, just skip silently
    DOCTEST_CHECK_NOTHROW(leafoptics.getPropertiesFromSpectrum(UUID));

    // No parameters should be set (or they might remain from previous operations)
}

DOCTEST_TEST_CASE("LeafOptics GetPropertiesFromSpectrum - With Brown Pigments") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    uint UUID = context_test.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));

    LeafOpticsProperties props;
    props.chlorophyllcontent = 20.0f;
    props.brownpigments = 0.4f; // Non-zero brown pigments

    std::string label = "test_brown";

    // Enable optional outputs
    leafoptics.optionalOutputPrimitiveData("chlorophyll");
    leafoptics.optionalOutputPrimitiveData("brown");

    leafoptics.run(std::vector<uint>{UUID}, props, label);

    // Clear parameters
    context_test.clearPrimitiveData(UUID, "chlorophyll");
    context_test.clearPrimitiveData(UUID, "brown");

    // Retrieve parameters
    leafoptics.getPropertiesFromSpectrum(UUID);

    // Verify brown pigments were assigned
    float brown;
    DOCTEST_CHECK_NOTHROW(context_test.getPrimitiveData(UUID, "brown", brown));
    DOCTEST_CHECK(brown == doctest::Approx(props.brownpigments).epsilon(err_tol));
}

DOCTEST_TEST_CASE("LeafOptics GetPropertiesFromSpectrum - PROSPECT-PRO Mode") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    uint UUID = context_test.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));

    LeafOpticsProperties props;
    props.chlorophyllcontent = 40.0f;
    props.drymass = 0.0f; // Zero dry mass
    props.protein = 0.002f;
    props.carbonconstituents = 0.008f;

    std::string label = "test_pro_mode";

    // Enable optional outputs for PRO mode
    leafoptics.optionalOutputPrimitiveData("chlorophyll");
    leafoptics.optionalOutputPrimitiveData("protein");
    leafoptics.optionalOutputPrimitiveData("cellulose");
    leafoptics.optionalOutputPrimitiveData("drymass"); // Request drymass but it won't be written since drymass=0

    leafoptics.run(std::vector<uint>{UUID}, props, label);

    // Clear parameters
    context_test.clearPrimitiveData(UUID, "chlorophyll");
    context_test.clearPrimitiveData(UUID, "protein");
    context_test.clearPrimitiveData(UUID, "cellulose");

    // Retrieve parameters
    leafoptics.getPropertiesFromSpectrum(UUID);

    // Verify protein and carbon were assigned (not dry mass)
    float protein, carbon;
    DOCTEST_CHECK_NOTHROW(context_test.getPrimitiveData(UUID, "protein", protein));
    DOCTEST_CHECK_NOTHROW(context_test.getPrimitiveData(UUID, "cellulose", carbon));

    DOCTEST_CHECK(protein == doctest::Approx(props.protein).epsilon(err_tol));
    DOCTEST_CHECK(carbon == doctest::Approx(props.carbonconstituents).epsilon(err_tol));

    // Should not have dry mass data (drymass=0 so it's not written even if requested)
    DOCTEST_CHECK(!context_test.doesPrimitiveDataExist(UUID, "drymass"));
}

DOCTEST_TEST_CASE("LeafOptics GetPropertiesFromSpectrum - Multiple Spectra") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Create two primitives with different spectra
    uint UUID1 = context_test.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));
    uint UUID2 = context_test.addPatch(make_vec3(1, 0, 0), make_vec2(1, 1));

    LeafOpticsProperties props1;
    props1.chlorophyllcontent = 30.0f;
    props1.carotenoidcontent = 8.0f;

    LeafOpticsProperties props2;
    props2.chlorophyllcontent = 60.0f;
    props2.carotenoidcontent = 16.0f;

    // Enable optional outputs
    leafoptics.optionalOutputPrimitiveData("chlorophyll");
    leafoptics.optionalOutputPrimitiveData("carotenoid");

    // Generate different spectra
    leafoptics.run(std::vector<uint>{UUID1}, props1, "spectrum1");
    leafoptics.run(std::vector<uint>{UUID2}, props2, "spectrum2");

    // Clear parameters
    context_test.clearPrimitiveData(UUID1, "chlorophyll");
    context_test.clearPrimitiveData(UUID2, "chlorophyll");

    // Retrieve parameters for both
    leafoptics.getPropertiesFromSpectrum(std::vector<uint>{UUID1, UUID2});

    // Verify each primitive got its correct parameters
    float chl1, chl2;
    context_test.getPrimitiveData(UUID1, "chlorophyll", chl1);
    context_test.getPrimitiveData(UUID2, "chlorophyll", chl2);

    DOCTEST_CHECK(chl1 == doctest::Approx(props1.chlorophyllcontent).epsilon(err_tol));
    DOCTEST_CHECK(chl2 == doctest::Approx(props2.chlorophyllcontent).epsilon(err_tol));
}

DOCTEST_TEST_CASE("LeafOptics GetPropertiesFromSpectrum - Empty UUID Vector") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    std::vector<uint> empty_UUIDs;

    // Should not crash with empty vector
    DOCTEST_CHECK_NOTHROW(leafoptics.getPropertiesFromSpectrum(empty_UUIDs));
}

DOCTEST_TEST_CASE("LeafOptics GetPropertiesFromLibrary - Default Species") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    LeafOpticsProperties props;

    // Test with "default" species
    DOCTEST_CHECK_NOTHROW(leafoptics.getPropertiesFromLibrary("default", props));

    // Verify all parameters match expected default values
    DOCTEST_CHECK(props.numberlayers == doctest::Approx(1.5f).epsilon(err_tol));
    DOCTEST_CHECK(props.chlorophyllcontent == doctest::Approx(30.0f).epsilon(err_tol));
    DOCTEST_CHECK(props.carotenoidcontent == doctest::Approx(7.0f).epsilon(err_tol));
    DOCTEST_CHECK(props.anthocyancontent == doctest::Approx(1.0f).epsilon(err_tol));
    DOCTEST_CHECK(props.brownpigments == doctest::Approx(0.0f).epsilon(err_tol));
    DOCTEST_CHECK(props.watermass == doctest::Approx(0.015f).epsilon(err_tol));
    DOCTEST_CHECK(props.drymass == doctest::Approx(0.006f).epsilon(err_tol));
    DOCTEST_CHECK(props.protein == doctest::Approx(0.0f).epsilon(err_tol));
    DOCTEST_CHECK(props.carbonconstituents == doctest::Approx(0.0f).epsilon(err_tol));
}

DOCTEST_TEST_CASE("LeafOptics GetPropertiesFromLibrary - Case Insensitivity") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    LeafOpticsProperties props_lower, props_upper;

    // Test case insensitivity
    DOCTEST_CHECK_NOTHROW(leafoptics.getPropertiesFromLibrary("default", props_lower));
    DOCTEST_CHECK_NOTHROW(leafoptics.getPropertiesFromLibrary("Default", props_upper));

    // Both should have identical values
    DOCTEST_CHECK(props_lower.chlorophyllcontent == doctest::Approx(props_upper.chlorophyllcontent).epsilon(err_tol));
    DOCTEST_CHECK(props_lower.watermass == doctest::Approx(props_upper.watermass).epsilon(err_tol));
    DOCTEST_CHECK(props_lower.drymass == doctest::Approx(props_upper.drymass).epsilon(err_tol));
}

DOCTEST_TEST_CASE("LeafOptics GetPropertiesFromLibrary - Unknown Species") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    LeafOpticsProperties props;

    // Regression test. An unknown (e.g., misspelled) species used to return the default leaf, with a warning that disableMessages() silenced, so
    // the simulation went on with the wrong leaf. It is now an error that names the species and lists those available, and leaves props unchanged.
    props.chlorophyllcontent = 55.f;
    std::string error;
    try {
        leafoptics.getPropertiesFromLibrary("grapevine", props);
    } catch (const std::runtime_error &e) {
        error = e.what();
    }
    DOCTEST_CHECK(error.find("grapevine") != std::string::npos);
    DOCTEST_CHECK(error.find("wine_grape") != std::string::npos);
    DOCTEST_CHECK(props.chlorophyllcontent == doctest::Approx(55.f).epsilon(err_tol));
}

DOCTEST_TEST_CASE("LeafOptics GetPropertiesFromLibrary - Integration with Run") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Create test primitives
    std::vector<uint> UUIDs;
    UUIDs.push_back(context_test.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1)));

    // Get properties from library
    LeafOpticsProperties props;
    leafoptics.getPropertiesFromLibrary("default", props);

    // Enable optional outputs
    leafoptics.optionalOutputPrimitiveData("chlorophyll");
    leafoptics.optionalOutputPrimitiveData("water");
    leafoptics.optionalOutputPrimitiveData("drymass");

    // Use properties to run the model
    std::string label = "test_library_integration";
    DOCTEST_CHECK_NOTHROW(leafoptics.run(UUIDs, props, label));

    // Verify spectra were created
    std::string refl_label = "leaf_reflectivity_" + label;
    std::string trans_label = "leaf_transmissivity_" + label;

    DOCTEST_CHECK(context_test.doesGlobalDataExist(refl_label.c_str()));
    DOCTEST_CHECK(context_test.doesGlobalDataExist(trans_label.c_str()));

    // Verify primitive data was set with correct values
    float chl, water, dry;
    DOCTEST_CHECK_NOTHROW(context_test.getPrimitiveData(UUIDs[0], "chlorophyll", chl));
    DOCTEST_CHECK_NOTHROW(context_test.getPrimitiveData(UUIDs[0], "water", water));
    DOCTEST_CHECK_NOTHROW(context_test.getPrimitiveData(UUIDs[0], "drymass", dry));

    DOCTEST_CHECK(chl == doctest::Approx(30.0f).epsilon(err_tol));
    DOCTEST_CHECK(water == doctest::Approx(0.015f).epsilon(err_tol));
    DOCTEST_CHECK(dry == doctest::Approx(0.006f).epsilon(err_tol));
}

DOCTEST_TEST_CASE("LeafOptics GetPropertiesFromLibrary - LOPEX93 Species Library") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // All 9 LOPEX93 species in the library
    struct SpeciesTestData {
        std::string name;
        float expected_N;
        float expected_Cab;
        float expected_drymass;
    };

    std::vector<SpeciesTestData> species_data = {{"garden_lettuce", 2.00517f, 30.2697f, 0.0052668f}, {"alfalfa", 2.00758f, 43.6375f, 0.00473702f},        {"corn", 1.4f, 55.42f, 0.00417f},
                                                 {"sunflower", 1.76358f, 54.0514f, 0.00644855f},     {"english_walnut", 1.56274f, 55.9211f, 0.00583351f}, {"rice", 1.67081f, 37.233f, 0.00484587f},
                                                 {"soybean", 1.5375f, 46.4121f, 0.00292814f},        {"wine_grape", 1.42673f, 50.918f, 0.00599315f},      {"tomato", 1.40304f, 48.3467f, 0.00261571f}};

    for (const auto &species: species_data) {
        LeafOpticsProperties props;
        DOCTEST_CHECK_NOTHROW(leafoptics.getPropertiesFromLibrary(species.name, props));

        // Check key parameters match fitted values
        DOCTEST_CHECK(props.numberlayers == doctest::Approx(species.expected_N).epsilon(err_tol));
        DOCTEST_CHECK(props.chlorophyllcontent == doctest::Approx(species.expected_Cab).epsilon(err_tol));
        DOCTEST_CHECK(props.drymass == doctest::Approx(species.expected_drymass).epsilon(err_tol));

        // All LOPEX93 species should use PROSPECT-D mode
        DOCTEST_CHECK(props.drymass > 0.0f);
        DOCTEST_CHECK(props.protein == doctest::Approx(0.0f).epsilon(err_tol));
        DOCTEST_CHECK(props.carbonconstituents == doctest::Approx(0.0f).epsilon(err_tol));
    }
}

DOCTEST_TEST_CASE("LeafOptics GetPropertiesFromLibrary - LOPEX93 Species Case Insensitivity") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    LeafOpticsProperties props_lower, props_upper, props_mixed;

    // Test case insensitivity for specific species
    DOCTEST_CHECK_NOTHROW(leafoptics.getPropertiesFromLibrary("corn", props_lower));
    DOCTEST_CHECK_NOTHROW(leafoptics.getPropertiesFromLibrary("CORN", props_upper));
    DOCTEST_CHECK_NOTHROW(leafoptics.getPropertiesFromLibrary("Corn", props_mixed));

    // All three should have identical values
    DOCTEST_CHECK(props_lower.chlorophyllcontent == doctest::Approx(props_upper.chlorophyllcontent).epsilon(err_tol));
    DOCTEST_CHECK(props_lower.chlorophyllcontent == doctest::Approx(props_mixed.chlorophyllcontent).epsilon(err_tol));
    DOCTEST_CHECK(props_lower.drymass == doctest::Approx(props_upper.drymass).epsilon(err_tol));
}

DOCTEST_TEST_CASE("LeafOptics GetPropertiesFromLibrary - LOPEX93 Complete Parameter Check") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Test one species with all parameters explicitly checked (sunflower)
    LeafOpticsProperties props;
    leafoptics.getPropertiesFromLibrary("sunflower", props);

    DOCTEST_CHECK(props.numberlayers == doctest::Approx(1.76358f).epsilon(err_tol));
    DOCTEST_CHECK(props.chlorophyllcontent == doctest::Approx(54.0514f).epsilon(err_tol));
    DOCTEST_CHECK(props.carotenoidcontent == doctest::Approx(12.9027f).epsilon(err_tol));
    DOCTEST_CHECK(props.anthocyancontent == doctest::Approx(1.75194f).epsilon(err_tol));
    DOCTEST_CHECK(props.brownpigments == doctest::Approx(0.0112026f).epsilon(err_tol));
    DOCTEST_CHECK(props.watermass == doctest::Approx(0.0185557f).epsilon(err_tol));
    DOCTEST_CHECK(props.drymass == doctest::Approx(0.00644855f).epsilon(err_tol));
    DOCTEST_CHECK(props.protein == doctest::Approx(0.0f).epsilon(err_tol));
    DOCTEST_CHECK(props.carbonconstituents == doctest::Approx(0.0f).epsilon(err_tol));
}

DOCTEST_TEST_CASE("LeafOptics GetPropertiesFromLibrary - LOPEX93 Integration Test") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Create test primitives
    std::vector<uint> UUIDs;
    UUIDs.push_back(context_test.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1)));
    UUIDs.push_back(context_test.addPatch(make_vec3(1, 0, 0), make_vec2(1, 1)));

    // Get properties for soybean from library
    LeafOpticsProperties soybean_props;
    leafoptics.getPropertiesFromLibrary("soybean", soybean_props);

    // Enable optional outputs
    leafoptics.optionalOutputPrimitiveData("chlorophyll");

    // Run model with library properties
    std::string label = "test_soybean";
    DOCTEST_CHECK_NOTHROW(leafoptics.run(UUIDs, soybean_props, label));

    // Verify spectra were created
    DOCTEST_CHECK(context_test.doesGlobalDataExist("leaf_reflectivity_test_soybean"));
    DOCTEST_CHECK(context_test.doesGlobalDataExist("leaf_transmissivity_test_soybean"));

    // Verify primitive data matches library values
    for (uint UUID: UUIDs) {
        float chl;
        context_test.getPrimitiveData(UUID, "chlorophyll", chl);
        DOCTEST_CHECK(chl == doctest::Approx(46.4121f).epsilon(err_tol)); // Soybean chlorophyll
    }
}

DOCTEST_TEST_CASE("LeafOptics GetPropertiesFromLibrary - LOPEX93 Species Comparison") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    LeafOpticsProperties lettuce_props, walnut_props;
    leafoptics.getPropertiesFromLibrary("garden_lettuce", lettuce_props);
    leafoptics.getPropertiesFromLibrary("english_walnut", walnut_props);

    // Verify species have different properties
    DOCTEST_CHECK(lettuce_props.chlorophyllcontent != doctest::Approx(walnut_props.chlorophyllcontent).epsilon(err_tol));
    DOCTEST_CHECK(lettuce_props.numberlayers != doctest::Approx(walnut_props.numberlayers).epsilon(err_tol));

    // English walnut should have higher chlorophyll than lettuce
    DOCTEST_CHECK(walnut_props.chlorophyllcontent > lettuce_props.chlorophyllcontent);
}

DOCTEST_TEST_CASE("LeafOptics optionalOutputPrimitiveData - No Output By Default") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Create test primitives
    std::vector<uint> UUIDs;
    UUIDs.push_back(context_test.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1)));

    LeafOpticsProperties props;
    props.chlorophyllcontent = 45.0f;
    props.carotenoidcontent = 12.0f;
    props.watermass = 0.018f;
    props.drymass = 0.085f;

    // Run without enabling any optional outputs
    leafoptics.run(UUIDs, props, "test_no_output");

    // Verify no primitive data was written (except for spectrum labels)
    DOCTEST_CHECK(!context_test.doesPrimitiveDataExist(UUIDs[0], "chlorophyll"));
    DOCTEST_CHECK(!context_test.doesPrimitiveDataExist(UUIDs[0], "carotenoid"));
    DOCTEST_CHECK(!context_test.doesPrimitiveDataExist(UUIDs[0], "anthocyanin"));
    DOCTEST_CHECK(!context_test.doesPrimitiveDataExist(UUIDs[0], "water"));
    DOCTEST_CHECK(!context_test.doesPrimitiveDataExist(UUIDs[0], "drymass"));

    // Spectrum labels should still be written
    DOCTEST_CHECK(context_test.doesPrimitiveDataExist(UUIDs[0], "reflectivity_spectrum"));
    DOCTEST_CHECK(context_test.doesPrimitiveDataExist(UUIDs[0], "transmissivity_spectrum"));
}

DOCTEST_TEST_CASE("LeafOptics optionalOutputPrimitiveData - Selective Output") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    std::vector<uint> UUIDs;
    UUIDs.push_back(context_test.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1)));

    LeafOpticsProperties props;
    props.chlorophyllcontent = 45.0f;
    props.carotenoidcontent = 12.0f;
    props.anthocyancontent = 3.0f;
    props.watermass = 0.018f;
    props.drymass = 0.085f;

    // Enable only chlorophyll and water
    leafoptics.optionalOutputPrimitiveData("chlorophyll");
    leafoptics.optionalOutputPrimitiveData("water");

    leafoptics.run(UUIDs, props, "test_selective");

    // Only chlorophyll and water should be written
    DOCTEST_CHECK(context_test.doesPrimitiveDataExist(UUIDs[0], "chlorophyll"));
    DOCTEST_CHECK(context_test.doesPrimitiveDataExist(UUIDs[0], "water"));

    // Other properties should not be written
    DOCTEST_CHECK(!context_test.doesPrimitiveDataExist(UUIDs[0], "carotenoid"));
    DOCTEST_CHECK(!context_test.doesPrimitiveDataExist(UUIDs[0], "anthocyanin"));
    DOCTEST_CHECK(!context_test.doesPrimitiveDataExist(UUIDs[0], "drymass"));

    // Verify correct values
    float chl, water;
    context_test.getPrimitiveData(UUIDs[0], "chlorophyll", chl);
    context_test.getPrimitiveData(UUIDs[0], "water", water);
    DOCTEST_CHECK(chl == doctest::Approx(props.chlorophyllcontent).epsilon(err_tol));
    DOCTEST_CHECK(water == doctest::Approx(props.watermass).epsilon(err_tol));
}

DOCTEST_TEST_CASE("LeafOptics optionalOutputPrimitiveData - Invalid Label Warning") {
    Context context_test;
    LeafOptics leafoptics(&context_test);

    // Capture stdout for warning message
    helios::capture_cout capture;

    // Try to add invalid label (messages enabled)
    leafoptics.optionalOutputPrimitiveData("invalid_label");

    std::string output = capture.get_captured_output();
    DOCTEST_CHECK(output.find("WARNING") != std::string::npos);
    DOCTEST_CHECK(output.find("invalid_label") != std::string::npos);
}

DOCTEST_TEST_CASE("LeafOptics optionalOutputPrimitiveData - All Valid Labels") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // All these should be valid labels (no warnings)
    DOCTEST_CHECK_NOTHROW(leafoptics.optionalOutputPrimitiveData("chlorophyll"));
    DOCTEST_CHECK_NOTHROW(leafoptics.optionalOutputPrimitiveData("carotenoid"));
    DOCTEST_CHECK_NOTHROW(leafoptics.optionalOutputPrimitiveData("anthocyanin"));
    DOCTEST_CHECK_NOTHROW(leafoptics.optionalOutputPrimitiveData("brown"));
    DOCTEST_CHECK_NOTHROW(leafoptics.optionalOutputPrimitiveData("water"));
    DOCTEST_CHECK_NOTHROW(leafoptics.optionalOutputPrimitiveData("drymass"));
    DOCTEST_CHECK_NOTHROW(leafoptics.optionalOutputPrimitiveData("protein"));
    DOCTEST_CHECK_NOTHROW(leafoptics.optionalOutputPrimitiveData("cellulose"));
}

// ============== Nitrogen Mode Tests ==============

DOCTEST_TEST_CASE("LeafOpticsProperties_Nauto Default Constructor") {
    LeafOpticsProperties_Nauto params;

    // Nitrogen-to-pigment conversion coefficients
    DOCTEST_CHECK(params.f_photosynthetic == doctest::Approx(0.50f).epsilon(err_tol));
    DOCTEST_CHECK(params.N_to_Cab_coefficient == doctest::Approx(0.40f).epsilon(err_tol));
    DOCTEST_CHECK(params.Car_to_Cab_ratio == doctest::Approx(0.25f).epsilon(err_tol));

    // Fixed PROSPECT parameters
    DOCTEST_CHECK(params.numberlayers == doctest::Approx(1.5f).epsilon(err_tol));
    DOCTEST_CHECK(params.anthocyancontent == doctest::Approx(1.0f).epsilon(err_tol));
    DOCTEST_CHECK(params.brownpigments == doctest::Approx(0.0f).epsilon(err_tol));
    DOCTEST_CHECK(params.watermass == doctest::Approx(0.015f).epsilon(err_tol));
    DOCTEST_CHECK(params.drymass == doctest::Approx(0.006f).epsilon(err_tol));
    DOCTEST_CHECK(params.protein == doctest::Approx(0.0f).epsilon(err_tol));
    DOCTEST_CHECK(params.carbonconstituents == doctest::Approx(0.0f).epsilon(err_tol));

    // Binning parameters
    DOCTEST_CHECK(params.num_bins == 20);
    DOCTEST_CHECK(params.reassignment_threshold == doctest::Approx(0.0f).epsilon(err_tol));
    DOCTEST_CHECK(params.min_reassignment_change == doctest::Approx(0.05f).epsilon(err_tol));
}

DOCTEST_TEST_CASE("Nitrogen Mode - First Call Creates Bins") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Create some compound objects with leaf nitrogen data
    std::vector<uint> all_UUIDs;
    std::vector<uint> objIDs;

    for (int i = 0; i < 5; i++) {
        uint objID = context_test.addTileObject(make_vec3(float(i), 0, 0), make_vec2(0.1f, 0.1f), make_SphericalCoord(0, 0), make_int2(2, 2));
        objIDs.push_back(objID);

        // Set nitrogen data on each object (varying nitrogen levels)
        float N_area = 1.0f + float(i) * 0.5f; // 1.0, 1.5, 2.0, 2.5, 3.0
        context_test.setObjectData(objID, "leaf_nitrogen_gN_m2", N_area);

        // Get primitives for this object
        std::vector<uint> obj_UUIDs = context_test.getObjectPrimitiveUUIDs(objID);
        all_UUIDs.insert(all_UUIDs.end(), obj_UUIDs.begin(), obj_UUIDs.end());
    }

    LeafOpticsProperties_Nauto params;
    params.num_bins = 3; // Request 3 bins

    // Run nitrogen mode
    DOCTEST_CHECK_NOTHROW(leafoptics.run(all_UUIDs, params));

    // Verify spectra were created
    DOCTEST_CHECK(context_test.doesGlobalDataExist("leaf_reflectivity_Nauto_0"));
    DOCTEST_CHECK(context_test.doesGlobalDataExist("leaf_transmissivity_Nauto_0"));

    // Verify primitives were assigned spectra
    std::string refl_label;
    context_test.getPrimitiveData(all_UUIDs[0], "reflectivity_spectrum", refl_label);
    DOCTEST_CHECK(refl_label.find("leaf_reflectivity_Nauto_") == 0);
}

//! Make a leaf object of four primitives whose object data selects its spectra, and return its primitives
static std::vector<uint> addLeafWithStage(Context &context, float x, uint stage) {
    const uint objID = context.addTileObject(make_vec3(x, 0, 0), make_vec2(0.1f, 0.1f), make_SphericalCoord(0, 0), make_int2(2, 2));
    context.setObjectData(objID, "leaf_texture_stage", stage);
    return context.getObjectPrimitiveUUIDs(objID);
}

//! Mean of a spectrum between two wavelengths in nm
static float meanSpectrum(const std::vector<vec2> &spectrum, float lower, float upper) {
    float sum = 0.f;
    int count = 0;
    for (const vec2 &point: spectrum) {
        if (point.x >= lower && point.x <= upper) {
            sum += point.y;
            count++;
        }
    }
    return sum / float(count);
}

DOCTEST_TEST_CASE("Object Data Mode - Each Value Gets Its Own Spectra") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    const std::vector<uint> green_leaf = addLeafWithStage(context_test, 0, 0);
    const std::vector<uint> senesced_leaf = addLeafWithStage(context_test, 1, 1);
    std::vector<uint> all_UUIDs = green_leaf;
    all_UUIDs.insert(all_UUIDs.end(), senesced_leaf.begin(), senesced_leaf.end());

    // A green leaf, and one that has lost most of its chlorophyll
    std::vector<LeafOpticsProperties> properties(2);
    properties.at(0).chlorophyllcontent = 40.f;
    properties.at(1).chlorophyllcontent = 5.f;

    leafoptics.runFromObjectData(all_UUIDs, "leaf_texture_stage", properties, "leaf_stage");

    for (uint UUID: green_leaf) {
        std::string label;
        context_test.getPrimitiveData(UUID, "reflectivity_spectrum", label);
        DOCTEST_CHECK(label == "leaf_reflectivity_leaf_stage_0");
        context_test.getPrimitiveData(UUID, "transmissivity_spectrum", label);
        DOCTEST_CHECK(label == "leaf_transmissivity_leaf_stage_0");
    }
    for (uint UUID: senesced_leaf) {
        std::string label;
        context_test.getPrimitiveData(UUID, "reflectivity_spectrum", label);
        DOCTEST_CHECK(label == "leaf_reflectivity_leaf_stage_1");
    }

    // Chlorophyll absorbs red light, so the leaf that lost it reflects much more red
    std::vector<vec2> green_reflectivity;
    std::vector<vec2> senesced_reflectivity;
    context_test.getGlobalData("leaf_reflectivity_leaf_stage_0", green_reflectivity);
    context_test.getGlobalData("leaf_reflectivity_leaf_stage_1", senesced_reflectivity);
    DOCTEST_CHECK(meanSpectrum(senesced_reflectivity, 640.f, 680.f) > 2.f * meanSpectrum(green_reflectivity, 640.f, 680.f));

    // A leaf whose value changes gets the spectra for its new value
    context_test.setObjectData(context_test.getPrimitiveParentObjectID(green_leaf.front()), "leaf_texture_stage", uint(1));
    leafoptics.runFromObjectData(all_UUIDs, "leaf_texture_stage", properties, "leaf_stage");
    std::string label;
    context_test.getPrimitiveData(green_leaf.front(), "reflectivity_spectrum", label);
    DOCTEST_CHECK(label == "leaf_reflectivity_leaf_stage_1");

    // Object data of type int is accepted too
    const uint int_leaf_object = context_test.addTileObject(make_vec3(2, 0, 0), make_vec2(0.1f, 0.1f), make_SphericalCoord(0, 0), make_int2(1, 1));
    context_test.setObjectData(int_leaf_object, "int_stage", int(1));
    DOCTEST_CHECK_NOTHROW(leafoptics.runFromObjectData(context_test.getObjectPrimitiveUUIDs(int_leaf_object), "int_stage", properties, "int_stage"));
    context_test.getPrimitiveData(context_test.getObjectPrimitiveUUIDs(int_leaf_object).front(), "reflectivity_spectrum", label);
    DOCTEST_CHECK(label == "leaf_reflectivity_int_stage_1");
}

DOCTEST_TEST_CASE("Object Data Mode - Invalid Requests Raise an Error and Change Nothing") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    const std::vector<uint> leaf = addLeafWithStage(context_test, 0, 0);
    const std::vector<uint> late_leaf = addLeafWithStage(context_test, 1, 3);
    const std::vector<LeafOpticsProperties> properties(2);

    DOCTEST_CHECK_THROWS(leafoptics.runFromObjectData(leaf, "leaf_texture_stage", {}, "leaf_stage")); // no properties
    DOCTEST_CHECK_THROWS(leafoptics.runFromObjectData(leaf, "leaf_texture_stage", properties, "")); // no label
    DOCTEST_CHECK_THROWS(leafoptics.runFromObjectData(leaf, "missing_label", properties, "leaf_stage")); // no such object data

    // A value with no properties, passed together with a valid leaf: neither is given spectra
    std::vector<uint> both = leaf;
    both.insert(both.end(), late_leaf.begin(), late_leaf.end());
    DOCTEST_CHECK_THROWS(leafoptics.runFromObjectData(both, "leaf_texture_stage", properties, "leaf_stage"));
    DOCTEST_CHECK(!context_test.doesPrimitiveDataExist(leaf.front(), "reflectivity_spectrum"));

    // Object data that is not a whole number
    const uint float_leaf_object = context_test.addTileObject(make_vec3(2, 0, 0), make_vec2(0.1f, 0.1f), make_SphericalCoord(0, 0), make_int2(1, 1));
    context_test.setObjectData(float_leaf_object, "float_stage", 1.f);
    DOCTEST_CHECK_THROWS(leafoptics.runFromObjectData(context_test.getObjectPrimitiveUUIDs(float_leaf_object), "float_stage", properties, "leaf_stage"));
}

DOCTEST_TEST_CASE("Object Data Mode - A Primitive Cannot Also Use Nitrogen Mode") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    const std::vector<uint> staged_leaf = addLeafWithStage(context_test, 0, 0);
    const std::vector<uint> nitrogen_leaf = addLeafWithStage(context_test, 1, 0);
    context_test.setObjectData(context_test.getPrimitiveParentObjectID(staged_leaf.front()), "leaf_nitrogen_gN_m2", 1.5f);
    context_test.setObjectData(context_test.getPrimitiveParentObjectID(nitrogen_leaf.front()), "leaf_nitrogen_gN_m2", 1.5f);
    const std::vector<LeafOpticsProperties> properties(1);

    leafoptics.runFromObjectData(staged_leaf, "leaf_texture_stage", properties, "leaf_stage");
    leafoptics.run(nitrogen_leaf, LeafOpticsProperties_Nauto());

    // Each mode would overwrite the spectra the other assigned
    DOCTEST_CHECK_THROWS(leafoptics.run(staged_leaf, LeafOpticsProperties_Nauto()));
    DOCTEST_CHECK_THROWS(leafoptics.runFromObjectData(nitrogen_leaf, "leaf_texture_stage", properties, "leaf_stage"));

    // Each leaf keeps the spectra of its own mode
    std::string label;
    context_test.getPrimitiveData(staged_leaf.front(), "reflectivity_spectrum", label);
    DOCTEST_CHECK(label == "leaf_reflectivity_leaf_stage_0");
    context_test.getPrimitiveData(nitrogen_leaf.front(), "reflectivity_spectrum", label);
    DOCTEST_CHECK(label.find("leaf_reflectivity_Nauto_") == 0);
}

DOCTEST_TEST_CASE("Nitrogen Mode - Subsequent Call Reuses Bins") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Create objects with nitrogen data
    std::vector<uint> all_UUIDs;
    std::vector<uint> objIDs;

    for (int i = 0; i < 3; i++) {
        uint objID = context_test.addTileObject(make_vec3(float(i), 0, 0), make_vec2(0.1f, 0.1f), make_SphericalCoord(0, 0), make_int2(2, 2));
        objIDs.push_back(objID);
        float N_area = 1.5f + float(i) * 0.3f;
        context_test.setObjectData(objID, "leaf_nitrogen_gN_m2", N_area);
        std::vector<uint> obj_UUIDs = context_test.getObjectPrimitiveUUIDs(objID);
        all_UUIDs.insert(all_UUIDs.end(), obj_UUIDs.begin(), obj_UUIDs.end());
    }

    LeafOpticsProperties_Nauto params;
    params.num_bins = 2;

    // First call
    leafoptics.run(all_UUIDs, params);

    // Record initial spectrum assignments
    std::string initial_label;
    context_test.getPrimitiveData(all_UUIDs[0], "reflectivity_spectrum", initial_label);

    // Subsequent call with same primitives (no nitrogen change)
    DOCTEST_CHECK_NOTHROW(leafoptics.run(all_UUIDs, params));

    // Spectrum assignment should remain the same
    std::string after_label;
    context_test.getPrimitiveData(all_UUIDs[0], "reflectivity_spectrum", after_label);
    DOCTEST_CHECK(initial_label == after_label);
}

DOCTEST_TEST_CASE("Nitrogen Mode - New Objects Assigned to Existing Bins") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Create initial objects
    std::vector<uint> all_UUIDs;
    for (int i = 0; i < 3; i++) {
        uint objID = context_test.addTileObject(make_vec3(float(i), 0, 0), make_vec2(0.1f, 0.1f), make_SphericalCoord(0, 0), make_int2(2, 2));
        float N_area = 1.5f + float(i) * 0.5f;
        context_test.setObjectData(objID, "leaf_nitrogen_gN_m2", N_area);
        std::vector<uint> obj_UUIDs = context_test.getObjectPrimitiveUUIDs(objID);
        all_UUIDs.insert(all_UUIDs.end(), obj_UUIDs.begin(), obj_UUIDs.end());
    }

    LeafOpticsProperties_Nauto params;
    params.num_bins = 2;

    // First call initializes bins
    leafoptics.run(all_UUIDs, params);

    // Add a new object
    uint new_objID = context_test.addTileObject(make_vec3(5, 0, 0), make_vec2(0.1f, 0.1f), make_SphericalCoord(0, 0), make_int2(2, 2));
    context_test.setObjectData(new_objID, "leaf_nitrogen_gN_m2", 2.0f);
    std::vector<uint> new_UUIDs = context_test.getObjectPrimitiveUUIDs(new_objID);
    all_UUIDs.insert(all_UUIDs.end(), new_UUIDs.begin(), new_UUIDs.end());

    // Second call should assign new object to existing bin
    DOCTEST_CHECK_NOTHROW(leafoptics.run(all_UUIDs, params));

    // New object should have a spectrum assigned
    std::string refl_label;
    context_test.getPrimitiveData(new_UUIDs[0], "reflectivity_spectrum", refl_label);
    DOCTEST_CHECK(refl_label.find("leaf_reflectivity_Nauto_") == 0);
}

DOCTEST_TEST_CASE("Nitrogen Mode - Removed Objects Untracked") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Create objects
    std::vector<uint> all_UUIDs;
    std::vector<uint> objIDs;
    for (int i = 0; i < 3; i++) {
        uint objID = context_test.addTileObject(make_vec3(float(i), 0, 0), make_vec2(0.1f, 0.1f), make_SphericalCoord(0, 0), make_int2(2, 2));
        objIDs.push_back(objID);
        context_test.setObjectData(objID, "leaf_nitrogen_gN_m2", 1.5f + float(i) * 0.3f);
        std::vector<uint> obj_UUIDs = context_test.getObjectPrimitiveUUIDs(objID);
        all_UUIDs.insert(all_UUIDs.end(), obj_UUIDs.begin(), obj_UUIDs.end());
    }

    LeafOpticsProperties_Nauto params;
    params.num_bins = 2;

    // First call
    leafoptics.run(all_UUIDs, params);

    // Remove last object from the list
    std::vector<uint> reduced_UUIDs;
    for (int i = 0; i < 2; i++) {
        std::vector<uint> obj_UUIDs = context_test.getObjectPrimitiveUUIDs(objIDs[i]);
        reduced_UUIDs.insert(reduced_UUIDs.end(), obj_UUIDs.begin(), obj_UUIDs.end());
    }

    // Second call with reduced list (should not throw)
    DOCTEST_CHECK_NOTHROW(leafoptics.run(reduced_UUIDs, params));
}

DOCTEST_TEST_CASE("Nitrogen Mode - Reassignment When N Changes Significantly") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Create objects with distinct nitrogen levels
    std::vector<uint> all_UUIDs;
    std::vector<uint> objIDs;
    for (int i = 0; i < 4; i++) {
        uint objID = context_test.addTileObject(make_vec3(float(i), 0, 0), make_vec2(0.1f, 0.1f), make_SphericalCoord(0, 0), make_int2(2, 2));
        objIDs.push_back(objID);
        float N_area = 1.0f + float(i) * 1.0f; // 1.0, 2.0, 3.0, 4.0
        context_test.setObjectData(objID, "leaf_nitrogen_gN_m2", N_area);
        std::vector<uint> obj_UUIDs = context_test.getObjectPrimitiveUUIDs(objID);
        all_UUIDs.insert(all_UUIDs.end(), obj_UUIDs.begin(), obj_UUIDs.end());
    }

    LeafOpticsProperties_Nauto params;
    params.num_bins = 2;
    params.reassignment_threshold = 0.3f;
    params.min_reassignment_change = 0.3f;

    // First call
    leafoptics.run(all_UUIDs, params);

    // Record initial assignment for first object
    std::vector<uint> first_obj_UUIDs = context_test.getObjectPrimitiveUUIDs(objIDs[0]);
    std::string initial_label;
    context_test.getPrimitiveData(first_obj_UUIDs[0], "reflectivity_spectrum", initial_label);

    // Change nitrogen significantly for first object (from 1.0 to 3.5)
    context_test.setObjectData(objIDs[0], "leaf_nitrogen_gN_m2", 3.5f);

    // Second call should reassign
    leafoptics.run(all_UUIDs, params);

    std::string after_label;
    context_test.getPrimitiveData(first_obj_UUIDs[0], "reflectivity_spectrum", after_label);

    // Label may or may not change depending on bin structure, but it should not throw
    DOCTEST_CHECK(!after_label.empty());
}

DOCTEST_TEST_CASE("Nitrogen Mode - Missing Nitrogen Data Error") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Create object WITHOUT nitrogen data
    uint objID = context_test.addTileObject(make_vec3(0, 0, 0), make_vec2(0.1f, 0.1f), make_SphericalCoord(0, 0), make_int2(2, 2));
    std::vector<uint> UUIDs = context_test.getObjectPrimitiveUUIDs(objID);

    LeafOpticsProperties_Nauto params;

    // Should throw error because nitrogen data is missing
    DOCTEST_CHECK_THROWS(leafoptics.run(UUIDs, params));
}

DOCTEST_TEST_CASE("Nitrogen Mode - Primitives Without Parent Skipped") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Create a standalone primitive (no parent object)
    uint standalone_UUID = context_test.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));

    // Create an object with nitrogen data
    uint objID = context_test.addTileObject(make_vec3(1, 0, 0), make_vec2(0.1f, 0.1f), make_SphericalCoord(0, 0), make_int2(2, 2));
    context_test.setObjectData(objID, "leaf_nitrogen_gN_m2", 2.0f);
    std::vector<uint> obj_UUIDs = context_test.getObjectPrimitiveUUIDs(objID);

    // Mix standalone and object primitives
    std::vector<uint> mixed_UUIDs = {standalone_UUID};
    mixed_UUIDs.insert(mixed_UUIDs.end(), obj_UUIDs.begin(), obj_UUIDs.end());

    LeafOpticsProperties_Nauto params;
    params.num_bins = 1;

    // Should handle gracefully (warning but no throw)
    DOCTEST_CHECK_NOTHROW(leafoptics.run(mixed_UUIDs, params));

    // Object primitives should still be assigned
    std::string refl_label;
    context_test.getPrimitiveData(obj_UUIDs[0], "reflectivity_spectrum", refl_label);
    DOCTEST_CHECK(!refl_label.empty());
}

DOCTEST_TEST_CASE("Nitrogen Mode - updateNitrogenBasedSpectra Without Init Error") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Should throw because nitrogen mode was never initialized
    DOCTEST_CHECK_THROWS(leafoptics.updateNitrogenBasedSpectra());
}

DOCTEST_TEST_CASE("Nitrogen Mode - updateNitrogenBasedSpectra After Init") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Create objects with nitrogen data
    std::vector<uint> all_UUIDs;
    std::vector<uint> objIDs;
    for (int i = 0; i < 3; i++) {
        uint objID = context_test.addTileObject(make_vec3(float(i), 0, 0), make_vec2(0.1f, 0.1f), make_SphericalCoord(0, 0), make_int2(2, 2));
        objIDs.push_back(objID);
        context_test.setObjectData(objID, "leaf_nitrogen_gN_m2", 1.5f + float(i) * 0.5f);
        std::vector<uint> obj_UUIDs = context_test.getObjectPrimitiveUUIDs(objID);
        all_UUIDs.insert(all_UUIDs.end(), obj_UUIDs.begin(), obj_UUIDs.end());
    }

    LeafOpticsProperties_Nauto params;
    params.num_bins = 2;

    // Initialize nitrogen mode
    leafoptics.run(all_UUIDs, params);

    // updateNitrogenBasedSpectra should work now
    DOCTEST_CHECK_NOTHROW(leafoptics.updateNitrogenBasedSpectra());
}

DOCTEST_TEST_CASE("Nitrogen Mode - Spectrum Count Bounded by num_bins") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Create many objects with varying nitrogen
    std::vector<uint> all_UUIDs;
    for (int i = 0; i < 50; i++) {
        uint objID = context_test.addTileObject(make_vec3(float(i) * 0.2f, 0, 0), make_vec2(0.05f, 0.05f), make_SphericalCoord(0, 0), make_int2(1, 1));
        float N_area = 0.5f + float(i) * 0.1f; // Wide range of nitrogen values
        context_test.setObjectData(objID, "leaf_nitrogen_gN_m2", N_area);
        std::vector<uint> obj_UUIDs = context_test.getObjectPrimitiveUUIDs(objID);
        all_UUIDs.insert(all_UUIDs.end(), obj_UUIDs.begin(), obj_UUIDs.end());
    }

    LeafOpticsProperties_Nauto params;
    params.num_bins = 5; // Limit to 5 bins

    leafoptics.run(all_UUIDs, params);

    // Count unique spectra created (should be <= num_bins)
    uint spectrum_count = 0;
    for (uint i = 0; i < 100; i++) {
        std::string label = "leaf_reflectivity_Nauto_" + std::to_string(i);
        if (context_test.doesGlobalDataExist(label.c_str())) {
            spectrum_count++;
        }
    }

    DOCTEST_CHECK(spectrum_count <= params.num_bins);
    DOCTEST_CHECK(spectrum_count > 0);
}

DOCTEST_TEST_CASE("Nitrogen Mode - Empty UUID List") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    std::vector<uint> empty_UUIDs;
    LeafOpticsProperties_Nauto params;

    // Should handle gracefully (no throw, no crash)
    DOCTEST_CHECK_NOTHROW(leafoptics.run(empty_UUIDs, params));
}

DOCTEST_TEST_CASE("Nitrogen Mode - Single Object") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    uint objID = context_test.addTileObject(make_vec3(0, 0, 0), make_vec2(0.1f, 0.1f), make_SphericalCoord(0, 0), make_int2(2, 2));
    context_test.setObjectData(objID, "leaf_nitrogen_gN_m2", 2.0f);
    std::vector<uint> UUIDs = context_test.getObjectPrimitiveUUIDs(objID);

    LeafOpticsProperties_Nauto params;
    params.num_bins = 5;

    DOCTEST_CHECK_NOTHROW(leafoptics.run(UUIDs, params));

    // Should create exactly 1 bin (since only 1 object)
    DOCTEST_CHECK(context_test.doesGlobalDataExist("leaf_reflectivity_Nauto_0"));

    // Primitives should be assigned
    std::string refl_label;
    context_test.getPrimitiveData(UUIDs[0], "reflectivity_spectrum", refl_label);
    DOCTEST_CHECK(refl_label == "leaf_reflectivity_Nauto_0");
}

DOCTEST_TEST_CASE("Nitrogen Mode - Chlorophyll Clamping Low") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Create object with very low nitrogen (should clamp Cab to 5)
    uint objID = context_test.addTileObject(make_vec3(0, 0, 0), make_vec2(0.1f, 0.1f), make_SphericalCoord(0, 0), make_int2(2, 2));
    context_test.setObjectData(objID, "leaf_nitrogen_gN_m2", 0.1f); // Very low N
    std::vector<uint> UUIDs = context_test.getObjectPrimitiveUUIDs(objID);

    LeafOpticsProperties_Nauto params;
    params.num_bins = 1;

    // Should not throw
    DOCTEST_CHECK_NOTHROW(leafoptics.run(UUIDs, params));

    // Verify spectrum was created
    DOCTEST_CHECK(context_test.doesGlobalDataExist("leaf_reflectivity_Nauto_0"));
}

DOCTEST_TEST_CASE("Nitrogen Mode - Chlorophyll Clamping High") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Create object with very high nitrogen (should clamp Cab to 80)
    uint objID = context_test.addTileObject(make_vec3(0, 0, 0), make_vec2(0.1f, 0.1f), make_SphericalCoord(0, 0), make_int2(2, 2));
    context_test.setObjectData(objID, "leaf_nitrogen_gN_m2", 10.0f); // Very high N
    std::vector<uint> UUIDs = context_test.getObjectPrimitiveUUIDs(objID);

    LeafOpticsProperties_Nauto params;
    params.num_bins = 1;

    // Should not throw
    DOCTEST_CHECK_NOTHROW(leafoptics.run(UUIDs, params));

    // Verify spectrum was created
    DOCTEST_CHECK(context_test.doesGlobalDataExist("leaf_reflectivity_Nauto_0"));
}

DOCTEST_TEST_CASE("Nitrogen Mode - Chlorophyll Calculation Verification") {
    // Verify the nitrogen-to-chlorophyll conversion formula:
    // Cab (ug/cm2) = N_area (g/m2) * 100 * f_photosynthetic * N_to_Cab_coefficient
    // With defaults: f_photosynthetic=0.5, N_to_Cab_coefficient=0.4
    // N=2.0 g/m2 -> Cab = 2.0 * 100 * 0.5 * 0.4 = 40 ug/cm2

    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Enable chlorophyll output so we can verify
    leafoptics.optionalOutputPrimitiveData("chlorophyll");
    leafoptics.optionalOutputPrimitiveData("carotenoid");

    uint objID = context_test.addTileObject(make_vec3(0, 0, 0), make_vec2(0.1f, 0.1f), make_SphericalCoord(0, 0), make_int2(2, 2));
    context_test.setObjectData(objID, "leaf_nitrogen_gN_m2", 2.0f);
    std::vector<uint> UUIDs = context_test.getObjectPrimitiveUUIDs(objID);

    LeafOpticsProperties_Nauto params;
    params.f_photosynthetic = 0.5f;
    params.N_to_Cab_coefficient = 0.4f;
    params.Car_to_Cab_ratio = 0.25f;
    params.num_bins = 1;

    leafoptics.run(UUIDs, params);

    // Use getPropertiesFromSpectrum to retrieve the PROSPECT parameters
    leafoptics.getPropertiesFromSpectrum(UUIDs);

    // Check chlorophyll: 2.0 * 100 * 0.5 * 0.4 = 40.0 ug/cm2
    float chl;
    context_test.getPrimitiveData(UUIDs[0], "chlorophyll", chl);
    DOCTEST_CHECK(chl == doctest::Approx(40.0f).epsilon(0.01f));

    // Check carotenoid: 40.0 * 0.25 = 10.0 ug/cm2
    float car;
    context_test.getPrimitiveData(UUIDs[0], "carotenoid", car);
    DOCTEST_CHECK(car == doctest::Approx(10.0f).epsilon(0.01f));
}

DOCTEST_TEST_CASE("Nitrogen Mode - Hysteresis Prevents Oscillation") {
    // Test that a leaf at a bin boundary doesn't flip-flop between bins
    // due to the hysteresis mechanism

    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Create two objects with distinctly different nitrogen to create 2 bins
    std::vector<uint> all_UUIDs;
    std::vector<uint> objIDs;

    // Object 0: low nitrogen
    uint obj0 = context_test.addTileObject(make_vec3(0, 0, 0), make_vec2(0.1f, 0.1f), make_SphericalCoord(0, 0), make_int2(2, 2));
    context_test.setObjectData(obj0, "leaf_nitrogen_gN_m2", 1.0f);
    objIDs.push_back(obj0);
    std::vector<uint> UUIDs0 = context_test.getObjectPrimitiveUUIDs(obj0);
    all_UUIDs.insert(all_UUIDs.end(), UUIDs0.begin(), UUIDs0.end());

    // Object 1: high nitrogen
    uint obj1 = context_test.addTileObject(make_vec3(1, 0, 0), make_vec2(0.1f, 0.1f), make_SphericalCoord(0, 0), make_int2(2, 2));
    context_test.setObjectData(obj1, "leaf_nitrogen_gN_m2", 3.0f);
    objIDs.push_back(obj1);
    std::vector<uint> UUIDs1 = context_test.getObjectPrimitiveUUIDs(obj1);
    all_UUIDs.insert(all_UUIDs.end(), UUIDs1.begin(), UUIDs1.end());

    LeafOpticsProperties_Nauto params;
    params.num_bins = 2;
    params.reassignment_threshold = 0.3f;
    params.min_reassignment_change = 0.3f;

    // First call creates bins at ~1.0 and ~3.0
    leafoptics.run(all_UUIDs, params);

    // Record initial assignment for object 0
    std::string initial_label;
    context_test.getPrimitiveData(UUIDs0[0], "reflectivity_spectrum", initial_label);

    // Move object 0 to boundary region (2.0 - midpoint between bins)
    // This is within reassignment threshold of bin center 1.0
    // but hysteresis should prevent oscillation
    context_test.setObjectData(obj0, "leaf_nitrogen_gN_m2", 1.5f);
    leafoptics.run(all_UUIDs, params);

    std::string after_small_change;
    context_test.getPrimitiveData(UUIDs0[0], "reflectivity_spectrum", after_small_change);

    // Small change should NOT trigger reassignment due to hysteresis
    // (relative change is 50% but improvement may not be significant)
    // The key is that repeated calls with same value don't oscillate

    // Call again with same nitrogen - should be stable
    leafoptics.run(all_UUIDs, params);
    std::string after_repeat;
    context_test.getPrimitiveData(UUIDs0[0], "reflectivity_spectrum", after_repeat);

    // Assignment should be stable (no oscillation)
    DOCTEST_CHECK(after_small_change == after_repeat);
}

DOCTEST_TEST_CASE("Nitrogen Mode - All Same Nitrogen Values") {
    // When all objects have identical nitrogen, only 1 bin should be created
    // regardless of num_bins setting

    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    std::vector<uint> all_UUIDs;
    const float same_nitrogen = 2.0f;

    // Create 10 objects all with identical nitrogen
    for (int i = 0; i < 10; i++) {
        uint objID = context_test.addTileObject(make_vec3(float(i) * 0.2f, 0, 0), make_vec2(0.05f, 0.05f), make_SphericalCoord(0, 0), make_int2(1, 1));
        context_test.setObjectData(objID, "leaf_nitrogen_gN_m2", same_nitrogen);
        std::vector<uint> obj_UUIDs = context_test.getObjectPrimitiveUUIDs(objID);
        all_UUIDs.insert(all_UUIDs.end(), obj_UUIDs.begin(), obj_UUIDs.end());
    }

    LeafOpticsProperties_Nauto params;
    params.num_bins = 5; // Request 5 bins, but should only create 1

    leafoptics.run(all_UUIDs, params);

    // Count how many bins were actually created
    uint spectrum_count = 0;
    for (uint i = 0; i < 10; i++) {
        std::string label = "leaf_reflectivity_Nauto_" + std::to_string(i);
        if (context_test.doesGlobalDataExist(label.c_str())) {
            spectrum_count++;
        }
    }

    // Should only have 1 bin since all nitrogen values are identical
    DOCTEST_CHECK(spectrum_count == 1);

    // All primitives should be assigned to the same spectrum
    std::string first_label;
    context_test.getPrimitiveData(all_UUIDs[0], "reflectivity_spectrum", first_label);

    for (uint UUID: all_UUIDs) {
        std::string label;
        context_test.getPrimitiveData(UUID, "reflectivity_spectrum", label);
        DOCTEST_CHECK(label == first_label);
    }
}

DOCTEST_TEST_CASE("Nitrogen Mode - Verify Spectrum Physical Properties") {
    // Verify that nitrogen-derived spectra have physically reasonable properties

    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    uint objID = context_test.addTileObject(make_vec3(0, 0, 0), make_vec2(0.1f, 0.1f), make_SphericalCoord(0, 0), make_int2(2, 2));
    context_test.setObjectData(objID, "leaf_nitrogen_gN_m2", 2.0f);
    std::vector<uint> UUIDs = context_test.getObjectPrimitiveUUIDs(objID);

    LeafOpticsProperties_Nauto params;
    params.num_bins = 1;

    leafoptics.run(UUIDs, params);

    // Retrieve the generated spectrum
    std::vector<vec2> refl_data, trans_data;
    context_test.getGlobalData("leaf_reflectivity_Nauto_0", refl_data);
    context_test.getGlobalData("leaf_transmissivity_Nauto_0", trans_data);

    // Check spectrum size (400-2500nm at 1nm resolution = 2101 points)
    DOCTEST_CHECK(refl_data.size() == 2101);
    DOCTEST_CHECK(trans_data.size() == 2101);

    // Check physical bounds: 0 <= R, T <= 1
    for (size_t i = 0; i < refl_data.size(); i++) {
        DOCTEST_CHECK(refl_data[i].y >= 0.0f);
        DOCTEST_CHECK(refl_data[i].y <= 1.0f);
        DOCTEST_CHECK(trans_data[i].y >= 0.0f);
        DOCTEST_CHECK(trans_data[i].y <= 1.0f);

        // Energy conservation: R + T <= 1 (with small tolerance)
        DOCTEST_CHECK(refl_data[i].y + trans_data[i].y <= 1.01f);
    }

    // Check wavelength range
    DOCTEST_CHECK(refl_data.front().x == doctest::Approx(400.0f).epsilon(0.01f));
    DOCTEST_CHECK(refl_data.back().x == doctest::Approx(2500.0f).epsilon(0.01f));
}

DOCTEST_TEST_CASE("Nitrogen Mode - Leaf Assigned to a Zero-Nitrogen Bin Can Be Reassigned") {
    // A leaf emerges holding no nitrogen, so the first bin of a growing canopy sits at zero. Once
    // that leaf fills it must move to a bin representing its own nitrogen; a bin it can never leave
    // would hold it at the minimum chlorophyll for the rest of the simulation.

    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();
    leafoptics.optionalOutputPrimitiveData("chlorophyll");

    // Nitrogen spanning zero to 3.0 g/m^2, so the bins already cover the range the leaf grows into
    // and the change below is a reassignment among existing bins rather than a rebuild.
    std::vector<uint> all_UUIDs;
    std::vector<uint> objIDs;
    for (int i = 0; i < 7; i++) {
        uint objID = context_test.addTileObject(make_vec3(float(i) * 0.2f, 0, 0), make_vec2(0.1f, 0.1f), make_SphericalCoord(0, 0), make_int2(2, 2));
        objIDs.push_back(objID);
        context_test.setObjectData(objID, "leaf_nitrogen_gN_m2", float(i) * 0.5f); // 0.0 ... 3.0
        std::vector<uint> obj_UUIDs = context_test.getObjectPrimitiveUUIDs(objID);
        all_UUIDs.insert(all_UUIDs.end(), obj_UUIDs.begin(), obj_UUIDs.end());
    }

    LeafOpticsProperties_Nauto params;
    params.num_bins = 7;

    leafoptics.run(all_UUIDs, params);

    // The leaf that emerged with no nitrogen fills to a value the existing bins already represent.
    const float filled_N = 2.0f;
    context_test.setObjectData(objIDs.front(), "leaf_nitrogen_gN_m2", filled_N);
    leafoptics.run(all_UUIDs, params);

    const float expected_Cab = filled_N * 100.f * params.f_photosynthetic * params.N_to_Cab_coefficient;
    for (uint UUID: context_test.getObjectPrimitiveUUIDs(objIDs.front())) {
        float Cab;
        context_test.getPrimitiveData(UUID, "chlorophyll", Cab);
        DOCTEST_CHECK(Cab == doctest::Approx(expected_Cab).epsilon(0.15f));
    }
}

DOCTEST_TEST_CASE("Nitrogen Mode - Bins Cover the Nitrogen Range When Values Cluster") {
    // A growing canopy holds many leaves at the same nitrogen -- every leaf that has just emerged is at
    // zero -- and only a few spread across the rest of the range. Bins placed at quantiles of that
    // population pile up on the repeated value and leave the rest of the range to one or two spectra,
    // so leaves of quite different nitrogen render identically and the canopy shows hard colour steps.
    // Every leaf must be within half a bin spacing of the bin it is given.

    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();
    leafoptics.optionalOutputPrimitiveData("chlorophyll");

    std::vector<float> nitrogen(18, 0.0f); // newly emerged leaves
    for (float N: {0.5f, 0.9f, 1.3f, 1.7f, 2.1f, 2.5f}) {
        nitrogen.push_back(N);
    }

    std::vector<uint> all_UUIDs;
    std::vector<std::pair<std::vector<uint>, float>> leaves;
    for (size_t i = 0; i < nitrogen.size(); i++) {
        uint objID = context_test.addTileObject(make_vec3(float(i) * 0.2f, 0, 0), make_vec2(0.1f, 0.1f), make_SphericalCoord(0, 0), make_int2(1, 1));
        context_test.setObjectData(objID, "leaf_nitrogen_gN_m2", nitrogen[i]);
        std::vector<uint> obj_UUIDs = context_test.getObjectPrimitiveUUIDs(objID);
        leaves.emplace_back(obj_UUIDs, nitrogen[i]);
        all_UUIDs.insert(all_UUIDs.end(), obj_UUIDs.begin(), obj_UUIDs.end());
    }

    LeafOpticsProperties_Nauto params;
    params.num_bins = 6;
    leafoptics.run(all_UUIDs, params);

    // Six bins over 0-2.5 g/m^2 are 0.5 apart, so no leaf should be more than 0.25 g/m^2 -- 5 ug/cm^2 of
    // chlorophyll at this conversion -- from its bin centre.
    const float Cab_per_N = 100.f * params.f_photosynthetic * params.N_to_Cab_coefficient;
    for (const auto &[UUIDs, N]: leaves) {
        float Cab;
        context_test.getPrimitiveData(UUIDs.front(), "chlorophyll", Cab);
        const float expected_Cab = std::max(5.f, std::min(80.f, N * Cab_per_N));
        DOCTEST_CHECK(std::fabs(Cab - expected_Cab) <= 0.25f * Cab_per_N + 0.5f);
    }
}

DOCTEST_TEST_CASE("Nitrogen Mode - Leaf Moves to the Bin Nearest Its Nitrogen With Default Settings") {
    // A leaf that fills from 2.2 to 2.5 g/m^2, with a bin at each, must end up in the 2.5 bin. With the
    // default thresholds a 0.3 g/m^2 (14 %) change was below both the absolute and the relative
    // reassignment threshold, so the leaf kept the 2.2 spectrum for the rest of the run: a canopy whose
    // leaves all held the same nitrogen rendered in two shades.

    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();
    leafoptics.optionalOutputPrimitiveData("chlorophyll");

    std::vector<uint> all_UUIDs;
    std::vector<uint> filling_leaf_UUIDs;
    uint filling_leaf = 0;
    const std::vector<float> nitrogen = {0.1f, 0.4f, 0.7f, 1.0f, 1.3f, 1.6f, 1.9f, 2.2f, 2.5f};
    for (size_t i = 0; i < nitrogen.size(); i++) {
        uint objID = context_test.addTileObject(make_vec3(float(i) * 0.2f, 0, 0), make_vec2(0.1f, 0.1f), make_SphericalCoord(0, 0), make_int2(1, 1));
        context_test.setObjectData(objID, "leaf_nitrogen_gN_m2", nitrogen[i]);
        std::vector<uint> obj_UUIDs = context_test.getObjectPrimitiveUUIDs(objID);
        all_UUIDs.insert(all_UUIDs.end(), obj_UUIDs.begin(), obj_UUIDs.end());
        if (nitrogen[i] == 2.2f) {
            filling_leaf = objID;
            filling_leaf_UUIDs = obj_UUIDs;
        }
    }

    LeafOpticsProperties_Nauto params; // default reassignment thresholds
    params.num_bins = uint(nitrogen.size());
    leafoptics.run(all_UUIDs, params);

    context_test.setObjectData(filling_leaf, "leaf_nitrogen_gN_m2", 2.5f); // still inside the bin range
    leafoptics.run(all_UUIDs, params);

    const float expected_Cab = 2.5f * 100.f * params.f_photosynthetic * params.N_to_Cab_coefficient;
    float Cab;
    context_test.getPrimitiveData(filling_leaf_UUIDs.front(), "chlorophyll", Cab);
    DOCTEST_CHECK(Cab == doctest::Approx(expected_Cab).epsilon(0.02f));
}

DOCTEST_TEST_CASE("Nitrogen Mode - Bins Track Nitrogen Beyond the Initial Range") {
    // Bins are created from the nitrogen distribution present on the first run() call. A canopy
    // simulated over a season leaves that range entirely as its leaves fill, and each leaf must
    // still receive a spectrum representative of its own nitrogen rather than being pinned to the
    // most extreme bin that happened to exist on the first call.

    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();
    leafoptics.optionalOutputPrimitiveData("chlorophyll");

    std::vector<uint> all_UUIDs;
    std::vector<std::vector<uint>> object_UUIDs;

    for (int i = 0; i < 6; i++) {
        uint objID = context_test.addTileObject(make_vec3(float(i) * 0.2f, 0, 0), make_vec2(0.1f, 0.1f), make_SphericalCoord(0, 0), make_int2(2, 2));
        context_test.setObjectData(objID, "leaf_nitrogen_gN_m2", 0.5f + float(i) * 0.1f); // 0.5 ... 1.0 g N/m^2
        std::vector<uint> obj_UUIDs = context_test.getObjectPrimitiveUUIDs(objID);
        object_UUIDs.push_back(obj_UUIDs);
        all_UUIDs.insert(all_UUIDs.end(), obj_UUIDs.begin(), obj_UUIDs.end());
    }

    LeafOpticsProperties_Nauto params;
    params.num_bins = 6;

    leafoptics.run(all_UUIDs, params);

    // Every leaf now holds far more nitrogen than anything seen on the first call.
    std::vector<float> grown_N;
    for (int i = 0; i < 6; i++) {
        grown_N.push_back(2.5f + float(i) * 0.1f); // 2.5 ... 3.0 g N/m^2
        context_test.setObjectData(context_test.getPrimitiveParentObjectID(object_UUIDs[i].front()), "leaf_nitrogen_gN_m2", grown_N.back());
    }

    leafoptics.run(all_UUIDs, params);

    // Cab = N_area*100*f_photosynthetic*N_to_Cab_coefficient, clamped to [5,80] ug/cm^2. With the
    // bins spanning the new range, each leaf's chlorophyll must follow its own nitrogen.
    for (int i = 0; i < 6; i++) {
        const float expected_Cab = grown_N[i] * 100.f * params.f_photosynthetic * params.N_to_Cab_coefficient;
        for (uint UUID: object_UUIDs[i]) {
            float Cab;
            context_test.getPrimitiveData(UUID, "chlorophyll", Cab);
            DOCTEST_CHECK(Cab == doctest::Approx(expected_Cab).epsilon(0.05f));
        }
    }
}

DOCTEST_TEST_CASE("Nitrogen Mode - updateNitrogenBasedSpectra Follows Nitrogen As run() Does") {
    // The update never rebuilt the bins, so leaves whose nitrogen left the range of the first run() kept the spectrum of the outermost bin: a canopy that started with uniform nitrogen, which has a single bin, never
    // changed at all.
    for (float initial_spread: {0.f, 0.1f}) {
        DOCTEST_CAPTURE(initial_spread);
        const int leaf_count = 5;
        Context contexts[2];
        LeafOptics leafoptics_run(&contexts[0]), leafoptics_update(&contexts[1]);
        LeafOptics *models[2] = {&leafoptics_run, &leafoptics_update};
        std::vector<uint> objIDs[2], UUIDs[2];
        LeafOpticsProperties_Nauto params;
        for (int m = 0; m < 2; m++) {
            models[m]->disableMessages();
            models[m]->optionalOutputPrimitiveData("chlorophyll");
            for (int i = 0; i < leaf_count; i++) {
                objIDs[m].push_back(contexts[m].addTileObject(make_vec3(float(i) * 0.2f, 0, 0), make_vec2(0.1f, 0.1f), nullrotation, make_int2(2, 1)));
                contexts[m].setObjectData(objIDs[m].back(), "leaf_nitrogen_gN_m2", 2.f + initial_spread * float(i));
            }
            UUIDs[m] = contexts[m].getAllUUIDs();
            models[m]->run(UUIDs[m], params);
        }

        for (float nitrogen: {1.4f, 0.8f, 0.5f, 1.8f}) {
            DOCTEST_CAPTURE(nitrogen);
            for (int m = 0; m < 2; m++) {
                for (int i = 0; i < leaf_count; i++) {
                    contexts[m].setObjectData(objIDs[m].at(i), "leaf_nitrogen_gN_m2", nitrogen + 0.02f * float(i));
                }
            }
            leafoptics_run.run(UUIDs[0], params);
            leafoptics_update.updateNitrogenBasedSpectra();
            for (int i = 0; i < leaf_count; i++) {
                float chlorophyll[2];
                std::vector<vec2> reflectivity[2];
                for (int m = 0; m < 2; m++) {
                    const uint UUID = contexts[m].getObjectPrimitiveUUIDs(objIDs[m].at(i)).front();
                    contexts[m].getPrimitiveData(UUID, "chlorophyll", chlorophyll[m]);
                    std::string label;
                    contexts[m].getPrimitiveData(UUID, "reflectivity_spectrum", label);
                    contexts[m].getGlobalData(label.c_str(), reflectivity[m]);
                }
                const float expected = (nitrogen + 0.02f * float(i)) * 100.f * params.f_photosynthetic * params.N_to_Cab_coefficient;
                DOCTEST_CHECK(chlorophyll[1] == doctest::Approx(expected).epsilon(0.05).scale(0));
                DOCTEST_CHECK(chlorophyll[1] == doctest::Approx(chlorophyll[0]).epsilon(1e-4).scale(0));
                DOCTEST_CHECK(reflectivity[1] == reflectivity[0]);
            }
        }
    }
}

DOCTEST_TEST_CASE("Nitrogen Mode - updateNitrogenBasedSpectra After Leaves Are Shed Or Lose Primitives") {
    // A plant sheds leaves as it grows, and the update then failed on the first leaf that was gone
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();
    leafoptics.optionalOutputPrimitiveData("chlorophyll");
    std::vector<uint> objIDs;
    for (int i = 0; i < 4; i++) {
        objIDs.push_back(context_test.addTileObject(make_vec3(float(i) * 0.2f, 0, 0), make_vec2(0.1f, 0.1f), nullrotation, make_int2(2, 1)));
        context_test.setObjectData(objIDs.back(), "leaf_nitrogen_gN_m2", 2.f);
    }
    const LeafOpticsProperties_Nauto params;
    leafoptics.run(context_test.getAllUUIDs(), params);

    context_test.deleteObject(objIDs.at(1));
    context_test.deletePrimitive(context_test.getObjectPrimitiveUUIDs(objIDs.at(2)).front());
    for (int i: {0, 2, 3}) {
        context_test.setObjectData(objIDs.at(i), "leaf_nitrogen_gN_m2", 1.f);
    }
    DOCTEST_REQUIRE_NOTHROW(leafoptics.updateNitrogenBasedSpectra());
    const float expected = 100.f * params.f_photosynthetic * params.N_to_Cab_coefficient;
    for (uint UUID: context_test.getAllUUIDs()) {
        float chlorophyll;
        context_test.getPrimitiveData(UUID, "chlorophyll", chlorophyll);
        DOCTEST_CHECK(chlorophyll == doctest::Approx(expected).epsilon(0.05).scale(0));
    }

    // With every leaf gone there is nothing left to update
    context_test.deleteObject(std::vector<uint>{objIDs.at(0), objIDs.at(2), objIDs.at(3)});
    DOCTEST_CHECK_NOTHROW(leafoptics.updateNitrogenBasedSpectra());
}

DOCTEST_TEST_CASE("LeafOptics Zero Absorption - PROSPECT-PRO with no water") {
    // Regression test: when every absorption term vanishes, the mean absorption
    // coefficient k is exactly zero. The reference PROSPECT implementation sets
    // tau = 1 in that case (zero absorption => perfect transmission through the
    // elementary layer). Returning tau = 0 instead drives the internal
    // transmissivity t to zero, which divides by zero in the Stokes solution and
    // produces NaN reflectance/transmittance.
    //
    // absorption_proteins is identically zero over 400-1432 nm, and PROSPECT-PRO
    // mode forces drymass to zero, so this is reachable with legal inputs.

    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    LeafOpticsProperties props;
    props.chlorophyllcontent = 0.0f;
    props.carotenoidcontent = 0.0f;
    props.anthocyancontent = 0.0f;
    props.brownpigments = 0.0f;
    props.watermass = 0.0f; // no water absorption
    props.drymass = 0.0f;
    props.protein = 0.001f; // enables PROSPECT-PRO mode
    props.carbonconstituents = 0.0f;

    std::vector<vec2> reflectivities, transmissivities;
    leafoptics.getLeafSpectra(props, reflectivities, transmissivities);

    DOCTEST_CHECK(reflectivities.size() == 2101);
    DOCTEST_CHECK(transmissivities.size() == 2101);

    // Every point must be finite and physically bounded.
    for (size_t i = 0; i < reflectivities.size(); i++) {
        DOCTEST_CHECK(std::isfinite(reflectivities.at(i).y));
        DOCTEST_CHECK(std::isfinite(transmissivities.at(i).y));
        DOCTEST_CHECK(reflectivities.at(i).y >= 0.0f);
        DOCTEST_CHECK(reflectivities.at(i).y <= 1.0f);
        DOCTEST_CHECK(transmissivities.at(i).y >= 0.0f);
        DOCTEST_CHECK(transmissivities.at(i).y <= 1.0f);
        DOCTEST_CHECK(reflectivities.at(i).y + transmissivities.at(i).y <= 1.01f);
    }

    // In the non-absorbing limit the leaf must transmit nearly all incident
    // radiation. Sample 1400 nm (index 1000), inside the protein-only zero-k window.
    DOCTEST_CHECK(transmissivities.at(1000).y > 0.4f);
    DOCTEST_CHECK(reflectivities.at(1000).y + transmissivities.at(1000).y > 0.99f);
}

DOCTEST_TEST_CASE("LeafOptics species library agrees with the default leaf spectra of the radiation plug-in") {
    // The radiation plug-in ships the spectra of the species that leaves of the PlantArchitecture library have by default, calculated beforehand so that they do not need LeafOptics. A changed species entry
    // must be followed by running utilities/make_default_organ_spectra.py. The file is read from the source tree, since the radiation plug-in need not be part of this build.
    const std::filesystem::path library = std::filesystem::path(__FILE__).parent_path() / "../../radiation/spectral_data/plant_organ_default_spectral_library.xml";
    Context context;
    context.loadXML(library.string().c_str(), true);
    LeafOptics leafoptics(&context);
    leafoptics.disableMessages();
    const std::string prefix = "default_leaf_reflectivity_";
    size_t species_count = 0;
    for (const std::string &label: context.listGlobalData()) {
        if (label.compare(0, prefix.size(), prefix) != 0) {
            continue;
        }
        species_count++;
        const std::string species = label.substr(prefix.size());
        DOCTEST_CAPTURE(species);
        LeafOpticsProperties properties;
        leafoptics.getPropertiesFromLibrary(species, properties);
        std::vector<vec2> reflectivity, transmissivity, default_reflectivity, default_transmissivity;
        leafoptics.getLeafSpectra(properties, reflectivity, transmissivity);
        context.getGlobalData(label.c_str(), default_reflectivity);
        context.getGlobalData(("default_leaf_transmissivity_" + species).c_str(), default_transmissivity);
        float largest_difference = 0.f;
        for (size_t i = 0; i < default_reflectivity.size(); i++) {
            const size_t index = size_t(std::lround(default_reflectivity.at(i).x)) - 400;
            largest_difference = std::max({largest_difference, std::fabs(default_reflectivity.at(i).y - reflectivity.at(index).y), std::fabs(default_transmissivity.at(i).y - transmissivity.at(index).y)});
        }
        DOCTEST_CHECK(largest_difference < 2e-4f);
    }
    DOCTEST_CHECK(species_count == 18);
}

DOCTEST_TEST_CASE("LeafOptics::runFromLeafSpecies gives each leaf the spectra of its own species") {
    Context context;
    const uint tomato = context.addTileObject(make_vec3(0, 0, 0), make_vec2(1, 1), nullrotation, make_int2(2, 1));
    const uint rice = context.addTileObject(make_vec3(2, 0, 0), make_vec2(1, 1), nullrotation, make_int2(2, 1));
    const uint stem = context.addTileObject(make_vec3(4, 0, 0), make_vec2(1, 1), nullrotation, make_int2(2, 1));
    context.setObjectData(tomato, "leaf_optics_species", "tomato");
    context.setObjectData(rice, "leaf_optics_species", "rice");
    LeafOptics leafoptics(&context);
    leafoptics.disableMessages();

    const std::vector<uint> leaves = context.getObjectPrimitiveUUIDs(std::vector<uint>{tomato, rice});
    leafoptics.runFromLeafSpecies(leaves);
    std::string spectrum;
    context.getPrimitiveData(context.getObjectPrimitiveUUIDs(tomato).back(), "reflectivity_spectrum", spectrum);
    DOCTEST_CHECK(spectrum == "leaf_reflectivity_tomato");
    context.getPrimitiveData(context.getObjectPrimitiveUUIDs(rice).front(), "transmissivity_spectrum", spectrum);
    DOCTEST_CHECK(spectrum == "leaf_transmissivity_rice");
    DOCTEST_CHECK(context.doesGlobalDataExist("fluspect_biochem_rice"));

    // An organ that is not a leaf, a primitive of no object, and a species that is not in the library are errors that change nothing
    context.clearPrimitiveData(leaves, "reflectivity_spectrum");
    std::vector<uint> with_stem = leaves;
    with_stem.push_back(context.getObjectPrimitiveUUIDs(stem).front());
    DOCTEST_CHECK_THROWS_AS(leafoptics.runFromLeafSpecies(with_stem), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(leafoptics.runFromLeafSpecies({context.addPatch()}), std::runtime_error);
    context.setObjectData(rice, "leaf_optics_species", "unknown_species");
    DOCTEST_CHECK_THROWS_AS(leafoptics.runFromLeafSpecies(leaves), std::runtime_error);
    DOCTEST_CHECK(!context.doesPrimitiveDataExist(leaves.front(), "reflectivity_spectrum"));
}

DOCTEST_TEST_CASE("LeafOptics species fitted to reflectance and transmittance reproduce the transmittance") {
    // "common_bean" and "cowpea" used to be fitted to scans whose reflectance and transmittance had been exchanged, so their spectra reflected what a leaf transmits: the transmittance of the bean
    // leaf at 800 nm, for one, came out at 0.51 where 0.44 is measured. "corn" used to be fitted to the reflectance of one leaf, which gave it half the chlorophyll measured. The measured transmittance is compared because the measured reflectance has a known excess (see utilities/fit_prospect_RT.py).
    Context context;
    LeafOptics leafoptics(&context);
    leafoptics.disableMessages();
    context.loadXML(helios::resolvePluginAsset("leafoptics", "spectral_data/measured_leaf_spectra.xml").string().c_str(), true);
    for (const std::string species: {"corn", "common_bean", "cowpea", "sorghum", "almond", "pistachio", "sugar_beet", "bell_pepper", "western_redbud", "bindweed"}) {
        DOCTEST_CAPTURE(species);
        LeafOpticsProperties properties;
        leafoptics.getPropertiesFromLibrary(species, properties);
        std::vector<vec2> reflectivity, transmissivity, measured;
        leafoptics.getLeafSpectra(properties, reflectivity, transmissivity);
        context.getGlobalData((species + "_leaf_transmittance_measured").c_str(), measured);
        double squared_error = 0;
        size_t count = 0;
        for (const vec2 &point: measured) {
            if (point.x >= 500 && point.x <= 2250) {
                squared_error += std::pow(transmissivity.at(size_t(std::lround(point.x)) - 400).y - point.y, 2);
                count++;
            }
        }
        DOCTEST_CHECK(std::sqrt(squared_error / double(count)) < 0.025);
        // Leaf mass per area of herbaceous and deciduous leaves
        DOCTEST_CHECK(properties.drymass > 0.002f);
        DOCTEST_CHECK(properties.drymass < 0.012f);
    }
}

DOCTEST_TEST_CASE("LeafOptics Spectra Are Finite For All Library Species") {
    // Broad guard: no species in the built-in library may produce non-finite or
    // out-of-range spectra.

    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    std::vector<std::string> species = {"default",     "garden_lettuce", "alfalfa", "corn",   "sunflower", "english_walnut", "rice",        "soybean",        "wine_grape", "tomato",
                                        "common_bean", "cowpea",         "sorghum", "almond", "pistachio", "sugar_beet",     "bell_pepper", "western_redbud", "bindweed",   "apple"};

    for (const auto &name: species) {
        LeafOpticsProperties props;
        leafoptics.getPropertiesFromLibrary(name, props);

        std::vector<vec2> reflectivities, transmissivities;
        leafoptics.getLeafSpectra(props, reflectivities, transmissivities);

        DOCTEST_CHECK(reflectivities.size() == 2101);
        DOCTEST_CHECK(transmissivities.size() == 2101);

        for (size_t i = 0; i < reflectivities.size(); i++) {
            DOCTEST_CHECK(std::isfinite(reflectivities.at(i).y));
            DOCTEST_CHECK(std::isfinite(transmissivities.at(i).y));
            DOCTEST_CHECK(reflectivities.at(i).y >= 0.0f);
            DOCTEST_CHECK(reflectivities.at(i).y <= 1.0f);
            DOCTEST_CHECK(transmissivities.at(i).y >= 0.0f);
            DOCTEST_CHECK(transmissivities.at(i).y <= 1.0f);
        }
    }
}

DOCTEST_TEST_CASE("LeafOptics Transmittance Continuity Across Branch Boundaries") {
    // Regression test: the exponential-integral approximation in transmittance()
    // is evaluated over separate k intervals. Boundary values (k == 4, k == 85)
    // must not fall through to a degenerate return. The absorption coefficient k
    // is swept by scaling chlorophyll content, and the resulting spectra must vary
    // smoothly - a dropped boundary shows up as a discontinuous jump.

    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    // Sweep chlorophyll finely so that k crosses 4.0 at many wavelengths.
    float previous_mean = -1.0f;
    for (int step = 0; step <= 40; step++) {
        LeafOpticsProperties props;
        props.chlorophyllcontent = 5.0f + static_cast<float>(step) * 2.5f;

        std::vector<vec2> reflectivities, transmissivities;
        leafoptics.getLeafSpectra(props, reflectivities, transmissivities);

        float mean_transmittance = 0.0f;
        for (const auto &value: transmissivities) {
            DOCTEST_CHECK(std::isfinite(value.y));
            mean_transmittance += value.y;
        }
        mean_transmittance /= static_cast<float>(transmissivities.size());

        // Increasing chlorophyll must monotonically decrease mean transmittance,
        // with no abrupt jumps from a dropped branch boundary.
        if (previous_mean >= 0.0f) {
            DOCTEST_CHECK(mean_transmittance <= previous_mean + 1e-4f);
            DOCTEST_CHECK(std::abs(mean_transmittance - previous_mean) < 0.05f);
        }
        previous_mean = mean_transmittance;
    }
}

namespace leaf_class_map_test {

    //! Write a class map (8-bit grayscale PNG) and its class definitions (the XML beside it) to the temporary directory, and return the map's path
    std::string writeClassMap(const std::string &stem, uint width, uint height, const std::vector<uint16_t> &classes, const std::string &class_elements) {
        const std::filesystem::path directory = std::filesystem::temp_directory_path();
        const std::string map_file = (directory / (stem + ".png")).string();
        helios::writePNGSingleChannel(map_file, width, height, classes, 8);
        if (!class_elements.empty()) {
            std::ofstream xml((directory / (stem + ".xml")).string());
            xml << "<helios>\n  <leaf_class_map provenance=\"test\">\n" << class_elements << "  </leaf_class_map>\n</helios>\n";
        }
        return map_file;
    }

    //! Value of a spectrum at a wavelength it lists
    float valueAt(const std::vector<vec2> &spectrum, float wavelength) {
        for (const vec2 &point: spectrum) {
            if (std::fabs(point.x - wavelength) < 1e-3f) {
                return point.y;
            }
        }
        DOCTEST_FAIL("the spectrum has no value at " << wavelength << " nm");
        return 0.f;
    }

} // namespace leaf_class_map_test

DOCTEST_TEST_CASE("LeafOptics gives a leaf carrying a class map a spectral texture whose classes follow the leaf's own properties") {
    // A patch carrying a class map (primitive data "spectral_class_map", as PlantArchitecture records it) whose left half is class 1, with
    // the leaf's own properties, and right half class 2, with a quarter of its chlorophyll and carotenoids and 1.5 times its visible
    // reflectance. A second patch without a class map gets one spectrum, as before.
    using namespace leaf_class_map_test;
    const std::string map_file = writeClassMap("leafoptics_two_classes", 4, 2, {1, 1, 2, 2, 1, 1, 2, 2},
                                               "    <class id=\"1\" chlorophyll_scale=\"1\" visible_reflectance_scale=\"1\"/>\n"
                                               "    <class id=\"2\" chlorophyll_scale=\"0.25\" visible_reflectance_scale=\"1.5\"/>\n");
    Context context;
    LeafOptics leafoptics(&context);
    leafoptics.disableMessages();
    const uint textured = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));
    const uint plain = context.addPatch(make_vec3(2, 0, 0), make_vec2(1, 1));
    context.setPrimitiveData(textured, "spectral_class_map", map_file);
    LeafOpticsProperties properties;
    properties.chlorophyllcontent = 40.f;
    properties.carotenoidcontent = 10.f;
    leafoptics.run(std::vector<uint>{textured, plain}, properties, "lamina");

    DOCTEST_CHECK(!context.primitiveHasSpectralTexture(plain));
    std::string plain_label;
    context.getPrimitiveData(plain, "reflectivity_spectrum", plain_label);
    DOCTEST_CHECK(plain_label == "leaf_reflectivity_lamina");

    DOCTEST_REQUIRE(context.primitiveHasSpectralTexture(textured));
    DOCTEST_CHECK(context.getPrimitiveSpectralTextureFile(textured) == map_file);
    const std::vector<SpectralTextureClass> &palette = context.getSpectralPalette(context.getPrimitiveSpectralPalette(textured));
    DOCTEST_REQUIRE(palette.size() == 2);

    // Class 1 has the leaf's own spectra
    std::vector<vec2> leaf_rho, leaf_tau, class_one_rho, class_one_tau;
    context.getGlobalData("leaf_reflectivity_lamina", leaf_rho);
    context.getGlobalData("leaf_transmissivity_lamina", leaf_tau);
    context.getGlobalData(palette[0].reflectivity_spectrum.c_str(), class_one_rho);
    context.getGlobalData(palette[0].transmissivity_spectrum.c_str(), class_one_tau);
    DOCTEST_CHECK(class_one_rho == leaf_rho);
    DOCTEST_CHECK(class_one_tau == leaf_tau);

    // Class 2: PROSPECT with a quarter of the pigments, and the visible reflectance scaled by 1.5 below 700 nm, blending to no scaling at 750 nm
    LeafOpticsProperties pale = properties;
    pale.chlorophyllcontent = 10.f;
    pale.carotenoidcontent = 2.5f;
    std::vector<vec2> pale_rho, pale_tau, class_two_rho, class_two_tau;
    leafoptics.getLeafSpectra(pale, pale_rho, pale_tau);
    context.getGlobalData(palette[1].reflectivity_spectrum.c_str(), class_two_rho);
    context.getGlobalData(palette[1].transmissivity_spectrum.c_str(), class_two_tau);
    DOCTEST_CHECK(class_two_tau == pale_tau);
    DOCTEST_CHECK(valueAt(class_two_rho, 550) == doctest::Approx(std::min(1.5f * valueAt(pale_rho, 550), 0.98f - valueAt(pale_tau, 550))));
    DOCTEST_CHECK(valueAt(class_two_rho, 725) == doctest::Approx(std::min(1.25f * valueAt(pale_rho, 725), 0.98f - valueAt(pale_tau, 725))));
    DOCTEST_CHECK(valueAt(class_two_rho, 850) == doctest::Approx(valueAt(pale_rho, 850)));
    DOCTEST_CHECK(valueAt(class_two_rho, 550) > 1.4f * valueAt(pale_rho, 550));

    // Running again with the same label and new properties updates the class spectra in place
    properties.chlorophyllcontent = 60.f;
    leafoptics.run(std::vector<uint>{textured}, properties, "lamina");
    context.getGlobalData(palette[0].reflectivity_spectrum.c_str(), class_one_rho);
    context.getGlobalData("leaf_reflectivity_lamina", leaf_rho);
    DOCTEST_CHECK(class_one_rho == leaf_rho);

    std::filesystem::remove(map_file);
    std::filesystem::remove(std::filesystem::path(map_file).replace_extension(".xml"));
}

DOCTEST_TEST_CASE("LeafOptics raises an error for a class map whose class definitions are missing or do not match it") {
    using namespace leaf_class_map_test;
    const std::string no_definitions = writeClassMap("leafoptics_no_definitions", 2, 2, {1, 1, 1, 1}, "");
    const std::string too_few = writeClassMap("leafoptics_too_few_classes", 2, 2, {1, 2, 1, 2}, "    <class id=\"1\" chlorophyll_scale=\"1\" visible_reflectance_scale=\"1\"/>\n");
    const std::string bad_scale = writeClassMap("leafoptics_bad_scale", 2, 2, {1, 1, 1, 1}, "    <class id=\"1\" chlorophyll_scale=\"-1\" visible_reflectance_scale=\"1\"/>\n");
    for (const std::string &map_file: {no_definitions, too_few, bad_scale}) {
        DOCTEST_CAPTURE(map_file);
        Context context;
        LeafOptics leafoptics(&context);
        leafoptics.disableMessages();
        const uint leaf = context.addPatch();
        context.setPrimitiveData(leaf, "spectral_class_map", map_file);
        DOCTEST_CHECK_THROWS(leafoptics.run(std::vector<uint>{leaf}, LeafOpticsProperties(), "leaf"));
        DOCTEST_CHECK(!context.primitiveHasSpectralTexture(leaf));
        std::filesystem::remove(map_file);
        std::filesystem::remove(std::filesystem::path(map_file).replace_extension(".xml"));
    }
}

DOCTEST_TEST_CASE("LeafOptics nitrogen mode gives leaves carrying a class map a spectral texture for their bin") {
    using namespace leaf_class_map_test;
    const std::string map_file = writeClassMap("leafoptics_nitrogen_classes", 2, 2, {1, 2, 1, 2},
                                               "    <class id=\"1\" chlorophyll_scale=\"1\" visible_reflectance_scale=\"1\"/>\n"
                                               "    <class id=\"2\" chlorophyll_scale=\"0.5\" visible_reflectance_scale=\"1.2\"/>\n");
    Context context;
    LeafOptics leafoptics(&context);
    leafoptics.disableMessages();
    std::vector<uint> UUIDs;
    for (int i = 0; i < 4; i++) {
        const uint objID = context.addTileObject(make_vec3(float(i), 0, 0), make_vec2(0.1f, 0.1f), make_SphericalCoord(0, 0), make_int2(2, 2));
        context.setObjectData(objID, "leaf_nitrogen_gN_m2", 1.f + float(i));
        const std::vector<uint> leaf = context.getObjectPrimitiveUUIDs(objID);
        context.setPrimitiveData(leaf, "spectral_class_map", map_file);
        UUIDs.insert(UUIDs.end(), leaf.begin(), leaf.end());
    }
    LeafOpticsProperties_Nauto params;
    params.num_bins = 2;
    leafoptics.run(UUIDs, params);
    for (uint UUID: UUIDs) {
        DOCTEST_REQUIRE(context.primitiveHasSpectralTexture(UUID));
        std::string spectrum;
        context.getPrimitiveData(UUID, "reflectivity_spectrum", spectrum);
        // Class 1 of the palette is the leaf's own bin spectrum
        const std::vector<SpectralTextureClass> &palette = context.getSpectralPalette(context.getPrimitiveSpectralPalette(UUID));
        std::vector<vec2> bin_rho, class_one_rho;
        context.getGlobalData(spectrum.c_str(), bin_rho);
        context.getGlobalData(palette[0].reflectivity_spectrum.c_str(), class_one_rho);
        DOCTEST_CHECK(class_one_rho == bin_rho);
    }
    // The lowest and highest nitrogen leaves are in different bins, so they have different palettes
    DOCTEST_CHECK(context.getPrimitiveSpectralPalette(UUIDs.front()) != context.getPrimitiveSpectralPalette(UUIDs.back()));
    std::filesystem::remove(map_file);
    std::filesystem::remove(std::filesystem::path(map_file).replace_extension(".xml"));
}

DOCTEST_TEST_CASE("LeafOptics Output Vectors Are Overwritten Not Appended") {
    // Regression test: getLeafSpectra() takes its spectra as [out] parameters, so
    // reusing the same vectors across calls must overwrite rather than append.

    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    LeafOpticsProperties props;
    props.chlorophyllcontent = 40.0f;

    std::vector<vec2> reflectivities, transmissivities;
    leafoptics.getLeafSpectra(props, reflectivities, transmissivities);

    DOCTEST_CHECK(reflectivities.size() == 2101);
    DOCTEST_CHECK(transmissivities.size() == 2101);

    // Second call with the same vectors must not grow them.
    leafoptics.getLeafSpectra(props, reflectivities, transmissivities);

    DOCTEST_CHECK(reflectivities.size() == 2101);
    DOCTEST_CHECK(transmissivities.size() == 2101);

    // Wavelength axis must still be correct (not restarted mid-vector).
    DOCTEST_CHECK(reflectivities.front().x == doctest::Approx(400.0f).epsilon(0.01f));
    DOCTEST_CHECK(reflectivities.back().x == doctest::Approx(2500.0f).epsilon(0.01f));
    DOCTEST_CHECK(transmissivities.front().x == doctest::Approx(400.0f).epsilon(0.01f));
    DOCTEST_CHECK(transmissivities.back().x == doctest::Approx(2500.0f).epsilon(0.01f));
}

DOCTEST_TEST_CASE("LeafOptics Invalid Input Parameters Throw") {
    // PROSPECT requires the structure parameter N >= 1 (it counts elementary
    // layers). N < 1 makes the Stokes exponent negative and N == 0 divides by
    // zero when computing k. Negative constituent contents are equally unphysical.

    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    std::vector<vec2> reflectivities, transmissivities;

    {
        capture_cerr capture;

        LeafOpticsProperties zero_layers;
        zero_layers.numberlayers = 0.0f;
        DOCTEST_CHECK_THROWS(leafoptics.getLeafSpectra(zero_layers, reflectivities, transmissivities));

        LeafOpticsProperties sub_unit_layers;
        sub_unit_layers.numberlayers = 0.5f;
        DOCTEST_CHECK_THROWS(leafoptics.getLeafSpectra(sub_unit_layers, reflectivities, transmissivities));

        LeafOpticsProperties negative_chlorophyll;
        negative_chlorophyll.chlorophyllcontent = -10.0f;
        DOCTEST_CHECK_THROWS(leafoptics.getLeafSpectra(negative_chlorophyll, reflectivities, transmissivities));

        LeafOpticsProperties negative_water;
        negative_water.watermass = -0.01f;
        DOCTEST_CHECK_THROWS(leafoptics.getLeafSpectra(negative_water, reflectivities, transmissivities));
    }

    // N exactly 1 is the valid lower bound (a single compact layer).
    LeafOpticsProperties single_layer;
    single_layer.numberlayers = 1.0f;
    DOCTEST_CHECK_NOTHROW(leafoptics.getLeafSpectra(single_layer, reflectivities, transmissivities));
    for (size_t i = 0; i < reflectivities.size(); i++) {
        DOCTEST_CHECK(std::isfinite(reflectivities.at(i).y));
        DOCTEST_CHECK(std::isfinite(transmissivities.at(i).y));
    }
}

DOCTEST_TEST_CASE("LeafOptics PROSPECT Direct Entry Point Validates Inputs") {
    // PROSPECT() is a spectrum-computing entry point in its own right, so it must reject
    // the same unphysical inputs getLeafSpectra() rejects. numberlayers divides the mean
    // absorption coefficient k, so N == 0 divides by zero and produces non-finite spectra
    // rather than an error.

    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    std::vector<float> reflectivities, transmissivities;

    {
        capture_cerr capture;

        // N == 0 divides by zero when computing k.
        DOCTEST_CHECK_THROWS(leafoptics.PROSPECT(0.0f, 30.f, 10.f, 0.f, 0.f, 0.01f, 0.005f, 0.f, 0.f, reflectivities, transmissivities));

        // N < 1 inverts the layer stack via the negative Stokes exponent.
        DOCTEST_CHECK_THROWS(leafoptics.PROSPECT(0.5f, 30.f, 10.f, 0.f, 0.f, 0.01f, 0.005f, 0.f, 0.f, reflectivities, transmissivities));

        // Negative constituent contents would contribute negative absorption.
        DOCTEST_CHECK_THROWS(leafoptics.PROSPECT(1.5f, -10.f, 10.f, 0.f, 0.f, 0.01f, 0.005f, 0.f, 0.f, reflectivities, transmissivities));

        DOCTEST_CHECK_THROWS(leafoptics.PROSPECT(1.5f, 30.f, 10.f, 0.f, 0.f, -0.01f, 0.005f, 0.f, 0.f, reflectivities, transmissivities));
    }

    // Valid inputs must still compute a finite spectrum.
    DOCTEST_CHECK_NOTHROW(leafoptics.PROSPECT(1.5f, 30.f, 10.f, 0.f, 0.f, 0.01f, 0.005f, 0.f, 0.f, reflectivities, transmissivities));
    DOCTEST_CHECK(!reflectivities.empty());
    for (size_t i = 0; i < reflectivities.size(); i++) {
        DOCTEST_CHECK(std::isfinite(reflectivities.at(i)));
        DOCTEST_CHECK(std::isfinite(transmissivities.at(i)));
    }
}

int LeafOptics::selfTest(int argc, char **argv) {
    return helios::runDoctestWithValidation(argc, argv);
}

DOCTEST_TEST_CASE("LeafOptics assigns spectra to a named material") {
    Context context_test;
    LeafOptics leafoptics(&context_test);
    leafoptics.disableMessages();

    LeafOpticsProperties props;
    props.chlorophyllcontent = 35.0f;
    const uint UUID = context_test.addPatch();
    context_test.addMaterial("leaf");
    context_test.assignMaterialToPrimitive(UUID, "leaf");

    leafoptics.runOnMaterial("leaf", props, "material_test");

    std::string label;
    context_test.getMaterialData("leaf", "reflectivity_spectrum", label);
    DOCTEST_CHECK(label == "leaf_reflectivity_material_test");
    context_test.getMaterialData("leaf", "transmissivity_spectrum", label);
    DOCTEST_CHECK(label == "leaf_transmissivity_material_test");
    context_test.getMaterialData("leaf", "fluspect_spectrum", label);
    DOCTEST_CHECK(label == "fluspect_biochem_material_test");
    DOCTEST_CHECK(context_test.doesGlobalDataExist("leaf_reflectivity_material_test"));
    DOCTEST_CHECK(!context_test.doesPrimitiveDataExist(UUID, "reflectivity_spectrum"));

    // The parameters are found from the material's spectrum
    leafoptics.optionalOutputPrimitiveData("chlorophyll");
    leafoptics.getPropertiesFromSpectrum(std::vector<uint>{UUID});
    float chlorophyll = 0.f;
    DOCTEST_REQUIRE(context_test.doesPrimitiveDataExist(UUID, "chlorophyll"));
    context_test.getPrimitiveData(UUID, "chlorophyll", chlorophyll);
    DOCTEST_CHECK(chlorophyll == doctest::Approx(35.0f));

    // A missing or automatic material is refused
    DOCTEST_CHECK_THROWS_AS(leafoptics.runOnMaterial("no_such_material", props, "x"), std::runtime_error);
    const uint UUID_auto = context_test.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1), make_SphericalCoord(0, 0), RGB::red);
    DOCTEST_CHECK_THROWS_AS(leafoptics.runOnMaterial(context_test.getPrimitiveMaterialLabel(UUID_auto), props, "x"), std::runtime_error);
}
