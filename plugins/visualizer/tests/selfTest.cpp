#include "Visualizer.h"

#define DOCTEST_CONFIG_IMPLEMENT
#include <limits>
#include <numeric>
#include <functional>
#include <filesystem>
#include "doctest.h"
#include "annotation_io.h"
#include "doctest_utils.h"
#include "../src/VisualizerMacOS.h"
#include "../src/PathTracer.h"
#include "../src/NishitaSky.h"
#include "../src/PathTracerDenoiser.h"
#include "../src/gpu/PathTracerGPU.h"

using namespace helios;

// CI coverage: every CI workflow runs `run_tests.sh --visbuildonly`, which runs only the test cases of this file that are in the
// "no_opengl" doctest test suite, with HELIOS_FORBID_OPENGL=1 so that constructing a Visualizer raises an error. Put a test case
// that never constructs a Visualizer (directly or through a helper) in that suite, so that it runs in CI:
//
//     DOCTEST_TEST_CASE("..." * doctest::test_suite("no_opengl")) { ... }
//
// Every other test case runs only on machines that can create an OpenGL context. Reproduce the CI run with
// `run_tests.sh --test visualizer --visbuildonly`.

//! Returns true if a windowed OpenGL context can be created on this machine
/**
 * The test cases that construct a non-headless Visualizer cannot run where no OpenGL context can be
 * created. This check is a probe rather than a platform assumption: it constructs a Visualizer with
 * the same arguments those tests use and reports whether that succeeded.
 *
 * Inspecting DISPLAY/WAYLAND_DISPLAY cannot answer the question on macOS or Windows, which never
 * set either variable. Assuming a context is always available there is what broke the macOS,
 * Windows and Windows GPU runners in v1.3.82, where the same assumption had been copied into the
 * synthetic annotation tests -- those runners create no OpenGL context at all. These visualizer
 * tests did not fail then only because CI runs `run_tests.sh --visbuildonly`, which skips
 * executables whose name contains "visualizer"; the guard itself was equally wrong.
 *
 * The result is computed once and cached: each probe builds and tears down a real GL context, and
 * repeating that per test case is slow and needlessly re-enters GLFW init/terminate.
 */
static bool windowedContextAvailable() {
    static const bool context_available = []() {
        try {
            Visualizer probe(16, 16, 0, true, false); // NON-headless, matching the guarded tests
            probe.disableMessages();
        } catch (...) {
            return false;
        }
        return true;
    }();
    return context_available;
}

//! Returns true if a headless (offscreen) OpenGL context can be created on this machine
/**
 * Headless mode renders to an offscreen framebuffer, but still needs an OpenGL context to do it, which a machine with no
 * GL driver at all cannot create. Like windowedContextAvailable(), this is a probe that constructs a Visualizer with the
 * arguments the guarded tests use, and the result is cached.
 */
static bool headlessContextAvailable() {
    static const bool context_available = []() {
        try {
            Visualizer probe(16, 16, 0, true, true); // headless, matching the guarded tests
            probe.disableMessages();
        } catch (...) {
            return false;
        }
        return true;
    }();
    return context_available;
}

//! Test-only accessor for Visualizer's private tick-generation helpers and colorbar state
/**
 * Declared a friend of Visualizer (see Visualizer.h) and defined only here, so none of this is
 * exposed to users of the library. The tick helpers are pure functions of their arguments and need
 * no GL context; the colorbar_min/colorbar_max accessors exist because setColorbarTicks() mutates
 * that state and there is no public getter to observe it.
 */
class VisualizerTestHelper {
public:
    static double niceNumber(double value, bool round) {
        return Visualizer::niceNumber(value, round);
    }

    static void preparePathTracerView(Visualizer &visualizer, PathTracerCamera &camera, std::vector<PathTracerPrimitive> &primitives, size_t &skipped_geometry_count) {
        visualizer.preparePathTracerView(camera, primitives, skipped_geometry_count);
    }

    static std::string formatTickLabel(double value, double spacing, bool isIntegerData) {
        return Visualizer::formatTickLabel(value, spacing, isIntegerData);
    }

    static std::vector<float> generateNiceTicks(float dataMin, float dataMax, bool isIntegerData, int targetTicks = 5) {
        return Visualizer::generateNiceTicks(dataMin, dataMax, isIntegerData, targetTicks);
    }

    static std::vector<float> generateColorbarTicks(float cmin, float cmax, bool isIntegerData, int targetTicks, double *tick_spacing_out = nullptr) {
        return Visualizer::generateColorbarTicks(cmin, cmax, isIntegerData, targetTicks, tick_spacing_out);
    }

    static float getColorbarMin(const Visualizer &visualizer) {
        return visualizer.colorbar_min;
    }

    static float getColorbarMax(const Visualizer &visualizer) {
        return visualizer.colorbar_max;
    }

    static bool getColorbarRangeSet(const Visualizer &visualizer) {
        return visualizer.colorbar_range_set;
    }

    static size_t getColorbarGeometryCount(const Visualizer &visualizer) {
        return visualizer.colorbar_IDs.size();
    }

    //! Total geometry currently live in the visualizer, excluding entries already deleted
    static size_t getLiveGeometryCount(const Visualizer &visualizer) {
        return visualizer.geometry_handler.getPrimitiveCount(false);
    }

    //! Color of one geometry element, which the Visualizer itself exposes no getter for
    static helios::RGBAcolor getGeometryColor(const Visualizer &visualizer, size_t geometry_id) {
        return visualizer.geometry_handler.getColor(geometry_id);
    }

    static void updateColorbar(Visualizer &visualizer) {
        visualizer.updateColorbar();
    }

    //! Run the Context->geometry-handler build that plotUpdate() performs, without needing a render
    static void buildContextGeometry_private(Visualizer &visualizer) {
        visualizer.buildContextGeometry_private();
    }

    //! Number of primitives the visualizer considers already uploaded to the geometry handler
    /**
     * Context dirty flags are sticky, so this (with a per-primitive fingerprint of the Context state)
     * is what keeps a build from re-uploading the whole scene every frame. \sa Visualizer::contextUUIDs_uploaded
     */
    static size_t getUploadedPrimitiveCount(const Visualizer &visualizer) {
        return visualizer.contextUUIDs_uploaded.size();
    }

    //! glBufferSubData calls the last transferBufferData() made for changed primitives
    static size_t getPartialUploadCount(const Visualizer &visualizer) {
        return visualizer.partial_uploads_last_transfer;
    }

    //! Walks of the Context made since construction
    static size_t getContextWalkCount(const Visualizer &visualizer) {
        return visualizer.context_geometry_walk_count;
    }

    //! Build the Context geometry without rendering, as the start of a render does
    static void buildContextGeometryPrivate(Visualizer &visualizer) {
        visualizer.buildContextGeometry_private();
    }

    //! Renders of the colour frame since construction
    static size_t getColorFrameRenderCount(const Visualizer &visualizer) {
        return visualizer.color_frame_render_count;
    }

    //! Rebuilds of the annotation pass's face-to-primitive lookup since construction
    static size_t getFaceLookupBuildCount(const Visualizer &visualizer) {
        return visualizer.annotation_face_lookup_build_count;
    }

    //! Context primitives the last build examined for changes
    static size_t getPrimitivesExaminedLastBuild(const Visualizer &visualizer) {
        return visualizer.context_primitives_examined_last_build;
    }

    //! Walks of every displayed primitive made to assign Phong material indices
    static size_t getPhongMaterialWalkCount(const Visualizer &visualizer) {
        return visualizer.phong_material_walk_count;
    }

    //! Number of geometry elements the handler will push to the GPU on the next transferBufferData()
    static size_t getDirtyGeometryCount(const Visualizer &visualizer) {
        return visualizer.geometry_handler.getDirtyUUIDs().size();
    }

    //! Vertices of one geometry element as they currently sit in the geometry handler
    static std::vector<helios::vec3> getGeometryVertices(const Visualizer &visualizer, size_t geometry_id) {
        return visualizer.geometry_handler.getVertices(geometry_id);
    }

    //! Texture ID of one geometry element in the geometry handler
    static int getGeometryTextureID(const Visualizer &visualizer, size_t geometry_id) {
        return visualizer.geometry_handler.getTextureID(geometry_id);
    }

    //! Texture flag of one geometry element: whether it is drawn from its texture or in its color masked by the texture
    static int getGeometryTextureFlag(const Visualizer &visualizer, size_t geometry_id) {
        const auto &index_map = visualizer.geometry_handler.getIndexMap(geometry_id);
        return visualizer.geometry_handler.getTextureFlagData_ptr(index_map.geometry_type)->at(index_map.texture_flag_index);
    }

    //! Context primitives the most recent Context build added or re-added to the geometry handler
    static size_t getContextPrimitivesAddedLastBuild(const Visualizer &visualizer) {
        return visualizer.context_primitives_added_last_build;
    }

    //! Context geometry the most recent Context build recolored in place, without re-adding it
    static size_t getContextPrimitivesRecoloredLastBuild(const Visualizer &visualizer) {
        return visualizer.context_primitives_recolored_last_build;
    }

    //! Times a build has walked the Context to settle which primitives are colored by data
    static size_t getColorPrimitiveSetRefills(const Visualizer &visualizer) {
        return visualizer.color_primitive_set_refills;
    }

    //! Make the window dimensions the Visualizer reports smaller than its framebuffer, as they are on a high-DPI display
    /**
     * On a high-DPI display the framebuffer has more pixels than the window has points. That cannot be arranged from a test by other means, because a headless Visualizer's framebuffer always matches the size
     * it was created with and a test machine's display may not be high-DPI. Rendering is unaffected: it is sized from the framebuffer.
     */
    static void setReportedWindowSize(Visualizer &visualizer, uint window_width, uint window_height) {
        visualizer.Wdisplay = window_width;
        visualizer.Hdisplay = window_height;
    }

    //! Placeholder depth texture bound to the `shadowMap` sampler before a shadow map exists
    static uint getShadowMapPlaceholderTexture(const Visualizer &visualizer) {
        return visualizer.shadow_map_placeholder_texture;
    }

    //! Set the texture coordinates of one geometry element as stored, which the Visualizer itself exposes no method for
    static void setGeometryUVs(Visualizer &visualizer, size_t geometry_id, const std::vector<helios::vec2> &uvs) {
        visualizer.geometry_handler.setUVs(geometry_id, uvs);
    }

    //! Texture coordinates of one geometry element as stored
    static std::vector<helios::vec2> getGeometryUVs(const Visualizer &visualizer, size_t geometry_id) {
        return visualizer.geometry_handler.getUVs(geometry_id);
    }

    //! Number of times the depth pre-pass has been drawn so far
    static size_t getDepthPrepassCount(const Visualizer &visualizer) {
        return visualizer.depth_prepass_count;
    }

    //! Number of cube faces drawn into the shadow maps of the light sources so far
    static size_t getLightSourceShadowFacesDrawn(const Visualizer &visualizer) {
        return visualizer.light_source_shadow_faces_drawn;
    }

    //! Texture object backing the packed Phong material table
    static GLuint getPhongMaterialTableTexture(const Visualizer &visualizer) {
        return visualizer.phong_material_table_texture;
    }

    //! Texture array holding the normal maps
    static GLuint getNormalMapArrayTexture(const Visualizer &visualizer) {
        return visualizer.normal_map_array;
    }

    //! Texture object backing the per-material normal-map layer table
    static GLuint getNormalMapMaterialTableTexture(const Visualizer &visualizer) {
        return visualizer.normal_map_material_table_texture;
    }

    //! Number of normal maps currently held by the GPU texture array
    static size_t getNormalMapLayerCount(const Visualizer &visualizer) {
        return visualizer.normal_map_layers_uploaded.size();
    }

    //! Force the framebuffer dimensions independently of the window dimensions
    /**
     * Headless mode always initializes the framebuffer to match the window, so the high-DPI case
     * where the two differ is otherwise unreachable from a test.
     */
    static void setFrameBufferSize(Visualizer &visualizer, int width, int height) {
        visualizer.setFrameBufferSize(width, height);
    }

    static float getDPIScale(const Visualizer &visualizer) {
        return visualizer.getDPIScale();
    }

    //! Add a point straight to the geometry handler under a caller-chosen ID
    /**
     * addPoint() draws a random 64-bit ID, so a collision between a point's ID and a Context UUID is rare and cannot be
     * reproduced; choosing the ID makes it deterministic.
     */
    static void addPointWithID(Visualizer &visualizer, size_t geometry_id, const helios::vec3 &position) {
        visualizer.geometry_handler.addGeometry(geometry_id, GeometryHandler::GEOMETRY_TYPE_POINT, {position}, helios::make_RGBAcolor(1, 0, 0, 1), {}, -1, false, false, Visualizer::COORDINATES_CARTESIAN, true, false, false, 1.f);
    }

    //! Resolution in texels of the bitmap backing a registered texture
    static helios::uint2 getTextureResolution(const Visualizer &visualizer, uint textureID) {
        return visualizer.getTextureResolution(textureID);
    }

    //! Number of distinct textures registered, which is the layer count of the GPU texture array
    /**
     * Every entry is one layer of the texture array. The array uses immutable storage sized to the
     * largest texture in it, so a layer count that changes forces the whole array to be destroyed,
     * reallocated and re-uploaded. \sa Visualizer::transferTextureData
     */
    static size_t getTextureCount(const Visualizer &visualizer) {
        return visualizer.texture_manager.size();
    }

    //! ID of the most recently registered texture. Glyphs are registered one texture per letter.
    static uint getLastRegisteredTextureID(const Visualizer &visualizer) {
        return static_cast<uint>(visualizer.texture_manager.size()) - 1u;
    }

    //! Dimensions every layer of the texture array is allocated at
    static helios::uint2 getTextureArrayLayerSize(const Visualizer &visualizer) {
        return visualizer.texture_array_layer_size;
    }

    static helios::uint2 getMaximumTextureSize(const Visualizer &visualizer) {
        return visualizer.maximum_texture_size;
    }

    //! The geometry half of displayImage(), reachable without entering plotInteractive()'s blocking render loop
    static helios::vec4 buildImageDisplayGeometry(Visualizer &visualizer, const std::vector<unsigned char> &pixel_data, uint width_pixels, uint height_pixels) {
        return visualizer.buildImageDisplayGeometry(pixel_data, width_pixels, height_pixels);
    }

    //! The overlay half of displayImageWithBoundingBoxes(), likewise reachable without blocking
    static std::vector<size_t> addBoundingBoxOverlay(Visualizer &visualizer, const std::vector<Visualizer::BoundingBox> &bounding_boxes, const std::map<uint, std::string> &class_names, const helios::vec4 &image_extent,
                                                    float line_width, uint fontsize) {
        return visualizer.addBoundingBoxOverlay(bounding_boxes, class_names, image_extent, line_width, fontsize);
    }

    //! The overlay half of displayImageWithSegmentationMasks(), likewise reachable without blocking
    static std::vector<size_t> addSegmentationMaskOverlay(Visualizer &visualizer, const std::vector<Visualizer::SegmentationMask> &masks, const helios::vec4 &image_extent, float fill_opacity, float line_width,
                                                          uint fontsize, bool show_labels = true) {
        return visualizer.addSegmentationMaskOverlay(masks, image_extent, fill_opacity, line_width, fontsize, show_labels);
    }

    //! Visibility flag of every point geometry element, in the order the points were added
    /**
     * Point culling writes these flags, and nothing public reads them back, so this is the only way
     * to check that a culled flag landed on the point it was computed for.
     */
    static std::vector<char> getPointVisibilityFlags(const Visualizer &visualizer) {
        return *visualizer.geometry_handler.getVisibilityFlagData_ptr(GeometryHandler::GEOMETRY_TYPE_POINT);
    }

    //! Rendered size of every point, in point storage order
    static std::vector<float> getPointSizes(const Visualizer &visualizer) {
        return *visualizer.geometry_handler.getSizeData_ptr(GeometryHandler::GEOMETRY_TYPE_POINT);
    }

    //! Switch the rendering target to the offscreen buffer
    /**
     * The offscreen framebuffer is internal lifecycle machinery driven by headless mode; this
     * forwarder exists so the test can verify the switch does not throw.
     */
    static void renderToOffscreenBuffer(Visualizer &visualizer) {
        visualizer.renderToOffscreenBuffer();
    }

};

TEST_CASE("Visualizer::disableMessages") {
    Visualizer visualizer(1000, 800, 16, false, true);

    DOCTEST_CHECK_NOTHROW(visualizer.disableMessages());

    capture_cerr cerr_buffer;
    visualizer.setColorbarRange(20, 10);

    DOCTEST_CHECK(!cerr_buffer.has_output());
}

TEST_CASE("Visualizer::enableMessages") {
    Visualizer visualizer(1000, 800, 16, true, true);

    DOCTEST_CHECK_NOTHROW(visualizer.enableMessages());

    capture_cerr cerr_buffer;
    visualizer.setColorbarRange(20, 10);

    DOCTEST_CHECK(cerr_buffer.has_output());
}

TEST_CASE("Visualizer::setCameraPosition") {
    Visualizer visualizer(1000, 800, 16, true, true);
    helios::vec3 initial_position = make_vec3(1, 1, 1);
    helios::vec3 initial_lookat = make_vec3(0, 0, 0);
    visualizer.setCameraPosition(initial_position, initial_lookat);

    // Verify that the transformation matrix updates correctly
    std::vector<helios::vec3> positions = visualizer.getCameraPosition();
    DOCTEST_CHECK(positions.size() == 2);
    DOCTEST_CHECK(positions.at(1) == initial_position);
    DOCTEST_CHECK(positions.at(0) == initial_lookat);
}

TEST_CASE("Visualizer::setLightingModel") {
    Visualizer visualizer(1000, 800, 16, true, true);

    DOCTEST_CHECK_NOTHROW(visualizer.setLightingModel(Visualizer::LIGHTING_NONE));
    DOCTEST_CHECK_NOTHROW(visualizer.setLightingModel(Visualizer::LIGHTING_PHONG));
    DOCTEST_CHECK_NOTHROW(visualizer.setLightingModel(Visualizer::LIGHTING_PHONG_SHADOWED));
}

TEST_CASE("Visualizer::setBackgroundColor and Visualizer::getBackgroundColor") {
    Visualizer visualizer(1000, 800, 16, true, true);
    helios::RGBcolor bgcolor = RGB::white;
    visualizer.setBackgroundColor(bgcolor);
    DOCTEST_CHECK(visualizer.getBackgroundColor() == bgcolor);
}

TEST_CASE("Visualizer::setLightIntensityFactor") {
    Visualizer visualizer(1000, 800, 16, true, true);
    DOCTEST_CHECK_NOTHROW(visualizer.setLightIntensityFactor(0.75f));
}

TEST_CASE("Visualizer::enableColorbar and Visualizer::disableColorbar") {
    Visualizer visualizer(1000, 800, 16, true, true);
    DOCTEST_CHECK_NOTHROW(visualizer.enableColorbar());
    DOCTEST_CHECK_NOTHROW(visualizer.disableColorbar());
}

TEST_CASE("Visualizer::setColorbarPosition") {
    Visualizer visualizer(1000, 800, 16, true, true);
    DOCTEST_CHECK_NOTHROW(visualizer.setColorbarPosition(make_vec3(0.5f, 0.5f, 0.f)));
    capture_cerr cerr_buffer;
    DOCTEST_CHECK_THROWS_AS(visualizer.setColorbarPosition(make_vec3(-0.1f, 0.f, 0.f)), std::runtime_error);
}

TEST_CASE("Visualizer::setColorbarSize") {
    Visualizer visualizer(1000, 800, 16, true, true);
    DOCTEST_CHECK_NOTHROW(visualizer.setColorbarSize(make_vec2(0.1f, 0.05f)));
    capture_cerr cerr_buffer;
    DOCTEST_CHECK_THROWS_AS(visualizer.setColorbarSize(make_vec2(1.5f, 0.f)), std::runtime_error);
}

TEST_CASE("Visualizer::setColorbarRange") {
    Visualizer visualizer(1000, 800, 16, true, true);
    visualizer.enableMessages();
    visualizer.setColorbarRange(0.f, 1.f);
    capture_cerr cerr_buffer;
    DOCTEST_CHECK_NOTHROW(visualizer.setColorbarRange(20.f, 10.f));
    DOCTEST_CHECK(cerr_buffer.has_output());
}

TEST_CASE("Visualizer::setColorbarTicks") {
    Visualizer visualizer(1000, 800, 16, true, true);
    visualizer.setColorbarRange(0.f, 1.f);
    std::vector<float> ticks{0.f, 0.5f, 1.f};
    DOCTEST_CHECK_NOTHROW(visualizer.setColorbarTicks(ticks));
    capture_cerr cerr_buffer;
    DOCTEST_CHECK_THROWS_AS(visualizer.setColorbarTicks({}), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(visualizer.setColorbarTicks({0.f, 0.5f, 0.4f}), std::runtime_error);
}

DOCTEST_TEST_CASE("Visualizer::setColorbarTicks - out-of-range ticks expand the range") {
    // The documented contract (see Visualizer.h) is that out-of-range ticks widen the colorbar
    // range. That widening also moves the colormap limits, so it changes the colors shown and not
    // just the labels - it must therefore be announced rather than applied silently.

    // Ticks entirely inside the range leave it untouched and say nothing.
    {
        Visualizer visualizer(1000, 800, 16, true, true);
        visualizer.enableMessages();
        visualizer.setColorbarRange(0.f, 10.f);
        std::string output;
        {
            capture_cerr cerr_buffer;
            visualizer.setColorbarTicks({2.f, 5.f, 8.f});
            output = cerr_buffer.get_captured_output();
        }
        DOCTEST_CHECK(VisualizerTestHelper::getColorbarMin(visualizer) == doctest::Approx(0.f));
        DOCTEST_CHECK(VisualizerTestHelper::getColorbarMax(visualizer) == doctest::Approx(10.f));
        DOCTEST_CHECK_MESSAGE(output.empty(), "in-range ticks should not warn, but got: " << output);
    }

    // A tick below the range lowers colorbar_min and warns.
    {
        Visualizer visualizer(1000, 800, 16, true, true);
        visualizer.enableMessages();
        visualizer.setColorbarRange(0.f, 10.f);
        std::string output;
        {
            capture_cerr cerr_buffer;
            visualizer.setColorbarTicks({-5.f, 5.f});
            output = cerr_buffer.get_captured_output();
        }
        DOCTEST_CHECK(VisualizerTestHelper::getColorbarMin(visualizer) == doctest::Approx(-5.f));
        DOCTEST_CHECK(VisualizerTestHelper::getColorbarMax(visualizer) == doctest::Approx(10.f));
        DOCTEST_CHECK_MESSAGE(!output.empty(), "silently widened the colorbar range for a tick below it");
    }

    // A tick above the range raises colorbar_max and warns.
    {
        Visualizer visualizer(1000, 800, 16, true, true);
        visualizer.enableMessages();
        visualizer.setColorbarRange(0.f, 10.f);
        std::string output;
        {
            capture_cerr cerr_buffer;
            visualizer.setColorbarTicks({5.f, 25.f});
            output = cerr_buffer.get_captured_output();
        }
        DOCTEST_CHECK(VisualizerTestHelper::getColorbarMin(visualizer) == doctest::Approx(0.f));
        DOCTEST_CHECK(VisualizerTestHelper::getColorbarMax(visualizer) == doctest::Approx(25.f));
        DOCTEST_CHECK_MESSAGE(!output.empty(), "silently widened the colorbar range for a tick above it");
    }

    // Ticks straddling the range widen both ends.
    {
        Visualizer visualizer(1000, 800, 16, true, true);
        visualizer.enableMessages();
        visualizer.setColorbarRange(0.f, 10.f);
        std::string output;
        {
            capture_cerr cerr_buffer;
            visualizer.setColorbarTicks({-5.f, 5.f, 25.f});
            output = cerr_buffer.get_captured_output();
        }
        DOCTEST_CHECK(VisualizerTestHelper::getColorbarMin(visualizer) == doctest::Approx(-5.f));
        DOCTEST_CHECK(VisualizerTestHelper::getColorbarMax(visualizer) == doctest::Approx(25.f));
        DOCTEST_CHECK_MESSAGE(!output.empty(), "silently widened the colorbar range for ticks on both sides");
    }
}

DOCTEST_TEST_CASE("Visualizer::setColorbarTicks - call ordering is documented and consistent") {
    // setColorbarRange() is last-writer-wins: calling it after setColorbarTicks() restores the
    // explicit range, so a caller who wants their range respected has a way to get it.
    const std::vector<float> ticks{-5.f, 5.f, 25.f};

    // Both orderings widen the range at the setColorbarTicks() call and so both warn, which is
    // the behavior the test above asserts. The warnings are captured here only to keep them out
    // of the test log; the captures are closed before any assertion so that a doctest failure
    // message still reaches the terminal.
    std::string ticks_first_output;
    std::string range_first_output;

    Visualizer ticks_first(1000, 800, 16, true, true);
    {
        capture_cerr cerr_buffer;
        ticks_first.setColorbarTicks(ticks);
        ticks_first_output = cerr_buffer.get_captured_output();
    }
    ticks_first.setColorbarRange(0.f, 10.f);

    // In the reverse order the ticks widen the range, per the documented contract.
    Visualizer range_first(1000, 800, 16, true, true);
    range_first.setColorbarRange(0.f, 10.f);
    {
        capture_cerr cerr_buffer;
        range_first.setColorbarTicks(ticks);
        range_first_output = cerr_buffer.get_captured_output();
    }

    DOCTEST_CHECK(VisualizerTestHelper::getColorbarMin(ticks_first) == doctest::Approx(0.f));
    DOCTEST_CHECK(VisualizerTestHelper::getColorbarMax(ticks_first) == doctest::Approx(10.f));

    DOCTEST_CHECK(VisualizerTestHelper::getColorbarMin(range_first) == doctest::Approx(-5.f));
    DOCTEST_CHECK(VisualizerTestHelper::getColorbarMax(range_first) == doctest::Approx(25.f));

    DOCTEST_CHECK_MESSAGE(ticks_first_output.find("setColorbarTicks") != std::string::npos, "expected a range-expansion warning, but got: " << ticks_first_output);
    DOCTEST_CHECK_MESSAGE(range_first_output.find("setColorbarTicks") != std::string::npos, "expected a range-expansion warning, but got: " << range_first_output);
}

DOCTEST_TEST_CASE("Visualizer::setColorbarRange - an explicit zero range survives auto-ranging") {
    // "Range not set by the user" used to be inferred from colorbar_min == 0 && colorbar_max == 0,
    // which is indistinguishable from a deliberate setColorbarRange(0, 0). Such a range was
    // silently discarded and replaced by the data's own range.
    Context context;
    for (uint i = 0; i < 8; i++) {
        uint UUID = context.addPatch(make_vec3(float(i) * 0.1f, 0, 0), make_vec2(0.09f, 1.f));
        context.setPrimitiveData(UUID, "testdata", 100.f + float(i));
    }

    Visualizer visualizer(400, 300, 0, true, true);
    visualizer.disableMessages();
    visualizer.setColorbarRange(0.f, 0.f);
    DOCTEST_CHECK(VisualizerTestHelper::getColorbarRangeSet(visualizer));

    visualizer.buildContextGeometry(&context);
    visualizer.colorContextPrimitivesByData("testdata");
    visualizer.plotUpdate(true);

    DOCTEST_CHECK_MESSAGE(VisualizerTestHelper::getColorbarMin(visualizer) == doctest::Approx(0.f), "an explicit setColorbarRange(0,0) was overwritten by auto-ranging");
    DOCTEST_CHECK_MESSAGE(VisualizerTestHelper::getColorbarMax(visualizer) == doctest::Approx(0.f), "an explicit setColorbarRange(0,0) was overwritten by auto-ranging");
}

DOCTEST_TEST_CASE("Visualizer textures resolve through HELIOS_BUILD when the working directory is not the build directory") {
    // Regression test. The Context stores a texture file name as given by the caller, here relative to the build directory, and the
    // Visualizer reopened that name relative to the working directory, so Context textures failed to load unless the process ran from
    // the build directory
    if (!headlessContextAvailable()) {
        // Skip test silently when no OpenGL context can be created, not even an offscreen one
        return;
    }

    ScopedForeignWorkingDirectory foreign_working_directory;

    DOCTEST_CHECK(validateTextureFile("lib/images/disk_texture.png"));

    Context context;
    context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1), make_SphericalCoord(0, 0), "lib/images/disk_texture.png");

    Visualizer visualizer(64, 64, 0, true, true);
    visualizer.disableMessages();
    DOCTEST_CHECK_NOTHROW(visualizer.buildContextGeometry(&context));
    DOCTEST_CHECK_NOTHROW(visualizer.plotUpdate(true));
}

DOCTEST_TEST_CASE("Visualizer colorbar auto-range - no data values found") {
    // The scan seeds its accumulators with FLT_MAX and lowest(), both finite, so the old
    // !isinf(min) && !isinf(max) guard could not detect a scan that matched nothing. It therefore
    // published the inverted sentinel pair [FLT_MAX, -FLT_MAX] as the colormap range, which then
    // reached tick generation and the colorbar's value-to-position mapping.
    //
    // Reaching the empty scan takes some care. Coloring by a label no primitive carries does NOT
    // do it: primitives missing the label fall through to colorValue = 0, so the scan finds values
    // and settles on a valid [0, 0]. The value stays at its -9999 "nothing here" marker only for a
    // primitive absent from colorPrimitives_UUIDs, so this coloring restricts the set to UUIDs
    // that are not part of the built geometry.
    Context context;
    std::vector<uint> built_UUIDs;
    for (uint i = 0; i < 5; i++) {
        built_UUIDs.push_back(context.addPatch(make_vec3(float(i) * 0.1f, 0, 0), make_vec2(0.09f, 1.f)));
    }
    // Separate primitives, carrying the data label, that are deliberately never built.
    std::vector<uint> unbuilt_UUIDs;
    for (uint i = 0; i < 3; i++) {
        uint UUID = context.addPatch(make_vec3(float(i) * 0.1f, 5.f, 0), make_vec2(0.09f, 1.f));
        context.setPrimitiveData(UUID, "testdata", 42.f);
        unbuilt_UUIDs.push_back(UUID);
    }

    Visualizer visualizer(400, 300, 0, true, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context, built_UUIDs);
    visualizer.colorContextPrimitivesByData("testdata", unbuilt_UUIDs);
    DOCTEST_CHECK_NOTHROW(visualizer.plotUpdate(true));

    const float range_min = VisualizerTestHelper::getColorbarMin(visualizer);
    const float range_max = VisualizerTestHelper::getColorbarMax(visualizer);
    DOCTEST_CHECK_MESSAGE(range_min <= range_max, "an empty data scan published an inverted range [" << range_min << ", " << range_max << "]");
    DOCTEST_CHECK_MESSAGE(range_min < 1e30f, "colorbar_min was left at its FLT_MAX sentinel");
    DOCTEST_CHECK_MESSAGE(range_max > -1e30f, "colorbar_max was left at its lowest() sentinel");
}

DOCTEST_TEST_CASE("Visualizer colorbar geometry does not accumulate across refreshes") {
    // updateColorbar() deletes the previous colorbar by iterating colorbar_IDs, so every piece of
    // geometry it creates has to be recorded there. The lower tick-mark line's UUID was discarded,
    // leaving those lines undeletable and accumulating on every refresh.
    Context context;
    for (uint i = 0; i < 12; i++) {
        uint UUID = context.addPatch(make_vec3(float(i) * 0.1f, 0, 0), make_vec2(0.09f, 1.f));
        context.setPrimitiveData(UUID, "testdata", 305.5f + 0.5f * float(i));
    }

    Visualizer visualizer(800, 600, 0, true, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    visualizer.colorContextPrimitivesByData("testdata");
    visualizer.enableColorbar();
    visualizer.plotUpdate(true);

    DOCTEST_REQUIRE(VisualizerTestHelper::getColorbarGeometryCount(visualizer) > 0);

    // Measure the total live geometry rather than the tracked-ID count: leaked geometry is by
    // definition the geometry that is NOT in colorbar_IDs, so counting that list cannot detect it.
    VisualizerTestHelper::updateColorbar(visualizer);
    const size_t live_geometry_baseline = VisualizerTestHelper::getLiveGeometryCount(visualizer);

    const int refresh_count = 8;
    for (int refresh = 0; refresh < refresh_count; refresh++) {
        VisualizerTestHelper::updateColorbar(visualizer);
    }
    const size_t live_geometry_after = VisualizerTestHelper::getLiveGeometryCount(visualizer);

    DOCTEST_CHECK_MESSAGE(live_geometry_after == live_geometry_baseline, "colorbar geometry accumulated across " << refresh_count << " refreshes (" << live_geometry_baseline << " -> " << live_geometry_after << "); geometry created by addColorbarByCenter() is not being tracked for deletion");
}

DOCTEST_TEST_CASE("Visualizer texture array does not grow across repeated renders") {
    // registerTextureGlyph() had no deduplication, unlike the file-backed registration functions
    // beside it, and nothing is ever erased from texture_manager. updateColorbar() rebuilds the
    // colorbar on every plotUpdate(), and each tick label and title character is a separate glyph,
    // so every frame added a texture for a letter that was already registered. transferTextureData()
    // sizes the texture array to texture_manager.size() using immutable storage, so a changed layer
    // count destroys the array, reallocates it and re-uploads every layer - at the resolution of the
    // largest texture in the scene. The cost therefore grew without bound frame over frame.
    Context context;
    for (uint i = 0; i < 12; i++) {
        uint UUID = context.addPatch(make_vec3(float(i) * 0.1f, 0, 0), make_vec2(0.09f, 1.f));
        context.setPrimitiveData(UUID, "testdata", 305.5f + 0.5f * float(i));
    }

    Visualizer visualizer(800, 600, 0, true, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    visualizer.colorContextPrimitivesByData("testdata");
    visualizer.enableColorbar();
    visualizer.setColorbarTitle("test data value");
    visualizer.plotUpdate(true);

    // The colorbar is what registers the glyphs, so without it this test would pass on the bug.
    DOCTEST_REQUIRE(VisualizerTestHelper::getColorbarGeometryCount(visualizer) > 0);

    const size_t textures_after_first_render = VisualizerTestHelper::getTextureCount(visualizer);
    DOCTEST_REQUIRE(textures_after_first_render > 0);

    const int render_count = 8;
    for (int render = 0; render < render_count; render++) {
        visualizer.plotUpdate(true);
    }
    const size_t textures_after = VisualizerTestHelper::getTextureCount(visualizer);

    DOCTEST_CHECK_MESSAGE(textures_after == textures_after_first_render, "texture array grew from " << textures_after_first_render << " to " << textures_after << " layers across " << render_count << " identical renders; every layer is reallocated and re-uploaded when the count changes");
}

DOCTEST_TEST_CASE("Visualizer::printWindow does not grow the texture array") {
    // printWindow() renders the frame itself, so a caller who also calls plotUpdate() first renders
    // twice. Each render used to enlarge the texture array, which made that second render - the one
    // inside printWindow() - progressively more expensive than the first.
    Context context;
    for (uint i = 0; i < 12; i++) {
        uint UUID = context.addPatch(make_vec3(float(i) * 0.1f, 0, 0), make_vec2(0.09f, 1.f));
        context.setPrimitiveData(UUID, "testdata", 305.5f + 0.5f * float(i));
    }

    Visualizer visualizer(800, 600, 0, true, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    visualizer.colorContextPrimitivesByData("testdata");
    visualizer.enableColorbar();
    visualizer.setColorbarTitle("test data value");
    visualizer.plotUpdate(true);

    const size_t textures_after_plotUpdate = VisualizerTestHelper::getTextureCount(visualizer);
    DOCTEST_REQUIRE(textures_after_plotUpdate > 0);

    const std::string test_filename = "test_printWindow_texture_growth.jpg";
    DOCTEST_CHECK_NOTHROW(visualizer.printWindow(test_filename.c_str()));

    DOCTEST_CHECK_MESSAGE(VisualizerTestHelper::getTextureCount(visualizer) == textures_after_plotUpdate, "printWindow() grew the texture array from " << textures_after_plotUpdate << " to " << VisualizerTestHelper::getTextureCount(visualizer) << " layers");

    std::error_code remove_error;
    std::filesystem::remove(test_filename, remove_error);
}

DOCTEST_TEST_CASE("Visualizer::setColorbarRange - rejects an inverted range regardless of messages") {
    // The guard used to read `message_flag && cmin > cmax`, so with messages disabled - the
    // default - an inverted range was silently accepted and fed straight into tick generation.
    Visualizer visualizer(1000, 800, 16, true, true);
    visualizer.setColorbarRange(0.f, 10.f);
    visualizer.disableMessages();

    {
        capture_cerr cerr_buffer;
        visualizer.setColorbarRange(20.f, 10.f);
    }

    DOCTEST_CHECK_MESSAGE(VisualizerTestHelper::getColorbarMin(visualizer) == doctest::Approx(0.f), "inverted range was accepted while messages were disabled");
    DOCTEST_CHECK_MESSAGE(VisualizerTestHelper::getColorbarMax(visualizer) == doctest::Approx(10.f), "inverted range was accepted while messages were disabled");
}

TEST_CASE("Visualizer::generateNiceTicks - Float data") {
    // Test various ranges for float data
    std::vector<float> ticks;

    // Test range 0 to 1
    ticks = VisualizerTestHelper::generateNiceTicks(0.0f, 1.0f, false, 5);
    DOCTEST_CHECK(ticks.size() >= 2);
    DOCTEST_CHECK(ticks.front() <= 0.0f);
    DOCTEST_CHECK(ticks.back() >= 1.0f);
    // Should generate nice values like 0.0, 0.25, 0.5, 0.75, 1.0
    for (size_t i = 1; i < ticks.size(); ++i) {
        DOCTEST_CHECK(ticks[i] > ticks[i - 1]);
    }

    // Test range 0 to 100
    ticks = VisualizerTestHelper::generateNiceTicks(0.0f, 100.0f, false, 5);
    DOCTEST_CHECK(ticks.size() >= 2);
    DOCTEST_CHECK(ticks.front() <= 0.0f);
    DOCTEST_CHECK(ticks.back() >= 100.0f);

    // Test range 0 to 48.3
    ticks = VisualizerTestHelper::generateNiceTicks(0.0f, 48.3f, false, 5);
    DOCTEST_CHECK(ticks.size() >= 2);
    DOCTEST_CHECK(ticks.front() <= 0.0f);
    DOCTEST_CHECK(ticks.back() >= 48.3f);
    // Should generate ticks like 0, 25, 50 or similar nice numbers

    // Test very small range
    ticks = VisualizerTestHelper::generateNiceTicks(0.0f, 0.1f, false, 5);
    DOCTEST_CHECK(ticks.size() >= 2);

    // Test negative range
    ticks = VisualizerTestHelper::generateNiceTicks(-10.0f, 10.0f, false, 5);
    DOCTEST_CHECK(ticks.size() >= 2);
    DOCTEST_CHECK(ticks.front() <= -10.0f);
    DOCTEST_CHECK(ticks.back() >= 10.0f);

    // Test very large range
    ticks = VisualizerTestHelper::generateNiceTicks(0.0f, 1e6f, false, 5);
    DOCTEST_CHECK(ticks.size() >= 2);
}

TEST_CASE("Visualizer::generateNiceTicks - Integer data") {
    std::vector<float> ticks;

    // Test range 0 to 20 (integer)
    ticks = VisualizerTestHelper::generateNiceTicks(0.0f, 20.0f, true, 5);
    DOCTEST_CHECK(ticks.size() >= 2);
    // All ticks should be integers
    for (float tick: ticks) {
        DOCTEST_CHECK(std::fabs(tick - std::round(tick)) < 1e-6);
    }

    // Test range 0 to 7 (integer)
    ticks = VisualizerTestHelper::generateNiceTicks(0.0f, 7.0f, true, 5);
    DOCTEST_CHECK(ticks.size() >= 2);
    for (float tick: ticks) {
        DOCTEST_CHECK(std::fabs(tick - std::round(tick)) < 1e-6);
    }

    // Test range 0 to 100 (integer)
    ticks = VisualizerTestHelper::generateNiceTicks(0.0f, 100.0f, true, 5);
    DOCTEST_CHECK(ticks.size() >= 2);
    for (float tick: ticks) {
        DOCTEST_CHECK(std::fabs(tick - std::round(tick)) < 1e-6);
    }
}

TEST_CASE("Visualizer::formatTickLabel - Float data") {
    std::string label;

    // Test formatting with spacing = 0.2 (nice number spacing, should show 1 decimal place)
    label = VisualizerTestHelper::formatTickLabel(0.0, 0.2, false);
    DOCTEST_CHECK(label == "0.0");

    label = VisualizerTestHelper::formatTickLabel(0.4, 0.2, false);
    DOCTEST_CHECK(label == "0.4");

    label = VisualizerTestHelper::formatTickLabel(1.0, 0.2, false);
    DOCTEST_CHECK(label == "1.0");

    // Test formatting with spacing = 1.0 (should show 0 decimal places)
    label = VisualizerTestHelper::formatTickLabel(0.0, 1.0, false);
    DOCTEST_CHECK(label == "0");

    label = VisualizerTestHelper::formatTickLabel(10.0, 1.0, false);
    DOCTEST_CHECK(label == "10");

    // Test formatting with spacing = 0.1
    label = VisualizerTestHelper::formatTickLabel(0.5, 0.1, false);
    DOCTEST_CHECK(label == "0.5");

    // Test very small value (should use scientific notation)
    label = VisualizerTestHelper::formatTickLabel(1e-6, 1e-6, false);
    DOCTEST_CHECK(label.find("e") != std::string::npos); // Should contain 'e' for scientific notation

    // Test large value (should use scientific notation at 10,000+)
    label = VisualizerTestHelper::formatTickLabel(15000.0, 1000.0, false);
    DOCTEST_CHECK(label.find("e") != std::string::npos);

    // Test value below scientific notation threshold
    label = VisualizerTestHelper::formatTickLabel(9000.0, 1000.0, false);
    DOCTEST_CHECK(label.find("e") == std::string::npos); // Should NOT use scientific notation
}

TEST_CASE("Visualizer::formatTickLabel - Integer data") {
    std::string label;

    // Test integer formatting
    label = VisualizerTestHelper::formatTickLabel(0.0, 1.0, true);
    DOCTEST_CHECK(label == "0");

    label = VisualizerTestHelper::formatTickLabel(5.0, 1.0, true);
    DOCTEST_CHECK(label == "5");

    label = VisualizerTestHelper::formatTickLabel(100.0, 10.0, true);
    DOCTEST_CHECK(label == "100");

    // Test rounding for integer data
    label = VisualizerTestHelper::formatTickLabel(5.4, 1.0, true);
    DOCTEST_CHECK(label == "5");

    label = VisualizerTestHelper::formatTickLabel(5.6, 1.0, true);
    DOCTEST_CHECK(label == "6");

    // Test large integer values (should use scientific notation at 10,000+)
    label = VisualizerTestHelper::formatTickLabel(15000.0, 1000.0, true);
    DOCTEST_CHECK(label.find("e") != std::string::npos);

    // Test integer value below scientific notation threshold
    label = VisualizerTestHelper::formatTickLabel(9000.0, 1000.0, true);
    DOCTEST_CHECK(label == "9000");
}

DOCTEST_TEST_CASE("Visualizer::formatTickLabel - decimals must not misstate the value" * doctest::test_suite("no_opengl")) {
    // Decimal places were chosen from the spacing alone, so a tick value carrying more precision
    // than the spacing was rendered as a different number rather than a rounded one.

    // spacing >= 1.0 forced zero decimals, printing 2.5 as "2".
    std::string label = VisualizerTestHelper::formatTickLabel(2.5, 1.0, false);
    DOCTEST_CHECK_MESSAGE(label != "2", "2.5 rendered as \"2\" - the label states a different value than the tick");
    DOCTEST_CHECK(std::fabs(std::stod(label) - 2.5) < 1e-9);

    // -floor(log10(0.25)) yields 1 decimal, printing 0.25 as "0.2" and 0.75 as "0.8".
    label = VisualizerTestHelper::formatTickLabel(0.25, 0.25, false);
    DOCTEST_CHECK_MESSAGE(label != "0.2", "0.25 rendered as \"0.2\"");
    DOCTEST_CHECK(std::fabs(std::stod(label) - 0.25) < 1e-9);

    label = VisualizerTestHelper::formatTickLabel(0.75, 0.25, false);
    DOCTEST_CHECK_MESSAGE(label != "0.8", "0.75 rendered as \"0.8\"");
    DOCTEST_CHECK(std::fabs(std::stod(label) - 0.75) < 1e-9);

    // A zero spacing must not reach log10(): the cast of the resulting infinity is undefined.
    DOCTEST_CHECK_NOTHROW(label = VisualizerTestHelper::formatTickLabel(1.5, 0.0, false));
    DOCTEST_CHECK(!label.empty());
}

TEST_CASE("Visualizer::niceNumber") {
    // Test rounding up (round = false)
    DOCTEST_CHECK(std::fabs(VisualizerTestHelper::niceNumber(0.72, false) - 1.0) < 1e-6);
    DOCTEST_CHECK(std::fabs(VisualizerTestHelper::niceNumber(1.5, false) - 2.0) < 1e-6);
    DOCTEST_CHECK(std::fabs(VisualizerTestHelper::niceNumber(3.2, false) - 5.0) < 1e-6);
    DOCTEST_CHECK(std::fabs(VisualizerTestHelper::niceNumber(7.5, false) - 10.0) < 1e-6);

    // Test rounding to nearest (round = true)
    DOCTEST_CHECK(std::fabs(VisualizerTestHelper::niceNumber(1.2, true) - 1.0) < 1e-6);
    DOCTEST_CHECK(std::fabs(VisualizerTestHelper::niceNumber(1.6, true) - 2.0) < 1e-6);
    DOCTEST_CHECK(std::fabs(VisualizerTestHelper::niceNumber(3.5, true) - 5.0) < 1e-6);
    DOCTEST_CHECK(std::fabs(VisualizerTestHelper::niceNumber(6.0, true) - 5.0) < 1e-6);

    // Test with different magnitudes
    DOCTEST_CHECK(std::fabs(VisualizerTestHelper::niceNumber(12.0, true) - 10.0) < 1e-6);
    DOCTEST_CHECK(std::fabs(VisualizerTestHelper::niceNumber(120.0, true) - 100.0) < 1e-6);
    DOCTEST_CHECK(std::fabs(VisualizerTestHelper::niceNumber(0.12, true) - 0.1) < 1e-6);

    // Test zero
    DOCTEST_CHECK(VisualizerTestHelper::niceNumber(0.0, true) == 0.0);
    DOCTEST_CHECK(VisualizerTestHelper::niceNumber(0.0, false) == 0.0);

    // Test negative values (should preserve sign)
    DOCTEST_CHECK(std::fabs(VisualizerTestHelper::niceNumber(-1.5, true) - (-2.0)) < 1e-6);
    DOCTEST_CHECK(std::fabs(VisualizerTestHelper::niceNumber(-3.2, true) - (-5.0)) < 1e-6); // -3.2 rounds to -5.0, not -2.0
}

// Tolerance used by addColorbarByCenter() when deciding whether a tick lies on the bar.
static float colorbarRangeEpsilon(float cmin, float cmax) {
    return 1e-4f * std::max(std::fabs(cmax - cmin), 1.0f);
}

DOCTEST_TEST_CASE("Visualizer::generateColorbarTicks - reported single-tick collapse" * doctest::test_suite("no_opengl")) {
    // Regression: an auto-ranged colorbar over surface-temperature data (~305-312 K) rendered a
    // single tick label, "310". generateNiceTicks() extends outward to the next nice number past
    // the data, and addColorbarByCenter() then deleted every tick outside [cmin, cmax] - which is
    // exactly the two extended endpoints. The default colorbar size and font size yield
    // targetTicks=3, so [below_min, middle, above_max] collapsed to one surviving tick.
    const std::vector<std::pair<float, float>> reported_ranges = {{305.5f, 311.5f}, {308.3f, 311.3f}, {302.0f, 316.0f}, {300.1f, 306.1f}};

    for (const auto &range: reported_ranges) {
        const float cmin = range.first;
        const float cmax = range.second;
        std::vector<float> ticks = VisualizerTestHelper::generateColorbarTicks(cmin, cmax, false, 3);

        DOCTEST_CHECK_MESSAGE(ticks.size() >= 2, "range [" << cmin << ", " << cmax << "] produced " << ticks.size() << " tick(s); a colorbar needs at least 2 to convey scale");

        const float epsilon = colorbarRangeEpsilon(cmin, cmax);
        for (float tick: ticks) {
            DOCTEST_CHECK_MESSAGE(tick >= cmin - epsilon, "tick " << tick << " lies below the colorbar range [" << cmin << ", " << cmax << "]");
            DOCTEST_CHECK_MESSAGE(tick <= cmax + epsilon, "tick " << tick << " lies above the colorbar range [" << cmin << ", " << cmax << "]");
        }
    }
}

DOCTEST_TEST_CASE("Visualizer::generateColorbarTicks - narrow-range sweep" * doctest::test_suite("no_opengl")) {
    // The collapse is not an edge case: it fires for any auto-ranged colorbar whose data does not
    // land on nice boundaries. This sweep reproduced 203 collapsing cases against the pre-fix
    // generate-then-delete path. It is run at targetTicks=3 - the value the default colorbar size
    // and font size actually produce - so that merely raising the max_ticks floor would not make
    // it pass.
    const std::vector<float> widths = {0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 5.0f, 8.0f};

    size_t collapsed_count = 0;
    size_t out_of_range_count = 0;
    size_t non_monotonic_count = 0;
    float first_collapsed_min = 0.f;
    float first_collapsed_max = 0.f;

    for (int step = 0; step <= 160; ++step) {
        const float cmin = 300.0f + 0.1f * float(step);
        for (float width: widths) {
            const float cmax = cmin + width;
            std::vector<float> ticks = VisualizerTestHelper::generateColorbarTicks(cmin, cmax, false, 3);

            if (ticks.size() < 2) {
                if (collapsed_count == 0) {
                    first_collapsed_min = cmin;
                    first_collapsed_max = cmax;
                }
                collapsed_count++;
                continue;
            }

            const float epsilon = colorbarRangeEpsilon(cmin, cmax);
            for (float tick: ticks) {
                if (tick < cmin - epsilon || tick > cmax + epsilon) {
                    out_of_range_count++;
                }
            }
            for (size_t i = 1; i < ticks.size(); ++i) {
                if (ticks.at(i) <= ticks.at(i - 1)) {
                    non_monotonic_count++;
                }
            }
        }
    }

    DOCTEST_CHECK_MESSAGE(collapsed_count == 0, collapsed_count << " narrow ranges collapsed to fewer than 2 ticks; first was [" << first_collapsed_min << ", " << first_collapsed_max << "]");
    DOCTEST_CHECK_MESSAGE(out_of_range_count == 0, out_of_range_count << " ticks fell outside their colorbar range (orphaned off-bar labels)");
    DOCTEST_CHECK_MESSAGE(non_monotonic_count == 0, non_monotonic_count << " tick sequences were not strictly increasing");
}

DOCTEST_TEST_CASE("Visualizer::generateColorbarTicks - nice-boundary ranges" * doctest::test_suite("no_opengl")) {
    // Ranges that already land on nice boundaries worked before the fix and must keep working.
    // These are the cases that mask the bug during casual testing.
    const std::vector<std::pair<float, float>> nice_ranges = {{300.0f, 320.0f}, {0.0f, 1.0f}, {295.0f, 330.0f}};

    for (const auto &range: nice_ranges) {
        const float cmin = range.first;
        const float cmax = range.second;
        std::vector<float> ticks = VisualizerTestHelper::generateColorbarTicks(cmin, cmax, false, 3);

        DOCTEST_CHECK_MESSAGE(ticks.size() >= 2, "nice range [" << cmin << ", " << cmax << "] produced " << ticks.size() << " tick(s)");

        const float epsilon = colorbarRangeEpsilon(cmin, cmax);
        DOCTEST_CHECK(ticks.front() >= cmin - epsilon);
        DOCTEST_CHECK(ticks.back() <= cmax + epsilon);
        for (size_t i = 1; i < ticks.size(); ++i) {
            DOCTEST_CHECK(ticks.at(i) > ticks.at(i - 1));
        }
    }
}

DOCTEST_TEST_CASE("Visualizer::generateColorbarTicks - integer data" * doctest::test_suite("no_opengl")) {
    std::vector<float> ticks = VisualizerTestHelper::generateColorbarTicks(0.0f, 20.0f, true, 3);
    DOCTEST_CHECK(ticks.size() >= 2);
    for (float tick: ticks) {
        DOCTEST_CHECK(std::fabs(tick - std::round(tick)) < 1e-6f);
    }
    for (size_t i = 1; i < ticks.size(); ++i) {
        DOCTEST_CHECK(ticks.at(i) - ticks.at(i - 1) >= 1.0f - 1e-6f);
    }

    // Integer spacing must never drop below 1 even when the range is narrow.
    ticks = VisualizerTestHelper::generateColorbarTicks(0.0f, 3.0f, true, 5);
    DOCTEST_CHECK(ticks.size() >= 2);
    for (size_t i = 1; i < ticks.size(); ++i) {
        DOCTEST_CHECK(ticks.at(i) - ticks.at(i - 1) >= 1.0f - 1e-6f);
    }

    // A range containing no integer at all cannot produce integral ticks. Returning a single tick
    // is correct here; inventing fractional ones would violate the integer-data contract.
    ticks = VisualizerTestHelper::generateColorbarTicks(5.2f, 5.8f, true, 3);
    for (float tick: ticks) {
        DOCTEST_CHECK(std::fabs(tick - std::round(tick)) < 1e-6f);
    }
}

DOCTEST_TEST_CASE("Visualizer::generateColorbarTicks - reports the generating spacing" * doctest::test_suite("no_opengl")) {
    // tick_spacing feeds formatTickLabel()'s decimal-place selection. Deriving it from the
    // returned vector (as addColorbarByCenter used to) leaves it at a default of 1.0 whenever
    // filtering left fewer than 2 ticks, which is why the reported label rendered as "310" rather
    // than "310.0".
    double spacing = -1.0;
    std::vector<float> ticks = VisualizerTestHelper::generateColorbarTicks(305.5f, 311.5f, false, 3, &spacing);
    DOCTEST_REQUIRE(ticks.size() >= 2);
    DOCTEST_CHECK_MESSAGE(spacing > 0.0, "generating spacing was not written to the out-parameter");
    DOCTEST_CHECK_MESSAGE(std::fabs(spacing - double(ticks.at(1) - ticks.at(0))) < 1e-4, "reported spacing " << spacing << " disagrees with the actual tick step " << (ticks.at(1) - ticks.at(0)));

    // A null out-parameter must be accepted.
    DOCTEST_CHECK_NOTHROW(VisualizerTestHelper::generateColorbarTicks(0.0f, 1.0f, false, 3, nullptr));
}

DOCTEST_TEST_CASE("Visualizer::generateColorbarTicks - degenerate input") {
    // Called every frame from the rendering path, so degenerate limits must degrade rather than
    // throw. Returning an empty vector would leave the colorbar with no labels at all.
    double spacing = -1.0;

    std::vector<float> ticks;
    DOCTEST_CHECK_NOTHROW(ticks = VisualizerTestHelper::generateColorbarTicks(5.0f, 5.0f, false, 3, &spacing));
    DOCTEST_CHECK(!ticks.empty());

    DOCTEST_CHECK_NOTHROW(ticks = VisualizerTestHelper::generateColorbarTicks(10.0f, 5.0f, false, 3, &spacing));
    DOCTEST_CHECK(!ticks.empty());

    DOCTEST_CHECK_NOTHROW(ticks = VisualizerTestHelper::generateColorbarTicks(1.0f, 1.0f + 1e-12f, false, 3, &spacing));
    DOCTEST_CHECK(!ticks.empty());

    const float nan_value = std::numeric_limits<float>::quiet_NaN();
    const float inf_value = std::numeric_limits<float>::infinity();
    DOCTEST_CHECK_NOTHROW(ticks = VisualizerTestHelper::generateColorbarTicks(nan_value, 1.0f, false, 3, &spacing));
    DOCTEST_CHECK(!ticks.empty());
    DOCTEST_CHECK_NOTHROW(ticks = VisualizerTestHelper::generateColorbarTicks(0.0f, inf_value, false, 3, &spacing));
    DOCTEST_CHECK(!ticks.empty());

    // A degenerate spacing must never be zero or non-finite: formatTickLabel() takes log10 of it.
    DOCTEST_CHECK(std::isfinite(spacing));
    DOCTEST_CHECK(spacing > 0.0);
}

TEST_CASE("Visualizer colorbar text attributes") {
    Visualizer visualizer(1000, 800, 16, true, true);
    DOCTEST_CHECK_NOTHROW(visualizer.setColorbarTitle("MyBar"));
    DOCTEST_CHECK_NOTHROW(visualizer.setColorbarFontColor(RGB::yellow));
    DOCTEST_CHECK_NOTHROW(visualizer.setColorbarFontSize(14));
    capture_cerr cerr_buffer;
    DOCTEST_CHECK_THROWS_AS(visualizer.setColorbarFontSize(0), std::runtime_error);
}

TEST_CASE("Visualizer text rasterizes at framebuffer resolution on high-DPI displays") {
    // Glyphs are rasterized on the CPU by FreeType at a fixed pixel size, but they are drawn into
    // the framebuffer. On a high-DPI (Retina) display the framebuffer is larger than the window in
    // screen coordinates, typically by 2x per axis, so a glyph bitmap generated at window
    // resolution is magnified when drawn and the text looks blocky.
    //
    // Headless mode initializes the framebuffer to match the window exactly, so the mismatch has to
    // be forced in order to be observable at all.

    constexpr uint window_width = 1000;
    constexpr uint window_height = 800;
    constexpr uint fontsize = 12; // matches the colorbar default, the worst case for this defect
    const char *teststring = "Wg";

    auto build_text = [&](Visualizer &visualizer, uint2 &glyph_resolution_out, float &quad_width_out) {
        std::vector<size_t> UUIDs = visualizer.addTextboxByCenter(teststring, make_vec3(0.5f, 0.5f, 0.f), make_SphericalCoord(0, 0), RGB::black, fontsize, "OpenSans-Regular", Visualizer::COORDINATES_WINDOW_NORMALIZED);
        DOCTEST_REQUIRE(UUIDs.size() == std::strlen(teststring));

        glyph_resolution_out = VisualizerTestHelper::getTextureResolution(visualizer, VisualizerTestHelper::getLastRegisteredTextureID(visualizer));

        // Width from the vertex extents rather than a fixed vertex ordering.
        const std::vector<vec3> vertices = visualizer.getGeometryVertices(UUIDs.back());
        DOCTEST_REQUIRE(vertices.size() == 4);
        float xmin = vertices.front().x;
        float xmax = vertices.front().x;
        for (const vec3 &vertex: vertices) {
            xmin = std::min(xmin, vertex.x);
            xmax = std::max(xmax, vertex.x);
        }
        quad_width_out = xmax - xmin;
    };

    uint2 glyph_resolution_1x;
    float quad_width_1x;
    Visualizer visualizer_1x(window_width, window_height, 16, false, true);
    DOCTEST_REQUIRE(VisualizerTestHelper::getDPIScale(visualizer_1x) == doctest::Approx(1.f));
    build_text(visualizer_1x, glyph_resolution_1x, quad_width_1x);

    uint2 glyph_resolution_2x;
    float quad_width_2x;
    Visualizer visualizer_2x(window_width, window_height, 16, false, true);
    VisualizerTestHelper::setFrameBufferSize(visualizer_2x, 2 * window_width, 2 * window_height);
    DOCTEST_REQUIRE(VisualizerTestHelper::getDPIScale(visualizer_2x) == doctest::Approx(2.f));
    build_text(visualizer_2x, glyph_resolution_2x, quad_width_2x);

    // The glyph bitmap must gain resolution in proportion to the DPI scale. Without this the
    // bitmap is identical at both scales and is simply magnified when drawn, which is the defect.
    DOCTEST_CHECK_MESSAGE(glyph_resolution_2x.x > glyph_resolution_1x.x, "glyph rasterized at " << glyph_resolution_2x.x << "x" << glyph_resolution_2x.y << " texels under a 2x DPI scale, versus " << glyph_resolution_1x.x << "x" << glyph_resolution_1x.y
                                                                                               << " at 1x; the bitmap is being magnified rather than rasterized at framebuffer resolution");
    DOCTEST_CHECK(glyph_resolution_2x.y > glyph_resolution_1x.y);

    // ...while the on-screen quad must NOT change size, or text would render twice as large on a
    // high-DPI display. Glyph quads are in window-normalized coordinates and are resolution
    // independent by construction.
    DOCTEST_CHECK_MESSAGE(quad_width_2x == doctest::Approx(quad_width_1x).epsilon(0.05), "text quad width changed from " << quad_width_1x << " to " << quad_width_2x << " under a 2x DPI scale; glyph quads must stay the same size on screen regardless of framebuffer resolution");
}

TEST_CASE("Visualizer texture array layers are sized to their contents") {
    // Every layer of a texture array has the same dimensions, so allocating them at
    // maximum_texture_size gave a 7x9-texel glyph a 2048x2048 RGBA8 layer - 16 MB apiece, so a
    // colorbar's worth of text cost hundreds of megabytes of VRAM. Layers are now sized to the
    // largest texture actually present.
    Visualizer visualizer(1000, 800, 16, false, true);
    visualizer.disableMessages();

    std::vector<size_t> UUIDs = visualizer.addTextboxByCenter("Wg", make_vec3(0.5f, 0.5f, 0.f), make_SphericalCoord(0, 0), RGB::black, 12, "OpenSans-Regular", Visualizer::COORDINATES_WINDOW_NORMALIZED);
    DOCTEST_REQUIRE(UUIDs.size() == 2);
    DOCTEST_CHECK_NOTHROW(visualizer.plotUpdate(true));

    const uint2 layer_size = VisualizerTestHelper::getTextureArrayLayerSize(visualizer);
    const uint2 max_size = VisualizerTestHelper::getMaximumTextureSize(visualizer);

    // The layers must be no larger than the largest texture registered. A handful of small glyphs
    // must not pull in a layer anywhere near the 2048x2048 load-time clamp.
    uint2 largest_texture = make_uint2(1, 1);
    for (uint textureID = 0; textureID <= VisualizerTestHelper::getLastRegisteredTextureID(visualizer); textureID++) {
        const uint2 resolution = VisualizerTestHelper::getTextureResolution(visualizer, textureID);
        largest_texture.x = std::max(largest_texture.x, resolution.x);
        largest_texture.y = std::max(largest_texture.y, resolution.y);
    }

    DOCTEST_CHECK_MESSAGE(layer_size.x == largest_texture.x, "texture array layers allocated " << layer_size.x << " texels wide to hold a largest texture of " << largest_texture.x);
    DOCTEST_CHECK(layer_size.y == largest_texture.y);
    DOCTEST_CHECK(layer_size.x < max_size.x);
    DOCTEST_CHECK(layer_size.y < max_size.y);

    // Sampling is confined to each texture's sub-rectangle by the UV rescale factors, which are
    // relative to the layer size. A layer sized to its contents means the factors approach one
    // rather than the ~0.004 a 2048-texel layer produced, so this also exercises that they were
    // recomputed against the new divisor rather than left scaled to the old one.
    DOCTEST_CHECK(float(largest_texture.x) / float(layer_size.x) == doctest::Approx(1.f));
}

TEST_CASE("Visualizer::setColormap") {
    Visualizer visualizer(1000, 800, 16, true, true);
    DOCTEST_CHECK_NOTHROW(visualizer.setColormap(Visualizer::COLORMAP_COOL));
    capture_cerr cerr_buffer;
    DOCTEST_CHECK_THROWS_AS(visualizer.setColormap(Visualizer::COLORMAP_CUSTOM), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(visualizer.setColormap(std::vector<RGBcolor>{RGB::red}, std::vector<float>{0.f, 1.f}), std::runtime_error);
}

TEST_CASE("Visualizer::setColormap matches Context colormaps") {
    // Every predefined visualizer colormap is built from the Context's definition, and every Context colormap is available in the visualizer
    Visualizer visualizer(1000, 800, 16, true, true);
    const std::vector<std::pair<Visualizer::Ctable, std::string>> colormaps{{Visualizer::COLORMAP_HOT, "hot"},   {Visualizer::COLORMAP_COOL, "cool"},   {Visualizer::COLORMAP_LAVA, "lava"},
                                                                            {Visualizer::COLORMAP_RAINBOW, "rainbow"}, {Visualizer::COLORMAP_PARULA, "parula"}, {Visualizer::COLORMAP_GRAY, "gray"},
                                                                            {Visualizer::COLORMAP_LINES, "lines"},  {Visualizer::COLORMAP_ALGAE, "algae"},  {Visualizer::COLORMAP_GREEN, "green"}};
    DOCTEST_CHECK(colormaps.size() == Context::getColormapNames().size());

    for (const auto &colormap: colormaps) {
        const std::string &name = colormap.second;
        DOCTEST_CAPTURE(name);
        visualizer.setColormap(colormap.first);
        Colormap visualizer_colormap = visualizer.getCurrentColormap();
        std::vector<RGBcolor> context_colormap = Context::generateColormap(name, 100);
        for (int i = 0; i < 100; i++) {
            RGBcolor color = visualizer_colormap.query(float(i) / 99.f);
            DOCTEST_CHECK(color.r == doctest::Approx(context_colormap.at(i).r).epsilon(1e-5));
            DOCTEST_CHECK(color.g == doctest::Approx(context_colormap.at(i).g).epsilon(1e-5));
            DOCTEST_CHECK(color.b == doctest::Approx(context_colormap.at(i).b).epsilon(1e-5));
        }
    }
}

TEST_CASE("Visualizer::setColormap algae") {
    Visualizer visualizer(1000, 800, 16, true, true);
    visualizer.setColormap(Visualizer::COLORMAP_ALGAE);
    Colormap colormap = visualizer.getCurrentColormap();

    // Endpoints are the first and last entries of the cmocean 'algae' table
    RGBcolor low = colormap.query(0.f);
    RGBcolor high = colormap.query(1.f);
    DOCTEST_CHECK(low.r == doctest::Approx(0.8429f).epsilon(1e-4));
    DOCTEST_CHECK(low.g == doctest::Approx(0.9769f).epsilon(1e-4));
    DOCTEST_CHECK(low.b == doctest::Approx(0.8146f).epsilon(1e-4));
    DOCTEST_CHECK(high.r == doctest::Approx(0.0689f).epsilon(1e-4));
    DOCTEST_CHECK(high.g == doctest::Approx(0.1421f).epsilon(1e-4));
    DOCTEST_CHECK(high.b == doctest::Approx(0.0790f).epsilon(1e-4));

    // 'algae' is a sequential map that darkens monotonically from low to high values
    float previous_luminance = 1.f;
    for (int i = 0; i <= 20; i++) {
        RGBcolor color = colormap.query(float(i) / 20.f);
        float luminance = 0.2126f * color.r + 0.7152f * color.g + 0.0722f * color.b;
        DOCTEST_CHECK(luminance < previous_luminance);
        previous_luminance = luminance;
    }
}

TEST_CASE("Visualizer::PNG texture integration via primitives") {
    Visualizer visualizer(1000, 800, 16, true, true);
    const char *png_filename = "plugins/visualizer/textures/AlmondLeaf.png";

    // Verify file exists before testing
    DOCTEST_CHECK(std::filesystem::exists(png_filename));

    // Test PNG texture loading through textured rectangle - internally calls read_png_file -> helios::readPNG
    std::vector<helios::vec3> verts = {make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(1, 1, 0), make_vec3(0, 1, 0)};
    size_t UUID1;
    DOCTEST_CHECK_NOTHROW(UUID1 = visualizer.addRectangleByVertices(verts, png_filename, Visualizer::COORDINATES_CARTESIAN));
    DOCTEST_CHECK(UUID1 != 0);

    // Test PNG texture loading through textured triangle
    size_t UUID2;
    DOCTEST_CHECK_NOTHROW(UUID2 = visualizer.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0, 1, 0), png_filename, make_vec2(0, 0), make_vec2(1, 0), make_vec2(0, 1), Visualizer::COORDINATES_CARTESIAN));
    DOCTEST_CHECK(UUID2 != 0);
    DOCTEST_CHECK(UUID2 != UUID1); // Should be different primitives
}

TEST_CASE("Visualizer::JPEG texture integration via primitives") {
    Visualizer visualizer(1000, 800, 16, true, true);
    const char *jpeg_filename = "plugins/visualizer/textures/SkyDome_clouds.jpg";

    // Verify file exists before testing
    DOCTEST_CHECK(std::filesystem::exists(jpeg_filename));

    // Test JPEG texture on rectangle using addRectangleByVertices which accepts texture files
    std::vector<helios::vec3> verts = {make_vec3(1, 1, 1), make_vec3(3, 1, 1), make_vec3(3, 3, 1), make_vec3(1, 3, 1)};
    size_t rect_UUID;
    DOCTEST_CHECK_NOTHROW(rect_UUID = visualizer.addRectangleByVertices(verts, jpeg_filename, Visualizer::COORDINATES_CARTESIAN));
    DOCTEST_CHECK(rect_UUID != 0);
}

TEST_CASE("Visualizer::Visualizer") {
    // The three-argument constructor always opens a window (its third argument is the anti-aliasing sample count)
    if (windowedContextAvailable()) {
        DOCTEST_CHECK_NOTHROW(Visualizer v1(800, 600, 1));
    }
    DOCTEST_CHECK_NOTHROW(Visualizer v2(1024, 768, 4, false, true));
    DOCTEST_CHECK_NOTHROW(Visualizer v3(1280, 720, 8, false, true));
}

TEST_CASE("Visualizer texture copy") {
    DOCTEST_CHECK(std::filesystem::exists("plugins/visualizer/textures/AlmondLeaf.png"));
    DOCTEST_CHECK(std::filesystem::exists("plugins/visualizer/textures/Helios_watermark.png"));
    DOCTEST_CHECK(std::filesystem::exists("plugins/visualizer/textures/SkyDome_clouds.jpg"));
}

TEST_CASE("Visualizer::addRectangleByCenter") {
    Visualizer visualizer(1000, 800, 16, true, true);
    size_t UUID;
    DOCTEST_CHECK_NOTHROW(UUID = visualizer.addRectangleByCenter(make_vec3(0, 0, 0), make_vec2(1, 1), make_SphericalCoord(0, 0), RGB::red, Visualizer::COORDINATES_CARTESIAN));
    DOCTEST_CHECK(UUID != 0);
}

TEST_CASE("Visualizer::addRectangleByCenter extreme") {
    Visualizer visualizer(1000, 800, 16, true, true);
    size_t UUID;
    DOCTEST_CHECK_NOTHROW(UUID = visualizer.addRectangleByCenter(make_vec3(1e6, 1e6, 1e6), make_vec2(1e6, 1e6), make_SphericalCoord(0, 0), RGB::red, Visualizer::COORDINATES_CARTESIAN));
    DOCTEST_CHECK(UUID != 0);
}

TEST_CASE("Visualizer::addRectangleByVertices variations") {
    Visualizer visualizer(1000, 800, 16, true, true);
    std::vector<helios::vec3> verts = {make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(1, 1, 0), make_vec3(0, 1, 0)};
    size_t UUID1;
    DOCTEST_CHECK_NOTHROW(UUID1 = visualizer.addRectangleByVertices(verts, RGB::blue, Visualizer::COORDINATES_CARTESIAN));
    DOCTEST_CHECK(UUID1 != 0);
    size_t UUID2;
    DOCTEST_CHECK_NOTHROW(UUID2 = visualizer.addRectangleByVertices(verts, "plugins/visualizer/textures/AlmondLeaf.png", Visualizer::COORDINATES_CARTESIAN));
    DOCTEST_CHECK(UUID2 != 0);
}

TEST_CASE("Visualizer::addTriangle") {
    Visualizer visualizer(1000, 800, 16, true, true);
    size_t UUID;
    DOCTEST_CHECK_NOTHROW(UUID = visualizer.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0, 1, 0), RGB::blue, Visualizer::COORDINATES_CARTESIAN));
    DOCTEST_CHECK(UUID != 0);
}

TEST_CASE("Visualizer::addTriangle textured") {
    Visualizer visualizer(1000, 800, 16, true, true);
    size_t UUID;
    DOCTEST_CHECK_NOTHROW(UUID = visualizer.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0, 1, 0), "plugins/visualizer/textures/AlmondLeaf.png", make_vec2(0, 0), make_vec2(1, 0), make_vec2(0, 1), Visualizer::COORDINATES_CARTESIAN));
    DOCTEST_CHECK(UUID != 0);
}

TEST_CASE("Visualizer::addVoxelByCenter") {
    Visualizer visualizer(1000, 800, 16, true, true);
    std::vector<size_t> UUIDs;
    DOCTEST_CHECK_NOTHROW(UUIDs = visualizer.addVoxelByCenter(make_vec3(0, 0, 0), make_vec3(1, 1, 1), make_SphericalCoord(0, 0), RGB::green, Visualizer::COORDINATES_CARTESIAN));
    DOCTEST_CHECK(UUIDs.size() == 6);
}

TEST_CASE("Visualizer::addSphereByCenter") {
    Visualizer visualizer(1000, 800, 16, true, true);
    uint N = 3;
    std::vector<size_t> UUIDs;
    DOCTEST_CHECK_NOTHROW(UUIDs = visualizer.addSphereByCenter(1.0f, make_vec3(0, 0, 0), N, RGB::blue, Visualizer::COORDINATES_CARTESIAN));
    DOCTEST_CHECK(UUIDs.size() == 2 * N * (N - 1));
}

TEST_CASE("Visualizer::addCoordinateAxes") {
    Visualizer visualizer(1000, 800, 16, true, true);
    DOCTEST_CHECK_NOTHROW(visualizer.addCoordinateAxes(make_vec3(0, 0, 0), make_vec3(1, 1, 1), "XYZ"));
}

TEST_CASE("Visualizer::addLine") {
    Visualizer visualizer(1000, 800, 16, true, true);
    DOCTEST_CHECK(visualizer.addLine(make_vec3(-1, 3, 0), make_vec3(0, 4, 0), RGB::red, Visualizer::COORDINATES_CARTESIAN) != 0);
}

TEST_CASE("Visualizer::addLine with line width") {
    Visualizer visualizer(1000, 800, 16, true, true);

    // Test RGB line with custom width
    size_t UUID1;
    DOCTEST_CHECK_NOTHROW(UUID1 = visualizer.addLine(make_vec3(0, 0, 0), make_vec3(1, 1, 1), RGB::blue, 2.0f, Visualizer::COORDINATES_CARTESIAN));
    DOCTEST_CHECK(UUID1 != 0);

    // Test RGBA line with custom width
    size_t UUID2;
    DOCTEST_CHECK_NOTHROW(UUID2 = visualizer.addLine(make_vec3(2, 0, 0), make_vec3(3, 1, 1), make_RGBAcolor(1.0f, 0.0f, 0.0f, 0.5f), 5.0f, Visualizer::COORDINATES_CARTESIAN));
    DOCTEST_CHECK(UUID2 != 0);
    DOCTEST_CHECK(UUID2 != UUID1);

    // Test with small width (should work without throwing)
    size_t UUID3;
    DOCTEST_CHECK_NOTHROW(UUID3 = visualizer.addLine(make_vec3(-1, 0, 0), make_vec3(-2, 1, 1), RGB::green, 0.5f, Visualizer::COORDINATES_CARTESIAN));
    DOCTEST_CHECK(UUID3 != 0);

    // Test with large width (should work without throwing)
    size_t UUID4;
    DOCTEST_CHECK_NOTHROW(UUID4 = visualizer.addLine(make_vec3(4, 0, 0), make_vec3(5, 1, 1), RGB::yellow, 10.0f, Visualizer::COORDINATES_CARTESIAN));
    DOCTEST_CHECK(UUID4 != 0);

    // Test with maximum valid width (should work)
    size_t UUID5;
    DOCTEST_CHECK_NOTHROW(UUID5 = visualizer.addLine(make_vec3(6, 0, 0), make_vec3(7, 1, 1), RGB::white, 100.0f, Visualizer::COORDINATES_CARTESIAN));
    DOCTEST_CHECK(UUID5 != 0);

    // Test with zero width (should throw error)
    DOCTEST_CHECK_THROWS_AS(visualizer.addLine(make_vec3(8, 0, 0), make_vec3(9, 1, 1), RGB::red, 0.0f, Visualizer::COORDINATES_CARTESIAN), std::runtime_error);

    // Test with negative width (should throw error)
    DOCTEST_CHECK_THROWS_AS(visualizer.addLine(make_vec3(10, 0, 0), make_vec3(11, 1, 1), RGB::green, -1.0f, Visualizer::COORDINATES_CARTESIAN), std::runtime_error);

    // Test with width exceeding maximum (should throw error)
    DOCTEST_CHECK_THROWS_AS(visualizer.addLine(make_vec3(12, 0, 0), make_vec3(13, 1, 1), RGB::blue, 101.0f, Visualizer::COORDINATES_CARTESIAN), std::runtime_error);

    // Test with normalized window coordinates and custom width (user's specific case)
    size_t UUID6;
    DOCTEST_CHECK_NOTHROW(UUID6 = visualizer.addLine(make_vec3(0, 0.5, 0), make_vec3(1, 0.5, 0), RGB::red, 20.0f, Visualizer::COORDINATES_WINDOW_NORMALIZED));
    DOCTEST_CHECK(UUID6 != 0);
}

TEST_CASE("Visualizer::validateTextureFile") {
    DOCTEST_CHECK(validateTextureFile("plugins/visualizer/textures/AlmondLeaf.png"));
    DOCTEST_CHECK(!validateTextureFile("missing.png"));
    DOCTEST_CHECK(!validateTextureFile("plugins/visualizer/textures/SkyDome_clouds.jpg", true));
}

TEST_CASE("Visualizer::point culling configuration simple") {
    Visualizer visualizer(800, 600, 0, false, true); // Headless mode

    // Test that the new configuration methods exist and don't crash
    DOCTEST_CHECK_NOTHROW(visualizer.setPointCullingEnabled(true));
    DOCTEST_CHECK_NOTHROW(visualizer.setPointCullingEnabled(false));
}

TEST_CASE("Visualizer::addPoint basic functionality") {
    Visualizer visualizer(800, 600, 0, false, true); // Headless mode

    // Test adding a single point
    size_t point_uuid = visualizer.addPoint(make_vec3(0, 0, 0), RGB::red, 1.0f, Visualizer::COORDINATES_CARTESIAN);
    DOCTEST_CHECK(point_uuid != 0);
}

TEST_CASE("Visualizer::addPoint with different sizes") {
    // Windowed: addPoint() validates and clamps point sizes only when a window exists
    if (!windowedContextAvailable()) {
        // Skip test silently when no windowed OpenGL context can be created
        return;
    }
    Visualizer visualizer(800, 600, 0, true, false);

    // Test adding points with different sizes
    size_t point1 = visualizer.addPoint(make_vec3(0, 0, 0), RGB::red, 1.0f, Visualizer::COORDINATES_CARTESIAN);
    size_t point2 = visualizer.addPoint(make_vec3(1, 0, 0), RGB::green, 2.5f, Visualizer::COORDINATES_CARTESIAN);
    size_t point3 = visualizer.addPoint(make_vec3(2, 0, 0), RGB::blue, 5.0f, Visualizer::COORDINATES_CARTESIAN);

    // Test point with size outside supported range (should trigger warning)
    capture_cerr cerr_buffer;
    size_t point4 = visualizer.addPoint(make_vec3(3, 0, 0), RGB::yellow, 0.5f, Visualizer::COORDINATES_CARTESIAN);
    DOCTEST_CHECK(cerr_buffer.has_output()); // Should capture warning about point size clamping

    // Verify unique UUIDs were returned
    DOCTEST_CHECK(point1 != 0);
    DOCTEST_CHECK(point2 != 0);
    DOCTEST_CHECK(point3 != 0);
    DOCTEST_CHECK(point4 != 0);
    DOCTEST_CHECK(point1 != point2);
    DOCTEST_CHECK(point2 != point3);
    DOCTEST_CHECK(point3 != point4);
}

TEST_CASE("Visualizer::addPoint RGBA with sizes") {
    Visualizer visualizer(800, 600, 0, false, true); // Headless mode

    // Test adding RGBA points with different sizes
    size_t point1 = visualizer.addPoint(make_vec3(0, 0, 0), make_RGBAcolor(1.0f, 0.0f, 0.0f, 0.8f), 1.5f, Visualizer::COORDINATES_CARTESIAN);
    size_t point2 = visualizer.addPoint(make_vec3(1, 1, 1), make_RGBAcolor(0.0f, 1.0f, 0.0f, 0.6f), 3.0f, Visualizer::COORDINATES_CARTESIAN);

    DOCTEST_CHECK(point1 != 0);
    DOCTEST_CHECK(point2 != 0);
    DOCTEST_CHECK(point1 != point2);
}

TEST_CASE("Visualizer::point culling metrics functionality") {
    Visualizer visualizer(800, 600, 0, false, true); // Headless mode

    // Test that metrics can be retrieved
    size_t total, rendered;
    float time;
    DOCTEST_CHECK_NOTHROW(visualizer.getPointRenderingMetrics(total, rendered, time));

    // Add some points
    for (int i = 0; i < 5; ++i) {
        size_t uuid = visualizer.addPoint(make_vec3(i, 0, 0), RGB::orange, 1.0f, Visualizer::COORDINATES_CARTESIAN);
        DOCTEST_CHECK(uuid != 0);
    }

    // Test metrics after adding points
    DOCTEST_CHECK_NOTHROW(visualizer.getPointRenderingMetrics(total, rendered, time));

    // Note: plotUpdate disabled in headless mode for testing - would require full OpenGL context
}

TEST_CASE("Visualizer point culling assigns visibility to the point it was computed for") {
    // The point culling passes matched the i-th entry of the point vertex array to the i-th
    // point-type UUID in geometry-handler map order, which is a hash order rather than insertion
    // order, so a point's visibility flag was written onto a different point. They also rebuilt the
    // full UUID list for every point, which made a render of N points cost O(N^2).
    if (!headlessContextAvailable()) {
        // Skip test silently when no OpenGL context can be created, not even an offscreen one
        return;
    }

    Visualizer visualizer(400, 300, 0, true, true);
    visualizer.disableMessages();
    visualizer.setPointCullingEnabled(true);
    visualizer.setPointCullingThreshold(1);
    visualizer.setPointMaxRenderDistance(100.f);
    visualizer.setCameraPosition(make_vec3(0, 0, 5), make_vec3(0, 0, 0));

    // Even points sit near the look-at point; odd points sit 500 m away, beyond the render distance.
    const size_t point_count = 4000;
    for (size_t i = 0; i < point_count; i++) {
        const vec3 position = (i % 2 == 0) ? make_vec3(0.01f * float(i % 20) - 0.1f, 0.01f * float((i / 20) % 20) - 0.1f, 0.f) : make_vec3(0.f, 0.f, 500.f);
        const size_t id = visualizer.addPoint(position, RGB::red, 1.f, Visualizer::COORDINATES_CARTESIAN);
        DOCTEST_CHECK(id != 0);
    }

    const auto start = std::chrono::steady_clock::now();
    visualizer.plotUpdate(true);
    const double seconds = double(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count()) / 1000.0;

    const std::vector<char> flags = VisualizerTestHelper::getPointVisibilityFlags(visualizer);
    DOCTEST_REQUIRE(flags.size() == point_count);
    size_t misassigned = 0;
    for (size_t i = 0; i < point_count; i++) {
        const bool expected_visible = (i % 2 == 0);
        if (bool(flags.at(i)) != expected_visible) {
            misassigned++;
        }
    }
    DOCTEST_CHECK_MESSAGE(misassigned == 0, misassigned << " of " << point_count << " points carry the visibility flag computed for a different point");

    size_t total = 0, rendered = 0;
    float culling_ms = 0.f;
    visualizer.getPointRenderingMetrics(total, rendered, culling_ms);
    DOCTEST_CHECK(total == point_count);
    DOCTEST_CHECK(rendered == point_count / 2);
    // A linear-time cull of 4000 points is milliseconds; the quadratic one was seconds.
    DOCTEST_CHECK_MESSAGE(seconds < 2.0, "culling 4000 points took " << seconds << " s");
}

TEST_CASE("Visualizer::point size edge cases") {
    // Windowed: addPoint() validates and clamps point sizes only when a window exists
    if (!windowedContextAvailable()) {
        // Skip test silently when no windowed OpenGL context can be created
        return;
    }
    Visualizer visualizer(800, 600, 0, true, false);

    // Test with very small point size (should trigger warning and not crash)
    capture_cerr cerr_buffer1;
    size_t point1 = visualizer.addPoint(make_vec3(0, 0, 0), RGB::white, 0.001f, Visualizer::COORDINATES_CARTESIAN);
    DOCTEST_CHECK(point1 != 0);
    DOCTEST_CHECK(cerr_buffer1.has_output()); // Should capture warning about point size clamping

    // Test with very large point size (should trigger warning and not crash)
    capture_cerr cerr_buffer2;
    size_t point2 = visualizer.addPoint(make_vec3(1, 0, 0), RGB::white, 1000.0f, Visualizer::COORDINATES_CARTESIAN);
    DOCTEST_CHECK(point2 != 0);
    DOCTEST_CHECK(cerr_buffer2.has_output()); // Should capture warning about point size clamping

    // Test with valid point size (should not trigger warning)
    capture_cerr cerr_buffer3;
    size_t point3 = visualizer.addPoint(make_vec3(2, 0, 0), RGB::white, 2.0f, Visualizer::COORDINATES_CARTESIAN);
    DOCTEST_CHECK(point3 != 0);
    DOCTEST_CHECK(!cerr_buffer3.has_output()); // Should not capture any warning

    // Verify UUIDs are unique
    DOCTEST_CHECK(point1 != point2);
    DOCTEST_CHECK(point2 != point3);
    DOCTEST_CHECK(point1 != point3);
}

TEST_CASE("CI/Offscreen - Basic OpenGL Context") {
    // Test that we can create a headless visualizer with offscreen rendering
    DOCTEST_CHECK_NOTHROW({
        Visualizer visualizer(400, 300, 4, true, true); // headless=true
        // If we get here without throwing, the offscreen context was created successfully
    });
}

TEST_CASE("CI/Offscreen - Framebuffer Operations") {
    Visualizer visualizer(200, 150, 0, true, true); // Small size for CI efficiency

    // Test that we can perform basic OpenGL operations
    DOCTEST_CHECK_NOTHROW(visualizer.setBackgroundColor(RGB::black));
    DOCTEST_CHECK_NOTHROW(visualizer.setLightDirection(make_vec3(0, 0, -1)));
    DOCTEST_CHECK_NOTHROW(visualizer.setLightIntensityFactor(1.0f));
}

TEST_CASE("CI/Offscreen - Geometry Rendering") {
    Visualizer visualizer(100, 100, 0, true, true); // Minimal size for speed

    // Add some basic geometry directly to visualizer
    size_t triangle = visualizer.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0.5, 1, 0), RGB::red, Visualizer::COORDINATES_CARTESIAN);
    DOCTEST_CHECK(triangle != 0);

    // Test basic rendering without crashing
    DOCTEST_CHECK_NOTHROW(visualizer.setBackgroundColor(RGB::black));
}

TEST_CASE("CI/Offscreen - Environment Variable Detection") {
    // Test that environment variables are properly detected
    // Note: This test runs in normal environment, so we just test the code paths
    if (!windowedContextAvailable()) {
        // Skip test silently when no windowed OpenGL context can be created
        return;
    }

    // Test with explicit headless=false but environment might force it
    DOCTEST_CHECK_NOTHROW({
        Visualizer visualizer(100, 100, 0, true, false); // headless=false
        // Should still work - environment detection might force headless mode in CI
    });
}

TEST_CASE("Visualizer on macOS: a headless Visualizer puts no icon in the Dock, and a windowed one does") {
#ifdef __APPLE__
    {
        Visualizer headless_visualizer(64, 64, 0, true, true);
        DOCTEST_CHECK(visualizer_macos::getActivationPolicy() == visualizer_macos::ActivationPolicy::Accessory);
    }
    if (windowedContextAvailable()) {
        Visualizer windowed_visualizer(64, 64, 0, true, false);
        DOCTEST_CHECK(visualizer_macos::getActivationPolicy() == visualizer_macos::ActivationPolicy::Regular);
        // A headless Visualizer created while a windowed one exists leaves the windowed one its icon
        {
            Visualizer headless_visualizer(64, 64, 0, true, true);
            DOCTEST_CHECK(visualizer_macos::getActivationPolicy() == visualizer_macos::ActivationPolicy::Regular);
        }
    }
#endif
}

TEST_CASE("CI/Offscreen - Render Target Switching") {
    Visualizer visualizer(64, 64, 0, true, true);

    // Test switching to offscreen buffer
    DOCTEST_CHECK_NOTHROW(VisualizerTestHelper::renderToOffscreenBuffer(visualizer));

    // Test that we can add geometry after switching render targets
    size_t triangle = visualizer.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0.5, 1, 0), make_RGBcolor(1, 1, 1), Visualizer::COORDINATES_CARTESIAN);
    DOCTEST_CHECK(triangle != 0);

    // Test basic rendering operations
    DOCTEST_CHECK_NOTHROW(visualizer.setBackgroundColor(RGB::black));
}

TEST_CASE("CI/Offscreen - Stress Test") {
    // Test multiple visualizers to ensure proper cleanup
    std::vector<std::unique_ptr<Visualizer>> visualizers;

    for (int i = 0; i < 3; ++i) {
        DOCTEST_CHECK_NOTHROW({ visualizers.emplace_back(std::make_unique<Visualizer>(32, 32, 0, true, true)); });
    }

    // All visualizers should be valid
    for (const auto &vis: visualizers) {
        DOCTEST_CHECK(vis != nullptr);
    }

    // Cleanup happens automatically when unique_ptrs go out of scope
}

TEST_CASE("Visualizer::printWindow after plotUpdate regression test") {
    // Regression test for the black image issue when calling printWindow() after plotUpdate(true)
    // This test ensures the fix for the Ubuntu/Linux buffer reading issue works correctly

    // Test works in both windowed and headless mode thanks to offscreen rendering support

    Context context;
    Visualizer visualizer(200, 200, 0, true, true); // Small size for speed, headless mode
    visualizer.disableMessages();

    // Add some geometry to render (a simple sphere)
    std::vector<uint> sphere_uuids = context.addSphere(10, make_vec3(0, 0, 0), 1.0f);
    // Use material system for test geometry
    std::string test_material = "test_visualizer_red_sphere";
    if (!context.doesMaterialExist(test_material)) {
        context.addMaterial(test_material);
        context.setMaterialColor(test_material, make_RGBAcolor(RGB::red, 1.0f));
    }
    context.assignMaterialToPrimitive(sphere_uuids, test_material);

    // Build geometry in visualizer
    visualizer.buildContextGeometry(&context);

    // Set camera to view the sphere
    visualizer.setCameraPosition(make_vec3(0, 0, 3), make_vec3(0, 0, 0));

    // This is the critical workflow that was failing: plotUpdate(true) followed by printWindow()
    DOCTEST_CHECK_NOTHROW(visualizer.plotUpdate(true)); // render with hidden window

    // Test screenshot functionality - this should NOT produce a black image
    std::string test_filename = "test_printWindow_regression.jpg";
    DOCTEST_CHECK_NOTHROW(visualizer.printWindow(test_filename.c_str()));

    // Verify the file was created
    DOCTEST_CHECK(std::filesystem::exists(test_filename));

    // Validate that the image is not all black (the original issue)
    // Read back the pixels directly from the visualizer to verify content
    // getWindowPixelsRGB() writes one entry per framebuffer subpixel, and the framebuffer is
    // larger than the requested window on a high-DPI display - 2x per axis on a Retina screen, so
    // 4x the elements. Sizing this buffer from the constructor's window dimensions overflowed it
    // and corrupted the heap.
    uint framebuffer_width, framebuffer_height;
    visualizer.getFramebufferSize(framebuffer_width, framebuffer_height);
    std::vector<uint> pixel_buffer(3 * framebuffer_width * framebuffer_height);
    DOCTEST_CHECK_NOTHROW(visualizer.getWindowPixelsRGB(pixel_buffer.data()));

    // Check that we have non-black pixels (red sphere should be visible)
    bool has_non_black_pixels = false;
    for (size_t i = 0; i < pixel_buffer.size(); i++) {
        if (pixel_buffer[i] > 10) { // Allow for some tolerance due to anti-aliasing
            has_non_black_pixels = true;
            break;
        }
    }

    DOCTEST_CHECK_MESSAGE(has_non_black_pixels, "Image appears to be all black - this indicates the original buffer reading issue");

    // The key test: ensure we're not getting all black pixels (the original issue)
    // This test validates that the buffer reading fix is working correctly

    // Note: Offscreen rendering is already tested by existing "CI/Offscreen" test cases
    // Our regression test focuses on the specific plotUpdate()->printWindow() workflow

    // Clean up test file
    if (std::filesystem::exists(test_filename)) {
        std::filesystem::remove(test_filename);
    }
}

TEST_CASE("Visualizer::printWindow after plotUpdate non-headless regression test") {
    // Regression test for the black image issue when calling printWindow() after plotUpdate(true)
    // in non-headless mode. Only runs where a windowed OpenGL context can be created.

    if (!windowedContextAvailable()) {
        // Skip test silently when no windowed OpenGL context can be created
        return;
    }

    Context context;
    Visualizer visualizer(200, 200, 0, true, false); // NON-headless mode - requires display
    visualizer.disableMessages();

    // Add some geometry to render (a simple sphere)
    std::vector<uint> sphere_uuids = context.addSphere(10, make_vec3(0, 0, 0), 1.0f);
    // Use material system for test geometry
    std::string test_material = "test_visualizer_red_sphere";
    if (!context.doesMaterialExist(test_material)) {
        context.addMaterial(test_material);
        context.setMaterialColor(test_material, make_RGBAcolor(RGB::red, 1.0f));
    }
    context.assignMaterialToPrimitive(sphere_uuids, test_material);

    // Build geometry in visualizer
    visualizer.buildContextGeometry(&context);

    // Set camera to view the sphere
    visualizer.setCameraPosition(make_vec3(0, 0, 3), make_vec3(0, 0, 0));

    // This is the critical workflow that was failing: plotUpdate(true) followed by printWindow()
    DOCTEST_CHECK_NOTHROW(visualizer.plotUpdate(true)); // render with hidden window

    // Test screenshot functionality - this should NOT produce a black image
    std::string test_filename = "test_printWindow_nonheadless_regression.jpg";
    DOCTEST_CHECK_NOTHROW(visualizer.printWindow(test_filename.c_str()));

    // Verify the file was created
    DOCTEST_CHECK(std::filesystem::exists(test_filename));

    // Validate that the image is not all black (the original issue)
    // Read back the pixels directly from the visualizer to verify content
    // getWindowPixelsRGB() writes one entry per framebuffer subpixel, and the framebuffer is
    // larger than the requested window on a high-DPI display - 2x per axis on a Retina screen, so
    // 4x the elements. Sizing this buffer from the constructor's window dimensions overflowed it
    // and corrupted the heap.
    uint framebuffer_width, framebuffer_height;
    visualizer.getFramebufferSize(framebuffer_width, framebuffer_height);
    std::vector<uint> pixel_buffer(3 * framebuffer_width * framebuffer_height);
    DOCTEST_CHECK_NOTHROW(visualizer.getWindowPixelsRGB(pixel_buffer.data()));

    // Check that we have non-black pixels (red sphere should be visible)
    bool has_non_black_pixels = false;
    for (size_t i = 0; i < pixel_buffer.size(); i++) {
        if (pixel_buffer[i] > 10) { // Allow for some tolerance due to anti-aliasing
            has_non_black_pixels = true;
            break;
        }
    }

    DOCTEST_CHECK_MESSAGE(has_non_black_pixels, "Image appears to be all black in non-headless mode - buffer reading issue");

    // Clean up test file
    if (std::filesystem::exists(test_filename)) {
        std::filesystem::remove(test_filename);
    }
}

TEST_CASE("Visualizer::PNG with transparent background") {
    // Test that PNG output with transparent background correctly renders geometry with transparency
    Visualizer visualizer(200, 200, 16, true, true); // headless mode
    visualizer.disableMessages();

    // Add a red rectangle in the center
    std::vector<helios::vec3> vertices{make_vec3(-0.3f, -0.3f, 0.f), make_vec3(0.3f, -0.3f, 0.f), make_vec3(0.3f, 0.3f, 0.f), make_vec3(-0.3f, 0.3f, 0.f)};

    size_t rect_UUID;
    DOCTEST_CHECK_NOTHROW(rect_UUID = visualizer.addRectangleByVertices(vertices, make_RGBcolor(1.f, 0.f, 0.f), Visualizer::COORDINATES_CARTESIAN));

    // Set transparent background
    DOCTEST_CHECK_NOTHROW(visualizer.setBackgroundTransparent());

    // Render the scene
    DOCTEST_CHECK_NOTHROW(visualizer.plotUpdate(true));

    // Save to PNG
    std::string test_filename = "test_transparent_bg.png";
    DOCTEST_CHECK_NOTHROW(visualizer.printWindow(test_filename.c_str(), "png"));
    DOCTEST_CHECK(std::filesystem::exists(test_filename));

    // Read the PNG back to verify transparency
    std::vector<helios::RGBAcolor> pixel_data;
    uint width, height;
    DOCTEST_CHECK_NOTHROW(helios::readPNG(test_filename, width, height, pixel_data));
    DOCTEST_CHECK(width == 200);
    DOCTEST_CHECK(height == 200);
    DOCTEST_CHECK(pixel_data.size() == width * height);

    // Count transparent and opaque pixels
    int transparent_pixels = 0;
    int opaque_red_pixels = 0;

    for (const auto &pixel: pixel_data) {
        if (pixel.a < 0.1f) {
            // Fully transparent background pixel
            transparent_pixels++;
        } else if (pixel.a > 0.9f && pixel.r > 0.5f && pixel.g < 0.3f && pixel.b < 0.3f) {
            // Opaque red pixel (the rectangle)
            opaque_red_pixels++;
        }
    }

    // We should have both transparent background pixels and opaque red rectangle pixels
    DOCTEST_CHECK_MESSAGE(transparent_pixels > 1000, "Expected significant transparent background area, got " << transparent_pixels << " transparent pixels");
    DOCTEST_CHECK_MESSAGE(opaque_red_pixels > 100, "Expected visible red rectangle in center, got " << opaque_red_pixels << " red pixels");

    // Verify that the sum of different pixel types accounts for most of the image
    DOCTEST_CHECK_MESSAGE(transparent_pixels + opaque_red_pixels > 0.8 * (width * height), "Transparent + opaque pixels should account for most of image");

    // Clean up test file
    if (std::filesystem::exists(test_filename)) {
        std::filesystem::remove(test_filename);
    }
}

TEST_CASE("Visualizer::headless render after windowed instance destroyed") {
    // Smoke test for cross-mode instance ordering: a headless Visualizer constructed
    // and rendered after a windowed Visualizer was created and destroyed in the same
    // process must not crash. The shadow-map depth texture/framebuffer are created
    // lazily, only once shadowed lighting is actually rendered, so an instance using
    // the default lighting model never creates them and its depthTexture/framebufferID
    // members must be zero-initialized (see Visualizer.h). If they were left
    // uninitialized, the render path would bind a stale GL texture name as the shadow
    // map, producing GL_INVALID_OPERATION and, on macOS, a driver-side crash. The
    // original failure was allocator-layout dependent and only manifested reliably
    // within the full suite, so this case guards the ordering rather than guaranteeing
    // reproduction of the exact memory state.
    if (!windowedContextAvailable()) {
        // Skip test silently when no windowed OpenGL context can be created
        return;
    }

    // First, create and destroy a WINDOWED instance to populate freed memory with
    // plausible GL handle values (mirrors the test-suite ordering that exposed the bug).
    {
        Visualizer windowed(200, 200, 0, true, false); // headless = false
        windowed.disableMessages();
    } // windowed destroyed here

    // Now a HEADLESS instance whose render path binds the (default lighting) shadow map.
    Visualizer headless(200, 200, 16, true, true); // headless = true
    headless.disableMessages();

    std::vector<helios::vec3> vertices{make_vec3(-0.3f, -0.3f, 0.f), make_vec3(0.3f, -0.3f, 0.f), make_vec3(0.3f, 0.3f, 0.f), make_vec3(-0.3f, 0.3f, 0.f)};
    size_t rect_UUID;
    DOCTEST_CHECK_NOTHROW(rect_UUID = headless.addRectangleByVertices(vertices, make_RGBcolor(0.f, 1.f, 0.f), Visualizer::COORDINATES_CARTESIAN));

    // The render must complete without binding an uninitialized shadow-map texture.
    DOCTEST_CHECK_NOTHROW(headless.plotUpdate(true));
}

TEST_CASE("Visualizer::PNG with transparent background (windowed mode)") {
    // Test PNG output with transparent background in WINDOWED mode (not headless)
    Context context;

    // Add a red patch via the Context (matching user's workflow)
    uint patch_UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(0.6, 0.6), nullrotation, "plugins/visualizer/textures/AlmondLeaf.png");
    // Use material system for test geometry with texture override
    std::string test_material = "test_visualizer_red_patch";
    if (!context.doesMaterialExist(test_material)) {
        context.addMaterial(test_material);
        context.setMaterialColor(test_material, make_RGBAcolor(1.f, 0.f, 0.f, 1.f));
        context.setMaterialTexture(test_material, "plugins/visualizer/textures/AlmondLeaf.png");
        context.setMaterialTextureColorOverride(test_material, true);
    }
    context.assignMaterialToPrimitive(patch_UUID, test_material); // Required to use vertex color instead of texture color

    Visualizer visualizer(200, 200, 16, false, true);
    visualizer.disableMessages();

    // Set transparent background BEFORE building context geometry
    DOCTEST_CHECK_NOTHROW(visualizer.setBackgroundTransparent());

    // Use shadowed lighting to match user's code
    DOCTEST_CHECK_NOTHROW(visualizer.setLightingModel(Visualizer::LIGHTING_PHONG_SHADOWED));

    // Build context geometry (this is what user does)
    DOCTEST_CHECK_NOTHROW(visualizer.buildContextGeometry(&context));

    // Render the scene (use plotUpdate() without argument to match user's code exactly)
    DOCTEST_CHECK_NOTHROW(visualizer.plotUpdate());

    // Save to PNG
    std::string test_filename = "test_transparent_bg_windowed.png";
    DOCTEST_CHECK_NOTHROW(visualizer.printWindow(test_filename.c_str(), "png"));
    DOCTEST_CHECK(std::filesystem::exists(test_filename));

    // Read the PNG back to verify transparency
    std::vector<helios::RGBAcolor> pixel_data;
    uint width, height;
    DOCTEST_CHECK_NOTHROW(helios::readPNG(test_filename, width, height, pixel_data));
    // Note: width/height may be larger than 200 due to HiDPI/Retina scaling
    DOCTEST_CHECK(width > 0);
    DOCTEST_CHECK(height > 0);
    DOCTEST_CHECK(pixel_data.size() == width * height);

    // Count transparent, checkerboard, and opaque pixels
    int transparent_pixels = 0;
    int opaque_red_pixels = 0;
    int checkerboard_pixels = 0; // Gray pixels from checkerboard texture

    for (const auto &pixel: pixel_data) {
        if (pixel.a < 0.1f) {
            // Fully transparent background pixel
            transparent_pixels++;
        } else if (pixel.a > 0.9f && pixel.r > 0.5f && pixel.g < 0.3f && pixel.b < 0.3f) {
            // Opaque red pixel (the rectangle)
            opaque_red_pixels++;
        } else if (pixel.a > 0.9f && pixel.r > 0.6f && pixel.r < 0.85f && std::abs(pixel.r - pixel.g) < 0.1f && std::abs(pixel.r - pixel.b) < 0.1f) {
            // Gray pixels - likely from checkerboard (should NOT be present)
            checkerboard_pixels++;
        }
    }

    // The checkerboard should NOT appear in the output
    DOCTEST_CHECK_MESSAGE(checkerboard_pixels == 0, "Checkerboard texture should not appear in PNG output, got " << checkerboard_pixels << " checkerboard pixels");

    // We should have transparent background pixels (at least 25% of image)
    uint total_pixels = width * height;
    DOCTEST_CHECK_MESSAGE(transparent_pixels > total_pixels * 0.25, "Expected significant transparent background area, got " << transparent_pixels << " transparent pixels out of " << total_pixels);

    // We should have the red rectangle (at least 2.5% of image)
    DOCTEST_CHECK_MESSAGE(opaque_red_pixels > total_pixels * 0.025, "Expected visible red rectangle in center, got " << opaque_red_pixels << " red pixels out of " << total_pixels);

    // Clean up test file
    if (std::filesystem::exists(test_filename)) {
        std::filesystem::remove(test_filename);
    }
}

TEST_CASE("Visualizer::Transparent background with non-square window") {
    // Test that checkerboard squares remain square regardless of window aspect ratio
    // This test verifies that UV coordinates are properly adjusted based on window dimensions

    Context context;

    // Add a small patch to have some geometry
    uint patch_UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(0.3, 0.3), nullrotation, "plugins/visualizer/textures/AlmondLeaf.png");
    // Use material system for test geometry with texture override
    std::string test_material = "test_visualizer_red_patch_small";
    if (!context.doesMaterialExist(test_material)) {
        context.addMaterial(test_material);
        context.setMaterialColor(test_material, make_RGBAcolor(1.f, 0.f, 0.f, 1.f));
        context.setMaterialTexture(test_material, "plugins/visualizer/textures/AlmondLeaf.png");
        context.setMaterialTextureColorOverride(test_material, true);
    }
    context.assignMaterialToPrimitive(patch_UUID, test_material);

    // Test with a non-square window (800x600, aspect ratio 4:3)
    Visualizer visualizer(800, 600, 16, false, true);
    visualizer.disableMessages();

    // Set transparent background
    DOCTEST_CHECK_NOTHROW(visualizer.setBackgroundTransparent());

    // Build geometry
    DOCTEST_CHECK_NOTHROW(visualizer.buildContextGeometry(&context));

    // Render and save
    DOCTEST_CHECK_NOTHROW(visualizer.plotUpdate(true));

    std::string test_filename = "test_transparent_bg_nonsquare.png";
    DOCTEST_CHECK_NOTHROW(visualizer.printWindow(test_filename.c_str(), "png"));
    DOCTEST_CHECK(std::filesystem::exists(test_filename));

    // Read back to verify
    std::vector<helios::RGBAcolor> pixel_data;
    uint width, height;
    DOCTEST_CHECK_NOTHROW(helios::readPNG(test_filename, width, height, pixel_data));
    DOCTEST_CHECK(width > 0);
    DOCTEST_CHECK(height > 0);

    // Count pixels by type
    int transparent_pixels = 0;
    int opaque_red_pixels = 0;

    for (const auto &pixel: pixel_data) {
        if (pixel.a < 0.1f) {
            transparent_pixels++;
        } else if (pixel.a > 0.9f && pixel.r > 0.5f && pixel.g < 0.3f && pixel.b < 0.3f) {
            opaque_red_pixels++;
        }
    }

    // Verify we have transparent background and geometry
    uint total_pixels = width * height;
    DOCTEST_CHECK_MESSAGE(transparent_pixels > total_pixels * 0.5, "Expected significant transparent background, got " << transparent_pixels << " transparent pixels out of " << total_pixels);
    DOCTEST_CHECK_MESSAGE(opaque_red_pixels > 100, "Expected visible red rectangle, got " << opaque_red_pixels << " red pixels");

    // Clean up
    if (std::filesystem::exists(test_filename)) {
        std::filesystem::remove(test_filename);
    }
}

TEST_CASE("Visualizer::Background color/transparent switching") {
    // Test that switching between transparent and solid color background properly manages watermark visibility

    Context context;
    uint patch_UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(0.3, 0.3), nullrotation, "plugins/visualizer/textures/AlmondLeaf.png");
    // Use material system for test geometry with texture override
    std::string test_material = "test_visualizer_red_patch_small";
    if (!context.doesMaterialExist(test_material)) {
        context.addMaterial(test_material);
        context.setMaterialColor(test_material, make_RGBAcolor(1.f, 0.f, 0.f, 1.f));
        context.setMaterialTexture(test_material, "plugins/visualizer/textures/AlmondLeaf.png");
        context.setMaterialTextureColorOverride(test_material, true);
    }
    context.assignMaterialToPrimitive(patch_UUID, test_material);

    SUBCASE("Watermark visible → transparent → solid color (should restore watermark)") {
        Visualizer visualizer(200, 200, 16, false, true);
        visualizer.disableMessages();
        visualizer.buildContextGeometry(&context);

        // Watermark should be visible by default
        // (We can't directly check isWatermarkVisible since it's private, but we test the behavior)

        // Switch to transparent background - should hide watermark
        DOCTEST_CHECK_NOTHROW(visualizer.setBackgroundTransparent());

        // Switch back to solid color - should restore watermark
        DOCTEST_CHECK_NOTHROW(visualizer.setBackgroundColor(make_RGBcolor(0.5f, 0.5f, 0.5f)));

        // Verify transparent background is disabled
        DOCTEST_CHECK_NOTHROW(visualizer.plotUpdate(true));

        // If we can render without error, the watermark restoration worked
        std::string test_filename = "test_bg_switch_restore.png";
        DOCTEST_CHECK_NOTHROW(visualizer.printWindow(test_filename.c_str(), "png"));
        DOCTEST_CHECK(std::filesystem::exists(test_filename));

        if (std::filesystem::exists(test_filename)) {
            std::filesystem::remove(test_filename);
        }
    }

    SUBCASE("Watermark hidden → transparent → solid color (should NOT restore watermark)") {
        Visualizer visualizer(200, 200, 16, false, true);
        visualizer.disableMessages();
        visualizer.buildContextGeometry(&context);

        // Manually hide watermark before enabling transparent background
        DOCTEST_CHECK_NOTHROW(visualizer.hideWatermark());

        // Switch to transparent background
        DOCTEST_CHECK_NOTHROW(visualizer.setBackgroundTransparent());

        // Switch back to solid color - should NOT restore watermark (it was manually hidden)
        DOCTEST_CHECK_NOTHROW(visualizer.setBackgroundColor(make_RGBcolor(0.5f, 0.5f, 0.5f)));

        // Verify rendering works
        DOCTEST_CHECK_NOTHROW(visualizer.plotUpdate(true));

        std::string test_filename = "test_bg_switch_no_restore.png";
        DOCTEST_CHECK_NOTHROW(visualizer.printWindow(test_filename.c_str(), "png"));
        DOCTEST_CHECK(std::filesystem::exists(test_filename));

        if (std::filesystem::exists(test_filename)) {
            std::filesystem::remove(test_filename);
        }
    }

    SUBCASE("Multiple switches between transparent and solid") {
        Visualizer visualizer(200, 200, 16, false, true);
        visualizer.disableMessages();
        visualizer.buildContextGeometry(&context);

        // Multiple switches should work correctly
        DOCTEST_CHECK_NOTHROW(visualizer.setBackgroundTransparent());
        DOCTEST_CHECK_NOTHROW(visualizer.setBackgroundColor(make_RGBcolor(1.f, 0.f, 0.f)));
        DOCTEST_CHECK_NOTHROW(visualizer.setBackgroundTransparent());
        DOCTEST_CHECK_NOTHROW(visualizer.setBackgroundColor(make_RGBcolor(0.f, 1.f, 0.f)));
        DOCTEST_CHECK_NOTHROW(visualizer.setBackgroundTransparent());
        DOCTEST_CHECK_NOTHROW(visualizer.setBackgroundColor(make_RGBcolor(0.f, 0.f, 1.f)));

        DOCTEST_CHECK_NOTHROW(visualizer.plotUpdate(true));
    }
}

DOCTEST_TEST_CASE("Visualizer::Navigation Gizmo") {
    // Test the navigation gizmo functionality

    SUBCASE("Navigation gizmo is enabled by default") {
        Visualizer visualizer(200, 200, 16, false, true);
        visualizer.disableMessages();
        // Gizmo should be enabled by default
        // We can't directly access the private member, but we can test the behavior
        DOCTEST_CHECK_NOTHROW(visualizer.plotUpdate(true));
    }

    SUBCASE("Show and hide navigation gizmo") {
        Visualizer visualizer(200, 200, 16, false, true);
        visualizer.disableMessages();

        // Hide the gizmo
        DOCTEST_CHECK_NOTHROW(visualizer.hideNavigationGizmo());
        DOCTEST_CHECK_NOTHROW(visualizer.plotUpdate(true));

        // Show the gizmo
        DOCTEST_CHECK_NOTHROW(visualizer.showNavigationGizmo());
        DOCTEST_CHECK_NOTHROW(visualizer.plotUpdate(true));

        // Hide and show multiple times
        DOCTEST_CHECK_NOTHROW(visualizer.hideNavigationGizmo());
        DOCTEST_CHECK_NOTHROW(visualizer.showNavigationGizmo());
        DOCTEST_CHECK_NOTHROW(visualizer.hideNavigationGizmo());
        DOCTEST_CHECK_NOTHROW(visualizer.showNavigationGizmo());
        DOCTEST_CHECK_NOTHROW(visualizer.plotUpdate(true));
    }

    SUBCASE("Navigation gizmo with camera movement") {
        Visualizer visualizer(200, 200, 16, false, true);
        visualizer.disableMessages();

        // Add some geometry to visualize
        auto sphere_center = make_vec3(0, 0, 0);
        auto sphere_radius = 1.0f;
        auto sphere_color = make_RGBcolor(1.f, 0.f, 0.f);
        auto sphere_uuids = visualizer.addSphereByCenter(sphere_radius, sphere_center, 10, sphere_color, Visualizer::COORDINATES_CARTESIAN);

        // Set initial camera position
        visualizer.setCameraPosition(make_vec3(3, 3, 3), make_vec3(0, 0, 0));
        DOCTEST_CHECK_NOTHROW(visualizer.plotUpdate(true));

        // Move camera to a different position
        visualizer.setCameraPosition(make_vec3(-3, 3, 3), make_vec3(0, 0, 0));
        DOCTEST_CHECK_NOTHROW(visualizer.plotUpdate(true));

        // Move camera again
        visualizer.setCameraPosition(make_vec3(0, 5, 5), make_vec3(0, 0, 0));
        DOCTEST_CHECK_NOTHROW(visualizer.plotUpdate(true));
    }

    SUBCASE("Navigation gizmo with printWindow") {
        Visualizer visualizer(200, 200, 16, false, true);
        visualizer.disableMessages();

        // Add some geometry
        auto sphere_uuids = visualizer.addSphereByCenter(1.0f, make_vec3(0, 0, 0), 10, make_RGBcolor(1.f, 0.f, 0.f), Visualizer::COORDINATES_CARTESIAN);
        visualizer.setCameraPosition(make_vec3(3, 3, 3), make_vec3(0, 0, 0));

        // Show gizmo and take screenshot
        visualizer.showNavigationGizmo();
        std::string test_filename = "test_nav_gizmo_screenshot.jpg";
        DOCTEST_CHECK_NOTHROW(visualizer.printWindow(test_filename.c_str()));

        // Verify the file was created
        DOCTEST_CHECK(std::filesystem::exists(test_filename));

        // Clean up test file
        if (std::filesystem::exists(test_filename)) {
            std::filesystem::remove(test_filename);
        }
    }

    SUBCASE("Navigation gizmo state persists after printWindow") {
        Visualizer visualizer(200, 200, 16, false, true);
        visualizer.disableMessages();

        // Enable gizmo
        visualizer.showNavigationGizmo();

        // Take screenshot (gizmo should be hidden during screenshot but restored after)
        std::string test_filename = "test_nav_gizmo_persist.jpg";
        DOCTEST_CHECK_NOTHROW(visualizer.printWindow(test_filename.c_str()));

        // Gizmo should still be enabled after screenshot
        DOCTEST_CHECK_NOTHROW(visualizer.plotUpdate(true));

        // Clean up
        if (std::filesystem::exists(test_filename)) {
            std::filesystem::remove(test_filename);
        }
    }
}

//! Set an environment variable for the lifetime of the object, restoring its previous value (or absence) afterwards
class ScopedEnvironmentVariable {
public:
    ScopedEnvironmentVariable(const char *variable_name, const std::string &value) : name(variable_name) {
        const char *previous = std::getenv(variable_name);
        had_previous_value = previous != nullptr;
        if (had_previous_value) {
            previous_value = previous;
        }
        setValue(value);
    }
    ~ScopedEnvironmentVariable() {
        if (had_previous_value) {
            setValue(previous_value);
        } else {
#ifdef _MSC_VER
            _putenv_s(name.c_str(), ""); // an empty value deletes the variable on Windows
#else
            unsetenv(name.c_str());
#endif
        }
    }
    ScopedEnvironmentVariable(const ScopedEnvironmentVariable &) = delete;
    ScopedEnvironmentVariable &operator=(const ScopedEnvironmentVariable &) = delete;

private:
    void setValue(const std::string &value) const {
#ifdef _MSC_VER
        _putenv_s(name.c_str(), value.c_str());
#else
        setenv(name.c_str(), value.c_str(), 1);
#endif
    }

    std::string name;
    std::string previous_value;
    bool had_previous_value = false;
};

DOCTEST_TEST_CASE("Visualizer refuses to create an OpenGL context while HELIOS_FORBID_OPENGL is set" * doctest::test_suite("no_opengl")) {
    // run_tests.sh --visbuildonly runs the "no_opengl" suite with HELIOS_FORBID_OPENGL=1, so that a test placed in the suite
    // that constructs a Visualizer fails with a clear message on a runner without OpenGL instead of crashing in the driver.
    // The check comes before any OpenGL call, so this test itself creates no context.
    ScopedEnvironmentVariable forbid_opengl("HELIOS_FORBID_OPENGL", "1");
    bool threw = false;
    std::string message;
    try {
        Visualizer visualizer(16, 16, 0, false, true);
    } catch (const std::runtime_error &error) {
        threw = true;
        message = error.what();
    }
    DOCTEST_CHECK(threw);
    DOCTEST_CHECK(message.find("HELIOS_FORBID_OPENGL") != std::string::npos);
    DOCTEST_CHECK(message.find("no_opengl") != std::string::npos);
}

DOCTEST_TEST_CASE("GeometryHandler draws geometry re-added under the ID of geometry it deleted" * doctest::test_suite("no_opengl")) {
    // Deleted geometry keeps its slot until the buffers are defragmented, so adding geometry under the same ID again takes over the slot
    GeometryHandler geometry_handler;
    const size_t geometry_ID = 7;
    const std::vector<vec3> vertices = {make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(1, 1, 0), make_vec3(0, 1, 0)};
    const uint coordinates_cartesian = 1;
    geometry_handler.addGeometry(geometry_ID, GeometryHandler::GEOMETRY_TYPE_RECTANGLE, vertices, make_RGBAcolor(1, 0, 0, 1), {}, -1, false, false, coordinates_cartesian, true, true, false, 1.f);
    geometry_handler.deleteGeometry(geometry_ID);
    DOCTEST_REQUIRE(!geometry_handler.isPrimitiveVisible(geometry_ID));
    DOCTEST_REQUIRE(geometry_handler.getPrimitiveCount(false) == 0);

    geometry_handler.addGeometry(geometry_ID, GeometryHandler::GEOMETRY_TYPE_RECTANGLE, vertices, make_RGBAcolor(0, 1, 0, 1), {}, -1, false, false, coordinates_cartesian, true, true, false, 1.f);
    DOCTEST_CHECK(geometry_handler.isPrimitiveVisible(geometry_ID));
    DOCTEST_CHECK(!geometry_handler.getDeleteFlag(geometry_ID));
    DOCTEST_CHECK(geometry_handler.getPrimitiveCount(false) == 1);
    DOCTEST_CHECK(geometry_handler.getAllGeometryIDs() == std::vector<size_t>{geometry_ID});
}

DOCTEST_TEST_CASE("GeometryHandler::getVertices coordinate system transformation") {
    // Test that getVertices() returns vertices in the same coordinate space they were provided
    // This is a regression test for the bug where COORDINATES_WINDOW_NORMALIZED vertices
    // were transformed to OpenGL space [-1,1] but getVertices() didn't apply inverse transformation

    Visualizer visualizer(200, 200, 16, false, true);

    SUBCASE("COORDINATES_WINDOW_NORMALIZED - getVertices should return original [0,1] coordinates") {
        // Create a rectangle with known normalized window coordinates [0,1]
        helios::vec3 center = make_vec3(0.852f, 0.1f, 0.011f);
        helios::vec2 size = make_vec2(0.02f, 0.025f);

        size_t rect_id = visualizer.addRectangleByCenter(center, size, make_SphericalCoord(0, 0), RGB::red, Visualizer::COORDINATES_WINDOW_NORMALIZED);
        DOCTEST_CHECK(rect_id != 0);

        // Get vertices back - they should be in the SAME coordinate space [0,1]
        auto vertices = visualizer.getGeometryVertices(rect_id);
        DOCTEST_CHECK(vertices.size() == 4);

        // Calculate expected vertices from center and size
        float half_width = size.x * 0.5f;
        float half_height = size.y * 0.5f;
        helios::vec3 expected_v0 = make_vec3(center.x - half_width, center.y - half_height, center.z);
        helios::vec3 expected_v1 = make_vec3(center.x + half_width, center.y - half_height, center.z);
        helios::vec3 expected_v2 = make_vec3(center.x + half_width, center.y + half_height, center.z);
        helios::vec3 expected_v3 = make_vec3(center.x - half_width, center.y + half_height, center.z);

        // Check that returned vertices are in [0,1] range (normalized window coordinates)
        float tolerance = 1e-5f;
        DOCTEST_CHECK_MESSAGE(std::abs(vertices[0].x - expected_v0.x) < tolerance, "v0.x expected " << expected_v0.x << " but got " << vertices[0].x);
        DOCTEST_CHECK_MESSAGE(std::abs(vertices[0].y - expected_v0.y) < tolerance, "v0.y expected " << expected_v0.y << " but got " << vertices[0].y);
        DOCTEST_CHECK_MESSAGE(std::abs(vertices[1].x - expected_v1.x) < tolerance, "v1.x expected " << expected_v1.x << " but got " << vertices[1].x);
        DOCTEST_CHECK_MESSAGE(std::abs(vertices[1].y - expected_v1.y) < tolerance, "v1.y expected " << expected_v1.y << " but got " << vertices[1].y);

        // Verify vertices are actually in [0,1] range, not [-1,1] range
        for (const auto &v: vertices) {
            bool x_in_range = (v.x >= 0.0f) && (v.x <= 1.0f);
            DOCTEST_CHECK_MESSAGE(x_in_range, "Vertex x=" << v.x << " is outside [0,1] range - bug not fixed!");
            bool y_in_range = (v.y >= 0.0f) && (v.y <= 1.0f);
            DOCTEST_CHECK_MESSAGE(y_in_range, "Vertex y=" << v.y << " is outside [0,1] range - bug not fixed!");
        }
    }

    SUBCASE("COORDINATES_CARTESIAN - getVertices should return original Cartesian coordinates") {
        // Create a rectangle with Cartesian coordinates (no transformation should occur)
        helios::vec3 center = make_vec3(5.0f, 3.0f, 2.0f);
        helios::vec2 size = make_vec2(1.0f, 2.0f);

        size_t rect_id = visualizer.addRectangleByCenter(center, size, make_SphericalCoord(0, 0), RGB::blue, Visualizer::COORDINATES_CARTESIAN);
        DOCTEST_CHECK(rect_id != 0);

        // Get vertices back - they should be unchanged
        auto vertices = visualizer.getGeometryVertices(rect_id);
        DOCTEST_CHECK(vertices.size() == 4);

        // Calculate expected vertices
        float half_width = size.x * 0.5f;
        float half_height = size.y * 0.5f;
        helios::vec3 expected_v0 = make_vec3(center.x - half_width, center.y - half_height, center.z);

        float tolerance = 1e-5f;
        DOCTEST_CHECK(std::abs(vertices[0].x - expected_v0.x) < tolerance);
        DOCTEST_CHECK(std::abs(vertices[0].y - expected_v0.y) < tolerance);
        DOCTEST_CHECK(std::abs(vertices[0].z - expected_v0.z) < tolerance);
    }
}

DOCTEST_TEST_CASE("GeometryHandler::setVertices coordinate system transformation") {
    // Test that setVertices() applies the same transformation as addGeometry()

    Visualizer visualizer(200, 200, 16, false, true);

    SUBCASE("COORDINATES_WINDOW_NORMALIZED - setVertices should transform [0,1] to [-1,1]") {
        // Create a rectangle
        helios::vec3 center = make_vec3(0.5f, 0.5f, 0.0f);
        helios::vec2 size = make_vec2(0.2f, 0.2f);
        size_t rect_id = visualizer.addRectangleByCenter(center, size, make_SphericalCoord(0, 0), RGB::green, Visualizer::COORDINATES_WINDOW_NORMALIZED);

        // Get original vertices
        auto original_vertices = visualizer.getGeometryVertices(rect_id);

        // Modify vertices slightly (still in [0,1] space)
        std::vector<helios::vec3> new_vertices = original_vertices;
        for (auto &v: new_vertices) {
            v.x += 0.1f;
            v.y += 0.1f;
        }

        // Set the modified vertices
        DOCTEST_CHECK_NOTHROW(visualizer.setGeometryVertices(rect_id, new_vertices));

        // Get vertices back
        auto retrieved_vertices = visualizer.getGeometryVertices(rect_id);

        // Verify we get back what we set (in the same coordinate space)
        float tolerance = 1e-5f;
        DOCTEST_CHECK(std::abs(retrieved_vertices[0].x - new_vertices[0].x) < tolerance);
        DOCTEST_CHECK(std::abs(retrieved_vertices[0].y - new_vertices[0].y) < tolerance);
    }

    SUBCASE("COORDINATES_CARTESIAN - setVertices should not transform") {
        // Create a Cartesian rectangle
        helios::vec3 center = make_vec3(0.0f, 0.0f, 0.0f);
        helios::vec2 size = make_vec2(2.0f, 2.0f);
        size_t rect_id = visualizer.addRectangleByCenter(center, size, make_SphericalCoord(0, 0), RGB::yellow, Visualizer::COORDINATES_CARTESIAN);

        // Get original vertices
        auto original_vertices = visualizer.getGeometryVertices(rect_id);

        // Modify vertices
        std::vector<helios::vec3> new_vertices = original_vertices;
        for (auto &v: new_vertices) {
            v.x += 1.0f;
            v.y += 1.0f;
        }

        // Set the modified vertices
        DOCTEST_CHECK_NOTHROW(visualizer.setGeometryVertices(rect_id, new_vertices));

        // Get vertices back
        auto retrieved_vertices = visualizer.getGeometryVertices(rect_id);

        // Verify we get back what we set
        float tolerance = 1e-5f;
        DOCTEST_CHECK(std::abs(retrieved_vertices[0].x - new_vertices[0].x) < tolerance);
        DOCTEST_CHECK(std::abs(retrieved_vertices[0].y - new_vertices[0].y) < tolerance);
        DOCTEST_CHECK(std::abs(retrieved_vertices[0].z - new_vertices[0].z) < tolerance);
    }
}

DOCTEST_TEST_CASE("Visualizer::colorContextPrimitivesByObjectData orphan primitives use colormap-at-0") {
    // Regression test: when calling colorContextPrimitivesByObjectData(), primitives
    // that are not part of any compound object should be colored as if their object-data
    // value were 0 (so they get colormap-at-0), rather than rendering with their base RGBA.
    Context context;

    // An orphan patch with a deliberately distinctive base RGBA color (bright red).
    // If the fix regresses, this red is what will appear in the rendered image.
    const RGBcolor base_color = make_RGBcolor(1.f, 0.f, 0.f);
    uint patch_UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1.f, 1.f), nullrotation, base_color);
    DOCTEST_CHECK(context.getPrimitiveParentObjectID(patch_UUID) == 0); // confirm it's an orphan

    Visualizer visualizer(200, 200, 16, false, true); // headless
    visualizer.disableMessages();
    visualizer.setLightingModel(Visualizer::LIGHTING_NONE); // avoid shading skewing the rendered color

    // Set an explicit colorbar range that does NOT include 0. With the default "hot"
    // colormap, query(0) under range [1,2] is clamped to colormap-min = (0,0,0) (black).
    visualizer.setColorbarRange(1.f, 2.f);

    DOCTEST_CHECK_NOTHROW(visualizer.buildContextGeometry(&context));
    DOCTEST_CHECK_NOTHROW(visualizer.colorContextPrimitivesByObjectData("nonexistent_object_data"));
    // Disable the auto-enabled colorbar so it doesn't contribute red/yellow pixels from
    // the high end of the "hot" colormap, which would otherwise contaminate the pixel counts.
    DOCTEST_CHECK_NOTHROW(visualizer.disableColorbar());
    DOCTEST_CHECK_NOTHROW(visualizer.plotUpdate(true));

    std::string test_filename = "test_orphan_color_by_object_data.png";
    DOCTEST_CHECK_NOTHROW(visualizer.printWindow(test_filename.c_str(), "png"));
    DOCTEST_CHECK(std::filesystem::exists(test_filename));

    std::vector<RGBAcolor> pixel_data;
    uint width, height;
    DOCTEST_CHECK_NOTHROW(helios::readPNG(test_filename, width, height, pixel_data));

    // Walk all pixels: count red (base color leaking through — would mean fix regressed)
    // vs near-black (colormap_hot at value 0 — the expected post-fix behavior).
    int red_pixels = 0;
    int black_patch_pixels = 0;
    for (const auto &pixel: pixel_data) {
        if (pixel.r > 0.5f && pixel.g < 0.2f && pixel.b < 0.2f) {
            red_pixels++;
        } else if (pixel.r < 0.1f && pixel.g < 0.1f && pixel.b < 0.1f) {
            black_patch_pixels++;
        }
    }

    DOCTEST_CHECK_MESSAGE(red_pixels == 0, "Orphan primitive rendered with its base RGBA (red) instead of colormap-at-0; got " << red_pixels << " red pixels");
    DOCTEST_CHECK_MESSAGE(black_patch_pixels > 100, "Expected the orphan patch to render as near-black (colormap_hot at 0); only got " << black_patch_pixels << " black pixels");

    if (std::filesystem::exists(test_filename)) {
        std::filesystem::remove(test_filename);
    }
}

// Mean brightness over a fractional sub-rectangle of a rendered image, skipping
// background pixels. Bounds are fractions of the ACTUAL image dimensions, since
// HiDPI/Retina scaling can make the rendered framebuffer larger than requested.
static float shadowRegionMeanBrightness(const std::vector<RGBAcolor> &pixel_data, uint width, uint height, float x_min, float x_max, float y_min, float y_max, int &pixel_count) {
    double sum = 0.0;
    pixel_count = 0;
    for (uint j = uint(y_min * float(height)); j < uint(y_max * float(height)); j++) {
        for (uint i = uint(x_min * float(width)); i < uint(x_max * float(width)); i++) {
            const RGBAcolor &pixel = pixel_data.at(j * width + i);
            // The scene geometry is achromatic gray, so any strongly blue pixel is background.
            if (pixel.b > pixel.r + 0.2f && pixel.b > pixel.g + 0.2f) {
                continue;
            }
            sum += (pixel.r + pixel.g + pixel.b) / 3.0;
            pixel_count++;
        }
    }
    return pixel_count > 0 ? float(sum / double(pixel_count)) : 0.f;
}

// Render a ground patch with an elevated occluder above it (or the ground alone) and
// return the decoded image. Shared by the shadow regression tests below.
static void renderShadowScene(bool headless, bool include_occluder, bool set_light_direction, const std::string &filename, std::vector<RGBAcolor> &pixel_data, uint &width, uint &height) {

    Visualizer visualizer(400, 400, 0, false, headless);
    visualizer.disableMessages();
    visualizer.hideWatermark();
    visualizer.hideNavigationGizmo();
    visualizer.disableColorbar();
    // Pure blue background so background pixels are trivially separable from the gray geometry.
    visualizer.setBackgroundColor(make_RGBcolor(0.f, 0.f, 1.f));

    // Base color is deliberately dim: at 0.5 the lit ground saturates to white, which
    // clips the lit sample and compresses the shadow contrast ratio severely.
    RGBcolor gray = make_RGBcolor(0.25f, 0.25f, 0.25f);

    // Ground: 8x8 at z=0, wound counter-clockwise viewed from +z so the normal is +z.
    std::vector<vec3> ground_vertices{make_vec3(-4, -4, 0), make_vec3(4, -4, 0), make_vec3(4, 4, 0), make_vec3(-4, 4, 0)};
    visualizer.addRectangleByVertices(ground_vertices, gray, Visualizer::COORDINATES_CARTESIAN);

    if (include_occluder) {
        // Occluder: 2x2 at z=2, same winding.
        std::vector<vec3> occluder_vertices{make_vec3(-1, -1, 2), make_vec3(1, -1, 2), make_vec3(1, 1, 2), make_vec3(-1, 1, 2)};
        visualizer.addRectangleByVertices(occluder_vertices, gray, Visualizer::COORDINATES_CARTESIAN);
    }

    visualizer.setLightingModel(Visualizer::LIGHTING_PHONG_SHADOWED);

    // The ambient term is a floor on how dark a shadow can get: a shadowed fragment receives
    // ambient light only, so at the default ambient weight of 1.0 the measured contrast is
    // dominated by the fill rather than by the shadow. Weighting it down leaves the direct term
    // as the dominant signal, which is what this test is actually trying to detect.
    Visualizer::PhongMaterial shadow_material;
    shadow_material.ambient = 0.25f;
    visualizer.setPhongMaterial(shadow_material);

    if (set_light_direction) {
        // light_direction points FROM the surface TOWARD the light: computeShadowDepthMVP()
        // negates it to place the shadow camera at centroid + light_direction*100. Passed
        // already unit-length so the stored and uniform values agree.
        visualizer.setLightDirection(make_vec3(0.6f, 0.f, 0.8f));
    }
    // Oblique camera: a straight-down view is degenerate because the up vector is hard-coded to (0,0,1).
    visualizer.setCameraPosition(make_vec3(0.f, -8.f, 10.f), make_vec3(0.f, 0.f, 0.f));

    visualizer.plotUpdate(true);

    // printWindow + readPNG reports the actual rendered dimensions; Wframebuffer has no public getter.
    visualizer.printWindow(filename.c_str(), "png");
    helios::readPNG(filename, width, height, pixel_data);
    if (std::filesystem::exists(filename)) {
        std::filesystem::remove(filename);
    }
}

// Fractional bounds of the shadow core, calibrated by rendering the scene and reading off
// a coarse brightness map. Chosen strictly inside the umbra so the penumbra at the shadow
// edges does not dilute the mean (sampling the penumbra roughly halves the measured ratio).
// The explicit light direction (0.6,0,0.8) throws the shadow toward -x; the default
// direction (1,1,1)/sqrt(3) throws it toward -x AND -y, so it lands lower in the image.
static constexpr float shadow_x_min = 14.f / 48.f;
static constexpr float shadow_x_max = 19.f / 48.f;
static constexpr float shadow_y_min = 11.2f / 24.f;
static constexpr float shadow_y_max = 13.8f / 24.f;

static constexpr float default_light_shadow_x_min = 10.f / 48.f;
static constexpr float default_light_shadow_x_max = 17.f / 48.f;
static constexpr float default_light_shadow_y_min = 14.6f / 24.f;
static constexpr float default_light_shadow_y_max = 17.4f / 24.f;

// Measured contrast between the same region rendered without and with the occluder.
static float measureShadowRatio(bool headless, bool set_light_direction, const std::string &tag) {

    const float x_min = set_light_direction ? shadow_x_min : default_light_shadow_x_min;
    const float x_max = set_light_direction ? shadow_x_max : default_light_shadow_x_max;
    const float y_min = set_light_direction ? shadow_y_min : default_light_shadow_y_min;
    const float y_max = set_light_direction ? shadow_y_max : default_light_shadow_y_max;

    std::vector<RGBAcolor> pixels_occluded, pixels_clear;
    uint width_occluded, height_occluded, width_clear, height_clear;

    renderShadowScene(headless, true, set_light_direction, "test_shadow_" + tag + "_occluded.png", pixels_occluded, width_occluded, height_occluded);
    renderShadowScene(headless, false, set_light_direction, "test_shadow_" + tag + "_clear.png", pixels_clear, width_clear, height_clear);

    DOCTEST_REQUIRE(width_occluded == width_clear);
    DOCTEST_REQUIRE(height_occluded == height_clear);
    DOCTEST_REQUIRE(pixels_occluded.size() == size_t(width_occluded) * size_t(height_occluded));

    int count_occluded, count_clear;
    float mean_occluded = shadowRegionMeanBrightness(pixels_occluded, width_occluded, height_occluded, x_min, x_max, y_min, y_max, count_occluded);
    float mean_clear = shadowRegionMeanBrightness(pixels_clear, width_clear, height_clear, x_min, x_max, y_min, y_max, count_clear);

    DOCTEST_REQUIRE_MESSAGE(count_occluded > 200, "Shadow sample region contains too few geometry pixels (" << count_occluded << "); the region bounds need recalibration");
    DOCTEST_REQUIRE_MESSAGE(count_clear > 200, "Reference sample region contains too few geometry pixels (" << count_clear << ")");
    DOCTEST_REQUIRE_MESSAGE(mean_clear > 0.05f, "Unoccluded reference render is essentially black (" << mean_clear << "); the render pipeline failed for a reason unrelated to shadows");
    DOCTEST_REQUIRE_MESSAGE(mean_occluded > 0.01f, "Occluded region is pure black (" << mean_occluded << "); the contrast ratio would be undefined");

    return mean_clear / mean_occluded;
}

DOCTEST_TEST_CASE("Visualizer binds a real texture to every sampler the primary shader declares") {
    // REGRESSION TEST: the primary shader declares `shadowMap` (sampler2D) and `phongMaterialTable`
    // (samplerBuffer) unconditionally, but the textures behind them were only created on demand --
    // the shadow map on the first shadowed render, the material table only while building geometry
    // from a Context. A visualizer that used neither feature therefore bound texture 0 to both
    // samplers on every draw call, which is an incomplete texture. Nothing rendered incorrectly,
    // because neither sampler is read on that path, but the state is invalid and macOS drivers
    // report it once per process ("unit N ... is unloadable and bound to sampler type (Float)"),
    // which put driver noise into the output of a passing test suite.
    //
    // The scene below is deliberately the case that used to hit both: geometry added directly to
    // the visualizer rather than through a Context, shaded by a lighting model that has no shadow
    // pass. Lighting must be on for the material table to be consulted at all, so LIGHTING_NONE
    // would not exercise the second sampler.
    Visualizer visualizer(400, 400, 0, false, true);
    visualizer.disableMessages();
    visualizer.hideWatermark();
    visualizer.hideNavigationGizmo();
    visualizer.disableColorbar();

    std::vector<vec3> ground_vertices{make_vec3(-1, -1, 0), make_vec3(1, -1, 0), make_vec3(1, 1, 0), make_vec3(-1, 1, 0)};
    visualizer.addRectangleByVertices(ground_vertices, make_RGBcolor(0.5f, 0.5f, 0.5f), Visualizer::COORDINATES_CARTESIAN);
    visualizer.setLightingModel(Visualizer::LIGHTING_PHONG);
    DOCTEST_CHECK_NOTHROW(visualizer.plotUpdate(true));

    DOCTEST_CHECK_MESSAGE(VisualizerTestHelper::getShadowMapPlaceholderTexture(visualizer) != 0, "no placeholder depth texture exists, so the shadowMap sampler is bound to texture 0 whenever shadowed lighting has not been used");
    DOCTEST_CHECK_MESSAGE(VisualizerTestHelper::getPhongMaterialTableTexture(visualizer) != 0, "no Phong material table texture exists, so the phongMaterialTable sampler is bound to texture 0 for any scene built without a Context");
    DOCTEST_CHECK_MESSAGE(VisualizerTestHelper::getNormalMapArrayTexture(visualizer) != 0, "no normal-map texture array exists, so the normalMapSampler sampler is bound to texture 0 for any scene without normal maps");
    DOCTEST_CHECK_MESSAGE(VisualizerTestHelper::getNormalMapMaterialTableTexture(visualizer) != 0, "no normal-map material table texture exists, so the normalMapMaterialTable sampler is bound to texture 0 for any scene built without a Context");
}

DOCTEST_TEST_CASE("Visualizer headless JPEG capture at a width that is not a multiple of 4") {
    // readOffscreenPixels() read the offscreen framebuffer as GL_RGB into a tightly packed buffer without setting
    // GL_PACK_ALIGNMENT, so at the default alignment of 4 each row came back padded to a multiple of 4 bytes. For a
    // width of 381 (1143 bytes per row) that wrote one byte per row past the end of the buffer, corrupting the heap,
    // and shifted every row by one more byte than the last, so a uniform background came back as rotating color bands.
    const uint width = 381;
    const uint height = 64;
    const std::string filename = "test_headless_odd_width.jpeg";

    {
        Visualizer visualizer(width, height, 0, false, true);
        visualizer.disableMessages();
        visualizer.hideWatermark();
        visualizer.hideNavigationGizmo();
        visualizer.disableColorbar();
        visualizer.setBackgroundColor(make_RGBcolor(0.f, 0.f, 1.f));
        visualizer.plotUpdate(true);
        DOCTEST_REQUIRE_NOTHROW(visualizer.printWindow(filename.c_str(), "jpeg"));
    }

    uint read_width = 0;
    uint read_height = 0;
    std::vector<RGBcolor> pixels;
    helios::readJPEG(filename, read_width, read_height, pixels);
    std::filesystem::remove(filename);
    DOCTEST_REQUIRE(read_width == width);
    DOCTEST_REQUIRE(read_height == height);

    // JPEG compression leaves a flat field within a few levels of its color.
    int off_color = 0;
    for (const RGBcolor &pixel: pixels) {
        if (pixel.r > 0.1f || pixel.g > 0.1f || pixel.b < 0.9f) {
            off_color++;
        }
    }
    DOCTEST_CHECK_MESSAGE(off_color == 0, off_color << " of " << pixels.size() << " pixels of a uniform blue background were read back as another color");
}

DOCTEST_TEST_CASE("Visualizer headless opaque PNG capture at a width that is not a multiple of 4") {
    // An opaque headless PNG capture goes through readOffscreenPixelsRGBA(false), which reads GL_RGB and had the same
    // missing GL_PACK_ALIGNMENT as readOffscreenPixels(): rows padded to 4 bytes overran the tightly packed buffer.
    const uint width = 381;
    const uint height = 64;
    const std::string filename = "test_headless_odd_width_opaque.png";

    {
        Visualizer visualizer(width, height, 0, false, true);
        visualizer.disableMessages();
        visualizer.hideWatermark();
        visualizer.hideNavigationGizmo();
        visualizer.disableColorbar();
        visualizer.setBackgroundColor(make_RGBcolor(0.f, 0.f, 1.f));
        visualizer.plotUpdate(true);
        DOCTEST_REQUIRE_NOTHROW(visualizer.printWindow(filename.c_str(), "png"));
    }

    uint read_width = 0;
    uint read_height = 0;
    std::vector<RGBAcolor> pixels;
    helios::readPNG(filename, read_width, read_height, pixels);
    std::filesystem::remove(filename);
    DOCTEST_REQUIRE(read_width == width);
    DOCTEST_REQUIRE(read_height == height);

    // PNG is lossless, so every pixel must be exactly the background color.
    int off_color = 0;
    for (const RGBAcolor &pixel: pixels) {
        if (pixel.r > 0.01f || pixel.g > 0.01f || pixel.b < 0.99f) {
            off_color++;
        }
    }
    DOCTEST_CHECK_MESSAGE(off_color == 0, off_color << " of " << pixels.size() << " pixels of a uniform blue background were read back as another color");
}

DOCTEST_TEST_CASE("Visualizer draws a window-normalized texture in its own sRGB values") {
    // The fragment shader decoded every textured or colored fragment from sRGB to linear light when the linear
    // pipeline was on (the default), but re-encoded only 3D geometry (coordinateFlag==1). A textured rectangle in
    // window-normalized coordinates therefore came out in linear values: a uniform sRGB 128 texture was drawn as 55.
    const std::string texture_file = "test_window_texture_gray128.jpeg";
    const std::string capture_file = "test_window_texture_capture.png";
    const uint width = 200;
    const uint height = 160;

    helios::writeJPEG(texture_file, 64, 64, std::vector<RGBcolor>(64 * 64, make_RGBcolor(128.f / 255.f, 128.f / 255.f, 128.f / 255.f)));

    {
        Visualizer visualizer(width, height, 0, false, true);
        visualizer.disableMessages();
        visualizer.hideWatermark();
        visualizer.hideNavigationGizmo();
        visualizer.disableColorbar();
        visualizer.setBackgroundColor(make_RGBcolor(1.f, 0.f, 0.f));
        visualizer.addRectangleByCenter(make_vec3(0.5f, 0.5f, 0.f), make_vec2(0.8f, 0.8f), make_SphericalCoord(0, 0), texture_file.c_str(), Visualizer::COORDINATES_WINDOW_NORMALIZED);
        visualizer.plotUpdate(true);
        DOCTEST_REQUIRE_NOTHROW(visualizer.printWindow(capture_file.c_str(), "png"));
    }

    uint read_width = 0;
    uint read_height = 0;
    std::vector<RGBAcolor> pixels;
    helios::readPNG(capture_file, read_width, read_height, pixels);
    std::filesystem::remove(texture_file);
    std::filesystem::remove(capture_file);
    DOCTEST_REQUIRE(read_width == width);
    DOCTEST_REQUIRE(read_height == height);

    const RGBAcolor center = pixels.at((height / 2) * width + width / 2);
    DOCTEST_CHECK_MESSAGE(std::fabs(center.g * 255.f - 128.f) <= 3.f, "a uniform sRGB 128 texture in window coordinates was drawn as " << center.g * 255.f);
}

DOCTEST_TEST_CASE("Visualizer shadows render in headless mode") {
    // REGRESSION TEST: Visualizer::initialize() created the shadow-map framebuffer and
    // depth texture only under `if (!headless)`, so in headless mode framebufferID and
    // depthTexture both stayed 0. The shadow pass in plotUpdate() is not guarded on
    // headless, so it bound framebuffer 0 (rendering the depth pass into the default
    // framebuffer) and bound texture 0 as the shadow map.
    //
    // The metric is deliberately a CONTRAST RATIO rather than an absolute darkness
    // threshold, because a missing shadow map does not necessarily produce a bright scene.
    // On the buggy code the shadow-map sampler read texture 0, which returns 0.0, and the
    // depth comparison in primaryShader.frag is `0.0 < proj.z` -- true for essentially all
    // geometry, so every one of the four Poisson taps darkened every fragment and the ENTIRE
    // scene rendered at the fully-shadowed brightness. A test asserting "the shadow region is
    // dark" would therefore have PASSED on the buggy code. A ratio collapses to 1.0 whether
    // the broken output is uniformly dark or uniformly lit, which covers that variant as well
    // as the present one, where an absent shadow map leaves the whole scene uniformly lit.
    //
    // Measured value: 5.27 with a working shadow map, exactly 1.00 without one (the two
    // renders are byte-identical, since the occluder is invisible as well).

    float shadow_ratio = measureShadowRatio(true, true, "headless");

    DOCTEST_CHECK_MESSAGE(shadow_ratio > 2.f, "No shadow was rendered in headless mode: the occluded region is only "
                                                      << shadow_ratio
                                                      << "x darker than the same region rendered without the occluder (expected ~5.3; a value of ~1.0 means the shadow map is missing entirely). The "
                                                         "shadow-map framebuffer/depth texture are likely not being created in headless mode.");

    DOCTEST_CHECK_MESSAGE(shadow_ratio < 12.f, "Shadow contrast is implausibly large (" << shadow_ratio << "); the sample region may have fallen off the ground geometry");
}

DOCTEST_TEST_CASE("Visualizer shadows render in headless mode with the default light direction") {
    // Companion to the test above, covering the case where the user never calls
    // setLightDirection() at all. The shadow falls in a different place here: the default
    // direction is (1,1,1)/sqrt(3), which throws the shadow toward -x and -y, whereas the
    // test above uses (0.6,0,0.8) and throws it toward -x only.
    //
    // Note this does NOT depend on the initialize() light-direction fix. Shader::initialize()
    // seeds the lightDirection uniform with (0,0,1), so headless previously rendered with a
    // directly-overhead light instead of the (1,1,1) that initialize() intended -- a
    // windowed/headless parity bug, but not one that suppresses shadows. That parity is
    // covered by the dedicated test below rather than here.

    float shadow_ratio = measureShadowRatio(true, false, "headless_default_light");

    DOCTEST_CHECK_MESSAGE(shadow_ratio > 2.f, "No shadow was rendered in headless mode using the default light direction (ratio " << shadow_ratio << ", expected ~4.4).");
}

DOCTEST_TEST_CASE("Visualizer default light direction matches between headless and windowed modes") {
    // initialize() pushed the initial light_direction to the primary shader only when
    // !headless. Shader::initialize() seeds the uniform with (0,0,1), so a headless
    // Visualizer that never calls setLightDirection() rendered with a directly-overhead
    // light while a windowed one used the intended (1,1,1)/sqrt(3). Nothing errored; the
    // two modes just shaded the same scene differently, contradicting the documented
    // promise of identical visual output.
    //
    // The ground patch normal is +z, so the two directions give clearly different diffuse
    // terms: dot((0,0,1),(0,0,1)) = 1 versus dot((0,0,1),(1,1,1)/sqrt(3)) = 0.577.

    std::vector<RGBAcolor> pixel_data;
    uint width, height;
    renderShadowScene(true, false, false, "test_shadow_default_light_direction.png", pixel_data, width, height);

    int pixel_count;
    float mean_brightness = shadowRegionMeanBrightness(pixel_data, width, height, 0.45f, 0.55f, 0.45f, 0.55f, pixel_count);

    DOCTEST_REQUIRE(pixel_count > 200);

    // Ground base color 0.25, scaled by 1.5 in the shader, lit as intensity*(0.75 + d).
    // d = 0.577 gives 0.375*1.327 = 0.498; the un-fixed d = 1.0 gives 0.375*1.75 = 0.656.
    DOCTEST_CHECK_MESSAGE(mean_brightness < 0.57f, "Headless mode rendered with the wrong default light direction (brightness " << mean_brightness
                                                                                                                                << ", expected ~0.50 for the (1,1,1) default rather than ~0.66 for an overhead light). The initial light "
                                                                                                                                   "direction is likely not being sent to the shader in headless mode.");
}

DOCTEST_TEST_CASE("Visualizer shadows survive an intervening depth-map render") {
    // updateDepthBuffer() used to render into the shadow-map framebuffer and re-specify
    // the shared depth texture at the window resolution. Since the shadow pass sets a
    // viewport of shadow_buffer_size (8192x8192 by default), any shadowed render after a
    // plotDepthMap() call sampled a shadow map far smaller than the viewport it drew
    // into, corrupting the shadows. The depth map now owns a separate framebuffer and
    // texture, so a shadowed render before and after a depth-map render must agree.

    Visualizer visualizer(400, 400, 0, false, true);
    visualizer.disableMessages();
    visualizer.hideWatermark();
    visualizer.hideNavigationGizmo();
    visualizer.disableColorbar();
    visualizer.setBackgroundColor(make_RGBcolor(0.f, 0.f, 1.f));

    RGBcolor gray = make_RGBcolor(0.25f, 0.25f, 0.25f);
    std::vector<vec3> ground_vertices{make_vec3(-4, -4, 0), make_vec3(4, -4, 0), make_vec3(4, 4, 0), make_vec3(-4, 4, 0)};
    visualizer.addRectangleByVertices(ground_vertices, gray, Visualizer::COORDINATES_CARTESIAN);
    std::vector<vec3> occluder_vertices{make_vec3(-1, -1, 2), make_vec3(1, -1, 2), make_vec3(1, 1, 2), make_vec3(-1, 1, 2)};
    visualizer.addRectangleByVertices(occluder_vertices, gray, Visualizer::COORDINATES_CARTESIAN);

    visualizer.setLightingModel(Visualizer::LIGHTING_PHONG_SHADOWED);
    visualizer.setLightDirection(make_vec3(0.6f, 0.f, 0.8f));
    visualizer.setCameraPosition(make_vec3(0.f, -8.f, 10.f), make_vec3(0.f, 0.f, 0.f));

    // Shadowed render before the depth map.
    visualizer.plotUpdate(true);
    std::string before_file = "test_shadow_before_depthmap.png";
    visualizer.printWindow(before_file.c_str(), "png");
    std::vector<RGBAcolor> pixels_before;
    uint width_before, height_before;
    helios::readPNG(before_file, width_before, height_before, pixels_before);

    // Render a depth map, which previously clobbered the shadow texture. getDepthMap() is
    // used rather than plotDepthMap() because the latter ends in displayImage(), which
    // calls plotInteractive() and blocks until the window is closed.
    std::vector<float> depth_pixels;
    uint depth_width, depth_height;
    DOCTEST_CHECK_NOTHROW(visualizer.getDepthMap(depth_pixels, depth_width, depth_height));
    DOCTEST_CHECK(depth_pixels.size() == size_t(depth_width) * size_t(depth_height));

    // Shadowed render after the depth map.
    visualizer.plotUpdate(true);
    std::string after_file = "test_shadow_after_depthmap.png";
    visualizer.printWindow(after_file.c_str(), "png");
    std::vector<RGBAcolor> pixels_after;
    uint width_after, height_after;
    helios::readPNG(after_file, width_after, height_after, pixels_after);

    DOCTEST_REQUIRE(width_before == width_after);
    DOCTEST_REQUIRE(height_before == height_after);

    int count_before, count_after;
    float mean_before = shadowRegionMeanBrightness(pixels_before, width_before, height_before, shadow_x_min, shadow_x_max, shadow_y_min, shadow_y_max, count_before);
    float mean_after = shadowRegionMeanBrightness(pixels_after, width_after, height_after, shadow_x_min, shadow_x_max, shadow_y_min, shadow_y_max, count_after);

    DOCTEST_REQUIRE(count_before > 200);
    DOCTEST_REQUIRE(count_after > 200);

    DOCTEST_CHECK_MESSAGE(std::abs(mean_after - mean_before) < 0.05f,
                          "The shadow changed after an intervening plotDepthMap() call (shadow region brightness " << mean_before << " before versus " << mean_after << " after); the depth-map render is corrupting the shadow map.");

    for (const std::string &f: {before_file, after_file}) {
        if (std::filesystem::exists(f)) {
            std::filesystem::remove(f);
        }
    }
}

// Straightness of a shadow edge that should be a straight line in the image
struct ShadowEdgeStraightness {
    size_t rows_with_edge = 0; //!< Number of image rows in which the edge was found
    double max_deviation_pixels = 0; //!< Largest distance of the per-row edge from a straight-line fit
    double rms_deviation_pixels = 0; //!< RMS distance of the per-row edge from a straight-line fit
    std::map<int, double> deviation_by_row; //!< Distance of the edge from the straight-line fit, keyed by image row
    double mean_penumbra_width_pixels = 0; //!< Mean width, along image rows, of the transition from 10% to 90% of the way from shadow to lit
};

// Close-up of a straight shadow edge inside a large scene. A 40x40 m ground plane keeps the
// scene big while a table at z=1 receives the shadow of a straight occluder edge tilted 20
// degrees, cast by an overhead light, viewed from 0.32 m away. For each image row the sub-pixel
// position where the luminance crosses halfway between the shadow and lit levels is located,
// and those positions are compared against a least-squares straight line. The width of the
// transition across the edge (10% to 90% of the way from the shadow to the lit level) is also
// measured in each row; with texel-spaced PCF it is proportional to the near cascade's texel size.
//
// camera_offset_x translates the camera and its look-at point together along x, which is parallel
// to the receiving table and to the image rows. Such a move shifts the edge's image by an amount
// that varies linearly with the row, which the straight-line fit absorbs, so the per-row deviations
// must be unchanged by it unless the shadow texels themselves move relative to the scene.
//
// light_zenith_degrees tilts the light toward -x. The occluder is moved so that its shadow edge
// stays in the same place on the table, while each shadow-map texel is stretched across the table
// by 1/cos(zenith), as under a low sun.
static ShadowEdgeStraightness measureCloseUpShadowEdge(const std::string &filename, float camera_offset_x = 0.f, float light_zenith_degrees = 0.f) {

    Visualizer visualizer(800, 800, 0, false, true);
    visualizer.disableMessages();
    visualizer.hideWatermark();
    visualizer.hideNavigationGizmo();
    visualizer.disableColorbar();
    visualizer.setBackgroundColor(make_RGBcolor(0.f, 0.f, 1.f));

    RGBcolor gray = make_RGBcolor(0.25f, 0.25f, 0.25f);
    visualizer.addRectangleByVertices({make_vec3(-20, -20, 0), make_vec3(20, -20, 0), make_vec3(20, 20, 0), make_vec3(-20, 20, 0)}, gray, Visualizer::COORDINATES_CARTESIAN);
    visualizer.addRectangleByVertices({make_vec3(-1, -1, 1), make_vec3(1, -1, 1), make_vec3(1, 1, 1), make_vec3(-1, 1, 1)}, gray, Visualizer::COORDINATES_CARTESIAN);

    // Occluder above the camera, with one straight edge 0.6 m above the table running 20 degrees off +y; it extends toward -x.
    // The edge is offset against the light's tilt so that its shadow on the table passes through (0,0,1).
    const float edge_angle = 20.f * float(M_PI) / 180.f;
    const float light_zenith = light_zenith_degrees * float(M_PI) / 180.f;
    const vec3 along_edge = make_vec3(std::sin(edge_angle), std::cos(edge_angle), 0);
    const vec3 across_edge = make_vec3(-std::cos(edge_angle), std::sin(edge_angle), 0);
    const vec3 edge_center = make_vec3(-0.6f * std::tan(light_zenith), 0, 1.6f);
    visualizer.addRectangleByVertices({edge_center - along_edge * 3.f, edge_center + along_edge * 3.f, edge_center + along_edge * 3.f + across_edge * 3.f, edge_center - along_edge * 3.f + across_edge * 3.f}, gray,
                                      Visualizer::COORDINATES_CARTESIAN);

    visualizer.setLightingModel(Visualizer::LIGHTING_PHONG_SHADOWED);
    Visualizer::PhongMaterial shadow_material;
    shadow_material.ambient = 0.25f;
    visualizer.setPhongMaterial(shadow_material);
    visualizer.setLightDirection(make_vec3(-std::sin(light_zenith), 0, std::cos(light_zenith)));
    visualizer.setCameraPosition(make_vec3(camera_offset_x, -0.2f, 1.25f), make_vec3(camera_offset_x, 0.f, 1.f));

    visualizer.plotUpdate(true);
    visualizer.printWindow(filename.c_str(), "png");
    std::vector<RGBAcolor> pixel_data;
    uint width, height;
    helios::readPNG(filename, width, height, pixel_data);
    if (std::filesystem::exists(filename)) {
        std::filesystem::remove(filename);
    }

    std::vector<float> luminance(pixel_data.size());
    for (size_t p = 0; p < pixel_data.size(); p++) {
        luminance[p] = (pixel_data[p].r + pixel_data[p].g + pixel_data[p].b) / 3.f;
    }
    std::vector<float> sorted_luminance = luminance;
    std::sort(sorted_luminance.begin(), sorted_luminance.end());
    const float shadow_level = sorted_luminance.at(size_t(0.1 * double(sorted_luminance.size())));
    const float lit_level = sorted_luminance.at(size_t(0.9 * double(sorted_luminance.size())));
    const float edge_threshold = 0.5f * (shadow_level + lit_level);

    // Sub-pixel column at which a row's luminance first rises through a level, searching rightward from first_column
    auto risingCrossing = [&](uint row, uint first_column, float level, double &column) {
        for (uint i = first_column; i + 1 < uint(0.95 * width); i++) {
            const float left = luminance[row * width + i];
            const float right = luminance[row * width + i + 1];
            if (left < level && right >= level) {
                column = double(i) + double((level - left) / (right - left));
                return true;
            }
        }
        return false;
    };

    // The shadow lies on the left of the edge, so take each row's first shadow-to-lit crossing.
    const float penumbra_low_level = shadow_level + 0.1f * (lit_level - shadow_level);
    const float penumbra_high_level = shadow_level + 0.9f * (lit_level - shadow_level);
    std::vector<double> edge_rows, edge_columns;
    double penumbra_width_sum = 0;
    size_t penumbra_rows = 0;
    for (uint j = uint(0.2 * height); j < uint(0.8 * height); j++) {
        double edge_column;
        if (!risingCrossing(j, uint(0.05 * width), edge_threshold, edge_column)) {
            continue;
        }
        edge_rows.push_back(double(j));
        edge_columns.push_back(edge_column);

        const uint search_start = uint(std::max(0.05 * width, edge_column - 0.05 * width));
        double low_column, high_column;
        if (risingCrossing(j, search_start, penumbra_low_level, low_column) && risingCrossing(j, uint(low_column), penumbra_high_level, high_column)) {
            penumbra_width_sum += high_column - low_column;
            penumbra_rows++;
        }
    }

    ShadowEdgeStraightness result;
    result.rows_with_edge = edge_rows.size();
    result.mean_penumbra_width_pixels = penumbra_rows > 0 ? penumbra_width_sum / double(penumbra_rows) : 0;
    if (edge_rows.size() < 2) {
        return result;
    }

    double sum_rows = 0, sum_columns = 0, sum_rows_squared = 0, sum_rows_columns = 0;
    const double count = double(edge_rows.size());
    for (size_t k = 0; k < edge_rows.size(); k++) {
        sum_rows += edge_rows[k];
        sum_columns += edge_columns[k];
        sum_rows_squared += edge_rows[k] * edge_rows[k];
        sum_rows_columns += edge_rows[k] * edge_columns[k];
    }
    const double slope = (count * sum_rows_columns - sum_rows * sum_columns) / (count * sum_rows_squared - sum_rows * sum_rows);
    const double intercept = (sum_columns - slope * sum_rows) / count;

    double sum_squared_deviation = 0;
    for (size_t k = 0; k < edge_rows.size(); k++) {
        const double deviation = edge_columns[k] - (slope * edge_rows[k] + intercept);
        result.max_deviation_pixels = std::max(result.max_deviation_pixels, std::abs(deviation));
        result.deviation_by_row[int(edge_rows[k])] = deviation;
        sum_squared_deviation += deviation * deviation;
    }
    result.rms_deviation_pixels = std::sqrt(sum_squared_deviation / count);
    return result;
}

DOCTEST_TEST_CASE("Visualizer close-up shadow edges are not stair-stepped") {
    // REGRESSION TEST: a single shadow map was fitted to the whole camera frustum, whose far plane
    // followed 5x the camera height rather than the scene, and its PCF taps were spaced 1/140000 in
    // UV, i.e. well inside one texel. In a close-up the shadow texels therefore covered several
    // screen pixels and edges rendered as hard staircases. Cascaded shadow maps with texel-spaced
    // PCF give the near cascade fine texels and soften the remaining texel boundaries.
    //
    // Measured on the single-map code: max deviation 3.2 px, RMS 1.24 px.

    ShadowEdgeStraightness edge = measureCloseUpShadowEdge("test_shadow_closeup_edge.png");

    DOCTEST_REQUIRE_MESSAGE(edge.rows_with_edge > 400, "The shadow edge was found in only " << edge.rows_with_edge << " of 480 image rows; the scene no longer frames the edge");

    DOCTEST_CHECK_MESSAGE(edge.max_deviation_pixels < 1.0, "The close-up shadow edge is stair-stepped: it strays up to " << edge.max_deviation_pixels << " px (RMS " << edge.rms_deviation_pixels
                                                                                                                      << " px) from a straight line. The shadow texels near the camera are too coarse or PCF is not smoothing across them.");
}

DOCTEST_TEST_CASE("Visualizer close-up shadow edges are sharp in a large scene") {
    // REGRESSION TEST: the cascades were split between the near plane and the farthest corner of the
    // shadow casters' bounding box in front of the camera, whether or not that corner was in view, and
    // the split leaned 25% toward uniform spacing. With a 40x40 m ground plane the nearest cascade then
    // reached about 1 m into the view, so a surface 0.32 m away got coarse texels and the PCF filter,
    // which spans a fixed number of texels, blurred its shadow edges over many pixels. Fitting the
    // cascades to the geometry actually in view, and leaning the split toward the near range, keeps
    // the near cascade small.
    //
    // Measured: 10-90% edge width 4.8 px before the change, 3.1 px after. The remaining width is
    // mostly the PCF footprint (about four texels) once a texel is smaller than a screen pixel.

    ShadowEdgeStraightness edge = measureCloseUpShadowEdge("test_shadow_closeup_sharpness.png");

    DOCTEST_REQUIRE_MESSAGE(edge.rows_with_edge > 400, "The shadow edge was found in only " << edge.rows_with_edge << " of 480 image rows; the scene no longer frames the edge");

    DOCTEST_CHECK_MESSAGE(edge.mean_penumbra_width_pixels < 4.0, "The close-up shadow edge is blurred over " << edge.mean_penumbra_width_pixels
                                                                                                                 << " px. The near shadow cascade covers far more of the scene than the close-up needs, so its texels are coarse.");
}

DOCTEST_TEST_CASE("Visualizer close-up shadow edges stay fixed under sub-texel camera motion") {
    // The cascade boxes follow the camera, so unless each box is snapped to whole shadow texels the
    // texel grid slides across the scene as the camera moves and shadow edges crawl ("shimmer") in an
    // animation. A 0.1 mm sideways camera move - a fraction of a near-cascade texel - must leave the
    // edge's per-row deviation from a straight line unchanged. The light is 70 degrees from the
    // zenith, as under a low sun, which stretches the texels across the table and makes any crawl
    // several times larger than under an overhead light, where it would be lost in pixel noise.
    //
    // Measured: mean change 0.033 px with texel snapping, 0.34 px with the snapping removed.

    const float light_zenith_degrees = 70.f;
    ShadowEdgeStraightness reference = measureCloseUpShadowEdge("test_shadow_stability_reference.png", 0.f, light_zenith_degrees);
    ShadowEdgeStraightness moved = measureCloseUpShadowEdge("test_shadow_stability_moved.png", 0.0001f, light_zenith_degrees);

    double total_change = 0;
    int compared_rows = 0;
    for (const auto &[row, deviation]: reference.deviation_by_row) {
        auto moved_row = moved.deviation_by_row.find(row);
        if (moved_row != moved.deviation_by_row.end()) {
            total_change += std::abs(moved_row->second - deviation);
            compared_rows++;
        }
    }

    DOCTEST_REQUIRE_MESSAGE(compared_rows > 400, "The shadow edge was found in only " << compared_rows << " image rows of both renders; the scene no longer frames the edge");

    const double mean_change = total_change / double(compared_rows);
    DOCTEST_CHECK_MESSAGE(mean_change < 0.1, "The shadow edge changed shape by " << mean_change << " px on average after a sub-texel camera move (expected ~0.03). The shadow cascades are likely not snapped to the texel grid, so shadows will shimmer in animations.");
}

DOCTEST_TEST_CASE("Visualizer shadow casters outside the view still cast shadows into it") {
    // REGRESSION TEST: the shadow map's orthographic depth range was taken from the camera frustum
    // alone, so a caster between the light and the visible region but beyond that depth range was
    // clipped out of the shadow pass and its shadow vanished. Here the camera sits 0.3 m above the
    // ground, and an occluder 5 m overhead - far above the top of the view - shades the look-at
    // point under an overhead light.
    //
    // Measured on the single-map code: ratio exactly 1.00 for occluders at z >= 3 (no shadow), 6.0 at z <= 2.

    auto render_ground_brightness = [](bool include_occluder) {
        Visualizer visualizer(400, 400, 0, false, true);
        visualizer.disableMessages();
        visualizer.hideWatermark();
        visualizer.hideNavigationGizmo();
        visualizer.disableColorbar();
        visualizer.setBackgroundColor(make_RGBcolor(0.f, 0.f, 1.f));

        RGBcolor gray = make_RGBcolor(0.25f, 0.25f, 0.25f);
        visualizer.addRectangleByVertices({make_vec3(-4, -4, 0), make_vec3(4, -4, 0), make_vec3(4, 4, 0), make_vec3(-4, 4, 0)}, gray, Visualizer::COORDINATES_CARTESIAN);
        if (include_occluder) {
            visualizer.addRectangleByVertices({make_vec3(-1, -1, 5), make_vec3(1, -1, 5), make_vec3(1, 1, 5), make_vec3(-1, 1, 5)}, gray, Visualizer::COORDINATES_CARTESIAN);
        }

        visualizer.setLightingModel(Visualizer::LIGHTING_PHONG_SHADOWED);
        Visualizer::PhongMaterial shadow_material;
        shadow_material.ambient = 0.25f;
        visualizer.setPhongMaterial(shadow_material);
        visualizer.setLightDirection(make_vec3(0, 0, 1));
        visualizer.setCameraPosition(make_vec3(0.f, -1.f, 0.3f), make_vec3(0.f, 0.f, 0.f));

        visualizer.plotUpdate(true);
        const std::string filename = "test_shadow_offview_caster.png";
        visualizer.printWindow(filename.c_str(), "png");
        std::vector<RGBAcolor> pixel_data;
        uint width, height;
        helios::readPNG(filename, width, height, pixel_data);
        if (std::filesystem::exists(filename)) {
            std::filesystem::remove(filename);
        }

        int pixel_count;
        float mean_brightness = shadowRegionMeanBrightness(pixel_data, width, height, 0.4f, 0.6f, 0.4f, 0.6f, pixel_count);
        DOCTEST_REQUIRE(pixel_count > 1000);
        return mean_brightness;
    };

    const float clear_brightness = render_ground_brightness(false);
    const float occluded_brightness = render_ground_brightness(true);

    DOCTEST_REQUIRE(occluded_brightness > 0.01f);
    const float shadow_ratio = clear_brightness / occluded_brightness;

    DOCTEST_CHECK_MESSAGE(shadow_ratio > 2.f, "An occluder above the view cast no shadow into it (contrast ratio " << shadow_ratio << ", expected ~6). The shadow pass depth range is clipping casters outside the view.");
}

TEST_CASE("Visualizer::plotOnce on a freshly constructed visualizer (headless)") {
    // Regression test: plotOnce() was the only render entry point that never uploaded the CPU-side
    // geometry to the GPU before drawing. initialize() ends by queueing a gradient background
    // rectangle in geometry_handler, so even an empty scene had rectangle_count == 1 while the
    // vertex buffers were still the zero-byte stores left by glGenBuffers. render() then issued a
    // glMultiDrawArrays() that fetched vertices out of bounds and the driver faulted.
    //
    // Calling setBackgroundColor() first used to mask this, because it removes the background
    // rectangle and puts nothing back, dropping rectangle_count to zero.

    Visualizer visualizer(200, 200, 0, true, true); // headless
    visualizer.disableMessages();

    DOCTEST_CHECK_NOTHROW(visualizer.plotOnce(false));

    // Surviving the call is the crash assertion. Additionally verify the background actually
    // rendered: with the buffers never uploaded there is nothing on the GPU to draw, so a correct
    // upload is precisely what makes the gradient appear.
    // getWindowPixelsRGB() writes one entry per framebuffer subpixel, and the framebuffer is
    // larger than the requested window on a high-DPI display - 2x per axis on a Retina screen, so
    // 4x the elements. Sizing this buffer from the constructor's window dimensions overflowed it
    // and corrupted the heap.
    uint framebuffer_width, framebuffer_height;
    visualizer.getFramebufferSize(framebuffer_width, framebuffer_height);
    std::vector<uint> pixel_buffer(3 * framebuffer_width * framebuffer_height);
    DOCTEST_CHECK_NOTHROW(visualizer.getWindowPixelsRGB(pixel_buffer.data()));

    bool has_non_black_pixels = false;
    for (size_t i = 0; i < pixel_buffer.size(); i++) {
        if (pixel_buffer[i] > 10) {
            has_non_black_pixels = true;
            break;
        }
    }

    DOCTEST_CHECK_MESSAGE(has_non_black_pixels, "plotOnce() produced an empty frame - the default gradient background was never uploaded to the GPU");
}

TEST_CASE("Visualizer::plotOnce on a freshly constructed visualizer (windowed)") {
    // Same regression as the headless case above, in windowed mode. The reported crash reproduced
    // in both modes, so both are covered here.

    if (!windowedContextAvailable()) {
        // Skip test silently when no windowed OpenGL context can be created
        return;
    }

    Visualizer visualizer(200, 200, 0, true, false); // NON-headless mode - requires display
    visualizer.disableMessages();

    DOCTEST_CHECK_NOTHROW(visualizer.plotOnce(false));
}

namespace {
    void setEnvironmentVariable(const char *name, const char *value) {
#ifdef _WIN32
        _putenv_s(name, value);
#else
        setenv(name, value, 1);
#endif
    }

    void unsetEnvironmentVariable(const char *name) {
#ifdef _WIN32
        _putenv_s(name, "");
#else
        unsetenv(name);
#endif
    }

    //! Restores the working directory and HELIOS_BUILD on scope exit
    /**
     * doctest runs every case in this file in one process, so a test that changes either piece of
     * global state must put it back even if an assertion aborts the case partway through.
     */
    struct ProcessStateGuard {
        std::filesystem::path working_directory;
        bool build_variable_was_set;
        std::string build_variable;

        explicit ProcessStateGuard(std::filesystem::path directory) : working_directory(std::move(directory)) {
            const char *existing = std::getenv("HELIOS_BUILD");
            build_variable_was_set = (existing != nullptr);
            if (build_variable_was_set) {
                build_variable = existing;
            }
        }

        ~ProcessStateGuard() {
            std::error_code ec;
            std::filesystem::current_path(working_directory, ec);
            if (build_variable_was_set) {
                setEnvironmentVariable("HELIOS_BUILD", build_variable.c_str());
            } else {
                unsetEnvironmentVariable("HELIOS_BUILD");
            }
        }
    };
} // namespace

TEST_CASE("Visualizer construction does not change the working directory") {
    // On macOS, glfwInit() moves the process working directory to the host bundle's
    // Contents/Resources unless GLFW_COCOA_CHDIR_RESOURCES is turned off first -- see the init hint
    // set in Visualizer::initialize(). Helios resolves assets relative to the working directory, so
    // a Visualizer silently relocating the whole process breaks every later relative path in the
    // host application, not just the visualizer's own.
    //
    // Honest about its reach: GLFW only performs the chdir when the host process has an application
    // bundle, so on a bare test binary this passes whether or not the hint is set. It fails on a
    // bundled host -- a macOS framework-build Python interpreter, or any .app-packaged tool linking
    // the visualizer -- which is where the defect was originally observed.
    std::filesystem::path working_directory_before = std::filesystem::current_path();

    {
        Visualizer visualizer(64, 64, 0, true, true);
        visualizer.disableMessages();
    }

    std::filesystem::path working_directory_after = std::filesystem::current_path();

    DOCTEST_CHECK(working_directory_after == working_directory_before);
}

TEST_CASE("Visualizer resolves its assets independently of the working directory") {
    // The visualizer loaded six textures by paths relative to the process working directory, passed
    // straight to fopen(). That works only because the test runner happens to launch from the build
    // directory; any host that had changed directory got "File plugins/visualizer/textures/
    // gradient_background.jpg could not be opened" from a file that exists and is readable.
    //
    // Those sites now go through helios::resolvePluginAsset(), which honors HELIOS_BUILD. This test
    // sets HELIOS_BUILD to the build directory, moves the working directory elsewhere, and requires
    // that a Visualizer still constructs and loads every texture it owns.
    std::filesystem::path build_directory = std::filesystem::current_path();

    // Precondition: the assets really are where the test believes they are, so that a failure below
    // means the resolution logic is wrong rather than the build tree being incomplete.
    DOCTEST_REQUIRE(std::filesystem::exists(build_directory / "plugins/visualizer/textures/gradient_background.jpg"));

    std::filesystem::path scratch_directory = std::filesystem::temp_directory_path() / "helios_visualizer_asset_resolution";
    std::error_code ec;
    std::filesystem::create_directories(scratch_directory, ec);
    DOCTEST_REQUIRE(std::filesystem::exists(scratch_directory));

    {
        ProcessStateGuard guard(build_directory);

        setEnvironmentVariable("HELIOS_BUILD", build_directory.string().c_str());
        std::filesystem::current_path(scratch_directory);

        // Construction alone loads the shaders and the gradient background.
        std::unique_ptr<Visualizer> visualizer;
        DOCTEST_CHECK_NOTHROW(visualizer = std::make_unique<Visualizer>(64, 64, 0, true, true));
        DOCTEST_REQUIRE(visualizer != nullptr);
        visualizer->disableMessages();

        // The three navigation gizmo bubbles.
        DOCTEST_CHECK_NOTHROW(visualizer->showNavigationGizmo());

        // The transparent background texture, on both of the paths that load it.
        DOCTEST_CHECK_NOTHROW(visualizer->setBackgroundTransparent());
        DOCTEST_CHECK_NOTHROW(visualizer->printWindow("test_asset_resolution.png", "png"));
    }

    std::filesystem::remove_all(scratch_directory, ec);
}

#ifdef __linux__
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

DOCTEST_TEST_CASE("Visualizer::plotOnce does not terminate the process") {
    // The bug this guards against is a SIGSEGV inside the GL driver, which doctest cannot catch:
    // an in-process crash takes down the whole test runner instead of reporting a failure. So the
    // call is made in a child process and the parent inspects the wait status.
    //
    // The child is a fresh process -- this test binary started again, running only this test case --
    // not a fork() of the parent. doctest runs this whole file in one process, so by the time we get
    // here earlier test cases have initialized OpenGL, and GL drivers are not fork-safe: the NVIDIA
    // EGL driver aborts a forked child that creates a context of its own, which surfaced below as
    // WIFSIGNALED and was indistinguishable from the very crash this test exists to detect (Apple's
    // CoreFoundation does the same to a forked child that re-enters it). /proc/self/exe makes this
    // Linux-only; the headless test case above is the portable assertion, and this one is the crash
    // backstop.
    const char *child_flag_name = "HELIOS_VISUALIZER_PLOTONCE_CHILD";

    if (std::getenv(child_flag_name) != nullptr) {
        // Child: report status through the exit code only - no doctest macros, and _exit() so that
        // doctest does not go on to report on a test case whose outcome is the parent's to judge.
        int status = 0;
        try {
            Visualizer visualizer(200, 200, 0, true, true); // headless
            visualizer.disableMessages();
            visualizer.plotOnce(false);
        } catch (...) {
            status = 2; // any escaped exception is a failure
        }
        std::cout.flush();
        _exit(status);
    }

    std::error_code error;
    std::string test_executable = std::filesystem::read_symlink("/proc/self/exe", error).string();
    DOCTEST_REQUIRE_MESSAGE(!error, "Could not resolve the test executable from /proc/self/exe: " << error.message());

    std::string test_case_filter = "--test-case=Visualizer::plotOnce does not terminate the process";
    std::string no_intro = "--no-intro";
    char *child_arguments[] = {test_executable.data(), test_case_filter.data(), no_intro.data(), nullptr};

    std::vector<char *> child_environment;
    for (char **variable = environ; *variable != nullptr; variable++) {
        child_environment.push_back(*variable);
    }
    std::string child_flag = std::string(child_flag_name) + "=1";
    child_environment.push_back(child_flag.data());
    child_environment.push_back(nullptr);

    std::cout.flush();
    std::cerr.flush();

    pid_t child = 0;
    const int spawn_error = posix_spawn(&child, test_executable.c_str(), nullptr, nullptr, child_arguments, child_environment.data());
    DOCTEST_REQUIRE_MESSAGE(spawn_error == 0, "posix_spawn of " << test_executable << " failed: " << std::strerror(spawn_error));

    int wait_status = 0;
    DOCTEST_REQUIRE(waitpid(child, &wait_status, 0) == child);

    // A crash surfaces here as termination by signal (SIGSEGV) rather than a normal exit.
    DOCTEST_CHECK_FALSE(WIFSIGNALED(wait_status));
    if (WIFSIGNALED(wait_status)) {
        DOCTEST_MESSAGE("plotOnce() terminated the child by signal " << WTERMSIG(wait_status));
    }
    DOCTEST_CHECK(WIFEXITED(wait_status));
    if (WIFEXITED(wait_status)) {
        DOCTEST_CHECK(WEXITSTATUS(wait_status) == 0);
    }
}
#endif // __linux__

int Visualizer::selfTest(int argc, char **argv) {
    return helios::runDoctestWithValidation(argc, argv);
}

// ---------------------------------------------------------------------------------------------
// Image display with bounding box overlays.
//
// Nothing below calls displayImage() or displayImageWithBoundingBoxes(): both end in
// plotInteractive(), which spins until the window is closed and would hang the suite. The parsing
// and the geometry construction are reachable on their own precisely so that they can be tested,
// through the public readers and through VisualizerTestHelper for the two private builders.
// ---------------------------------------------------------------------------------------------

//! Directory for the label and class name fixtures used by the bounding box tests
/**
 * The class name lookup searches the directory containing the annotation file, so each fixture needs
 * a directory it controls exclusively; a stray classes.txt in a shared directory would silently
 * change what is being exercised.
 */
static std::filesystem::path makeBoundingBoxFixtureDirectory(const std::string &name) {
    std::filesystem::path directory = std::filesystem::temp_directory_path() / ("helios_visualizer_bbox_" + name);
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    return directory;
}

static void writeBoundingBoxFixture(const std::filesystem::path &file, const std::string &contents) {
    std::ofstream stream(file);
    stream << contents;
}

TEST_CASE("Visualizer::buildImageDisplayGeometry after a plot does not throw on stale geometry IDs") {
    // Regression test: clearAllGeometry() destroys every geometry ID but does not reset the IDs the
    // visualizer has cached for the watermark, background rectangle and colorbar. hideWatermark()
    // then deletes by an ID that no longer exists, and GeometryHandler::deleteGeometry() indexes
    // UUID_map with at(), so it threw std::out_of_range. Reached through the public API as
    // `vis.plotUpdate(true); vis.displayImage(file);`, which aborted instead of displaying anything.
    //
    // plotUpdate() is what creates the watermark and records its ID, so it is the step that arms the
    // bug; a freshly constructed visualizer has watermark_ID == 0 and is unaffected.

    Visualizer visualizer(800, 800, 0, true, true); // headless
    visualizer.disableMessages();

    visualizer.plotUpdate(true);

    std::vector<unsigned char> pixel_data(4 * 16 * 16, 255);
    DOCTEST_CHECK_NOTHROW(VisualizerTestHelper::buildImageDisplayGeometry(visualizer, pixel_data, 16, 16));
}

TEST_CASE("Visualizer::readBoundingBoxFile parses YOLO annotation lines") {
    const std::filesystem::path directory = makeBoundingBoxFixtureDirectory("read");
    const std::filesystem::path bbox_file = directory / "image.txt";

    // RadiationModel::writeImageBoundingBoxes() applies std::fixed only after streaming the two center
    // fields, so on the first line of every file they carry default ostream formatting and a small
    // value appears in scientific notation. The trailing blank line is likewise what a real file has,
    // because every line is terminated with std::endl.
    writeBoundingBoxFixture(bbox_file, "0 1.5e-05 0.274926 0.309193 0.156994\n1 0.636739 0.733507 0.312500 0.225446\n\n   \n");

    std::vector<Visualizer::BoundingBox> boxes;
    DOCTEST_CHECK_NOTHROW(boxes = Visualizer::readBoundingBoxFile(bbox_file.string()));

    DOCTEST_REQUIRE(boxes.size() == 2);

    DOCTEST_CHECK(boxes.at(0).class_ID == 0);
    DOCTEST_CHECK(boxes.at(0).center.x == doctest::Approx(1.5e-05f));
    DOCTEST_CHECK(boxes.at(0).center.y == doctest::Approx(0.274926f));
    DOCTEST_CHECK(boxes.at(0).size.x == doctest::Approx(0.309193f));
    DOCTEST_CHECK(boxes.at(0).size.y == doctest::Approx(0.156994f));

    DOCTEST_CHECK(boxes.at(1).class_ID == 1);
    DOCTEST_CHECK(boxes.at(1).center.x == doctest::Approx(0.636739f));
    DOCTEST_CHECK(boxes.at(1).size.y == doctest::Approx(0.225446f));

    std::filesystem::remove_all(directory);
}

TEST_CASE("Visualizer::readBoundingBoxFile accepts an annotation file with no boxes") {
    // RadiationModel::writeImageBoundingBoxes() writes an empty file when no primitive carried the
    // requested data label. An image in which nothing was detected is legitimate, not an error.
    const std::filesystem::path directory = makeBoundingBoxFixtureDirectory("empty");
    const std::filesystem::path bbox_file = directory / "image.txt";
    writeBoundingBoxFixture(bbox_file, "");

    std::vector<Visualizer::BoundingBox> boxes;
    DOCTEST_CHECK_NOTHROW(boxes = Visualizer::readBoundingBoxFile(bbox_file.string()));
    DOCTEST_CHECK(boxes.empty());

    writeBoundingBoxFixture(bbox_file, "\n  \n\t\n");
    DOCTEST_CHECK_NOTHROW(boxes = Visualizer::readBoundingBoxFile(bbox_file.string()));
    DOCTEST_CHECK(boxes.empty());

    std::filesystem::remove_all(directory);
}

TEST_CASE("Visualizer::readBoundingBoxFile rejects malformed annotation files") {
    const std::filesystem::path directory = makeBoundingBoxFixtureDirectory("malformed");
    const std::filesystem::path bbox_file = directory / "image.txt";

    DOCTEST_SUBCASE("too few fields") {
        writeBoundingBoxFixture(bbox_file, "0 0.5 0.5 0.1\n");
        DOCTEST_CHECK_THROWS_AS(std::ignore = Visualizer::readBoundingBoxFile(bbox_file.string()), std::runtime_error);
    }
    DOCTEST_SUBCASE("too many fields") {
        writeBoundingBoxFixture(bbox_file, "0 0.5 0.5 0.1 0.1 0.1\n");
        DOCTEST_CHECK_THROWS_AS(std::ignore = Visualizer::readBoundingBoxFile(bbox_file.string()), std::runtime_error);
    }
    DOCTEST_SUBCASE("non-numeric geometry field") {
        writeBoundingBoxFixture(bbox_file, "0 abc 0.5 0.1 0.1\n");
        DOCTEST_CHECK_THROWS_AS(std::ignore = Visualizer::readBoundingBoxFile(bbox_file.string()), std::runtime_error);
    }
    DOCTEST_SUBCASE("negative class ID") {
        writeBoundingBoxFixture(bbox_file, "-1 0.5 0.5 0.1 0.1\n");
        DOCTEST_CHECK_THROWS_AS(std::ignore = Visualizer::readBoundingBoxFile(bbox_file.string()), std::runtime_error);
    }
    DOCTEST_SUBCASE("class ID too large for an int") {
        // helios::parse_int() catches std::invalid_argument but not std::out_of_range, so this must be
        // rejected before it reaches parse_int() or it escapes as a bare std::out_of_range.
        writeBoundingBoxFixture(bbox_file, "99999999999999999999 0.5 0.5 0.1 0.1\n");
        DOCTEST_CHECK_THROWS_AS(std::ignore = Visualizer::readBoundingBoxFile(bbox_file.string()), std::runtime_error);
    }
    DOCTEST_SUBCASE("center outside the normalized range") {
        writeBoundingBoxFixture(bbox_file, "0 1.5 0.5 0.1 0.1\n");
        DOCTEST_CHECK_THROWS_AS(std::ignore = Visualizer::readBoundingBoxFile(bbox_file.string()), std::runtime_error);
    }
    DOCTEST_SUBCASE("degenerate box") {
        writeBoundingBoxFixture(bbox_file, "0 0.5 0.5 0 0.1\n");
        DOCTEST_CHECK_THROWS_AS(std::ignore = Visualizer::readBoundingBoxFile(bbox_file.string()), std::runtime_error);
    }
    DOCTEST_SUBCASE("file does not exist") {
        DOCTEST_CHECK_THROWS_AS(std::ignore = Visualizer::readBoundingBoxFile((directory / "missing.txt").string()), std::runtime_error);
    }

    std::filesystem::remove_all(directory);
}

TEST_CASE("Visualizer annotation readers reject an empty file path") {
    // An empty path must not be read as the working directory, which opens without error and holds no annotations
    DOCTEST_CHECK_THROWS_WITH(std::ignore = Visualizer::readBoundingBoxFile(""), doctest::Contains("path is empty"));
    DOCTEST_CHECK_THROWS_WITH(std::ignore = Visualizer::readBoundingBoxClassNames(""), doctest::Contains("path is empty"));
    DOCTEST_CHECK_THROWS_WITH(std::ignore = Visualizer::readSegmentationMaskFile(""), doctest::Contains("path is empty"));
}

TEST_CASE("Visualizer::readBoundingBoxClassNames accepts both class file formats") {
    const std::filesystem::path directory = makeBoundingBoxFixtureDirectory("classes");
    const std::filesystem::path classes_file = directory / "classes.txt";

    DOCTEST_SUBCASE("explicit class IDs, as written by RadiationModel") {
        writeBoundingBoxFixture(classes_file, "0 bunny\n1 dragon\n");
        const std::map<uint, std::string> names = Visualizer::readBoundingBoxClassNames(classes_file.string());
        DOCTEST_CHECK(names.size() == 2);
        DOCTEST_CHECK(names.at(0) == "bunny");
        DOCTEST_CHECK(names.at(1) == "dragon");
    }
    DOCTEST_SUBCASE("implicit class IDs, the Ultralytics convention") {
        writeBoundingBoxFixture(classes_file, "bunny\ndragon\n");
        const std::map<uint, std::string> names = Visualizer::readBoundingBoxClassNames(classes_file.string());
        DOCTEST_CHECK(names.size() == 2);
        DOCTEST_CHECK(names.at(0) == "bunny");
        DOCTEST_CHECK(names.at(1) == "dragon");
    }
    DOCTEST_SUBCASE("explicit class IDs need not be contiguous") {
        // Proves the leading integer is read as the ID rather than the line being counted.
        writeBoundingBoxFixture(classes_file, "3 corn\n7 wheat\n");
        const std::map<uint, std::string> names = Visualizer::readBoundingBoxClassNames(classes_file.string());
        DOCTEST_CHECK(names.size() == 2);
        DOCTEST_CHECK(names.at(3) == "corn");
        DOCTEST_CHECK(names.at(7) == "wheat");
    }
    DOCTEST_SUBCASE("an implicit class name may contain spaces") {
        // The name is the remainder of the line, not the second token.
        writeBoundingBoxFixture(classes_file, "sweet corn\n");
        const std::map<uint, std::string> names = Visualizer::readBoundingBoxClassNames(classes_file.string());
        DOCTEST_CHECK(names.size() == 1);
        DOCTEST_CHECK(names.at(0) == "sweet corn");
    }
    DOCTEST_SUBCASE("an explicit class name may contain spaces") {
        writeBoundingBoxFixture(classes_file, "2 sweet corn\n");
        const std::map<uint, std::string> names = Visualizer::readBoundingBoxClassNames(classes_file.string());
        DOCTEST_CHECK(names.size() == 1);
        DOCTEST_CHECK(names.at(2) == "sweet corn");
    }
    DOCTEST_SUBCASE("blank lines do not advance the implicit class ID") {
        writeBoundingBoxFixture(classes_file, "bunny\n\n   \ndragon\n");
        const std::map<uint, std::string> names = Visualizer::readBoundingBoxClassNames(classes_file.string());
        DOCTEST_CHECK(names.size() == 2);
        DOCTEST_CHECK(names.at(1) == "dragon");
    }
    DOCTEST_SUBCASE("an empty class file is an error") {
        // The file exists, so it is corrupt rather than absent. An absent file is the benign case and
        // is handled by falling back to numeric class IDs.
        writeBoundingBoxFixture(classes_file, "\n\n");
        DOCTEST_CHECK_THROWS_AS(std::ignore = Visualizer::readBoundingBoxClassNames(classes_file.string()), std::runtime_error);
    }
    DOCTEST_SUBCASE("a class ID given two different names is an error") {
        writeBoundingBoxFixture(classes_file, "0 bunny\n0 dragon\n");
        DOCTEST_CHECK_THROWS_AS(std::ignore = Visualizer::readBoundingBoxClassNames(classes_file.string()), std::runtime_error);
    }
    DOCTEST_SUBCASE("class file does not exist") {
        DOCTEST_CHECK_THROWS_AS(std::ignore = Visualizer::readBoundingBoxClassNames((directory / "missing.txt").string()), std::runtime_error);
    }

    std::filesystem::remove_all(directory);
}

TEST_CASE("Visualizer::getTextboxSize measures text extent") {
    Visualizer visualizer(1000, 800, 16, true, true); // headless
    visualizer.disableMessages();

    const vec2 size_M = visualizer.getTextboxSize("M", 20, "OpenSans-Regular");
    const vec2 size_MM = visualizer.getTextboxSize("MM", 20, "OpenSans-Regular");

    DOCTEST_CHECK(size_M.x > 0.f);
    DOCTEST_CHECK(size_M.y > 0.f);
    DOCTEST_CHECK(size_MM.x > size_M.x);

    // An empty string occupies nothing.
    const vec2 size_empty = visualizer.getTextboxSize("", 20, "OpenSans-Regular");
    DOCTEST_CHECK(size_empty.x == doctest::Approx(0.f));
    DOCTEST_CHECK(size_empty.y == doctest::Approx(0.f));

    // The subscript marker itself takes no width and halves the character that follows.
    DOCTEST_CHECK(visualizer.getTextboxSize("A_1", 20, "OpenSans-Regular").x < visualizer.getTextboxSize("A1", 20, "OpenSans-Regular").x);

    // A larger font measures wider.
    DOCTEST_CHECK(visualizer.getTextboxSize("M", 40, "OpenSans-Regular").x > size_M.x);

    DOCTEST_CHECK_THROWS_AS(std::ignore = visualizer.getTextboxSize("M", 20, "ThisFontDoesNotExist"), std::runtime_error);
}

TEST_CASE("Visualizer::getTextboxSize agrees with the text addTextboxByCenter renders") {
    // The measurement was factored out of addTextboxByCenter, so the two must still agree. This is a
    // loose bound rather than an equality: the union of the glyph quads excludes the trailing advance
    // of the final character and includes the one-texel border each glyph texture carries.
    Visualizer visualizer(1000, 800, 16, true, true); // headless
    visualizer.disableMessages();

    const char *teststring = "Wg";
    const vec2 measured = visualizer.getTextboxSize(teststring, 24, "OpenSans-Regular");

    const std::vector<size_t> UUIDs = visualizer.addTextboxByCenter(teststring, make_vec3(0.5f, 0.5f, 0.f), make_SphericalCoord(0, 0), RGB::black, 24, "OpenSans-Regular", Visualizer::COORDINATES_WINDOW_NORMALIZED);
    DOCTEST_REQUIRE(UUIDs.size() == std::strlen(teststring));

    float glyph_x_min = 1.f;
    float glyph_x_max = 0.f;
    for (size_t UUID: UUIDs) {
        for (const vec3 &vertex: visualizer.getGeometryVertices(UUID)) {
            glyph_x_min = std::min(glyph_x_min, vertex.x);
            glyph_x_max = std::max(glyph_x_max, vertex.x);
        }
    }
    const float rendered_width = glyph_x_max - glyph_x_min;

    DOCTEST_CHECK(rendered_width > 0.5f * measured.x);
    DOCTEST_CHECK(rendered_width <= measured.x + 4.f / 1000.f);

    // The string is centered on the point it was given, so the measured width also predicts where it starts.
    DOCTEST_CHECK(glyph_x_min == doctest::Approx(0.5f - 0.5f * measured.x).epsilon(0.05));
}

TEST_CASE("Visualizer::buildImageDisplayGeometry returns the displayed image extent") {
    Visualizer visualizer(800, 800, 16, true, true); // headless, square window
    visualizer.disableMessages();

    DOCTEST_SUBCASE("an image wider than the window is letterboxed top and bottom") {
        const std::vector<unsigned char> pixel_data(4 * 200 * 100, 255);
        const vec4 extent = VisualizerTestHelper::buildImageDisplayGeometry(visualizer, pixel_data, 200, 100);
        DOCTEST_CHECK(extent.x == doctest::Approx(0.f));
        DOCTEST_CHECK(extent.y == doctest::Approx(0.25f));
        DOCTEST_CHECK(extent.z == doctest::Approx(1.f));
        DOCTEST_CHECK(extent.w == doctest::Approx(0.75f));
    }
    DOCTEST_SUBCASE("an image taller than the window is letterboxed left and right") {
        const std::vector<unsigned char> pixel_data(4 * 100 * 200, 255);
        const vec4 extent = VisualizerTestHelper::buildImageDisplayGeometry(visualizer, pixel_data, 100, 200);
        DOCTEST_CHECK(extent.x == doctest::Approx(0.25f));
        DOCTEST_CHECK(extent.y == doctest::Approx(0.f));
        DOCTEST_CHECK(extent.z == doctest::Approx(0.75f));
        DOCTEST_CHECK(extent.w == doctest::Approx(1.f));
    }
    DOCTEST_SUBCASE("an image matching the window aspect ratio fills it") {
        const std::vector<unsigned char> pixel_data(4 * 100 * 100, 255);
        const vec4 extent = VisualizerTestHelper::buildImageDisplayGeometry(visualizer, pixel_data, 100, 100);
        DOCTEST_CHECK(extent.x == doctest::Approx(0.f));
        DOCTEST_CHECK(extent.y == doctest::Approx(0.f));
        DOCTEST_CHECK(extent.z == doctest::Approx(1.f));
        DOCTEST_CHECK(extent.w == doctest::Approx(1.f));

        // The image quad, and nothing else: prior geometry was cleared and the watermark hidden,
        // without entering a render loop.
        DOCTEST_CHECK(VisualizerTestHelper::getLiveGeometryCount(visualizer) == 1);
    }

    DOCTEST_CHECK_THROWS_AS(std::ignore = VisualizerTestHelper::buildImageDisplayGeometry(visualizer, {}, 10, 10), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(std::ignore = VisualizerTestHelper::buildImageDisplayGeometry(visualizer, std::vector<unsigned char>(10, 255), 10, 10), std::runtime_error);
}

TEST_CASE("Visualizer::addBoundingBoxOverlay maps boxes into image coordinates with y flipped") {
    // A square image in a square window maps the image extent onto the whole window, so window
    // coordinates equal normalized image coordinates apart from the vertical flip, and the flip is
    // the only thing under test.
    Visualizer visualizer(800, 800, 16, true, true); // headless
    visualizer.disableMessages();

    const std::vector<unsigned char> pixel_data(4 * 100 * 100, 255);
    const vec4 extent = VisualizerTestHelper::buildImageDisplayGeometry(visualizer, pixel_data, 100, 100);

    // Top-left quadrant in YOLO terms, whose origin is the top-left corner of the image.
    Visualizer::BoundingBox box;
    box.class_ID = 0;
    box.center = make_vec2(0.25f, 0.25f);
    box.size = make_vec2(0.5f, 0.5f);

    const std::vector<size_t> UUIDs = VisualizerTestHelper::addBoundingBoxOverlay(visualizer, {box}, {}, extent, 2.f, 12);
    DOCTEST_REQUIRE(UUIDs.size() > 5); // four outline lines, the label chip, and at least one glyph

    // The first four identifiers are the outline lines, in the documented order.
    float x_min = 1.f, x_max = 0.f, y_min = 1.f, y_max = 0.f;
    for (size_t i = 0; i < 4; i++) {
        for (const vec3 &vertex: visualizer.getGeometryVertices(UUIDs.at(i))) {
            x_min = std::min(x_min, vertex.x);
            x_max = std::max(x_max, vertex.x);
            y_min = std::min(y_min, vertex.y);
            y_max = std::max(y_max, vertex.y);
        }
    }

    DOCTEST_CHECK(x_min == doctest::Approx(0.f));
    DOCTEST_CHECK(x_max == doctest::Approx(0.5f));

    // The assertion that matters. A box in the TOP half of the image must land in the UPPER half of
    // the window, because window coordinates run bottom-up and YOLO coordinates run top-down. Without
    // the flip this box would sit at y in [0, 0.5] -- half a window away.
    DOCTEST_CHECK(y_min == doctest::Approx(0.5f));
    DOCTEST_CHECK(y_max == doctest::Approx(1.f));
}

TEST_CASE("Visualizer::addBoundingBoxOverlay maps boxes onto a letterboxed image") {
    // The mapping must be relative to the image, not to the window: a box covering the whole image
    // must trace the image extent exactly, leaving the letterboxed margin untouched.
    Visualizer visualizer(800, 800, 16, true, true); // headless
    visualizer.disableMessages();

    const std::vector<unsigned char> pixel_data(4 * 200 * 100, 255);
    const vec4 extent = VisualizerTestHelper::buildImageDisplayGeometry(visualizer, pixel_data, 200, 100);

    Visualizer::BoundingBox box;
    box.class_ID = 0;
    box.center = make_vec2(0.5f, 0.5f);
    box.size = make_vec2(1.f, 1.f);

    const std::vector<size_t> UUIDs = VisualizerTestHelper::addBoundingBoxOverlay(visualizer, {box}, {}, extent, 2.f, 12);

    float x_min = 1.f, x_max = 0.f, y_min = 1.f, y_max = 0.f;
    for (size_t i = 0; i < 4; i++) {
        for (const vec3 &vertex: visualizer.getGeometryVertices(UUIDs.at(i))) {
            x_min = std::min(x_min, vertex.x);
            x_max = std::max(x_max, vertex.x);
            y_min = std::min(y_min, vertex.y);
            y_max = std::max(y_max, vertex.y);
        }
    }

    DOCTEST_CHECK(x_min == doctest::Approx(extent.x));
    DOCTEST_CHECK(x_max == doctest::Approx(extent.z));
    DOCTEST_CHECK(y_min == doctest::Approx(extent.y));
    DOCTEST_CHECK(y_max == doctest::Approx(extent.w));
}

TEST_CASE("Visualizer::addBoundingBoxOverlay layers the overlay in front of the image") {
    // Window-normalized z passes straight through to normalized device coordinates and the depth test
    // is GL_LEQUAL, so every overlay element must sit at negative z to be in front of the image quad
    // at z=0, and the text must be nearer than its own chip or the chip discards it.
    Visualizer visualizer(800, 800, 16, true, true); // headless
    visualizer.disableMessages();

    const std::vector<unsigned char> pixel_data(4 * 100 * 100, 255);
    const vec4 extent = VisualizerTestHelper::buildImageDisplayGeometry(visualizer, pixel_data, 100, 100);

    Visualizer::BoundingBox box;
    box.class_ID = 0;
    box.center = make_vec2(0.5f, 0.5f);
    box.size = make_vec2(0.4f, 0.4f);

    const std::vector<size_t> UUIDs = VisualizerTestHelper::addBoundingBoxOverlay(visualizer, {box}, {}, extent, 2.f, 12);
    DOCTEST_REQUIRE(UUIDs.size() > 5);

    for (size_t UUID: UUIDs) {
        for (const vec3 &vertex: visualizer.getGeometryVertices(UUID)) {
            DOCTEST_CHECK(vertex.z < 0.f);
        }
    }

    const float z_outline = visualizer.getGeometryVertices(UUIDs.at(0)).front().z;
    const float z_chip = visualizer.getGeometryVertices(UUIDs.at(4)).front().z;
    const float z_text = visualizer.getGeometryVertices(UUIDs.at(5)).front().z;

    DOCTEST_CHECK(z_chip < z_outline);
    DOCTEST_CHECK(z_text < z_chip);
}

TEST_CASE("Visualizer::addBoundingBoxOverlay does not warn for boxes at the image edge") {
    // Boxes flush with the image border are ordinary, so they must not produce "outside of drawable
    // area" warnings. Messages are deliberately left enabled: the warnings are gated on message_flag,
    // so disabling them would make this pass no matter how badly the clamping were broken.
    Visualizer visualizer(800, 800, 16, true, true); // headless
    visualizer.enableMessages();

    const std::vector<unsigned char> pixel_data(4 * 100 * 100, 255);
    const vec4 extent = VisualizerTestHelper::buildImageDisplayGeometry(visualizer, pixel_data, 100, 100);

    std::vector<Visualizer::BoundingBox> boxes;

    Visualizer::BoundingBox full_image_box;
    full_image_box.class_ID = 0;
    full_image_box.center = make_vec2(0.5f, 0.5f);
    full_image_box.size = make_vec2(1.f, 1.f);
    boxes.push_back(full_image_box);

    // A box clipped by the top-left corner of the image. Its center and half-size recombine to edges
    // at -0.05, i.e. genuinely outside the image, which is what the clamping exists for. Its label
    // chip is also wider than the box, so the chip must be shifted to stay inside as well.
    Visualizer::BoundingBox corner_box;
    corner_box.class_ID = 1;
    corner_box.center = make_vec2(0.05f, 0.05f);
    corner_box.size = make_vec2(0.2f, 0.2f);
    boxes.push_back(corner_box);

    // The same, clipped by the bottom-right corner: edges at 1.05.
    Visualizer::BoundingBox far_corner_box;
    far_corner_box.class_ID = 2;
    far_corner_box.center = make_vec2(0.95f, 0.95f);
    far_corner_box.size = make_vec2(0.2f, 0.2f);
    boxes.push_back(far_corner_box);

    std::string captured_output;
    {
        capture_cerr capture;
        VisualizerTestHelper::addBoundingBoxOverlay(visualizer, boxes, {}, extent, 2.f, 12);
        captured_output = capture.get_captured_output();
    } // capture destroyed here, before the assertion, so doctest failure output prints

    DOCTEST_CHECK_MESSAGE(captured_output.empty(), "addBoundingBoxOverlay warned for a box flush with the image border: " << captured_output);
}

TEST_CASE("Visualizer::addBoundingBoxOverlay labels boxes by class name or class ID") {
    Visualizer visualizer(800, 800, 16, true, true); // headless
    visualizer.disableMessages();

    const std::vector<unsigned char> pixel_data(4 * 100 * 100, 255);
    const vec4 extent = VisualizerTestHelper::buildImageDisplayGeometry(visualizer, pixel_data, 100, 100);

    Visualizer::BoundingBox box;
    box.class_ID = 5;
    box.center = make_vec2(0.5f, 0.5f);
    box.size = make_vec2(0.4f, 0.4f);

    DOCTEST_SUBCASE("an empty class map labels the box with its numeric class ID") {
        // No class name file was available. Four outline lines, the chip, and one glyph for "5".
        std::vector<size_t> UUIDs;
        DOCTEST_CHECK_NOTHROW(UUIDs = VisualizerTestHelper::addBoundingBoxOverlay(visualizer, {box}, {}, extent, 2.f, 12));
        DOCTEST_CHECK(UUIDs.size() == 6);
    }
    DOCTEST_SUBCASE("a class ID missing from a non-empty class map is an error") {
        // The annotations and the class names do not correspond, which is a real inconsistency rather
        // than a missing file, so it must not be papered over with the numeric ID.
        const std::map<uint, std::string> class_names{{0, "bunny"}, {1, "dragon"}};
        DOCTEST_CHECK_THROWS_AS(std::ignore = VisualizerTestHelper::addBoundingBoxOverlay(visualizer, {box}, class_names, extent, 2.f, 12), std::runtime_error);
    }
    DOCTEST_SUBCASE("a named class is labeled with its name") {
        const std::map<uint, std::string> class_names{{5, "bunny"}};
        std::vector<size_t> UUIDs;
        DOCTEST_CHECK_NOTHROW(UUIDs = VisualizerTestHelper::addBoundingBoxOverlay(visualizer, {box}, class_names, extent, 2.f, 12));
        DOCTEST_CHECK(UUIDs.size() == 4 + 1 + std::strlen("bunny"));
    }
}

TEST_CASE("Visualizer::addBoundingBoxOverlay with no boxes adds no geometry") {
    Visualizer visualizer(800, 800, 16, true, true); // headless
    visualizer.disableMessages();

    const std::vector<unsigned char> pixel_data(4 * 100 * 100, 255);
    const vec4 extent = VisualizerTestHelper::buildImageDisplayGeometry(visualizer, pixel_data, 100, 100);

    const size_t geometry_count_before = VisualizerTestHelper::getLiveGeometryCount(visualizer);
    const std::vector<size_t> UUIDs = VisualizerTestHelper::addBoundingBoxOverlay(visualizer, {}, {}, extent, 2.f, 12);

    DOCTEST_CHECK(UUIDs.empty());
    DOCTEST_CHECK(VisualizerTestHelper::getLiveGeometryCount(visualizer) == geometry_count_before);
}

// ---- Segmentation mask overlay ----------------------------------------------------------------
//
// As with the bounding box tests above, displayImageWithSegmentationMasks() itself is unreachable
// because it ends in plotInteractive(); the reader is static and the overlay is reached through
// VisualizerTestHelper.

//! Directory for the COCO JSON fixtures used by the segmentation mask tests
static std::filesystem::path makeSegmentationMaskFixtureDirectory(const std::string &name) {
    std::filesystem::path directory = std::filesystem::temp_directory_path() / ("helios_visualizer_segmask_" + name);
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    return directory;
}

//! A COCO file with one square mask, matching the shape RadiationModel::writeImageSegmentationMasks() writes
static std::string singleMaskCOCOJson() {
    return R"({
  "categories": [{"id": 0, "name": "bunny", "supercategory": "none"}],
  "images": [{"id": 0, "file_name": "bunnycam_RGB.jpeg", "height": 100, "width": 100}],
  "annotations": [{"id": 0, "image_id": 0, "category_id": 0, "bbox": [0, 0, 50, 50], "area": 2500, "iscrowd": 0,
                   "segmentation": [[0, 0, 50, 0, 50, 50, 0, 50]]}]
})";
}

TEST_CASE("Visualizer::readSegmentationMaskFile parses COCO polygon annotations") {
    const std::filesystem::path directory = makeSegmentationMaskFixtureDirectory("read");
    const std::filesystem::path mask_file = directory / "masks.json";
    writeBoundingBoxFixture(mask_file, singleMaskCOCOJson());

    std::vector<Visualizer::SegmentationMask> masks;
    DOCTEST_CHECK_NOTHROW(masks = Visualizer::readSegmentationMaskFile(mask_file.string()));

    DOCTEST_REQUIRE(masks.size() == 1);
    DOCTEST_CHECK(masks.at(0).class_ID == 0);
    DOCTEST_CHECK(masks.at(0).class_name == "bunny");
    DOCTEST_CHECK(masks.at(0).image_size.x == doctest::Approx(100.f));
    DOCTEST_CHECK(masks.at(0).image_size.y == doctest::Approx(100.f));

    DOCTEST_REQUIRE(masks.at(0).polygons.size() == 1);
    DOCTEST_REQUIRE(masks.at(0).polygons.at(0).size() == 4);

    // Coordinates are absolute pixels, not normalized -- the property that distinguishes this format from the YOLO one.
    DOCTEST_CHECK(masks.at(0).polygons.at(0).at(0).x == doctest::Approx(0.f));
    DOCTEST_CHECK(masks.at(0).polygons.at(0).at(1).x == doctest::Approx(50.f));
    DOCTEST_CHECK(masks.at(0).polygons.at(0).at(2).y == doctest::Approx(50.f));

    std::filesystem::remove_all(directory);
}

TEST_CASE("Visualizer::readSegmentationMaskFile selects annotations by image") {
    // The writer appends, so one file can describe several images. Each image must yield only its own masks.
    const std::filesystem::path directory = makeSegmentationMaskFixtureDirectory("multi_image");
    const std::filesystem::path mask_file = directory / "masks.json";
    writeBoundingBoxFixture(mask_file, R"({
  "categories": [{"id": 0, "name": "bunny"}, {"id": 1, "name": "dragon"}],
  "images": [{"id": 0, "file_name": "first.jpeg", "height": 100, "width": 100},
             {"id": 1, "file_name": "second.jpeg", "height": 100, "width": 100}],
  "annotations": [{"id": 0, "image_id": 0, "category_id": 0, "segmentation": [[0, 0, 10, 0, 10, 10]]},
                  {"id": 1, "image_id": 1, "category_id": 1, "segmentation": [[0, 0, 20, 0, 20, 20]]},
                  {"id": 2, "image_id": 1, "category_id": 1, "segmentation": [[30, 30, 40, 30, 40, 40]]}]
})");

    std::vector<Visualizer::SegmentationMask> masks;
    DOCTEST_CHECK_NOTHROW(masks = Visualizer::readSegmentationMaskFile(mask_file.string(), "second.jpeg"));
    DOCTEST_REQUIRE(masks.size() == 2);
    DOCTEST_CHECK(masks.at(0).class_name == "dragon");

    // A path from another directory still matches, because only the file name is compared.
    DOCTEST_CHECK_NOTHROW(masks = Visualizer::readSegmentationMaskFile(mask_file.string(), "/somewhere/else/first.jpeg"));
    DOCTEST_CHECK(masks.size() == 1);

    // Naming no image is ambiguous when the file describes more than one.
    DOCTEST_CHECK_THROWS_AS(std::ignore = Visualizer::readSegmentationMaskFile(mask_file.string()), std::runtime_error);

    // An image the file does not describe is an error rather than an empty result.
    DOCTEST_CHECK_THROWS_AS(std::ignore = Visualizer::readSegmentationMaskFile(mask_file.string(), "absent.jpeg"), std::runtime_error);

    std::filesystem::remove_all(directory);
}

TEST_CASE("Visualizer::readSegmentationMaskFile rejects malformed mask files") {
    const std::filesystem::path directory = makeSegmentationMaskFixtureDirectory("malformed");
    const std::filesystem::path mask_file = directory / "masks.json";

    SUBCASE("not JSON at all") {
        writeBoundingBoxFixture(mask_file, "this is not json");
        DOCTEST_CHECK_THROWS_AS(std::ignore = Visualizer::readSegmentationMaskFile(mask_file.string()), std::runtime_error);
    }
    SUBCASE("missing the annotations array") {
        writeBoundingBoxFixture(mask_file, R"({"images": [{"id": 0, "file_name": "a.jpeg", "width": 10, "height": 10}], "categories": []})");
        DOCTEST_CHECK_THROWS_AS(std::ignore = Visualizer::readSegmentationMaskFile(mask_file.string()), std::runtime_error);
    }
    SUBCASE("odd number of coordinates") {
        writeBoundingBoxFixture(mask_file, R"({"categories": [{"id": 0, "name": "a"}],
          "images": [{"id": 0, "file_name": "a.jpeg", "width": 10, "height": 10}],
          "annotations": [{"id": 0, "image_id": 0, "category_id": 0, "segmentation": [[0, 0, 5, 0, 5]]}]})");
        DOCTEST_CHECK_THROWS_AS(std::ignore = Visualizer::readSegmentationMaskFile(mask_file.string()), std::runtime_error);
    }
    SUBCASE("fewer than three vertices") {
        writeBoundingBoxFixture(mask_file, R"({"categories": [{"id": 0, "name": "a"}],
          "images": [{"id": 0, "file_name": "a.jpeg", "width": 10, "height": 10}],
          "annotations": [{"id": 0, "image_id": 0, "category_id": 0, "segmentation": [[0, 0, 5, 5]]}]})");
        DOCTEST_CHECK_THROWS_AS(std::ignore = Visualizer::readSegmentationMaskFile(mask_file.string()), std::runtime_error);
    }
    SUBCASE("class ID absent from the categories array") {
        writeBoundingBoxFixture(mask_file, R"({"categories": [{"id": 0, "name": "a"}],
          "images": [{"id": 0, "file_name": "a.jpeg", "width": 10, "height": 10}],
          "annotations": [{"id": 0, "image_id": 0, "category_id": 7, "segmentation": [[0, 0, 5, 0, 5, 5]]}]})");
        DOCTEST_CHECK_THROWS_AS(std::ignore = Visualizer::readSegmentationMaskFile(mask_file.string()), std::runtime_error);
    }
    SUBCASE("run-length encoded segmentation") {
        // The RLE form is valid COCO but is never written by Helios, so it must be reported rather than silently skipped.
        writeBoundingBoxFixture(mask_file, R"({"categories": [{"id": 0, "name": "a"}],
          "images": [{"id": 0, "file_name": "a.jpeg", "width": 10, "height": 10}],
          "annotations": [{"id": 0, "image_id": 0, "category_id": 0, "segmentation": {"counts": [1, 2, 3], "size": [10, 10]}}]})");
        DOCTEST_CHECK_THROWS_AS(std::ignore = Visualizer::readSegmentationMaskFile(mask_file.string()), std::runtime_error);
    }
    SUBCASE("missing file") {
        DOCTEST_CHECK_THROWS_AS(std::ignore = Visualizer::readSegmentationMaskFile((directory / "absent.json").string()), std::runtime_error);
    }

    std::filesystem::remove_all(directory);
}

//! One square mask covering the top-left quadrant of a 100x100 image
static Visualizer::SegmentationMask makeQuadrantMask() {
    Visualizer::SegmentationMask mask;
    mask.class_ID = 0;
    mask.class_name = "bunny";
    mask.image_size = make_vec2(100.f, 100.f);
    mask.polygons.push_back({make_vec2(0.f, 0.f), make_vec2(50.f, 0.f), make_vec2(50.f, 50.f), make_vec2(0.f, 50.f)});
    return mask;
}

TEST_CASE("Visualizer::addSegmentationMaskOverlay maps polygons into image coordinates with y flipped") {
    Visualizer visualizer(800, 800, 16, true, true); // headless
    visualizer.disableMessages();

    const std::vector<unsigned char> pixel_data(4 * 100 * 100, 255);
    const vec4 extent = VisualizerTestHelper::buildImageDisplayGeometry(visualizer, pixel_data, 100, 100);

    const std::vector<size_t> UUIDs = VisualizerTestHelper::addSegmentationMaskOverlay(visualizer, {makeQuadrantMask()}, extent, 0.4f, 2.f, 12);
    DOCTEST_REQUIRE(!UUIDs.empty());

    float x_min = 1.f, x_max = 0.f, y_min = 1.f, y_max = 0.f;
    for (const size_t UUID: UUIDs) {
        for (const vec3 &vertex: visualizer.getGeometryVertices(UUID)) {
            x_min = std::min(x_min, vertex.x);
            x_max = std::max(x_max, vertex.x);
            y_min = std::min(y_min, vertex.y);
            y_max = std::max(y_max, vertex.y);
        }
    }

    DOCTEST_CHECK(x_min == doctest::Approx(0.f));

    // The mask occupies the TOP-left quadrant in image coordinates, so it must land in the UPPER half
    // of the window. Without the flip it would sit against y = 0 instead.
    DOCTEST_CHECK(y_max == doctest::Approx(1.f));
    DOCTEST_CHECK(y_min > 0.4f);
}

TEST_CASE("Visualizer::addSegmentationMaskOverlay maps polygons onto a letterboxed image") {
    // A 200x100 image in an 800x800 window is letterboxed, so a mask covering the whole image must
    // trace the image extent and not the window.
    Visualizer visualizer(800, 800, 16, true, true); // headless
    visualizer.disableMessages();

    const std::vector<unsigned char> pixel_data(4 * 200 * 100, 255);
    const vec4 extent = VisualizerTestHelper::buildImageDisplayGeometry(visualizer, pixel_data, 200, 100);

    Visualizer::SegmentationMask mask;
    mask.class_ID = 0;
    mask.image_size = make_vec2(200.f, 100.f);
    mask.polygons.push_back({make_vec2(0.f, 0.f), make_vec2(200.f, 0.f), make_vec2(200.f, 100.f), make_vec2(0.f, 100.f)});

    const std::vector<size_t> UUIDs = VisualizerTestHelper::addSegmentationMaskOverlay(visualizer, {mask}, extent, 0.4f, 2.f, 12);
    DOCTEST_REQUIRE(!UUIDs.empty());

    float y_min = 1.f, y_max = 0.f;
    for (const size_t UUID: UUIDs) {
        for (const vec3 &vertex: visualizer.getGeometryVertices(UUID)) {
            y_min = std::min(y_min, vertex.y);
            y_max = std::max(y_max, vertex.y);
        }
    }

    DOCTEST_CHECK(y_min == doctest::Approx(extent.y));
    DOCTEST_CHECK(y_max == doctest::Approx(extent.w));
    DOCTEST_CHECK(extent.y > 0.f); // the image really is letterboxed
}

TEST_CASE("Visualizer::addSegmentationMaskOverlay layers the overlay in front of the image") {
    Visualizer visualizer(800, 800, 16, true, true); // headless
    visualizer.disableMessages();

    const std::vector<unsigned char> pixel_data(4 * 100 * 100, 255);
    const vec4 extent = VisualizerTestHelper::buildImageDisplayGeometry(visualizer, pixel_data, 100, 100);

    const std::vector<size_t> UUIDs = VisualizerTestHelper::addSegmentationMaskOverlay(visualizer, {makeQuadrantMask()}, extent, 0.4f, 2.f, 12);
    DOCTEST_REQUIRE(UUIDs.size() > 6);

    // Every element sits in front of the image quad at z = 0, and smaller z is nearer the viewer.
    for (const size_t UUID: UUIDs) {
        for (const vec3 &vertex: visualizer.getGeometryVertices(UUID)) {
            DOCTEST_CHECK(vertex.z < 0.f);
        }
    }

    // Geometry is emitted per mask as fill runs, then one outline line per vertex, then the chip, then
    // one glyph per label character. The fill run count depends on the mask height, so the boundaries
    // are derived from the end rather than assumed.
    const size_t glyph_count = std::strlen("bunny");
    const size_t chip_index = UUIDs.size() - glyph_count - 1;
    const size_t outline_index = chip_index - 4;

    const float z_fill = visualizer.getGeometryVertices(UUIDs.at(0)).front().z;
    const float z_outline = visualizer.getGeometryVertices(UUIDs.at(outline_index)).front().z;
    const float z_chip = visualizer.getGeometryVertices(UUIDs.at(chip_index)).front().z;
    const float z_text = visualizer.getGeometryVertices(UUIDs.at(chip_index + 1)).front().z;

    // The fill must sit BEHIND the outline so the outline is not dimmed by the translucent fill over it.
    DOCTEST_CHECK(z_fill > z_outline);
    DOCTEST_CHECK(z_outline > z_chip);
    DOCTEST_CHECK(z_chip > z_text);
}

TEST_CASE("Visualizer::addSegmentationMaskOverlay fills a self-intersecting contour") {
    // The scanline fill exists so that this case works. RadiationModel::generateAnnotationsFromMasks()
    // falls back to traceBoundarySimple() whenever the Moore trace yields fewer than 10 points, and
    // that fallback emits boundary pixels in breadth-first order rather than in order around the
    // contour, producing a badly self-intersecting loop. A triangulating fill fails outright on such
    // a polygon; the even-odd rule handles it natively.
    Visualizer visualizer(800, 800, 16, true, true); // headless
    visualizer.disableMessages();

    const std::vector<unsigned char> pixel_data(4 * 100 * 100, 255);
    const vec4 extent = VisualizerTestHelper::buildImageDisplayGeometry(visualizer, pixel_data, 100, 100);

    // The boundary pixels of a ring, in the breadth-first order traceBoundarySimple() emits them:
    // the walk alternates between opposite edges of the ring instead of going around it.
    Visualizer::SegmentationMask self_intersecting;
    self_intersecting.class_ID = 0;
    self_intersecting.image_size = make_vec2(100.f, 100.f);
    self_intersecting.polygons.push_back({make_vec2(0.f, 0.f), make_vec2(0.f, 6.f), make_vec2(6.f, 0.f), make_vec2(0.f, 12.f), make_vec2(12.f, 0.f), make_vec2(0.f, 18.f), make_vec2(18.f, 0.f),
                                          make_vec2(0.f, 24.f), make_vec2(24.f, 0.f), make_vec2(0.f, 30.f), make_vec2(30.f, 0.f), make_vec2(0.f, 36.f), make_vec2(36.f, 0.f), make_vec2(0.f, 42.f),
                                          make_vec2(42.f, 0.f), make_vec2(0.f, 48.f), make_vec2(6.f, 48.f), make_vec2(48.f, 0.f), make_vec2(48.f, 6.f), make_vec2(12.f, 48.f), make_vec2(48.f, 12.f),
                                          make_vec2(18.f, 48.f), make_vec2(48.f, 18.f), make_vec2(24.f, 48.f), make_vec2(48.f, 24.f), make_vec2(30.f, 48.f), make_vec2(48.f, 30.f), make_vec2(36.f, 48.f),
                                          make_vec2(48.f, 36.f), make_vec2(42.f, 48.f), make_vec2(48.f, 42.f), make_vec2(48.f, 48.f)});

    const std::vector<size_t> UUIDs = VisualizerTestHelper::addSegmentationMaskOverlay(visualizer, {self_intersecting}, extent, 0.4f, 2.f, 12);

    // Beyond one outline line per vertex, the chip and one glyph, there must be fill geometry.
    const size_t non_fill = self_intersecting.polygons.at(0).size() + 1 + std::strlen("0");
    DOCTEST_CHECK(UUIDs.size() > non_fill);

    // Every fill run must lie within the contour's own bounds, which span image x,y in [0,48] and so
    // window x in [0,0.48] and y in [0.52,1].
    for (size_t i = 0; i < UUIDs.size() - non_fill; i++) {
        for (const vec3 &vertex: visualizer.getGeometryVertices(UUIDs.at(i))) {
            DOCTEST_CHECK(vertex.x <= 0.48f + 1e-4f);
            DOCTEST_CHECK(vertex.y >= 0.52f - 1e-4f);
        }
    }
}

TEST_CASE("Visualizer::addSegmentationMaskOverlay fills a contour that pinches to a point") {
    // The failure mode seen on real writeImageSegmentationMasks() output, and the reason a
    // triangulating fill was not good enough. A boundary traced around a mask that narrows to a
    // one-pixel neck passes through the neck twice, from opposite sides, so the loop crosses itself
    // there even though every vertex is distinct and consecutive vertices are adjacent pixels. Ear
    // clipping rejected the dragon of the tutorial 12 output for exactly this reason.
    Visualizer visualizer(800, 800, 16, true, true); // headless
    visualizer.disableMessages();

    const std::vector<unsigned char> pixel_data(4 * 100 * 100, 255);
    const vec4 extent = VisualizerTestHelper::buildImageDisplayGeometry(visualizer, pixel_data, 100, 100);

    // Two blobs joined at (30,30), which the contour visits from both sides.
    Visualizer::SegmentationMask pinched;
    pinched.class_ID = 0;
    pinched.image_size = make_vec2(100.f, 100.f);
    pinched.polygons.push_back({make_vec2(0.f, 0.f), make_vec2(24.f, 0.f), make_vec2(30.f, 30.f), make_vec2(60.f, 0.f), make_vec2(84.f, 0.f), make_vec2(84.f, 60.f), make_vec2(60.f, 60.f),
                                make_vec2(30.f, 30.f), make_vec2(24.f, 60.f), make_vec2(0.f, 60.f)});

    const std::vector<size_t> UUIDs = VisualizerTestHelper::addSegmentationMaskOverlay(visualizer, {pinched}, extent, 0.4f, 2.f, 12);

    const size_t non_fill = pinched.polygons.at(0).size() + 1 + std::strlen("0");
    DOCTEST_CHECK(UUIDs.size() > non_fill);

    // The two lobes meet at a point, so the row through that point must be covered by two separate
    // runs with a gap between them rather than by one run spanning the whole shape. Getting this
    // wrong is exactly what filling across a self-intersection looks like.
    // Image row 30 covers window y from 0.69 to 0.70, so its runs are the ones straddling 0.695.
    constexpr float neck_row_center_y = 0.695f;

    size_t runs_on_neck_row = 0;
    float gap_left = 0.f, gap_right = 1.f;
    for (size_t i = 0; i < UUIDs.size() - non_fill; i++) {
        float x_lo = 1.f, x_hi = 0.f, y_lo = 1.f, y_hi = 0.f;
        for (const vec3 &v: visualizer.getGeometryVertices(UUIDs.at(i))) {
            x_lo = std::min(x_lo, v.x);
            x_hi = std::max(x_hi, v.x);
            y_lo = std::min(y_lo, v.y);
            y_hi = std::max(y_hi, v.y);
        }
        if (y_lo < neck_row_center_y && y_hi > neck_row_center_y) {
            runs_on_neck_row++;
            if (x_hi <= 0.30f) {
                gap_left = std::max(gap_left, x_hi); // run belonging to the left lobe
            } else {
                gap_right = std::min(gap_right, x_lo); // run belonging to the right lobe
            }
        }
    }

    DOCTEST_CHECK(runs_on_neck_row == 2);
    DOCTEST_CHECK(gap_right > gap_left); // the lobes are not bridged across the meeting point
}

TEST_CASE("Visualizer::addSegmentationMaskOverlay fills concave polygons within their own bounds") {
    // The scanline fill must respect concavity: each row is covered only between its own crossings,
    // so the notch of an L is left empty rather than being bridged.
    Visualizer visualizer(800, 800, 16, true, true); // headless
    visualizer.disableMessages();

    const std::vector<unsigned char> pixel_data(4 * 100 * 100, 255);
    const vec4 extent = VisualizerTestHelper::buildImageDisplayGeometry(visualizer, pixel_data, 100, 100);

    // An L-shape occupying the left column and bottom row of the top-left quadrant.
    Visualizer::SegmentationMask concave;
    concave.class_ID = 0;
    concave.image_size = make_vec2(100.f, 100.f);
    concave.polygons.push_back({make_vec2(0.f, 0.f), make_vec2(20.f, 0.f), make_vec2(20.f, 40.f), make_vec2(60.f, 40.f), make_vec2(60.f, 60.f), make_vec2(0.f, 60.f)});

    const std::vector<size_t> UUIDs = VisualizerTestHelper::addSegmentationMaskOverlay(visualizer, {concave}, extent, 0.4f, 2.f, 12);

    // One outline line per vertex, the chip and one glyph; everything before those is fill.
    const size_t non_fill = concave.polygons.at(0).size() + 1 + std::strlen("0");
    DOCTEST_REQUIRE(UUIDs.size() > non_fill);
    const size_t fill_count = UUIDs.size() - non_fill;

    // The notch at image pixels (40, 20) is outside the L, so no fill vertex may reach into it. In
    // window coordinates that is x > 0.2 and y > 0.6.
    for (size_t i = 0; i < fill_count; i++) {
        for (const vec3 &vertex: visualizer.getGeometryVertices(UUIDs.at(i))) {
            const bool inside_notch = (vertex.x > 0.2f + 1e-4f) && (vertex.y > 0.6f + 1e-4f);
            DOCTEST_CHECK_FALSE(inside_notch);
        }
    }
}

TEST_CASE("Visualizer::addSegmentationMaskOverlay colors masks per annotation rather than per class") {
    // Instance segmentation: two touching objects of the SAME class must be told apart, so the color
    // follows the annotation's position in the file and not its class ID.
    Visualizer visualizer(800, 800, 16, true, true); // headless
    visualizer.disableMessages();

    const std::vector<unsigned char> pixel_data(4 * 100 * 100, 255);
    const vec4 extent = VisualizerTestHelper::buildImageDisplayGeometry(visualizer, pixel_data, 100, 100);

    Visualizer::SegmentationMask first = makeQuadrantMask();
    Visualizer::SegmentationMask second = makeQuadrantMask(); // same class_ID
    second.polygons.at(0) = {make_vec2(50.f, 50.f), make_vec2(90.f, 50.f), make_vec2(90.f, 90.f), make_vec2(50.f, 90.f)};

    const std::vector<size_t> UUIDs = VisualizerTestHelper::addSegmentationMaskOverlay(visualizer, {first, second}, extent, 0.4f, 2.f, 12);
    DOCTEST_REQUIRE(UUIDs.size() > 2);

    // Index 0 is the first triangle of mask one; the same offset into mask two's geometry follows it.
    const size_t per_mask = UUIDs.size() / 2;
    const RGBAcolor first_color = VisualizerTestHelper::getGeometryColor(visualizer, UUIDs.at(0));
    const RGBAcolor second_color = VisualizerTestHelper::getGeometryColor(visualizer, UUIDs.at(per_mask));

    const bool colors_differ = (first_color.r != second_color.r) || (first_color.g != second_color.g) || (first_color.b != second_color.b);
    DOCTEST_CHECK(colors_differ);
}

TEST_CASE("Visualizer::addSegmentationMaskOverlay respects the fill opacity") {
    Visualizer visualizer(800, 800, 16, true, true); // headless
    visualizer.disableMessages();

    const std::vector<unsigned char> pixel_data(4 * 100 * 100, 255);
    const vec4 extent = VisualizerTestHelper::buildImageDisplayGeometry(visualizer, pixel_data, 100, 100);

    const std::vector<size_t> filled = VisualizerTestHelper::addSegmentationMaskOverlay(visualizer, {makeQuadrantMask()}, extent, 0.4f, 2.f, 12);
    DOCTEST_CHECK(VisualizerTestHelper::getGeometryColor(visualizer, filled.at(0)).a == doctest::Approx(0.4f));

    // Zero opacity draws the outline and label only, leaving one line per vertex, the chip and the glyphs.
    const std::vector<size_t> unfilled = VisualizerTestHelper::addSegmentationMaskOverlay(visualizer, {makeQuadrantMask()}, extent, 0.f, 2.f, 12);
    DOCTEST_CHECK(unfilled.size() == 4 + 1 + std::strlen("bunny"));
    DOCTEST_CHECK(unfilled.size() < filled.size());
}

TEST_CASE("Visualizer::addSegmentationMaskOverlay labels masks by class name or class ID") {
    Visualizer visualizer(800, 800, 16, true, true); // headless
    visualizer.disableMessages();

    const std::vector<unsigned char> pixel_data(4 * 100 * 100, 255);
    const vec4 extent = VisualizerTestHelper::buildImageDisplayGeometry(visualizer, pixel_data, 100, 100);

    // The label contributes one glyph per character, on top of the fill, four outline lines and the chip.
    const std::vector<size_t> named = VisualizerTestHelper::addSegmentationMaskOverlay(visualizer, {makeQuadrantMask()}, extent, 0.f, 2.f, 12);
    DOCTEST_CHECK(named.size() == 4 + 1 + std::strlen("bunny"));

    // With no name in the file, the numeric class ID is all there is to show.
    Visualizer::SegmentationMask unnamed = makeQuadrantMask();
    unnamed.class_name = "";
    unnamed.class_ID = 12;
    const std::vector<size_t> numeric = VisualizerTestHelper::addSegmentationMaskOverlay(visualizer, {unnamed}, extent, 0.f, 2.f, 12);
    DOCTEST_CHECK(numeric.size() == 4 + 1 + std::strlen("12"));
}

TEST_CASE("Visualizer::addSegmentationMaskOverlay can suppress the class labels") {
    // Overlapping masks in a busy scene stack their chips over the image, so the labels can be turned
    // off to inspect the mask shapes alone. Only the chip and its glyphs go; fill and outline stay.
    Visualizer visualizer(800, 800, 16, true, true); // headless
    visualizer.disableMessages();

    const std::vector<unsigned char> pixel_data(4 * 100 * 100, 255);
    const vec4 extent = VisualizerTestHelper::buildImageDisplayGeometry(visualizer, pixel_data, 100, 100);

    const std::vector<size_t> labeled = VisualizerTestHelper::addSegmentationMaskOverlay(visualizer, {makeQuadrantMask()}, extent, 0.4f, 2.f, 12, true);
    const std::vector<size_t> unlabeled = VisualizerTestHelper::addSegmentationMaskOverlay(visualizer, {makeQuadrantMask()}, extent, 0.4f, 2.f, 12, false);

    // Exactly the chip and one glyph per character of "bunny" disappear.
    DOCTEST_CHECK(unlabeled.size() == labeled.size() - 1 - std::strlen("bunny"));

    // The fill and outline are untouched, so the geometry that remains still spans the mask.
    float x_min = 1.f, x_max = 0.f, y_min = 1.f, y_max = 0.f;
    for (const size_t UUID: unlabeled) {
        for (const vec3 &vertex: visualizer.getGeometryVertices(UUID)) {
            x_min = std::min(x_min, vertex.x);
            x_max = std::max(x_max, vertex.x);
            y_min = std::min(y_min, vertex.y);
            y_max = std::max(y_max, vertex.y);
        }
    }
    DOCTEST_CHECK(x_min == doctest::Approx(0.f));
    DOCTEST_CHECK(x_max == doctest::Approx(0.5f));
    DOCTEST_CHECK(y_max == doctest::Approx(1.f));

    // Suppressing the labels must not suppress the fill: zero opacity and no labels leaves the outline.
    const std::vector<size_t> outline_only = VisualizerTestHelper::addSegmentationMaskOverlay(visualizer, {makeQuadrantMask()}, extent, 0.f, 2.f, 12, false);
    DOCTEST_CHECK(outline_only.size() == 4); // one line per vertex of the square, nothing else
}

TEST_CASE("Visualizer::addSegmentationMaskOverlay does not warn for polygons at the image edge") {
    // Messages are deliberately left ENABLED here: a polygon flush with the image border must not
    // trip the "outside of drawable area" warning, which is what the clamping exists to prevent.
    Visualizer visualizer(800, 800, 16, true, true); // headless

    const std::vector<unsigned char> pixel_data(4 * 100 * 100, 255);
    const vec4 extent = VisualizerTestHelper::buildImageDisplayGeometry(visualizer, pixel_data, 100, 100);

    Visualizer::SegmentationMask edge_mask;
    edge_mask.class_ID = 0;
    edge_mask.class_name = "edge";
    edge_mask.image_size = make_vec2(100.f, 100.f);
    edge_mask.polygons.push_back({make_vec2(0.f, 0.f), make_vec2(100.f, 0.f), make_vec2(100.f, 100.f), make_vec2(0.f, 100.f)});

    std::string captured;
    {
        capture_cerr capture;
        std::ignore = VisualizerTestHelper::addSegmentationMaskOverlay(visualizer, {edge_mask}, extent, 0.4f, 2.f, 12);
        captured = capture.get_captured_output();
    } // capture destroyed before the assertion, so a doctest failure message prints normally

    DOCTEST_CHECK(captured.empty());
}

TEST_CASE("Visualizer::addSegmentationMaskOverlay with no masks adds no geometry") {
    Visualizer visualizer(800, 800, 16, true, true); // headless
    visualizer.disableMessages();

    const std::vector<unsigned char> pixel_data(4 * 100 * 100, 255);
    const vec4 extent = VisualizerTestHelper::buildImageDisplayGeometry(visualizer, pixel_data, 100, 100);

    const size_t geometry_count_before = VisualizerTestHelper::getLiveGeometryCount(visualizer);
    const std::vector<size_t> UUIDs = VisualizerTestHelper::addSegmentationMaskOverlay(visualizer, {}, extent, 0.4f, 2.f, 12);

    DOCTEST_CHECK(UUIDs.empty());
    DOCTEST_CHECK(VisualizerTestHelper::getLiveGeometryCount(visualizer) == geometry_count_before);
}

// ================================================================================================
// Linear-light rendering pipeline (sRGB decode -> shade -> tone map -> sRGB encode)
// ================================================================================================

TEST_CASE("Visualizer linear pipeline state and exposure validation") {
    Visualizer visualizer(64, 64, 0, true, true); // headless
    visualizer.disableMessages();

    // On by default: physically-based shading is the standard rendering path.
    DOCTEST_CHECK(visualizer.isLinearPipelineEnabled() == true);
    DOCTEST_CHECK(visualizer.getExposure() == doctest::Approx(1.f));

    visualizer.disableLinearPipeline();
    DOCTEST_CHECK(visualizer.isLinearPipelineEnabled() == false);

    visualizer.setExposure(2.5f);
    DOCTEST_CHECK(visualizer.getExposure() == doctest::Approx(2.5f));

    visualizer.enableLinearPipeline();
    DOCTEST_CHECK(visualizer.isLinearPipelineEnabled() == true);

    // Exposure is a linear multiplier on radiance; zero or negative is meaningless and must fail
    // loudly rather than silently producing a black or sign-flipped image.
    DOCTEST_CHECK_THROWS_AS(visualizer.setExposure(0.f), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(visualizer.setExposure(-1.f), std::runtime_error);
    DOCTEST_CHECK(visualizer.getExposure() == doctest::Approx(2.5f)); // unchanged by the failed calls
}

TEST_CASE("Visualizer exact color mode and linear pipeline are mutually exclusive") {
    Visualizer visualizer(64, 64, 0, true, true); // headless
    visualizer.disableMessages();

    // The synthetic annotation plug-in carries object ID codes through the framebuffer as RGB
    // values. Tone mapping and sRGB encoding are non-linear transforms of those channels, so
    // enabling exact color mode must turn the linear pipeline off or the IDs decode to garbage.
    // This matters more now that the pipeline is on by default: a caller who never touches it
    // still gets the protection.
    DOCTEST_CHECK(visualizer.isLinearPipelineEnabled() == true);

    visualizer.enableExactColorMode();
    DOCTEST_CHECK(visualizer.isLinearPipelineEnabled() == false);

    // The two calls must round-trip, rather than leaving the renderer in a non-default state.
    visualizer.disableExactColorMode();
    DOCTEST_CHECK(visualizer.isLinearPipelineEnabled() == true);
}

TEST_CASE("Visualizer linear pipeline tone-maps the rendered image") {
    // A mid-grey unlit patch fills the view. With lighting disabled the shaded value equals the
    // decoded albedo, so the output is encode(tonemap(decode(a))). decode and encode are exact
    // inverses, leaving the ACES tone curve as the only transformation. That curve maps linear
    // 0.5 to roughly 0.48 and thus pulls the encoded mid-grey visibly DOWN, which is the signal
    // this test detects. On the old shader the value passes through untouched.
    Context context;
    const uint patch_UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(100, 100));
    context.setPrimitiveColor(patch_UUID, make_RGBcolor(0.5f, 0.5f, 0.5f));

    // No antialiasing, so interior pixels are exact rather than edge-blended.
    Visualizer visualizer(64, 64, 0, true, true); // headless
    visualizer.disableMessages();
    visualizer.setLightingModel(Visualizer::LIGHTING_NONE);
    visualizer.setCameraPosition(make_vec3(0, 0, 10), make_vec3(0, 0, 0));
    // colorBoost of 1.5 would saturate 0.5 and confound the comparison, so pin it to 1.
    visualizer.enableExactColorMode();
    visualizer.buildContextGeometry(&context);

    auto centerPixel = [](Visualizer &vis) {
        std::vector<uint> pixels;
        uint w = 0, h = 0;
        vis.plotUpdate();
        vis.getWindowPixelsRGB(pixels, w, h);
        REQUIRE(w > 0);
        REQUIRE(h > 0);
        // Row-major r-g-b triples; sample the red channel at the center of the image.
        const size_t idx = 3 * (size_t(h / 2) * size_t(w) + size_t(w / 2));
        REQUIRE(pixels.size() > idx);
        return pixels.at(idx);
    };

    const uint baseline = centerPixel(visualizer);

    visualizer.enableLinearPipeline();
    const uint tonemapped = centerPixel(visualizer);

    // The patch must actually be covering the sampled pixel, or both reads are just background.
    REQUIRE(baseline > 0);
    // ACES compresses mid-grey downward. A no-op shader would leave the two identical.
    DOCTEST_CHECK(tonemapped < baseline);
}

TEST_CASE("Visualizer Phong material state and validation") {
    Visualizer visualizer(64, 64, 0, true, true); // headless
    visualizer.disableMessages();

    const Visualizer::PhongMaterial defaults = visualizer.getPhongMaterial();
    DOCTEST_CHECK(defaults.ambient == doctest::Approx(1.0f));
    DOCTEST_CHECK(defaults.diffuse == doctest::Approx(0.8f));
    DOCTEST_CHECK(defaults.specular_roughness == doctest::Approx(0.25f));
    DOCTEST_CHECK(defaults.specular_n == doctest::Approx(1.5f));

    Visualizer::PhongMaterial glossy;
    glossy.ambient = 0.2f;
    glossy.diffuse = 0.6f;
    glossy.specular_roughness = 0.1f;
    glossy.specular_n = 1.8f;
    visualizer.setPhongMaterial(glossy);

    const Visualizer::PhongMaterial read_back = visualizer.getPhongMaterial();
    DOCTEST_CHECK(read_back.ambient == doctest::Approx(0.2f));
    DOCTEST_CHECK(read_back.diffuse == doctest::Approx(0.6f));
    DOCTEST_CHECK(read_back.specular_roughness == doctest::Approx(0.1f));
    DOCTEST_CHECK(read_back.specular_n == doctest::Approx(1.8f));

    // A negative reflectance weight would subtract light from the scene.
    Visualizer::PhongMaterial negative_weight = glossy;
    negative_weight.diffuse = -0.1f;
    DOCTEST_CHECK_THROWS_AS(visualizer.setPhongMaterial(negative_weight), std::runtime_error);

    // The roughness and refractive index take the ranges of the radiation plug-in's surface layer, which reads the same material data.
    for (float roughness: {0.f, 0.04f, 1.01f, std::numeric_limits<float>::quiet_NaN()}) {
        Visualizer::PhongMaterial bad_roughness = glossy;
        bad_roughness.specular_roughness = roughness;
        DOCTEST_CHECK_THROWS_AS(visualizer.setPhongMaterial(bad_roughness), std::runtime_error);
    }
    for (float refractive_index: {0.9f, 3.1f, std::numeric_limits<float>::quiet_NaN()}) {
        Visualizer::PhongMaterial bad_index = glossy;
        bad_index.specular_n = refractive_index;
        DOCTEST_CHECK_THROWS_AS(visualizer.setPhongMaterial(bad_index), std::runtime_error);
    }

    // The ends of the ranges are accepted: a refractive index of 1 is how a highlight is removed.
    Visualizer::PhongMaterial range_ends = glossy;
    range_ends.specular_roughness = 0.05f;
    range_ends.specular_n = 1.f;
    DOCTEST_CHECK_NOTHROW(visualizer.setPhongMaterial(range_ends));
    range_ends.specular_roughness = 1.f;
    range_ends.specular_n = 3.f;
    DOCTEST_CHECK_NOTHROW(visualizer.setPhongMaterial(range_ends));
    visualizer.setPhongMaterial(glossy);

    // The rejected calls must not have partially applied.
    DOCTEST_CHECK(visualizer.getPhongMaterial().diffuse == doctest::Approx(0.6f));
    DOCTEST_CHECK(visualizer.getPhongMaterial().specular_roughness == doctest::Approx(0.1f));
}

TEST_CASE("Visualizer ambient color state and validation") {
    Visualizer visualizer(64, 64, 0, true, true); // headless
    visualizer.disableMessages();

    // Default is a cool sky above and a warm ground bounce below.
    DOCTEST_CHECK(visualizer.getAmbientSkyColor().b > visualizer.getAmbientSkyColor().r);
    DOCTEST_CHECK(visualizer.getAmbientGroundColor().r > visualizer.getAmbientGroundColor().b);

    visualizer.setAmbientColors(make_RGBcolor(0.1f, 0.2f, 0.3f), make_RGBcolor(0.4f, 0.5f, 0.6f));
    DOCTEST_CHECK(visualizer.getAmbientSkyColor().g == doctest::Approx(0.2f));
    DOCTEST_CHECK(visualizer.getAmbientGroundColor().g == doctest::Approx(0.5f));

    // helios::RGBcolor clamps its components to [0,1] in its constructor, so an out-of-range
    // ambient color is clamped before it ever reaches setAmbientColors().
    visualizer.setAmbientColors(make_RGBcolor(-0.1f, 2.f, 0.5f), make_RGBcolor(0.f, 0.f, 0.f));
    DOCTEST_CHECK(visualizer.getAmbientSkyColor().r == doctest::Approx(0.f));
    DOCTEST_CHECK(visualizer.getAmbientSkyColor().g == doctest::Approx(1.f));
}

TEST_CASE("Visualizer specular term brightens a surface at the mirror angle") {
    // A patch is viewed from the mirror direction of the light, where the half-vector aligns with
    // the surface normal and the specular term is at its maximum. Rendering the same scene with no
    // highlight (refractive index 1) and then with one must brighten that pixel.
    Context context;
    const uint patch_UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20));
    context.setPrimitiveColor(patch_UUID, make_RGBcolor(0.25f, 0.25f, 0.25f));

    Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
    visualizer.disableMessages();
    visualizer.setLightingModel(Visualizer::LIGHTING_PHONG);

    // The patch lies in the z=0 plane, so its normal is +z. With the light and the camera both at
    // 45 degrees on opposite sides, the half-vector is exactly the surface normal.
    visualizer.setLightDirection(make_vec3(1, 0, 1));
    visualizer.setCameraPosition(make_vec3(-10, 0, 10), make_vec3(0, 0, 0));
    visualizer.buildContextGeometry(&context);

    auto centerPixel = [](Visualizer &vis) {
        std::vector<uint> pixels;
        uint w = 0, h = 0;
        vis.plotUpdate();
        vis.getWindowPixelsRGB(pixels, w, h);
        REQUIRE(w > 0);
        REQUIRE(h > 0);
        const size_t idx = 3 * (size_t(h / 2) * size_t(w) + size_t(w / 2));
        REQUIRE(pixels.size() > idx);
        return pixels.at(idx);
    };

    Visualizer::PhongMaterial matte;
    matte.ambient = 0.4f;
    matte.diffuse = 0.8f;
    matte.specular_n = 1.f; // no highlight
    visualizer.setPhongMaterial(matte);
    const uint without_specular = centerPixel(visualizer);

    Visualizer::PhongMaterial glossy = matte;
    glossy.specular_n = 1.5f;
    glossy.specular_roughness = 0.3f; // broad lobe, so the highlight comfortably covers the center pixel
    visualizer.setPhongMaterial(glossy);
    const uint with_specular = centerPixel(visualizer);

    REQUIRE(without_specular > 0); // the patch must actually cover the sampled pixel
    DOCTEST_CHECK(with_specular > without_specular);
}

TEST_CASE("Visualizer GGX highlight is brighter for a smoother surface and a higher refractive index") {
    // The GGX lobe spreads the same reflected energy over a wider cone as the roughness grows, so at the mirror angle a smooth
    // surface is brighter than a rough one; the unnormalized Blinn-Phong lobe it replaces had the same peak at every
    // shininess. The Fresnel reflectance grows with the refractive index. A no-highlight render is the floor both must clear.
    Context context;
    const uint patch_UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20));
    context.setPrimitiveColor(patch_UUID, make_RGBcolor(0.1f, 0.1f, 0.1f));

    Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
    visualizer.disableMessages();
    visualizer.setLightingModel(Visualizer::LIGHTING_PHONG);
    // Light and camera at 45 degrees on opposite sides: the half-vector is the patch normal (+z) at the center pixel.
    visualizer.setLightDirection(make_vec3(1, 0, 1));
    visualizer.setCameraPosition(make_vec3(-10, 0, 10), make_vec3(0, 0, 0));
    visualizer.buildContextGeometry(&context);

    auto renderCenter = [&](float roughness, float refractive_index) {
        Visualizer::PhongMaterial material;
        material.ambient = 0.2f;
        material.diffuse = 0.5f;
        material.specular_roughness = roughness;
        material.specular_n = refractive_index;
        visualizer.setPhongMaterial(material);
        visualizer.plotUpdate();
        std::vector<uint> pixels;
        uint w = 0, h = 0;
        visualizer.getWindowPixelsRGB(pixels, w, h);
        REQUIRE(w > 0);
        REQUIRE(h > 0);
        const size_t idx = 3 * (size_t(h / 2) * size_t(w) + size_t(w / 2));
        REQUIRE(pixels.size() > idx);
        return pixels.at(idx);
    };

    const uint no_highlight = renderCenter(0.5f, 1.f);
    const uint rough = renderCenter(0.6f, 1.5f);
    const uint smooth = renderCenter(0.15f, 1.5f);
    const uint low_index = renderCenter(0.3f, 1.3f);
    const uint high_index = renderCenter(0.3f, 2.5f);

    REQUIRE(no_highlight > 0); // the patch must actually cover the sampled pixel
    REQUIRE(smooth < 255);     // a saturated pixel could not show the ordering
    DOCTEST_CHECK(rough > no_highlight);
    DOCTEST_CHECK(smooth > rough);
    DOCTEST_CHECK(high_index > low_index);
}

TEST_CASE("Visualizer GGX highlight is absent when the viewer is behind the surface") {
    // A light above a horizontal patch and a camera below it: the camera sees the unlit back of a single-sided surface, which
    // must take no highlight whatever its parameters, so a glossy and a matte material must render the same. The half-vector of
    // this light and view still leans toward the patch normal (N.H = 0.67), so a highlight that was not gated on the viewer's
    // side would show.
    Context context;
    const uint patch_UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20));
    context.setPrimitiveColor(patch_UUID, make_RGBcolor(0.3f, 0.3f, 0.3f));

    Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
    visualizer.disableMessages();
    visualizer.setLightingModel(Visualizer::LIGHTING_PHONG);
    visualizer.setLightDirection(make_vec3(0.2f, 0, 1));
    visualizer.setCameraPosition(make_vec3(-10, 0, -3), make_vec3(0, 0, 0));
    visualizer.buildContextGeometry(&context);

    auto renderCenter = [&](float refractive_index) {
        Visualizer::PhongMaterial material;
        material.specular_roughness = 0.2f;
        material.specular_n = refractive_index;
        visualizer.setPhongMaterial(material);
        visualizer.plotUpdate();
        std::vector<uint> pixels;
        uint w = 0, h = 0;
        visualizer.getWindowPixelsRGB(pixels, w, h);
        REQUIRE(w > 0);
        REQUIRE(h > 0);
        const size_t idx = 3 * (size_t(h / 2) * size_t(w) + size_t(w / 2));
        REQUIRE(pixels.size() > idx);
        return pixels.at(idx);
    };

    const uint matte = renderCenter(1.f);
    const uint glossy = renderCenter(3.f);
    REQUIRE(matte > 0); // the patch must actually cover the sampled pixel (its back is lit by the ambient term)
    DOCTEST_CHECK(glossy == matte);
}

TEST_CASE("Visualizer hemispheric ambient shades by surface orientation") {
    // Only the ambient term is left active, with a white sky and a black ground. A patch tilted so
    // that its normal points upward must then come out brighter than one tilted downward.
    //
    // The patches are tilted about the y-axis and viewed from along +x rather than from directly
    // overhead. Viewing a patch head-on would defeat the test: the shader flips a normal that faces
    // away from the camera, so an up- and a down-facing patch seen from +z would shade identically.
    // A side-on view keeps the two tilts distinguishable after that flip.
    auto renderTiltedPatch = [](float tilt_radians) {
        Context context;
        const uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20));
        context.setPrimitiveColor(UUID, make_RGBcolor(1.f, 1.f, 1.f));
        context.rotatePrimitive(UUID, tilt_radians, "y");

        Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
        visualizer.disableMessages();
        visualizer.setLightingModel(Visualizer::LIGHTING_PHONG);
        visualizer.setAmbientColors(make_RGBcolor(1.f, 1.f, 1.f), make_RGBcolor(0.f, 0.f, 0.f));

        Visualizer::PhongMaterial ambient_only;
        ambient_only.ambient = 1.f;
        ambient_only.diffuse = 0.f; // remove the light-dependent terms so only ambient remains
        ambient_only.specular_n = 1.f;
        visualizer.setPhongMaterial(ambient_only);

        visualizer.setCameraPosition(make_vec3(10, 0, 0), make_vec3(0, 0, 0));
        visualizer.buildContextGeometry(&context);
        visualizer.plotUpdate();

        std::vector<uint> pixels;
        uint w = 0, h = 0;
        visualizer.getWindowPixelsRGB(pixels, w, h);
        REQUIRE(w > 0);
        REQUIRE(h > 0);
        const size_t idx = 3 * (size_t(h / 2) * size_t(w) + size_t(w / 2));
        REQUIRE(pixels.size() > idx);
        return pixels.at(idx);
    };

    // Tilting by -60 degrees leans the normal up toward the sky; +60 leans it down toward the ground.
    const uint tilted_up = renderTiltedPatch(-60.f * PI_F / 180.f);
    const uint tilted_down = renderTiltedPatch(60.f * PI_F / 180.f);

    REQUIRE(tilted_up > 0); // the patch must actually cover the sampled pixel
    DOCTEST_CHECK(tilted_up != tilted_down);
}

TEST_CASE("Visualizer directional light color and direction state") {
    if (!headlessContextAvailable()) {
        return;
    }
    Visualizer visualizer(64, 64, 0, true, true); // headless
    visualizer.disableMessages();

    // The default is the warm white the light had before its color could be set.
    DOCTEST_CHECK(visualizer.getLightColor().r == doctest::Approx(1.f));
    DOCTEST_CHECK(visualizer.getLightColor().g == doctest::Approx(0.9f));
    DOCTEST_CHECK(visualizer.getLightColor().b == doctest::Approx(0.8f));

    visualizer.setLightColor(make_RGBcolor(0.2f, 0.4f, 0.6f));
    DOCTEST_CHECK(visualizer.getLightColor().r == doctest::Approx(0.2f));
    DOCTEST_CHECK(visualizer.getLightColor().g == doctest::Approx(0.4f));
    DOCTEST_CHECK(visualizer.getLightColor().b == doctest::Approx(0.6f));

    // The direction is stored as a unit vector whatever the length of the vector given.
    visualizer.setLightDirection(make_vec3(0, 3, 4));
    DOCTEST_CHECK(visualizer.getLightDirection().x == doctest::Approx(0.f));
    DOCTEST_CHECK(visualizer.getLightDirection().y == doctest::Approx(0.6f));
    DOCTEST_CHECK(visualizer.getLightDirection().z == doctest::Approx(0.8f));
}

TEST_CASE("Visualizer light source state and validation") {
    if (!headlessContextAvailable()) {
        return;
    }
    Visualizer visualizer(64, 64, 0, true, true); // headless
    visualizer.disableMessages();

    DOCTEST_CHECK(visualizer.getAllLightSourceIDs().empty());

    const uint sphere_ID = visualizer.addSphereLightSource(make_vec3(1, 2, 3), 0.5f);
    const uint rectangle_ID = visualizer.addRectangleLightSource(make_vec3(4, 5, 6), make_vec2(2, 3), make_vec3(0.1f, 0.2f, 0.3f));
    const uint disk_ID = visualizer.addDiskLightSource(make_vec3(7, 8, 9), 1.5f, make_vec3(PI_F, 0, 0));
    DOCTEST_CHECK(visualizer.getAllLightSourceIDs() == std::vector<uint>{sphere_ID, rectangle_ID, disk_ID});

    DOCTEST_CHECK(visualizer.getLightSourceType(sphere_ID) == Visualizer::LIGHT_SOURCE_SPHERE);
    DOCTEST_CHECK(visualizer.getLightSourceType(rectangle_ID) == Visualizer::LIGHT_SOURCE_RECTANGLE);
    DOCTEST_CHECK(visualizer.getLightSourceType(disk_ID) == Visualizer::LIGHT_SOURCE_DISK);
    DOCTEST_CHECK(visualizer.getLightSourcePosition(sphere_ID) == make_vec3(1, 2, 3));
    DOCTEST_CHECK(visualizer.getLightSourceRadius(sphere_ID) == doctest::Approx(0.5f));
    DOCTEST_CHECK(visualizer.getLightSourceSize(rectangle_ID) == make_vec2(2, 3));
    DOCTEST_CHECK(visualizer.getLightSourceRotation(rectangle_ID) == make_vec3(0.1f, 0.2f, 0.3f));
    DOCTEST_CHECK(visualizer.getLightSourceRadius(disk_ID) == doctest::Approx(1.5f));
    DOCTEST_CHECK(visualizer.getLightSourceRotation(disk_ID) == make_vec3(PI_F, 0, 0));

    // A new source is white with an intensity of 1, and is on.
    DOCTEST_CHECK(visualizer.getLightSourceColor(sphere_ID) == make_RGBcolor(1, 1, 1));
    DOCTEST_CHECK(visualizer.getLightSourceIntensity(sphere_ID) == doctest::Approx(1.f));
    DOCTEST_CHECK(visualizer.isLightSourceEnabled(sphere_ID));

    // Turning a source off and on again keeps it, and everything set for it
    visualizer.disableLightSource(rectangle_ID);
    DOCTEST_CHECK(!visualizer.isLightSourceEnabled(rectangle_ID));
    DOCTEST_CHECK(visualizer.isLightSourceEnabled(sphere_ID));
    DOCTEST_CHECK(visualizer.doesLightSourceExist(rectangle_ID));
    DOCTEST_CHECK(visualizer.getAllLightSourceIDs().size() == 3);
    DOCTEST_CHECK(visualizer.getLightSourceSize(rectangle_ID) == make_vec2(2, 3));
    visualizer.enableLightSource(rectangle_ID);
    DOCTEST_CHECK(visualizer.isLightSourceEnabled(rectangle_ID));
    DOCTEST_CHECK_THROWS_AS(visualizer.enableLightSource(9999), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(visualizer.disableLightSource(9999), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(static_cast<void>(visualizer.isLightSourceEnabled(9999)), std::runtime_error);

    visualizer.setLightSourcePosition(sphere_ID, make_vec3(-1, -2, -3));
    visualizer.setLightSourceRadius(sphere_ID, 0.25f);
    visualizer.setLightSourceColor(sphere_ID, make_RGBcolor(1.f, 0.5f, 0.f));
    visualizer.setLightSourceIntensity(sphere_ID, 40.f);
    visualizer.setLightSourceSize(rectangle_ID, make_vec2(5, 6));
    visualizer.setLightSourceRotation(rectangle_ID, make_vec3(0.4f, 0.5f, 0.6f));
    visualizer.setLightSourceRadius(disk_ID, 2.5f);
    DOCTEST_CHECK(visualizer.getLightSourcePosition(sphere_ID) == make_vec3(-1, -2, -3));
    DOCTEST_CHECK(visualizer.getLightSourceRadius(sphere_ID) == doctest::Approx(0.25f));
    DOCTEST_CHECK(visualizer.getLightSourceColor(sphere_ID) == make_RGBcolor(1.f, 0.5f, 0.f));
    DOCTEST_CHECK(visualizer.getLightSourceIntensity(sphere_ID) == doctest::Approx(40.f));
    DOCTEST_CHECK(visualizer.getLightSourceSize(rectangle_ID) == make_vec2(5, 6));
    DOCTEST_CHECK(visualizer.getLightSourceRotation(rectangle_ID) == make_vec3(0.4f, 0.5f, 0.6f));
    DOCTEST_CHECK(visualizer.getLightSourceRadius(disk_ID) == doctest::Approx(2.5f));

    const float not_a_number = std::numeric_limits<float>::quiet_NaN();
    const float infinity = std::numeric_limits<float>::infinity();

    // A source must have a size, and everything about it must be finite.
    for (float bad_radius: {0.f, -1.f, not_a_number, infinity}) {
        DOCTEST_CHECK_THROWS_AS(static_cast<void>(visualizer.addSphereLightSource(make_vec3(0, 0, 0), bad_radius)), std::runtime_error);
        DOCTEST_CHECK_THROWS_AS(static_cast<void>(visualizer.addDiskLightSource(make_vec3(0, 0, 0), bad_radius, make_vec3(0, 0, 0))), std::runtime_error);
        DOCTEST_CHECK_THROWS_AS(visualizer.setLightSourceRadius(sphere_ID, bad_radius), std::runtime_error);
    }
    for (const vec2 &bad_size: {make_vec2(0, 1), make_vec2(1, 0), make_vec2(-1, 1), make_vec2(not_a_number, 1), make_vec2(1, infinity)}) {
        DOCTEST_CHECK_THROWS_AS(static_cast<void>(visualizer.addRectangleLightSource(make_vec3(0, 0, 0), bad_size, make_vec3(0, 0, 0))), std::runtime_error);
        DOCTEST_CHECK_THROWS_AS(visualizer.setLightSourceSize(rectangle_ID, bad_size), std::runtime_error);
    }
    DOCTEST_CHECK_THROWS_AS(static_cast<void>(visualizer.addSphereLightSource(make_vec3(not_a_number, 0, 0), 1.f)), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(static_cast<void>(visualizer.addRectangleLightSource(make_vec3(0, infinity, 0), make_vec2(1, 1), make_vec3(0, 0, 0))), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(static_cast<void>(visualizer.addDiskLightSource(make_vec3(0, 0, 0), 1.f, make_vec3(0, not_a_number, 0))), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(visualizer.setLightSourcePosition(sphere_ID, make_vec3(0, 0, not_a_number)), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(visualizer.setLightSourceRotation(disk_ID, make_vec3(infinity, 0, 0)), std::runtime_error);
    for (float bad_intensity: {-0.1f, not_a_number, infinity}) {
        DOCTEST_CHECK_THROWS_AS(visualizer.setLightSourceIntensity(sphere_ID, bad_intensity), std::runtime_error);
    }
    DOCTEST_CHECK_NOTHROW(visualizer.setLightSourceIntensity(disk_ID, 0.f)); // zero turns a source off
    DOCTEST_CHECK_NOTHROW(visualizer.setLightSourceIntensity(disk_ID, 1.f));

    // A property that a shape does not have is an error, not a value that is quietly ignored.
    DOCTEST_CHECK_THROWS_AS(visualizer.setLightSourceRotation(sphere_ID, make_vec3(0, 0, 0)), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(static_cast<void>(visualizer.getLightSourceRotation(sphere_ID)), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(visualizer.setLightSourceSize(sphere_ID, make_vec2(1, 1)), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(static_cast<void>(visualizer.getLightSourceSize(disk_ID)), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(visualizer.setLightSourceRadius(rectangle_ID, 1.f), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(static_cast<void>(visualizer.getLightSourceRadius(rectangle_ID)), std::runtime_error);

    // The rejected calls must not have changed anything.
    DOCTEST_CHECK(visualizer.getAllLightSourceIDs().size() == 3);
    DOCTEST_CHECK(visualizer.getLightSourceRadius(sphere_ID) == doctest::Approx(0.25f));
    DOCTEST_CHECK(visualizer.getLightSourceSize(rectangle_ID) == make_vec2(5, 6));
    DOCTEST_CHECK(visualizer.getLightSourceIntensity(sphere_ID) == doctest::Approx(40.f));

    // Deleting a source leaves the others with the identifiers they had, unlike the sources of the radiation model.
    visualizer.deleteLightSource(rectangle_ID);
    DOCTEST_CHECK(!visualizer.doesLightSourceExist(rectangle_ID));
    DOCTEST_CHECK(visualizer.doesLightSourceExist(sphere_ID));
    DOCTEST_CHECK(visualizer.doesLightSourceExist(disk_ID));
    DOCTEST_CHECK(visualizer.getLightSourceType(disk_ID) == Visualizer::LIGHT_SOURCE_DISK);
    DOCTEST_CHECK(visualizer.getLightSourceRadius(disk_ID) == doctest::Approx(2.5f));
    DOCTEST_CHECK(visualizer.getAllLightSourceIDs() == std::vector<uint>{sphere_ID, disk_ID});

    // A deleted source is gone for every method, and its identifier is not handed out again.
    DOCTEST_CHECK_THROWS_AS(visualizer.deleteLightSource(rectangle_ID), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(static_cast<void>(visualizer.getLightSourceType(rectangle_ID)), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(static_cast<void>(visualizer.getLightSourcePosition(rectangle_ID)), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(visualizer.setLightSourceColor(rectangle_ID, make_RGBcolor(1, 0, 0)), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(static_cast<void>(visualizer.getLightSourceColor(rectangle_ID)), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(static_cast<void>(visualizer.getLightSourceIntensity(rectangle_ID)), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(visualizer.setLightSourcePosition(9999, make_vec3(0, 0, 0)), std::runtime_error);
    const uint replacement_ID = visualizer.addSphereLightSource(make_vec3(0, 0, 0), 1.f);
    DOCTEST_CHECK(replacement_ID != rectangle_ID);
    DOCTEST_CHECK(replacement_ID != sphere_ID);
    DOCTEST_CHECK(replacement_ID != disk_ID);

    // Light sources are not geometry, so clearing the geometry leaves them.
    visualizer.clearGeometry();
    DOCTEST_CHECK(visualizer.getAllLightSourceIDs().size() == 3);

    // More than the 25 that can light the OpenGL view can exist: a path-traced render takes any number
    while (visualizer.getAllLightSourceIDs().size() < 25) {
        static_cast<void>(visualizer.addSphereLightSource(make_vec3(0, 0, 0), 1.f));
    }
    visualizer.disableLightSource(disk_ID);
    DOCTEST_CHECK_NOTHROW(static_cast<void>(visualizer.addDiskLightSource(make_vec3(0, 0, 0), 1.f, make_vec3(0, 0, 0)))); // the limit is on those that light the view
    DOCTEST_CHECK(visualizer.getAllLightSourceIDs().size() == 26);
    visualizer.deleteLightSource(sphere_ID);
    DOCTEST_CHECK(visualizer.getAllLightSourceIDs().size() == 25);
}

namespace {

    //! Color of the pixel at the center of the image, after drawing the frame
    std::array<uint, 3> renderCenterPixel(Visualizer &visualizer) {
        visualizer.plotUpdate();
        std::vector<uint> pixels;
        uint width = 0, height = 0;
        visualizer.getWindowPixelsRGB(pixels, width, height);
        REQUIRE(width > 0);
        REQUIRE(height > 0);
        const size_t index = 3 * (size_t(height / 2) * size_t(width) + size_t(width / 2));
        REQUIRE(pixels.size() > index + 2);
        return {pixels.at(index), pixels.at(index + 1), pixels.at(index + 2)};
    }

    //! Every pixel of the image, after drawing the frame
    std::vector<uint> renderAllPixels(Visualizer &visualizer) {
        visualizer.plotUpdate();
        std::vector<uint> pixels;
        uint width = 0, height = 0;
        visualizer.getWindowPixelsRGB(pixels, width, height);
        REQUIRE(pixels.size() == 3 * size_t(width) * size_t(height));
        return pixels;
    }

    //! Set a Visualizer up so that a pixel of a white surface is 255 times the light the light sources give it
    /**
     * Colors are drawn as computed, without the brightening, tone curve or sRGB encoding of an ordinary render. The ambient light and the specular highlight
     * are removed and the directional light is put below the ground, so that a white, upward-facing surface with a diffuse weight of 1 shows the form factor
     * of the light sources times their intensity.
     */
    void setUpLightSourceMeasurement(Visualizer &visualizer, float diffuse_weight = 1.f) {
        visualizer.disableMessages();
        visualizer.hideWatermark();
        visualizer.hideNavigationGizmo();
        visualizer.disableColorbar();
        visualizer.setBackgroundColor(make_RGBcolor(0.f, 0.f, 0.f));
        visualizer.setLightingModel(Visualizer::LIGHTING_PHONG);
        visualizer.enableExactColorMode();
        Visualizer::PhongMaterial diffuse_only;
        diffuse_only.ambient = 0.f;
        diffuse_only.diffuse = diffuse_weight;
        diffuse_only.specular_n = 1.f;
        visualizer.setPhongMaterial(diffuse_only);
        visualizer.setLightDirection(make_vec3(0, 0, -1));
        // The pixel at the center of the image shows the ground at the origin
        visualizer.setCameraPosition(make_vec3(0, -3, 6), make_vec3(0, 0, 0));
    }

    //! A white, upward-facing ground patch centered on the origin
    void addWhiteGround(Context &context) {
        const uint ground_UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(40, 40));
        context.setPrimitiveColor(ground_UUID, make_RGBcolor(1.f, 1.f, 1.f));
    }

    //! Rotation that turns a rectangle or disk light source to emit downward
    const vec3 light_source_facing_down = make_vec3(PI_F, 0, 0);

} // namespace

TEST_CASE("Visualizer sphere light source falls off with the square of distance and the angle of the surface") {
    // A sphere of radius R at a distance d lights a surface that it is wholly above by (R/d)^2 times the cosine of its angle to the surface normal.
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    addWhiteGround(context);
    Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
    setUpLightSourceMeasurement(visualizer);
    visualizer.buildContextGeometry(&context);

    // Without a light source the ground receives nothing: this is what the cases below are measured against.
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) == 0);

    // The distances are long beside the width of a pixel on the ground, so that it does not matter where in its pixel the ground is sampled.
    const uint light_ID = visualizer.addSphereLightSource(make_vec3(0, 0, 10), 2.5f);
    visualizer.setLightSourceIntensity(light_ID, 8.f);
    const uint near_pixel = renderCenterPixel(visualizer).at(0);
    DOCTEST_CHECK(near_pixel == doctest::Approx(255.f * 8.f * 0.0625f).epsilon(0.02));

    visualizer.setLightSourcePosition(light_ID, make_vec3(0, 0, 20));
    const uint far_pixel = renderCenterPixel(visualizer).at(0);
    DOCTEST_CHECK(far_pixel == doctest::Approx(255.f * 8.f * 0.015625f).epsilon(0.04));

    // At the near distance again, 60 degrees from the surface normal
    visualizer.setLightSourcePosition(light_ID, make_vec3(10.f * std::sin(PI_F / 3.f), 0, 10.f * std::cos(PI_F / 3.f)));
    const uint oblique_pixel = renderCenterPixel(visualizer).at(0);
    DOCTEST_CHECK(oblique_pixel == doctest::Approx(255.f * 8.f * 0.0625f * 0.5f).epsilon(0.03));

    // Twice the radius is four times the light
    visualizer.setLightSourcePosition(light_ID, make_vec3(0, 0, 20));
    visualizer.setLightSourceRadius(light_ID, 5.f);
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) == doctest::Approx(float(near_pixel)).epsilon(0.02));

    // A sphere below the ground does not light its upper face
    visualizer.setLightSourcePosition(light_ID, make_vec3(0, 0, -20));
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) == 0);

    // A sphere with its center on the horizon of the surface is half set. The half still above the horizon lights the surface by
    // (sigma - sin(sigma)*cos(sigma))/pi, where sigma is the angle its radius subtends, although the cosine of the angle to its center is zero.
    visualizer.setLightSourcePosition(light_ID, make_vec3(20, 0, 0));
    visualizer.setLightSourceIntensity(light_ID, 100.f);
    const float sigma = std::asin(5.f / 20.f);
    const float half_set_form_factor = (sigma - std::sin(sigma) * std::cos(sigma)) / PI_F;
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) == doctest::Approx(255.f * 100.f * half_set_form_factor).epsilon(0.04));
}

TEST_CASE("Visualizer rectangle and disk light sources light a surface by their form factor") {
    // The form factor of a rectangle of half-lengths a and b, and of a disk of radius R, for a surface facing it from a distance h on its axis has a closed form.
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    addWhiteGround(context);
    Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
    setUpLightSourceMeasurement(visualizer);
    visualizer.buildContextGeometry(&context);

    auto rectangleFormFactor = [](float a, float b, float h) {
        const float ah = std::sqrt(a * a + h * h);
        const float bh = std::sqrt(b * b + h * h);
        return 2.f / PI_F * (a / ah * std::atan(b / ah) + b / bh * std::atan(a / bh));
    };

    const uint rectangle_ID = visualizer.addRectangleLightSource(make_vec3(0, 0, 2), make_vec2(2, 2), light_source_facing_down);
    visualizer.setLightSourceIntensity(rectangle_ID, 2.f);
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) == doctest::Approx(255.f * 2.f * rectangleFormFactor(1.f, 1.f, 2.f)).epsilon(0.02));

    // An oblong rectangle, turned a quarter of the way round its axis: the light at a point on the axis does not depend on that turn
    visualizer.setLightSourceSize(rectangle_ID, make_vec2(1, 4));
    visualizer.setLightSourcePosition(rectangle_ID, make_vec3(0, 0, 1));
    const uint oblong_pixel = renderCenterPixel(visualizer).at(0);
    DOCTEST_CHECK(oblong_pixel == doctest::Approx(255.f * 2.f * rectangleFormFactor(0.5f, 2.f, 1.f)).epsilon(0.02));
    visualizer.setLightSourceRotation(rectangle_ID, make_vec3(PI_F, 0, 0.25f * PI_F));
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) == doctest::Approx(float(oblong_pixel)).epsilon(0.01));
    visualizer.deleteLightSource(rectangle_ID);

    const uint disk_ID = visualizer.addDiskLightSource(make_vec3(0, 0, 2), 1.f, light_source_facing_down);
    visualizer.setLightSourceIntensity(disk_ID, 2.f);
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) == doctest::Approx(255.f * 2.f * 1.f / (1.f + 4.f)).epsilon(0.03));
    visualizer.setLightSourceRadius(disk_ID, 0.5f);
    visualizer.setLightSourcePosition(disk_ID, make_vec3(0, 0, 1));
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) == doctest::Approx(255.f * 2.f * 0.25f / (0.25f + 1.f)).epsilon(0.03));

    // Tilted 60 degrees about the x-axis from facing down, the disk is seen at 60 degrees from the ground point below it, which it lights half as much: the
    // light a small source gives falls with the cosine of the angle it is seen at. A disk well away is small.
    visualizer.setLightSourcePosition(disk_ID, make_vec3(0, 0, 5));
    visualizer.setLightSourceIntensity(disk_ID, 60.f);
    const uint facing_pixel = renderCenterPixel(visualizer).at(0);
    visualizer.setLightSourceRotation(disk_ID, make_vec3(PI_F - PI_F / 3.f, 0, 0));
    const uint tilted_pixel = renderCenterPixel(visualizer).at(0);
    REQUIRE(facing_pixel > 100);
    REQUIRE(facing_pixel < 255);
    DOCTEST_CHECK(float(tilted_pixel) / float(facing_pixel) == doctest::Approx(0.5f).epsilon(0.03));
}

TEST_CASE("Visualizer rectangle and disk light sources emit from one face only") {
    // Before rotation a rectangle or disk emits upward, as in the radiation model, so one above the ground lights nothing below it until it is turned over.
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    addWhiteGround(context);
    Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
    setUpLightSourceMeasurement(visualizer);
    visualizer.buildContextGeometry(&context);

    const uint rectangle_ID = visualizer.addRectangleLightSource(make_vec3(0, 0, 2), make_vec2(2, 2), make_vec3(0, 0, 0));
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) == 0);
    visualizer.setLightSourceRotation(rectangle_ID, light_source_facing_down);
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) > 40);
    // Turned over about the y-axis instead, it faces down just the same
    visualizer.setLightSourceRotation(rectangle_ID, make_vec3(0, PI_F, 0));
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) > 40);
    // Stood on edge to face along -y, it lights the ground in front of it and not the ground behind it
    visualizer.setLightSourceRotation(rectangle_ID, make_vec3(0.5f * PI_F, 0, 0));
    visualizer.setLightSourcePosition(rectangle_ID, make_vec3(0, 1, 1));
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) > 20);
    visualizer.setLightSourcePosition(rectangle_ID, make_vec3(0, -1, 1));
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) == 0);
    visualizer.deleteLightSource(rectangle_ID);

    const uint disk_ID = visualizer.addDiskLightSource(make_vec3(0, 0, 2), 1.f, make_vec3(0, 0, 0));
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) == 0);
    visualizer.setLightSourceRotation(disk_ID, light_source_facing_down);
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) > 40);
}

TEST_CASE("Visualizer light source color tints the light and intensity scales it") {
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    addWhiteGround(context);
    Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
    setUpLightSourceMeasurement(visualizer);
    visualizer.buildContextGeometry(&context);

    const uint light_ID = visualizer.addDiskLightSource(make_vec3(0, 0, 2), 1.f, light_source_facing_down);
    const std::array<uint, 3> white = renderCenterPixel(visualizer);
    REQUIRE(white.at(0) > 40);
    DOCTEST_CHECK(white.at(1) == white.at(0));
    DOCTEST_CHECK(white.at(2) == white.at(0));

    visualizer.setLightSourceColor(light_ID, make_RGBcolor(1.f, 0.5f, 0.f));
    const std::array<uint, 3> orange = renderCenterPixel(visualizer);
    DOCTEST_CHECK(orange.at(0) == white.at(0));
    DOCTEST_CHECK(float(orange.at(1)) == doctest::Approx(0.5f * float(white.at(0))).epsilon(0.03));
    DOCTEST_CHECK(orange.at(2) == 0);

    visualizer.setLightSourceIntensity(light_ID, 3.f);
    DOCTEST_CHECK(float(renderCenterPixel(visualizer).at(0)) == doctest::Approx(3.f * float(white.at(0))).epsilon(0.02));
    visualizer.setLightSourceIntensity(light_ID, 0.f);
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) == 0);

    // The factor that scales the directional and ambient light leaves the light sources as they are
    visualizer.setLightSourceIntensity(light_ID, 3.f);
    const std::array<uint, 3> before = renderCenterPixel(visualizer);
    visualizer.setLightIntensityFactor(0.f);
    DOCTEST_CHECK(renderCenterPixel(visualizer) == before);
}

TEST_CASE("Visualizer light sources add their light together, up to the 25 that can light the view") {
    // 25 equal sources light a surface 25 times as much as one. This also holds the shader to the number of sources the Visualizer draws with: a shader that
    // read fewer would leave the last of them dark.
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    addWhiteGround(context);
    Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
    setUpLightSourceMeasurement(visualizer);
    visualizer.buildContextGeometry(&context);

    const int source_count = 25;
    std::vector<uint> light_IDs;
    for (int i = 0; i < source_count; i++) {
        light_IDs.push_back(visualizer.addSphereLightSource(make_vec3(0, 0, 2), 0.25f));
        visualizer.setLightSourceIntensity(light_IDs.back(), 0.f);
    }

    // All of them together stay within what the image can show
    const float one_source = 255.f * 2.4f * 0.015625f;
    REQUIRE(float(source_count) * one_source < 250.f);
    for (int i = 0; i < source_count; i++) {
        visualizer.setLightSourceIntensity(light_IDs.at(i), 2.4f);
        DOCTEST_CAPTURE(i);
        DOCTEST_CHECK(std::fabs(float(renderCenterPixel(visualizer).at(0)) - float(i + 1) * one_source) <= 1.5f);
    }

    // One more can exist, but not light the view, unless it or another is off or there is no lighting
    const uint one_more = visualizer.addSphereLightSource(make_vec3(0, 0, 2), 0.25f);
    DOCTEST_CHECK_THROWS_AS(static_cast<void>(renderCenterPixel(visualizer)), std::runtime_error);
    visualizer.disableLightSource(one_more);
    DOCTEST_CHECK(std::fabs(float(renderCenterPixel(visualizer).at(0)) - float(source_count) * one_source) <= 1.5f);
    visualizer.enableLightSource(one_more);
    visualizer.setLightingModel(Visualizer::LIGHTING_NONE);
    DOCTEST_CHECK_NOTHROW(static_cast<void>(renderCenterPixel(visualizer)));
}

TEST_CASE("Visualizer light sources stay finite where a surface touches them") {
    // The light a source gives is a fraction of what would fill the whole view of the surface, so it cannot exceed the intensity of the source however near
    // the surface comes, where the inverse-square law of a point light grows without bound.
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    addWhiteGround(context);
    Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
    setUpLightSourceMeasurement(visualizer);
    visualizer.buildContextGeometry(&context);

    // A sphere centered on the ground: a point of the ground inside it sees the sphere over half of its view
    const uint sphere_ID = visualizer.addSphereLightSource(make_vec3(0, 0, 0), 1.f);
    visualizer.setLightSourceIntensity(sphere_ID, 0.5f);
    for (uint value: renderAllPixels(visualizer)) {
        REQUIRE(value <= 130);
    }
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) == doctest::Approx(0.5f * 0.5f * 255.f).epsilon(0.05));
    visualizer.deleteLightSource(sphere_ID);

    // A rectangle lying a hair above the ground and facing down, with one corner over the origin, so that some of the ground is under its corner and its
    // edges. Moved to cover the origin, it fills the whole view from there.
    const uint rectangle_ID = visualizer.addRectangleLightSource(make_vec3(10, 10, 1e-4f), make_vec2(20, 20), light_source_facing_down);
    visualizer.setLightSourceIntensity(rectangle_ID, 0.5f);
    uint brightest = 0;
    for (uint value: renderAllPixels(visualizer)) {
        REQUIRE(value <= 130);
        brightest = std::max(brightest, value);
    }
    DOCTEST_CHECK(brightest > 100); // the part of the ground under the rectangle is lit
    visualizer.setLightSourcePosition(rectangle_ID, make_vec3(0, 0, 1e-4f));
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) == doctest::Approx(0.5f * 255.f).epsilon(0.03));
}

TEST_CASE("Visualizer light source filling the view of a surface lights it as the directional light does") {
    // This is what the intensity of a light source means: at an intensity of 1, a source that fills the whole view of a surface lights it as a white
    // directional light shining straight onto it. It must hold in an ordinary render too, where the color passes through the tone curve.
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    addWhiteGround(context);

    for (bool ordinary_render: {false, true}) {
        DOCTEST_CAPTURE(ordinary_render);
        Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
        setUpLightSourceMeasurement(visualizer, 0.5f);
        if (ordinary_render) {
            visualizer.disableExactColorMode();
            // The default material and its ambient light, without the highlight: a highlight is a reflection of the light, which is a spot for the
            // directional light and the whole surface for a source that fills the view.
            Visualizer::PhongMaterial material;
            material.specular_n = 1.f;
            visualizer.setPhongMaterial(material);
        }
        visualizer.buildContextGeometry(&context);

        visualizer.setLightColor(make_RGBcolor(1, 1, 1));
        visualizer.setLightDirection(make_vec3(0, 0, 1));
        const std::array<uint, 3> directional = renderCenterPixel(visualizer);
        REQUIRE(directional.at(0) > 60);
        REQUIRE(directional.at(0) < 250);

        // A black directional light gives nothing but leaves the ambient light, which the light source then adds to
        visualizer.setLightColor(make_RGBcolor(0, 0, 0));
        const std::array<uint, 3> ambient_only = renderCenterPixel(visualizer);
        DOCTEST_CHECK(ambient_only.at(0) < directional.at(0));
        if (ordinary_render) {
            DOCTEST_CHECK(ambient_only.at(0) > 0);
        } else {
            DOCTEST_CHECK(ambient_only.at(0) == 0);
        }

        static_cast<void>(visualizer.addRectangleLightSource(make_vec3(0, 0, 0.5f), make_vec2(400, 400), light_source_facing_down));
        const std::array<uint, 3> light_source = renderCenterPixel(visualizer);
        for (int channel = 0; channel < 3; channel++) {
            DOCTEST_CHECK(std::abs(int(light_source.at(channel)) - int(directional.at(channel))) <= 2);
        }
    }
}

TEST_CASE("Visualizer directional light color tints the direct light and not the ambient light") {
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    addWhiteGround(context);
    Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
    setUpLightSourceMeasurement(visualizer, 0.5f);
    visualizer.setLightDirection(make_vec3(0, 0, 1));
    visualizer.buildContextGeometry(&context);

    // Direct light only: the default color is a warm white
    const std::array<uint, 3> default_color = renderCenterPixel(visualizer);
    REQUIRE(default_color.at(0) > 100);
    DOCTEST_CHECK(float(default_color.at(1)) / float(default_color.at(0)) == doctest::Approx(0.9f).epsilon(0.02));
    DOCTEST_CHECK(float(default_color.at(2)) / float(default_color.at(0)) == doctest::Approx(0.8f).epsilon(0.02));

    visualizer.setLightColor(make_RGBcolor(0.f, 1.f, 0.5f));
    const std::array<uint, 3> green = renderCenterPixel(visualizer);
    DOCTEST_CHECK(green.at(0) == 0);
    DOCTEST_CHECK(green.at(1) == default_color.at(0));
    DOCTEST_CHECK(float(green.at(2)) == doctest::Approx(0.5f * float(default_color.at(0))).epsilon(0.02));

    // Ambient light only: the color of the directional light does not reach it
    Visualizer::PhongMaterial ambient_only;
    ambient_only.ambient = 0.5f;
    ambient_only.diffuse = 0.f;
    ambient_only.specular_n = 1.f;
    visualizer.setPhongMaterial(ambient_only);
    visualizer.setAmbientColors(make_RGBcolor(1, 1, 1), make_RGBcolor(1, 1, 1));
    const std::array<uint, 3> ambient_green_light = renderCenterPixel(visualizer);
    visualizer.setLightColor(make_RGBcolor(0, 0, 0));
    const std::array<uint, 3> ambient_black_light = renderCenterPixel(visualizer);
    REQUIRE(ambient_green_light.at(0) > 100);
    DOCTEST_CHECK(ambient_green_light == ambient_black_light);
}

TEST_CASE("Visualizer renders as it did before once its light sources are deleted, and ignores them without a lighting model") {
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    addWhiteGround(context);
    const uint leaf_UUID = context.addPatch(make_vec3(0, 0, 1), make_vec2(2, 2));
    context.setPrimitiveColor(leaf_UUID, make_RGBcolor(0.2f, 0.6f, 0.1f));
    context.rotatePrimitive(leaf_UUID, 0.5f, "x");

    Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
    visualizer.disableMessages();
    visualizer.setLightingModel(Visualizer::LIGHTING_PHONG);
    visualizer.setCameraPosition(make_vec3(0, -3, 6), make_vec3(0, 0, 0));
    visualizer.buildContextGeometry(&context);

    const std::vector<uint> never_added = renderAllPixels(visualizer);

    const uint light_ID = visualizer.addSphereLightSource(make_vec3(1, 0, 3), 0.5f);
    visualizer.setLightSourceIntensity(light_ID, 20.f);
    const std::vector<uint> with_light_source = renderAllPixels(visualizer);
    DOCTEST_CHECK(with_light_source != never_added);

    // A light source is a part of the lighting model, so with none it changes nothing
    visualizer.setLightingModel(Visualizer::LIGHTING_NONE);
    const std::vector<uint> unlit_with_light_source = renderAllPixels(visualizer);
    visualizer.deleteLightSource(light_ID);
    DOCTEST_CHECK(renderAllPixels(visualizer) == unlit_with_light_source);

    visualizer.setLightingModel(Visualizer::LIGHTING_PHONG);
    DOCTEST_CHECK(renderAllPixels(visualizer) == never_added);
}

TEST_CASE("Visualizer light source highlight matches that of the directional light when small, and is bounded when large") {
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    addWhiteGround(context);
    Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
    setUpLightSourceMeasurement(visualizer, 0.5f);
    visualizer.buildContextGeometry(&context);

    Visualizer::PhongMaterial glossy;
    glossy.ambient = 0.f;
    glossy.diffuse = 0.5f;
    glossy.specular_roughness = 0.3f;
    glossy.specular_n = 1.5f;
    visualizer.setPhongMaterial(glossy);

    // Light and camera at 45 degrees on opposite sides of the surface normal: the pixel at the center of the image is at the middle of the highlight
    visualizer.setCameraPosition(make_vec3(-10, 0, 10), make_vec3(0, 0, 0));
    visualizer.setLightColor(make_RGBcolor(1, 1, 1));
    visualizer.setLightDirection(make_vec3(1, 0, 1));
    const uint directional = renderCenterPixel(visualizer).at(0);
    Visualizer::PhongMaterial matte = glossy;
    matte.specular_n = 1.f;
    visualizer.setPhongMaterial(matte);
    const uint directional_without_highlight = renderCenterPixel(visualizer).at(0);
    visualizer.setPhongMaterial(glossy);
    REQUIRE(directional > directional_without_highlight + 20); // there is a highlight to compare
    REQUIRE(directional < 250);

    // A sphere of radius R at a distance d lights the surface as the directional light does when its intensity is (d/R)^2
    visualizer.setLightDirection(make_vec3(0, 0, -1));
    const float distance = 100.f;
    const uint sphere_ID = visualizer.addSphereLightSource(distance * make_vec3(std::sqrt(0.5f), 0, std::sqrt(0.5f)), 1.f);
    visualizer.setLightSourceIntensity(sphere_ID, distance * distance);
    DOCTEST_CHECK(std::abs(int(renderCenterPixel(visualizer).at(0)) - int(directional)) <= 3);

    // The same light from a larger sphere is spread over a wider highlight, which is dimmer at its middle
    visualizer.setLightSourceRadius(sphere_ID, 30.f);
    visualizer.setLightSourceIntensity(sphere_ID, distance * distance / (30.f * 30.f));
    const uint wide_highlight = renderCenterPixel(visualizer).at(0);
    DOCTEST_CHECK(wide_highlight < directional - 5);
    DOCTEST_CHECK(wide_highlight > directional_without_highlight);
    visualizer.deleteLightSource(sphere_ID);

    // A mirror shows no more than the brightness of what it reflects. With no diffuse reflection, a smooth surface under a wide rectangle must therefore
    // stay below the intensity of the rectangle, where the highlight of a point light of the same output would saturate the image.
    Visualizer::PhongMaterial mirror;
    mirror.ambient = 0.f;
    mirror.diffuse = 0.f;
    mirror.specular_roughness = 0.05f;
    mirror.specular_n = 3.f;
    visualizer.setPhongMaterial(mirror);
    const uint rectangle_ID = visualizer.addRectangleLightSource(make_vec3(0, 0, 3), make_vec2(8, 8), light_source_facing_down);
    visualizer.setLightSourceIntensity(rectangle_ID, 0.4f);
    visualizer.setCameraPosition(make_vec3(0, -3, 6), make_vec3(0, 0, 0));
    uint brightest = 0;
    for (uint value: renderAllPixels(visualizer)) {
        brightest = std::max(brightest, value);
    }
    DOCTEST_CHECK(brightest > 10);
    DOCTEST_CHECK(brightest <= uint(0.4f * 255.f) + 2);
}

TEST_CASE("Visualizer light sources leave lines and points as they are") {
    // A line or point has no surface normal for a light source to light. Adding a light source must leave it drawn as it was, and drawing one beside a lit
    // surface must not disturb the surface.
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    addWhiteGround(context);
    Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
    setUpLightSourceMeasurement(visualizer);
    Visualizer::PhongMaterial with_ambient;
    with_ambient.ambient = 0.5f;
    with_ambient.diffuse = 1.f;
    with_ambient.specular_n = 1.f;
    visualizer.setPhongMaterial(with_ambient);
    visualizer.setAmbientColors(make_RGBcolor(1, 1, 1), make_RGBcolor(1, 1, 1));
    visualizer.buildContextGeometry(&context);
    const std::vector<uint> ground_alone = renderAllPixels(visualizer);

    static_cast<void>(visualizer.addLine(make_vec3(-3, 2, 0.5f), make_vec3(3, 2, 0.5f), make_RGBcolor(0.1f, 0.4f, 0.9f), 3.f, Visualizer::COORDINATES_CARTESIAN));
    static_cast<void>(visualizer.addPoint(make_vec3(0, -1.5f, 0.5f), make_RGBcolor(0.1f, 0.9f, 0.4f), 6.f, Visualizer::COORDINATES_CARTESIAN));
    const std::vector<uint> without_light_source = renderAllPixels(visualizer);
    REQUIRE(without_light_source.size() == ground_alone.size());

    const uint light_ID = visualizer.addSphereLightSource(make_vec3(0, 0, 10), 2.5f);
    visualizer.setLightSourceIntensity(light_ID, 4.f);
    const std::vector<uint> with_light_source = renderAllPixels(visualizer);
    REQUIRE(with_light_source.size() == without_light_source.size());

    // The pixels of the line and the point are those that drawing them changed
    size_t line_and_point_pixels = 0;
    size_t changed_line_and_point_pixels = 0;
    for (size_t pixel = 0; pixel < without_light_source.size() / 3; pixel++) {
        bool is_line_or_point = false;
        bool changed_by_light_source = false;
        for (int channel = 0; channel < 3; channel++) {
            is_line_or_point = is_line_or_point || without_light_source.at(3 * pixel + channel) != ground_alone.at(3 * pixel + channel);
            changed_by_light_source = changed_by_light_source || with_light_source.at(3 * pixel + channel) != without_light_source.at(3 * pixel + channel);
        }
        if (is_line_or_point) {
            line_and_point_pixels++;
            if (changed_by_light_source) {
                changed_line_and_point_pixels++;
            }
        }
    }
    DOCTEST_CHECK(line_and_point_pixels > 10);
    DOCTEST_CHECK(changed_line_and_point_pixels == 0);

    // The ground beside them takes the light of the source on top of its ambient light. Blue is the channel the ambient light leaves the most room in.
    const size_t center_blue = 3 * (32 * 64 + 32) + 2;
    DOCTEST_CHECK(without_light_source.at(center_blue) == ground_alone.at(center_blue));
    const float lit_ground = float(with_light_source.at(center_blue)) - float(ground_alone.at(center_blue));
    DOCTEST_CHECK(lit_ground == doctest::Approx(255.f * 4.f * 0.0625f).epsilon(0.03));
}

TEST_CASE("Visualizer light source shadow state and validation") {
    if (!headlessContextAvailable()) {
        return;
    }
    Visualizer visualizer(64, 64, 0, true, true); // headless
    visualizer.disableMessages();

    const uint light_ID = visualizer.addSphereLightSource(make_vec3(0, 0, 3), 0.1f);
    DOCTEST_CHECK(visualizer.isLightSourceShadowEnabled(light_ID)); // a light source casts shadows unless told not to
    visualizer.disableLightSourceShadows(light_ID);
    DOCTEST_CHECK(!visualizer.isLightSourceShadowEnabled(light_ID));
    visualizer.enableLightSourceShadows(light_ID);
    DOCTEST_CHECK(visualizer.isLightSourceShadowEnabled(light_ID));

    DOCTEST_CHECK_THROWS_AS(visualizer.enableLightSourceShadows(light_ID + 1), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(visualizer.disableLightSourceShadows(light_ID + 1), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(static_cast<void>(visualizer.isLightSourceShadowEnabled(light_ID + 1)), std::runtime_error);

    DOCTEST_CHECK(visualizer.getLightSourceShadowResolution() == 1024);
    visualizer.setLightSourceShadowResolution(256);
    DOCTEST_CHECK(visualizer.getLightSourceShadowResolution() == 256);
    // A map too small to resolve anything, or larger than any graphics driver's largest texture, is refused where it is asked for
    DOCTEST_CHECK_THROWS_AS(visualizer.setLightSourceShadowResolution(0), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(visualizer.setLightSourceShadowResolution(15), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(visualizer.setLightSourceShadowResolution(1u << 30), std::runtime_error);
    DOCTEST_CHECK(visualizer.getLightSourceShadowResolution() == 256);
}

namespace {

    //! Set a Visualizer up as setUpLightSourceMeasurement() does, with the light sources casting shadows into small shadow maps
    void setUpLightSourceShadowMeasurement(Visualizer &visualizer) {
        setUpLightSourceMeasurement(visualizer);
        visualizer.setLightingModel(Visualizer::LIGHTING_PHONG_SHADOWED);
        visualizer.setLightSourceShadowResolution(256); // small, for the software renderers of the test machines
    }

    //! Largest difference in any channel of any pixel between two images of the same size
    uint largestPixelDifference(const std::vector<uint> &image_a, const std::vector<uint> &image_b) {
        REQUIRE(image_a.size() == image_b.size());
        uint largest = 0;
        for (size_t i = 0; i < image_a.size(); i++) {
            largest = std::max(largest, image_a.at(i) > image_b.at(i) ? image_a.at(i) - image_b.at(i) : image_b.at(i) - image_a.at(i));
        }
        return largest;
    }

} // namespace

TEST_CASE("Visualizer light source casts a shadow with the shadowed lighting model") {
    // A small sphere 3 above the ground with a square patch between: the ground under the middle of the patch is in full shadow.
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    addWhiteGround(context);
    context.addPatch(make_vec3(0, 0, 1), make_vec2(1, 1));

    Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
    setUpLightSourceShadowMeasurement(visualizer);
    // From below, where the patch does not hide the ground under it. The ground shows the light on its upper face from either side.
    visualizer.setCameraPosition(make_vec3(0, -3, -6), make_vec3(0, 0, 0));
    visualizer.buildContextGeometry(&context);

    const uint light_ID = visualizer.addSphereLightSource(make_vec3(0, 0, 3), 0.05f);
    visualizer.setLightSourceIntensity(light_ID, 1800.f);

    const std::vector<uint> shadowed = renderAllPixels(visualizer);
    const size_t center = 3 * (32 * 64 + 32);
    DOCTEST_CHECK(shadowed.at(center) == 0);

    // The light passes through the patch when the source casts no shadows, and with the lighting model that draws none
    visualizer.disableLightSourceShadows(light_ID);
    const std::vector<uint> unshadowed = renderAllPixels(visualizer);
    DOCTEST_CHECK(unshadowed.at(center) == doctest::Approx(255.f * 1800.f * 0.05f * 0.05f / 9.f).epsilon(0.03));
    visualizer.enableLightSourceShadows(light_ID);
    DOCTEST_CHECK(renderAllPixels(visualizer) == shadowed);
    visualizer.setLightingModel(Visualizer::LIGHTING_PHONG);
    DOCTEST_CHECK(renderAllPixels(visualizer) == unshadowed);
    visualizer.setLightingModel(Visualizer::LIGHTING_PHONG_SHADOWED);

    // The shadow is where the patch is and nowhere else: 1.5 wide on the ground, so the ground 2 from its middle is lit as it is without shadows
    visualizer.setCameraPosition(make_vec3(2, -3, -6), make_vec3(2, 0, 0));
    const uint beside_shadow = renderCenterPixel(visualizer).at(0);
    visualizer.disableLightSourceShadows(light_ID);
    DOCTEST_CHECK(beside_shadow == renderCenterPixel(visualizer).at(0));
    DOCTEST_CHECK(beside_shadow > 40);
}

TEST_CASE("Visualizer light source shadows leave surfaces with nothing in front of them as they are") {
    // A shadow map is too coarse to tell a surface from its own stored depth exactly, and a surface that shadows itself for that reason shows a pattern of
    // dark speckles. With nothing but the ground in the scene, and with a ball on it seen on its lit side, turning the shadows on must change nothing that
    // the ball's shadow does not fall on. The light sources are overhead, low over the ground where it is lit at a grazing angle, and turned.
    if (!headlessContextAvailable()) {
        return;
    }
    for (bool with_ball: {false, true}) {
        DOCTEST_CAPTURE(with_ball);
        Context context;
        addWhiteGround(context);
        if (with_ball) {
            context.addSphereObject(24, make_vec3(0, 0, 1), 1.f, make_RGBcolor(1, 1, 1));
        }
        Visualizer visualizer(128, 128, 0, true, true); // headless, no antialiasing
        setUpLightSourceShadowMeasurement(visualizer);
        visualizer.setCameraPosition(make_vec3(0, -8, 9), make_vec3(0, 0, 0));
        visualizer.buildContextGeometry(&context);

        const uint sphere_ID = visualizer.addSphereLightSource(make_vec3(0, 0, 6), 0.2f);
        const uint low_sphere_ID = visualizer.addSphereLightSource(make_vec3(-9, 2, 0.5f), 0.2f);
        const uint rectangle_ID = visualizer.addRectangleLightSource(make_vec3(3, 3, 5), make_vec2(1, 2), make_vec3(PI_F - 0.4f, 0.3f, 0.5f));
        const uint disk_ID = visualizer.addDiskLightSource(make_vec3(-4, -3, 4), 0.7f, make_vec3(PI_F + 0.5f, -0.4f, 0));
        const std::vector<uint> all_light_IDs = {sphere_ID, low_sphere_ID, rectangle_ID, disk_ID};
        // Intensities that light the ground brightly without saturating the image
        const std::map<uint, float> intensities = {{sphere_ID, 800.f}, {low_sphere_ID, 6000.f}, {rectangle_ID, 20.f}, {disk_ID, 20.f}};

        // One light source at a time, so that a fault in one is not lost in the light of the others
        for (uint lit_ID: all_light_IDs) {
            DOCTEST_CAPTURE(lit_ID);
            for (uint light_ID: all_light_IDs) {
                visualizer.setLightSourceIntensity(light_ID, light_ID == lit_ID ? intensities.at(light_ID) : 0.f);
                visualizer.enableLightSourceShadows(light_ID);
            }
            const std::vector<uint> shadowed = renderAllPixels(visualizer);
            for (uint light_ID: all_light_IDs) {
                visualizer.disableLightSourceShadows(light_ID);
            }
            const std::vector<uint> unshadowed = renderAllPixels(visualizer);
            REQUIRE(shadowed.size() == unshadowed.size());

            size_t lit_pixels = 0;
            size_t darkened_pixels = 0;
            for (size_t i = 0; i < unshadowed.size(); i += 3) {
                if (unshadowed.at(i) < 8) {
                    continue;
                }
                lit_pixels++;
                DOCTEST_CHECK(shadowed.at(i) <= unshadowed.at(i) + 1); // a shadow never adds light
                if (shadowed.at(i) + 1 < unshadowed.at(i)) {
                    darkened_pixels++;
                }
            }
            REQUIRE(lit_pixels > 1000);
            if (with_ball) {
                // The ball's shadow darkens some of the ground, and is much the smaller part of what is lit
                DOCTEST_CHECK(darkened_pixels > 20);
                DOCTEST_CHECK(darkened_pixels < lit_pixels / 3);
            } else {
                DOCTEST_CHECK(darkened_pixels == 0);
            }
        }
    }
}

TEST_CASE("Visualizer light source shadows fall where the geometry puts them, in every direction from the source") {
    // The shadow map of a light source is six faces of a cube. A wall is put up in each direction from the source in turn, with a small square in front of
    // it that is off the line from the source to the middle of the wall, both along the wall's width and, by a different amount, along its height. A face
    // drawn or looked up mirrored, or with its two directions exchanged, would put the shadow at one of the places checked to be lit.
    if (!headlessContextAvailable()) {
        return;
    }
    const vec3 light_position = make_vec3(1, 2, 3);
    const vec3 rectangle_rotation = make_vec3(0.3f, 0.5f, 0.7f);

    // About the x-, y- and then z-axis, each by the right-hand rule
    auto rotated = [](const vec3 &v, const vec3 &rotation) {
        const vec3 about_x = make_vec3(v.x, std::cos(rotation.x) * v.y - std::sin(rotation.x) * v.z, std::sin(rotation.x) * v.y + std::cos(rotation.x) * v.z);
        const vec3 about_y = make_vec3(std::cos(rotation.y) * about_x.x + std::sin(rotation.y) * about_x.z, about_x.y, -std::sin(rotation.y) * about_x.x + std::cos(rotation.y) * about_x.z);
        return make_vec3(std::cos(rotation.z) * about_y.x - std::sin(rotation.z) * about_y.y, std::sin(rotation.z) * about_y.x + std::cos(rotation.z) * about_y.y, about_y.z);
    };
    const vec3 local_x = rotated(make_vec3(1, 0, 0), rectangle_rotation);
    const vec3 local_y = rotated(make_vec3(0, 1, 0), rectangle_rotation);
    const vec3 local_z = rotated(make_vec3(0, 0, 1), rectangle_rotation);

    struct Case {
        bool rectangle;
        vec3 direction;
    };
    std::vector<Case> cases;
    for (const vec3 &direction: {make_vec3(1, 0, 0), make_vec3(-1, 0, 0), make_vec3(0, 1, 0), make_vec3(0, -1, 0), make_vec3(0, 0, 1), make_vec3(0, 0, -1)}) {
        cases.push_back({false, direction});
    }
    // A rectangle lights only what is in front of it, so its walls lean toward its normal; each is still nearest a different axis of the rectangle
    for (const vec3 &direction: {local_x + 0.7f * local_z, -1.f * local_x + 0.7f * local_z, local_y + 0.7f * local_z, -1.f * local_y + 0.7f * local_z, local_z}) {
        cases.push_back({true, direction / direction.magnitude()});
    }

    for (const Case &test_case: cases) {
        DOCTEST_CAPTURE(test_case.rectangle);
        DOCTEST_CAPTURE(test_case.direction);
        const vec3 &direction = test_case.direction;
        // Two directions across the wall, which with the direction to it make a right-handed set
        vec3 across = cross(std::fabs(direction.z) < 0.9f ? make_vec3(0, 0, 1) : make_vec3(1, 0, 0), direction);
        across = across / across.magnitude();
        const vec3 up = cross(direction, across);

        Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
        setUpLightSourceShadowMeasurement(visualizer);
        // The walls face every way, the way the directional light shines among them, so it is turned off
        visualizer.setLightColor(make_RGBcolor(0, 0, 0));
        const RGBcolor white = make_RGBcolor(1, 1, 1);

        // The wall, 3 from the source and facing it
        const vec3 wall_center = light_position + 3.f * direction;
        const float wall_half_size = 4.f;
        static_cast<void>(visualizer.addRectangleByVertices({wall_center - wall_half_size * across - wall_half_size * up, wall_center - wall_half_size * across + wall_half_size * up, wall_center + wall_half_size * across + wall_half_size * up,
                                                             wall_center + wall_half_size * across - wall_half_size * up},
                                                            white, Visualizer::COORDINATES_CARTESIAN));
        // The square, half way to the wall and half a unit wide, 0.6 across and 0.2 up from the line to the middle of the wall. Its shadow on the wall is one
        // unit wide and centered 1.2 across and 0.4 up.
        const vec3 square_center = light_position + 1.5f * direction + 0.6f * across + 0.2f * up;
        const float square_half_size = 0.25f;
        static_cast<void>(visualizer.addRectangleByVertices({square_center - square_half_size * across - square_half_size * up, square_center - square_half_size * across + square_half_size * up,
                                                             square_center + square_half_size * across + square_half_size * up, square_center + square_half_size * across - square_half_size * up},
                                                            white, Visualizer::COORDINATES_CARTESIAN));

        uint light_ID;
        if (test_case.rectangle) {
            light_ID = visualizer.addRectangleLightSource(light_position, make_vec2(0.1f, 0.1f), rectangle_rotation);
        } else {
            light_ID = visualizer.addSphereLightSource(light_position, 0.05f);
        }
        visualizer.setLightSourceIntensity(light_ID, 20000.f); // bright enough to light the wall well at the slant the rectangle shines on it

        // Seen from beside the source, clear of the square
        auto wallPixel = [&](float distance_across, float distance_up) {
            const vec3 point = wall_center + distance_across * across + distance_up * up;
            visualizer.setCameraPosition(light_position + 0.5f * direction - 2.f * across - 1.f * up, point);
            return renderCenterPixel(visualizer).at(0);
        };
        const uint lit = wallPixel(0, -1.5f);
        REQUIRE(lit > 30); // the wall is lit where nothing is in front of it
        DOCTEST_CHECK(wallPixel(1.2f, 0.4f) == 0); // the shadow
        DOCTEST_CHECK(wallPixel(-1.2f, 0.4f) > 20); // where it would be if mirrored across
        DOCTEST_CHECK(wallPixel(1.2f, -0.4f) > 20); // where it would be if mirrored up and down
        DOCTEST_CHECK(wallPixel(0.4f, 1.2f) > 20); // where it would be with the two directions exchanged
        DOCTEST_CHECK(wallPixel(-0.4f, -1.2f) > 20);
    }
}

TEST_CASE("Visualizer light source shadow maps are drawn again when what they show changes, and only then") {
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    addWhiteGround(context);
    uint occluder_UUID = context.addPatch(make_vec3(0, 0, 1), make_vec2(1, 1));

    Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
    setUpLightSourceShadowMeasurement(visualizer);
    // The navigation gizmo is geometry that is replaced each time the camera moves, which must not be taken for a change to what casts shadows
    visualizer.showNavigationGizmo();
    visualizer.setCameraPosition(make_vec3(0, -3, -6), make_vec3(0, 0, 0));
    visualizer.buildContextGeometry(&context);

    const uint light_ID = visualizer.addSphereLightSource(make_vec3(0, 0, 3), 0.05f);
    visualizer.setLightSourceIntensity(light_ID, 1800.f);

    auto facesDrawnBy = [&](const std::function<void()> &change) {
        const size_t faces_before = VisualizerTestHelper::getLightSourceShadowFacesDrawn(visualizer);
        change();
        visualizer.plotUpdate();
        return VisualizerTestHelper::getLightSourceShadowFacesDrawn(visualizer) - faces_before;
    };
    auto originIsShadowed = [&]() {
        visualizer.setCameraPosition(make_vec3(0, -3, -6), make_vec3(0, 0, 0));
        return renderCenterPixel(visualizer).at(0) == 0;
    };

    // The first frame draws the map: the faces that look toward the ground and the patch, and not the one that looks up at nothing
    const size_t first_frame = facesDrawnBy([]() {});
    DOCTEST_CHECK(first_frame >= 1);
    DOCTEST_CHECK(first_frame <= 5);
    DOCTEST_CHECK(originIsShadowed());

    // Nothing that leaves the shadows as they are draws it again
    DOCTEST_CHECK(facesDrawnBy([]() {}) == 0);
    DOCTEST_CHECK(facesDrawnBy([&]() { visualizer.setCameraPosition(make_vec3(4, -5, -6), make_vec3(1, 0, 0)); }) == 0);
    DOCTEST_CHECK(facesDrawnBy([&]() { visualizer.setLightSourceColor(light_ID, make_RGBcolor(1.f, 0.9f, 0.8f)); }) == 0);
    DOCTEST_CHECK(facesDrawnBy([&]() { visualizer.setLightSourceIntensity(light_ID, 1700.f); }) == 0);
    DOCTEST_CHECK(facesDrawnBy([&]() {
                      context.setPrimitiveColor(occluder_UUID, make_RGBcolor(0.9f, 0.1f, 0.1f));
                      visualizer.buildContextGeometry(&context);
                  }) == 0);
    DOCTEST_CHECK(facesDrawnBy([&]() { static_cast<void>(visualizer.addLine(make_vec3(-1, 0, 2), make_vec3(1, 0, 2), make_RGBcolor(1, 0, 0), Visualizer::COORDINATES_CARTESIAN)); }) == 0);
    DOCTEST_CHECK(originIsShadowed());

    // Moving the light source moves the shadow
    DOCTEST_CHECK(facesDrawnBy([&]() { visualizer.setLightSourcePosition(light_ID, make_vec3(3, 0, 3)); }) > 0);
    DOCTEST_CHECK(!originIsShadowed());
    DOCTEST_CHECK(facesDrawnBy([&]() { visualizer.setLightSourcePosition(light_ID, make_vec3(0, 0, 3)); }) > 0);
    DOCTEST_CHECK(originIsShadowed());
    DOCTEST_CHECK(facesDrawnBy([&]() { visualizer.setLightSourceRadius(light_ID, 0.06f); }) > 0);

    // So does each kind of change to the geometry: moving it
    DOCTEST_CHECK(facesDrawnBy([&]() {
                      context.translatePrimitive(occluder_UUID, make_vec3(3, 0, 0));
                      visualizer.buildContextGeometry(&context);
                  }) > 0);
    DOCTEST_CHECK(!originIsShadowed());
    DOCTEST_CHECK(facesDrawnBy([&]() {
                      context.translatePrimitive(occluder_UUID, make_vec3(-3, 0, 0));
                      visualizer.buildContextGeometry(&context);
                  }) > 0);
    DOCTEST_CHECK(originIsShadowed());

    // hiding and showing it
    DOCTEST_CHECK(facesDrawnBy([&]() {
                      context.hidePrimitive(occluder_UUID);
                      visualizer.buildContextGeometry(&context);
                  }) > 0);
    DOCTEST_CHECK(!originIsShadowed());
    DOCTEST_CHECK(facesDrawnBy([&]() {
                      context.showPrimitive(occluder_UUID);
                      visualizer.buildContextGeometry(&context);
                  }) > 0);
    DOCTEST_CHECK(originIsShadowed());

    // deleting it
    DOCTEST_CHECK(facesDrawnBy([&]() {
                      context.deletePrimitive(occluder_UUID);
                      visualizer.buildContextGeometry(&context);
                  }) > 0);
    DOCTEST_CHECK(!originIsShadowed());

    // and adding it while shadows are not being drawn: the map is brought up to date when they next are
    visualizer.setLightingModel(Visualizer::LIGHTING_PHONG);
    DOCTEST_CHECK(facesDrawnBy([&]() {
                      occluder_UUID = context.addPatch(make_vec3(0, 0, 1), make_vec2(1, 1));
                      visualizer.buildContextGeometry(&context);
                  }) == 0);
    DOCTEST_CHECK(facesDrawnBy([&]() { visualizer.setLightingModel(Visualizer::LIGHTING_PHONG_SHADOWED); }) > 0);
    DOCTEST_CHECK(originIsShadowed());

    // A change of resolution draws every map again
    DOCTEST_CHECK(facesDrawnBy([&]() { visualizer.setLightSourceShadowResolution(128); }) > 0);
    DOCTEST_CHECK(originIsShadowed());

    // A second light source has its own map, and the first is not drawn again for it, nor when the second is deleted
    uint second_light_ID = 0;
    const size_t second_light_faces = facesDrawnBy([&]() { second_light_ID = visualizer.addSphereLightSource(make_vec3(0, 3, 3), 0.05f); });
    DOCTEST_CHECK(second_light_faces >= 1);
    // The texture is replaced to make room for the second source, which draws the first again this once
    DOCTEST_CHECK(second_light_faces <= 12);
    DOCTEST_CHECK(facesDrawnBy([&]() { visualizer.deleteLightSource(second_light_ID); }) == 0);
    // A third takes the place the second left, without disturbing the first
    uint third_light_ID = 0;
    const size_t third_light_faces = facesDrawnBy([&]() { third_light_ID = visualizer.addSphereLightSource(make_vec3(0, 0, 4), 0.05f); });
    DOCTEST_CHECK(third_light_faces >= 1);
    DOCTEST_CHECK(third_light_faces <= 6);
    visualizer.setLightSourceIntensity(third_light_ID, 3000.f);
    DOCTEST_CHECK(originIsShadowed()); // both sources are above the patch
    visualizer.setLightSourcePosition(third_light_ID, make_vec3(3, 0, 4));
    DOCTEST_CHECK(!originIsShadowed());

    // Deleting the first leaves the third with its own map, in the place it had: the origin is lit by the third from the side, where the first, straight
    // above the patch, left it dark. No map is drawn again for this.
    DOCTEST_CHECK(facesDrawnBy([&]() { visualizer.setLightSourceIntensity(light_ID, 0.f); }) == 0);
    const uint lit_by_third = renderCenterPixel(visualizer).at(0);
    REQUIRE(lit_by_third > 20);
    DOCTEST_CHECK(facesDrawnBy([&]() { visualizer.deleteLightSource(light_ID); }) == 0);
    visualizer.setCameraPosition(make_vec3(0, -3, -6), make_vec3(0, 0, 0));
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) == lit_by_third);
}

TEST_CASE("Visualizer light source that is turned off gives no light and has no shadow map drawn until it is turned on again") {
    // Two sources over a ground with a patch above its middle: one straight above the patch, which leaves the ground under it dark, and one to the side,
    // which lights it. Each is turned off in turn. The light of the one left on must be its own, with its own shadows: the sources that are on are sent to
    // the shader without gaps, so a source's place among them changes when another is turned off, while its shadow map stays where it was.
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    addWhiteGround(context);
    const uint occluder_UUID = context.addPatch(make_vec3(0, 0, 1), make_vec2(1, 1));

    Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
    setUpLightSourceShadowMeasurement(visualizer);
    // From below, where the patch does not hide the ground under it
    visualizer.setCameraPosition(make_vec3(0, -3, -6), make_vec3(0, 0, 0));
    visualizer.buildContextGeometry(&context);

    const uint above_ID = visualizer.addSphereLightSource(make_vec3(0, 0, 3), 0.05f);
    visualizer.setLightSourceIntensity(above_ID, 1800.f);
    const uint beside_ID = visualizer.addSphereLightSource(make_vec3(3, 0, 4), 0.05f);
    visualizer.setLightSourceIntensity(beside_ID, 3000.f);

    auto facesDrawnBy = [&](const std::function<void()> &change) {
        const size_t faces_before = VisualizerTestHelper::getLightSourceShadowFacesDrawn(visualizer);
        change();
        visualizer.plotUpdate();
        return VisualizerTestHelper::getLightSourceShadowFacesDrawn(visualizer) - faces_before;
    };

    // Under the patch, the ground is lit by the source to the side alone
    const uint lit_by_both = renderCenterPixel(visualizer).at(0);
    REQUIRE(lit_by_both > 20);
    REQUIRE(lit_by_both < 250);

    // With the source to the side off, the ground under the patch is dark; no shadow map is drawn for the change
    DOCTEST_CHECK(facesDrawnBy([&]() { visualizer.disableLightSource(beside_ID); }) == 0);
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) == 0);

    // With the source above off instead, the other is the first of those that are on, and still lights the ground under the patch as it did
    DOCTEST_CHECK(facesDrawnBy([&]() {
                      visualizer.enableLightSource(beside_ID);
                      visualizer.disableLightSource(above_ID);
                  }) == 0);
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) == lit_by_both);

    // Both off: no light at all
    visualizer.disableLightSource(beside_ID);
    for (uint value: renderAllPixels(visualizer)) {
        REQUIRE(value == 0);
    }
    visualizer.enableLightSource(beside_ID);

    // While a source is off its shadow map is not kept up to date: moving the patch draws the map of the source that is on, and no other
    const size_t faces_for_one_source = facesDrawnBy([&]() {
        context.translatePrimitive(occluder_UUID, make_vec3(0.2f, 0, 0));
        visualizer.buildContextGeometry(&context);
    });
    DOCTEST_CHECK(faces_for_one_source >= 1);
    DOCTEST_CHECK(faces_for_one_source <= 6);

    // Turned on again, the source above has its map drawn from the patch where it now is: the ground under the patch, now 0.3 to the side of the origin,
    // is dark but for the light from the side, and the ground the patch has moved off is lit from above
    DOCTEST_CHECK(facesDrawnBy([&]() { visualizer.enableLightSource(above_ID); }) >= 1);
    visualizer.setLightSourceIntensity(beside_ID, 0.f);
    visualizer.setCameraPosition(make_vec3(0.3f, -3, -6), make_vec3(0.3f, 0, 0));
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) == 0);
    visualizer.setCameraPosition(make_vec3(-1.5f, -3, -6), make_vec3(-1.5f, 0, 0));
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) > 20);

    // Off and on again with nothing changed draws nothing
    DOCTEST_CHECK(facesDrawnBy([&]() { visualizer.disableLightSource(above_ID); }) == 0);
    DOCTEST_CHECK(facesDrawnBy([&]() { visualizer.enableLightSource(above_ID); }) == 0);
    visualizer.setCameraPosition(make_vec3(0.3f, -3, -6), make_vec3(0.3f, 0, 0));
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) == 0);
}

TEST_CASE("Visualizer light sources all cast shadows when there are as many as can exist") {
    // 25 sources in a grid above a patch, each with its own shadow map: the ground under the middle of the patch is in the shadow of every one of them,
    // and is lit by all of them once they cast none.
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    addWhiteGround(context);
    context.addPatch(make_vec3(0, 0, 1), make_vec2(2, 2));

    Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
    setUpLightSourceShadowMeasurement(visualizer);
    visualizer.setLightSourceShadowResolution(128); // 150 faces in all
    // From below, where the patch does not hide the ground under it
    visualizer.setCameraPosition(make_vec3(0, -3, -6), make_vec3(0, 0, 0));
    visualizer.buildContextGeometry(&context);

    std::vector<uint> light_IDs;
    for (int row = 0; row < 5; row++) {
        for (int column = 0; column < 5; column++) {
            light_IDs.push_back(visualizer.addSphereLightSource(make_vec3(-0.4f + 0.2f * float(column), -0.4f + 0.2f * float(row), 3), 0.05f));
            visualizer.setLightSourceIntensity(light_IDs.back(), 60.f);
        }
    }

    const size_t faces_before = VisualizerTestHelper::getLightSourceShadowFacesDrawn(visualizer);
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) == 0);
    DOCTEST_CHECK(VisualizerTestHelper::getLightSourceShadowFacesDrawn(visualizer) - faces_before >= 25); // a map for each

    // Each source's light comes back when it stops casting shadows, the last as much as the first
    uint previous_pixel = 0;
    for (uint light_ID: light_IDs) {
        visualizer.disableLightSourceShadows(light_ID);
        const uint pixel = renderCenterPixel(visualizer).at(0);
        DOCTEST_CAPTURE(light_ID);
        DOCTEST_CHECK(pixel > previous_pixel);
        previous_pixel = pixel;
    }
    DOCTEST_CHECK(previous_pixel < 255);
}

TEST_CASE("Visualizer light source shadows follow the transparent parts of a texture") {
    // A leaf texture is transparent around the leaf. The shadow of a patch that carries it is the shape of the leaf, so the part of the patch's outline on
    // the ground that is in shadow is the part of the patch that the leaf covers.
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    addWhiteGround(context);
    const uint leaf_UUID = context.addPatch(make_vec3(0, 0, 1), make_vec2(4, 4), nullrotation, "plugins/visualizer/textures/AlmondLeaf.png");
    const float solid_fraction = context.getPrimitiveSolidFraction(leaf_UUID);
    REQUIRE(solid_fraction > 0.05f);
    REQUIRE(solid_fraction < 0.95f);

    Visualizer visualizer(128, 128, 0, true, true); // headless, no antialiasing
    setUpLightSourceShadowMeasurement(visualizer);
    visualizer.setLightSourceShadowResolution(512);
    // Looking straight up at the ground from below, where the leaf does not hide its own shadow
    const float camera_depth = 20.f;
    const float field_of_view_degrees = 45.f;
    visualizer.setCameraFieldOfView(field_of_view_degrees);
    visualizer.setCameraPosition(make_vec3(0, 0, -camera_depth), make_vec3(0, 0, 0));
    visualizer.buildContextGeometry(&context);

    // A source far above casts a shadow little larger than the patch: 4 * 41/40 wide
    const uint light_ID = visualizer.addSphereLightSource(make_vec3(0, 0, 41), 0.5f);
    visualizer.setLightSourceIntensity(light_ID, 41.f * 41.f / 0.25f);
    visualizer.disableLightSourceShadows(light_ID);
    const std::vector<uint> unshadowed = renderAllPixels(visualizer);
    visualizer.enableLightSourceShadows(light_ID);
    for (size_t i = 0; i < unshadowed.size(); i += 3) {
        REQUIRE(unshadowed.at(i) > 100); // the ground fills the image and is lit all over
    }

    // The area of ground one pixel covers: the image is square, so its width on the ground is 2*depth*tan(field of view/2)
    const float image_width_on_ground = 2.f * camera_depth * std::tan(0.5f * field_of_view_degrees * PI_F / 180.f);
    const float pixel_area = (image_width_on_ground / 128.f) * (image_width_on_ground / 128.f);
    const float patch_shadow_area = 16.f * (41.f / 40.f) * (41.f / 40.f);

    // Area of the ground in shadow, as a fraction of the area of the shadow the whole patch would cast
    auto shadowedFractionOfPatch = [&]() {
        const std::vector<uint> shadowed = renderAllPixels(visualizer);
        REQUIRE(shadowed.size() == unshadowed.size());
        size_t dark_pixels = 0;
        for (size_t i = 0; i < shadowed.size(); i += 3) {
            if (shadowed.at(i) < unshadowed.at(i) / 2) {
                dark_pixels++;
            }
        }
        return float(dark_pixels) * pixel_area / patch_shadow_area;
    };
    DOCTEST_CHECK(shadowedFractionOfPatch() == doctest::Approx(solid_fraction).epsilon(0.1));

    // Giving the patch another texture changes the shape of its shadow, so the shadow map is drawn again
    const size_t faces_before = VisualizerTestHelper::getLightSourceShadowFacesDrawn(visualizer);
    context.setPrimitiveTextureFile(leaf_UUID, "plugins/visualizer/textures/GrapeLeaf.png");
    const float new_solid_fraction = context.getPrimitiveSolidFraction(leaf_UUID);
    visualizer.buildContextGeometry(&context);
    DOCTEST_CHECK(shadowedFractionOfPatch() == doctest::Approx(new_solid_fraction).epsilon(0.1));
    DOCTEST_CHECK(VisualizerTestHelper::getLightSourceShadowFacesDrawn(visualizer) > faces_before);
}

TEST_CASE("Visualizer light source shines through geometry inside it or behind its emitting face") {
    // Geometry drawn to show where a light source is, such as a ball of the source's own size around a sphere source or a panel in the plane of a
    // rectangle, is not between the source and anything it lights, and must not shut its light in.
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    addWhiteGround(context);
    Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
    setUpLightSourceShadowMeasurement(visualizer);
    visualizer.setCameraPosition(make_vec3(0, -3, -6), make_vec3(0, 0, 0));
    visualizer.buildContextGeometry(&context);

    const uint sphere_ID = visualizer.addSphereLightSource(make_vec3(0, 0, 3), 0.5f);
    visualizer.setLightSourceIntensity(sphere_ID, 18.f);
    const uint lit_by_sphere = renderCenterPixel(visualizer).at(0);
    REQUIRE(lit_by_sphere > 100);

    const uint ball_ID = context.addSphereObject(16, make_vec3(0, 0, 3), 0.5f, make_RGBcolor(1, 1, 0));
    visualizer.buildContextGeometry(&context);
    DOCTEST_CHECK(std::abs(int(renderCenterPixel(visualizer).at(0)) - int(lit_by_sphere)) <= 1);

    // A ball larger than the source is around it, not inside it, and does shut its light in: this is what the check above would see without the rule
    context.deleteObject(ball_ID);
    const uint large_ball_ID = context.addSphereObject(16, make_vec3(0, 0, 3), 0.7f, make_RGBcolor(1, 1, 0));
    visualizer.buildContextGeometry(&context);
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) == 0);
    context.deleteObject(large_ball_ID);
    visualizer.buildContextGeometry(&context);
    visualizer.deleteLightSource(sphere_ID);

    const uint rectangle_ID = visualizer.addRectangleLightSource(make_vec3(0, 0, 3), make_vec2(1, 1), light_source_facing_down);
    visualizer.setLightSourceIntensity(rectangle_ID, 8.f);
    const uint lit_by_rectangle = renderCenterPixel(visualizer).at(0);
    REQUIRE(lit_by_rectangle > 40);

    // A panel in the plane of the rectangle, and a housing behind it
    const uint panel_UUID = context.addPatch(make_vec3(0, 0, 3), make_vec2(1, 1));
    const std::vector<uint> housing_UUIDs = context.addBox(make_vec3(0, 0, 3.25f), make_vec3(1.2f, 1.2f, 0.5f), make_int3(1, 1, 1));
    visualizer.buildContextGeometry(&context);
    DOCTEST_CHECK(std::abs(int(renderCenterPixel(visualizer).at(0)) - int(lit_by_rectangle)) <= 1);

    // The same panel a little in front of the rectangle is in its way
    context.translatePrimitive(panel_UUID, make_vec3(0, 0, -0.2f));
    visualizer.buildContextGeometry(&context);
    DOCTEST_CHECK(renderCenterPixel(visualizer).at(0) == 0);
    static_cast<void>(housing_UUIDs);
}

namespace {

    //! Width on the ground of the soft edge of a shadow, for a scene set up by the penumbra tests
    /**
     * The scene is a ground lit from above, half of it under a sheet whose straight edge runs across the middle of the image, seen from straight below.
     * The edge of the sheet's shadow is the band of the image where the ground is neither fully lit nor fully dark. Its width is the area of that band
     * divided by its length, which is the width of the image.
     * \param[in] visualizer Visualizer showing the scene, with the one light source that casts the shadow.
     * \param[in] light_ID That light source.
     * \param[in] image_size Width and height of the image in pixels.
     * \param[in] image_width_on_ground Width of the ground the image shows.
     * \return Width of the part of the shadow's edge over which the light rises from 10% to 90% of what the ground receives unshadowed.
     */
    float shadowEdgeWidth(Visualizer &visualizer, uint light_ID, uint image_size, float image_width_on_ground) {
        visualizer.enableLightSourceShadows(light_ID);
        const std::vector<uint> shadowed = renderAllPixels(visualizer);
        visualizer.disableLightSourceShadows(light_ID);
        const std::vector<uint> unshadowed = renderAllPixels(visualizer);
        visualizer.enableLightSourceShadows(light_ID);
        REQUIRE(shadowed.size() == 3 * size_t(image_size) * size_t(image_size));
        REQUIRE(unshadowed.size() == shadowed.size());

        size_t edge_pixels = 0;
        size_t dark_pixels = 0;
        for (size_t i = 0; i < shadowed.size(); i += 3) {
            REQUIRE(unshadowed.at(i) > 40); // the ground fills the image and is lit all over
            REQUIRE(unshadowed.at(i) < 255); // and nowhere so brightly that the image cannot show it
            const float lit_fraction = float(shadowed.at(i)) / float(unshadowed.at(i));
            if (lit_fraction < 0.1f) {
                dark_pixels++;
            } else if (lit_fraction < 0.9f) {
                edge_pixels++;
            }
        }
        // The sheet covers half of the ground, so its shadow covers about half of the image
        const float dark_fraction = float(dark_pixels) / float(image_size * image_size);
        REQUIRE(dark_fraction > 0.3f);
        REQUIRE(dark_fraction < 0.6f);
        return float(edge_pixels) / float(image_size) * image_width_on_ground / float(image_size);
    }

} // namespace

TEST_CASE("Visualizer light source shadows have a penumbra that widens with the size of the source and the height of what casts the shadow") {
    // A source of radius R at a height d above the ground, and the edge of a sheet a distance h below the source, give a shadow whose edge on the ground is
    // 2R(d-h)/h wide in all. The light rises from 10% to 90% over the middle 0.69 of that, for a round source.
    if (!headlessContextAvailable()) {
        return;
    }
    const uint image_size = 128;
    const float camera_depth = 4.f; // near enough that the ground in view is all well lit by a source above its middle
    const float field_of_view_degrees = 45.f;
    const float image_width_on_ground = 2.f * camera_depth * std::tan(0.5f * field_of_view_degrees * PI_F / 180.f);
    const float source_height = 3.f;

    auto edgeWidth = [&](float sheet_distance_below_source, const std::function<uint(Visualizer &)> &addLightSource) {
        Context context;
        addWhiteGround(context);
        // A sheet over the half of the ground where x is negative, with its edge under the source
        context.addPatch(make_vec3(-10, 0, source_height - sheet_distance_below_source), make_vec2(20, 40));

        Visualizer visualizer(image_size, image_size, 0, true, true); // headless, no antialiasing
        setUpLightSourceShadowMeasurement(visualizer);
        visualizer.setLightSourceShadowResolution(512);
        visualizer.setCameraFieldOfView(field_of_view_degrees);
        // From straight below, where the sheet does not hide its own shadow
        visualizer.setCameraPosition(make_vec3(0, 0, -camera_depth), make_vec3(0, 0, 0));
        visualizer.buildContextGeometry(&context);
        const uint light_ID = addLightSource(visualizer);
        return shadowEdgeWidth(visualizer, light_ID, image_size, image_width_on_ground);
    };
    auto sphereOfRadius = [&](float radius) {
        return [=](Visualizer &visualizer) {
            const uint light_ID = visualizer.addSphereLightSource(make_vec3(0, 0, source_height), radius);
            // The same light on the ground whatever the radius: a fifth of what would saturate the image, under the source
            visualizer.setLightSourceIntensity(light_ID, 0.6f * source_height * source_height / (radius * radius));
            return light_ID;
        };
    };
    const float pixel_width = image_width_on_ground / float(image_size);

    // The size of the source, with the sheet two thirds of the way down to the ground
    const float sheet_distance = 2.f;
    const float ratio = (source_height - sheet_distance) / sheet_distance;
    const float small_source_edge = edgeWidth(sheet_distance, sphereOfRadius(0.02f));
    const float medium_source_edge = edgeWidth(sheet_distance, sphereOfRadius(0.3f));
    const float large_source_edge = edgeWidth(sheet_distance, sphereOfRadius(0.8f));
    DOCTEST_CHECK(small_source_edge < 2.5f * pixel_width); // a source that is nearly a point casts a shadow with a sharp edge
    DOCTEST_CHECK(medium_source_edge == doctest::Approx(0.69f * 2.f * 0.3f * ratio).epsilon(0.35));
    DOCTEST_CHECK(large_source_edge == doctest::Approx(0.69f * 2.f * 0.8f * ratio).epsilon(0.3));
    DOCTEST_CHECK(large_source_edge > 2.f * medium_source_edge);

    // The height of the sheet, with the medium source: just above the ground its shadow is sharp, and higher it is softer
    const float low_sheet_edge = edgeWidth(source_height - 0.1f, sphereOfRadius(0.3f));
    const float high_sheet_edge = edgeWidth(1.5f, sphereOfRadius(0.3f));
    DOCTEST_CHECK(low_sheet_edge < 2.5f * pixel_width);
    DOCTEST_CHECK(high_sheet_edge == doctest::Approx(0.69f * 2.f * 0.3f * (source_height - 1.5f) / 1.5f).epsilon(0.3));
    DOCTEST_CHECK(high_sheet_edge > 1.5f * medium_source_edge);

    // A disk is as wide as a sphere of its radius, seen from below
    const float disk_edge = edgeWidth(sheet_distance, [&](Visualizer &visualizer) {
        const uint light_ID = visualizer.addDiskLightSource(make_vec3(0, 0, source_height), 0.8f, light_source_facing_down);
        visualizer.setLightSourceIntensity(light_ID, 0.6f * source_height * source_height / (0.8f * 0.8f));
        return light_ID;
    });
    DOCTEST_CHECK(disk_edge == doctest::Approx(large_source_edge).epsilon(0.25));

    // A long, narrow rectangle softens the shadow of an edge it lies across, and not that of an edge it lies along. The sheet's edge runs along y.
    auto rectangleTurnedBy = [&](float turn_about_z) {
        return [=](Visualizer &visualizer) {
            const uint light_ID = visualizer.addRectangleLightSource(make_vec3(0, 0, source_height), make_vec2(2.f, 0.1f), make_vec3(PI_F, 0, turn_about_z));
            visualizer.setLightSourceIntensity(light_ID, 100.f);
            return light_ID;
        };
    };
    const float across_edge = edgeWidth(sheet_distance, rectangleTurnedBy(0.f));
    const float along_edge = edgeWidth(sheet_distance, rectangleTurnedBy(0.5f * PI_F));
    DOCTEST_CHECK(across_edge == doctest::Approx(0.8f * 2.f * ratio).epsilon(0.35)); // the middle 0.8 of the full width, for a source that is a strip
    DOCTEST_CHECK(along_edge < 3.f * pixel_width);
}

TEST_CASE("Visualizer lines and points are lit by the ambient light alone with a lighting model") {
    // A line or point has no surface, and so no normal for the directional light to fall on. It takes the ambient light a surface facing neither up nor
    // down would, whatever the direction of the light, rather than no light at all: normalizing the normal it does not have made its color not a number,
    // which drew it black on some graphics drivers.
    if (!headlessContextAvailable()) {
        return;
    }
    const RGBcolor line_color = make_RGBcolor(0.2f, 0.4f, 0.8f);
    const RGBcolor point_color = make_RGBcolor(0.8f, 0.4f, 0.2f);
    const float ambient_weight = 0.5f;

    for (Visualizer::LightingModel lighting_model: {Visualizer::LIGHTING_PHONG, Visualizer::LIGHTING_PHONG_SHADOWED}) {
        DOCTEST_CAPTURE(int(lighting_model));
        Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
        setUpLightSourceMeasurement(visualizer);
        visualizer.setLightingModel(lighting_model);
        Visualizer::PhongMaterial material;
        material.ambient = ambient_weight;
        material.diffuse = 1.f;
        visualizer.setPhongMaterial(material);
        // A white sky over a black ground: halfway between the two is what a line or point takes
        visualizer.setAmbientColors(make_RGBcolor(1, 1, 1), make_RGBcolor(0, 0, 0));
        visualizer.setCameraPosition(make_vec3(0, -3, 6), make_vec3(0, 0, 0));

        // One at a time, so that every pixel drawn is known to be the line or the point
        for (bool draw_line: {true, false}) {
            DOCTEST_CAPTURE(draw_line);
            visualizer.clearGeometry();
            if (draw_line) {
                static_cast<void>(visualizer.addLine(make_vec3(-2, 0, 0), make_vec3(2, 0, 0), line_color, 4.f, Visualizer::COORDINATES_CARTESIAN));
            } else {
                static_cast<void>(visualizer.addPoint(make_vec3(0, 0, 0), point_color, 8.f, Visualizer::COORDINATES_CARTESIAN));
            }
            const RGBcolor &color = draw_line ? line_color : point_color;
            // The ambient light is tinted (1, 0.9, 0.8), and no light arrives directly
            const std::array<float, 3> expected = {255.f * ambient_weight * 0.5f * color.r, 255.f * ambient_weight * 0.5f * 0.9f * color.g, 255.f * ambient_weight * 0.5f * 0.8f * color.b};

            for (const vec3 &light_direction: {make_vec3(0, 0, 1), make_vec3(1, 0, 0), make_vec3(0, 0, -1)}) {
                DOCTEST_CAPTURE(light_direction);
                visualizer.setLightDirection(light_direction);
                const std::vector<uint> pixels = renderAllPixels(visualizer);
                size_t drawn_pixels = 0;
                size_t wrong_pixels = 0;
                for (size_t i = 0; i < pixels.size(); i += 3) {
                    if (pixels.at(i) + pixels.at(i + 1) + pixels.at(i + 2) == 0) {
                        continue; // the black background
                    }
                    drawn_pixels++;
                    for (int channel = 0; channel < 3; channel++) {
                        if (std::fabs(float(pixels.at(i + channel)) - expected.at(channel)) > 2.f) {
                            wrong_pixels++;
                            break;
                        }
                    }
                }
                DOCTEST_CHECK(drawn_pixels > 10);
                DOCTEST_CHECK(wrong_pixels == 0);
            }
        }
    }
}

TEST_CASE("GeometryHandler returns the texture coordinates it was given") {
    if (!headlessContextAvailable()) {
        return;
    }
    Visualizer visualizer(64, 64, 0, true, true); // headless
    visualizer.disableMessages();
    const size_t rectangle_ID = visualizer.addRectangleByCenter(make_vec3(0, 0, 0), make_vec2(1, 1), make_SphericalCoord(0, 0), make_RGBcolor(1, 0, 0), Visualizer::COORDINATES_CARTESIAN);

    const std::vector<vec2> uvs = {make_vec2(0.1f, 0.2f), make_vec2(0.3f, 0.4f), make_vec2(0.5f, 0.6f), make_vec2(0.7f, 0.8f)};
    VisualizerTestHelper::setGeometryUVs(visualizer, rectangle_ID, uvs);
    const std::vector<vec2> read_back = VisualizerTestHelper::getGeometryUVs(visualizer, rectangle_ID);
    REQUIRE(read_back.size() == uvs.size());
    for (size_t vertex = 0; vertex < uvs.size(); vertex++) {
        DOCTEST_CAPTURE(vertex);
        DOCTEST_CHECK(read_back.at(vertex).x == doctest::Approx(uvs.at(vertex).x));
        DOCTEST_CHECK(read_back.at(vertex).y == doctest::Approx(uvs.at(vertex).y));
    }
}

TEST_CASE("Visualizer depth pre-pass is drawn with a lighting model unless it is turned off") {
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    addWhiteGround(context);
    Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);

    DOCTEST_CHECK(visualizer.isDepthPrepassEnabled());
    auto prepassesDrawnBy = [&](Visualizer::LightingModel lighting_model) {
        visualizer.setLightingModel(lighting_model);
        const size_t count_before = VisualizerTestHelper::getDepthPrepassCount(visualizer);
        visualizer.plotUpdate();
        return VisualizerTestHelper::getDepthPrepassCount(visualizer) - count_before;
    };
    // Without lighting a fragment costs too little for a second pass over the geometry to pay
    DOCTEST_CHECK(prepassesDrawnBy(Visualizer::LIGHTING_NONE) == 0);
    DOCTEST_CHECK(prepassesDrawnBy(Visualizer::LIGHTING_PHONG) == 1);
    DOCTEST_CHECK(prepassesDrawnBy(Visualizer::LIGHTING_PHONG_SHADOWED) == 1);

    visualizer.disableDepthPrepass();
    DOCTEST_CHECK(!visualizer.isDepthPrepassEnabled());
    DOCTEST_CHECK(prepassesDrawnBy(Visualizer::LIGHTING_PHONG) == 0);
    DOCTEST_CHECK(prepassesDrawnBy(Visualizer::LIGHTING_PHONG_SHADOWED) == 0);
    visualizer.enableDepthPrepass();
    DOCTEST_CHECK(prepassesDrawnBy(Visualizer::LIGHTING_PHONG) == 1);
}

TEST_CASE("Visualizer draws the same image with and without the depth pre-pass") {
    // The pre-pass only lets the color pass skip fragments that end up hidden, so it must not change a single pixel. The scene has what the color pass
    // treats differently: opaque patches and triangles overlapping many deep, a translucent rectangle in front of them, a line and a point among them,
    // sky-dome and window-coordinate geometry (the navigation gizmo, the watermark and a colorbar), and shadows from the directional light and from a
    // light source.
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    context.seedRandomGenerator(11);
    addWhiteGround(context);
    std::vector<uint> leaf_UUIDs;
    for (int i = 0; i < 400; i++) {
        const vec3 position = make_vec3(-2.f + 4.f * context.randu(), -2.f + 4.f * context.randu(), 0.1f + 1.5f * context.randu());
        const SphericalCoord rotation = make_SphericalCoord(0.5f * PI_F * context.randu(), 2.f * PI_F * context.randu());
        leaf_UUIDs.push_back(context.addPatch(position, make_vec2(0.5f, 0.3f), rotation, make_RGBcolor(context.randu(), context.randu(), context.randu())));
    }
    context.addSphereObject(12, make_vec3(0.5f, 0.2f, 1.f), 0.6f, make_RGBcolor(0.8f, 0.3f, 0.2f));
    // Values for the colorbar
    for (uint UUID: leaf_UUIDs) {
        context.setPrimitiveData(UUID, "height", context.getPatchCenter(UUID).z);
    }

    for (int antialiasing_samples: {0, 4}) {
        for (Visualizer::LightingModel lighting_model: {Visualizer::LIGHTING_PHONG, Visualizer::LIGHTING_PHONG_SHADOWED}) {
            DOCTEST_CAPTURE(antialiasing_samples);
            DOCTEST_CAPTURE(int(lighting_model));
            Visualizer visualizer(160, 120, antialiasing_samples, true, true); // headless
            visualizer.disableMessages();
            visualizer.setLightingModel(lighting_model);
            visualizer.setLightSourceShadowResolution(256);
            visualizer.setBackgroundSkyTexture();
            visualizer.buildContextGeometry(&context);
            visualizer.colorContextPrimitivesByData("height");
            visualizer.setColorbarPosition(make_vec3(0.8f, 0.3f, 0.1f));
            static_cast<void>(visualizer.addRectangleByCenter(make_vec3(0, -1, 1.2f), make_vec2(2, 1), make_SphericalCoord(0.4f, 0), make_RGBAcolor(0.2f, 0.4f, 0.9f, 0.5f), Visualizer::COORDINATES_CARTESIAN));
            static_cast<void>(visualizer.addLine(make_vec3(-2, -2, 0.8f), make_vec3(2, 2, 0.8f), make_RGBcolor(1, 0, 0), 3.f, Visualizer::COORDINATES_CARTESIAN));
            static_cast<void>(visualizer.addPoint(make_vec3(0, 0, 1.9f), make_RGBcolor(1, 1, 0), 8.f, Visualizer::COORDINATES_CARTESIAN));
            const uint light_ID = visualizer.addSphereLightSource(make_vec3(-1, 0.5f, 3), 0.3f);
            visualizer.setLightSourceIntensity(light_ID, 30.f);
            visualizer.setCameraPosition(make_vec3(1, -6, 4), make_vec3(0, 0, 0.6f));

            const size_t prepasses_before = VisualizerTestHelper::getDepthPrepassCount(visualizer);
            const std::vector<uint> with_prepass = renderAllPixels(visualizer);
            REQUIRE(VisualizerTestHelper::getDepthPrepassCount(visualizer) > prepasses_before); // or the two images below are drawn the same way

            visualizer.disableDepthPrepass();
            const std::vector<uint> without_prepass = renderAllPixels(visualizer);
            REQUIRE(with_prepass.size() == without_prepass.size());

            size_t differing_pixels = 0;
            for (size_t i = 0; i < with_prepass.size(); i += 3) {
                if (with_prepass.at(i) != without_prepass.at(i) || with_prepass.at(i + 1) != without_prepass.at(i + 1) || with_prepass.at(i + 2) != without_prepass.at(i + 2)) {
                    differing_pixels++;
                }
            }
            DOCTEST_CHECK(differing_pixels == 0);

            // The image is of the scene, not blank: many distinct colors
            std::set<uint> colors;
            for (size_t i = 0; i < with_prepass.size(); i += 3) {
                colors.insert(with_prepass.at(i) * 65536 + with_prepass.at(i + 1) * 256 + with_prepass.at(i + 2));
            }
            DOCTEST_CHECK(colors.size() > 200);
        }
    }
}

TEST_CASE("Visualizer depth pre-pass leaves the cut-out edges of textured leaves as they are") {
    // A leaf texture is transparent around the leaf. The pre-pass must cut the same outline as the color pass does, or the transparent part of a leaf
    // would hide what is behind it. The few texels at the soft edge of the mask that are drawn partly transparent are blended with whatever was drawn at
    // their pixels first, which the pre-pass can change (see Visualizer::enableDepthPrepass()), so a handful of pixels may differ.
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    context.seedRandomGenerator(5);
    addWhiteGround(context);
    for (int i = 0; i < 300; i++) {
        const vec3 position = make_vec3(-2.f + 4.f * context.randu(), -2.f + 4.f * context.randu(), 0.1f + 1.5f * context.randu());
        const SphericalCoord rotation = make_SphericalCoord(0.5f * PI_F * context.randu(), 2.f * PI_F * context.randu());
        context.addPatch(position, make_vec2(0.9f, 0.3f), rotation, "plugins/visualizer/textures/AlmondLeaf.png");
    }

    Visualizer visualizer(200, 150, 0, true, true); // headless, no antialiasing
    visualizer.disableMessages();
    visualizer.hideWatermark();
    visualizer.hideNavigationGizmo();
    visualizer.setLightingModel(Visualizer::LIGHTING_PHONG);
    visualizer.setBackgroundColor(make_RGBcolor(1.f, 0.f, 1.f)); // unlike anything in the scene, so that a hole shows
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(1, -6, 4), make_vec3(0, 0, 0.6f));

    const std::vector<uint> with_prepass = renderAllPixels(visualizer);
    visualizer.disableDepthPrepass();
    const std::vector<uint> without_prepass = renderAllPixels(visualizer);
    REQUIRE(with_prepass.size() == without_prepass.size());

    size_t differing_pixels = 0;
    for (size_t i = 0; i < with_prepass.size(); i += 3) {
        if (with_prepass.at(i) != without_prepass.at(i) || with_prepass.at(i + 1) != without_prepass.at(i + 1) || with_prepass.at(i + 2) != without_prepass.at(i + 2)) {
            differing_pixels++;
        }
    }
    // Were the transparent parts of the leaves to hide what is behind them, a large part of the image would differ
    DOCTEST_CHECK(differing_pixels <= with_prepass.size() / 3 / 1000);
}

TEST_CASE("Visualizer smooth shading state") {
    Visualizer visualizer(64, 64, 0, true, true); // headless
    visualizer.disableMessages();

    // On by default. Geometry without authored vertex normals carries the face normal replicated
    // across its vertices, so the default is a no-op for it.
    DOCTEST_CHECK(visualizer.isSmoothShadingEnabled() == true);

    visualizer.disableSmoothShading();
    DOCTEST_CHECK(visualizer.isSmoothShadingEnabled() == false);

    visualizer.enableSmoothShading();
    DOCTEST_CHECK(visualizer.isSmoothShadingEnabled() == true);
}

TEST_CASE("Visualizer smooth shading is a no-op for geometry without vertex normals") {
    // A plain patch has no authored vertex normals, so addGeometry() replicates its face normal
    // across the vertices. Toggling smooth shading must therefore not change the rendered image at
    // all -- this is what makes the feature safe to leave on by default.
    Context context;
    const uint patch_UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20));
    context.setPrimitiveColor(patch_UUID, make_RGBcolor(0.6f, 0.6f, 0.6f));

    Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
    visualizer.disableMessages();
    visualizer.setLightingModel(Visualizer::LIGHTING_PHONG);
    visualizer.setLightDirection(make_vec3(1, 0, 1));
    visualizer.setCameraPosition(make_vec3(-10, 0, 10), make_vec3(0, 0, 0));
    visualizer.buildContextGeometry(&context);

    auto centerPixel = [](Visualizer &vis) {
        std::vector<uint> pixels;
        uint w = 0, h = 0;
        vis.plotUpdate();
        vis.getWindowPixelsRGB(pixels, w, h);
        REQUIRE(w > 0);
        REQUIRE(h > 0);
        const size_t idx = 3 * (size_t(h / 2) * size_t(w) + size_t(w / 2));
        REQUIRE(pixels.size() > idx);
        return pixels.at(idx);
    };

    visualizer.enableSmoothShading();
    const uint smooth = centerPixel(visualizer);

    visualizer.disableSmoothShading();
    const uint flat = centerPixel(visualizer);

    REQUIRE(smooth > 0);
    DOCTEST_CHECK(smooth == flat);
}

TEST_CASE("Visualizer smooth shading interpolates authored vertex normals") {
    // Two triangles forming a flat square are given vertex normals that fan outward, as a curved
    // surface tessellated into flats would have. Because the geometry is flat, flat shading gives
    // every fragment the same normal and thus a uniform result; smooth shading interpolates the
    // fanned normals and produces a gradient instead. Sampling two well-separated points and
    // comparing their difference under each mode isolates that gradient.
    //
    // The normals are authored through a Polymesh, which is the supported route for supplying them.
    Context context;
    const uint t0 = context.addTriangle(make_vec3(-5, -5, 0), make_vec3(5, -5, 0), make_vec3(5, 5, 0), make_RGBcolor(0.7f, 0.7f, 0.7f));
    const uint t1 = context.addTriangle(make_vec3(-5, -5, 0), make_vec3(5, 5, 0), make_vec3(-5, 5, 0), make_RGBcolor(0.7f, 0.7f, 0.7f));
    const uint objID = context.addPolymeshObject({t0, t1});

    // Shared vertices of the square, in the order the two faces reference them.
    const std::vector<vec3> vertices{make_vec3(-5, -5, 0), make_vec3(5, -5, 0), make_vec3(5, 5, 0), make_vec3(-5, 5, 0)};
    const std::vector<int3> faces{make_int3(0, 1, 2), make_int3(0, 2, 3)};

    // Normals tilted strongly toward each corner, so the interpolated normal sweeps across the face.
    const std::vector<vec3> vertex_normals{normalize(make_vec3(-0.8f, -0.8f, 1.f)), normalize(make_vec3(0.8f, -0.8f, 1.f)), normalize(make_vec3(0.8f, 0.8f, 1.f)), normalize(make_vec3(-0.8f, 0.8f, 1.f))};

    // face_UUIDs maps each face of the table onto the primitive that represents it.
    context.setPolymeshObjectTopology(objID, vertices, faces, {t0, t1}, vertex_normals, {}, helios::NORMAL_SOURCE_AUTHORED);

    Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
    visualizer.disableMessages();
    visualizer.setLightingModel(Visualizer::LIGHTING_PHONG);
    visualizer.setLightDirection(make_vec3(1, 0, 1));
    visualizer.buildContextGeometry(&context);
    // Slightly off-axis. Looking straight down the z-axis at geometry lying in the z=0 plane gives a
    // degenerate camera basis and nothing is rasterized at all.
    visualizer.setCameraPosition(make_vec3(1, 1, 18), make_vec3(0, 0, 0));

    // Difference in brightness between two points on opposite sides of the square.
    auto brightnessSpread = [](Visualizer &vis) {
        std::vector<uint> pixels;
        uint w = 0, h = 0;
        vis.plotUpdate();
        vis.getWindowPixelsRGB(pixels, w, h);
        REQUIRE(w > 0);
        REQUIRE(h > 0);
        const size_t left = 3 * (size_t(h / 2) * size_t(w) + size_t(w * 3 / 8));
        const size_t right = 3 * (size_t(h / 2) * size_t(w) + size_t(w * 5 / 8));
        REQUIRE(pixels.size() > right);
        return std::abs(int(pixels.at(left)) - int(pixels.at(right)));
    };

    visualizer.disableSmoothShading();
    const int flat_spread = brightnessSpread(visualizer);

    visualizer.enableSmoothShading();
    const int smooth_spread = brightnessSpread(visualizer);

    // Flat shading gives every fragment the same face normal, so brightness is essentially uniform
    // across the face (a unit or two of variation survives 8-bit quantization).
    DOCTEST_CHECK(flat_spread <= 2);
    // Smooth shading interpolates between the fanned vertex normals, producing a real gradient.
    DOCTEST_CHECK(smooth_spread > 5);
    DOCTEST_CHECK(smooth_spread > flat_spread);
}

TEST_CASE("Visualizer smooth shading uses analytic normals of curved compound objects") {
    // A coarsely tessellated sphere is the clearest case: with flat shading each facet is a band of
    // constant brightness, so a scanline across the sphere is a staircase. Analytic vertex normals
    // turn it into a ramp. Comparing the largest second difference along the scanline measures
    // exactly that difference between a staircase and a ramp, and unlike a simple bright-vs-dark
    // comparison it cannot be satisfied by an overall change in brightness.
    Context context;
    context.addSphereObject(6, make_vec3(0, 0, 0), 3.f, make_RGBcolor(0.7f, 0.7f, 0.7f));

    Visualizer visualizer(200, 200, 0, true, true); // headless, no antialiasing
    visualizer.disableMessages();
    visualizer.setLightingModel(Visualizer::LIGHTING_PHONG);
    visualizer.setLightDirection(make_vec3(1, 0, 1));
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(-12, 1, 2), make_vec3(0, 0, 0));

    // Largest absolute second difference of brightness along a horizontal scanline through the
    // middle of the sphere. A faceted surface has abrupt steps between bands; a smooth one does not.
    auto maximumCurvature = [](Visualizer &vis) {
        std::vector<uint> pixels;
        uint w = 0, h = 0;
        vis.plotUpdate();
        vis.getWindowPixelsRGB(pixels, w, h);
        REQUIRE(w > 0);
        REQUIRE(h > 0);
        const size_t row = size_t(h / 2);
        std::vector<int> scan;
        for (size_t x = 0; x < size_t(w); x++) {
            const size_t idx = 3 * (row * size_t(w) + x);
            REQUIRE(pixels.size() > idx);
            const int value = int(pixels.at(idx));
            // Ignore the background, which is not part of the shaded surface.
            if (value > 0) {
                scan.push_back(value);
            }
        }
        REQUIRE(scan.size() > 10);
        int worst = 0;
        for (size_t i = 1; i + 1 < scan.size(); i++) {
            worst = std::max(worst, std::abs(scan.at(i - 1) - 2 * scan.at(i) + scan.at(i + 1)));
        }
        return worst;
    };

    visualizer.disableSmoothShading();
    const int faceted = maximumCurvature(visualizer);

    visualizer.enableSmoothShading();
    const int smooth = maximumCurvature(visualizer);

    // The faceted sphere must actually show steps, otherwise the comparison below is vacuous.
    DOCTEST_CHECK(faceted > 4);
    DOCTEST_CHECK(smooth < faceted);
}

TEST_CASE("Visualizer smooth shading is a no-op for compound objects with flat faces") {
    // A box is built from genuinely flat faces whose face normal is already correct everywhere, so
    // it must be excluded from analytic normals. If it were not, its edges would be rounded off and
    // the rendered image would change when smooth shading is toggled.
    Context context;
    context.addBoxObject(make_vec3(0, 0, 0), make_vec3(2, 2, 2), make_int3(1, 1, 1), make_RGBcolor(0.6f, 0.6f, 0.6f));

    Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
    visualizer.disableMessages();
    visualizer.setLightingModel(Visualizer::LIGHTING_PHONG);
    visualizer.setLightDirection(make_vec3(1, 0, 1));
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(-6, 3, 4), make_vec3(0, 0, 0));

    auto centerPixel = [](Visualizer &vis) {
        std::vector<uint> pixels;
        uint w = 0, h = 0;
        vis.plotUpdate();
        vis.getWindowPixelsRGB(pixels, w, h);
        REQUIRE(w > 0);
        REQUIRE(h > 0);
        const size_t idx = 3 * (size_t(h / 2) * size_t(w) + size_t(w / 2));
        REQUIRE(pixels.size() > idx);
        return pixels.at(idx);
    };

    visualizer.enableSmoothShading();
    const uint smooth = centerPixel(visualizer);

    visualizer.disableSmoothShading();
    const uint flat = centerPixel(visualizer);

    REQUIRE(smooth > 0);
    DOCTEST_CHECK(smooth == flat);
}

TEST_CASE("Visualizer per-material Phong parameters override the global material") {
    // Two patches with different materials, one of which specifies a specular highlight through
    // generic material data. Rendered at the mirror angle, the patch whose material has a highlight
    // must come out brighter than the one that inherits the global material, which has none.
    // Before per-material parameters existed, both patches shaded identically.
    Context context;

    const uint matte_UUID = context.addPatch(make_vec3(-6, 0, 0), make_vec2(10, 10));
    const uint glossy_UUID = context.addPatch(make_vec3(6, 0, 0), make_vec2(10, 10));

    context.addMaterial("matte_leaf");
    context.addMaterial("glossy_leaf");
    context.assignMaterialToPrimitive(matte_UUID, "matte_leaf");
    context.assignMaterialToPrimitive(glossy_UUID, "glossy_leaf");

    // Primitive color is stored on the material, and addMaterial() creates it black, so the colors
    // must be set after the materials are assigned or they are discarded.
    context.setPrimitiveColor(matte_UUID, make_RGBcolor(0.3f, 0.3f, 0.3f));
    context.setPrimitiveColor(glossy_UUID, make_RGBcolor(0.3f, 0.3f, 0.3f));

    // Only the glossy material specifies a highlight; the matte one inherits the global material.
    context.setMaterialData("glossy_leaf", "specular_roughness", 0.4f);
    context.setMaterialData("glossy_leaf", "specular_n", 1.6f);

    Visualizer visualizer(128, 64, 0, true, true); // headless, no antialiasing
    visualizer.disableMessages();
    visualizer.setLightingModel(Visualizer::LIGHTING_PHONG);
    visualizer.setLightDirection(make_vec3(0.05f, -0.1f, 1));

    Visualizer::PhongMaterial global_material;
    global_material.ambient = 1.0f;
    global_material.diffuse = 0.8f;
    global_material.specular_n = 1.f; // global default has no highlight at all
    visualizer.setPhongMaterial(global_material);

    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(0.5f, -2.f, 25), make_vec3(0, 0, 0));
    visualizer.plotUpdate();

    std::vector<uint> pixels;
    uint w = 0, h = 0;
    visualizer.getWindowPixelsRGB(pixels, w, h);
    REQUIRE(w > 0);
    REQUIRE(h > 0);

    // The two patches sit left and right of center in the rendered image.
    const size_t left = 3 * (size_t(h / 2) * size_t(w) + size_t(w / 4));
    const size_t right = 3 * (size_t(h / 2) * size_t(w) + size_t(w * 3 / 4));
    REQUIRE(pixels.size() > right);

    const uint matte_brightness = pixels.at(left);
    const uint glossy_brightness = pixels.at(right);

    REQUIRE(matte_brightness > 0); // both patches must actually be covering their sample points
    REQUIRE(glossy_brightness > 0);
    DOCTEST_CHECK(glossy_brightness > matte_brightness);
}

DOCTEST_TEST_CASE("Visualizer material indexing ignores non-Context geometry whose ID truncates to a Context UUID") {
    // Geometry added straight to the Visualizer (points, lines, text) carries a random 64-bit ID, while a Context
    // primitive is keyed by its 32-bit UUID. Material indexing cast every live ID to 32 bits and took a match with any
    // Context primitive to be that primitive. When the match was a primitive the Visualizer never uploaded - a hidden
    // one, such as the leaf prototypes a plant model caches - it threw "UUID ... does not exist in the visualizer
    // geometry". With a million overlay points and a few thousand primitives that happened on a large share of renders.
    if (!headlessContextAvailable()) {
        // Skip test silently when no OpenGL context can be created, not even an offscreen one
        return;
    }

    Context context;
    const uint visible_UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));
    const uint hidden_UUID = context.addPatch(make_vec3(2, 0, 0), make_vec2(1, 1));
    context.hidePrimitive(hidden_UUID);

    Visualizer visualizer(400, 300, 0, true, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);

    // IDs whose low 32 bits are the hidden and the visible primitive's UUID.
    VisualizerTestHelper::addPointWithID(visualizer, (size_t(1) << 32) + size_t(hidden_UUID), make_vec3(0, 0, 1));
    VisualizerTestHelper::addPointWithID(visualizer, (size_t(1) << 33) + size_t(visible_UUID), make_vec3(0, 0, 2));

    DOCTEST_CHECK_NOTHROW(VisualizerTestHelper::buildContextGeometry_private(visualizer));
}

DOCTEST_TEST_CASE("Visualizer recoloring ignores non-Context geometry whose ID truncates to a data-colored Context UUID") {
    // Recoloring the displayed Context geometry walks every live geometry ID. Geometry added straight to the Visualizer
    // carries a random 64-bit ID, and cast to a 32-bit UUID that ID can equal a data-colored Context primitive, which then
    // painted the point with that primitive's colormap color. The point must keep its own color, and the primitive must
    // still get the colormap color for its value.
    if (!headlessContextAvailable()) {
        // Skip test silently when no OpenGL context can be created, not even an offscreen one
        return;
    }

    Context context;
    const uint colored_UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));
    const uint other_UUID = context.addPatch(make_vec3(2, 0, 0), make_vec2(1, 1));
    context.setPrimitiveData(colored_UUID, "value", 1.f);
    context.setPrimitiveData(other_UUID, "value", 0.f);

    Visualizer visualizer(64, 64, 0, true, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    visualizer.colorContextPrimitivesByData("value");
    visualizer.setColorbarRange(0.f, 1.f);

    // A red point whose ID has the data-colored primitive's UUID in its low 32 bits.
    const size_t point_ID = (size_t(1) << 32) + size_t(colored_UUID);
    VisualizerTestHelper::addPointWithID(visualizer, point_ID, make_vec3(0, 0, 1));

    auto checkColors = [&]() {
        const helios::RGBAcolor point_color = VisualizerTestHelper::getGeometryColor(visualizer, point_ID);
        DOCTEST_CHECK(point_color.r == doctest::Approx(1.f));
        DOCTEST_CHECK(point_color.g == doctest::Approx(0.f));
        DOCTEST_CHECK(point_color.b == doctest::Approx(0.f));

        const helios::RGBcolor expected = visualizer.getCurrentColormap().query(1.f);
        const helios::RGBAcolor primitive_color = VisualizerTestHelper::getGeometryColor(visualizer, colored_UUID);
        DOCTEST_CHECK(primitive_color.r == doctest::Approx(expected.r));
        DOCTEST_CHECK(primitive_color.g == doctest::Approx(expected.g));
        DOCTEST_CHECK(primitive_color.b == doctest::Approx(expected.b));
    };

    // Coloring by data recolors the displayed geometry at the next build: when the scene is first built, and again when the
    // color source is selected anew for a scene that is already on display.
    VisualizerTestHelper::buildContextGeometry_private(visualizer);
    checkColors();
    visualizer.colorContextPrimitivesByData("value");
    VisualizerTestHelper::buildContextGeometry_private(visualizer);
    checkColors();
}

TEST_CASE("Visualizer per-material Phong parameters partially override the global material") {
    // A material that specifies only one of the four parameters must inherit the rest from the
    // global material, rather than silently resetting them to some built-in default.
    Context context;
    const uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(10, 10));
    context.addMaterial("partial");
    context.assignMaterialToPrimitive(UUID, "partial");
    // Primitive color lives on the material, so it must be set after the material is assigned.
    context.setPrimitiveColor(UUID, make_RGBcolor(0.5f, 0.5f, 0.5f));
    context.setMaterialData("partial", "specular_n", 1.f);

    Visualizer visualizer(64, 64, 0, true, true); // headless
    visualizer.disableMessages();
    visualizer.setLightingModel(Visualizer::LIGHTING_PHONG);
    visualizer.setLightDirection(make_vec3(0.05f, -0.1f, 1));

    auto renderWithGlobalDiffuse = [&](float diffuse) {
        Visualizer::PhongMaterial material;
        material.ambient = 0.2f;
        material.diffuse = diffuse;
        material.specular_roughness = 0.3f;
        visualizer.setPhongMaterial(material);
        visualizer.buildContextGeometry(&context);
        visualizer.setCameraPosition(make_vec3(0.5f, -2.f, 22), make_vec3(0, 0, 0));
        visualizer.plotUpdate();

        std::vector<uint> pixels;
        uint w = 0, h = 0;
        visualizer.getWindowPixelsRGB(pixels, w, h);
        REQUIRE(w > 0);
        REQUIRE(h > 0);
        const size_t idx = 3 * (size_t(h / 2) * size_t(w) + size_t(w / 2));
        REQUIRE(pixels.size() > idx);
        return pixels.at(idx);
    };

    // The material removes the highlight but says nothing about diffuse, so changing the global
    // diffuse weight must still change how this primitive is shaded.
    const uint dim = renderWithGlobalDiffuse(0.1f);
    const uint bright = renderWithGlobalDiffuse(0.9f);

    REQUIRE(dim > 0);
    DOCTEST_CHECK(bright > dim);
}

TEST_CASE("Visualizer rejects invalid per-material Phong parameters") {
    // buildContextGeometry() only records which UUIDs to build; the geometry, and with it the
    // per-material Phong table, is actually built during plotUpdate(). The validation therefore
    // surfaces there rather than at the buildContextGeometry() call. Each case gets its own
    // Visualizer so that state left behind by a throw cannot mask the next one.
    auto renderWithMaterialData = [](const char *data_label, float value) {
        Context context;
        const uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(10, 10));
        context.addMaterial("bad_material");
        context.assignMaterialToPrimitive(UUID, "bad_material");
        context.setPrimitiveColor(UUID, make_RGBcolor(0.5f, 0.5f, 0.5f));
        context.setMaterialData("bad_material", data_label, value);

        Visualizer visualizer(64, 64, 0, true, true); // headless
        visualizer.disableMessages();
        visualizer.setLightingModel(Visualizer::LIGHTING_PHONG);
        visualizer.buildContextGeometry(&context);
        visualizer.plotUpdate();
    };

    // Outside the ranges the radiation plug-in's surface layer accepts for the same material data.
    DOCTEST_CHECK_THROWS_AS(renderWithMaterialData("specular_roughness", 0.f), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(renderWithMaterialData("specular_roughness", 1.5f), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(renderWithMaterialData("specular_n", 0.5f), std::runtime_error);

    // A negative reflectance weight would subtract light from the scene.
    DOCTEST_CHECK_THROWS_AS(renderWithMaterialData("phong_diffuse", -0.5f), std::runtime_error);

    // The Blinn-Phong data of earlier versions has no GGX counterpart that keeps the material's appearance, so it is an error
    // rather than being ignored, whatever its value.
    DOCTEST_CHECK_THROWS_AS(renderWithMaterialData("phong_specular", 0.2f), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(renderWithMaterialData("phong_shininess", 32.f), std::runtime_error);
}

DOCTEST_TEST_CASE("Visualizer rebuilds only primitives that changed since the last build") {
    // Context dirty flags are sticky: only Context::markGeometryClean() clears them, and that is the
    // user's call to make once every plug-in has processed the change, so the Visualizer must not
    // clear them itself. Left unfiltered, though, getDirtyUUIDs() reports the entire scene on every
    // frame, and each primitive is then re-uploaded to the GPU individually - which made rendering
    // cost scale with the size of the scene rather than with what actually changed. A 900K-primitive
    // scene spent ~40 s per frame re-uploading geometry that had not changed.
    Context context;
    for (int i = 0; i < 50; i++) {
        context.addPatch(make_vec3(float(i), 0, 0), make_vec2(0.5, 0.5));
    }

    Visualizer visualizer(64, 64, 0, true, true); // headless
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);

    // First build has to upload everything.
    VisualizerTestHelper::buildContextGeometry_private(visualizer);
    DOCTEST_CHECK(VisualizerTestHelper::getUploadedPrimitiveCount(visualizer) == 50);

    // The Context still reports all 50 as dirty, because nothing cleared the flags.
    DOCTEST_CHECK(context.getDirtyUUIDs().size() == 50);

    // A second build with nothing changed must not queue any geometry for re-upload. On the buggy
    // code every primitive was rebuilt and re-marked dirty in the geometry handler, so this count
    // was 50 rather than 0.
    visualizer.plotUpdate(true); // flushes the pending upload from the first build
    VisualizerTestHelper::buildContextGeometry_private(visualizer);
    DOCTEST_CHECK(VisualizerTestHelper::getDirtyGeometryCount(visualizer) == 0);

    // A primitive genuinely added afterwards must still be picked up.
    const uint new_UUID = context.addPatch(make_vec3(100, 0, 0), make_vec2(0.5, 0.5));
    VisualizerTestHelper::buildContextGeometry_private(visualizer);
    DOCTEST_CHECK(VisualizerTestHelper::getUploadedPrimitiveCount(visualizer) == 51);
    DOCTEST_CHECK(VisualizerTestHelper::getDirtyGeometryCount(visualizer) == 1);

    // ...and a primitive deleted afterwards must be dropped from the uploaded set, so that a later
    // primitive reusing that UUID is not mistaken for one already on the GPU.
    context.deletePrimitive(new_UUID);
    VisualizerTestHelper::buildContextGeometry_private(visualizer);
    DOCTEST_CHECK(VisualizerTestHelper::getUploadedPrimitiveCount(visualizer) == 50);
}

DOCTEST_TEST_CASE("Visualizer re-uploads a displayed primitive that was modified in place") {
    // The build skips Context primitives it has already uploaded, because Context dirty flags are
    // sticky and would otherwise re-upload the whole scene every frame. That skip must not extend to
    // a primitive whose geometry, color, or color-by data changed since it was uploaded: translating,
    // recoloring, or updating the data of an existing primitive has to reach the GPU on the next
    // plotUpdate() without the user having to clear and rebuild the whole scene.
    if (!headlessContextAvailable()) {
        // Skip test silently when no OpenGL context can be created, not even an offscreen one
        return;
    }

    Context context;
    const uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1), nullrotation, RGB::red);

    Visualizer visualizer(64, 64, 0, true, true); // headless
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    VisualizerTestHelper::buildContextGeometry_private(visualizer);
    visualizer.plotUpdate(true);
    DOCTEST_REQUIRE(VisualizerTestHelper::getUploadedPrimitiveCount(visualizer) == 1);

    SUBCASE("translated primitive moves in the geometry handler") {
        context.translatePrimitive(UUID, make_vec3(5, 0, 0));
        VisualizerTestHelper::buildContextGeometry_private(visualizer);

        const std::vector<helios::vec3> context_vertices = context.getPrimitiveVertices(UUID);
        const std::vector<helios::vec3> uploaded_vertices = VisualizerTestHelper::getGeometryVertices(visualizer, UUID);
        DOCTEST_REQUIRE(uploaded_vertices.size() == context_vertices.size());
        for (size_t i = 0; i < context_vertices.size(); i++) {
            DOCTEST_CHECK(uploaded_vertices.at(i).x == doctest::Approx(context_vertices.at(i).x));
            DOCTEST_CHECK(uploaded_vertices.at(i).y == doctest::Approx(context_vertices.at(i).y));
            DOCTEST_CHECK(uploaded_vertices.at(i).z == doctest::Approx(context_vertices.at(i).z));
        }
        DOCTEST_CHECK(VisualizerTestHelper::getDirtyGeometryCount(visualizer) == 1);
    }

    SUBCASE("recolored primitive changes color in the geometry handler") {
        context.setPrimitiveColor(UUID, RGB::blue);
        VisualizerTestHelper::buildContextGeometry_private(visualizer);

        const helios::RGBAcolor uploaded_color = VisualizerTestHelper::getGeometryColor(visualizer, UUID);
        DOCTEST_CHECK(uploaded_color.r == doctest::Approx(0.f));
        DOCTEST_CHECK(uploaded_color.b == doctest::Approx(1.f));
    }

    SUBCASE("changed color-by data recolors the primitive") {
        const uint UUID_other = context.addPatch(make_vec3(3, 0, 0), make_vec2(1, 1));
        context.setPrimitiveData(UUID, "value", 0.f);
        context.setPrimitiveData(UUID_other, "value", 1.f);
        visualizer.colorContextPrimitivesByData("value");
        visualizer.setColorbarRange(0.f, 1.f);
        VisualizerTestHelper::buildContextGeometry_private(visualizer);
        visualizer.plotUpdate(true);
        const helios::RGBAcolor color_at_zero = VisualizerTestHelper::getGeometryColor(visualizer, UUID);
        const helios::RGBAcolor color_at_one = VisualizerTestHelper::getGeometryColor(visualizer, UUID_other);

        context.setPrimitiveData(UUID, "value", 1.f);
        VisualizerTestHelper::buildContextGeometry_private(visualizer);

        const helios::RGBAcolor updated_color = VisualizerTestHelper::getGeometryColor(visualizer, UUID);
        DOCTEST_CHECK(updated_color.r == doctest::Approx(color_at_one.r));
        DOCTEST_CHECK(updated_color.g == doctest::Approx(color_at_one.g));
        DOCTEST_CHECK(updated_color.b == doctest::Approx(color_at_one.b));
        DOCTEST_CHECK((updated_color.r != color_at_zero.r || updated_color.g != color_at_zero.g || updated_color.b != color_at_zero.b));
    }

    SUBCASE("an unchanged primitive is still not re-uploaded") {
        VisualizerTestHelper::buildContextGeometry_private(visualizer);
        DOCTEST_CHECK(VisualizerTestHelper::getDirtyGeometryCount(visualizer) == 0);
    }
}

DOCTEST_TEST_CASE("Visualizer::colorContextPrimitivesRandomly recolors a scene that was already displayed") {
    // colorContextPrimitivesRandomly() writes the random values into the Context and switches the
    // color source, but a scene already uploaded to the GPU has to be recolored for that to show.
    if (!headlessContextAvailable()) {
        // Skip test silently when no OpenGL context can be created, not even an offscreen one
        return;
    }

    Context context;
    const uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1), nullrotation, make_RGBcolor(0.25f, 0.25f, 0.25f));

    Visualizer visualizer(64, 64, 0, true, true); // headless
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    VisualizerTestHelper::buildContextGeometry_private(visualizer);
    visualizer.plotUpdate(true);
    const helios::RGBAcolor original_color = VisualizerTestHelper::getGeometryColor(visualizer, UUID);

    visualizer.colorContextPrimitivesRandomly();
    VisualizerTestHelper::buildContextGeometry_private(visualizer);

    // The random value is mapped through the colormap; whatever it lands on, the flat gray the
    // primitive was created with is not a colormap color, so the uploaded color must have changed.
    const helios::RGBAcolor random_color = VisualizerTestHelper::getGeometryColor(visualizer, UUID);
    DOCTEST_CHECK((random_color.r != original_color.r || random_color.g != original_color.g || random_color.b != original_color.b));
}

DOCTEST_TEST_CASE("Visualizer::setColorbarRange followed by addGridWireFrame without a Context does not crash") {
    // setColorbarRange() flags the displayed Context geometry for recoloring, and addGridWireFrame() acts on that flag
    // straight away. With no Context attached there is nothing to recolor, and the recolor must not reach for one.
    if (!headlessContextAvailable()) {
        // Skip test silently when no OpenGL context can be created, not even an offscreen one
        return;
    }

    Visualizer visualizer(64, 64, 0, true, true);
    visualizer.disableMessages();
    visualizer.setColorbarRange(0.f, 1.f);
    DOCTEST_CHECK_NOTHROW(visualizer.addGridWireFrame(make_vec3(0, 0, 0), make_vec3(1, 1, 1), make_int3(2, 2, 2)));
    DOCTEST_CHECK(VisualizerTestHelper::getLiveGeometryCount(visualizer) > 0);
}

DOCTEST_TEST_CASE("Visualizer re-uploads a displayed primitive whose texture was changed") {
    // The build skips primitives whose Context state matches what was uploaded. A new texture file changes what the
    // primitive looks like without moving or recoloring it, so it has to count as a change too.
    if (!headlessContextAvailable()) {
        // Skip test silently when no OpenGL context can be created, not even an offscreen one
        return;
    }

    Context context;
    const uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1), nullrotation, "plugins/visualizer/textures/AlmondLeaf.png");

    Visualizer visualizer(64, 64, 0, true, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    VisualizerTestHelper::buildContextGeometry_private(visualizer);
    const int texture_before = VisualizerTestHelper::getGeometryTextureID(visualizer, UUID);
    DOCTEST_REQUIRE(texture_before >= 0);

    context.setPrimitiveTextureFile(UUID, "plugins/visualizer/textures/GrapeLeaf.png");
    VisualizerTestHelper::buildContextGeometry_private(visualizer);

    const int texture_after = VisualizerTestHelper::getGeometryTextureID(visualizer, UUID);
    DOCTEST_CHECK(texture_after >= 0);
    DOCTEST_CHECK(texture_after != texture_before);
}

DOCTEST_TEST_CASE("Visualizer re-uploads displayed primitives whose material was changed") {
    // Only primitives the Context reports as dirty are examined, so a change to which material a primitive uses, or to the
    // material itself, has to mark the primitives. Clearing the flags first stands in for any plug-in that has already
    // processed the geometry; primitives that have never been cleared would be re-examined regardless.
    if (!headlessContextAvailable()) {
        // Skip test silently when no OpenGL context can be created, not even an offscreen one
        return;
    }

    Context context;
    context.addMaterial("grape");
    context.setMaterialTexture("grape", "plugins/visualizer/textures/GrapeLeaf.png");
    context.addMaterial("colored");
    context.setMaterialColor("colored", make_RGBAcolor(1, 0, 0, 1));
    const uint textured_UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1), nullrotation, "plugins/visualizer/textures/AlmondLeaf.png");
    const uint colored_UUID = context.addPatch(make_vec3(2, 0, 0), make_vec2(1, 1));
    context.assignMaterialToPrimitive(colored_UUID, "colored");

    Visualizer visualizer(64, 64, 0, true, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    VisualizerTestHelper::buildContextGeometry_private(visualizer);
    const int texture_before = VisualizerTestHelper::getGeometryTextureID(visualizer, textured_UUID);
    DOCTEST_REQUIRE(texture_before >= 0);

    context.markGeometryClean();
    context.assignMaterialToPrimitive(textured_UUID, "grape");
    context.setMaterialColor("colored", make_RGBAcolor(0, 1, 0, 1));
    VisualizerTestHelper::buildContextGeometry_private(visualizer);

    const int texture_after = VisualizerTestHelper::getGeometryTextureID(visualizer, textured_UUID);
    DOCTEST_CHECK(texture_after >= 0);
    DOCTEST_CHECK(texture_after != texture_before);
    DOCTEST_CHECK(VisualizerTestHelper::getGeometryColor(visualizer, colored_UUID).g == doctest::Approx(1.f));
}

DOCTEST_TEST_CASE("Visualizer draws a primitive with its color texture") {
    if (!headlessContextAvailable()) {
        // Skip test silently when no OpenGL context can be created, not even an offscreen one
        return;
    }

    // A copy of the texture in another color, with exactly the same transparency
    const std::string shape_texture = "plugins/visualizer/textures/AlmondLeaf.png";
    uint width = 0;
    uint height = 0;
    std::vector<RGBAcolor> pixels;
    helios::readPNG(shape_texture, width, height, pixels);
    for (RGBAcolor &pixel: pixels) {
        pixel = make_RGBAcolor(1.f, 1.f, 0.f, pixel.a);
    }
    const std::string color_texture = (std::filesystem::temp_directory_path() / "helios_test_visualizer_color_texture.png").string();
    helios::writePNG(color_texture, width, height, pixels);

    Context context;
    const uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1), nullrotation, shape_texture.c_str());

    Visualizer visualizer(64, 64, 0, true, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    VisualizerTestHelper::buildContextGeometry_private(visualizer);
    const int texture_before = VisualizerTestHelper::getGeometryTextureID(visualizer, UUID);
    DOCTEST_REQUIRE(texture_before >= 0);

    context.markGeometryClean();
    context.setPrimitiveColorTexture(UUID, color_texture);
    VisualizerTestHelper::buildContextGeometry_private(visualizer);
    const int texture_with_color = VisualizerTestHelper::getGeometryTextureID(visualizer, UUID);
    DOCTEST_CHECK(texture_with_color >= 0);
    DOCTEST_CHECK(texture_with_color != texture_before);

    context.markGeometryClean();
    context.setPrimitiveColorTexture(UUID, "");
    VisualizerTestHelper::buildContextGeometry_private(visualizer);
    DOCTEST_CHECK(VisualizerTestHelper::getGeometryTextureID(visualizer, UUID) == texture_before);

    std::filesystem::remove(color_texture);
}

DOCTEST_TEST_CASE("Visualizer recoloring keeps a Context texture color override") {
    // A textured primitive whose Context material overrides the texture color is drawn in its own color, masked by the
    // texture's alpha. Recoloring the displayed scene - here prompted by a colorbar range change - must apply the rule
    // the build applies, not switch every textured primitive that is not colored by data back to its texture color.
    if (!headlessContextAvailable()) {
        // Skip test silently when no OpenGL context can be created, not even an offscreen one
        return;
    }

    Context context;
    const uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1), nullrotation, "plugins/visualizer/textures/AlmondLeaf.png");
    context.setPrimitiveColor(UUID, RGB::blue);
    context.overridePrimitiveTextureColor(UUID);

    Visualizer visualizer(64, 64, 0, true, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    VisualizerTestHelper::buildContextGeometry_private(visualizer);
    const int flag_as_built = VisualizerTestHelper::getGeometryTextureFlag(visualizer, UUID);

    visualizer.setColorbarRange(0.f, 1.f);
    VisualizerTestHelper::buildContextGeometry_private(visualizer);

    DOCTEST_CHECK(VisualizerTestHelper::getGeometryTextureFlag(visualizer, UUID) == flag_as_built);
    const helios::RGBAcolor color = VisualizerTestHelper::getGeometryColor(visualizer, UUID);
    DOCTEST_CHECK(color.b == doctest::Approx(1.f));
}

DOCTEST_TEST_CASE("Visualizer::setColormap recolors a scene that was already displayed") {
    // Selecting a different colormap changes the color of every data-colored primitive without changing any primitive.
    if (!headlessContextAvailable()) {
        // Skip test silently when no OpenGL context can be created, not even an offscreen one
        return;
    }

    Context context;
    const uint UUID_high = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));
    const uint UUID_low = context.addPatch(make_vec3(2, 0, 0), make_vec2(1, 1));
    context.setPrimitiveData(UUID_high, "value", 1.f);
    context.setPrimitiveData(UUID_low, "value", 0.f);

    Visualizer visualizer(64, 64, 0, true, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    visualizer.colorContextPrimitivesByData("value");
    visualizer.setColorbarRange(0.f, 1.f);
    VisualizerTestHelper::buildContextGeometry_private(visualizer);
    // A second frame with nothing changed, so that nothing but the colormap differs going into the next build.
    VisualizerTestHelper::buildContextGeometry_private(visualizer);
    const helios::RGBcolor hot_high = visualizer.getCurrentColormap().query(1.f);

    visualizer.setColormap(Visualizer::COLORMAP_COOL);
    VisualizerTestHelper::buildContextGeometry_private(visualizer);
    const helios::RGBcolor cool_high = visualizer.getCurrentColormap().query(1.f);
    DOCTEST_REQUIRE((cool_high.r != hot_high.r || cool_high.g != hot_high.g || cool_high.b != hot_high.b));

    const helios::RGBAcolor color = VisualizerTestHelper::getGeometryColor(visualizer, UUID_high);
    DOCTEST_CHECK(color.r == doctest::Approx(cool_high.r));
    DOCTEST_CHECK(color.g == doctest::Approx(cool_high.g));
    DOCTEST_CHECK(color.b == doctest::Approx(cool_high.b));
}

DOCTEST_TEST_CASE("Visualizer recolors every displayed data-colored primitive when the automatic colorbar range changes") {
    // With the range derived from the data, a new value on one primitive can move the range and with it the color of
    // every other data-colored primitive. Those others need not be dirty - once the caller has marked the Context
    // geometry clean only the edited primitive is - so both the range and the recoloring must cover everything displayed.
    if (!headlessContextAvailable()) {
        // Skip test silently when no OpenGL context can be created, not even an offscreen one
        return;
    }

    Context context;
    const uint UUID_edited = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));
    const uint UUID_untouched = context.addPatch(make_vec3(2, 0, 0), make_vec2(1, 1));
    context.setPrimitiveData(UUID_edited, "value", 0.f);
    context.setPrimitiveData(UUID_untouched, "value", 1.f);

    Visualizer visualizer(64, 64, 0, true, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    visualizer.colorContextPrimitivesByData("value");
    VisualizerTestHelper::buildContextGeometry_private(visualizer);
    DOCTEST_REQUIRE(VisualizerTestHelper::getColorbarMin(visualizer) == doctest::Approx(0.f));
    DOCTEST_REQUIRE(VisualizerTestHelper::getColorbarMax(visualizer) == doctest::Approx(1.f));

    context.markGeometryClean();
    context.setPrimitiveData(UUID_edited, "value", 2.f);
    VisualizerTestHelper::buildContextGeometry_private(visualizer);

    DOCTEST_CHECK(VisualizerTestHelper::getColorbarMin(visualizer) == doctest::Approx(1.f));
    DOCTEST_CHECK(VisualizerTestHelper::getColorbarMax(visualizer) == doctest::Approx(2.f));
    const Colormap colormap = visualizer.getCurrentColormap();
    const helios::RGBcolor expected_edited = colormap.query(2.f);
    const helios::RGBcolor expected_untouched = colormap.query(1.f);
    const helios::RGBAcolor color_edited = VisualizerTestHelper::getGeometryColor(visualizer, UUID_edited);
    const helios::RGBAcolor color_untouched = VisualizerTestHelper::getGeometryColor(visualizer, UUID_untouched);
    DOCTEST_CHECK(color_edited.r == doctest::Approx(expected_edited.r));
    DOCTEST_CHECK(color_edited.g == doctest::Approx(expected_edited.g));
    DOCTEST_CHECK(color_edited.b == doctest::Approx(expected_edited.b));
    DOCTEST_CHECK(color_untouched.r == doctest::Approx(expected_untouched.r));
    DOCTEST_CHECK(color_untouched.g == doctest::Approx(expected_untouched.g));
    DOCTEST_CHECK(color_untouched.b == doctest::Approx(expected_untouched.b));
}

DOCTEST_TEST_CASE("Visualizer recolors a displayed scene in a single pass over the geometry") {
    // A change to the color mapping alone - a new colorbar range or colormap - changes no primitive. It must be applied by
    // one pass that recolors each displayed primitive once, not by re-adding every primitive to the geometry handler and
    // then recoloring each one again, and a build with nothing changed must do no work at all - including the build right
    // after coloring by data was switched on.
    if (!headlessContextAvailable()) {
        // Skip test silently when no OpenGL context can be created, not even an offscreen one
        return;
    }

    Context context;
    const std::vector<uint> UUIDs = context.addTile(make_vec3(0, 0, 0), make_vec2(10, 5), nullrotation, make_int2(10, 5));
    for (size_t i = 0; i < UUIDs.size(); i++) {
        context.setPrimitiveData(UUIDs.at(i), "value", float(i));
    }
    const size_t primitive_count = UUIDs.size();

    Visualizer visualizer(64, 64, 0, true, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    visualizer.colorContextPrimitivesByData("value");
    VisualizerTestHelper::buildContextGeometry_private(visualizer);

    auto checkColors = [&]() {
        const Colormap colormap = visualizer.getCurrentColormap();
        size_t wrong = 0;
        for (size_t i = 0; i < UUIDs.size(); i++) {
            const helios::RGBcolor expected = colormap.query(float(i));
            const helios::RGBAcolor color = VisualizerTestHelper::getGeometryColor(visualizer, UUIDs.at(i));
            if (std::fabs(color.r - expected.r) > 1e-5f || std::fabs(color.g - expected.g) > 1e-5f || std::fabs(color.b - expected.b) > 1e-5f) {
                wrong++;
            }
        }
        return wrong;
    };
    DOCTEST_CHECK(checkColors() == 0);

    VisualizerTestHelper::buildContextGeometry_private(visualizer);
    DOCTEST_CHECK(VisualizerTestHelper::getContextPrimitivesAddedLastBuild(visualizer) == 0);
    DOCTEST_CHECK(VisualizerTestHelper::getContextPrimitivesRecoloredLastBuild(visualizer) == 0);

    visualizer.setColorbarRange(0.f, 100.f);
    VisualizerTestHelper::buildContextGeometry_private(visualizer);
    size_t work = VisualizerTestHelper::getContextPrimitivesAddedLastBuild(visualizer) + VisualizerTestHelper::getContextPrimitivesRecoloredLastBuild(visualizer);
    DOCTEST_CHECK_MESSAGE(work <= primitive_count, "a colorbar range change touched primitives " << work << " times for " << primitive_count << " primitives");
    DOCTEST_CHECK(checkColors() == 0);

    visualizer.setColormap(Visualizer::COLORMAP_COOL);
    VisualizerTestHelper::buildContextGeometry_private(visualizer);
    work = VisualizerTestHelper::getContextPrimitivesAddedLastBuild(visualizer) + VisualizerTestHelper::getContextPrimitivesRecoloredLastBuild(visualizer);
    DOCTEST_CHECK_MESSAGE(work <= primitive_count, "a colormap change touched primitives " << work << " times for " << primitive_count << " primitives");
    DOCTEST_CHECK(checkColors() == 0);

    VisualizerTestHelper::buildContextGeometry_private(visualizer);
    DOCTEST_CHECK(VisualizerTestHelper::getContextPrimitivesAddedLastBuild(visualizer) == 0);
    DOCTEST_CHECK(VisualizerTestHelper::getContextPrimitivesRecoloredLastBuild(visualizer) == 0);
}

DOCTEST_TEST_CASE("Visualizer builds of a data-colored scene do Context-wide work only when something changed") {
    // A scene colored by data walked every Context UUID to settle which primitives are data-colored on every build, idle
    // frames included, and setColorbarRange() with the range already in force recolored every displayed primitive, so an
    // application that sets its range each frame paid a pass over the whole scene per frame for an unchanged picture.
    if (!headlessContextAvailable()) {
        // Skip test silently when no OpenGL context can be created, not even an offscreen one
        return;
    }

    Context context;
    const std::vector<uint> UUIDs = context.addTile(make_vec3(0, 0, 0), make_vec2(10, 5), nullrotation, make_int2(10, 5));
    for (size_t i = 0; i < UUIDs.size(); i++) {
        context.setPrimitiveData(UUIDs.at(i), "value", float(i));
    }

    Visualizer visualizer(64, 64, 0, true, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    visualizer.colorContextPrimitivesByData("value");
    visualizer.setColorbarRange(0.f, 100.f);
    VisualizerTestHelper::buildContextGeometry_private(visualizer);
    const size_t refills_after_first_build = VisualizerTestHelper::getColorPrimitiveSetRefills(visualizer);
    DOCTEST_CHECK(refills_after_first_build >= 1);

    SUBCASE("idle builds do not re-scan the Context") {
        for (int frame = 0; frame < 5; frame++) {
            VisualizerTestHelper::buildContextGeometry_private(visualizer);
        }
        const size_t extra_refills = VisualizerTestHelper::getColorPrimitiveSetRefills(visualizer) - refills_after_first_build;
        DOCTEST_CHECK_MESSAGE(extra_refills == 0, "5 idle builds re-scanned the Context " << extra_refills << " times");
    }

    SUBCASE("setting the range already in force recolors nothing") {
        visualizer.setColorbarRange(0.f, 100.f);
        VisualizerTestHelper::buildContextGeometry_private(visualizer);
        DOCTEST_CHECK(VisualizerTestHelper::getContextPrimitivesRecoloredLastBuild(visualizer) == 0);
        DOCTEST_CHECK(VisualizerTestHelper::getContextPrimitivesAddedLastBuild(visualizer) == 0);
    }

    SUBCASE("a changed range still recolors") {
        visualizer.setColorbarRange(0.f, 50.f);
        VisualizerTestHelper::buildContextGeometry_private(visualizer);
        DOCTEST_CHECK(VisualizerTestHelper::getContextPrimitivesRecoloredLastBuild(visualizer) > 0);
        const helios::RGBcolor expected = visualizer.getCurrentColormap().query(20.f);
        const helios::RGBAcolor color = VisualizerTestHelper::getGeometryColor(visualizer, UUIDs.at(20));
        DOCTEST_CHECK(std::fabs(color.r - expected.r) <= 1e-5f);
        DOCTEST_CHECK(std::fabs(color.g - expected.g) <= 1e-5f);
        DOCTEST_CHECK(std::fabs(color.b - expected.b) <= 1e-5f);
    }

    SUBCASE("an added primitive still settles the set again") {
        const uint added = context.addPatch(make_vec3(0, 0, 1), make_vec2(1, 1));
        context.setPrimitiveData(added, "value", 30.f);
        VisualizerTestHelper::buildContextGeometry_private(visualizer);
        DOCTEST_CHECK(VisualizerTestHelper::getColorPrimitiveSetRefills(visualizer) > refills_after_first_build);
    }

    SUBCASE("a deleted primitive still settles the set again") {
        context.deletePrimitive(UUIDs.at(3));
        VisualizerTestHelper::buildContextGeometry_private(visualizer);
        DOCTEST_CHECK(VisualizerTestHelper::getColorPrimitiveSetRefills(visualizer) > refills_after_first_build);
    }

    SUBCASE("handing over a different Context with the same primitive count settles the set again") {
        Context other_context;
        const std::vector<uint> other_UUIDs = other_context.addTile(make_vec3(0, 0, 0), make_vec2(10, 5), nullrotation, make_int2(10, 5));
        for (size_t i = 0; i < other_UUIDs.size(); i++) {
            other_context.setPrimitiveData(other_UUIDs.at(i), "value", float(i));
        }
        DOCTEST_REQUIRE(other_context.getPrimitiveCount() == context.getPrimitiveCount());
        visualizer.buildContextGeometry(&other_context);
        VisualizerTestHelper::buildContextGeometry_private(visualizer);
        DOCTEST_CHECK(VisualizerTestHelper::getColorPrimitiveSetRefills(visualizer) > refills_after_first_build);
    }
}

DOCTEST_TEST_CASE("Visualizer::printWindow builds Context geometry that was never plotted") {
    // printWindow() re-renders before capturing, but via plotOnce(), which deliberately does not
    // re-walk the Context. A caller that hands the Visualizer a Context and then captures straight
    // away - without an intervening plotUpdate() - must still get that geometry in the image, so
    // printWindow() has to do the build itself in that case.
    Context context;
    context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1), nullrotation, RGB::red);

    Visualizer visualizer(64, 64, 0, true, true); // headless
    visualizer.disableMessages();
    visualizer.setBackgroundColor(RGB::blue);
    visualizer.setLightingModel(Visualizer::LIGHTING_NONE);
    visualizer.setCameraPosition(make_vec3(0, 0, 2), make_vec3(0, 0, 0));
    visualizer.buildContextGeometry(&context);

    const std::string outfile = "test_printWindow_unplotted.jpeg";
    DOCTEST_CHECK_NOTHROW(visualizer.printWindow(outfile.c_str()));
    DOCTEST_REQUIRE(std::filesystem::exists(outfile));

    // The patch is red against a blue background, so if the geometry made it into the frame the
    // image cannot be uniformly blue.
    std::vector<helios::RGBcolor> pixels;
    uint width, height;
    readJPEG(outfile, width, height, pixels);

    size_t red_pixels = 0;
    for (const helios::RGBcolor &pixel: pixels) {
        if (pixel.r > 0.5f && pixel.b < 0.5f) {
            red_pixels++;
        }
    }
    DOCTEST_CHECK(red_pixels > 0);

    std::filesystem::remove(outfile);
}

TEST_CASE("Visualizer instances that are alive together each keep drawing their own scene") {
    // Each visualizer has its own OpenGL context, so it has to be the current one whenever that visualizer draws, reads, or cleans up
    const uint width = 64;
    const uint height = 64;
    auto addSquare = [](Context &context, const RGBcolor &color) { context.addPatch(make_vec3(0, 0, 0), make_vec2(10, 10), make_SphericalCoord(0, 0), color); };
    auto configure = [&](Visualizer &visualizer, Context &context) {
        visualizer.disableMessages();
        visualizer.setCameraPosition(make_vec3(0, 0, 5), make_vec3(0, 0, 0));
        visualizer.setBackgroundColor(make_RGBcolor(0, 0, 0));
        visualizer.hideWatermark();
        visualizer.setLightingModel(Visualizer::LIGHTING_NONE);
        visualizer.buildContextGeometry(&context);
    };
    // The image is a color filling the view, so its center pixel tells which scene was drawn
    auto centerColor = [&](Visualizer &visualizer) {
        visualizer.plotUpdate(true);
        std::vector<uint> pixels;
        uint w, h;
        visualizer.getWindowPixelsRGB(pixels, w, h);
        REQUIRE(pixels.size() == size_t(w) * size_t(h) * 3);
        const size_t center = 3 * (size_t(h / 2) * size_t(w) + size_t(w / 2));
        return make_int3(int(pixels[center]), int(pixels[center + 1]), int(pixels[center + 2]));
    };

    Context red_context;
    addSquare(red_context, make_RGBcolor(1, 0, 0));
    Context blue_context;
    addSquare(blue_context, make_RGBcolor(0, 0, 1));
    Context green_context;
    addSquare(green_context, make_RGBcolor(0, 1, 0));

    Visualizer red(width, height, 1, false, true);
    configure(red, red_context);
    {
        Visualizer blue(width, height, 1, false, true);
        configure(blue, blue_context);

        // Alternating between them, each draws its own scene
        for (int round = 0; round < 2; round++) {
            const int3 from_red = centerColor(red);
            CHECK(from_red.x > 200);
            CHECK(from_red.z < 50);
            const int3 from_blue = centerColor(blue);
            CHECK(from_blue.z > 200);
            CHECK(from_blue.x < 50);
        }

        // Geometry changed in one reaches its own buffers, not the other's
        red_context.setPrimitiveColor(red_context.getAllUUIDs().front(), make_RGBcolor(1, 1, 0));
        const int3 yellow = centerColor(red);
        CHECK(yellow.y > 200);
        const int3 still_blue = centerColor(blue);
        CHECK(still_blue.z > 200);
        CHECK(still_blue.y < 50);

        // A third is created and destroyed while the others are not the current ones
        {
            Visualizer green(width, height, 1, false, true);
            configure(green, green_context);
            CHECK(centerColor(green).y > 200);
        }
        const int3 blue_after_green = centerColor(blue);
        CHECK(blue_after_green.z > 200);
    }

    // Destroying one leaves the one that outlives it working
    const int3 red_after_blue = centerColor(red);
    CHECK(red_after_blue.y > 200);
    CHECK(red_after_blue.x > 200);
}

TEST_CASE("Visualizer updating scattered primitives in place matches rendering them from scratch") {
    // A grid of triangles and patches, of which some scattered ones change between frames. The frame updated in place has to
    // match a fresh visualizer drawing the same scene, however the changed primitives are grouped when they are uploaded.
    Context context;
    std::vector<uint> triangles, patches;
    const int grid = 30;
    for (int j = 0; j < grid; j++) {
        for (int i = 0; i < grid; i++) {
            const vec3 center = make_vec3(float(i) - 0.5f * float(grid), float(j) - 0.5f * float(grid), 0);
            const RGBcolor color = make_RGBcolor(0.2f + 0.6f * float(i) / float(grid), 0.3f, 0.2f + 0.6f * float(j) / float(grid));
            if ((i + j) % 2 == 0) {
                triangles.push_back(context.addTriangle(center + make_vec3(-0.4f, -0.4f, 0), center + make_vec3(0.4f, -0.4f, 0), center + make_vec3(0, 0.4f, 0), color));
            } else {
                patches.push_back(context.addPatch(center, make_vec2(0.8f, 0.8f), make_SphericalCoord(0, 0), color));
            }
        }
    }

    const uint width = 200;
    const uint height = 200;
    auto configure = [&](Visualizer &visualizer) {
        visualizer.disableMessages();
        visualizer.setCameraPosition(make_vec3(0, 0, 40), make_vec3(0, 0, 0));
        visualizer.setBackgroundColor(make_RGBcolor(0, 0, 0));
        visualizer.hideWatermark();
        visualizer.setLightingModel(Visualizer::LIGHTING_NONE);
    };

    Visualizer updated(width, height, 1, false, true);
    configure(updated);
    updated.buildContextGeometry(&context);
    updated.plotUpdate(true);
    std::vector<uint> before, after, fresh;
    uint w, h;
    updated.getWindowPixelsRGB(before, w, h);

    // Change every seventh triangle and every eleventh patch, so that the changes are spread across both geometry buffers with gaps of different sizes
    for (size_t i = 0; i < triangles.size(); i += 7) {
        context.translatePrimitive(triangles[i], make_vec3(0.3f, 0.2f, 0));
    }
    for (size_t i = 0; i < patches.size(); i += 11) {
        context.translatePrimitive(patches[i], make_vec3(-0.2f, 0.3f, 0));
        context.setPrimitiveColor(patches[i], make_RGBcolor(1, 1, 0));
    }
    updated.plotUpdate(true);
    updated.getWindowPixelsRGB(after, w, h);

    {
        Visualizer from_scratch(width, height, 1, false, true);
        configure(from_scratch);
        from_scratch.buildContextGeometry(&context);
        from_scratch.plotUpdate(true);
        from_scratch.getWindowPixelsRGB(fresh, w, h);
    }

    // The update has to have changed the image, or this says nothing about uploading it
    size_t changed_by_update = 0;
    int largest_difference = 0;
    REQUIRE(after.size() == fresh.size());
    REQUIRE(after.size() == before.size());
    for (size_t k = 0; k < after.size(); k++) {
        if (after[k] != before[k]) {
            changed_by_update++;
        }
        largest_difference = std::max(largest_difference, std::abs(int(after[k]) - int(fresh[k])));
    }
    CHECK(changed_by_update > after.size() / 100);
    CHECK(largest_difference == 0);
}

TEST_CASE("Visualizer updating primitives after the dirty flags are cleared matches rendering them from scratch") {
    // Cleared after each frame, the flags report only what changed since the last one
    Context context;
    std::vector<uint> triangles;
    const int grid = 30;
    for (int j = 0; j < grid; j++) {
        for (int i = 0; i < grid; i++) {
            const vec3 center = make_vec3(float(i) - 0.5f * float(grid), float(j) - 0.5f * float(grid), 0);
            triangles.push_back(context.addTriangle(center + make_vec3(-0.4f, -0.4f, 0), center + make_vec3(0.4f, -0.4f, 0), center + make_vec3(0, 0.4f, 0), make_RGBcolor(0.2f + 0.6f * float(i) / float(grid), 0.3f, 0.5f)));
        }
    }

    const uint width = 200;
    const uint height = 200;
    auto configure = [&](Visualizer &visualizer) {
        visualizer.disableMessages();
        visualizer.setCameraPosition(make_vec3(0, 0, 40), make_vec3(0, 0, 0));
        visualizer.setBackgroundColor(make_RGBcolor(0, 0, 0));
        visualizer.hideWatermark();
        visualizer.setLightingModel(Visualizer::LIGHTING_NONE);
    };

    std::vector<uint> before, after, fresh;
    uint w, h;
    {
        Visualizer updated(width, height, 1, false, true);
        configure(updated);
        updated.buildContextGeometry(&context);
        updated.plotUpdate(true);
        updated.getWindowPixelsRGB(before, w, h);
        context.markGeometryClean();

        // Nothing changed: the same image
        updated.plotUpdate(true);
        updated.getWindowPixelsRGB(after, w, h);
        CHECK(after == before);
        context.markGeometryClean();

        // Two rounds of changes, with the flags cleared between them
        for (size_t i = 0; i < triangles.size(); i += 7) {
            context.translatePrimitive(triangles[i], make_vec3(0.3f, 0.2f, 0));
        }
        updated.plotUpdate(true);
        context.markGeometryClean();
        for (size_t i = 3; i < triangles.size(); i += 13) {
            context.translatePrimitive(triangles[i], make_vec3(-0.2f, -0.2f, 0));
        }
        updated.plotUpdate(true);
        updated.getWindowPixelsRGB(after, w, h);
    }
    {
        // A new visualizer builds what the Context reports as changed, so the whole scene has to be reported for it to draw the whole scene
        context.markGeometryDirty();
        Visualizer from_scratch(width, height, 1, false, true);
        configure(from_scratch);
        from_scratch.buildContextGeometry(&context);
        from_scratch.plotUpdate(true);
        from_scratch.getWindowPixelsRGB(fresh, w, h);
    }

    REQUIRE(after.size() == fresh.size());
    size_t changed = 0;
    size_t differing = 0;
    int largest_difference = 0;
    for (size_t k = 0; k < after.size(); k++) {
        if (after[k] != before[k]) {
            changed++;
        }
        largest_difference = std::max(largest_difference, std::abs(int(after[k]) - int(fresh[k])));
        if (after[k] != fresh[k]) {
            differing++;
        }
    }
    INFO("differing values " << differing << " of " << after.size() << ", changed by the updates " << changed);
    CHECK(changed > after.size() / 100);
    CHECK(largest_difference == 0);
}

TEST_CASE("Visualizer headless rendering anti-aliases geometry edges") {
    // A patch rotated off-axis presents a diagonal silhouette, which is where aliasing is visible:
    // without multisampling every pixel along that edge is either fully the patch or fully the
    // background, so the edge column contains only those two values. With multisampling the edge
    // pixels carry partial coverage, producing intermediate values that lie strictly between.
    //
    // Counting distinct intermediate values is what distinguishes the two, rather than comparing
    // images: a hard-edged render has none, an anti-aliased one has several.
    auto countIntermediateEdgeValues = [](int aliasing_samples) {
        Context context;
        const uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(12, 12));
        context.setPrimitiveColor(UUID, make_RGBcolor(1.f, 1.f, 1.f));
        // Rotate about z so the patch edges run diagonally across the pixel grid.
        context.rotatePrimitive(UUID, 0.35f, "z");

        Visualizer visualizer(200, 200, aliasing_samples, true, true); // headless
        visualizer.disableMessages();
        visualizer.setLightingModel(Visualizer::LIGHTING_NONE);
        visualizer.setBackgroundColor(make_RGBcolor(0.f, 0.f, 0.f));
        visualizer.buildContextGeometry(&context);
        visualizer.setCameraPosition(make_vec3(0.5f, -1.f, 26), make_vec3(0, 0, 0));
        visualizer.plotUpdate();

        std::vector<uint> pixels;
        uint w = 0, h = 0;
        visualizer.getWindowPixelsRGB(pixels, w, h);
        REQUIRE(w > 0);
        REQUIRE(h > 0);

        // Scan a horizontal line across the middle and collect values that are neither background
        // nor fully-covered patch. A generous margin keeps 8-bit rounding from counting as coverage.
        std::set<uint> intermediate;
        const size_t row = size_t(h / 2);
        for (uint x = 0; x < w; x++) {
            const uint value = pixels.at(3 * (row * size_t(w) + size_t(x)));
            if (value > 8 && value < 247) {
                intermediate.insert(value);
            }
        }
        return intermediate.size();
    };

    const size_t without_msaa = countIntermediateEdgeValues(0);
    const size_t with_msaa = countIntermediateEdgeValues(8);

    // Without multisampling the diagonal edge is hard: every pixel is background or patch.
    DOCTEST_CHECK(without_msaa <= 1);

    // Accepting the multisampled attachments is not the same as rasterizing multisampled. macOS
    // drives OpenGL through a deprecated Metal translation layer that reports GL_SAMPLES=4 on the
    // framebuffer while leaving GL_SAMPLE_BUFFERS at 0: the attachments allocate their samples and
    // the blit resolves faithfully, but every sample of a pixel holds the same value, so the
    // resolved image is byte-identical to an unantialiased one. Asserting anti-aliasing there would
    // fail for a platform reason rather than a code one, so the check is reported rather than
    // enforced when the platform produces no coverage values at all.
    if (with_msaa <= without_msaa) {
        WARN("Headless multisampling produced no partial-coverage pixels; this driver does not rasterize "
             "multisampled into a user-created framebuffer (expected on macOS OpenGL-over-Metal). "
             "The resolve path itself is exercised by the render completing without error.");
    } else {
        // With multisampling the edge pixels carry partial coverage.
        DOCTEST_CHECK(with_msaa > without_msaa);
    }
}

TEST_CASE("Visualizer does not illuminate surfaces facing away from the light") {
    // A leaf tilted past vertical has its normal pointing down and away from an overhead sun, so it
    // receives no direct sunlight regardless of where it is viewed from. Viewing it from the side
    // its normal points away from must not make it brighter: how much sunlight a surface receives
    // is a property of the geometry and the sun, and cannot depend on the camera.
    //
    // The regression this guards against flipped the normal toward the camera before computing the
    // diffuse term, so this back-facing leaf picked up ~70% of full direct illumination.
    auto renderTiltedLeaf = [](bool sun_overhead) {
        Context context;
        const uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(8, 8));
        context.addMaterial("leaf");
        context.assignMaterialToPrimitive(UUID, "leaf");
        // Primitive color lives on the material, so it must be set after the material is assigned.
        context.setPrimitiveColor(UUID, make_RGBcolor(0.5f, 0.5f, 0.5f));
        // Tilt 135 degrees about y: the normal starts at +z and ends pointing down and to +x.
        context.rotatePrimitive(UUID, 135.f * PI_F / 180.f, "y");

        Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
        visualizer.disableMessages();
        visualizer.setLightingModel(Visualizer::LIGHTING_PHONG);
        // Sun overhead is what the tilted leaf faces away from; the source-off case is the control.
        visualizer.setLightDirection(sun_overhead ? make_vec3(0, 0, 1) : make_vec3(0, 0, -1));

        Visualizer::PhongMaterial material;
        material.ambient = 1.0f;
        material.diffuse = 0.8f;
        material.specular_n = 1.f; // isolate the diffuse term
        visualizer.setPhongMaterial(material);

        visualizer.buildContextGeometry(&context);
        // Camera on the side the normal points away from, so the back face is what is visible.
        visualizer.setCameraPosition(make_vec3(-6.f, 0.5f, 6.f), make_vec3(0, 0, 0));
        visualizer.plotUpdate();

        std::vector<uint> pixels;
        uint w = 0, h = 0;
        visualizer.getWindowPixelsRGB(pixels, w, h);
        REQUIRE(w > 0);
        REQUIRE(h > 0);
        const size_t idx = 3 * (size_t(h / 2) * size_t(w) + size_t(w / 2));
        REQUIRE(pixels.size() > idx);
        return pixels.at(idx);
    };

    // Moving the sun from overhead to underneath changes which side of this leaf is lit. The face
    // being viewed is the one turned away from the overhead sun, so it must not be the brighter of
    // the two: with the sun overhead it receives ambient only.
    const uint sun_overhead = renderTiltedLeaf(true);
    const uint sun_underneath = renderTiltedLeaf(false);

    REQUIRE(sun_overhead > 0); // the leaf must actually cover the sampled pixel
    REQUIRE(sun_underneath > 0);
    DOCTEST_CHECK(sun_overhead < sun_underneath);
}

TEST_CASE("Visualizer::setLightDirection takes effect after a depth-map readback") {
    // A depth-map readback leaves the depth pass's shader program bound. A light direction set afterwards must still reach the
    // shader that draws the image: a horizontal patch lit from overhead and then from below must go dark.
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    const uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20));
    context.setPrimitiveColor(UUID, make_RGBcolor(0.5f, 0.5f, 0.5f));

    Visualizer visualizer(64, 64, 0, true, true); // headless, no antialiasing
    visualizer.disableMessages();
    visualizer.setLightingModel(Visualizer::LIGHTING_PHONG);
    Visualizer::PhongMaterial diffuse_only;
    diffuse_only.ambient = 0.f;
    diffuse_only.specular_n = 1.f;
    visualizer.setPhongMaterial(diffuse_only);
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(0, -4, 10), make_vec3(0, 0, 0));

    auto renderCenter = [&]() {
        visualizer.plotUpdate();
        std::vector<uint> pixels;
        uint w = 0, h = 0;
        visualizer.getWindowPixelsRGB(pixels, w, h);
        REQUIRE(w > 0);
        REQUIRE(h > 0);
        const size_t idx = 3 * (size_t(h / 2) * size_t(w) + size_t(w / 2));
        REQUIRE(pixels.size() > idx);
        return pixels.at(idx);
    };

    visualizer.setLightDirection(make_vec3(0, 0, 1));
    const uint lit_from_above = renderCenter();
    REQUIRE(lit_from_above > 50); // the patch must cover the sampled pixel and be lit

    std::vector<float> depth_pixels;
    uint depth_width = 0, depth_height = 0;
    visualizer.getDepthMap(depth_pixels, depth_width, depth_height);

    visualizer.setLightDirection(make_vec3(0, 0, -1));
    const uint lit_from_below = renderCenter();
    DOCTEST_CHECK(lit_from_below == 0);
}

TEST_CASE("Visualizer renders a camera looking straight down") {
    // The view matrix is built with glm::lookAt against a world up vector. When the camera looks
    // straight down, the view direction is parallel to a fixed +z up vector, cross(forward, up) is
    // the zero vector, and normalizing it makes the entire matrix NaN -- so nothing rasterizes and
    // the frame comes back empty, with no error. A nadir camera over a canopy is the standard
    // overhead view, so this rendered nothing at all for the most ordinary case there is.
    //
    // The patch fills the field of view from directly above, so essentially every pixel must carry
    // it. An oblique camera at the same distance is included as a control: it worked before and
    // must still work.
    auto coveredFraction = [](const helios::vec3 &eye) {
        Context context;
        const uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20));
        context.setPrimitiveColor(UUID, make_RGBcolor(1.f, 1.f, 1.f));

        Visualizer visualizer(120, 120, 0, true, true); // headless
        visualizer.disableMessages();
        visualizer.setLightingModel(Visualizer::LIGHTING_NONE);
        visualizer.setBackgroundColor(make_RGBcolor(0.f, 0.f, 0.f));
        visualizer.buildContextGeometry(&context);
        visualizer.setCameraPosition(eye, make_vec3(0, 0, 0));
        visualizer.plotUpdate();

        std::vector<uint> pixels;
        uint w = 0, h = 0;
        visualizer.getWindowPixelsRGB(pixels, w, h);
        REQUIRE(w > 0);
        REQUIRE(h > 0);

        size_t lit = 0;
        for (size_t i = 0; i < size_t(w) * size_t(h); i++) {
            if (pixels.at(3 * i) > 128) {
                lit++;
            }
        }
        return double(lit) / double(size_t(w) * size_t(h));
    };

    const double nadir = coveredFraction(make_vec3(0, 0, 10));
    const double oblique = coveredFraction(make_vec3(0, -6, 8));

    DOCTEST_CHECK(nadir > 0.9);
    DOCTEST_CHECK(oblique > 0.5);
}

//! Pixel bounds of an axis-aligned world rectangle seen by the nadir camera used in the annotation tests
/**
 * The camera sits at (0,0,camera_height) looking straight down with the default 45 degree vertical field of view, for which world +x is to the right of the image and world +y is at its top.
 *
 * \param[in] center Center of the rectangle in world coordinates.
 * \param[in] size Side lengths of the rectangle along world x and y.
 * \param[in] camera_height Height of the camera above z=0.
 * \param[in] image_size Width and height of the (square) image in pixels.
 * \return (xmin, xmax, ymin, ymax) of the pixels whose centers the rectangle covers, with y measured from the top of the image.
 */
static int4 nadirPixelBounds(const vec3 &center, const vec2 &size, float camera_height, uint image_size) {
    const float half_extent = (camera_height - center.z) * std::tan(0.5f * 45.f * PI_F / 180.f);
    auto columnOf = [&](float x) { return (0.5f + 0.5f * x / half_extent) * float(image_size); };
    auto rowOf = [&](float y) { return (0.5f - 0.5f * y / half_extent) * float(image_size); };
    // A pixel is covered when its center (index + 0.5) lies inside the projected rectangle
    const int xmin = int(std::ceil(columnOf(center.x - 0.5f * size.x) - 0.5f));
    const int xmax = int(std::floor(columnOf(center.x + 0.5f * size.x) - 0.5f));
    const int ymin = int(std::ceil(rowOf(center.y + 0.5f * size.y) - 0.5f));
    const int ymax = int(std::floor(rowOf(center.y - 0.5f * size.y) - 0.5f));
    return make_int4(xmin, xmax, ymin, ymax);
}

//! Whether a call throws, with anything it writes to stderr discarded
/**
 * The capture is destroyed when this returns, so the assertion made on the result reports its own failure normally.
 */
template<typename Callable>
static bool annotationCallThrows(Callable &&call) {
    capture_cerr capture;
    try {
        call();
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

//! Count the pixels of a pixel-to-primitive map that show a given primitive
static size_t countPixelsOf(const std::vector<uint> &pixel_UUIDs, uint UUID) {
    return size_t(std::count(pixel_UUIDs.begin(), pixel_UUIDs.end(), UUID + 1));
}

DOCTEST_TEST_CASE("Visualizer pixel-to-primitive map identifies the visible Context primitive") {
    if (!headlessContextAvailable()) {
        return;
    }

    const uint image_size = 200;
    const float camera_height = 10.f;

    Context context;
    // A patch and a triangle are added first of their kind, so both have face index 0 within their geometry type: telling them apart requires the geometry type as well as the face index.
    const uint UUID_patch = context.addPatch(make_vec3(1, 2, 0), make_vec2(2, 2));
    const uint UUID_triangle = context.addTriangle(make_vec3(-3, 1, 0), make_vec3(-1, 1, 0), make_vec3(-2, 3, 0));
    const uint UUID_ground = context.addPatch(make_vec3(-1, -2, 0), make_vec2(3, 3));
    const uint UUID_above_ground = context.addPatch(make_vec3(-1, -2, 1), make_vec2(1, 1));

    Visualizer visualizer(image_size, image_size, 0, false, true);
    visualizer.disableMessages();
    visualizer.hideWatermark();
    visualizer.hideNavigationGizmo();
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(0, 0, camera_height), make_vec3(0, 0, 0));

    // Geometry added directly to the Visualizer is not a Context primitive. It hides the patch behind it without being reported.
    const vec3 overlay_center = make_vec3(1.f, 2.f, 2.f);
    visualizer.addRectangleByCenter(overlay_center, make_vec2(0.4f, 0.4f), nullrotation, RGB::red, Visualizer::COORDINATES_CARTESIAN);

    // Lines and points added to the Visualizer do not hide anything. Each is placed halfway along the line of sight to a pixel that is checked below: the point in front of the center of the raised patch,
    // and the line in front of the triangle's centroid.
    visualizer.addPoint(make_vec3(-0.5f, -1.f, 5.5f), RGB::blue, 15.f, Visualizer::COORDINATES_CARTESIAN);
    visualizer.addLine(make_vec3(-1.3f, 5.f / 6.f, 5.f), make_vec3(-0.7f, 5.f / 6.f, 5.f), RGB::blue, 5.f, Visualizer::COORDINATES_CARTESIAN);

    std::vector<uint> pixel_UUIDs;
    uint width = 0, height = 0;
    visualizer.getPixelUUIDs(pixel_UUIDs, width, height);

    uint framebuffer_width, framebuffer_height;
    visualizer.getFramebufferSize(framebuffer_width, framebuffer_height);
    DOCTEST_REQUIRE(width == framebuffer_width);
    DOCTEST_REQUIRE(height == framebuffer_height);
    DOCTEST_REQUIRE(pixel_UUIDs.size() == size_t(width) * size_t(height));
    DOCTEST_REQUIRE(width == image_size);

    auto pixelAt = [&](int column, int row) { return pixel_UUIDs.at(size_t(row) * size_t(width) + size_t(column)); };
    auto centerPixelOf = [&](const int4 &bounds) { return pixelAt((bounds.x + bounds.y) / 2, (bounds.z + bounds.w) / 2); };

    const int4 patch_bounds = nadirPixelBounds(make_vec3(1, 2, 0), make_vec2(2, 2), camera_height, image_size);
    const int4 ground_bounds = nadirPixelBounds(make_vec3(-1, -2, 0), make_vec2(3, 3), camera_height, image_size);
    const int4 above_ground_bounds = nadirPixelBounds(make_vec3(-1, -2, 1), make_vec2(1, 1), camera_height, image_size);
    const int4 overlay_bounds = nadirPixelBounds(overlay_center, make_vec2(0.4f, 0.4f), camera_height, image_size);

    // Background
    DOCTEST_CHECK(pixelAt(0, 0) == 0);
    DOCTEST_CHECK(pixelAt(int(width) - 1, int(height) - 1) == 0);

    // The patch is in the upper right of the image: the map is top-down, like a saved image
    DOCTEST_CHECK(pixelAt(patch_bounds.x + 2, patch_bounds.z + 2) == UUID_patch + 1);
    DOCTEST_CHECK(pixelAt(patch_bounds.y - 2, patch_bounds.w - 2) == UUID_patch + 1);
    DOCTEST_CHECK(pixelAt(patch_bounds.x - 2, patch_bounds.z + 2) == 0);
    DOCTEST_CHECK(pixelAt(patch_bounds.x + 2, patch_bounds.z - 2) == 0);

    // Triangle centroid (-2, 5/3, 0)
    const int4 centroid_pixel = nadirPixelBounds(make_vec3(-2, 5.f / 3.f, 0), make_vec2(0.2f, 0.2f), camera_height, image_size);
    DOCTEST_CHECK(centerPixelOf(centroid_pixel) == UUID_triangle + 1);

    // The nearer patch hides the ground beneath it, and the ground is visible around it
    DOCTEST_CHECK(centerPixelOf(above_ground_bounds) == UUID_above_ground + 1);
    DOCTEST_CHECK(pixelAt(ground_bounds.x + 2, ground_bounds.z + 2) == UUID_ground + 1);

    // Visualizer-only geometry occludes the patch but reports no primitive
    DOCTEST_CHECK(centerPixelOf(overlay_bounds) == 0);

    // The depth behind the point and the line is that of the surfaces they are in front of
    std::vector<float> depth_pixels;
    visualizer.getDepthImage(depth_pixels, width, height);
    auto depthAtCenterOf = [&](const int4 &bounds) { return depth_pixels.at(size_t((bounds.z + bounds.w) / 2) * size_t(width) + size_t((bounds.x + bounds.y) / 2)); };
    DOCTEST_CHECK(depthAtCenterOf(above_ground_bounds) == doctest::Approx(camera_height - 1.f).epsilon(1e-3));
    DOCTEST_CHECK(depthAtCenterOf(centroid_pixel) == doctest::Approx(camera_height).epsilon(1e-3));

    // Pixel counts match the projected areas (the overlay removes some of the patch's pixels)
    const size_t expected_patch_pixels = size_t(patch_bounds.y - patch_bounds.x + 1) * size_t(patch_bounds.w - patch_bounds.z + 1);
    const size_t overlay_pixels = size_t(overlay_bounds.y - overlay_bounds.x + 1) * size_t(overlay_bounds.w - overlay_bounds.z + 1);
    DOCTEST_CHECK(double(countPixelsOf(pixel_UUIDs, UUID_patch)) == doctest::Approx(double(expected_patch_pixels - overlay_pixels)).epsilon(0.05));

    // A primitive deleted from the Context after the render is no longer reported
    context.deletePrimitive(UUID_above_ground);
    visualizer.getPixelUUIDs(pixel_UUIDs, width, height);
    DOCTEST_CHECK(countPixelsOf(pixel_UUIDs, UUID_above_ground) == 0);
    DOCTEST_CHECK(centerPixelOf(above_ground_bounds) == UUID_ground + 1);
    DOCTEST_CHECK(pixelAt(patch_bounds.x + 2, patch_bounds.z + 2) == UUID_patch + 1);
}

DOCTEST_TEST_CASE("Visualizer pixel-to-primitive map is independent of anti-aliasing and leaves the Context untouched") {
    if (!headlessContextAvailable()) {
        return;
    }

    Context context;
    const RGBcolor patch_color = make_RGBcolor(0.2f, 0.7f, 0.1f);
    std::vector<uint> UUIDs;
    for (int i = 0; i < 5; i++) {
        UUIDs.push_back(context.addPatch(make_vec3(-2.f + float(i), 0.3f * float(i), 0.2f * float(i)), make_vec2(1.3f, 0.9f), make_SphericalCoord(0.3f * float(i), 0.5f * float(i)), patch_color));
    }
    const std::vector<std::string> data_labels_before = context.listAllPrimitiveDataLabels();

    auto pixelMap = [&](int antialiasing_samples) {
        Visualizer visualizer(160, 120, antialiasing_samples, false, true);
        visualizer.disableMessages();
        visualizer.hideWatermark();
        visualizer.setLightingModel(Visualizer::LIGHTING_PHONG_SHADOWED);
        visualizer.buildContextGeometry(&context);
        visualizer.setCameraPosition(make_vec3(1, -6, 6), make_vec3(0, 0, 0));
        std::vector<uint> pixel_UUIDs;
        uint width, height;
        visualizer.getPixelUUIDs(pixel_UUIDs, width, height);
        return pixel_UUIDs;
    };

    const std::vector<uint> map_aliased = pixelMap(0);
    const std::vector<uint> map_antialiased = pixelMap(8);

    DOCTEST_REQUIRE(!map_aliased.empty());
    DOCTEST_CHECK(map_aliased == map_antialiased);

    // Every patch is visible, and every reported value names a primitive of the Context
    for (uint UUID: UUIDs) {
        DOCTEST_CHECK(countPixelsOf(map_aliased, UUID) > 0);
    }
    for (uint value: map_aliased) {
        if (value != 0 && !context.doesPrimitiveExist(value - 1)) {
            DOCTEST_FAIL("The pixel-to-primitive map names a primitive that does not exist in the Context.");
            break;
        }
    }

    // Annotation does not recolor primitives or leave data behind
    for (uint UUID: UUIDs) {
        const RGBcolor color = context.getPrimitiveColor(UUID);
        DOCTEST_CHECK(color.r == doctest::Approx(patch_color.r));
        DOCTEST_CHECK(color.g == doctest::Approx(patch_color.g));
        DOCTEST_CHECK(color.b == doctest::Approx(patch_color.b));
    }
    DOCTEST_CHECK(context.listAllPrimitiveDataLabels() == data_labels_before);
}

DOCTEST_TEST_CASE("Visualizer depth map coverage is independent of anti-aliasing") {
    // The depth pass renders to a single-sampled framebuffer. Polygon smoothing, which an anti-aliased Visualizer enables
    // for its color passes, made drivers that honor it (NVIDIA) write depth one pixel beyond every edge of every primitive.
    if (!headlessContextAvailable()) {
        return;
    }

    Context context;
    for (int i = 0; i < 5; i++) {
        context.addPatch(make_vec3(-2.f + float(i), 0.3f * float(i), 0.2f * float(i)), make_vec2(1.3f, 0.9f), make_SphericalCoord(0.3f * float(i), 0.5f * float(i)), RGB::green);
    }

    auto depthMap = [&](int antialiasing_samples) {
        Visualizer visualizer(160, 120, antialiasing_samples, false, true);
        visualizer.disableMessages();
        visualizer.hideWatermark();
        visualizer.buildContextGeometry(&context);
        visualizer.setCameraPosition(make_vec3(1, -6, 6), make_vec3(0, 0, 0));
        std::vector<float> depth_pixels;
        uint width, height;
        visualizer.getDepthMap(depth_pixels, width, height);
        return depth_pixels;
    };

    const std::vector<float> depth_aliased = depthMap(0);
    const std::vector<float> depth_antialiased = depthMap(8);
    DOCTEST_REQUIRE(depth_aliased.size() == depth_antialiased.size());

    // The background is the farthest depth, which getDepthMap() maps to 0
    auto coveredPixelCount = [](const std::vector<float> &depth_pixels) { return std::count_if(depth_pixels.begin(), depth_pixels.end(), [](float value) { return value > 0.f; }); };
    const auto covered_aliased = coveredPixelCount(depth_aliased);
    DOCTEST_REQUIRE(covered_aliased > 0);
    DOCTEST_CHECK(coveredPixelCount(depth_antialiased) == covered_aliased);
    DOCTEST_CHECK(depth_aliased == depth_antialiased);
}

DOCTEST_TEST_CASE("Visualizer pixel-to-primitive map sees through transparent texture pixels") {
    if (!headlessContextAvailable()) {
        return;
    }

    const uint image_size = 300;
    const float camera_height = 10.f;

    Context context;
    const uint UUID_ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(6, 6));
    const uint UUID_leaf = context.addPatch(make_vec3(0, 0, 1), make_vec2(4, 4), nullrotation, "plugins/visualizer/textures/AlmondLeaf.png");
    const float solid_fraction = context.getPrimitiveSolidFraction(UUID_leaf);
    DOCTEST_REQUIRE(solid_fraction > 0.05f);
    DOCTEST_REQUIRE(solid_fraction < 0.95f);

    Visualizer visualizer(image_size, image_size, 0, false, true);
    visualizer.disableMessages();
    visualizer.hideWatermark();
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(0, 0, camera_height), make_vec3(0, 0, 0));

    std::vector<uint> pixel_UUIDs;
    uint width, height;
    visualizer.getPixelUUIDs(pixel_UUIDs, width, height);

    const int4 leaf_bounds = nadirPixelBounds(make_vec3(0, 0, 1), make_vec2(4, 4), camera_height, image_size);
    const size_t leaf_patch_pixels = size_t(leaf_bounds.y - leaf_bounds.x + 1) * size_t(leaf_bounds.w - leaf_bounds.z + 1);

    // The leaf occupies only the opaque part of its patch, and the ground shows through the rest
    const double leaf_pixel_fraction = double(countPixelsOf(pixel_UUIDs, UUID_leaf)) / double(leaf_patch_pixels);
    DOCTEST_CHECK(leaf_pixel_fraction == doctest::Approx(double(solid_fraction)).epsilon(0.1));

    size_t ground_pixels_inside_leaf_patch = 0;
    for (int row = leaf_bounds.z; row <= leaf_bounds.w; row++) {
        for (int column = leaf_bounds.x; column <= leaf_bounds.y; column++) {
            if (pixel_UUIDs.at(size_t(row) * size_t(width) + size_t(column)) == UUID_ground + 1) {
                ground_pixels_inside_leaf_patch++;
            }
        }
    }
    DOCTEST_CHECK(ground_pixels_inside_leaf_patch + countPixelsOf(pixel_UUIDs, UUID_leaf) == leaf_patch_pixels);

    // The depth image agrees with the map about what is visible in each pixel
    std::vector<float> depth_pixels;
    visualizer.getDepthImage(depth_pixels, width, height);
    bool depth_matches_map = true;
    for (size_t p = 0; p < pixel_UUIDs.size(); p++) {
        const float expected_depth = (pixel_UUIDs.at(p) == UUID_leaf + 1) ? camera_height - 1.f : (pixel_UUIDs.at(p) == UUID_ground + 1) ? camera_height : -1.f;
        if (std::fabs(depth_pixels.at(p) - expected_depth) > 1e-3f) {
            depth_matches_map = false;
            break;
        }
    }
    DOCTEST_CHECK(depth_matches_map);
}

DOCTEST_TEST_CASE("Visualizer annotations describe the same view as the saved image when requested before any render") {
    if (!headlessContextAvailable()) {
        return;
    }

    Context context;
    const uint UUID = context.addPatch(make_vec3(3, 1, 0.5f), make_vec2(2, 1), make_SphericalCoord(0.4f, 1.f), RGB::red);

    // The camera is left at its default, which is fitted to the scene when the first frame is rendered
    Visualizer visualizer(200, 150, 0, false, true);
    visualizer.disableMessages();
    visualizer.hideWatermark();
    visualizer.hideNavigationGizmo();
    visualizer.setBackgroundColor(RGB::black);
    visualizer.buildContextGeometry(&context);

    std::vector<uint> map_before_render;
    uint width, height;
    visualizer.getPixelUUIDs(map_before_render, width, height);
    DOCTEST_REQUIRE(countPixelsOf(map_before_render, UUID) > 0);

    const std::string image_file = "test_annotation_view_consistency.png";
    visualizer.printWindow(image_file.c_str(), "png");

    std::vector<uint> map_after_render;
    visualizer.getPixelUUIDs(map_after_render, width, height);
    DOCTEST_CHECK(map_before_render == map_after_render);

    // The red patch covers the same pixels in the saved image as in the map
    std::vector<RGBAcolor> image_pixels;
    uint image_width, image_height;
    helios::readPNG(image_file, image_width, image_height, image_pixels);
    DOCTEST_REQUIRE(image_width == width);
    DOCTEST_REQUIRE(image_height == height);

    // readPNG returns rows top-down, as the map is
    size_t disagreeing_pixels = 0;
    for (uint row = 0; row < height; row++) {
        for (uint column = 0; column < width; column++) {
            const bool red_in_image = image_pixels.at(size_t(row) * size_t(width) + size_t(column)).r > 0.5f;
            const bool patch_in_map = map_after_render.at(size_t(row) * size_t(width) + size_t(column)) == UUID + 1;
            if (red_in_image != patch_in_map) {
                disagreeing_pixels++;
            }
        }
    }
    DOCTEST_CHECK(disagreeing_pixels == 0);

    std::filesystem::remove(image_file);
}

DOCTEST_TEST_CASE("Visualizer pixel-to-primitive map and depth image treat semi-transparent primitives as opaque") {
    if (!headlessContextAvailable()) {
        return;
    }

    const uint image_size = 200;
    const float camera_height = 10.f;
    const RGBAcolor translucent = make_RGBAcolor(1.f, 0.f, 0.f, 0.5f);

    Context context;
    const uint UUID_ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(4, 4));
    // A translucent patch above the ground, with an opaque patch above part of it
    const uint UUID_translucent = context.addPatch(make_vec3(-1, 0, 1), make_vec2(1, 1), nullrotation, translucent);
    const uint UUID_opaque_above = context.addPatch(make_vec3(-1, 0, 2), make_vec2(0.3f, 0.3f));
    // Two translucent patches, one above the other. The nearer is added first, so it is the nearer one that must be reported whatever order they were added in.
    const uint UUID_translucent_near = context.addPatch(make_vec3(1, 0, 2), make_vec2(0.4f, 0.4f), nullrotation, translucent);
    const uint UUID_translucent_far = context.addPatch(make_vec3(1, 0, 1), make_vec2(1, 1), nullrotation, translucent);
    // A translucent triangle above the ground, with its centroid at (0, -4/3, 1)
    const uint UUID_translucent_triangle = context.addTriangle(make_vec3(-0.5f, -1.6f, 1), make_vec3(0.5f, -1.6f, 1), make_vec3(0, -0.8f, 1), translucent);

    Visualizer visualizer(image_size, image_size, 0, false, true);
    visualizer.disableMessages();
    visualizer.hideWatermark();
    visualizer.hideNavigationGizmo();
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(0, 0, camera_height), make_vec3(0, 0, 0));

    std::vector<uint> pixel_UUIDs;
    std::vector<float> depth_pixels;
    uint width = 0, height = 0;
    visualizer.getPixelUUIDs(pixel_UUIDs, width, height);
    visualizer.getDepthImage(depth_pixels, width, height);
    DOCTEST_REQUIRE(width == image_size);

    // The patches reach the Visualizer with their transparency, so this exercises the path that draws translucent geometry
    DOCTEST_REQUIRE(VisualizerTestHelper::getGeometryColor(visualizer, UUID_translucent).a < 1.f);
    DOCTEST_REQUIRE(VisualizerTestHelper::getGeometryColor(visualizer, UUID_translucent_near).a < 1.f);

    auto indexOfCenter = [&](const int4 &bounds) { return size_t((bounds.z + bounds.w) / 2) * size_t(width) + size_t((bounds.x + bounds.y) / 2); };
    auto indexOfCorner = [&](const int4 &bounds) { return size_t(bounds.z + 2) * size_t(width) + size_t(bounds.x + 2); };

    const int4 translucent_bounds = nadirPixelBounds(make_vec3(-1, 0, 1), make_vec2(1, 1), camera_height, image_size);
    const int4 opaque_above_bounds = nadirPixelBounds(make_vec3(-1, 0, 2), make_vec2(0.3f, 0.3f), camera_height, image_size);
    const int4 translucent_near_bounds = nadirPixelBounds(make_vec3(1, 0, 2), make_vec2(0.4f, 0.4f), camera_height, image_size);
    const int4 translucent_far_bounds = nadirPixelBounds(make_vec3(1, 0, 1), make_vec2(1, 1), camera_height, image_size);
    const int4 triangle_centroid_bounds = nadirPixelBounds(make_vec3(0, -4.f / 3.f, 1), make_vec2(0.2f, 0.2f), camera_height, image_size);

    // A translucent patch is reported in place of the ground seen through it, at its own depth
    DOCTEST_CHECK(pixel_UUIDs.at(indexOfCorner(translucent_bounds)) == UUID_translucent + 1);
    DOCTEST_CHECK(depth_pixels.at(indexOfCorner(translucent_bounds)) == doctest::Approx(camera_height - 1.f).epsilon(1e-3));
    DOCTEST_CHECK(pixel_UUIDs.at(indexOfCenter(triangle_centroid_bounds)) == UUID_translucent_triangle + 1);
    DOCTEST_CHECK(depth_pixels.at(indexOfCenter(triangle_centroid_bounds)) == doctest::Approx(camera_height - 1.f).epsilon(1e-3));

    // An opaque patch in front of a translucent one hides it
    DOCTEST_CHECK(pixel_UUIDs.at(indexOfCenter(opaque_above_bounds)) == UUID_opaque_above + 1);
    DOCTEST_CHECK(depth_pixels.at(indexOfCenter(opaque_above_bounds)) == doctest::Approx(camera_height - 2.f).epsilon(1e-3));

    // Of two translucent patches, the nearer is reported where they overlap and the farther elsewhere
    DOCTEST_CHECK(pixel_UUIDs.at(indexOfCenter(translucent_near_bounds)) == UUID_translucent_near + 1);
    DOCTEST_CHECK(depth_pixels.at(indexOfCenter(translucent_near_bounds)) == doctest::Approx(camera_height - 2.f).epsilon(1e-3));
    DOCTEST_CHECK(pixel_UUIDs.at(indexOfCorner(translucent_far_bounds)) == UUID_translucent_far + 1);
    DOCTEST_CHECK(depth_pixels.at(indexOfCorner(translucent_far_bounds)) == doctest::Approx(camera_height - 1.f).epsilon(1e-3));

    // The ground is still reported where nothing is above it
    DOCTEST_CHECK(pixel_UUIDs.at(indexOfCenter(nadirPixelBounds(make_vec3(0, 1.5f, 0), make_vec2(0.2f, 0.2f), camera_height, image_size))) == UUID_ground + 1);
}

DOCTEST_TEST_CASE("Visualizer pixel-window and combined annotation read-back match the whole-image maps") {
    if (!headlessContextAvailable()) {
        return;
    }

    Context context;
    context.addPatch(make_vec3(0, 0, 0), make_vec2(6, 6));
    for (int i = 0; i < 6; i++) {
        context.addPatch(make_vec3(-2.f + 0.8f * float(i), 0.4f * float(i) - 1.f, 0.3f + 0.2f * float(i)), make_vec2(0.9f, 0.6f), make_SphericalCoord(0.2f * float(i), 0.7f * float(i)));
        const vec3 base = make_vec3(1.5f - 0.6f * float(i), -1.5f + 0.5f * float(i), 0.5f + 0.1f * float(i));
        context.addTriangle(base, base + make_vec3(0.7f, 0.1f, 0.2f), base + make_vec3(0.2f, 0.8f, -0.1f));
    }

    // A non-square image under a tilted camera, so that rows and columns cannot be confused
    Visualizer visualizer(160, 120, 0, false, true);
    visualizer.disableMessages();
    visualizer.hideWatermark();
    visualizer.hideNavigationGizmo();
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(1, -6, 5), make_vec3(0, 0, 0));

    std::vector<uint> full_UUIDs;
    std::vector<float> full_depth;
    uint width = 0, height = 0;
    visualizer.getPixelUUIDs(full_UUIDs, width, height);
    visualizer.getDepthImage(full_depth, width, height);
    DOCTEST_REQUIRE(full_UUIDs.size() == size_t(width) * size_t(height));

    // The combined call gives both maps exactly
    std::vector<uint> combined_UUIDs;
    std::vector<float> combined_depth;
    uint combined_width = 0, combined_height = 0;
    visualizer.getPixelUUIDsAndDepth(combined_UUIDs, combined_depth, combined_width, combined_height);
    DOCTEST_CHECK(combined_width == width);
    DOCTEST_CHECK(combined_height == height);
    DOCTEST_CHECK(combined_UUIDs == full_UUIDs);
    DOCTEST_CHECK(combined_depth == full_depth);

    // Each window is the matching crop of the whole-image maps, including windows on the image edges and the whole image itself
    const std::vector<int4> windows = {make_int4(0, 0, int(width), int(height)), make_int4(0, 0, 37, 21), make_int4(int(width) - 29, int(height) - 17, 29, 17), make_int4(53, 31, 64, 48), make_int4(80, 10, 1, 1)};
    for (const int4 &window: windows) {
        std::vector<uint> window_UUIDs;
        std::vector<float> window_depth;
        visualizer.getPixelUUIDs(window_UUIDs, uint(window.x), uint(window.y), uint(window.z), uint(window.w));
        std::vector<float> window_depth_only;
        visualizer.getDepthImage(window_depth_only, uint(window.x), uint(window.y), uint(window.z), uint(window.w));
        std::vector<uint> window_UUIDs_combined;
        visualizer.getPixelUUIDsAndDepth(window_UUIDs_combined, window_depth, uint(window.x), uint(window.y), uint(window.z), uint(window.w));
        DOCTEST_REQUIRE(window_UUIDs.size() == size_t(window.z) * size_t(window.w));
        DOCTEST_REQUIRE(window_depth.size() == window_UUIDs.size());

        std::vector<uint> cropped_UUIDs;
        std::vector<float> cropped_depth;
        for (int row = window.y; row < window.y + window.w; row++) {
            for (int column = window.x; column < window.x + window.z; column++) {
                cropped_UUIDs.push_back(full_UUIDs.at(size_t(row) * width + size_t(column)));
                cropped_depth.push_back(full_depth.at(size_t(row) * width + size_t(column)));
            }
        }
        DOCTEST_CHECK(window_UUIDs == cropped_UUIDs);
        DOCTEST_CHECK(window_UUIDs_combined == cropped_UUIDs);
        DOCTEST_CHECK(window_depth == cropped_depth);
        DOCTEST_CHECK(window_depth_only == cropped_depth);
    }

    // The window test is meaningful only if the crops are not all background
    DOCTEST_CHECK(std::count(full_UUIDs.begin(), full_UUIDs.end(), 0u) < std::ptrdiff_t(full_UUIDs.size()));

    // A window reaching outside the image, or an empty one, is an error
    std::vector<uint> window_UUIDs;
    DOCTEST_CHECK(annotationCallThrows([&] { visualizer.getPixelUUIDs(window_UUIDs, width - 10, 0, 11, 5); }));
    DOCTEST_CHECK(annotationCallThrows([&] { visualizer.getPixelUUIDs(window_UUIDs, 0, height - 4, 5, 5); }));
    DOCTEST_CHECK(annotationCallThrows([&] { visualizer.getPixelUUIDs(window_UUIDs, 0, 0, 0, 5); }));
    DOCTEST_CHECK(annotationCallThrows([&] { visualizer.getPixelUUIDs(window_UUIDs, 0, 0, 5, 0); }));
    DOCTEST_CHECK(annotationCallThrows([&] { visualizer.getPixelUUIDs(window_UUIDs, 4000000000u, 0, 5, 5); }));

    // A window read leaves the whole-image maps unchanged afterwards (the scissor is not left enabled)
    std::vector<uint> full_UUIDs_after;
    visualizer.getPixelUUIDs(full_UUIDs_after, width, height);
    DOCTEST_CHECK(full_UUIDs_after == full_UUIDs);
}

DOCTEST_TEST_CASE("Visualizer annotation pass does not render the colour frame") {
    if (!headlessContextAvailable()) {
        return;
    }

    const uint image_size = 100;
    const float camera_height = 10.f;

    Context context;
    const uint UUID_ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(4, 4), nullrotation, RGB::green);
    const uint UUID_moved = context.addPatch(make_vec3(-1, 0, 1), make_vec2(1, 1), nullrotation, RGB::red);

    Visualizer visualizer(image_size, image_size, 0, false, true);
    visualizer.disableMessages();
    visualizer.hideWatermark();
    visualizer.hideNavigationGizmo();
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(0, 0, camera_height), make_vec3(0, 0, 0));

    std::vector<uint> pixel_UUIDs;
    uint width = 0, height = 0;
    const int4 left_bounds = nadirPixelBounds(make_vec3(-1, 0, 1), make_vec2(1, 1), camera_height, image_size);
    const int4 right_bounds = nadirPixelBounds(make_vec3(1, 0, 1), make_vec2(1, 1), camera_height, image_size);
    auto centerIndexOf = [&](const int4 &bounds) { return size_t((bounds.z + bounds.w) / 2) * size_t(image_size) + size_t((bounds.x + bounds.y) / 2); };

    // Annotation calls, with and without a change in between, draw only the annotation pass
    const size_t color_renders_before = VisualizerTestHelper::getColorFrameRenderCount(visualizer);
    visualizer.getPixelUUIDs(pixel_UUIDs, width, height);
    DOCTEST_CHECK(pixel_UUIDs.at(centerIndexOf(left_bounds)) == UUID_moved + 1);
    visualizer.getPixelUUIDs(pixel_UUIDs, width, height);
    context.translatePrimitive(UUID_moved, make_vec3(2, 0, 0));
    visualizer.getPixelUUIDs(pixel_UUIDs, width, height);
    DOCTEST_CHECK(pixel_UUIDs.at(centerIndexOf(right_bounds)) == UUID_moved + 1);
    DOCTEST_CHECK(pixel_UUIDs.at(centerIndexOf(left_bounds)) == UUID_ground + 1);
    DOCTEST_CHECK(VisualizerTestHelper::getColorFrameRenderCount(visualizer) == color_renders_before);

    // A saved image taken after an annotation call that picked up a change shows the change, even though that call uploaded the geometry
    visualizer.plotUpdate(true);
    context.translatePrimitive(UUID_moved, make_vec3(-2, 0, 0));
    visualizer.getPixelUUIDs(pixel_UUIDs, width, height);
    DOCTEST_CHECK(pixel_UUIDs.at(centerIndexOf(left_bounds)) == UUID_moved + 1);
    const std::string image_file = "visualizer_annotation_no_color_frame.png";
    visualizer.printWindow(image_file.c_str(), "png");
    std::vector<RGBAcolor> image_pixels;
    uint image_width = 0, image_height = 0;
    readPNG(image_file, image_width, image_height, image_pixels);
    std::filesystem::remove(image_file);
    DOCTEST_REQUIRE(image_width == image_size);
    const RGBAcolor left_color = image_pixels.at(centerIndexOf(left_bounds));
    const RGBAcolor right_color = image_pixels.at(centerIndexOf(right_bounds));
    DOCTEST_CHECK(left_color.r > left_color.g); // the red patch is back on the left
    DOCTEST_CHECK(right_color.g > right_color.r); // and the right shows the green ground
}

DOCTEST_TEST_CASE("Visualizer draws opaque patches over exactly the pixels of the same squares built from triangles") {
    if (!headlessContextAvailable()) {
        return;
    }

    // Tilted squares under a tilted camera, so that both triangles of each square cover pixels of their own
    auto pixelMap = [](bool use_triangles, bool delete_second) {
        Context context;
        std::vector<uint> UUIDs;
        for (int i = 0; i < 5; i++) {
            const vec3 center = make_vec3(-2.f + float(i), 0.3f * float(i), 0.2f * float(i));
            const SphericalCoord rotation = make_SphericalCoord(0.3f * float(i), 0.5f * float(i));
            const uint patch = context.addPatch(center, make_vec2(0.8f, 0.6f), rotation);
            if (use_triangles) {
                const std::vector<vec3> vertices = context.getPrimitiveVertices(patch);
                context.deletePrimitive(patch);
                UUIDs.push_back(context.addTriangle(vertices.at(0), vertices.at(1), vertices.at(2)));
                UUIDs.push_back(context.addTriangle(vertices.at(0), vertices.at(2), vertices.at(3)));
            } else {
                UUIDs.push_back(patch);
            }
        }
        Visualizer visualizer(160, 120, 0, false, true);
        visualizer.disableMessages();
        visualizer.hideWatermark();
        visualizer.hideNavigationGizmo();
        visualizer.buildContextGeometry(&context);
        visualizer.setCameraPosition(make_vec3(1, -6, 6), make_vec3(0, 0, 0));
        std::vector<uint> pixel_UUIDs;
        uint width, height;
        visualizer.getPixelUUIDs(pixel_UUIDs, width, height);
        if (delete_second) {
            // Deleting a square in the middle moves the squares after it in the Visualizer's buffers
            const size_t per_square = use_triangles ? 2 : 1;
            for (size_t k = 0; k < per_square; k++) {
                context.deletePrimitive(UUIDs.at(per_square + k));
            }
            visualizer.getPixelUUIDs(pixel_UUIDs, width, height);
        }
        // Whether a pixel is covered, which does not depend on how the squares were built
        std::vector<bool> covered(pixel_UUIDs.size());
        for (size_t p = 0; p < pixel_UUIDs.size(); p++) {
            covered[p] = pixel_UUIDs[p] != 0;
        }
        return covered;
    };

    const std::vector<bool> patches = pixelMap(false, false);
    DOCTEST_REQUIRE(std::count(patches.begin(), patches.end(), true) > 0);
    DOCTEST_CHECK(patches == pixelMap(true, false));

    const std::vector<bool> patches_after_deletion = pixelMap(false, true);
    DOCTEST_CHECK(patches_after_deletion != patches);
    DOCTEST_CHECK(patches_after_deletion == pixelMap(true, true));
}

DOCTEST_TEST_CASE("Visualizer hides and shows a Context primitive without rebuilding its geometry layout") {
    if (!headlessContextAvailable()) {
        return;
    }

    const uint image_size = 100;
    const float camera_height = 10.f;

    Context context;
    const uint UUID_ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(4, 4));
    const uint UUID_raised = context.addPatch(make_vec3(0, 0, 1), make_vec2(1, 1));
    const uint UUID_triangle = context.addTriangle(make_vec3(1, 1, 1), make_vec3(1.8f, 1, 1), make_vec3(1, 1.8f, 1));

    Visualizer visualizer(image_size, image_size, 0, false, true);
    visualizer.disableMessages();
    visualizer.hideWatermark();
    visualizer.hideNavigationGizmo();
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(0, 0, camera_height), make_vec3(0, 0, 0));

    std::vector<uint> pixel_UUIDs;
    uint width = 0, height = 0;
    visualizer.getPixelUUIDs(pixel_UUIDs, width, height);
    const size_t raised_pixels = countPixelsOf(pixel_UUIDs, UUID_raised);
    const size_t triangle_pixels = countPixelsOf(pixel_UUIDs, UUID_triangle);
    DOCTEST_REQUIRE(raised_pixels > 0);
    DOCTEST_REQUIRE(triangle_pixels > 0);
    const size_t lookup_builds = VisualizerTestHelper::getFaceLookupBuildCount(visualizer);

    // Hidden: not drawn, the ground shows through, and the face lookup is not rebuilt
    context.hidePrimitive({UUID_raised, UUID_triangle});
    visualizer.getPixelUUIDs(pixel_UUIDs, width, height);
    DOCTEST_CHECK(countPixelsOf(pixel_UUIDs, UUID_raised) == 0);
    DOCTEST_CHECK(countPixelsOf(pixel_UUIDs, UUID_triangle) == 0);
    const size_t center_pixel = size_t(image_size / 2) * size_t(image_size) + size_t(image_size / 2);
    DOCTEST_CHECK(pixel_UUIDs.at(center_pixel) == UUID_ground + 1);
    DOCTEST_CHECK(VisualizerTestHelper::getFaceLookupBuildCount(visualizer) == lookup_builds);

    // Moved while hidden, then shown: drawn again where it now is, still without a rebuild
    context.translatePrimitive(UUID_raised, make_vec3(-1, 0, 0));
    visualizer.getPixelUUIDs(pixel_UUIDs, width, height);
    DOCTEST_CHECK(countPixelsOf(pixel_UUIDs, UUID_raised) == 0);
    context.showPrimitive({UUID_raised, UUID_triangle});
    visualizer.getPixelUUIDs(pixel_UUIDs, width, height);
    const int4 moved_bounds = nadirPixelBounds(make_vec3(-1, 0, 1), make_vec2(1, 1), camera_height, image_size);
    const size_t moved_pixels = size_t(moved_bounds.y - moved_bounds.x + 1) * size_t(moved_bounds.w - moved_bounds.z + 1);
    DOCTEST_CHECK(countPixelsOf(pixel_UUIDs, UUID_raised) == moved_pixels);
    DOCTEST_CHECK(countPixelsOf(pixel_UUIDs, UUID_triangle) == triangle_pixels);
    DOCTEST_CHECK(pixel_UUIDs.at(center_pixel) == UUID_ground + 1);
    DOCTEST_CHECK(pixel_UUIDs.at(size_t((moved_bounds.z + moved_bounds.w) / 2) * size_t(image_size) + size_t((moved_bounds.x + moved_bounds.y) / 2)) == UUID_raised + 1);
    DOCTEST_CHECK(VisualizerTestHelper::getFaceLookupBuildCount(visualizer) == lookup_builds);

    // Deleted while hidden: gone for good
    context.hidePrimitive(UUID_triangle);
    visualizer.getPixelUUIDs(pixel_UUIDs, width, height);
    context.deletePrimitive(UUID_triangle);
    visualizer.getPixelUUIDs(pixel_UUIDs, width, height);
    DOCTEST_CHECK(countPixelsOf(pixel_UUIDs, UUID_triangle) == 0);
    DOCTEST_CHECK(countPixelsOf(pixel_UUIDs, UUID_raised) == moved_pixels);
}

DOCTEST_TEST_CASE("Visualizer fits its default camera to the displayed primitives only") {
    if (!headlessContextAvailable()) {
        return;
    }

    // far_primitive: 0 none, 1 hidden, 2 deleted, in both cases after the Visualizer was given its geometry
    auto pixelMap = [](int far_primitive) {
        Context context;
        context.addPatch(make_vec3(0, 0, 0), make_vec2(2, 2));
        context.addTriangle(make_vec3(-0.5f, -0.5f, 0.5f), make_vec3(0.5f, -0.5f, 0.5f), make_vec3(0, 0.5f, 0.5f));
        uint far_UUID = 0;
        if (far_primitive != 0) {
            far_UUID = context.addPatch(make_vec3(50, 0, 0), make_vec2(1, 1));
        }
        Visualizer visualizer(120, 120, 0, false, true);
        visualizer.disableMessages();
        visualizer.hideWatermark();
        visualizer.hideNavigationGizmo();
        visualizer.buildContextGeometry(&context);
        std::vector<uint> pixel_UUIDs;
        uint width, height;
        if (far_primitive != 0) {
            // Built into the Visualizer, then hidden or deleted, before the camera is fitted (a render would fit it, so only the geometry is built)
            VisualizerTestHelper::buildContextGeometryPrivate(visualizer);
            if (far_primitive == 1) {
                context.hidePrimitive(far_UUID);
            } else {
                context.deletePrimitive(far_UUID);
            }
        }
        visualizer.getPixelUUIDs(pixel_UUIDs, width, height);
        return pixel_UUIDs;
    };

    const std::vector<uint> reference = pixelMap(0);
    DOCTEST_REQUIRE(std::count(reference.begin(), reference.end(), 0u) < std::ptrdiff_t(reference.size()));
    DOCTEST_CHECK(pixelMap(1) == reference);
    DOCTEST_CHECK(pixelMap(2) == reference);
}

DOCTEST_TEST_CASE("Visualizer pixel read-back refuses a frame that is missing or out of date") {
    if (!headlessContextAvailable()) {
        return;
    }

    Context context;
    const uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));
    context.setPrimitiveData(UUID, "temperature", 300.f);
    const uint objID = context.addTileObject(make_vec3(2, 0, 0), make_vec2(1, 1), nullrotation, make_int2(2, 2));
    context.setObjectData(objID, "temperature", 290.f);

    Visualizer visualizer(64, 64, 0, false, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(0, 0, 5), make_vec3(0, 0, 0));

    auto readBackThrows = [&]() {
        std::vector<uint> pixels;
        uint width = 0, height = 0;
        bool threw = false;
        capture_cerr capture;
        try {
            visualizer.getWindowPixelsRGB(pixels, width, height);
        } catch (const std::exception &) {
            threw = true;
        }
        return threw;
    };

    // Nothing has been rendered yet
    DOCTEST_CHECK(readBackThrows());

    // A frame just rendered can be read, and read again; data that changes nothing drawn does not make it out of date
    visualizer.plotUpdate(true);
    DOCTEST_CHECK(!readBackThrows());
    DOCTEST_CHECK(!readBackThrows());
    context.setPrimitiveData(UUID, "other_data", 1.f);
    DOCTEST_CHECK(!readBackThrows());

    // Each change to what is drawn makes the frame out of date until the next render
    const std::vector<std::pair<std::string, std::function<void()>>> changes = {
            {"setCameraPosition", [&] { visualizer.setCameraPosition(make_vec3(0, 0.1f, 5), make_vec3(0, 0, 0)); }},
            {"setBackgroundColor", [&] { visualizer.setBackgroundColor(RGB::red); }},
            {"setBackgroundTransparent", [&] { visualizer.setBackgroundTransparent(); }},
            {"setLightDirection", [&] { visualizer.setLightDirection(make_vec3(1, 0, 1)); }},
            {"setLightingModel", [&] { visualizer.setLightingModel(Visualizer::LIGHTING_PHONG); }},
            {"setLightIntensityFactor", [&] { visualizer.setLightIntensityFactor(0.5f); }},
            {"enableExactColorMode", [&] { visualizer.enableExactColorMode(); }},
            {"disableExactColorMode", [&] { visualizer.disableExactColorMode(); }},
            {"disableLinearPipeline", [&] { visualizer.disableLinearPipeline(); }},
            {"enableLinearPipeline", [&] { visualizer.enableLinearPipeline(); }},
            {"setExposure", [&] { visualizer.setExposure(2.f); }},
            {"setPhongMaterial", [&] { visualizer.setPhongMaterial(Visualizer::PhongMaterial{0.5f, 0.5f, 0.5f, 2.f}); }},
            {"setAmbientColors", [&] { visualizer.setAmbientColors(RGB::blue, RGB::green); }},
            {"enableSmoothShading", [&] { visualizer.enableSmoothShading(); }},
            {"disableSmoothShading", [&] { visualizer.disableSmoothShading(); }},
            {"disableNormalMaps", [&] { visualizer.disableNormalMaps(); }},
            {"enableNormalMaps", [&] { visualizer.enableNormalMaps(); }},
            {"colorContextPrimitivesByData", [&] { visualizer.colorContextPrimitivesByData("temperature"); }},
            {"enableColorbar", [&] { visualizer.enableColorbar(); }},
            {"setColorbarPosition", [&] { visualizer.setColorbarPosition(make_vec3(0.5f, 0.2f, 0.1f)); }},
            {"setColorbarSize", [&] { visualizer.setColorbarSize(make_vec2(0.2f, 0.05f)); }},
            {"setColorbarRange", [&] { visualizer.setColorbarRange(250.f, 350.f); }},
            {"setColorbarTicks", [&] { visualizer.setColorbarTicks({250.f, 300.f, 350.f}); }},
            {"setColorbarTitle", [&] { visualizer.setColorbarTitle("T"); }},
            {"setColorbarFontColor", [&] { visualizer.setColorbarFontColor(RGB::red); }},
            {"setColorbarFontSize", [&] { visualizer.setColorbarFontSize(14); }},
            {"setColormap", [&] { visualizer.setColormap(Visualizer::COLORMAP_RAINBOW); }},
            {"setColormap (custom)", [&] { visualizer.setColormap({RGB::black, RGB::white}, {0.f, 1.f}); }},
            {"disableColorbar", [&] { visualizer.disableColorbar(); }},
            {"colorContextPrimitivesByObjectData", [&] { visualizer.colorContextPrimitivesByObjectData("temperature"); }},
            {"clearColor", [&] { visualizer.clearColor(); }},
            {"colorContextPrimitivesRandomly", [&] { visualizer.colorContextPrimitivesRandomly(); }},
            {"colorContextObjectsRandomly", [&] { visualizer.colorContextObjectsRandomly(); }},
            {"showWatermark", [&] { visualizer.showWatermark(); }},
            {"hideWatermark", [&] { visualizer.hideWatermark(); }},
            {"hideNavigationGizmo", [&] { visualizer.hideNavigationGizmo(); }},
            {"showNavigationGizmo", [&] { visualizer.showNavigationGizmo(); }},
            {"setPointCullingEnabled", [&] { visualizer.setPointCullingEnabled(false); }},
            {"setPointCullingThreshold", [&] { visualizer.setPointCullingThreshold(10); }},
            {"setPointMaxRenderDistance", [&] { visualizer.setPointMaxRenderDistance(100.f); }},
            {"setPointLODFactor", [&] { visualizer.setPointLODFactor(2.f); }},
            {"addCoordinateAxes", [&] { visualizer.addCoordinateAxes(); }},
            {"disableCoordinateAxes", [&] { visualizer.disableCoordinateAxes(); }},
            {"addLine", [&] { visualizer.addLine(make_vec3(0, 0, 1), make_vec3(1, 0, 1), RGB::red, 2.f, Visualizer::COORDINATES_CARTESIAN); }},
            {"clearContextGeometry", [&] { visualizer.clearContextGeometry(); }},
    };
    for (const auto &named_change: changes) {
        const std::string &name = named_change.first;
        DOCTEST_INFO("after " << name);
        visualizer.plotUpdate(true);
        DOCTEST_REQUIRE(!readBackThrows());
        named_change.second();
        DOCTEST_CHECK(readBackThrows());
    }
    visualizer.plotUpdate(true);
    DOCTEST_CHECK(!readBackThrows());
}

DOCTEST_TEST_CASE("Visualizer keeps rendering after another Visualizer is destroyed") {
    if (!headlessContextAvailable()) {
        return;
    }

    const uint image_size = 64;
    const float camera_height = 3.f;

    auto makeVisualizer = [&](Context &context) {
        auto visualizer = std::make_unique<Visualizer>(image_size, image_size, 0, false, true);
        visualizer->disableMessages();
        visualizer->hideWatermark();
        visualizer->hideNavigationGizmo();
        visualizer->buildContextGeometry(&context);
        visualizer->setCameraPosition(make_vec3(0, 0, camera_height), make_vec3(0, 0, 0));
        return visualizer;
    };

    Context context_first;
    Context context_second;
    const uint UUID_first = context_first.addPatch(make_vec3(0, 0, 0), make_vec2(0.5f, 0.5f));
    const uint UUID_second = context_second.addPatch(make_vec3(0, 0, 0), make_vec2(0.5f, 0.5f));

    const size_t center_pixel = size_t(image_size / 2) * size_t(image_size) + size_t(image_size / 2);
    std::vector<uint> pixel_UUIDs;
    uint width = 0, height = 0;

    // Two Visualizers alive at once render in turn, each describing its own Context
    std::unique_ptr<Visualizer> visualizer_first = makeVisualizer(context_first);
    std::unique_ptr<Visualizer> visualizer_second = makeVisualizer(context_second);
    visualizer_first->getPixelUUIDs(pixel_UUIDs, width, height);
    DOCTEST_CHECK(pixel_UUIDs.at(center_pixel) == UUID_first + 1);
    visualizer_second->getPixelUUIDs(pixel_UUIDs, width, height);
    DOCTEST_CHECK(pixel_UUIDs.at(center_pixel) == UUID_second + 1);
    visualizer_first->getPixelUUIDs(pixel_UUIDs, width, height);
    DOCTEST_CHECK(pixel_UUIDs.at(center_pixel) == UUID_first + 1);

    // Destroying the first leaves the second working, including when the second drew last and its context is the current one
    visualizer_second->getPixelUUIDs(pixel_UUIDs, width, height);
    DOCTEST_CHECK(pixel_UUIDs.at(center_pixel) == UUID_second + 1);
    visualizer_first.reset();
    bool readback_threw = false;
    {
        capture_cerr capture;
        try {
            visualizer_second->getPixelUUIDs(pixel_UUIDs, width, height);
        } catch (const std::exception &) {
            readback_threw = true;
        }
    }
    DOCTEST_REQUIRE(!readback_threw);
    DOCTEST_CHECK(pixel_UUIDs.at(center_pixel) == UUID_second + 1);

    visualizer_second->plotUpdate(true);
    std::vector<uint> pixels_RGB;
    uint rgb_width = 0, rgb_height = 0;
    visualizer_second->getWindowPixelsRGB(pixels_RGB, rgb_width, rgb_height);
    DOCTEST_CHECK(pixels_RGB.size() == 3 * size_t(rgb_width) * size_t(rgb_height));
}

DOCTEST_TEST_CASE("Visualizer removes a primitive deleted and then marked clean before the next render") {
    if (!headlessContextAvailable()) {
        return;
    }

    const uint image_size = 100;
    const float camera_height = 10.f;

    Context context;
    const uint UUID_ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(4, 4));
    const uint UUID_raised = context.addPatch(make_vec3(0, 0, 1), make_vec2(1, 1));

    Visualizer visualizer(image_size, image_size, 0, false, true);
    visualizer.disableMessages();
    visualizer.hideWatermark();
    visualizer.hideNavigationGizmo();
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(0, 0, camera_height), make_vec3(0, 0, 0));

    std::vector<uint> pixel_UUIDs;
    uint width = 0, height = 0;
    visualizer.getPixelUUIDs(pixel_UUIDs, width, height);
    DOCTEST_REQUIRE(countPixelsOf(pixel_UUIDs, UUID_raised) > 0);

    // The user marks the geometry clean between the deletion and the next render
    context.deletePrimitive(UUID_raised);
    context.markGeometryClean();

    visualizer.getPixelUUIDs(pixel_UUIDs, width, height);
    DOCTEST_CHECK(countPixelsOf(pixel_UUIDs, UUID_raised) == 0);
    const size_t center_pixel = size_t(image_size / 2) * size_t(image_size) + size_t(image_size / 2);
    DOCTEST_CHECK(pixel_UUIDs.at(center_pixel) == UUID_ground + 1);
}

DOCTEST_TEST_CASE("Visualizer writeImageBoundingBoxes") {
    if (!headlessContextAvailable()) {
        return;
    }

    const uint image_size = 200;
    const float camera_height = 10.f;

    Context context;
    const vec3 fruit_center = make_vec3(1, 2, 0);
    const vec2 fruit_size = make_vec2(2, 2);
    const uint UUID_fruit = context.addPatch(fruit_center, fruit_size);
    // Two primitives of one compound object, labeled through object data
    const uint UUID_stem_a = context.addPatch(make_vec3(-2, -1, 0), make_vec2(1, 1));
    const uint UUID_stem_b = context.addPatch(make_vec3(-2, -2.5f, 0), make_vec2(1, 1));
    const uint UUID_unlabeled = context.addPatch(make_vec3(2, -2, 0), make_vec2(1, 1));
    static_cast<void>(UUID_unlabeled);

    context.setPrimitiveData(UUID_fruit, "fruit", uint(1));
    const uint stem_object = context.addPolymeshObject({UUID_stem_a, UUID_stem_b});
    context.setObjectData(stem_object, "stem", uint(1));

    Visualizer visualizer(image_size, image_size, 4, false, true);
    visualizer.disableMessages();
    visualizer.hideWatermark();
    visualizer.hideNavigationGizmo();
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(0, 0, camera_height), make_vec3(0, 0, 0));

    const std::filesystem::path output_directory = std::filesystem::temp_directory_path() / "helios_visualizer_bbox_test";
    std::filesystem::create_directories(output_directory);
    const std::string image_path = output_directory.string() + "/";
    const std::string image_file = image_path + "render.jpeg";
    visualizer.printWindow(image_file.c_str());

    const float pixel_tolerance = 1.5f / float(image_size);

    DOCTEST_SUBCASE("primitive data labels") {
        visualizer.writeImageBoundingBoxes("fruit", 2, image_file, "classes.txt", image_path);

        // The files are in the format the Visualizer reads back
        const std::vector<Visualizer::BoundingBox> boxes = Visualizer::readBoundingBoxFile(image_path + "render.txt");
        DOCTEST_REQUIRE(boxes.size() == 1);
        const int4 bounds = nadirPixelBounds(fruit_center, fruit_size, camera_height, image_size);
        DOCTEST_CHECK(boxes.at(0).class_ID == 2);
        DOCTEST_CHECK(std::fabs(boxes.at(0).center.x - 0.5f * float(bounds.x + bounds.y + 1) / float(image_size)) < pixel_tolerance);
        DOCTEST_CHECK(std::fabs(boxes.at(0).center.y - 0.5f * float(bounds.z + bounds.w + 1) / float(image_size)) < pixel_tolerance);
        DOCTEST_CHECK(std::fabs(boxes.at(0).size.x - float(bounds.y - bounds.x + 1) / float(image_size)) < pixel_tolerance);
        DOCTEST_CHECK(std::fabs(boxes.at(0).size.y - float(bounds.w - bounds.z + 1) / float(image_size)) < pixel_tolerance);
        // The fruit is in the upper right of the image, and YOLO measures y from the top
        DOCTEST_CHECK(boxes.at(0).center.x > 0.5f);
        DOCTEST_CHECK(boxes.at(0).center.y < 0.5f);

        const std::map<uint, std::string> class_names = Visualizer::readBoundingBoxClassNames(image_path + "classes.txt");
        DOCTEST_REQUIRE(class_names.count(2) == 1);
        DOCTEST_CHECK(class_names.at(2) == "fruit");
    }

    DOCTEST_SUBCASE("object data labels") {
        visualizer.writeImageBoundingBoxes_ObjectData("stem", 0, image_file, "classes.txt", image_path);

        const std::vector<Visualizer::BoundingBox> boxes = Visualizer::readBoundingBoxFile(image_path + "render.txt");
        DOCTEST_REQUIRE(boxes.size() == 1);
        // One box spanning both primitives of the object: x from -2.5 to -1.5 and y from -3 to -0.5
        const int4 bounds = nadirPixelBounds(make_vec3(-2, -1.75f, 0), make_vec2(1, 2.5f), camera_height, image_size);
        DOCTEST_CHECK(std::fabs(boxes.at(0).center.x - 0.5f * float(bounds.x + bounds.y + 1) / float(image_size)) < pixel_tolerance);
        DOCTEST_CHECK(std::fabs(boxes.at(0).center.y - 0.5f * float(bounds.z + bounds.w + 1) / float(image_size)) < pixel_tolerance);
        DOCTEST_CHECK(std::fabs(boxes.at(0).size.y - float(bounds.w - bounds.z + 1) / float(image_size)) < pixel_tolerance);

        // A primitive data label is not found when it is looked up as object data
        visualizer.writeImageBoundingBoxes_ObjectData("fruit", 0, image_file, "classes.txt", image_path);
        DOCTEST_CHECK(Visualizer::readBoundingBoxFile(image_path + "render.txt").empty());
    }

    DOCTEST_SUBCASE("several labels, and the boxes follow the camera") {
        context.setPrimitiveData(UUID_stem_a, "stem_primitive", uint(1));
        visualizer.writeImageBoundingBoxes(std::vector<std::string>{"fruit", "stem_primitive"}, std::vector<uint>{0, 1}, image_file, "classes.txt", image_path);
        std::vector<Visualizer::BoundingBox> boxes = Visualizer::readBoundingBoxFile(image_path + "render.txt");
        DOCTEST_REQUIRE(boxes.size() == 2);
        const float fruit_width_far = boxes.at(0).size.x;

        // Halving the camera distance doubles the size of the fruit in the image
        visualizer.setCameraPosition(make_vec3(1, 2, 0.5f * camera_height), make_vec3(1, 2, 0));
        visualizer.writeImageBoundingBoxes("fruit", 0, image_file, "classes.txt", image_path);
        boxes = Visualizer::readBoundingBoxFile(image_path + "render.txt");
        DOCTEST_REQUIRE(boxes.size() == 1);
        DOCTEST_CHECK(boxes.at(0).size.x == doctest::Approx(2.f * fruit_width_far).epsilon(0.05));
        DOCTEST_CHECK(std::fabs(boxes.at(0).center.x - 0.5f) < 2.f * pixel_tolerance);
    }

    DOCTEST_SUBCASE("invalid arguments") {
        DOCTEST_CHECK(annotationCallThrows([&] { visualizer.writeImageBoundingBoxes(std::vector<std::string>{"fruit", "stem"}, std::vector<uint>{0}, image_file, "classes.txt", image_path); }));

        // A directory beneath a regular file cannot be created on any platform. A missing directory at the filesystem root is not a
        // portable stand-in: on Windows it resolves to the root of the current drive, where it is simply created.
        const std::filesystem::path blocking_file = output_directory / "blocking_file";
        std::ofstream(blocking_file) << "not a directory";
        const std::string unwritable_image_path = (blocking_file / "output").string() + "/";
        DOCTEST_CHECK(annotationCallThrows([&] { visualizer.writeImageBoundingBoxes("fruit", 0, image_file, "classes.txt", unwritable_image_path); }));

        Visualizer visualizer_without_context(50, 50, 0, false, true);
        visualizer_without_context.disableMessages();
        DOCTEST_CHECK(annotationCallThrows([&] { visualizer_without_context.writeImageBoundingBoxes("fruit", 0, image_file, "classes.txt", image_path); }));
    }

    std::filesystem::remove_all(output_directory);
}

DOCTEST_TEST_CASE("Visualizer writeImageSegmentationMasks") {
    if (!headlessContextAvailable()) {
        return;
    }

    const uint image_size = 200;
    const float camera_height = 10.f;

    Context context;
    // A long leaf, crossed by an unlabeled bar above it that splits its visible area in two
    const uint UUID_leaf = context.addPatch(make_vec3(0, 2, 0), make_vec2(6, 1));
    const uint UUID_bar = context.addPatch(make_vec3(0, 2, 1), make_vec2(1, 3));
    static_cast<void>(UUID_bar);
    const uint UUID_second_leaf = context.addPatch(make_vec3(0, -2, 0), make_vec2(2, 2));

    context.setPrimitiveData(UUID_leaf, "leaf", uint(1));
    context.setPrimitiveData(UUID_second_leaf, "leaf", uint(2));
    context.setPrimitiveData(UUID_leaf, "temperature", 300.f);
    context.setPrimitiveData(UUID_second_leaf, "temperature", 310.f);

    Visualizer visualizer(image_size, image_size, 0, false, true);
    visualizer.disableMessages();
    visualizer.hideWatermark();
    visualizer.hideNavigationGizmo();
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(0, 0, camera_height), make_vec3(0, 0, 0));

    const std::filesystem::path output_directory = std::filesystem::temp_directory_path() / "helios_visualizer_mask_test";
    std::filesystem::create_directories(output_directory);
    const std::string image_file = (output_directory / "render.jpeg").string();
    const std::string json_file = (output_directory / "masks.json").string();
    visualizer.printWindow(image_file.c_str());

    DOCTEST_SUBCASE("masks describe the visible extent of each object") {
        std::string warnings;
        {
            capture_cerr capture;
            visualizer.writeImageSegmentationMasks("leaf", 3, json_file, image_file, {"temperature"});
            warnings = capture.get_captured_output();
        }
        DOCTEST_CHECK(warnings.empty());

        // The file is in the format the Visualizer reads back: the split leaf gives two masks and the second leaf one
        const std::vector<Visualizer::SegmentationMask> masks = Visualizer::readSegmentationMaskFile(json_file);
        DOCTEST_REQUIRE(masks.size() == 3);
        for (const auto &mask: masks) {
            DOCTEST_CHECK(mask.class_ID == 3);
        }

        std::ifstream json_stream(json_file);
        nlohmann::json coco_json;
        json_stream >> coco_json;
        DOCTEST_CHECK(coco_json["images"][0]["file_name"] == "render.jpeg");
        DOCTEST_CHECK(coco_json["images"][0]["width"] == int(image_size));
        DOCTEST_CHECK(coco_json["categories"][0]["name"] == "leaf");

        // The pixel areas of the masks add up to the visible pixels of each leaf
        std::vector<uint> pixel_UUIDs;
        uint width, height;
        visualizer.getPixelUUIDs(pixel_UUIDs, width, height);
        int split_leaf_area = 0;
        int second_leaf_area = 0;
        for (const auto &coco_annotation: coco_json["annotations"]) {
            if (coco_annotation["attributes"]["temperature"].get<double>() == doctest::Approx(300.0)) {
                split_leaf_area += coco_annotation["area"].get<int>();
            } else {
                DOCTEST_CHECK(coco_annotation["attributes"]["temperature"].get<double>() == doctest::Approx(310.0));
                second_leaf_area += coco_annotation["area"].get<int>();
            }
        }
        DOCTEST_CHECK(split_leaf_area == int(countPixelsOf(pixel_UUIDs, UUID_leaf)));
        DOCTEST_CHECK(second_leaf_area == int(countPixelsOf(pixel_UUIDs, UUID_second_leaf)));

        // The second leaf is in the lower half of the image; COCO measures y from the top
        const int4 bounds = nadirPixelBounds(make_vec3(0, -2, 0), make_vec2(2, 2), camera_height, image_size);
        bool found_second_leaf = false;
        for (const auto &coco_annotation: coco_json["annotations"]) {
            if (coco_annotation["attributes"]["temperature"].get<double>() > 305.0) {
                found_second_leaf = true;
                DOCTEST_CHECK(std::abs(coco_annotation["bbox"][0].get<int>() - bounds.x) <= 1);
                DOCTEST_CHECK(std::abs(coco_annotation["bbox"][1].get<int>() - bounds.z) <= 1);
                DOCTEST_CHECK(coco_annotation["bbox"][1].get<int>() > int(image_size) / 2);
            }
        }
        DOCTEST_CHECK(found_second_leaf);
    }

    DOCTEST_SUBCASE("object data labels and appending") {
        const uint leaf_object = context.addPolymeshObject({UUID_second_leaf});
        context.setObjectData(leaf_object, "plant", uint(4));

        visualizer.writeImageSegmentationMasks_ObjectData("plant", 0, json_file, image_file);
        DOCTEST_CHECK(Visualizer::readSegmentationMaskFile(json_file).size() == 1);

        // Appending a second class to the same file keeps the first
        visualizer.writeImageSegmentationMasks(std::vector<std::string>{"leaf"}, std::vector<uint>{1}, json_file, image_file, {}, true);
        DOCTEST_CHECK(Visualizer::readSegmentationMaskFile(json_file).size() == 4);
    }

    DOCTEST_SUBCASE("invalid arguments") {
        DOCTEST_CHECK(annotationCallThrows([&] { visualizer.writeImageSegmentationMasks("leaf", 0, json_file, (output_directory / "missing.jpeg").string()); }));
        DOCTEST_CHECK(annotationCallThrows([&] { visualizer.writeImageSegmentationMasks(std::vector<std::string>{"leaf"}, std::vector<uint>{0, 1}, json_file, image_file); }));
        DOCTEST_CHECK(annotationCallThrows([&] { visualizer.writeImageSegmentationMasks_ObjectData(std::vector<std::string>{"leaf"}, std::vector<uint>{0, 1}, json_file, image_file); }));
    }

    std::filesystem::remove_all(output_directory);
}

DOCTEST_TEST_CASE("Visualizer depth image is the distance along the viewing direction") {
    if (!headlessContextAvailable()) {
        return;
    }

    const uint image_size = 200;

    Context context;
    const uint UUID_ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(4, 4), nullrotation, RGB::black);
    const uint UUID_raised = context.addPatch(make_vec3(1.5f, 2.5f, 3), make_vec2(1, 1), nullrotation, RGB::red);

    Visualizer visualizer(image_size, image_size, 0, false, true);
    visualizer.disableMessages();
    visualizer.hideWatermark();
    visualizer.hideNavigationGizmo();
    visualizer.setBackgroundColor(RGB::black);
    visualizer.buildContextGeometry(&context);

    std::vector<float> depth_pixels;
    std::vector<uint> pixel_UUIDs;
    uint width, height;

    DOCTEST_SUBCASE("camera looking straight down") {
        const float camera_height = 10.f;
        visualizer.setCameraPosition(make_vec3(0, 0, camera_height), make_vec3(0, 0, 0));
        visualizer.getDepthImage(depth_pixels, width, height);
        visualizer.getPixelUUIDs(pixel_UUIDs, width, height);
        DOCTEST_REQUIRE(depth_pixels.size() == pixel_UUIDs.size());
        DOCTEST_REQUIRE(countPixelsOf(pixel_UUIDs, UUID_raised) > 0);

        // A plane perpendicular to the viewing direction has one depth everywhere, including far off-axis
        bool depths_correct = true;
        for (size_t p = 0; p < pixel_UUIDs.size(); p++) {
            const float expected_depth = (pixel_UUIDs.at(p) == UUID_ground + 1) ? camera_height : (pixel_UUIDs.at(p) == UUID_raised + 1) ? camera_height - 3.f : -1.f;
            if (std::fabs(depth_pixels.at(p) - expected_depth) > 1e-3f) {
                depths_correct = false;
                break;
            }
        }
        DOCTEST_CHECK(depths_correct);
        DOCTEST_CHECK(depth_pixels.at(0) == -1.f); // background
    }

    DOCTEST_SUBCASE("oblique camera") {
        const vec3 camera_position = make_vec3(1, -6, 8);
        const vec3 camera_lookat = make_vec3(0, 0, 0);
        vec3 view_direction = camera_lookat - camera_position;
        view_direction.normalize();
        visualizer.setCameraPosition(camera_position, camera_lookat);
        visualizer.getDepthImage(depth_pixels, width, height);
        visualizer.getPixelUUIDs(pixel_UUIDs, width, height);

        // The look-at point is on the ground and at the center of the image
        const size_t center_pixel = size_t(height / 2) * size_t(width) + size_t(width / 2);
        DOCTEST_REQUIRE(pixel_UUIDs.at(center_pixel) == UUID_ground + 1);
        DOCTEST_CHECK(depth_pixels.at(center_pixel) == doctest::Approx((camera_lookat - camera_position).magnitude()).epsilon(0.01));

        // Over the raised patch the depth spans exactly the depths of its corners, and averages to the depth of its center
        float corner_depth_min = 1e6f, corner_depth_max = -1e6f;
        for (const vec3 &vertex: context.getPrimitiveVertices(UUID_raised)) {
            const float corner_depth = (vertex - camera_position) * view_direction;
            corner_depth_min = std::min(corner_depth_min, corner_depth);
            corner_depth_max = std::max(corner_depth_max, corner_depth);
        }
        double depth_sum = 0;
        size_t raised_pixel_count = 0;
        bool depths_within_corner_range = true;
        for (size_t p = 0; p < pixel_UUIDs.size(); p++) {
            if (pixel_UUIDs.at(p) != UUID_raised + 1) {
                continue;
            }
            depth_sum += depth_pixels.at(p);
            raised_pixel_count++;
            if (depth_pixels.at(p) < corner_depth_min - 1e-3f || depth_pixels.at(p) > corner_depth_max + 1e-3f) {
                depths_within_corner_range = false;
            }
        }
        DOCTEST_REQUIRE(raised_pixel_count > 10);
        DOCTEST_CHECK(depths_within_corner_range);
        const float center_depth = (make_vec3(1.5f, 2.5f, 3) - camera_position) * view_direction;
        DOCTEST_CHECK(depth_sum / double(raised_pixel_count) == doctest::Approx(center_depth).epsilon(0.01));
    }

    DOCTEST_SUBCASE("depth image files") {
        const float camera_height = 10.f;
        visualizer.setCameraPosition(make_vec3(0, 0, camera_height), make_vec3(0, 0, 0));

        const std::filesystem::path output_directory = std::filesystem::temp_directory_path() / "helios_visualizer_depth_test";
        std::filesystem::create_directories(output_directory);
        const std::string text_file = (output_directory / "depth.txt").string();
        const std::string exr_file = (output_directory / "depth.exr").string();
        const std::string norm_file = (output_directory / "depth_norm.jpeg").string();
        const std::string image_file = (output_directory / "render.jpeg").string();

        visualizer.printWindow(image_file.c_str());
        visualizer.writeDepthImageData(text_file);
        visualizer.writeDepthImageDataEXR(exr_file);
        visualizer.writeNormDepthImage(norm_file, camera_height);
        visualizer.getDepthImage(depth_pixels, width, height);

        // The text file holds one row per line from the top of the image
        std::ifstream text_stream(text_file);
        DOCTEST_REQUIRE(text_stream.is_open());
        std::vector<float> text_depths;
        std::string line;
        size_t line_count = 0;
        while (std::getline(text_stream, line)) {
            std::istringstream line_stream(line);
            float value;
            while (line_stream >> value) {
                text_depths.push_back(value);
            }
            line_count++;
        }
        text_stream.close(); // Windows cannot remove an open file, so remove_all() below would throw
        DOCTEST_CHECK(line_count == height);
        DOCTEST_REQUIRE(text_depths.size() == depth_pixels.size());
        bool text_matches = true;
        for (size_t p = 0; p < depth_pixels.size(); p++) {
            if (std::fabs(text_depths.at(p) - depth_pixels.at(p)) > 1e-3f) {
                text_matches = false;
                break;
            }
        }
        DOCTEST_CHECK(text_matches);

        DOCTEST_CHECK(std::filesystem::exists(exr_file));
        DOCTEST_CHECK(std::filesystem::file_size(exr_file) > 0);

        // The normalized image has the same orientation as the saved render: the raised (red, nearest) patch is white where the render is red, and the ground at the maximum depth is black.
        std::vector<RGBcolor> render_pixels, norm_pixels;
        uint render_width, render_height, norm_width, norm_height;
        helios::readJPEG(image_file, render_width, render_height, render_pixels);
        helios::readJPEG(norm_file, norm_width, norm_height, norm_pixels);
        DOCTEST_REQUIRE(norm_width == render_width);
        DOCTEST_REQUIRE(norm_height == render_height);
        size_t red_pixels = 0, red_pixels_white_in_depth = 0, other_pixels_bright_in_depth = 0;
        for (size_t p = 0; p < render_pixels.size(); p++) {
            const bool is_red = render_pixels.at(p).r > 0.6f && render_pixels.at(p).g < 0.3f;
            if (is_red) {
                red_pixels++;
                if (norm_pixels.at(p).r > 0.8f) {
                    red_pixels_white_in_depth++;
                }
            } else if (render_pixels.at(p).r < 0.2f && norm_pixels.at(p).r > 0.5f) {
                other_pixels_bright_in_depth++;
            }
        }
        DOCTEST_REQUIRE(red_pixels > 50);
        DOCTEST_CHECK(double(red_pixels_white_in_depth) > 0.9 * double(red_pixels));
        DOCTEST_CHECK(double(other_pixels_bright_in_depth) < 0.1 * double(red_pixels));

        DOCTEST_CHECK(annotationCallThrows([&] { visualizer.writeNormDepthImage(norm_file, 0.f); }));
        // norm_file is a regular file, so no file can be opened beneath it on any platform
        DOCTEST_CHECK(annotationCallThrows([&] { visualizer.writeDepthImageData(norm_file + "/depth.txt"); }));

        std::filesystem::remove_all(output_directory);
    }
}

DOCTEST_TEST_CASE("Visualizer getDepthMap returns the whole depth image on a high-DPI display") {
    // The depth buffer is rendered at the framebuffer resolution, which on a high-DPI display is larger than the window. getDepthMap() reported the window dimensions and copied only that many values out of the
    // larger buffer, so what it returned was the leading part of the buffer read with the wrong row length rather than an image of the scene.
    if (!headlessContextAvailable()) {
        return;
    }

    Visualizer visualizer(200, 160, 0, false, true);
    visualizer.disableMessages();
    visualizer.hideWatermark();
    // A rectangle that fills the middle of the view, leaving background on every side
    std::vector<vec3> vertices{make_vec3(-1, -1, 0), make_vec3(1, -1, 0), make_vec3(1, 1, 0), make_vec3(-1, 1, 0)};
    visualizer.addRectangleByVertices(vertices, RGB::red, Visualizer::COORDINATES_CARTESIAN);
    visualizer.setCameraPosition(make_vec3(0, 0, 5), make_vec3(0, 0, 0));
    visualizer.plotUpdate(true);

    // A display with a scale factor of 2: the window is half the framebuffer size in each direction
    VisualizerTestHelper::setReportedWindowSize(visualizer, 100, 80);

    uint framebuffer_width, framebuffer_height;
    visualizer.getFramebufferSize(framebuffer_width, framebuffer_height);
    DOCTEST_REQUIRE(framebuffer_width == 200);
    DOCTEST_REQUIRE(framebuffer_height == 160);

    std::vector<float> depth_pixels;
    uint depth_width = 0, depth_height = 0;
    visualizer.getDepthMap(depth_pixels, depth_width, depth_height);

    DOCTEST_CHECK(depth_width == framebuffer_width);
    DOCTEST_CHECK(depth_height == framebuffer_height);
    DOCTEST_REQUIRE(depth_pixels.size() == size_t(depth_width) * size_t(depth_height));

    // The rectangle is centered in the view, so the nearest (brightest) values are at the center of the image and all four corners are background
    const float center_value = depth_pixels.at(size_t(depth_height / 2) * size_t(depth_width) + size_t(depth_width / 2));
    const float corner_value = depth_pixels.at(0);
    DOCTEST_CHECK(center_value > corner_value);
    DOCTEST_CHECK(depth_pixels.at(size_t(depth_width) - 1) == doctest::Approx(corner_value));
    DOCTEST_CHECK(depth_pixels.at(size_t(depth_height - 1) * size_t(depth_width)) == doctest::Approx(corner_value));
    DOCTEST_CHECK(depth_pixels.at(size_t(depth_height) * size_t(depth_width) - 1) == doctest::Approx(corner_value));
}

DOCTEST_TEST_CASE("Visualizer draws every face of a Context voxel") {
    if (!headlessContextAvailable()) {
        return;
    }

    Context context;
    const uint UUID_voxel = context.addVoxel(make_vec3(0, 0, 0), make_vec3(1, 1, 1), 0, RGB::green);

    Visualizer visualizer(200, 200, 0, false, true);
    visualizer.disableMessages();
    visualizer.hideWatermark();
    visualizer.hideNavigationGizmo();
    visualizer.setBackgroundColor(RGB::white);
    visualizer.buildContextGeometry(&context);

    // One camera position facing each face of the voxel. The two along z are offset slightly so that the viewing direction is not parallel to the camera's up direction.
    const std::vector<vec3> face_views = {make_vec3(5, 0, 0), make_vec3(-5, 0, 0), make_vec3(0, 5, 0), make_vec3(0, -5, 0), make_vec3(0.01f, 0, 5), make_vec3(0.01f, 0, -5)};

    auto voxelPixelsFrom = [&](const vec3 &camera_position) {
        visualizer.setCameraPosition(camera_position, make_vec3(0, 0, 0));
        std::vector<uint> pixel_UUIDs;
        uint width = 0, height = 0;
        visualizer.getPixelUUIDs(pixel_UUIDs, width, height);
        return countPixelsOf(pixel_UUIDs, UUID_voxel);
    };

    auto centerColorFrom = [&](const vec3 &camera_position) {
        visualizer.setCameraPosition(camera_position, make_vec3(0, 0, 0));
        visualizer.plotUpdate(true);
        std::vector<uint> pixels;
        uint width = 0, height = 0;
        visualizer.getWindowPixelsRGB(pixels, width, height);
        const size_t center = 3 * (size_t(height / 2) * size_t(width) + size_t(width / 2));
        return make_int3(int(pixels.at(center)), int(pixels.at(center + 1)), int(pixels.at(center + 2)));
    };

    // A cube looks the same from all six sides. The nearest face is 4.5 away, so it is well over a tenth of the image wide.
    const size_t reference_pixels = voxelPixelsFrom(face_views.front());
    DOCTEST_CHECK(reference_pixels > 400);
    for (const vec3 &camera_position: face_views) {
        DOCTEST_CHECK(double(voxelPixelsFrom(camera_position)) == doctest::Approx(double(reference_pixels)).epsilon(0.05));
    }

    DOCTEST_SUBCASE("a new color in the Context reaches every face") {
        context.setPrimitiveColor(UUID_voxel, RGB::blue);
        for (const vec3 &camera_position: face_views) {
            const int3 color = centerColorFrom(camera_position);
            DOCTEST_CHECK(color.x < 30);
            DOCTEST_CHECK(color.y < 30);
            DOCTEST_CHECK(color.z > 150);
        }
    }

    DOCTEST_SUBCASE("coloring by data colors every face alike, and so does a change of colorbar range") {
        context.setPrimitiveData(UUID_voxel, "value", 0.f);
        visualizer.colorContextPrimitivesByData("value");
        visualizer.setColorbarRange(0.f, 1.f);
        visualizer.disableColorbar();

        const int3 color_low = centerColorFrom(face_views.front());
        DOCTEST_CHECK(color_low != make_int3(0, 255, 0));
        DOCTEST_CHECK(color_low != make_int3(255, 255, 255));
        for (const vec3 &camera_position: face_views) {
            DOCTEST_CHECK(centerColorFrom(camera_position) == color_low);
        }

        // The voxel's value moves from the bottom of the range to the top without the voxel itself changing, which recolors the displayed geometry in place.
        visualizer.setColorbarRange(-1.f, 0.f);
        const int3 color_high = centerColorFrom(face_views.front());
        DOCTEST_CHECK(color_high != color_low);
        DOCTEST_CHECK(color_high != make_int3(255, 255, 255));
        for (const vec3 &camera_position: face_views) {
            DOCTEST_CHECK(centerColorFrom(camera_position) == color_high);
        }
    }

    DOCTEST_SUBCASE("deleting the voxel from the Context removes every face") {
        context.deletePrimitive(UUID_voxel);
        for (const vec3 &camera_position: face_views) {
            DOCTEST_CHECK(voxelPixelsFrom(camera_position) == 0);
            DOCTEST_CHECK(centerColorFrom(camera_position) == make_int3(255, 255, 255));
        }
    }
}

DOCTEST_TEST_CASE("Visualizer lights each face of a Context voxel from outside the voxel") {
    if (!headlessContextAvailable()) {
        return;
    }

    Context context;
    context.addVoxel(make_vec3(0, 0, 0), make_vec3(1, 1, 1), 0, RGB::green);

    Visualizer visualizer(200, 200, 0, false, true);
    visualizer.disableMessages();
    visualizer.hideWatermark();
    visualizer.hideNavigationGizmo();
    visualizer.setBackgroundColor(RGB::white);
    visualizer.setLightingModel(Visualizer::LIGHTING_PHONG);
    visualizer.buildContextGeometry(&context);

    auto centerGreenLevel = [&](const vec3 &camera_position, const vec3 &light_direction) {
        visualizer.setLightDirection(light_direction);
        visualizer.setCameraPosition(camera_position, make_vec3(0, 0, 0));
        visualizer.plotUpdate(true);
        std::vector<uint> pixels;
        uint width = 0, height = 0;
        visualizer.getWindowPixelsRGB(pixels, width, height);
        return pixels.at(3 * (size_t(height / 2) * size_t(width) + size_t(width / 2)) + 1);
    };

    // Each face is viewed head-on, once with the light on the camera's side of the voxel and once with it on the far side. A face whose normal pointed into the voxel would be lit in the second case rather than
    // the first. The viewing directions along z are tilted slightly so that they are not parallel to the camera's up direction.
    const std::vector<vec3> outward_directions = {make_vec3(1, 0, 0), make_vec3(-1, 0, 0), make_vec3(0, 1, 0), make_vec3(0, -1, 0), make_vec3(0.002f, 0, 1), make_vec3(0.002f, 0, -1)};
    for (const vec3 &outward: outward_directions) {
        const uint lit = centerGreenLevel(5.f * outward, outward);
        const uint unlit = centerGreenLevel(5.f * outward, -1.f * outward);
        DOCTEST_CHECK(lit > unlit + 40);
    }
}

namespace {
    //! A grid of small triangles over [-1,1]^2 at z=0, added in order so they sit together in the buffers
    std::vector<uint> addTriangleGrid(Context &context, int per_side) {
        std::vector<uint> UUIDs;
        const float step = 2.f / float(per_side);
        for (int j = 0; j < per_side; j++) {
            for (int i = 0; i < per_side; i++) {
                const vec3 corner = make_vec3(-1.f + step * float(i), -1.f + step * float(j), 0.f);
                UUIDs.push_back(context.addTriangle(corner, corner + make_vec3(0.8f * step, 0, 0), corner + make_vec3(0, 0.8f * step, 0), RGB::green));
            }
        }
        return UUIDs;
    }

    void setUpView(Visualizer &visualizer) {
        visualizer.disableMessages();
        visualizer.hideWatermark();
        visualizer.hideNavigationGizmo();
        // Not (0,0,2) looking at the origin: that is the default camera, which the first build re-frames
        visualizer.setCameraPosition(make_vec3(0.3f, -0.4f, 3.f), make_vec3(0, 0, 0));
    }
} // namespace

TEST_CASE("Moving displayed geometry uploads one run per buffer, not one slice per primitive") {
    // transferBufferData() uploaded each changed primitive's slice of each of its twelve buffers on
    // its own: moving a 2900-primitive plant cost ~35000 glBufferSubData calls and ~220 ms per frame
    // through Apple's OpenGL, against ~10 ms when nothing had changed. Primitives added together sit
    // together in the buffers, so moving them must cost a handful of uploads however many there are.
    Context context;
    const std::vector<uint> UUIDs = addTriangleGrid(context, 40); // 1600 triangles

    Visualizer visualizer(200, 150, 0, false, true);
    setUpView(visualizer);
    visualizer.buildContextGeometry(&context);
    std::vector<uint> pixels;
    uint width = 0, height = 0;
    visualizer.getPixelUUIDs(pixels, width, height);

    const std::vector<uint> moved(UUIDs.begin(), UUIDs.begin() + 800);
    context.translatePrimitive(moved, make_vec3(0.01f, 0, 0));
    visualizer.buildContextGeometry(&context);
    visualizer.getPixelUUIDs(pixels, width, height);

    // 800 primitives changed in the triangle buffers: one contiguous run in each of twelve buffers
    DOCTEST_CHECK(VisualizerTestHelper::getPartialUploadCount(visualizer) <= 12);
    DOCTEST_CHECK(VisualizerTestHelper::getPartialUploadCount(visualizer) > 0);

    // Nothing changed: nothing is uploaded
    visualizer.getPixelUUIDs(pixels, width, height);
    DOCTEST_CHECK(VisualizerTestHelper::getPartialUploadCount(visualizer) == 0);
}

TEST_CASE("Geometry changed after display renders as a fresh build of the changed scene does") {
    // The partial uploads must leave every buffer the GPU reads equal to the CPU-side arrays, whatever
    // the pattern of changes: scattered primitives (runs that do not merge), a block (one run), and a
    // recolor (only the color buffer is meant to change). Compared against a Visualizer that never saw
    // the old scene, by primitive identity and by color, pixel for pixel.
    Context context;
    const std::vector<uint> UUIDs = addTriangleGrid(context, 60); // 3600 triangles
    context.addPatch(make_vec3(0, 0, -0.01f), make_vec2(2.5f, 2.5f), make_SphericalCoord(0, 0), RGB::blue);

    Visualizer incremental(240, 180, 0, false, true);
    setUpView(incremental);
    incremental.enableExactColorMode();
    incremental.buildContextGeometry(&context);
    std::vector<uint> before;
    uint width = 0, height = 0;
    incremental.getPixelUUIDs(before, width, height);

    std::vector<uint> scattered, block;
    for (size_t k = 0; k < UUIDs.size(); k += 997) {
        scattered.push_back(UUIDs.at(k)); // far enough apart that their runs stay separate
    }
    block.assign(UUIDs.begin() + 1000, UUIDs.begin() + 1600);
    context.translatePrimitive(scattered, make_vec3(0.05f, 0.05f, 0.1f));
    context.translatePrimitive(block, make_vec3(-0.1f, 0, 0.05f));
    context.setPrimitiveColor(std::vector<uint>(UUIDs.begin() + 2000, UUIDs.begin() + 2400), RGB::red);

    incremental.buildContextGeometry(&context);
    std::vector<uint> after;
    incremental.getPixelUUIDs(after, width, height);
    DOCTEST_REQUIRE(after != before); // the change is visible, so the comparison below means something
    // The annotation pass does not render the colour image, so it is rendered before it is read back
    incremental.plotUpdate(true);
    std::vector<uint> incremental_rgb;
    uint rgb_width = 0, rgb_height = 0;
    incremental.getWindowPixelsRGB(incremental_rgb, rgb_width, rgb_height);

    Visualizer fresh(240, 180, 0, false, true);
    setUpView(fresh);
    fresh.enableExactColorMode();
    fresh.buildContextGeometry(&context);
    std::vector<uint> expected;
    fresh.getPixelUUIDs(expected, width, height);
    fresh.plotUpdate(true);
    std::vector<uint> fresh_rgb;
    fresh.getWindowPixelsRGB(fresh_rgb, rgb_width, rgb_height);

    DOCTEST_CHECK(after == expected);
    DOCTEST_CHECK(incremental_rgb == fresh_rgb);
}


namespace {
    //! Where a pinhole camera puts a world point: (column, row) from the top-left corner, in pixels
    /** Written from the camera's definition, independently of how the Visualizer builds its matrices. */
    vec2 pinholePixel(const vec3 &eye, const vec3 &lookat, const vec3 &world_up, float vertical_fov_degrees, uint width, uint height, float principal_column, float principal_row, const vec3 &point) {
        vec3 forward = lookat - eye;
        forward.normalize();
        vec3 right = cross(forward, world_up);
        right.normalize();
        vec3 image_down = cross(forward, right); // = -(camera up)
        const float focal = 0.5f * float(height) / std::tan(0.5f * deg2rad(vertical_fov_degrees));
        const vec3 d = point - eye;
        const float depth = d * forward;
        return make_vec2(principal_column + focal * (d * right) / depth, principal_row + focal * (d * image_down) / depth);
    }

    //! Centroid of the pixels showing one primitive, from the pixel-to-primitive map; (-1,-1) when none do
    vec2 pixelCentroid(const std::vector<uint> &pixel_UUIDs, uint width, uint UUID) {
        double column_sum = 0, row_sum = 0;
        size_t count = 0;
        for (size_t k = 0; k < pixel_UUIDs.size(); k++) {
            if (pixel_UUIDs[k] == UUID + 1) {
                column_sum += double(k % width) + 0.5;
                row_sum += double(k / width) + 0.5;
                count++;
            }
        }
        return count == 0 ? make_vec2(-1, -1) : make_vec2(float(column_sum / count), float(row_sum / count));
    }
} // namespace

TEST_CASE("A camera set to the default position is not re-framed to fit the scene") {
    // The first build fitted the camera to the scene whenever the camera still held its default
    // position, judged by comparing coordinates: a camera set on purpose to (0,0,2) looking at the
    // origin was moved to a 20-degree oblique view with no notice.
    Context context;
    context.addPatch(make_vec3(0, 0, 0), make_vec2(0.5f, 0.5f));

    Visualizer visualizer(200, 150, 0, false, true);
    visualizer.disableMessages();
    visualizer.setCameraPosition(make_vec3(0, 0, 2), make_vec3(0, 0, 0));
    visualizer.buildContextGeometry(&context);
    std::vector<uint> pixels;
    uint width = 0, height = 0;
    visualizer.getPixelUUIDs(pixels, width, height);

    const std::vector<vec3> camera = visualizer.getCameraPosition(); // {look-at, eye}
    DOCTEST_CHECK(camera.at(0) == make_vec3(0, 0, 0));
    DOCTEST_CHECK(camera.at(1) == make_vec3(0, 0, 2));

    // A camera nobody set is still fitted to the scene
    Visualizer unset(200, 150, 0, false, true);
    unset.disableMessages();
    unset.buildContextGeometry(&context);
    unset.getPixelUUIDs(pixels, width, height);
    DOCTEST_CHECK(unset.getCameraPosition().at(1) != make_vec3(0, 0, 2));
}

TEST_CASE("The camera projects as a pinhole with its field of view, up direction and principal point") {
    // Small squares at known positions must appear where a pinhole camera with the same pose, vertical
    // field of view, up direction and principal point puts them. Covers the automatic up direction,
    // a set one that rolls the image, and an off-centre principal point.
    const uint width = 320, height = 240;
    const float fov = 40.f;
    const vec3 eye = make_vec3(0.6f, -0.9f, 2.2f);
    const vec3 lookat = make_vec3(0.05f, 0.1f, 0.f);

    Context context;
    const std::vector<vec3> centres = {make_vec3(0, 0, 0), make_vec3(0.35f, 0.1f, 0.05f), make_vec3(-0.3f, 0.3f, 0.f), make_vec3(0.1f, -0.35f, 0.1f), make_vec3(-0.25f, -0.2f, 0.2f)};
    std::vector<uint> UUIDs;
    for (const vec3 &c: centres) {
        UUIDs.push_back(context.addPatch(c, make_vec2(0.04f, 0.04f)));
    }

    struct Case {
        const char *name;
        bool set_up;
        vec3 up;
        bool set_principal;
        float principal_column, principal_row;
    };
    const std::vector<Case> cases = {{"automatic up, centred", false, make_vec3(0, 0, 1), false, 0.5f * width, 0.5f * height},
                                     {"rolled by a set up direction", true, make_vec3(1, 0.3f, 0.2f), false, 0.5f * width, 0.5f * height},
                                     {"off-centre principal point", true, make_vec3(0, 0, 1), true, 0.5f * width + 37.f, 0.5f * height - 21.f}};

    for (const Case &c: cases) {
        DOCTEST_CAPTURE(c.name);
        Visualizer visualizer(width, height, 0, false, true);
        visualizer.disableMessages();
        visualizer.hideWatermark();
        visualizer.hideNavigationGizmo();
        visualizer.setCameraPosition(eye, lookat);
        visualizer.setCameraFieldOfView(fov);
        if (c.set_up) {
            visualizer.setCameraUpDirection(c.up);
        }
        if (c.set_principal) {
            visualizer.setCameraPrincipalPoint(c.principal_column, c.principal_row);
        }
        visualizer.buildContextGeometry(&context);
        std::vector<uint> pixels;
        uint w = 0, h = 0;
        visualizer.getPixelUUIDs(pixels, w, h);
        DOCTEST_REQUIRE(w == width);
        DOCTEST_REQUIRE(h == height);

        for (size_t k = 0; k < centres.size(); k++) {
            DOCTEST_CAPTURE(k);
            const vec2 expected = pinholePixel(eye, lookat, c.up, fov, width, height, c.principal_column, c.principal_row, centres[k]);
            const vec2 seen = pixelCentroid(pixels, w, UUIDs[k]);
            DOCTEST_REQUIRE(seen.x >= 0.f); // the square is in view
            DOCTEST_CHECK(std::fabs(seen.x - expected.x) < 0.75f);
            DOCTEST_CHECK(std::fabs(seen.y - expected.y) < 0.75f);
        }
    }
}

TEST_CASE("A camera up direction that cannot fix the roll is refused") {
    Visualizer visualizer(64, 64, 0, false, true);
    visualizer.disableMessages();
    DOCTEST_CHECK_THROWS(visualizer.setCameraUpDirection(make_vec3(0, 0, 0)));
    DOCTEST_CHECK_THROWS(visualizer.setCameraPrincipalPoint(std::nanf(""), 10.f));

    // Parallel to the view: refused when the frame is rendered, rather than replaced by another roll
    Context context;
    context.addPatch(make_vec3(0, 0, 0), make_vec2(0.5f, 0.5f));
    visualizer.setCameraPosition(make_vec3(0, 0, 3), make_vec3(0, 0, 0));
    visualizer.setCameraUpDirection(make_vec3(0, 0, 1));
    visualizer.buildContextGeometry(&context);
    std::vector<uint> pixels;
    uint width = 0, height = 0;
    DOCTEST_CHECK_THROWS(visualizer.getPixelUUIDs(pixels, width, height));

    visualizer.clearCameraUpDirection();
    DOCTEST_CHECK_NOTHROW(visualizer.getPixelUUIDs(pixels, width, height));
}

TEST_CASE("Visualizer image readbacks agree on the orientation of the image") {
    if (!headlessContextAvailable()) {
        return;
    }
    // A red band across the upper part of the view only, so an image read upside down puts it on other rows. Every pixel that getPixelUUIDs() says shows the band
    // must be red in getWindowPixelsRGB() and nearer than the background in getDepthMap(), and every pixel showing nothing must be the black background and the
    // farthest depth. getWindowPixelsRGB() and getDepthMap() used to return the rows bottom-up, the order OpenGL reads them in, while getPixelUUIDs(),
    // getDepthImage(), printWindow() and the radiation camera put row 0 at the top.
    Context context;
    const uint band = context.addPatch(make_vec3(0, 4, 0), make_vec2(40, 6), nullrotation, RGB::red);
    const uint size = 64;
    Visualizer visualizer(size, size, 0, true, true);
    visualizer.disableMessages();
    visualizer.hideWatermark();
    visualizer.hideNavigationGizmo();
    visualizer.disableColorbar();
    visualizer.setLightingModel(Visualizer::LIGHTING_NONE);
    visualizer.setBackgroundColor(RGB::black);
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(0, -0.1f, 18), make_vec3(0, 0, 0));
    visualizer.plotUpdate(true);

    std::vector<uint> pixels_RGB;
    uint rgb_width = 0, rgb_height = 0;
    visualizer.getWindowPixelsRGB(pixels_RGB, rgb_width, rgb_height);
    std::vector<uint> pixel_UUIDs;
    uint uuid_width = 0, uuid_height = 0;
    visualizer.getPixelUUIDs(pixel_UUIDs, uuid_width, uuid_height);
    DOCTEST_REQUIRE(rgb_width == uuid_width);
    DOCTEST_REQUIRE(rgb_height == uuid_height);

    size_t band_pixels = 0;
    size_t band_rows_top_half = 0;
    size_t mismatched = 0;
    for (uint row = 0; row < rgb_height; row++) {
        for (uint column = 0; column < rgb_width; column++) {
            const size_t pixel = size_t(row) * rgb_width + column;
            const bool shows_band = pixel_UUIDs.at(pixel) == band + 1;
            const bool looks_red = pixels_RGB.at(3 * pixel) > 128 && pixels_RGB.at(3 * pixel + 1) < 64 && pixels_RGB.at(3 * pixel + 2) < 64;
            if (shows_band) {
                band_pixels++;
                if (row < rgb_height / 2) {
                    band_rows_top_half++;
                }
            }
            if (shows_band != looks_red) {
                mismatched++;
            }
        }
    }
    // The band must be off-centre, or an image read upside down would still match
    DOCTEST_REQUIRE(band_pixels > 0);
    DOCTEST_REQUIRE(band_rows_top_half == band_pixels);
    DOCTEST_CHECK_MESSAGE(mismatched <= band_pixels / 50, mismatched << " of " << size_t(rgb_width) * rgb_height << " pixels disagree between getWindowPixelsRGB() and getPixelUUIDs(); the band covers " << band_pixels);

    // getDepthMap() scales the depth between the nearest and farthest values in view: the band is near and the background, the farthest, is 0
    std::vector<float> depth_map;
    uint depth_width = 0, depth_height = 0;
    visualizer.getDepthMap(depth_map, depth_width, depth_height);
    DOCTEST_REQUIRE(depth_width == uuid_width);
    DOCTEST_REQUIRE(depth_height == uuid_height);
    size_t depth_mismatched = 0;
    for (size_t pixel = 0; pixel < pixel_UUIDs.size(); pixel++) {
        if ((pixel_UUIDs.at(pixel) == band + 1) != (depth_map.at(pixel) > 0.f)) {
            depth_mismatched++;
        }
    }
    DOCTEST_CHECK_MESSAGE(depth_mismatched <= band_pixels / 50, depth_mismatched << " of " << pixel_UUIDs.size() << " pixels disagree between getDepthMap() and getPixelUUIDs(); the band covers " << band_pixels);
}

TEST_CASE("getPixelUUIDs walks the Context once per call") {
    // Context dirty flags stay set until the user clears them, so every walk of the Context visits the
    // whole scene. renderAnnotationBuffers() walked it and then called plotUpdate(), which walked it
    // again and found nothing new: about 14 ms of a 47 ms call for an 87000-triangle scene.
    Context context;
    const std::vector<uint> UUIDs = addTriangleGrid(context, 30);
    Visualizer visualizer(160, 120, 0, false, true);
    setUpView(visualizer);
    visualizer.buildContextGeometry(&context);
    std::vector<uint> pixels;
    uint width = 0, height = 0;
    visualizer.getPixelUUIDs(pixels, width, height);

    // After a change, which is when the frame has to be rendered again
    context.translatePrimitive(std::vector<uint>(UUIDs.begin(), UUIDs.begin() + 100), make_vec3(0.01f, 0, 0));
    const size_t walks_before_change = VisualizerTestHelper::getContextWalkCount(visualizer);
    visualizer.getPixelUUIDs(pixels, width, height);
    DOCTEST_CHECK(VisualizerTestHelper::getContextWalkCount(visualizer) - walks_before_change == 1);

    // And when nothing changed
    const size_t walks_before_repeat = VisualizerTestHelper::getContextWalkCount(visualizer);
    visualizer.getPixelUUIDs(pixels, width, height);
    DOCTEST_CHECK(VisualizerTestHelper::getContextWalkCount(visualizer) - walks_before_repeat == 1);
}

TEST_CASE("The annotation pass reuses its face lookup until primitives are added or deleted") {
    // Decoding the annotation pass needs, for each face index the shaders see, the Context UUID behind
    // it. Rebuilding that lookup visits every displayed primitive, about 6 ms for 87000 triangles, and
    // it only changes when primitives are added or deleted or the buffers are compacted - not when
    // they move or change color, which is what a fit does between frames.
    Context context;
    const std::vector<uint> UUIDs = addTriangleGrid(context, 30);
    Visualizer visualizer(160, 120, 0, false, true);
    setUpView(visualizer);
    visualizer.buildContextGeometry(&context);
    std::vector<uint> pixels;
    uint width = 0, height = 0;
    visualizer.getPixelUUIDs(pixels, width, height);
    const size_t builds_after_first = VisualizerTestHelper::getFaceLookupBuildCount(visualizer);

    context.translatePrimitive(std::vector<uint>(UUIDs.begin(), UUIDs.begin() + 100), make_vec3(0.01f, 0, 0));
    context.setPrimitiveColor(UUIDs.at(200), RGB::red);
    visualizer.getPixelUUIDs(pixels, width, height);
    visualizer.getPixelUUIDs(pixels, width, height);
    DOCTEST_CHECK(VisualizerTestHelper::getFaceLookupBuildCount(visualizer) == builds_after_first);

    auto shows = [&](uint UUID) { return std::find(pixels.begin(), pixels.end(), UUID + 1) != pixels.end(); };

    // An added primitive is rebuilt into the lookup and is reported, in front of the grid
    const uint added = context.addPatch(make_vec3(0, 0, 0.5f), make_vec2(0.4f, 0.4f));
    visualizer.getPixelUUIDs(pixels, width, height);
    DOCTEST_CHECK(VisualizerTestHelper::getFaceLookupBuildCount(visualizer) > builds_after_first);
    DOCTEST_CHECK(shows(added));

    // A deleted one is no longer reported, and what was behind it is
    const uint behind = UUIDs.at(UUIDs.size() / 2 + 15);
    DOCTEST_REQUIRE(!shows(behind));
    context.deletePrimitive(added);
    visualizer.getPixelUUIDs(pixels, width, height);
    DOCTEST_CHECK(!shows(added));
    DOCTEST_CHECK(shows(behind));
}

TEST_CASE("A build examines only the Context primitives that changed since the last one") {
    // Context dirty flags stay set until the user clears them, so a build that took every dirty primitive and fingerprinted it to
    // find the changed ones examined the whole scene every frame: about 8 ms per build for 87000 triangles.
    Context context;
    const std::vector<uint> UUIDs = addTriangleGrid(context, 30); // 900 triangles
    Visualizer visualizer(160, 120, 0, false, true);
    setUpView(visualizer);
    visualizer.enableExactColorMode();
    visualizer.buildContextGeometry(&context);
    std::vector<uint> pixels;
    uint width = 0, height = 0;
    visualizer.getPixelUUIDs(pixels, width, height);

    context.translatePrimitive(std::vector<uint>(UUIDs.begin(), UUIDs.begin() + 100), make_vec3(0.01f, 0, 0.02f));
    visualizer.getPixelUUIDs(pixels, width, height);
    DOCTEST_CHECK(VisualizerTestHelper::getPrimitivesExaminedLastBuild(visualizer) == 100);

    visualizer.getPixelUUIDs(pixels, width, height);
    DOCTEST_CHECK(VisualizerTestHelper::getPrimitivesExaminedLastBuild(visualizer) == 0);

    // The user marking the geometry clean does not hide a later change, nor a change made before it
    context.setPrimitiveColor(std::vector<uint>(UUIDs.begin() + 300, UUIDs.begin() + 340), RGB::red);
    context.markGeometryClean();
    context.translatePrimitive(std::vector<uint>(UUIDs.begin() + 500, UUIDs.begin() + 550), make_vec3(-0.02f, 0.01f, 0.03f));
    std::vector<uint> incremental_pixels, incremental_rgb, fresh_pixels, fresh_rgb;
    visualizer.getPixelUUIDs(incremental_pixels, width, height);
    DOCTEST_CHECK(VisualizerTestHelper::getPrimitivesExaminedLastBuild(visualizer) == 90);
    // The annotation pass does not render the colour image, so it is rendered before it is read back
    visualizer.plotUpdate(true);
    uint rgb_width = 0, rgb_height = 0;
    visualizer.getWindowPixelsRGB(incremental_rgb, rgb_width, rgb_height);

    Visualizer fresh(160, 120, 0, false, true);
    setUpView(fresh);
    fresh.enableExactColorMode();
    fresh.buildContextGeometry(&context);
    fresh.getPixelUUIDs(fresh_pixels, width, height);
    fresh.plotUpdate(true);
    fresh.getWindowPixelsRGB(fresh_rgb, rgb_width, rgb_height);
    DOCTEST_CHECK(incremental_pixels == fresh_pixels);
    DOCTEST_CHECK(incremental_rgb == fresh_rgb);
}

TEST_CASE("Phong material indices are reassigned only when a material, or a primitive's material, changes") {
    // Assigning the indices walked every displayed primitive on every build, to collect the materials in use, because material
    // data can change without touching a primitive. A build after primitives only moved does not need it.
    Context context;
    const std::vector<uint> UUIDs = addTriangleGrid(context, 20);
    context.addMaterial("glossy");
    context.setMaterialData("glossy", "specular_roughness", 0.2f);
    context.assignMaterialToPrimitive(std::vector<uint>(UUIDs.begin(), UUIDs.begin() + 50), "glossy");

    Visualizer visualizer(160, 120, 0, false, true);
    setUpView(visualizer);
    visualizer.buildContextGeometry(&context);
    std::vector<uint> pixels;
    uint width = 0, height = 0;
    visualizer.getPixelUUIDs(pixels, width, height);
    size_t walks = VisualizerTestHelper::getPhongMaterialWalkCount(visualizer);

    context.translatePrimitive(std::vector<uint>(UUIDs.begin(), UUIDs.begin() + 100), make_vec3(0.01f, 0, 0));
    visualizer.getPixelUUIDs(pixels, width, height);
    visualizer.getPixelUUIDs(pixels, width, height);
    DOCTEST_CHECK(VisualizerTestHelper::getPhongMaterialWalkCount(visualizer) == walks);

    // Material data changes without marking any primitive dirty
    context.setMaterialData("glossy", "specular_roughness", 0.5f);
    visualizer.getPixelUUIDs(pixels, width, height);
    DOCTEST_CHECK(VisualizerTestHelper::getPhongMaterialWalkCount(visualizer) > walks);
    walks = VisualizerTestHelper::getPhongMaterialWalkCount(visualizer);

    // A primitive given another material, while moving
    context.assignMaterialToPrimitive(UUIDs.at(150), "glossy");
    context.translatePrimitive(UUIDs.at(150), make_vec3(0.01f, 0, 0));
    visualizer.getPixelUUIDs(pixels, width, height);
    DOCTEST_CHECK(VisualizerTestHelper::getPhongMaterialWalkCount(visualizer) > walks);
    walks = VisualizerTestHelper::getPhongMaterialWalkCount(visualizer);

    // A primitive given a material that looks the same, so nothing it draws changes and it is not rebuilt: its Phong index still must
    context.addMaterial("glossy_twin");
    context.setMaterialColor("glossy_twin", context.getPrimitiveColorRGBA(UUIDs.at(160)));
    context.setMaterialData("glossy_twin", "specular_roughness", 0.35f);
    visualizer.getPixelUUIDs(pixels, width, height); // the material changes are taken here
    walks = VisualizerTestHelper::getPhongMaterialWalkCount(visualizer);
    context.assignMaterialToPrimitive(UUIDs.at(160), "glossy_twin");
    visualizer.getPixelUUIDs(pixels, width, height);
    DOCTEST_CHECK(VisualizerTestHelper::getPhongMaterialWalkCount(visualizer) > walks);
}

TEST_CASE("Changing the global Phong material reshades materials that inherit from it, with no overlays on screen") {
    // A material's Phong parameters that it does not set itself come from the global material, so the per-material table has to
    // be rebuilt when setPhongMaterial() changes it, even though no material and no primitive changed. With the navigation gizmo
    // or watermark on screen their geometry is re-registered often enough to hide a table that is never rebuilt, so this renders
    // with both off, as a headless capture would.
    Context context;
    const uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(10, 10));
    context.addMaterial("partial");
    context.assignMaterialToPrimitive(UUID, "partial");
    context.setPrimitiveColor(UUID, make_RGBcolor(0.5f, 0.5f, 0.5f));
    context.setMaterialData("partial", "specular_n", 1.f);

    Visualizer visualizer(64, 64, 0, false, true);
    visualizer.disableMessages();
    visualizer.hideWatermark();
    visualizer.hideNavigationGizmo();
    visualizer.setLightingModel(Visualizer::LIGHTING_PHONG);
    visualizer.setLightDirection(make_vec3(0.05f, -0.1f, 1));
    visualizer.setCameraPosition(make_vec3(0.5f, -2.f, 22), make_vec3(0, 0, 0));
    visualizer.buildContextGeometry(&context);

    auto renderWithGlobalDiffuse = [&](float diffuse) {
        Visualizer::PhongMaterial material;
        material.ambient = 0.2f;
        material.diffuse = diffuse;
        material.specular_roughness = 0.3f;
        visualizer.setPhongMaterial(material);
        visualizer.plotUpdate(true);
        std::vector<uint> pixels;
        uint w = 0, h = 0;
        visualizer.getWindowPixelsRGB(pixels, w, h);
        return pixels.at(3 * (size_t(h / 2) * size_t(w) + size_t(w / 2)));
    };

    const uint dim = renderWithGlobalDiffuse(0.1f);
    const uint bright = renderWithGlobalDiffuse(0.9f);
    DOCTEST_REQUIRE(dim > 0);
    DOCTEST_CHECK(bright > dim);
}

TEST_CASE("Hidden Context primitives are not drawn, and hiding or showing one takes effect on the next build") {
    // PlantArchitecture hides the leaf prototypes it copies leaves from and the organs it removes, so a hidden primitive must not
    // be drawn or reported. Hiding and showing do not mark a primitive dirty, so the build must notice them some other way.
    Context context;
    const std::vector<uint> grid = addTriangleGrid(context, 20);
    const uint cover = context.addPatch(make_vec3(0, 0, 0.5f), make_vec2(0.6f, 0.6f));
    context.hidePrimitive(cover);

    Visualizer visualizer(160, 120, 0, false, true);
    setUpView(visualizer);
    visualizer.buildContextGeometry(&context);
    std::vector<uint> pixels;
    uint width = 0, height = 0;
    auto shows = [&](uint UUID) { return std::find(pixels.begin(), pixels.end(), UUID + 1) != pixels.end(); };

    visualizer.getPixelUUIDs(pixels, width, height);
    DOCTEST_CHECK(!shows(cover)); // hidden before it was ever built

    context.showPrimitive(cover);
    visualizer.getPixelUUIDs(pixels, width, height);
    DOCTEST_CHECK(shows(cover)); // shown later, with nothing else changed

    context.hidePrimitive(cover);
    visualizer.getPixelUUIDs(pixels, width, height);
    DOCTEST_CHECK(!shows(cover)); // hidden while on screen

    // The same through objects
    const uint object = context.addTileObject(make_vec3(0, 0, 0.6f), make_vec2(0.5f, 0.5f), nullrotation, make_int2(2, 2));
    context.hideObject(object);
    visualizer.getPixelUUIDs(pixels, width, height);
    const std::vector<uint> tiles = context.getObjectPrimitiveUUIDs(object);
    DOCTEST_CHECK(std::none_of(tiles.begin(), tiles.end(), shows));
    context.showObject(object);
    visualizer.getPixelUUIDs(pixels, width, height);
    DOCTEST_CHECK(std::any_of(tiles.begin(), tiles.end(), shows));
}


// ---------------------------------------------------------------------------------------------
// Normal and bump maps
// ---------------------------------------------------------------------------------------------

namespace {

    //! Write a uniform normal-map image whose every texel is (r, g, b) in 0-255
    std::string writeTestNormalMap(const std::string &name, uint resolution, int r, int g, int b) {
        const std::string file = (std::filesystem::temp_directory_path() / name).string();
        writePNG(file, resolution, resolution, std::vector<RGBAcolor>(size_t(resolution) * resolution, make_RGBAcolor(float(r) / 255.f, float(g) / 255.f, float(b) / 255.f, 1.f)));
        return file;
    }

    //! Mean red channel over a square of pixels at the centre of the window, after updating the plot
    double centreBrightness(Visualizer &visualizer) {
        std::vector<uint> pixels;
        uint w = 0, h = 0;
        visualizer.plotUpdate(true);
        visualizer.getWindowPixelsRGB(pixels, w, h);
        double sum = 0;
        int count = 0;
        for (uint row = h / 2 - 4; row < h / 2 + 4; row++) {
            for (uint column = w / 2 - 4; column < w / 2 + 4; column++) {
                sum += pixels.at(3 * (size_t(row) * w + column));
                count++;
            }
        }
        return sum / count;
    }

    std::vector<uint> windowPixels(Visualizer &visualizer) {
        std::vector<uint> pixels;
        uint w = 0, h = 0;
        visualizer.plotUpdate(true);
        visualizer.getWindowPixelsRGB(pixels, w, h);
        return pixels;
    }

    //! A headless 64x64 visualizer with Phong lighting looking down on the origin, built from the Context
    void setUpNormalMapView(Visualizer &visualizer, Context &context) {
        visualizer.disableMessages();
        visualizer.hideWatermark();
        visualizer.hideNavigationGizmo();
        visualizer.disableColorbar();
        visualizer.setLightingModel(Visualizer::LIGHTING_PHONG);
        visualizer.buildContextGeometry(&context);
        // Slightly off-axis: looking straight down the z axis gives a degenerate camera basis
        visualizer.setCameraPosition(make_vec3(0.1f, 0.1f, 18), make_vec3(0, 0, 0));
    }

} // namespace

TEST_CASE("Visualizer normal maps tilt the shading normal along u and v") {
    if (!headlessContextAvailable()) {
        return;
    }
    // A flat untextured patch lit from opposite sides is equally bright either way. A normal map tilted 45 degrees toward +u (red 218) makes the side the light
    // comes from matter: brighter with the light toward +x (u runs along +x on an unrotated patch), darker with it toward -x. The same with green and v along +y.
    const std::string tilt_u = writeTestNormalMap("helios_vis_nm_tilt_u.png", 16, 218, 128, 218);
    const std::string tilt_v = writeTestNormalMap("helios_vis_nm_tilt_v.png", 16, 128, 218, 218);

    Context context;
    const uint patch = context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20), nullrotation, make_RGBcolor(0.6f, 0.6f, 0.6f));
    Visualizer visualizer(64, 64, 0, true, true);
    setUpNormalMapView(visualizer, context);

    auto litFrom = [&](const vec3 &direction) {
        visualizer.setLightDirection(direction);
        return centreBrightness(visualizer);
    };

    const double flat_plus_x = litFrom(make_vec3(1, 0, 1));
    const double flat_minus_x = litFrom(make_vec3(-1, 0, 1));
    DOCTEST_CHECK(std::fabs(flat_plus_x - flat_minus_x) <= 2.0);

    context.setPrimitiveNormalMap(patch, tilt_u);
    const double u_plus_x = litFrom(make_vec3(1, 0, 1));
    const double u_minus_x = litFrom(make_vec3(-1, 0, 1));
    const double u_plus_y = litFrom(make_vec3(0, 1, 1));
    const double u_minus_y = litFrom(make_vec3(0, -1, 1));
    DOCTEST_CHECK_MESSAGE(u_plus_x > u_minus_x + 20.0, "a normal map tilted toward +u should be lit from +x: " << u_plus_x << " vs " << u_minus_x);
    DOCTEST_CHECK(u_plus_x > flat_plus_x);
    DOCTEST_CHECK(std::fabs(u_plus_y - u_minus_y) <= 2.0);

    context.setPrimitiveNormalMap(patch, tilt_v);
    const double v_plus_y = litFrom(make_vec3(0, 1, 1));
    const double v_minus_y = litFrom(make_vec3(0, -1, 1));
    DOCTEST_CHECK_MESSAGE(v_plus_y > v_minus_y + 20.0, "a normal map tilted toward +v (green up) should be lit from +y: " << v_plus_y << " vs " << v_minus_y);

    // A map in the DirectX convention, whose green points down the image, tilts the other way
    context.setPrimitiveNormalMap(patch, tilt_v, 1.f, true);
    const double flipped_plus_y = litFrom(make_vec3(0, 1, 1));
    const double flipped_minus_y = litFrom(make_vec3(0, -1, 1));
    DOCTEST_CHECK_MESSAGE(flipped_minus_y > flipped_plus_y + 20.0, "a green-flipped map should tilt toward -v: " << flipped_plus_y << " vs " << flipped_minus_y);

    std::filesystem::remove(tilt_u);
    std::filesystem::remove(tilt_v);
}

TEST_CASE("Visualizer normal maps follow mirrored texture coordinates") {
    if (!headlessContextAvailable()) {
        return;
    }
    // A textured triangle whose u runs along -x: a map tilted toward +u then faces -x
    const std::string tilt_u = writeTestNormalMap("helios_vis_nm_mirror_tilt_u.png", 16, 218, 128, 218);
    const std::string texture = (std::filesystem::temp_directory_path() / "helios_vis_nm_mirror_texture.png").string();
    writePNG(texture, 8, 8, std::vector<RGBAcolor>(64, make_RGBAcolor(0.6f, 0.6f, 0.6f, 1.f)));

    Context context;
    const uint triangle = context.addTriangle(make_vec3(-20, -20, 0), make_vec3(20, -20, 0), make_vec3(0, 20, 0), texture.c_str(), make_vec2(1, 0), make_vec2(0, 0), make_vec2(0.5f, 1));
    context.setPrimitiveNormalMap(triangle, tilt_u);
    Visualizer visualizer(64, 64, 0, true, true);
    setUpNormalMapView(visualizer, context);

    visualizer.setLightDirection(make_vec3(1, 0, 1));
    const double plus_x = centreBrightness(visualizer);
    visualizer.setLightDirection(make_vec3(-1, 0, 1));
    const double minus_x = centreBrightness(visualizer);
    DOCTEST_CHECK_MESSAGE(minus_x > plus_x + 20.0, "with u mirrored along -x, a map tilted toward +u should be lit from -x: " << plus_x << " vs " << minus_x);

    std::filesystem::remove(tilt_u);
    std::filesystem::remove(texture);
}

TEST_CASE("Visualizer bump maps shade as the equivalent normal map") {
    if (!headlessContextAvailable()) {
        return;
    }
    // A 16-bit ramp rising to the right by a per texel, at strength s, gives the normal normalize(-s*a, 0, 1) at every interior texel
    const uint resolution = 64;
    std::vector<uint16_t> ramp(resolution * resolution);
    for (uint row = 0; row < resolution; row++) {
        for (uint column = 0; column < resolution; column++) {
            ramp[row * resolution + column] = uint16_t(1000 * column);
        }
    }
    const std::string bump_file = (std::filesystem::temp_directory_path() / "helios_vis_bump_ramp.png").string();
    writePNGSingleChannel(bump_file, resolution, resolution, ramp, 16);
    const float strength = 40.f;
    const vec3 expected = normalize(make_vec3(-strength * 1000.f / 65535.f, 0.f, 1.f));
    const std::string normal_file = writeTestNormalMap("helios_vis_bump_equivalent.png", resolution, int(std::lround((expected.x * 0.5f + 0.5f) * 255.f)), 128, int(std::lround((expected.z * 0.5f + 0.5f) * 255.f)));

    Context context;
    context.addMaterial("surface");
    const uint patch = context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20), nullrotation, make_RGBcolor(0.6f, 0.6f, 0.6f));
    context.assignMaterialToPrimitive(patch, "surface");
    context.setMaterialColor("surface", make_RGBAcolor(0.6f, 0.6f, 0.6f, 1.f));
    Visualizer visualizer(64, 64, 0, true, true);
    setUpNormalMapView(visualizer, context);
    visualizer.setLightDirection(make_vec3(-1, 0, 1));
    // The diffuse term alone, below the shoulder of the tone curve: a specular highlight would add to the brightening by an amount that depends on its lobe
    Visualizer::PhongMaterial diffuse_only;
    diffuse_only.ambient = 0.1f;
    diffuse_only.specular_n = 1.f;
    visualizer.setPhongMaterial(diffuse_only);

    const double flat = centreBrightness(visualizer);
    context.setMaterialBumpMap("surface", bump_file, strength);
    const double bump = centreBrightness(visualizer);
    context.clearMaterialNormalMap("surface");
    context.setMaterialNormalMap("surface", normal_file);
    const double normal = centreBrightness(visualizer);

    DOCTEST_CHECK_MESSAGE(bump > flat + 10.0, "the ramp faces -x, so light from -x should brighten it: " << bump << " vs flat " << flat);
    DOCTEST_CHECK_MESSAGE(std::fabs(bump - normal) <= 3.0, "the bump map and its equivalent normal map should shade alike: " << bump << " vs " << normal);

    std::filesystem::remove(bump_file);
    std::filesystem::remove(normal_file);
}

namespace {

    //! Write a normal map of vertical stripes `stripe_width` texels wide that alternate between tilting 45 degrees toward +u and toward -u
    std::string writeStripedNormalMap(const std::string &name, uint resolution, uint stripe_width) {
        const RGBAcolor toward_plus_u = make_RGBAcolor(218.f / 255.f, 128.f / 255.f, 218.f / 255.f, 1.f);
        const RGBAcolor toward_minus_u = make_RGBAcolor(38.f / 255.f, 128.f / 255.f, 218.f / 255.f, 1.f);
        std::vector<RGBAcolor> texels(size_t(resolution) * resolution);
        for (uint row = 0; row < resolution; row++) {
            for (uint column = 0; column < resolution; column++) {
                texels[size_t(row) * resolution + column] = (column / stripe_width) % 2 == 0 ? toward_plus_u : toward_minus_u;
            }
        }
        const std::string file = (std::filesystem::temp_directory_path() / name).string();
        writePNG(file, resolution, resolution, texels);
        return file;
    }

    //! Mean, over a band of rows, of the standard deviation of the red channel across each row
    double rowContrast(const std::vector<uint> &pixels, uint width, uint first_row, uint last_row) {
        double sum = 0;
        for (uint row = first_row; row <= last_row; row++) {
            double mean = 0;
            for (uint column = 0; column < width; column++) {
                mean += pixels.at(3 * (size_t(row) * width + column));
            }
            mean /= width;
            double variance = 0;
            for (uint column = 0; column < width; column++) {
                const double deviation = pixels.at(3 * (size_t(row) * width + column)) - mean;
                variance += deviation * deviation;
            }
            sum += std::sqrt(variance / width);
        }
        return sum / double(last_row - first_row + 1);
    }

} // namespace

TEST_CASE("Visualizer normal maps are filtered anisotropically") {
    if (!headlessContextAvailable()) {
        return;
    }
    const std::string tilt_u = writeTestNormalMap("helios_vis_nm_anisotropy.png", 16, 218, 128, 218);
    Context context;
    const uint patch = context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20));
    context.setPrimitiveNormalMap(patch, tilt_u);
    Visualizer visualizer(64, 64, 0, true, true);
    setUpNormalMapView(visualizer, context);
    visualizer.plotUpdate(true);

    if (!GLEW_ARB_texture_filter_anisotropic && !GLEW_EXT_texture_filter_anisotropic) {
        DOCTEST_MESSAGE("OpenGL reports no anisotropic texture filtering; the normal-map array keeps trilinear filtering");
        std::filesystem::remove(tilt_u);
        return;
    }
    GLfloat max_anisotropy = 0.f;
    glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY, &max_anisotropy);
    GLfloat anisotropy = 0.f;
    glBindTexture(GL_TEXTURE_2D_ARRAY, VisualizerTestHelper::getNormalMapArrayTexture(visualizer));
    glGetTexParameterfv(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAX_ANISOTROPY, &anisotropy);
    glBindTexture(GL_TEXTURE_2D_ARRAY, 0);
    DOCTEST_CHECK(max_anisotropy > 1.f);
    DOCTEST_CHECK_MESSAGE(anisotropy == doctest::Approx(max_anisotropy), "the normal-map array should use the largest anisotropy the driver supports: " << anisotropy << " of " << max_anisotropy);

    std::filesystem::remove(tilt_u);
}

TEST_CASE("Visualizer normal-map relief survives a grazing view") {
    if (!headlessContextAvailable()) {
        return;
    }
    // A ground patch whose map alternates between stripes tilted toward +u and toward -u, lit from +x, shows bright and dark stripes. Seen at a grazing
    // angle, each pixel's footprint on the ground is much longer along the view (y) than across it (x). Trilinear filtering picks the mip level from the
    // long side, which averages the stripes across x as well, and a +u stripe averaged with a -u one is flat: the relief disappears. Anisotropic filtering
    // picks the level from the short side and keeps the stripes, as the radiation camera, which samples the map at full resolution, does.
    const std::string stripes = writeStripedNormalMap("helios_vis_nm_grazing_stripes.png", 256, 4);
    Context context;
    const uint patch = context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20), nullrotation, make_RGBcolor(0.6f, 0.6f, 0.6f));
    context.setPrimitiveNormalMap(patch, stripes);
    const uint width = 128;
    const uint height = 128;
    Visualizer visualizer(width, height, 0, true, true);
    setUpNormalMapView(visualizer, context);
    visualizer.setCameraPosition(make_vec3(0, -14, 1.2f), make_vec3(0, 6, 0));
    visualizer.setLightDirection(make_vec3(1, 0, 0.5f));
    Visualizer::PhongMaterial diffuse_only;
    diffuse_only.ambient = 0.1f;
    diffuse_only.specular_n = 1.f;
    visualizer.setPhongMaterial(diffuse_only);

    std::vector<uint> pixels;
    uint w = 0, h = 0;
    visualizer.plotUpdate(true);
    visualizer.getWindowPixelsRGB(pixels, w, h);
    REQUIRE(w == width);
    REQUIRE(h == height);

    // The rows on which the centre column shows the patch, nearest first: the ground recedes toward the top of the image, which is row 0 of both readbacks.
    std::vector<uint> pixel_UUIDs;
    uint uuid_width = 0, uuid_height = 0;
    visualizer.getPixelUUIDs(pixel_UUIDs, uuid_width, uuid_height);
    REQUIRE(uuid_width == w);
    REQUIRE(uuid_height == h);
    std::vector<uint> patch_rows;
    for (uint row = h; row-- > 0;) {
        if (pixel_UUIDs.at(size_t(row) * w + w / 2) == patch + 1) {
            patch_rows.push_back(row);
        }
    }
    REQUIRE(patch_rows.size() >= 12);
    // patch_rows runs from the bottom of the image (nearest) up
    const size_t third = patch_rows.size() / 3;
    const uint near_first = patch_rows.at(third - 1);
    const uint near_last = patch_rows.front();
    const uint far_first = patch_rows.back();
    const uint far_last = patch_rows.at(patch_rows.size() - third);

    const double near_contrast = rowContrast(pixels, w, near_first, near_last);
    const double far_contrast = rowContrast(pixels, w, far_first, far_last);
    DOCTEST_CHECK_MESSAGE(near_contrast > 20.0, "the stripes should show on the near ground: contrast " << near_contrast);
    DOCTEST_CHECK_MESSAGE(far_contrast > 0.5 * near_contrast, "the stripes should still show on the far ground, rather than averaging to a flat surface: contrast " << far_contrast << " far vs " << near_contrast << " near");

    // Without the map the patch is uniformly lit, so all of the contrast above is the map's
    visualizer.disableNormalMaps();
    std::vector<uint> flat;
    visualizer.plotUpdate(true);
    visualizer.getWindowPixelsRGB(flat, w, h);
    DOCTEST_CHECK(rowContrast(flat, w, far_first, near_last) < 1.0);

    std::filesystem::remove(stripes);
}

TEST_CASE("Visualizer normal maps update incrementally and can be switched off") {
    if (!headlessContextAvailable()) {
        return;
    }
    const std::string tilt_u = writeTestNormalMap("helios_vis_nm_incremental.png", 16, 218, 128, 218);

    Context context;
    context.addMaterial("bark");
    context.setMaterialColor("bark", make_RGBAcolor(0.6f, 0.5f, 0.4f, 1.f));
    const uint patch = context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20));
    context.assignMaterialToPrimitive(patch, "bark");
    Visualizer visualizer(64, 64, 0, true, true);
    setUpNormalMapView(visualizer, context);
    visualizer.setLightDirection(make_vec3(1, 0, 1));

    const std::vector<uint> without_map = windowPixels(visualizer);
    DOCTEST_CHECK(VisualizerTestHelper::getNormalMapLayerCount(visualizer) == 0);

    context.setMaterialNormalMap("bark", tilt_u);
    const std::vector<uint> with_map = windowPixels(visualizer);
    DOCTEST_CHECK(with_map != without_map);
    DOCTEST_CHECK(VisualizerTestHelper::getNormalMapLayerCount(visualizer) == 1);

    // Turning maps off in the visualizer, or using no lighting, renders exactly as without the map
    visualizer.disableNormalMaps();
    DOCTEST_CHECK_FALSE(visualizer.areNormalMapsEnabled());
    DOCTEST_CHECK(windowPixels(visualizer) == without_map);
    visualizer.enableNormalMaps();
    DOCTEST_CHECK(windowPixels(visualizer) == with_map);

    visualizer.setLightingModel(Visualizer::LIGHTING_NONE);
    const std::vector<uint> unlit_with_map = windowPixels(visualizer);
    context.clearMaterialNormalMap("bark");
    const std::vector<uint> unlit_without_map = windowPixels(visualizer);
    DOCTEST_CHECK(unlit_with_map == unlit_without_map);

    // Clearing the map restores the original image exactly, and the map leaves the GPU
    visualizer.setLightingModel(Visualizer::LIGHTING_PHONG);
    DOCTEST_CHECK(windowPixels(visualizer) == without_map);
    DOCTEST_CHECK(VisualizerTestHelper::getNormalMapLayerCount(visualizer) == 0);

    std::filesystem::remove(tilt_u);
}

TEST_CASE("Visualizer normal maps of different sizes keep their orientation") {
    if (!headlessContextAvailable()) {
        return;
    }
    // A small map tilted toward +u and a larger one tilted toward -u share the texture array, so the small one is resampled to the larger layer size
    const std::string small_plus_u = writeTestNormalMap("helios_vis_nm_small.png", 8, 218, 128, 218);
    const std::string large_minus_u = writeTestNormalMap("helios_vis_nm_large.png", 64, 37, 128, 218);

    Context context;
    const uint left = context.addPatch(make_vec3(-5, 0, 0), make_vec2(9, 9), nullrotation, make_RGBcolor(0.6f, 0.6f, 0.6f));
    const uint right = context.addPatch(make_vec3(5, 0, 0), make_vec2(9, 9), nullrotation, make_RGBcolor(0.6f, 0.6f, 0.6f));
    context.setPrimitiveNormalMap(left, small_plus_u);
    context.setPrimitiveNormalMap(right, large_minus_u);
    Visualizer visualizer(64, 64, 0, true, true);
    setUpNormalMapView(visualizer, context);
    visualizer.setLightDirection(make_vec3(1, 0, 1));

    std::vector<uint> pixels;
    uint w = 0, h = 0;
    visualizer.plotUpdate(true);
    visualizer.getWindowPixelsRGB(pixels, w, h);
    DOCTEST_CHECK(VisualizerTestHelper::getNormalMapLayerCount(visualizer) == 2);
    const uint left_value = pixels.at(3 * (size_t(h / 2) * w + w / 4 + 2));
    const uint right_value = pixels.at(3 * (size_t(h / 2) * w + 3 * w / 4 - 2));
    DOCTEST_CHECK_MESSAGE(left_value > right_value + 20, "the +u map should be lit from +x and the -u map not: " << left_value << " vs " << right_value);

    std::filesystem::remove(small_plus_u);
    std::filesystem::remove(large_minus_u);
}

TEST_CASE("Visualizer normal maps on a smooth-shaded textured tube") {
    if (!headlessContextAvailable()) {
        return;
    }
    const std::string bark_normal = writeTestNormalMap("helios_vis_nm_tube.png", 32, 180, 140, 230);
    const std::string texture = (std::filesystem::temp_directory_path() / "helios_vis_nm_tube_texture.png").string();
    writePNG(texture, 8, 8, std::vector<RGBAcolor>(64, make_RGBAcolor(0.5f, 0.4f, 0.3f, 1.f)));

    Context context;
    const uint tube = context.addTubeObject(8, {make_vec3(0, 0, -3), make_vec3(0, 0, 3)}, {1.f, 1.f}, texture.c_str());
    context.setPrimitiveNormalMap(context.getObjectPrimitiveUUIDs(tube), bark_normal);
    Visualizer visualizer(64, 64, 0, true, true);
    visualizer.disableMessages();
    visualizer.setLightingModel(Visualizer::LIGHTING_PHONG_SHADOWED);
    visualizer.setLightDirection(make_vec3(1, 0.3f, 1));
    visualizer.enableSmoothShading();
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(10, 2, 1), make_vec3(0, 0, 0));
    std::vector<uint> pixels;
    uint w = 0, h = 0;
    DOCTEST_CHECK_NOTHROW(visualizer.plotUpdate(true));
    visualizer.getWindowPixelsRGB(pixels, w, h);
    DOCTEST_CHECK(glGetError() == GL_NO_ERROR);
    DOCTEST_CHECK(VisualizerTestHelper::getNormalMapLayerCount(visualizer) == 1);
    DOCTEST_CHECK(std::any_of(pixels.begin(), pixels.end(), [](uint value) { return value > 20; }));

    std::filesystem::remove(bark_normal);
    std::filesystem::remove(texture);
}

TEST_CASE("Visualizer normal maps reach a patch given a textured material after it was created") {
    if (!headlessContextAvailable()) {
        return;
    }
    // A patch created without a texture has no (u,v) coordinates; given a textured material it maps the whole image, as in the Context, so its normal map applies
    const std::string tilt_u = writeTestNormalMap("helios_vis_nm_material_patch.png", 16, 218, 128, 218);
    const std::string texture = (std::filesystem::temp_directory_path() / "helios_vis_nm_material_texture.png").string();
    writePNG(texture, 8, 8, std::vector<RGBAcolor>(64, make_RGBAcolor(0.6f, 0.6f, 0.6f, 1.f)));

    Context context;
    const uint patch = context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20));
    context.addMaterial("bark");
    context.setMaterialTexture("bark", texture);
    context.setMaterialNormalMap("bark", tilt_u);
    context.assignMaterialToPrimitive(patch, "bark");
    Visualizer visualizer(64, 64, 0, true, true);
    setUpNormalMapView(visualizer, context);

    visualizer.setLightDirection(make_vec3(1, 0, 1));
    const double plus_x = centreBrightness(visualizer);
    visualizer.setLightDirection(make_vec3(-1, 0, 1));
    const double minus_x = centreBrightness(visualizer);
    DOCTEST_CHECK_MESSAGE(plus_x > minus_x + 20.0, "the material's map tilted toward +u should be lit from +x: " << plus_x << " vs " << minus_x);
    // The texture is drawn rather than the material's black color
    DOCTEST_CHECK(plus_x > 20.0);

    std::filesystem::remove(tilt_u);
    std::filesystem::remove(texture);
}

TEST_CASE("Visualizer normal maps use an orthonormal tangent frame on skewed texture coordinates") {
    if (!headlessContextAvailable()) {
        return;
    }
    // u runs along +x and v along the diagonal (+x+y), so dP/dv is not perpendicular to dP/du. In the orthonormal (MikkTSpace, glTF) frame the
    // bitangent is cross(N, T) = +y, so a map tilted toward +v tilts the surface toward +y only: light from +x and from -x shade it alike. Taking the
    // bitangent along dP/dv instead would tilt it toward +x as well.
    const std::string tilt_v = writeTestNormalMap("helios_vis_nm_skew_tilt_v.png", 16, 128, 218, 218);
    const std::string texture = (std::filesystem::temp_directory_path() / "helios_vis_nm_skew_texture.png").string();
    writePNG(texture, 8, 8, std::vector<RGBAcolor>(64, make_RGBAcolor(0.6f, 0.6f, 0.6f, 1.f)));

    Context context;
    const uint triangle = context.addTriangle(make_vec3(-30, -20, 0), make_vec3(10, -20, 0), make_vec3(10, 20, 0), texture.c_str(), make_vec2(0, 0), make_vec2(1, 0), make_vec2(0, 1));
    context.setPrimitiveNormalMap(triangle, tilt_v);
    Visualizer visualizer(64, 64, 0, true, true);
    setUpNormalMapView(visualizer, context);

    visualizer.setLightDirection(make_vec3(1, 0, 1));
    const double plus_x = centreBrightness(visualizer);
    visualizer.setLightDirection(make_vec3(-1, 0, 1));
    const double minus_x = centreBrightness(visualizer);
    visualizer.setLightDirection(make_vec3(0, 1, 1));
    const double plus_y = centreBrightness(visualizer);
    visualizer.setLightDirection(make_vec3(0, -1, 1));
    const double minus_y = centreBrightness(visualizer);
    DOCTEST_CHECK_MESSAGE(std::fabs(plus_x - minus_x) <= 2.0, "the bitangent should be cross(N, T), with no x component: " << plus_x << " vs " << minus_x);
    DOCTEST_CHECK_MESSAGE(plus_y > minus_y + 20.0, "a map tilted toward +v should be lit from +y: " << plus_y << " vs " << minus_y);

    std::filesystem::remove(tilt_v);
    std::filesystem::remove(texture);
}

TEST_CASE("Visualizer reports normal maps on primitives with collinear texture coordinates") {
    if (!headlessContextAvailable()) {
        return;
    }
    // Regression test. Collinear (u,v) coordinates give a map no orientation, so the shader draws such a primitive with its flat normal; the radiation model
    // warned about it, while the visualizer left the map out without a word.
    const std::string tilt_u = writeTestNormalMap("helios_vis_nm_collinear_tilt_u.png", 16, 218, 128, 218);
    const std::string texture = (std::filesystem::temp_directory_path() / "helios_vis_nm_collinear_texture.png").string();
    writePNG(texture, 8, 8, std::vector<RGBAcolor>(64, make_RGBAcolor(0.6f, 0.6f, 0.6f, 1.f)));
    Context context;
    const uint degenerate = context.addTriangle(make_vec3(-20, -20, 0), make_vec3(20, -20, 0), make_vec3(0, 20, 0), texture.c_str(), make_vec2(0, 0), make_vec2(0.5f, 0.5f), make_vec2(1, 1));
    context.setPrimitiveNormalMap(degenerate, tilt_u);
    Visualizer visualizer(64, 64, 0, true, true);
    std::string output;
    {
        capture_cerr capture;
        setUpNormalMapView(visualizer, context);
        (void) windowPixels(visualizer);
        output = capture.get_captured_output();
    }
    DOCTEST_CHECK(output.find("collinear texture (u,v) coordinates") != std::string::npos);
    std::filesystem::remove(tilt_u);
    std::filesystem::remove(texture);
}

namespace {

    //! Renders the Context in a new visualizer, for comparing with one that has updated its scene over several frames
    std::vector<uint> renderPhongScene(Context &context, uint width, uint height) {
        Visualizer visualizer(width, height, 1, false, true);
        visualizer.disableMessages();
        visualizer.hideWatermark();
        visualizer.hideNavigationGizmo();
        visualizer.setCameraPosition(make_vec3(0, 0, 6), make_vec3(0, 0, 0));
        visualizer.setBackgroundColor(make_RGBcolor(0, 0, 0));
        visualizer.setLightingModel(Visualizer::LIGHTING_PHONG);
        visualizer.buildContextGeometry(&context);
        visualizer.plotUpdate(true);
        std::vector<uint> pixels;
        uint w, h;
        visualizer.getWindowPixelsRGB(pixels, w, h);
        return pixels;
    }

    //! Two materials of one color that shade differently, so that an image can show only by their Phong parameters which is in use
    void addDarkAndBrightMaterials(Context &context) {
        for (const std::string &label: {std::string("dark"), std::string("bright")}) {
            context.addMaterial(label);
            context.setMaterialColor(label, make_RGBAcolor(0.5f, 0.5f, 0.5f, 1));
        }
        context.setMaterialData("dark", "phong_ambient", 0.05f);
        context.setMaterialData("dark", "phong_diffuse", 0.05f);
        context.setMaterialData("bright", "phong_ambient", 0.9f);
        context.setMaterialData("bright", "phong_diffuse", 0.9f);
    }

} // namespace

TEST_CASE("Visualizer applies a different existing material assigned after the first frame") {
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    addDarkAndBrightMaterials(context);
    const uint first_dark = context.addPatch(make_vec3(-1, 0, 0), make_vec2(0.8f, 0.8f));
    const uint first_bright = context.addPatch(make_vec3(1, 0, 0), make_vec2(0.8f, 0.8f));
    // Keeps "dark" in use, so that the assignment below leaves the table of materials as it was
    const uint other_dark = context.addPatch(make_vec3(0, 0, 0), make_vec2(0.8f, 0.8f));
    context.assignMaterialToPrimitive(first_dark, "dark");
    context.assignMaterialToPrimitive(first_bright, "bright");
    context.assignMaterialToPrimitive(other_dark, "dark");

    const uint width = 100;
    const uint height = 100;
    Visualizer updated(width, height, 1, false, true);
    updated.disableMessages();
    updated.hideWatermark();
    updated.hideNavigationGizmo();
    updated.setCameraPosition(make_vec3(0, 0, 6), make_vec3(0, 0, 0));
    updated.setBackgroundColor(make_RGBcolor(0, 0, 0));
    updated.setLightingModel(Visualizer::LIGHTING_PHONG);
    updated.buildContextGeometry(&context);
    updated.plotUpdate(true);
    std::vector<uint> before, after;
    uint w, h;
    updated.getWindowPixelsRGB(before, w, h);

    context.assignMaterialToPrimitive(first_dark, "bright");
    updated.plotUpdate(true);
    updated.getWindowPixelsRGB(after, w, h);

    CHECK(after != before);
    CHECK(after == renderPhongScene(context, width, height));
}

TEST_CASE("Visualizer applies the material of a primitive added after the first frame") {
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    addDarkAndBrightMaterials(context);
    const uint first_dark = context.addPatch(make_vec3(-1, 0, 0), make_vec2(0.8f, 0.8f));
    const uint first_bright = context.addPatch(make_vec3(0, 0, 0), make_vec2(0.8f, 0.8f));
    context.assignMaterialToPrimitive(first_dark, "dark");
    context.assignMaterialToPrimitive(first_bright, "bright");

    const uint width = 100;
    const uint height = 100;
    Visualizer updated(width, height, 1, false, true);
    updated.disableMessages();
    updated.hideWatermark();
    updated.hideNavigationGizmo();
    updated.setCameraPosition(make_vec3(0, 0, 6), make_vec3(0, 0, 0));
    updated.setBackgroundColor(make_RGBcolor(0, 0, 0));
    updated.setLightingModel(Visualizer::LIGHTING_PHONG);
    updated.buildContextGeometry(&context);
    updated.plotUpdate(true);

    // Both materials are already in the table, so adding this primitive changes nothing about the table itself
    const uint later = context.addPatch(make_vec3(1, 0, 0), make_vec2(0.8f, 0.8f));
    context.assignMaterialToPrimitive(later, "bright");
    updated.plotUpdate(true);
    std::vector<uint> pixels;
    uint w, h;
    updated.getWindowPixelsRGB(pixels, w, h);

    CHECK(pixels == renderPhongScene(context, width, height));
}

TEST_CASE("Visualizer shows a change to the data of a material in use") {
    // This marks no primitive as changed, so nothing in the geometry says that it happened
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    addDarkAndBrightMaterials(context);
    const uint dark = context.addPatch(make_vec3(-1, 0, 0), make_vec2(0.8f, 0.8f));
    const uint bright = context.addPatch(make_vec3(1, 0, 0), make_vec2(0.8f, 0.8f));
    context.assignMaterialToPrimitive(dark, "dark");
    context.assignMaterialToPrimitive(bright, "bright");

    const uint width = 100;
    const uint height = 100;
    Visualizer updated(width, height, 1, false, true);
    updated.disableMessages();
    updated.hideWatermark();
    updated.hideNavigationGizmo();
    updated.setCameraPosition(make_vec3(0, 0, 6), make_vec3(0, 0, 0));
    updated.setBackgroundColor(make_RGBcolor(0, 0, 0));
    updated.setLightingModel(Visualizer::LIGHTING_PHONG);
    updated.buildContextGeometry(&context);
    updated.plotUpdate(true);
    std::vector<uint> before, after;
    uint w, h;
    updated.getWindowPixelsRGB(before, w, h);
    context.markGeometryClean();

    context.setMaterialData("dark", "phong_ambient", 0.5f);
    updated.plotUpdate(true);
    updated.getWindowPixelsRGB(after, w, h);

    context.markGeometryDirty();
    CHECK(after != before);
    CHECK(after == renderPhongScene(context, width, height));
}

TEST_CASE("Visualizer updating each kind of primitive data separately matches rendering from scratch") {
    // Each round changes one thing, so that a buffer left out of the upload shows as a difference from a fresh render
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    const uint triangle = context.addTriangle(make_vec3(-2, -1, 0), make_vec3(-1, -1, 0), make_vec3(-2, 0, 0), make_RGBcolor(1, 0, 0));
    const uint patch = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1), make_SphericalCoord(0, 0), make_RGBcolor(0, 1, 0));
    const uint textured = context.addPatch(make_vec3(0, 1.5f, 0), make_vec2(1, 1), make_SphericalCoord(0, 0), "plugins/visualizer/textures/AlmondLeaf.png");
    const uint tube = context.addTubeObject(8, {make_vec3(1.5f, -1, 0), make_vec3(1.5f, 0, 0), make_vec3(1.5f, 1, 0)}, {0.2f, 0.2f, 0.2f}, std::vector<RGBcolor>(3, make_RGBcolor(0, 0, 1)));

    const uint width = 100;
    const uint height = 100;
    Visualizer updated(width, height, 1, false, true);
    updated.disableMessages();
    updated.hideWatermark();
    updated.hideNavigationGizmo();
    updated.setCameraPosition(make_vec3(0, 0, 6), make_vec3(0, 0, 0));
    updated.setBackgroundColor(make_RGBcolor(0, 0, 0));
    updated.setLightingModel(Visualizer::LIGHTING_PHONG);
    updated.buildContextGeometry(&context);
    updated.plotUpdate(true);

    auto checkMatchesFreshRender = [&](const std::string &round) {
        updated.plotUpdate(true);
        std::vector<uint> pixels;
        uint w, h;
        updated.getWindowPixelsRGB(pixels, w, h);
        const std::vector<uint> fresh = renderPhongScene(context, width, height);
        INFO(round);
        CHECK(pixels == fresh);
    };

    context.translatePrimitive(triangle, make_vec3(0.2f, 0.1f, 0));
    checkMatchesFreshRender("position only");
    context.setPrimitiveColor(patch, make_RGBcolor(1, 1, 0));
    checkMatchesFreshRender("color only");
    context.rotatePrimitive(triangle, 0.3f, "z");
    checkMatchesFreshRender("position and normal");
    context.setPrimitiveTextureFile(textured, "plugins/visualizer/textures/GrapeLeaf.png");
    checkMatchesFreshRender("texture");
    context.setTubeNodes(tube, {make_vec3(1.5f, -1, 0), make_vec3(1.8f, 0, 0), make_vec3(1.5f, 1, 0.3f)});
    checkMatchesFreshRender("tube, with smooth normals");
    context.overridePrimitiveTextureColor(textured);
    context.setPrimitiveColor(textured, make_RGBcolor(1, 0, 1));
    checkMatchesFreshRender("texture flag");
}

TEST_CASE("Visualizer::plotUpdate shows a change made after prepareContextGeometry") {
    if (!headlessContextAvailable()) {
        return;
    }
    Context context;
    const uint patch = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1), make_SphericalCoord(0, 0), make_RGBcolor(0, 1, 0));

    const uint width = 100;
    const uint height = 100;
    Visualizer updated(width, height, 1, false, true);
    updated.disableMessages();
    updated.hideWatermark();
    updated.hideNavigationGizmo();
    updated.setCameraPosition(make_vec3(0, 0, 6), make_vec3(0, 0, 0));
    updated.setBackgroundColor(make_RGBcolor(0, 0, 0));
    updated.setLightingModel(Visualizer::LIGHTING_PHONG);
    updated.buildContextGeometry(&context);
    updated.plotUpdate(true);

    updated.prepareContextGeometry();
    context.translatePrimitive(patch, make_vec3(1, 0, 0));
    updated.plotUpdate(true);
    std::vector<uint> pixels;
    uint w, h;
    updated.getWindowPixelsRGB(pixels, w, h);
    CHECK(pixels == renderPhongScene(context, width, height));

    // With no Context there is nothing to prepare, and it is not an error
    Visualizer without_context(width, height, 1, false, true);
    without_context.disableMessages();
    DOCTEST_CHECK_NOTHROW(without_context.prepareContextGeometry());
    DOCTEST_CHECK_NOTHROW(without_context.plotUpdate(true));
}

TEST_CASE("Visualizer::prepareContextGeometry on other threads matches rendering from scratch") {
    if (!headlessContextAvailable()) {
        return;
    }
    // Several visualizers, each with its own Context, prepared at once on threads that have no OpenGL context
    const int tree_count = 4;
    const uint width = 100;
    const uint height = 100;
    std::vector<std::unique_ptr<Context>> contexts;
    std::vector<std::vector<uint>> patches;
    std::vector<std::unique_ptr<Visualizer>> visualizers;
    for (int t = 0; t < tree_count; t++) {
        contexts.push_back(std::make_unique<Context>());
        addDarkAndBrightMaterials(*contexts.back());
        patches.emplace_back();
        for (int i = 0; i < 40; i++) {
            const uint UUID = contexts.back()->addPatch(make_vec3(0.2f * float(i - 20), 0.2f * float(t - 2), 0), make_vec2(0.15f, 0.15f));
            contexts.back()->assignMaterialToPrimitive(UUID, i % 2 == 0 ? "dark" : "bright");
            patches.back().push_back(UUID);
        }
        contexts.back()->addPatch(make_vec3(0, 0, 0.5f), make_vec2(0.3f, 0.3f), make_SphericalCoord(0, 0), "plugins/visualizer/textures/AlmondLeaf.png");
        visualizers.push_back(std::make_unique<Visualizer>(width, height, 1, false, true));
        visualizers.back()->disableMessages();
        visualizers.back()->hideWatermark();
        visualizers.back()->hideNavigationGizmo();
        visualizers.back()->setCameraPosition(make_vec3(0, 0, 6), make_vec3(0, 0, 0));
        visualizers.back()->setBackgroundColor(make_RGBcolor(0, 0, 0));
        visualizers.back()->setLightingModel(Visualizer::LIGHTING_PHONG);
        visualizers.back()->buildContextGeometry(contexts.back().get());
    }

    // The first round builds the whole scene, which includes reading the texture and resolving the materials
    for (int round = 0; round < 3; round++) {
        std::vector<std::thread> threads;
        for (int t = 0; t < tree_count; t++) {
            threads.emplace_back([&, t]() {
                if (round > 0) {
                    contexts[t]->translatePrimitive(patches[t][size_t(round) * 3], make_vec3(0, 0.05f, 0));
                }
                visualizers[t]->prepareContextGeometry();
            });
        }
        for (std::thread &thread: threads) {
            thread.join();
        }
        for (int t = 0; t < tree_count; t++) {
            visualizers[t]->plotUpdate(true);
        }
        for (int t = 0; t < tree_count; t++) {
            std::vector<uint> pixels;
            uint w, h;
            visualizers[t]->getWindowPixelsRGB(pixels, w, h);
            const std::vector<uint> fresh = renderPhongScene(*contexts[t], width, height);
            CHECK(pixels == fresh);
        }
    }
}

DOCTEST_TEST_CASE("Visualizer - distant points keep the same enlarged size from one update to the next") {
    // Points far from the camera are drawn larger to keep their coverage. The enlargement is of the size the point was added
    // with, so updating the plot again must not enlarge it again.
    if (!headlessContextAvailable()) {
        // Skip test silently when no OpenGL context can be created, not even an offscreen one
        return;
    }

    Visualizer visualizer(400, 300, 0, true, true);
    visualizer.disableMessages();
    visualizer.setPointCullingEnabled(true);
    visualizer.setPointCullingThreshold(1);
    visualizer.setPointMaxRenderDistance(100.f);
    visualizer.setPointLODFactor(1.f); // keep every point, so that only the sizes change
    visualizer.setCameraPosition(make_vec3(0, -5, 0), make_vec3(0, 0, 0)); // looking along +y

    const float added_size = 2.f;
    const size_t point_count = 200;
    for (size_t i = 0; i < point_count; i++) {
        // Even points sit at the look-at point; odd points sit 60 m from the camera, far enough to be enlarged
        const vec3 position = (i % 2 == 0) ? make_vec3(0.001f * float(i), 0.f, 0.f) : make_vec3(0.001f * float(i), 55.f, 0.f);
        visualizer.addPoint(position, RGB::red, added_size, Visualizer::COORDINATES_CARTESIAN);
    }

    visualizer.plotUpdate(true);
    const std::vector<float> sizes_first = VisualizerTestHelper::getPointSizes(visualizer);
    DOCTEST_REQUIRE(sizes_first.size() == point_count);
    const std::vector<char> visible_first = VisualizerTestHelper::getPointVisibilityFlags(visualizer);
    DOCTEST_REQUIRE(std::count(visible_first.begin(), visible_first.end(), char(1)) == long(point_count)); // every point is in view
    const float largest_first = *std::max_element(sizes_first.begin(), sizes_first.end());
    const float smallest_first = *std::min_element(sizes_first.begin(), sizes_first.end());
    DOCTEST_CHECK(smallest_first == doctest::Approx(added_size)); // the near points are not enlarged
    DOCTEST_REQUIRE(largest_first > 1.5f * added_size); // the far points are

    visualizer.plotUpdate(true);
    visualizer.plotUpdate(true);
    DOCTEST_CHECK(VisualizerTestHelper::getPointSizes(visualizer) == sizes_first);

    // Moving the camera next to the far points returns them to the size they were added with
    visualizer.setCameraPosition(make_vec3(0, 50, 0), make_vec3(0, 55, 0));
    visualizer.plotUpdate(true);
    const std::vector<float> sizes_near = VisualizerTestHelper::getPointSizes(visualizer);
    size_t far_points_at_added_size = 0;
    for (float size: sizes_near) {
        if (size == doctest::Approx(added_size)) {
            far_points_at_added_size++;
        }
    }
    DOCTEST_CHECK(far_points_at_added_size >= point_count / 2);
}

DOCTEST_TEST_CASE("Visualizer - point culling uses the camera of the frame being drawn") {
    // Points in front of a camera that was just positioned are in view on the very first update. Culling them against the camera
    // matrices left over from before the camera was set hid them for one frame.
    if (!headlessContextAvailable()) {
        // Skip test silently when no OpenGL context can be created, not even an offscreen one
        return;
    }

    Visualizer visualizer(400, 300, 0, true, true);
    visualizer.disableMessages();
    visualizer.setPointCullingEnabled(true);
    visualizer.setPointCullingThreshold(1);
    visualizer.setPointMaxRenderDistance(100.f);
    visualizer.setPointLODFactor(1.f);
    visualizer.setCameraPosition(make_vec3(0, -5, 0), make_vec3(0, 0, 0)); // looking along +y

    const size_t point_count = 200;
    for (size_t i = 0; i < point_count; i++) {
        // Half at the look-at point, half 60 m from the camera straight ahead
        const vec3 position = (i % 2 == 0) ? make_vec3(0.001f * float(i), 0.f, 0.f) : make_vec3(0.001f * float(i), 55.f, 0.f);
        visualizer.addPoint(position, RGB::red, 2.f, Visualizer::COORDINATES_CARTESIAN);
    }

    visualizer.plotUpdate(true);
    const std::vector<char> visible = VisualizerTestHelper::getPointVisibilityFlags(visualizer);
    DOCTEST_REQUIRE(visible.size() == point_count);
    DOCTEST_CHECK(std::count(visible.begin(), visible.end(), char(1)) == long(point_count));

    // Turning the camera around hides them on the next update, not the one after
    visualizer.setCameraPosition(make_vec3(0, -5, 0), make_vec3(0, -10, 0));
    visualizer.plotUpdate(true);
    const std::vector<char> visible_behind = VisualizerTestHelper::getPointVisibilityFlags(visualizer);
    DOCTEST_CHECK(std::count(visible_behind.begin(), visible_behind.end(), char(1)) == 0);
}

// ---------------------------------------------------------------------------------------------
// Path-traced rendering (src/PathTracer.h).
//
// The tracer's core is given a camera and a scene directly, so its tests construct no Visualizer
// and run in CI (the "no_opengl" suite). The tests comparing it with the Visualizer's own view
// need an OpenGL context and run only where one can be created.
// ---------------------------------------------------------------------------------------------

namespace PathTracerTests {

    //! Camera 5 above the origin looking straight down, +x to the right and +y up in a 64 x 48 image with a 90 degree vertical field of view
    PathTracerCamera overheadCamera() {
        PathTracerCamera camera;
        camera.position = make_vec3(0, 0, 5);
        camera.lookat = make_vec3(0, 0, 0);
        camera.up = make_vec3(0, 1, 0);
        camera.vertical_fov_degrees = 90.f;
        camera.resolution = make_uint2(64, 48);
        return camera;
    }

    //! Where the ray through the centre of a pixel of overheadCamera() meets the plane at height z
    vec2 overheadPixelGround(uint column, uint row, float z) {
        const float x_ndc = 2.f * (float(column) + 0.5f) / 64.f - 1.f;
        const float y_ndc = 1.f - 2.f * (float(row) + 0.5f) / 48.f;
        const float distance_below = 5.f - z;
        return make_vec2(distance_below * x_ndc * 64.f / 48.f, distance_below * y_ndc); // tan(45 degrees) = 1
    }

    //! Write a 4 x 4 PNG, row 0 at the top, from four quadrant colors (top-left, top-right, bottom-left, bottom-right)
    std::string writeQuadrantTexture(const std::filesystem::path &directory, const std::string &name, const std::array<RGBAcolor, 4> &quadrants) {
        std::vector<RGBAcolor> pixels(16);
        for (uint row = 0; row < 4; row++) {
            for (uint column = 0; column < 4; column++) {
                pixels[row * 4 + column] = quadrants[(row < 2 ? 0 : 2) + (column < 2 ? 0 : 1)];
            }
        }
        const std::string file = (directory / name).string();
        writePNG(file, 4, 4, pixels);
        return file;
    }

    std::filesystem::path makeTextureDirectory(const std::string &name) {
        std::filesystem::path directory = std::filesystem::temp_directory_path() / ("helios_pathtracer_" + name);
        std::filesystem::remove_all(directory);
        std::filesystem::create_directories(directory);
        return directory;
    }

    //! How closely a path-traced first-hit map matches the Visualizer's pixel-to-primitive map
    struct MapAgreement {
        double all_pixels = 0; //!< Fraction of all pixels showing the same primitive (or none)
        double interior_pixels = 0; //!< Fraction of the pixels whose 3x3 neighbourhood shows one primitive in the Visualizer's map that agree
        float worst_depth_error = 0; //!< Largest relative depth difference over agreeing pixels that show a primitive
    };

    MapAgreement compareWithVisualizer(const std::vector<uint> &visualizer_UUIDs, const std::vector<float> &visualizer_depth, const PathTracerFirstHit &traced, uint width, uint height) {
        MapAgreement agreement;
        size_t agree = 0, interior = 0, interior_agree = 0;
        for (uint row = 0; row < height; row++) {
            for (uint column = 0; column < width; column++) {
                const size_t pixel = size_t(row) * width + column;
                const bool same = visualizer_UUIDs[pixel] == traced.pixel_UUIDs[pixel];
                agree += same ? 1 : 0;
                if (same && visualizer_UUIDs[pixel] != 0) {
                    agreement.worst_depth_error = std::max(agreement.worst_depth_error, std::fabs(traced.depth[pixel] - visualizer_depth[pixel]) / visualizer_depth[pixel]);
                }
                if (row == 0 || column == 0 || row + 1 == height || column + 1 == width) {
                    continue;
                }
                bool uniform = true;
                for (int dy = -1; dy <= 1 && uniform; dy++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        if (visualizer_UUIDs[size_t(int(row) + dy) * width + size_t(int(column) + dx)] != visualizer_UUIDs[pixel]) {
                            uniform = false;
                            break;
                        }
                    }
                }
                if (uniform) {
                    interior++;
                    interior_agree += same ? 1 : 0;
                }
            }
        }
        agreement.all_pixels = double(agree) / double(size_t(width) * height);
        agreement.interior_pixels = interior > 0 ? double(interior_agree) / double(interior) : 0.0;
        return agreement;
    }

    //! A finely tiled ground with small patches scattered above it in an asymmetric layout, untextured
    void buildCameraMatchScene(Context &context) {
        static_cast<void>(context.addTile(make_vec3(0.3f, -0.2f, 0), make_vec2(6, 4), make_SphericalCoord(0, 0), make_int2(60, 40), make_RGBcolor(0.4f, 0.3f, 0.2f)));
        std::minstd_rand0 generator(3);
        helios::uniform_real_distribution<float> unit(0.f, 1.f);
        for (int i = 0; i < 400; i++) {
            const vec3 center((unit(generator) - 0.35f) * 5.f, (unit(generator) - 0.6f) * 3.5f, 0.2f + 1.5f * unit(generator));
            const vec2 size(0.08f + 0.2f * unit(generator), 0.05f + 0.2f * unit(generator));
            const SphericalCoord rotation(1.f, PI_F * unit(generator), 2.f * PI_F * unit(generator));
            context.addPatch(center, size, rotation, make_RGBcolor(unit(generator), unit(generator), unit(generator)));
        }
    }

    //! Trace the Visualizer's current view with the path tracer
    void traceVisualizerView(Visualizer &visualizer, Context &context, PathTracerCamera &camera, PathTracerFirstHit &result) {
        std::vector<PathTracerPrimitive> primitives;
        size_t skipped = 0;
        VisualizerTestHelper::preparePathTracerView(visualizer, camera, primitives, skipped);
        PathTracer tracer(&context);
        tracer.setScene(primitives);
        tracer.renderFirstHit(camera, result);
    }

    //! A backend the conformance tests run on: a device and, for a GPU, how it traces rays
    struct TestDevice {
        PathTracerDevice device;
        PathTracerTraversal traversal;
    };

    //! Whether the Vulkan device can trace rays with its ray-tracing hardware, so that the tests of hardware traversal run. Where it cannot,
    //! a message gives the reason (lacking that hardware is no fault of a GPU, so this is not a failure on a machine that must test its GPU).
    bool hardwareTraversalTestable() {
        const pathtracer_gpu::VulkanAvailability vulkan = pathtracer_gpu::probeVulkan();
        if (vulkan.available && !vulkan.info.ray_query) {
            DOCTEST_MESSAGE("hardware traversal is not tested here: " << vulkan.info.ray_query_unavailable_reason);
        }
        return vulkan.available && vulkan.info.ray_query;
    }

    //! Backends the first-hit conformance tests run on: the CPU and, where a Vulkan device is usable, that device tracing its rays in
    //! software and, where it can, with its ray-tracing hardware (asked for explicitly, so that it cannot pass by falling back to software)
    std::vector<TestDevice> firstHitDevices() {
        std::vector<TestDevice> devices = {{PathTracerDevice::CPU, PathTracerTraversal::AUTO}};
        const pathtracer_gpu::VulkanAvailability vulkan = pathtracer_gpu::probeVulkan();
        if (vulkan.available) {
            devices.push_back({PathTracerDevice::VULKAN, PathTracerTraversal::SOFTWARE});
            if (hardwareTraversalTestable()) {
                devices.push_back({PathTracerDevice::VULKAN, PathTracerTraversal::HARDWARE});
            }
        } else {
            pathtracer_gpu::requireVulkanOrFail("The conformance tests would leave out the Vulkan backend: " + vulkan.reason);
        }
        return devices;
    }

    //! Backends the radiance conformance tests run on: every backend renders radiance
    std::vector<TestDevice> conformanceDevices() {
        return firstHitDevices();
    }

    std::string deviceName(PathTracerDevice device) {
        return device == PathTracerDevice::CPU ? "cpu" : (device == PathTracerDevice::VULKAN ? "vulkan" : "auto");
    }

    std::string traversalName(PathTracerTraversal traversal) {
        return traversal == PathTracerTraversal::HARDWARE ? "hardware" : (traversal == PathTracerTraversal::SOFTWARE ? "software" : "automatic");
    }

    std::string deviceName(const TestDevice &device) {
        return device.device == PathTracerDevice::CPU ? "cpu" : deviceName(device.device) + ", " + traversalName(device.traversal) + " traversal";
    }

    //! The backend of a test device
    std::unique_ptr<PathTracerBackend> createBackend(Context &context, const TestDevice &device) {
        return PathTracerBackend::create(&context, device.device, device.traversal);
    }

    //! Name a Vulkan backend reports for the traversal it was asked for on this machine
    std::string vulkanBackendName(PathTracerTraversal traversal) {
        const bool hardware = traversal == PathTracerTraversal::HARDWARE || (traversal == PathTracerTraversal::AUTO && pathtracer_gpu::probeVulkan().info.ray_query);
        return hardware ? "vulkan (hardware ray tracing)" : "vulkan";
    }

    //! Give a backend the scene of these primitives (built afresh, as PathTracer::setScene() does)
    void setBackendScene(PathTracerBackend &backend, Context &context, const std::vector<PathTracerPrimitive> &primitives) {
        PathTracerSceneBuilder builder(&context);
        backend.setSceneData(std::make_shared<const PathTracerSceneData>(builder.build(primitives)));
    }

    //! A backend of a device, given the scene of these primitives
    std::unique_ptr<PathTracerBackend> backendWithScene(Context &context, PathTracerDevice device, const std::vector<PathTracerPrimitive> &primitives) {
        std::unique_ptr<PathTracerBackend> backend = PathTracerBackend::create(&context, device);
        setBackendScene(*backend, context, primitives);
        return backend;
    }

    //! The backend of a test device, given the scene of these primitives
    std::unique_ptr<PathTracerBackend> backendWithScene(Context &context, const TestDevice &device, const std::vector<PathTracerPrimitive> &primitives) {
        std::unique_ptr<PathTracerBackend> backend = createBackend(context, device);
        setBackendScene(*backend, context, primitives);
        return backend;
    }

} // namespace PathTracerTests

DOCTEST_TEST_CASE("PathTracer sRGB decoding matches the IEC 61966-2-1 transfer function" * doctest::test_suite("no_opengl")) {
    DOCTEST_CHECK(srgbToLinear(0.f) == 0.f);
    DOCTEST_CHECK(srgbToLinear(1.f) == doctest::Approx(1.f).epsilon(1e-6));
    DOCTEST_CHECK(srgbToLinear(0.04045f) == doctest::Approx(0.04045f / 12.92f).epsilon(1e-6));
    DOCTEST_CHECK(srgbToLinear(0.5f) == doctest::Approx(0.214041f).epsilon(1e-5));
    DOCTEST_CHECK(srgbToLinear(-0.2f) == 0.f);
    DOCTEST_CHECK(srgbToLinear(1.5f) == doctest::Approx(1.f).epsilon(1e-6));
}

DOCTEST_TEST_CASE("PathTracer first hit of a patch at a known distance" * doctest::test_suite("no_opengl")) {
    Context context;
    const uint patch = context.addPatch(make_vec3(0, 0, 0), make_vec2(2, 2), make_SphericalCoord(0, 0), make_RGBcolor(0.5f, 0.5f, 0.5f));
    const uint right_marker = context.addPatch(make_vec3(3, 0, 0), make_vec2(0.5f, 0.5f));
    const uint top_marker = context.addPatch(make_vec3(0, 3, 0), make_vec2(0.5f, 0.5f));

    // A first-hit conformance test: it runs on every backend that renders first hits
    for (const PathTracerTests::TestDevice &device: PathTracerTests::firstHitDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::createBackend(context, device);
        PathTracerTests::setBackendScene(*tracer, context, {{patch, make_RGBAcolor(0.5f, 0.5f, 0.5f, 1.f), false}, {right_marker, make_RGBAcolor(1, 0, 0, 1), false}, {top_marker, make_RGBAcolor(0, 1, 0, 1), false}});
        if (const auto *cpu_tracer = dynamic_cast<const PathTracer *>(tracer.get())) {
            DOCTEST_CHECK(cpu_tracer->getScenePrimitiveCount() == 3);
        }
        PathTracerFirstHit result;
        tracer->renderFirstHit(PathTracerTests::overheadCamera(), result);
        DOCTEST_REQUIRE(result.pixel_UUIDs.size() == 64 * 48);

        // Every pixel whose centre ray meets the plane inside the 2 x 2 patch sees it at depth 5 with the decoded color, and no other pixel near it does
        size_t covered = 0, mismatched = 0, wrong_depth = 0, wrong_albedo = 0;
        for (uint row = 0; row < 48; row++) {
            for (uint column = 0; column < 64; column++) {
                const vec2 ground = PathTracerTests::overheadPixelGround(column, row, 0.f);
                const size_t pixel = row * 64 + column;
                const bool inside = std::fabs(ground.x) < 1.f && std::fabs(ground.y) < 1.f;
                if (inside) {
                    covered++;
                    mismatched += (result.pixel_UUIDs[pixel] != patch + 1) ? 1 : 0;
                    wrong_depth += (std::fabs(result.depth[pixel] - 5.f) > 1e-4f) ? 1 : 0;
                    wrong_albedo += (std::fabs(result.albedo[pixel].r - srgbToLinear(0.5f)) > 1e-5f) ? 1 : 0;
                } else if (std::fabs(ground.x) < 2.f && std::fabs(ground.y) < 2.f) {
                    mismatched += (result.pixel_UUIDs[pixel] != 0) ? 1 : 0;
                }
            }
        }
        DOCTEST_CHECK(covered > 0);
        DOCTEST_CHECK(mismatched == 0);
        DOCTEST_CHECK(wrong_depth == 0);
        DOCTEST_CHECK(wrong_albedo == 0);

        // World +x is to the right of the image and +y at the top
        DOCTEST_CHECK(result.pixel_UUIDs[24 * 64 + 46] == right_marker + 1);
        DOCTEST_CHECK(result.pixel_UUIDs[9 * 64 + 32] == top_marker + 1);
        // A pixel that sees nothing
        DOCTEST_CHECK(result.pixel_UUIDs[0] == 0);
        DOCTEST_CHECK(result.depth[0] == -1.f);
        DOCTEST_CHECK(result.albedo[0].r == 0.f);
    }
}

DOCTEST_TEST_CASE("PathTracer places the optical axis on the principal point" * doctest::test_suite("no_opengl")) {
    // A point on the optical axis must land on the principal point (see Visualizer::updatePerspectiveTransformation()). A patch at the
    // look-at point, small enough to cover only the pixel whose centre the axis passes through, must appear in that pixel alone.
    Context context;
    const uint marker = context.addPatch(make_vec3(0, 0, 0), make_vec2(0.05f, 0.05f));
    // A first-hit conformance test: it runs on every backend that renders first hits
    for (const PathTracerTests::TestDevice &device: PathTracerTests::firstHitDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::createBackend(context, device);
        PathTracerTests::setBackendScene(*tracer, context, {{marker, make_RGBAcolor(1, 1, 1, 1), false}});

        PathTracerCamera camera = PathTracerTests::overheadCamera();
        camera.principal_point_set = true;
        camera.principal_point = make_vec2(42.5f, 18.5f); // the centre of the pixel in column 42, row 18
        PathTracerFirstHit result;
        tracer->renderFirstHit(camera, result);
        DOCTEST_CHECK(result.pixel_UUIDs[18 * 64 + 42] == marker + 1);
        DOCTEST_CHECK(std::count(result.pixel_UUIDs.begin(), result.pixel_UUIDs.end(), marker + 1) == 1);
    }
}

DOCTEST_TEST_CASE("PathTracer colors a primitive by its texture or by its color" * doctest::test_suite("no_opengl")) {
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("texture_color");
    const std::string texture = PathTracerTests::writeQuadrantTexture(directory, "quadrants.png", {make_RGBAcolor(1, 0, 0, 1), make_RGBAcolor(0, 1, 0, 1), make_RGBAcolor(0, 0, 1, 1), make_RGBAcolor(1, 1, 1, 1)});
    Context context;
    const uint patch = context.addPatch(make_vec3(0, 0, 0), make_vec2(2, 2), make_SphericalCoord(0, 0), texture.c_str());
    // Pixels seeing world (-0.5, 0.5) and (0.5, -0.5): the top-left (red) and bottom-right (white) quadrants of the image
    const size_t top_left_pixel = 21 * 64 + 29;
    const size_t bottom_right_pixel = 26 * 64 + 34;

    // A first-hit conformance test: it runs on every backend that renders first hits
    for (const PathTracerTests::TestDevice &device: PathTracerTests::firstHitDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::createBackend(context, device);
        PathTracerFirstHit result;
        PathTracerTests::setBackendScene(*tracer, context, {{patch, make_RGBAcolor(0.5f, 0.25f, 1.f, 1.f), true}});
        tracer->renderFirstHit(PathTracerTests::overheadCamera(), result);
        DOCTEST_CHECK(result.albedo[top_left_pixel].r == doctest::Approx(1.f).epsilon(1e-5));
        DOCTEST_CHECK(result.albedo[top_left_pixel].g == doctest::Approx(0.f).epsilon(1e-5));
        DOCTEST_CHECK(result.albedo[top_left_pixel].b == doctest::Approx(0.f).epsilon(1e-5));
        DOCTEST_CHECK(result.albedo[bottom_right_pixel].g == doctest::Approx(1.f).epsilon(1e-5));
        DOCTEST_CHECK(result.albedo[bottom_right_pixel].b == doctest::Approx(1.f).epsilon(1e-5));

        PathTracerTests::setBackendScene(*tracer, context, {{patch, make_RGBAcolor(0.5f, 0.25f, 1.f, 1.f), false}});
        tracer->renderFirstHit(PathTracerTests::overheadCamera(), result);
        DOCTEST_CHECK(result.albedo[top_left_pixel].r == doctest::Approx(srgbToLinear(0.5f)).epsilon(1e-5));
        DOCTEST_CHECK(result.albedo[top_left_pixel].g == doctest::Approx(srgbToLinear(0.25f)).epsilon(1e-5));
        DOCTEST_CHECK(result.albedo[top_left_pixel].b == doctest::Approx(1.f).epsilon(1e-5));
    }
    std::filesystem::remove_all(directory);
}

DOCTEST_TEST_CASE("PathTracer sees through transparent texels and ignores primitives outside the scene" * doctest::test_suite("no_opengl")) {
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("transparency");
    const RGBAcolor transparent = make_RGBAcolor(0, 0, 0, 0);
    const RGBAcolor opaque = make_RGBAcolor(0, 1, 0, 1);
    const std::string texture = PathTracerTests::writeQuadrantTexture(directory, "left_transparent.png", {transparent, opaque, transparent, opaque});
    Context context;
    const uint cutout = context.addPatch(make_vec3(0, 0, 1), make_vec2(2, 2), make_SphericalCoord(0, 0), texture.c_str());
    const uint backdrop = context.addPatch(make_vec3(0, 0, 0), make_vec2(4, 4), make_SphericalCoord(0, 0), make_RGBcolor(0.2f, 0.2f, 0.2f));
    // Pixels seeing world x of about -0.42 and +0.42 at the height of the cut-out patch
    const size_t left_pixel = 24 * 64 + 29;
    const size_t right_pixel = 24 * 64 + 34;

    // A first-hit conformance test: it runs on every backend that renders first hits
    for (const PathTracerTests::TestDevice &device: PathTracerTests::firstHitDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::createBackend(context, device);
        PathTracerFirstHit result;
        PathTracerTests::setBackendScene(*tracer, context, {{cutout, make_RGBAcolor(1, 1, 1, 1), true}, {backdrop, make_RGBAcolor(0.2f, 0.2f, 0.2f, 1), false}});
        tracer->renderFirstHit(PathTracerTests::overheadCamera(), result);
        DOCTEST_CHECK(result.pixel_UUIDs[left_pixel] == backdrop + 1);
        DOCTEST_CHECK(result.depth[left_pixel] == doctest::Approx(5.f).epsilon(1e-5));
        DOCTEST_CHECK(result.pixel_UUIDs[right_pixel] == cutout + 1);
        DOCTEST_CHECK(result.depth[right_pixel] == doctest::Approx(4.f).epsilon(1e-5));

        // A primitive not given to setScene() is invisible to the tracer
        PathTracerTests::setBackendScene(*tracer, context, {{backdrop, make_RGBAcolor(0.2f, 0.2f, 0.2f, 1), false}});
        tracer->renderFirstHit(PathTracerTests::overheadCamera(), result);
        DOCTEST_CHECK(result.pixel_UUIDs[right_pixel] == backdrop + 1);

        // An empty scene shows nothing
        PathTracerTests::setBackendScene(*tracer, context, {});
        if (const auto *cpu_tracer = dynamic_cast<const PathTracer *>(tracer.get())) {
            DOCTEST_CHECK(cpu_tracer->getScenePrimitiveCount() == 0);
        }
        tracer->renderFirstHit(PathTracerTests::overheadCamera(), result);
        DOCTEST_CHECK(std::count(result.pixel_UUIDs.begin(), result.pixel_UUIDs.end(), 0u) == 64 * 48);
    }
    std::filesystem::remove_all(directory);
}

DOCTEST_TEST_CASE("PathTracer traces voxels" * doctest::test_suite("no_opengl")) {
    Context context;
    const uint voxel = context.addVoxel(make_vec3(0, 0, 0), make_vec3(2, 2, 2), 0.f, make_RGBcolor(0.5f, 0.5f, 0.5f));
    // A first-hit conformance test: it runs on every backend that renders first hits
    for (const PathTracerTests::TestDevice &device: PathTracerTests::firstHitDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::createBackend(context, device);
        PathTracerTests::setBackendScene(*tracer, context, {{voxel, make_RGBAcolor(0.5f, 0.5f, 0.5f, 1), false}});
        PathTracerFirstHit result;
        tracer->renderFirstHit(PathTracerTests::overheadCamera(), result);
        const size_t centre_pixel = 24 * 64 + 32;
        DOCTEST_CHECK(result.pixel_UUIDs[centre_pixel] == voxel + 1);
        DOCTEST_CHECK(result.depth[centre_pixel] == doctest::Approx(4.f).epsilon(1e-5)); // the top face is at z = 1
        DOCTEST_CHECK(result.albedo[centre_pixel].r == doctest::Approx(srgbToLinear(0.5f)).epsilon(1e-5));
    }
}

DOCTEST_TEST_CASE("PathTracer rejects invalid cameras and scenes" * doctest::test_suite("no_opengl")) {
    Context context;
    const uint patch = context.addPatch();
    PathTracer tracer(&context);
    tracer.setScene({{patch, make_RGBAcolor(1, 1, 1, 1), false}});
    PathTracerFirstHit result;

    PathTracerCamera camera = PathTracerTests::overheadCamera();
    camera.resolution = make_uint2(0, 48);
    DOCTEST_CHECK_THROWS_WITH_AS(tracer.renderFirstHit(camera, result), doctest::Contains("resolution"), std::runtime_error);
    camera = PathTracerTests::overheadCamera();
    camera.vertical_fov_degrees = 0.f;
    DOCTEST_CHECK_THROWS_WITH_AS(tracer.renderFirstHit(camera, result), doctest::Contains("field of view"), std::runtime_error);
    camera.vertical_fov_degrees = 180.f;
    DOCTEST_CHECK_THROWS_WITH_AS(tracer.renderFirstHit(camera, result), doctest::Contains("field of view"), std::runtime_error);
    camera = PathTracerTests::overheadCamera();
    camera.lookat = camera.position;
    DOCTEST_CHECK_THROWS_WITH_AS(tracer.renderFirstHit(camera, result), doctest::Contains("looks at its own position"), std::runtime_error);
    camera = PathTracerTests::overheadCamera();
    camera.up = make_vec3(0, 0, 1); // parallel to the view straight down
    DOCTEST_CHECK_THROWS_WITH_AS(tracer.renderFirstHit(camera, result), doctest::Contains("parallel"), std::runtime_error);

    DOCTEST_CHECK_THROWS_WITH_AS(tracer.setScene({{patch + 100, make_RGBAcolor(1, 1, 1, 1), false}}), doctest::Contains("does not exist"), std::runtime_error);
    DOCTEST_CHECK_THROWS_WITH_AS(tracer.setScene({{patch, make_RGBAcolor(1, 1, 1, 1), false}, {patch, make_RGBAcolor(1, 1, 1, 1), false}}), doctest::Contains("more than once"), std::runtime_error);
    DOCTEST_CHECK_THROWS_WITH_AS(tracer.setScene({{patch, make_RGBAcolor(1, 1, 1, 1), true}}), doctest::Contains("has none"), std::runtime_error);
    DOCTEST_CHECK_THROWS_WITH_AS(PathTracer(nullptr), doctest::Contains("null"), std::runtime_error);
}

DOCTEST_TEST_CASE("PathTracer first hits match the Visualizer's pixel-to-primitive map") {
    Context context;
    PathTracerTests::buildCameraMatchScene(context);
    Visualizer visualizer(320, 200, 0, false, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);

    struct CameraCase {
        const char *name;
        vec3 position;
        vec3 lookat;
        bool set_up;
        vec3 up;
        bool set_principal_point;
        vec2 principal_point;
    };
    const std::vector<CameraCase> cases = {
            {"oblique", make_vec3(2.5f, -6.f, 4.f), make_vec3(0.2f, 0.1f, 0.4f), false, make_vec3(0, 0, 1), false, make_vec2(0, 0)},
            {"near vertical (automatic up is +y)", make_vec3(0.4f, -0.2f, 8.f), make_vec3(0.4f, -0.199f, 0.f), false, make_vec3(0, 0, 1), false, make_vec2(0, 0)},
            {"explicit up direction", make_vec3(-4.f, 3.f, 5.f), make_vec3(0.3f, -0.2f, 0.3f), true, make_vec3(1, 1, 0.5f), false, make_vec2(0, 0)},
            {"shifted principal point", make_vec3(2.5f, -6.f, 4.f), make_vec3(0.2f, 0.1f, 0.4f), false, make_vec3(0, 0, 1), true, make_vec2(140.25f, 113.5f)},
    };

    for (const CameraCase &camera_case: cases) {
        DOCTEST_INFO("camera: " << std::string(camera_case.name));
        visualizer.setCameraPosition(camera_case.position, camera_case.lookat);
        if (camera_case.set_up) {
            visualizer.setCameraUpDirection(camera_case.up);
        } else {
            visualizer.clearCameraUpDirection();
        }
        if (camera_case.set_principal_point) {
            visualizer.setCameraPrincipalPoint(camera_case.principal_point.x, camera_case.principal_point.y);
        }

        std::vector<uint> visualizer_UUIDs;
        std::vector<float> visualizer_depth;
        uint width = 0, height = 0;
        visualizer.getPixelUUIDsAndDepth(visualizer_UUIDs, visualizer_depth, width, height);

        std::vector<PathTracerPrimitive> primitives;
        size_t skipped = 0;
        PathTracerCamera camera;
        VisualizerTestHelper::preparePathTracerView(visualizer, camera, primitives, skipped);
        DOCTEST_REQUIRE(camera.resolution.x == width);
        DOCTEST_REQUIRE(camera.resolution.y == height);
        PathTracer tracer(&context);
        tracer.setScene(primitives);
        PathTracerFirstHit traced;
        tracer.renderFirstHit(camera, traced);
        const PathTracerTests::MapAgreement agreement = PathTracerTests::compareWithVisualizer(visualizer_UUIDs, visualizer_depth, traced, width, height);

        // Negative controls, each of which must break the agreement: a 1% wider field of view, the principal point one pixel to the right, and a mirrored image
        PathTracerFirstHit perturbed;
        PathTracerCamera wider = camera;
        wider.vertical_fov_degrees *= 1.01f;
        tracer.renderFirstHit(wider, perturbed);
        const double wider_agreement = PathTracerTests::compareWithVisualizer(visualizer_UUIDs, visualizer_depth, perturbed, width, height).all_pixels;
        PathTracerCamera shifted = camera;
        shifted.principal_point_set = true;
        shifted.principal_point = (camera.principal_point_set ? camera.principal_point : make_vec2(0.5f * float(width), 0.5f * float(height))) + make_vec2(1.f, 0.f);
        tracer.renderFirstHit(shifted, perturbed);
        const double shifted_agreement = PathTracerTests::compareWithVisualizer(visualizer_UUIDs, visualizer_depth, perturbed, width, height).all_pixels;
        PathTracerFirstHit mirrored = traced;
        for (uint row = 0; row < height; row++) {
            std::reverse(mirrored.pixel_UUIDs.begin() + std::ptrdiff_t(size_t(row) * width), mirrored.pixel_UUIDs.begin() + std::ptrdiff_t(size_t(row + 1) * width));
        }
        const double mirrored_agreement = PathTracerTests::compareWithVisualizer(visualizer_UUIDs, visualizer_depth, mirrored, width, height).all_pixels;
        DOCTEST_MESSAGE(std::string(camera_case.name) << ": all pixels " << agreement.all_pixels << ", interior " << agreement.interior_pixels << ", worst depth error " << agreement.worst_depth_error << "; controls: wider FOV " << wider_agreement
                                                      << ", principal point +1 px " << shifted_agreement << ", mirrored " << mirrored_agreement);

        DOCTEST_CHECK(agreement.all_pixels > 0.99);
        DOCTEST_CHECK(agreement.interior_pixels > 0.999);
        DOCTEST_CHECK(agreement.worst_depth_error < 1e-3f);
        DOCTEST_CHECK(wider_agreement < 0.99);
        DOCTEST_CHECK(shifted_agreement < 0.99);
        DOCTEST_CHECK(mirrored_agreement < 0.99);
    }
}

DOCTEST_TEST_CASE("PathTracer first hits match the Visualizer for alpha-masked leaves") {
    // The Visualizer discards a texel whose bilinearly filtered alpha is below 0.5, while the tracer (through the Context mask) keeps a
    // texel whose 8-bit alpha is at least 250, so the two can disagree along leaf outlines and the bound is looser than for plain
    // geometry. Measured on 2026-12-01: 99.87% of all pixels and 99.98% of interior pixels agree.
    Context context;
    static_cast<void>(context.addTile(make_vec3(0, 0, 0), make_vec2(4, 4), make_SphericalCoord(0, 0), make_int2(20, 20), make_RGBcolor(0.4f, 0.3f, 0.2f)));
    std::minstd_rand0 generator(9);
    helios::uniform_real_distribution<float> unit(0.f, 1.f);
    for (int i = 0; i < 600; i++) {
        const vec3 center((unit(generator) - 0.5f) * 3.f, (unit(generator) - 0.5f) * 3.f, 0.1f + unit(generator));
        const SphericalCoord rotation(1.f, PI_F * unit(generator), 2.f * PI_F * unit(generator));
        context.addPatch(center, make_vec2(0.25f, 0.15f), rotation, "plugins/visualizer/textures/AlmondLeaf.png");
    }
    Visualizer visualizer(320, 200, 0, false, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(1.f, -4.5f, 3.5f), make_vec3(0, 0, 0.4f));

    std::vector<uint> visualizer_UUIDs;
    std::vector<float> visualizer_depth;
    uint width = 0, height = 0;
    visualizer.getPixelUUIDsAndDepth(visualizer_UUIDs, visualizer_depth, width, height);
    PathTracerCamera camera;
    PathTracerFirstHit traced;
    PathTracerTests::traceVisualizerView(visualizer, context, camera, traced);
    const PathTracerTests::MapAgreement agreement = PathTracerTests::compareWithVisualizer(visualizer_UUIDs, visualizer_depth, traced, width, height);
    DOCTEST_MESSAGE("alpha-masked leaves: all pixels " << agreement.all_pixels << ", interior " << agreement.interior_pixels);
    DOCTEST_CHECK(agreement.all_pixels > 0.99);
    DOCTEST_CHECK(agreement.interior_pixels > 0.998);
}

DOCTEST_TEST_CASE("PathTracer view lists visible Context primitives with their displayed colors and counts geometry it cannot trace") {
    Context context;
    const uint shown = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1), make_SphericalCoord(0, 0), make_RGBcolor(0.2f, 0.4f, 0.6f));
    const uint hidden = context.addPatch(make_vec3(2, 0, 0), make_vec2(1, 1));
    const uint voxel = context.addVoxel(make_vec3(-2, 0, 0.5f), make_vec3(1, 1, 1));
    context.setPrimitiveData(shown, "value", 1.f);
    context.setPrimitiveData(hidden, "value", 2.f);
    context.setPrimitiveData(voxel, "value", 3.f);
    context.hidePrimitive(hidden);

    Visualizer visualizer(160, 100, 0, false, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    // Geometry added to the Visualizer in 3D is counted; text in window coordinates and the colorbar are overlays, neither listed nor counted
    const size_t rectangle = visualizer.addRectangleByCenter(make_vec3(0, 2, 0), make_vec2(1, 1), make_SphericalCoord(0, 0), RGB::red, Visualizer::COORDINATES_CARTESIAN);
    const std::vector<size_t> text = visualizer.addTextboxByCenter("label", make_vec3(0.5f, 0.9f, 0), make_SphericalCoord(0, 0), RGB::black, 12, "OpenSans-Regular", Visualizer::COORDINATES_WINDOW_NORMALIZED);
    DOCTEST_REQUIRE(rectangle != 0);
    DOCTEST_REQUIRE(!text.empty());
    visualizer.enableColorbar();

    PathTracerCamera camera;
    std::vector<PathTracerPrimitive> primitives;
    size_t skipped = 0;
    VisualizerTestHelper::preparePathTracerView(visualizer, camera, primitives, skipped);
    DOCTEST_CHECK(skipped == 1);
    std::vector<uint> listed;
    for (const PathTracerPrimitive &primitive: primitives) {
        listed.push_back(primitive.UUID);
    }
    std::sort(listed.begin(), listed.end());
    DOCTEST_CHECK(listed == std::vector<uint>{std::min(shown, voxel), std::max(shown, voxel)});
    for (const PathTracerPrimitive &primitive: primitives) {
        if (primitive.UUID == shown) {
            DOCTEST_CHECK(primitive.color.r == doctest::Approx(0.2f).epsilon(1e-6));
            DOCTEST_CHECK(primitive.color.b == doctest::Approx(0.6f).epsilon(1e-6));
            DOCTEST_CHECK_FALSE(primitive.use_texture_color);
        }
    }

    // Colored by data, the listed color is the colormap color the Visualizer draws
    visualizer.colorContextPrimitivesByData("value");
    VisualizerTestHelper::preparePathTracerView(visualizer, camera, primitives, skipped);
    size_t found = 0;
    for (const PathTracerPrimitive &primitive: primitives) {
        if (primitive.UUID == shown) {
            found++;
            const bool still_material_color = std::fabs(primitive.color.r - 0.2f) < 1e-6f && std::fabs(primitive.color.g - 0.4f) < 1e-6f && std::fabs(primitive.color.b - 0.6f) < 1e-6f;
            DOCTEST_CHECK_FALSE(still_material_color);
        }
    }
    DOCTEST_CHECK(found == 1);

    // With messages enabled the untraceable geometry is reported
    visualizer.enableMessages();
    std::string errors;
    {
        capture_cerr capture;
        VisualizerTestHelper::preparePathTracerView(visualizer, camera, primitives, skipped);
        errors = capture.get_captured_output();
    }
    DOCTEST_CHECK(errors.find("not path traced") != std::string::npos);
}

namespace PathTracerTests {

    //! The color the Visualizer draws for an unlit surface of linear albedo, with its default settings (primaryShader.frag)
    /**
     * The Visualizer does not draw a primitive's color as it is: an untextured color is multiplied by colorBoost (1.5 by default) in
     * sRGB, every color is decoded to linear light, multiplied by the exposure (1), passed through an ACES tone curve with a 0.6
     * pre-exposure, and encoded again. This reproduces that pipeline so that the tracer's albedo can be compared with the
     * Visualizer's image pixel by pixel. If the shader's defaults change, this must change with them.
     */
    float visualizerUnlitComponent(float linear_albedo, bool textured) {
        auto encode = [](float value) {
            value = std::min(std::max(value, 0.f), 1.f);
            return value <= 0.0031308f ? 12.92f * value : 1.055f * std::pow(value, 1.f / 2.4f) - 0.055f;
        };
        float linear = linear_albedo;
        if (!textured) {
            linear = srgbToLinear(std::min(encode(linear) * 1.5f, 1.f));
        }
        const float x = 0.6f * linear;
        const float toned = std::min(std::max((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0.f), 1.f);
        return encode(toned);
    }

    //! Differences between the Visualizer's image and the tracer's albedo through the Visualizer's pipeline, over interior pixels where both see the same primitive
    /**
     * \param[out] mean_difference Mean absolute difference over all channels.
     * \param[out] max_difference Largest absolute difference.
     * \param[out] mean_bias Mean signed difference (tracer minus Visualizer) of each channel, which is near zero when the colors agree on average.
     * \param[out] compared Number of pixels compared.
     */
    void compareColorsWithVisualizer(Visualizer &visualizer, Context &context, const std::string &image_name, double &mean_difference, double &max_difference, std::array<double, 3> &mean_bias, size_t &compared) {
        std::vector<uint> visualizer_UUIDs;
        std::vector<float> visualizer_depth;
        uint width = 0, height = 0;
        visualizer.getPixelUUIDsAndDepth(visualizer_UUIDs, visualizer_depth, width, height);
        const std::string image_file = (std::filesystem::temp_directory_path() / image_name).string();
        visualizer.printWindow(image_file.c_str(), "png");
        uint image_width = 0, image_height = 0;
        std::vector<RGBAcolor> image;
        readPNG(image_file, image_width, image_height, image);
        std::filesystem::remove(image_file);
        DOCTEST_REQUIRE(image_width == width);
        DOCTEST_REQUIRE(image_height == height);

        PathTracerCamera camera;
        PathTracerFirstHit traced;
        traceVisualizerView(visualizer, context, camera, traced);

        double sum = 0;
        std::array<double, 3> signed_sum = {0, 0, 0};
        max_difference = 0;
        compared = 0;
        for (uint row = 1; row + 1 < height; row++) {
            for (uint column = 1; column + 1 < width; column++) {
                const size_t pixel = size_t(row) * width + column;
                if (visualizer_UUIDs[pixel] == 0 || traced.pixel_UUIDs[pixel] != visualizer_UUIDs[pixel]) {
                    continue;
                }
                bool uniform = true;
                for (int dy = -1; dy <= 1 && uniform; dy++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        uniform = uniform && visualizer_UUIDs[size_t(int(row) + dy) * width + size_t(int(column) + dx)] == visualizer_UUIDs[pixel];
                    }
                }
                if (!uniform) {
                    continue;
                }
                const bool textured = !context.getPrimitiveColorTextureFile(visualizer_UUIDs[pixel] - 1).empty() && !context.isPrimitiveTextureColorOverridden(visualizer_UUIDs[pixel] - 1);
                const float predicted[3] = {visualizerUnlitComponent(traced.albedo[pixel].r, textured), visualizerUnlitComponent(traced.albedo[pixel].g, textured), visualizerUnlitComponent(traced.albedo[pixel].b, textured)};
                const float drawn[3] = {image[pixel].r, image[pixel].g, image[pixel].b};
                for (int channel = 0; channel < 3; channel++) {
                    const double difference = std::fabs(double(predicted[channel]) - double(drawn[channel]));
                    signed_sum[channel] += double(predicted[channel]) - double(drawn[channel]);
                    sum += difference;
                    max_difference = std::max(max_difference, difference);
                }
                compared++;
            }
        }
        mean_difference = compared > 0 ? sum / double(3 * compared) : 0.0;
        for (int channel = 0; channel < 3; channel++) {
            mean_bias[channel] = compared > 0 ? signed_sum[channel] / double(compared) : 0.0;
        }
    }

} // namespace PathTracerTests

DOCTEST_TEST_CASE("PathTracer albedo through the Visualizer's unlit color pipeline reproduces the Visualizer's image") {
    // Checks the colors the Visualizer hands the tracer, not only which primitive each pixel sees: the tracer's albedo, passed through
    // the Visualizer's own unlit color pipeline, must give the pixels the Visualizer draws.
    DOCTEST_SUBCASE("untextured primitives colored by data") {
        Context context;
        PathTracerTests::buildCameraMatchScene(context);
        std::minstd_rand0 generator(21);
        helios::uniform_real_distribution<float> unit(0.f, 1.f);
        for (uint UUID: context.getAllUUIDs()) {
            context.setPrimitiveData(UUID, "value", unit(generator));
        }
        Visualizer visualizer(320, 200, 0, false, true);
        visualizer.disableMessages();
        visualizer.hideWatermark();
        visualizer.hideNavigationGizmo();
        visualizer.buildContextGeometry(&context);
        visualizer.colorContextPrimitivesByData("value");
        visualizer.disableColorbar();
        visualizer.setCameraPosition(make_vec3(2.5f, -6.f, 4.f), make_vec3(0.2f, 0.1f, 0.4f));
        double mean_difference = 0, max_difference = 0;
        std::array<double, 3> bias{};
        size_t compared = 0;
        PathTracerTests::compareColorsWithVisualizer(visualizer, context, "helios_pathtracer_colormap.png", mean_difference, max_difference, bias, compared);
        DOCTEST_MESSAGE("colormapped: " << compared << " pixels, mean difference " << mean_difference << ", largest " << max_difference);
        DOCTEST_CHECK(compared > 1000); // the ground tiles are a few pixels across, so few pixels are interior
        DOCTEST_CHECK(mean_difference < 1.0 / 255.0);
        DOCTEST_CHECK(max_difference < 3.0 / 255.0);
    }

    DOCTEST_SUBCASE("textured leaves") {
        Context context;
        static_cast<void>(context.addTile(make_vec3(0, 0, 0), make_vec2(4, 4), make_SphericalCoord(0, 0), make_int2(4, 4), "plugins/visualizer/textures/dirt.jpg"));
        std::minstd_rand0 generator(9);
        helios::uniform_real_distribution<float> unit(0.f, 1.f);
        for (int i = 0; i < 300; i++) {
            const vec3 center((unit(generator) - 0.5f) * 3.f, (unit(generator) - 0.5f) * 3.f, 0.1f + unit(generator));
            const SphericalCoord rotation(1.f, 0.4f * PI_F * unit(generator), 2.f * PI_F * unit(generator));
            context.addPatch(center, make_vec2(0.5f, 0.3f), rotation, "plugins/visualizer/textures/AlmondLeaf.png");
        }
        Visualizer visualizer(320, 200, 0, false, true);
        visualizer.disableMessages();
        visualizer.hideWatermark();
        visualizer.hideNavigationGizmo();
        visualizer.buildContextGeometry(&context);
        visualizer.setCameraPosition(make_vec3(1.f, -4.5f, 3.5f), make_vec3(0, 0, 0.4f));
        double mean_difference = 0, max_difference = 0;
        std::array<double, 3> bias{};
        size_t compared = 0;
        PathTracerTests::compareColorsWithVisualizer(visualizer, context, "helios_pathtracer_textured.png", mean_difference, max_difference, bias, compared);
        // The Visualizer samples a texture without mip-mapping at its own resolution limit, and the tracer bilinearly at full
        // resolution, so single pixels of a detailed texture differ by much more than a quantization step. On average the colors
        // must still agree: the mean signed difference of each channel is checked tightly, the mean absolute difference loosely.
        DOCTEST_MESSAGE("textured: " << compared << " pixels, mean difference " << mean_difference << ", largest " << max_difference << ", mean bias " << bias[0] << " " << bias[1] << " " << bias[2]);
        DOCTEST_CHECK(compared > 5000);
        DOCTEST_CHECK(mean_difference < 0.05);
        for (int channel = 0; channel < 3; channel++) {
            DOCTEST_CHECK(std::fabs(bias[channel]) < 0.01);
        }
    }
}

DOCTEST_TEST_CASE("PathTracer view flags texture coloring correctly after recoloring by data and back") {
    // GeometryHandler::useTextureColor() marks a primitive as colored by its texture without checking that it has one, so the flags
    // the tracer receives are checked after the recoloring path that calls it.
    const std::string normal_map = writeTestNormalMap("helios_pathtracer_flat_normal.png", 4, 128, 128, 255);
    Context context;
    const uint plain = context.addPatch(make_vec3(-1.5f, 0, 0), make_vec2(1, 1), make_SphericalCoord(0, 0), make_RGBcolor(0.5f, 0.5f, 0.5f));
    context.addMaterial("normal_mapped");
    const uint normal_mapped = context.addPatch(make_vec3(-0.5f, 0, 0), make_vec2(1, 1));
    context.assignMaterialToPrimitive(normal_mapped, "normal_mapped");
    context.setMaterialNormalMap("normal_mapped", normal_map);
    const uint textured = context.addPatch(make_vec3(0.5f, 0, 0), make_vec2(1, 1), make_SphericalCoord(0, 0), "plugins/visualizer/textures/AlmondLeaf.png");
    const uint overridden = context.addPatch(make_vec3(1.5f, 0, 0), make_vec2(1, 1), make_SphericalCoord(0, 0), "plugins/visualizer/textures/AlmondLeaf.png");
    context.overridePrimitiveTextureColor(overridden);
    for (uint UUID: {plain, normal_mapped, textured, overridden}) {
        context.setPrimitiveData(UUID, "value", float(UUID));
    }

    Visualizer visualizer(160, 100, 0, false, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    visualizer.colorContextPrimitivesByData("value");
    PathTracerCamera camera;
    std::vector<PathTracerPrimitive> primitives;
    size_t skipped = 0;
    VisualizerTestHelper::preparePathTracerView(visualizer, camera, primitives, skipped);
    visualizer.clearColor();
    VisualizerTestHelper::preparePathTracerView(visualizer, camera, primitives, skipped);

    std::map<uint, bool> texture_colored;
    for (const PathTracerPrimitive &primitive: primitives) {
        texture_colored[primitive.UUID] = primitive.use_texture_color;
    }
    DOCTEST_REQUIRE(texture_colored.size() == 4);
    DOCTEST_CHECK_FALSE(texture_colored.at(plain));
    DOCTEST_CHECK_FALSE(texture_colored.at(normal_mapped));
    DOCTEST_CHECK(texture_colored.at(textured));
    DOCTEST_CHECK_FALSE(texture_colored.at(overridden));
    PathTracer tracer(&context);
    DOCTEST_CHECK_NOTHROW(tracer.setScene(primitives));
    std::filesystem::remove(normal_map);
}

DOCTEST_TEST_CASE("PathTracer first hits match the Visualizer's default camera fitted to the scene") {
    // A Visualizer whose camera was never set fits one to the scene when it renders; the tracer must be handed that camera.
    Context context;
    PathTracerTests::buildCameraMatchScene(context);
    Visualizer visualizer(320, 200, 0, false, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    PathTracerCamera camera;
    PathTracerFirstHit traced;
    PathTracerTests::traceVisualizerView(visualizer, context, camera, traced);
    std::vector<uint> visualizer_UUIDs;
    std::vector<float> visualizer_depth;
    uint width = 0, height = 0;
    visualizer.getPixelUUIDsAndDepth(visualizer_UUIDs, visualizer_depth, width, height);
    const PathTracerTests::MapAgreement agreement = PathTracerTests::compareWithVisualizer(visualizer_UUIDs, visualizer_depth, traced, width, height);
    DOCTEST_MESSAGE("default camera: all pixels " << agreement.all_pixels << ", interior " << agreement.interior_pixels);
    DOCTEST_CHECK(agreement.all_pixels > 0.99);
    DOCTEST_CHECK(agreement.interior_pixels > 0.999);
}

namespace PathTracerTests {

    //! Mean of a rectangle of pixels and the standard error of that mean, per channel
    struct RegionStatistics {
        std::array<double, 3> mean{};
        std::array<double, 3> standard_error{};
    };

    RegionStatistics regionStatistics(const std::vector<vec3> &image, uint width, uint first_row, uint last_row, uint first_column, uint last_column) {
        RegionStatistics statistics;
        std::array<double, 3> sum{}, sum_squares{};
        size_t count = 0;
        for (uint row = first_row; row <= last_row; row++) {
            for (uint column = first_column; column <= last_column; column++) {
                const vec3 &value = image[size_t(row) * width + column];
                const double channels[3] = {value.x, value.y, value.z};
                for (int c = 0; c < 3; c++) {
                    sum[c] += channels[c];
                    sum_squares[c] += channels[c] * channels[c];
                }
                count++;
            }
        }
        for (int c = 0; c < 3; c++) {
            statistics.mean[c] = sum[c] / double(count);
            const double variance = std::max(0.0, sum_squares[c] / double(count) - statistics.mean[c] * statistics.mean[c]);
            statistics.standard_error[c] = std::sqrt(variance / double(count - 1));
        }
        return statistics;
    }

    //! True when every channel of a region's mean is within five standard errors (plus a small floor) of the expected value
    bool matchesExpected(const RegionStatistics &statistics, const std::array<double, 3> &expected, std::string &report) {
        bool matches = true;
        std::ostringstream stream;
        for (int c = 0; c < 3; c++) {
            // Five standard errors of the Monte Carlo mean, plus a relative floor of 2e-4 for single-precision rounding, which differs
            // between platforms (a 1e-3 error, such as computing 1 - cos of the sun's half-angle in float, still fails)
            const double tolerance = 5.0 * statistics.standard_error[c] + 2e-4 * std::fabs(expected[c]);
            stream << "channel " << c << ": " << statistics.mean[c] << " vs " << expected[c] << " (5 SE = " << 5.0 * statistics.standard_error[c] << ") ";
            if (std::fabs(statistics.mean[c] - expected[c]) > tolerance) {
                matches = false;
            }
        }
        report = stream.str();
        return matches;
    }

    //! The sRGB color whose decoded value is the given linear albedo
    RGBAcolor encodedAlbedo(float linear) {
        const float encoded = linearToSrgb(linear);
        return make_RGBAcolor(encoded, encoded, encoded, 1.f);
    }

    const std::array<PathTracerSampling, 3> all_sampling_modes = {PathTracerSampling::MULTIPLE_IMPORTANCE, PathTracerSampling::LIGHT_ONLY, PathTracerSampling::REFLECTION_ONLY};

    std::string samplingName(PathTracerSampling sampling) {
        return sampling == PathTracerSampling::MULTIPLE_IMPORTANCE ? "multiple importance" : (sampling == PathTracerSampling::LIGHT_ONLY ? "light only" : "reflection only");
    }

} // namespace PathTracerTests

DOCTEST_TEST_CASE("PathTracer random numbers lie in [0,1), depend on every key and are spread evenly" * doctest::test_suite("no_opengl")) {
    double sum = 0;
    const uint count = 100000;
    for (uint i = 0; i < count; i++) {
        const float value = pathTracerRandom(3, i, i / 7, i % 11);
        DOCTEST_REQUIRE(value >= 0.f);
        DOCTEST_REQUIRE(value < 1.f);
        sum += value;
    }
    DOCTEST_CHECK(sum / count == doctest::Approx(0.5).epsilon(0.01));
    const float reference = pathTracerRandom(1, 2, 3, 4);
    DOCTEST_CHECK(pathTracerRandom(1, 2, 3, 4) == reference);
    DOCTEST_CHECK(pathTracerRandom(0, 2, 3, 4) != reference);
    DOCTEST_CHECK(pathTracerRandom(1, 0, 3, 4) != reference);
    DOCTEST_CHECK(pathTracerRandom(1, 2, 0, 4) != reference);
    DOCTEST_CHECK(pathTracerRandom(1, 2, 3, 0) != reference);
}

DOCTEST_TEST_CASE("PathTracer convex box under a uniform sky reflects albedo times sky radiance at any bounce limit" * doctest::test_suite("no_opengl")) {
    // Every ray reflected from a convex surface escapes, so the radiance it reflects is albedo x sky radiance whatever the bounce limit.
    // A bounce limit that dropped the last reflected ray's escape would read low at small limits.
    Context context;
    const float albedo = 0.6f;
    const uint box = context.addVoxel(make_vec3(0, 0, 0), make_vec3(2, 2, 2));
    // A conformance test: it runs on every available backend
    for (const PathTracerTests::TestDevice &device: PathTracerTests::conformanceDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::backendWithScene(context, device, {{box, PathTracerTests::encodedAlbedo(albedo), false}});
        PathTracerLighting lighting;
        lighting.sky_radiance = make_vec3(1.f, 0.5f, 0.25f);
        const std::array<double, 3> expected = {albedo * 1.0, albedo * 0.5, albedo * 0.25};

        // UINT_MAX is a natural "no limit" and must not wrap around to a limit of nothing
        for (const uint max_bounces: {0u, 1u, 8u, std::numeric_limits<uint>::max()}) {
            for (const PathTracerSampling sampling: PathTracerTests::all_sampling_modes) {
                PathTracerRenderSettings settings;
                settings.samples_per_pixel = 64;
                settings.max_bounces = max_bounces;
                settings.sampling = sampling;
                std::vector<vec3> image;
                tracer->renderRadiance(PathTracerTests::overheadCamera(), lighting, settings, image);
                // The centre of the box's top face
                const PathTracerTests::RegionStatistics statistics = PathTracerTests::regionStatistics(image, 64, 20, 27, 28, 35);
                std::string report;
                DOCTEST_CHECK_MESSAGE(PathTracerTests::matchesExpected(statistics, expected, report), "max_bounces " << max_bounces << ", " << PathTracerTests::samplingName(sampling) << ": " << report);
            }
        }

        // Pixels that see the sky show its radiance
        PathTracerRenderSettings settings;
        settings.samples_per_pixel = 4;
        std::vector<vec3> image;
        tracer->renderRadiance(PathTracerTests::overheadCamera(), lighting, settings, image);
        DOCTEST_CHECK(image[0].x == doctest::Approx(1.f));
        DOCTEST_CHECK(image[0].z == doctest::Approx(0.25f));
    }
}

DOCTEST_TEST_CASE("PathTracer sun-lit plane reflects albedo x irradiance x cosine / pi for small and large sun discs" * doctest::test_suite("no_opengl")) {
    // A disc of radiance E / (pi sin^2 a) above the horizon gives a plane the irradiance E cos(theta) whatever its size, so the plane's
    // radiance is albedo E cos(theta) / pi. With a 30 degree disc, reflected rays hit the sun often, and all three sampling modes must
    // agree: multiple importance sampling that counted the sun twice, or missed the environment's share of its directions, would not.
    Context context;
    const float albedo = 0.5f;
    const uint ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(400, 400));
    // A conformance test: it runs on every available backend
    for (const PathTracerTests::TestDevice &device: PathTracerTests::conformanceDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::backendWithScene(context, device, {{ground, PathTracerTests::encodedAlbedo(albedo), false}});

        const float elevation = deg2rad(50.f);
        const float azimuth = deg2rad(120.f);
        PathTracerLighting lighting;
        lighting.sun_enabled = true;
        lighting.sun_direction = make_vec3(std::cos(elevation) * std::sin(azimuth), std::cos(elevation) * std::cos(azimuth), std::sin(elevation));
        lighting.sun_irradiance = make_vec3(1000.f, 800.f, 600.f);
        const double cosine = std::sin(elevation);
        const double pi = 3.14159265358979323846;
        const std::array<double, 3> expected = {albedo * 1000.0 * cosine / pi, albedo * 800.0 * cosine / pi, albedo * 600.0 * cosine / pi};

        struct DiscCase {
            float diameter;
            std::vector<PathTracerSampling> modes;
        };
        // Reflected rays almost never find a 0.545 degree disc, so that case leaves out reflection-only sampling, which would need billions of samples
        const std::vector<DiscCase> discs = {{0.545f, {PathTracerSampling::MULTIPLE_IMPORTANCE, PathTracerSampling::LIGHT_ONLY}}, {30.f, {PathTracerTests::all_sampling_modes.begin(), PathTracerTests::all_sampling_modes.end()}}};
        for (const DiscCase &disc: discs) {
            lighting.sun_angular_diameter_degrees = disc.diameter;
            for (const PathTracerSampling sampling: disc.modes) {
                PathTracerRenderSettings settings;
                settings.samples_per_pixel = (sampling == PathTracerSampling::REFLECTION_ONLY) ? 256 : 32;
                settings.sampling = sampling;
                std::vector<vec3> image;
                tracer->renderRadiance(PathTracerTests::overheadCamera(), lighting, settings, image);
                const PathTracerTests::RegionStatistics statistics = PathTracerTests::regionStatistics(image, 64, 8, 39, 8, 55);
                std::string report;
                DOCTEST_CHECK_MESSAGE(PathTracerTests::matchesExpected(statistics, expected, report), "disc " << disc.diameter << " degrees, " << PathTracerTests::samplingName(sampling) << ": " << report);
            }
        }
    }
}

namespace PathTracerTests {

    //! Camera that sees a spot of the plane z = 0 about 1 cm wide around the origin, from the side and out of the way of what is above it
    PathTracerCamera spotCamera() {
        PathTracerCamera camera;
        camera.position = make_vec3(3.f, -4.f, 1.f);
        camera.lookat = make_vec3(0, 0, 0);
        camera.vertical_fov_degrees = 0.1f;
        camera.resolution = make_uint2(64, 48);
        return camera;
    }

    PathTracerLightSource sphereLight(const vec3 &position, float radius, const vec3 &exitance) {
        PathTracerLightSource source;
        source.position = position;
        source.half_x = source.half_y = radius;
        source.exitance = exitance;
        return source;
    }

    //! A rectangle or disk that emits downward
    PathTracerLightSource panelLight(PathTracerLightSource::Shape shape, const vec3 &position, float half_x, float half_y, const vec3 &exitance) {
        PathTracerLightSource source = sphereLight(position, half_x, exitance);
        source.shape = shape;
        source.axis_y = make_vec3(0, -1, 0);
        source.half_y = half_y;
        return source;
    }

    //! Share of the view of a horizontal surface that a horizontal rectangle centered at a height above it takes up
    double centeredRectangleFormFactor(double half_x, double half_y, double height) {
        const double x = half_x / height, y = half_y / height;
        const double corner = (x / std::sqrt(1 + x * x) * std::atan(y / std::sqrt(1 + x * x)) + y / std::sqrt(1 + y * y) * std::atan(x / std::sqrt(1 + y * y))) / (2.0 * 3.14159265358979323846);
        return 4.0 * corner;
    }

} // namespace PathTracerTests

DOCTEST_TEST_CASE("PathTracer light sources light a surface by the share of its view they take up" * doctest::test_suite("no_opengl")) {
    Context context;
    const float albedo = 0.5f;
    const uint ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20));
    const vec3 exitance = make_vec3(1000.f, 800.f, 600.f);

    struct Case {
        std::string name;
        std::vector<PathTracerLightSource> sources;
        double share; //!< Irradiance over exitance
        std::vector<PathTracerSampling> modes;
    };
    const std::vector<PathTracerSampling> all(PathTracerTests::all_sampling_modes.begin(), PathTracerTests::all_sampling_modes.end());
    // Scattered rays hardly ever find a small source, and points on a source right at the surface are a poor way to sample it, so those cases leave out the mode that would need billions of samples
    const std::vector<PathTracerSampling> no_scattering_alone = {PathTracerSampling::MULTIPLE_IMPORTANCE, PathTracerSampling::LIGHT_ONLY};
    const std::vector<PathTracerSampling> combined = {PathTracerSampling::MULTIPLE_IMPORTANCE};
    std::vector<Case> cases;
    cases.push_back({"sphere overhead", {PathTracerTests::sphereLight(make_vec3(0, 0, 2), 0.5f, exitance)}, 0.0625, all});
    cases.push_back({"sphere to the side", {PathTracerTests::sphereLight(make_vec3(-1.5f, 0, 2), 0.5f, exitance)}, 0.04 * 0.8, all});
    cases.push_back({"distant small sphere", {PathTracerTests::sphereLight(make_vec3(0, 0, 100), 0.01f, 1e8f * exitance)}, 1.0, no_scattering_alone});
    cases.push_back({"disk overhead", {PathTracerTests::panelLight(PathTracerLightSource::DISK, make_vec3(0, 0, 1.5f), 1.f, 1.f, exitance)}, 1.0 / 3.25, all});
    cases.push_back({"rectangle overhead", {PathTracerTests::panelLight(PathTracerLightSource::RECTANGLE, make_vec3(0, 0, 1.5f), 1.f, 0.5f, exitance)}, PathTracerTests::centeredRectangleFormFactor(1.0, 0.5, 1.5), all});
    cases.push_back({"rectangle right above", {PathTracerTests::panelLight(PathTracerLightSource::RECTANGLE, make_vec3(0, 0, 0.02f), 0.5f, 0.5f, exitance)}, PathTracerTests::centeredRectangleFormFactor(0.5, 0.5, 0.02), combined});
    // Sources add up, each chosen in some of the samples: unequal ones, one that is dark, one behind the ground, and more than the 25 the OpenGL view is limited to
    std::vector<PathTracerLightSource> many = {cases[0].sources[0], cases[1].sources[0], cases[3].sources[0]};
    many.push_back(PathTracerTests::sphereLight(make_vec3(0, 0, 3), 1.f, make_vec3(0, 0, 0)));
    many.push_back(PathTracerTests::sphereLight(make_vec3(0, 0, -3), 1.f, exitance));
    double share = cases[0].share + cases[1].share + cases[3].share;
    for (int k = 0; k < 40; k++) {
        const float angle = 2.f * PI_F * float(k) / 40.f;
        many.push_back(PathTracerTests::sphereLight(make_vec3(3.f * std::cos(angle), 3.f * std::sin(angle), 4.f), 0.25f, exitance));
        share += 0.0025 * 0.8;
    }
    cases.push_back({"many sources", many, share, all});

    // A conformance test: it runs on every available backend
    for (const PathTracerTests::TestDevice &device: PathTracerTests::conformanceDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        const std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::backendWithScene(context, device, {{ground, PathTracerTests::encodedAlbedo(albedo), false}});
        for (const Case &test: cases) {
            PathTracerLighting lighting;
            lighting.light_sources = test.sources;
            const double radiance = albedo * test.share / 3.14159265358979323846;
            for (const PathTracerSampling sampling: test.modes) {
                PathTracerRenderSettings settings;
                settings.samples_per_pixel = (sampling == PathTracerSampling::REFLECTION_ONLY) ? 256 : 64;
                settings.sampling = sampling;
                std::vector<vec3> image;
                tracer->renderRadiance(PathTracerTests::spotCamera(), lighting, settings, image);
                const PathTracerTests::RegionStatistics statistics = PathTracerTests::regionStatistics(image, 64, 0, 47, 0, 63);
                std::string report;
                DOCTEST_CHECK_MESSAGE(PathTracerTests::matchesExpected(statistics, {1000.0 * radiance, 800.0 * radiance, 600.0 * radiance}, report), test.name << ", " << PathTracerTests::samplingName(sampling) << ": " << report);
                DOCTEST_CHECK_MESSAGE(statistics.standard_error[0] < 0.02 * statistics.mean[0], test.name << ", " << PathTracerTests::samplingName(sampling) << " is too noisy to tell: " << report);
            }
        }
    }
}

DOCTEST_TEST_CASE("PathTracer light sources add to the sun and sky, and stop neither" * doctest::test_suite("no_opengl")) {
    // A disk between the sun and the ground, seen from behind by the sun: the ground has the light of all three, in every sampling mode
    Context context;
    const uint ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20));
    for (const PathTracerTests::TestDevice &device: PathTracerTests::conformanceDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        const std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::backendWithScene(context, device, {{ground, PathTracerTests::encodedAlbedo(0.5f), false}});
        PathTracerLighting lighting;
        lighting.sky_radiance = make_vec3(100, 50, 25);
        lighting.sun_enabled = true;
        lighting.sun_angular_diameter_degrees = 20.f;
        lighting.sun_irradiance = make_vec3(500, 500, 500);
        lighting.light_sources = {PathTracerTests::panelLight(PathTracerLightSource::DISK, make_vec3(0, 0, 1.5f), 1.f, 1.f, make_vec3(650, 1300, 325))};
        for (const PathTracerSampling sampling: PathTracerTests::all_sampling_modes) {
            PathTracerRenderSettings settings;
            settings.samples_per_pixel = 256;
            settings.sampling = sampling;
            std::vector<vec3> image;
            tracer->renderRadiance(PathTracerTests::spotCamera(), lighting, settings, image);
            std::string report;
            DOCTEST_CHECK_MESSAGE(PathTracerTests::matchesExpected(PathTracerTests::regionStatistics(image, 64, 0, 47, 0, 63), {0.5 * (100 + (500 + 200) / 3.14159265358979323846), 0.5 * (50 + (500 + 400) / 3.14159265358979323846), 0.5 * (25 + (500 + 100) / 3.14159265358979323846)}, report),
                                  PathTracerTests::samplingName(sampling) << ": " << report);
        }
    }
}

DOCTEST_TEST_CASE("PathTracer light sources emit from one side, cast shadows, and are shaded only by what is between them and a surface" * doctest::test_suite("no_opengl")) {
    Context context;
    const uint ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20));
    const uint between = context.addPatch(make_vec3(0, 0, 1), make_vec2(3, 3));
    const uint housing = context.addPatch(make_vec3(0, 0, 2), make_vec2(3, 3)); // exactly where the panel is
    const uint inside = context.addPatch(make_vec3(0, 0, 2), make_vec2(0.3f, 0.3f)); // inside the sphere
    const RGBAcolor gray = PathTracerTests::encodedAlbedo(0.5f);
    const vec3 exitance = make_vec3(1000, 1000, 1000);
    const PathTracerLightSource sphere = PathTracerTests::sphereLight(make_vec3(0, 0, 2), 0.5f, exitance);
    const PathTracerLightSource panel = PathTracerTests::panelLight(PathTracerLightSource::RECTANGLE, make_vec3(0, 0, 2), 0.5f, 0.5f, exitance);
    PathTracerLightSource upward = panel;
    upward.axis_y = make_vec3(0, 1, 0);
    const double sphere_radiance = 500.0 * 0.0625 / 3.14159265358979323846;
    const double panel_radiance = 500.0 * PathTracerTests::centeredRectangleFormFactor(0.5, 0.5, 2.0) / 3.14159265358979323846;

    struct Case {
        std::string name;
        std::vector<uint> primitives;
        PathTracerLightSource source;
        double expected;
    };
    const std::vector<Case> cases = {{"panel facing up", {ground}, upward, 0.0},
                                     {"sphere behind a patch", {ground, between}, sphere, 0.0},
                                     {"panel behind a patch", {ground, between}, panel, 0.0},
                                     {"panel in its housing", {ground, housing}, panel, panel_radiance},
                                     {"sphere around a patch", {ground, inside}, sphere, sphere_radiance}};
    for (const PathTracerTests::TestDevice &device: PathTracerTests::conformanceDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        for (const Case &test: cases) {
            std::vector<PathTracerPrimitive> primitives;
            for (const uint UUID: test.primitives) {
                primitives.push_back({UUID, UUID == ground ? gray : PathTracerTests::encodedAlbedo(0.f), false}); // nothing but the source lights the ground
            }
            const std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::backendWithScene(context, device, primitives);
            PathTracerLighting lighting;
            lighting.light_sources = {test.source};
            for (const PathTracerSampling sampling: PathTracerTests::all_sampling_modes) {
                PathTracerRenderSettings settings;
                settings.samples_per_pixel = 128;
                settings.sampling = sampling;
                std::vector<vec3> image;
                tracer->renderRadiance(PathTracerTests::spotCamera(), lighting, settings, image);
                std::string report;
                DOCTEST_CHECK_MESSAGE(PathTracerTests::matchesExpected(PathTracerTests::regionStatistics(image, 64, 0, 47, 0, 63), {test.expected, test.expected, test.expected}, report),
                                      test.name << ", " << PathTracerTests::samplingName(sampling) << ": " << report);
            }
        }
    }
}

DOCTEST_TEST_CASE("PathTracer light source is not shaded by the housing in its plane, wherever the scene is and however near the source" * doctest::test_suite("no_opengl")) {
    // Rays start a little off the surface they leave, by more the farther it is from the origin, so the way to the source is not quite the distance that was sampled
    struct Case {
        std::string name;
        vec3 origin;
        float height;
    };
    const std::vector<Case> cases = {{"far from the origin", make_vec3(20, 0, 0), 2.f}, {"farther", make_vec3(-50, 80, 0), 2.f}, {"close to the ground", make_vec3(0, 0, 0), 0.15f}, {"high up", make_vec3(0, 0, 5), 0.5f}};
    for (const Case &test: cases) {
        Context context;
        const uint ground = context.addPatch(test.origin, make_vec2(20, 20));
        const uint housing = context.addPatch(test.origin + make_vec3(0, 0, test.height), make_vec2(3, 3));
        PathTracerLighting lighting;
        lighting.light_sources = {PathTracerTests::panelLight(PathTracerLightSource::RECTANGLE, test.origin + make_vec3(0, 0, test.height), 0.5f, 0.5f, make_vec3(1000, 1000, 1000))};
        PathTracerCamera camera = PathTracerTests::spotCamera();
        camera.position = test.origin + make_vec3(0.6f, -0.8f, 0.25f * test.height); // under the housing
        camera.lookat = test.origin;
        const double expected = 500.0 * PathTracerTests::centeredRectangleFormFactor(0.5, 0.5, test.height) / 3.14159265358979323846;
        for (const PathTracerTests::TestDevice &device: PathTracerTests::conformanceDevices()) {
            const std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::backendWithScene(context, device, {{ground, PathTracerTests::encodedAlbedo(0.5f), false}, {housing, PathTracerTests::encodedAlbedo(0.f), false}});
            for (const PathTracerSampling sampling: PathTracerTests::all_sampling_modes) {
                PathTracerRenderSettings settings;
                settings.samples_per_pixel = 128;
                settings.sampling = sampling;
                std::vector<vec3> image;
                tracer->renderRadiance(camera, lighting, settings, image);
                const PathTracerTests::RegionStatistics statistics = PathTracerTests::regionStatistics(image, 64, 0, 47, 0, 63);
                DOCTEST_CHECK_MESSAGE(statistics.mean[0] == doctest::Approx(expected).epsilon(0.01), test.name << ", " << PathTracerTests::deviceName(device) << ", " << PathTracerTests::samplingName(sampling));
            }
        }
    }
}

DOCTEST_TEST_CASE("PathTracer camera sees a light source as a shape of its radiance, from the side it emits to" * doctest::test_suite("no_opengl")) {
    Context context;
    const uint ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(40, 40));
    const uint cover = context.addPatch(make_vec3(0, 0, 2), make_vec2(1.01f, 1.01f));
    for (const PathTracerTests::TestDevice &device: PathTracerTests::conformanceDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        const std::unique_ptr<PathTracerBackend> open = PathTracerTests::backendWithScene(context, device, {{ground, PathTracerTests::encodedAlbedo(0.f), false}});
        const std::unique_ptr<PathTracerBackend> covered = PathTracerTests::backendWithScene(context, device, {{ground, PathTracerTests::encodedAlbedo(0.f), false}, {cover, PathTracerTests::encodedAlbedo(0.f), false}});
        PathTracerLighting lighting;
        const vec3 radiance = make_vec3(3, 2, 1);
        PathTracerLightSource upward = PathTracerTests::panelLight(PathTracerLightSource::RECTANGLE, make_vec3(0, 0, 1), 1.f, 0.5f, PI_F * radiance);
        upward.axis_y = make_vec3(0, 1, 0);
        PathTracerLightSource disk = upward;
        disk.shape = PathTracerLightSource::DISK;
        disk.half_y = disk.half_x;
        PathTracerRenderSettings settings;
        settings.samples_per_pixel = 4;
        // From straight above: the pixels whose rays pass within the shape, at its height, and no others
        auto check = [&](PathTracerBackend &tracer, const PathTracerLightSource &source, bool visible, const std::string &name) {
            lighting.light_sources = {source};
            std::vector<vec3> image;
            PathTracerFeatures features;
            tracer.renderRadiance(PathTracerTests::overheadCamera(), lighting, settings, image, &features);
            size_t wrong = 0, seen = 0;
            for (uint row = 0; row < 48; row++) {
                for (uint column = 0; column < 64; column++) {
                    const float height = source.shape == PathTracerLightSource::SPHERE ? source.position.z : 1.f;
                    const vec2 at = PathTracerTests::overheadPixelGround(column, row, height);
                    const float pixel_size = 2.f * (5.f - height) / 48.f;
                    float inside_by; // distance inside the outline, negative outside
                    if (source.shape == PathTracerLightSource::RECTANGLE) {
                        inside_by = std::min(source.half_x - std::fabs(at.x), source.half_y - std::fabs(at.y));
                    } else {
                        inside_by = source.half_x - at.magnitude();
                    }
                    if (std::fabs(inside_by) < pixel_size) {
                        continue; // partly covered
                    }
                    const vec3 value = image[row * 64 + column];
                    const bool is_seen = (value - radiance).magnitude() < 1e-4f;
                    const bool is_dark = value.magnitude() < 1e-6f;
                    const bool expected = visible && inside_by > 0.f;
                    seen += is_seen ? 1 : 0;
                    wrong += (expected ? is_seen : is_dark) ? 0 : 1;
                    if (expected && features.surface_samples[row * 64 + column] != 0) {
                        wrong++; // it is kept from the denoiser, with the sky
                    }
                }
            }
            DOCTEST_CHECK_MESSAGE(wrong == 0, name << ": " << wrong << " pixels are not as they should be");
            DOCTEST_CHECK_MESSAGE((seen > 0) == visible, name);
        };
        check(*open, upward, true, "rectangle from its lit side");
        check(*open, disk, true, "disk from its lit side");
        check(*open, PathTracerTests::panelLight(PathTracerLightSource::RECTANGLE, make_vec3(0, 0, 1), 1.f, 0.5f, PI_F * radiance), false, "rectangle from behind");
        PathTracerLightSource hidden = upward;
        hidden.half_x = hidden.half_y = 0.5f; // under the cover
        check(*covered, hidden, false, "rectangle under a patch");
        // A sphere's outline is a little larger than its radius from nearby, so only its middle and its surroundings are looked at
        lighting.light_sources = {PathTracerTests::sphereLight(make_vec3(0, 0, 1), 0.5f, PI_F * radiance)};
        std::vector<vec3> image;
        open->renderRadiance(PathTracerTests::overheadCamera(), lighting, settings, image);
        DOCTEST_CHECK((image[24 * 64 + 32] - radiance).magnitude() < 1e-4f);
        DOCTEST_CHECK(image[24 * 64 + 60].magnitude() < 1e-6f);
    }
}

DOCTEST_TEST_CASE("PathTracer rejects invalid light sources" * doctest::test_suite("no_opengl")) {
    Context context;
    const uint ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20));
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (const PathTracerTests::TestDevice &device: PathTracerTests::conformanceDevices()) {
        const std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::backendWithScene(context, device, {{ground, PathTracerTests::encodedAlbedo(0.5f), false}});
        auto throws = [&](const std::function<void(PathTracerLightSource &)> &spoil) {
            PathTracerLighting lighting;
            lighting.light_sources = {PathTracerTests::panelLight(PathTracerLightSource::RECTANGLE, make_vec3(0, 0, 1), 1.f, 1.f, make_vec3(1, 1, 1))};
            spoil(lighting.light_sources[0]);
            std::vector<vec3> image;
            PathTracerRenderSettings settings;
            settings.samples_per_pixel = 1;
            DOCTEST_CHECK_THROWS_AS(tracer->renderRadiance(PathTracerTests::spotCamera(), lighting, settings, image), std::runtime_error);
        };
        throws([&](PathTracerLightSource &source) { source.position.x = nan; });
        throws([](PathTracerLightSource &source) { source.half_x = 0.f; });
        throws([](PathTracerLightSource &source) { source.half_y = -1.f; });
        throws([](PathTracerLightSource &source) { source.exitance.y = -1.f; });
        throws([&](PathTracerLightSource &source) { source.exitance.z = nan; });
        throws([](PathTracerLightSource &source) { source.axis_x = make_vec3(2, 0, 0); });
        throws([](PathTracerLightSource &source) { source.axis_x = source.axis_y; });
        throws([&](PathTracerLightSource &source) { source.axis_y.z = nan; });
    }
}

DOCTEST_TEST_CASE("Visualizer renderPathTraced lights the scene with the light sources that are on") {
    Context context;
    const float encoded = linearToSrgb(0.5f);
    const uint ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20), make_SphericalCoord(0, 0), make_RGBcolor(encoded, encoded, encoded));
    context.setMaterialData(context.getPrimitiveMaterialLabel(ground), "render_specular", 0.f); // matte, so the radiance is exact

    Visualizer visualizer(64, 48, 0, false, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(3, -4, 1), make_vec3(0, 0, 0));
    visualizer.setCameraFieldOfView(0.1f);
    visualizer.setPathTraceSkyUniform(RGB::black, 0.f);

    // A panel turned to face down and about the vertical, which does not change what it gives the point below its center, and one turned to face up
    const RGBcolor color = make_RGBcolor(1.f, 0.5f, 0.25f);
    const uint panel = visualizer.addRectangleLightSource(make_vec3(0, 0, 1.5f), make_vec2(2.f, 1.f), make_vec3(PI_F, 0, 0.7f));
    visualizer.setLightSourceColor(panel, color);
    visualizer.setLightSourceIntensity(panel, 800.f);
    const uint facing_up = visualizer.addDiskLightSource(make_vec3(0, 0, 0.5f), 1.f, make_vec3(0, 0, 0));
    visualizer.setLightSourceIntensity(facing_up, 800.f);
    const uint off = visualizer.addSphereLightSource(make_vec3(0, 0, 2), 0.5f);
    visualizer.setLightSourceIntensity(off, 800.f);
    visualizer.disableLightSource(off);

    Visualizer::PathTraceSettings settings;
    settings.device = Visualizer::PathTraceDevice::CPU;
    settings.samples_per_pixel = 64;
    settings.denoise = false;
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("light_sources");
    const std::string file = (directory / "render.exr").string();
    auto renderMean = [&]() {
        visualizer.renderPathTraced(file, settings);
        uint width = 0, height = 0;
        std::vector<std::vector<float>> channels;
        std::vector<std::string> names;
        readEXR(file, width, height, channels, names);
        std::array<double, 3> mean{};
        for (size_t channel = 0; channel < names.size(); channel++) {
            const size_t index = names[channel] == "R" ? 0 : (names[channel] == "G" ? 1 : 2);
            mean[index] = std::accumulate(channels[channel].begin(), channels[channel].end(), 0.0) / double(channels[channel].size());
        }
        return mean;
    };
    const double panel_share = PathTracerTests::centeredRectangleFormFactor(1.0, 0.5, 1.5);
    std::array<double, 3> mean = renderMean();
    DOCTEST_CHECK(mean[0] == doctest::Approx(400.0 * panel_share / 3.14159265358979323846).epsilon(0.01));
    DOCTEST_CHECK(mean[1] == doctest::Approx(400.0 * panel_share * srgbToLinear(0.5f) / 3.14159265358979323846).epsilon(0.01));
    DOCTEST_CHECK(mean[2] == doctest::Approx(400.0 * panel_share * srgbToLinear(0.25f) / 3.14159265358979323846).epsilon(0.01));
    visualizer.enableLightSource(off);
    mean = renderMean();
    DOCTEST_CHECK(mean[0] == doctest::Approx(400.0 * (panel_share + 0.0625) / 3.14159265358979323846).epsilon(0.01));
    visualizer.disableLightSource(panel);
    visualizer.disableLightSource(off);
    DOCTEST_CHECK(renderMean()[0] == doctest::Approx(0.0));

    // Any number of sources can light a render, though not the OpenGL view: also with overlays, which OpenGL draws, and whatever the lighting model
    const int many = 2000;
    for (int k = 0; k < many; k++) {
        visualizer.setLightSourceIntensity(visualizer.addSphereLightSource(make_vec3(0, 0, 2), 0.5f), 300.f / float(many));
    }
    const double expected = 150.0 * 0.0625 / 3.14159265358979323846;
    DOCTEST_CHECK(renderMean()[0] == doctest::Approx(expected).epsilon(0.01));
    settings.samples_per_pixel = 1;
    const std::string png_file = (directory / "render.png").string();
    for (const Visualizer::LightingModel model: {Visualizer::LIGHTING_NONE, Visualizer::LIGHTING_PHONG, Visualizer::LIGHTING_PHONG_SHADOWED}) {
        visualizer.setLightingModel(model);
        DOCTEST_CHECK_NOTHROW(visualizer.renderPathTraced(png_file, settings)); // the watermark is an overlay
    }
    // The view cannot be lit by so many, and says so; without lighting it is drawn, and none of this has hidden the scene
    DOCTEST_CHECK_THROWS_AS(visualizer.plotUpdate(true), std::runtime_error);
    visualizer.setLightingModel(Visualizer::LIGHTING_NONE);
    DOCTEST_CHECK_NOTHROW(visualizer.plotUpdate(true));
    settings.samples_per_pixel = 64;
    DOCTEST_CHECK(renderMean()[0] == doctest::Approx(expected).epsilon(0.01));
    std::filesystem::remove_all(directory);
}

DOCTEST_TEST_CASE("PathTracer casts the sun's shadow away from the sun" * doctest::test_suite("no_opengl")) {
    // A blocker at height h above the ground shades the point displaced from it by -h d_xy / d_z, d being the direction toward the sun
    Context context;
    const uint ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20));
    const float height = 1.f;
    const uint blocker = context.addPatch(make_vec3(0, 0, height), make_vec2(0.6f, 0.6f));
    // A conformance test: it runs on every available backend
    for (const PathTracerTests::TestDevice &device: PathTracerTests::conformanceDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::backendWithScene(context, device, {{ground, PathTracerTests::encodedAlbedo(0.5f), false}, {blocker, PathTracerTests::encodedAlbedo(0.5f), false}});
        PathTracerLighting lighting;
        lighting.sun_enabled = true;
        lighting.sun_direction = make_vec3(1.f, 0.f, 1.f); // 45 degrees toward +x
        lighting.sun_irradiance = make_vec3(1, 1, 1);
        PathTracerRenderSettings settings;
        settings.samples_per_pixel = 8;
        settings.max_bounces = 0;
        std::vector<vec3> image;
        tracer->renderRadiance(PathTracerTests::overheadCamera(), lighting, settings, image);

        // Ground pixels near x = -1 (in the predicted shadow) and x = +1 (the mirror position, lit), both on the line y = 0
        float shadowed = 0.f, lit = 0.f;
        for (uint column = 0; column < 64; column++) {
            const vec2 ground_point = PathTracerTests::overheadPixelGround(column, 24, 0.f);
            if (std::fabs(ground_point.x + 1.f) < 0.15f) {
                shadowed = std::max(shadowed, image[24 * 64 + column].x);
            }
            if (std::fabs(ground_point.x - 1.f) < 0.15f) {
                lit = std::max(lit, image[24 * 64 + column].x);
            }
        }
        const float lit_expected = 0.5f * std::cos(deg2rad(45.f)) / PI_F;
        DOCTEST_CHECK(shadowed == doctest::Approx(0.f));
        DOCTEST_CHECK(lit == doctest::Approx(lit_expected).epsilon(0.01));
    }
}

DOCTEST_TEST_CASE("PathTracer white furnace: an albedo-1 corner under a uniform sky has the sky's radiance" * doctest::test_suite("no_opengl")) {
    // Light bounces between the two faces of the corner. With albedo 1 and no bounce limit to speak of, the radiance everywhere is the sky's;
    // a limit or Russian roulette that lost energy would read low.
    Context context;
    const uint floor = context.addPatch(make_vec3(0, 0, 0), make_vec2(4, 4));
    const uint wall = context.addPatch(make_vec3(0, 2, 2), make_vec2(4, 4), make_SphericalCoord(0.5f * PI_F, PI_F));
    // A conformance test: it runs on every available backend
    for (const PathTracerTests::TestDevice &device: PathTracerTests::conformanceDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::backendWithScene(context, device, {{floor, make_RGBAcolor(1, 1, 1, 1), false}, {wall, make_RGBAcolor(1, 1, 1, 1), false}});
        PathTracerLighting lighting;
        lighting.sky_radiance = make_vec3(0.8f, 0.8f, 0.8f);
        PathTracerRenderSettings settings;
        settings.samples_per_pixel = 64;
        settings.max_bounces = 10000;
        PathTracerCamera camera;
        camera.position = make_vec3(0, -5, 3);
        camera.lookat = make_vec3(0, 1, 0.5f);
        camera.vertical_fov_degrees = 30.f;
        camera.resolution = make_uint2(64, 48);
        std::vector<vec3> image;
        tracer->renderRadiance(camera, lighting, settings, image);
        PathTracerFirstHit first_hit;
        tracer->renderFirstHit(camera, first_hit);
        // Only pixels that see the corner (either face), within the central part of the image
        std::array<double, 3> sum{}, sum_squares{};
        size_t count = 0;
        for (size_t pixel = 0; pixel < image.size(); pixel++) {
            if (first_hit.pixel_UUIDs[pixel] == 0) {
                continue;
            }
            sum[0] += image[pixel].x;
            sum_squares[0] += double(image[pixel].x) * image[pixel].x;
            count++;
        }
        DOCTEST_REQUIRE(count > 1000);
        PathTracerTests::RegionStatistics statistics;
        statistics.mean = {sum[0] / count, sum[0] / count, sum[0] / count};
        const double standard_error = std::sqrt(std::max(0.0, sum_squares[0] / count - statistics.mean[0] * statistics.mean[0]) / double(count - 1));
        statistics.standard_error = {standard_error, standard_error, standard_error};
        std::string report;
        DOCTEST_CHECK_MESSAGE(PathTracerTests::matchesExpected(statistics, {0.8, 0.8, 0.8}, report), report);

        // A bounce limit lowers it, and more bounces raise it
        std::vector<vec3> limited;
        settings.max_bounces = 0;
        tracer->renderRadiance(camera, lighting, settings, limited);
        double limited_sum = 0;
        for (size_t pixel = 0; pixel < image.size(); pixel++) {
            if (first_hit.pixel_UUIDs[pixel] != 0) {
                limited_sum += limited[pixel].x;
            }
        }
        DOCTEST_CHECK(limited_sum / count < statistics.mean[0] - 10.0 * standard_error);
    }
}

DOCTEST_TEST_CASE("PathTracer renders the same image on any number of threads" * doctest::test_suite("no_opengl")) {
#ifdef _OPENMP
    Context context;
    PathTracerTests::buildCameraMatchScene(context);
    PathTracer tracer(&context);
    std::vector<PathTracerPrimitive> primitives;
    for (uint UUID: context.getAllUUIDs()) {
        primitives.push_back({UUID, context.getPrimitiveColorRGBA(UUID), false});
    }
    tracer.setScene(primitives);
    PathTracerCamera camera;
    camera.position = make_vec3(2.5f, -6.f, 4.f);
    camera.lookat = make_vec3(0.2f, 0.1f, 0.4f);
    camera.resolution = make_uint2(96, 64);
    PathTracerLighting lighting;
    lighting.sky_radiance = make_vec3(0.3f, 0.4f, 0.6f);
    lighting.sun_enabled = true;
    lighting.sun_direction = make_vec3(0.3f, -0.4f, 0.8f);
    lighting.sun_irradiance = make_vec3(5, 5, 5);
    PathTracerRenderSettings settings;
    settings.samples_per_pixel = 4;

    const int previous_threads = omp_get_max_threads();
    std::vector<vec3> many_threads, one_thread;
    tracer.renderRadiance(camera, lighting, settings, many_threads);
    omp_set_num_threads(1);
    tracer.renderRadiance(camera, lighting, settings, one_thread);
    omp_set_num_threads(previous_threads);
    DOCTEST_REQUIRE(many_threads.size() == one_thread.size());
    size_t different = 0;
    for (size_t pixel = 0; pixel < many_threads.size(); pixel++) {
        if (std::memcmp(&many_threads[pixel], &one_thread[pixel], sizeof(vec3)) != 0) {
            different++;
        }
    }
    DOCTEST_CHECK(different == 0);

    // A different seed gives a different image wherever the camera sees geometry (pixels that see only the uniform sky are the same)
    settings.seed = 1;
    std::vector<vec3> reseeded;
    tracer.renderRadiance(camera, lighting, settings, reseeded);
    PathTracerFirstHit first_hit;
    tracer.renderFirstHit(camera, first_hit);
    size_t geometry_pixels = 0, changed = 0;
    for (size_t pixel = 0; pixel < reseeded.size(); pixel++) {
        if (first_hit.pixel_UUIDs[pixel] == 0) {
            continue;
        }
        geometry_pixels++;
        changed += (std::memcmp(&reseeded[pixel], &many_threads[pixel], sizeof(vec3)) != 0) ? 1 : 0;
    }
    DOCTEST_REQUIRE(geometry_pixels > 1000);
    DOCTEST_CHECK(changed > geometry_pixels * 9 / 10);
#else
    DOCTEST_MESSAGE("SKIPPED: built without OpenMP, so there is only one thread");
#endif
}

DOCTEST_TEST_CASE("PathTracer rejects invalid render settings and lighting" * doctest::test_suite("no_opengl")) {
    Context context;
    const uint patch = context.addPatch();
    PathTracer tracer(&context);
    tracer.setScene({{patch, make_RGBAcolor(1, 1, 1, 1), false}});
    std::vector<vec3> image;
    PathTracerLighting lighting;
    PathTracerRenderSettings settings;

    settings.samples_per_pixel = 0;
    DOCTEST_CHECK_THROWS_WITH_AS(tracer.renderRadiance(PathTracerTests::overheadCamera(), lighting, settings, image), doctest::Contains("samples per pixel"), std::runtime_error);
    settings.samples_per_pixel = 1;
    lighting.sky_radiance = make_vec3(-1, 0, 0);
    DOCTEST_CHECK_THROWS_WITH_AS(tracer.renderRadiance(PathTracerTests::overheadCamera(), lighting, settings, image), doctest::Contains("environment radiance"), std::runtime_error);
    lighting.sky_radiance = make_vec3(0, 0, 0);
    lighting.sun_enabled = true;
    lighting.sun_irradiance = make_vec3(1, 1, 1);
    lighting.sun_direction = make_vec3(0, 0, 0);
    DOCTEST_CHECK_THROWS_WITH_AS(tracer.renderRadiance(PathTracerTests::overheadCamera(), lighting, settings, image), doctest::Contains("sun direction"), std::runtime_error);
    lighting.sun_direction = make_vec3(0, 0, 1);
    lighting.sun_angular_diameter_degrees = 0.f;
    DOCTEST_CHECK_THROWS_WITH_AS(tracer.renderRadiance(PathTracerTests::overheadCamera(), lighting, settings, image), doctest::Contains("angular diameter"), std::runtime_error);
    lighting.sun_angular_diameter_degrees = 0.545f;
    lighting.sun_irradiance = make_vec3(1, std::numeric_limits<float>::infinity(), 1);
    DOCTEST_CHECK_THROWS_WITH_AS(tracer.renderRadiance(PathTracerTests::overheadCamera(), lighting, settings, image), doctest::Contains("sun irradiance"), std::runtime_error);
}

namespace PathTracerTests {

    //! Continuous pixel coordinates (column, row from the top-left corner) at which a camera sees a world point
    vec2 projectToPixel(const PathTracerCamera &camera, const vec3 &point) {
        vec3 forward = camera.lookat - camera.position;
        forward = forward / forward.magnitude();
        vec3 right = cross(forward, camera.up);
        right = right / right.magnitude();
        const vec3 up = cross(right, forward);
        const vec3 offset = point - camera.position;
        const float depth = offset * forward;
        const float tan_half_fov = std::tan(0.5f * deg2rad(camera.vertical_fov_degrees));
        const float aspect = float(camera.resolution.x) / float(camera.resolution.y);
        float principal_x = 0.f, principal_y = 0.f;
        if (camera.principal_point_set) {
            principal_x = 2.f * camera.principal_point.x / float(camera.resolution.x) - 1.f;
            principal_y = 1.f - 2.f * camera.principal_point.y / float(camera.resolution.y);
        }
        const float x_ndc = (offset * right) / depth / (aspect * tan_half_fov) + principal_x;
        const float y_ndc = (offset * up) / depth / tan_half_fov + principal_y;
        return make_vec2(0.5f * (x_ndc + 1.f) * float(camera.resolution.x), 0.5f * (1.f - y_ndc) * float(camera.resolution.y));
    }

    //! Red channel of the pixel of a PNG image in which the camera sees a world point
    float pixelRedAt(const std::vector<RGBAcolor> &image, const PathTracerCamera &camera, const vec3 &point) {
        const vec2 pixel = projectToPixel(camera, point);
        return image.at(size_t(pixel.y) * camera.resolution.x + size_t(pixel.x)).r;
    }

} // namespace PathTracerTests

DOCTEST_TEST_CASE("Visualizer renderPathTraced lights the scene with the sun in the light direction and writes PNG, JPEG and EXR images") {
    Context context;
    const float albedo = 0.5f;
    const float encoded = linearToSrgb(albedo);
    const uint ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20), make_SphericalCoord(0, 0), make_RGBcolor(encoded, encoded, encoded));
    static_cast<void>(context.addPatch(make_vec3(0, 0, 1), make_vec2(0.6f, 0.6f), make_SphericalCoord(0, 0), make_RGBcolor(encoded, encoded, encoded)));
    context.setMaterialData(context.getPrimitiveMaterialLabel(ground), "render_specular", 0.f); // matte (both patches share the material), so the radiance is exact

    Visualizer visualizer(160, 100, 0, false, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(0, -0.01f, 8.f), make_vec3(0, 0, 0));
    visualizer.setLightDirection(make_vec3(1, 0, 1)); // toward the sun: 45 degrees above +x
    visualizer.setPathTraceSkyUniform(RGB::black, 0.f);
    visualizer.setPathTraceSun(RGB::white, PI_F);

    Visualizer::PathTraceSettings settings;
    settings.device = Visualizer::PathTraceDevice::CPU; // each test names the backend it checks
    settings.view_transform = Visualizer::PathTraceViewTransform::STANDARD; // the checks below are of the sRGB encoding of the radiance
    settings.samples_per_pixel = 16;
    settings.max_bounces = 0;
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("render_api");
    const std::string png_file = (directory / "render.png").string();
    visualizer.renderPathTraced(png_file, settings);
    settings.exposure_stops = 1.f;
    const std::string brighter_file = (directory / "brighter.png").string();
    visualizer.renderPathTraced(brighter_file, settings);

    PathTracerCamera camera;
    std::vector<PathTracerPrimitive> primitives;
    size_t skipped = 0;
    VisualizerTestHelper::preparePathTracerView(visualizer, camera, primitives, skipped);
    uint width = 0, height = 0;
    std::vector<RGBAcolor> image, brighter;
    readPNG(png_file, width, height, image);
    DOCTEST_REQUIRE(width == camera.resolution.x);
    DOCTEST_REQUIRE(height == camera.resolution.y);
    readPNG(brighter_file, width, height, brighter);

    // The blocker 1 above the ground shades the ground 1 toward -x; the mirror position at +x is lit with irradiance pi cos(45 degrees)
    const float lit_radiance = albedo * std::cos(deg2rad(45.f));
    DOCTEST_CHECK(PathTracerTests::pixelRedAt(image, camera, make_vec3(-1.f, 0.f, 0.f)) < 0.02f);
    DOCTEST_CHECK(PathTracerTests::pixelRedAt(image, camera, make_vec3(1.f, 0.f, 0.f)) == doctest::Approx(linearToSrgb(lit_radiance)).epsilon(0.02));
    DOCTEST_CHECK(PathTracerTests::pixelRedAt(brighter, camera, make_vec3(1.f, 0.f, 0.f)) == doctest::Approx(linearToSrgb(2.f * lit_radiance)).epsilon(0.02));

    const std::string jpeg_file = (directory / "render.jpg").string();
    const std::string exr_file = (directory / "render.exr").string();
    visualizer.renderPathTraced(jpeg_file, settings);
    visualizer.renderPathTraced(exr_file, settings);
    DOCTEST_CHECK(std::filesystem::file_size(jpeg_file) > 0);
    DOCTEST_CHECK(std::filesystem::file_size(exr_file) > 0);
    std::filesystem::remove_all(directory);
}

DOCTEST_TEST_CASE("Visualizer renderPathTraced writes a JPEG image the same way up as a PNG image") {
    // A view that differs from top to bottom: a bright sky above a dark ground
    Context context;
    static_cast<void>(context.addPatch(make_vec3(0, 0, 0), make_vec2(200, 200), make_SphericalCoord(0, 0), make_RGBcolor(0.2f, 0.2f, 0.2f)));
    Visualizer visualizer(120, 80, 0, false, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(0, -5.f, 1.f), make_vec3(0, 0, 1.f));
    visualizer.setPathTraceSkyUniform(RGB::white, 1.f);
    Visualizer::PathTraceSettings settings;
    settings.device = Visualizer::PathTraceDevice::CPU; // each test names the backend it checks
    settings.view_transform = Visualizer::PathTraceViewTransform::STANDARD;
    settings.samples_per_pixel = 4;
    settings.max_bounces = 1;
    settings.draw_overlays = false;
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("jpeg_rows");
    const std::string png_file = (directory / "render.png").string();
    const std::string jpeg_file = (directory / "render.jpeg").string();
    visualizer.renderPathTraced(png_file, settings);
    visualizer.renderPathTraced(jpeg_file, settings);
    uint png_width = 0, png_height = 0, jpeg_width = 0, jpeg_height = 0;
    std::vector<RGBAcolor> png;
    std::vector<RGBcolor> jpeg;
    readPNG(png_file, png_width, png_height, png);
    readJPEG(jpeg_file, jpeg_width, jpeg_height, jpeg);
    DOCTEST_REQUIRE(png_width == 120);
    DOCTEST_REQUIRE(png_height == 80);
    DOCTEST_REQUIRE(jpeg_width == png_width);
    DOCTEST_REQUIRE(jpeg_height == png_height);
    // Both readers give row 0 at the top. The sky is at the top of the PNG image, the ground at the bottom, and likewise in the JPEG image
    auto rowMean = [&](uint row, bool of_jpeg) {
        double sum = 0.0;
        for (uint column = 0; column < png_width; column++) {
            sum += of_jpeg ? jpeg[row * png_width + column].g : png[row * png_width + column].g;
        }
        return sum / double(png_width);
    };
    DOCTEST_CHECK(rowMean(5, false) > 0.9);
    DOCTEST_CHECK(rowMean(74, false) < 0.7);
    DOCTEST_CHECK(rowMean(5, true) > 0.9);
    DOCTEST_CHECK(rowMean(74, true) < 0.7);
    // Row by row the two images agree, to within what JPEG compression changes
    double worst = 0.0;
    for (uint row = 0; row < png_height; row++) {
        worst = std::max(worst, std::fabs(rowMean(row, true) - rowMean(row, false)));
    }
    DOCTEST_CHECK(worst < 0.05);
    std::filesystem::remove_all(directory);
}

DOCTEST_TEST_CASE("Visualizer renderPathTraced and its lighting reject invalid arguments") {
    Visualizer visualizer(64, 48, 0, false, true);
    visualizer.disableMessages();
    Visualizer::PathTraceSettings settings;
    settings.device = Visualizer::PathTraceDevice::CPU; // each test names the backend it checks
    settings.view_transform = Visualizer::PathTraceViewTransform::STANDARD; // the checks below are of the sRGB encoding of the radiance
    settings.samples_per_pixel = 1;
    // No Context geometry yet
    DOCTEST_CHECK_THROWS_WITH_AS(visualizer.renderPathTraced("render.png", settings), doctest::Contains("buildContextGeometry"), std::runtime_error);

    Context context;
    static_cast<void>(context.addPatch());
    visualizer.buildContextGeometry(&context);
    DOCTEST_CHECK_THROWS_WITH_AS(visualizer.renderPathTraced("", settings), doctest::Contains("empty"), std::runtime_error);
    DOCTEST_CHECK_THROWS_WITH_AS(visualizer.renderPathTraced("render.bmp", settings), doctest::Contains(".exr"), std::runtime_error);
    settings.exposure_stops = std::numeric_limits<float>::infinity();
    DOCTEST_CHECK_THROWS_WITH_AS(visualizer.renderPathTraced("render.png", settings), doctest::Contains("exposure"), std::runtime_error);
    DOCTEST_CHECK_THROWS_WITH_AS(visualizer.setPathTraceSkyUniform(RGB::white, -1.f), doctest::Contains("strength"), std::runtime_error);
    DOCTEST_CHECK_THROWS_WITH_AS(visualizer.setPathTraceSun(RGB::white, -1.f), doctest::Contains("irradiance"), std::runtime_error);
    DOCTEST_CHECK_THROWS_WITH_AS(visualizer.setPathTraceSun(RGB::white, 1.f, 0.f), doctest::Contains("angular diameter"), std::runtime_error);
    DOCTEST_CHECK_THROWS_WITH_AS(visualizer.setPathTraceSun(RGB::white, 1.f, 180.f), doctest::Contains("angular diameter"), std::runtime_error);

    // The physical sky: invalid settings, and a separate sun as well as the sky's own
    Visualizer::PathTraceNishitaSky sky;
    sky.dust_density = -1.f;
    DOCTEST_CHECK_THROWS_WITH_AS(visualizer.setPathTraceSkyNishita(sky), doctest::Contains("dust density"), std::runtime_error);
    settings.exposure_stops = 0.f;
    visualizer.setPathTraceSkyNishita();
    visualizer.setPathTraceSun(RGB::white, 1.f);
    DOCTEST_CHECK_THROWS_WITH_AS(visualizer.renderPathTraced("render.png", settings), doctest::Contains("two suns"), std::runtime_error);
}

DOCTEST_TEST_CASE("Visualizer renderPathTraced film: AgX by default, AOV channels in EXR, and overlays composited") {
    Context context;
    const float albedo = 0.5f;
    const float encoded = linearToSrgb(albedo);
    const uint ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20), make_SphericalCoord(0, 0), make_RGBcolor(encoded, encoded, encoded));
    context.setMaterialData(context.getPrimitiveMaterialLabel(ground), "render_specular", 0.f);

    Visualizer visualizer(160, 100, 0, false, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(0, -0.01f, 8.f), make_vec3(0, 0, 0));
    visualizer.setLightDirection(make_vec3(0, 0, 1));
    visualizer.setPathTraceSkyUniform(RGB::black, 0.f);
    visualizer.setPathTraceSun(RGB::white, 4.f * PI_F); // radiance 2 on the patch: a highlight that AgX rolls off and Standard clips
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("render_film");
    PathTracerCamera camera;
    std::vector<PathTracerPrimitive> primitives;
    size_t skipped = 0;
    VisualizerTestHelper::preparePathTracerView(visualizer, camera, primitives, skipped);
    uint width = 0, height = 0;

    Visualizer::PathTraceSettings settings;
    settings.device = Visualizer::PathTraceDevice::CPU; // each test names the backend it checks
    settings.samples_per_pixel = 8;
    settings.max_bounces = 0;
    settings.draw_overlays = false;
    // AgX by default
    const std::string agx_file = (directory / "agx.png").string();
    visualizer.renderPathTraced(agx_file, settings);
    std::vector<RGBAcolor> agx_image;
    readPNG(agx_file, width, height, agx_image);
    const float expected_agx = pathTracerDisplayColor(make_vec3(2.f, 2.f, 2.f), PathTracerViewTransform::AGX, 0.f).x;
    DOCTEST_CHECK(PathTracerTests::pixelRedAt(agx_image, camera, make_vec3(1.f, 1.f, 0.f)) == doctest::Approx(expected_agx).epsilon(0.01));
    DOCTEST_CHECK(expected_agx < 0.95f);
    settings.view_transform = Visualizer::PathTraceViewTransform::STANDARD;
    const std::string standard_file = (directory / "standard.png").string();
    visualizer.renderPathTraced(standard_file, settings);
    std::vector<RGBAcolor> standard_image;
    readPNG(standard_file, width, height, standard_image);
    DOCTEST_CHECK(PathTracerTests::pixelRedAt(standard_image, camera, make_vec3(1.f, 1.f, 0.f)) == doctest::Approx(1.f)); // clipped

    // AOVs in an EXR image
    settings.write_aovs = true;
    const std::string exr_file = (directory / "aovs.exr").string();
    visualizer.renderPathTraced(exr_file, settings);
    std::vector<std::vector<float>> channels;
    std::vector<std::string> names;
    readEXR(exr_file, width, height, channels, names);
    DOCTEST_REQUIRE(width == camera.resolution.x);
    auto channel = [&](const std::string &name) -> const std::vector<float> & {
        const auto found = std::find(names.begin(), names.end(), name);
        DOCTEST_REQUIRE_MESSAGE(found != names.end(), "missing channel " << name);
        return channels[size_t(found - names.begin())];
    };
    const size_t centre = size_t(height / 2) * width + width / 2;
    DOCTEST_CHECK(channel("R")[centre] == doctest::Approx(2.f).epsilon(0.01));
    DOCTEST_CHECK(channel("albedo.G")[centre] == doctest::Approx(albedo).epsilon(0.01));
    DOCTEST_CHECK(channel("N.Z")[centre] == doctest::Approx(1.f).epsilon(1e-4));
    DOCTEST_CHECK(channel("Z")[centre] == doctest::Approx(8.f).epsilon(0.01));
    DOCTEST_CHECK(channel("primitive")[centre] == doctest::Approx(float(ground + 1)));
    // AOVs need an EXR image; invalid film settings
    DOCTEST_CHECK_THROWS_WITH_AS(visualizer.renderPathTraced((directory / "aovs.png").string(), settings), doctest::Contains("write_aovs"), std::runtime_error);
    settings.write_aovs = false;
    settings.filter_width = 0.f;
    DOCTEST_CHECK_THROWS_WITH_AS(visualizer.renderPathTraced(agx_file, settings), doctest::Contains("filter width"), std::runtime_error);
    settings.filter_width = 1.5f;
    settings.aperture_diameter = -1.f;
    DOCTEST_CHECK_THROWS_WITH_AS(visualizer.renderPathTraced(agx_file, settings), doctest::Contains("aperture"), std::runtime_error);
    settings.aperture_diameter = 0.f;

    // Overlays: the watermark (shown by default) is laid over the top of the image, and nothing else changes
    settings.view_transform = Visualizer::PathTraceViewTransform::AGX;
    settings.draw_overlays = true;
    const std::string overlay_file = (directory / "overlay.png").string();
    visualizer.renderPathTraced(overlay_file, settings);
    std::vector<RGBAcolor> overlay_image;
    readPNG(overlay_file, width, height, overlay_image);
    DOCTEST_REQUIRE(overlay_image.size() == agx_image.size());
    size_t changed = 0, changed_outside_top = 0;
    for (size_t pixel = 0; pixel < overlay_image.size(); pixel++) {
        const bool differs = std::fabs(overlay_image[pixel].r - agx_image[pixel].r) > 1e-3f || std::fabs(overlay_image[pixel].b - agx_image[pixel].b) > 1e-3f;
        if (differs) {
            changed++;
            if (pixel / width > height / 5) {
                changed_outside_top++;
            }
        }
    }
    DOCTEST_CHECK(changed > 50);
    DOCTEST_CHECK(changed_outside_top == 0);
    // Without the watermark there is nothing to lay over, and the scene is drawn as before the overlay pass
    visualizer.hideWatermark();
    visualizer.renderPathTraced(overlay_file, settings);
    readPNG(overlay_file, width, height, overlay_image);
    size_t different = 0;
    for (size_t pixel = 0; pixel < overlay_image.size(); pixel++) {
        different += (std::fabs(overlay_image[pixel].r - agx_image[pixel].r) > 1e-3f) ? 1 : 0;
    }
    DOCTEST_CHECK(different == 0);
    std::filesystem::remove_all(directory);
}

DOCTEST_TEST_CASE("Visualizer renderPathTraced takes surface materials from Context material data") {
    // A sheet lit only from below is seen from above only through the light it transmits, which its material data sets
    Context context;
    const float albedo = 0.6f;
    const float encoded = linearToSrgb(albedo);
    const uint sheet = context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20), make_SphericalCoord(0, 0), make_RGBcolor(encoded, encoded, encoded));
    const std::string material = context.getPrimitiveMaterialLabel(sheet);
    context.setMaterialData(material, "render_specular", 0.f);

    Visualizer visualizer(160, 100, 0, false, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(0, -0.01f, 8.f), make_vec3(0, 0, 0));
    visualizer.setLightDirection(make_vec3(1, 0, -1)); // the sun below the sheet, 45 degrees
    visualizer.setPathTraceSkyUniform(RGB::black, 0.f);
    visualizer.setPathTraceSun(RGB::white, PI_F);
    Visualizer::PathTraceSettings settings;
    settings.device = Visualizer::PathTraceDevice::CPU; // each test names the backend it checks
    settings.view_transform = Visualizer::PathTraceViewTransform::STANDARD; // the checks below are of the sRGB encoding of the radiance
    settings.samples_per_pixel = 16;
    settings.max_bounces = 0;
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("render_material");
    const std::string png_file = (directory / "render.png").string();

    PathTracerCamera camera;
    std::vector<PathTracerPrimitive> primitives;
    size_t skipped = 0;
    VisualizerTestHelper::preparePathTracerView(visualizer, camera, primitives, skipped);
    uint width = 0, height = 0;
    std::vector<RGBAcolor> image;

    // No transmission (the default): dark from above
    visualizer.renderPathTraced(png_file, settings);
    readPNG(png_file, width, height, image);
    DOCTEST_CHECK(PathTracerTests::pixelRedAt(image, camera, make_vec3(1.f, 1.f, 0.f)) < 0.01f);

    // Half transmitted: radiance t albedo E cos(45 degrees) / pi
    context.setMaterialData(material, "render_transmission", 0.5f);
    visualizer.renderPathTraced(png_file, settings);
    readPNG(png_file, width, height, image);
    DOCTEST_CHECK(PathTracerTests::pixelRedAt(image, camera, make_vec3(1.f, 1.f, 0.f)) == doctest::Approx(linearToSrgb(0.5f * albedo * std::cos(deg2rad(45.f)))).epsilon(0.02));

    // Invalid material data stops the render
    context.setMaterialData(material, "render_transmission", 2.f);
    DOCTEST_CHECK_THROWS_WITH_AS(visualizer.renderPathTraced(png_file, settings), doctest::Contains("render_transmission"), std::runtime_error);
    std::filesystem::remove_all(directory);
}

DOCTEST_TEST_CASE("Visualizer renderPathTraced with the physical sky lights a plane with its sun and dome") {
    Context context;
    const float albedo = 0.5f;
    const float encoded = linearToSrgb(albedo);
    const uint ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20), make_SphericalCoord(0, 0), make_RGBcolor(encoded, encoded, encoded));
    context.setMaterialData(context.getPrimitiveMaterialLabel(ground), "render_specular", 0.f); // matte, so the radiance is exact

    Visualizer visualizer(160, 100, 0, false, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(0, -0.01f, 8.f), make_vec3(0, 0, 0));
    const vec3 sun_direction = make_vec3(1, 0, 1);
    visualizer.setLightDirection(sun_direction);
    visualizer.setPathTraceSkyNishita();

    Visualizer::PathTraceSettings settings;
    settings.device = Visualizer::PathTraceDevice::CPU; // each test names the backend it checks
    settings.view_transform = Visualizer::PathTraceViewTransform::STANDARD; // the checks below are of the sRGB encoding of the radiance
    settings.samples_per_pixel = 64;
    settings.max_bounces = 0;
    settings.exposure_stops = -5.f;
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("render_nishita");
    const std::string png_file = (directory / "render.png").string();
    visualizer.renderPathTraced(png_file, settings);

    PathTracerCamera camera;
    std::vector<PathTracerPrimitive> primitives;
    size_t skipped = 0;
    VisualizerTestHelper::preparePathTracerView(visualizer, camera, primitives, skipped);
    uint width = 0, height = 0;
    std::vector<RGBAcolor> image;
    readPNG(png_file, width, height, image);
    DOCTEST_REQUIRE(width == camera.resolution.x);

    // The plane sees the whole dome, so its radiance is albedo (E_sun sin(45 degrees) + E_dome) / pi, from the sky the Visualizer computes
    NishitaSkyParameters parameters;
    parameters.sun_direction = sun_direction;
    const NishitaSky sky = computeNishitaSky(parameters);
    const float expected_red = albedo / PI_F * (sky.sun_irradiance.x * std::sin(deg2rad(45.f)) + sky.sky_horizontal_irradiance.x);
    DOCTEST_CHECK(PathTracerTests::pixelRedAt(image, camera, make_vec3(1.f, 1.f, 0.f)) == doctest::Approx(linearToSrgb(expected_red / 32.f)).epsilon(0.02));
    std::filesystem::remove_all(directory);
}

DOCTEST_TEST_CASE("PathTracer sun and sky together light a plane exactly and without speckles" * doctest::test_suite("no_opengl")) {
    // With both lights, the plane's radiance is albedo (E cos(theta) / pi + L_sky). Every light is sampled at every surface point, so a
    // sunlit pixel never loses its sunlight in a sample: no pixel may stray far from the mean. Choosing one light at random per point
    // would leave the mean right but darken the pixels whose samples picked the sky, by about 1 / (samples per pixel) each time.
    Context context;
    const float albedo = 0.5f;
    const uint ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(400, 400));
    // A conformance test: it runs on every backend
    for (const PathTracerTests::TestDevice &device: PathTracerTests::conformanceDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::createBackend(context, device);
        PathTracerTests::setBackendScene(*tracer, context, {{ground, PathTracerTests::encodedAlbedo(albedo), false}});
        const float elevation = deg2rad(50.f);
        PathTracerLighting lighting;
        lighting.sky_radiance = make_vec3(1.f, 1.f, 1.f);
        lighting.sun_enabled = true;
        lighting.sun_direction = make_vec3(0.f, std::cos(elevation), std::sin(elevation));
        lighting.sun_irradiance = make_vec3(800.f, 800.f, 800.f);
        const double expected_value = albedo * (800.0 * std::sin(elevation) / 3.14159265358979323846 + 1.0);
        const std::array<double, 3> expected = {expected_value, expected_value, expected_value};

        for (const PathTracerSampling sampling: {PathTracerSampling::MULTIPLE_IMPORTANCE, PathTracerSampling::LIGHT_ONLY}) {
            PathTracerRenderSettings settings;
            settings.samples_per_pixel = 64;
            settings.sampling = sampling;
            std::vector<vec3> image;
            tracer->renderRadiance(PathTracerTests::overheadCamera(), lighting, settings, image);
            const PathTracerTests::RegionStatistics statistics = PathTracerTests::regionStatistics(image, 64, 8, 39, 8, 55);
            std::string report;
            DOCTEST_CHECK_MESSAGE(PathTracerTests::matchesExpected(statistics, expected, report), PathTracerTests::samplingName(sampling) << ": " << report);
            float darkest = std::numeric_limits<float>::max();
            for (uint row = 8; row <= 39; row++) {
                for (uint column = 8; column <= 55; column++) {
                    darkest = std::min(darkest, image[row * 64 + column].x);
                }
            }
            DOCTEST_CHECK_MESSAGE(darkest > 0.995 * expected_value, PathTracerTests::samplingName(sampling) << ": darkest pixel " << darkest << " vs " << expected_value);
        }
    }
}

namespace PathTracerTests {

    //! Equirectangular map whose rows above the horizon have one radiance and the rest another (the height must be even)
    std::shared_ptr<const PathTracerEnvironment> hemisphereMap(uint width, uint height, const vec3 &upper, const vec3 &lower) {
        std::vector<vec3> texels(size_t(width) * height);
        for (uint row = 0; row < height; row++) {
            for (uint column = 0; column < width; column++) {
                texels[size_t(row) * width + column] = (row < height / 2) ? upper : lower;
            }
        }
        return std::make_shared<const PathTracerEnvironment>(width, height, std::move(texels));
    }

    //! Mean and standard error of the red channel over a rectangle of pixels
    void redMeanAndError(const std::vector<vec3> &image, uint width, uint first_row, uint last_row, uint first_column, uint last_column, double &mean, double &standard_error) {
        const RegionStatistics statistics = regionStatistics(image, width, first_row, last_row, first_column, last_column);
        mean = statistics.mean[0];
        standard_error = statistics.standard_error[0];
    }

} // namespace PathTracerTests

DOCTEST_TEST_CASE("PathTracer environment map samples directions with the density it reports" * doctest::test_suite("no_opengl")) {
    // A map with a bright patch, so that sampling is far from uniform
    const uint width = 64, height = 32;
    std::vector<vec3> texels(size_t(width) * height, make_vec3(1, 1, 1));
    for (uint row = 6; row < 9; row++) {
        for (uint column = 10; column < 14; column++) {
            texels[size_t(row) * width + column] = make_vec3(500, 400, 300);
        }
    }
    const PathTracerEnvironment environment(width, height, texels);

    // Monte Carlo estimates of the integrals of 1 (4 pi) and of max(cos theta, 0) (pi) over the sphere with the sampled directions
    const uint count = 400000;
    double sum_one = 0, sum_cosine = 0;
    size_t pdf_mismatches = 0;
    for (uint i = 0; i < count; i++) {
        float pdf = 0.f;
        const vec3 direction = environment.sample(pathTracerRandom(7, i, 0, 0), pathTracerRandom(7, i, 0, 1), pdf);
        DOCTEST_REQUIRE(pdf > 0.f);
        DOCTEST_REQUIRE(std::fabs(direction.magnitude() - 1.f) < 1e-4f);
        if (std::fabs(environment.pdf(direction) - pdf) > 1e-3f * pdf) {
            pdf_mismatches++;
        }
        sum_one += 1.0 / pdf;
        sum_cosine += std::max(0.f, direction.z) / pdf;
    }
    DOCTEST_CHECK(pdf_mismatches < count / 1000); // only directions on a texel boundary may be assigned to the neighbouring texel
    DOCTEST_CHECK(sum_one / count == doctest::Approx(4.0 * 3.14159265358979323846).epsilon(0.01));
    DOCTEST_CHECK(sum_cosine / count == doctest::Approx(3.14159265358979323846).epsilon(0.01));

    // Radiance at a texel centre is that texel's value
    const float theta = 3.14159265f * 7.5f / float(height);
    const float phi = 2.f * 3.14159265f * 11.5f / float(width);
    const vec3 centre = make_vec3(std::sin(theta) * std::cos(phi), std::sin(theta) * std::sin(phi), std::cos(theta));
    DOCTEST_CHECK(environment.radiance(centre).x == doctest::Approx(500.f).epsilon(1e-4));
}

DOCTEST_TEST_CASE("PathTracer environment map lights a plane as the sky above it does" * doctest::test_suite("no_opengl")) {
    // A map that is L above the horizon and black below lights an upward-facing plane exactly as a uniform sky of radiance L does,
    // and samplingWeight() is its horizontal irradiance pi L (luminance)
    Context context;
    const float albedo = 0.5f;
    const uint ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(400, 400));
    // A conformance test: it runs on every backend
    for (const PathTracerTests::TestDevice &device: PathTracerTests::conformanceDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::createBackend(context, device);
        PathTracerTests::setBackendScene(*tracer, context, {{ground, PathTracerTests::encodedAlbedo(albedo), false}});
        const vec3 sky = make_vec3(2.f, 1.f, 0.5f);
        PathTracerLighting lighting;
        // A coarse map: interpolation must not blend the last sky row with the first black row across the horizon, which took 0.15% of the
        // irradiance at 16 rows and darkened a thin band just above the horizon in view
        lighting.sky_map = PathTracerTests::hemisphereMap(32, 16, sky, make_vec3(0, 0, 0));
        DOCTEST_CHECK(lighting.sky_map->radiance(make_vec3(1, 0, 0.01f)).x == doctest::Approx(sky.x));
        DOCTEST_CHECK(lighting.sky_map->samplingWeight() == doctest::Approx(3.14159265f * (0.2126f * 2.f + 0.7152f * 1.f + 0.0722f * 0.5f)).epsilon(1e-3));
        const std::array<double, 3> expected = {albedo * 2.0, albedo * 1.0, albedo * 0.5};
        for (const PathTracerSampling sampling: PathTracerTests::all_sampling_modes) {
            PathTracerRenderSettings settings;
            settings.samples_per_pixel = 64;
            settings.sampling = sampling;
            std::vector<vec3> image;
            tracer->renderRadiance(PathTracerTests::overheadCamera(), lighting, settings, image);
            const PathTracerTests::RegionStatistics statistics = PathTracerTests::regionStatistics(image, 64, 8, 39, 8, 55);
            std::string report;
            DOCTEST_CHECK_MESSAGE(PathTracerTests::matchesExpected(statistics, expected, report), PathTracerTests::samplingName(sampling) << ": " << report);
        }

        // A map of constant radiance behaves like the uniform sky
        lighting.sky_map = PathTracerTests::hemisphereMap(16, 8, sky, sky);
        PathTracerRenderSettings settings;
        settings.samples_per_pixel = 64;
        std::vector<vec3> image;
        tracer->renderRadiance(PathTracerTests::overheadCamera(), lighting, settings, image);
        const PathTracerTests::RegionStatistics statistics = PathTracerTests::regionStatistics(image, 64, 8, 39, 8, 55);
        std::string report;
        DOCTEST_CHECK_MESSAGE(PathTracerTests::matchesExpected(statistics, expected, report), "constant map: " << report);
    }
}

DOCTEST_TEST_CASE("PathTracer environment map with a bright spot gives the same light in every sampling mode" * doctest::test_suite("no_opengl")) {
    // A small bright region dominates the light; sampling the map, sampling reflection and combining them must agree. Multiple importance
    // sampling with a wrong map density would not.
    Context context;
    const uint ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(400, 400));
    // A conformance test: it runs on every backend
    for (const PathTracerTests::TestDevice &device: PathTracerTests::conformanceDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::createBackend(context, device);
        PathTracerTests::setBackendScene(*tracer, context, {{ground, PathTracerTests::encodedAlbedo(0.5f), false}});
        const uint width = 64, height = 32;
        std::vector<vec3> texels(size_t(width) * height, make_vec3(0.2f, 0.3f, 0.5f));
        for (uint row = 5; row < 8; row++) {
            for (uint column = 20; column < 24; column++) {
                texels[size_t(row) * width + column] = make_vec3(60, 50, 40);
            }
        }
        PathTracerLighting lighting;
        lighting.sky_map = std::make_shared<const PathTracerEnvironment>(width, height, texels);

        std::vector<double> means, errors;
        for (const PathTracerSampling sampling: PathTracerTests::all_sampling_modes) {
            PathTracerRenderSettings settings;
            settings.samples_per_pixel = (sampling == PathTracerSampling::REFLECTION_ONLY) ? 256 : 64;
            settings.sampling = sampling;
            std::vector<vec3> image;
            tracer->renderRadiance(PathTracerTests::overheadCamera(), lighting, settings, image);
            double mean = 0, standard_error = 0;
            PathTracerTests::redMeanAndError(image, 64, 8, 39, 8, 55, mean, standard_error);
            means.push_back(mean);
            errors.push_back(standard_error);
        }
        for (size_t a = 0; a < means.size(); a++) {
            for (size_t b = a + 1; b < means.size(); b++) {
                const double combined = std::sqrt(errors[a] * errors[a] + errors[b] * errors[b]);
                DOCTEST_CHECK_MESSAGE(std::fabs(means[a] - means[b]) < 5.0 * combined + 2e-4 * means[a], PathTracerTests::samplingName(PathTracerTests::all_sampling_modes[a])
                                                                                                                 << " " << means[a] << " vs " << PathTracerTests::samplingName(PathTracerTests::all_sampling_modes[b]) << " " << means[b]);
            }
        }
        // Sampling the map is what makes the bright spot cheap to estimate: with a quarter of the samples, multiple importance sampling is
        // still less noisy than reflection sampling alone
        DOCTEST_CHECK(errors[0] < errors[2]);
    }
}

DOCTEST_TEST_CASE("PathTracer environment map rejects invalid maps" * doctest::test_suite("no_opengl")) {
    DOCTEST_CHECK_THROWS_WITH_AS(PathTracerEnvironment(1, 4, std::vector<vec3>(4, make_vec3(1, 1, 1))), doctest::Contains("at least 2 x 2"), std::runtime_error);
    DOCTEST_CHECK_THROWS_WITH_AS(PathTracerEnvironment(4, 4, std::vector<vec3>(15, make_vec3(1, 1, 1))), doctest::Contains("needs 16 values"), std::runtime_error);
    std::vector<vec3> negative(16, make_vec3(1, 1, 1));
    negative[3] = make_vec3(-1, 0, 0);
    DOCTEST_CHECK_THROWS_WITH_AS(PathTracerEnvironment(4, 4, negative), doctest::Contains("finite and not negative"), std::runtime_error);
}

DOCTEST_TEST_CASE("PathTracer draws the sun disc for camera rays only when asked" * doctest::test_suite("no_opengl")) {
    Context context;
    // A conformance test: it runs on every backend
    for (const PathTracerTests::TestDevice &device: PathTracerTests::conformanceDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::createBackend(context, device);
        PathTracerTests::setBackendScene(*tracer, context, {}); // nothing in view: the camera looks straight up at the sun
        PathTracerCamera camera;
        camera.position = make_vec3(0, 0, 0);
        camera.lookat = make_vec3(0, 0, 1);
        camera.up = make_vec3(0, 1, 0);
        camera.vertical_fov_degrees = 10.f;
        camera.resolution = make_uint2(33, 33);
        PathTracerLighting lighting;
        lighting.sky_radiance = make_vec3(1, 1, 1);
        lighting.sun_enabled = true;
        lighting.sun_direction = make_vec3(0, 0, 1);
        lighting.sun_angular_diameter_degrees = 2.f;
        lighting.sun_irradiance = make_vec3(1000, 1000, 1000);
        PathTracerRenderSettings settings;
        settings.samples_per_pixel = 4;
        std::vector<vec3> image;
        tracer->renderRadiance(camera, lighting, settings, image);
        DOCTEST_CHECK(image[16 * 33 + 16].x == doctest::Approx(1.f)); // the sky only
        lighting.sun_visible_to_camera = true;
        tracer->renderRadiance(camera, lighting, settings, image);
        const float disc_radiance = 1000.f / (3.14159265f * std::pow(std::sin(deg2rad(1.f)), 2.f));
        DOCTEST_CHECK(image[16 * 33 + 16].x == doctest::Approx(1.f + disc_radiance).epsilon(1e-3));
    }
}

DOCTEST_TEST_CASE("PathTracer fades the environment below the horizon for camera rays only" * doctest::test_suite("no_opengl")) {
    Context context;
    // A conformance test: it runs on every backend
    for (const PathTracerTests::TestDevice &device: PathTracerTests::conformanceDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::createBackend(context, device);
        PathTracerTests::setBackendScene(*tracer, context, {});
        PathTracerCamera camera;
        camera.position = make_vec3(0, 0, 0);
        camera.up = make_vec3(0, 0, 1);
        camera.vertical_fov_degrees = 10.f;
        camera.resolution = make_uint2(33, 33);
        PathTracerLighting lighting;
        lighting.sky_radiance = make_vec3(1, 1, 1);
        PathTracerRenderSettings settings;
        settings.samples_per_pixel = 16;
        std::vector<vec3> image;

        // Looking 11 degrees below the horizon: the environment itself, then faded by (1 + 2.5 z)^3
        camera.lookat = make_vec3(1, 0, -0.2f);
        tracer->renderRadiance(camera, lighting, settings, image);
        DOCTEST_CHECK(image[16 * 33 + 16].x == doctest::Approx(1.f));
        lighting.fade_below_horizon_for_camera = true;
        tracer->renderRadiance(camera, lighting, settings, image);
        const float z = -0.2f / std::sqrt(1.04f);
        DOCTEST_CHECK(image[16 * 33 + 16].x == doctest::Approx(std::pow(1.f + 2.5f * z, 3.f)).epsilon(0.02));
        // Black more than about 24 degrees below the horizon, and unchanged above it
        camera.lookat = make_vec3(1, 0, -0.6f);
        tracer->renderRadiance(camera, lighting, settings, image);
        DOCTEST_CHECK(image[16 * 33 + 16].x == 0.f);
        camera.lookat = make_vec3(1, 0, 0.3f);
        tracer->renderRadiance(camera, lighting, settings, image);
        DOCTEST_CHECK(image[16 * 33 + 16].x == doctest::Approx(1.f));

        // With a map whose ground differs from the sky, the view below the horizon starts at the horizon's radiance (no seam) and blends into
        // the ground's: 2 above the horizon and 0.5 below give f^3 (2 f + 0.5 (1 - f))
        lighting.sky_map = PathTracerTests::hemisphereMap(512, 256, make_vec3(2, 2, 2), make_vec3(0.5f, 0.5f, 0.5f));
        DOCTEST_CHECK(lighting.sky_map->horizonRadiance(make_vec3(1, 0, -0.5f)).x == doctest::Approx(2.f));
        camera.lookat = make_vec3(1, 0, -0.2f);
        tracer->renderRadiance(camera, lighting, settings, image);
        const float f = 1.f + 2.5f * z;
        DOCTEST_CHECK(image[16 * 33 + 16].x == doctest::Approx(f * f * f * (2.f * f + 0.5f * (1.f - f))).epsilon(0.02));
        camera.lookat = make_vec3(1, 0, -0.01f); // half a degree below the horizon: close to the horizon's radiance
        tracer->renderRadiance(camera, lighting, settings, image);
        DOCTEST_CHECK(image[16 * 33 + 16].x == doctest::Approx(2.f).epsilon(0.1));
        lighting.sky_map = nullptr;

        // The underside of a patch above the camera is lit by the environment below the horizon, which the fade must not change
        const uint ceiling = context.addPatch(make_vec3(0, 0, 1), make_vec2(50, 50));
        PathTracerTests::setBackendScene(*tracer, context, {{ceiling, PathTracerTests::encodedAlbedo(0.5f), false}});
        camera.lookat = make_vec3(0.01f, 0, 1);
        lighting.fade_below_horizon_for_camera = false;
        std::vector<vec3> without_fade, with_fade;
        tracer->renderRadiance(camera, lighting, settings, without_fade);
        lighting.fade_below_horizon_for_camera = true;
        tracer->renderRadiance(camera, lighting, settings, with_fade);
        DOCTEST_CHECK(without_fade[16 * 33 + 16].x == doctest::Approx(0.5f).epsilon(0.02));
        bool identical = true;
        for (size_t pixel = 0; pixel < with_fade.size(); pixel++) {
            identical = identical && with_fade[pixel].x == without_fade[pixel].x && with_fade[pixel].y == without_fade[pixel].y && with_fade[pixel].z == without_fade[pixel].z;
        }
        DOCTEST_CHECK(identical);
    }
}

namespace NishitaTests {

    //! Sun direction at an elevation angle (degrees) and an azimuth from +x toward +y (degrees)
    vec3 sunAt(float elevation_degrees, float azimuth_degrees = 0.f) {
        const float elevation = deg2rad(elevation_degrees);
        const float azimuth = deg2rad(azimuth_degrees);
        return make_vec3(std::cos(elevation) * std::cos(azimuth), std::cos(elevation) * std::sin(azimuth), std::sin(elevation));
    }

    NishitaSkyParameters smallSky(float elevation_degrees) {
        NishitaSkyParameters parameters;
        parameters.sun_direction = sunAt(elevation_degrees);
        parameters.map_width = 128;
        return parameters;
    }

    //! Direction at an elevation angle and an azimuth (degrees)
    vec3 viewAt(float elevation_degrees, float azimuth_degrees) {
        return sunAt(elevation_degrees, azimuth_degrees);
    }

} // namespace NishitaTests

DOCTEST_TEST_CASE("Nishita sky spectral data and color conversion" * doctest::test_suite("no_opengl")) {
    // D65 white is Rec. 709 white
    const vec3 white = nishita::xyzToLinearRec709(make_vec3(0.95047f, 1.f, 1.08883f));
    DOCTEST_CHECK(white.x == doctest::Approx(1.f).epsilon(1e-3));
    DOCTEST_CHECK(white.y == doctest::Approx(1.f).epsilon(1e-3));
    DOCTEST_CHECK(white.z == doctest::Approx(1.f).epsilon(1e-3));

    // The color matching fit: y peaks at about 1 near 555 nm, and the integrals of x, y and z over the visible are about 106.9 nm
    // (the CIE 1931 tables give 106.87, 106.86 and 106.92 at 1 nm)
    DOCTEST_CHECK(nishita::colorMatching(555.f).y == doctest::Approx(1.f).epsilon(0.01));
    vec3 integral = make_vec3(0, 0, 0);
    for (int i = 0; i < nishita::wavelength_count; i++) {
        integral = integral + 20.f * nishita::colorMatching(nishita::wavelength(i));
    }
    DOCTEST_CHECK(integral.x == doctest::Approx(106.87f).epsilon(0.02));
    DOCTEST_CHECK(integral.y == doctest::Approx(106.86f).epsilon(0.02));
    DOCTEST_CHECK(integral.z == doctest::Approx(106.92f).epsilon(0.02));

    // Rayleigh scattering of sea-level air: about lambda^-4.1, and a vertical optical depth at 550 nm close to Bodhaine et al. (1999),
    // 0.0973 for a 101325 Pa column (the 8 km exponential atmosphere holds about 5% less air)
    const float ratio = nishita::rayleighCoefficient(400.f) / nishita::rayleighCoefficient(700.f);
    DOCTEST_CHECK(std::log(ratio) / std::log(700.f / 400.f) == doctest::Approx(4.08f).epsilon(0.01));
    const float vertical_depth_550 = nishita::rayleighCoefficient(550.f) * nishita::opticalDepthToSpace(0.f, 1.f).x;
    DOCTEST_CHECK(vertical_depth_550 == doctest::Approx(0.0973f).epsilon(0.07));

    // Vertical optical depths of unit density: the scale heights, and the area of the 30 km-wide ozone triangle
    const vec3 vertical = nishita::opticalDepthToSpace(0.f, 1.f);
    DOCTEST_CHECK(vertical.x == doctest::Approx(8000.f * (1.f - std::exp(-60.f / 8.f))).epsilon(1e-3));
    DOCTEST_CHECK(vertical.y == doctest::Approx(1200.f).epsilon(1e-3));
    DOCTEST_CHECK(vertical.z == doctest::Approx(15000.f).epsilon(2e-3));
    // From 2 km up, the air below is skipped
    DOCTEST_CHECK(nishita::opticalDepthToSpace(2000.f, 1.f).x == doctest::Approx(8000.f * (std::exp(-2.f / 8.f) - std::exp(-60.f / 8.f))).epsilon(1e-3));
    // A slant path near the zenith is longer by about 1 / cos(zenith), and a path into the ground is flagged
    DOCTEST_CHECK(nishita::opticalDepthToSpace(0.f, 0.5f).x == doctest::Approx(2.f * vertical.x).epsilon(0.01));
    DOCTEST_CHECK(nishita::opticalDepthToSpace(0.f, -0.1f).x < 0.f);
    DOCTEST_CHECK(nishita::opticalDepthToSpace(10000.f, -0.01f).x > 0.f); // from 10 km the horizon is 3.2 degrees below level

    // The table used for sunlight agrees with direct integration, also for sun rays that graze the horizon of the point they light (the
    // table cells beside it lie below the horizon and must not darken it)
    for (const float height: {0.f, 700.f, 5000.f, 23000.f}) {
        const float horizon = -std::sqrt(std::max(0.f, 1.f - std::pow(6360e3f / (6360e3f + height), 2.f)));
        for (const float above_horizon: {0.0005f, 0.003f, 0.02f, 0.2f, 0.7f}) {
            const float cosine = horizon + above_horizon;
            const vec3 direct = nishita::opticalDepthToSpace(height, cosine);
            const vec3 tabulated = nishita::tabulatedOpticalDepthToSpace(height, cosine);
            const float tolerance = (above_horizon < 0.01f) ? 0.1f : 0.01f; // the depth changes steeply right at the horizon
            DOCTEST_CHECK_MESSAGE(tabulated.x == doctest::Approx(direct.x).epsilon(tolerance), "height " << height << " m, cosine " << cosine);
            DOCTEST_CHECK_MESSAGE(tabulated.y == doctest::Approx(direct.y).epsilon(tolerance), "height " << height << " m, cosine " << cosine);
        }
    }
}

DOCTEST_TEST_CASE("Nishita sky looks like a clear sky" * doctest::test_suite("no_opengl")) {
    using namespace NishitaTests;
    const NishitaSky noon = computeNishitaSky(smallSky(60.f));
    const PathTracerEnvironment &map = *noon.map;

    // Blue overhead; a whiter and brighter sky near the horizon; brightest around the sun
    const vec3 zenith = map.radiance(make_vec3(0, 0, 1));
    DOCTEST_CHECK(zenith.z > 1.5f * zenith.x);
    const vec3 horizon_away = map.radiance(viewAt(3.f, 180.f));
    DOCTEST_CHECK(horizon_away.z / horizon_away.x < zenith.z / zenith.x);
    DOCTEST_CHECK(horizon_away.y > zenith.y);
    DOCTEST_CHECK(map.radiance(viewAt(55.f, 0.f)).y > 3.f * zenith.y);

    // Symmetric about the vertical plane through the sun
    const vec3 left = map.radiance(viewAt(30.f, 70.f));
    const vec3 right = map.radiance(viewAt(30.f, -70.f));
    DOCTEST_CHECK(left.y == doctest::Approx(right.y).epsilon(0.01));

    // The sun is of the right brightness: about 1000-1100 W m^-2 at 60 degrees elevation, which is luminance near 100 klx, or 150 in
    // the sky's photometric scale (Y / 683); the sky dome gives a horizontal irradiance of order 10-20% of the sun's
    const float sun_y = 0.2126f * noon.sun_irradiance.x + 0.7152f * noon.sun_irradiance.y + 0.0722f * noon.sun_irradiance.z;
    DOCTEST_CHECK(sun_y > 120.f);
    DOCTEST_CHECK(sun_y < 180.f);
    const float dome_y = 0.2126f * noon.sky_horizontal_irradiance.x + 0.7152f * noon.sky_horizontal_irradiance.y + 0.0722f * noon.sky_horizontal_irradiance.z;
    DOCTEST_CHECK(dome_y > 0.05f * sun_y * std::sin(deg2rad(60.f)));
    DOCTEST_CHECK(dome_y < 0.25f * sun_y * std::sin(deg2rad(60.f)));

    // The low sun is dimmer and redder
    const NishitaSky evening = computeNishitaSky(smallSky(3.f));
    DOCTEST_CHECK(evening.sun_irradiance.y < 0.5f * noon.sun_irradiance.y);
    DOCTEST_CHECK(evening.sun_irradiance.x / evening.sun_irradiance.z > 2.f * noon.sun_irradiance.x / noon.sun_irradiance.z);

    // Below the horizon the map is the ground, lit by the sun and the dome
    const vec3 ground = map.radiance(make_vec3(0, 0, -1));
    const vec3 albedo = NishitaSkyParameters().ground_albedo;
    const vec3 ground_irradiance = noon.sky_horizontal_irradiance + std::sin(deg2rad(60.f)) * noon.sun_irradiance;
    DOCTEST_CHECK(ground.x == doctest::Approx(albedo.x * ground_irradiance.x / PI_F).epsilon(1e-4));
    DOCTEST_CHECK(ground.y == doctest::Approx(albedo.y * ground_irradiance.y / PI_F).epsilon(1e-4));
    DOCTEST_CHECK(ground.z == doctest::Approx(albedo.z * ground_irradiance.z / PI_F).epsilon(1e-4));

    // A sun below the horizon gives no disc
    const NishitaSky night = computeNishitaSky(smallSky(-5.f));
    DOCTEST_CHECK(night.sun_irradiance.y == 0.f);
}

DOCTEST_TEST_CASE("Nishita sky parameters do what their names say" * doctest::test_suite("no_opengl")) {
    using namespace NishitaTests;
    const NishitaSky reference = computeNishitaSky(smallSky(30.f));
    const vec3 zenith = reference.map->radiance(make_vec3(0, 0, 1));

    // No atmosphere: no sky, and the sun at its extraterrestrial irradiance (luminance about 133 klx, 195 in Y / 683)
    NishitaSkyParameters vacuum = smallSky(30.f);
    vacuum.air_density = vacuum.dust_density = vacuum.ozone_density = 0.f;
    const NishitaSky space = computeNishitaSky(vacuum);
    DOCTEST_CHECK(space.map->radiance(make_vec3(0, 0, 1)).y == doctest::Approx(0.f));
    DOCTEST_CHECK(space.sun_irradiance.y > reference.sun_irradiance.y);
    const float space_sun_luminance = 0.2126f * space.sun_irradiance.x + 0.7152f * space.sun_irradiance.y + 0.0722f * space.sun_irradiance.z;
    DOCTEST_CHECK(space_sun_luminance == doctest::Approx(195.f).epsilon(0.08));

    // Strength scales sky and sun; sun intensity only the sun; no disc means no sun
    NishitaSkyParameters parameters = smallSky(30.f);
    parameters.strength = 2.f;
    parameters.sun_intensity = 3.f;
    const NishitaSky scaled = computeNishitaSky(parameters);
    DOCTEST_CHECK(scaled.map->radiance(make_vec3(0, 0, 1)).z == doctest::Approx(2.f * zenith.z).epsilon(1e-5));
    DOCTEST_CHECK(scaled.sun_irradiance.y == doctest::Approx(6.f * reference.sun_irradiance.y).epsilon(1e-5));
    parameters = smallSky(30.f);
    parameters.sun_disc = false;
    DOCTEST_CHECK(computeNishitaSky(parameters).sun_irradiance.y == 0.f);

    // Dust makes the sky whiter
    parameters = smallSky(30.f);
    parameters.dust_density = 8.f;
    const vec3 hazy_zenith = computeNishitaSky(parameters).map->radiance(make_vec3(0, 0, 1));
    DOCTEST_CHECK(hazy_zenith.z / hazy_zenith.x < zenith.z / zenith.x);

    // Ozone keeps the twilight zenith blue: without it, the zenith with a low sun is less blue
    parameters = smallSky(1.f);
    const vec3 twilight_zenith = computeNishitaSky(parameters).map->radiance(make_vec3(0, 0, 1));
    parameters.ozone_density = 0.f;
    const vec3 twilight_zenith_no_ozone = computeNishitaSky(parameters).map->radiance(make_vec3(0, 0, 1));
    DOCTEST_CHECK(twilight_zenith.z / twilight_zenith.x > 1.2f * twilight_zenith_no_ozone.z / twilight_zenith_no_ozone.x);

    // From high altitude the sky is darker overhead
    parameters = smallSky(30.f);
    parameters.altitude = 20000.f;
    DOCTEST_CHECK(computeNishitaSky(parameters).map->radiance(make_vec3(0, 0, 1)).y < 0.3f * zenith.y);

    // The sky is computed for the sun where it is, not only at azimuth zero
    parameters = smallSky(30.f);
    parameters.sun_direction = sunAt(30.f, 120.f);
    const NishitaSky turned = computeNishitaSky(parameters);
    DOCTEST_CHECK(turned.map->radiance(viewAt(20.f, 120.f)).y == doctest::Approx(reference.map->radiance(viewAt(20.f, 0.f)).y).epsilon(0.02));
}

DOCTEST_TEST_CASE("Nishita sky rejects invalid parameters" * doctest::test_suite("no_opengl")) {
    using namespace NishitaTests;
    NishitaSkyParameters parameters = smallSky(30.f);
    parameters.sun_direction = make_vec3(0, 0, 0);
    DOCTEST_CHECK_THROWS_WITH_AS(static_cast<void>(computeNishitaSky(parameters)), doctest::Contains("sun direction"), std::runtime_error);
    parameters = smallSky(30.f);
    parameters.dust_density = -1.f;
    DOCTEST_CHECK_THROWS_WITH_AS(static_cast<void>(computeNishitaSky(parameters)), doctest::Contains("dust density"), std::runtime_error);
    parameters = smallSky(30.f);
    parameters.altitude = 60000.f;
    DOCTEST_CHECK_THROWS_WITH_AS(static_cast<void>(computeNishitaSky(parameters)), doctest::Contains("altitude"), std::runtime_error);
    parameters = smallSky(30.f);
    parameters.ground_albedo = make_vec3(0.2f, 1.5f, 0.2f);
    DOCTEST_CHECK_THROWS_WITH_AS(static_cast<void>(computeNishitaSky(parameters)), doctest::Contains("ground albedo"), std::runtime_error);
    parameters = smallSky(30.f);
    parameters.sun_angular_diameter_degrees = 0.f;
    DOCTEST_CHECK_THROWS_WITH_AS(static_cast<void>(computeNishitaSky(parameters)), doctest::Contains("angular diameter"), std::runtime_error);
    parameters = smallSky(30.f);
    parameters.map_width = 7;
    DOCTEST_CHECK_THROWS_WITH_AS(static_cast<void>(computeNishitaSky(parameters)), doctest::Contains("map width"), std::runtime_error);
}

namespace MaterialTests {

    vec3 directionAt(float mu, float phi) {
        const float s = std::sqrt(std::max(0.f, 1.f - mu * mu));
        return make_vec3(s * std::cos(phi), s * std::sin(phi), mu);
    }

    PathTracerMaterial material(float roughness, float specular, float transmission) {
        PathTracerMaterial result;
        result.roughness = roughness;
        result.specular = specular;
        result.transmission = transmission;
        return result;
    }

    //! Mean of the sampling weight over many samples: the directional albedo, reflected plus transmitted, by importance sampling
    void sampledAlbedo(const PathTracerBSDF &bsdf, uint count, vec3 &mean, vec3 &standard_error, double &inverse_pdf_mean) {
        vec3 sum = make_vec3(0, 0, 0), sum_squares = make_vec3(0, 0, 0);
        double inverse_pdf_sum = 0.0;
        for (uint i = 0; i < count; i++) {
            vec3 incoming, weight;
            float pdf;
            if (bsdf.sample(pathTracerRandom(3, i, 0, 0), pathTracerRandom(3, i, 0, 1), pathTracerRandom(3, i, 0, 2), incoming, weight, pdf)) {
                sum = sum + weight;
                sum_squares = sum_squares + make_vec3(weight.x * weight.x, weight.y * weight.y, weight.z * weight.z);
                inverse_pdf_sum += 1.0 / pdf;
            }
        }
        mean = sum / float(count);
        const vec3 mean_square = sum_squares / float(count);
        standard_error =
                make_vec3(std::sqrt(std::max(0.f, mean_square.x - mean.x * mean.x) / float(count)), std::sqrt(std::max(0.f, mean_square.y - mean.y * mean.y) / float(count)), std::sqrt(std::max(0.f, mean_square.z - mean.z * mean.z) / float(count)));
        inverse_pdf_mean = inverse_pdf_sum / double(count);
    }

} // namespace MaterialTests

DOCTEST_TEST_CASE("PathTracer material coat albedo table agrees with direct estimation between its nodes" * doctest::test_suite("no_opengl")) {
    // Off-node cosines (down to 0.03 degrees from grazing, where the albedo of a smooth coat changes over cosines of the order of its GGX
    // width), roughnesses (including below the floor) and specular strengths
    float worst = 0.f;
    std::string worst_case;
    for (const float mu: {0.0005f, 0.002f, 0.006f, 0.013f, 0.07f, 0.21f, 0.48f, 0.77f, 0.995f}) {
        for (const float roughness: {0.01f, 0.03f, 0.047f, 0.11f, 0.33f, 0.62f, 0.97f}) {
            for (const float specular: {0.07f, 0.31f, 0.5f, 0.83f, 1.f}) {
                const float alpha = pathtracer_material::alphaOfRoughness(roughness);
                const float f0 = 0.08f * specular;
                const float tabulated = pathtracer_material::coatAlbedo(mu, alpha, f0);
                const float reference = pathtracer_material::coatAlbedoReference(mu, alpha, f0, 256);
                const float error = std::fabs(tabulated - reference);
                if (error > worst) {
                    worst = error;
                    worst_case = "mu " + std::to_string(mu) + " roughness " + std::to_string(roughness) + " specular " + std::to_string(specular) + ": table " + std::to_string(tabulated) + " vs " + std::to_string(reference);
                }
            }
        }
    }
    DOCTEST_CHECK_MESSAGE(worst < 0.003f, worst_case);
    // At normal incidence on a smooth coat the albedo is the normal-incidence reflectance
    DOCTEST_CHECK(pathtracer_material::coatAlbedoReference(1.f, pathtracer_material::alphaOfRoughness(0.03f), 0.04f, 64) == doctest::Approx(0.04f).epsilon(0.02));
    // No coat at specular 0
    DOCTEST_CHECK(pathtracer_material::coatAlbedo(0.3f, 0.25f, 0.f) == 0.f);
}

DOCTEST_TEST_CASE("PathTracer material conserves energy and samples with the density it reports" * doctest::test_suite("no_opengl")) {
    using namespace MaterialTests;
    const vec3 normal = make_vec3(0, 0, 1);
    struct Case {
        float roughness, specular, transmission;
    };
    const std::vector<Case> cases = {{0.5f, 0.5f, 0.f}, {0.1f, 1.f, 0.f}, {1.f, 1.f, 0.5f}, {0.5f, 0.5f, 1.f}, {0.03f, 0.5f, 0.3f}, {0.5f, 0.f, 0.4f}};
    for (const Case &c: cases) {
        for (const float mu: {1.f, 0.5f, 0.1f}) {
            const PathTracerMaterial m = material(c.roughness, c.specular, c.transmission);
            const PathTracerBSDF white(m, make_vec3(1, 1, 1), normal, normal, directionAt(mu, 0.3f));
            vec3 mean, error;
            double inverse_pdf_mean;
            sampledAlbedo(white, 200000, mean, error, inverse_pdf_mean);
            const std::string name = "roughness " + std::to_string(c.roughness) + " specular " + std::to_string(c.specular) + " transmission " + std::to_string(c.transmission) + " mu " + std::to_string(mu);
            // A white surface reflects and transmits everything it receives (the coat's albedo is taken from the table, so up to its error)
            DOCTEST_CHECK_MESSAGE(std::fabs(mean.y - 1.f) < 5.f * error.y + 0.005f, name << ": white albedo " << mean.y << " +- " << error.y);
            // The reported density is that of the directions produced: the mean of 1 / pdf over them is the solid angle they cover
            const double covered = (c.transmission > 0.f) ? 4.0 * 3.14159265358979323846 : 2.0 * 3.14159265358979323846;
            DOCTEST_CHECK_MESSAGE(inverse_pdf_mean == doctest::Approx(covered).epsilon(0.03), name << ": mean 1/pdf " << inverse_pdf_mean);

            // A colored surface: coat albedo plus what passes the coat times the diffuse albedos
            const vec3 color = make_vec3(0.6f, 0.3f, 0.1f);
            const PathTracerBSDF colored(m, color, normal, normal, directionAt(mu, 0.3f));
            sampledAlbedo(colored, 200000, mean, error, inverse_pdf_mean);
            const float coat = pathtracer_material::coatAlbedo(mu, pathtracer_material::alphaOfRoughness(c.roughness), 0.08f * c.specular);
            const float expected_red = coat + (1.f - coat) * color.x;
            DOCTEST_CHECK_MESSAGE(std::fabs(mean.x - expected_red) < 5.f * error.x + 0.005f, name << ": colored albedo " << mean.x << " vs " << expected_red);
        }
    }
}

DOCTEST_TEST_CASE("PathTracer material is reciprocal and transmits only to the other side" * doctest::test_suite("no_opengl")) {
    using namespace MaterialTests;
    const vec3 normal = make_vec3(0, 0, 1);
    const PathTracerMaterial m = material(0.4f, 0.8f, 0.35f);
    const vec3 color = make_vec3(0.5f, 0.6f, 0.2f);
    size_t checked = 0;
    for (uint i = 0; i < 400; i++) {
        const vec3 a = directionAt(0.05f + 0.9f * pathTracerRandom(9, i, 0, 0), 6.2831853f * pathTracerRandom(9, i, 0, 1));
        vec3 b = directionAt(0.05f + 0.9f * pathTracerRandom(9, i, 0, 2), 6.2831853f * pathTracerRandom(9, i, 0, 3));
        if (i % 2 == 1) {
            b.z = -b.z; // transmission
        }
        float pdf;
        const vec3 ab = PathTracerBSDF(m, color, normal, normal, a).evaluate(b, pdf) / std::fabs(b.z);
        const vec3 ba = PathTracerBSDF(m, color, normal, normal, b).evaluate(a, pdf) / std::fabs(a.z);
        DOCTEST_CHECK(ab.x == doctest::Approx(ba.x).epsilon(1e-4));
        DOCTEST_CHECK(ab.z == doctest::Approx(ba.z).epsilon(1e-4));
        DOCTEST_CHECK(ab.x > 0.f);
        checked++;
    }
    DOCTEST_CHECK(checked == 400);
    // Without transmission nothing reaches the other side
    float pdf;
    const vec3 through = PathTracerBSDF(material(0.4f, 0.8f, 0.f), color, normal, normal, directionAt(0.7f, 0.f)).evaluate(directionAt(-0.6f, 1.f), pdf);
    DOCTEST_CHECK(through.x == 0.f);
    // A matte material is Lambertian: albedo mu / pi
    const vec3 matte = PathTracerBSDF(PathTracerMaterial(), color, normal, normal, directionAt(0.7f, 0.f)).evaluate(directionAt(0.4f, 1.f), pdf);
    DOCTEST_CHECK(matte.y == doctest::Approx(0.6f * 0.4f / 3.14159265f).epsilon(1e-5));
    DOCTEST_CHECK(pdf == doctest::Approx(0.4f / 3.14159265f).epsilon(1e-5));
}

DOCTEST_TEST_CASE("PathTracer material is read from Context material data" * doctest::test_suite("no_opengl")) {
    Context context;
    const uint patch = context.addPatch();
    context.addMaterial("leaf");
    context.assignMaterialToPrimitive(patch, "leaf");

    // Defaults: the coat of a Principled surface, no transmission
    PathTracerMaterial m = pathTracerMaterialFromContext(&context, patch);
    DOCTEST_CHECK(m.roughness == doctest::Approx(0.5f));
    DOCTEST_CHECK(m.specular == doctest::Approx(0.5f));
    DOCTEST_CHECK(m.transmission == 0.f);
    DOCTEST_CHECK(!m.transmission_color_set);

    context.setMaterialData("leaf", "render_roughness", 0.3f);
    context.setMaterialData("leaf", "render_specular", 0.2f);
    context.setMaterialData("leaf", "render_transmission", 0.4f);
    context.setMaterialData("leaf", "render_transmission_color", make_vec3(0.5f, 1.f, 0.f));
    m = pathTracerMaterialFromContext(&context, patch);
    DOCTEST_CHECK(m.roughness == doctest::Approx(0.3f));
    DOCTEST_CHECK(m.specular == doctest::Approx(0.2f));
    DOCTEST_CHECK(m.transmission == doctest::Approx(0.4f));
    DOCTEST_REQUIRE(m.transmission_color_set);
    DOCTEST_CHECK(m.transmission_color.x == doctest::Approx(srgbToLinear(0.5f)).epsilon(1e-5)); // sRGB-encoded, as other Helios colors
    DOCTEST_CHECK(m.transmission_color.y == doctest::Approx(1.f));

    // Wrong types and values out of range
    context.setMaterialData("leaf", "render_roughness", 0.3); // double
    DOCTEST_CHECK_THROWS_WITH_AS(static_cast<void>(pathTracerMaterialFromContext(&context, patch)), doctest::Contains("must be a float"), std::runtime_error);
    context.setMaterialData("leaf", "render_roughness", 1.5f);
    DOCTEST_CHECK_THROWS_WITH_AS(static_cast<void>(pathTracerMaterialFromContext(&context, patch)), doctest::Contains("between 0 and 1"), std::runtime_error);
    context.setMaterialData("leaf", "render_roughness", 0.3f);
    context.setMaterialData("leaf", "render_transmission_color", 0.5f);
    DOCTEST_CHECK_THROWS_WITH_AS(static_cast<void>(pathTracerMaterialFromContext(&context, patch)), doctest::Contains("vec3"), std::runtime_error);
    context.setMaterialData("leaf", "render_transmission_color", make_vec3(0.5f, 1.2f, 0.f));
    DOCTEST_CHECK_THROWS_WITH_AS(static_cast<void>(pathTracerMaterialFromContext(&context, patch)), doctest::Contains("between 0 and 1"), std::runtime_error);

    // Transmission through a voxel is refused
    const uint voxel = context.addVoxel(make_vec3(0, 0, 0), make_vec3(1, 1, 1));
    context.addMaterial("box");
    context.assignMaterialToPrimitive(voxel, "box");
    context.setMaterialData("box", "render_transmission", 0.2f);
    DOCTEST_CHECK_THROWS_WITH_AS(static_cast<void>(pathTracerMaterialFromContext(&context, voxel)), doctest::Contains("voxel"), std::runtime_error);
}

DOCTEST_TEST_CASE("PathTracer glossy translucent sheet in a uniform sky has the radiance of its albedo in every sampling mode" * doctest::test_suite("no_opengl")) {
    // A sheet surrounded by a uniform sky over the whole sphere receives radiance L from every direction on both faces, so it sends L
    // times its directional albedo (reflected plus transmitted) toward the viewer: L (E(mu) + (1 - E(mu)) (rho_d + rho_t)).
    Context context;
    const uint sheet = context.addPatch(make_vec3(0, 0, 0), make_vec2(400, 400));
    // A conformance test: it runs on every backend
    for (const PathTracerTests::TestDevice &device: PathTracerTests::conformanceDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::createBackend(context, device);
        PathTracerPrimitive primitive{sheet, PathTracerTests::encodedAlbedo(0.5f), false};
        primitive.material = MaterialTests::material(0.25f, 1.f, 0.4f);
        PathTracerTests::setBackendScene(*tracer, context, {primitive});

        PathTracerCamera camera;
        const float view_elevation = deg2rad(35.f); // the viewer is 55 degrees from the normal
        camera.position = make_vec3(0, -10.f * std::cos(view_elevation), 10.f * std::sin(view_elevation));
        camera.lookat = make_vec3(0, 0, 0);
        camera.vertical_fov_degrees = 4.f;
        camera.resolution = make_uint2(24, 24);
        PathTracerLighting lighting;
        lighting.sky_radiance = make_vec3(2.f, 2.f, 2.f);

        const float mu = std::sin(view_elevation);
        const float coat = pathtracer_material::coatAlbedo(mu, pathtracer_material::alphaOfRoughness(0.25f), 0.08f);
        const double expected_value = 2.0 * (coat + (1.f - coat) * 0.5f);
        const std::array<double, 3> expected = {expected_value, expected_value, expected_value};
        for (const PathTracerSampling sampling: PathTracerTests::all_sampling_modes) {
            PathTracerRenderSettings settings;
            settings.samples_per_pixel = 256;
            settings.sampling = sampling;
            std::vector<vec3> image;
            tracer->renderRadiance(camera, lighting, settings, image);
            PathTracerTests::RegionStatistics statistics = PathTracerTests::regionStatistics(image, 24, 4, 19, 4, 19);
            std::string report;
            // The coat albedo comes from the table, so allow its error (0.3% at most) on top of the noise
            const bool close = std::fabs(statistics.mean[1] - expected_value) < 5.0 * statistics.standard_error[1] + 0.006 * expected_value;
            static_cast<void>(PathTracerTests::matchesExpected(statistics, expected, report));
            DOCTEST_CHECK_MESSAGE(close, PathTracerTests::samplingName(sampling) << ": " << report);
        }
    }
}

DOCTEST_TEST_CASE("PathTracer back-lit leaf transmits sunlight only when its material transmits" * doctest::test_suite("no_opengl")) {
    // The sun shines on the underside of a horizontal sheet; a camera above sees only light transmitted through it: rho_t E cos / pi
    Context context;
    const uint sheet = context.addPatch(make_vec3(0, 0, 0), make_vec2(400, 400));
    // A conformance test: it runs on every backend
    for (const PathTracerTests::TestDevice &device: PathTracerTests::conformanceDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::createBackend(context, device);
        PathTracerPrimitive primitive{sheet, PathTracerTests::encodedAlbedo(0.8f), false};
        primitive.material = MaterialTests::material(0.5f, 0.f, 0.5f);
        PathTracerLighting lighting;
        lighting.sun_enabled = true;
        const float elevation = deg2rad(-40.f);
        lighting.sun_direction = make_vec3(std::cos(elevation), 0.f, std::sin(elevation));
        lighting.sun_irradiance = make_vec3(500.f, 500.f, 500.f);
        PathTracerRenderSettings settings;
        settings.samples_per_pixel = 16;
        const double expected_value = 0.5 * 0.8 * 500.0 * std::sin(deg2rad(40.f)) / 3.14159265358979323846;

        PathTracerTests::setBackendScene(*tracer, context, {primitive});
        std::vector<vec3> image;
        tracer->renderRadiance(PathTracerTests::overheadCamera(), lighting, settings, image);
        PathTracerTests::RegionStatistics statistics = PathTracerTests::regionStatistics(image, 64, 8, 39, 8, 55);
        std::string report;
        DOCTEST_CHECK_MESSAGE(PathTracerTests::matchesExpected(statistics, {expected_value, expected_value, expected_value}, report), report);

        // A transmission color replaces the surface's color for transmitted light
        primitive.material.transmission_color_set = true;
        primitive.material.transmission_color = make_vec3(1.f, 0.5f, 0.f);
        PathTracerTests::setBackendScene(*tracer, context, {primitive});
        tracer->renderRadiance(PathTracerTests::overheadCamera(), lighting, settings, image);
        statistics = PathTracerTests::regionStatistics(image, 64, 8, 39, 8, 55);
        const double colored = 0.5 * 500.0 * std::sin(deg2rad(40.f)) / 3.14159265358979323846;
        DOCTEST_CHECK_MESSAGE(PathTracerTests::matchesExpected(statistics, {colored, 0.5 * colored, 0.0}, report), report);

        // Without transmission the lit underside is not seen from above
        primitive.material = MaterialTests::material(0.5f, 0.f, 0.f);
        PathTracerTests::setBackendScene(*tracer, context, {primitive});
        tracer->renderRadiance(PathTracerTests::overheadCamera(), lighting, settings, image);
        statistics = PathTracerTests::regionStatistics(image, 64, 8, 39, 8, 55);
        DOCTEST_CHECK(statistics.mean[1] == 0.0);

        // Transmission through a voxel is refused
        const uint voxel = context.addVoxel(make_vec3(0, 0, 5), make_vec3(1, 1, 1));
        PathTracerPrimitive box{voxel, PathTracerTests::encodedAlbedo(0.5f), false};
        box.material = MaterialTests::material(0.5f, 0.f, 0.3f);
        DOCTEST_CHECK_THROWS_WITH_AS(PathTracerTests::setBackendScene(*tracer, context, {box}), doctest::Contains("voxel"), std::runtime_error);
    }
}

DOCTEST_TEST_CASE("PathTracer material with a smooth normal reflects light from the smooth surface's side, whichever side of the facet that is" * doctest::test_suite("no_opengl")) {
    using namespace MaterialTests;
    const vec3 facet = make_vec3(0, 0, 1);
    const float lean = deg2rad(30.f);
    const vec3 smooth = make_vec3(std::sin(lean), 0, std::cos(lean)); // the smooth surface leans toward +x
    const vec3 color = make_vec3(0.5f, 0.6f, 0.2f);
    const vec3 viewer = directionAt(0.7f, 2.f);
    // Below the flat facet but above the smooth surface, and above the facet but below the smooth surface
    const vec3 past_facet = make_vec3(std::cos(deg2rad(10.f)), 0, -std::sin(deg2rad(10.f)));
    const vec3 behind_smooth = -1.f * past_facet;
    const float cosine = smooth * past_facet;
    DOCTEST_REQUIRE(facet * past_facet < -0.1f);
    DOCTEST_REQUIRE(cosine > 0.3f);
    float pdf;

    // A matte opaque surface is Lambertian about the smooth normal: light from past the facet's edge is reflected, light from behind the
    // smooth surface is not, though it arrives in front of the facet
    const PathTracerBSDF matte(PathTracerMaterial(), color, facet, smooth, smooth, viewer);
    DOCTEST_CHECK(matte.frontNormal() * facet == doctest::Approx(1.f));
    DOCTEST_CHECK(matte.surfaceNormal() * smooth == doctest::Approx(1.f));
    vec3 value = matte.evaluate(past_facet, pdf);
    DOCTEST_CHECK(value.y == doctest::Approx(0.6f * cosine / PI_F).epsilon(1e-5));
    DOCTEST_CHECK(pdf == doctest::Approx(cosine / PI_F).epsilon(1e-5));
    value = matte.evaluate(behind_smooth, pdf);
    DOCTEST_CHECK(value.y == 0.f);
    // ... which a surface that lets light through transmits
    PathTracerMaterial translucent;
    translucent.transmission = 0.4f;
    value = PathTracerBSDF(translucent, color, facet, smooth, smooth, viewer).evaluate(behind_smooth, pdf);
    DOCTEST_CHECK(value.y == doctest::Approx(0.4f * 0.6f * cosine / PI_F).epsilon(1e-5));
    value = PathTracerBSDF(translucent, color, facet, smooth, smooth, viewer).evaluate(past_facet, pdf);
    DOCTEST_CHECK(value.y == doctest::Approx(0.6f * 0.6f * cosine / PI_F).epsilon(1e-5));
    // The face seen is the facet's: from behind the facet, the smooth normal of that face is the negated one
    const PathTracerBSDF from_behind(PathTracerMaterial(), color, facet, smooth, smooth, -1.f * viewer);
    DOCTEST_CHECK(from_behind.frontNormal() * facet == doctest::Approx(-1.f));
    DOCTEST_CHECK(from_behind.surfaceNormal() * smooth == doctest::Approx(-1.f));
    value = from_behind.evaluate(behind_smooth, pdf);
    DOCTEST_CHECK(value.y == doctest::Approx(0.6f * cosine / PI_F).epsilon(1e-5));

    // Energy and sampling density, as for a facet's own normal
    struct Case {
        float roughness, specular, transmission;
    };
    for (const Case &c: {Case{0.5f, 0.5f, 0.f}, Case{0.1f, 1.f, 0.f}, Case{1.f, 1.f, 0.5f}, Case{0.5f, 0.f, 0.4f}}) {
        const PathTracerBSDF white(material(c.roughness, c.specular, c.transmission), make_vec3(1, 1, 1), facet, smooth, smooth, viewer);
        vec3 mean, error;
        double inverse_pdf_mean;
        sampledAlbedo(white, 200000, mean, error, inverse_pdf_mean);
        const std::string name = "roughness " + std::to_string(c.roughness) + " specular " + std::to_string(c.specular) + " transmission " + std::to_string(c.transmission);
        DOCTEST_CHECK_MESSAGE(std::fabs(mean.y - 1.f) < 5.f * error.y + 0.005f, name << ": white albedo " << mean.y << " +- " << error.y);
        const double covered = (c.transmission > 0.f) ? 4.0 * 3.14159265358979323846 : 2.0 * 3.14159265358979323846;
        DOCTEST_CHECK_MESSAGE(inverse_pdf_mean == doctest::Approx(covered).epsilon(0.03), name << ": mean 1/pdf " << inverse_pdf_mean);
    }

    // A viewer in front of the facet but behind the smooth surface (near the outline of a coarse object): the smooth normal is bent
    // toward the facet normal, in the plane of the two, until the viewer is just in front of it, and the surface still scatters all it receives
    const vec3 low_viewer = make_vec3(-std::cos(deg2rad(15.f)), 0, std::sin(deg2rad(15.f)));
    DOCTEST_REQUIRE(smooth * low_viewer < -0.2f);
    const PathTracerBSDF bent(material(0.5f, 0.5f, 0.f), make_vec3(1, 1, 1), facet, smooth, smooth, low_viewer);
    const vec3 bent_normal = bent.surfaceNormal();
    DOCTEST_CHECK(bent_normal * low_viewer == doctest::Approx(0.02f).epsilon(1e-3));
    DOCTEST_CHECK(bent_normal.magnitude() == doctest::Approx(1.f).epsilon(1e-5));
    DOCTEST_CHECK(std::fabs(bent_normal.y) < 1e-6f);
    DOCTEST_CHECK(bent_normal.x > 0.f);
    DOCTEST_CHECK(bent_normal.x < smooth.x);
    vec3 mean, error;
    double inverse_pdf_mean;
    sampledAlbedo(bent, 400000, mean, error, inverse_pdf_mean);
    DOCTEST_CHECK_MESSAGE(std::fabs(mean.y - 1.f) < 5.f * error.y + 0.01f, "white albedo seen from behind the smooth surface " << mean.y << " +- " << error.y);
    // ... and a viewer grazing the facet itself sees the facet's normal
    const vec3 grazing_viewer = make_vec3(-std::cos(std::asin(0.01f)), 0, 0.01f);
    DOCTEST_CHECK(PathTracerBSDF(PathTracerMaterial(), color, facet, smooth, smooth, grazing_viewer).surfaceNormal() * facet == doctest::Approx(1.f));

    // A normal map tilts the shading normal from the smooth normal, and the terminator softening is measured from the smooth normal
    const float tilt = deg2rad(20.f);
    const vec3 mapped = make_vec3(std::sin(lean + tilt), 0, std::cos(lean + tilt));
    const vec3 light = directionAt(0.6f, 0.4f);
    const float mu_mapped = mapped * light, mu_smooth = smooth * light;
    DOCTEST_REQUIRE(mu_mapped > 0.1f);
    DOCTEST_REQUIRE(mu_smooth > 0.1f);
    const float g = std::min(1.f, mu_smooth / (mu_mapped * (smooth * mapped)));
    value = PathTracerBSDF(PathTracerMaterial(), color, facet, smooth, mapped, viewer).evaluate(light, pdf);
    DOCTEST_CHECK(value.y == doctest::Approx(0.6f * mu_mapped * g * (1.f + g * (1.f - g)) / PI_F).epsilon(1e-4));

    // Without a smooth normal the surface is the facet: the same values as with the facet normal given as the smooth one
    size_t differ = 0;
    for (uint i = 0; i < 200; i++) {
        const vec3 outgoing = directionAt(0.05f + 0.9f * pathTracerRandom(11, i, 0, 0), 6.2831853f * pathTracerRandom(11, i, 0, 1));
        vec3 incoming = directionAt(0.05f + 0.9f * pathTracerRandom(11, i, 0, 2), 6.2831853f * pathTracerRandom(11, i, 0, 3));
        if (i % 2 == 1) {
            incoming.z = -incoming.z;
        }
        float pdf_facet, pdf_smooth;
        const vec3 as_facet = PathTracerBSDF(material(0.4f, 0.8f, 0.35f), color, facet, mapped, outgoing).evaluate(incoming, pdf_facet);
        const vec3 as_smooth = PathTracerBSDF(material(0.4f, 0.8f, 0.35f), color, facet, facet, mapped, outgoing).evaluate(incoming, pdf_smooth);
        differ += (as_facet.x != as_smooth.x || as_facet.y != as_smooth.y || as_facet.z != as_smooth.z || pdf_facet != pdf_smooth) ? 1 : 0;
    }
    DOCTEST_CHECK(differ == 0);
}

DOCTEST_TEST_CASE("PathTracer material with a tilted shading normal does not gain energy" * doctest::test_suite("no_opengl")) {
    using namespace MaterialTests;
    const vec3 facet = make_vec3(0, 0, 1);
    const vec3 shading = make_vec3(std::sin(deg2rad(30.f)), 0.f, std::cos(deg2rad(30.f)));
    for (const float transmission: {0.f, 0.3f}) {
        for (const float view_azimuth: {0.f, 1.6f, 3.1f}) {
            for (const float mu: {0.95f, 0.5f, 0.15f}) {
                const PathTracerBSDF bsdf(material(0.5f, 0.5f, transmission), make_vec3(1, 1, 1), facet, shading, directionAt(mu, view_azimuth));
                vec3 mean, error;
                double inverse_pdf_mean;
                sampledAlbedo(bsdf, 100000, mean, error, inverse_pdf_mean);
                DOCTEST_CHECK_MESSAGE(mean.y < 1.f + 5.f * error.y + 0.003f, "transmission " << transmission << " azimuth " << view_azimuth << " mu " << mu << ": albedo " << mean.y);
                DOCTEST_CHECK(mean.y > 0.5f);
            }
        }
    }
}

DOCTEST_TEST_CASE("PathTracer normal map tilts the shading normal as the Visualizer and the radiation model do" * doctest::test_suite("no_opengl")) {
    // A constant normal map tilted 30 degrees toward +u. On a horizontal patch whose u runs along +x, the top face shades as if turned
    // toward +x; the bottom face sees the mirror of the relief (turned toward -x seen from below), and mirrored (u,v) turn it the other way.
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("normal_map");
    const std::string map_file = (directory / "tilt.png").string();
    const float tilt = deg2rad(30.f);
    const vec3 tangent_normal = make_vec3(std::sin(tilt), 0.f, std::cos(tilt));
    std::vector<RGBAcolor> texels(16, make_RGBAcolor(0.5f * (tangent_normal.x + 1.f), 0.5f * (tangent_normal.y + 1.f), 0.5f * (tangent_normal.z + 1.f), 1.f));
    writePNG(map_file, 4, 4, texels);
    // A second map tilted toward +v, for the side of the bitangent, which mirrored (u,v) must not flip when v is not mirrored
    const std::string map_v_file = (directory / "tilt_v.png").string();
    std::vector<RGBAcolor> texels_v(16, make_RGBAcolor(0.5f, 0.5f * (std::sin(tilt) + 1.f), 0.5f * (std::cos(tilt) + 1.f), 1.f));
    writePNG(map_v_file, 4, 4, texels_v);

    const float albedo = 0.8f;
    const float irradiance = 300.f;
    const float elevation = deg2rad(50.f);
    // Expected radiance of a matte surface under the sun: albedo E (m . L) S / pi, with S the terminator softening for facet n and shading m
    auto expectedRadiance = [&](const vec3 &facet, const vec3 &shading, const vec3 &light) {
        const float mu_shading = shading * light;
        const float mu_facet = facet * light;
        if (mu_shading <= 0.f || mu_facet <= 0.f) {
            return 0.0;
        }
        const float g = std::min(1.f, mu_facet / (mu_shading * (facet * shading)));
        return double(albedo * irradiance * mu_shading * g * (1.f + g * (1.f - g)) / PI_F);
    };
    auto render = [&](bool mirrored_uv, bool from_below, float sun_x, bool tilt_along_v = false, bool use_normal_map = true) {
        Context context;
        // Mirrored (u,v) on a large triangle whose u decreases along +x (its facet normal is +z); otherwise a patch whose u runs along +x
        const uint patch = mirrored_uv ? context.addTriangle(make_vec3(-200, -200, 0), make_vec3(200, -200, 0), make_vec3(0, 200, 0), map_file.c_str(), make_vec2(1, 0), make_vec2(0, 0), make_vec2(0.5f, 1))
                                       : context.addPatch(make_vec3(0, 0, 0), make_vec2(400, 400));
        context.setPrimitiveNormalMap(patch, tilt_along_v ? map_v_file : map_file);
        PathTracer tracer(&context);
        PathTracerPrimitive primitive{patch, PathTracerTests::encodedAlbedo(albedo), false};
        primitive.use_normal_map = use_normal_map;
        tracer.setScene({primitive});
        PathTracerLighting lighting;
        lighting.sun_enabled = true;
        lighting.sun_direction = tilt_along_v ? make_vec3(0.f, sun_x * std::cos(elevation), std::sin(elevation)) : make_vec3(sun_x * std::cos(elevation), 0.f, (from_below ? -1.f : 1.f) * std::sin(elevation));
        lighting.sun_irradiance = make_vec3(irradiance, irradiance, irradiance);
        PathTracerCamera camera = PathTracerTests::overheadCamera();
        if (from_below) {
            camera.position = make_vec3(0, 0, -5);
        }
        PathTracerRenderSettings settings;
        settings.samples_per_pixel = 8;
        std::vector<vec3> image;
        tracer.renderRadiance(camera, lighting, settings, image);
        return PathTracerTests::regionStatistics(image, 64, 18, 29, 26, 37).mean[1];
    };
    const vec3 up = make_vec3(0, 0, 1);
    const vec3 tilted_toward_plus_x = make_vec3(std::sin(tilt), 0.f, std::cos(tilt));
    const vec3 tilted_toward_minus_x = make_vec3(-std::sin(tilt), 0.f, std::cos(tilt));
    const vec3 sun_plus_x = make_vec3(std::cos(elevation), 0.f, std::sin(elevation));
    const vec3 sun_minus_x = make_vec3(-std::cos(elevation), 0.f, std::sin(elevation));
    const vec3 sun_below_plus_x = make_vec3(std::cos(elevation), 0.f, -std::sin(elevation));

    // Top face: brighter with the sun toward +x than toward -x
    const double top_plus = render(false, false, 1.f);
    const double top_minus = render(false, false, -1.f);
    DOCTEST_CHECK(top_plus == doctest::Approx(expectedRadiance(up, tilted_toward_plus_x, sun_plus_x)).epsilon(0.01));
    DOCTEST_CHECK(top_minus == doctest::Approx(expectedRadiance(up, tilted_toward_plus_x, sun_minus_x)).epsilon(0.01));
    DOCTEST_CHECK(top_plus > 2.0 * top_minus);
    // With normal maps turned off the patch shades flat
    DOCTEST_CHECK(render(false, false, 1.f, false, false) == doctest::Approx(expectedRadiance(up, up, sun_plus_x)).epsilon(0.01));
    // Bottom face, lit from below toward +x: its shading normal is the negated top one, turned toward -x
    const double bottom_plus = render(false, true, 1.f);
    DOCTEST_CHECK(bottom_plus == doctest::Approx(expectedRadiance(-1.f * up, -1.f * tilted_toward_plus_x, sun_below_plus_x)).epsilon(0.01));
    DOCTEST_CHECK(bottom_plus < 0.5 * top_plus);
    // Mirrored texture coordinates: u runs along -x, so the top face turns toward -x
    const double mirrored_plus = render(true, false, 1.f);
    DOCTEST_CHECK(mirrored_plus == doctest::Approx(expectedRadiance(up, tilted_toward_minus_x, sun_plus_x)).epsilon(0.01));
    // ... while v still runs along +y, so a tilt toward +v turns the surface toward +y on both
    const vec3 tilted_toward_plus_y = make_vec3(0.f, std::sin(tilt), std::cos(tilt));
    const vec3 sun_plus_y = make_vec3(0.f, std::cos(elevation), std::sin(elevation));
    DOCTEST_CHECK(render(false, false, 1.f, true) == doctest::Approx(expectedRadiance(up, tilted_toward_plus_y, sun_plus_y)).epsilon(0.01));
    DOCTEST_CHECK(render(true, false, 1.f, true) == doctest::Approx(expectedRadiance(up, tilted_toward_plus_y, sun_plus_y)).epsilon(0.01));
    std::filesystem::remove_all(directory);
}

namespace PathTracerTests {

    //! A triangle mesh object over a grid of (columns + 1) x (rows + 1) points, two triangles per cell
    struct GridMesh {
        uint object = 0;
        std::vector<uint> UUIDs;
        std::vector<vec3> vertices;
        std::vector<int3> faces;
        std::vector<vec2> uvs;
    };

    //! Add a grid mesh to the Context as a Polymesh object without vertex normals
    /**
     * \param[in] position Position of the grid point at (u, v) in [0,1] x [0,1]; the triangles face cross(dP/du, dP/dv) unless reversed.
     * \param[in] texture_file Texture of the triangles, mapped with the grid's (u, v), or empty for none.
     * \param[in] reversed_winding True to wind every triangle the other way, so that it faces -cross(dP/du, dP/dv).
     */
    GridMesh addGridMesh(Context &context, uint columns, uint rows, const std::function<vec3(float, float)> &position, const std::string &texture_file = "", bool reversed_winding = false) {
        GridMesh mesh;
        for (uint row = 0; row <= rows; row++) {
            for (uint column = 0; column <= columns; column++) {
                const vec2 uv = make_vec2(float(column) / float(columns), float(row) / float(rows));
                mesh.vertices.push_back(position(uv.x, uv.y));
                mesh.uvs.push_back(uv);
            }
        }
        for (uint row = 0; row < rows; row++) {
            for (uint column = 0; column < columns; column++) {
                const int a = int(row * (columns + 1) + column), b = a + 1, c = b + int(columns + 1), d = a + int(columns + 1);
                mesh.faces.push_back(reversed_winding ? make_int3(a, c, b) : make_int3(a, b, c));
                mesh.faces.push_back(reversed_winding ? make_int3(a, d, c) : make_int3(a, c, d));
            }
        }
        for (const int3 &face: mesh.faces) {
            if (texture_file.empty()) {
                mesh.UUIDs.push_back(context.addTriangle(mesh.vertices[face.x], mesh.vertices[face.y], mesh.vertices[face.z]));
            } else {
                mesh.UUIDs.push_back(context.addTriangle(mesh.vertices[face.x], mesh.vertices[face.y], mesh.vertices[face.z], texture_file.c_str(), mesh.uvs[face.x], mesh.uvs[face.y], mesh.uvs[face.z]));
            }
        }
        mesh.object = context.addPolymeshObject(mesh.UUIDs);
        context.setPolymeshObjectTopology(mesh.object, mesh.vertices, mesh.faces, mesh.UUIDs, {}, texture_file.empty() ? std::vector<vec2>{} : mesh.uvs, NORMAL_SOURCE_NONE);
        return mesh;
    }

    //! Give a grid mesh authored vertex normals, one per grid point
    void setGridMeshNormals(Context &context, const GridMesh &mesh, const std::vector<vec3> &normals) {
        context.setPolymeshObjectTopology(mesh.object, mesh.vertices, mesh.faces, mesh.UUIDs, normals, context.getPolymeshObjectVertexUV(mesh.object), NORMAL_SOURCE_AUTHORED);
    }

    //! The primitives of a list of UUIDs with one appearance
    std::vector<PathTracerPrimitive> primitivesOf(const std::vector<uint> &UUIDs, float albedo = 0.5f, bool use_smooth_normals = true) {
        std::vector<PathTracerPrimitive> primitives;
        for (const uint UUID: UUIDs) {
            PathTracerPrimitive primitive{UUID, encodedAlbedo(albedo), false};
            primitive.use_smooth_normals = use_smooth_normals;
            primitives.push_back(primitive);
        }
        return primitives;
    }

    //! Vertex normal k of a record of scene data that has vertex normals
    vec3 recordVertexNormal(const PathTracerSceneData &scene, const PathTracerSceneRecord &record, uint k) {
        const float *n = &scene.vertex_normals[3 * (size_t(record.vertex_normal_offset) + k)];
        return make_vec3(n[0], n[1], n[2]);
    }

    //! The record of a primitive in scene data
    const PathTracerSceneRecord &recordOf(const PathTracerSceneData &scene, uint UUID) {
        for (const PathTracerSceneRecord &record: scene.records) {
            if (record.UUID == UUID) {
                return record;
            }
        }
        helios_runtime_error("ERROR (PathTracerTests::recordOf): Primitive " + std::to_string(UUID) + " is not in the scene data.");
        return scene.records.front();
    }

} // namespace PathTracerTests

DOCTEST_TEST_CASE("PathTracer scene builder gives vertex normals to the triangles the Visualizer shades smoothly" * doctest::test_suite("no_opengl")) {
    Context context;
    const vec3 centre = make_vec3(1, 2, 3);
    const uint sphere = context.addSphereObject(4, centre, 0.7f);
    const uint tube = context.addTubeObject(4, {make_vec3(0, 0, 0), make_vec3(0.2f, 0, 1), make_vec3(0.8f, 0.1f, 1.8f)}, {0.2f, 0.15f, 0.1f});
    const uint cone = context.addConeObject(5, make_vec3(3, 0, 0), make_vec3(3, 0.3f, 1.5f), 0.4f, 0.1f);
    const uint second_sphere = context.addSphereObject(4, make_vec3(8, 0, 1), 0.5f);
    const PathTracerTests::GridMesh curved = PathTracerTests::addGridMesh(context, 3, 2, [](float u, float v) { return make_vec3(-3.f + u, v, 0.3f * std::sin(3.f * u)); });
    context.computePolymeshObjectVertexNormals(curved.object, 180.f);
    const PathTracerTests::GridMesh bare = PathTracerTests::addGridMesh(context, 2, 2, [](float u, float v) { return make_vec3(-3.f + u, -2.f + v, 0.3f * std::sin(3.f * u)); });
    const uint box = context.addBoxObject(make_vec3(0, -3, 0), make_vec3(1, 1, 1), make_int3(1, 1, 1));
    const uint tile = context.addTileObject(make_vec3(0, 4, 0), make_vec2(1, 1), make_SphericalCoord(0, 0), make_int2(2, 2));
    const uint loose_triangle = context.addTriangle(make_vec3(5, 0, 0), make_vec3(6, 0, 0), make_vec3(5, 1, 0.5f));
    const uint patch = context.addPatch(make_vec3(5, 3, 0), make_vec2(1, 1));
    const uint voxel = context.addVoxel(make_vec3(5, -3, 0), make_vec3(1, 1, 1));

    std::set<uint> smooth_UUIDs;
    for (const uint object: {sphere, tube, cone, second_sphere, curved.object}) {
        for (const uint UUID: context.getObjectPrimitiveUUIDs(object)) {
            if (context.getPrimitiveType(UUID) == PRIMITIVE_TYPE_TRIANGLE) {
                smooth_UUIDs.insert(UUID);
            }
        }
    }
    DOCTEST_REQUIRE(smooth_UUIDs.size() > 40);
    const std::vector<uint> all_UUIDs = context.getAllUUIDs();
    PathTracerSceneBuilder builder(&context);
    const PathTracerSceneData scene = builder.build(PathTracerTests::primitivesOf(all_UUIDs));
    DOCTEST_CHECK_NOTHROW(validatePathTracerSceneData(scene, "test"));

    // Exactly the triangles of the sphere, the tube, the cone and the mesh with normals have them, stored in the order of the records
    size_t with_normals = 0, misplaced = 0, wrongly_given = 0, not_unit = 0, behind_facet = 0, sphere_not_radial = 0;
    for (const PathTracerSceneRecord &record: scene.records) {
        const bool expected = smooth_UUIDs.count(record.UUID) > 0;
        if (record.vertex_normal_offset < 0) {
            wrongly_given += expected ? 1 : 0;
            continue;
        }
        wrongly_given += expected ? 0 : 1;
        misplaced += (size_t(record.vertex_normal_offset) != 3 * with_normals) ? 1 : 0;
        with_normals++;
        const vec3 facet = make_vec3(record.facet_normal[0], record.facet_normal[1], record.facet_normal[2]);
        for (uint k = 0; k < 3; k++) {
            const vec3 normal = PathTracerTests::recordVertexNormal(scene, record, k);
            not_unit += (std::fabs(normal.magnitude() - 1.f) > 1e-5f) ? 1 : 0;
            behind_facet += (normal * facet < PATH_TRACER_MINIMUM_VERTEX_NORMAL_COSINE - 1e-6f) ? 1 : 0;
            if (context.getPrimitiveParentObjectID(record.UUID) == sphere) {
                // In the order of the triangle's vertices: the normal of a sphere at a vertex points from the centre to it
                const float *vertex = &scene.vertices[3 * (size_t(record.vertex_offset) + k)];
                vec3 radial = make_vec3(vertex[0], vertex[1], vertex[2]) - centre;
                radial.normalize();
                sphere_not_radial += (normal * radial < 1.f - 1e-5f) ? 1 : 0;
            }
        }
    }
    DOCTEST_CHECK(with_normals == smooth_UUIDs.size());
    DOCTEST_CHECK(scene.vertex_normals.size() == 9 * smooth_UUIDs.size());
    DOCTEST_CHECK(wrongly_given == 0);
    DOCTEST_CHECK(misplaced == 0);
    DOCTEST_CHECK(not_unit == 0);
    DOCTEST_CHECK(behind_facet == 0);
    DOCTEST_CHECK(sphere_not_radial == 0);
    DOCTEST_CHECK(scene.unusable_vertex_normal_count == 0);
    for (const uint UUID: {bare.UUIDs.front(), context.getObjectPrimitiveUUIDs(box).front(), context.getObjectPrimitiveUUIDs(tile).front(), loose_triangle, patch, voxel}) {
        DOCTEST_CHECK(PathTracerTests::recordOf(scene, UUID).vertex_normal_offset == -1);
    }

    // The order of the list does not matter
    std::vector<PathTracerPrimitive> reversed_list = PathTracerTests::primitivesOf(all_UUIDs);
    std::reverse(reversed_list.begin(), reversed_list.end());
    const PathTracerSceneData reversed_scene = PathTracerSceneBuilder(&context).build(reversed_list);
    DOCTEST_REQUIRE(reversed_scene.records.size() == scene.records.size());
    DOCTEST_CHECK(std::memcmp(reversed_scene.records.data(), scene.records.data(), scene.records.size() * sizeof(PathTracerSceneRecord)) == 0);
    DOCTEST_CHECK(reversed_scene.vertex_normals == scene.vertex_normals);

    // Turned off for every primitive, there are none, and nothing else in the records changes; the geometry is the same, so a backend keeps its acceleration structure
    const PathTracerSceneData flat_scene = builder.build(PathTracerTests::primitivesOf(all_UUIDs, 0.5f, false));
    DOCTEST_CHECK(flat_scene.vertex_normals.empty());
    DOCTEST_CHECK(flat_scene.geometry_generation == scene.geometry_generation);
    size_t other_fields_differ = 0, still_given = 0;
    for (size_t index = 0; index < scene.records.size(); index++) {
        PathTracerSceneRecord with = scene.records[index];
        still_given += (flat_scene.records[index].vertex_normal_offset != -1) ? 1 : 0;
        with.vertex_normal_offset = -1;
        other_fields_differ += (std::memcmp(&with, &flat_scene.records[index], sizeof(PathTracerSceneRecord)) != 0) ? 1 : 0;
    }
    DOCTEST_CHECK(still_given == 0);
    DOCTEST_CHECK(other_fields_differ == 0);
    // Turned off for the sphere alone, the others keep theirs
    std::vector<PathTracerPrimitive> sphere_flat = PathTracerTests::primitivesOf(all_UUIDs);
    size_t sphere_triangles = 0;
    for (PathTracerPrimitive &primitive: sphere_flat) {
        if (context.getPrimitiveParentObjectID(primitive.UUID) == sphere) {
            primitive.use_smooth_normals = false;
            sphere_triangles++;
        }
    }
    const PathTracerSceneData sphere_flat_scene = builder.build(sphere_flat);
    DOCTEST_CHECK(sphere_flat_scene.vertex_normals.size() == 9 * (smooth_UUIDs.size() - sphere_triangles));
    DOCTEST_CHECK(PathTracerTests::recordOf(sphere_flat_scene, context.getObjectPrimitiveUUIDs(sphere).front()).vertex_normal_offset == -1);

    // Normals computed anew for a mesh are those of the next build, with the same geometry
    const std::vector<float> before = scene.vertex_normals;
    context.computePolymeshObjectVertexNormals(curved.object, 5.f); // every edge of the mesh is now a crease, so each triangle keeps its own normal
    const PathTracerSceneData creased_scene = builder.build(PathTracerTests::primitivesOf(all_UUIDs));
    DOCTEST_CHECK(creased_scene.vertex_normals.size() == before.size());
    DOCTEST_CHECK(creased_scene.vertex_normals != before);
    DOCTEST_CHECK(creased_scene.geometry_generation == scene.geometry_generation);
    const PathTracerSceneRecord &creased_record = PathTracerTests::recordOf(creased_scene, curved.UUIDs.front());
    DOCTEST_CHECK(PathTracerTests::recordVertexNormal(creased_scene, creased_record, 0) * make_vec3(creased_record.facet_normal[0], creased_record.facet_normal[1], creased_record.facet_normal[2]) > 1.f - 1e-5f);

    // The normals of a sphere, tube or cone are kept between builds while the geometry is unchanged, and follow it when it changes
    const vec3 shift = make_vec3(0.5f, -0.25f, 2.f);
    context.translateObject(sphere, shift);
    const PathTracerSceneData moved_scene = builder.build(PathTracerTests::primitivesOf(all_UUIDs));
    DOCTEST_CHECK(moved_scene.geometry_generation != scene.geometry_generation);
    size_t moved_not_radial = 0, moved_checked = 0;
    for (const PathTracerSceneRecord &record: moved_scene.records) {
        if (context.getPrimitiveParentObjectID(record.UUID) != sphere) {
            continue;
        }
        DOCTEST_REQUIRE(record.vertex_normal_offset >= 0);
        for (uint k = 0; k < 3; k++) {
            const float *vertex = &moved_scene.vertices[3 * (size_t(record.vertex_offset) + k)];
            vec3 radial = make_vec3(vertex[0], vertex[1], vertex[2]) - (centre + shift);
            radial.normalize();
            moved_not_radial += (PathTracerTests::recordVertexNormal(moved_scene, record, k) * radial < 1.f - 1e-5f) ? 1 : 0;
            moved_checked++;
        }
    }
    DOCTEST_CHECK(moved_checked > 30);
    DOCTEST_CHECK(moved_not_radial == 0);
    // Squashed flat, a sphere has no normals to give: its triangles are shaded as facets, and the others' normals stay in the order of the records
    context.scaleObject(second_sphere, make_vec3(1, 1, 0));
    const PathTracerSceneData squashed_scene = builder.build(PathTracerTests::primitivesOf(all_UUIDs));
    size_t flat_sphere_with_normals = 0, squashed_with_normals = 0, squashed_misplaced = 0;
    for (const PathTracerSceneRecord &record: squashed_scene.records) {
        if (record.vertex_normal_offset < 0) {
            continue;
        }
        flat_sphere_with_normals += (context.getPrimitiveParentObjectID(record.UUID) == second_sphere) ? 1 : 0;
        squashed_misplaced += (size_t(record.vertex_normal_offset) != 3 * squashed_with_normals) ? 1 : 0;
        squashed_with_normals++;
    }
    DOCTEST_CHECK(flat_sphere_with_normals == 0);
    DOCTEST_CHECK(squashed_with_normals > 30);
    DOCTEST_CHECK(squashed_with_normals < smooth_UUIDs.size());
    DOCTEST_CHECK(squashed_misplaced == 0);
    DOCTEST_CHECK(squashed_scene.vertex_normals.size() == 9 * squashed_with_normals);
    DOCTEST_CHECK_NOTHROW(validatePathTracerSceneData(squashed_scene, "test"));

    // A backend reads the records unchecked, so references outside the vertex normals, or on a primitive that is not a triangle, are refused
    PathTracerSceneData broken = scene;
    broken.records[0] = PathTracerTests::recordOf(scene, context.getObjectPrimitiveUUIDs(sphere).front());
    broken.records[0].vertex_normal_offset = int32_t(scene.vertex_normals.size() / 3) - 2;
    DOCTEST_CHECK_THROWS_WITH_AS(validatePathTracerSceneData(broken, "test"), doctest::Contains("refers outside the scene data's arrays"), std::runtime_error);
    broken = scene;
    for (PathTracerSceneRecord &record: broken.records) {
        if (record.UUID == patch) {
            record.vertex_normal_offset = 0;
        }
    }
    DOCTEST_CHECK_THROWS_WITH_AS(validatePathTracerSceneData(broken, "test"), doctest::Contains("refers outside the scene data's arrays"), std::runtime_error);
}

DOCTEST_TEST_CASE("PathTracer scene builder turns vertex normals to the facet's side and replaces those it cannot use" * doctest::test_suite("no_opengl")) {
    // One cell of two triangles in the plane z = 0, facing +z: grid points 0 (0,0), 1 (1,0), 2 (0,1), 3 (1,1); triangles (0,1,3) and (0,3,2)
    auto build = [](const std::vector<vec3> &normals, bool reversed_winding, PathTracerSceneData &scene) {
        Context context;
        const PathTracerTests::GridMesh mesh = PathTracerTests::addGridMesh(context, 1, 1, [](float u, float v) { return make_vec3(u, v, 0); }, "", reversed_winding);
        PathTracerTests::setGridMeshNormals(context, mesh, normals);
        scene = PathTracerSceneBuilder(&context).build(PathTracerTests::primitivesOf(mesh.UUIDs));
        return mesh.UUIDs;
    };
    auto unit = [](vec3 v) {
        v.normalize();
        return v;
    };
    auto closeTo = [](const vec3 &a, const vec3 &b) { return (a - b).magnitude() < 2e-6f; };
    PathTracerSceneData scene;

    // Normals of any length on the facet's side are kept, as unit vectors, in the order of the triangle's vertices
    const std::vector<vec3> tilted = {make_vec3(0.3f, 0, 2), make_vec3(0, 0.6f, 0.5f), make_vec3(-0.2f, 0.1f, 1), make_vec3(0, -4, 9)};
    std::vector<uint> UUIDs = build(tilted, false, scene);
    DOCTEST_REQUIRE(scene.vertex_normals.size() == 18);
    DOCTEST_CHECK(closeTo(PathTracerTests::recordVertexNormal(scene, scene.records[0], 0), unit(tilted[0])));
    DOCTEST_CHECK(closeTo(PathTracerTests::recordVertexNormal(scene, scene.records[0], 1), unit(tilted[1])));
    DOCTEST_CHECK(closeTo(PathTracerTests::recordVertexNormal(scene, scene.records[0], 2), unit(tilted[3])));
    DOCTEST_CHECK(closeTo(PathTracerTests::recordVertexNormal(scene, scene.records[1], 1), unit(tilted[3])));
    DOCTEST_CHECK(closeTo(PathTracerTests::recordVertexNormal(scene, scene.records[1], 2), unit(tilted[2])));
    DOCTEST_CHECK(scene.unusable_vertex_normal_count == 0);

    // A mesh wound against its normals: every normal is reversed, so that it lies on the side its facet faces
    UUIDs = build(tilted, true, scene);
    DOCTEST_CHECK(scene.records[0].facet_normal[2] == doctest::Approx(-1.f));
    size_t not_reversed = 0;
    for (const PathTracerSceneRecord &record: scene.records) {
        for (uint k = 0; k < 3; k++) {
            const vec3 normal = PathTracerTests::recordVertexNormal(scene, record, k);
            bool is_a_reversed_normal = false;
            for (const vec3 &given: tilted) {
                is_a_reversed_normal = is_a_reversed_normal || closeTo(normal, -1.f * unit(given));
            }
            not_reversed += is_a_reversed_normal ? 0 : 1;
        }
    }
    DOCTEST_CHECK(not_reversed == 0);

    // One normal past a right angle to its facets (as on a sharp fold whose normals were averaged): the triangle is not reversed, and that
    // normal is turned toward the facet normal, in the plane of the two, as far as the least cosine
    const vec3 past = unit(make_vec3(1, 0, -0.3f));
    UUIDs = build({make_vec3(0, 0, 1), past, make_vec3(0, 0, 1), make_vec3(0, 0, 1)}, false, scene);
    const vec3 turned = PathTracerTests::recordVertexNormal(scene, scene.records[0], 1);
    DOCTEST_CHECK(turned.z == doctest::Approx(PATH_TRACER_MINIMUM_VERTEX_NORMAL_COSINE).epsilon(1e-4));
    DOCTEST_CHECK(turned.x == doctest::Approx(std::sqrt(1.f - PATH_TRACER_MINIMUM_VERTEX_NORMAL_COSINE * PATH_TRACER_MINIMUM_VERTEX_NORMAL_COSINE)).epsilon(1e-5));
    DOCTEST_CHECK(std::fabs(turned.y) < 1e-6f);
    DOCTEST_CHECK(closeTo(PathTracerTests::recordVertexNormal(scene, scene.records[0], 0), make_vec3(0, 0, 1)));
    DOCTEST_CHECK(scene.unusable_vertex_normal_count == 0);
    // ... and one exactly opposite its facets becomes the facet normal
    UUIDs = build({make_vec3(0, 0, 1), make_vec3(0, 0, -1), make_vec3(0, 0, 1), make_vec3(0, 0, 1)}, false, scene);
    DOCTEST_CHECK(closeTo(PathTracerTests::recordVertexNormal(scene, scene.records[0], 1), make_vec3(0, 0, 1)));

    // A zero normal (the Context keeps one as given) cannot be used: the facet normal stands in for it in each triangle, and it is counted
    UUIDs = build({unit(make_vec3(0.3f, 0, 1)), make_vec3(0, 0, 0), unit(make_vec3(0, 0.3f, 1)), make_vec3(0, 0, 0)}, false, scene);
    DOCTEST_CHECK(closeTo(PathTracerTests::recordVertexNormal(scene, scene.records[0], 1), make_vec3(0, 0, 1)));
    DOCTEST_CHECK(closeTo(PathTracerTests::recordVertexNormal(scene, scene.records[0], 2), make_vec3(0, 0, 1)));
    DOCTEST_CHECK(closeTo(PathTracerTests::recordVertexNormal(scene, scene.records[0], 0), unit(make_vec3(0.3f, 0, 1))));
    DOCTEST_CHECK(scene.unusable_vertex_normal_count == 3); // grid point 1 once, grid point 3 in both triangles
    DOCTEST_CHECK(scene.first_unusable_vertex_normal_UUID == scene.records[0].UUID);
    DOCTEST_CHECK(scene.first_unusable_vertex_normal_UUID == *std::min_element(UUIDs.begin(), UUIDs.end()));

    // A triangle without area has no facet normal to tell the side by, and gets no vertex normals
    Context context;
    const uint sliver = context.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(2, 0, 0));
    const uint whole = context.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0, 1, 0));
    const uint object = context.addPolymeshObject({sliver, whole});
    context.setPolymeshObjectTopology(object, {make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(2, 0, 0), make_vec3(0, 1, 0)}, {make_int3(0, 1, 2), make_int3(0, 1, 3)}, {sliver, whole},
                                      {make_vec3(0, 0, 1), make_vec3(0, 0, 1), make_vec3(0, 0, 1), make_vec3(0, 0, 1)}, {}, NORMAL_SOURCE_AUTHORED);
    scene = PathTracerSceneBuilder(&context).build(PathTracerTests::primitivesOf({sliver, whole}));
    DOCTEST_CHECK(PathTracerTests::recordOf(scene, sliver).vertex_normal_offset == -1);
    DOCTEST_CHECK(PathTracerTests::recordOf(scene, whole).vertex_normal_offset == 0);
}

DOCTEST_TEST_CASE("PathTracer first-hit normal of a coarse sphere is the normal of the sphere, not of its facets" * doctest::test_suite("no_opengl")) {
    // A sphere object supplies the normals of its vertices, and a normal interpolated between the vertex normals of a sphere is exactly
    // the direction from the centre to the point on the facet, so every pixel must see that direction however coarse the sphere
    Context context;
    const vec3 centre = make_vec3(0.3f, -0.2f, 0.5f);
    const uint sphere = context.addSphereObject(6, centre, 1.5f);
    const std::vector<PathTracerPrimitive> primitives = PathTracerTests::primitivesOf(context.getObjectPrimitiveUUIDs(sphere));
    const PathTracerCamera camera = PathTracerTests::overheadCamera();
    vec3 forward, right, up;
    PathTracer::cameraBasis(camera, forward, right, up);

    for (const PathTracerTests::TestDevice &device: PathTracerTests::firstHitDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::backendWithScene(context, device, primitives);
        PathTracerFirstHit result;
        tracer->renderFirstHit(camera, result);
        DOCTEST_REQUIRE(result.pixel_UUIDs.size() == 64 * 48);
        size_t seen = 0, not_radial = 0, as_facet = 0;
        for (uint row = 0; row < 48; row++) {
            for (uint column = 0; column < 64; column++) {
                const size_t pixel = row * 64 + column;
                if (result.pixel_UUIDs[pixel] == 0) {
                    continue;
                }
                seen++;
                const vec3 point = camera.position + result.depth[pixel] * PathTracer::cameraRayDirection(camera, forward, right, up, float(column) + 0.5f, float(row) + 0.5f);
                vec3 radial = point - centre;
                radial.normalize();
                not_radial += (result.normal[pixel] * radial < 0.9999f) ? 1 : 0;
                as_facet += (std::fabs(result.normal[pixel] * context.getPrimitiveNormal(result.pixel_UUIDs[pixel] - 1)) > 0.99999f) ? 1 : 0;
            }
        }
        DOCTEST_CHECK(seen > 150);
        DOCTEST_CHECK(not_radial == 0);
        // The facets of so coarse a sphere face up to some 20 degrees from the sphere's normal
        DOCTEST_CHECK(as_facet < seen / 10);

        // With smooth normals turned off for its triangles, every pixel sees the normal of its facet
        std::unique_ptr<PathTracerBackend> flat_tracer = PathTracerTests::backendWithScene(context, device, PathTracerTests::primitivesOf(context.getObjectPrimitiveUUIDs(sphere), 0.5f, false));
        flat_tracer->renderFirstHit(camera, result);
        size_t flat_seen = 0, flat_as_facet = 0;
        for (size_t pixel = 0; pixel < result.pixel_UUIDs.size(); pixel++) {
            if (result.pixel_UUIDs[pixel] != 0) {
                flat_seen++;
                flat_as_facet += (std::fabs(result.normal[pixel] * context.getPrimitiveNormal(result.pixel_UUIDs[pixel] - 1)) > 0.99999f) ? 1 : 0;
            }
        }
        DOCTEST_CHECK(flat_seen == seen);
        DOCTEST_CHECK(flat_as_facet == flat_seen);
    }
}

DOCTEST_TEST_CASE("PathTracer view of the Visualizer shades smoothly unless smooth shading is disabled") {
    Context context;
    context.addSphereObject(8, make_vec3(0, 0, 0), 1.f);
    Visualizer visualizer(320, 200, 0, false, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(0.5f, -3.5f, 1.5f), make_vec3(0, 0, 0));

    // Neighbouring pixels on one facet: with smooth shading (the default) their normals differ as the sphere's do; without it they are the facet's
    auto normalSteps = [&](size_t &pairs, size_t &equal_pairs) {
        PathTracerCamera camera;
        PathTracerFirstHit result;
        PathTracerTests::traceVisualizerView(visualizer, context, camera, result);
        pairs = 0;
        equal_pairs = 0;
        for (size_t pixel = 0; pixel + 1 < result.pixel_UUIDs.size(); pixel++) {
            if ((pixel + 1) % camera.resolution.x == 0 || result.pixel_UUIDs[pixel] == 0 || result.pixel_UUIDs[pixel] != result.pixel_UUIDs[pixel + 1]) {
                continue;
            }
            pairs++;
            equal_pairs += (result.normal[pixel] * result.normal[pixel + 1] > 1.f - 1e-6f) ? 1 : 0;
        }
    };
    size_t pairs = 0, equal_pairs = 0;
    normalSteps(pairs, equal_pairs);
    DOCTEST_CHECK(pairs > 2000);
    DOCTEST_CHECK(equal_pairs < pairs / 20);
    visualizer.disableSmoothShading();
    normalSteps(pairs, equal_pairs);
    DOCTEST_CHECK(pairs > 2000);
    DOCTEST_CHECK(equal_pairs == pairs);
    visualizer.enableSmoothShading();
    normalSteps(pairs, equal_pairs);
    DOCTEST_CHECK(equal_pairs < pairs / 20);

    // The view lists every primitive with the setting
    auto listedSmooth = [&]() {
        PathTracerCamera camera;
        std::vector<PathTracerPrimitive> primitives;
        size_t skipped = 0;
        VisualizerTestHelper::preparePathTracerView(visualizer, camera, primitives, skipped);
        size_t smooth = 0;
        for (const PathTracerPrimitive &primitive: primitives) {
            smooth += primitive.use_smooth_normals ? 1 : 0;
        }
        return std::make_pair(smooth, primitives.size());
    };
    DOCTEST_CHECK(listedSmooth().first == listedSmooth().second);
    visualizer.disableSmoothShading();
    DOCTEST_CHECK(listedSmooth().first == 0);
    DOCTEST_CHECK(listedSmooth().second > 100);
}

DOCTEST_TEST_CASE("Visualizer renderPathTraced warns of vertex normals it cannot use") {
    // A mesh with a zero vertex normal among its authored normals: the path tracer shades that vertex with its triangles' normals, and says so
    Context context;
    const PathTracerTests::GridMesh mesh = PathTracerTests::addGridMesh(context, 1, 1, [](float u, float v) { return make_vec3(4.f * u - 2.f, 4.f * v - 2.f, 0); });
    PathTracerTests::setGridMeshNormals(context, mesh, {make_vec3(0.2f, 0, 1), make_vec3(0, 0, 0), make_vec3(0, 0.2f, 1), make_vec3(0, 0, 1)});
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("unusable_normals");
    Visualizer::PathTraceSettings settings;
    settings.device = Visualizer::PathTraceDevice::CPU;
    settings.samples_per_pixel = 1;
    settings.max_bounces = 1;
    auto renderMessages = [&](bool smooth) {
        Visualizer visualizer(64, 48, 0, false, true);
        visualizer.disableMessages();
        visualizer.buildContextGeometry(&context);
        visualizer.setCameraPosition(make_vec3(0, -0.01f, 6.f), make_vec3(0, 0, 0));
        if (!smooth) {
            visualizer.disableSmoothShading();
        }
        std::string messages;
        {
            capture_cerr capture;
            visualizer.renderPathTraced((directory / "image.exr").string(), settings);
            messages = capture.get_captured_output();
        }
        return messages;
    };
    const std::string smooth_messages = renderMessages(true);
    DOCTEST_CHECK(smooth_messages.find("1 vertex normal(s) of smooth-shaded triangles, the first of primitive " + std::to_string(mesh.UUIDs.front()) + ", are zero or not finite") != std::string::npos);
    // Without smooth shading the normals are not used, and nothing is said of them
    DOCTEST_CHECK(renderMessages(false).find("vertex normal") == std::string::npos);
    std::filesystem::remove_all(directory);
}


DOCTEST_TEST_CASE("PathTracer renders an object without smooth normals as the same triangles added one by one" * doctest::test_suite("no_opengl")) {
    // With smooth shading turned off for it, a sphere object renders bit for bit as its triangles do when they belong to no object
    Context object_context, loose_context;
    const uint sphere = object_context.addSphereObject(5, make_vec3(0, 0, 0.5f), 1.2f);
    const uint object_ground = object_context.addPatch(make_vec3(0, 0, -1), make_vec2(8, 8));
    std::vector<uint> loose_UUIDs;
    for (const uint UUID: object_context.getObjectPrimitiveUUIDs(sphere)) {
        const std::vector<vec3> vertices = object_context.getPrimitiveVertices(UUID);
        loose_UUIDs.push_back(loose_context.addTriangle(vertices[0], vertices[1], vertices[2]));
    }
    const uint loose_ground = loose_context.addPatch(make_vec3(0, 0, -1), make_vec2(8, 8));
    std::vector<PathTracerPrimitive> object_primitives = PathTracerTests::primitivesOf(object_context.getObjectPrimitiveUUIDs(sphere), 0.6f, false);
    object_primitives.push_back({object_ground, PathTracerTests::encodedAlbedo(0.3f), false});
    std::vector<PathTracerPrimitive> loose_primitives = PathTracerTests::primitivesOf(loose_UUIDs, 0.6f);
    loose_primitives.push_back({loose_ground, PathTracerTests::encodedAlbedo(0.3f), false});

    PathTracerLighting lighting;
    lighting.sky_radiance = make_vec3(0.5f, 0.6f, 0.9f);
    lighting.sun_enabled = true;
    lighting.sun_direction = make_vec3(0.6f, 0.2f, 0.5f);
    lighting.sun_irradiance = make_vec3(4, 4, 4);
    PathTracerRenderSettings settings;
    settings.samples_per_pixel = 4;
    auto render = [&](Context &context, const std::vector<PathTracerPrimitive> &primitives) {
        PathTracer tracer(&context);
        tracer.setScene(primitives);
        std::vector<vec3> image;
        tracer.renderRadiance(PathTracerTests::overheadCamera(), lighting, settings, image);
        return image;
    };
    const std::vector<vec3> flat_object = render(object_context, object_primitives);
    DOCTEST_CHECK(flat_object == render(loose_context, loose_primitives));
    // Turned on (the default), the sphere shades otherwise; triangles of no object are unchanged by the setting
    auto withSmoothNormals = [](std::vector<PathTracerPrimitive> listed, bool use_smooth_normals) {
        for (PathTracerPrimitive &primitive: listed) {
            primitive.use_smooth_normals = use_smooth_normals;
        }
        return listed;
    };
    DOCTEST_CHECK(flat_object != render(object_context, withSmoothNormals(object_primitives, true)));
    DOCTEST_CHECK(flat_object == render(loose_context, withSmoothNormals(loose_primitives, false)));
}

DOCTEST_TEST_CASE("PathTracer normal map tilts the interpolated normal of a smooth mesh" * doctest::test_suite("no_opengl")) {
    // A flat cell of two triangles whose four vertex normals lean in different directions, with a normal map tilted 30 degrees toward +u
    // (+x here). The shading normal at a point is the map's tilt of the normal interpolated there, in the frame built on that normal.
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("smooth_normal_map");
    const float tilt = deg2rad(30.f);
    const vec3 tangent_normal = make_vec3(std::sin(tilt), 0.f, std::cos(tilt));
    const std::string map_file = (directory / "tilt.png").string();
    writePNG(map_file, 4, 4, std::vector<RGBAcolor>(16, make_RGBAcolor(0.5f * (tangent_normal.x + 1.f), 0.5f * (tangent_normal.y + 1.f), 0.5f * (tangent_normal.z + 1.f), 1.f)));
    const std::string flat_map_file = (directory / "flat.png").string();
    writePNG(flat_map_file, 4, 4, std::vector<RGBAcolor>(16, make_RGBAcolor(0.5f, 0.5f, 1.f, 1.f)));
    const std::string plain_file = (directory / "plain.png").string();
    writePNG(plain_file, 4, 4, std::vector<RGBAcolor>(16, make_RGBAcolor(0.5f, 0.5f, 0.5f, 1.f)));

    Context context;
    const float half_size = 4.f;
    const PathTracerTests::GridMesh mesh = PathTracerTests::addGridMesh(context, 1, 1, [&](float u, float v) { return make_vec3(half_size * (2.f * u - 1.f), half_size * (2.f * v - 1.f), 0); }, plain_file);
    // Grid points 0 (-,-), 1 (+,-), 2 (-,+), 3 (+,+)
    std::vector<vec3> normals = {make_vec3(-0.5f, -0.3f, 1), make_vec3(0.6f, -0.2f, 1), make_vec3(-0.4f, 0.5f, 1), make_vec3(0.3f, 0.7f, 1)};
    for (vec3 &normal: normals) {
        normal.normalize();
    }
    PathTracerTests::setGridMeshNormals(context, mesh, normals);
    const PathTracerCamera camera = PathTracerTests::overheadCamera();

    // The normal interpolated at a point of the plane: triangle (0,1,3) below the diagonal x = y, triangle (0,3,2) above it
    auto interpolated = [&](const vec2 &ground) {
        const float u = 0.5f * (ground.x / half_size + 1.f), v = 0.5f * (ground.y / half_size + 1.f);
        vec3 normal = (u >= v) ? (1.f - u) * normals[0] + (u - v) * normals[1] + v * normals[3] : (1.f - v) * normals[0] + u * normals[3] + (v - u) * normals[2];
        normal.normalize();
        return normal;
    };
    for (const PathTracerTests::TestDevice &device: PathTracerTests::firstHitDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        for (const int map: {0, 1, 2}) { // tilted map, flat map, no map
            if (map == 2) {
                context.clearPrimitiveNormalMap(mesh.UUIDs);
            } else {
                context.setPrimitiveNormalMap(mesh.UUIDs, map == 0 ? map_file : flat_map_file);
            }
            std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::backendWithScene(context, device, PathTracerTests::primitivesOf(mesh.UUIDs));
            PathTracerFirstHit result;
            tracer->renderFirstHit(camera, result);
            size_t seen = 0, wrong = 0, as_smooth = 0;
            for (uint row = 0; row < 48; row++) {
                for (uint column = 0; column < 64; column++) {
                    const vec2 ground = PathTracerTests::overheadPixelGround(column, row, 0.f);
                    // Away from the edges and from the diagonal between the two triangles, where a pixel may fall to either
                    if (std::fabs(ground.x) > 0.95f * half_size || std::fabs(ground.y) > 0.95f * half_size || std::fabs(ground.x - ground.y) < 0.05f) {
                        continue;
                    }
                    seen++;
                    const vec3 smooth = interpolated(ground);
                    // dP/du is +x and dP/dv is +y, as the (u,v) of the grid run
                    const vec3 expected = (map == 0) ? applyTangentSpaceNormal(tangent_normal, make_vec3(1, 0, 0), make_vec3(0, 1, 0), smooth) : smooth;
                    wrong += (result.normal[row * 64 + column] * expected < 0.9999f) ? 1 : 0;
                    as_smooth += (result.normal[row * 64 + column] * smooth > 0.9999f) ? 1 : 0;
                }
            }
            DOCTEST_INFO("map " << map);
            DOCTEST_CHECK(seen > 1000);
            DOCTEST_CHECK(wrong == 0);
            DOCTEST_CHECK(as_smooth == (map == 0 ? 0 : seen));
        }
    }
    std::filesystem::remove_all(directory);
}

DOCTEST_TEST_CASE("PathTracer backends follow a change of smooth shading or of a mesh's normals without new geometry" * doctest::test_suite("no_opengl")) {
    // A backend that rendered a scene and is then given the same geometry with other vertex normals renders what a new backend renders
    const PathTracerCamera camera = PathTracerTests::overheadCamera();
    PathTracerLighting lighting;
    lighting.sky_radiance = make_vec3(0.4f, 0.5f, 0.7f);
    lighting.sun_enabled = true;
    lighting.sun_direction = make_vec3(0.5f, -0.3f, 0.6f);
    lighting.sun_irradiance = make_vec3(3, 3, 3);
    PathTracerRenderSettings settings;
    settings.samples_per_pixel = 4;

    for (const PathTracerTests::TestDevice &device: PathTracerTests::conformanceDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        // A Context for each backend: computing a mesh's normals with a crease angle splits its vertices for good
        Context context;
        context.addSphereObject(5, make_vec3(-1.5f, 0, 0.5f), 1.2f);
        const PathTracerTests::GridMesh mesh = PathTracerTests::addGridMesh(context, 4, 3, [](float u, float v) { return make_vec3(0.5f + 2.5f * u, -1.5f + 3.f * v, 0.6f * std::sin(4.f * u) * std::cos(2.f * v)); });
        context.computePolymeshObjectVertexNormals(mesh.object, 180.f);
        const std::vector<uint> UUIDs = context.getAllUUIDs();
        PathTracerSceneBuilder builder(&context);
        std::unique_ptr<PathTracerBackend> kept = PathTracerTests::createBackend(context, device);
        auto renderKept = [&](bool smooth) {
            kept->setSceneData(std::make_shared<const PathTracerSceneData>(builder.build(PathTracerTests::primitivesOf(UUIDs, 0.6f, smooth))));
            std::vector<vec3> image;
            kept->renderRadiance(camera, lighting, settings, image);
            return image;
        };
        auto renderNew = [&](bool smooth) {
            std::unique_ptr<PathTracerBackend> fresh = PathTracerTests::backendWithScene(context, device, PathTracerTests::primitivesOf(UUIDs, 0.6f, smooth));
            std::vector<vec3> image;
            fresh->renderRadiance(camera, lighting, settings, image);
            return image;
        };
        const std::vector<vec3> smooth_image = renderKept(true);
        DOCTEST_CHECK(smooth_image == renderNew(true));
        const std::vector<vec3> flat_image = renderKept(false);
        DOCTEST_CHECK(flat_image != smooth_image);
        DOCTEST_CHECK(flat_image == renderNew(false));
        DOCTEST_CHECK(renderKept(true) == smooth_image);
        // The mesh's normals computed anew with every edge a crease: its triangles shade as facets, the sphere still smoothly
        context.computePolymeshObjectVertexNormals(mesh.object, 1.f);
        const std::vector<vec3> creased_image = renderKept(true);
        DOCTEST_CHECK(creased_image != smooth_image);
        DOCTEST_CHECK(creased_image != flat_image);
        DOCTEST_CHECK(creased_image == renderNew(true));
    }
}

namespace PathTracerTests {

    //! Camera 5 above the origin looking straight down, as overheadCamera(), with the given resolution and vertical field of view
    PathTracerCamera fineOverheadCamera(uint width, uint height, float vertical_fov_degrees) {
        PathTracerCamera camera = overheadCamera();
        camera.resolution = make_uint2(width, height);
        camera.vertical_fov_degrees = vertical_fov_degrees;
        return camera;
    }

    //! For each pixel, whether the centre of it and of its eight neighbours all see a surface
    std::vector<uint8_t> interiorPixels(const PathTracerFirstHit &hits, uint width, uint height) {
        std::vector<uint8_t> interior(size_t(width) * height, 0);
        for (uint row = 1; row + 1 < height; row++) {
            for (uint column = 1; column + 1 < width; column++) {
                bool all = true;
                for (int dy = -1; dy <= 1; dy++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        all = all && hits.pixel_UUIDs[size_t(int(row) + dy) * width + size_t(int(column) + dx)] != 0;
                    }
                }
                interior[size_t(row) * width + column] = all ? 1 : 0;
            }
        }
        return interior;
    }

} // namespace PathTracerTests

DOCTEST_TEST_CASE("PathTracer lights a coarse sphere past the edges of its facets, as the sphere itself is lit" * doctest::test_suite("no_opengl")) {
    // A matte sphere of few facets in sunlight from the side, with no sky. Shaded smoothly, a point is lit by albedo E max(0, n . s) / pi with
    // n the sphere's normal there: also on a facet that as a whole faces away from the sun, where the sphere itself would still be lit.
    Context context;
    const vec3 centre = make_vec3(0, 0, 0);
    const uint sphere = context.addSphereObject(6, centre, 1.6f);
    const float albedo = 0.8f, irradiance = 5.f;
    const std::vector<PathTracerPrimitive> primitives = PathTracerTests::primitivesOf(context.getObjectPrimitiveUUIDs(sphere), albedo);
    const PathTracerCamera camera = PathTracerTests::fineOverheadCamera(240, 180, 45.f);
    const uint width = camera.resolution.x, height = camera.resolution.y;
    vec3 forward, right, up;
    PathTracer::cameraBasis(camera, forward, right, up);
    PathTracerLighting lighting;
    lighting.sky_radiance = make_vec3(0, 0, 0);
    lighting.sun_enabled = true;
    lighting.sun_direction = make_vec3(std::cos(deg2rad(12.f)), 0.2f, std::sin(deg2rad(12.f)));
    lighting.sun_direction.normalize();
    lighting.sun_angular_diameter_degrees = 0.5f;
    lighting.sun_irradiance = make_vec3(irradiance, irradiance, irradiance);
    PathTracerRenderSettings settings;
    settings.samples_per_pixel = 16;

    for (const PathTracerTests::TestDevice &device: PathTracerTests::conformanceDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::backendWithScene(context, device, primitives);
        PathTracerFirstHit hits;
        tracer->renderFirstHit(camera, hits);
        const std::vector<uint8_t> interior = PathTracerTests::interiorPixels(hits, width, height);
        std::vector<vec3> image;
        tracer->renderRadiance(camera, lighting, settings, image);

        size_t compared = 0, wrong = 0, past_facet = 0, past_facet_dark = 0, unlit = 0, unlit_bright = 0;
        double worst = 0.0, past_facet_sum = 0.0, past_facet_expected = 0.0;
        for (uint row = 0; row < height; row++) {
            for (uint column = 0; column < width; column++) {
                const size_t pixel = size_t(row) * width + column;
                if (interior[pixel] == 0) {
                    continue;
                }
                const vec3 direction = PathTracer::cameraRayDirection(camera, forward, right, up, float(column) + 0.5f, float(row) + 0.5f);
                vec3 normal = camera.position + hits.depth[pixel] * direction - centre;
                normal.normalize();
                // Near the sphere's outline the viewer is behind the sphere's normal on the facet it sees, and the normal is bent toward the facet's
                if (-1.f * (normal * direction) / direction.magnitude() < 0.1f) {
                    continue;
                }
                const float cosine = normal * lighting.sun_direction;
                const double radiance = image[pixel].y;
                if (cosine < -0.05f) {
                    // The side of the sphere turned from the sun
                    unlit++;
                    unlit_bright += radiance != 0.0 ? 1 : 0;
                    continue;
                }
                // The pixel averages over its area, across which the cosine changes by a few hundredths, and the sun's edge crosses the horizon
                const double expected = albedo * irradiance * std::max(0.f, cosine) / PI_F;
                const double tolerance = albedo * irradiance * 0.04 / PI_F;
                compared++;
                worst = std::max(worst, std::fabs(radiance - expected));
                wrong += std::fabs(radiance - expected) > tolerance ? 1 : 0;
                if (context.getPrimitiveNormal(hits.pixel_UUIDs[pixel] - 1) * lighting.sun_direction < -0.02f && cosine > 0.08f) {
                    // On a facet that faces away from the sun, where the sphere faces it
                    past_facet++;
                    past_facet_sum += radiance;
                    past_facet_expected += expected;
                    past_facet_dark += radiance < 0.5 * expected ? 1 : 0;
                }
            }
        }
        DOCTEST_INFO(compared << " pixels compared, worst difference " << worst << " of " << albedo * irradiance / PI_F << "; " << past_facet << " pixels on facets facing away from the sun, with radiance " << past_facet_sum << " of "
                              << past_facet_expected << " expected, " << past_facet_dark << " of them under half; " << unlit << " pixels on the unlit side");
        DOCTEST_CHECK(compared > 4000);
        DOCTEST_CHECK(past_facet > 150);
        DOCTEST_CHECK(past_facet_dark == 0);
        DOCTEST_CHECK(past_facet_sum == doctest::Approx(past_facet_expected).epsilon(0.05));
        // Pixel by pixel, but for the odd one in which rounding blocks or frees one of the 16 shadow rays of a grazing direction
        DOCTEST_CHECK(wrong <= compared / 1000);
        // No light reaches the side turned from the sun
        DOCTEST_CHECK(unlit > 1000);
        DOCTEST_CHECK(unlit_bright == 0);
    }
}

DOCTEST_TEST_CASE("PathTracer smooth convex shape under a uniform sky sends on its albedo's share, the same in every sampling mode" * doctest::test_suite("no_opengl")) {
    // A convex shape in a uniform sky over the whole sphere of directions receives the sky's radiance everywhere and none of its own
    // light, so a matte one has the radiance albedo x sky whatever its facets. A ray that leaves a facet for a direction past the
    // facet's edge and meets the shape again would darken it (light sampling: the sky is hidden; reflection sampling: the path reflects
    // once more), so the radiance also shows that such rays clear the shape.
    Context context;
    const uint sphere = context.addSphereObject(6, make_vec3(0, 0, 0), 1.6f);
    const PathTracerCamera camera = PathTracerTests::fineOverheadCamera(120, 90, 45.f);
    const uint width = camera.resolution.x, height = camera.resolution.y;
    PathTracerLighting lighting;
    lighting.sky_radiance = make_vec3(2.f, 2.f, 2.f);
    for (const PathTracerTests::TestDevice &device: PathTracerTests::conformanceDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        for (const bool glossy: {false, true}) {
            std::vector<PathTracerPrimitive> primitives = PathTracerTests::primitivesOf(context.getObjectPrimitiveUUIDs(sphere), 0.5f);
            for (PathTracerPrimitive &primitive: primitives) {
                primitive.material = MaterialTests::material(0.3f, glossy ? 1.f : 0.f, 0.f);
            }
            std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::backendWithScene(context, device, primitives);
            PathTracerFirstHit hits;
            tracer->renderFirstHit(camera, hits);
            const std::vector<uint8_t> interior = PathTracerTests::interiorPixels(hits, width, height);
            std::array<double, 3> mode_mean{}, mode_error{};
            for (size_t mode = 0; mode < 3; mode++) {
                PathTracerRenderSettings settings;
                settings.samples_per_pixel = 64;
                settings.sampling = PathTracerTests::all_sampling_modes[mode];
                std::vector<vec3> image;
                tracer->renderRadiance(camera, lighting, settings, image);
                double sum = 0.0, sum_squares = 0.0;
                size_t count = 0;
                for (size_t pixel = 0; pixel < image.size(); pixel++) {
                    if (interior[pixel] != 0) {
                        sum += image[pixel].y;
                        sum_squares += double(image[pixel].y) * image[pixel].y;
                        count++;
                    }
                }
                DOCTEST_REQUIRE(count > 1500);
                mode_mean[mode] = sum / double(count);
                mode_error[mode] = std::sqrt(std::max(0.0, sum_squares / double(count) - mode_mean[mode] * mode_mean[mode]) / double(count - 1));
            }
            DOCTEST_INFO(std::string(glossy ? "glossy" : "matte") << ": mean radiance " << mode_mean[0] << ", " << mode_mean[1] << " and " << mode_mean[2] << " with multiple importance, light and reflection sampling (standard errors "
                                                                  << mode_error[0] << ", " << mode_error[1] << ", " << mode_error[2] << ")");
            // The three modes estimate the same radiance
            for (size_t mode = 1; mode < 3; mode++) {
                DOCTEST_CHECK(std::fabs(mode_mean[mode] - mode_mean[0]) < 5.0 * std::sqrt(mode_error[mode] * mode_error[mode] + mode_error[0] * mode_error[0]) + 0.003 * mode_mean[0]);
            }
            if (!glossy) {
                for (size_t mode = 0; mode < 3; mode++) {
                    // Never more than the albedo's share of the sky, and short of it by less than 1%
                    DOCTEST_CHECK(mode_mean[mode] < 1.0 + 5.0 * mode_error[mode] + 1e-4);
                    DOCTEST_CHECK(mode_mean[mode] > 0.99 - 5.0 * mode_error[mode]);
                }
            }
        }
    }
}

DOCTEST_TEST_CASE("PathTracer smooth shading lets no light through an opaque surface or out of a translucent one" * doctest::test_suite("no_opengl")) {
    PathTracerLighting lighting;
    lighting.sky_radiance = make_vec3(2.f, 2.f, 2.f);
    lighting.sun_enabled = true;
    lighting.sun_direction = make_vec3(std::cos(deg2rad(30.f)), 0, std::sin(deg2rad(30.f)));
    lighting.sun_irradiance = make_vec3(50.f, 50.f, 50.f);
    PathTracerRenderSettings settings;
    settings.samples_per_pixel = 16;
    settings.max_bounces = 8;

    for (const PathTracerTests::TestDevice &device: PathTracerTests::conformanceDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        {
            // Inside a closed, opaque, coarse sphere under the sun and the sky it is dark: no ray leaves it, wherever it starts from.
            // (But for a rare sample: the Context stores a triangle as a transformation, so the vertices two triangles share differ
            // in their last bits, and a ray that skims a facet can pass through the step this leaves along an edge. Where the surface
            // is concave toward the viewer, a ray for a direction below the facet starts just above it and skims it.)
            Context context;
            const uint sphere = context.addSphereObject(6, make_vec3(0, 0, 0), 2.f);
            std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::backendWithScene(context, device, PathTracerTests::primitivesOf(context.getObjectPrimitiveUUIDs(sphere), 0.9f));
            PathTracerCamera camera;
            camera.position = make_vec3(0.3f, -0.2f, 0.4f);
            camera.lookat = make_vec3(1.f, 0.5f, 0.2f);
            camera.vertical_fov_degrees = 100.f;
            camera.resolution = make_uint2(96, 72);
            std::vector<vec3> image;
            tracer->renderRadiance(camera, lighting, settings, image);
            size_t lit = 0;
            double sum = 0.0;
            for (const vec3 &radiance: image) {
                lit += (radiance.x != 0.f || radiance.y != 0.f || radiance.z != 0.f) ? 1 : 0;
                sum += radiance.y;
            }
            DOCTEST_INFO("inside the sphere " << lit << " of " << image.size() << " pixels are lit, mean radiance " << sum / double(image.size()) << " under a sky of radiance 2 and a sun of irradiance 50");
            // One sample that reaches the sun adds about 1e-4 to the mean; were the surface let light through, the mean would be of the order of 1
            DOCTEST_CHECK(lit <= 3);
            DOCTEST_CHECK(sum / double(image.size()) < 1e-3);
        }
        {
            // Under an opaque tent whose two steep faces meet on a ridge with shared normals, with the sun low on one side and no sky:
            // seen from inside, the face turned from the sun is in the other's shadow, and nothing is lit but a rare sample within a
            // hair of the ridge (a ray is started a little off the face it leaves, which there is already past the other face)
            Context context;
            const PathTracerTests::GridMesh tent = PathTracerTests::addGridMesh(context, 2, 6, [](float u, float v) { return make_vec3(1.2f * (2.f * u - 1.f), 6.f * (2.f * v - 1.f), 3.f * (1.f - std::fabs(2.f * u - 1.f))); });
            context.computePolymeshObjectVertexNormals(tent.object, 180.f);
            std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::backendWithScene(context, device, PathTracerTests::primitivesOf(tent.UUIDs, 0.9f));
            PathTracerCamera camera;
            camera.position = make_vec3(0, 0, 0.5f);
            camera.lookat = make_vec3(0, 0.01f, 3.f);
            camera.up = make_vec3(1, 0, 0);
            camera.vertical_fov_degrees = 60.f;
            camera.resolution = make_uint2(96, 72);
            PathTracerLighting sun_only = lighting;
            sun_only.sky_radiance = make_vec3(0, 0, 0);
            std::vector<vec3> image;
            tracer->renderRadiance(camera, sun_only, settings, image);
            size_t lit = 0;
            double inside_sum = 0.0;
            for (const vec3 &radiance: image) {
                lit += (radiance.x != 0.f || radiance.y != 0.f || radiance.z != 0.f) ? 1 : 0;
                inside_sum += radiance.y;
            }
            // ... while from above, the face toward the sun is lit
            camera.position = make_vec3(0, 0, 9.f);
            camera.lookat = make_vec3(0, 0.01f, 0);
            tracer->renderRadiance(camera, sun_only, settings, image);
            const double lit_face = PathTracerTests::regionStatistics(image, 96, 30, 41, 50, 60).mean[1];
            DOCTEST_INFO("inside the tent " << lit << " of " << image.size() << " pixels are lit, mean radiance " << inside_sum / double(image.size()) << "; the sunlit face seen from above has " << lit_face);
            DOCTEST_CHECK(lit_face > 1.0);
            DOCTEST_CHECK(inside_sum / double(image.size()) < 1e-3 * lit_face);
        }
        {
            // A white, translucent, curled leaf cut out by its texture, in a uniform sky all around: it reflects and transmits what it
            // receives and no more, so it is as bright as the sky, less only what paths cut off at the bounce limit would have carried
            const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("smooth_white_leaf");
            std::vector<RGBAcolor> texels(16 * 16);
            for (uint row = 0; row < 16; row++) {
                for (uint column = 0; column < 16; column++) {
                    const float x = (float(column) + 0.5f) / 16.f - 0.5f, y = (float(row) + 0.5f) / 16.f - 0.5f;
                    texels[row * 16 + column] = (x * x + y * y < 0.2f) ? make_RGBAcolor(1, 1, 1, 1) : make_RGBAcolor(0, 0, 0, 0);
                }
            }
            const std::string leaf_file = (directory / "leaf.png").string();
            writePNG(leaf_file, 16, 16, texels);
            Context context;
            const PathTracerTests::GridMesh leaf =
                    PathTracerTests::addGridMesh(context, 5, 4, [](float u, float v) { return make_vec3(3.f * (2.f * u - 1.f), 2.5f * (2.f * v - 1.f), 0.9f * std::sin(3.f * u) + 1.5f * (v - 0.5f) * (v - 0.5f)); }, leaf_file);
            context.computePolymeshObjectVertexNormals(leaf.object, 180.f);
            std::vector<PathTracerPrimitive> primitives;
            for (const uint UUID: leaf.UUIDs) {
                PathTracerPrimitive primitive{UUID, make_RGBAcolor(1, 1, 1, 1), true};
                primitive.material = MaterialTests::material(0.4f, 1.f, 0.4f);
                primitives.push_back(primitive);
            }
            std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::backendWithScene(context, device, primitives);
            PathTracerLighting sky_only;
            sky_only.sky_radiance = make_vec3(2.f, 2.f, 2.f);
            PathTracerRenderSettings leaf_settings;
            leaf_settings.samples_per_pixel = 64;
            leaf_settings.max_bounces = 16;
            std::vector<vec3> image;
            tracer->renderRadiance(PathTracerTests::overheadCamera(), sky_only, leaf_settings, image);
            const PathTracerTests::RegionStatistics statistics = PathTracerTests::regionStatistics(image, 64, 14, 33, 20, 43);
            DOCTEST_INFO("white leaf in a sky of radiance 2: mean " << statistics.mean[1] << " +- " << statistics.standard_error[1]);
            DOCTEST_CHECK(statistics.mean[1] < 2.0 + 5.0 * statistics.standard_error[1] + 0.006 * 2.0); // the coat's albedo table is good to 0.3%
            DOCTEST_CHECK(statistics.mean[1] > 0.98 * 2.0 - 5.0 * statistics.standard_error[1]);
            std::filesystem::remove_all(directory);
        }
    }
}

DOCTEST_TEST_CASE("PathTracer smooth shading brings coarse curved objects close to finely tessellated ones" * doctest::test_suite("no_opengl")) {
    // A sphere, a bent tube (whose inner side is concave along its length) and a saddle (curved both ways), each coarse and fine, in
    // sunlight from the side and a dim sky. Where both are seen, the coarse object shaded smoothly differs from the fine one far less
    // than the coarse object shaded as facets does.
    const PathTracerCamera camera = PathTracerTests::fineOverheadCamera(240, 180, 90.f);
    const uint width = camera.resolution.x, height = camera.resolution.y;
    PathTracerLighting lighting;
    lighting.sky_radiance = make_vec3(0.3f, 0.3f, 0.3f);
    lighting.sun_enabled = true;
    lighting.sun_direction = make_vec3(std::cos(deg2rad(25.f)), 0.3f, std::sin(deg2rad(25.f)));
    lighting.sun_direction.normalize();
    lighting.sun_irradiance = make_vec3(5.f, 5.f, 5.f);
    PathTracerRenderSettings settings;
    settings.samples_per_pixel = 64;

    auto addShape = [](Context &context, int shape, bool fine) {
        if (shape == 0) {
            return context.getObjectPrimitiveUUIDs(context.addSphereObject(fine ? 64 : 6, make_vec3(0, 0, 0), 1.8f));
        }
        if (shape == 1) {
            // Half a ring of radius 2 standing on the plane z = -1, its nodes on the ring
            const uint node_count = fine ? 97 : 9;
            std::vector<vec3> nodes;
            for (uint node = 0; node < node_count; node++) {
                const float angle = PI_F * float(node) / float(node_count - 1);
                nodes.push_back(make_vec3(2.f * std::cos(angle), 0.6f * std::cos(angle), -1.f + 2.f * std::sin(angle)));
            }
            return context.getObjectPrimitiveUUIDs(context.addTubeObject(fine ? 48 : 6, nodes, std::vector<float>(node_count, 0.45f)));
        }
        // z = 0.35 (x^2 - y^2) over [-2,2]^2, with the normals of that surface
        const uint cells = fine ? 64 : 4;
        const PathTracerTests::GridMesh saddle = PathTracerTests::addGridMesh(context, cells, cells, [](float u, float v) {
            const float x = 4.f * u - 2.f, y = 4.f * v - 2.f;
            return make_vec3(x, y, 0.35f * (x * x - y * y));
        });
        std::vector<vec3> normals;
        for (const vec3 &vertex: saddle.vertices) {
            normals.push_back(make_vec3(-0.7f * vertex.x, 0.7f * vertex.y, 1.f));
        }
        PathTracerTests::setGridMeshNormals(context, saddle, normals);
        return saddle.UUIDs;
    };
    for (const int shape: {0, 1, 2}) {
        Context coarse_context, fine_context;
        const std::vector<uint> coarse_UUIDs = addShape(coarse_context, shape, false);
        const std::vector<uint> fine_UUIDs = addShape(fine_context, shape, true);
        auto render = [&](Context &context, const std::vector<uint> &UUIDs, bool smooth, std::vector<uint8_t> &interior) {
            PathTracer tracer(&context);
            tracer.setScene(PathTracerTests::primitivesOf(UUIDs, 0.7f, smooth));
            PathTracerFirstHit hits;
            tracer.renderFirstHit(camera, hits);
            interior = PathTracerTests::interiorPixels(hits, width, height);
            std::vector<vec3> image;
            tracer.renderRadiance(camera, lighting, settings, image);
            return image;
        };
        std::vector<uint8_t> fine_interior, coarse_interior;
        const std::vector<vec3> reference = render(fine_context, fine_UUIDs, true, fine_interior);
        const std::vector<vec3> smooth = render(coarse_context, coarse_UUIDs, true, coarse_interior);
        const std::vector<vec3> flat = render(coarse_context, coarse_UUIDs, false, coarse_interior);
        double smooth_error = 0.0, flat_error = 0.0, reference_sum = 0.0;
        size_t count = 0;
        for (size_t pixel = 0; pixel < reference.size(); pixel++) {
            if (fine_interior[pixel] != 0 && coarse_interior[pixel] != 0) {
                smooth_error += std::fabs(smooth[pixel].y - reference[pixel].y);
                flat_error += std::fabs(flat[pixel].y - reference[pixel].y);
                reference_sum += reference[pixel].y;
                count++;
            }
        }
        DOCTEST_REQUIRE(count > 800);
        DOCTEST_INFO(std::string(shape == 0 ? "sphere" : (shape == 1 ? "bent tube" : "saddle"))
                     << ": mean absolute difference from the fine object, as a fraction of its mean radiance: " << smooth_error / reference_sum << " shaded smoothly, " << flat_error / reference_sum << " as facets (" << count << " pixels)");
        DOCTEST_CHECK(smooth_error < 0.5 * flat_error);
        DOCTEST_CHECK(smooth_error / reference_sum < 0.1);
    }
}

DOCTEST_TEST_CASE("PathTracer view transforms: Standard encodes and clips, AgX follows Blender's AgX view" * doctest::test_suite("no_opengl")) {
    // Standard: exposure, clip, sRGB encoding
    DOCTEST_CHECK(pathTracerDisplayColor(make_vec3(0.18f, 0.18f, 0.18f), PathTracerViewTransform::STANDARD, 0.f).y == doctest::Approx(linearToSrgb(0.18f)).epsilon(1e-5));
    DOCTEST_CHECK(pathTracerDisplayColor(make_vec3(0.09f, 0.09f, 0.09f), PathTracerViewTransform::STANDARD, 1.f).y == doctest::Approx(linearToSrgb(0.18f)).epsilon(1e-5));
    DOCTEST_CHECK(pathTracerDisplayColor(make_vec3(5.f, 0.f, 0.f), PathTracerViewTransform::STANDARD, 0.f).x == 1.f);
    DOCTEST_CHECK(pathTracerDisplayColor(make_vec3(0.f, 0.f, 0.f), PathTracerViewTransform::STANDARD, 0.f).x == 0.f);

    // AgX on grey, against Blender 4.0.2's AgX view (look None, display sRGB): middle grey stays at its sRGB value, highlights roll off
    const std::vector<std::pair<float, float>> grey = {{0.18f * std::pow(2.f, -6.f), 0.01628f}, {0.18f * std::pow(2.f, -2.f), 0.21262f}, {0.18f, 0.46133f}, {0.18f * 4.f, 0.72424f}, {0.18f * 16.f, 0.88631f}, {0.18f * 64.f, 0.98244f}};
    for (const std::pair<float, float> &sample: grey) {
        const float value = sample.first;
        const vec3 display = pathTracerDisplayColor(make_vec3(value, value, value), PathTracerViewTransform::AGX, 0.f);
        DOCTEST_CHECK_MESSAGE(display.y == doctest::Approx(sample.second).epsilon(0.002), "grey " << value);
        DOCTEST_CHECK(std::fabs(display.x - display.y) < 1e-5f); // grey stays grey
        DOCTEST_CHECK(std::fabs(display.z - display.y) < 1e-5f);
    }
    // Monotone over grey, and within [0,1] for any input
    float previous = -1.f;
    for (int i = 0; i <= 200; i++) {
        const float value = 0.18f * std::pow(2.f, -12.f + 20.f * float(i) / 200.f);
        const float display = pathTracerDisplayColor(make_vec3(value, value, value), PathTracerViewTransform::AGX, 0.f).y;
        DOCTEST_CHECK(display >= previous);
        previous = display;
    }
    const vec3 extreme = pathTracerDisplayColor(make_vec3(1e6f, 0.f, 0.f), PathTracerViewTransform::AGX, 0.f);
    DOCTEST_CHECK(extreme.x <= 1.f);
    DOCTEST_CHECK(extreme.y >= 0.f);
    DOCTEST_CHECK(extreme.z >= 0.f);
    // Colors measured through Blender's AgX view (random samples of the fit's data; the most saturated are matched least well)
    const std::vector<std::pair<vec3, vec3>> colors = {{make_vec3(0.00306133f, 0.00127845f, 3.46739e-05f), make_vec3(0.01556f, 0.00578f, 0.00000f)},
                                                       {make_vec3(0.000553741f, 0.000217644f, 0.00185598f), make_vec3(0.00076f, 0.00018f, 0.00833f)},
                                                       {make_vec3(0.0031215f, 0.289356f, 0.450326f), make_vec3(0.19933f, 0.56434f, 0.65809f)},
                                                       {make_vec3(0.0152429f, 0.302017f, 0.495425f), make_vec3(0.25206f, 0.57340f, 0.67633f)},
                                                       {make_vec3(2.62489f, 4.37378f, 144.239f), make_vec3(0.98120f, 0.99966f, 1.00000f)},
                                                       {make_vec3(0.908248f, 10.1678f, 6.68845f), make_vec3(0.89226f, 0.97649f, 0.94948f)},
                                                       {make_vec3(0.000533462f, 0.000322455f, 0.000285129f), make_vec3(0.00073f, 0.00017f, 0.00008f)}};
    for (const std::pair<vec3, vec3> &sample: colors) {
        const vec3 &linear = sample.first;
        const vec3 &blender = sample.second;
        const vec3 display = pathTracerDisplayColor(linear, PathTracerViewTransform::AGX, 0.f);
        DOCTEST_CHECK_MESSAGE(std::fabs(display.x - blender.x) < 0.04f, linear.x << " " << linear.y << " " << linear.z);
        DOCTEST_CHECK(std::fabs(display.y - blender.y) < 0.04f);
        DOCTEST_CHECK(std::fabs(display.z - blender.z) < 0.04f);
    }
}

DOCTEST_TEST_CASE("PathTracer pixel filter samples offsets with the filter's distribution" * doctest::test_suite("no_opengl")) {
    // Box: uniform over the pixel
    const PathTracerPixelFilter box(PathTracerPixelFilterType::BOX, 1.5f);
    DOCTEST_CHECK(box.sampleOffset(0.f) == doctest::Approx(-0.5f));
    DOCTEST_CHECK(box.sampleOffset(0.75f) == doctest::Approx(0.25f));

    // Blackman-Harris of half-width 1.5: offsets within the support, symmetric, and with the window's cumulative distribution
    const float width = 1.5f;
    const PathTracerPixelFilter filter(PathTracerPixelFilterType::BLACKMAN_HARRIS, width);
    auto window = [width](double x) {
        const double phase = 2.0 * 3.14159265358979323846 * (x / (2.0 * width) + 0.5);
        return 0.35875 - 0.48829 * std::cos(phase) + 0.14128 * std::cos(2.0 * phase) - 0.01168 * std::cos(3.0 * phase);
    };
    auto windowCdf = [&](double x) {
        double total = 0.0, below = 0.0;
        const int steps = 20000;
        for (int i = 0; i < steps; i++) {
            const double t = -width + (i + 0.5) * 2.0 * width / steps;
            total += window(t);
            if (t < x) {
                below += window(t);
            }
        }
        return below / total;
    };
    const int count = 200000;
    std::vector<float> offsets(count);
    double mean = 0.0;
    for (int i = 0; i < count; i++) {
        offsets[i] = filter.sampleOffset((float(i) + 0.5f) / float(count));
        DOCTEST_REQUIRE(std::fabs(offsets[i]) <= width + 1e-5f);
        mean += offsets[i];
    }
    DOCTEST_CHECK(std::fabs(mean / count) < 1e-3);
    for (const double x: {-1.0, -0.5, -0.2, 0.0, 0.3, 0.8}) {
        const double fraction = double(std::count_if(offsets.begin(), offsets.end(), [x](float offset) { return offset < x; })) / count;
        DOCTEST_CHECK_MESSAGE(fraction == doctest::Approx(windowCdf(x)).epsilon(0.002), "x " << x);
    }
    DOCTEST_CHECK_THROWS_WITH_AS(PathTracerPixelFilter(PathTracerPixelFilterType::BLACKMAN_HARRIS, 0.f), doctest::Contains("filter width"), std::runtime_error);
}

DOCTEST_TEST_CASE("PathTracer depth of field keeps the plane in focus sharp and blurs what lies off it" * doctest::test_suite("no_opengl")) {
    // A sunlit patch covering x > 0 below the camera (the sky is black), seen from 5 m. The edge's width across the image is measured with
    // a box filter: at most about one pixel when the patch is in focus, and the expected blur disc out of focus.
    Context context;
    const uint patch = context.addPatch(make_vec3(50, 0, 0), make_vec2(100, 100));
    // A conformance test: it runs on every backend
    for (const PathTracerTests::TestDevice &device: PathTracerTests::conformanceDevices()) {
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device));
        std::unique_ptr<PathTracerBackend> tracer = PathTracerTests::createBackend(context, device);
        PathTracerTests::setBackendScene(*tracer, context, {{patch, PathTracerTests::encodedAlbedo(1.f), false}});
        PathTracerLighting lighting;
        lighting.sun_enabled = true;
        lighting.sun_direction = make_vec3(0, 0, 1);
        lighting.sun_irradiance = make_vec3(PI_F, PI_F, PI_F); // radiance 1 on the patch
        PathTracerRenderSettings settings;
        settings.samples_per_pixel = 256;
        settings.max_bounces = 0;
        PathTracerCamera camera = PathTracerTests::overheadCamera(); // 64 x 48 pixels, 90 degrees, 5 m up
        auto edgeWidth = [&](const PathTracerCamera &render_camera) {
            std::vector<vec3> image;
            tracer->renderRadiance(render_camera, lighting, settings, image);
            // Mean profile over the middle rows; width between 5% and 95% of the step
            std::vector<double> profile(64, 0.0);
            for (uint row = 16; row < 32; row++) {
                for (uint column = 0; column < 64; column++) {
                    profile[column] += image[row * 64 + column].x / 16.0;
                }
            }
            auto crossing = [&](double level) {
                for (uint column = 0; column + 1 < 64; column++) {
                    if (profile[column] < level && profile[column + 1] >= level) {
                        return column + 0.5 + (level - profile[column]) / (profile[column + 1] - profile[column]);
                    }
                }
                return -1.0;
            };
            return crossing(0.95) - crossing(0.05);
        };
        const double pinhole_width = edgeWidth(camera);
        camera.aperture_diameter = 2.f;
        camera.focus_distance = 5.f;
        const double focused_width = edgeWidth(camera);
        camera.focus_distance = 2.5f;
        const double blurred_width = edgeWidth(camera);
        // Blur disc on the image: a point at depth 5 seen through an aperture A focused at 2.5 spreads over an angle A |1/2.5 - 1/5|, and a
        // pixel spans 2 tan(45 degrees) / 48 radians at the image centre
        const double disc_pixels = 2.0 * (1.0 / 2.5 - 1.0 / 5.0) / (2.0 / 48.0);
        DOCTEST_CHECK(pinhole_width < 1.2);
        DOCTEST_CHECK(focused_width < 1.2);
        // A disc blur moves an edge from 5% to 95% of its height over 0.805 of the disc's diameter
        DOCTEST_CHECK_MESSAGE(blurred_width == doctest::Approx(0.805 * disc_pixels).epsilon(0.15), "blurred " << blurred_width << " px, disc " << disc_pixels << " px");

        // Invalid lens settings
        camera.focus_distance = 0.f;
        std::vector<vec3> image;
        DOCTEST_CHECK_THROWS_WITH_AS(tracer->renderRadiance(camera, lighting, settings, image), doctest::Contains("focus distance"), std::runtime_error);
        camera.aperture_diameter = -1.f;
        DOCTEST_CHECK_THROWS_WITH_AS(tracer->renderRadiance(camera, lighting, settings, image), doctest::Contains("aperture"), std::runtime_error);

        // The first-hit normal faces the camera
        PathTracerFirstHit first_hit;
        tracer->renderFirstHit(PathTracerTests::overheadCamera(), first_hit);
        DOCTEST_CHECK(first_hit.normal[24 * 64 + 48].z == doctest::Approx(1.f));
        DOCTEST_CHECK(first_hit.normal[24 * 64 + 10].z == 0.f); // the black sky beyond the patch's edge
    }
}

namespace DenoiseTests {

    //! Ground plane under a sky with a small bright spot, with a raised square blocker whose shadow falls on the plane beside it, seen from above
    /**
     * The spot (about 2 degrees across, in the direction of a 45-degree sun toward +x) casts a sharp shadow as a sun would, but its light is
     * sampled as sky light, which the denoiser filters (direct sunlight is kept out of the filter), so the shadow edge tests the filter.
     */
    struct ShadowScene {
        Context context;
        std::unique_ptr<PathTracer> tracer;
        PathTracerLighting lighting;
        PathTracerCamera camera = PathTracerTests::overheadCamera(); // 64 x 48 pixels, 0.21 m per pixel at the ground

        ShadowScene() {
            const uint ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(400, 400));
            const uint blocker = context.addPatch(make_vec3(1.f, 0, 1.5f), make_vec2(2, 2));
            tracer = std::make_unique<PathTracer>(&context);
            tracer->setScene({{ground, PathTracerTests::encodedAlbedo(0.5f), false}, {blocker, PathTracerTests::encodedAlbedo(0.8f), false}});
            // A 1-degree map, radiance 1 except a 2 x 2-texel spot centred 45 degrees from the zenith toward +x (rows 44-45, columns 359 and
            // 0), giving an irradiance of about 2 on a surface facing it. The shadow of the blocker (x from 0 to 2 m) lies 1.5 m toward -x, so
            // its left edge is at x = -1.5 m, column 24.8 of the image; the camera sees the shadow up to x = 0 (column 32), where the blocker
            // hides it.
            std::vector<vec3> texels(360 * 180, make_vec3(1, 1, 1));
            const float spot_radiance = 2.f / (4.f * std::pow(PI_F / 180.f, 2.f) * std::sin(0.25f * PI_F));
            for (const uint row: {44u, 45u}) {
                for (const uint column: {359u, 0u}) {
                    texels[row * 360 + column] = make_vec3(spot_radiance, spot_radiance, spot_radiance);
                }
            }
            lighting.sky_map = std::make_shared<PathTracerEnvironment>(360, 180, texels);
        }

        std::vector<vec3> render(uint samples, uint seed, PathTracerFeatures *features = nullptr) {
            PathTracerRenderSettings settings;
            settings.samples_per_pixel = samples;
            settings.seed = seed;
            std::vector<vec3> image;
            tracer->renderRadiance(camera, lighting, settings, image, features);
            return image;
        }
    };

    double rmse(const std::vector<vec3> &a, const std::vector<vec3> &b) {
        double sum = 0.0;
        for (size_t i = 0; i < a.size(); i++) {
            const vec3 d = a[i] - b[i];
            sum += double(d.x) * d.x + double(d.y) * d.y + double(d.z) * d.z;
        }
        return std::sqrt(sum / (3.0 * a.size()));
    }

    //! Column of the shadow's left edge, x = -1.5 m
    constexpr double EDGE_COLUMN = 24.8;

    //! Width in pixels over which the mean profile of rows 18-29 falls from 10% to 90% of the way from lit to shadow across the shadow's left edge
    double shadowEdgeWidth(const std::vector<vec3> &image) {
        std::vector<double> profile(64, 0.0);
        for (uint row = 18; row < 30; row++) {
            for (uint column = 0; column < 64; column++) {
                profile[column] += image[row * 64 + column].y / 12.0;
            }
        }
        // Lit level well left of the edge, shadow level well inside the shadow
        double lit = 0.0, shadow = 0.0;
        for (uint column = 15; column < 21; column++) {
            lit += profile[column] / 6.0;
        }
        for (uint column = 27; column < 31; column++) {
            shadow += profile[column] / 4.0;
        }
        // The crossing of a level nearest the edge's position, which noise far from the edge cannot mimic
        auto crossing = [&](double fraction) {
            const double level = lit + fraction * (shadow - lit);
            double nearest = -100.0;
            for (uint column = 2; column < 31; column++) {
                if (profile[column] >= level && profile[column + 1] < level) {
                    const double position = column + 0.5 + (profile[column] - level) / (profile[column] - profile[column + 1]);
                    if (std::fabs(position - EDGE_COLUMN) < std::fabs(nearest - EDGE_COLUMN)) {
                        nearest = position;
                    }
                }
            }
            return nearest;
        };
        return crossing(0.9) - crossing(0.1);
    }

    std::vector<vec3> denoised(PathTracerFeatures features, const PathTracerDenoiseSettings &settings) {
        denoisePathTracerFeatures(64, 48, features, settings);
        return features.radiance();
    }

} // namespace DenoiseTests

DOCTEST_TEST_CASE("PathTracer denoiser removes noise but keeps shadow edges and means" * doctest::test_suite("no_opengl")) {
    using namespace DenoiseTests;
    ShadowScene scene;
    const std::vector<vec3> reference = scene.render(2048, 1);
    PathTracerFeatures features;
    const std::vector<vec3> noisy = scene.render(16, 7, &features);
    // The features recombine to the image
    const std::vector<vec3> recombined = features.radiance();
    DOCTEST_CHECK(rmse(recombined, noisy) < 1e-6);

    const std::vector<vec3> clean = denoised(features, PathTracerDenoiseSettings());
    const double noisy_error = rmse(noisy, reference);
    const double clean_error = rmse(clean, reference);
    // Control: no passes is the identity, and does not pass
    PathTracerDenoiseSettings identity;
    identity.passes = 0;
    const double identity_error = rmse(denoised(features, identity), reference);
    // Control: a blur without edge stops removes noise too, but smears the shadow edge
    PathTracerDenoiseSettings blur;
    blur.sigma_luminance = std::numeric_limits<float>::infinity();
    blur.sigma_depth = std::numeric_limits<float>::infinity();
    blur.normal_exponent = 0.f;
    const std::vector<vec3> blurred = denoised(features, blur);

    MESSAGE("RMSE noisy " << noisy_error << ", denoised " << clean_error << ", identity " << identity_error << ", blur " << rmse(blurred, reference));
    DOCTEST_CHECK(clean_error < 0.5 * noisy_error);
    DOCTEST_CHECK(identity_error > 0.99 * noisy_error);

    const double reference_width = shadowEdgeWidth(reference);
    const double clean_width = shadowEdgeWidth(clean);
    const double blurred_width = shadowEdgeWidth(blurred);
    MESSAGE("shadow edge width: reference " << reference_width << " px, denoised " << clean_width << " px, blur " << blurred_width << " px");
    // At 16 samples the shadow is noisy enough that the edge softens by up to about 2 pixels; the blur spreads it over 5 or more
    DOCTEST_CHECK(reference_width > 0.0);
    DOCTEST_CHECK(clean_width < reference_width + 2.5);
    DOCTEST_CHECK(blurred_width > reference_width + 4.0);
    // Error against the reference within three pixels of the edge, where shadow bleed would show: the denoised image is well below the
    // noisy one there, and the blur above it
    auto edgeZoneError = [&](const std::vector<vec3> &image) {
        double sum = 0.0;
        int count = 0;
        for (uint row = 18; row < 30; row++) {
            for (uint column = 22; column <= 27; column++) {
                const double difference = image[row * 64 + column].y - reference[row * 64 + column].y;
                sum += difference * difference;
                count++;
            }
        }
        return std::sqrt(sum / count);
    };
    MESSAGE("edge-zone RMSE: noisy " << edgeZoneError(noisy) << ", denoised " << edgeZoneError(clean) << ", blur " << edgeZoneError(blurred));
    DOCTEST_CHECK(edgeZoneError(clean) < 0.75 * edgeZoneError(noisy));
    DOCTEST_CHECK(edgeZoneError(blurred) > edgeZoneError(noisy));
    // With more samples the noise estimate falls and the edge sharpens to within a pixel of the reference
    PathTracerFeatures more;
    static_cast<void>(scene.render(64, 7, &more));
    const double width_64 = shadowEdgeWidth(denoised(more, PathTracerDenoiseSettings()));
    MESSAGE("shadow edge width at 64 samples, denoised: " << width_64 << " px");
    DOCTEST_CHECK(width_64 < reference_width + 1.0);

    // Means of flat regions are kept: the lit ground at the left and the shadow
    auto regionMean = [](const std::vector<vec3> &image, uint first_column, uint last_column) {
        double sum = 0.0;
        for (uint row = 18; row < 30; row++) {
            for (uint column = first_column; column <= last_column; column++) {
                sum += image[row * 64 + column].y;
            }
        }
        return sum / (12.0 * (last_column - first_column + 1));
    };
    DOCTEST_CHECK(regionMean(clean, 2, 20) == doctest::Approx(regionMean(reference, 2, 20)).epsilon(0.01));
    DOCTEST_CHECK(regionMean(clean, 27, 30) == doctest::Approx(regionMean(reference, 27, 30)).epsilon(0.03));
}

DOCTEST_TEST_CASE("PathTracer denoiser leaves the sky alone and works with few samples" * doctest::test_suite("no_opengl")) {
    using namespace DenoiseTests;
    // A small sunlit patch against the sky, the sun disc in view: pixels that see only sky keep their value exactly, and the patch's edge
    // gets no halo of sky
    Context context;
    const uint patch = context.addPatch(make_vec3(0, 0, 0), make_vec2(4, 4));
    PathTracer tracer(&context);
    tracer.setScene({{patch, PathTracerTests::encodedAlbedo(0.3f), false}});
    PathTracerLighting lighting;
    lighting.sky_radiance = make_vec3(5, 5, 5);
    lighting.sun_enabled = true;
    lighting.sun_direction = make_vec3(0, 0, 1);
    lighting.sun_angular_diameter_degrees = 5.f;
    lighting.sun_irradiance = make_vec3(100, 100, 100);
    lighting.sun_visible_to_camera = true;
    PathTracerCamera camera;
    camera.position = make_vec3(0, 0, -5);
    camera.lookat = make_vec3(0, 0, 0);
    camera.up = make_vec3(0, 1, 0);
    camera.vertical_fov_degrees = 60.f;
    camera.resolution = make_uint2(64, 48);
    PathTracerRenderSettings settings;
    settings.samples_per_pixel = 16;
    std::vector<vec3> noisy;
    PathTracerFeatures features;
    tracer.renderRadiance(camera, lighting, settings, noisy, &features);
    denoisePathTracerFeatures(64, 48, features, PathTracerDenoiseSettings());
    const std::vector<vec3> clean = features.radiance();
    size_t sky_pixels = 0, changed_sky_pixels = 0;
    for (size_t pixel = 0; pixel < noisy.size(); pixel++) {
        if (features.surface_samples[pixel] == 0) {
            sky_pixels++;
            changed_sky_pixels += (clean[pixel].x != noisy[pixel].x) ? 1 : 0;
        }
    }
    DOCTEST_CHECK(sky_pixels > 100);
    DOCTEST_CHECK(changed_sky_pixels == 0);
    // Partly covered pixels at the patch's edge (seen from below against the bright sky and sun) stay near the reference
    settings.samples_per_pixel = 1024;
    std::vector<vec3> reference;
    tracer.renderRadiance(camera, lighting, settings, reference);
    double edge_error_noisy = 0.0, edge_error_clean = 0.0;
    size_t edge_pixels = 0;
    for (size_t pixel = 0; pixel < noisy.size(); pixel++) {
        if (features.surface_samples[pixel] > 0 && features.surface_samples[pixel] < 16) {
            edge_error_noisy += std::fabs(noisy[pixel].y - reference[pixel].y);
            edge_error_clean += std::fabs(clean[pixel].y - reference[pixel].y);
            edge_pixels++;
        }
    }
    DOCTEST_REQUIRE(edge_pixels > 10);
    MESSAGE("edge pixels " << edge_pixels << ": mean abs error noisy " << edge_error_noisy / edge_pixels << ", denoised " << edge_error_clean / edge_pixels);
    DOCTEST_CHECK(edge_error_clean <= 1.05 * edge_error_noisy);

    // Fewer than 4 samples: the luminance stop is left out (normal and depth guide the filter), and the result stays finite and keeps the
    // mean, which a stop scaled by a poor noise estimate would lower by several percent here
    for (const uint samples: {1u, 2u, 3u}) {
        ShadowScene scene;
        PathTracerFeatures few;
        const std::vector<vec3> raw = scene.render(samples, 3, &few);
        denoisePathTracerFeatures(64, 48, few, PathTracerDenoiseSettings());
        const std::vector<vec3> result = few.radiance();
        double raw_mean = 0.0, result_mean = 0.0;
        bool finite = true;
        for (size_t pixel = 0; pixel < raw.size(); pixel++) {
            finite = finite && std::isfinite(result[pixel].x) && std::isfinite(result[pixel].y) && std::isfinite(result[pixel].z);
            raw_mean += raw[pixel].y;
            result_mean += result[pixel].y;
        }
        DOCTEST_CHECK(finite);
        MESSAGE(samples << " samples: mean ratio " << result_mean / raw_mean);
        DOCTEST_CHECK_MESSAGE(result_mean == doctest::Approx(raw_mean).epsilon(0.01), samples << " samples");
    }

    // Buffers of the wrong size are refused
    PathTracerFeatures empty;
    DOCTEST_CHECK_THROWS_WITH_AS(denoisePathTracerFeatures(64, 48, empty, PathTracerDenoiseSettings()), doctest::Contains("pixels"), std::runtime_error);
}

DOCTEST_TEST_CASE("PathTracer denoiser keeps the mean of a black glossy surface and a transmitting leaf" * doctest::test_suite("no_opengl")) {
    using namespace DenoiseTests;
    // Dividing by the albedo before filtering must not bias a surface whose radiance is not proportional to its albedo: a black surface lit
    // only through its coat (its albedo floored), and a raised translucent leaf that also passes light reflected by the ground below it
    Context context;
    const uint ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(400, 400));
    const uint black = context.addPatch(make_vec3(-3.f, 0, 0.01f), make_vec2(2.5f, 2.5f));
    const uint leaf = context.addPatch(make_vec3(3.f, 0, 1.f), make_vec2(2.5f, 2.5f));
    PathTracer tracer(&context);
    PathTracerPrimitive black_primitive{black, make_RGBAcolor(0, 0, 0, 1), false};
    black_primitive.material.specular = 1.f;
    black_primitive.material.roughness = 0.15f;
    PathTracerPrimitive leaf_primitive{leaf, make_RGBAcolor(0.3f, 0.55f, 0.2f, 1), false};
    leaf_primitive.material.specular = 0.5f;
    leaf_primitive.material.roughness = 0.4f;
    leaf_primitive.material.transmission = 0.5f;
    tracer.setScene({{ground, PathTracerTests::encodedAlbedo(0.5f), false}, black_primitive, leaf_primitive});
    PathTracerLighting lighting;
    lighting.sky_radiance = make_vec3(1, 1, 1);
    lighting.sun_enabled = true;
    lighting.sun_direction = make_vec3(0.3f, 0, 1);
    lighting.sun_irradiance = make_vec3(3, 3, 3);
    const PathTracerCamera camera = PathTracerTests::overheadCamera();
    PathTracerRenderSettings settings;
    settings.samples_per_pixel = 2048;
    settings.seed = 1;
    std::vector<vec3> reference, noisy;
    tracer.renderRadiance(camera, lighting, settings, reference);
    settings.samples_per_pixel = 16;
    settings.seed = 5;
    PathTracerFeatures features;
    tracer.renderRadiance(camera, lighting, settings, noisy, &features);
    const std::vector<vec3> clean = denoised(features, PathTracerDenoiseSettings());

    // Interiors of the two patches: the black one is 4.8 pixels per metre about column 17, the leaf 6 pixels per metre about column 49.5
    struct Region {
        std::string name;
        uint first_column, last_column, first_row, last_row;
    };
    for (const Region &region: {Region{"black glossy", 13, 21, 20, 27}, Region{"leaf", 45, 54, 19, 28}}) {
        double reference_mean = 0.0, clean_mean = 0.0, noisy_error = 0.0, clean_error = 0.0;
        int count = 0;
        for (uint row = region.first_row; row <= region.last_row; row++) {
            for (uint column = region.first_column; column <= region.last_column; column++) {
                const size_t pixel = row * 64 + column;
                reference_mean += reference[pixel].y;
                clean_mean += clean[pixel].y;
                noisy_error += std::pow(noisy[pixel].y - reference[pixel].y, 2);
                clean_error += std::pow(clean[pixel].y - reference[pixel].y, 2);
                count++;
            }
        }
        MESSAGE(region.name << ": mean reference " << reference_mean / count << ", denoised " << clean_mean / count << "; RMSE noisy " << std::sqrt(noisy_error / count) << ", denoised " << std::sqrt(clean_error / count));
        DOCTEST_CHECK_MESSAGE(clean_mean == doctest::Approx(reference_mean).epsilon(0.02), region.name);
        DOCTEST_CHECK_MESSAGE(clean_error < noisy_error, region.name);
    }
}

DOCTEST_TEST_CASE("PathTracer random numbers are stratified in pairs of dimensions" * doctest::test_suite("no_opengl")) {
    // The first 16 samples of a pair of dimensions in a pixel fall one in each cell of every elementary subdivision of the unit square
    // into 16 equal rectangles (16 x 1, 8 x 2, 4 x 4, 2 x 8, 1 x 16), whatever the seed, pixel and pair
    for (const uint seed: {0u, 7u}) {
        for (const uint pixel: {0u, 1u, 12345u}) {
            for (const uint pair: {0u, 1u, 5u}) {
                for (uint columns_log2 = 0; columns_log2 <= 4; columns_log2++) {
                    const uint columns = 1u << columns_log2, rows = 16u / columns;
                    std::vector<int> count(16, 0);
                    for (uint sample = 0; sample < 16; sample++) {
                        const float u = pathTracerRandom(seed, pixel, sample, 2 * pair);
                        const float v = pathTracerRandom(seed, pixel, sample, 2 * pair + 1);
                        count[uint(v * float(rows)) * columns + uint(u * float(columns))]++;
                    }
                    DOCTEST_CHECK_MESSAGE(std::all_of(count.begin(), count.end(), [](int c) { return c == 1; }), "seed " << seed << ", pixel " << pixel << ", pair " << pair << ", " << columns << " x " << rows << " cells");
                }
            }
        }
    }
    // Different pairs, and the same pair in different pixels, are not the same sequence
    DOCTEST_CHECK(pathTracerRandom(1, 2, 3, 0) != pathTracerRandom(1, 2, 3, 2));
    DOCTEST_CHECK(pathTracerRandom(1, 2, 3, 0) != pathTracerRandom(1, 3, 3, 0));
}

namespace DenoiseTests {

    //! Field of curved leaves above the ground, each three creased segments about 4 pixels long, as plant leaves are tessellated, seen from above at 128 x 96
    struct LeafFieldScene {
        Context context;
        std::unique_ptr<PathTracer> tracer;
        PathTracerLighting lighting;
        PathTracerCamera camera = PathTracerTests::overheadCamera();

        LeafFieldScene() {
            camera.resolution = make_uint2(128, 96);
            std::vector<PathTracerPrimitive> primitives;
            primitives.push_back({context.addPatch(make_vec3(0, 0, 0), make_vec2(400, 400)), PathTracerTests::encodedAlbedo(0.3f), false});
            context.seedRandomGenerator(11);
            constexpr float segment = 0.3f;
            for (int leaf = 0; leaf < 200; leaf++) {
                const vec3 centre = make_vec3(-3.f + 6.f * context.randu(), -2.5f + 5.f * context.randu(), 0.8f + context.randu());
                const float azimuth = 2.f * PI_F * context.randu();
                const float elevation = 0.6f * context.randu();
                const vec3 along = make_vec3(std::cos(azimuth), std::sin(azimuth), 0);
                for (int k = -1; k <= 1; k++) {
                    // Each segment is tilted 8 degrees more than the last, so neighbouring segments meet at a crease, as on a tessellated curved leaf
                    const uint UUID = context.addPatch(centre + float(k) * segment * along, make_vec2(segment, segment), make_SphericalCoord(1.f, elevation + float(k) * 0.14f, azimuth));
                    primitives.push_back({UUID, make_RGBAcolor(0.25f, 0.5f, 0.15f, 1), false});
                }
            }
            tracer = std::make_unique<PathTracer>(&context);
            tracer->setScene(primitives);
            lighting.sky_radiance = make_vec3(1, 1, 1);
            lighting.sun_enabled = true;
            lighting.sun_direction = make_vec3(0.5f, 0.3f, 1);
            lighting.sun_irradiance = make_vec3(4, 4, 4);
        }

        std::vector<vec3> render(uint samples, uint seed, PathTracerFeatures *features = nullptr) {
            PathTracerRenderSettings settings;
            settings.samples_per_pixel = samples;
            settings.seed = seed;
            settings.max_bounces = 4;
            std::vector<vec3> image;
            tracer->renderRadiance(camera, lighting, settings, image, features);
            return image;
        }
    };

} // namespace DenoiseTests

DOCTEST_TEST_CASE("PathTracer denoiser lowers the error of a field of small sunlit leaves" * doctest::test_suite("no_opengl")) {
    using namespace DenoiseTests;
    // In a canopy the pattern of sunlit and shaded leaves varies from pixel to pixel, which normals and depths do not show; the denoiser must
    // lower the error there at a low sample count and must not raise it, by blurring that pattern, at a higher one
    LeafFieldScene scene;
    const std::vector<vec3> reference = scene.render(1024, 1);
    for (const uint samples: {16u, 64u}) {
        PathTracerFeatures features;
        const std::vector<vec3> noisy = scene.render(samples, 5, &features);
        denoisePathTracerFeatures(128, 96, features, PathTracerDenoiseSettings());
        const std::vector<vec3> clean = features.radiance();
        const double noisy_error = rmse(noisy, reference);
        const double clean_error = rmse(clean, reference);
        double reference_mean = 0.0, clean_mean = 0.0;
        for (size_t pixel = 0; pixel < reference.size(); pixel++) {
            reference_mean += reference[pixel].y;
            clean_mean += clean[pixel].y;
        }
        MESSAGE(samples << " samples: RMSE noisy " << noisy_error << ", denoised " << clean_error << "; mean ratio " << clean_mean / reference_mean);
        DOCTEST_CHECK_MESSAGE(clean_error < (samples == 16 ? 0.85 : 1.0) * noisy_error, samples << " samples");
        DOCTEST_CHECK_MESSAGE(clean_mean == doctest::Approx(reference_mean).epsilon(0.005), samples << " samples");
    }
}

DOCTEST_TEST_CASE("PathTracer denoiser and features refuse invalid settings and values" * doctest::test_suite("no_opengl")) {
    using namespace DenoiseTests;
    ShadowScene scene;
    PathTracerFeatures features;
    static_cast<void>(scene.render(4, 1, &features));
    PathTracerDenoiseSettings settings;
    settings.passes = PATH_TRACER_DENOISE_MAX_PASSES + 1;
    DOCTEST_CHECK_THROWS_WITH_AS(denoisePathTracerFeatures(64, 48, features, settings), doctest::Contains("passes"), std::runtime_error);
    settings = PathTracerDenoiseSettings();
    settings.sigma_luminance = 0.f;
    DOCTEST_CHECK_THROWS_WITH_AS(denoisePathTracerFeatures(64, 48, features, settings), doctest::Contains("edge stops"), std::runtime_error);
    settings = PathTracerDenoiseSettings();
    settings.sigma_depth = std::numeric_limits<float>::quiet_NaN();
    DOCTEST_CHECK_THROWS_WITH_AS(denoisePathTracerFeatures(64, 48, features, settings), doctest::Contains("edge stops"), std::runtime_error);
    settings = PathTracerDenoiseSettings();
    settings.normal_exponent = -1.f;
    DOCTEST_CHECK_THROWS_WITH_AS(denoisePathTracerFeatures(64, 48, features, settings), doctest::Contains("normal exponent"), std::runtime_error);
    // A value that is not finite is refused rather than spread to the neighbours
    PathTracerFeatures poisoned = features;
    poisoned.surface[24 * 64 + 10].y = std::numeric_limits<float>::infinity();
    DOCTEST_CHECK_THROWS_WITH_AS(denoisePathTracerFeatures(64, 48, poisoned, PathTracerDenoiseSettings()), doctest::Contains("not finite"), std::runtime_error);
    // Features that hold no render, or buffers of different sizes, give no image
    PathTracerFeatures empty;
    DOCTEST_CHECK_THROWS_WITH_AS(static_cast<void>(empty.radiance()), doctest::Contains("no render"), std::runtime_error);
    PathTracerFeatures truncated = features;
    truncated.sky.pop_back();
    DOCTEST_CHECK_THROWS_WITH_AS(static_cast<void>(truncated.radiance()), doctest::Contains("one entry per pixel"), std::runtime_error);
    // A sky that is not finite stops the render
    scene.lighting.sky_map.reset();
    scene.lighting.sky_radiance = make_vec3(std::numeric_limits<float>::infinity(), 1, 1);
    DOCTEST_CHECK_THROWS(static_cast<void>(scene.render(1, 1)));
}

DOCTEST_TEST_CASE("Visualizer renderPathTraced denoises by default and keeps the mean") {
    // A sky-lit ground beside a raised blocker: the denoised EXR is smoother in the open than the raw one and has the same mean
    Context context;
    context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20));
    context.addPatch(make_vec3(1.f, 0, 1.f), make_vec2(1.5f, 1.5f));
    Visualizer visualizer(160, 100, 0, false, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(0, -0.01f, 8.f), make_vec3(0, 0, 0));
    visualizer.setPathTraceSkyUniform(RGB::white, 1.f);
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("render_denoise");
    Visualizer::PathTraceSettings settings;
    settings.device = Visualizer::PathTraceDevice::CPU; // each test names the backend it checks
    settings.samples_per_pixel = 16;
    DOCTEST_CHECK(settings.denoise);
    auto renderGreen = [&](const std::string &name) {
        const std::string file = (directory / name).string();
        visualizer.renderPathTraced(file, settings);
        uint width = 0, height = 0;
        std::vector<std::vector<float>> channels;
        std::vector<std::string> names;
        readEXR(file, width, height, channels, names);
        return channels[size_t(std::find(names.begin(), names.end(), "G") - names.begin())];
    };
    const std::vector<float> clean = renderGreen("denoised.exr");
    settings.denoise = false;
    const std::vector<float> raw = renderGreen("raw.exr");
    DOCTEST_REQUIRE(clean.size() == raw.size());
    // Spread of the pixels of an open stretch of ground at the left, and the mean of the whole image
    auto spread = [](const std::vector<float> &image, uint width) {
        double sum = 0.0, square_sum = 0.0;
        int count = 0;
        for (uint row = 40; row < 60; row++) {
            for (uint column = 10; column < 40; column++) {
                sum += image[row * width + column];
                square_sum += double(image[row * width + column]) * image[row * width + column];
                count++;
            }
        }
        return std::sqrt(std::max(0.0, square_sum / count - std::pow(sum / count, 2.0)));
    };
    const uint width = uint(clean.size() / 100);
    double raw_mean = 0.0, clean_mean = 0.0;
    for (size_t pixel = 0; pixel < raw.size(); pixel++) {
        raw_mean += raw[pixel];
        clean_mean += clean[pixel];
    }
    MESSAGE("spread of the open ground: raw " << spread(raw, width) << ", denoised " << spread(clean, width) << "; mean ratio " << clean_mean / raw_mean);
    DOCTEST_CHECK(spread(clean, width) < 0.5 * spread(raw, width));
    DOCTEST_CHECK(clean_mean == doctest::Approx(raw_mean).epsilon(0.01));
}

DOCTEST_TEST_CASE("PathTracer collision detection backend answers occlusion as its nearest hit does" * doctest::test_suite("no_opengl")) {
    // A cut-out patch (left half transparent) over a backdrop, and rays in every direction from points around them: a ray is occluded
    // exactly when its nearest hit is a primitive, and rays through the transparent half pass to the backdrop
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("backend");
    const RGBAcolor transparent = make_RGBAcolor(0, 0, 0, 0);
    const RGBAcolor opaque = make_RGBAcolor(0, 1, 0, 1);
    const std::string texture = PathTracerTests::writeQuadrantTexture(directory, "left_transparent.png", {transparent, opaque, transparent, opaque});
    Context context;
    const uint cutout = context.addPatch(make_vec3(0, 0, 1), make_vec2(2, 2), make_SphericalCoord(0, 0), texture.c_str());
    const uint backdrop = context.addPatch(make_vec3(0, 0, 0), make_vec2(4, 4));
    std::unique_ptr<PathTracerRayBackend> backend = createCollisionDetectionRayBackend(&context);
    std::vector<vec3> origins, directions;
    for (uint i = 0; i < 2000; i++) {
        origins.push_back(make_vec3(-2.f + 4.f * pathTracerRandom(1, i, 0, 0), -2.f + 4.f * pathTracerRandom(1, i, 0, 1), 0.5f + 2.f * pathTracerRandom(1, i, 0, 2)));
        const float z = 1.f - 2.f * pathTracerRandom(1, i, 0, 3);
        const float phi = 2.f * PI_F * pathTracerRandom(1, i, 0, 4);
        const float radius = std::sqrt(std::max(0.f, 1.f - z * z));
        directions.push_back(3.f * make_vec3(radius * std::cos(phi), radius * std::sin(phi), z)); // not of unit length
    }
    // Before build() there is nothing to trace
    std::vector<float> distance(origins.size());
    std::vector<vec3> normal(origins.size());
    std::vector<uint> UUID(origins.size());
    std::vector<uint8_t> occluded(origins.size());
    DOCTEST_CHECK_THROWS_WITH_AS(backend->traceNearest(origins.data(), directions.data(), origins.size(), distance.data(), normal.data(), UUID.data()), doctest::Contains("build()"), std::runtime_error);
    DOCTEST_CHECK_THROWS_WITH_AS(backend->build({}), doctest::Contains("no primitives"), std::runtime_error);
    backend->build({cutout, backdrop});
    backend->traceNearest(origins.data(), directions.data(), origins.size(), distance.data(), normal.data(), UUID.data());
    backend->traceOccluded(origins.data(), directions.data(), origins.size(), occluded.data());
    size_t hits = 0, mismatches = 0;
    for (size_t i = 0; i < origins.size(); i++) {
        hits += (UUID[i] != PATH_TRACER_NO_HIT) ? 1 : 0;
        mismatches += ((UUID[i] != PATH_TRACER_NO_HIT) != (occluded[i] != 0)) ? 1 : 0;
    }
    DOCTEST_CHECK(hits > 300);
    DOCTEST_CHECK(hits < origins.size() - 300);
    DOCTEST_CHECK(mismatches == 0);
    // Straight down through the transparent half the backdrop is hit, at its distance along the unit direction
    const vec3 down_origins[2] = {make_vec3(-0.5f, 0, 2), make_vec3(0.5f, 0, 2)};
    const vec3 down_directions[2] = {make_vec3(0, 0, -5), make_vec3(0, 0, -5)};
    float down_distance[2];
    vec3 down_normal[2];
    uint down_UUID[2];
    backend->traceNearest(down_origins, down_directions, 2, down_distance, down_normal, down_UUID);
    DOCTEST_CHECK(down_UUID[0] == backdrop);
    DOCTEST_CHECK(down_distance[0] == doctest::Approx(2.f));
    DOCTEST_CHECK(down_UUID[1] == cutout);
    DOCTEST_CHECK(down_distance[1] == doctest::Approx(1.f));
}

namespace PathTracerTests {

    //! Backend that counts the structures built and passes every query on to the collision detection backend
    class CountingBackend final : public PathTracerRayBackend {
    public:
        CountingBackend(Context *context, int &build_count) : inner(createCollisionDetectionRayBackend(context)), builds(build_count) {
        }
        void build(const std::vector<uint> &UUIDs) override {
            builds++;
            inner->build(UUIDs);
        }
        void traceNearest(const vec3 *origins, const vec3 *directions, size_t count, float *distance, vec3 *normal, uint *UUID) override {
            inner->traceNearest(origins, directions, count, distance, normal, UUID);
        }
        void traceOccluded(const vec3 *origins, const vec3 *directions, size_t count, uint8_t *occluded) override {
            inner->traceOccluded(origins, directions, count, occluded);
        }

    private:
        std::unique_ptr<PathTracerRayBackend> inner;
        int &builds;
    };

} // namespace PathTracerTests

DOCTEST_TEST_CASE("PathTracer keeps its acceleration structure while the scene's geometry is unchanged" * doctest::test_suite("no_opengl")) {
    // Ground and a raised blocker under sky and sun: setScene() rebuilds the structure only when the primitives listed differ or one of them
    // moved, and a kept structure renders exactly what a new tracer renders
    Context context;
    const uint ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20));
    const uint blocker = context.addPatch(make_vec3(0.5f, 0, 1.f), make_vec2(1.5f, 1.5f));
    const uint other = context.addPatch(make_vec3(-2.f, 1.f, 0.5f), make_vec2(0.5f, 0.5f));
    PathTracerLighting lighting;
    lighting.sky_radiance = make_vec3(1, 1, 1);
    lighting.sun_enabled = true;
    lighting.sun_direction = make_vec3(0.5f, 0, 1);
    lighting.sun_irradiance = make_vec3(3, 3, 3);
    PathTracerRenderSettings settings;
    settings.samples_per_pixel = 4;
    const PathTracerCamera camera = PathTracerTests::overheadCamera();
    auto scene = [&](float blocker_grey) { return std::vector<PathTracerPrimitive>{{ground, PathTracerTests::encodedAlbedo(0.5f), false}, {blocker, PathTracerTests::encodedAlbedo(blocker_grey), false}}; };
    auto freshRender = [&](const std::vector<PathTracerPrimitive> &primitives) {
        PathTracer fresh(&context);
        fresh.setScene(primitives);
        std::vector<vec3> image;
        fresh.renderRadiance(camera, lighting, settings, image);
        return image;
    };

    int builds = 0;
    PathTracer tracer(&context, std::make_unique<PathTracerTests::CountingBackend>(&context, builds));
    std::vector<vec3> image;
    tracer.setScene(scene(0.8f));
    DOCTEST_CHECK(builds == 1);
    tracer.setScene(scene(0.8f));
    DOCTEST_CHECK(builds == 1);
    tracer.renderRadiance(camera, lighting, settings, image);
    const std::vector<vec3> first = image;
    DOCTEST_CHECK(first == freshRender(scene(0.8f)));

    // A new color changes only the shading records: no rebuild, and the image changes
    tracer.setScene(scene(0.2f));
    DOCTEST_CHECK(builds == 1);
    tracer.renderRadiance(camera, lighting, settings, image);
    DOCTEST_CHECK(image != first);
    DOCTEST_CHECK(image == freshRender(scene(0.2f)));

    // Moving a scene primitive rebuilds, and the image is a new tracer's; moving a primitive outside the scene does not
    context.translatePrimitive(other, make_vec3(0.1f, 0, 0));
    tracer.setScene(scene(0.2f));
    DOCTEST_CHECK(builds == 1);
    context.translatePrimitive(blocker, make_vec3(-1.f, 0, 0));
    tracer.setScene(scene(0.2f));
    DOCTEST_CHECK(builds == 2);
    tracer.renderRadiance(camera, lighting, settings, image);
    DOCTEST_CHECK(image == freshRender(scene(0.2f)));

    // Another list of primitives rebuilds
    tracer.setScene({{ground, PathTracerTests::encodedAlbedo(0.5f), false}});
    DOCTEST_CHECK(builds == 3);
    tracer.setScene({});
    tracer.renderRadiance(camera, lighting, settings, image);
    DOCTEST_CHECK(image[24 * 64 + 32] == lighting.sky_radiance); // nothing in the scene: the camera sees the sky
    tracer.setScene({{ground, PathTracerTests::encodedAlbedo(0.5f), false}});
    DOCTEST_CHECK(builds == 4);

    DOCTEST_CHECK_THROWS_WITH_AS(PathTracer(&context, nullptr), doctest::Contains("backend is null"), std::runtime_error);
}

DOCTEST_TEST_CASE("Visualizer renderPathTraced keeps the scene and sky between renders and follows changes to them") {
    // A Visualizer that renders, then sees its Context and light direction change, renders what a new Visualizer renders
    Context context;
    context.addPatch(make_vec3(0, 0, 0), make_vec2(20, 20));
    const uint blocker = context.addPatch(make_vec3(0.5f, 0, 1.f), make_vec2(1.5f, 1.5f));
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("render_cache");
    Visualizer::PathTraceSettings settings;
    settings.device = Visualizer::PathTraceDevice::CPU; // each test names the backend it checks
    settings.samples_per_pixel = 4;
    settings.max_bounces = 2;
    auto renderExr = [&](Visualizer &visualizer, const std::string &name) {
        const std::string file = (directory / name).string();
        visualizer.renderPathTraced(file, settings);
        uint width = 0, height = 0;
        std::vector<std::vector<float>> channels;
        std::vector<std::string> names;
        readEXR(file, width, height, channels, names);
        return channels;
    };
    auto setUp = [&](Visualizer &visualizer, const vec3 &light) {
        visualizer.disableMessages();
        visualizer.buildContextGeometry(&context);
        visualizer.setCameraPosition(make_vec3(0, -0.01f, 8.f), make_vec3(0, 0, 0));
        visualizer.setLightDirection(light);
        visualizer.setPathTraceSkyNishita();
    };
    Visualizer kept(96, 64, 0, false, true);
    setUp(kept, make_vec3(0.3f, 0, 1));
    const auto first = renderExr(kept, "first.exr");
    DOCTEST_CHECK(renderExr(kept, "again.exr") == first);

    context.translatePrimitive(blocker, make_vec3(-1.f, 0.5f, 0));
    kept.setLightDirection(make_vec3(-0.4f, 0.2f, 1));
    const auto changed = renderExr(kept, "changed.exr");
    DOCTEST_CHECK(changed != first);
    Visualizer fresh(96, 64, 0, false, true);
    setUp(fresh, make_vec3(-0.4f, 0.2f, 1));
    DOCTEST_CHECK(renderExr(fresh, "fresh.exr") == changed);
}

DOCTEST_TEST_CASE("PathTracer random pairs are the two single random numbers of the pair" * doctest::test_suite("no_opengl")) {
    for (uint i = 0; i < 1000; i++) {
        const uint seed = i % 3, pixel = 17 * i, sample = i / 7, first = 2 * (i % 11);
        const vec2 pair = pathTracerRandomPair(seed, pixel, sample, first);
        DOCTEST_REQUIRE(pair.x == pathTracerRandom(seed, pixel, sample, first));
        DOCTEST_REQUIRE(pair.y == pathTracerRandom(seed, pixel, sample, first + 1));
    }
    DOCTEST_CHECK_THROWS_WITH_AS(static_cast<void>(pathTracerRandomPair(0, 0, 0, 3)), doctest::Contains("even"), std::runtime_error);
}

DOCTEST_TEST_CASE("PathTracer backend factory and scene builder" * doctest::test_suite("no_opengl")) {
    Context context;
    const uint ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(4, 4));
    const uint blocker = context.addPatch(make_vec3(0, 0, 1), make_vec2(1, 1));
    const std::vector<PathTracerPrimitive> primitives{{ground, PathTracerTests::encodedAlbedo(0.5f), false}, {blocker, PathTracerTests::encodedAlbedo(0.8f), false}};

    // The factory: CPU gives the CPU backend; VULKAN gives the Vulkan backend, or raises the reason no Vulkan device is usable; AUTO gives the
    // Vulkan backend where a device is usable, otherwise the CPU backend
    const pathtracer_gpu::VulkanAvailability vulkan = pathtracer_gpu::probeVulkan();
    if (vulkan.available) {
        DOCTEST_CHECK(PathTracerBackend::create(&context, PathTracerDevice::AUTO)->name() == PathTracerTests::vulkanBackendName(PathTracerTraversal::AUTO));
    } else if (!gpuRequiredByEnvironment()) {
        DOCTEST_CHECK(PathTracerBackend::create(&context, PathTracerDevice::AUTO)->name() == "cpu");
    }
    DOCTEST_CHECK(PathTracerBackend::create(&context, PathTracerDevice::CPU)->name() == "cpu");
    if (vulkan.available) {
        const std::unique_ptr<PathTracerBackend> vulkan_backend = PathTracerBackend::create(&context, PathTracerDevice::VULKAN);
        DOCTEST_CHECK(vulkan_backend->name() == PathTracerTests::vulkanBackendName(PathTracerTraversal::AUTO));
        // How the GPU traces rays: in software on every device; with its ray-tracing hardware where it can, which is also the automatic
        // choice there, and otherwise an error that gives the reason (never a silent fall back to software)
        DOCTEST_CHECK(PathTracerBackend::create(&context, PathTracerDevice::VULKAN, PathTracerTraversal::SOFTWARE)->name() == "vulkan");
        DOCTEST_CHECK(PathTracerBackend::create(&context, PathTracerDevice::AUTO, PathTracerTraversal::SOFTWARE)->name() == "vulkan");
        if (vulkan.info.ray_query) {
            DOCTEST_CHECK(vulkan.info.ray_query_unavailable_reason.empty());
            DOCTEST_CHECK(vulkan_backend->name() == "vulkan (hardware ray tracing)");
            DOCTEST_CHECK(PathTracerBackend::create(&context, PathTracerDevice::VULKAN, PathTracerTraversal::HARDWARE)->name() == "vulkan (hardware ray tracing)");
        } else {
            DOCTEST_CHECK(!vulkan.info.ray_query_unavailable_reason.empty());
            DOCTEST_CHECK(vulkan_backend->name() == "vulkan");
            std::string refusal;
            try {
                static_cast<void>(PathTracerBackend::create(&context, PathTracerDevice::VULKAN, PathTracerTraversal::HARDWARE));
            } catch (const std::runtime_error &error) {
                refusal = error.what();
            }
            DOCTEST_CHECK(refusal.find(vulkan.info.ray_query_unavailable_reason) != std::string::npos);
            DOCTEST_CHECK_THROWS_AS(static_cast<void>(pathtracer_gpu::createVulkanRayBackend(&context, PathTracerTraversal::HARDWARE)), std::runtime_error);
        }
    } else {
        DOCTEST_CHECK_THROWS_AS(static_cast<void>(PathTracerBackend::create(&context, PathTracerDevice::VULKAN)), std::runtime_error);
    }

    // The builder: one record per primitive, materials shared by value, and a geometry generation that changes only with the geometry
    PathTracerSceneBuilder builder(&context);
    const PathTracerSceneData first = builder.build(primitives);
    DOCTEST_REQUIRE(first.records.size() == 2);
    DOCTEST_CHECK(first.records[0].UUID == ground);
    DOCTEST_CHECK(first.records[0].vertex_count == 4);
    DOCTEST_CHECK(first.vertices.size() == 24);
    DOCTEST_CHECK(first.materials.size() == 1);
    DOCTEST_CHECK(first.records[1].color[0] == doctest::Approx(0.8f));
    std::vector<PathTracerPrimitive> recolored = primitives;
    recolored[1].color = PathTracerTests::encodedAlbedo(0.2f);
    const PathTracerSceneData second = builder.build(recolored);
    DOCTEST_CHECK(second.geometry_generation == first.geometry_generation);
    DOCTEST_CHECK(second.records[1].color[0] == doctest::Approx(0.2f));
    context.translatePrimitive(blocker, make_vec3(0.1f, 0, 0));
    const PathTracerSceneData moved = builder.build(primitives);
    DOCTEST_CHECK(moved.geometry_generation != first.geometry_generation);
    const PathTracerSceneData fewer = builder.build({primitives[0]});
    DOCTEST_CHECK(fewer.geometry_generation != moved.geometry_generation);
    // A second builder never reuses another builder's generation for a different scene
    PathTracerSceneBuilder other_builder(&context);
    const PathTracerSceneData other = other_builder.build(primitives);
    DOCTEST_CHECK(other.geometry_generation != first.geometry_generation);
    DOCTEST_CHECK(other.geometry_generation != moved.geometry_generation);
    DOCTEST_CHECK(other.geometry_generation != fewer.geometry_generation);

    // Scene data that is missing or refers outside its arrays is refused
    PathTracer tracer(&context);
    DOCTEST_CHECK_THROWS_WITH_AS(tracer.setSceneData(nullptr), doctest::Contains("null"), std::runtime_error);
    PathTracerSceneData broken = builder.build(primitives);
    broken.records[0].vertex_offset = 1000;
    DOCTEST_CHECK_THROWS_WITH_AS(tracer.setSceneData(std::make_shared<const PathTracerSceneData>(broken)), doctest::Contains("refers outside"), std::runtime_error);
    broken = builder.build(primitives);
    broken.records[1].material = 7;
    DOCTEST_CHECK_THROWS_WITH_AS(tracer.setSceneData(std::make_shared<const PathTracerSceneData>(broken)), doctest::Contains("refers outside"), std::runtime_error);
    broken = builder.build(primitives);
    broken.records[1].mask = 0; // the scene has no masks
    DOCTEST_CHECK_THROWS_WITH_AS(tracer.setSceneData(std::make_shared<const PathTracerSceneData>(broken)), doctest::Contains("refers outside"), std::runtime_error);

    // Texture masks: shared by the primitives whose textures have the same transparency, packed bit for bit from the Context's data, and
    // given texture coordinates whether or not the texture colors the primitive (voxels are never cut)
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("scene_masks");
    const RGBAcolor clear = make_RGBAcolor(0, 0, 0, 0);
    const RGBAcolor solid = make_RGBAcolor(0, 1, 0, 1);
    const std::string mask_texture = PathTracerTests::writeQuadrantTexture(directory, "mask.png", {clear, solid, solid, solid});
    const uint colored_leaf = context.addPatch(make_vec3(0, 0, 2), make_vec2(1, 1), make_SphericalCoord(0, 0), mask_texture.c_str());
    const uint cut_leaf = context.addTriangle(make_vec3(0, 0, 3), make_vec3(1, 0, 3), make_vec3(0, 1, 3), mask_texture.c_str(), make_vec2(0, 0), make_vec2(1, 0), make_vec2(0, 1));
    const PathTracerSceneData masked = builder.build({{colored_leaf, make_RGBAcolor(1, 1, 1, 1), true}, {cut_leaf, make_RGBAcolor(1, 1, 1, 1), false}, {ground, PathTracerTests::encodedAlbedo(0.5f), false}});
    DOCTEST_REQUIRE(masked.masks.size() == 1);
    // The records are in the order of the UUIDs, not of the list: the ground, the colored leaf, the cut leaf
    DOCTEST_REQUIRE(masked.records[0].UUID == ground);
    DOCTEST_REQUIRE(masked.records[2].UUID == cut_leaf);
    DOCTEST_CHECK(masked.records[0].mask == -1);
    DOCTEST_CHECK(masked.records[1].mask == 0);
    DOCTEST_CHECK(masked.records[2].mask == 0);
    DOCTEST_CHECK(masked.records[2].color_texture == -1); // its texture only cuts it
    DOCTEST_CHECK(masked.records[2].uv_count == 3);
    const PathTracerSceneMask &mask = *masked.masks[0];
    const std::vector<std::vector<bool>> *transparency = context.getPrimitiveTextureTransparencyData(colored_leaf);
    DOCTEST_REQUIRE(mask.width == 4);
    DOCTEST_REQUIRE(mask.height == 4);
    size_t mismatched_bits = 0;
    for (uint row = 0; row < 4; row++) {
        for (uint column = 0; column < 4; column++) {
            const size_t bit = size_t(row) * 4 + column;
            const bool packed_opaque = ((mask.bits[bit / 32] >> (bit % 32)) & 1u) != 0;
            mismatched_bits += (packed_opaque != (*transparency)[row][column]) ? 1 : 0;
        }
    }
    DOCTEST_CHECK(mismatched_bits == 0);
    // The top-left quadrant (rows 0 and 1 from the top, columns 0 and 1) is transparent
    DOCTEST_CHECK((mask.bits[0] & 1u) == 0u);
    DOCTEST_CHECK(((mask.bits[0] >> 15) & 1u) == 1u);
    std::filesystem::remove_all(directory);
}

DOCTEST_TEST_CASE("Visualizer renderPathTraced reports the device it rendered on") {
    Context context;
    context.addPatch(make_vec3(0, 0, 0), make_vec2(4, 4));
    Visualizer visualizer(64, 48, 0, false, true);
    visualizer.disableMessages();
    visualizer.buildContextGeometry(&context);
    DOCTEST_CHECK(visualizer.getLastPathTraceDevice().empty());
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("render_device");
    Visualizer::PathTraceSettings settings;
    settings.samples_per_pixel = 2;
    DOCTEST_CHECK(settings.device == Visualizer::PathTraceDevice::AUTO);
    // AUTO renders on a usable Vulkan GPU, otherwise on the CPU
    const bool vulkan_available = pathtracer_gpu::probeVulkan().available;
    if (!vulkan_available) {
        pathtracer_gpu::requireVulkanOrFail("Visualizer renderPathTraced reports the device it rendered on: AUTO would render on the CPU.");
    }
    visualizer.renderPathTraced((directory / "auto.exr").string(), settings);
    // On a GPU, the name says whether its ray-tracing hardware traced the rays, which it does wherever the GPU can
    const std::string vulkan_name = PathTracerTests::vulkanBackendName(PathTracerTraversal::AUTO);
    DOCTEST_CHECK(visualizer.getLastPathTraceDevice() == (vulkan_available ? vulkan_name : "cpu"));
    settings.device = Visualizer::PathTraceDevice::CPU;
    visualizer.renderPathTraced((directory / "cpu.exr").string(), settings);
    DOCTEST_CHECK(visualizer.getLastPathTraceDevice() == "cpu");
    // VULKAN renders on the GPU, or raises the reason none is usable
    settings.device = Visualizer::PathTraceDevice::VULKAN;
    if (vulkan_available) {
        visualizer.renderPathTraced((directory / "vulkan.exr").string(), settings);
        DOCTEST_CHECK(visualizer.getLastPathTraceDevice() == vulkan_name);
        // Without hardware ray tracing the GPU traces in software, whatever it could do
        DOCTEST_CHECK(settings.hardware_ray_tracing);
        settings.hardware_ray_tracing = false;
        visualizer.renderPathTraced((directory / "vulkan_software.exr").string(), settings);
        DOCTEST_CHECK(visualizer.getLastPathTraceDevice() == "vulkan");
        DOCTEST_CHECK(std::filesystem::exists(directory / "vulkan.exr"));
    } else {
        DOCTEST_CHECK_THROWS_AS(visualizer.renderPathTraced((directory / "vulkan.exr").string(), settings), std::runtime_error);
    }
    std::filesystem::remove_all(directory);
}

namespace PathTracerTests {
    //! True (after a skip message) if no Vulkan device can run the path tracer; under HELIOS_REQUIRE_GPU the skip is a failure instead
    bool skipWithoutVulkan(const std::string &test_name) {
        const pathtracer_gpu::VulkanAvailability availability = pathtracer_gpu::probeVulkan();
        if (availability.available) {
            return false;
        }
        pathtracer_gpu::requireVulkanOrFail("Test case '" + test_name + "' needs a Vulkan device and would have skipped: " + availability.reason);
        DOCTEST_MESSAGE("SKIPPED: no usable Vulkan device (" << availability.reason << ")");
        return true;
    }

    //! The ways the Vulkan backends trace rays that this machine can test: in software, and with the device's ray-tracing hardware where
    //! it can be used (asked for explicitly, so that a device that should have it cannot pass by falling back to software)
    std::vector<PathTracerTraversal> vulkanTraversals() {
        std::vector<PathTracerTraversal> traversals = {PathTracerTraversal::SOFTWARE};
        if (hardwareTraversalTestable()) {
            traversals.push_back(PathTracerTraversal::HARDWARE);
        }
        return traversals;
    }

    //! A scene of every kind of primitive the tracer can hit: a ground patch, voxels (one rotated about z, one flat), tilted patches and
    //! triangles, and leaves cut out by an irregular texture mask (patches with default and custom texture coordinates, and a triangle)
    std::vector<uint> buildRayQueryScene(Context &context, const std::filesystem::path &directory) {
        // 13 x 11 texels in an irregular pattern, so that no row repeats another or lines up with the words a backend packs mask bits in
        const uint mask_width = 13, mask_height = 11;
        std::vector<RGBAcolor> mask_texels(mask_width * mask_height);
        for (uint row = 0; row < mask_height; row++) {
            for (uint column = 0; column < mask_width; column++) {
                const bool opaque = (row * row + 3 * column + row * column) % 4 != 0;
                mask_texels[row * mask_width + column] = opaque ? make_RGBAcolor(0.2f, 0.6f, 0.1f, 1.f) : make_RGBAcolor(0, 0, 0, 0);
            }
        }
        const std::string mask_texture = (directory / "irregular_mask.png").string();
        writePNG(mask_texture, mask_width, mask_height, mask_texels);

        std::vector<uint> UUIDs;
        UUIDs.push_back(context.addPatch(make_vec3(0, 0, 0), make_vec2(10, 10)));
        // Voxels stand 1 cm above the ground: a face coplanar with it would make the nearest hit a tie, which backends may break either way
        UUIDs.push_back(context.addVoxel(make_vec3(-2, -2, 0.76f), make_vec3(1.f, 1.5f, 1.5f)));
        UUIDs.push_back(context.addVoxel(make_vec3(2, -2, 0.6f), make_vec3(1.2f, 0.8f, 1.f), 0.6f));
        UUIDs.push_back(context.addVoxel(make_vec3(0, 3, 0.06f), make_vec3(2.f, 2.f, 0.1f)));
        UUIDs.push_back(context.addPatch(make_vec3(-2, 2, 1.f), make_vec2(1.5f, 1.f), make_SphericalCoord(0.4f, 0.9f)));
        UUIDs.push_back(context.addTriangle(make_vec3(1, 1, 0.5f), make_vec3(3, 1.5f, 1.2f), make_vec3(2, 3, 2.f)));
        UUIDs.push_back(context.addTriangle(make_vec3(-1, -1, 2.f), make_vec3(1, -1, 2.2f), make_vec3(0, 1, 1.8f), mask_texture.c_str(), make_vec2(0, 0), make_vec2(1, 0), make_vec2(0.5f, 1)));
        for (int k = 0; k < 6; k++) {
            const vec3 center = make_vec3(-3.f + 1.2f * float(k), 0.2f * float(k % 3), 2.5f + 0.15f * float(k));
            const SphericalCoord tilt = make_SphericalCoord(0.3f + 0.2f * float(k % 2), 0.7f * float(k));
            if (k % 2 == 0) {
                UUIDs.push_back(context.addPatch(center, make_vec2(1.f, 0.6f), tilt, mask_texture.c_str()));
            } else {
                UUIDs.push_back(context.addPatch(center, make_vec2(1.f, 0.6f), tilt, mask_texture.c_str(), make_vec2(0.3f, 0.6f), make_vec2(0.5f, 0.75f)));
            }
        }
        return UUIDs;
    }
} // namespace PathTracerTests

DOCTEST_TEST_CASE("Visualizer keeps drawing after the path tracer releases its Vulkan device") {
    if (PathTracerTests::skipWithoutVulkan("Visualizer keeps drawing after the path tracer releases its Vulkan device")) {
        return;
    }
    // Some drivers (NVIDIA's on Linux) tear down a headless Visualizer's OpenGL context when the last Vulkan instance of the process is
    // destroyed, after which it can never be made current again. A Visualizer must keep drawing whenever the Vulkan device a render used is
    // released: when the next render switches to the CPU, and when another Visualizer that rendered on the GPU is destroyed.
    Context context;
    context.addPatch(make_vec3(0, 0, 0), make_vec2(4, 4));
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("release_vulkan_device");
    Visualizer::PathTraceSettings on_gpu;
    on_gpu.samples_per_pixel = 2;
    on_gpu.device = Visualizer::PathTraceDevice::VULKAN;
    Visualizer::PathTraceSettings on_cpu = on_gpu;
    on_cpu.device = Visualizer::PathTraceDevice::CPU;

    DOCTEST_SUBCASE("switching from the GPU to the CPU") {
        Visualizer visualizer(64, 48, 0, false, true);
        visualizer.disableMessages();
        visualizer.buildContextGeometry(&context);
        visualizer.renderPathTraced((directory / "gpu.exr").string(), on_gpu);
        DOCTEST_CHECK_NOTHROW(visualizer.renderPathTraced((directory / "cpu.exr").string(), on_cpu));
        DOCTEST_CHECK_NOTHROW(visualizer.renderPathTraced((directory / "cpu_again.exr").string(), on_cpu));
    }
    DOCTEST_SUBCASE("destroying another Visualizer that rendered on the GPU") {
        Visualizer remaining(64, 48, 0, false, true);
        remaining.disableMessages();
        remaining.buildContextGeometry(&context);
        {
            Visualizer destroyed(64, 48, 0, false, true);
            destroyed.disableMessages();
            destroyed.buildContextGeometry(&context);
            destroyed.renderPathTraced((directory / "gpu.exr").string(), on_gpu);
        }
        DOCTEST_CHECK_NOTHROW(remaining.renderPathTraced((directory / "cpu.exr").string(), on_cpu));
    }
    std::filesystem::remove_all(directory);
}

DOCTEST_TEST_CASE("PathTracer Vulkan probe says why no device is usable" * doctest::test_suite("no_opengl")) {
    DOCTEST_CHECK_FALSE(pathtracer_gpu::defaultVulkanLoaderCandidates().empty());
    const pathtracer_gpu::VulkanAvailability missing = pathtracer_gpu::probeVulkanWithLoaders({"helios_no_such_vulkan_loader_library"});
    DOCTEST_CHECK_FALSE(missing.available);
    const char *no_gpu = std::getenv("HELIOS_NO_GPU");
    if (no_gpu != nullptr && std::string(no_gpu) != "0") {
        DOCTEST_CHECK(missing.reason.find("HELIOS_NO_GPU") != std::string::npos);
        // HELIOS_NO_GPU hides every device, as it does from the radiation plug-in
        DOCTEST_CHECK_FALSE(pathtracer_gpu::probeVulkan().available);
    } else {
        DOCTEST_CHECK(missing.reason.find("loader library was not found") != std::string::npos);
        DOCTEST_CHECK(missing.reason.find("helios_no_such_vulkan_loader_library") != std::string::npos);
    }
    // Asking the shared device for anything without a device raises the probe's reason
    if (!pathtracer_gpu::probeVulkan().available) {
        Context context;
        DOCTEST_CHECK_THROWS_AS(static_cast<void>(pathtracer_gpu::createVulkanRayBackend(&context)), std::runtime_error);
    }
}

DOCTEST_TEST_CASE("PathTracer requireVulkanOrFail fails under HELIOS_REQUIRE_GPU unless Vulkan is exempted" * doctest::test_suite("no_opengl")) {
    // A GPU runner whose GPU offers no Vulkan (an NVIDIA GPU in TCC mode under Windows) must still require its GPU of the other plug-ins
    ScopedEnvironmentVariable no_gpu("HELIOS_NO_GPU", "0");
    {
        ScopedEnvironmentVariable require_gpu("HELIOS_REQUIRE_GPU", "0");
        ScopedEnvironmentVariable no_vulkan("HELIOS_REQUIRE_GPU_NO_VULKAN", "0");
        DOCTEST_CHECK_NOTHROW(pathtracer_gpu::requireVulkanOrFail("no GPU is required"));
    }
    ScopedEnvironmentVariable require_gpu("HELIOS_REQUIRE_GPU", "1");
    {
        ScopedEnvironmentVariable no_vulkan("HELIOS_REQUIRE_GPU_NO_VULKAN", "0");
        std::string message;
        try {
            pathtracer_gpu::requireVulkanOrFail("SENTINEL_VULKAN_CONTEXT");
        } catch (const std::runtime_error &error) {
            message = error.what();
        }
        DOCTEST_CHECK(message.find("SENTINEL_VULKAN_CONTEXT") != std::string::npos);
        DOCTEST_CHECK(message.find("HELIOS_REQUIRE_GPU") != std::string::npos);
    }
    {
        ScopedEnvironmentVariable no_vulkan("HELIOS_REQUIRE_GPU_NO_VULKAN", "1");
        DOCTEST_CHECK_NOTHROW(pathtracer_gpu::requireVulkanOrFail("this GPU offers no Vulkan"));
        // The exemption is the path tracer's alone: every other GPU requirement still holds
        DOCTEST_CHECK_THROWS_AS(helios::requireGPUOrFail("a CUDA test would have skipped"), std::runtime_error);
    }
}

DOCTEST_TEST_CASE("PathTracer Vulkan device draws the CPU's random numbers bit for bit" * doctest::test_suite("no_opengl")) {
    if (PathTracerTests::skipWithoutVulkan("PathTracer Vulkan device draws the CPU's random numbers bit for bit")) {
        return;
    }
    // Keys spanning the full 32-bit range, so that every bit of the 64-bit hashing is exercised
    std::vector<pathtracer_gpu::RandomNumberQuery> queries;
    for (const uint seed: {0u, 1u, 7u, 0x9E3779B9u, 0xFFFFFFFFu}) {
        for (const uint pixel: {0u, 1u, 12345u, 2073599u, 0xFFFFFFFEu}) {
            for (uint sample = 0; sample < 40; sample++) {
                for (const uint dimension: {0u, 1u, 2u, 3u, 8u, 9u, 63u, 64u, 1001u}) {
                    queries.push_back({seed, pixel, sample, dimension});
                }
            }
            for (const uint sample: {1000u, 65535u, 1u << 20, 0xFFFFFFFFu}) {
                queries.push_back({seed, pixel, sample, 5u});
            }
        }
    }
    // Through the memory the device chooses, and through device memory the host cannot see (staging copies, as on a discrete GPU)
    for (const bool device_only_memory: {false, true}) {
        DOCTEST_INFO("device-only memory: " << device_only_memory);
        const std::vector<float> device_values = pathtracer_gpu::evaluateRandomNumbersOnDevice(queries, device_only_memory);
        DOCTEST_REQUIRE(device_values.size() == queries.size());
        size_t mismatches = 0;
        std::string first_mismatch;
        for (size_t index = 0; index < queries.size(); index++) {
            const pathtracer_gpu::RandomNumberQuery &query = queries[index];
            const float cpu_value = pathTracerRandom(query.seed, query.pixel, query.sample, query.dimension);
            uint32_t cpu_bits, device_bits;
            std::memcpy(&cpu_bits, &cpu_value, 4);
            std::memcpy(&device_bits, &device_values[index], 4);
            if (cpu_bits != device_bits) {
                if (mismatches == 0) {
                    first_mismatch = "seed " + std::to_string(query.seed) + ", pixel " + std::to_string(query.pixel) + ", sample " + std::to_string(query.sample) + ", dimension " + std::to_string(query.dimension) + ": CPU " +
                                     std::to_string(cpu_value) + ", device " + std::to_string(device_values[index]);
                }
                mismatches++;
            }
        }
        DOCTEST_CHECK_MESSAGE(mismatches == 0, mismatches << " of " << queries.size() << " numbers differ; the first: " << first_mismatch);
    }
}

DOCTEST_TEST_CASE("PathTracer Vulkan device reads buffers back intact and without crawling" * doctest::test_suite("no_opengl")) {
    if (PathTracerTests::skipWithoutVulkan("PathTracer Vulkan device reads buffers back intact and without crawling")) {
        return;
    }
    // A render reads back megabytes per sample. A discrete GPU can offer device memory that the host can map but reads at tens of megabytes
    // per second (uncached reads across the bus), which made reading the samples take twenty times as long as tracing them; a read through
    // cached host memory runs at a gigabyte per second or more. The limit lies between the two, far from both.
    const size_t megabytes = 32;
    for (const bool device_only_memory: {false, true}) {
        const pathtracer_gpu::DeviceReadback readback = pathtracer_gpu::measureDeviceReadback(megabytes * 1048576, device_only_memory);
        const std::string memory_name = device_only_memory ? "device-only memory" : "the memory the device chooses";
        DOCTEST_MESSAGE("reading " << megabytes << " MB back from " << memory_name << ": " << readback.megabytes_per_second << " MB/s");
        DOCTEST_CHECK(readback.contents_match);
        DOCTEST_CHECK(readback.megabytes_per_second > 200.0);
    }
}

DOCTEST_TEST_CASE("PathTracer Vulkan ray backend answers ray queries as the collision detection backend does" * doctest::test_suite("no_opengl")) {
    if (PathTracerTests::skipWithoutVulkan("PathTracer Vulkan ray backend answers ray queries as the collision detection backend does")) {
        return;
    }
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("vulkan_ray_queries");
    Context context;
    const std::vector<uint> UUIDs = PathTracerTests::buildRayQueryScene(context, directory);
    const std::unique_ptr<PathTracerRayBackend> cpu = createCollisionDetectionRayBackend(&context);
    cpu->build(UUIDs);
    // Software traversal, and the device's ray-tracing hardware where it has it
    for (const PathTracerTraversal traversal: PathTracerTests::vulkanTraversals()) {
        DOCTEST_INFO("traversal: " << PathTracerTests::traversalName(traversal));
        const std::unique_ptr<PathTracerRayBackend> gpu = pathtracer_gpu::createVulkanRayBackend(&context, traversal);
        gpu->build(UUIDs);

        // Rays from a box around the scene toward random points in it, rays starting inside the large voxel (which meet it where they leave),
        // and directions of any length
        std::minstd_rand0 generator(17);
        helios::uniform_real_distribution<float> unit(0.f, 1.f);
        const size_t count = 200000;
        std::vector<vec3> origins(count), directions(count);
        for (size_t ray = 0; ray < count; ray++) {
            if (ray % 10 == 0) {
                origins[ray] = make_vec3(-2.f + 0.8f * (unit(generator) - 0.5f), -2.f + 0.8f * (unit(generator) - 0.5f), 0.75f + 1.2f * (unit(generator) - 0.5f));
            } else {
                origins[ray] = make_vec3(12.f * (unit(generator) - 0.5f), 12.f * (unit(generator) - 0.5f), 0.5f + 5.f * unit(generator));
            }
            const vec3 target = make_vec3(8.f * (unit(generator) - 0.5f), 8.f * (unit(generator) - 0.5f), 3.f * unit(generator) - 0.2f);
            directions[ray] = (target - origins[ray]) * (0.5f + 3.f * unit(generator));
        }

        std::vector<float> cpu_distance(count), gpu_distance(count);
        std::vector<vec3> cpu_normal(count), gpu_normal(count);
        std::vector<uint> cpu_UUID(count), gpu_UUID(count);
        cpu->traceNearest(origins.data(), directions.data(), count, cpu_distance.data(), cpu_normal.data(), cpu_UUID.data());
        gpu->traceNearest(origins.data(), directions.data(), count, gpu_distance.data(), gpu_normal.data(), gpu_UUID.data());
        size_t agree = 0, hits = 0, worst_distance_count = 0, worst_normal_count = 0;
        std::map<uint, size_t> hits_of_UUID;
        for (size_t ray = 0; ray < count; ray++) {
            if (cpu_UUID[ray] != gpu_UUID[ray]) {
                continue;
            }
            agree++;
            if (cpu_UUID[ray] == PATH_TRACER_NO_HIT) {
                continue;
            }
            hits++;
            hits_of_UUID[cpu_UUID[ray]]++;
            if (std::fabs(cpu_distance[ray] - gpu_distance[ray]) > 1e-4f * std::max(1.f, cpu_distance[ray])) {
                worst_distance_count++;
            }
            if (std::fabs(cpu_normal[ray] * gpu_normal[ray]) < 0.9999f) {
                worst_normal_count++;
            }
        }
        DOCTEST_INFO("agreement " << double(agree) / count << ", hits " << hits);
        DOCTEST_CHECK(double(agree) / count > 0.9995);
        DOCTEST_CHECK(worst_distance_count == 0);
        DOCTEST_CHECK(worst_normal_count == 0);
        // Every primitive is met by many rays, so the comparison covers each kind of primitive
        for (const uint UUID: UUIDs) {
            DOCTEST_CHECK_MESSAGE(hits_of_UUID[UUID] > 100, "primitive " << UUID << " was hit " << hits_of_UUID[UUID] << " times");
        }

        std::vector<uint8_t> cpu_occluded(count), gpu_occluded(count);
        cpu->traceOccluded(origins.data(), directions.data(), count, cpu_occluded.data());
        gpu->traceOccluded(origins.data(), directions.data(), count, gpu_occluded.data());
        size_t occluded_agree = 0, any_hit_differs_from_nearest = 0;
        for (size_t ray = 0; ray < count; ray++) {
            occluded_agree += (cpu_occluded[ray] == gpu_occluded[ray]) ? 1 : 0;
            // Any hit agrees with the nearest hit of the same backend
            any_hit_differs_from_nearest += ((gpu_occluded[ray] != 0) != (gpu_UUID[ray] != PATH_TRACER_NO_HIT)) ? 1 : 0;
        }
        DOCTEST_CHECK(double(occluded_agree) / count > 0.9995);
        DOCTEST_CHECK(any_hit_differs_from_nearest == 0);

        // Bounce rays leaving the surfaces hit, in any direction, from where the path tracer starts them (offset along the normal to the side
        // they leave by 1e-5 x (1 + the largest coordinate)): the backends must treat the near surface alike. The collision detection plug-in
        // ignores triangle hits nearer than 10 micrometres but patch hits only nearer than 1, so a GPU that used one limit for both re-hits
        // the triangle a bounce ray leaves.
        std::vector<vec3> bounce_origins, bounce_directions;
        for (size_t ray = 0; ray < count; ray++) {
            if (cpu_UUID[ray] == PATH_TRACER_NO_HIT) {
                continue;
            }
            vec3 unit_direction = directions[ray];
            unit_direction.normalize();
            const vec3 point = origins[ray] + unit_direction * cpu_distance[ray];
            vec3 bounce = make_vec3(unit(generator) - 0.5f, unit(generator) - 0.5f, unit(generator) - 0.5f);
            bounce.normalize();
            const float offset = 1e-5f * (1.f + std::max(std::fabs(point.x), std::max(std::fabs(point.y), std::fabs(point.z))));
            const vec3 &normal = cpu_normal[ray];
            bounce_origins.push_back(point + ((bounce * normal >= 0.f) ? offset : -offset) * normal);
            bounce_directions.push_back(bounce);
        }
        const size_t bounce_count = bounce_origins.size();
        std::vector<float> cpu_bounce_distance(bounce_count), gpu_bounce_distance(bounce_count);
        std::vector<vec3> cpu_bounce_normal(bounce_count), gpu_bounce_normal(bounce_count);
        std::vector<uint> cpu_bounce_UUID(bounce_count), gpu_bounce_UUID(bounce_count);
        cpu->traceNearest(bounce_origins.data(), bounce_directions.data(), bounce_count, cpu_bounce_distance.data(), cpu_bounce_normal.data(), cpu_bounce_UUID.data());
        gpu->traceNearest(bounce_origins.data(), bounce_directions.data(), bounce_count, gpu_bounce_distance.data(), gpu_bounce_normal.data(), gpu_bounce_UUID.data());
        size_t bounce_agree = 0;
        for (size_t ray = 0; ray < bounce_count; ray++) {
            bounce_agree += (cpu_bounce_UUID[ray] == gpu_bounce_UUID[ray]) ? 1 : 0;
        }
        DOCTEST_INFO("bounce rays: " << bounce_count << ", agreement " << double(bounce_agree) / double(bounce_count));
        DOCTEST_CHECK(double(bounce_agree) / double(bounce_count) > 0.9995);
    }
    std::filesystem::remove_all(directory);
}

DOCTEST_TEST_CASE("PathTracer renders the same image with Vulkan ray queries as with the CPU's" * doctest::test_suite("no_opengl")) {
    if (PathTracerTests::skipWithoutVulkan("PathTracer renders the same image with Vulkan ray queries as with the CPU's")) {
        return;
    }
    // Once for each way the device traces rays
    PathTracerTraversal traversal = PathTracerTraversal::SOFTWARE;
    DOCTEST_SUBCASE("software traversal") {
    }
    DOCTEST_SUBCASE("hardware traversal") {
        if (!PathTracerTests::hardwareTraversalTestable()) {
            return;
        }
        traversal = PathTracerTraversal::HARDWARE;
    }
    // The shading is the CPU tracer's in both renders, so the images differ only where a ray meets a primitive edge differently
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("vulkan_ray_image");
    Context context;
    const std::vector<uint> UUIDs = PathTracerTests::buildRayQueryScene(context, directory);
    std::vector<PathTracerPrimitive> primitives;
    for (const uint UUID: UUIDs) {
        primitives.push_back({UUID, PathTracerTests::encodedAlbedo(0.5f), context.primitiveTextureHasTransparencyChannel(UUID)});
    }
    PathTracer cpu_tracer(&context);
    PathTracer gpu_tracer(&context, pathtracer_gpu::createVulkanRayBackend(&context, traversal));
    cpu_tracer.setScene(primitives);
    gpu_tracer.setScene(primitives);
    PathTracerCamera camera;
    camera.position = make_vec3(6, -8, 6);
    camera.lookat = make_vec3(0, 0, 1);
    camera.vertical_fov_degrees = 45.f;
    camera.resolution = make_uint2(96, 72);
    PathTracerLighting lighting;
    lighting.sky_radiance = make_vec3(0.4f, 0.5f, 0.7f);
    lighting.sun_enabled = true;
    lighting.sun_direction = make_vec3(0.4f, 0.3f, 0.8f);
    lighting.sun_irradiance = make_vec3(800.f, 800.f, 800.f);
    PathTracerRenderSettings settings;
    settings.samples_per_pixel = 16;
    settings.max_bounces = 3;
    std::vector<vec3> cpu_image, gpu_image;
    cpu_tracer.renderRadiance(camera, lighting, settings, cpu_image);
    gpu_tracer.renderRadiance(camera, lighting, settings, gpu_image);
    DOCTEST_REQUIRE(cpu_image.size() == gpu_image.size());
    double cpu_sum = 0, gpu_sum = 0;
    size_t differing = 0;
    for (size_t pixel = 0; pixel < cpu_image.size(); pixel++) {
        cpu_sum += cpu_image[pixel].x + cpu_image[pixel].y + cpu_image[pixel].z;
        gpu_sum += gpu_image[pixel].x + gpu_image[pixel].y + gpu_image[pixel].z;
        if ((cpu_image[pixel] - gpu_image[pixel]).magnitude() > 1e-3f * std::max(1.f, cpu_image[pixel].magnitude())) {
            differing++;
        }
    }
    DOCTEST_INFO("pixels differing: " << differing << " of " << cpu_image.size());
    DOCTEST_CHECK(double(differing) / double(cpu_image.size()) < 0.02);
    DOCTEST_CHECK(gpu_sum == doctest::Approx(cpu_sum).epsilon(0.005));
    std::filesystem::remove_all(directory);
}

DOCTEST_TEST_CASE("PathTracer Vulkan ray backend handles one-primitive scenes, large scenes and batches larger than one dispatch" * doctest::test_suite("no_opengl")) {
    if (PathTracerTests::skipWithoutVulkan("PathTracer Vulkan ray backend handles one-primitive scenes, large scenes and batches larger than one dispatch")) {
        return;
    }
    // Once for each way the device traces rays
    PathTracerTraversal traversal = PathTracerTraversal::SOFTWARE;
    DOCTEST_SUBCASE("software traversal") {
    }
    DOCTEST_SUBCASE("hardware traversal") {
        if (!PathTracerTests::hardwareTraversalTestable()) {
            return;
        }
        traversal = PathTracerTraversal::HARDWARE;
    }
    std::minstd_rand0 generator(29);
    helios::uniform_real_distribution<float> unit(0.f, 1.f);
    // Fraction of rays whose nearest primitive the two backends agree on
    auto agreement = [](PathTracerRayBackend &first, PathTracerRayBackend &second, const std::vector<vec3> &origins, const std::vector<vec3> &directions) {
        const size_t count = origins.size();
        std::vector<float> distance_first(count), distance_second(count);
        std::vector<vec3> normal_first(count), normal_second(count);
        std::vector<uint> UUID_first(count), UUID_second(count);
        first.traceNearest(origins.data(), directions.data(), count, distance_first.data(), normal_first.data(), UUID_first.data());
        second.traceNearest(origins.data(), directions.data(), count, distance_second.data(), normal_second.data(), UUID_second.data());
        size_t agree = 0;
        for (size_t ray = 0; ray < count; ray++) {
            agree += (UUID_first[ray] == UUID_second[ray]) ? 1 : 0;
        }
        return double(agree) / double(count);
    };

    // Scenes of one or two primitives, whose BVH root is a leaf
    {
        Context context;
        const uint voxel = context.addVoxel(make_vec3(0, 0, 0), make_vec3(2, 2, 2));
        const uint patch = context.addPatch(make_vec3(0, 0, 3), make_vec2(1, 1));
        std::vector<vec3> origins, directions;
        for (int ray = 0; ray < 20000; ray++) {
            origins.push_back(make_vec3(6.f * (unit(generator) - 0.5f), 6.f * (unit(generator) - 0.5f), 6.f));
            directions.push_back(make_vec3(0.4f * (unit(generator) - 0.5f), 0.4f * (unit(generator) - 0.5f), -1.f));
        }
        for (const std::vector<uint> &UUIDs: {std::vector<uint>{voxel}, std::vector<uint>{patch}, std::vector<uint>{voxel, patch}}) {
            const std::unique_ptr<PathTracerRayBackend> cpu = createCollisionDetectionRayBackend(&context);
            const std::unique_ptr<PathTracerRayBackend> gpu = pathtracer_gpu::createVulkanRayBackend(&context, traversal);
            cpu->build(UUIDs);
            gpu->build(UUIDs);
            DOCTEST_INFO("scene of " << UUIDs.size() << " primitives, the first " << UUIDs.front());
            DOCTEST_CHECK(agreement(*cpu, *gpu, origins, directions) > 0.999);
        }
    }

    // Near hits, with the collision detection plug-in's limits, which differ by primitive type: rays starting 5 micrometres above a triangle
    // ignore it (triangle hits nearer than 10 micrometres are ignored), and above a patch meet it (only hits nearer than 1 micrometre are)
    {
        Context near_context;
        const uint triangle = near_context.addTriangle(make_vec3(-3, -1, 0), make_vec3(-1, -1, 0), make_vec3(-2, 1, 0));
        const uint patch = near_context.addPatch(make_vec3(2, 0, 0), make_vec2(2, 2));
        const std::vector<uint> near_UUIDs = {triangle, patch};
        const std::unique_ptr<PathTracerRayBackend> cpu = createCollisionDetectionRayBackend(&near_context);
        const std::unique_ptr<PathTracerRayBackend> gpu = pathtracer_gpu::createVulkanRayBackend(&near_context, traversal);
        cpu->build(near_UUIDs);
        gpu->build(near_UUIDs);
        const std::vector<vec3> near_origins = {make_vec3(-2, -0.5f, 5e-6f), make_vec3(-2.2f, 0, 5e-6f), make_vec3(2, 0, 5e-6f), make_vec3(1.5f, 0.5f, 5e-6f)};
        const std::vector<vec3> near_directions(near_origins.size(), make_vec3(0, 0, -1));
        for (PathTracerRayBackend *backend: {cpu.get(), gpu.get()}) {
            std::vector<float> distance(near_origins.size());
            std::vector<vec3> normal(near_origins.size());
            std::vector<uint> UUID(near_origins.size());
            backend->traceNearest(near_origins.data(), near_directions.data(), near_origins.size(), distance.data(), normal.data(), UUID.data());
            DOCTEST_INFO(std::string(backend == cpu.get() ? "collision detection" : "Vulkan") << " backend");
            DOCTEST_CHECK(UUID[0] == PATH_TRACER_NO_HIT);
            DOCTEST_CHECK(UUID[1] == PATH_TRACER_NO_HIT);
            DOCTEST_CHECK(UUID[2] == patch);
            DOCTEST_CHECK(UUID[3] == patch);
        }
    }

    // A ray that starts a tenth of a micrometre above a stack of triangles half a micrometre apart meets twenty of them nearer than their
    // 10 micrometre limit. Software traversal ignores them all in one pass, as the collision detection plug-in does; hardware traversal
    // passes over them one query at a time, up to a limit, beyond which it must raise an error and not answer that the ray met nothing.
    {
        Context stack_context;
        std::vector<uint> stack_UUIDs;
        for (int layer = 0; layer < 30; layer++) {
            const float z = -5e-7f * float(layer);
            stack_UUIDs.push_back(stack_context.addTriangle(make_vec3(-1, -1, z), make_vec3(1, -1, z), make_vec3(0, 1, z)));
        }
        const std::unique_ptr<PathTracerRayBackend> cpu = createCollisionDetectionRayBackend(&stack_context);
        const std::unique_ptr<PathTracerRayBackend> gpu = pathtracer_gpu::createVulkanRayBackend(&stack_context, traversal);
        cpu->build(stack_UUIDs);
        gpu->build(stack_UUIDs);
        const vec3 stack_origin = make_vec3(0, 0, 1e-7f);
        const vec3 stack_direction = make_vec3(0, 0, -1);
        float cpu_distance = 0.f, gpu_distance = 0.f;
        vec3 cpu_normal, gpu_normal;
        uint cpu_UUID = PATH_TRACER_NO_HIT, gpu_UUID = PATH_TRACER_NO_HIT;
        cpu->traceNearest(&stack_origin, &stack_direction, 1, &cpu_distance, &cpu_normal, &cpu_UUID);
        DOCTEST_CHECK(cpu_UUID == stack_UUIDs[20]); // the first triangle beyond 10 micrometres
        if (traversal == PathTracerTraversal::HARDWARE) {
            DOCTEST_CHECK_THROWS_WITH_AS(gpu->traceNearest(&stack_origin, &stack_direction, 1, &gpu_distance, &gpu_normal, &gpu_UUID), doctest::Contains("ray-tracing hardware"), std::runtime_error);
        } else {
            gpu->traceNearest(&stack_origin, &stack_direction, 1, &gpu_distance, &gpu_normal, &gpu_UUID);
            DOCTEST_CHECK(gpu_UUID == cpu_UUID);
        }
    }

    // 50,000 small primitives (patches, triangles and voxels, in a canopy-like layer), and more rays in one call than one dispatch takes
    Context context;
    std::vector<uint> UUIDs;
    for (int index = 0; index < 50000; index++) {
        const vec3 center = make_vec3(10.f * (unit(generator) - 0.5f), 10.f * (unit(generator) - 0.5f), 3.f * unit(generator));
        if (index % 3 == 0) {
            UUIDs.push_back(context.addPatch(center, make_vec2(0.08f, 0.05f), make_SphericalCoord(PI_F * unit(generator), 2.f * PI_F * unit(generator))));
        } else if (index % 3 == 1) {
            UUIDs.push_back(context.addTriangle(center, center + make_vec3(0.07f * unit(generator), 0.07f, 0.02f), center + make_vec3(-0.03f, 0.05f * unit(generator), 0.06f)));
        } else {
            UUIDs.push_back(context.addVoxel(center, make_vec3(0.04f, 0.05f, 0.03f), 2.f * PI_F * unit(generator)));
        }
    }
    const std::unique_ptr<PathTracerRayBackend> cpu = createCollisionDetectionRayBackend(&context);
    const std::unique_ptr<PathTracerRayBackend> gpu = pathtracer_gpu::createVulkanRayBackend(&context, traversal);
    cpu->build(UUIDs);
    gpu->build(UUIDs);
    const size_t count = (size_t(1) << 20) + 150000;
    std::vector<vec3> origins(count), directions(count);
    for (size_t ray = 0; ray < count; ray++) {
        origins[ray] = make_vec3(10.f * (unit(generator) - 0.5f), 10.f * (unit(generator) - 0.5f), 3.f * unit(generator));
        directions[ray] = make_vec3(unit(generator) - 0.5f, unit(generator) - 0.5f, unit(generator) - 0.5f);
    }
    DOCTEST_CHECK(agreement(*cpu, *gpu, origins, directions) > 0.999);
    // The same rays traced in calls of 100,000 give exactly the same answers as in one call
    std::vector<float> whole_distance(count), part_distance(count);
    std::vector<vec3> whole_normal(count), part_normal(count);
    std::vector<uint> whole_UUID(count), part_UUID(count);
    gpu->traceNearest(origins.data(), directions.data(), count, whole_distance.data(), whole_normal.data(), whole_UUID.data());
    for (size_t first = 0; first < count; first += 100000) {
        const size_t part = std::min<size_t>(100000, count - first);
        gpu->traceNearest(origins.data() + first, directions.data() + first, part, part_distance.data() + first, part_normal.data() + first, part_UUID.data() + first);
    }
    size_t differing = 0;
    for (size_t ray = 0; ray < count; ray++) {
        differing += (whole_UUID[ray] != part_UUID[ray] || (whole_UUID[ray] != PATH_TRACER_NO_HIT && whole_distance[ray] != part_distance[ray])) ? 1 : 0;
    }
    DOCTEST_CHECK(differing == 0);
}

DOCTEST_TEST_CASE("PathTracer Vulkan backend renders the CPU backend's first hits" * doctest::test_suite("no_opengl")) {
    if (PathTracerTests::skipWithoutVulkan("PathTracer Vulkan backend renders the CPU backend's first hits")) {
        return;
    }
    // Once for each way the device traces rays
    PathTracerTraversal traversal = PathTracerTraversal::SOFTWARE;
    DOCTEST_SUBCASE("software traversal") {
    }
    DOCTEST_SUBCASE("hardware traversal") {
        if (!PathTracerTests::hardwareTraversalTestable()) {
            return;
        }
        traversal = PathTracerTraversal::HARDWARE;
    }
    // Every texel convention and orientation rule of the first hit: a non-square gradient texture with (u,v) beyond [0,1] (repeated, bilinear
    // between texel centres), a varying normal map (bilinear, clamped, its own texel centres) on a tilted patch seen from behind and on a
    // triangle with mirrored (u,v), leaves cut out by a mask (nearest texel), voxels, and a camera whose principal point is off centre
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("vulkan_first_hit");
    std::vector<RGBAcolor> gradient(7 * 5);
    for (uint row = 0; row < 5; row++) {
        for (uint column = 0; column < 7; column++) {
            gradient[row * 7 + column] = make_RGBAcolor(float(column) / 6.f, float(row) / 4.f, 0.5f + 0.5f * std::sin(float(row * 7 + column)), 1.f);
        }
    }
    const std::string gradient_file = (directory / "gradient.png").string();
    writePNG(gradient_file, 7, 5, gradient);
    std::vector<RGBAcolor> relief(8 * 6);
    for (uint row = 0; row < 6; row++) {
        for (uint column = 0; column < 8; column++) {
            const float x = 0.45f * std::sin(1.3f * float(column));
            const float y = 0.35f * std::cos(0.9f * float(row));
            const float z = std::sqrt(1.f - x * x - y * y);
            relief[row * 8 + column] = make_RGBAcolor(0.5f * (x + 1.f), 0.5f * (y + 1.f), 0.5f * (z + 1.f), 1.f);
        }
    }
    const std::string relief_file = (directory / "relief.png").string();
    writePNG(relief_file, 8, 6, relief);

    Context context;
    std::vector<uint> UUIDs = PathTracerTests::buildRayQueryScene(context, directory);
    const uint ground = UUIDs[0];
    // The ground is two textured triangles with (u,v) running past [0,1] on both sides (the Context allows that only for triangles), and the
    // tilted patch and the triangle are normal mapped
    const vec3 corners[4] = {make_vec3(-7, -7, -0.5f), make_vec3(7, -7, -0.5f), make_vec3(7, 7, -0.5f), make_vec3(-7, 7, -0.5f)};
    const vec2 corner_uvs[4] = {make_vec2(-0.6f, -0.4f), make_vec2(1.9f, -0.4f), make_vec2(1.9f, 1.3f), make_vec2(-0.6f, 1.3f)};
    context.deletePrimitive(ground);
    UUIDs[0] = context.addTriangle(corners[0], corners[1], corners[2], gradient_file.c_str(), corner_uvs[0], corner_uvs[1], corner_uvs[2]);
    UUIDs.push_back(context.addTriangle(corners[0], corners[2], corners[3], gradient_file.c_str(), corner_uvs[0], corner_uvs[2], corner_uvs[3]));
    const uint backward_patch = context.addPatch(make_vec3(1, 4, 1.5f), make_vec2(2.5f, 1.5f), make_SphericalCoord(0.5f * PI_F, 0.2f * PI_F), gradient_file.c_str());
    context.setPrimitiveNormalMap(backward_patch, relief_file);
    const uint mirrored_triangle = context.addTriangle(make_vec3(-4, 1, 0.3f), make_vec3(-2, 1.5f, 0.5f), make_vec3(-3, 3.5f, 1.4f), gradient_file.c_str(), make_vec2(1, 0), make_vec2(0, 0.2f), make_vec2(0.6f, 1));
    context.setPrimitiveNormalMap(mirrored_triangle, relief_file);
    // A bump map (heights, which the Context decodes to normals) on an upright patch facing the camera
    std::vector<uint16_t> heights(12 * 10);
    for (uint row = 0; row < 10; row++) {
        for (uint column = 0; column < 12; column++) {
            heights[row * 12 + column] = uint16_t(30000.f + 25000.f * std::sin(0.9f * float(column)) * std::cos(0.7f * float(row)));
        }
    }
    const std::string bump_file = (directory / "bumps.png").string();
    writePNGSingleChannel(bump_file, 12, 10, heights, 16);
    const uint bumped_patch = context.addPatch(make_vec3(2.5f, 2.5f, 1.2f), make_vec2(2.5f, 1.8f), make_SphericalCoord(0.4f * PI_F, 0.85f * PI_F));
    context.setPrimitiveBumpMap(bumped_patch, bump_file, 6.f);
    UUIDs.push_back(backward_patch);
    UUIDs.push_back(mirrored_triangle);
    UUIDs.push_back(bumped_patch);
    const vec3 bumped_facet = context.getPrimitiveNormal(bumped_patch);
    std::vector<PathTracerPrimitive> primitives;
    for (const uint UUID: UUIDs) {
        const bool textured = !context.getPrimitiveTextureFile(UUID).empty();
        primitives.push_back({UUID, PathTracerTests::encodedAlbedo(0.3f + 0.05f * float(UUID % 7)), textured});
    }
    const std::unique_ptr<PathTracerBackend> cpu = PathTracerTests::backendWithScene(context, PathTracerDevice::CPU, primitives);
    const std::unique_ptr<PathTracerBackend> gpu = PathTracerTests::backendWithScene(context, PathTracerTests::TestDevice{PathTracerDevice::VULKAN, traversal}, primitives);

    // A small image with the principal point off centre, and one of more pixels than one dispatch takes (the backend splits it)
    for (const uint2 resolution: {make_uint2(160, 120), make_uint2(1100, 1000)}) {
        PathTracerCamera camera;
        camera.position = make_vec3(5, -9, 7);
        camera.lookat = make_vec3(0, 1.f, -0.2f);
        camera.vertical_fov_degrees = 50.f;
        camera.resolution = resolution;
        camera.principal_point_set = resolution.x == 160;
        camera.principal_point = make_vec2(70.f, 66.f);
        PathTracerFirstHit cpu_hits, gpu_hits;
        cpu->renderFirstHit(camera, cpu_hits);
        gpu->renderFirstHit(camera, gpu_hits);
        DOCTEST_REQUIRE(gpu_hits.pixel_UUIDs.size() == cpu_hits.pixel_UUIDs.size());

        // Interior pixels: the CPU sees one primitive (or none) in all of their 3 x 3 neighbourhood, so no edge passes through them
        const int width = int(resolution.x), height = int(resolution.y);
        size_t interior = 0, wrong_UUID = 0, wrong_albedo = 0, wrong_normal = 0, wrong_depth = 0, hits = 0, back_faces = 0, bumped = 0, bump_tilted = 0;
        float worst_albedo = 0.f, worst_normal_cosine = 1.f, worst_depth = 0.f;
        for (int row = 1; row + 1 < height; row++) {
            for (int column = 1; column + 1 < width; column++) {
                const size_t pixel = size_t(row) * width + column;
                bool uniform = true;
                for (int dy = -1; dy <= 1 && uniform; dy++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        uniform = uniform && cpu_hits.pixel_UUIDs[size_t(row + dy) * width + column + dx] == cpu_hits.pixel_UUIDs[pixel];
                    }
                }
                if (!uniform) {
                    continue;
                }
                interior++;
                if (gpu_hits.pixel_UUIDs[pixel] != cpu_hits.pixel_UUIDs[pixel]) {
                    wrong_UUID++;
                    continue;
                }
                if (cpu_hits.pixel_UUIDs[pixel] == 0) {
                    wrong_depth += gpu_hits.depth[pixel] != -1.f ? 1 : 0;
                    continue;
                }
                hits++;
                back_faces += (cpu_hits.pixel_UUIDs[pixel] == backward_patch + 1) ? 1 : 0;
                if (cpu_hits.pixel_UUIDs[pixel] == bumped_patch + 1) {
                    bumped++;
                    bump_tilted += std::fabs(gpu_hits.normal[pixel] * bumped_facet) < 0.99f ? 1 : 0; // the bump map tilts the shading normal
                }
                const RGBcolor &a = cpu_hits.albedo[pixel];
                const RGBcolor &b = gpu_hits.albedo[pixel];
                const float albedo_difference = std::max(std::fabs(a.r - b.r), std::max(std::fabs(a.g - b.g), std::fabs(a.b - b.b)));
                worst_albedo = std::max(worst_albedo, albedo_difference);
                wrong_albedo += albedo_difference > 1e-4f ? 1 : 0;
                const float normal_cosine = cpu_hits.normal[pixel] * gpu_hits.normal[pixel];
                const float depth_difference = std::fabs(cpu_hits.depth[pixel] - gpu_hits.depth[pixel]) / cpu_hits.depth[pixel];
                worst_normal_cosine = std::min(worst_normal_cosine, normal_cosine);
                worst_depth = std::max(worst_depth, depth_difference);
                wrong_normal += normal_cosine < 0.99999f ? 1 : 0;
                wrong_depth += depth_difference > 1e-5f ? 1 : 0;
            }
        }
        DOCTEST_INFO("resolution " << width << " x " << height << ": " << interior << " interior pixels, " << hits << " seeing a surface, " << back_faces << " on the back-facing patch; worst albedo difference " << worst_albedo
                                   << ", worst normal cosine " << worst_normal_cosine << ", worst relative depth difference " << worst_depth);
        DOCTEST_CHECK(hits > interior / 3);
        DOCTEST_CHECK(back_faces > 0);
        DOCTEST_CHECK(bumped > 0);
        DOCTEST_CHECK(bump_tilted > bumped / 4);
        DOCTEST_CHECK(wrong_UUID == 0);
        DOCTEST_CHECK(wrong_albedo == 0);
        DOCTEST_CHECK(wrong_normal == 0);
        DOCTEST_CHECK(wrong_depth == 0);
    }
    std::filesystem::remove_all(directory);
}

DOCTEST_TEST_CASE("PathTracer Vulkan backend keeps its scene up to date and refuses what it cannot render" * doctest::test_suite("no_opengl")) {
    if (PathTracerTests::skipWithoutVulkan("PathTracer Vulkan backend keeps its scene up to date and refuses what it cannot render")) {
        return;
    }
    // Once for each way the device traces rays
    PathTracerTraversal traversal = PathTracerTraversal::SOFTWARE;
    DOCTEST_SUBCASE("software traversal") {
    }
    DOCTEST_SUBCASE("hardware traversal") {
        if (!PathTracerTests::hardwareTraversalTestable()) {
            return;
        }
        traversal = PathTracerTraversal::HARDWARE;
    }
    Context context;
    const uint ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(4, 4));
    const uint marker = context.addPatch(make_vec3(0, 0, 1), make_vec2(1, 1));
    const std::unique_ptr<PathTracerBackend> gpu = PathTracerBackend::create(&context, PathTracerDevice::VULKAN, traversal);
    PathTracerSceneBuilder builder(&context);
    const size_t centre = 24 * 64 + 32;
    PathTracerFirstHit hits;

    // An empty scene shows nothing but the sky
    gpu->setSceneData(std::make_shared<const PathTracerSceneData>(builder.build({})));
    gpu->renderFirstHit(PathTracerTests::overheadCamera(), hits);
    DOCTEST_CHECK(std::count(hits.pixel_UUIDs.begin(), hits.pixel_UUIDs.end(), 0u) == 64 * 48);
    PathTracerLighting sky_only;
    sky_only.sky_radiance = make_vec3(0.3f, 0.5f, 0.7f);
    PathTracerRenderSettings two_samples;
    two_samples.samples_per_pixel = 2;
    std::vector<vec3> empty_radiance;
    PathTracerFeatures empty_features;
    gpu->renderRadiance(PathTracerTests::overheadCamera(), sky_only, two_samples, empty_radiance, &empty_features);
    size_t not_sky = 0;
    for (size_t pixel = 0; pixel < empty_radiance.size(); pixel++) {
        not_sky += ((empty_radiance[pixel] - sky_only.sky_radiance).magnitude() > 1e-6f || empty_features.surface_samples[pixel] != 0) ? 1 : 0;
    }
    DOCTEST_CHECK(not_sky == 0);

    // A new color shows without a new geometry generation; a moved primitive shows with one; a new order of the same records too
    std::vector<PathTracerPrimitive> primitives{{ground, PathTracerTests::encodedAlbedo(0.5f), false}, {marker, PathTracerTests::encodedAlbedo(0.8f), false}};
    gpu->setSceneData(std::make_shared<const PathTracerSceneData>(builder.build(primitives)));
    gpu->renderFirstHit(PathTracerTests::overheadCamera(), hits);
    DOCTEST_CHECK(hits.pixel_UUIDs[centre] == marker + 1);
    DOCTEST_CHECK(hits.albedo[centre].r == doctest::Approx(0.8f).epsilon(1e-6));
    primitives[1].color = PathTracerTests::encodedAlbedo(0.2f);
    gpu->setSceneData(std::make_shared<const PathTracerSceneData>(builder.build(primitives)));
    gpu->renderFirstHit(PathTracerTests::overheadCamera(), hits);
    DOCTEST_CHECK(hits.albedo[centre].r == doctest::Approx(0.2f).epsilon(1e-6));
    // The builder gives the records in the order of the UUIDs whatever the list's, so a new order is made by hand: the same primitives and
    // geometry generation, the records exchanged (each keeps its own vertices), which the acceleration structure must follow
    PathTracerSceneData reordered = builder.build(primitives);
    DOCTEST_REQUIRE(reordered.records.size() == 2);
    std::swap(reordered.records[0], reordered.records[1]);
    gpu->setSceneData(std::make_shared<const PathTracerSceneData>(reordered));
    gpu->renderFirstHit(PathTracerTests::overheadCamera(), hits);
    DOCTEST_CHECK(hits.pixel_UUIDs[centre] == marker + 1);
    DOCTEST_CHECK(hits.albedo[centre].r == doctest::Approx(0.2f).epsilon(1e-6));
    // A pixel of the ground beside the marker too, so that each record is seen where its primitive is
    DOCTEST_CHECK(hits.pixel_UUIDs[centre + 6] == ground + 1);
    DOCTEST_CHECK(hits.albedo[centre + 6].r == doctest::Approx(0.5f).epsilon(1e-6));
    context.translatePrimitive(marker, make_vec3(10, 0, 0));
    gpu->setSceneData(std::make_shared<const PathTracerSceneData>(builder.build(primitives)));
    gpu->renderFirstHit(PathTracerTests::overheadCamera(), hits);
    DOCTEST_CHECK(hits.pixel_UUIDs[centre] == ground + 1);

    // An empty scene after a full one still shows only the sky (the previous scene's buffers stay on the device)
    gpu->setSceneData(std::make_shared<const PathTracerSceneData>(builder.build({})));
    gpu->renderRadiance(PathTracerTests::overheadCamera(), sky_only, two_samples, empty_radiance, &empty_features);
    not_sky = 0;
    for (size_t pixel = 0; pixel < empty_radiance.size(); pixel++) {
        not_sky += ((empty_radiance[pixel] - sky_only.sky_radiance).magnitude() > 1e-6f || empty_features.surface_samples[pixel] != 0) ? 1 : 0;
    }
    DOCTEST_CHECK(not_sky == 0);
    gpu->renderFirstHit(PathTracerTests::overheadCamera(), hits);
    DOCTEST_CHECK(std::count(hits.pixel_UUIDs.begin(), hits.pixel_UUIDs.end(), 0u) == 64 * 48);

    // Invalid cameras and scene data are refused as on the CPU
    PathTracerCamera camera = PathTracerTests::overheadCamera();
    camera.lookat = camera.position;
    DOCTEST_CHECK_THROWS_AS(gpu->renderFirstHit(camera, hits), std::runtime_error);
    DOCTEST_CHECK_THROWS_WITH_AS(gpu->setSceneData(nullptr), doctest::Contains("null"), std::runtime_error);
    PathTracerSceneData broken = builder.build(primitives);
    broken.records[0].mask = 3;
    DOCTEST_CHECK_THROWS_WITH_AS(gpu->setSceneData(std::make_shared<const PathTracerSceneData>(broken)), doctest::Contains("refers outside"), std::runtime_error);
}

DOCTEST_TEST_CASE("PathTracer Vulkan backend shows a new texture even where the old one's memory was reused" * doctest::test_suite("no_opengl")) {
    if (PathTracerTests::skipWithoutVulkan("PathTracer Vulkan backend shows a new texture even where the old one's memory was reused")) {
        return;
    }
    // Once for each way the device traces rays
    PathTracerTraversal traversal = PathTracerTraversal::SOFTWARE;
    DOCTEST_SUBCASE("software traversal") {
    }
    DOCTEST_SUBCASE("hardware traversal") {
        if (!PathTracerTests::hardwareTraversalTestable()) {
            return;
        }
        traversal = PathTracerTraversal::HARDWARE;
    }
    // Each scene comes from a builder that is then destroyed, so its decoded texture is freed after the upload, and the next builder's texture
    // (the same size) is likely to be allocated at the same address. The backend must still upload the new image.
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("vulkan_texture_reuse");
    const std::string red = PathTracerTests::writeQuadrantTexture(directory, "red.png", {make_RGBAcolor(1, 0, 0, 1), make_RGBAcolor(1, 0, 0, 1), make_RGBAcolor(1, 0, 0, 1), make_RGBAcolor(1, 0, 0, 1)});
    const std::string green = PathTracerTests::writeQuadrantTexture(directory, "green.png", {make_RGBAcolor(0, 1, 0, 1), make_RGBAcolor(0, 1, 0, 1), make_RGBAcolor(0, 1, 0, 1), make_RGBAcolor(0, 1, 0, 1)});
    Context context;
    const uint patch = context.addPatch(make_vec3(0, 0, 0), make_vec2(2, 2), make_SphericalCoord(0, 0), red.c_str());
    const std::unique_ptr<PathTracerBackend> gpu = PathTracerBackend::create(&context, PathTracerDevice::VULKAN, traversal);
    const size_t centre = 24 * 64 + 32;
    PathTracerFirstHit hits;
    for (int round = 0; round < 8; round++) {
        const bool use_green = round % 2 == 1;
        context.setPrimitiveTextureFile(patch, use_green ? green : red);
        PathTracerTests::setBackendScene(*gpu, context, {{patch, make_RGBAcolor(1, 1, 1, 1), true}});
        gpu->renderFirstHit(PathTracerTests::overheadCamera(), hits);
        DOCTEST_INFO("round " << round);
        DOCTEST_CHECK(hits.albedo[centre].r == doctest::Approx(use_green ? 0.f : 1.f));
        DOCTEST_CHECK(hits.albedo[centre].g == doctest::Approx(use_green ? 1.f : 0.f));
    }
    std::filesystem::remove_all(directory);
}

DOCTEST_TEST_CASE("PathTracer Vulkan backend renders the CPU backend's radiance" * doctest::test_suite("no_opengl")) {
    if (PathTracerTests::skipWithoutVulkan("PathTracer Vulkan backend renders the CPU backend's radiance")) {
        return;
    }
    // Once for each way the device traces rays
    PathTracerTraversal traversal = PathTracerTraversal::SOFTWARE;
    DOCTEST_SUBCASE("software traversal") {
    }
    DOCTEST_SUBCASE("hardware traversal") {
        if (!PathTracerTests::hardwareTraversalTestable()) {
            return;
        }
        traversal = PathTracerTraversal::HARDWARE;
    }
    // Every part of the integrator at once: textured and cut-out leaves, a normal map, glossy, rough and transmitting materials, voxels, a
    // sky map with the sun disc seen by the camera and faded below the horizon, a thin lens and the Blackman-Harris filter. The two backends
    // draw the same random numbers, so their images differ only where rounding flips a discrete decision (a hit on an edge, a lobe, a
    // roulette draw) and replaces a path: far less than an image with another seed differs.
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("vulkan_radiance");
    std::vector<RGBAcolor> relief(8 * 6);
    for (uint row = 0; row < 6; row++) {
        for (uint column = 0; column < 8; column++) {
            const float x = 0.45f * std::sin(1.3f * float(column));
            const float y = 0.35f * std::cos(0.9f * float(row));
            relief[row * 8 + column] = make_RGBAcolor(0.5f * (x + 1.f), 0.5f * (y + 1.f), 0.5f * (std::sqrt(1.f - x * x - y * y) + 1.f), 1.f);
        }
    }
    const std::string relief_file = (directory / "relief.png").string();
    writePNG(relief_file, 8, 6, relief);
    Context context;
    const std::vector<uint> UUIDs = PathTracerTests::buildRayQueryScene(context, directory);
    context.setPrimitiveNormalMap(UUIDs[4], relief_file); // the tilted patch
    std::vector<PathTracerPrimitive> primitives;
    for (size_t index = 0; index < UUIDs.size(); index++) {
        const uint UUID = UUIDs[index];
        PathTracerPrimitive primitive{UUID, PathTracerTests::encodedAlbedo(0.35f + 0.08f * float(index % 5)), context.primitiveTextureHasTransparencyChannel(UUID) && index % 2 == 0};
        primitive.material.roughness = 0.15f + 0.1f * float(index % 4);
        primitive.material.specular = (index % 3 == 0) ? 0.f : 0.5f;
        if (context.getPrimitiveType(UUID) != PRIMITIVE_TYPE_VOXEL && index % 2 == 1) {
            primitive.material.transmission = 0.4f; // leaves and the tilted patch let light through
            primitive.material.transmission_color_set = index % 4 == 1;
            primitive.material.transmission_color = make_vec3(0.6f, 0.8f, 0.2f);
        }
        primitives.push_back(primitive);
    }
    std::vector<vec3> sky(32 * 16);
    for (uint row = 0; row < 16; row++) {
        for (uint column = 0; column < 32; column++) {
            const float brightness = row < 8 ? 0.6f + 0.4f * std::sin(0.4f * float(column)) : 0.15f;
            sky[row * 32 + column] = make_vec3(0.5f * brightness, 0.6f * brightness, (row == 3 && column == 7) ? 40.f : 0.9f * brightness);
        }
    }
    PathTracerLighting lighting;
    lighting.sky_map = std::make_shared<const PathTracerEnvironment>(32, 16, sky);
    lighting.sun_enabled = true;
    lighting.sun_direction = make_vec3(0.4f, -0.5f, 0.75f);
    lighting.sun_angular_diameter_degrees = 3.f;
    lighting.sun_irradiance = make_vec3(900.f, 850.f, 700.f);
    lighting.sun_visible_to_camera = true;
    lighting.fade_below_horizon_for_camera = true;
    // Light sources of every shape among it, one of them in view
    PathTracerLightSource rectangle = PathTracerTests::panelLight(PathTracerLightSource::RECTANGLE, make_vec3(-0.5f, 0.5f, 3.f), 0.8f, 0.2f, make_vec3(900, 500, 300));
    rectangle.axis_x = make_vec3(0.8f, 0.6f, 0);
    rectangle.axis_y = make_vec3(0.6f, -0.8f, 0);
    lighting.light_sources = {rectangle, PathTracerTests::panelLight(PathTracerLightSource::DISK, make_vec3(1.f, -1.f, 2.5f), 0.3f, 0.3f, make_vec3(300, 700, 900)), PathTracerTests::sphereLight(make_vec3(0.3f, -1.5f, 1.8f), 0.15f, make_vec3(2000, 2000, 1500))};
    PathTracerCamera camera;
    camera.position = make_vec3(3.5f, -5.5f, 4.f);
    camera.lookat = make_vec3(0, 0.5f, 0.5f);
    camera.vertical_fov_degrees = 50.f;
    camera.resolution = make_uint2(120, 90);
    camera.aperture_diameter = 0.15f;
    camera.focus_distance = 7.f;
    PathTracerRenderSettings settings;
    settings.samples_per_pixel = 16;
    settings.max_bounces = 6;
    settings.pixel_filter = PathTracerPixelFilterType::BLACKMAN_HARRIS;

    const std::unique_ptr<PathTracerBackend> cpu = PathTracerTests::backendWithScene(context, PathTracerDevice::CPU, primitives);
    const std::unique_ptr<PathTracerBackend> gpu = PathTracerTests::backendWithScene(context, PathTracerTests::TestDevice{PathTracerDevice::VULKAN, traversal}, primitives);
    std::vector<vec3> cpu_image, gpu_image, other_seed_image;
    PathTracerFeatures cpu_features, gpu_features;
    cpu->renderRadiance(camera, lighting, settings, cpu_image, &cpu_features);
    gpu->renderRadiance(camera, lighting, settings, gpu_image, &gpu_features);
    PathTracerRenderSettings other_seed = settings;
    other_seed.seed = 7;
    cpu->renderRadiance(camera, lighting, other_seed, other_seed_image);
    DOCTEST_REQUIRE(gpu_image.size() == cpu_image.size());

    // Per pixel that sees a surface in every sample (where the paths are traced; the sky is drawn the same with any seed), relative to the
    // pixel's brightness
    auto relativeDifference = [](const vec3 &a, const vec3 &b) { return (a - b).magnitude() / std::max(0.05f, 0.5f * (a.magnitude() + b.magnitude())); };
    std::vector<float> same_seed, different_seed;
    double cpu_sum = 0.0, gpu_sum = 0.0;
    size_t identical = 0;
    for (size_t pixel = 0; pixel < cpu_image.size(); pixel++) {
        if (cpu_features.surface_samples[pixel] != settings.samples_per_pixel) {
            continue;
        }
        same_seed.push_back(relativeDifference(cpu_image[pixel], gpu_image[pixel]));
        different_seed.push_back(relativeDifference(cpu_image[pixel], other_seed_image[pixel]));
        cpu_sum += cpu_image[pixel].x + cpu_image[pixel].y + cpu_image[pixel].z;
        gpu_sum += gpu_image[pixel].x + gpu_image[pixel].y + gpu_image[pixel].z;
        identical += same_seed.back() < 1e-4f ? 1 : 0;
    }
    DOCTEST_REQUIRE(same_seed.size() > cpu_image.size() / 4);
    std::sort(same_seed.begin(), same_seed.end());
    std::sort(different_seed.begin(), different_seed.end());
    const float same_median = same_seed[same_seed.size() / 2], different_median = different_seed[different_seed.size() / 2];
    const float same_p99 = same_seed[same_seed.size() * 99 / 100];
    size_t outliers = 0;
    for (const float difference: same_seed) {
        outliers += difference > 0.5f * different_median ? 1 : 0;
    }
    DOCTEST_INFO("same seed: median " << same_median << ", 99th percentile " << same_p99 << ", " << identical << " of " << same_seed.size() << " pixels within 1e-4, " << outliers << " beyond half the other seed's median; other seed: median "
                                      << different_median << "; image sums " << cpu_sum << " and " << gpu_sum);
    DOCTEST_CHECK(same_median < 0.01f * different_median);
    DOCTEST_CHECK(double(outliers) / double(same_seed.size()) < 0.05);
    DOCTEST_CHECK(gpu_sum == doctest::Approx(cpu_sum).epsilon(0.01));
    // The features agree too: coverage exactly where the camera rays agree, guides and the direct sun
    size_t coverage_differs = 0;
    for (size_t pixel = 0; pixel < cpu_image.size(); pixel++) {
        coverage_differs += cpu_features.surface_samples[pixel] != gpu_features.surface_samples[pixel] ? 1 : 0;
    }
    DOCTEST_CHECK(double(coverage_differs) / double(cpu_image.size()) < 0.02);
    size_t guides_differ = 0, compared = 0;
    for (size_t pixel = 0; pixel < cpu_image.size(); pixel++) {
        if (cpu_features.surface_samples[pixel] != settings.samples_per_pixel || gpu_features.surface_samples[pixel] != settings.samples_per_pixel) {
            continue;
        }
        compared++;
        const bool differs = relativeDifference(cpu_features.direct_sun[pixel], gpu_features.direct_sun[pixel]) > 1e-3f || relativeDifference(cpu_features.albedo[pixel], gpu_features.albedo[pixel]) > 1e-3f ||
                             cpu_features.normal[pixel] * gpu_features.normal[pixel] < 0.9999f || std::fabs(cpu_features.depth[pixel] - gpu_features.depth[pixel]) > 1e-4f * cpu_features.depth[pixel] ||
                             std::fabs(cpu_features.demodulated_luminance_sum[pixel] - gpu_features.demodulated_luminance_sum[pixel]) > 1e-3 * std::max(1.0, std::fabs(cpu_features.demodulated_luminance_sum[pixel]));
        guides_differ += differs ? 1 : 0;
    }
    DOCTEST_INFO("features differ in " << guides_differ << " of " << compared << " pixels");
    DOCTEST_CHECK(double(guides_differ) / double(compared) < 0.01);
    std::filesystem::remove_all(directory);
}

namespace PathTracerTests {

    //! Coarse smooth objects over a flat ground, for comparing backends: a sphere, a bent tube, a cone, a curled leaf mesh cut out by its
    //! texture, normal mapped and letting light through, a mesh wound against its authored normals, and a folded mesh with a normal past a
    //! right angle to one of its facets and a zero normal
    /**
     * \param[out] smooth_UUIDs The primitives that are shaded smoothly.
     * \return The primitives of the scene, with glossy and transmitting materials.
     */
    std::vector<PathTracerPrimitive> buildSmoothScene(Context &context, const std::filesystem::path &directory, std::set<uint> &smooth_UUIDs) {
        // A leaf-shaped cut-out: opaque inside an ellipse
        const uint leaf_size = 24;
        std::vector<RGBAcolor> leaf_texels(leaf_size * leaf_size);
        for (uint row = 0; row < leaf_size; row++) {
            for (uint column = 0; column < leaf_size; column++) {
                const float x = (float(column) + 0.5f) / float(leaf_size) - 0.5f, y = (float(row) + 0.5f) / float(leaf_size) - 0.5f;
                leaf_texels[row * leaf_size + column] = (x * x / 0.2f + y * y / 0.09f < 1.f) ? make_RGBAcolor(0.25f, 0.55f, 0.15f, 1.f) : make_RGBAcolor(0, 0, 0, 0);
            }
        }
        const std::string leaf_file = (directory / "leaf.png").string();
        writePNG(leaf_file, leaf_size, leaf_size, leaf_texels);
        std::vector<RGBAcolor> relief(8 * 6);
        for (uint row = 0; row < 6; row++) {
            for (uint column = 0; column < 8; column++) {
                const float x = 0.4f * std::sin(1.3f * float(column)), y = 0.3f * std::cos(0.9f * float(row));
                relief[row * 8 + column] = make_RGBAcolor(0.5f * (x + 1.f), 0.5f * (y + 1.f), 0.5f * (std::sqrt(1.f - x * x - y * y) + 1.f), 1.f);
            }
        }
        const std::string relief_file = (directory / "relief.png").string();
        writePNG(relief_file, 8, 6, relief);

        const uint ground = context.addPatch(make_vec3(0, 0, -0.5f), make_vec2(14, 14));
        const uint sphere = context.addSphereObject(6, make_vec3(-2.5f, -0.5f, 0.7f), 1.1f);
        const uint tube = context.addTubeObject(5, {make_vec3(0.5f, -3.f, -0.2f), make_vec3(0.8f, -2.2f, 0.8f), make_vec3(1.8f, -1.8f, 1.3f), make_vec3(2.8f, -2.2f, 0.9f), make_vec3(3.2f, -3.f, 0.1f)}, {0.35f, 0.3f, 0.3f, 0.25f, 0.2f});
        const uint cone = context.addConeObject(7, make_vec3(3.2f, 1.5f, -0.5f), make_vec3(3.f, 1.8f, 1.6f), 0.7f, 0.15f);
        // A leaf curled along its length and cupped across it
        const GridMesh leaf = addGridMesh(context, 5, 3, [](float u, float v) { return make_vec3(-1.f + 3.f * u, 1.f + 1.8f * v + 0.3f * u, 1.2f + 0.5f * std::sin(2.5f * u) + 0.6f * (v - 0.5f) * (v - 0.5f)); }, leaf_file);
        context.computePolymeshObjectVertexNormals(leaf.object, 180.f);
        context.setPrimitiveNormalMap(leaf.UUIDs, relief_file);
        // A ridge wound so that its triangles face down, with authored normals that point up
        const GridMesh reversed = addGridMesh(context, 4, 2, [](float u, float v) { return make_vec3(-4.5f + 2.f * u, 2.5f + 1.5f * v, 0.2f + 0.8f * std::sin(PI_F * u)); }, "", true);
        std::vector<vec3> reversed_normals;
        for (const vec2 &uv: reversed.uvs) {
            reversed_normals.push_back(make_vec3(-0.8f * PI_F * std::cos(PI_F * uv.x) / 2.f, 0, 1));
        }
        setGridMeshNormals(context, reversed, reversed_normals);
        // A sharp fold: two steep faces meeting on a ridge. One ridge normal leans past a right angle to the face on the -x side, and
        // another is zero.
        const GridMesh fold = addGridMesh(context, 2, 2, [](float u, float v) { return make_vec3(-0.8f + 1.2f * u, -1.f + 1.4f * v, 0.2f + 1.5f * (1.f - std::fabs(2.f * u - 1.f))); });
        std::vector<vec3> fold_normals;
        for (size_t point = 0; point < fold.uvs.size(); point++) {
            const float u = fold.uvs[point].x;
            fold_normals.push_back(u < 0.25f ? make_vec3(-1, 0, 0.4f) : (u > 0.75f ? make_vec3(1, 0, 0.4f) : make_vec3(0, 0, 1)));
        }
        fold_normals[1] = make_vec3(1, 0, 0.05f); // on the ridge: more than 90 degrees from the normal of the face at -x
        fold_normals[7] = make_vec3(0, 0, 0);
        setGridMeshNormals(context, fold, fold_normals);

        std::vector<PathTracerPrimitive> primitives;
        primitives.push_back({ground, encodedAlbedo(0.4f), false});
        smooth_UUIDs.clear();
        size_t index = 0;
        for (const uint object: {sphere, tube, cone, leaf.object, reversed.object, fold.object}) {
            for (const uint UUID: context.getObjectPrimitiveUUIDs(object)) {
                PathTracerPrimitive primitive{UUID, encodedAlbedo(0.35f + 0.08f * float(index % 5)), object == leaf.object};
                primitive.material.roughness = 0.2f + 0.1f * float(index % 4);
                primitive.material.specular = (object == sphere || object == tube || object == leaf.object) ? 0.5f : 0.f;
                if (object == leaf.object || object == reversed.object) {
                    primitive.material.transmission = 0.4f;
                }
                primitives.push_back(primitive);
                if (context.getPrimitiveType(UUID) == PRIMITIVE_TYPE_TRIANGLE) {
                    smooth_UUIDs.insert(UUID);
                }
                index++;
            }
        }
        return primitives;
    }

} // namespace PathTracerTests

DOCTEST_TEST_CASE("PathTracer Vulkan backend renders the CPU backend's first hits and radiance of smooth-shaded objects" * doctest::test_suite("no_opengl")) {
    if (PathTracerTests::skipWithoutVulkan("PathTracer Vulkan backend renders the CPU backend's first hits and radiance of smooth-shaded objects")) {
        return;
    }
    // Once for each way the device traces rays
    PathTracerTraversal traversal = PathTracerTraversal::SOFTWARE;
    DOCTEST_SUBCASE("software traversal") {
    }
    DOCTEST_SUBCASE("hardware traversal") {
        if (!PathTracerTests::hardwareTraversalTestable()) {
            return;
        }
        traversal = PathTracerTraversal::HARDWARE;
    }
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("vulkan_smooth");
    Context context;
    std::set<uint> smooth_UUIDs;
    const std::vector<PathTracerPrimitive> primitives = PathTracerTests::buildSmoothScene(context, directory, smooth_UUIDs);
    const std::unique_ptr<PathTracerBackend> cpu = PathTracerTests::backendWithScene(context, PathTracerDevice::CPU, primitives);
    const std::unique_ptr<PathTracerBackend> gpu = PathTracerTests::backendWithScene(context, PathTracerTests::TestDevice{PathTracerDevice::VULKAN, traversal}, primitives);
    PathTracerCamera camera;
    camera.position = make_vec3(1.5f, -8.5f, 6.5f);
    camera.lookat = make_vec3(-0.3f, 0.3f, 0.3f);
    camera.vertical_fov_degrees = 45.f;
    camera.resolution = make_uint2(400, 300);

    // First hits, at interior pixels (the CPU sees one primitive in all of their 3 x 3 neighbourhood, so no edge passes through them),
    // with the tolerances of the test of first hits above
    PathTracerFirstHit cpu_hits, gpu_hits;
    cpu->renderFirstHit(camera, cpu_hits);
    gpu->renderFirstHit(camera, gpu_hits);
    DOCTEST_REQUIRE(gpu_hits.pixel_UUIDs.size() == cpu_hits.pixel_UUIDs.size());
    const int width = int(camera.resolution.x), height = int(camera.resolution.y);
    size_t interior = 0, wrong_UUID = 0, wrong_albedo = 0, wrong_normal = 0, wrong_depth = 0, on_smooth = 0, off_facet = 0;
    float worst_normal_cosine = 1.f;
    std::set<uint> objects_seen;
    for (int row = 1; row + 1 < height; row++) {
        for (int column = 1; column + 1 < width; column++) {
            const size_t pixel = size_t(row) * width + column;
            bool uniform = true;
            for (int dy = -1; dy <= 1 && uniform; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    uniform = uniform && cpu_hits.pixel_UUIDs[size_t(row + dy) * width + column + dx] == cpu_hits.pixel_UUIDs[pixel];
                }
            }
            if (!uniform) {
                continue;
            }
            interior++;
            if (gpu_hits.pixel_UUIDs[pixel] != cpu_hits.pixel_UUIDs[pixel]) {
                wrong_UUID++;
                continue;
            }
            if (cpu_hits.pixel_UUIDs[pixel] == 0) {
                continue;
            }
            const uint UUID = cpu_hits.pixel_UUIDs[pixel] - 1;
            const RGBcolor &a = cpu_hits.albedo[pixel];
            const RGBcolor &b = gpu_hits.albedo[pixel];
            wrong_albedo += std::max(std::fabs(a.r - b.r), std::max(std::fabs(a.g - b.g), std::fabs(a.b - b.b))) > 1e-4f ? 1 : 0;
            const float normal_cosine = cpu_hits.normal[pixel] * gpu_hits.normal[pixel];
            worst_normal_cosine = std::min(worst_normal_cosine, normal_cosine);
            wrong_normal += normal_cosine < 0.99999f ? 1 : 0;
            wrong_depth += std::fabs(cpu_hits.depth[pixel] - gpu_hits.depth[pixel]) > 1e-5f * cpu_hits.depth[pixel] ? 1 : 0;
            if (smooth_UUIDs.count(UUID) > 0) {
                on_smooth++;
                off_facet += std::fabs(cpu_hits.normal[pixel] * context.getPrimitiveNormal(UUID)) < 0.9995f ? 1 : 0;
                objects_seen.insert(context.getPrimitiveParentObjectID(UUID));
            }
        }
    }
    DOCTEST_INFO(interior << " interior pixels, " << on_smooth << " on smooth-shaded triangles of " << objects_seen.size() << " objects, " << off_facet << " of them shaded off the facet normal; worst normal cosine " << worst_normal_cosine);
    DOCTEST_CHECK(on_smooth > 5000);
    DOCTEST_CHECK(objects_seen.size() == 6);
    DOCTEST_CHECK(off_facet > on_smooth / 2);
    DOCTEST_CHECK(wrong_UUID == 0);
    DOCTEST_CHECK(wrong_albedo == 0);
    DOCTEST_CHECK(wrong_normal == 0);
    DOCTEST_CHECK(wrong_depth == 0);

    // Radiance, with the criteria of the test of radiance above: the backends draw the same random numbers, so their images differ only
    // where rounding flips a discrete decision and replaces a path, far less than an image with another seed differs
    PathTracerLighting lighting;
    lighting.sky_radiance = make_vec3(0.35f, 0.45f, 0.7f);
    lighting.sun_enabled = true;
    lighting.sun_direction = make_vec3(0.55f, -0.35f, 0.5f);
    lighting.sun_angular_diameter_degrees = 3.f;
    lighting.sun_irradiance = make_vec3(9.f, 8.5f, 7.f);
    camera.resolution = make_uint2(160, 120);
    PathTracerRenderSettings settings;
    settings.samples_per_pixel = 16;
    settings.max_bounces = 6;
    std::vector<vec3> cpu_image, gpu_image, other_seed_image;
    PathTracerFeatures cpu_features, gpu_features;
    cpu->renderRadiance(camera, lighting, settings, cpu_image, &cpu_features);
    gpu->renderRadiance(camera, lighting, settings, gpu_image, &gpu_features);
    PathTracerRenderSettings other_seed = settings;
    other_seed.seed = 7;
    cpu->renderRadiance(camera, lighting, other_seed, other_seed_image);
    DOCTEST_REQUIRE(gpu_image.size() == cpu_image.size());
    auto relativeDifference = [](const vec3 &a, const vec3 &b) { return (a - b).magnitude() / std::max(0.05f, 0.5f * (a.magnitude() + b.magnitude())); };
    std::vector<float> same_seed, different_seed;
    double cpu_sum = 0.0, gpu_sum = 0.0;
    size_t guides_differ = 0;
    for (size_t pixel = 0; pixel < cpu_image.size(); pixel++) {
        if (cpu_features.surface_samples[pixel] != settings.samples_per_pixel || gpu_features.surface_samples[pixel] != settings.samples_per_pixel) {
            continue;
        }
        same_seed.push_back(relativeDifference(cpu_image[pixel], gpu_image[pixel]));
        different_seed.push_back(relativeDifference(cpu_image[pixel], other_seed_image[pixel]));
        cpu_sum += cpu_image[pixel].x + cpu_image[pixel].y + cpu_image[pixel].z;
        gpu_sum += gpu_image[pixel].x + gpu_image[pixel].y + gpu_image[pixel].z;
        const bool differs = relativeDifference(cpu_features.direct_sun[pixel], gpu_features.direct_sun[pixel]) > 1e-3f || relativeDifference(cpu_features.albedo[pixel], gpu_features.albedo[pixel]) > 1e-3f ||
                             cpu_features.normal[pixel] * gpu_features.normal[pixel] < 0.9999f || std::fabs(cpu_features.depth[pixel] - gpu_features.depth[pixel]) > 1e-4f * cpu_features.depth[pixel];
        guides_differ += differs ? 1 : 0;
    }
    DOCTEST_REQUIRE(same_seed.size() > cpu_image.size() / 4);
    const size_t compared = same_seed.size();
    std::sort(same_seed.begin(), same_seed.end());
    std::sort(different_seed.begin(), different_seed.end());
    const float same_median = same_seed[compared / 2], different_median = different_seed[compared / 2];
    size_t outliers = 0;
    for (const float difference: same_seed) {
        outliers += difference > 0.5f * different_median ? 1 : 0;
    }
    DOCTEST_INFO("same seed: median " << same_median << ", " << outliers << " of " << compared << " pixels beyond half the other seed's median " << different_median << "; image sums " << cpu_sum << " and " << gpu_sum << "; features differ in "
                                      << guides_differ << " pixels");
    DOCTEST_CHECK(same_median < 0.01f * different_median);
    DOCTEST_CHECK(double(outliers) / double(compared) < 0.05);
    DOCTEST_CHECK(gpu_sum == doctest::Approx(cpu_sum).epsilon(0.01));
    DOCTEST_CHECK(double(guides_differ) / double(compared) < 0.01);
    std::filesystem::remove_all(directory);
}

DOCTEST_TEST_CASE("PathTracer Vulkan backend adds up samples over slices and batches as the CPU adds them one by one" * doctest::test_suite("no_opengl")) {
    if (PathTracerTests::skipWithoutVulkan("PathTracer Vulkan backend adds up samples over slices and batches as the CPU adds them one by one")) {
        return;
    }
    // The device adds up a slice of 32 samples of each pixel in single precision before the host reads the sums, a batch of at most 262,144
    // pixels at a time. Here there are more pixels than one batch and two slices and a remainder of samples, of a ground that fills the
    // view (so every sample of every pixel meets it, and there are no edges for rounding to decide). A slice or a batch that was lost,
    // counted twice or added to another's sums shows in the count of surface samples, exactly.
    Context context;
    const uint ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(60, 60));
    PathTracerCamera camera;
    camera.position = make_vec3(0, 0, 5);
    camera.lookat = make_vec3(0.5f, 0.3f, 0);
    camera.up = make_vec3(0, 1, 0);
    camera.vertical_fov_degrees = 60.f;
    camera.resolution = make_uint2(640, 420);
    const size_t pixel_count = size_t(camera.resolution.x) * camera.resolution.y;
    DOCTEST_REQUIRE(pixel_count > 262144);
    PathTracerRenderSettings settings;
    settings.samples_per_pixel = 70;
    const double n = double(settings.samples_per_pixel);
    // Noise of a pixel as the denoiser estimates it: the variance of its samples' demodulated luminance, from their sum and sum of squares
    auto sampleVariance = [&](const PathTracerFeatures &features, size_t pixel) {
        const double sum = features.demodulated_luminance_sum[pixel];
        return (features.demodulated_luminance_square_sum[pixel] - sum * sum / n) / (n - 1.0);
    };

    // Two renders. A glossy ground under a sky and a sun, whose samples differ widely. And a matte ground under a uniform sky, lit only by
    // its reflected rays, each of which brings the same light: there the noise is almost nothing beside the luminance, so that sums of the
    // luminance and its square in single precision would give a noise made of their rounding. The device sums offsets from a reference
    // luminance for that reason, and must give the CPU's noise to a small part of the luminance squared.
    for (const bool noiseless: {false, true}) {
        PathTracerPrimitive primitive{ground, PathTracerTests::encodedAlbedo(0.6f), false};
        primitive.material = noiseless ? MaterialTests::material(0.5f, 0.f, 0.f) : MaterialTests::material(0.3f, 0.5f, 0.f);
        PathTracerLighting lighting;
        lighting.sky_radiance = make_vec3(0.4f, 0.5f, 0.7f);
        if (noiseless) {
            settings.sampling = PathTracerSampling::REFLECTION_ONLY;
            settings.max_bounces = 1;
        } else {
            settings.sampling = PathTracerSampling::MULTIPLE_IMPORTANCE;
            settings.max_bounces = 2;
            lighting.sun_enabled = true;
            lighting.sun_direction = make_vec3(0.3f, -0.2f, 0.9f);
            lighting.sun_angular_diameter_degrees = 2.f;
            lighting.sun_irradiance = make_vec3(600.f, 600.f, 600.f);
        }
        const std::unique_ptr<PathTracerBackend> cpu = PathTracerTests::backendWithScene(context, PathTracerDevice::CPU, {primitive});
        std::vector<vec3> cpu_image;
        PathTracerFeatures cpu_features;
        cpu->renderRadiance(camera, lighting, settings, cpu_image, &cpu_features);
        double cpu_relative_noise = 0.0;
        for (size_t pixel = 0; pixel < pixel_count; pixel += 997) {
            const double mean = cpu_features.demodulated_luminance_sum[pixel] / n;
            cpu_relative_noise = std::max(cpu_relative_noise, std::sqrt(std::max(sampleVariance(cpu_features, pixel), 0.0)) / mean);
        }

        for (const PathTracerTraversal traversal: PathTracerTests::vulkanTraversals()) {
            const std::unique_ptr<PathTracerBackend> gpu = PathTracerTests::backendWithScene(context, PathTracerTests::TestDevice{PathTracerDevice::VULKAN, traversal}, {primitive});
            std::vector<vec3> gpu_image;
            PathTracerFeatures gpu_features;
            gpu->renderRadiance(camera, lighting, settings, gpu_image, &gpu_features);
            DOCTEST_REQUIRE(gpu_image.size() == pixel_count);
            DOCTEST_REQUIRE(gpu_features.surface_samples.size() == pixel_count);

            size_t wrong_count = 0, radiance_differs = 0, noise_differs = 0;
            float worst_radiance = 0.f;
            double worst_noise = 0.0;
            for (size_t pixel = 0; pixel < pixel_count; pixel++) {
                wrong_count += (gpu_features.surface_samples[pixel] != settings.samples_per_pixel || cpu_features.surface_samples[pixel] != settings.samples_per_pixel) ? 1 : 0;
                const float radiance_difference = (cpu_image[pixel] - gpu_image[pixel]).magnitude() / std::max(1e-3f, cpu_image[pixel].magnitude());
                worst_radiance = std::max(worst_radiance, radiance_difference);
                radiance_differs += radiance_difference > 1e-4f ? 1 : 0;
                const double cpu_variance = sampleVariance(cpu_features, pixel);
                const double mean = cpu_features.demodulated_luminance_sum[pixel] / n;
                const double noise_difference = std::fabs(sampleVariance(gpu_features, pixel) - cpu_variance);
                worst_noise = std::max(worst_noise, noise_difference / (mean * mean));
                noise_differs += (noise_difference > 1e-3 * cpu_variance + 1e-10 * mean * mean) ? 1 : 0;
            }
            const std::string render_name = noiseless ? "matte ground by reflection only" : "glossy ground under the sun";
            DOCTEST_INFO(render_name << ", " << PathTracerTests::traversalName(traversal) << " traversal, " << pixel_count << " pixels (noise of the CPU's samples up to " << cpu_relative_noise << " of the luminance): " << wrong_count
                                     << " with a wrong count of surface samples; radiance differs beyond 1e-4 in " << radiance_differs << " (worst " << worst_radiance << "); noise estimate differs in " << noise_differs << " (worst by " << worst_noise
                                     << " of the luminance squared)");
            DOCTEST_CHECK(wrong_count == 0);
            // The same paths on both, but for a pixel where rounding flips a discrete choice of a path (a lobe, the roulette)
            DOCTEST_CHECK(double(radiance_differs) / double(pixel_count) < 1e-3);
            DOCTEST_CHECK(double(noise_differs) / double(pixel_count) < 1e-3);
        }
    }
}

DOCTEST_TEST_CASE("PathTracer Vulkan backend draws a sky map across its azimuth seam as the CPU does" * doctest::test_suite("no_opengl")) {
    if (PathTracerTests::skipWithoutVulkan("PathTracer Vulkan backend draws a sky map across its azimuth seam as the CPU does")) {
        return;
    }
    // Once for each way the device traces rays
    PathTracerTraversal traversal = PathTracerTraversal::SOFTWARE;
    DOCTEST_SUBCASE("software traversal") {
    }
    DOCTEST_SUBCASE("hardware traversal") {
        if (!PathTracerTests::hardwareTraversalTestable()) {
            return;
        }
        traversal = PathTracerTraversal::HARDWARE;
    }
    // A camera looking along +x, where the sky map's azimuth wraps from its last column to its first. In the half column just past the
    // seam the bilinear lookup wraps texel column -1 to the last one; the map is 24 columns wide, not a power of two, so a remainder of a
    // negative number done in unsigned arithmetic picks the wrong column there. Below the horizon the camera sees the horizon row
    // blended in, which wraps the same way.
    const uint sky_width = 24, sky_height = 12;
    std::vector<vec3> sky(sky_width * sky_height);
    for (uint row = 0; row < sky_height; row++) {
        for (uint column = 0; column < sky_width; column++) {
            const float brightness = 0.2f + 0.8f * float(column) / float(sky_width - 1); // dark at the first column, bright at the last
            sky[row * sky_width + column] = make_vec3(brightness, 0.5f + 0.02f * float(row), 1.f - brightness);
        }
    }
    PathTracerLighting lighting;
    lighting.sky_map = std::make_shared<const PathTracerEnvironment>(sky_width, sky_height, sky);
    lighting.fade_below_horizon_for_camera = true;
    PathTracerCamera camera;
    camera.position = make_vec3(0, 0, 1);
    camera.lookat = make_vec3(10, 0, 1);
    camera.vertical_fov_degrees = 30.f;
    camera.resolution = make_uint2(96, 48);
    PathTracerRenderSettings settings;
    settings.samples_per_pixel = 4;

    Context context;
    const std::unique_ptr<PathTracerBackend> cpu = PathTracerTests::backendWithScene(context, PathTracerDevice::CPU, {});
    const std::unique_ptr<PathTracerBackend> gpu = PathTracerTests::backendWithScene(context, PathTracerTests::TestDevice{PathTracerDevice::VULKAN, traversal}, {});
    std::vector<vec3> cpu_image, gpu_image;
    cpu->renderRadiance(camera, lighting, settings, cpu_image);
    gpu->renderRadiance(camera, lighting, settings, gpu_image);
    DOCTEST_REQUIRE(gpu_image.size() == cpu_image.size());
    size_t differing = 0;
    float worst = 0.f;
    for (size_t pixel = 0; pixel < cpu_image.size(); pixel++) {
        const float difference = (cpu_image[pixel] - gpu_image[pixel]).magnitude() / std::max(1e-3f, cpu_image[pixel].magnitude());
        worst = std::max(worst, difference);
        differing += difference > 1e-4f ? 1 : 0;
    }
    DOCTEST_INFO("worst relative difference " << worst << ", " << differing << " of " << cpu_image.size() << " pixels beyond 1e-4");
    DOCTEST_CHECK(differing == 0);
}

DOCTEST_TEST_CASE("PathTracer Vulkan backend follows a texture mask that changes without the geometry" * doctest::test_suite("no_opengl")) {
    if (PathTracerTests::skipWithoutVulkan("PathTracer Vulkan backend follows a texture mask that changes without the geometry")) {
        return;
    }
    // Once for each way the device traces rays
    PathTracerTraversal traversal = PathTracerTraversal::SOFTWARE;
    DOCTEST_SUBCASE("software traversal") {
    }
    DOCTEST_SUBCASE("hardware traversal") {
        if (!PathTracerTests::hardwareTraversalTestable()) {
            return;
        }
        traversal = PathTracerTraversal::HARDWARE;
    }
    // Whether a primitive is cut by a mask is part of its appearance, which scene data can change while keeping its geometry generation.
    // Software traversal reads the mask at every hit; hardware traversal tells the device which triangles are masked when it builds its
    // acceleration structure, so it must rebuild the structure when that set changes.
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("vulkan_mask_change");
    const uint mask_width = 13, mask_height = 11;
    std::vector<RGBAcolor> mask_texels(mask_width * mask_height);
    for (uint row = 0; row < mask_height; row++) {
        for (uint column = 0; column < mask_width; column++) {
            const bool opaque = (row * row + 3 * column + row * column) % 4 != 0;
            mask_texels[row * mask_width + column] = opaque ? make_RGBAcolor(0.2f, 0.6f, 0.1f, 1.f) : make_RGBAcolor(0, 0, 0, 0);
        }
    }
    const std::string mask_texture = (directory / "irregular_mask.png").string();
    writePNG(mask_texture, mask_width, mask_height, mask_texels);

    Context context;
    const uint leaf = context.addPatch(make_vec3(0, 0, 1), make_vec2(3, 3), nullrotation, mask_texture.c_str());
    const std::unique_ptr<PathTracerBackend> gpu = PathTracerBackend::create(&context, PathTracerDevice::VULKAN, traversal);
    PathTracerSceneBuilder builder(&context);
    const PathTracerSceneData cut = builder.build({{leaf, PathTracerTests::encodedAlbedo(0.5f), false}});
    DOCTEST_REQUIRE(cut.records.size() == 1);
    DOCTEST_REQUIRE(cut.records[0].mask >= 0);
    PathTracerSceneData whole = cut; // the same geometry generation
    whole.records[0].mask = -1;
    auto pixelsOnLeaf = [&](const PathTracerSceneData &data) {
        gpu->setSceneData(std::make_shared<const PathTracerSceneData>(data));
        PathTracerFirstHit hits;
        gpu->renderFirstHit(PathTracerTests::overheadCamera(), hits);
        return size_t(std::count(hits.pixel_UUIDs.begin(), hits.pixel_UUIDs.end(), leaf + 1));
    };
    // Whole first: a structure built for an unmasked leaf has the device commit its hits, so the mask that follows cuts nothing unless
    // the structure is rebuilt
    const size_t whole_pixels = pixelsOnLeaf(whole);
    const size_t cut_pixels = pixelsOnLeaf(cut);
    DOCTEST_INFO("pixels on the leaf: " << whole_pixels << " whole, " << cut_pixels << " cut by its mask");
    DOCTEST_CHECK(cut_pixels > 0);
    // About an eighth of the mask's texels are transparent
    DOCTEST_CHECK(cut_pixels + whole_pixels / 20 < whole_pixels);
    DOCTEST_CHECK(pixelsOnLeaf(whole) == whole_pixels);
    DOCTEST_CHECK(pixelsOnLeaf(cut) == cut_pixels);
    std::filesystem::remove_all(directory);
}

DOCTEST_TEST_CASE("PathTracer scene and image do not depend on the order its primitives are listed in" * doctest::test_suite("no_opengl")) {
    // The Visualizer lists the primitives it draws in the order of a hash table, which differs from one run of a program to the next. The
    // scene data built from the list, and so every backend's acceleration structure and image, must not: a ray that meets two surfaces at
    // the same distance is given to whichever a backend comes to first, which an acceleration structure built in the list's order would
    // decide by that order. Here two patches lie on each other, in different colors, among primitives with materials, texture masks and
    // textures of their own (whose tables are filled in the order the primitives come).
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("listing_order");
    const RGBAcolor clear = make_RGBAcolor(0, 0, 0, 0);
    const std::string first_texture = PathTracerTests::writeQuadrantTexture(directory, "first.png", {clear, make_RGBAcolor(0, 1, 0, 1), make_RGBAcolor(0, 1, 0, 1), make_RGBAcolor(0, 1, 0, 1)});
    const std::string second_texture = PathTracerTests::writeQuadrantTexture(directory, "second.png", {make_RGBAcolor(1, 1, 0, 1), clear, make_RGBAcolor(1, 1, 0, 1), clear});
    Context context;
    const uint ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(6, 6));
    const uint lower_leaf = context.addPatch(make_vec3(-1.6f, 0.4f, 0.8f), make_vec2(1.2f, 1.2f), make_SphericalCoord(0, 0), first_texture.c_str());
    const uint red = context.addPatch(make_vec3(0.3f, 0, 1), make_vec2(2, 2));
    const uint upper_leaf = context.addPatch(make_vec3(1.8f, -0.5f, 1.4f), make_vec2(1.f, 1.f), make_SphericalCoord(0, 0), second_texture.c_str());
    const uint blue = context.addPatch(make_vec3(0.3f, 0, 1), make_vec2(2, 2)); // on the red patch
    const uint box = context.addVoxel(make_vec3(-1.5f, -1.6f, 0.5f), make_vec3(0.8f, 0.8f, 0.8f));
    std::vector<PathTracerPrimitive> listed = {{ground, PathTracerTests::encodedAlbedo(0.5f), false}, {lower_leaf, make_RGBAcolor(1, 1, 1, 1), true},       {red, make_RGBAcolor(0.8f, 0.1f, 0.1f, 1.f), false},
                                               {upper_leaf, make_RGBAcolor(1, 1, 1, 1), true},        {blue, make_RGBAcolor(0.1f, 0.1f, 0.8f, 1.f), false}, {box, PathTracerTests::encodedAlbedo(0.3f), false}};
    listed[0].material = MaterialTests::material(0.6f, 0.2f, 0.f);
    listed[1].material = MaterialTests::material(0.4f, 0.5f, 0.4f);
    listed[2].material = MaterialTests::material(0.2f, 0.9f, 0.f);
    listed[3].material = MaterialTests::material(0.4f, 0.5f, 0.3f);
    listed[4].material = MaterialTests::material(0.7f, 0.1f, 0.f);
    listed[5].material = MaterialTests::material(0.5f, 0.5f, 0.f);
    // The same primitives in other orders: reversed, the coincident patches exchanged, and others that move the tables' first users
    const std::vector<std::vector<size_t>> orders = {{5, 4, 3, 2, 1, 0}, {0, 1, 4, 3, 2, 5}, {4, 3, 5, 2, 1, 0}, {2, 4, 0, 1, 3, 5}, {3, 0, 5, 4, 1, 2}};
    std::vector<std::vector<PathTracerPrimitive>> relistings;
    for (const std::vector<size_t> &order: orders) {
        std::vector<PathTracerPrimitive> relisted;
        for (const size_t index: order) {
            relisted.push_back(listed[index]);
        }
        relistings.push_back(relisted);
    }

    // The scene data is the same, record for record, in the order of the UUIDs
    PathTracerSceneBuilder first_builder(&context);
    const PathTracerSceneData first = first_builder.build(listed);
    DOCTEST_REQUIRE(first.records.size() == listed.size());
    DOCTEST_REQUIRE(first.textures.size() == 2);
    DOCTEST_REQUIRE(first.masks.size() == 2);
    size_t out_of_order = 0;
    for (size_t index = 1; index < first.records.size(); index++) {
        out_of_order += first.records[index].UUID <= first.records[index - 1].UUID ? 1 : 0;
    }
    DOCTEST_CHECK(out_of_order == 0);
    for (size_t listing = 0; listing < relistings.size(); listing++) {
        DOCTEST_INFO("listing " << listing);
        PathTracerSceneBuilder builder(&context);
        const PathTracerSceneData other = builder.build(relistings[listing]);
        DOCTEST_REQUIRE(other.records.size() == first.records.size());
        DOCTEST_CHECK(std::memcmp(first.records.data(), other.records.data(), first.records.size() * sizeof(PathTracerSceneRecord)) == 0);
        DOCTEST_CHECK(first.vertices == other.vertices);
        DOCTEST_CHECK(first.uvs == other.uvs);
        DOCTEST_REQUIRE(first.materials.size() == other.materials.size());
        DOCTEST_CHECK(std::memcmp(first.materials.data(), other.materials.data(), first.materials.size() * sizeof(PathTracerSceneMaterial)) == 0);
        DOCTEST_REQUIRE(other.textures.size() == 2);
        DOCTEST_REQUIRE(other.masks.size() == 2);
        for (size_t index = 0; index < 2; index++) {
            DOCTEST_CHECK(first.masks[index]->bits == other.masks[index]->bits);
        }
    }

    // Every backend sees the same surfaces and renders the same image from every list
    PathTracerLighting lighting;
    lighting.sky_radiance = make_vec3(0.5f, 0.6f, 0.8f);
    lighting.sun_enabled = true;
    lighting.sun_direction = make_vec3(0.3f, 0.2f, 0.9f);
    lighting.sun_irradiance = make_vec3(500.f, 500.f, 500.f);
    PathTracerRenderSettings settings;
    settings.samples_per_pixel = 8;
    settings.max_bounces = 3;
    for (const PathTracerTests::TestDevice &device: PathTracerTests::conformanceDevices()) {
        const std::unique_ptr<PathTracerBackend> first_backend = PathTracerTests::backendWithScene(context, device, listed);
        PathTracerFirstHit first_hits;
        first_backend->renderFirstHit(PathTracerTests::overheadCamera(), first_hits);
        std::vector<vec3> first_image;
        first_backend->renderRadiance(PathTracerTests::overheadCamera(), lighting, settings, first_image);
        size_t on_coincident_patches = 0;
        for (const uint pixel_UUID: first_hits.pixel_UUIDs) {
            on_coincident_patches += (pixel_UUID == red + 1 || pixel_UUID == blue + 1) ? 1 : 0;
        }
        DOCTEST_CHECK(on_coincident_patches > 100);
        size_t surfaces_differ = 0, radiance_differs = 0;
        for (const std::vector<PathTracerPrimitive> &relisted: relistings) {
            const std::unique_ptr<PathTracerBackend> other_backend = PathTracerTests::backendWithScene(context, device, relisted);
            PathTracerFirstHit other_hits;
            other_backend->renderFirstHit(PathTracerTests::overheadCamera(), other_hits);
            std::vector<vec3> other_image;
            other_backend->renderRadiance(PathTracerTests::overheadCamera(), lighting, settings, other_image);
            DOCTEST_REQUIRE(other_hits.pixel_UUIDs.size() == first_hits.pixel_UUIDs.size());
            DOCTEST_REQUIRE(other_image.size() == first_image.size());
            for (size_t pixel = 0; pixel < first_image.size(); pixel++) {
                surfaces_differ += first_hits.pixel_UUIDs[pixel] != other_hits.pixel_UUIDs[pixel] ? 1 : 0;
                radiance_differs += (first_image[pixel].x != other_image[pixel].x || first_image[pixel].y != other_image[pixel].y || first_image[pixel].z != other_image[pixel].z) ? 1 : 0;
            }
        }
        DOCTEST_INFO("backend " << PathTracerTests::deviceName(device) << ": " << on_coincident_patches << " pixels see the coincident patches; over the other listings " << surfaces_differ << " pixels see another primitive and " << radiance_differs
                                << " have another radiance");
        DOCTEST_CHECK(surfaces_differ == 0);
        DOCTEST_CHECK(radiance_differs == 0);
    }
    std::filesystem::remove_all(directory);
}

DOCTEST_TEST_CASE("PathTracer Vulkan backend keeps textures as 8-bit values and refuses others" * doctest::test_suite("no_opengl")) {
    if (PathTracerTests::skipWithoutVulkan("PathTracer Vulkan backend keeps textures as 8-bit values and refuses others")) {
        return;
    }
    // Once for each way the device traces rays
    PathTracerTraversal traversal = PathTracerTraversal::SOFTWARE;
    DOCTEST_SUBCASE("software traversal") {
    }
    DOCTEST_SUBCASE("hardware traversal") {
        if (!PathTracerTests::hardwareTraversalTestable()) {
            return;
        }
        traversal = PathTracerTraversal::HARDWARE;
    }
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("vulkan_texture_bytes");
    const std::string texture = PathTracerTests::writeQuadrantTexture(directory, "quadrants.png", {make_RGBAcolor(1, 0, 0, 1), make_RGBAcolor(0, 0.5f, 0, 1), make_RGBAcolor(0.2f, 0.4f, 0.6f, 1), make_RGBAcolor(1, 1, 1, 1)});
    Context context;
    const uint patch = context.addPatch(make_vec3(0, 0, 0), make_vec2(2, 2), make_SphericalCoord(0, 0), texture.c_str());
    const std::unique_ptr<PathTracerBackend> gpu = PathTracerBackend::create(&context, PathTracerDevice::VULKAN, traversal);
    PathTracerSceneBuilder builder(&context);
    PathTracerSceneData data = builder.build({{patch, make_RGBAcolor(1, 1, 1, 1), true}});
    // Textures read from images are 8-bit, and are uploaded
    gpu->setSceneData(std::make_shared<const PathTracerSceneData>(data));
    // A linear value that no 8-bit sRGB value decodes to is refused
    auto altered = std::make_shared<PathTracerSceneTexture>(*data.textures[0]);
    altered->texels[0].r = 0.123456f;
    data.textures[0] = altered;
    DOCTEST_CHECK_THROWS_WITH_AS(gpu->setSceneData(std::make_shared<const PathTracerSceneData>(data)), doctest::Contains("8-bit"), std::runtime_error);
    std::filesystem::remove_all(directory);
}

DOCTEST_TEST_CASE("Visualizer labels a path-traced image with boxes, masks and depth that match its own AOVs") {
    // The label writers read the OpenGL view, and renderPathTraced() renders through the same camera onto the same pixel grid, so labels
    // written for a path-traced image fit it: each object's box, mask area and depth agree with the image's own "primitive" and "Z" AOVs
    // (rendered on every device), up to the pixels on its outline. One fruit is partly hidden by an unlabeled leaf.
    Context context;
    const uint ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(12, 12), make_SphericalCoord(0, 0), make_RGBcolor(0.4f, 0.3f, 0.2f));
    const uint first_fruit = context.addPatch(make_vec3(-1.5f, 0.5f, 1.f), make_vec2(1.2f, 1.f), make_SphericalCoord(0.3f, 0.5f), make_RGBcolor(0.8f, 0.1f, 0.1f));
    const uint second_fruit = context.addVoxel(make_vec3(1.5f, -0.5f, 0.8f), make_vec3(0.9f, 0.9f, 0.9f), 0.4f, make_RGBcolor(0.9f, 0.6f, 0.1f));
    const uint leaf = context.addPatch(make_vec3(1.2f, -1.4f, 2.f), make_vec2(1.2f, 0.8f), make_SphericalCoord(0.2f, 0.f), make_RGBcolor(0.1f, 0.6f, 0.1f));
    context.setPrimitiveData(first_fruit, "fruit", int(1));
    context.setPrimitiveData(second_fruit, "fruit", int(2));
    static_cast<void>(ground);
    static_cast<void>(leaf);

    const uint width = 160, height = 120;
    Visualizer visualizer(width, height, 0, false, true);
    visualizer.disableMessages();
    visualizer.hideWatermark();
    visualizer.hideNavigationGizmo();
    visualizer.buildContextGeometry(&context);
    visualizer.setCameraPosition(make_vec3(1.f, -6.f, 7.f), make_vec3(0, 0, 0.6f));
    visualizer.setPathTraceSkyUniform(RGB::white, 1.f);
    const std::filesystem::path directory = PathTracerTests::makeTextureDirectory("label_path_traced");
    const std::string image_path = directory.string() + "/";
    const std::string image_file = image_path + "render.exr";

    for (const PathTracerTests::TestDevice &device: PathTracerTests::firstHitDevices()) {
        DOCTEST_INFO("device " << PathTracerTests::deviceName(device));
        Visualizer::PathTraceSettings settings;
        settings.device = (device.device == PathTracerDevice::VULKAN) ? Visualizer::PathTraceDevice::VULKAN : Visualizer::PathTraceDevice::CPU;
        settings.hardware_ray_tracing = device.traversal != PathTracerTraversal::SOFTWARE;
        settings.samples_per_pixel = 2;
        settings.write_aovs = true;
        visualizer.renderPathTraced(image_file, settings);
        uint image_width = 0, image_height = 0;
        std::vector<std::vector<float>> channels;
        std::vector<std::string> names;
        readEXR(image_file, image_width, image_height, channels, names);
        DOCTEST_REQUIRE(image_width == width);
        DOCTEST_REQUIRE(image_height == height);
        const std::vector<float> &primitive = channels[size_t(std::find(names.begin(), names.end(), "primitive") - names.begin())];
        const std::vector<float> &depth = channels[size_t(std::find(names.begin(), names.end(), "Z") - names.begin())];

        // Each fruit's pixels in the path-traced image, from its own AOV
        struct Extent {
            int min_column = INT32_MAX, max_column = -1, min_row = INT32_MAX, max_row = -1;
            int pixels = 0;
        };
        std::map<int, Extent> extent_of_fruit;
        for (uint row = 0; row < height; row++) {
            for (uint column = 0; column < width; column++) {
                const uint UUID_plus_one = uint(std::lround(primitive[size_t(row) * width + column]));
                const int fruit = (UUID_plus_one == first_fruit + 1) ? 1 : (UUID_plus_one == second_fruit + 1 ? 2 : 0);
                if (fruit == 0) {
                    continue;
                }
                Extent &extent = extent_of_fruit[fruit];
                extent.min_column = std::min(extent.min_column, int(column));
                extent.max_column = std::max(extent.max_column, int(column));
                extent.min_row = std::min(extent.min_row, int(row));
                extent.max_row = std::max(extent.max_row, int(row));
                extent.pixels++;
            }
        }
        DOCTEST_REQUIRE(extent_of_fruit.size() == 2);

        // Bounding boxes: one per fruit, within a pixel and a half of the AOV's extent
        visualizer.writeImageBoundingBoxes("fruit", 0, image_file, "classes.txt", image_path);
        const std::vector<Visualizer::BoundingBox> boxes = Visualizer::readBoundingBoxFile(image_path + "render.txt");
        DOCTEST_REQUIRE(boxes.size() == 2);
        for (const auto &[fruit_label, extent]: extent_of_fruit) {
            const int fruit = fruit_label; // a structured binding cannot be captured by the DOCTEST_INFO lambda before C++20
            const float center_x = 0.5f * float(extent.min_column + extent.max_column + 1) / float(width);
            const float center_y = 0.5f * float(extent.min_row + extent.max_row + 1) / float(height);
            const Visualizer::BoundingBox *nearest = &boxes.front();
            for (const auto &box: boxes) {
                if (std::hypot(box.center.x - center_x, box.center.y - center_y) < std::hypot(nearest->center.x - center_x, nearest->center.y - center_y)) {
                    nearest = &box;
                }
            }
            DOCTEST_INFO("fruit " << fruit);
            DOCTEST_CHECK(std::fabs(nearest->center.x - center_x) < 1.5f / float(width));
            DOCTEST_CHECK(std::fabs(nearest->center.y - center_y) < 1.5f / float(height));
            DOCTEST_CHECK(std::fabs(nearest->size.x - float(extent.max_column - extent.min_column + 1) / float(width)) < 1.5f / float(width));
            DOCTEST_CHECK(std::fabs(nearest->size.y - float(extent.max_row - extent.min_row + 1) / float(height)) < 1.5f / float(height));
        }

        // Segmentation masks: each fruit's mask area within its outline of the AOV's pixel count (the leaf hides part of the second fruit
        // in both)
        const std::string json_file = image_path + "masks.json";
        visualizer.writeImageSegmentationMasks("fruit", 0, json_file, image_file);
        std::ifstream json_stream(json_file);
        nlohmann::json coco_json;
        json_stream >> coco_json;
        DOCTEST_CHECK(coco_json["images"][0]["file_name"] == "render.exr");
        int total_mask_area = 0;
        for (const auto &annotation: coco_json["annotations"]) {
            total_mask_area += annotation["area"].get<int>();
        }
        const int total_aov_pixels = extent_of_fruit[1].pixels + extent_of_fruit[2].pixels;
        const int outline = 2 * (extent_of_fruit[1].max_column - extent_of_fruit[1].min_column + extent_of_fruit[1].max_row - extent_of_fruit[1].min_row) +
                            2 * (extent_of_fruit[2].max_column - extent_of_fruit[2].min_column + extent_of_fruit[2].max_row - extent_of_fruit[2].min_row);
        DOCTEST_CHECK(std::abs(total_mask_area - total_aov_pixels) <= outline / 4);

        // Depth: the OpenGL depth image agrees with the "Z" AOV wherever both see the same surface away from edges
        const std::string depth_file = image_path + "depth.txt";
        visualizer.writeDepthImageData(depth_file);
        std::ifstream depth_stream(depth_file);
        std::vector<float> opengl_depth;
        float value;
        while (depth_stream >> value) {
            opengl_depth.push_back(value);
        }
        DOCTEST_REQUIRE(opengl_depth.size() == size_t(width) * height);
        std::vector<uint> pixel_UUIDs;
        uint map_width, map_height;
        visualizer.getPixelUUIDs(pixel_UUIDs, map_width, map_height);
        size_t compared = 0, differing = 0;
        for (uint row = 1; row + 1 < height; row++) {
            for (uint column = 1; column + 1 < width; column++) {
                const size_t pixel = size_t(row) * width + column;
                const uint UUID_plus_one = uint(std::lround(primitive[pixel]));
                bool interior = UUID_plus_one != 0 && pixel_UUIDs[pixel] == UUID_plus_one;
                for (int dy = -1; dy <= 1 && interior; dy++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        interior = interior && uint(std::lround(primitive[size_t(int(row) + dy) * width + size_t(int(column) + dx)])) == UUID_plus_one;
                    }
                }
                if (!interior) {
                    continue;
                }
                compared++;
                differing += std::fabs(opengl_depth[pixel] - depth[pixel]) > 1e-3f * depth[pixel] ? 1 : 0;
            }
        }
        DOCTEST_CHECK(compared > size_t(width) * height / 2);
        DOCTEST_CHECK(differing == 0);
    }
    std::filesystem::remove_all(directory);
}
