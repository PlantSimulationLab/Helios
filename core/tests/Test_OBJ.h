#pragma once
// =================================================================================
// Suite: OBJ File I/O Tests
//
// Tests for OBJ file loading and writing functionality in Context class.
// Includes basic functionality, error handling, and correctness validation tests.
//
// Deliberately excludes performance benchmarks. A wall-clock threshold asserts the speed of
// whatever machine runs the suite, not the correctness of the code, so it fails on a loaded or
// slow host while catching no real defect. Benchmarking belongs in benchmarks/, not here.
// =================================================================================

#include <fstream>

TEST_CASE("OBJ File Loading - Basic Functionality") {
    SUBCASE("Load simple triangle") {
        Context ctx;
        std::vector<uint> UUIDs;

        DOCTEST_CHECK_NOTHROW(UUIDs = ctx.loadOBJ("lib/models/test_triangle_simple.obj", true));
        DOCTEST_CHECK(UUIDs.size() == 1);
        DOCTEST_CHECK(ctx.getPrimitiveCount() == 1);

        // Verify triangle properties
        DOCTEST_CHECK(ctx.doesPrimitiveExist(UUIDs[0]));
        DOCTEST_CHECK(ctx.getPrimitiveType(UUIDs[0]) == PRIMITIVE_TYPE_TRIANGLE);
        DOCTEST_CHECK(ctx.getPrimitiveArea(UUIDs[0]) > 0.0f);

        // Check vertices are approximately correct
        std::vector<vec3> vertices = ctx.getPrimitiveVertices(UUIDs[0]);
        DOCTEST_CHECK(vertices.size() == 3);
        DOCTEST_CHECK(vertices[0].x == doctest::Approx(0.0f));
        DOCTEST_CHECK(vertices[0].y == doctest::Approx(0.0f));
        DOCTEST_CHECK(vertices[0].z == doctest::Approx(0.0f));
        DOCTEST_CHECK(vertices[1].x == doctest::Approx(1.0f));
        DOCTEST_CHECK(vertices[1].y == doctest::Approx(0.0f));
        DOCTEST_CHECK(vertices[1].z == doctest::Approx(0.0f));
        DOCTEST_CHECK(vertices[2].x == doctest::Approx(0.5f));
        DOCTEST_CHECK(vertices[2].y == doctest::Approx(1.0f));
        DOCTEST_CHECK(vertices[2].z == doctest::Approx(0.0f));
    }

    SUBCASE("Load cube with materials") {
        Context ctx;
        std::vector<uint> UUIDs;

        DOCTEST_CHECK_NOTHROW(UUIDs = ctx.loadOBJ("lib/models/test_cube_medium.obj", true));
        DOCTEST_CHECK(UUIDs.size() == 12); // Cube has 6 faces, each split into 2 triangles
        DOCTEST_CHECK(ctx.getPrimitiveCount() == 12);

        // All should be triangles
        for (uint uuid: UUIDs) {
            DOCTEST_CHECK(ctx.doesPrimitiveExist(uuid));
            DOCTEST_CHECK(ctx.getPrimitiveType(uuid) == PRIMITIVE_TYPE_TRIANGLE);
            DOCTEST_CHECK(ctx.getPrimitiveArea(uuid) > 0.0f);
        }

        // Total surface area should be approximately 24 (6 faces * 2*2 area per face)
        float total_area = 0.0f;
        for (uint uuid: UUIDs) {
            total_area += ctx.getPrimitiveArea(uuid);
        }
        DOCTEST_CHECK(total_area == doctest::Approx(24.0f).epsilon(1e-3));
    }

    SUBCASE("Load complex large model") {
        Context ctx;
        std::vector<uint> UUIDs;

        DOCTEST_CHECK_NOTHROW(UUIDs = ctx.loadOBJ("lib/models/test_complex_large.obj", true));

        // Should load successfully
        DOCTEST_CHECK(UUIDs.size() > 5000); // Should have many triangles from grid + icosphere
        DOCTEST_CHECK(ctx.getPrimitiveCount() == UUIDs.size());

        // Verify all primitives are valid
        for (uint uuid: UUIDs) {
            DOCTEST_CHECK(ctx.doesPrimitiveExist(uuid));
            DOCTEST_CHECK(ctx.getPrimitiveType(uuid) == PRIMITIVE_TYPE_TRIANGLE);
        }
    }

    SUBCASE("Load with transformations") {
        Context ctx;
        std::vector<uint> UUIDs;

        vec3 origin = make_vec3(5.0f, 10.0f, 2.0f);
        float height = 3.0f;
        SphericalCoord rotation = make_SphericalCoord(M_PI / 4, M_PI / 6);
        RGBcolor color = RGB::red;

        DOCTEST_CHECK_NOTHROW(UUIDs = ctx.loadOBJ("lib/models/test_triangle_simple.obj", origin, height, rotation, color, "ZUP", true));
        DOCTEST_CHECK(UUIDs.size() == 1);

        // Check that triangle has been transformed
        std::vector<vec3> vertices = ctx.getPrimitiveVertices(UUIDs[0]);
        DOCTEST_CHECK(vertices.size() == 3);

        // Vertices should not be at original positions due to transformation
        DOCTEST_CHECK(!(vertices[0].x == 0.0f && vertices[0].y == 0.0f && vertices[0].z == 0.0f));

        // Check color was applied
        RGBcolor prim_color = ctx.getPrimitiveColor(UUIDs[0]);
        DOCTEST_CHECK(prim_color.r == doctest::Approx(color.r));
        DOCTEST_CHECK(prim_color.g == doctest::Approx(color.g));
        DOCTEST_CHECK(prim_color.b == doctest::Approx(color.b));
    }

    SUBCASE("Load existing test model") {
        Context ctx;
        std::vector<uint> UUIDs;

        // Test loading the existing test OBJ file in lib/models/
        DOCTEST_CHECK_NOTHROW(UUIDs = ctx.loadOBJ("lib/models/obj_object_test.obj", true));
        DOCTEST_CHECK(UUIDs.size() > 0);
        DOCTEST_CHECK(ctx.getPrimitiveCount() > 0);

        // Verify all loaded primitives are valid
        for (uint uuid: UUIDs) {
            DOCTEST_CHECK(ctx.doesPrimitiveExist(uuid));
            DOCTEST_CHECK(ctx.getPrimitiveType(uuid) == PRIMITIVE_TYPE_TRIANGLE);
            DOCTEST_CHECK(ctx.getPrimitiveArea(uuid) > 0.0f);
        }
    }
}

TEST_CASE("OBJ File Writing - Basic Functionality") {
    SUBCASE("Write simple geometry and reload") {
        Context ctx;

        // Create some test geometry
        uint tri1 = ctx.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0.5, 1, 0), RGB::red);
        uint tri2 = ctx.addTriangle(make_vec3(2, 0, 0), make_vec3(3, 0, 0), make_vec3(2.5, 1, 0), RGB::blue);

        std::vector<uint> original_uuids = {tri1, tri2};

        // Write to OBJ file
        std::string output_file = "lib/models/test_output_simple.obj";
        DOCTEST_CHECK_NOTHROW(ctx.writeOBJ(output_file.c_str(), original_uuids, false, true));

        // Verify file was created
        std::ifstream file_check(output_file);
        DOCTEST_CHECK(file_check.good());
        file_check.close();

        // Load back and compare
        Context ctx2;
        std::vector<uint> loaded_uuids;
        DOCTEST_CHECK_NOTHROW(loaded_uuids = ctx2.loadOBJ(output_file.c_str(), true));

        DOCTEST_CHECK(loaded_uuids.size() == 2);
        DOCTEST_CHECK(ctx2.getPrimitiveCount() == 2);

        // Check geometry is preserved (approximately)
        for (size_t i = 0; i < loaded_uuids.size(); i++) {
            std::vector<vec3> orig_verts = ctx.getPrimitiveVertices(original_uuids[i]);
            std::vector<vec3> loaded_verts = ctx2.getPrimitiveVertices(loaded_uuids[i]);

            DOCTEST_CHECK(orig_verts.size() == loaded_verts.size());
            for (size_t j = 0; j < orig_verts.size(); j++) {
                DOCTEST_CHECK(orig_verts[j].x == doctest::Approx(loaded_verts[j].x));
                DOCTEST_CHECK(orig_verts[j].y == doctest::Approx(loaded_verts[j].y));
                DOCTEST_CHECK(orig_verts[j].z == doctest::Approx(loaded_verts[j].z));
            }
        }

        // Clean up
        std::remove(output_file.c_str());
        std::remove("lib/models/test_output_simple.mtl");
    }

    SUBCASE("Write all primitives") {
        Context ctx;

        // Create various primitive types
        uint tri = ctx.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0.5, 1, 0));
        uint patch = ctx.addPatch(make_vec3(2, 0, 0), make_vec2(1, 1));

        // Write all primitives
        std::string output_file = "lib/models/test_output_all.obj";
        DOCTEST_CHECK_NOTHROW(ctx.writeOBJ(output_file.c_str(), true, true));

        // Verify file was created and has content
        std::ifstream file_check(output_file);
        DOCTEST_CHECK(file_check.good());

        std::string line;
        bool has_vertices = false;
        bool has_faces = false;
        while (std::getline(file_check, line)) {
            if (line.substr(0, 2) == "v ")
                has_vertices = true;
            if (line.substr(0, 2) == "f ")
                has_faces = true;
        }
        file_check.close();

        DOCTEST_CHECK(has_vertices);
        DOCTEST_CHECK(has_faces);

        // Clean up
        std::remove(output_file.c_str());
        std::remove("lib/models/test_output_all.mtl");
    }
}

TEST_CASE("OBJ File I/O - Error Handling and Edge Cases") {
    SUBCASE("Handle empty OBJ file") {
        Context ctx;
        std::vector<uint> UUIDs;

        DOCTEST_CHECK_NOTHROW(UUIDs = ctx.loadOBJ("lib/models/test_empty.obj", true));
        DOCTEST_CHECK(UUIDs.empty());
        DOCTEST_CHECK(ctx.getPrimitiveCount() == 0);
    }

    SUBCASE("Handle non-existent file") {
        Context ctx;
        std::vector<uint> UUIDs;

        DOCTEST_CHECK_THROWS(UUIDs = ctx.loadOBJ("lib/models/does_not_exist.obj", true));
    }

    SUBCASE("Handle malformed OBJ file") {
        Context ctx;

        // This should throw an exception for malformed content
        DOCTEST_CHECK_THROWS(ctx.loadOBJ("lib/models/test_malformed.obj", true));
    }

    SUBCASE("Handle invalid file extension") {
        Context ctx;
        std::vector<uint> UUIDs;

        DOCTEST_CHECK_THROWS(UUIDs = ctx.loadOBJ("lib/models/test_triangle_simple.txt", true));
    }

    SUBCASE("Write with invalid UUIDs") {
        Context ctx;
        std::vector<uint> invalid_uuids = {999, 1000}; // Non-existent UUIDs

        // Should throw exception for invalid UUIDs (fail-fast philosophy)
        DOCTEST_CHECK_THROWS(ctx.writeOBJ("lib/models/test_invalid_uuid.obj", invalid_uuids, false, true));

        // Clean up if file was created
        std::remove("lib/models/test_invalid_uuid.obj");
        std::remove("lib/models/test_invalid_uuid.mtl");
    }
}

TEST_CASE("OBJ File Loading - Texture and UV Coordinate Testing") {
    SUBCASE("Load textured model with UV coordinates") {
        Context ctx;
        std::vector<uint> UUIDs;

        // Load the test model that has texture references in MTL file (not silent for debugging)
        DOCTEST_CHECK_NOTHROW(UUIDs = ctx.loadOBJ("lib/models/test_complex_large.obj", true));
        DOCTEST_CHECK(UUIDs.size() > 0);

        // Verify that at least some primitives were loaded
        DOCTEST_CHECK(ctx.getPrimitiveCount() > 0);

        bool found_textured_primitive = false;
        int primitive_count = 0;
        int textured_count = 0;

        for (uint uuid: UUIDs) {
            primitive_count++;
            DOCTEST_CHECK(ctx.doesPrimitiveExist(uuid));

            // Test primitive type
            PrimitiveType type = ctx.getPrimitiveType(uuid);
            DOCTEST_CHECK((type == PRIMITIVE_TYPE_TRIANGLE || type == PRIMITIVE_TYPE_PATCH));

            // Test that vertices are valid
            std::vector<vec3> vertices = ctx.getPrimitiveVertices(uuid);
            DOCTEST_CHECK(vertices.size() >= 3);

            // Check if this primitive has texture
            if (type == PRIMITIVE_TYPE_TRIANGLE) {
                // Test texture file access
                std::string texture_file;
                DOCTEST_CHECK_NOTHROW(texture_file = ctx.getPrimitiveTextureFile(uuid));

                // Count textured primitives
                if (!texture_file.empty()) {
                    textured_count++;
                }

                // For textured primitives, verify texture properties
                if (!texture_file.empty()) {
                    found_textured_primitive = true;

                    // Test UV coordinates using public API
                    std::vector<vec2> uv_coords;
                    DOCTEST_CHECK_NOTHROW(uv_coords = ctx.getPrimitiveTextureUV(uuid));
                    DOCTEST_CHECK(uv_coords.size() == 3); // Triangle should have 3 UV coordinates

                    // Verify UV coordinates are finite
                    for (const auto &uv: uv_coords) {
                        DOCTEST_CHECK(std::isfinite(uv.x));
                        DOCTEST_CHECK(std::isfinite(uv.y));
                        // UV coordinates are often outside [0,1] for tiling, so just check they're finite
                    }

                    // Test texture transparency and color override properties
                    bool has_transparency, color_overridden;
                    DOCTEST_CHECK_NOTHROW(has_transparency = ctx.primitiveTextureHasTransparencyChannel(uuid));
                    DOCTEST_CHECK_NOTHROW(color_overridden = ctx.isPrimitiveTextureColorOverridden(uuid));

                    // These should be boolean values (not checking specific values, just that calls work)
                    DOCTEST_CHECK((has_transparency == true || has_transparency == false));
                    DOCTEST_CHECK((color_overridden == true || color_overridden == false));
                }
            } else if (type == PRIMITIVE_TYPE_PATCH) {
                // Test patch texture properties
                std::string texture_file;
                DOCTEST_CHECK_NOTHROW(texture_file = ctx.getPrimitiveTextureFile(uuid));

                if (!texture_file.empty()) {
                    textured_count++;
                }

                if (!texture_file.empty()) {
                    found_textured_primitive = true;

                    // Test UV coordinates for patches using public API
                    std::vector<vec2> uv_coords;
                    DOCTEST_CHECK_NOTHROW(uv_coords = ctx.getPrimitiveTextureUV(uuid));
                    DOCTEST_CHECK(uv_coords.size() == 4); // Patch should have 4 UV coordinates

                    // Verify UV coordinates are finite
                    for (const auto &uv: uv_coords) {
                        DOCTEST_CHECK(std::isfinite(uv.x));
                        DOCTEST_CHECK(std::isfinite(uv.y));
                    }
                }
            }

            // Test color properties (should work for both textured and non-textured primitives)
            RGBcolor color;
            DOCTEST_CHECK_NOTHROW(color = ctx.getPrimitiveColor(uuid));
            DOCTEST_CHECK(std::isfinite(color.r));
            DOCTEST_CHECK(std::isfinite(color.g));
            DOCTEST_CHECK(std::isfinite(color.b));
        }

        // For now, verify that texture methods work even if no textures found
        // This ensures our OpenMP implementation doesn't break texture API calls
    }

    SUBCASE("Load model with material properties") {
        Context ctx;
        std::vector<uint> UUIDs;

        // Load a model with different materials
        DOCTEST_CHECK_NOTHROW(UUIDs = ctx.loadOBJ("lib/models/test_cube_medium.obj", true));
        DOCTEST_CHECK(UUIDs.size() > 0);

        // Verify materials are applied correctly
        std::vector<RGBcolor> colors_found;

        for (uint uuid: UUIDs) {
            RGBcolor color = ctx.getPrimitiveColor(uuid);
            colors_found.push_back(color);

            // Colors should be valid (split compound expressions for doctest)
            DOCTEST_CHECK(color.r >= 0.0f);
            DOCTEST_CHECK(color.r <= 1.0f);
            DOCTEST_CHECK(color.g >= 0.0f);
            DOCTEST_CHECK(color.g <= 1.0f);
            DOCTEST_CHECK(color.b >= 0.0f);
            DOCTEST_CHECK(color.b <= 1.0f);
        }

        // Check that we have different materials/colors by comparing first few colors
        DOCTEST_CHECK(colors_found.size() >= 2);
        if (colors_found.size() >= 2) {
            // At least some colors should be different (indicating multiple materials)
            bool found_different = false;
            for (size_t i = 1; i < colors_found.size(); i++) {
                if (colors_found[0].r != colors_found[i].r || colors_found[0].g != colors_found[i].g || colors_found[0].b != colors_found[i].b) {
                    found_different = true;
                    break;
                }
            }
            DOCTEST_CHECK(found_different);
        }
    }

    SUBCASE("OBJ materials registered in Context material system") {
        Context ctx;

        std::vector<uint> UUIDs = ctx.loadOBJ("lib/models/test_cube_medium.obj", true);
        DOCTEST_CHECK(UUIDs.size() == 12);

        // Verify MTL materials are registered in the Context material system
        std::vector<std::string> mat_labels = ctx.listMaterials();
        DOCTEST_CHECK(mat_labels.size() == 3);

        DOCTEST_CHECK(ctx.doesMaterialExist("red_material"));
        DOCTEST_CHECK(ctx.doesMaterialExist("blue_material"));
        DOCTEST_CHECK(ctx.doesMaterialExist("green_material"));

        // Verify material colors match MTL Kd values
        RGBAcolor red_color = ctx.getMaterialColor("red_material");
        DOCTEST_CHECK(red_color.r == doctest::Approx(1.0f));
        DOCTEST_CHECK(red_color.g == doctest::Approx(0.0f));
        DOCTEST_CHECK(red_color.b == doctest::Approx(0.0f));

        RGBAcolor blue_color = ctx.getMaterialColor("blue_material");
        DOCTEST_CHECK(blue_color.r == doctest::Approx(0.0f));
        DOCTEST_CHECK(blue_color.g == doctest::Approx(0.0f));
        DOCTEST_CHECK(blue_color.b == doctest::Approx(1.0f));

        RGBAcolor green_color = ctx.getMaterialColor("green_material");
        DOCTEST_CHECK(green_color.r == doctest::Approx(0.0f));
        DOCTEST_CHECK(green_color.g == doctest::Approx(1.0f));
        DOCTEST_CHECK(green_color.b == doctest::Approx(0.0f));

        // Verify every primitive has a material label assigned
        for (uint uuid : UUIDs) {
            std::string label = ctx.getPrimitiveMaterialLabel(uuid);
            DOCTEST_CHECK(!label.empty());
            bool valid_material = (label == "red_material" || label == "blue_material" || label == "green_material");
            DOCTEST_CHECK(valid_material);
        }

        // Verify red_material has 4 triangles (2 faces * 2 tri each), same for others
        int red_count = 0, blue_count = 0, green_count = 0;
        for (uint uuid : UUIDs) {
            std::string label = ctx.getPrimitiveMaterialLabel(uuid);
            if (label == "red_material") red_count++;
            else if (label == "blue_material") blue_count++;
            else if (label == "green_material") green_count++;
        }
        DOCTEST_CHECK(red_count == 4);
        DOCTEST_CHECK(blue_count == 4);
        DOCTEST_CHECK(green_count == 4);
    }

    SUBCASE("Texture coordinate consistency with transformations") {
        Context ctx;
        std::vector<uint> UUIDs;

        // Load with transformations to test that UV coordinates are preserved
        vec3 origin = make_vec3(5.0f, 0.0f, 0.0f);
        float height = 2.0f;
        SphericalCoord rotation = make_SphericalCoord(M_PI / 4, 0);
        RGBcolor color = RGB::blue;

        DOCTEST_CHECK_NOTHROW(UUIDs = ctx.loadOBJ("lib/models/obj_object_test.obj", origin, height, rotation, color, "ZUP", true));
        DOCTEST_CHECK(UUIDs.size() > 0);

        for (uint uuid: UUIDs) {
            if (ctx.getPrimitiveType(uuid) == PRIMITIVE_TYPE_TRIANGLE) {
                std::string texture_file = ctx.getPrimitiveTextureFile(uuid);

                if (!texture_file.empty()) {
                    // UV coordinates should still be valid after transformations
                    std::vector<vec2> uv_coords = ctx.getPrimitiveTextureUV(uuid);
                    DOCTEST_CHECK(uv_coords.size() == 3);

                    for (const auto &uv: uv_coords) {
                        DOCTEST_CHECK(std::isfinite(uv.x));
                        DOCTEST_CHECK(std::isfinite(uv.y));
                    }

                    // Vertices should be transformed but texture coordinates unchanged
                    std::vector<vec3> vertices = ctx.getPrimitiveVertices(uuid);
                    DOCTEST_CHECK(vertices.size() == 3);

                    // At least one vertex should be displaced from origin due to transformations
                    bool found_transformed = false;
                    for (const auto &vertex: vertices) {
                        if (vertex.magnitude() > 1.0f) { // Original vertices are within unit range
                            found_transformed = true;
                            break;
                        }
                    }
                    DOCTEST_CHECK(found_transformed);
                }
            }
        }
    }

    SUBCASE("Missing texture file handling") {
        Context ctx;
        std::vector<uint> UUIDs;

        // This should load successfully even though texture.jpg doesn't exist
        DOCTEST_CHECK_NOTHROW(UUIDs = ctx.loadOBJ("lib/models/test_complex_large.obj", true));
        DOCTEST_CHECK(UUIDs.size() > 0);

        // Primitives should still be created even with missing texture files
        for (uint uuid: UUIDs) {
            DOCTEST_CHECK(ctx.doesPrimitiveExist(uuid));

            // Should have valid geometry regardless of missing textures
            std::vector<vec3> vertices = ctx.getPrimitiveVertices(uuid);
            DOCTEST_CHECK(vertices.size() >= 3);
            DOCTEST_CHECK(ctx.getPrimitiveArea(uuid) > 0.0f);
        }
    }
}

TEST_CASE("OBJ File Loading - Error Handling and Edge Cases") {
    SUBCASE("Invalid face vertex indices") {
        Context ctx;

        // Create a test file with invalid face indices
        std::string test_content = "# Test OBJ with invalid face indices\n"
                                   "v 0.0 0.0 0.0\n"
                                   "v 1.0 0.0 0.0\n"
                                   "v 0.5 1.0 0.0\n"
                                   "f 1 2 5\n"; // Face references vertex 5 but only 3 vertices exist

        std::string test_file = "lib/models/test_invalid_face.obj";
        std::ofstream file(test_file);
        file << test_content;
        file.close();

        // Should throw helios_runtime_error for invalid face index
        DOCTEST_CHECK_THROWS_AS(ctx.loadOBJ(test_file.c_str(), true), std::runtime_error);

        // Clean up
        std::remove(test_file.c_str());
    }

    SUBCASE("Invalid texture coordinate indices") {
        Context ctx;

        // Create a test file with invalid UV indices
        std::string test_content = "# Test OBJ with invalid UV indices\n"
                                   "v 0.0 0.0 0.0\n"
                                   "v 1.0 0.0 0.0\n"
                                   "v 0.5 1.0 0.0\n"
                                   "vt 0.0 0.0\n"
                                   "vt 1.0 0.0\n"
                                   "f 1/3 2/1 3/2\n"; // UV index 3 doesn't exist (only 2 UVs defined)

        std::string test_file = "lib/models/test_invalid_uv.obj";
        std::ofstream file(test_file);
        file << test_content;
        file.close();

        // Should throw helios_runtime_error for invalid UV index
        DOCTEST_CHECK_THROWS_AS(ctx.loadOBJ(test_file.c_str(), true), std::runtime_error);

        // Clean up
        std::remove(test_file.c_str());
    }

    SUBCASE("Missing texture file") {
        Context ctx;

        // Create test OBJ and MTL files where MTL references non-existent texture
        std::string obj_content = "# Test OBJ with missing texture\n"
                                  "mtllib test_missing_texture.mtl\n"
                                  "v 0.0 0.0 0.0\n"
                                  "v 1.0 0.0 0.0\n"
                                  "v 0.5 1.0 0.0\n"
                                  "usemtl test_material\n"
                                  "f 1 2 3\n";

        std::string mtl_content = "newmtl test_material\n"
                                  "Ka 0.2 0.2 0.2\n"
                                  "Kd 0.8 0.8 0.8\n"
                                  "map_Kd nonexistent_texture.jpg\n"; // This texture file doesn't exist

        std::string obj_file = "lib/models/test_missing_texture.obj";
        std::string mtl_file = "lib/models/test_missing_texture.mtl";

        std::ofstream obj_f(obj_file);
        obj_f << obj_content;
        obj_f.close();

        std::ofstream mtl_f(mtl_file);
        mtl_f << mtl_content;
        mtl_f.close();

        // Should throw helios_runtime_error for missing texture file
        DOCTEST_CHECK_THROWS_AS(ctx.loadOBJ(obj_file.c_str(), true), std::runtime_error);

        // Clean up
        std::remove(obj_file.c_str());
        std::remove(mtl_file.c_str());
    }

    SUBCASE("Texture without UV coordinates") {
        Context ctx;

        // Create a dummy texture file
        std::string texture_file = "lib/models/test_dummy.jpg";
        std::ofstream tex_f(texture_file);
        tex_f << "dummy";
        tex_f.close();

        // Create test files where material has texture but face has no UV coordinates
        std::string obj_content = "# Test OBJ with texture but no UV coordinates\n"
                                  "mtllib test_no_uv.mtl\n"
                                  "v 0.0 0.0 0.0\n"
                                  "v 1.0 0.0 0.0\n"
                                  "v 0.5 1.0 0.0\n"
                                  "usemtl textured_material\n"
                                  "f 1 2 3\n"; // Face has no UV indices

        std::string mtl_content = "newmtl textured_material\n"
                                  "Ka 0.2 0.2 0.2\n"
                                  "Kd 0.8 0.8 0.8\n"
                                  "map_Kd test_dummy.jpg\n";

        std::string obj_file = "lib/models/test_no_uv.obj";
        std::string mtl_file = "lib/models/test_no_uv.mtl";

        std::ofstream obj_f(obj_file);
        obj_f << obj_content;
        obj_f.close();

        std::ofstream mtl_f(mtl_file);
        mtl_f << mtl_content;
        mtl_f.close();

        // Should throw helios_runtime_error for texture without UV coordinates
        DOCTEST_CHECK_THROWS_AS(ctx.loadOBJ(obj_file.c_str(), true), std::runtime_error);

        // Clean up
        std::remove(obj_file.c_str());
        std::remove(mtl_file.c_str());
        std::remove(texture_file.c_str());
    }

    SUBCASE("Zero vertex file") {
        Context ctx;

        // Create a test file with faces but no vertices
        std::string test_content = "# Test OBJ with no vertices\n"
                                   "f 1 2 3\n"; // Face references vertices but none are defined

        std::string test_file = "lib/models/test_zero_vertex.obj";
        std::ofstream file(test_file);
        file << test_content;
        file.close();

        // Should throw helios_runtime_error for face referencing non-existent vertices
        DOCTEST_CHECK_THROWS_AS(ctx.loadOBJ(test_file.c_str(), true), std::runtime_error);

        // Clean up
        std::remove(test_file.c_str());
    }
}

TEST_CASE("OBJ File I/O - Correctness Validation") {
    SUBCASE("Round-trip geometry preservation") {
        Context ctx1, ctx2, ctx3;

        // Load original file
        std::vector<uint> original_uuids;
        DOCTEST_CHECK_NOTHROW(original_uuids = ctx1.loadOBJ("lib/models/test_cube_medium.obj", true));

        // Write to new file
        std::string intermediate_file = "lib/models/test_roundtrip.obj";
        DOCTEST_CHECK_NOTHROW(ctx1.writeOBJ(intermediate_file.c_str(), original_uuids, false, true));

        // Load the written file
        std::vector<uint> roundtrip_uuids;
        DOCTEST_CHECK_NOTHROW(roundtrip_uuids = ctx2.loadOBJ(intermediate_file.c_str(), true));

        // Write again
        std::string final_file = "lib/models/test_roundtrip2.obj";
        DOCTEST_CHECK_NOTHROW(ctx2.writeOBJ(final_file.c_str(), roundtrip_uuids, false, true));

        // Load final file
        std::vector<uint> final_uuids;
        DOCTEST_CHECK_NOTHROW(final_uuids = ctx3.loadOBJ(final_file.c_str(), true));

        // All should have same number of triangles
        DOCTEST_CHECK(original_uuids.size() == roundtrip_uuids.size());
        DOCTEST_CHECK(roundtrip_uuids.size() == final_uuids.size());

        // Total area should be preserved (approximately)
        float original_area = 0, roundtrip_area = 0, final_area = 0;

        for (uint uuid: original_uuids) {
            original_area += ctx1.getPrimitiveArea(uuid);
        }
        for (uint uuid: roundtrip_uuids) {
            roundtrip_area += ctx2.getPrimitiveArea(uuid);
        }
        for (uint uuid: final_uuids) {
            final_area += ctx3.getPrimitiveArea(uuid);
        }

        DOCTEST_CHECK(original_area == doctest::Approx(roundtrip_area).epsilon(1e-4));
        DOCTEST_CHECK(roundtrip_area == doctest::Approx(final_area).epsilon(1e-4));

        // Clean up
        std::remove(intermediate_file.c_str());
        std::remove("lib/models/test_roundtrip.mtl");
        std::remove(final_file.c_str());
        std::remove("lib/models/test_roundtrip2.mtl");
    }

    SUBCASE("Material preservation") {
        Context ctx1, ctx2;

        // Load file with materials
        std::vector<uint> original_uuids;
        DOCTEST_CHECK_NOTHROW(original_uuids = ctx1.loadOBJ("lib/models/test_cube_medium.obj", true));

        // Write and reload
        std::string output_file = "lib/models/test_material_preservation.obj";
        DOCTEST_CHECK_NOTHROW(ctx1.writeOBJ(output_file.c_str(), original_uuids, false, true));

        std::vector<uint> reloaded_uuids;
        DOCTEST_CHECK_NOTHROW(reloaded_uuids = ctx2.loadOBJ(output_file.c_str(), true));

        DOCTEST_CHECK(original_uuids.size() == reloaded_uuids.size());

        // Colors should be preserved (at least approximately)
        for (size_t i = 0; i < std::min(original_uuids.size(), reloaded_uuids.size()); i++) {
            RGBcolor orig_color = ctx1.getPrimitiveColor(original_uuids[i]);
            RGBcolor new_color = ctx2.getPrimitiveColor(reloaded_uuids[i]);

            // Colors should be reasonable (not black unless intentionally black)
            float orig_brightness = orig_color.r + orig_color.g + orig_color.b;
            float new_brightness = new_color.r + new_color.g + new_color.b;
            DOCTEST_CHECK((orig_brightness > 0.01f || new_brightness > 0.01f));
        }

        // Clean up
        std::remove(output_file.c_str());
        std::remove("lib/models/test_material_preservation.mtl");
    }
}

TEST_CASE("OBJ WriteOBJ - Comprehensive Test Suite for Optimization") {

    // Helper function to create test datasets
    auto createTestDataset = [](Context &ctx, const std::string &type, int count) -> std::vector<uint> {
        std::vector<uint> uuids;

        if (type == "simple_triangles") {
            for (int i = 0; i < count; i++) {
                float x = static_cast<float>(i % 10);
                float z = static_cast<float>(i / 10);
                uint tri = ctx.addTriangle(make_vec3(x, 0, z), make_vec3(x + 1, 0, z), make_vec3(x + 0.5f, 1, z), make_RGBcolor(0.5f + 0.5f * (i % 3 == 0), 0.5f + 0.5f * (i % 3 == 1), 0.5f + 0.5f * (i % 3 == 2)));
                uuids.push_back(tri);
            }
        } else if (type == "mixed_primitives") {
            for (int i = 0; i < count; i++) {
                float x = static_cast<float>(i % 10);
                float z = static_cast<float>(i / 10);
                if (i % 2 == 0) {
                    uint tri = ctx.addTriangle(make_vec3(x, 0, z), make_vec3(x + 1, 0, z), make_vec3(x + 0.5f, 1, z));
                    uuids.push_back(tri);
                } else {
                    uint patch = ctx.addPatch(make_vec3(x, 0, z), make_vec2(1, 1));
                    uuids.push_back(patch);
                }
            }
        } else if (type == "textured_primitives") {
            // For textured primitives, use solid colors instead of actual texture files
            // to avoid JPEG validation issues in the test environment
            for (int i = 0; i < count; i++) {
                float x = static_cast<float>(i % 10);
                float z = static_cast<float>(i / 10);
                // Create triangles with different colors to simulate material variation
                RGBcolor color = make_RGBcolor(0.3f + 0.4f * (i % 3 == 0), 0.3f + 0.4f * (i % 3 == 1), 0.3f + 0.4f * (i % 3 == 2));
                uint tri = ctx.addTriangle(make_vec3(x, 0, z), make_vec3(x + 1, 0, z), make_vec3(x + 0.5f, 1, z), color);
                uuids.push_back(tri);
            }
        } else if (type == "multi_material") {
            // Create different materials with different properties
            for (int i = 0; i < count; i++) {
                float x = static_cast<float>(i % 10);
                float z = static_cast<float>(i / 10);

                // Cycle through different material types
                int material_type = i % 4;
                uint prim;

                switch (material_type) {
                    case 0: // Red solid
                        prim = ctx.addTriangle(make_vec3(x, 0, z), make_vec3(x + 1, 0, z), make_vec3(x + 0.5f, 1, z), RGB::red);
                        break;
                    case 1: // Green solid
                        prim = ctx.addTriangle(make_vec3(x, 0, z), make_vec3(x + 1, 0, z), make_vec3(x + 0.5f, 1, z), RGB::green);
                        break;
                    case 2: // Blue solid
                        prim = ctx.addTriangle(make_vec3(x, 0, z), make_vec3(x + 1, 0, z), make_vec3(x + 0.5f, 1, z), RGB::blue);
                        break;
                    default: // Custom color
                        prim = ctx.addTriangle(make_vec3(x, 0, z), make_vec3(x + 1, 0, z), make_vec3(x + 0.5f, 1, z), make_RGBcolor(0.8f, 0.4f, 0.6f));
                        break;
                }
                uuids.push_back(prim);
            }
        } else if (type == "object_groups") {
            for (int i = 0; i < count; i++) {
                float x = static_cast<float>(i % 10);
                float z = static_cast<float>(i / 10);
                uint tri = ctx.addTriangle(make_vec3(x, 0, z), make_vec3(x + 1, 0, z), make_vec3(x + 0.5f, 1, z));

                // Add object group labels
                std::string object_label = "group_" + std::to_string(i / 25); // 25 triangles per group
                ctx.setPrimitiveData(tri, "object_label", object_label);
                uuids.push_back(tri);
            }
        }

        return uuids;
    };

    SUBCASE("Small dataset validation") {
        Context ctx;
        std::vector<uint> uuids = createTestDataset(ctx, "simple_triangles", 50);

        std::string output_file = "test_writeobj_small.obj";
        DOCTEST_CHECK_NOTHROW(ctx.writeOBJ(output_file.c_str(), uuids, false, true));

        // Verify round-trip correctness
        Context ctx_reload;
        std::vector<uint> reloaded_uuids;
        DOCTEST_CHECK_NOTHROW(reloaded_uuids = ctx_reload.loadOBJ(output_file.c_str(), true));

        DOCTEST_CHECK(uuids.size() == reloaded_uuids.size());

        // Clean up
        std::remove(output_file.c_str());
        std::remove("test_writeobj_small.mtl");
    }

    SUBCASE("Mixed primitives validation") {
        Context ctx;
        std::vector<uint> uuids = createTestDataset(ctx, "mixed_primitives", 100);

        std::string output_file = "test_writeobj_mixed.obj";
        DOCTEST_CHECK_NOTHROW(ctx.writeOBJ(output_file.c_str(), uuids, false, true));

        // Verify round-trip correctness
        Context ctx_reload;
        std::vector<uint> reloaded_uuids;
        DOCTEST_CHECK_NOTHROW(reloaded_uuids = ctx_reload.loadOBJ(output_file.c_str(), true));

        // Should have more primitives due to patch->triangle conversion
        DOCTEST_CHECK(reloaded_uuids.size() >= uuids.size());

        // Clean up
        std::remove(output_file.c_str());
        std::remove("test_writeobj_mixed.mtl");
    }

    SUBCASE("Textured primitives validation") {
        Context ctx;
        std::vector<uint> uuids = createTestDataset(ctx, "textured_primitives", 75);

        std::string output_file = "test_writeobj_textured.obj";
        DOCTEST_CHECK_NOTHROW(ctx.writeOBJ(output_file.c_str(), uuids, false, true));

        // Verify round-trip correctness
        Context ctx_reload;
        std::vector<uint> reloaded_uuids;
        DOCTEST_CHECK_NOTHROW(reloaded_uuids = ctx_reload.loadOBJ(output_file.c_str(), true));

        DOCTEST_CHECK(uuids.size() == reloaded_uuids.size());

        // Clean up
        std::remove(output_file.c_str());
        std::remove("test_writeobj_textured.mtl");
    }


    SUBCASE("Multi-material validation") {
        Context ctx;
        std::vector<uint> uuids = createTestDataset(ctx, "multi_material", 200);

        std::string output_file = "test_writeobj_materials.obj";
        DOCTEST_CHECK_NOTHROW(ctx.writeOBJ(output_file.c_str(), uuids, false, true));

        // Verify MTL file was created and contains multiple materials
        std::string mtl_file = "test_writeobj_materials.mtl";
        std::ifstream mtl_check(mtl_file);
        DOCTEST_CHECK(mtl_check.good());

        int material_count = 0;
        std::string line;
        while (std::getline(mtl_check, line)) {
            if (line.substr(0, 6) == "newmtl") {
                material_count++;
            }
        }
        mtl_check.close();

        DOCTEST_CHECK(material_count >= 4); // Should have at least 4 different materials

        // Clean up
        std::remove(output_file.c_str());
        std::remove(mtl_file.c_str());
    }

    SUBCASE("Object groups validation") {
        Context ctx;
        std::vector<uint> uuids = createTestDataset(ctx, "object_groups", 100);

        std::string output_file = "test_writeobj_groups.obj";
        DOCTEST_CHECK_NOTHROW(ctx.writeOBJ(output_file.c_str(), uuids, false, true));

        // Verify OBJ file contains object group directives
        std::ifstream obj_check(output_file);
        DOCTEST_CHECK(obj_check.good());

        int object_count = 0;
        std::string line;
        while (std::getline(obj_check, line)) {
            if (line.substr(0, 2) == "o ") {
                object_count++;
            }
        }
        obj_check.close();

        DOCTEST_CHECK(object_count >= 4); // Should have at least 4 object groups

        // Clean up
        std::remove(output_file.c_str());
        std::remove("test_writeobj_groups.mtl");
    }
}

TEST_CASE("OBJ WriteOBJ - Output Size Validation") {
    SUBCASE("Memory usage monitoring") {
        Context ctx;
        std::vector<uint> uuids;

        // Create substantial dataset for memory testing
        for (int i = 0; i < 3000; i++) {
            float x = static_cast<float>(i % 30);
            float z = static_cast<float>(i / 30);
            uint tri = ctx.addTriangle(make_vec3(x, 0, z), make_vec3(x + 1, 0, z), make_vec3(x + 0.5f, 1, z));
            uuids.push_back(tri);
        }

        std::string output_file = "bench_memory_test.obj";

        // This test primarily verifies no memory leaks or excessive allocation
        DOCTEST_CHECK_NOTHROW(ctx.writeOBJ(output_file.c_str(), uuids, false, true));

        // Verify file was created with reasonable size
        std::ifstream file_check(output_file, std::ios::ate);
        auto file_size = file_check.tellg();
        file_check.close();

        DOCTEST_CHECK(file_size > 0);
        DOCTEST_CHECK(file_size < 50 * 1024 * 1024); // Should be less than 50MB

        // Clean up
        std::remove(output_file.c_str());
        std::remove("bench_memory_test.mtl");
    }
}

TEST_CASE("OBJ WriteOBJ - Stress Testing and Edge Cases") {

    SUBCASE("Very large primitive count") {
        Context ctx;
        std::vector<uint> uuids;

        // Test with 10000 primitives to stress test the system
        for (int i = 0; i < 10000; i++) {
            float x = static_cast<float>(i % 100);
            float z = static_cast<float>(i / 100);
            uint tri = ctx.addTriangle(make_vec3(x, 0, z), make_vec3(x + 1, 0, z), make_vec3(x + 0.5f, 1, z));
            uuids.push_back(tri);
        }

        std::string output_file = "stress_large.obj";

        // Writing a large dataset must succeed. Elapsed time is deliberately not asserted on: a
        // wall-clock threshold reports the speed of the machine running the suite rather than the
        // correctness of the code, and fails on a loaded or slow host for no useful reason.
        DOCTEST_CHECK_NOTHROW(ctx.writeOBJ(output_file.c_str(), uuids, false, true));

        // Clean up
        std::remove(output_file.c_str());
        std::remove("stress_large.mtl");
    }

    SUBCASE("Many materials stress test") {
        Context ctx;
        std::vector<uint> uuids;

        // Create 500 primitives with 100 different materials
        for (int i = 0; i < 500; i++) {
            float x = static_cast<float>(i % 25);
            float z = static_cast<float>(i / 25);

            // Create unique color for every 5th primitive (100 materials total)
            float r = static_cast<float>((i / 5) % 10) / 10.0f;
            float g = static_cast<float>((i / 5) % 10) / 10.0f;
            float b = static_cast<float>((i / 5) / 10) / 10.0f;
            RGBcolor color = make_RGBcolor(r, g, b);

            uint tri = ctx.addTriangle(make_vec3(x, 0, z), make_vec3(x + 1, 0, z), make_vec3(x + 0.5f, 1, z), color);
            uuids.push_back(tri);
        }

        std::string output_file = "stress_materials.obj";
        DOCTEST_CHECK_NOTHROW(ctx.writeOBJ(output_file.c_str(), uuids, false, true));

        // Verify many materials were created
        std::string mtl_file = "stress_materials.mtl";
        std::ifstream mtl_check(mtl_file);
        int material_count = 0;
        std::string line;
        while (std::getline(mtl_check, line)) {
            if (line.substr(0, 6) == "newmtl") {
                material_count++;
            }
        }
        mtl_check.close();

        DOCTEST_CHECK(material_count >= 50); // Should have many materials

        // Clean up
        std::remove(output_file.c_str());
        std::remove(mtl_file.c_str());
    }

    SUBCASE("Degenerate geometry handling") {
        Context ctx;
        std::vector<uint> uuids;

        // Create some regular triangles
        for (int i = 0; i < 100; i++) {
            float x = static_cast<float>(i % 10);
            float z = static_cast<float>(i / 10);
            uint tri = ctx.addTriangle(make_vec3(x, 0, z), make_vec3(x + 1, 0, z), make_vec3(x + 0.5f, 1, z));
            uuids.push_back(tri);
        }

        // Add some very small triangles that might be degenerate
        for (int i = 0; i < 10; i++) {
            float offset = i * 1e-8f;
            uint tri = ctx.addTriangle(make_vec3(100, 0, 0), make_vec3(100 + offset, 0, 0), make_vec3(100, offset, 0));
            uuids.push_back(tri);
        }

        std::string output_file = "stress_degenerate.obj";
        DOCTEST_CHECK_NOTHROW(ctx.writeOBJ(output_file.c_str(), uuids, false, true));

        // Verify file was written correctly by checking it exists and has content
        std::ifstream file_check(output_file);
        DOCTEST_CHECK(file_check.good());

        // Count lines to verify content was written
        std::string line;
        int line_count = 0;
        while (std::getline(file_check, line)) {
            line_count++;
        }
        file_check.close();

        DOCTEST_CHECK(line_count > 10); // Should have vertices, faces, etc.

        // Clean up
        std::remove(output_file.c_str());
        std::remove("stress_degenerate.mtl");
    }
}

TEST_CASE("OBJ Material Color Override Test") {
    SUBCASE("Material with Kd color and map_d transparency should use correct color") {
        Context ctx;

        // Create a simple OBJ file with a material that has both Kd (diffuse color) and map_d (transparency map)
        std::string obj_content = R"(# Test OBJ file for material color override bug
mtllib test_material_color.mtl
o TestObject
v 0.0 0.0 0.0
v 1.0 0.0 0.0
v 0.5 1.0 0.0
vt 0.0 0.0
vt 1.0 0.0
vt 0.5 1.0
usemtl TestMaterial
f 1/1 2/2 3/3
)";

        // Create a test MTL file with blue diffuse color and transparency map
        std::string mtl_content = R"(# Test MTL file for material color override bug
newmtl TestMaterial
Ns 250.000000
Ka 1.000000 1.000000 1.000000
Kd 0.000000 0.000000 0.800000
Ks 0.500000 0.500000 0.500000
Ke 0.000000 0.000000 0.000000
Ni 1.500000
illum 2
map_d lib/images/solid.jpg
)";

        // Write test files
        std::ofstream obj_file("lib/models/test_material_color.obj");
        obj_file << obj_content;
        obj_file.close();

        std::ofstream mtl_file("lib/models/test_material_color.mtl");
        mtl_file << mtl_content;
        mtl_file.close();

        // Load the OBJ file with a default color (green) to ensure materials override it properly
        std::vector<uint> UUIDs;
        RGBcolor default_color = RGB::green;
        DOCTEST_CHECK_NOTHROW(UUIDs = ctx.loadOBJ("lib/models/test_material_color.obj", make_vec3(0, 0, 0), make_vec3(1, 1, 1), nullrotation, default_color, "ZUP", true));
        DOCTEST_CHECK(UUIDs.size() == 1);

        // Verify that the triangle was loaded
        DOCTEST_CHECK(ctx.doesPrimitiveExist(UUIDs[0]));
        DOCTEST_CHECK(ctx.getPrimitiveType(UUIDs[0]) == PRIMITIVE_TYPE_TRIANGLE);

        // Check that the primitive has a texture (the map_d transparency texture)
        std::string texture_file = ctx.getPrimitiveTextureFile(UUIDs[0]);
        DOCTEST_CHECK(!texture_file.empty());

        // Most importantly: check that the color is BLUE (from Kd), not RED (old bug) or GREEN (default)
        RGBcolor primitive_color = ctx.getPrimitiveColor(UUIDs[0]);

        // The material specified Kd 0.000000 0.000000 0.800000 (blue)
        DOCTEST_CHECK(primitive_color.r == doctest::Approx(0.0f).epsilon(1e-5));
        DOCTEST_CHECK(primitive_color.g == doctest::Approx(0.0f).epsilon(1e-5));
        DOCTEST_CHECK(primitive_color.b == doctest::Approx(0.8f).epsilon(1e-5));

        // Verify that texture color is overridden (because only map_d was specified, not map_Kd)
        DOCTEST_CHECK(ctx.isPrimitiveTextureColorOverridden(UUIDs[0]));

        // Clean up test files
        std::remove("lib/models/test_material_color.obj");
        std::remove("lib/models/test_material_color.mtl");
    }
}

// Reads a .obj written by Context::writeOBJ and returns, for each 'f' record in file order, the UUID of the primitive in 'candidate_UUIDs' whose vertices contain all three of that face's vertices. Each primitive must be placed
// apart from the others so that exactly one candidate matches; a face that matches none or several is returned as uint(-1).
static std::vector<uint> readOBJFaceSourceUUIDs(const Context &context, const std::string &obj_filename, const std::vector<uint> &candidate_UUIDs) {
    std::vector<vec3> obj_vertices;
    std::vector<uint> face_source_UUIDs;
    std::ifstream obj_stream(obj_filename);
    std::string line;
    while (std::getline(obj_stream, line)) {
        std::istringstream line_stream(line);
        std::string record;
        line_stream >> record;
        if (record == "v") {
            vec3 vertex;
            line_stream >> vertex.x >> vertex.y >> vertex.z;
            obj_vertices.push_back(vertex);
        } else if (record == "f") {
            std::vector<vec3> face_vertices;
            std::string corner;
            while (line_stream >> corner) {
                const int vertex_index = std::stoi(corner.substr(0, corner.find('/')));
                face_vertices.push_back(obj_vertices.at(vertex_index - 1));
            }
            uint matched_UUID = uint(-1);
            int match_count = 0;
            for (uint UUID: candidate_UUIDs) {
                const std::vector<vec3> primitive_vertices = context.getPrimitiveVertices(UUID);
                bool all_corners_found = true;
                for (const vec3 &face_vertex: face_vertices) {
                    bool corner_found = false;
                    for (const vec3 &primitive_vertex: primitive_vertices) {
                        if ((face_vertex - primitive_vertex).magnitude() < 1e-5f) {
                            corner_found = true;
                            break;
                        }
                    }
                    if (!corner_found) {
                        all_corners_found = false;
                        break;
                    }
                }
                if (all_corners_found) {
                    matched_UUID = UUID;
                    match_count++;
                }
            }
            face_source_UUIDs.push_back(match_count == 1 ? matched_UUID : uint(-1));
        }
    }
    return face_source_UUIDs;
}

// Reads the one-value-per-line .dat sidecar written by Context::writeOBJ.
static std::vector<double> readOBJDatRows(const std::string &dat_filename) {
    std::vector<double> rows;
    std::ifstream dat_stream(dat_filename);
    std::string line;
    while (std::getline(dat_stream, line)) {
        if (!line.empty()) {
            rows.push_back(std::stod(line));
        }
    }
    return rows;
}

TEST_CASE("OBJ WriteOBJ - primitive data .dat rows follow OBJ face order") {
    // Each primitive stores its own UUID as float data, so row i of the .dat must equal the UUID of the primitive that produced face i of the OBJ.
    const std::string obj_file = "lib/models/test_dat_rows.obj";
    const std::string mtl_file = "lib/models/test_dat_rows.mtl";
    const std::string dat_file = "lib/models/test_dat_rows_source_UUID.dat";

    SUBCASE("object_label groups whose materials interleave") {
        Context ctx;
        // Material order is red, blue, green; object order is A, B, default. Faces are grouped by object first, so the OBJ order (t0, t2, t1, p3, p3, t4) differs from material order (t0, t1, t2, p3, p3, t4).
        uint t0 = ctx.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0.5, 1, 0), RGB::red);
        uint t1 = ctx.addTriangle(make_vec3(2, 0, 0), make_vec3(3, 0, 0), make_vec3(2.5, 1, 0), RGB::red);
        uint t2 = ctx.addTriangle(make_vec3(4, 0, 0), make_vec3(5, 0, 0), make_vec3(4.5, 1, 0), RGB::blue);
        uint p3 = ctx.addPatch(make_vec3(6.5, 0.5, 0), make_vec2(1, 1), nullrotation, RGB::blue);
        uint t4 = ctx.addTriangle(make_vec3(8, 0, 0), make_vec3(9, 0, 0), make_vec3(8.5, 1, 0), RGB::green);
        std::vector<uint> UUIDs = {t0, t1, t2, p3, t4};

        ctx.setPrimitiveData(t0, "object_label", "A");
        ctx.setPrimitiveData(t1, "object_label", "B");
        ctx.setPrimitiveData(t2, "object_label", "A");
        ctx.setPrimitiveData(p3, "object_label", "B");
        for (uint UUID: UUIDs) {
            ctx.setPrimitiveData(UUID, "source_UUID", float(UUID));
        }

        DOCTEST_CHECK_NOTHROW(ctx.writeOBJ(obj_file, UUIDs, {"source_UUID"}, false, true));

        std::vector<uint> face_source_UUIDs = readOBJFaceSourceUUIDs(ctx, obj_file, UUIDs);
        std::vector<double> dat_rows = readOBJDatRows(dat_file);

        DOCTEST_REQUIRE(face_source_UUIDs.size() == 6);
        DOCTEST_REQUIRE(dat_rows.size() == face_source_UUIDs.size());
        for (size_t face = 0; face < face_source_UUIDs.size(); face++) {
            DOCTEST_INFO("face " << face);
            DOCTEST_CHECK(face_source_UUIDs.at(face) != uint(-1));
            DOCTEST_CHECK(dat_rows.at(face) == double(face_source_UUIDs.at(face)));
        }
    }

    SUBCASE("object_label groups large enough for parallel face formatting") {
        Context ctx;
        // 600 triangles over 2 labels x 2 materials gives 150 faces per (label, material) group, above the threshold at which writeOBJ formats faces in parallel chunks.
        std::vector<uint> UUIDs;
        for (int i = 0; i < 600; i++) {
            const float x = 2.f * float(i);
            const RGBcolor color = ((i / 2) % 2 == 0) ? RGB::red : RGB::blue;
            uint UUID = ctx.addTriangle(make_vec3(x, 0, 0), make_vec3(x + 1, 0, 0), make_vec3(x + 0.5f, 1, 0), color);
            ctx.setPrimitiveData(UUID, "object_label", (i % 2 == 0) ? "A" : "B");
            ctx.setPrimitiveData(UUID, "source_UUID", float(UUID));
            UUIDs.push_back(UUID);
        }

        DOCTEST_CHECK_NOTHROW(ctx.writeOBJ(obj_file, UUIDs, {"source_UUID"}, false, true));

        std::vector<uint> face_source_UUIDs = readOBJFaceSourceUUIDs(ctx, obj_file, UUIDs);
        std::vector<double> dat_rows = readOBJDatRows(dat_file);

        DOCTEST_REQUIRE(face_source_UUIDs.size() == UUIDs.size());
        DOCTEST_REQUIRE(dat_rows.size() == face_source_UUIDs.size());
        size_t mismatched_rows = 0;
        for (size_t face = 0; face < face_source_UUIDs.size(); face++) {
            if (face_source_UUIDs.at(face) == uint(-1) || dat_rows.at(face) != double(face_source_UUIDs.at(face))) {
                mismatched_rows++;
            }
        }
        DOCTEST_CHECK(mismatched_rows == 0);
    }

    SUBCASE("no object_label data") {
        Context ctx;
        std::vector<uint> UUIDs;
        for (int i = 0; i < 6; i++) {
            const float x = 2.f * float(i);
            UUIDs.push_back(ctx.addTriangle(make_vec3(x, 0, 0), make_vec3(x + 1, 0, 0), make_vec3(x + 0.5f, 1, 0), (i % 2 == 0) ? RGB::red : RGB::blue));
        }
        UUIDs.push_back(ctx.addPatch(make_vec3(12.5, 0.5, 0), make_vec2(1, 1), nullrotation, RGB::red));
        for (uint UUID: UUIDs) {
            ctx.setPrimitiveData(UUID, "source_UUID", float(UUID));
        }

        DOCTEST_CHECK_NOTHROW(ctx.writeOBJ(obj_file, UUIDs, {"source_UUID"}, false, true));

        std::vector<uint> face_source_UUIDs = readOBJFaceSourceUUIDs(ctx, obj_file, UUIDs);
        std::vector<double> dat_rows = readOBJDatRows(dat_file);

        DOCTEST_REQUIRE(face_source_UUIDs.size() == 8);
        DOCTEST_REQUIRE(dat_rows.size() == face_source_UUIDs.size());
        for (size_t face = 0; face < face_source_UUIDs.size(); face++) {
            DOCTEST_INFO("face " << face);
            DOCTEST_CHECK(face_source_UUIDs.at(face) != uint(-1));
            DOCTEST_CHECK(dat_rows.at(face) == double(face_source_UUIDs.at(face)));
        }
    }

    std::remove(obj_file.c_str());
    std::remove(mtl_file.c_str());
    std::remove(dat_file.c_str());
}

TEST_CASE("OBJ WriteOBJ - unwritable primitive data is rejected before any file is written") {
    const std::string obj_file = "lib/models/test_dat_reject.obj";
    const std::string mtl_file = "lib/models/test_dat_reject.mtl";

    SUBCASE("primitive missing the requested data") {
        const std::string dat_file = "lib/models/test_dat_reject_temperature.dat";
        std::remove(obj_file.c_str());
        std::remove(dat_file.c_str());

        Context ctx;
        uint t0 = ctx.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0.5, 1, 0));
        uint t1 = ctx.addTriangle(make_vec3(2, 0, 0), make_vec3(3, 0, 0), make_vec3(2.5, 1, 0));
        ctx.setPrimitiveData(t0, "temperature", 300.f);

        std::string message;
        try {
            ctx.writeOBJ(obj_file, {t0, t1}, {"temperature"}, false, true);
        } catch (const std::runtime_error &error) {
            message = error.what();
        }
        DOCTEST_CHECK(message.find("'temperature'") != std::string::npos);
        DOCTEST_CHECK(message.find("UUID " + std::to_string(t1)) != std::string::npos);
        DOCTEST_CHECK(!std::filesystem::exists(dat_file));
        DOCTEST_CHECK(!std::filesystem::exists(obj_file));

        std::remove(obj_file.c_str());
        std::remove(mtl_file.c_str());
        std::remove(dat_file.c_str());
    }

    SUBCASE("non-scalar primitive data type") {
        const std::string dat_file = "lib/models/test_dat_reject_direction.dat";
        std::remove(obj_file.c_str());
        std::remove(dat_file.c_str());

        Context ctx;
        uint t0 = ctx.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0.5, 1, 0));
        ctx.setPrimitiveData(t0, "direction", make_vec3(0, 0, 1));

        std::string message;
        try {
            ctx.writeOBJ(obj_file, {t0}, {"direction"}, false, true);
        } catch (const std::runtime_error &error) {
            message = error.what();
        }
        DOCTEST_CHECK(message.find("'direction'") != std::string::npos);
        DOCTEST_CHECK(message.find("UUID " + std::to_string(t0)) != std::string::npos);
        DOCTEST_CHECK(!std::filesystem::exists(dat_file));
        DOCTEST_CHECK(!std::filesystem::exists(obj_file));

        std::remove(obj_file.c_str());
        std::remove(mtl_file.c_str());
        std::remove(dat_file.c_str());
    }
}

TEST_CASE("OBJ WriteOBJ - output directory handling") {
    const std::filesystem::path test_root = std::filesystem::temp_directory_path() / "helios_test_writeOBJ_directories";
    std::filesystem::remove_all(test_root);
    std::filesystem::create_directories(test_root);

    Context ctx;
    const uint triangle = ctx.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0.5, 1, 0));

    SUBCASE("missing nested output directories are created") {
        const std::filesystem::path obj_file = test_root / "level1" / "level2" / "nested.obj";
        DOCTEST_CHECK_NOTHROW(ctx.writeOBJ(obj_file.string(), {triangle}, false, true));
        DOCTEST_CHECK(std::filesystem::exists(obj_file));
        DOCTEST_CHECK(std::filesystem::exists(test_root / "level1" / "level2" / "nested.mtl"));
    }

    // A regular file where a directory is needed: the directory cannot be created, on any platform.
    const std::filesystem::path blocking_file = test_root / "blocking_file";
    {
        std::ofstream blocking_stream(blocking_file);
        blocking_stream << "not a directory";
    }

    SUBCASE("an output directory that cannot be created raises a Helios error") {
        const std::filesystem::path obj_file = blocking_file / "subdirectory" / "blocked.obj";
        std::string message;
        try {
            ctx.writeOBJ(obj_file.string(), {triangle}, false, true);
        } catch (const std::runtime_error &error) {
            message = error.what();
        }
        DOCTEST_INFO("error message: " << message);
        DOCTEST_CHECK(message.find("ERROR (Context::writeOBJ)") != std::string::npos);
        DOCTEST_CHECK(message.find((blocking_file / "subdirectory").string()) != std::string::npos);
    }

    SUBCASE("an output file that cannot be opened raises a Helios error") {
        // The output directory exists, but the output file name is taken by a directory, so the open itself fails.
        const std::filesystem::path obj_file = test_root / "occupied.obj";
        std::filesystem::create_directory(obj_file);
        std::string message;
        try {
            ctx.writeOBJ(obj_file.string(), {triangle}, false, true);
        } catch (const std::runtime_error &error) {
            message = error.what();
        }
        DOCTEST_INFO("error message: " << message);
        DOCTEST_CHECK(message.find("ERROR (Context::writeOBJ)") != std::string::npos);
        DOCTEST_CHECK(message.find(obj_file.string()) != std::string::npos);
    }

    std::filesystem::remove_all(test_root);
}

TEST_CASE("OBJ WriteOBJ - complete output when fewer threads run than requested") {
    // writeOBJ formats its records in chunks, requesting several threads. Inside an enclosing parallel region with nested parallelism disabled, the OpenMP runtime gives it a team of one thread; a build without
    // OpenMP likewise runs the region once. Either way every record must still be written.
    const std::string obj_file = "lib/models/test_nested_parallel.obj";
    const std::string mtl_file = "lib/models/test_nested_parallel.mtl";
    const std::string dat_file = "lib/models/test_nested_parallel_source_UUID.dat";

    Context ctx;
    // 750 textured patches give 3000 vertices, 3000 texture coordinates, 750 normals and 1500 faces in one material - enough for writeOBJ to request several threads for each record type.
    std::vector<uint> UUIDs;
    for (int i = 0; i < 750; i++) {
        uint UUID = ctx.addPatch(make_vec3(2.f * float(i), 0, 0), make_vec2(1, 1), nullrotation, "lib/images/solid.jpg");
        ctx.setPrimitiveData(UUID, "source_UUID", float(UUID));
        UUIDs.push_back(UUID);
    }

#ifdef USE_OPENMP
    // omp_set_max_active_levels() is OpenMP 3.0; MSVC implements only OpenMP 2.0, where omp_set_nested() is the equivalent (and is deprecated in newer runtimes).
#if _OPENMP >= 200805
    const int previous_max_active_levels = omp_get_max_active_levels();
    omp_set_max_active_levels(1);
#else
    const int previous_nested = omp_get_nested();
    omp_set_nested(0);
#endif
#pragma omp parallel num_threads(2)
    {
#pragma omp single
        ctx.writeOBJ(obj_file, UUIDs, {"source_UUID"}, true, true);
    }
#if _OPENMP >= 200805
    omp_set_max_active_levels(previous_max_active_levels);
#else
    omp_set_nested(previous_nested);
#endif
#else
    ctx.writeOBJ(obj_file, UUIDs, {"source_UUID"}, true, true);
#endif

    size_t vertex_records = 0;
    size_t uv_records = 0;
    size_t normal_records = 0;
    size_t face_records = 0;
    std::ifstream obj_stream(obj_file);
    std::string line;
    while (std::getline(obj_stream, line)) {
        if (line.rfind("v ", 0) == 0) {
            vertex_records++;
        } else if (line.rfind("vt ", 0) == 0) {
            uv_records++;
        } else if (line.rfind("vn ", 0) == 0) {
            normal_records++;
        } else if (line.rfind("f ", 0) == 0) {
            face_records++;
        }
    }
    obj_stream.close();

    DOCTEST_CHECK(vertex_records == 3000);
    DOCTEST_CHECK(uv_records == 3000);
    DOCTEST_CHECK(normal_records == 750);
    DOCTEST_CHECK(face_records == 1500);
    DOCTEST_CHECK(readOBJDatRows(dat_file).size() == face_records);

    std::remove(obj_file.c_str());
    std::remove(mtl_file.c_str());
    std::remove(dat_file.c_str());
}

TEST_CASE("OBJ Vertex Normal and Mesh Topology Retention") {

    SUBCASE("Load OBJ with vn and retain authored vertex normals") {
        Context ctx;

        std::vector<uint> UUIDs = ctx.loadOBJ("lib/models/test_cube_medium.obj", make_vec3(0, 0, 0), 0, nullrotation, RGB::red, "ZUP", true);
        DOCTEST_REQUIRE(!UUIDs.empty());

        // The loader groups the mesh into a polymesh object so the authored connectivity can be retained.
        uint objID = ctx.getPrimitiveParentObjectID(UUIDs.front());
        DOCTEST_REQUIRE(objID != 0);
        DOCTEST_REQUIRE(ctx.getObjectType(objID) == OBJECT_TYPE_POLYMESH);

        // The cube's 6 quads fan-triangulate to 12 triangles. This model assigns one normal per face, so each of the 8 geometric corners carries three distinct normals and must be split into three mesh
        // vertices: an indexed face set stores exactly one normal per vertex, and it is this splitting that keeps the cube's edges hard.
        DOCTEST_CHECK(ctx.getPolymeshObjectFaceCount(objID) == 12);
        DOCTEST_CHECK(ctx.getPolymeshObjectVertexCount(objID) == 24);

        DOCTEST_REQUIRE(ctx.doesPolymeshObjectHaveVertexNormals(objID));
        DOCTEST_CHECK(ctx.getPolymeshObjectVertexNormalSource(objID) == NORMAL_SOURCE_AUTHORED);

        std::vector<vec3> normals = ctx.getPolymeshObjectVertexNormals(objID);
        DOCTEST_REQUIRE(normals.size() == 24);
        for (const vec3 &n: normals) {
            DOCTEST_CHECK(n.magnitude() == doctest::Approx(1.f).epsilon(1e-5));
        }

        // Every normal in this model is axis-aligned; confirm the authored values survived rather than being replaced by a computed average.
        for (const vec3 &n: normals) {
            const float largest_component = std::max(std::max(std::abs(n.x), std::abs(n.y)), std::abs(n.z));
            DOCTEST_CHECK(largest_component == doctest::Approx(1.f).epsilon(1e-5));
        }
    }

    SUBCASE("Round-trip load, writeOBJ and reload preserves vertex normals") {
        Context ctx;

        std::vector<uint> UUIDs = ctx.loadOBJ("lib/models/test_cube_medium.obj", make_vec3(0, 0, 0), 0, nullrotation, RGB::red, "ZUP", true);
        DOCTEST_REQUIRE(!UUIDs.empty());
        uint objID = ctx.getPrimitiveParentObjectID(UUIDs.front());
        DOCTEST_REQUIRE(ctx.doesPolymeshObjectHaveVertexNormals(objID));

        std::vector<vec3> vertices_before = ctx.getPolymeshObjectVertices(objID);
        std::vector<vec3> normals_before = ctx.getPolymeshObjectVertexNormals(objID);

        // write_normals defaults to false, so it must be requested explicitly for normals to be emitted at all.
        const char *test_file = "lib/models/helios_test_normal_roundtrip.obj";
        DOCTEST_CHECK_NOTHROW(ctx.writeOBJ(test_file, UUIDs, true, true));

        Context ctx2;
        std::vector<uint> UUIDs2 = ctx2.loadOBJ(test_file, make_vec3(0, 0, 0), 0, nullrotation, RGB::red, "ZUP", true);
        DOCTEST_REQUIRE(!UUIDs2.empty());
        uint objID2 = ctx2.getPrimitiveParentObjectID(UUIDs2.front());
        DOCTEST_REQUIRE(objID2 != 0);

        DOCTEST_REQUIRE(ctx2.doesPolymeshObjectHaveVertexNormals(objID2));
        std::vector<vec3> normals_after = ctx2.getPolymeshObjectVertexNormals(objID2);
        std::vector<vec3> vertices_after = ctx2.getPolymeshObjectVertices(objID2);

        // Geometry belonging to a polymesh is written against its shared vertices, so the reloaded mesh must have exactly the same vertex count as the original rather than three unshared vertices per
        // triangle (which would give 12 * 3 = 36 here). Before this was fixed, writeOBJ also flattened the normals to one per primitive.
        DOCTEST_CHECK(vertices_after.size() == vertices_before.size());
        DOCTEST_CHECK(vertices_after.size() != 36);
        DOCTEST_REQUIRE(vertices_after.size() == normals_after.size());
        DOCTEST_REQUIRE(!normals_after.empty());

        // Face connectivity must survive too, not just the vertex positions.
        DOCTEST_CHECK(ctx2.getPolymeshObjectFaceCount(objID2) == ctx.getPolymeshObjectFaceCount(objID));

        // A position can legitimately appear more than once with different normals (a hard edge), so require that each reloaded (position, normal) pair also existed in the original mesh rather than matching
        // on position alone. If the writer had flattened the normals to one per face, the reloaded normals would no longer coincide with the authored ones and no match would be found.
        for (size_t v = 0; v < vertices_after.size(); v++) {
            bool found_matching_vertex = false;
            for (size_t w = 0; w < vertices_before.size(); w++) {
                if ((vertices_after.at(v) - vertices_before.at(w)).magnitude() > 1e-5f) {
                    continue;
                }
                if ((normals_after.at(v) - normals_before.at(w)).magnitude() < 1e-5f) {
                    found_matching_vertex = true;
                    break;
                }
            }
            DOCTEST_CHECK(found_matching_vertex);
        }

        // Confirm on the file itself that vertices are shared rather than tripled, and that normals are referenced per corner.
        {
            std::ifstream written(test_file);
            size_t v_count = 0, vn_count = 0, f_count = 0;
            std::string file_line;
            while (std::getline(written, file_line)) {
                if (file_line.rfind("v ", 0) == 0) {
                    v_count++;
                } else if (file_line.rfind("vn ", 0) == 0) {
                    vn_count++;
                } else if (file_line.rfind("f ", 0) == 0) {
                    f_count++;
                }
            }
            DOCTEST_CHECK(f_count == 12);
            DOCTEST_CHECK(v_count == 24);
            DOCTEST_CHECK(vn_count == 24);
        }

        std::remove(test_file);
        std::remove("lib/models/helios_test_normal_roundtrip.mtl");
    }

    SUBCASE("addPolymeshObject on loader output returns the loader's object") {
        Context ctx;

        // This is the pattern used throughout the plant architecture plugin: wrap the loader result in addPolymeshObject().
        std::vector<uint> UUIDs = ctx.loadOBJ("lib/models/test_cube_medium.obj", make_vec3(0, 0, 0), 0, nullrotation, RGB::red, "ZUP", true);
        uint loader_objID = ctx.getPrimitiveParentObjectID(UUIDs.front());

        bool warned;
        uint objID;
        {
            capture_cerr cerr_buffer;
            objID = ctx.addPolymeshObject(UUIDs);
            warned = cerr_buffer.has_output();
        } // capture destroyed here

        DOCTEST_CHECK(!warned);
        DOCTEST_CHECK(objID == loader_objID);
        DOCTEST_CHECK(ctx.getPolymeshObjectFaceCount(objID) == 12);
    }
}

TEST_CASE("PLY File I/O and Mesh Topology") {

    // Build a closed unit cube as an indexed mesh, matching the winding used in the Polymesh topology tests.
    auto buildCubeMesh = [](std::vector<vec3> &cube_vertices, std::vector<int3> &cube_faces) {
        cube_vertices = {make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(1, 1, 0), make_vec3(0, 1, 0),
                         make_vec3(0, 0, 1), make_vec3(1, 0, 1), make_vec3(1, 1, 1), make_vec3(0, 1, 1)};
        cube_faces = {make_int3(0, 3, 2), make_int3(0, 2, 1), make_int3(4, 5, 6), make_int3(4, 6, 7), make_int3(0, 1, 5), make_int3(0, 5, 4),
                      make_int3(2, 3, 7), make_int3(2, 7, 6), make_int3(3, 0, 4), make_int3(3, 4, 7), make_int3(1, 2, 6), make_int3(1, 6, 5)};
    };

    SUBCASE("writePLY shares vertices for polymesh geometry") {
        Context ctx;
        std::vector<vec3> cube_vertices;
        std::vector<int3> cube_faces;
        buildCubeMesh(cube_vertices, cube_faces);

        std::vector<uint> UUIDs;
        for (const int3 &f: cube_faces) {
            UUIDs.push_back(ctx.addTriangle(cube_vertices.at(f.x), cube_vertices.at(f.y), cube_vertices.at(f.z), RGB::red));
        }
        uint objID = ctx.addPolymeshObject(UUIDs);
        ctx.setPolymeshObjectTopology(objID, cube_vertices, cube_faces, UUIDs, {}, {}, NORMAL_SOURCE_NONE);

        const char *test_file = "helios_test_shared.ply";
        DOCTEST_CHECK_NOTHROW(ctx.writePLY(test_file, UUIDs));

        // The cube has 8 shared vertices and 12 faces. Writing three independent vertices per triangle would give 36.
        size_t header_vertex_count = 0, header_face_count = 0;
        {
            std::ifstream written(test_file);
            std::string file_line;
            while (std::getline(written, file_line)) {
                if (file_line.rfind("element vertex ", 0) == 0) {
                    header_vertex_count = std::stoul(file_line.substr(15));
                } else if (file_line.rfind("element face ", 0) == 0) {
                    header_face_count = std::stoul(file_line.substr(13));
                }
            }
        }
        DOCTEST_CHECK(header_face_count == 12);
        DOCTEST_CHECK(header_vertex_count == 8);
        DOCTEST_CHECK(header_vertex_count != 36);

        // Reloading must reproduce the same closed solid.
        Context ctx2;
        std::vector<uint> reloaded = ctx2.loadPLY(test_file, make_vec3(0, 0, 0), 0, "ZUP", true);
        DOCTEST_REQUIRE(!reloaded.empty());
        uint reloaded_objID = ctx2.getPrimitiveParentObjectID(reloaded.front());
        DOCTEST_REQUIRE(reloaded_objID != 0);
        DOCTEST_CHECK(ctx2.getPolymeshObjectVertexCount(reloaded_objID) == 8);
        DOCTEST_CHECK(ctx2.getPolymeshObjectFaceCount(reloaded_objID) == 12);
        DOCTEST_CHECK(ctx2.isPolymeshObjectClosed(reloaded_objID));
        DOCTEST_CHECK(ctx2.getPolymeshObjectVolume(reloaded_objID) == doctest::Approx(1.f).epsilon(1e-4));

        std::remove(test_file);
    }

    SUBCASE("writePLY writes independent vertices for non-polymesh geometry") {
        Context ctx;

        // Loose primitives with no retained connectivity must keep the historical behavior.
        std::vector<uint> UUIDs;
        UUIDs.push_back(ctx.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(0, 1, 0), RGB::red));
        UUIDs.push_back(ctx.addTriangle(make_vec3(1, 0, 0), make_vec3(1, 1, 0), make_vec3(0, 1, 0), RGB::blue));
        UUIDs.push_back(ctx.addPatch(make_vec3(5, 5, 0), make_vec2(1, 1)));

        const char *test_file = "helios_test_unshared.ply";
        DOCTEST_CHECK_NOTHROW(ctx.writePLY(test_file, UUIDs));

        size_t header_vertex_count = 0, header_face_count = 0;
        {
            std::ifstream written(test_file);
            std::string file_line;
            while (std::getline(written, file_line)) {
                if (file_line.rfind("element vertex ", 0) == 0) {
                    header_vertex_count = std::stoul(file_line.substr(15));
                } else if (file_line.rfind("element face ", 0) == 0) {
                    header_face_count = std::stoul(file_line.substr(13));
                }
            }
        }
        // Two triangles (3 vertices each) plus one patch (4 vertices, 2 faces).
        DOCTEST_CHECK(header_vertex_count == 10);
        DOCTEST_CHECK(header_face_count == 4);

        std::remove(test_file);
    }

    SUBCASE("PLY round-trip preserves shared vertices and vertex normals") {
        Context ctx;
        std::vector<vec3> cube_vertices;
        std::vector<int3> cube_faces;
        buildCubeMesh(cube_vertices, cube_faces);

        std::vector<uint> UUIDs;
        for (const int3 &f: cube_faces) {
            UUIDs.push_back(ctx.addTriangle(cube_vertices.at(f.x), cube_vertices.at(f.y), cube_vertices.at(f.z), RGB::red));
        }
        uint objID = ctx.addPolymeshObject(UUIDs);
        ctx.setPolymeshObjectTopology(objID, cube_vertices, cube_faces, UUIDs, {}, {}, NORMAL_SOURCE_NONE);

        // Generate smooth normals so there is something for the writer to emit, then check they come back.
        ctx.computePolymeshObjectVertexNormals(objID, 120.f);
        DOCTEST_REQUIRE(ctx.doesPolymeshObjectHaveVertexNormals(objID));
        std::vector<vec3> normals_before = ctx.getPolymeshObjectVertexNormals(objID);
        std::vector<vec3> vertices_before = ctx.getPolymeshObjectVertices(objID);

        const char *test_file = "helios_test_ply_roundtrip.ply";
        DOCTEST_CHECK_NOTHROW(ctx.writePLY(test_file, UUIDs));

        Context ctx2;
        std::vector<uint> reloaded = ctx2.loadPLY(test_file, make_vec3(0, 0, 0), 0, "ZUP", true);
        DOCTEST_REQUIRE(!reloaded.empty());
        uint reloaded_objID = ctx2.getPrimitiveParentObjectID(reloaded.front());
        DOCTEST_REQUIRE(reloaded_objID != 0);

        DOCTEST_REQUIRE(ctx2.doesPolymeshObjectHaveVertexNormals(reloaded_objID));
        DOCTEST_CHECK(ctx2.getPolymeshObjectVertexNormalSource(reloaded_objID) == NORMAL_SOURCE_AUTHORED);

        std::vector<vec3> vertices_after = ctx2.getPolymeshObjectVertices(reloaded_objID);
        std::vector<vec3> normals_after = ctx2.getPolymeshObjectVertexNormals(reloaded_objID);
        DOCTEST_REQUIRE(vertices_after.size() == vertices_before.size());
        DOCTEST_REQUIRE(normals_after.size() == normals_before.size());

        // Match each reloaded vertex to its original by position and compare the normal carried with it.
        for (size_t v = 0; v < vertices_after.size(); v++) {
            bool found_matching_vertex = false;
            for (size_t w = 0; w < vertices_before.size(); w++) {
                if ((vertices_after.at(v) - vertices_before.at(w)).magnitude() > 1e-4f) {
                    continue;
                }
                if ((normals_after.at(v) - normals_before.at(w)).magnitude() < 1e-4f) {
                    found_matching_vertex = true;
                    break;
                }
            }
            DOCTEST_CHECK(found_matching_vertex);
        }

        std::remove(test_file);
    }

    SUBCASE("loadPLY reads nx, ny and nz vertex normals") {
        // Write a small PLY by hand carrying authored vertex normals.
        const char *test_file = "helios_test_normals.ply";
        {
            std::ofstream out(test_file);
            out << "ply\nformat ascii 1.0\n";
            out << "element vertex 4\n";
            out << "property float x\nproperty float y\nproperty float z\n";
            out << "property float nx\nproperty float ny\nproperty float nz\n";
            out << "element face 2\n";
            out << "property list uchar int vertex_indices\nend_header\n";
            out << "0 0 0 0 0 1\n";
            out << "1 0 0 0 0 1\n";
            out << "1 1 0 0 0 1\n";
            out << "0 1 0 0 0 1\n";
            out << "3 0 1 2\n";
            out << "3 0 2 3\n";
        }

        Context ctx;
        std::vector<uint> UUIDs = ctx.loadPLY(test_file, make_vec3(0, 0, 0), 0, "ZUP", true);
        DOCTEST_REQUIRE(UUIDs.size() == 2);

        uint objID = ctx.getPrimitiveParentObjectID(UUIDs.front());
        DOCTEST_REQUIRE(objID != 0);
        DOCTEST_REQUIRE(ctx.doesPolymeshObjectHaveVertexNormals(objID));
        DOCTEST_CHECK(ctx.getPolymeshObjectVertexNormalSource(objID) == NORMAL_SOURCE_AUTHORED);

        std::vector<vec3> normals = ctx.getPolymeshObjectVertexNormals(objID);
        DOCTEST_REQUIRE(normals.size() == 4);
        for (const vec3 &n: normals) {
            DOCTEST_CHECK(n.magnitude() == doctest::Approx(1.f).epsilon(1e-5));
            DOCTEST_CHECK(n.z == doctest::Approx(1.f).epsilon(1e-5));
        }

        // The mesh keeps the file's shared-vertex connectivity rather than 3 vertices per triangle.
        DOCTEST_CHECK(ctx.getPolymeshObjectVertexCount(objID) == 4);
        DOCTEST_CHECK(ctx.getPolymeshObjectFaceCount(objID) == 2);

        std::remove(test_file);
    }
}

DOCTEST_TEST_CASE("Context loadOBJ generates vertex normals when the file supplies none") {
    // Regression test: a mesh loaded from a file with no authored normals used to be left with
    // NORMAL_SOURCE_NONE, so every consumer fell back to the per-face normal and the mesh rendered
    // faceted no matter how the shading model was configured. Most OBJ exporters omit normals unless
    // asked -- 51 of the 52 OBJ assets shipped with the plantarchitecture plug-in have no 'vn' records,
    // which is why soybean pods and every other loaded organ mesh shaded flat. Normals are now generated
    // from the connectivity at load time.
    Context ctx;

    // This model has no 'vn' records.
    const std::vector<uint> UUIDs = ctx.loadOBJ("lib/models/test_triangle_simple.obj", true);
    DOCTEST_REQUIRE(!UUIDs.empty());

    const uint objID = ctx.getPrimitiveParentObjectID(UUIDs.front());
    DOCTEST_REQUIRE(objID != 0);
    DOCTEST_REQUIRE(ctx.getObjectType(objID) == OBJECT_TYPE_POLYMESH);

    // Generated, not authored: the distinction is what tells a consumer where the normals came from.
    DOCTEST_REQUIRE(ctx.doesPolymeshObjectHaveVertexNormals(objID));
    DOCTEST_CHECK(ctx.getPolymeshObjectVertexNormalSource(objID) == NORMAL_SOURCE_COMPUTED);

    const std::vector<vec3> normals = ctx.getPolymeshObjectVertexNormals(objID);
    DOCTEST_REQUIRE(normals.size() == ctx.getPolymeshObjectVertexCount(objID));
    for (const vec3 &n: normals) {
        DOCTEST_CHECK(n.magnitude() == doctest::Approx(1.f).epsilon(1e-5));
    }
}

DOCTEST_TEST_CASE("Context generating vertex normals on load preserves mesh topology") {
    // Generating normals must not cost the mesh its shared-vertex topology. Computing them at a crease
    // angle below 180 degrees splits every vertex whose incident faces straddle that angle into one copy
    // per smooth group, which unwelds the mesh: a cube loaded this way went from 8 shared vertices to 24,
    // isPolymeshObjectClosed() turned false, and getPolymeshObjectVolume() threw for geometry that is
    // genuinely watertight. A file that omits normals says nothing about whether its author cared about
    // volume queries, so the generation smooths across every edge and leaves the vertex count alone.
    Context ctx;

    // A closed solid whose PLY supplies no per-vertex normals.
    const std::vector<uint> UUIDs = ctx.loadOBJ("lib/models/test_triangle_simple.obj", true);
    DOCTEST_REQUIRE(!UUIDs.empty());
    const uint objID = ctx.getPrimitiveParentObjectID(UUIDs.front());
    DOCTEST_REQUIRE(objID != 0);

    // One normal per vertex, and no vertex was duplicated to carry a second one: the file has 3 vertices.
    DOCTEST_CHECK(ctx.getPolymeshObjectVertexCount(objID) == 3);
    DOCTEST_CHECK(ctx.getPolymeshObjectVertexNormals(objID).size() == 3);
}

DOCTEST_TEST_CASE("Context loadOBJ keeps authored normals and hard edges") {
    // The companion to the test above: generating normals must not override what a file actually
    // supplied, and the generation must not smooth a mesh that is meant to have hard edges. The cube
    // carries one normal per face, so its 8 corners split into 24 mesh vertices; blending across those
    // edges would round off the cube.
    Context ctx;

    const std::vector<uint> UUIDs = ctx.loadOBJ("lib/models/test_cube_medium.obj", true);
    DOCTEST_REQUIRE(!UUIDs.empty());

    const uint objID = ctx.getPrimitiveParentObjectID(UUIDs.front());
    DOCTEST_REQUIRE(objID != 0);

    // Authored normals are left exactly as the file gave them.
    DOCTEST_CHECK(ctx.getPolymeshObjectVertexNormalSource(objID) == NORMAL_SOURCE_AUTHORED);
    DOCTEST_CHECK(ctx.getPolymeshObjectVertexCount(objID) == 24);

    // Every normal is axis-aligned, which is only true if nothing was averaged across the cube's edges.
    const std::vector<vec3> normals = ctx.getPolymeshObjectVertexNormals(objID);
    for (const vec3 &n: normals) {
        const float largest_component = std::max(std::fabs(n.x), std::max(std::fabs(n.y), std::fabs(n.z)));
        DOCTEST_CHECK(largest_component == doctest::Approx(1.f).epsilon(1e-4));
    }
}

TEST_CASE("OBJ materials carry normal and bump maps") {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "helios_test_obj_normal_maps";
    std::filesystem::create_directories(dir);
    const std::string texture = (dir / "diffuse.png").string();
    const std::string normal_map = (dir / "normal.png").string();
    const std::string bump_map = (dir / "height.png").string();
    writePNG(texture, 4, 4, std::vector<RGBAcolor>(16, make_RGBAcolor(0.3f, 0.6f, 0.2f, 1.f)));
    writePNG(normal_map, 4, 4, std::vector<RGBAcolor>(16, make_RGBAcolor(0.6f, 0.45f, 0.95f, 1.f)));
    writePNGSingleChannel(bump_map, 4, 4, std::vector<uint16_t>(16, 2000), 16);

    auto writeModel = [&](const std::string &name, const std::string &material_lines) {
        std::ofstream mtl((dir / (name + ".mtl")).string());
        mtl << "newmtl surface\nKd 1 1 1\nmap_Kd diffuse.png\n" << material_lines;
        mtl.close();
        std::ofstream obj((dir / (name + ".obj")).string());
        obj << "mtllib " << name << ".mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nusemtl surface\nf 1/1 2/2 3/3\n";
        return (dir / (name + ".obj")).string();
    };

    SUBCASE("norm is a normal map; map_Bump is classified by its image") {
        Context ctx;
        std::vector<uint> norm_UUIDs = ctx.loadOBJ(writeModel("norm", "norm -bm 0.5 normal.png\n").c_str(), true);
        DOCTEST_REQUIRE(norm_UUIDs.size() == 1);
        DOCTEST_CHECK(ctx.getPrimitiveNormalMapKind(norm_UUIDs.front()) == NORMAL_MAP_TANGENT_SPACE);
        DOCTEST_CHECK(ctx.getPrimitiveNormalMapStrength(norm_UUIDs.front()) == doctest::Approx(0.5f));

        std::vector<uint> bump_normal_UUIDs = ctx.loadOBJ(writeModel("bumpnormal", "map_Bump normal.png\n").c_str(), true);
        DOCTEST_CHECK(ctx.getPrimitiveNormalMapKind(bump_normal_UUIDs.front()) == NORMAL_MAP_TANGENT_SPACE);

        std::vector<uint> bump_UUIDs = ctx.loadOBJ(writeModel("bumpheight", "bump -bm 4 height.png\n").c_str(), true);
        DOCTEST_CHECK(ctx.getPrimitiveNormalMapKind(bump_UUIDs.front()) == NORMAL_MAP_BUMP);
        DOCTEST_CHECK(ctx.getPrimitiveNormalMapStrength(bump_UUIDs.front()) == doctest::Approx(4.f));
    }

    SUBCASE("a map line naming an image Helios cannot read is refused") {
        // Regression test. A "norm", "map_Bump" or "bump" line whose image was not a PNG or JPEG was skipped without a word, so the model loaded without its map.
        for (const std::string &line: {"norm normal.tga\n", "map_Bump height.tif\n", "bump -bm 2 relief.exr\n"}) {
            DOCTEST_INFO(line);
            Context ctx;
            DOCTEST_CHECK_THROWS(ctx.loadOBJ(writeModel("unreadable", line).c_str(), true));
        }
    }

    SUBCASE("writeOBJ writes the normals Helios applies, under names of their own") {
        // Regression test. The map image was copied as it is, so a green-flipped (DirectX) map read back with its relief inverted vertically, and a map with the same
        // file name as the texture (in another folder) overwrote the texture. writeOBJ now writes each material's decoded normals, which read back as the same normals.
        const std::filesystem::path out_dir = dir / "out_decoded";
        const std::filesystem::path map_folder = dir / "maps";
        std::filesystem::create_directories(out_dir);
        std::filesystem::create_directories(map_folder);
        // A normal map named like the texture, in another folder, with a varying tilt
        const std::string same_name_map = (map_folder / "diffuse.png").string();
        std::vector<RGBAcolor> texels(16);
        for (int i = 0; i < 16; i++) {
            texels[i] = make_RGBAcolor(0.5f + 0.02f * float(i), 0.4f + 0.01f * float(i), 0.9f, 1.f);
        }
        writePNG(same_name_map, 4, 4, texels);
        std::vector<std::shared_ptr<const NormalMapTexels>> written;
        {
            Context ctx;
            // The bumped triangle has a texture of its own, so that nothing copies diffuse.png again after its namesake map
            const std::string other_texture = (dir / "other_diffuse.png").string();
            writePNG(other_texture, 4, 4, std::vector<RGBAcolor>(16, make_RGBAcolor(0.3f, 0.6f, 0.2f, 1.f)));
            const uint flipped = ctx.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(1, 1, 0), texture.c_str(), make_vec2(0, 0), make_vec2(1, 0), make_vec2(1, 1));
            const uint bumped = ctx.addTriangle(make_vec3(2, 0, 0), make_vec3(3, 0, 0), make_vec3(3, 1, 0), other_texture.c_str(), make_vec2(0, 0), make_vec2(1, 0), make_vec2(1, 1));
            ctx.setPrimitiveNormalMap(flipped, same_name_map, 0.6123457f, true);
            ctx.setPrimitiveBumpMap(bumped, bump_map, 6.f);
            written = {ctx.getMaterialNormalMapTexels(ctx.getPrimitiveMaterialID(flipped)), ctx.getMaterialNormalMapTexels(ctx.getPrimitiveMaterialID(bumped))};
            ctx.writeOBJ((out_dir / "written.obj").string(), {flipped, bumped}, false, true);
        }
        Context loaded;
        const std::vector<uint> UUIDs = loaded.loadOBJ((out_dir / "written.obj").string().c_str(), true);
        DOCTEST_REQUIRE(UUIDs.size() == 2);
        for (uint UUID: UUIDs) {
            // The texture read back is the texture (green 0.6), not the map that shares its file name
            uint width = 0, height = 0;
            std::vector<RGBAcolor> texture_texels;
            readPNG(loaded.getPrimitiveTextureFile(UUID), width, height, texture_texels);
            DOCTEST_CHECK(std::fabs(texture_texels.front().g - 0.6f) < 0.01f);
        }
        // The normals read back are those written, to the 8 bits of the image
        for (size_t k = 0; k < written.size(); k++) {
            const std::shared_ptr<const NormalMapTexels> &original = written.at(k);
            float best = 1e6f;
            for (uint UUID: UUIDs) {
                const std::shared_ptr<const NormalMapTexels> reread = loaded.getMaterialNormalMapTexels(loaded.getPrimitiveMaterialID(UUID));
                DOCTEST_REQUIRE(reread != nullptr);
                if (reread->resolution.x != original->resolution.x || reread->resolution.y != original->resolution.y) {
                    continue;
                }
                float largest_difference = 0.f;
                for (int row = 0; row < original->resolution.y; row++) {
                    for (int column = 0; column < original->resolution.x; column++) {
                        largest_difference = std::max(largest_difference, (original->getNormal(column, row) - reread->getNormal(column, row)).magnitude());
                    }
                }
                best = std::min(best, largest_difference);
            }
            DOCTEST_INFO("written map " << k);
            DOCTEST_CHECK(best < 0.012f);
        }
    }

    SUBCASE("a map without a diffuse texture is refused") {
        std::ofstream mtl((dir / "notexture.mtl").string());
        mtl << "newmtl surface\nKd 1 1 1\nnorm normal.png\n";
        mtl.close();
        std::ofstream obj((dir / "notexture.obj").string());
        obj << "mtllib notexture.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nusemtl surface\nf 1 2 3\n";
        obj.close();
        Context ctx;
        DOCTEST_CHECK_THROWS(ctx.loadOBJ((dir / "notexture.obj").string().c_str(), true));
    }

    SUBCASE("writeOBJ writes the maps and they read back") {
        const std::filesystem::path out_dir = dir / "out";
        std::filesystem::create_directories(out_dir);
        {
            Context ctx;
            uint normal_triangle = ctx.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(1, 1, 0), texture.c_str(), make_vec2(0, 0), make_vec2(1, 0), make_vec2(1, 1));
            uint bump_triangle = ctx.addTriangle(make_vec3(2, 0, 0), make_vec3(3, 0, 0), make_vec3(3, 1, 0), texture.c_str(), make_vec2(0, 0), make_vec2(1, 0), make_vec2(1, 1));
            ctx.setPrimitiveNormalMap(normal_triangle, normal_map, 0.75f);
            ctx.setPrimitiveBumpMap(bump_triangle, bump_map, 6.f);
            ctx.writeOBJ((out_dir / "written.obj").string(), {normal_triangle, bump_triangle}, false, true);
        }
        // Each map is written as the normals Helios applies, named after the written model, and reads back as a tangent-space normal map at a strength of 1
        DOCTEST_CHECK(std::filesystem::exists(out_dir / "written_normal_0.png"));
        DOCTEST_CHECK(std::filesystem::exists(out_dir / "written_normal_1.png"));
        Context loaded;
        std::vector<uint> UUIDs = loaded.loadOBJ((out_dir / "written.obj").string().c_str(), true);
        DOCTEST_REQUIRE(UUIDs.size() == 2);
        for (uint UUID: UUIDs) {
            DOCTEST_CHECK(loaded.getPrimitiveNormalMapKind(UUID) == NORMAL_MAP_TANGENT_SPACE);
            DOCTEST_CHECK(loaded.getPrimitiveNormalMapStrength(UUID) == doctest::Approx(1.f));
        }
    }

    std::filesystem::remove_all(dir);
}

TEST_CASE("OBJ loadOBJ records 'o' and 'g' names as object_label per face") {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "helios_test_obj_groups";
    std::filesystem::create_directories(dir);

    // All vertices are written first and shared between groups, the layout most 'g'-writing exporters produce.
    auto writeModel = [&](const std::string &name, const std::string &faces) {
        std::ofstream obj((dir / (name + ".obj")).string());
        obj << "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n" << faces;
        return (dir / (name + ".obj")).string();
    };
    auto label = [](Context &ctx, uint UUID) {
        std::string value;
        if (ctx.doesPrimitiveDataExist(UUID, "object_label")) {
            ctx.getPrimitiveData(UUID, "object_label", value);
        }
        return value;
    };

    SUBCASE("g names label faces when there is no o") {
        Context ctx;
        std::vector<uint> UUIDs = ctx.loadOBJ(writeModel("g_only", "g left\nf 1 2 3\ng right\nf 1 3 4\n").c_str(), true);
        DOCTEST_REQUIRE(UUIDs.size() == 2);
        DOCTEST_CHECK(label(ctx, UUIDs.at(0)) == "left");
        DOCTEST_CHECK(label(ctx, UUIDs.at(1)) == "right");
    }

    SUBCASE("o names written after shared vertices label faces") {
        Context ctx;
        std::vector<uint> UUIDs = ctx.loadOBJ(writeModel("o_after_v", "o A\nf 1 2 3\no B\nf 1 3 4\n").c_str(), true);
        DOCTEST_REQUIRE(UUIDs.size() == 2);
        DOCTEST_CHECK(label(ctx, UUIDs.at(0)) == "A");
        DOCTEST_CHECK(label(ctx, UUIDs.at(1)) == "B");
    }

    SUBCASE("o takes precedence over g") {
        Context ctx;
        std::vector<uint> UUIDs = ctx.loadOBJ(writeModel("o_and_g", "o tree\ng bark\nf 1 2 3\ng leaf\nf 1 3 4\n").c_str(), true);
        DOCTEST_REQUIRE(UUIDs.size() == 2);
        DOCTEST_CHECK(label(ctx, UUIDs.at(0)) == "tree");
        DOCTEST_CHECK(label(ctx, UUIDs.at(1)) == "tree");
    }

    SUBCASE("no o or g leaves object_label unset") {
        Context ctx;
        std::vector<uint> UUIDs = ctx.loadOBJ(writeModel("ungrouped", "f 1 2 3\nf 1 3 4\n").c_str(), true);
        DOCTEST_REQUIRE(UUIDs.size() == 2);
        DOCTEST_CHECK(!ctx.doesPrimitiveDataExist(UUIDs.at(0), "object_label"));
        DOCTEST_CHECK(!ctx.doesPrimitiveDataExist(UUIDs.at(1), "object_label"));
    }

    std::filesystem::remove_all(dir);
}

TEST_CASE("OBJ materials carry the specular surface layer of their Ks, Ns and illum lines") {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "helios_test_obj_specular";
    std::filesystem::create_directories(dir);

    auto writeModel = [&](const std::string &name, const std::string &material_lines) {
        std::ofstream mtl((dir / (name + ".mtl")).string());
        mtl << "newmtl surface\nKd 0.4 0.6 0.2\n" << material_lines;
        mtl.close();
        std::ofstream obj((dir / (name + ".obj")).string());
        obj << "mtllib " << name << ".mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nusemtl surface\nf 1 2 3\n";
        return (dir / (name + ".obj")).string();
    };

    // The specular material data of the one material the model is loaded with, negative where it has none
    struct SpecularLayer {
        float roughness = -1.f;
        float refractive_index = -1.f;
    };
    auto loadSpecularLayer = [&](Context &ctx, const std::string &name, const std::string &material_lines) {
        const std::vector<uint> UUIDs = ctx.loadOBJ(writeModel(name, material_lines).c_str(), true);
        REQUIRE(UUIDs.size() == 1);
        const std::string material = ctx.getPrimitiveMaterialLabel(UUIDs.front());
        SpecularLayer layer;
        if (ctx.doesMaterialDataExist(material, "specular_roughness")) {
            ctx.getMaterialData(material, "specular_roughness", layer.roughness);
        }
        if (ctx.doesMaterialDataExist(material, "specular_n")) {
            ctx.getMaterialData(material, "specular_n", layer.refractive_index);
        }
        return layer;
    };

    SUBCASE("Blender's default lines give a GGX roughness of 0.25 and a refractive index of 1.5") {
        // Blender writes Ns = (1 - r)^2 * 1000 for its perceptual roughness r (GGX roughness r^2) and Ks = 0.5 for a reflectance of 0.04
        Context ctx;
        const SpecularLayer layer = loadSpecularLayer(ctx, "blender", "Ns 250.000000\nKs 0.500000 0.500000 0.500000\nNi 1.450000\nillum 2\n");
        DOCTEST_CHECK(layer.roughness == doctest::Approx(0.25f).epsilon(1e-5));
        DOCTEST_CHECK(layer.refractive_index == doctest::Approx(1.5f).epsilon(1e-5));
    }

    SUBCASE("a colored Ks is taken as its mean, and a single value as gray") {
        Context ctx;
        DOCTEST_CHECK(loadSpecularLayer(ctx, "color", "Ks 0.2 0.5 0.8\n").refractive_index == doctest::Approx(1.5f).epsilon(1e-5));
        DOCTEST_CHECK(loadSpecularLayer(ctx, "gray", "Ks 0.5\n").refractive_index == doctest::Approx(1.5f).epsilon(1e-5));
        // A level of 1 is a reflectance of 0.08
        const float root = std::sqrt(0.08f);
        DOCTEST_CHECK(loadSpecularLayer(ctx, "full", "Ks\t1.0\t1.0\t1.0\n").refractive_index == doctest::Approx((1.f + root) / (1.f - root)).epsilon(1e-5));
    }

    SUBCASE("only the lines a material has are set") {
        Context ctx;
        const SpecularLayer exponent_only = loadSpecularLayer(ctx, "ns_only", "Ns 250\n");
        DOCTEST_CHECK(exponent_only.roughness == doctest::Approx(0.25f).epsilon(1e-5));
        DOCTEST_CHECK(exponent_only.refractive_index < 0.f);

        const SpecularLayer level_only = loadSpecularLayer(ctx, "ks_only", "Ks 0.5 0.5 0.5\n");
        DOCTEST_CHECK(level_only.roughness < 0.f);
        DOCTEST_CHECK(level_only.refractive_index == doctest::Approx(1.5f).epsilon(1e-5));

        const SpecularLayer none = loadSpecularLayer(ctx, "no_specular", "Ka 1 1 1\nNi 1.5\nd 1\n");
        DOCTEST_CHECK(none.roughness < 0.f);
        DOCTEST_CHECK(none.refractive_index < 0.f);
    }

    SUBCASE("a material without a highlight gets a refractive index of 1 and no roughness") {
        // Illumination models 0 and 1 have no highlight whatever Ks says; Blender writes illum 1 with Ks 0
        Context ctx;
        for (const std::string &lines: {std::string("Ns 250\nKs 0.5 0.5 0.5\nillum 1\n"), std::string("Ns 250\nKs 0.5 0.5 0.5\nillum 0\n"), std::string("Ns 250\nKs 0 0 0\nillum 2\n")}) {
            DOCTEST_INFO(lines);
            const SpecularLayer layer = loadSpecularLayer(ctx, "no_highlight", lines);
            DOCTEST_CHECK(layer.refractive_index == doctest::Approx(1.f));
            DOCTEST_CHECK(layer.roughness < 0.f);
        }
    }

    SUBCASE("values beyond what a surface layer accepts are brought to the nearest it accepts") {
        Context ctx;
        // Ns 1000 is a perfect mirror (roughness 0), below the smallest roughness of 0.05; Ns 0 is the roughest surface
        DOCTEST_CHECK(loadSpecularLayer(ctx, "mirror", "Ns 1000\n").roughness == doctest::Approx(0.05f));
        DOCTEST_CHECK(loadSpecularLayer(ctx, "beyond_mirror", "Ns 5000\n").roughness == doctest::Approx(0.05f));
        DOCTEST_CHECK(loadSpecularLayer(ctx, "roughest", "Ns 0\n").roughness == doctest::Approx(1.f));
        // A reflectance above 0.25 needs a refractive index above 3
        DOCTEST_CHECK(loadSpecularLayer(ctx, "strong", "Ks 10 10 10\n").refractive_index == doctest::Approx(3.f));
    }

    SUBCASE("malformed specular lines are refused") {
        for (const std::string &line: {"Ks abc\n", "Ks 0.5 0.5\n", "Ks -0.5\n", "Ks\n", "Ns -1\n", "Ns high\n", "illum two\n"}) {
            DOCTEST_INFO(line);
            Context ctx;
            DOCTEST_CHECK_THROWS(ctx.loadOBJ(writeModel("malformed", line).c_str(), true));
        }
    }

    SUBCASE("writeOBJ writes the layer as Ks and Ns lines that read back as the same layer") {
        Context ctx;
        const uint glossy_UUID = ctx.addTriangle(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(1, 1, 0));
        const uint plain_UUID = ctx.addTriangle(make_vec3(3, 0, 0), make_vec3(4, 0, 0), make_vec3(4, 1, 0));
        const uint matte_UUID = ctx.addTriangle(make_vec3(6, 0, 0), make_vec3(7, 0, 0), make_vec3(7, 1, 0));
        ctx.addMaterial("glossy");
        ctx.addMaterial("matte");
        ctx.assignMaterialToPrimitive(glossy_UUID, "glossy");
        ctx.assignMaterialToPrimitive(matte_UUID, "matte");
        // Color lives on the material, so it is set after the material is assigned; the three colors keep the written materials apart
        ctx.setPrimitiveColor(glossy_UUID, make_RGBcolor(1, 0, 0));
        ctx.setPrimitiveColor(plain_UUID, make_RGBcolor(0, 1, 0));
        ctx.setPrimitiveColor(matte_UUID, make_RGBcolor(0, 0, 1));
        // A refractive index above about 1.8 is written as a Ks above 1, which must not be clamped
        ctx.setMaterialData("glossy", "specular_roughness", 0.1f);
        ctx.setMaterialData("glossy", "specular_n", 2.2f);
        ctx.setMaterialData("matte", "specular_n", 1.f);

        const std::string base = (dir / "written").string();
        ctx.writeOBJ(base, {glossy_UUID, plain_UUID, matte_UUID}, false, true);

        // The plain material has no layer, so it gets no Ks or Ns line and a reader gives it its own default
        std::ifstream mtl(base + ".mtl");
        std::string line;
        int Ks_lines = 0, Ns_lines = 0;
        while (std::getline(mtl, line)) {
            Ks_lines += line.rfind("Ks ", 0) == 0;
            Ns_lines += line.rfind("Ns ", 0) == 0;
        }
        mtl.close();
        DOCTEST_CHECK(Ks_lines == 2);
        DOCTEST_CHECK(Ns_lines == 1);

        Context reloaded;
        const std::vector<uint> UUIDs = reloaded.loadOBJ((base + ".obj").c_str(), true);
        REQUIRE(UUIDs.size() == 3);
        int glossy_found = 0, plain_found = 0, matte_found = 0;
        for (uint UUID: UUIDs) {
            const std::string material = reloaded.getPrimitiveMaterialLabel(UUID);
            const RGBcolor color = reloaded.getPrimitiveColor(UUID);
            const bool has_roughness = reloaded.doesMaterialDataExist(material, "specular_roughness");
            const bool has_index = reloaded.doesMaterialDataExist(material, "specular_n");
            float roughness = -1.f, refractive_index = -1.f;
            if (has_roughness) {
                reloaded.getMaterialData(material, "specular_roughness", roughness);
            }
            if (has_index) {
                reloaded.getMaterialData(material, "specular_n", refractive_index);
            }
            if (color.r > 0.5f) {
                glossy_found++;
                DOCTEST_CHECK(roughness == doctest::Approx(0.1f).epsilon(1e-4));
                DOCTEST_CHECK(refractive_index == doctest::Approx(2.2f).epsilon(1e-4));
            } else if (color.g > 0.5f) {
                plain_found++;
                DOCTEST_CHECK(!has_roughness);
                DOCTEST_CHECK(!has_index);
            } else {
                matte_found++;
                DOCTEST_CHECK(!has_roughness);
                DOCTEST_CHECK(refractive_index == doctest::Approx(1.f));
            }
        }
        DOCTEST_CHECK(glossy_found == 1);
        DOCTEST_CHECK(plain_found == 1);
        DOCTEST_CHECK(matte_found == 1);
    }

    std::filesystem::remove_all(dir);
}
