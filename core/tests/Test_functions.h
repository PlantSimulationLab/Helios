#pragma once
// =================================================================================
// Suite 2: Global Helper Functions (global.h)
//
// Tests for standalone utility functions, typically found in a global header,
// that provide common functionality like math, string parsing, and file handling.
// =================================================================================

// The EXIF/JPEG tests below decode byte buffers with uint16_t and uint32_t. Nothing in the
// include chain pulls in <cstdint> directly - the types arrive only transitively today, which
// every standard library happens to do and none is required to keep doing. core/src/exif_writer.cpp
// includes it explicitly for the same types; this matches that.
#include <cstdint>
TEST_CASE("Mathematical and Geometric Helpers") {
    SUBCASE("global.h utilities") {
        SUBCASE("deg2rad and rad2deg") {
            DOCTEST_CHECK(deg2rad(180.f) == doctest::Approx(PI_F));
            DOCTEST_CHECK(rad2deg(PI_F) == doctest::Approx(180.f));
        }

        SUBCASE("clamp") {
            DOCTEST_CHECK(clamp(5, 0, 10) == 5);
            DOCTEST_CHECK(clamp(-5, 0, 10) == 0);
            DOCTEST_CHECK(clamp(15, 0, 10) == 10);
            DOCTEST_CHECK(clamp(5.5f, 0.f, 10.f) == doctest::Approx(5.5f));
        }

        SUBCASE("Safe trigonometry") {
            DOCTEST_CHECK(acos_safe(1.000001f) == doctest::Approx(0.f));
            DOCTEST_CHECK(acos_safe(-1.000001f) == doctest::Approx(PI_F));
            DOCTEST_CHECK(asin_safe(1.000001f) == doctest::Approx(PI_F / 2.f));
            DOCTEST_CHECK(asin_safe(-1.000001f) == doctest::Approx(-PI_F / 2.f));
        }

        SUBCASE("Integer power") {
            DOCTEST_CHECK(powi(2, 10) == 1024);
            DOCTEST_CHECK(powi(3.f, 3) == doctest::Approx(27.f));
        }

        SUBCASE("calculateTriangleArea") {
            vec3 v0(0, 0, 0), v1(1, 0, 0), v2(0, 1, 0);
            DOCTEST_CHECK(calculateTriangleArea(v0, v1, v2) == doctest::Approx(0.5f));
        }

        SUBCASE("calculateTriangleArea with degenerate triangle") {
            vec3 v0(0, 0, 0), v1(1, 1, 1), v2(2, 2, 2); // Collinear points
            DOCTEST_CHECK(calculateTriangleArea(v0, v1, v2) == doctest::Approx(0.f));
        }

        SUBCASE("blend colors") {
            RGBcolor c1(1, 0, 0), c2(0, 1, 0);
            RGBcolor blended = blend(c1, c2, 0.5f);
            DOCTEST_CHECK(blended.r == doctest::Approx(0.5f));
            DOCTEST_CHECK(blended.g == doctest::Approx(0.5f));
            DOCTEST_CHECK(blended.b == doctest::Approx(0.f));

            RGBAcolor ca1(1, 0, 0, 0), ca2(0, 1, 0, 1);
            RGBAcolor blended_a = blend(ca1, ca2, 0.5f);
            DOCTEST_CHECK(blended_a.r == doctest::Approx(0.5f));
            DOCTEST_CHECK(blended_a.g == doctest::Approx(0.5f));
            DOCTEST_CHECK(blended_a.b == doctest::Approx(0.f));
            DOCTEST_CHECK(blended_a.a == doctest::Approx(0.5f));
        }
    }
    SUBCASE("global.h geometric functions") {
        SUBCASE("atan2_2pi") {
            DOCTEST_CHECK(atan2_2pi(0, 1) == doctest::Approx(0));
            DOCTEST_CHECK(atan2_2pi(1, 0) == doctest::Approx(PI_F / 2.0));
            DOCTEST_CHECK(atan2_2pi(0, -1) == doctest::Approx(PI_F));
            DOCTEST_CHECK(atan2_2pi(-1, 0) == doctest::Approx(3.0 * PI_F / 2.0));
            DOCTEST_CHECK(atan2_2pi(-1, -1) > PI_F);
        }

        SUBCASE("atan2_2pi edge cases") {
            float res = atan2_2pi(0.f, 0.f);
            DOCTEST_CHECK(res == doctest::Approx(0.f));
        }

        SUBCASE("rotatePoint") {
            vec3 p(1, 0, 0);
            vec3 rotated = rotatePoint(p, PI_F / 2.f, PI_F / 2.f); // elevation, azimuth
            DOCTEST_CHECK(rotated.x == doctest::Approx(0.f));
            DOCTEST_CHECK(rotated.y == doctest::Approx(0.f));
            DOCTEST_CHECK(rotated.z == doctest::Approx(-1.f));
        }

        SUBCASE("rotatePointAboutLine") {
            vec3 point(1, 0, 0);
            vec3 line_base(0, 0, 0);
            vec3 line_dir(0, 0, 1);
            vec3 rotated = rotatePointAboutLine(point, line_base, line_dir, PI_F / 2.f);
            DOCTEST_CHECK(rotated.x == doctest::Approx(0.f));
            DOCTEST_CHECK(rotated.y == doctest::Approx(1.f));
            DOCTEST_CHECK(rotated.z == doctest::Approx(0.f));
        }

        SUBCASE("lineIntersection") {
            vec2 p1(0, 0), q1(2, 2);
            vec2 p2(0, 2), q2(2, 0);
            DOCTEST_CHECK(lineIntersection(p1, q1, p2, q2));

            vec2 p3(0, 0), q3(1, 1);
            vec2 p4(2, 2), q4(3, 3);
            DOCTEST_CHECK(!lineIntersection(p3, q3, p4, q4));
        }
        SUBCASE("lineIntersection with collinear and overlapping segments") {
            // Collinear, non-overlapping
            vec2 p1(0, 0), q1(1, 1);
            vec2 p2(2, 2), q2(3, 3);
            DOCTEST_CHECK(!lineIntersection(p1, q1, p2, q2));

            // Collinear, overlapping
            vec2 p3(0, 0), q3(2, 2);
            vec2 p4(1, 1), q4(3, 3);
            DOCTEST_CHECK(lineIntersection(p3, q3, p4, q4));

            // Collinear, one contains another
            vec2 p5(0, 0), q5(3, 3);
            vec2 p6(1, 1), q6(2, 2);
            DOCTEST_CHECK(lineIntersection(p5, q5, p6, q6));

            // Collinear, share an endpoint
            vec2 p7(0, 0), q7(1, 1);
            vec2 p8(1, 1), q8(2, 2);
            DOCTEST_CHECK(lineIntersection(p7, q7, p8, q8));
        }
        SUBCASE("lineIntersection parallel") {
            vec2 p1(0, 0), q1(1, 0);
            vec2 p2(0, 1), q2(1, 1);
            DOCTEST_CHECK(!lineIntersection(p1, q1, p2, q2));
        }
        SUBCASE("pointInPolygon") {
            std::vector<vec2> square = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
            DOCTEST_CHECK(pointInPolygon(vec2(0.5, 0.5), square));
            DOCTEST_CHECK(!pointInPolygon(vec2(1.5, 0.5), square));
            DOCTEST_CHECK(pointInPolygon(vec2(0, 0), square)); // On edge
        }
        SUBCASE("pointInPolygon with concave polygon") {
            // Concave polygon (U-shaped)
            std::vector<vec2> concave_poly = {{0, 0}, {5, 0}, {5, 5}, {3, 3}, {2, 5}, {0, 5}};
            DOCTEST_CHECK(pointInPolygon(vec2(1, 1), concave_poly)); // Inside
            DOCTEST_CHECK(!pointInPolygon(vec2(4, 4), concave_poly)); // In concave part, but outside
            DOCTEST_CHECK(pointInPolygon(vec2(2.5, 4), concave_poly)); // Inside
        }
    }
    SUBCASE("Spline Interpolation") {
        vec3 p0 = make_vec3(0, 0, 0);
        vec3 t0 = make_vec3(3, 0, 0);
        vec3 p1 = make_vec3(1, 1.5, 0.4);
        vec3 t1 = make_vec3(0, 1, 0);
        vec3 xi = spline_interp3(0.6f, p0, t0, p1, t1);
        vec3 ref = make_vec3(0.9360f, 0.8280f, 0.2592f);
        DOCTEST_CHECK(xi.x == doctest::Approx(ref.x).epsilon(errtol));
        DOCTEST_CHECK(xi.y == doctest::Approx(ref.y).epsilon(errtol));
        DOCTEST_CHECK(xi.z == doctest::Approx(ref.z).epsilon(errtol));
    }
    SUBCASE("spline_interp3 edge cases") {
        vec3 p0 = make_vec3(0, 0, 0);
        vec3 t0 = make_vec3(1, 0, 0);
        vec3 p1 = make_vec3(1, 1, 1);
        vec3 t1 = make_vec3(0, 1, 0);

        vec3 res_start = spline_interp3(0.0f, p0, t0, p1, t1);
        DOCTEST_CHECK(res_start.x == doctest::Approx(p0.x));
        DOCTEST_CHECK(res_start.y == doctest::Approx(p0.y));
        DOCTEST_CHECK(res_start.z == doctest::Approx(p0.z));

        vec3 res_end = spline_interp3(1.0f, p0, t0, p1, t1);
        DOCTEST_CHECK(res_end.x == doctest::Approx(p1.x));
        DOCTEST_CHECK(res_end.y == doctest::Approx(p1.y));
        DOCTEST_CHECK(res_end.z == doctest::Approx(p1.z));

        // Test clamping
        vec3 res_low, res_high;
        {
            capture_cerr cerr_buffer;
            res_low = spline_interp3(-0.5f, p0, t0, p1, t1);
            res_high = spline_interp3(1.5f, p0, t0, p1, t1);
        }
        DOCTEST_CHECK(res_low.x == doctest::Approx(p0.x));
        DOCTEST_CHECK(res_high.x == doctest::Approx(p1.x));
    }
    SUBCASE("Angle conversion helpers") {
        CHECK(deg2rad(180.f) == doctest::Approx(PI_F).epsilon(errtol));
        CHECK(rad2deg(PI_F) == doctest::Approx(180.f).epsilon(errtol));

        CHECK(atan2_2pi(0.f, 1.f) == doctest::Approx(0.f).epsilon(errtol));
        CHECK(atan2_2pi(1.f, 0.f) == doctest::Approx(0.5f * PI_F * 2.f / 2.f).epsilon(errtol));
        CHECK(atan2_2pi(0.f, -1.f) == doctest::Approx(PI_F).epsilon(errtol));
        CHECK(atan2_2pi(-1.f, 0.f) == doctest::Approx(1.5f * PI_F).epsilon(errtol));
    }

    SUBCASE("clamp template for common types") {
        CHECK(clamp(5, 1, 4) == 4);
        CHECK(clamp(-1, 0, 10) == 0);
        CHECK(clamp(3.5f, 0.f, 10.f) == doctest::Approx(3.5f).epsilon(errtol));
        CHECK(clamp(12.0, -5.0, 11.0) == doctest::Approx(11.0).epsilon(errtol));
    }
}

TEST_CASE("Matrix and Transformation Helpers") {
    float M[16], T[16], R[16];

    SUBCASE("makeIdentityMatrix") {
        makeIdentityMatrix(T);
        DOCTEST_CHECK(T[0] == 1.f);
        DOCTEST_CHECK(T[1] == 0.f);
        DOCTEST_CHECK(T[2] == 0.f);
        DOCTEST_CHECK(T[3] == 0.f);
        DOCTEST_CHECK(T[4] == 0.f);
        DOCTEST_CHECK(T[5] == 1.f);
        DOCTEST_CHECK(T[6] == 0.f);
        DOCTEST_CHECK(T[7] == 0.f);
        DOCTEST_CHECK(T[8] == 0.f);
        DOCTEST_CHECK(T[9] == 0.f);
        DOCTEST_CHECK(T[10] == 1.f);
        DOCTEST_CHECK(T[11] == 0.f);
        DOCTEST_CHECK(T[12] == 0.f);
        DOCTEST_CHECK(T[13] == 0.f);
        DOCTEST_CHECK(T[14] == 0.f);
        DOCTEST_CHECK(T[15] == 1.f);
    }

    SUBCASE("makeRotationMatrix") {
        // About x-axis
        makeRotationMatrix(PI_F / 2.f, "x", T);
        DOCTEST_CHECK(T[5] == doctest::Approx(0.f));
        DOCTEST_CHECK(T[6] == doctest::Approx(-1.f));
        DOCTEST_CHECK(T[9] == doctest::Approx(1.f));
        DOCTEST_CHECK(T[10] == doctest::Approx(0.f));

        // About y-axis
        makeRotationMatrix(PI_F / 2.f, "y", T);
        DOCTEST_CHECK(T[0] == doctest::Approx(0.f));
        DOCTEST_CHECK(T[2] == doctest::Approx(1.f));
        DOCTEST_CHECK(T[8] == doctest::Approx(-1.f));
        DOCTEST_CHECK(T[10] == doctest::Approx(0.f));

        // About z-axis
        makeRotationMatrix(PI_F / 2.f, "z", T);
        DOCTEST_CHECK(T[0] == doctest::Approx(0.f));
        DOCTEST_CHECK(T[1] == doctest::Approx(-1.f));
        DOCTEST_CHECK(T[4] == doctest::Approx(1.f));
        DOCTEST_CHECK(T[5] == doctest::Approx(0.f));

        // About arbitrary axis
        vec3 axis(1, 0, 0);
        makeRotationMatrix(PI_F / 2.f, axis, T);
        DOCTEST_CHECK(T[5] == doctest::Approx(0.f));
        DOCTEST_CHECK(T[6] == doctest::Approx(-1.f));
        DOCTEST_CHECK(T[9] == doctest::Approx(1.f));
        DOCTEST_CHECK(T[10] == doctest::Approx(0.f));
    }

    SUBCASE("makeRotationMatrix invalid axis") {
        float T[16];
        DOCTEST_CHECK_THROWS(makeRotationMatrix(0.5f, "w", T));
    }

    SUBCASE("makeTranslationMatrix") {
        makeTranslationMatrix(vec3(1, 2, 3), T);
        DOCTEST_CHECK(T[3] == 1.f);
        DOCTEST_CHECK(T[7] == 2.f);
        DOCTEST_CHECK(T[11] == 3.f);
    }

    SUBCASE("makeScaleMatrix") {
        // About origin
        makeScaleMatrix(vec3(2, 3, 4), T);
        DOCTEST_CHECK(T[0] == 2.f);
        DOCTEST_CHECK(T[5] == 3.f);
        DOCTEST_CHECK(T[10] == 4.f);

        // About point
        makeScaleMatrix(vec3(2, 2, 2), vec3(1, 1, 1), T);
        vec3 v(2, 2, 2);
        vec3 res;
        vecmult(T, v, res);
        DOCTEST_CHECK(res.x == doctest::Approx(3.f));
        DOCTEST_CHECK(res.y == doctest::Approx(3.f));
        DOCTEST_CHECK(res.z == doctest::Approx(3.f));
    }

    SUBCASE("matmult") {
        makeRotationMatrix(PI_F / 2.f, "x", M);
        makeRotationMatrix(-PI_F / 2.f, "x", T);
        matmult(M, T, R); // Should be identity
        DOCTEST_CHECK(R[0] == doctest::Approx(1.f));
        DOCTEST_CHECK(R[5] == doctest::Approx(1.f));
        DOCTEST_CHECK(R[10] == doctest::Approx(1.f));
        DOCTEST_CHECK(R[15] == doctest::Approx(1.f));
    }

    SUBCASE("vecmult") {
        makeRotationMatrix(PI_F / 2.f, "z", M);
        vec3 v(1, 0, 0);
        vec3 res;
        vecmult(M, v, res);
        DOCTEST_CHECK(res.x == doctest::Approx(0.f));
        DOCTEST_CHECK(res.y == doctest::Approx(1.f));
        DOCTEST_CHECK(res.z == doctest::Approx(0.f));

        float v_arr[3] = {1, 0, 0};
        float res_arr[3];
        vecmult(M, v_arr, res_arr);
        DOCTEST_CHECK(res_arr[0] == doctest::Approx(0.f));
        DOCTEST_CHECK(res_arr[1] == doctest::Approx(1.f));
        DOCTEST_CHECK(res_arr[2] == doctest::Approx(0.f));
    }

    SUBCASE("makeIdentityMatrix / matmult / vecmult") {
        float I[16] = {};
        makeIdentityMatrix(I);
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                CHECK(I[4 * r + c] == doctest::Approx(r == c ? 1.f : 0.f).epsilon(errtol));
            }
        }

        float T[16];
        makeTranslationMatrix(make_vec3(1.f, 2.f, 3.f), T);
        float R[16];
        matmult(I, T, R); // I * T == T
        for (int i = 0; i < 16; ++i) {
            CHECK(R[i] == doctest::Approx(T[i]).epsilon(errtol));
        }

        float v[3] = {4.f, 5.f, 6.f}, out[3] = {};
        vecmult(I, v, out);
        CHECK(out[0] == doctest::Approx(4.f).epsilon(errtol));
        CHECK(out[1] == doctest::Approx(5.f).epsilon(errtol));
        CHECK(out[2] == doctest::Approx(6.f).epsilon(errtol));
    }

    SUBCASE("rotatePoint & rotatePointAboutLine") {
        vec3 p = make_vec3(1, 0, 0);
        // Rotate 90° about z -> y axis
        vec3 r = rotatePoint(p, 0.f, 0.5f * PI_F);
        CHECK(r.x == doctest::Approx(0.f).epsilon(errtol));
        CHECK(r.y == doctest::Approx(1.f).epsilon(errtol));

        // Rotate about arbitrary line (x-axis) back to original
        vec3 q = rotatePointAboutLine(r, make_vec3(0, 0, 0), make_vec3(1, 0, 0), -0.5f * PI_F);
        CHECK(q.x == doctest::Approx(0.f).epsilon(errtol));
        CHECK(q.y == doctest::Approx(0.f).epsilon(errtol));
    }
}

TEST_CASE("String, File Path, and Parsing Utilities") {
    SUBCASE("String Manipulation") {
        DOCTEST_CHECK(deblank("  hello world  ") == "helloworld");
        DOCTEST_CHECK(trim_whitespace("  hello world  ") == "hello world");
    }
    SUBCASE("String Delimiting") {
        std::vector<std::string> result = separate_string_by_delimiter("a,b,c", ",");
        DOCTEST_CHECK(result.size() == 3);
        if (result.size() == 3) {
            DOCTEST_CHECK(result[0] == "a");
            DOCTEST_CHECK(result[1] == "b");
            DOCTEST_CHECK(result[2] == "c");
        }
    }
    SUBCASE("separate_string_by_delimiter edge cases") {
        std::vector<std::string> result;
        DOCTEST_CHECK_NOTHROW(result = separate_string_by_delimiter("a,b,c", ";"));
        DOCTEST_CHECK(result.size() == 1);
        DOCTEST_CHECK(result[0] == "a,b,c");

        DOCTEST_CHECK_NOTHROW(result = separate_string_by_delimiter("a|b|c", "|"));
        DOCTEST_CHECK(result.size() == 3);
        DOCTEST_CHECK(result[0] == "a");
        DOCTEST_CHECK(result[1] == "b");
        DOCTEST_CHECK(result[2] == "c");

        DOCTEST_CHECK_NOTHROW(result = separate_string_by_delimiter("", ","));
        DOCTEST_CHECK(result.size() == 1);

        {
            capture_cerr cerr_buffer;
            DOCTEST_CHECK_THROWS(result = separate_string_by_delimiter("a,b,c", ""));
        }

        DOCTEST_CHECK_NOTHROW(result = separate_string_by_delimiter(",", ","));
        DOCTEST_CHECK(result.size() == 2);
        if (result.size() == 2) {
            DOCTEST_CHECK(result[0] == "");
            DOCTEST_CHECK(result[1] == "");
        }
    }
    SUBCASE("String to Vector Conversions") {
        DOCTEST_CHECK(string2vec2("1.5 2.5") == vec2(1.5f, 2.5f));
        DOCTEST_CHECK(string2vec3("1.5 2.5 3.5") == vec3(1.5f, 2.5f, 3.5f));
        DOCTEST_CHECK(string2vec4("1.5 2.5 3.5 4.5") == vec4(1.5f, 2.5f, 3.5f, 4.5f));
        DOCTEST_CHECK(string2int2("1 2") == int2(1, 2));
        DOCTEST_CHECK(string2int3("1 2 3") == int3(1, 2, 3));
        DOCTEST_CHECK(string2int4("1 2 3 4") == int4(1, 2, 3, 4));
    }
    SUBCASE("string to vector conversions with invalid input") {
        vec2 result_vec2;
        vec3 result_vec3;
        vec4 result_vec4;
        int2 result_int2;
        int3 result_int3;
        int4 result_int4;
        // Error messages from invalid input are expected - don't suppress them
        DOCTEST_CHECK_THROWS(result_vec2 = string2vec2("1.5"));
        DOCTEST_CHECK_THROWS(result_vec3 = string2vec3("1.5 2.5"));
        DOCTEST_CHECK_THROWS(result_vec4 = string2vec4("1.5 2.5 3.5"));
        DOCTEST_CHECK_THROWS(result_int2 = string2int2("1"));
        DOCTEST_CHECK_THROWS(result_int3 = string2int3("1 2"));
        DOCTEST_CHECK_THROWS(result_int4 = string2int4("1 2 3"));
        DOCTEST_CHECK_THROWS(result_vec2 = string2vec2("1.5 abc"));
    }

    SUBCASE("String to Color Conversion") {
        RGBAcolor color = string2RGBcolor("0.1 0.2 0.3 0.4");
        DOCTEST_CHECK(color.r == doctest::Approx(0.1f));
        DOCTEST_CHECK(color.g == doctest::Approx(0.2f));
        DOCTEST_CHECK(color.b == doctest::Approx(0.3f));
        DOCTEST_CHECK(color.a == doctest::Approx(0.4f));

        color = string2RGBcolor("0.5 0.6 0.7");
        DOCTEST_CHECK(color.r == doctest::Approx(0.5f));
        DOCTEST_CHECK(color.g == doctest::Approx(0.6f));
        DOCTEST_CHECK(color.b == doctest::Approx(0.7f));
        DOCTEST_CHECK(color.a == doctest::Approx(1.0f));
    }
    SUBCASE("string2RGBcolor with invalid input") {
        RGBAcolor result;
        // Error messages from invalid input are expected - don't suppress them
        DOCTEST_CHECK_THROWS(result = string2RGBcolor("0.1 0.2"));
        DOCTEST_CHECK_THROWS(result = string2RGBcolor("0.1 0.2 0.3 0.4 0.5"));
        DOCTEST_CHECK_THROWS(result = string2RGBcolor("a b c"));
    }
    SUBCASE("File Path Parsing") {
        std::string filepath = "/path/to/file/filename.ext";
        DOCTEST_CHECK(getFileExtension(filepath) == ".ext");
        DOCTEST_CHECK(getFileName(filepath) == "filename.ext");
        DOCTEST_CHECK(getFileStem(filepath) == "filename");
#ifndef _WIN32
        DOCTEST_CHECK(getFilePath(filepath, true) == "/path/to/file/");
        DOCTEST_CHECK(getFilePath(filepath, false) == "/path/to/file");
#endif

        std::string filepath_noext = "/path/to/file/filename";
        DOCTEST_CHECK(getFileExtension(filepath_noext).empty());
        DOCTEST_CHECK(getFileName(filepath_noext) == "filename");
        DOCTEST_CHECK(getFileStem(filepath_noext) == "filename");

        std::string filepath_nodir = "filename.ext";
        DOCTEST_CHECK(getFileExtension(filepath_nodir) == ".ext");
        DOCTEST_CHECK(getFileName(filepath_nodir) == "filename.ext");
        DOCTEST_CHECK(getFileStem(filepath_nodir) == "filename");
        DOCTEST_CHECK(getFilePath(filepath_nodir, true).empty());
    }
    SUBCASE("File path parsing edge cases") {
        DOCTEST_CHECK(getFileExtension(".bashrc").empty());
        DOCTEST_CHECK(getFileName(".bashrc") == ".bashrc");
        DOCTEST_CHECK(getFileStem(".bashrc") == ".bashrc");
#ifndef _WIN32
        DOCTEST_CHECK(getFilePath("/path/to/file/", true) == "/path/to/file/");
        DOCTEST_CHECK(getFilePath("/path/to/file/", false) == "/path/to/file");
#endif
        DOCTEST_CHECK(getFilePath("..", true).empty());
        DOCTEST_CHECK(getFileName("..") == "..");
        DOCTEST_CHECK(getFileStem("..") == "..");
    }
    SUBCASE("Directory path detection") {
        // Test cases that should be detected as directories
        DOCTEST_CHECK(isDirectoryPath("./annotations") == true); // The bug case
        DOCTEST_CHECK(isDirectoryPath("./output") == true);
        DOCTEST_CHECK(isDirectoryPath("results") == true);
        DOCTEST_CHECK(isDirectoryPath("data/") == true);
        DOCTEST_CHECK(isDirectoryPath("/path/to/dir/") == true);
        DOCTEST_CHECK(isDirectoryPath("temp") == true);
        DOCTEST_CHECK(isDirectoryPath("images") == true);
        DOCTEST_CHECK(isDirectoryPath("..") == true);
        DOCTEST_CHECK(isDirectoryPath(".") == true);

        // Test cases that should be detected as files
        DOCTEST_CHECK(isDirectoryPath("file.txt") == false);
        DOCTEST_CHECK(isDirectoryPath("./test.cpp") == false);
        DOCTEST_CHECK(isDirectoryPath("output.json") == false);
        DOCTEST_CHECK(isDirectoryPath("/path/to/file.xml") == false);
        DOCTEST_CHECK(isDirectoryPath("image.jpg") == false);
        DOCTEST_CHECK(isDirectoryPath("data.csv") == false);
        DOCTEST_CHECK(isDirectoryPath(".bashrc") == false);

        // Edge cases
        DOCTEST_CHECK(isDirectoryPath("") == false); // empty path

        // Test with existing directories if they exist
        if (std::filesystem::exists("core/tests")) {
            DOCTEST_CHECK(isDirectoryPath("core/tests") == true);
        }
        if (std::filesystem::exists("core/include/global.h")) {
            DOCTEST_CHECK(isDirectoryPath("core/include/global.h") == false);
        }
    }
    SUBCASE("validateOutputPath adds trailing slash to directories") {
        // Test that validateOutputPath adds trailing slash to directory paths without one
        // This is a regression test for the radiation plugin image_path bug

        // Create a temporary directory for testing
        std::filesystem::path temp_dir = std::filesystem::temp_directory_path() / "helios_test_validatepath";
        std::filesystem::create_directories(temp_dir);

        // Test 1: Directory path without trailing slash (existing directory)
        std::string path1 = temp_dir.string();
        // Remove trailing slash if present
        if (!path1.empty() && (path1.back() == '/' || path1.back() == '\\')) {
            path1.pop_back();
        }
        DOCTEST_CHECK(validateOutputPath(path1) == true);
        DOCTEST_CHECK(path1.back() == '/'); // Should now have trailing slash

        // Test 2: Directory path with trailing slash (should remain unchanged)
        std::string path2 = temp_dir.string() + "/";
        DOCTEST_CHECK(validateOutputPath(path2) == true);
        DOCTEST_CHECK(path2.back() == '/');

        // Test 3: Non-existent directory without trailing slash that is detected as directory
        // Note: "../somedir" pattern from the bug report
        std::string path3 = temp_dir.string() + "_nonexistent";
        if (!path3.empty() && (path3.back() == '/' || path3.back() == '\\')) {
            path3.pop_back();
        }
        // This path doesn't exist but should be detected as a directory and get trailing slash
        bool result3 = validateOutputPath(path3);
        DOCTEST_CHECK(result3 == true); // Should succeed (creates directory)
        DOCTEST_CHECK(path3.back() == '/'); // Should have trailing slash

        // Test 4: File path should not get trailing slash
        std::string path4 = temp_dir.string() + "/test.txt";
        DOCTEST_CHECK(validateOutputPath(path4, {".txt"}) == true);
        DOCTEST_CHECK(path4.back() != '/'); // Should NOT have trailing slash (it's a file)

        // Test 5: A path that already ends in a separator must not gain a second one. The check
        // used to look for '/' in parent_path(), which never carries a trailing separator, so the
        // condition was always true and a redundant separator was appended - producing "dir//", or
        // "dir\/" on Windows where parent_path() returns backslashes.
        std::string path5 = temp_dir.string() + "/";
        DOCTEST_CHECK(validateOutputPath(path5) == true);
        DOCTEST_CHECK(path5 == temp_dir.string() + "/"); // unchanged - no separator appended
        DOCTEST_CHECK(path5.find("//") == std::string::npos);

        // Test 6: Same, for a native (backslash) trailing separator. Windows-only: on POSIX a
        // backslash is an ordinary filename character rather than a separator, so the path would
        // take a different branch entirely and the assertion would not mean the same thing.
#ifdef _WIN32
        std::string path6 = temp_dir.string() + "\\";
        DOCTEST_CHECK(validateOutputPath(path6) == true);
        DOCTEST_CHECK(path6 == temp_dir.string() + "\\"); // unchanged - no '/' appended after '\'
        DOCTEST_CHECK(path6.find("\\/") == std::string::npos);
#endif

        // Clean up
        std::filesystem::remove_all(temp_dir);
        std::filesystem::remove_all(temp_dir.string() + "_nonexistent");
    }
    SUBCASE("validateOutputPath creates missing nested directories and reports ones it cannot create") {
        const std::filesystem::path test_root = std::filesystem::temp_directory_path() / "helios_test_validatepath_nested";
        std::filesystem::remove_all(test_root);
        std::filesystem::create_directories(test_root);

        // Several missing levels above the output file are all created
        std::string nested_file = (test_root / "level1" / "level2" / "output.txt").string();
        bool nested_valid = false;
        DOCTEST_CHECK_NOTHROW(nested_valid = validateOutputPath(nested_file, {".txt"}));
        DOCTEST_CHECK(nested_valid);
        DOCTEST_CHECK(std::filesystem::is_directory(test_root / "level1" / "level2"));

        // A regular file where a directory is needed cannot be turned into a directory: the path is invalid, without an exception
        const std::filesystem::path blocking_file = test_root / "blocking_file";
        {
            std::ofstream blocking_stream(blocking_file);
            blocking_stream << "not a directory";
        }
        std::string blocked_file = (blocking_file / "subdirectory" / "output.txt").string();
        bool blocked_valid = true;
        DOCTEST_CHECK_NOTHROW(blocked_valid = validateOutputPath(blocked_file, {".txt"}));
        DOCTEST_CHECK_FALSE(blocked_valid);

        std::filesystem::remove_all(test_root);
    }
    SUBCASE("Primitive Type Parsing") {
        float f;
        DOCTEST_CHECK(parse_float("1.23", f));
        DOCTEST_CHECK(f == doctest::Approx(1.23f));
        DOCTEST_CHECK(!parse_float("abc", f));

        double d;
        DOCTEST_CHECK(parse_double("1.23", d));
        DOCTEST_CHECK(d == doctest::Approx(1.23));
        DOCTEST_CHECK(!parse_double("abc", d));

        int i;
        DOCTEST_CHECK(parse_int("123", i));
        DOCTEST_CHECK(i == 123);
        DOCTEST_CHECK(!parse_int("abc", i));
        DOCTEST_CHECK(!parse_int("1.23", i));

        unsigned int u;
        DOCTEST_CHECK(parse_uint("123", u));
        DOCTEST_CHECK(u == 123u);
        DOCTEST_CHECK(!parse_uint("-123", u));
    }
    SUBCASE("Primitive Type Parsing - out-of-range values") {
        // Regression: all four parsers caught only std::invalid_argument, so a value too large for the
        // underlying std::stoi/std::stod escaped as a raw std::out_of_range instead of being reported as a
        // failed parse. parse_uint() additionally parsed through std::stoi, which cannot represent the upper
        // half of the uint range at all -- so Context::writeXML() could emit a uint that Context::loadXML()
        // then failed to read back.
        unsigned int u;
        DOCTEST_CHECK_NOTHROW(parse_uint("3000000000", u));
        DOCTEST_CHECK(parse_uint("3000000000", u));
        DOCTEST_CHECK(u == 3000000000u);
        DOCTEST_CHECK_NOTHROW(parse_uint("4294967295", u));
        DOCTEST_CHECK(parse_uint("4294967295", u));
        DOCTEST_CHECK(u == 4294967295u);
        // One past the top of the range is a failed parse, not an exception.
        DOCTEST_CHECK_NOTHROW(parse_uint("4294967296", u));
        DOCTEST_CHECK(!parse_uint("4294967296", u));
        DOCTEST_CHECK_NOTHROW(parse_uint("99999999999999999999", u));
        DOCTEST_CHECK(!parse_uint("99999999999999999999", u));

        int i;
        DOCTEST_CHECK_NOTHROW(parse_int("99999999999999999999", i));
        DOCTEST_CHECK(!parse_int("99999999999999999999", i));
        DOCTEST_CHECK_NOTHROW(parse_int("-99999999999999999999", i));
        DOCTEST_CHECK(!parse_int("-99999999999999999999", i));

        float f;
        DOCTEST_CHECK_NOTHROW(parse_float("1e999", f));
        DOCTEST_CHECK(!parse_float("1e999", f));

        double d;
        DOCTEST_CHECK_NOTHROW(parse_double("1e999", d));
        DOCTEST_CHECK(!parse_double("1e999", d));
    }
    SUBCASE("Compound Type Parsing") {
        int2 i2;
        DOCTEST_CHECK(parse_int2("1 2", i2));
        DOCTEST_CHECK(i2 == int2(1, 2));
        DOCTEST_CHECK(!parse_int2("1", i2));

        int3 i3;
        DOCTEST_CHECK(parse_int3("1 2 3", i3));
        DOCTEST_CHECK(i3 == int3(1, 2, 3));
        DOCTEST_CHECK(!parse_int3("1 2", i3));

        vec2 v2;
        DOCTEST_CHECK(parse_vec2("1.1 2.2", v2));
        DOCTEST_CHECK(v2.x == doctest::Approx(1.1f));
        DOCTEST_CHECK(v2.y == doctest::Approx(2.2f));
        DOCTEST_CHECK(!parse_vec2("1.1", v2));

        vec3 v3;
        DOCTEST_CHECK(parse_vec3("1.1 2.2 3.3", v3));
        DOCTEST_CHECK(v3.x == doctest::Approx(1.1f));
        DOCTEST_CHECK(!parse_vec3("1.1 2.2", v3));

        RGBcolor rgb;
        DOCTEST_CHECK(parse_RGBcolor("0.1 0.2 0.3", rgb));
        DOCTEST_CHECK(rgb.r == doctest::Approx(0.1f));
        DOCTEST_CHECK(!parse_RGBcolor("0.1 0.2", rgb));
    }
    SUBCASE("parse functions with whitespace") {
        int i;
        DOCTEST_CHECK(parse_int("  123  ", i));
        DOCTEST_CHECK(i == 123);
        float f;
        DOCTEST_CHECK(parse_float("  1.23  ", f));
        DOCTEST_CHECK(f == doctest::Approx(1.23f));
    }
    SUBCASE("parse_* invalid input") {
        // Error messages from invalid input are expected - don't suppress them
        int i;
        DOCTEST_CHECK(!parse_int("1.5", i));
        float f;
        DOCTEST_CHECK(!parse_float("abc", f));
        double d;
        DOCTEST_CHECK(!parse_double("abc", d));
        unsigned int u;
        DOCTEST_CHECK(!parse_uint("-1", u));
        int2 i2;
        DOCTEST_CHECK(!parse_int2("1 abc", i2));
        int3 i3;
        DOCTEST_CHECK(!parse_int3("1 2 abc", i3));
        vec2 v2;
        DOCTEST_CHECK(!parse_vec2("1.1 abc", v2));
        vec3 v3;
        DOCTEST_CHECK(!parse_vec3("1.1 2.2 abc", v3));
        RGBcolor c;
        DOCTEST_CHECK(!parse_RGBcolor("0.1 0.2 abc", c));
        DOCTEST_CHECK(!parse_RGBcolor("0.1 0.2 1.1", c)); // out of range
    }
}

TEST_CASE("Vector Statistics and Manipulation") {
    SUBCASE("Vector Statistics") {
        std::vector<float> v = {1.f, 2.f, 3.f, 4.f, 5.f};
        DOCTEST_CHECK(sum(v) == doctest::Approx(15.f));
        DOCTEST_CHECK(mean(v) == doctest::Approx(3.f));
        DOCTEST_CHECK(min(v) == doctest::Approx(1.f));
        DOCTEST_CHECK(max(v) == doctest::Approx(5.f));
        DOCTEST_CHECK(stdev(v) == doctest::Approx(sqrtf(2.f)));
        DOCTEST_CHECK(median(v) == doctest::Approx(3.f));
        std::vector<float> v2 = {1.f, 2.f, 3.f, 4.f};
        DOCTEST_CHECK(median(v2) == doctest::Approx(2.5f));
    }
    SUBCASE("sum / mean / min / max / stdev / median") {
        std::vector<float> vf{1.f, 2.f, 3.f, 4.f, 5.f};
        CHECK(sum(vf) == doctest::Approx(15.f).epsilon(errtol));
        CHECK(mean(vf) == doctest::Approx(3.f).epsilon(errtol));
        CHECK(min(vf) == doctest::Approx(1.f).epsilon(errtol));
        CHECK(max(vf) == doctest::Approx(5.f).epsilon(errtol));
        CHECK(median(vf) == doctest::Approx(3.f).epsilon(errtol));
        CHECK(stdev(vf) == doctest::Approx(std::sqrt(2.f)).epsilon(1e-4));

        std::vector<int> vi{9, 4, -3, 10, 2};
        CHECK(min(vi) == -3);
        CHECK(max(vi) == 10);

        std::vector<vec3> vv{make_vec3(2, 3, 4), make_vec3(-1, 7, 0)};
        CHECK(min(vv) == make_vec3(-1, 3, 0));
        CHECK(max(vv) == make_vec3(2, 7, 4));
    }
    SUBCASE("Vector statistics with single element") {
        std::vector<float> v = {5.f};
        DOCTEST_CHECK(stdev(v) == doctest::Approx(0.f));
    }
    SUBCASE("Vector Manipulation") {
        SUBCASE("resize_vector") {
            std::vector<std::vector<int>> vec2d;
            resize_vector(vec2d, 2, 3);
            DOCTEST_CHECK(vec2d.size() == 3);
            DOCTEST_CHECK(vec2d[0].size() == 2);

            std::vector<std::vector<std::vector<int>>> vec3d;
            resize_vector(vec3d, 2, 3, 4);
            DOCTEST_CHECK(vec3d.size() == 4);
            DOCTEST_CHECK(vec3d[0].size() == 3);
            DOCTEST_CHECK(vec3d[0][0].size() == 2);

            std::vector<std::vector<std::vector<std::vector<int>>>> vec4d;
            resize_vector(vec4d, 2, 3, 4, 5);
            DOCTEST_CHECK(vec4d.size() == 5);
            DOCTEST_CHECK(vec4d[0].size() == 4);
            DOCTEST_CHECK(vec4d[0][0].size() == 3);
            DOCTEST_CHECK(vec4d[0][0][0].size() == 2);
        }

        SUBCASE("flatten") {
            std::vector<std::vector<int>> vec2d = {{1, 2}, {3, 4}};
            std::vector<int> flat = flatten(vec2d);
            DOCTEST_CHECK(flat.size() == 4);
            DOCTEST_CHECK(flat[3] == 4);

            std::vector<std::vector<std::vector<int>>> vec3d = {{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}};
            flat = flatten(vec3d);
            DOCTEST_CHECK(flat.size() == 8);
            DOCTEST_CHECK(flat[7] == 8);

            std::vector<std::vector<std::vector<std::vector<int>>>> vec4d = {{{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}}, {{{9, 10}, {11, 12}}, {{13, 14}, {15, 16}}}};
            flat = flatten(vec4d);
            DOCTEST_CHECK(flat.size() == 16);
            DOCTEST_CHECK(flat[15] == 16);
        }

        SUBCASE("vector operators") {
            std::vector<float> v1 = {1, 2, 3};
            std::vector<float> v2 = {4, 5, 6};
            std::vector<float> v_sum = v1 + v2;
            DOCTEST_CHECK(v_sum[0] == 5.f);
            DOCTEST_CHECK(v_sum[2] == 9.f);

            v1 += v2;
            DOCTEST_CHECK(v1[0] == 5.f);
            DOCTEST_CHECK(v1[2] == 9.f);

            std::vector<float> v3 = {1};
            DOCTEST_CHECK_THROWS(v1 + v3);
        }

        SUBCASE("vector-scalar operators") {
            std::vector<float> v = {1.f, 2.f, 3.f};
            float s = 2.f;

            // Addition: vector + scalar
            std::vector<float> v_add = v + s;
            DOCTEST_CHECK(v_add.size() == 3);
            DOCTEST_CHECK(v_add[0] == doctest::Approx(3.f));
            DOCTEST_CHECK(v_add[1] == doctest::Approx(4.f));
            DOCTEST_CHECK(v_add[2] == doctest::Approx(5.f));

            // Addition: scalar + vector
            std::vector<float> v_add2 = s + v;
            DOCTEST_CHECK(v_add2[0] == doctest::Approx(3.f));
            DOCTEST_CHECK(v_add2[1] == doctest::Approx(4.f));
            DOCTEST_CHECK(v_add2[2] == doctest::Approx(5.f));

            // Subtraction: vector - scalar
            std::vector<float> v_sub = v - s;
            DOCTEST_CHECK(v_sub[0] == doctest::Approx(-1.f));
            DOCTEST_CHECK(v_sub[1] == doctest::Approx(0.f));
            DOCTEST_CHECK(v_sub[2] == doctest::Approx(1.f));

            // Subtraction: scalar - vector
            std::vector<float> v_sub2 = s - v;
            DOCTEST_CHECK(v_sub2[0] == doctest::Approx(1.f));
            DOCTEST_CHECK(v_sub2[1] == doctest::Approx(0.f));
            DOCTEST_CHECK(v_sub2[2] == doctest::Approx(-1.f));

            // Multiplication: vector * scalar
            std::vector<float> v_mul = v * s;
            DOCTEST_CHECK(v_mul[0] == doctest::Approx(2.f));
            DOCTEST_CHECK(v_mul[1] == doctest::Approx(4.f));
            DOCTEST_CHECK(v_mul[2] == doctest::Approx(6.f));

            // Multiplication: scalar * vector
            std::vector<float> v_mul2 = s * v;
            DOCTEST_CHECK(v_mul2[0] == doctest::Approx(2.f));
            DOCTEST_CHECK(v_mul2[1] == doctest::Approx(4.f));
            DOCTEST_CHECK(v_mul2[2] == doctest::Approx(6.f));

            // Division: vector / scalar
            std::vector<float> v_div = v / s;
            DOCTEST_CHECK(v_div[0] == doctest::Approx(0.5f));
            DOCTEST_CHECK(v_div[1] == doctest::Approx(1.f));
            DOCTEST_CHECK(v_div[2] == doctest::Approx(1.5f));

            // Division: scalar / vector
            std::vector<float> v_div2 = 6.f / v;
            DOCTEST_CHECK(v_div2[0] == doctest::Approx(6.f));
            DOCTEST_CHECK(v_div2[1] == doctest::Approx(3.f));
            DOCTEST_CHECK(v_div2[2] == doctest::Approx(2.f));

            // Empty vector
            std::vector<float> empty;
            std::vector<float> empty_result = empty + 1.f;
            DOCTEST_CHECK(empty_result.empty());
        }
    }
}

TEST_CASE("Miscellaneous Utilities") {
    SUBCASE("1D Interpolation") {
        std::vector<vec2> points = {{0, 0}, {1, 1}, {2, 0}};
        float res = interp1(points, 0.5f);
        DOCTEST_CHECK(res == doctest::Approx(0.5f));
        res = interp1(points, 1.5f);
        DOCTEST_CHECK(res == doctest::Approx(0.5f));
        res = interp1(points, -1.f);
        DOCTEST_CHECK(res == doctest::Approx(0.f));
        res = interp1(points, 3.f);
        DOCTEST_CHECK(res == doctest::Approx(0.f));
    }
    SUBCASE("interp1 edge cases") {
        float result;
        std::vector<vec2> empty_points;
        // Error from empty input is expected - don't suppress it
        DOCTEST_CHECK_THROWS(result = interp1(empty_points, 0.5f));

        std::vector<vec2> single_point = {{1, 5}};
        result = interp1(single_point, 0.5f);
        DOCTEST_CHECK(result == doctest::Approx(5.f));
        result = interp1(single_point, 2.f);
        DOCTEST_CHECK(result == doctest::Approx(5.f));
    }
    SUBCASE("Timer") {
        Timer t;
        t.tic();
        // Not a real test of time, just that it runs.
        double elapsed = t.toc("mute");
        DOCTEST_CHECK(elapsed >= 0);
    }
    SUBCASE("Custom Error") {
        capture_cerr cerr_buffer;
        DOCTEST_CHECK_THROWS_AS(helios_runtime_error("test error"), std::runtime_error);
    }
    SUBCASE("Random Number Generation") {
        float r = randu();
        DOCTEST_CHECK(r >= 0.f);
        DOCTEST_CHECK(r <= 1.f);

        int ri = randu(1, 10);
        DOCTEST_CHECK(ri >= 1);
        DOCTEST_CHECK(ri <= 10);
    }
    SUBCASE("randu(int, int)") {
        int r = randu(5, 5);
        DOCTEST_CHECK(r == 5);
        for (int i = 0; i < 100; ++i) {
            r = randu(1, 100);
            DOCTEST_CHECK(r >= 1);
            DOCTEST_CHECK(r <= 100);
        }
    }
    SUBCASE("acos_safe & asin_safe clamp inputs") {
        CHECK(acos_safe(1.5f) == doctest::Approx(0.f).epsilon(errtol));
        CHECK(asin_safe(-2.f) == doctest::Approx(-0.5f * PI_F).epsilon(errtol));
    }

    SUBCASE("randu range checks") {
        for (int i = 0; i < 100; ++i) {
            float r = randu();
            CHECK(r >= 0.f);
            CHECK(r <= 1.f);

            int ri = randu(5, 10);
            CHECK(ri >= 5);
            CHECK(ri <= 10);
            CHECK(randu(3, 3) == 3);
        }
        CHECK(randu(10, 3) == 10); // inverted range returns imin
    }
    SUBCASE("randu(int,int) resolves the full range on every platform") {
        // Regression test for the std::rand()/RAND_MAX implementation. RAND_MAX is 32767 on MSVC
        // and 2147483647 on glibc, so on Windows randu() could only take ~32768 distinct values and
        // randu(0,N-1) could only return ~32768 evenly-spaced indices no matter how large N was.
        // Drawing 5000 indices out of a million should therefore almost never collide (~12 expected
        // collisions); with only 32768 reachable outputs the birthday bound predicts ~360.
        constexpr int sample_count = 5000;
        constexpr int range_max = 1000000;
        std::set<int> distinct_values;
        for (int i = 0; i < sample_count; ++i) {
            int v = randu(0, range_max - 1);
            CHECK(v >= 0);
            CHECK(v < range_max);
            distinct_values.insert(v);
        }
        CHECK(distinct_values.size() > 4900);
    }
    SUBCASE("randu(int,int) is uniform including the endpoints") {
        // The old implementation computed imin + lround(range * ru) with ru drawn from [0,1). Only
        // half of the rounding interval fell inside the range at each end, so imin and imax each
        // came up about half as often as the interior values.
        constexpr int draws = 60000;
        constexpr int bucket_count = 5; // values 0..4
        std::vector<int> histogram(bucket_count, 0);
        for (int i = 0; i < draws; ++i) {
            int v = randu(0, bucket_count - 1);
            REQUIRE(v >= 0);
            REQUIRE(v < bucket_count);
            histogram[v]++;
        }
        const int expected = draws / bucket_count; // 12000
        for (int bucket = 0; bucket < bucket_count; ++bucket) {
            // Generous tolerance: a fair generator lands well inside it, while the old endpoint
            // weighting (~6000 against ~12000) falls far outside.
            CHECK(histogram[bucket] > expected * 4 / 5);
            CHECK(histogram[bucket] < expected * 6 / 5);
        }
    }
    SUBCASE("seedRandomGenerator makes randu reproducible") {
        seedRandomGenerator(12345);
        std::vector<float> first_sequence;
        for (int i = 0; i < 32; ++i) {
            first_sequence.push_back(randu());
        }

        seedRandomGenerator(12345);
        for (int i = 0; i < 32; ++i) {
            CHECK(randu() == first_sequence[i]); // identical seed reproduces the sequence exactly
        }

        seedRandomGenerator(54321);
        bool any_difference = false;
        for (int i = 0; i < 32; ++i) {
            if (randu() != first_sequence[i]) {
                any_difference = true;
            }
        }
        CHECK(any_difference); // a different seed produces a different sequence
    }
    SUBCASE("seedRandomGenerator seeds every thread, not just the caller") {
        // The seed must be global. When the engine was thread-local, a seed set here did not reach
        // any other thread: each one lazily seeded itself from std::random_device, so the sequence
        // a worker thread drew was different on every run and the caller's seed silently did
        // nothing. Seeding on the main thread and drawing on a worker is the case that exposes it.
        auto draw_on_worker = [](unsigned int seed) {
            seedRandomGenerator(seed); // seeded here, on the main thread
            std::vector<float> sequence;
            std::thread worker([&sequence]() {
                for (int i = 0; i < 16; ++i) {
                    sequence.push_back(randu()); // drawn there, on another thread
                }
            });
            worker.join();
            return sequence;
        };

        const std::vector<float> first_run = draw_on_worker(2024);
        const std::vector<float> second_run = draw_on_worker(2024);
        CHECK(first_run == second_run); // same seed, same sequence, even across a thread boundary

        const std::vector<float> other_seed = draw_on_worker(9876);
        CHECK(other_seed != first_run); // and a different seed still diverges
    }
}

static float quadratic(float x, std::vector<float> &, const void *) {
    return x * x - 4.0f;
}
static float linear(float x, std::vector<float> &, const void *) {
    return 3.5f - x;
}
static float flat(float, std::vector<float> &, const void *) {
    return 2.0f;
}
static float cubic(float x, std::vector<float> &, const void *) {
    return (x - 1.0f) * (x + 2.0f) * (x - 4.0f);
}
static float near_singular(float x, std::vector<float> &, const void *) {
    return (x - 1e-3f) * (x - 1e-3f);
}
TEST_CASE("fzero") {
    SUBCASE("fzero finds positive quadratic root") {
        std::vector<float> v;
        float root = helios::fzero(quadratic, v, nullptr, 1.0f, 1e-5f, 50, nullptr);
        DOCTEST_CHECK(root == doctest::Approx(2.0f).epsilon(errtol));
    }

    SUBCASE("fzero finds root far from initial guess") {
        std::vector<float> v;
        float root = helios::fzero(linear, v, nullptr, -10.0f, 1e-6f, 50, nullptr);
        DOCTEST_CHECK(root == doctest::Approx(3.5f).epsilon(errtol));
    }

    SUBCASE("fzero handles function without zero") {
        std::vector<float> v;
        WarningAggregator warnings;
        float root = helios::fzero(flat, v, nullptr, 0.0f, 1e-6f, 10, &warnings);
        DOCTEST_CHECK(std::isfinite(root));
        // Should have a stagnation or convergence warning
        bool has_stagnation = warnings.getCount("fzero_stagnation") > 0;
        bool has_convergence = warnings.getCount("fzero_convergence_failure") > 0;
        DOCTEST_CHECK((has_stagnation || has_convergence));
    }

    SUBCASE("fzero returns exact root at initial guess") {
        std::vector<float> v;
        float root = helios::fzero(quadratic, v, nullptr, 2.0f, 1e-6f, 5, nullptr);
        DOCTEST_CHECK(root == doctest::Approx(2.0f).epsilon(errtol));
    }

    SUBCASE("fzero finds a cubic root") {
        std::vector<float> v;
        float root = helios::fzero(cubic, v, nullptr, 3.5f, 1e-5f, 80, nullptr);
        DOCTEST_CHECK(root == doctest::Approx(4.0f).epsilon(errtol));
    }

    SUBCASE("fzero copes with near-singular derivative") {
        std::vector<float> v;
        float root = helios::fzero(near_singular, v, nullptr, 0.01f, 1e-4f, 50, nullptr);
        DOCTEST_CHECK(std::fabs(near_singular(root, v, nullptr)) < 1e-4f);
    }
}

TEST_CASE("blackbodyBandFraction") {
    // Reference fractions below lambda*T from Simpson quadrature of Planck's law (they agree with standard blackbody function tables)
    const float temperature = 300.f;
    SUBCASE("fraction below wavelength matches quadrature") {
        // A lower bound far below the Planck peak contributes nothing, so the band fraction is the fraction below the upper bound
        const float lower_bound_nm = 100.f;
        DOCTEST_CHECK(std::fabs(blackbodyBandFraction(lower_bound_nm, 1000.f * 1000.f / temperature, temperature) - 0.0003208f) < 1e-6f);
        DOCTEST_CHECK(std::fabs(blackbodyBandFraction(lower_bound_nm, 2897.8f * 1000.f / temperature, temperature) - 0.2500609f) < 1e-5f);
        DOCTEST_CHECK(std::fabs(blackbodyBandFraction(lower_bound_nm, 5000.f * 1000.f / temperature, temperature) - 0.6337259f) < 1e-5f);
        DOCTEST_CHECK(std::fabs(blackbodyBandFraction(lower_bound_nm, 10000.f * 1000.f / temperature, temperature) - 0.9141570f) < 1e-5f);
        DOCTEST_CHECK(std::fabs(blackbodyBandFraction(lower_bound_nm, 50000.f * 1000.f / temperature, temperature) - 0.9989039f) < 1e-5f);
    }
    SUBCASE("thermal and visible bands") {
        DOCTEST_CHECK(std::fabs(blackbodyBandFraction(8000.f, 14000.f, temperature) - 0.3757423f) < 1e-5f);
        DOCTEST_CHECK(blackbodyBandFraction(400.f, 700.f, temperature) < 1e-20f);
    }
    SUBCASE("adjacent bands sum to the combined band") {
        const float split_fraction = blackbodyBandFraction(3000.f, 9000.f, temperature) + blackbodyBandFraction(9000.f, 50000.f, temperature);
        DOCTEST_CHECK(std::fabs(split_fraction - blackbodyBandFraction(3000.f, 50000.f, temperature)) < 1e-6f);
    }
    SUBCASE("full spectrum approaches unity") {
        DOCTEST_CHECK(std::fabs(blackbodyBandFraction(100.f, 1e8f, temperature) - 1.f) < 1e-5f);
    }
    SUBCASE("a zero lower bound gives the fraction below the upper bound") {
        DOCTEST_CHECK(std::fabs(blackbodyBandFraction(0.f, 10000.f * 1000.f / temperature, temperature) - 0.9141570f) < 1e-5f);
    }
    SUBCASE("invalid arguments throw") {
        float fraction;
        capture_cerr cerr_buffer;
        DOCTEST_CHECK_THROWS(fraction = blackbodyBandFraction(8000.f, 14000.f, 0.f));
        DOCTEST_CHECK_THROWS(fraction = blackbodyBandFraction(14000.f, 8000.f, temperature));
        DOCTEST_CHECK_THROWS(fraction = blackbodyBandFraction(-1.f, 8000.f, temperature));
    }
}

TEST_CASE("blackbodySpectralRadiance") {
    const float temperature = 300.f;
    SUBCASE("values of Planck's law") {
        // 2hc^2/lambda^5/(exp(hc/(lambda k T)) - 1), evaluated in double precision
        DOCTEST_CHECK(std::fabs(blackbodySpectralRadiance(10000.f, temperature) / 9.9240333e-03f - 1.f) < 1e-5f);
        DOCTEST_CHECK(std::fabs(blackbodySpectralRadiance(4000.f, temperature) / 7.2197643e-04f - 1.f) < 1e-5f);
    }
    SUBCASE("band integral agrees with blackbodyBandFraction") {
        double band_radiance = 0.0;
        for (int i = 0; i < 6000; i++) {
            const float wavelength_nm = 8000.f + float(i);
            band_radiance += 0.5 * (blackbodySpectralRadiance(wavelength_nm, temperature) + blackbodySpectralRadiance(wavelength_nm + 1.f, temperature));
        }
        const double stefan_boltzmann = 5.670374419e-8;
        const double expected = stefan_boltzmann * std::pow(temperature, 4) * blackbodyBandFraction(8000.f, 14000.f, temperature) / M_PI;
        DOCTEST_CHECK(std::fabs(band_radiance / expected - 1.0) < 1e-5);
    }
    SUBCASE("invalid arguments throw") {
        float radiance;
        capture_cerr cerr_buffer;
        DOCTEST_CHECK_THROWS(radiance = blackbodySpectralRadiance(10000.f, 0.f));
        DOCTEST_CHECK_THROWS(radiance = blackbodySpectralRadiance(0.f, temperature));
    }
}

TEST_CASE("linspace - Linearly Spaced Values") {
    SUBCASE("linspace float basic functionality") {
        std::vector<float> result = linspace(0.f, 10.f, 11);
        DOCTEST_CHECK(result.size() == 11);
        DOCTEST_CHECK(result[0] == doctest::Approx(0.f));
        DOCTEST_CHECK(result[5] == doctest::Approx(5.f));
        DOCTEST_CHECK(result[10] == doctest::Approx(10.f));

        // Check uniformly spaced
        for (size_t i = 1; i < result.size(); ++i) {
            DOCTEST_CHECK(result[i] - result[i - 1] == doctest::Approx(1.f));
        }
    }

    SUBCASE("linspace float with negative range") {
        std::vector<float> result = linspace(-5.f, 5.f, 6);
        DOCTEST_CHECK(result.size() == 6);
        DOCTEST_CHECK(result[0] == doctest::Approx(-5.f));
        DOCTEST_CHECK(result[2] == doctest::Approx(-1.f));
        DOCTEST_CHECK(result[5] == doctest::Approx(5.f));

        // Check spacing
        for (size_t i = 1; i < result.size(); ++i) {
            DOCTEST_CHECK(result[i] - result[i - 1] == doctest::Approx(2.f));
        }
    }

    SUBCASE("linspace float single point") {
        std::vector<float> result = linspace(5.f, 10.f, 1);
        DOCTEST_CHECK(result.size() == 1);
        DOCTEST_CHECK(result[0] == doctest::Approx(5.f));
    }

    SUBCASE("linspace float two points") {
        std::vector<float> result = linspace(1.f, 3.f, 2);
        DOCTEST_CHECK(result.size() == 2);
        DOCTEST_CHECK(result[0] == doctest::Approx(1.f));
        DOCTEST_CHECK(result[1] == doctest::Approx(3.f));
    }

    SUBCASE("linspace float reversed range") {
        std::vector<float> result = linspace(10.f, 0.f, 6);
        DOCTEST_CHECK(result.size() == 6);
        DOCTEST_CHECK(result[0] == doctest::Approx(10.f));
        DOCTEST_CHECK(result[2] == doctest::Approx(6.f));
        DOCTEST_CHECK(result[5] == doctest::Approx(0.f));

        // Check negative spacing
        for (size_t i = 1; i < result.size(); ++i) {
            DOCTEST_CHECK(result[i] - result[i - 1] == doctest::Approx(-2.f));
        }
    }

    SUBCASE("linspace float error handling") {
        std::vector<float> result;
        // Error messages from invalid input are expected - don't suppress them
        DOCTEST_CHECK_THROWS(result = linspace(0.f, 1.f, 0));
        DOCTEST_CHECK_THROWS(result = linspace(0.f, 1.f, -1));
    }

    SUBCASE("linspace vec2 basic functionality") {
        vec2 start(0.f, 1.f);
        vec2 end(4.f, 5.f);
        std::vector<vec2> result = linspace(start, end, 5);

        DOCTEST_CHECK(result.size() == 5);
        DOCTEST_CHECK(result[0].x == doctest::Approx(0.f));
        DOCTEST_CHECK(result[0].y == doctest::Approx(1.f));
        DOCTEST_CHECK(result[2].x == doctest::Approx(2.f));
        DOCTEST_CHECK(result[2].y == doctest::Approx(3.f));
        DOCTEST_CHECK(result[4].x == doctest::Approx(4.f));
        DOCTEST_CHECK(result[4].y == doctest::Approx(5.f));
    }

    SUBCASE("linspace vec2 single point") {
        vec2 start(1.f, 2.f);
        vec2 end(3.f, 4.f);
        std::vector<vec2> result = linspace(start, end, 1);

        DOCTEST_CHECK(result.size() == 1);
        DOCTEST_CHECK(result[0].x == doctest::Approx(start.x));
        DOCTEST_CHECK(result[0].y == doctest::Approx(start.y));
    }

    SUBCASE("linspace vec2 error handling") {
        std::vector<vec2> result;
        vec2 start(0.f, 0.f);
        vec2 end(1.f, 1.f);
        // Error messages from invalid input are expected - don't suppress them
        DOCTEST_CHECK_THROWS(result = linspace(start, end, 0));
        DOCTEST_CHECK_THROWS(result = linspace(start, end, -5));
    }

    SUBCASE("linspace vec3 basic functionality") {
        vec3 start(0.f, 0.f, 0.f);
        vec3 end(3.f, 6.f, 9.f);
        std::vector<vec3> result = linspace(start, end, 4);

        DOCTEST_CHECK(result.size() == 4);
        DOCTEST_CHECK(result[0].x == doctest::Approx(0.f));
        DOCTEST_CHECK(result[0].y == doctest::Approx(0.f));
        DOCTEST_CHECK(result[0].z == doctest::Approx(0.f));
        DOCTEST_CHECK(result[1].x == doctest::Approx(1.f));
        DOCTEST_CHECK(result[1].y == doctest::Approx(2.f));
        DOCTEST_CHECK(result[1].z == doctest::Approx(3.f));
        DOCTEST_CHECK(result[3].x == doctest::Approx(3.f));
        DOCTEST_CHECK(result[3].y == doctest::Approx(6.f));
        DOCTEST_CHECK(result[3].z == doctest::Approx(9.f));
    }

    SUBCASE("linspace vec3 with mixed positive/negative components") {
        vec3 start(-1.f, 2.f, -3.f);
        vec3 end(1.f, -2.f, 3.f);
        std::vector<vec3> result = linspace(start, end, 3);

        DOCTEST_CHECK(result.size() == 3);
        DOCTEST_CHECK(result[0].x == doctest::Approx(-1.f));
        DOCTEST_CHECK(result[0].y == doctest::Approx(2.f));
        DOCTEST_CHECK(result[0].z == doctest::Approx(-3.f));
        DOCTEST_CHECK(result[1].x == doctest::Approx(0.f));
        DOCTEST_CHECK(result[1].y == doctest::Approx(0.f));
        DOCTEST_CHECK(result[1].z == doctest::Approx(0.f));
        DOCTEST_CHECK(result[2].x == doctest::Approx(1.f));
        DOCTEST_CHECK(result[2].y == doctest::Approx(-2.f));
        DOCTEST_CHECK(result[2].z == doctest::Approx(3.f));
    }

    SUBCASE("linspace vec3 error handling") {
        std::vector<vec3> result;
        vec3 start(0.f, 0.f, 0.f);
        vec3 end(1.f, 1.f, 1.f);
        // Error messages from invalid input are expected - don't suppress them
        DOCTEST_CHECK_THROWS(result = linspace(start, end, 0));
        DOCTEST_CHECK_THROWS(result = linspace(start, end, -10));
    }

    SUBCASE("linspace vec4 basic functionality") {
        vec4 start(0.f, 1.f, 2.f, 3.f);
        vec4 end(4.f, 9.f, 14.f, 19.f);
        std::vector<vec4> result = linspace(start, end, 5);

        DOCTEST_CHECK(result.size() == 5);
        DOCTEST_CHECK(result[0].x == doctest::Approx(0.f));
        DOCTEST_CHECK(result[0].y == doctest::Approx(1.f));
        DOCTEST_CHECK(result[0].z == doctest::Approx(2.f));
        DOCTEST_CHECK(result[0].w == doctest::Approx(3.f));
        DOCTEST_CHECK(result[2].x == doctest::Approx(2.f));
        DOCTEST_CHECK(result[2].y == doctest::Approx(5.f));
        DOCTEST_CHECK(result[2].z == doctest::Approx(8.f));
        DOCTEST_CHECK(result[2].w == doctest::Approx(11.f));
        DOCTEST_CHECK(result[4].x == doctest::Approx(4.f));
        DOCTEST_CHECK(result[4].y == doctest::Approx(9.f));
        DOCTEST_CHECK(result[4].z == doctest::Approx(14.f));
        DOCTEST_CHECK(result[4].w == doctest::Approx(19.f));
    }

    SUBCASE("linspace vec4 two points") {
        vec4 start(1.f, 2.f, 3.f, 4.f);
        vec4 end(5.f, 6.f, 7.f, 8.f);
        std::vector<vec4> result = linspace(start, end, 2);

        DOCTEST_CHECK(result.size() == 2);
        DOCTEST_CHECK(result[0] == start);
        DOCTEST_CHECK(result[1] == end);
    }

    SUBCASE("linspace vec4 error handling") {
        std::vector<vec4> result;
        vec4 start(0.f, 0.f, 0.f, 0.f);
        vec4 end(1.f, 1.f, 1.f, 1.f);
        // Error messages from invalid input are expected - don't suppress them
        DOCTEST_CHECK_THROWS(result = linspace(start, end, 0));
        DOCTEST_CHECK_THROWS(result = linspace(start, end, -1));
    }

    SUBCASE("linspace precision and endpoint accuracy") {
        // Test that endpoints are exactly preserved despite floating point arithmetic
        std::vector<float> result = linspace(0.1f, 0.9f, 9);
        DOCTEST_CHECK(result[0] == doctest::Approx(0.1f));
        DOCTEST_CHECK(result[8] == doctest::Approx(0.9f));

        // Test with large values
        result = linspace(1000000.f, 2000000.f, 11);
        DOCTEST_CHECK(result[0] == doctest::Approx(1000000.f));
        DOCTEST_CHECK(result[10] == doctest::Approx(2000000.f));

        // Test with very small values
        result = linspace(1e-6f, 2e-6f, 3);
        DOCTEST_CHECK(result[0] == doctest::Approx(1e-6f));
        DOCTEST_CHECK(result[2] == doctest::Approx(2e-6f));
    }

    SUBCASE("linspace zero-length intervals") {
        // Test when start == end
        std::vector<float> result = linspace(5.f, 5.f, 5);
        DOCTEST_CHECK(result.size() == 5);
        for (const auto &val: result) {
            DOCTEST_CHECK(val == doctest::Approx(5.f));
        }

        // Test vec3 with zero-length interval
        vec3 point(1.f, 2.f, 3.f);
        std::vector<vec3> vec_result = linspace(point, point, 3);
        DOCTEST_CHECK(vec_result.size() == 3);
        for (const auto &v: vec_result) {
            DOCTEST_CHECK(v.x == doctest::Approx(point.x));
            DOCTEST_CHECK(v.y == doctest::Approx(point.y));
            DOCTEST_CHECK(v.z == doctest::Approx(point.z));
        }
    }
}

TEST_CASE("Asset Resolution Functions") {
    SUBCASE("resolveAssetPath basic functionality") {
        // Test that resolveAssetPath works correctly - should throw for non-existent file
        bool exception_thrown = false;
        try {
            [[maybe_unused]] auto path = resolveAssetPath("nonexistent_test_file.txt");
        } catch (const std::runtime_error &) {
            exception_thrown = true;
        }
        DOCTEST_CHECK(exception_thrown);
    }

    SUBCASE("resolvePluginAsset") {
        // Test plugin-specific asset resolution - should throw for non-existent file
        bool exception_thrown = false;
        try {
            [[maybe_unused]] auto path = resolvePluginAsset("visualizer", "nonexistent_font.ttf");
        } catch (const std::runtime_error &) {
            exception_thrown = true;
        }
        DOCTEST_CHECK(exception_thrown);
    }


    SUBCASE("resolveSpectraPath") {
        // Test spectra path resolution - should throw for non-existent file
        bool exception_thrown = false;
        try {
            [[maybe_unused]] auto path = resolveSpectraPath("nonexistent_spectra.xml");
        } catch (const std::runtime_error &) {
            exception_thrown = true;
        }
        DOCTEST_CHECK(exception_thrown);
    }

    SUBCASE("validateAssetPath with valid path") {
        // Create a temporary file for testing
        std::filesystem::path temp_path = std::filesystem::temp_directory_path() / "helios_test_asset.txt";
        std::ofstream temp_file(temp_path);
        temp_file << "test content";
        temp_file.close();

        // Test validation of existing file
        DOCTEST_CHECK(validateAssetPath(temp_path) == true);

        // Clean up
        std::filesystem::remove(temp_path);
    }

    SUBCASE("validateAssetPath with invalid path") {
        // Test validation of non-existent file
        std::filesystem::path non_existent = "/this/path/does/not/exist.txt";
        DOCTEST_CHECK(validateAssetPath(non_existent) == false);
    }

    SUBCASE("resolveAssetPath with empty string") {
        // Test with empty input - should return a path (empty string is handled gracefully)
        auto path = resolveAssetPath("");
        DOCTEST_CHECK(!path.empty());
        DOCTEST_CHECK(path.is_absolute());
    }

    SUBCASE("error message content") {
        // Test that error messages contain helpful information
        try {
            [[maybe_unused]] auto path = resolveAssetPath("nonexistent_file.txt");
            DOCTEST_FAIL("Expected exception was not thrown");
        } catch (const std::runtime_error &e) {
            std::string error_msg = e.what();
            DOCTEST_CHECK(error_msg.find("Could not locate asset file") != std::string::npos);
            DOCTEST_CHECK(error_msg.find("nonexistent_file.txt") != std::string::npos);
        }
    }

    SUBCASE("asset resolution consistency") {
        // Test that multiple calls with same input produce consistent error messages
        std::string error1, error2;
        try {
            [[maybe_unused]] auto path1 = resolveAssetPath("test_consistency.txt");
        } catch (const std::runtime_error &e) {
            error1 = e.what();
        }
        try {
            [[maybe_unused]] auto path2 = resolveAssetPath("test_consistency.txt");
        } catch (const std::runtime_error &e) {
            error2 = e.what();
        }
        DOCTEST_CHECK(error1 == error2);
    }

    SUBCASE("different plugin error messages") {
        // Test that different plugins produce different error messages
        std::string vis_error, rad_error;
        try {
            [[maybe_unused]] auto vis_path = resolvePluginAsset("visualizer", "test.txt");
        } catch (const std::runtime_error &e) {
            vis_error = e.what();
        }
        try {
            [[maybe_unused]] auto rad_path = resolvePluginAsset("radiation", "test.txt");
        } catch (const std::runtime_error &e) {
            rad_error = e.what();
        }
        // Error messages should be different for different plugins
        DOCTEST_CHECK(vis_error != rad_error);
        DOCTEST_CHECK(vis_error.find("visualizer") != std::string::npos);
        DOCTEST_CHECK(rad_error.find("radiation") != std::string::npos);
    }
}

TEST_CASE("Project-based File Resolution") {
    SUBCASE("findProjectRoot basic functionality") {
        // Test from current working directory (which should contain CMakeLists.txt)
        std::filesystem::path cwd = std::filesystem::current_path();
        auto project_root = findProjectRoot(cwd);

        // Should find a project root (not empty)
        DOCTEST_CHECK(!project_root.empty());

        // Project root should contain CMakeLists.txt
        auto cmake_file = project_root / "CMakeLists.txt";
        DOCTEST_CHECK(std::filesystem::exists(cmake_file));
    }

    SUBCASE("findProjectRoot with non-existent path") {
        // Test with a path that doesn't exist
        std::filesystem::path fake_path = "/this/path/does/not/exist";
        auto project_root = findProjectRoot(fake_path);

        // Should return empty path when no project found
        DOCTEST_CHECK(project_root.empty());
    }

    SUBCASE("findProjectRoot from root directory") {
        // Test from system root directory (should not find CMakeLists.txt)
        std::filesystem::path root_path = "/";
        auto project_root = findProjectRoot(root_path);

        // Should return empty path when searching from root
        DOCTEST_CHECK(project_root.empty());
    }

    SUBCASE("resolveProjectFile with existing file in cwd") {
        // Create a temporary test file in current directory
        std::string test_filename = "test_project_resolve.tmp";
        std::ofstream test_file(test_filename);
        test_file << "test content";
        test_file.close();

        try {
            // Should find file in current working directory
            auto resolved_path = resolveProjectFile(test_filename);
            DOCTEST_CHECK(!resolved_path.empty());
            DOCTEST_CHECK(std::filesystem::exists(resolved_path));
        } catch (...) {
            // Clean up even if test fails
            std::filesystem::remove(test_filename);
            throw;
        }

        // Clean up
        std::filesystem::remove(test_filename);
    }

    SUBCASE("resolveProjectFile with non-existent file") {
        // Test with file that doesn't exist in current directory or project
        std::string fake_filename = "this_file_does_not_exist_anywhere.tmp";

        std::string error_message;
        try {
            [[maybe_unused]] auto resolved_path = resolveProjectFile(fake_filename);
        } catch (const std::runtime_error &e) {
            error_message = e.what();
        }

        // Should throw runtime error for non-existent file
        DOCTEST_CHECK(!error_message.empty());
        DOCTEST_CHECK(error_message.find("Could not locate file") != std::string::npos);
        DOCTEST_CHECK(error_message.find(fake_filename) != std::string::npos);
    }

    SUBCASE("resolveProjectFile with empty filename") {
        // Test with empty filename
        std::string error_message;
        try {
            [[maybe_unused]] auto resolved_path = resolveProjectFile("");
        } catch (const std::runtime_error &e) {
            error_message = e.what();
        }

        // Should handle empty filename gracefully
        DOCTEST_CHECK(!error_message.empty());
    }

    SUBCASE("resolveProjectFile project directory fallback") {
        // This test verifies the fallback to project directory works
        // We'll create a test file in the project root and try to access it from a subdirectory
        auto project_root = findProjectRoot(std::filesystem::current_path());
        if (!project_root.empty()) {
            std::string test_filename = "test_project_fallback.tmp";
            auto test_file_path = project_root / test_filename;

            // Create test file in project root
            std::ofstream test_file(test_file_path);
            test_file << "fallback test content";
            test_file.close();

            try {
                // Should find file in project directory even if not in cwd
                auto resolved_path = resolveProjectFile(test_filename);
                DOCTEST_CHECK(!resolved_path.empty());
                DOCTEST_CHECK(std::filesystem::exists(resolved_path));
                DOCTEST_CHECK(resolved_path == test_file_path);
            } catch (...) {
                // Clean up even if test fails
                std::filesystem::remove(test_file_path);
                throw;
            }

            // Clean up
            std::filesystem::remove(test_file_path);
        }
    }
}

TEST_CASE("WarningAggregator") {

    SUBCASE("Basic accumulation") {
        WarningAggregator agg;
        agg.addWarning("test_category", "test message 1");
        agg.addWarning("test_category", "test message 2");
        agg.addWarning("test_category", "test message 3");

        DOCTEST_CHECK(agg.getCount("test_category") == 3);
        DOCTEST_CHECK(agg.getCount("nonexistent_category") == 0);
    }

    SUBCASE("Multiple categories") {
        WarningAggregator agg;
        agg.addWarning("category_a", "message A1");
        agg.addWarning("category_a", "message A2");
        agg.addWarning("category_b", "message B1");
        agg.addWarning("category_b", "message B2");
        agg.addWarning("category_b", "message B3");

        DOCTEST_CHECK(agg.getCount("category_a") == 2);
        DOCTEST_CHECK(agg.getCount("category_b") == 3);
    }

    SUBCASE("Add several instances at once") {
        WarningAggregator agg;
        agg.addWarning("tallied", "tallied message", 250);
        agg.addWarning("tallied", "single message");
        agg.addWarning("tallied", "tallied message", 0);
        DOCTEST_CHECK(agg.getCount("tallied") == 251);

        // A count of zero must not create the category
        agg.addWarning("empty", "never reported", 0);
        DOCTEST_CHECK(agg.getCount("empty") == 0);

        std::ostringstream oss;
        agg.report(oss);
        std::string output = oss.str();
        DOCTEST_CHECK(output.find("251 instances of 'tallied'") != std::string::npos);
        DOCTEST_CHECK(output.find("tallied message") != std::string::npos);
        DOCTEST_CHECK(output.find("empty") == std::string::npos);

        agg.setEnabled(false);
        agg.addWarning("tallied", "tallied message", 10);
        DOCTEST_CHECK(agg.getCount("tallied") == 0);
    }

    SUBCASE("Enable and disable") {
        WarningAggregator agg;

        // Should be enabled by default
        DOCTEST_CHECK(agg.isEnabled());

        agg.addWarning("test", "message 1");
        DOCTEST_CHECK(agg.getCount("test") == 1);

        // Disable and add more warnings
        agg.setEnabled(false);
        DOCTEST_CHECK(!agg.isEnabled());
        agg.addWarning("test", "message 2");
        agg.addWarning("test", "message 3");

        // Count should not increase when disabled
        DOCTEST_CHECK(agg.getCount("test") == 1);

        // Re-enable
        agg.setEnabled(true);
        agg.addWarning("test", "message 4");
        DOCTEST_CHECK(agg.getCount("test") == 2);
    }

    SUBCASE("Clear warnings") {
        WarningAggregator agg;
        agg.addWarning("test", "message 1");
        agg.addWarning("test", "message 2");
        DOCTEST_CHECK(agg.getCount("test") == 2);

        agg.clear();
        DOCTEST_CHECK(agg.getCount("test") == 0);
    }

    SUBCASE("Report to stream") {
        WarningAggregator agg;
        agg.addWarning("convergence_failure", "fzero did not converge after 100 iterations.");
        agg.addWarning("convergence_failure", "fzero did not converge after 100 iterations.");
        agg.addWarning("convergence_failure", "fzero did not converge after 100 iterations.");

        // Capture output using capture_cerr utility
        std::ostringstream oss;
        agg.report(oss);

        std::string output = oss.str();

        // Check that output contains key information
        DOCTEST_CHECK(output.find("WARNING:") != std::string::npos);
        DOCTEST_CHECK(output.find("3 instances") != std::string::npos);
        DOCTEST_CHECK(output.find("convergence_failure") != std::string::npos);
        DOCTEST_CHECK(output.find("showing first 3") != std::string::npos);

        // After reporting, warnings should be cleared
        DOCTEST_CHECK(agg.getCount("convergence_failure") == 0);
    }

    SUBCASE("Report with many warnings") {
        WarningAggregator agg;

        // Add more than 3 warnings to test "showing first 3" behavior
        for (int i = 0; i < 10; i++) {
            agg.addWarning("test_many", "Warning message " + std::to_string(i));
        }

        std::ostringstream oss;
        agg.report(oss);

        std::string output = oss.str();

        DOCTEST_CHECK(output.find("10 instances") != std::string::npos);
        DOCTEST_CHECK(output.find("showing first 3") != std::string::npos);

        // Should show first 3 messages
        DOCTEST_CHECK(output.find("Warning message 0") != std::string::npos);
        DOCTEST_CHECK(output.find("Warning message 1") != std::string::npos);
        DOCTEST_CHECK(output.find("Warning message 2") != std::string::npos);

        // Should not show later messages in detail
        DOCTEST_CHECK(output.find("Warning message 9") == std::string::npos);
    }

    SUBCASE("Empty report") {
        WarningAggregator agg;

        std::ostringstream oss;
        agg.report(oss);

        // Empty aggregator should produce no output
        DOCTEST_CHECK(oss.str().empty());
    }

    SUBCASE("Thread safety with OpenMP") {
#ifdef USE_OPENMP
        WarningAggregator agg;

        const int num_threads = 4;
        const int warnings_per_thread = 250;

#pragma omp parallel for num_threads(num_threads)
        for (int i = 0; i < num_threads * warnings_per_thread; i++) {
            agg.addWarning("parallel_test", "message from thread");
        }

        // All warnings should be accumulated correctly
        DOCTEST_CHECK(agg.getCount("parallel_test") == num_threads * warnings_per_thread);
#endif
    }

    SUBCASE("Maximum examples limit") {
        WarningAggregator agg;

        // Add more than MAX_EXAMPLES (100) warnings
        for (int i = 0; i < 150; i++) {
            agg.addWarning("many_warnings", "Warning " + std::to_string(i));
        }

        // Should count all warnings even though only MAX_EXAMPLES are stored
        DOCTEST_CHECK(agg.getCount("many_warnings") == 150);

        std::ostringstream oss;
        agg.report(oss);

        std::string output = oss.str();

        // Output should indicate all 150 warnings were encountered
        DOCTEST_CHECK(output.find("150 instances") != std::string::npos);
        // Should also note that more than MAX_EXAMPLES were encountered
        DOCTEST_CHECK(output.find("More than 100 warnings") != std::string::npos);
    }

    SUBCASE("Report with single vs multiple instances") {
        WarningAggregator agg;

        // Single instance
        agg.addWarning("single", "Only one warning");

        std::ostringstream oss1;
        agg.report(oss1);
        std::string output1 = oss1.str();

        // Should say "1 instance" (singular)
        DOCTEST_CHECK(output1.find("1 instance") != std::string::npos);
        // Check it doesn't say "instances" in plural form after "1"
        auto instances_pos = output1.find(" instances");
        auto one_instance_pos = output1.find("1 instance");
        bool is_singular = (instances_pos == std::string::npos) || (one_instance_pos < instances_pos);
        DOCTEST_CHECK(is_singular);

        // Multiple instances
        agg.addWarning("multiple", "Warning 1");
        agg.addWarning("multiple", "Warning 2");

        std::ostringstream oss2;
        agg.report(oss2);
        std::string output2 = oss2.str();

        // Should say "2 instances" (plural)
        DOCTEST_CHECK(output2.find("2 instances") != std::string::npos);
    }
}

TEST_CASE("ProgressBar") {

    SUBCASE("Callback reaches completion when console output is disabled") {
        // Regression: finish() must drive the bar to 100% and notify the callback even when the bar is disabled.
        // The callback is a separate output channel from console messages; disabling console must not suppress it.
        std::vector<float> progress;
        helios::ProgressBar bar(4, 50, false, "Test"); // enable=false: no console output
        bar.setCallback([&](float p, const std::string &) { progress.push_back(p); });

        bar.update(); // 1/4
        bar.update(); // 2/4
        bar.finish(); // must jump to 4/4 and fire the callback at 1.0

        DOCTEST_CHECK(!progress.empty());
        DOCTEST_CHECK(progress.back() == doctest::Approx(1.0f));
        bool monotonic = true;
        for (size_t i = 1; i < progress.size(); i++) {
            if (progress[i] < progress[i - 1]) {
                monotonic = false;
            }
        }
        DOCTEST_CHECK(monotonic);
    }

    SUBCASE("Disabled bar produces no console output") {
        std::string out;
        {
            capture_cout capture;
            helios::ProgressBar bar(2, 50, false, "Test");
            bar.update();
            bar.finish();
            out = capture.get_captured_output();
        }
        DOCTEST_CHECK(out.empty());
    }

    SUBCASE("finish() on an already-complete bar does not over-report") {
        std::vector<float> progress;
        helios::ProgressBar bar(2, 50, false, "Test");
        bar.setCallback([&](float p, const std::string &) { progress.push_back(p); });
        bar.update(); // 1/2
        bar.update(); // 2/2 -> fires 1.0
        size_t fired = progress.size();
        bar.finish(); // already at total: must be a no-op
        DOCTEST_CHECK(progress.size() == fired);
        DOCTEST_CHECK(progress.back() == doctest::Approx(1.0f));
    }
}

#include "exif_writer.h"

TEST_CASE("EXIF writer byte layout") {
    using helios::ImageEXIFData;

    ImageEXIFData m;
    m.model = "TestCam";
    m.datetime = "2026:05:18 14:30:00";
    m.datetime_original = m.datetime;
    m.datetime_digitized = m.datetime;
    m.offset_time = "-08:00";
    m.focal_length_mm = 24.0f;
    m.focal_plane_x_resolution = 1000.0f;
    m.focal_plane_y_resolution = 1000.0f;
    m.exposure_time_s = 0.01f;
    m.iso = 100;
    m.pixel_x_dimension = 64;
    m.pixel_y_dimension = 48;
    m.gps_valid = true;
    m.latitude_deg = 38.5;
    m.longitude_deg = -121.7; // standard +E convention
    m.altitude_m = 30.0;
    m.img_direction_deg = 90.0;
    m.gps_datestamp = "2026:05:18";
    m.gps_timestamp_hms = "22:30:00";
    m.xmp_valid = true;
    m.yaw_deg = 90.0;
    m.pitch_deg = 0.0;
    m.roll_deg = 0.0;

    std::vector<unsigned char> buf = helios::detail::buildEXIFAppSegment(m);

    SUBCASE("Identifier and TIFF header") {
        REQUIRE(buf.size() > 14);
        DOCTEST_CHECK(buf[0] == 'E');
        DOCTEST_CHECK(buf[1] == 'x');
        DOCTEST_CHECK(buf[2] == 'i');
        DOCTEST_CHECK(buf[3] == 'f');
        DOCTEST_CHECK(buf[4] == 0);
        DOCTEST_CHECK(buf[5] == 0);
        // Little-endian "II"
        DOCTEST_CHECK(buf[6] == 'I');
        DOCTEST_CHECK(buf[7] == 'I');
        // 0x002A magic
        DOCTEST_CHECK(buf[8] == 0x2A);
        DOCTEST_CHECK(buf[9] == 0x00);
        // IFD0 offset = 8 (relative to TIFF header start at buf[6])
        DOCTEST_CHECK(buf[10] == 0x08);
        DOCTEST_CHECK(buf[11] == 0x00);
        DOCTEST_CHECK(buf[12] == 0x00);
        DOCTEST_CHECK(buf[13] == 0x00);
    }

    SUBCASE("IFD0 contains required tags") {
        // TIFF stream begins at buf[6]; IFD0 begins 8 bytes after that.
        const size_t tiff_base = 6;
        const size_t ifd0_off = tiff_base + 8;
        REQUIRE(buf.size() > ifd0_off + 2);

        const uint16_t ifd0_count = static_cast<uint16_t>(buf[ifd0_off]) | (static_cast<uint16_t>(buf[ifd0_off + 1]) << 8);
        REQUIRE(ifd0_count >= 5);
        REQUIRE(buf.size() >= ifd0_off + 2 + static_cast<size_t>(ifd0_count) * 12 + 4);

        // Collect tag values present in IFD0.
        std::set<uint16_t> tags;
        uint32_t exif_subifd_offset = 0;
        uint32_t gps_subifd_offset = 0;
        for (uint16_t i = 0; i < ifd0_count; ++i) {
            const size_t e = ifd0_off + 2 + static_cast<size_t>(i) * 12;
            const uint16_t tag = static_cast<uint16_t>(buf[e]) | (static_cast<uint16_t>(buf[e + 1]) << 8);
            tags.insert(tag);
            if (tag == 0x8769) {
                exif_subifd_offset = static_cast<uint32_t>(buf[e + 8]) | (static_cast<uint32_t>(buf[e + 9]) << 8) | (static_cast<uint32_t>(buf[e + 10]) << 16) | (static_cast<uint32_t>(buf[e + 11]) << 24);
            } else if (tag == 0x8825) {
                gps_subifd_offset = static_cast<uint32_t>(buf[e + 8]) | (static_cast<uint32_t>(buf[e + 9]) << 8) | (static_cast<uint32_t>(buf[e + 10]) << 16) | (static_cast<uint32_t>(buf[e + 11]) << 24);
            }
        }
        DOCTEST_CHECK(tags.count(0x010F) == 1); // Make
        DOCTEST_CHECK(tags.count(0x0110) == 1); // Model
        DOCTEST_CHECK(tags.count(0x0131) == 1); // Software
        DOCTEST_CHECK(tags.count(0x0132) == 1); // DateTime
        DOCTEST_CHECK(tags.count(0x8769) == 1); // ExifSubIFD pointer
        DOCTEST_CHECK(tags.count(0x8825) == 1); // GPS pointer
        DOCTEST_CHECK(exif_subifd_offset > 0);
        DOCTEST_CHECK(gps_subifd_offset > 0);
    }

    SUBCASE("GPS IFD round-trips lat/lon DMS") {
        // Locate GPS IFD via IFD0 entry 0x8825.
        const size_t tiff_base = 6;
        const size_t ifd0_off = tiff_base + 8;
        const uint16_t ifd0_count = static_cast<uint16_t>(buf[ifd0_off]) | (static_cast<uint16_t>(buf[ifd0_off + 1]) << 8);

        uint32_t gps_off_in_tiff = 0;
        for (uint16_t i = 0; i < ifd0_count; ++i) {
            const size_t e = ifd0_off + 2 + static_cast<size_t>(i) * 12;
            const uint16_t tag = static_cast<uint16_t>(buf[e]) | (static_cast<uint16_t>(buf[e + 1]) << 8);
            if (tag == 0x8825) {
                gps_off_in_tiff = static_cast<uint32_t>(buf[e + 8]) | (static_cast<uint32_t>(buf[e + 9]) << 8) | (static_cast<uint32_t>(buf[e + 10]) << 16) | (static_cast<uint32_t>(buf[e + 11]) << 24);
                break;
            }
        }
        REQUIRE(gps_off_in_tiff > 0);
        const size_t gps_off = tiff_base + gps_off_in_tiff;
        REQUIRE(buf.size() > gps_off + 2);

        const uint16_t gps_count = static_cast<uint16_t>(buf[gps_off]) | (static_cast<uint16_t>(buf[gps_off + 1]) << 8);

        auto readRationalAt = [&](size_t off) {
            const uint32_t num = static_cast<uint32_t>(buf[off]) | (static_cast<uint32_t>(buf[off + 1]) << 8) | (static_cast<uint32_t>(buf[off + 2]) << 16) | (static_cast<uint32_t>(buf[off + 3]) << 24);
            const uint32_t den = static_cast<uint32_t>(buf[off + 4]) | (static_cast<uint32_t>(buf[off + 5]) << 8) | (static_cast<uint32_t>(buf[off + 6]) << 16) | (static_cast<uint32_t>(buf[off + 7]) << 24);
            return den == 0 ? 0.0 : static_cast<double>(num) / static_cast<double>(den);
        };

        char lat_ref = 0;
        char lon_ref = 0;
        double lat_dec = -1.0, lon_dec = -1.0;
        for (uint16_t i = 0; i < gps_count; ++i) {
            const size_t e = gps_off + 2 + static_cast<size_t>(i) * 12;
            const uint16_t tag = static_cast<uint16_t>(buf[e]) | (static_cast<uint16_t>(buf[e + 1]) << 8);
            if (tag == 0x0001) {
                // GPSLatitudeRef: 2-byte ASCII inline ("N\0" or "S\0")
                lat_ref = static_cast<char>(buf[e + 8]);
            } else if (tag == 0x0003) {
                lon_ref = static_cast<char>(buf[e + 8]);
            } else if (tag == 0x0002 || tag == 0x0004) {
                // RATIONAL[3] stored at offset; read 3 rationals.
                const uint32_t off_in_tiff = static_cast<uint32_t>(buf[e + 8]) | (static_cast<uint32_t>(buf[e + 9]) << 8) | (static_cast<uint32_t>(buf[e + 10]) << 16) | (static_cast<uint32_t>(buf[e + 11]) << 24);
                const size_t data_off = tiff_base + off_in_tiff;
                REQUIRE(buf.size() >= data_off + 24);
                const double d = readRationalAt(data_off);
                const double mn = readRationalAt(data_off + 8);
                const double sc = readRationalAt(data_off + 16);
                const double dec = d + mn / 60.0 + sc / 3600.0;
                if (tag == 0x0002) lat_dec = dec;
                else lon_dec = dec;
            }
        }
        DOCTEST_CHECK(lat_ref == 'N');
        DOCTEST_CHECK(lon_ref == 'W');
        DOCTEST_CHECK(lat_dec == doctest::Approx(38.5).epsilon(1e-5));
        DOCTEST_CHECK(lon_dec == doctest::Approx(121.7).epsilon(1e-5));
    }
}

TEST_CASE("EXR images written by writeEXR read back exactly") {
    const std::string filename = (std::filesystem::temp_directory_path() / "helios_test_round_trip.exr").string();
    const uint width = 3;
    const uint height = 2;
    // Distinct values in every channel and pixel, including negative, tiny and large ones that a half-float channel could not hold
    const std::vector<float> red = {0.f, 1.f, 2.5f, -3.f, 1e-6f, 12345.678f};
    const std::vector<float> green = {0.25f, 0.5f, 0.75f, 1.f, 1.25f, 1.5f};
    const std::vector<float> blue = {10.f, 20.f, 30.f, 40.f, 50.f, 60.f};
    const std::vector<float> depth = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
    helios::writeEXR(filename, width, height, {red, green, blue, depth}, {"R", "G", "B", "depth.Z"});

    uint read_width = 0, read_height = 0;
    std::vector<std::vector<float>> channels;
    std::vector<std::string> names;
    helios::readEXR(filename, read_width, read_height, channels, names);
    std::filesystem::remove(filename);
    DOCTEST_CHECK(read_width == width);
    DOCTEST_CHECK(read_height == height);
    // writeEXR stores channels in alphabetical order
    DOCTEST_REQUIRE(names == std::vector<std::string>{"B", "G", "R", "depth.Z"});
    DOCTEST_CHECK(channels[0] == blue);
    DOCTEST_CHECK(channels[1] == green);
    DOCTEST_CHECK(channels[2] == red);
    DOCTEST_CHECK(channels[3] == depth);

    std::vector<std::vector<float>> unused_channels;
    std::vector<std::string> unused_names;
    DOCTEST_CHECK_THROWS_AS(helios::readEXR("helios_test_missing_file.exr", read_width, read_height, unused_channels, unused_names), std::runtime_error);
    DOCTEST_CHECK_THROWS_AS(helios::readEXR("", read_width, read_height, unused_channels, unused_names), std::runtime_error);
}

TEST_CASE("Single-channel PNG images keep their integer values") {
    const std::string filename = (std::filesystem::temp_directory_path() / "helios_test_single_channel.png").string();
    const uint width = 3;
    const uint height = 2;

    SUBCASE("8-bit") {
        const std::vector<uint16_t> values = {0, 1, 2, 3, 254, 255};
        helios::writePNGSingleChannel(filename, width, height, values, 8);
        uint read_width = 0;
        uint read_height = 0;
        std::vector<uint16_t> read_values;
        helios::readPNGSingleChannel(filename, read_width, read_height, read_values);
        DOCTEST_CHECK(read_width == width);
        DOCTEST_CHECK(read_height == height);
        DOCTEST_CHECK(read_values == values);
    }

    SUBCASE("16-bit") {
        const std::vector<uint16_t> values = {0, 1, 255, 256, 300, 65535};
        helios::writePNGSingleChannel(filename, width, height, values, 16);
        uint read_width = 0;
        uint read_height = 0;
        std::vector<uint16_t> read_values;
        helios::readPNGSingleChannel(filename, read_width, read_height, read_values);
        DOCTEST_CHECK(read_values == values);
    }

    SUBCASE("16-bit values are stored most significant byte first, as the PNG format requires") {
        // A 3x2 16-bit grayscale PNG holding 0, 1, 255, 256, 300, 65535, assembled byte by byte without libpng (signature, IHDR, zlib-compressed IDAT, IEND)
        const std::vector<unsigned char> png_bytes = {0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x02, 0x10, 0x00,
                                                      0x00, 0x00, 0x00, 0xe8, 0x8f, 0xe5, 0x85, 0x00, 0x00, 0x00, 0x15, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x60, 0x60, 0x60, 0x60, 0x64, 0xf8, 0x0f, 0xc4,
                                                      0x8c, 0x3a, 0xff, 0xff, 0x03, 0x00, 0x0b, 0x9b, 0x03, 0x2d, 0xcc, 0xde, 0x1d, 0xeb, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82};
        {
            std::ofstream file(filename, std::ios::binary);
            file.write(reinterpret_cast<const char *>(png_bytes.data()), std::streamsize(png_bytes.size()));
        }
        uint read_width = 0;
        uint read_height = 0;
        std::vector<uint16_t> read_values;
        helios::readPNGSingleChannel(filename, read_width, read_height, read_values);
        DOCTEST_CHECK(read_width == 3);
        DOCTEST_CHECK(read_height == 2);
        DOCTEST_CHECK(read_values == std::vector<uint16_t>{0, 1, 255, 256, 300, 65535});

        // A truncated image is rejected with libpng's reason in the message (rather than printed by libpng's default handler)
        {
            std::ofstream file(filename, std::ios::binary);
            file.write(reinterpret_cast<const char *>(png_bytes.data()), 50);
        }
        std::string message;
        try {
            helios::readPNGSingleChannel(filename, read_width, read_height, read_values);
        } catch (const std::runtime_error &error) {
            message = error.what();
        }
        DOCTEST_CHECK(message.find("could not be read as a PNG image (") != std::string::npos);
        DOCTEST_CHECK(message.find("()") == std::string::npos);
    }

    SUBCASE("Values that do not fit, wrong sizes and color images are rejected") {
        DOCTEST_CHECK_THROWS(helios::writePNGSingleChannel(filename, width, height, {0, 1, 2, 3, 4, 256}, 8));
        DOCTEST_CHECK_THROWS(helios::writePNGSingleChannel(filename, width, height, {0, 1, 2}, 8));
        DOCTEST_CHECK_THROWS(helios::writePNGSingleChannel(filename, width, height, {0, 1, 2, 3, 4, 5}, 12));

        uint read_width = 0;
        uint read_height = 0;
        std::vector<uint16_t> read_values;
        DOCTEST_CHECK_THROWS(helios::readPNGSingleChannel("lib/images/disk_texture.png", read_width, read_height, read_values)); // RGBA
        DOCTEST_CHECK_THROWS(helios::readPNGSingleChannel("lib/images/missing.png", read_width, read_height, read_values));
        DOCTEST_CHECK_THROWS(helios::readPNGSingleChannel("lib/images/solid.jpg", read_width, read_height, read_values));
    }

    std::filesystem::remove(filename);
}

TEST_CASE("Image readers and resolveProjectFile resolve through HELIOS_BUILD when the working directory is not the build directory") {
    // Regression test. The image readers opened their file by a path relative to the working directory, and resolveProjectFile() never
    // looked in the HELIOS_BUILD directory, so files relative to the build directory were found only when the process ran from there.
    // Texture file names stored by the Context are relative paths as given by the caller and are reopened later with these readers.
    helios::ScopedForeignWorkingDirectory foreign_working_directory;

    uint width = 0;
    uint height = 0;
    std::vector<helios::RGBAcolor> png_pixels;
    DOCTEST_CHECK_NOTHROW(helios::readPNG("lib/images/disk_texture.png", width, height, png_pixels));
    DOCTEST_CHECK(width > 0);

    std::vector<helios::RGBcolor> jpeg_pixels;
    DOCTEST_CHECK_NOTHROW(helios::readJPEG("lib/models/texture.jpg", width, height, jpeg_pixels));
    DOCTEST_CHECK(width > 0);

    helios::int2 jpeg_resolution;
    DOCTEST_CHECK_NOTHROW(jpeg_resolution = helios::getImageResolutionJPEG("lib/images/solid.jpg"));
    DOCTEST_CHECK(jpeg_resolution.x > 0);

    bool has_alpha = false;
    DOCTEST_CHECK_NOTHROW(has_alpha = helios::PNGHasAlpha("lib/images/disk_texture.png"));
    DOCTEST_CHECK(has_alpha);

    std::vector<std::vector<bool>> alpha_mask;
    DOCTEST_CHECK_NOTHROW(alpha_mask = helios::readPNGAlpha("lib/images/disk_texture.png"));
    DOCTEST_CHECK(!alpha_mask.empty());

    std::filesystem::path resolved_project_file;
    DOCTEST_CHECK_NOTHROW(resolved_project_file = helios::resolveProjectFile("lib/images/solid.jpg"));
    DOCTEST_CHECK(std::filesystem::exists(resolved_project_file));
}

TEST_CASE("writeJPEG with metadata embeds EXIF and XMP markers") {
    using helios::ImageEXIFData;

    ImageEXIFData m;
    m.model = "TestCam";
    m.focal_length_mm = 24.0f;
    m.pixel_x_dimension = 16;
    m.pixel_y_dimension = 16;
    m.gps_valid = true;
    m.latitude_deg = 38.5;
    m.longitude_deg = -121.7;
    m.altitude_m = 0.0;
    m.gps_datestamp = "2026:05:18";
    m.gps_timestamp_hms = "22:30:00";
    m.xmp_valid = true;
    m.yaw_deg = 45.0;

    std::vector<RGBcolor> pix(16 * 16, make_RGBcolor(0.5f, 0.5f, 0.5f));

    const std::filesystem::path tmp_file = std::filesystem::temp_directory_path() / "helios_exif_test.jpeg";
    try {
        writeJPEG(tmp_file.string(), 16, 16, pix, m);
    } catch (...) {
        std::filesystem::remove(tmp_file);
        throw;
    }

    std::ifstream in(tmp_file, std::ios::binary);
    REQUIRE(in.is_open());
    std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    std::filesystem::remove(tmp_file);

    REQUIRE(bytes.size() > 20);
    // SOI marker
    DOCTEST_CHECK(bytes[0] == 0xFF);
    DOCTEST_CHECK(bytes[1] == 0xD8);

    // Walk markers and confirm an EXIF APP1 and an XMP APP1 both appear.
    bool found_exif = false;
    bool found_xmp = false;
    size_t i = 2;
    while (i + 4 < bytes.size()) {
        if (bytes[i] != 0xFF) break;
        const unsigned char marker = bytes[i + 1];
        if (marker == 0xD9 /*EOI*/ || marker == 0xDA /*SOS*/) break;
        const size_t seg_len = (static_cast<size_t>(bytes[i + 2]) << 8) | static_cast<size_t>(bytes[i + 3]);
        if (seg_len < 2 || i + 2 + seg_len > bytes.size()) break;
        if (marker == 0xE1 /*APP1*/) {
            const size_t payload_off = i + 4;
            const size_t payload_len = seg_len - 2;
            if (payload_len >= 6 && bytes[payload_off + 0] == 'E' && bytes[payload_off + 1] == 'x' && bytes[payload_off + 2] == 'i' && bytes[payload_off + 3] == 'f') {
                found_exif = true;
            } else if (payload_len >= 29) {
                const char *xmp_ns = "http://ns.adobe.com/xap/1.0/";
                bool match = true;
                for (size_t k = 0; k < 28; ++k) {
                    if (bytes[payload_off + k] != static_cast<unsigned char>(xmp_ns[k])) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    found_xmp = true;
                    // Confirm the XMP payload mentions the Pix4D Camera namespace yaw.
                    std::string xmp_str(bytes.begin() + payload_off, bytes.begin() + payload_off + payload_len);
                    DOCTEST_CHECK(xmp_str.find("Camera:Yaw") != std::string::npos);
                }
            }
        }
        i = i + 2 + seg_len;
    }
    DOCTEST_CHECK(found_exif);
    DOCTEST_CHECK(found_xmp);
}

// POSIX setenv()/unsetenv() do not exist in the MSVC runtime, which provides _putenv_s() instead.
// The two differ in more than name: _putenv_s() has no overwrite flag (it always overwrites, which
// is what every call below wants), and it deletes a variable when handed an empty value rather than
// through a separate function. These wrappers give the tests one spelling on all three platforms.
//
// The empty-value case is where the two cannot be reconciled: POSIX setenv(name, "", 1) leaves the
// variable set to an empty string, which gpuRequiredByEnvironment() reads as "set to a value other
// than 0" and therefore true, while _putenv_s(name, "") deletes it and yields false. Windows offers
// no way to hold an empty variable, so rather than let the same call mean opposite things on two
// platforms, this asserts the case never arises. Nothing here sets an empty value deliberately; it
// could only reach the wrapper through the save/restore block below, from a CI runner that had
// exported HELIOS_REQUIRE_GPU= with no value. A failed assertion says the runner's environment is
// malformed, which is worth knowing, and is far better than restoring it to a different state on
// Windows than on Linux.
inline void test_setenv(const char *name, const char *value) {
    assert(value != nullptr && value[0] != '\0');
#ifdef _MSC_VER
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

inline void test_unsetenv(const char *name) {
#ifdef _MSC_VER
    // An empty value deletes the variable on Windows, so a subsequent getenv() returns nullptr
    // rather than a pointer to an empty string - which matters here, because the functions under
    // test distinguish "unset" from "set to something".
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

DOCTEST_TEST_CASE("gpuRequiredByEnvironment and requireGPUOrFail") {
    // These exist so a CI runner dedicated to GPU coverage cannot report success after silently
    // skipping every GPU test - the failure mode that hid a dead GPU on the Linux EC2 runner
    // across v1.3.78 and v1.3.79. requireGPUOrFail() is called wherever a test would otherwise
    // skip for lack of a device, and must be inert unless HELIOS_REQUIRE_GPU is set.

    // Preserve and restore the surrounding environment: the test binary may itself be running
    // under one of these variables on a GPU CI runner.
    const char *saved_require = std::getenv("HELIOS_REQUIRE_GPU");
    const char *saved_no_gpu = std::getenv("HELIOS_NO_GPU");
    const std::string saved_require_value = saved_require ? saved_require : "";
    const std::string saved_no_gpu_value = saved_no_gpu ? saved_no_gpu : "";
    const bool had_require = saved_require != nullptr;
    const bool had_no_gpu = saved_no_gpu != nullptr;

    test_unsetenv("HELIOS_REQUIRE_GPU");
    test_unsetenv("HELIOS_NO_GPU");

    // Unset: inert. This is the developer-machine and non-GPU-CI case, where skipping is correct.
    DOCTEST_CHECK(gpuRequiredByEnvironment() == false);
    DOCTEST_CHECK_NOTHROW(requireGPUOrFail("should not throw when the variable is unset"));

    // Explicit "0" is an opt-out, matching how HELIOS_NO_GPU treats "0".
    test_setenv("HELIOS_REQUIRE_GPU", "0");
    DOCTEST_CHECK(gpuRequiredByEnvironment() == false);
    DOCTEST_CHECK_NOTHROW(requireGPUOrFail("should not throw when the variable is 0"));

    // Set: a would-be skip becomes a hard failure.
    test_setenv("HELIOS_REQUIRE_GPU", "1");
    DOCTEST_CHECK(gpuRequiredByEnvironment() == true);
    DOCTEST_CHECK_THROWS_AS(requireGPUOrFail("a GPU test would have skipped"), std::runtime_error);

    // Any non-"0" value counts, not just "1".
    test_setenv("HELIOS_REQUIRE_GPU", "yes");
    DOCTEST_CHECK(gpuRequiredByEnvironment() == true);

    // The caller's context is echoed back, so the failure names what was skipped rather than
    // just reporting that some GPU was missing.
    test_setenv("HELIOS_REQUIRE_GPU", "1");
    std::string thrown_message;
    try {
        requireGPUOrFail("SENTINEL_CONTEXT_STRING");
    } catch (const std::runtime_error &e) {
        thrown_message = e.what();
    }
    DOCTEST_CHECK(thrown_message.find("SENTINEL_CONTEXT_STRING") != std::string::npos);
    DOCTEST_CHECK(thrown_message.find("HELIOS_REQUIRE_GPU") != std::string::npos);

    // Both variables set is contradictory: HELIOS_NO_GPU guarantees no GPU is ever found, so the
    // demand can never be satisfied. The error must name that rather than reporting a plain
    // "no GPU" failure the operator cannot act on.
    test_setenv("HELIOS_NO_GPU", "1");
    std::string contradiction_message;
    try {
        requireGPUOrFail("irrelevant context");
    } catch (const std::runtime_error &e) {
        contradiction_message = e.what();
    }
    DOCTEST_CHECK(contradiction_message.find("contradictory") != std::string::npos);
    DOCTEST_CHECK(contradiction_message.find("HELIOS_NO_GPU") != std::string::npos);

    // Restore.
    // A variable that was set but empty is restored by unsetting it, because Windows cannot hold an
    // empty environment variable at all (see test_setenv above) and unset is the closest state it
    // can represent. Note this is not a no-op in meaning: both functions test for a value other than
    // "0", so an empty value reads as *enabled*, and unsetting it reads as disabled. That flip is
    // accepted only because no runner sets either variable to an empty string - and because the
    // alternative, restoring "enabled" on Linux and "disabled" on Windows from identical input, is
    // the silent cross-platform divergence this whole wrapper exists to avoid.
    if (had_require && !saved_require_value.empty()) {
        test_setenv("HELIOS_REQUIRE_GPU", saved_require_value.c_str());
    } else {
        test_unsetenv("HELIOS_REQUIRE_GPU");
    }
    if (had_no_gpu && !saved_no_gpu_value.empty()) {
        test_setenv("HELIOS_NO_GPU", saved_no_gpu_value.c_str());
    } else {
        test_unsetenv("HELIOS_NO_GPU");
    }
}

DOCTEST_TEST_CASE("Beta and ellipsoidal leaf angle distribution CDFs") {
    // These CDFs exist to be inverted: the leaf angle distribution code assigns a target angle to a leaf by
    // evaluating the inverse at that leaf's rank, rather than drawing an independent random sample per leaf.
    // So the property that actually matters is that each CDF describes the distribution its own sampler draws
    // from - an analytically correct CDF for a DIFFERENT parameterization would be silently useless here.

    SUBCASE("Beta CDF matches the distribution sample_Beta_distribution() draws") {
        // Both are reachable only through the same (mu,nu) convention, in which nu is the first shape parameter
        // of the underlying Beta variate and mu the second. Getting that pair backwards mirrors the distribution
        // about pi/4, which this comparison catches and a self-consistency check on the CDF alone would not.
        const std::vector<vec2> parameters = {make_vec2(2.770f, 1.172f), make_vec2(1.101f, 1.930f), make_vec2(3.326f, 3.326f)};

        for (const vec2 &parameter: parameters) {
            const float mu = parameter.x;
            const float nu = parameter.y;

            std::minstd_rand0 generator(17);
            constexpr int sample_count = 40000;
            std::vector<float> samples(sample_count);
            for (int i = 0; i < sample_count; i++) {
                samples.at(i) = sample_Beta_distribution(mu, nu, &generator);
            }
            std::sort(samples.begin(), samples.end());

            // Kolmogorov-Smirnov style comparison: the largest gap between the empirical and the analytic CDF.
            float worst_deviation = 0.f;
            for (int i = 0; i < sample_count; i++) {
                const float empirical = float(i + 1) / float(sample_count);
                const float analytic = evaluate_Beta_distribution_CDF(samples.at(i), mu, nu);
                worst_deviation = std::max(worst_deviation, std::fabs(empirical - analytic));
            }
            DOCTEST_INFO("mu=" << mu << " nu=" << nu << " worst CDF deviation=" << worst_deviation);
            DOCTEST_CHECK(worst_deviation < 0.02f);
        }
    }

    SUBCASE("Beta CDF is bounded, monotonic and invertible") {
        const float mu = 2.770f;
        const float nu = 1.172f;

        DOCTEST_CHECK(evaluate_Beta_distribution_CDF(0.f, mu, nu) == doctest::Approx(0.f).epsilon(1e-5));
        DOCTEST_CHECK(evaluate_Beta_distribution_CDF(0.5f * PI_F, mu, nu) == doctest::Approx(1.f).epsilon(1e-5));

        float previous = -1.f;
        for (int i = 0; i <= 40; i++) {
            const float theta = 0.5f * PI_F * float(i) / 40.f;
            const float cdf = evaluate_Beta_distribution_CDF(theta, mu, nu);
            DOCTEST_CHECK(cdf >= previous - 1e-6f);
            DOCTEST_CHECK(cdf >= -1e-6f);
            DOCTEST_CHECK(cdf <= 1.f + 1e-6f);
            previous = cdf;
        }

        // Round trip: inverting a probability and re-evaluating must return the same probability.
        for (int i = 1; i < 20; i++) {
            const float probability = float(i) / 20.f;
            const float theta = invert_Beta_distribution_CDF(probability, mu, nu);
            DOCTEST_CHECK(theta >= 0.f);
            DOCTEST_CHECK(theta <= 0.5f * PI_F);
            DOCTEST_CHECK(evaluate_Beta_distribution_CDF(theta, mu, nu) == doctest::Approx(probability).epsilon(1e-3));
        }

        capture_cerr capture;
        DOCTEST_CHECK_THROWS(static_cast<void>(evaluate_Beta_distribution_CDF(0.5f, -1.f, 1.f)));
        DOCTEST_CHECK_THROWS(static_cast<void>(invert_Beta_distribution_CDF(1.5f, 1.f, 1.f)));
    }

    SUBCASE("Ellipsoidal azimuth CDF matches the distribution sample_ellipsoidal_azimuth() draws") {
        // The sampler draws the ellipse parameter t uniformly and returns the polar angle of that boundary
        // point, which is NOT uniform along the perimeter. The CDF therefore has to invert the sampler's own
        // mapping; integrating the ellipsoidal density instead would disagree with what is actually drawn.
        const float eccentricity = 0.7f;
        const float rotation_degrees = 35.f;

        std::minstd_rand0 generator(29);
        constexpr int sample_count = 40000;
        std::vector<float> cumulative(sample_count);
        for (int i = 0; i < sample_count; i++) {
            const float phi = sample_ellipsoidal_azimuth(eccentricity, rotation_degrees, &generator);
            cumulative.at(i) = evaluate_ellipsoidal_azimuth_CDF(phi, eccentricity, rotation_degrees);
        }
        std::sort(cumulative.begin(), cumulative.end());

        // Applying a distribution's own CDF to its own samples must give a uniform variate on [0,1].
        float worst_deviation = 0.f;
        for (int i = 0; i < sample_count; i++) {
            const float empirical = float(i + 1) / float(sample_count);
            worst_deviation = std::max(worst_deviation, std::fabs(empirical - cumulative.at(i)));
        }
        DOCTEST_INFO("worst ellipsoidal CDF deviation=" << worst_deviation);
        DOCTEST_CHECK(worst_deviation < 0.02f);
    }

    SUBCASE("Ellipsoidal azimuth CDF round trip") {
        const float eccentricity = 0.5f;
        const float rotation_degrees = 20.f;

        for (int i = 0; i < 20; i++) {
            const float probability = float(i) / 20.f;
            const float phi = invert_ellipsoidal_azimuth_CDF(probability, eccentricity, rotation_degrees);
            DOCTEST_CHECK(phi >= 0.f);
            DOCTEST_CHECK(phi < 2.f * PI_F + 1e-5f);
            DOCTEST_CHECK(evaluate_ellipsoidal_azimuth_CDF(phi, eccentricity, rotation_degrees) == doctest::Approx(probability).epsilon(1e-3));
        }

        // A circular distribution (e=0) is the degenerate case where the parameter and the polar angle agree.
        DOCTEST_CHECK(invert_ellipsoidal_azimuth_CDF(0.25f, 0.f, 0.f) == doctest::Approx(0.5f * PI_F).epsilon(1e-4));

        capture_cerr capture;
        DOCTEST_CHECK_THROWS(static_cast<void>(evaluate_ellipsoidal_azimuth_CDF(0.f, 1.5f, 0.f)));
        DOCTEST_CHECK_THROWS(static_cast<void>(invert_ellipsoidal_azimuth_CDF(-0.1f, 0.5f, 0.f)));
    }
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

//! Build a row-major pixel-to-primitive map (UUID+1 per pixel, 0 for none) from rectangular pixel blocks
/**
 * \param[in] resolution Image dimensions in pixels.
 * \param[in] blocks Each block is (UUID, xmin, xmax, ymin, ymax) with inclusive pixel bounds and y measured from the top of the image.
 */
static std::vector<uint> buildTestPixelMap(const int2 &resolution, const std::vector<std::array<uint, 5>> &blocks) {
    std::vector<uint> pixel_UUIDs(size_t(resolution.x) * size_t(resolution.y), 0);
    for (const auto &block: blocks) {
        for (uint j = block[3]; j <= block[4]; j++) {
            for (uint i = block[1]; i <= block[2]; i++) {
                pixel_UUIDs.at(size_t(j) * size_t(resolution.x) + size_t(i)) = block[0] + 1;
            }
        }
    }
    return pixel_UUIDs;
}

TEST_CASE("annotation label bounding boxes from a pixel-to-primitive map") {

    Context context;
    const uint UUID_a = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));
    const uint UUID_b = context.addPatch(make_vec3(2, 0, 0), make_vec2(1, 1));
    const uint UUID_c = context.addPatch(make_vec3(4, 0, 0), make_vec2(1, 1));
    const uint UUID_unlabeled = context.addPatch(make_vec3(6, 0, 0), make_vec2(1, 1));

    // Two primitives sharing a label value are one object; a different value is a different object
    context.setPrimitiveData(UUID_a, "fruit", uint(1));
    context.setPrimitiveData(UUID_b, "fruit", uint(1));
    context.setPrimitiveData(UUID_c, "fruit", uint(2));

    const int2 resolution = make_int2(20, 10);
    const std::vector<uint> pixel_UUIDs = buildTestPixelMap(resolution, {{UUID_a, 2, 5, 1, 3}, {UUID_b, 6, 9, 2, 4}, {UUID_c, 14, 17, 6, 8}, {UUID_unlabeled, 0, 19, 9, 9}});

    SUBCASE("one box per label value, in image coordinates") {
        const std::vector<annotation::YOLOBox> boxes = annotation::labelBoundingBoxes(&context, pixel_UUIDs, resolution, {"fruit"}, {3}, false);
        DOCTEST_REQUIRE(boxes.size() == 2);

        // Label value 1 spans both of its primitives: pixel columns 2 to 9 and rows 1 to 4. The box encloses those pixels whole, so it runs from the left edge of column 2 to the right edge of column 9 (x from 2 to
        // 10) and from the top edge of row 1 to the bottom edge of row 4 (y from 1 to 5).
        DOCTEST_CHECK(boxes.at(0).class_ID == 3);
        DOCTEST_CHECK(boxes.at(0).center.x == doctest::Approx(6.f / 20.f));
        DOCTEST_CHECK(boxes.at(0).center.y == doctest::Approx(3.f / 10.f));
        DOCTEST_CHECK(boxes.at(0).size.x == doctest::Approx(8.f / 20.f));
        DOCTEST_CHECK(boxes.at(0).size.y == doctest::Approx(4.f / 10.f));

        // Label value 2: columns 14 to 17 and rows 6 to 8, measured from the top of the image
        DOCTEST_CHECK(boxes.at(1).center.x == doctest::Approx(16.f / 20.f));
        DOCTEST_CHECK(boxes.at(1).center.y == doctest::Approx(7.5f / 10.f));
        DOCTEST_CHECK(boxes.at(1).size.x == doctest::Approx(4.f / 20.f));
        DOCTEST_CHECK(boxes.at(1).size.y == doctest::Approx(3.f / 10.f));
    }

    SUBCASE("an object covering a single pixel has a box one pixel in size") {
        const std::vector<uint> single_pixel_map = buildTestPixelMap(resolution, {{UUID_c, 3, 3, 2, 2}});
        const std::vector<annotation::YOLOBox> boxes = annotation::labelBoundingBoxes(&context, single_pixel_map, resolution, {"fruit"}, {0}, false);
        DOCTEST_REQUIRE(boxes.size() == 1);
        DOCTEST_CHECK(boxes.at(0).center.x == doctest::Approx(3.5f / 20.f));
        DOCTEST_CHECK(boxes.at(0).center.y == doctest::Approx(2.5f / 10.f));
        DOCTEST_CHECK(boxes.at(0).size.x == doctest::Approx(1.f / 20.f));
        DOCTEST_CHECK(boxes.at(0).size.y == doctest::Approx(1.f / 10.f));
    }

    SUBCASE("labels of type int are accepted and other types are ignored") {
        context.setPrimitiveData(UUID_a, "stem", int(7));
        context.setPrimitiveData(UUID_c, "weight", 1.5f);
        DOCTEST_CHECK(annotation::labelBoundingBoxes(&context, pixel_UUIDs, resolution, {"stem"}, {0}, false).size() == 1);
        DOCTEST_CHECK(annotation::labelBoundingBoxes(&context, pixel_UUIDs, resolution, {"weight"}, {0}, false).empty());
    }

    SUBCASE("labels read from object data") {
        const uint objID = context.addPolymeshObject({UUID_b, UUID_c});
        context.setObjectData(objID, "plant", uint(5));
        const std::vector<annotation::YOLOBox> boxes = annotation::labelBoundingBoxes(&context, pixel_UUIDs, resolution, {"plant"}, {1}, true);
        DOCTEST_REQUIRE(boxes.size() == 1);
        // The object spans primitives b and c: pixel columns 6 to 17 and rows 2 to 8
        DOCTEST_CHECK(boxes.at(0).class_ID == 1);
        DOCTEST_CHECK(boxes.at(0).center.x == doctest::Approx(12.f / 20.f));
        DOCTEST_CHECK(boxes.at(0).size.y == doctest::Approx(7.f / 10.f));
        // The same label is not found when it is looked up as primitive data
        DOCTEST_CHECK(annotation::labelBoundingBoxes(&context, pixel_UUIDs, resolution, {"plant"}, {1}, false).empty());
    }

    SUBCASE("written files") {
        const std::filesystem::path output_directory = std::filesystem::temp_directory_path() / "helios_annotation_bbox_test";
        std::filesystem::create_directories(output_directory);
        const std::string image_path = output_directory.string() + "/";

        annotation::writeLabelBoundingBoxes(&context, pixel_UUIDs, resolution, {"fruit"}, {3}, "render.jpeg", "classes.txt", image_path, false, "test");

        std::ifstream box_file(output_directory / "render.txt");
        DOCTEST_REQUIRE(box_file.is_open());
        std::string line;
        std::vector<std::string> lines;
        while (std::getline(box_file, line)) {
            lines.push_back(line);
        }
        DOCTEST_REQUIRE(lines.size() == 2);
        DOCTEST_CHECK(lines.at(0) == "3 0.300000 0.300000 0.400000 0.400000");
        DOCTEST_CHECK(lines.at(1) == "3 0.800000 0.750000 0.200000 0.300000");

        std::ifstream classes_file(output_directory / "classes.txt");
        DOCTEST_REQUIRE(classes_file.is_open());
        std::getline(classes_file, line);
        DOCTEST_CHECK(line == "3 fruit");

        box_file.close();
        classes_file.close();
        std::filesystem::remove_all(output_directory);
    }

    SUBCASE("invalid arguments") {
        DOCTEST_CHECK(annotationCallThrows([&] { static_cast<void>(annotation::labelBoundingBoxes(&context, pixel_UUIDs, resolution, {"fruit", "stem"}, {0}, false)); }));
        DOCTEST_CHECK(annotationCallThrows([&] { static_cast<void>(annotation::labelBoundingBoxes(&context, pixel_UUIDs, make_int2(20, 11), {"fruit"}, {0}, false)); }));

        // A directory beneath a regular file cannot be created on any platform. A missing directory at the filesystem root is not a
        // portable stand-in: on Windows it resolves to the root of the current drive, where it is simply created.
        const std::filesystem::path blocking_file = std::filesystem::temp_directory_path() / "helios_annotation_bbox_test_blocking_file";
        std::ofstream(blocking_file) << "not a directory";
        const std::string unwritable_image_path = (blocking_file / "output").string() + "/";
        DOCTEST_CHECK(annotationCallThrows([&] { annotation::writeLabelBoundingBoxes(&context, pixel_UUIDs, resolution, {"fruit"}, {0}, "render.jpeg", "classes.txt", unwritable_image_path, false, "test"); }));
        std::filesystem::remove(blocking_file);
    }
}

TEST_CASE("annotation segmentation masks from a pixel-to-primitive map") {

    Context context;
    const uint UUID_a = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));
    const uint UUID_b = context.addPatch(make_vec3(2, 0, 0), make_vec2(1, 1));
    const uint UUID_c = context.addPatch(make_vec3(4, 0, 0), make_vec2(1, 1));

    context.setPrimitiveData(UUID_a, "leaf", uint(1));
    context.setPrimitiveData(UUID_b, "leaf", uint(1));
    context.setPrimitiveData(UUID_c, "leaf", uint(2));
    context.setPrimitiveData(UUID_a, "temperature", 300.f);
    context.setPrimitiveData(UUID_b, "temperature", 310.f);
    context.setPrimitiveData(UUID_c, "temperature", 320.f);

    const std::filesystem::path output_directory = std::filesystem::temp_directory_path() / "helios_annotation_mask_test";
    std::filesystem::create_directories(output_directory);
    const std::string image_file = (output_directory / "render.jpeg").string();
    const std::string json_file = (output_directory / "masks.json").string();
    {
        std::ofstream placeholder_image(image_file);
        placeholder_image << "placeholder";
    }

    const int2 resolution = make_int2(24, 12);

    auto readAnnotations = [&json_file]() {
        std::ifstream json_stream(json_file);
        nlohmann::json coco_json;
        json_stream >> coco_json;
        return coco_json;
    };

    SUBCASE("one annotation per connected region") {
        // Label value 1 appears as two separate regions (its two primitives do not touch), label value 2 as one
        const std::vector<uint> pixel_UUIDs = buildTestPixelMap(resolution, {{UUID_a, 1, 5, 1, 4}, {UUID_b, 9, 14, 2, 6}, {UUID_c, 17, 22, 5, 10}});

        annotation::writeLabelSegmentationMasks(&context, pixel_UUIDs, resolution, {"leaf"}, {4}, json_file, image_file, {"temperature"}, false, false, "test");

        const nlohmann::json coco_json = readAnnotations();
        DOCTEST_REQUIRE(coco_json["images"].size() == 1);
        DOCTEST_CHECK(coco_json["images"][0]["file_name"] == "render.jpeg");
        DOCTEST_CHECK(coco_json["images"][0]["width"] == 24);
        DOCTEST_CHECK(coco_json["images"][0]["height"] == 12);
        DOCTEST_REQUIRE(coco_json["categories"].size() == 1);
        DOCTEST_CHECK(coco_json["categories"][0]["id"] == 4);
        DOCTEST_CHECK(coco_json["categories"][0]["name"] == "leaf");

        DOCTEST_REQUIRE(coco_json["annotations"].size() == 3);
        const auto &first = coco_json["annotations"][0];
        DOCTEST_CHECK(first["category_id"] == 4);
        DOCTEST_CHECK(first["bbox"] == nlohmann::json({1, 1, 5, 4}));
        DOCTEST_CHECK(first["area"] == 20);
        DOCTEST_CHECK(first["attributes"]["temperature"].get<double>() == doctest::Approx(300.0));
        DOCTEST_CHECK(first["segmentation"][0].size() >= 6);

        const auto &second = coco_json["annotations"][1];
        DOCTEST_CHECK(second["bbox"] == nlohmann::json({9, 2, 6, 5}));
        DOCTEST_CHECK(second["area"] == 30);
        DOCTEST_CHECK(second["attributes"]["temperature"].get<double>() == doctest::Approx(310.0));

        const auto &third = coco_json["annotations"][2];
        DOCTEST_CHECK(third["bbox"] == nlohmann::json({17, 5, 6, 6}));
        DOCTEST_CHECK(third["attributes"]["temperature"].get<double>() == doctest::Approx(320.0));

        // Annotation IDs are unique
        DOCTEST_CHECK(first["id"] != second["id"]);
        DOCTEST_CHECK(second["id"] != third["id"]);
    }

    SUBCASE("attributes stay paired with their mask when a region is too small to outline") {
        // Primitive a covers a single pixel, which cannot be traced to a polygon and so produces no annotation. It is scanned before primitive c's region. The one annotation written must carry the attribute
        // value of its own pixels (320), not that of the dropped region (300).
        const std::vector<uint> pixel_UUIDs = buildTestPixelMap(resolution, {{UUID_a, 0, 0, 0, 0}, {UUID_c, 10, 15, 4, 9}});

        annotation::writeLabelSegmentationMasks(&context, pixel_UUIDs, resolution, {"leaf"}, {0}, json_file, image_file, {"temperature"}, false, false, "test");

        const nlohmann::json coco_json = readAnnotations();
        DOCTEST_REQUIRE(coco_json["annotations"].size() == 1);
        DOCTEST_CHECK(coco_json["annotations"][0]["area"] == 36);
        DOCTEST_CHECK(coco_json["annotations"][0]["attributes"]["temperature"].get<double>() == doctest::Approx(320.0));
    }

    SUBCASE("appending adds a second image and keeps annotation IDs unique") {
        const std::vector<uint> pixel_UUIDs = buildTestPixelMap(resolution, {{UUID_a, 1, 5, 1, 4}});
        const std::string second_image_file = (output_directory / "render2.jpeg").string();
        {
            std::ofstream placeholder_image(second_image_file);
            placeholder_image << "placeholder";
        }

        annotation::writeLabelSegmentationMasks(&context, pixel_UUIDs, resolution, {"leaf"}, {4}, json_file, image_file, {}, false, false, "test");
        annotation::writeLabelSegmentationMasks(&context, pixel_UUIDs, resolution, {"leaf"}, {4}, json_file, second_image_file, {}, true, false, "test");

        const nlohmann::json coco_json = readAnnotations();
        DOCTEST_CHECK(coco_json["images"].size() == 2);
        DOCTEST_CHECK(coco_json["categories"].size() == 1);
        DOCTEST_REQUIRE(coco_json["annotations"].size() == 2);
        DOCTEST_CHECK(coco_json["annotations"][0]["id"] != coco_json["annotations"][1]["id"]);
        DOCTEST_CHECK(coco_json["annotations"][0]["image_id"] != coco_json["annotations"][1]["image_id"]);
        DOCTEST_CHECK(!coco_json["annotations"][0].contains("attributes"));
    }

    SUBCASE("appending to a file that cannot be read as a COCO document is refused and leaves it untouched") {
        // An existing file that failed to parse used to be treated as empty, so the write that followed replaced
        // everything it held with the new image alone.
        const std::vector<uint> pixel_UUIDs = buildTestPixelMap(resolution, {{UUID_a, 1, 5, 1, 4}});
        auto readFileContents = [&json_file]() {
            std::ifstream json_stream(json_file);
            std::stringstream contents;
            contents << json_stream.rdbuf();
            return contents.str();
        };

        const std::string truncated_document = "{\"images\": [{\"id\": 0, \"file_name\": \"earlier.jpeg\"";
        {
            std::ofstream damaged_file(json_file);
            damaged_file << truncated_document;
        }
        DOCTEST_CHECK(annotationCallThrows([&] { annotation::writeLabelSegmentationMasks(&context, pixel_UUIDs, resolution, {"leaf"}, {4}, json_file, image_file, {}, true, false, "test"); }));
        DOCTEST_CHECK(readFileContents() == truncated_document);

        const std::string not_an_object = "[1, 2, 3]";
        {
            std::ofstream array_file(json_file);
            array_file << not_an_object;
        }
        DOCTEST_CHECK(annotationCallThrows([&] { annotation::writeLabelSegmentationMasks(&context, pixel_UUIDs, resolution, {"leaf"}, {4}, json_file, image_file, {}, true, false, "test"); }));
        DOCTEST_CHECK(readFileContents() == not_an_object);

        // A file with nothing in it holds nothing to lose, so appending to it starts a new document
        {
            std::ofstream empty_file(json_file);
        }
        DOCTEST_CHECK_NOTHROW(annotation::writeLabelSegmentationMasks(&context, pixel_UUIDs, resolution, {"leaf"}, {4}, json_file, image_file, {}, true, false, "test"));
        DOCTEST_CHECK(readAnnotations()["images"].size() == 1);

        // Without appending, an unreadable file is simply replaced
        {
            std::ofstream damaged_file(json_file);
            damaged_file << truncated_document;
        }
        DOCTEST_CHECK_NOTHROW(annotation::writeLabelSegmentationMasks(&context, pixel_UUIDs, resolution, {"leaf"}, {4}, json_file, image_file, {}, false, false, "test"));
        DOCTEST_CHECK(readAnnotations()["images"].size() == 1);
    }

    SUBCASE("labels read from object data, with a .json extension added") {
        const uint objID = context.addPolymeshObject({UUID_a, UUID_b});
        context.setObjectData(objID, "plant", uint(9));
        // The two primitives of the object touch, so the object is one region
        const std::vector<uint> pixel_UUIDs = buildTestPixelMap(resolution, {{UUID_a, 1, 5, 1, 4}, {UUID_b, 6, 10, 1, 4}});

        annotation::writeLabelSegmentationMasks(&context, pixel_UUIDs, resolution, {"plant"}, {2}, (output_directory / "masks").string(), image_file, {}, false, true, "test");

        const nlohmann::json coco_json = readAnnotations();
        DOCTEST_REQUIRE(coco_json["annotations"].size() == 1);
        DOCTEST_CHECK(coco_json["annotations"][0]["category_id"] == 2);
        DOCTEST_CHECK(coco_json["annotations"][0]["area"] == 40);
    }

    SUBCASE("invalid arguments") {
        const std::vector<uint> pixel_UUIDs = buildTestPixelMap(resolution, {{UUID_a, 1, 5, 1, 4}});
        DOCTEST_CHECK(annotationCallThrows([&] { annotation::writeLabelSegmentationMasks(&context, pixel_UUIDs, resolution, {"leaf"}, {0}, json_file, (output_directory / "missing.jpeg").string(), {}, false, false, "test"); }));
        DOCTEST_CHECK(annotationCallThrows([&] { annotation::writeLabelSegmentationMasks(&context, pixel_UUIDs, resolution, {"leaf"}, {0, 1}, json_file, image_file, {}, false, false, "test"); }));
        DOCTEST_CHECK(annotationCallThrows([&] { annotation::writeLabelSegmentationMasks(&context, pixel_UUIDs, make_int2(3, 3), {"leaf"}, {0}, json_file, image_file, {}, false, false, "test"); }));

        std::string warnings;
        {
            capture_cerr capture;
            // A data label that exists nowhere in the Context is reported but is not an error
            annotation::writeLabelSegmentationMasks(&context, pixel_UUIDs, resolution, {"no_such_label"}, {0}, json_file, image_file, {}, false, false, "test");
            warnings = capture.get_captured_output();
        }
        DOCTEST_CHECK(warnings.find("no_such_label") != std::string::npos);
        DOCTEST_CHECK(readAnnotations()["annotations"].empty());
    }

    std::filesystem::remove_all(output_directory);
}

DOCTEST_TEST_CASE("classMapAreaFractions follows the texel convention of the radiation model") {
    // A 3 x 3 class map, rows from the top. Column i covers i/2 <= u < (i+1)/2 and row j covers 1 - (j+1)/2 < v <= 1 - j/2; the last column
    // and row are reached only at u = 1 and v = 0. So the whole square covers the top-left four texels, a quarter each.
    const std::vector<uint16_t> classes = {1, 2, 0, 2, 0, 0, 0, 0, 0};
    const int2 resolution = make_int2(3, 3);
    const std::vector<std::pair<uint16_t, float>> whole = classMapAreaFractions(classes, resolution, {make_vec2(0, 0), make_vec2(1, 0), make_vec2(1, 1), make_vec2(0, 1)});
    DOCTEST_REQUIRE(whole.size() == 2);
    DOCTEST_CHECK(whole[0].first == 1);
    DOCTEST_CHECK(whole[0].second == doctest::Approx(1.f / 3.f));
    DOCTEST_CHECK(whole[1].first == 2);
    DOCTEST_CHECK(whole[1].second == doctest::Approx(2.f / 3.f));
    // A triangle inside the transparent texel at row 1, column 1 covers no class
    DOCTEST_CHECK(classMapAreaFractions(classes, resolution, {make_vec2(0.6f, 0.1f), make_vec2(0.9f, 0.1f), make_vec2(0.9f, 0.4f)}).empty());
    // A triangle touching a class only along its edge covers none of it
    DOCTEST_CHECK(classMapAreaFractions(classes, resolution, {make_vec2(0.5f, 0.1f), make_vec2(0.9f, 0.1f), make_vec2(0.9f, 0.5f)}).empty());
}

DOCTEST_TEST_CASE("coversClassMap tells whether classMapAreaFractions finds a class, without measuring every texel") {
    const std::vector<uint16_t> classes = {1, 2, 0, 2, 0, 0, 0, 0, 0};
    const int2 resolution = make_int2(3, 3);
    DOCTEST_CHECK(coversClassMap(classes, resolution, {make_vec2(0, 0), make_vec2(1, 0), make_vec2(1, 1), make_vec2(0, 1)}));
    // Inside a transparent texel, and touching a class only along its edge
    DOCTEST_CHECK_FALSE(coversClassMap(classes, resolution, {make_vec2(0.6f, 0.1f), make_vec2(0.9f, 0.1f), make_vec2(0.9f, 0.4f)}));
    DOCTEST_CHECK_FALSE(coversClassMap(classes, resolution, {make_vec2(0.5f, 0.1f), make_vec2(0.9f, 0.1f), make_vec2(0.9f, 0.5f)}));

    SUBCASE("agrees with classMapAreaFractions for triangles anywhere on a map that is mostly transparent") {
        const int2 size = make_int2(12, 9);
        std::minstd_rand0 generator(7);
        helios::uniform_real_distribution<float> uniform(0.f, 1.f);
        std::vector<uint16_t> sparse_classes(size_t(size.x) * size.y);
        for (uint16_t &texel_class: sparse_classes) {
            texel_class = uniform(generator) < 0.15f ? 3 : 0;
        }
        int covering = 0;
        int mismatches = 0;
        const int triangle_count = 2000;
        for (int i = 0; i < triangle_count; i++) {
            const vec2 corner = make_vec2(uniform(generator), uniform(generator));
            std::vector<vec2> uv = {corner};
            for (int j = 0; j < 2; j++) {
                uv.push_back(corner + make_vec2(0.3f * uniform(generator) - 0.15f, 0.3f * uniform(generator) - 0.15f));
            }
            const bool covers = coversClassMap(sparse_classes, size, uv);
            covering += covers;
            mismatches += covers == classMapAreaFractions(sparse_classes, size, uv).empty();
        }
        DOCTEST_CHECK(mismatches == 0);
        DOCTEST_CHECK(covering > triangle_count / 10); // both answers occur
        DOCTEST_CHECK(covering < 9 * triangle_count / 10);
    }

    SUBCASE("its cost does not depend on the number of texels covered") {
        const int size = 512;
        const std::vector<uint16_t> solid_classes(size_t(size) * size, 1);
        const std::vector<vec2> whole = {make_vec2(0, 0), make_vec2(1, 0), make_vec2(1, 1), make_vec2(0, 1)};
        const int call_count = 200;
        int covering = 0;
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < call_count; i++) {
            covering += coversClassMap(solid_classes, make_int2(size, size), whole);
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        DOCTEST_CHECK(covering == call_count);
        DOCTEST_CHECK_MESSAGE(seconds < 1., call_count << " calls took " << seconds << " s");
    }
}

namespace {
    //! Write a uniform RGB normal-map image of the given size with every texel set to (r, g, b) in 0-255
    std::string writeUniformNormalMapImage(const std::string &name, uint width, uint height, int r, int g, int b) {
        const std::string file = (std::filesystem::temp_directory_path() / name).string();
        std::vector<RGBAcolor> pixels(size_t(width) * height, make_RGBAcolor(float(r) / 255.f, float(g) / 255.f, float(b) / 255.f, 1.f));
        writePNG(file, width, height, pixels);
        return file;
    }
} // namespace

TEST_CASE("decodeNormalMapImage decodes tangent-space normal maps") {
    SUBCASE("channels decode as 2c-1 and are renormalized") {
        const std::string file = writeUniformNormalMapImage("helios_test_nm_tilt_x.png", 4, 3, 218, 128, 218);
        const NormalMapTexels texels = decodeNormalMapImage(file, NORMAL_MAP_TANGENT_SPACE, 1.f, false);
        DOCTEST_CHECK(texels.resolution.x == 4);
        DOCTEST_CHECK(texels.resolution.y == 3);
        DOCTEST_CHECK(texels.getMemoryBytes() == 4 * 3 * 2 * sizeof(int16_t));
        const vec3 expected = normalize(make_vec3(2.f * 218.f / 255.f - 1.f, 2.f * 128.f / 255.f - 1.f, 2.f * 218.f / 255.f - 1.f));
        const vec3 n = texels.getNormal(2, 1);
        DOCTEST_CHECK(n.x == doctest::Approx(expected.x).epsilon(1e-4));
        DOCTEST_CHECK(n.y == doctest::Approx(expected.y).epsilon(1e-3));
        DOCTEST_CHECK(n.z == doctest::Approx(expected.z).epsilon(1e-4));
        DOCTEST_CHECK(n.magnitude() == doctest::Approx(1.f).epsilon(1e-5));
        std::filesystem::remove(file);
    }

    SUBCASE("flip_green negates y and strength scales the tilt") {
        const std::string file = writeUniformNormalMapImage("helios_test_nm_tilt_y.png", 2, 2, 128, 218, 218);
        const vec3 plain = decodeNormalMapImage(file, NORMAL_MAP_TANGENT_SPACE, 1.f, false).getNormal(0, 0);
        const vec3 flipped = decodeNormalMapImage(file, NORMAL_MAP_TANGENT_SPACE, 1.f, true).getNormal(0, 0);
        const vec3 strong = decodeNormalMapImage(file, NORMAL_MAP_TANGENT_SPACE, 2.f, false).getNormal(0, 0);
        DOCTEST_CHECK(plain.y > 0.5f);
        DOCTEST_CHECK(flipped.y == doctest::Approx(-plain.y).epsilon(1e-4));
        const vec3 expected_strong = normalize(make_vec3(2.f * plain.x, 2.f * plain.y, plain.z));
        DOCTEST_CHECK(strong.y == doctest::Approx(expected_strong.y).epsilon(1e-4));
        DOCTEST_CHECK(strong.z == doctest::Approx(expected_strong.z).epsilon(1e-4));
        std::filesystem::remove(file);
    }

    SUBCASE("a grayscale image is rejected as a normal map") {
        const std::string file = writeUniformNormalMapImage("helios_test_nm_gray.png", 3, 3, 100, 100, 100);
        DOCTEST_CHECK_THROWS((void) decodeNormalMapImage(file, NORMAL_MAP_TANGENT_SPACE, 1.f, false));
        std::filesystem::remove(file);
    }

    SUBCASE("invalid arguments are rejected") {
        const std::string file = writeUniformNormalMapImage("helios_test_nm_args.png", 2, 2, 128, 128, 255);
        DOCTEST_CHECK_THROWS((void) decodeNormalMapImage(file, NORMAL_MAP_TANGENT_SPACE, 0.f, false));
        DOCTEST_CHECK_THROWS((void) decodeNormalMapImage(file, NORMAL_MAP_TANGENT_SPACE, std::nanf(""), false));
        DOCTEST_CHECK_THROWS((void) decodeNormalMapImage(file, NORMAL_MAP_BUMP, 1.f, true));
        DOCTEST_CHECK_THROWS((void) decodeNormalMapImage(file, NORMAL_MAP_NONE, 1.f, false));
        DOCTEST_CHECK_THROWS((void) decodeNormalMapImage("lib/images/missing_normal_map.png", NORMAL_MAP_TANGENT_SPACE, 1.f, false));
        std::filesystem::remove(file);
    }

    SUBCASE("a JPEG normal map decodes") {
        const std::string file = (std::filesystem::temp_directory_path() / "helios_test_nm.jpg").string();
        std::vector<RGBcolor> pixels(16 * 16, make_RGBcolor(128.f / 255.f, 128.f / 255.f, 1.f));
        writeJPEG(file, 16, 16, pixels);
        const vec3 n = decodeNormalMapImage(file, NORMAL_MAP_TANGENT_SPACE, 1.f, false).getNormal(8, 8);
        DOCTEST_CHECK(n.z > 0.999f);
        std::filesystem::remove(file);
    }
}

TEST_CASE("decodeNormalMapImage derives normals from bump maps") {
    // A 16-bit ramp rising by a per column to the right, and one rising toward the top of the image
    const uint W = 8, H = 6;
    const float a = 1000.f / 65535.f;
    std::vector<uint16_t> ramp_right(W * H), ramp_up(W * H);
    for (uint row = 0; row < H; row++) {
        for (uint column = 0; column < W; column++) {
            ramp_right[row * W + column] = uint16_t(1000 * column);
            ramp_up[row * W + column] = uint16_t(1000 * (H - 1 - row));
        }
    }
    const std::string right_file = (std::filesystem::temp_directory_path() / "helios_test_bump_right.png").string();
    const std::string up_file = (std::filesystem::temp_directory_path() / "helios_test_bump_up.png").string();
    writePNGSingleChannel(right_file, W, H, ramp_right, 16);
    writePNGSingleChannel(up_file, W, H, ramp_up, 16);

    const float strength = 50.f;
    const NormalMapTexels right = decodeNormalMapImage(right_file, NORMAL_MAP_BUMP, strength, false);
    const NormalMapTexels up = decodeNormalMapImage(up_file, NORMAL_MAP_BUMP, strength, false);
    const vec3 expected = normalize(make_vec3(-strength * a, 0.f, 1.f));
    // Interior texels see the full ramp; a surface rising to the right faces left (-x), one rising toward the top faces down the image (-y)
    const vec3 n_right = right.getNormal(3, 2);
    const vec3 n_up = up.getNormal(3, 2);
    DOCTEST_CHECK(n_right.x == doctest::Approx(expected.x).epsilon(1e-3));
    DOCTEST_CHECK(std::fabs(n_right.y) < 1e-4f);
    DOCTEST_CHECK(n_up.y == doctest::Approx(expected.x).epsilon(1e-3));
    DOCTEST_CHECK(std::fabs(n_up.x) < 1e-4f);
    // At the border the edge texel is repeated, which halves the central difference
    const vec3 n_edge = right.getNormal(0, 2);
    DOCTEST_CHECK(n_edge.x == doctest::Approx(normalize(make_vec3(-0.5f * strength * a, 0.f, 1.f)).x).epsilon(1e-3));

    // An RGB image is read as luminance of the stored values
    std::vector<RGBAcolor> rgb(W * H);
    for (uint row = 0; row < H; row++) {
        for (uint column = 0; column < W; column++) {
            const float value = float(column * 30) / 255.f;
            rgb[row * W + column] = make_RGBAcolor(value, value, value, 1.f);
        }
    }
    const std::string rgb_file = (std::filesystem::temp_directory_path() / "helios_test_bump_rgb.png").string();
    writePNG(rgb_file, W, H, rgb);
    const vec3 n_rgb = decodeNormalMapImage(rgb_file, NORMAL_MAP_BUMP, 2.f, false).getNormal(3, 2);
    DOCTEST_CHECK(n_rgb.x == doctest::Approx(normalize(make_vec3(-2.f * 30.f / 255.f, 0.f, 1.f)).x).epsilon(1e-3));

    std::filesystem::remove(right_file);
    std::filesystem::remove(up_file);
    std::filesystem::remove(rgb_file);
}

TEST_CASE("NormalMapTexels sampling follows the mask texel convention") {
    // Two columns: left texels tilt toward -x, right texels toward +x; top row tilts toward +y, bottom row toward -y
    const uint W = 2, H = 2;
    std::vector<RGBAcolor> pixels(W * H);
    pixels[0] = make_RGBAcolor(37.f / 255.f, 218.f / 255.f, 200.f / 255.f, 1.f); // top-left
    pixels[1] = make_RGBAcolor(218.f / 255.f, 218.f / 255.f, 200.f / 255.f, 1.f); // top-right
    pixels[2] = make_RGBAcolor(37.f / 255.f, 37.f / 255.f, 200.f / 255.f, 1.f); // bottom-left
    pixels[3] = make_RGBAcolor(218.f / 255.f, 37.f / 255.f, 200.f / 255.f, 1.f); // bottom-right
    const std::string file = (std::filesystem::temp_directory_path() / "helios_test_nm_quadrants.png").string();
    writePNG(file, W, H, pixels);
    const NormalMapTexels texels = decodeNormalMapImage(file, NORMAL_MAP_TANGENT_SPACE, 1.f, false);

    // v = 1 is the top row; column floor((W-1)u), so u < 1 is the left column
    DOCTEST_CHECK(texels.sampleNearest(make_vec2(0.2f, 0.9f)).x < 0.f);
    DOCTEST_CHECK(texels.sampleNearest(make_vec2(0.2f, 0.9f)).y > 0.f); // row floor((H-1)(1-v)) = floor(0.1) = 0, the top row
    DOCTEST_CHECK(texels.sampleNearest(make_vec2(1.f, 1.f)).x > 0.f); // column floor(1) = 1, the right column
    DOCTEST_CHECK(texels.sampleNearest(make_vec2(1.f, 1.f)).y > 0.f);
    DOCTEST_CHECK(texels.sampleNearest(make_vec2(0.f, 0.f)).y < 0.f); // row floor(1) = 1, the bottom row

    // Bilinear sampling at a texel centre returns that texel, and halfway between centres blends them
    const vec3 centre = texels.sampleBilinear(make_vec2(0.5f, 0.5f)); // fx = fy = 0: centre of the top-left texel
    const vec3 top_left = texels.getNormal(0, 0);
    DOCTEST_CHECK(centre.x == doctest::Approx(top_left.x).epsilon(1e-4));
    DOCTEST_CHECK(centre.y == doctest::Approx(top_left.y).epsilon(1e-4));
    const vec3 between = texels.sampleBilinear(make_vec2(1.f, 0.5f)); // fx = 0.5, fy = 0: halfway between the two top texels
    DOCTEST_CHECK(std::fabs(between.x) < 1e-3f);
    std::filesystem::remove(file);
}

TEST_CASE("computeTangentFrame and applyTangentSpaceNormal") {
    vec3 dPdu, dPdv;
    // A unit square in the xy plane with u along +x and v along +y
    DOCTEST_CHECK(computeTangentFrame(make_vec3(0, 0, 0), make_vec3(2, 0, 0), make_vec3(2, 3, 0), make_vec2(0, 0), make_vec2(1, 0), make_vec2(1, 1), dPdu, dPdv));
    DOCTEST_CHECK(dPdu.x == doctest::Approx(2.f));
    DOCTEST_CHECK(std::fabs(dPdu.y) < 1e-6f);
    DOCTEST_CHECK(dPdv.y == doctest::Approx(3.f));
    DOCTEST_CHECK(std::fabs(dPdv.x) < 1e-6f);

    const vec3 tilt_u = normalize(make_vec3(0.5f, 0.f, 1.f));
    const vec3 shading = applyTangentSpaceNormal(tilt_u, dPdu, dPdv, make_vec3(0, 0, 1));
    DOCTEST_CHECK(shading.x == doctest::Approx(tilt_u.x).epsilon(1e-5));
    DOCTEST_CHECK(shading.z == doctest::Approx(tilt_u.z).epsilon(1e-5));

    // Mirrored u: dP/du points along -x
    DOCTEST_CHECK(computeTangentFrame(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(1, 1, 0), make_vec2(1, 0), make_vec2(0, 0), make_vec2(0, 1), dPdu, dPdv));
    DOCTEST_CHECK(dPdu.x == doctest::Approx(-1.f));
    DOCTEST_CHECK(dPdv.y == doctest::Approx(1.f));
    DOCTEST_CHECK(applyTangentSpaceNormal(tilt_u, dPdu, dPdv, make_vec3(0, 0, 1)).x < 0.f);

    // Texture coordinates rotated by 90 degrees: u runs along +y
    DOCTEST_CHECK(computeTangentFrame(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(1, 1, 0), make_vec2(0, 1), make_vec2(0, 0), make_vec2(1, 0), dPdu, dPdv));
    DOCTEST_CHECK(dPdu.y == doctest::Approx(1.f));
    DOCTEST_CHECK(dPdv.x == doctest::Approx(-1.f));

    // Collinear texture coordinates have no frame and leave the outputs unchanged
    const vec3 before = dPdu;
    DOCTEST_CHECK_FALSE(computeTangentFrame(make_vec3(0, 0, 0), make_vec3(1, 0, 0), make_vec3(1, 1, 0), make_vec2(0, 0), make_vec2(0.5f, 0.5f), make_vec2(1, 1), dPdu, dPdv));
    DOCTEST_CHECK(dPdu.y == doctest::Approx(before.y));

    // A tangent parallel to the normal leaves the normal unchanged
    const vec3 unchanged = applyTangentSpaceNormal(tilt_u, make_vec3(0, 0, 1), make_vec3(0, 1, 0), make_vec3(0, 0, 1));
    DOCTEST_CHECK(unchanged.z == doctest::Approx(1.f));
}

TEST_CASE("classifyBumpImage tells bump maps from normal maps") {
    const std::string normal_file = writeUniformNormalMapImage("helios_test_classify_normal.png", 4, 4, 140, 120, 250);
    const std::string gray_rgb_file = writeUniformNormalMapImage("helios_test_classify_gray.png", 4, 4, 90, 90, 90);
    const std::string colour_file = writeUniformNormalMapImage("helios_test_classify_colour.png", 4, 4, 250, 20, 20);
    const std::string gray_png = (std::filesystem::temp_directory_path() / "helios_test_classify_gray1.png").string();
    writePNGSingleChannel(gray_png, 4, 4, std::vector<uint16_t>(16, 30000), 16);
    DOCTEST_CHECK(classifyBumpImage(normal_file) == NORMAL_MAP_TANGENT_SPACE);
    DOCTEST_CHECK(classifyBumpImage(gray_rgb_file) == NORMAL_MAP_BUMP);
    DOCTEST_CHECK(classifyBumpImage(gray_png) == NORMAL_MAP_BUMP);
    DOCTEST_CHECK_THROWS((void) classifyBumpImage(colour_file));
    // A grayscale height map saved as an RGB JPEG, whose channels decode a step or so apart, is still a height map
    const std::string gray_jpeg = (std::filesystem::temp_directory_path() / "helios_test_classify_gray.jpg").string();
    std::vector<RGBcolor> ramp(32 * 32);
    for (size_t i = 0; i < ramp.size(); i++) {
        const float value = float(i % 32) / 31.f;
        ramp[i] = make_RGBcolor(value, value, value);
    }
    writeJPEG(gray_jpeg, 32, 32, ramp);
    DOCTEST_CHECK(classifyBumpImage(gray_jpeg) == NORMAL_MAP_BUMP);
    DOCTEST_CHECK_THROWS((void) decodeNormalMapImage(gray_jpeg, NORMAL_MAP_TANGENT_SPACE, 1.f, false));
    std::filesystem::remove(gray_jpeg);
    for (const auto &file: {normal_file, gray_rgb_file, colour_file, gray_png}) {
        std::filesystem::remove(file);
    }
}

TEST_CASE("Portable random distributions give the same sequence on every platform") {
    // The values here were computed independently of the implementation, from the published definitions of the two engines and
    // of each distribution. They do not depend on the standard library, so they hold on every platform.

    SUBCASE("uniform real numbers from std::minstd_rand0") {
        std::minstd_rand0 generator(1);
        helios::uniform_real_distribution<float> unit;
        DOCTEST_CHECK(unit(generator) == 0x1.0698p-17f);
        DOCTEST_CHECK(unit(generator) == 0x1.0d63bp-3f);
        DOCTEST_CHECK(unit(generator) == 0x1.82deb4p-1f);
        DOCTEST_CHECK(unit(generator) == 0x1.d5a862p-2f);

        std::minstd_rand0 generator_double(1);
        helios::uniform_real_distribution<double> unit_double;
        DOCTEST_CHECK(unit_double(generator_double) == 0x1.06990d63a8p-16);
        DOCTEST_CHECK(unit_double(generator_double) == 0x1.d5a8614b80db5p-1);
    }

    SUBCASE("uniform real numbers from std::mt19937") {
        std::mt19937 generator(1);
        helios::uniform_real_distribution<float> unit;
        DOCTEST_CHECK(unit(generator) == 0x1.ab07dp-2f);
        DOCTEST_CHECK(unit(generator) == 0x1.fe8f02p-1f);
        DOCTEST_CHECK(unit(generator) == 0x1.70ce6p-1f);

        std::mt19937 generator_double(1);
        helios::uniform_real_distribution<double> unit_double;
        DOCTEST_CHECK(unit_double(generator_double) == 0x1.ab07d097fd1ep-2);
    }

    SUBCASE("uniform integers") {
        std::minstd_rand0 minstd(1);
        helios::uniform_int_distribution<int> digit(0, 9);
        std::vector<int> digits;
        for (int i = 0; i < 8; i++) {
            digits.push_back(digit(minstd));
        }
        DOCTEST_CHECK(digits == std::vector<int>{0, 1, 7, 4, 5, 2, 0, 6});

        std::mt19937 mersenne(1);
        digits.clear();
        for (int i = 0; i < 8; i++) {
            digits.push_back(digit(mersenne));
        }
        DOCTEST_CHECK(digits == std::vector<int>{4, 9, 7, 9, 0, 1, 3, 9});

        // A range wider than one draw of the generator
        std::mt19937 wide_generator(1);
        helios::uniform_int_distribution<uint64_t> wide(1, (std::numeric_limits<uint64_t>::max) ());
        DOCTEST_CHECK(wide(wide_generator) == 7692698082559361260ULL);

        // A signed range: every value is reached, and none outside it
        std::mt19937 signed_generator(5);
        helios::uniform_int_distribution<int> around_zero(-3, 3);
        std::set<int> reached;
        for (int i = 0; i < 2000; i++) {
            reached.insert(around_zero(signed_generator));
        }
        DOCTEST_CHECK(reached == std::set<int>{-3, -2, -1, 0, 1, 2, 3});
    }

    SUBCASE("shuffle") {
        std::mt19937 generator(1);
        std::vector<int> order = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        helios::shuffle(order.begin(), order.end(), generator);
        DOCTEST_CHECK(order == std::vector<int>{3, 9, 2, 1, 7, 0, 6, 5, 8, 4});
    }

    SUBCASE("normal distribution") {
        std::minstd_rand0 generator(1);
        helios::normal_distribution<float> standard_normal;
        // Through a logarithm and a square root, so compared to within single-precision rounding
        DOCTEST_CHECK(standard_normal(generator) == doctest::Approx(0.10604089f).epsilon(1e-6));
        DOCTEST_CHECK(standard_normal(generator) == doctest::Approx(-1.3457154f).epsilon(1e-6));

        // reset() discards the value held over from the last pair
        std::minstd_rand0 generator_a(3), generator_b(3);
        helios::normal_distribution<float> normal_a, normal_b;
        const float first = normal_a(generator_a);
        DOCTEST_CHECK(normal_b(generator_b) == first);
        normal_a.reset();
        normal_b.reset();
        DOCTEST_CHECK(normal_a(generator_a) == normal_b(generator_b));
    }

    SUBCASE("each distribution has the moments it should") {
        const int sample_count = 200000;
        std::mt19937 generator(7);
        auto moments = [&](const std::function<double()> &sample) {
            double sum = 0, sum_squares = 0;
            for (int i = 0; i < sample_count; i++) {
                const double value = sample();
                sum += value;
                sum_squares += value * value;
            }
            const double mean = sum / sample_count;
            return std::make_pair(mean, sum_squares / sample_count - mean * mean);
        };

        helios::uniform_real_distribution<float> uniform(2.f, 5.f);
        float smallest = 5.f, largest = 2.f;
        const auto uniform_moments = moments([&] {
            const float value = uniform(generator);
            smallest = std::min(smallest, value);
            largest = std::max(largest, value);
            return double(value);
        });
        DOCTEST_CHECK(smallest >= 2.f);
        DOCTEST_CHECK(largest < 5.f);
        DOCTEST_CHECK(uniform_moments.first == doctest::Approx(3.5).epsilon(0.01));
        DOCTEST_CHECK(uniform_moments.second == doctest::Approx(0.75).epsilon(0.02));

        helios::normal_distribution<float> normal(10.f, 2.f);
        const auto normal_moments = moments([&] { return double(normal(generator)); });
        DOCTEST_CHECK(normal_moments.first == doctest::Approx(10.0).epsilon(0.005));
        DOCTEST_CHECK(normal_moments.second == doctest::Approx(4.0).epsilon(0.02));

        helios::weibull_distribution<float> weibull(2.f, 3.f); // mean 3*Gamma(1.5), variance 9*(1 - pi/4)
        const auto weibull_moments = moments([&] { return double(weibull(generator)); });
        DOCTEST_CHECK(weibull_moments.first == doctest::Approx(2.658681).epsilon(0.01));
        DOCTEST_CHECK(weibull_moments.second == doctest::Approx(1.931417).epsilon(0.03));

        helios::gamma_distribution<float> gamma(2.5f, 2.f); // mean alpha*beta, variance alpha*beta^2
        const auto gamma_moments = moments([&] { return double(gamma(generator)); });
        DOCTEST_CHECK(gamma_moments.first == doctest::Approx(5.0).epsilon(0.01));
        DOCTEST_CHECK(gamma_moments.second == doctest::Approx(10.0).epsilon(0.03));

        helios::gamma_distribution<float> gamma_small_shape(0.5f, 1.f);
        const auto gamma_small_moments = moments([&] { return double(gamma_small_shape(generator)); });
        DOCTEST_CHECK(gamma_small_moments.first == doctest::Approx(0.5).epsilon(0.02));
        DOCTEST_CHECK(gamma_small_moments.second == doctest::Approx(0.5).epsilon(0.05));

        // A Cauchy distribution has no mean; half of it lies below its location and a quarter below location - scale
        helios::cauchy_distribution<float> cauchy(1.f, 2.f);
        int below_location = 0, below_lower_quartile = 0;
        for (int i = 0; i < sample_count; i++) {
            const float value = cauchy(generator);
            below_location += (value < 1.f) ? 1 : 0;
            below_lower_quartile += (value < -1.f) ? 1 : 0;
        }
        DOCTEST_CHECK(double(below_location) / sample_count == doctest::Approx(0.5).epsilon(0.02));
        DOCTEST_CHECK(double(below_lower_quartile) / sample_count == doctest::Approx(0.25).epsilon(0.03));

        const std::vector<float> weights = {1.f, 0.f, 3.f};
        helios::discrete_distribution<size_t> discrete(weights.begin(), weights.end());
        std::vector<int> counts(3, 0);
        for (int i = 0; i < sample_count; i++) {
            counts.at(discrete(generator))++;
        }
        DOCTEST_CHECK(double(counts.at(0)) / sample_count == doctest::Approx(0.25).epsilon(0.03));
        DOCTEST_CHECK(counts.at(1) == 0);
        DOCTEST_CHECK(double(counts.at(2)) / sample_count == doctest::Approx(0.75).epsilon(0.02));

        std::vector<float> no_weight = {0.f, 0.f};
        DOCTEST_CHECK_THROWS(helios::discrete_distribution<size_t>(no_weight.begin(), no_weight.end()));
    }
}
