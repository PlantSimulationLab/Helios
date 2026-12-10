#pragma once
// =================================================================================
// Suite: Data store
//
// Tests for helios::DataStore and helios::DataLabelRegistry, the compact storage of primitive, object and material data, and for the Context
// behavior that depends on it (sorted listings, copy-on-write sharing, concurrent access).
// =================================================================================

#include <thread>

TEST_CASE("DataStore round trip of every type") {
    DataStore store;
    DOCTEST_CHECK(store.empty());
    DOCTEST_CHECK(store.labelCount() == 0);

    const DataLabelID l_int = DataLabelRegistry::intern("ds_test_int");
    const DataLabelID l_uint = DataLabelRegistry::intern("ds_test_uint");
    const DataLabelID l_float = DataLabelRegistry::intern("ds_test_float");
    const DataLabelID l_double = DataLabelRegistry::intern("ds_test_double");
    const DataLabelID l_vec2 = DataLabelRegistry::intern("ds_test_vec2");
    const DataLabelID l_vec3 = DataLabelRegistry::intern("ds_test_vec3");
    const DataLabelID l_vec4 = DataLabelRegistry::intern("ds_test_vec4");
    const DataLabelID l_int2 = DataLabelRegistry::intern("ds_test_int2");
    const DataLabelID l_int3 = DataLabelRegistry::intern("ds_test_int3");
    const DataLabelID l_int4 = DataLabelRegistry::intern("ds_test_int4");
    const DataLabelID l_short = DataLabelRegistry::intern("ds_test_short_string");
    const DataLabelID l_long = DataLabelRegistry::intern("ds_test_long_string");

    store.set(l_int, -7);
    store.set(l_uint, 7u);
    store.set(l_float, 1.25f);
    store.set(l_double, 1.0 / 3.0);
    store.set(l_vec2, make_vec2(1, 2));
    store.set(l_vec3, make_vec3(1, 2, 3));
    store.set(l_vec4, make_vec4(1, 2, 3, 4));
    store.set(l_int2, make_int2(-1, 2));
    store.set(l_int3, make_int3(-1, 2, -3));
    store.set(l_int4, make_int4(-1, 2, -3, 4));
    store.set(l_short, std::string("leaf"));
    store.set(l_long, std::string("cucumber_leaf_reflectivity_spectrum_label"));

    DOCTEST_CHECK(store.labelCount() == 12);

    int vi;
    uint vu;
    float vf;
    double vd;
    vec2 v2;
    vec3 v3;
    vec4 v4;
    int2 i2;
    int3 i3;
    int4 i4;
    std::string s;
    DOCTEST_CHECK(store.get(l_int, vi) == DataStore::Status::OK);
    DOCTEST_CHECK(vi == -7);
    DOCTEST_CHECK(store.get(l_uint, vu) == DataStore::Status::OK);
    DOCTEST_CHECK(vu == 7u);
    DOCTEST_CHECK(store.get(l_float, vf) == DataStore::Status::OK);
    DOCTEST_CHECK(vf == 1.25f);
    DOCTEST_CHECK(store.get(l_double, vd) == DataStore::Status::OK);
    DOCTEST_CHECK(vd == 1.0 / 3.0);
    DOCTEST_CHECK(store.get(l_vec2, v2) == DataStore::Status::OK);
    DOCTEST_CHECK(v2 == make_vec2(1, 2));
    DOCTEST_CHECK(store.get(l_vec3, v3) == DataStore::Status::OK);
    DOCTEST_CHECK(v3 == make_vec3(1, 2, 3));
    DOCTEST_CHECK(store.get(l_vec4, v4) == DataStore::Status::OK);
    DOCTEST_CHECK(v4 == make_vec4(1, 2, 3, 4));
    DOCTEST_CHECK(store.get(l_int2, i2) == DataStore::Status::OK);
    DOCTEST_CHECK(i2 == make_int2(-1, 2));
    DOCTEST_CHECK(store.get(l_int3, i3) == DataStore::Status::OK);
    DOCTEST_CHECK(i3 == make_int3(-1, 2, -3));
    DOCTEST_CHECK(store.get(l_int4, i4) == DataStore::Status::OK);
    DOCTEST_CHECK(i4 == make_int4(-1, 2, -3, 4));
    DOCTEST_CHECK(store.get(l_short, s) == DataStore::Status::OK);
    DOCTEST_CHECK(s == "leaf");
    DOCTEST_CHECK(store.get(l_long, s) == DataStore::Status::OK);
    DOCTEST_CHECK(s == "cucumber_leaf_reflectivity_spectrum_label");

    // Types and sizes
    DOCTEST_CHECK(store.type(l_vec3) == HELIOS_TYPE_VEC3);
    DOCTEST_CHECK(store.type(l_long) == HELIOS_TYPE_STRING);
    DOCTEST_CHECK(store.size(l_vec3) == 1);
    DOCTEST_CHECK(store.type(DataLabelRegistry::intern("ds_test_absent")) == HELIOS_TYPE_UNKNOWN);

    // Wrong type and missing label
    DOCTEST_CHECK(store.get(l_int, vf) == DataStore::Status::TYPE_MISMATCH);
    DOCTEST_CHECK(store.get(l_float, s) == DataStore::Status::TYPE_MISMATCH);
    DOCTEST_CHECK(store.get(DataLabelRegistry::intern("ds_test_absent"), vf) == DataStore::Status::MISSING);
    DOCTEST_CHECK(store.get(INVALID_DATA_LABEL, vf) == DataStore::Status::MISSING);

    // A label changes type when overwritten
    store.set(l_int, std::vector<double>{1.5, 2.5, 3.5});
    DOCTEST_CHECK(store.type(l_int) == HELIOS_TYPE_DOUBLE);
    std::vector<double> dv;
    DOCTEST_CHECK(store.get(l_int, dv) == DataStore::Status::OK);
    DOCTEST_CHECK(dv == std::vector<double>{1.5, 2.5, 3.5});
    DOCTEST_CHECK(store.get(l_int, vd) == DataStore::Status::OK); // the first value of the array
    DOCTEST_CHECK(vd == 1.5);
    DOCTEST_CHECK(store.labelCount() == 12);

    // Arrays of every length, including empty
    store.set(l_vec3, std::vector<vec3>{});
    std::vector<vec3> v3v{make_vec3(9, 9, 9)};
    DOCTEST_CHECK(store.get(l_vec3, v3v) == DataStore::Status::OK);
    DOCTEST_CHECK(v3v.empty());
    DOCTEST_CHECK(store.size(l_vec3) == 0);
    DOCTEST_CHECK(store.get(l_vec3, v3) == DataStore::Status::EMPTY);
    store.set(l_vec3, std::vector<vec3>{make_vec3(1, 1, 1)});
    DOCTEST_CHECK(store.get(l_vec3, v3v) == DataStore::Status::OK);
    DOCTEST_CHECK(v3v.size() == 1);

    // Arrays of strings, mixing short and long ones
    const std::vector<std::string> strings = {"a", "", "a_string_longer_than_fifteen_characters", "b"};
    store.set(l_short, strings);
    std::vector<std::string> sv;
    DOCTEST_CHECK(store.get(l_short, sv) == DataStore::Status::OK);
    DOCTEST_CHECK(sv == strings);
    DOCTEST_CHECK(store.size(l_short) == 4);
    store.set(l_short, std::vector<std::string>{});
    DOCTEST_CHECK(store.get(l_short, s) == DataStore::Status::EMPTY);

    // A string of exactly 15 and of 16 characters
    store.set(l_short, std::string("123456789012345"));
    DOCTEST_CHECK(store.get(l_short, s) == DataStore::Status::OK);
    DOCTEST_CHECK(s == "123456789012345");
    store.set(l_short, "1234567890123456");
    DOCTEST_CHECK(store.get(l_short, s) == DataStore::Status::OK);
    DOCTEST_CHECK(s == "1234567890123456");

    // Erase down to an empty store
    DOCTEST_CHECK(store.erase(l_float));
    DOCTEST_CHECK(!store.erase(l_float));
    DOCTEST_CHECK(!store.exists(l_float));
    for (DataLabelID label: {l_int, l_uint, l_double, l_vec2, l_vec3, l_vec4, l_int2, l_int3, l_int4, l_short, l_long}) {
        DOCTEST_CHECK(store.erase(label));
    }
    DOCTEST_CHECK(store.empty());
    DOCTEST_CHECK(store.heapBytes() == 0);
}

TEST_CASE("DataStore keeps entries findable as it grows") {
    // More than 8 entries switches the lookup from a linear scan to a binary search
    DataStore store;
    std::vector<DataLabelID> labels;
    for (int i = 0; i < 40; i++) {
        labels.push_back(DataLabelRegistry::intern("ds_grow_" + std::to_string((i * 17) % 40)));
    }
    for (size_t i = 0; i < labels.size(); i++) {
        store.set(labels[i], int(i));
    }
    DOCTEST_CHECK(store.labelCount() == 40);
    for (size_t i = 0; i < labels.size(); i++) {
        int value = -1;
        DOCTEST_CHECK(store.get(labels[i], value) == DataStore::Status::OK);
        DOCTEST_CHECK(value == int(i));
    }
    // Remove every other entry and check the rest are still found
    for (size_t i = 0; i < labels.size(); i += 2) {
        DOCTEST_CHECK(store.erase(labels[i]));
    }
    for (size_t i = 0; i < labels.size(); i++) {
        DOCTEST_CHECK(store.exists(labels[i]) == (i % 2 == 1));
    }
    // sortedLabels() is alphabetical whatever the identifiers are
    const std::vector<std::string> sorted = store.sortedLabels();
    DOCTEST_CHECK(sorted.size() == 20);
    DOCTEST_CHECK(std::is_sorted(sorted.begin(), sorted.end()));
}

TEST_CASE("DataStore copies share arrays and strings until written") {
    const DataLabelID l_array = DataLabelRegistry::intern("ds_cow_array");
    const DataLabelID l_scalar = DataLabelRegistry::intern("ds_cow_scalar");
    const DataLabelID l_string = DataLabelRegistry::intern("ds_cow_string");

    DataStore original;
    original.set(l_array, std::vector<float>{1, 2, 3});
    original.set(l_scalar, 5.f);
    original.set(l_string, std::string("a_long_string_shared_between_copies"));

    DataStore copy(original);
    DataStore assigned;
    assigned = original;

    // Change the copy in place: the original must not see it
    uint32_t count = 0;
    float *values = copy.mutableValues<float>(l_array, count);
    DOCTEST_REQUIRE(values != nullptr);
    DOCTEST_CHECK(count == 3);
    values[0] = 100;
    float *scalar = copy.mutableValues<float>(l_scalar, count);
    DOCTEST_REQUIRE(scalar != nullptr);
    DOCTEST_CHECK(count == 1);
    *scalar = 50;
    DOCTEST_CHECK(copy.mutableValues<int>(l_array, count) == nullptr); // wrong type

    std::vector<float> read;
    original.get(l_array, read);
    DOCTEST_CHECK(read == std::vector<float>{1, 2, 3});
    assigned.get(l_array, read);
    DOCTEST_CHECK(read == std::vector<float>{1, 2, 3});
    copy.get(l_array, read);
    DOCTEST_CHECK(read == std::vector<float>{100, 2, 3});
    float f;
    original.get(l_scalar, f);
    DOCTEST_CHECK(f == 5.f);

    // Releasing the original leaves the copies' shared strings intact
    original.clear();
    std::string s;
    DOCTEST_CHECK(copy.get(l_string, s) == DataStore::Status::OK);
    DOCTEST_CHECK(s == "a_long_string_shared_between_copies");
    DOCTEST_CHECK(assigned.get(l_string, s) == DataStore::Status::OK);
    DOCTEST_CHECK(s == "a_long_string_shared_between_copies");

    // duplicate() shares the value under a second label, and the two are then independent
    DOCTEST_CHECK(copy.duplicate(l_array, l_scalar));
    copy.get(l_scalar, read);
    DOCTEST_CHECK(read == std::vector<float>{100, 2, 3});
    values = copy.mutableValues<float>(l_scalar, count);
    values[2] = -3;
    copy.get(l_array, read);
    DOCTEST_CHECK(read == std::vector<float>{100, 2, 3});
    DOCTEST_CHECK(!copy.duplicate(DataLabelRegistry::intern("ds_cow_absent"), l_scalar));

    // Moving leaves the source empty
    DataStore moved(std::move(copy));
    DOCTEST_CHECK(copy.empty());
    DOCTEST_CHECK(moved.labelCount() == 3);
}

TEST_CASE("DataLabelRegistry interns labels once and is thread-safe") {
    const DataLabelID a = DataLabelRegistry::intern("registry_test_label");
    DOCTEST_CHECK(a != INVALID_DATA_LABEL);
    DOCTEST_CHECK(DataLabelRegistry::intern("registry_test_label") == a);
    DOCTEST_CHECK(DataLabelRegistry::find("registry_test_label") == a);
    DOCTEST_CHECK(DataLabelRegistry::name(a) == "registry_test_label");

    const uint32_t before = DataLabelRegistry::size();
    DOCTEST_CHECK(DataLabelRegistry::find("registry_test_never_interned_label") == INVALID_DATA_LABEL);
    DOCTEST_CHECK(DataLabelRegistry::size() == before); // find() does not insert

    // Many threads intern and look up an overlapping set of labels; every thread must get the same identifiers
    static constexpr int Nthreads = 8;
    static constexpr int Nlabels = 3000;
    std::vector<std::vector<DataLabelID>> ids(Nthreads, std::vector<DataLabelID>(Nlabels));
    std::vector<std::thread> threads;
    for (int t = 0; t < Nthreads; t++) {
        threads.emplace_back([t, &ids]() {
            for (int i = 0; i < Nlabels; i++) {
                const int k = (i * 7 + t * 131) % Nlabels;
                const std::string label = "registry_stress_" + std::to_string(k);
                ids[t][k] = DataLabelRegistry::intern(label);
                // A label interned by any thread is then found by find()
                if (DataLabelRegistry::find(label) != ids[t][k]) {
                    ids[t][k] = INVALID_DATA_LABEL;
                }
            }
        });
    }
    for (auto &thread: threads) {
        thread.join();
    }
    bool consistent = true;
    for (int k = 0; k < Nlabels; k++) {
        for (int t = 0; t < Nthreads; t++) {
            if (ids[t][k] == INVALID_DATA_LABEL || ids[t][k] != ids[0][k] || DataLabelRegistry::name(ids[0][k]) != "registry_stress_" + std::to_string(k)) {
                consistent = false;
            }
        }
    }
    DOCTEST_CHECK(consistent);
}

TEST_CASE("Compact primitive storage") {
    // The data maps that every primitive used to carry are gone: a primitive without data holds a single pointer for them
    DOCTEST_CHECK(sizeof(Triangle) <= 136);
    DOCTEST_CHECK(sizeof(Patch) <= 160);
}

TEST_CASE("Triangles keep the vertices they are given") {
    Context context;
    const vec3 v0 = make_vec3(0.1f, -2.3f, 4.7f);
    const vec3 v1 = make_vec3(1.9f, 0.37f, -0.013f);
    const vec3 v2 = make_vec3(-3.3f, 2.2f, 1e-4f);
    const uint UUID = context.addTriangle(v0, v1, v2);

    const std::vector<vec3> vertices = context.getPrimitiveVertices(UUID);
    DOCTEST_REQUIRE(vertices.size() == 3);
    DOCTEST_CHECK(std::memcmp(&vertices[0], &v0, sizeof(vec3)) == 0);
    DOCTEST_CHECK(std::memcmp(&vertices[1], &v1, sizeof(vec3)) == 0);
    DOCTEST_CHECK(std::memcmp(&vertices[2], &v2, sizeof(vec3)) == 0);
    DOCTEST_CHECK(context.getTriangleVertex(UUID, 2) == v2);

    SUBCASE("the matrix maps the canonical triangle onto the vertices") {
        float T[16];
        context.getPrimitiveTransformationMatrix(UUID, T);
        const vec3 canonical[3] = {make_vec3(0, 0, 0), make_vec3(0, 1, 0), make_vec3(1, 1, 0)};
        const vec3 expected[3] = {v0, v1, v2};
        for (int i = 0; i < 3; i++) {
            vec3 mapped;
            vecmult(T, canonical[i], mapped);
            DOCTEST_CHECK((mapped - expected[i]).magnitude() < 1e-6f);
        }
        DOCTEST_CHECK(T[12] == 0.f);
        DOCTEST_CHECK(T[13] == 0.f);
        DOCTEST_CHECK(T[14] == 0.f);
        DOCTEST_CHECK(T[15] == 1.f);
    }

    SUBCASE("setting the matrix read back leaves the vertices exact") {
        float T[16];
        context.getPrimitiveTransformationMatrix(UUID, T);
        context.setPrimitiveTransformationMatrix(UUID, T);
        const std::vector<vec3> after = context.getPrimitiveVertices(UUID);
        DOCTEST_CHECK(std::memcmp(after.data(), vertices.data(), 3 * sizeof(vec3)) == 0);
    }

    SUBCASE("setting another matrix moves the vertices to the images of the canonical triangle") {
        float T[16];
        makeTranslationMatrix(make_vec3(1, 2, 3), T);
        context.setPrimitiveTransformationMatrix(UUID, T);
        const std::vector<vec3> after = context.getPrimitiveVertices(UUID);
        DOCTEST_CHECK(after[0] == make_vec3(1, 2, 3));
        DOCTEST_CHECK(after[1] == make_vec3(1, 3, 3));
        DOCTEST_CHECK(after[2] == make_vec3(2, 3, 3));
    }

    SUBCASE("translation is exact and rotation and scaling are accurate") {
        const vec3 shift = make_vec3(0.5f, -0.25f, 2.f);
        context.translatePrimitive(UUID, shift);
        std::vector<vec3> after = context.getPrimitiveVertices(UUID);
        DOCTEST_CHECK(after[0] == v0 + shift);
        DOCTEST_CHECK(after[1] == v1 + shift);
        DOCTEST_CHECK(after[2] == v2 + shift);

        context.rotatePrimitive(UUID, 0.7f, "z");
        context.rotatePrimitive(UUID, -0.7f, "z");
        context.scalePrimitive(UUID, make_vec3(2, 2, 2));
        context.scalePrimitive(UUID, make_vec3(0.5f, 0.5f, 0.5f));
        after = context.getPrimitiveVertices(UUID);
        DOCTEST_CHECK((after[0] - (v0 + shift)).magnitude() < 1e-5f);
        DOCTEST_CHECK((after[1] - (v1 + shift)).magnitude() < 1e-5f);
        DOCTEST_CHECK((after[2] - (v2 + shift)).magnitude() < 1e-5f);
    }

    SUBCASE("a copy keeps the vertices, texture coordinates and solid fraction") {
        const uint textured = context.addTriangle(v0, v1, v2, "lib/images/disk_texture.png", make_vec2(0, 0), make_vec2(1, 0), make_vec2(1, 1));
        const uint copy = context.copyPrimitive(textured);
        const std::vector<vec3> copied = context.getPrimitiveVertices(copy);
        DOCTEST_CHECK(std::memcmp(copied.data(), vertices.data(), 3 * sizeof(vec3)) == 0);
        DOCTEST_CHECK(context.getPrimitiveTextureUV(copy) == context.getPrimitiveTextureUV(textured));
        DOCTEST_CHECK(context.getPrimitiveSolidFraction(copy) == context.getPrimitiveSolidFraction(textured));
        DOCTEST_CHECK(context.getPrimitiveTextureUV(UUID).empty());
    }

}

TEST_CASE("Object transformations move member triangles") {
    Context context;
    const uint objID = context.addSphereObject(4, make_vec3(1, 2, 3), 0.5f);
    const std::vector<uint> UUIDs = context.getObjectPrimitiveUUIDs(objID);
    const std::vector<vec3> before = context.getPrimitiveVertices(UUIDs.front());

    // A sphere locks its primitives against individual transformation
    capture_cerr cerr_buffer;
    context.translatePrimitive(UUIDs.front(), make_vec3(1, 0, 0));
    DOCTEST_CHECK(context.getPrimitiveVertices(UUIDs.front()) == before);

    context.translateObject(objID, make_vec3(0, 0, 1));
    std::vector<vec3> after = context.getPrimitiveVertices(UUIDs.front());
    for (int i = 0; i < 3; i++) {
        DOCTEST_CHECK(after[i] == before[i] + make_vec3(0, 0, 1));
    }

    context.rotateObject(objID, 0.5f * PI_F, "z");
    context.scaleObject(objID, make_vec3(2, 2, 2));
    after = context.getPrimitiveVertices(UUIDs.front());
    for (int i = 0; i < 3; i++) {
        vec3 expected = before[i] + make_vec3(0, 0, 1);
        expected = 2.f * make_vec3(-expected.y, expected.x, expected.z);
        DOCTEST_CHECK((after[i] - expected).magnitude() < 1e-5f);
    }
}

TEST_CASE("Polymesh faces are found after shuffles, deletions and copies") {
    Context context;
    // A strip of six triangles on eight shared vertices
    std::vector<vec3> vertices;
    for (int i = 0; i < 4; i++) {
        vertices.push_back(make_vec3(float(i), 0, 0));
        vertices.push_back(make_vec3(float(i), 1, 0));
    }
    std::vector<int3> faces;
    std::vector<uint> UUIDs;
    for (int i = 0; i < 3; i++) {
        faces.push_back(make_int3(2 * i, 2 * i + 2, 2 * i + 1));
        faces.push_back(make_int3(2 * i + 1, 2 * i + 2, 2 * i + 3));
    }
    for (const int3 &face: faces) {
        UUIDs.push_back(context.addTriangle(vertices.at(face.x), vertices.at(face.y), vertices.at(face.z)));
    }
    const uint objID = context.addPolymeshObject(UUIDs);

    // The face table lists the faces in an order whose UUIDs are not ascending
    const std::vector<size_t> order = {3, 0, 5, 1, 4, 2};
    std::vector<int3> shuffled_faces;
    std::vector<uint> shuffled_UUIDs;
    for (size_t f: order) {
        shuffled_faces.push_back(faces.at(f));
        shuffled_UUIDs.push_back(UUIDs.at(f));
    }
    context.setPolymeshObjectTopology(objID, vertices, shuffled_faces, shuffled_UUIDs, {}, {}, NORMAL_SOURCE_NONE);
    for (size_t f = 0; f < order.size(); f++) {
        DOCTEST_CHECK(context.getPolymeshObjectFaceIndexForPrimitive(objID, shuffled_UUIDs.at(f)) == f);
        DOCTEST_CHECK(context.getPolymeshObjectPrimitiveUUIDForFace(objID, f) == shuffled_UUIDs.at(f));
    }
    DOCTEST_CHECK(context.getPolymeshObjectConnectedComponents(objID).size() == 1);
    DOCTEST_CHECK(context.getPolymeshObjectBoundaryEdges(objID).size() == 8);

    const uint copy = context.copyObject(objID);
    for (uint UUID: context.getObjectPrimitiveUUIDs(copy)) {
        DOCTEST_CHECK(context.getPolymeshObjectPrimitiveUUIDForFace(copy, context.getPolymeshObjectFaceIndexForPrimitive(copy, UUID)) == UUID);
    }

    // Removing the middle two faces splits the strip in two
    context.deletePrimitive({UUIDs.at(2), UUIDs.at(3)});
    DOCTEST_CHECK(context.getPolymeshObjectFaceCount(objID) == 4);
    for (uint UUID: context.getObjectPrimitiveUUIDs(objID)) {
        DOCTEST_CHECK(context.getPolymeshObjectPrimitiveUUIDForFace(objID, context.getPolymeshObjectFaceIndexForPrimitive(objID, UUID)) == UUID);
    }
    DOCTEST_CHECK(context.getPolymeshObjectConnectedComponents(objID).size() == 2);
    DOCTEST_CHECK_THROWS_AS((void) context.getPolymeshObjectFaceIndexForPrimitive(objID, UUIDs.at(2)), std::runtime_error);
}

TEST_CASE("Primitive, object and material data listings are alphabetical") {
    Context context;
    const uint UUID = context.addPatch();
    const uint objID = context.addTileObject(make_vec3(0, 0, 0), make_vec2(1, 1), nullrotation, make_int2(1, 1));
    context.addMaterial("listing_material");

    const std::vector<std::string> labels = {"zeta", "Alpha", "beta_10", "beta_2", "_underscore"};
    for (const std::string &label: labels) {
        context.setPrimitiveData(UUID, label.c_str(), 1);
        context.setObjectData(objID, label.c_str(), 1);
        context.setMaterialData("listing_material", label.c_str(), 1);
    }
    std::vector<std::string> sorted = labels;
    std::sort(sorted.begin(), sorted.end());
    DOCTEST_CHECK(context.listPrimitiveData(UUID) == sorted);
    DOCTEST_CHECK(context.listObjectData(objID) == sorted);
    DOCTEST_CHECK(context.getMaterial(context.getMaterialIDFromLabel("listing_material")).listMaterialData() == sorted);
}

TEST_CASE("Primitive data errors are runtime errors") {
    Context context;
    const uint UUID = context.addPatch();
    context.setPrimitiveData(UUID, "an_int", 3);
    context.setPrimitiveData(UUID, "an_empty_vector", std::vector<float>{});

    float f;
    int i;
    capture_cerr cerr_buffer;
    DOCTEST_CHECK_THROWS_WITH_AS(context.getPrimitiveData(UUID, "not_set_on_this_primitive", f), doctest::Contains("does not exist for primitive"), std::runtime_error);
    DOCTEST_CHECK_THROWS_WITH_AS(context.getPrimitiveData(UUID, "an_int", f), doctest::Contains("does not have type float"), std::runtime_error);
    DOCTEST_CHECK_THROWS_WITH_AS(context.getPrimitiveData(UUID, "an_empty_vector", f), doctest::Contains("holds no values"), std::runtime_error);
    context.getPrimitiveData(UUID, "an_int", i);
    DOCTEST_CHECK(i == 3);
}

TEST_CASE("Copied primitives and objects keep independent data") {
    Context context;
    const uint UUID = context.addPatch();
    context.setPrimitiveData(UUID, "array", std::vector<float>{1, 2, 3});
    context.setPrimitiveData(UUID, "spectrum", std::string("a_spectrum_label_longer_than_15"));
    context.setPrimitiveData(UUID, "scalar", 2.f);

    const uint copy = context.copyPrimitive(UUID);
    std::vector<float> values;
    std::string s;
    context.getPrimitiveData(copy, "array", values);
    DOCTEST_CHECK(values == std::vector<float>{1, 2, 3});
    context.getPrimitiveData(copy, "spectrum", s);
    DOCTEST_CHECK(s == "a_spectrum_label_longer_than_15");

    // Scaling and incrementing the copy does not reach the original
    context.scalePrimitiveData(std::vector<uint>{copy}, "array", 10.f);
    context.incrementPrimitiveData(std::vector<uint>{copy}, "scalar", 1.f);
    context.getPrimitiveData(UUID, "array", values);
    DOCTEST_CHECK(values == std::vector<float>{1, 2, 3});
    context.getPrimitiveData(copy, "array", values);
    DOCTEST_CHECK(values == std::vector<float>{10, 20, 30});
    float f;
    context.getPrimitiveData(UUID, "scalar", f);
    DOCTEST_CHECK(f == 2.f);
    context.getPrimitiveData(copy, "scalar", f);
    DOCTEST_CHECK(f == 3.f);

    // A duplicated label survives clearing the original label
    context.duplicatePrimitiveData(UUID, "array", "array_copy");
    context.clearPrimitiveData(UUID, "array");
    DOCTEST_CHECK(!context.doesPrimitiveDataExist(UUID, "array"));
    context.getPrimitiveData(UUID, "array_copy", values);
    DOCTEST_CHECK(values == std::vector<float>{1, 2, 3});
    DOCTEST_CHECK(context.getPrimitiveDataType("array_copy") == HELIOS_TYPE_FLOAT);

    // Deleting the original leaves the copy's shared values intact
    context.deletePrimitive(UUID);
    context.getPrimitiveData(copy, "spectrum", s);
    DOCTEST_CHECK(s == "a_spectrum_label_longer_than_15");

    // Objects
    const uint objID = context.addTileObject(make_vec3(0, 0, 0), make_vec2(1, 1), nullrotation, make_int2(2, 2));
    context.setObjectData(objID, "object_array", std::vector<int>{4, 5});
    context.setObjectData(objID, "object_label_text", std::string("a_long_object_label_value"));
    const uint objcopy = context.copyObject(objID);
    std::vector<int> ivalues;
    context.getObjectData(objcopy, "object_array", ivalues);
    DOCTEST_CHECK(ivalues == std::vector<int>{4, 5});
    context.setObjectData(objcopy, "object_array", std::vector<int>{6});
    context.getObjectData(objID, "object_array", ivalues);
    DOCTEST_CHECK(ivalues == std::vector<int>{4, 5});
    context.deleteObject(objID);
    context.getObjectData(objcopy, "object_label_text", s);
    DOCTEST_CHECK(s == "a_long_object_label_value");
}

TEST_CASE("Two Contexts may give one label different types") {
    auto *first = new Context;
    Context second;
    const uint a = first->addPatch();
    const uint b = second.addPatch();
    first->setPrimitiveData(a, "shared_label_name", 1.5f);
    second.setPrimitiveData(b, "shared_label_name", std::string("text value of a different type"));
    DOCTEST_CHECK(first->getPrimitiveDataType("shared_label_name") == HELIOS_TYPE_FLOAT);
    DOCTEST_CHECK(second.getPrimitiveDataType("shared_label_name") == HELIOS_TYPE_STRING);
    delete first;
    std::string s;
    second.getPrimitiveData(b, "shared_label_name", s);
    DOCTEST_CHECK(s == "text value of a different type");
}

TEST_CASE("Bulk primitive data set and read in parallel") {
    Context context;
    std::vector<uint> UUIDs;
    for (int i = 0; i < 20000; i++) {
        UUIDs.push_back(context.addTriangle(make_vec3(i, 0, 0), make_vec3(i + 1, 0, 0), make_vec3(i, 1, 0)));
    }
    context.setPrimitiveData(UUIDs, "bulk_spectrum_label", std::string("a_reflectivity_spectrum_label"));
    std::vector<float> per_primitive(UUIDs.size());
    for (size_t i = 0; i < UUIDs.size(); i++) {
        per_primitive[i] = float(i);
    }
    context.setPrimitiveData(UUIDs, "bulk_value", per_primitive);

    // One at a time, as plug-ins often do
    for (uint UUID: UUIDs) {
        context.setPrimitiveData(UUID, "loop_spectrum_label", std::string("another_long_spectrum_label"));
    }

    int bad = 0;
#ifdef USE_OPENMP
#pragma omp parallel for reduction(+ : bad)
#endif
    for (int i = 0; i < int(UUIDs.size()); i++) {
        std::string s1, s2;
        float v;
        context.getPrimitiveData(UUIDs[i], "bulk_spectrum_label", s1);
        context.getPrimitiveData(UUIDs[i], "loop_spectrum_label", s2);
        context.getPrimitiveData(UUIDs[i], "bulk_value", v);
        if (s1 != "a_reflectivity_spectrum_label" || s2 != "another_long_spectrum_label" || v != float(i)) {
            bad++;
        }
    }
    DOCTEST_CHECK(bad == 0);
    DOCTEST_CHECK(context.filterPrimitivesByData(UUIDs, "bulk_spectrum_label", std::string("a_reflectivity_spectrum_label")).size() == UUIDs.size());

    context.clearPrimitiveData(UUIDs, "bulk_spectrum_label");
    DOCTEST_CHECK(!context.doesPrimitiveDataExist(UUIDs.front(), "bulk_spectrum_label"));
    DOCTEST_CHECK_THROWS(context.getPrimitiveDataType("bulk_spectrum_label")); // the label is released when no primitive holds it
}

TEST_CASE("Material data survives a per-primitive material copy") {
    Context context;
    context.addMaterial("shared_leaf");
    context.setMaterialData("shared_leaf", "reflectivity_spectrum", std::string("leaf_reflectivity_spectrum_label"));
    context.setMaterialData("shared_leaf", "specular_roughness", 0.3f);
    const uint a = context.addPatch();
    const uint b = context.addPatch();
    context.assignMaterialToPrimitive(std::vector<uint>{a, b}, "shared_leaf");

    // Coloring one primitive of a shared material gives it a copy of the material, which keeps the data
    capture_cerr cerr_buffer;
    context.setPrimitiveColor(a, RGB::red);
    const std::string copy_label = context.getPrimitiveMaterialLabel(a);
    DOCTEST_CHECK(copy_label != "shared_leaf");
    std::string s;
    context.getMaterialData(copy_label, "reflectivity_spectrum", s);
    DOCTEST_CHECK(s == "leaf_reflectivity_spectrum_label");
    float roughness;
    context.getMaterialData(copy_label, "specular_roughness", roughness);
    DOCTEST_CHECK(roughness == 0.3f);

    // Changing the original afterwards does not reach the copy
    context.setMaterialData("shared_leaf", "specular_roughness", 0.9f);
    context.getMaterialData(copy_label, "specular_roughness", roughness);
    DOCTEST_CHECK(roughness == 0.3f);

    // A copy of a Material made by value is independent
    Material by_value = context.getMaterial(context.getMaterialIDFromLabel("shared_leaf"));
    by_value.setMaterialData("specular_roughness", 0.1f);
    context.getMaterialData("shared_leaf", "specular_roughness", roughness);
    DOCTEST_CHECK(roughness == 0.9f);
    by_value.clearMaterialData("specular_roughness");
    DOCTEST_CHECK(!by_value.doesMaterialDataExist("specular_roughness"));
    DOCTEST_CHECK(context.doesMaterialDataExist("shared_leaf", "specular_roughness"));
}

TEST_CASE("Copies of automatic materials stay automatic") {
    Context context;
    const uint first = context.addPatch();
    const uint second = context.addPatch();
    const std::string automatic = context.getPrimitiveMaterialLabel(first);
    DOCTEST_CHECK(context.isMaterialAutomatic(context.getPrimitiveMaterialID(first)));

    // An automatic material that carries data is copied rather than left when one of its primitives changes appearance
    context.setMaterialData(automatic, "some_property", 1.f);
    context.setPrimitiveColor(first, RGB::red);
    DOCTEST_CHECK(context.getPrimitiveMaterialLabel(first).rfind("__auto_copy_", 0) == 0);
    DOCTEST_CHECK(context.isMaterialAutomatic(context.getPrimitiveMaterialID(first)));
    DOCTEST_CHECK(context.getPrimitiveMaterialLabel(second) == automatic);

    // A copy of a named material is not automatic, and keeps the material's two-sided flag
    context.addMaterial("named");
    context.setMaterialTwosidedFlag("named", 0);
    context.assignMaterialToPrimitive({first, second}, "named");
    context.setPrimitiveColor(first, RGB::blue);
    const uint copy = context.getPrimitiveMaterialID(first);
    DOCTEST_CHECK(context.getMaterial(copy).label.rfind("__copy_", 0) == 0);
    DOCTEST_CHECK(!context.isMaterialAutomatic(copy));
    DOCTEST_CHECK(context.getPrimitiveTwosidedFlag(first) == 0);

    // On an automatic material the two-sided flag is the primitive's own
    const uint third = context.addPatch();
    DOCTEST_CHECK(context.getPrimitiveTwosidedFlag(third, 7) == 7);
    context.setPrimitiveData(third, "twosided_flag", uint(0));
    DOCTEST_CHECK(context.getPrimitiveTwosidedFlag(third) == 0);

    DOCTEST_CHECK(context.getPrimitiveDataLabelCount("twosided_flag") == 1);
    DOCTEST_CHECK(context.getPrimitiveDataLabelCount("no_such_label") == 0);
    const std::vector<uint> IDs = context.getAllMaterialIDs();
    DOCTEST_CHECK(std::is_sorted(IDs.begin(), IDs.end()));
    DOCTEST_CHECK(std::find(IDs.begin(), IDs.end(), copy) != IDs.end());
}

TEST_CASE("MaterialFirstDataReader reads materials before primitives") {
    Context context;
    const uint on_material = context.addPatch();
    const uint on_primitive = context.addPatch();
    const uint on_nothing = context.addPatch();
    context.addMaterial("reader_material");
    context.setMaterialData("reader_material", "reader_value", 2.f);
    context.assignMaterialToPrimitive(on_material, "reader_material");
    context.setPrimitiveData(on_material, "reader_value", 5.f);
    context.setPrimitiveData(on_primitive, "reader_value", 3.f);

    const MaterialFirstDataReader<float> reader(&context, "reader_value", "test");
    float value = 0.f;
    DOCTEST_CHECK(reader.get(on_material, value) == MaterialFirstSource::MATERIAL);
    DOCTEST_CHECK(value == 2.f);
    DOCTEST_CHECK(reader.get(on_primitive, value) == MaterialFirstSource::PRIMITIVE);
    DOCTEST_CHECK(value == 3.f);
    value = -1.f;
    DOCTEST_CHECK(reader.get(on_nothing, value) == MaterialFirstSource::NONE);
    DOCTEST_CHECK(value == -1.f);
    DOCTEST_CHECK(reader.shadowedCount() == 1);
    DOCTEST_CHECK(reader.onAnyMaterial());
    DOCTEST_CHECK(reader.onAnyPrimitive());

    DOCTEST_CHECK(getMaterialFirstData(&context, on_material, "reader_value", value, "test") == MaterialFirstSource::MATERIAL);
    DOCTEST_CHECK(value == 2.f);

    // A label nothing has is absent everywhere, and a value of the wrong type is an error
    const MaterialFirstDataReader<float> absent(&context, "reader_never_set", "test");
    DOCTEST_CHECK(!absent.anywhere());
    DOCTEST_CHECK(absent.get(on_material, value) == MaterialFirstSource::NONE);
    DOCTEST_CHECK_THROWS_AS(MaterialFirstDataReader<int>(&context, "reader_value", "test"), std::runtime_error);

    // A label once set and since removed is absent everywhere, though it remains interned
    const uint scratch = context.addPatch();
    context.setPrimitiveData(scratch, "reader_removed", 1.f);
    context.clearPrimitiveData(scratch, "reader_removed");
    const MaterialFirstDataReader<float> removed(&context, "reader_removed", "test");
    DOCTEST_CHECK(!removed.anywhere());

    // A value of the wrong type on a material is an error only for the primitives that use the material
    context.addMaterial("reader_wrong_type");
    context.setMaterialData("reader_wrong_type", "reader_typed", 2.0); // a double
    context.addMaterial("reader_right_type");
    context.setMaterialData("reader_right_type", "reader_typed", 0.5f);
    const uint wrong_type = context.addPatch();
    const uint right_type = context.addPatch();
    context.assignMaterialToPrimitive(wrong_type, "reader_wrong_type");
    context.assignMaterialToPrimitive(right_type, "reader_right_type");
    DOCTEST_CHECK_NOTHROW(MaterialFirstDataReader<float>(&context, "reader_typed", "test"));
    const MaterialFirstDataReader<float> typed(&context, "reader_typed", "test");
    DOCTEST_CHECK(typed.get(right_type, value) == MaterialFirstSource::MATERIAL);
    DOCTEST_CHECK(value == 0.5f);
    DOCTEST_CHECK_THROWS_WITH_AS(typed.get(wrong_type, value), doctest::Contains("must be of type float"), std::runtime_error);

    // Data on an automatic material is refused when a primitive using it is read
    context.setMaterialData(context.getPrimitiveMaterialLabel(on_nothing), "reader_value", 1.f);
    const MaterialFirstDataReader<float> refusing(&context, "reader_value", "test");
    DOCTEST_CHECK_THROWS_AS(refusing.get(on_nothing, value), std::runtime_error);
    DOCTEST_CHECK(refusing.get(on_material, value) == MaterialFirstSource::MATERIAL);
}

TEST_CASE("Material data can be copied and compared") {
    Context context;
    context.addMaterial("source");
    context.addMaterial("destination");
    context.setMaterialData("source", "reflectivity_spectrum", std::string("a_rather_long_spectrum_label"));
    context.setMaterialData("source", "values", std::vector<float>{1.f, 2.f, 3.f});
    context.setMaterialData("source", "scalar", 0.5f);
    context.setMaterialData("destination", "other", 1);
    DOCTEST_CHECK(!context.doMaterialsHaveSameData("source", "destination"));

    const uint64_t revision = context.getMaterialRevision();
    context.copyMaterialData("source", "destination");
    DOCTEST_CHECK(context.getMaterialRevision() != revision);
    DOCTEST_CHECK(context.doMaterialsHaveSameData("source", "destination"));
    DOCTEST_CHECK(!context.doesMaterialDataExist("destination", "other"));

    // Equal values in separate blocks still compare equal, and any difference is found
    context.addMaterial("rebuilt");
    context.setMaterialData("rebuilt", "scalar", 0.5f);
    context.setMaterialData("rebuilt", "values", std::vector<float>{1.f, 2.f, 3.f});
    context.setMaterialData("rebuilt", "reflectivity_spectrum", std::string("a_rather_long_spectrum_label"));
    DOCTEST_CHECK(context.doMaterialsHaveSameData("source", "rebuilt"));
    context.setMaterialData("rebuilt", "values", std::vector<float>{1.f, 2.f, 4.f});
    DOCTEST_CHECK(!context.doMaterialsHaveSameData("source", "rebuilt"));

    // A copy is independent of its source
    context.setMaterialData("destination", "scalar", 0.75f);
    float scalar = 0.f;
    context.getMaterialData("source", "scalar", scalar);
    DOCTEST_CHECK(scalar == 0.5f);
}

TEST_CASE("Material IDs of several primitives are read at once") {
    Context context;
    context.addMaterial("leaf");
    context.addMaterial("soil");
    std::vector<uint> UUIDs;
    for (int i = 0; i < 20001; i++) {
        UUIDs.push_back(context.addPatch(make_vec3(float(i), 0, 0), make_vec2(1, 1)));
    }
    for (size_t i = 0; i < UUIDs.size(); i++) {
        context.assignMaterialToPrimitive(UUIDs[i], i % 3 == 0 ? "leaf" : "soil");
    }
    // Ask in an order other than creation, with a repeated UUID
    std::vector<uint> query(UUIDs.rbegin(), UUIDs.rend());
    query.push_back(UUIDs.front());
    std::vector<uint> materialIDs{99u};
    context.getPrimitiveMaterialIDs(query, materialIDs);
    DOCTEST_REQUIRE(materialIDs.size() == query.size());
    bool all_match = true;
    for (size_t i = 0; i < query.size(); i++) {
        all_match = all_match && materialIDs[i] == context.getPrimitiveMaterialID(query[i]);
    }
    DOCTEST_CHECK(all_match);
    DOCTEST_CHECK(materialIDs.back() == context.getMaterialIDFromLabel("leaf"));

    context.getPrimitiveMaterialIDs({}, materialIDs);
    DOCTEST_CHECK(materialIDs.empty());

    capture_cerr cerr_buffer;
    DOCTEST_CHECK_THROWS_WITH_AS(context.getPrimitiveMaterialIDs({UUIDs.front(), 999999u}, materialIDs), doctest::Contains("999999"), std::runtime_error);
}
