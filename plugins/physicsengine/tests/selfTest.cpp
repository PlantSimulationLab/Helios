/** \file "selfTest.cpp" Self-test routines for the physics engine plug-in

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

#include "ContactSensor.h"
#include "PhysicsEngine.h"
#ifdef HELIOS_PHYSICS_ENGINE_PLANTS
#include "PlantPhysics.h"
#endif
#include <mujoco/mujoco.h>
#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest.h>
#include "doctest_utils.h"

using namespace helios;

int PhysicsEngine::selfTest(int argc, char **argv) {
    return helios::runDoctestWithValidation(argc, argv);
}

namespace {

    // A mass hanging from a frictionless ball joint at the given height, displaced from vertical along x
    PhysicsArticulation makePendulum(const std::string &name, float pivot_height, float length, float start_angle_radians) {
        PhysicsArticulation pendulum;
        pendulum.name = name;

        PhysicsLink pivot;
        pivot.name = "pivot";
        pivot.position = make_vec3(0, 0, pivot_height);
        pivot.mass = 1.f;
        pivot.inertia_diagonal = make_vec3(1e-3f, 1e-3f, 1e-3f);
        pendulum.links.push_back(pivot);

        PhysicsLink bob;
        bob.name = "bob";
        bob.parent_index = 0;
        bob.position = make_vec3(length * std::sin(start_angle_radians), 0, pivot_height - length * std::cos(start_angle_radians));
        bob.mass = 1.f;
        bob.inertia_diagonal = make_vec3(1e-6f, 1e-6f, 1e-6f);
        bob.joint_type = PHYSICS_JOINT_BALL;
        PhysicsCollisionShape sphere;
        sphere.type = PHYSICS_SHAPE_SPHERE;
        sphere.size.x = 0.02f;
        bob.shapes.push_back(sphere);
        pendulum.links.push_back(bob);

        return pendulum;
    }

    // A strip of thin plates in a row along x, clamped at the origin to a fixed root and joined by hinges about y, as a leaf blade is divided. bending_stiffness is that of the strip per unit width (N*m).
    // Each hinge stands for the bending of the strip around it: one plate length between plates, and at the clamp the share that makes the droop of a uniform strip under its own weight come out exactly.
    PhysicsArticulation makeHingedStrip(uint plate_count, float length, float width, float mass, float bending_stiffness, bool preloaded, PhysicsJointType base_joint = PHYSICS_JOINT_HINGE) {
        PhysicsArticulation strip;
        strip.name = "strip";
        PhysicsLink root;
        root.name = "root";
        root.mass = 1.f;
        root.inertia_diagonal = make_vec3(1e-3f, 1e-3f, 1e-3f);
        strip.links.push_back(root);
        const float plate_length = length / float(plate_count);
        const float plate_mass = mass / float(plate_count);
        for (uint i = 0; i < plate_count; i++) {
            PhysicsLink plate;
            plate.name = "plate" + std::to_string(i);
            plate.parent_index = static_cast<int>(i);
            plate.position = make_vec3((float(i) + 0.5f) * plate_length, 0, 0);
            plate.anchor_in_parent = i == 0 ? make_vec3(0, 0, 0) : make_vec3(0.5f * plate_length, 0, 0);
            plate.mass = plate_mass;
            plate.inertia_diagonal = plate_mass / 12.f * make_vec3(width * width, plate_length * plate_length, plate_length * plate_length + width * width);
            plate.joint_type = i == 0 ? base_joint : PHYSICS_JOINT_HINGE;
            plate.hinge_axis = make_vec3(0, 1, 0);
            const float base_share = float(2 * plate_count - 1) / float(4 * plate_count);
            plate.stiffness = bending_stiffness * width / (plate_length * (i == 0 ? base_share : 1.f));
            plate.damping = 0.02f * plate.stiffness;
            if (preloaded) {
                // Weight of this plate and those beyond it, halfway along them. It turns the strip down, about +y, so the spring turns it up.
                const float beyond = length - float(i) * plate_length;
                plate.spring_preload = make_vec3(0, -mass * beyond / length * 9.81f * 0.5f * beyond, 0);
            }
            strip.links.push_back(plate);
        }
        return strip;
    }

    std::vector<vec3> getAllVertices(const Context &context, const std::vector<uint> &objIDs) {
        std::vector<vec3> vertices;
        for (uint UUID: context.getObjectPrimitiveUUIDs(objIDs)) {
            for (const vec3 &vertex: context.getPrimitiveVertices(UUID)) {
                vertices.push_back(vertex);
            }
        }
        return vertices;
    }

#ifdef HELIOS_PHYSICS_ENGINE_PLANTS
    // A young bean plant: a few hundred links with internodes, petioles, and leaves
    uint buildTestPlant(Context &context, PlantArchitecture &plantarchitecture) {
        plantarchitecture.disableMessages();
        plantarchitecture.loadPlantModelFromLibrary("bean");
        return plantarchitecture.buildPlantInstanceFromLibrary(make_vec3(0, 0, 0), 25);
    }
#endif

} // namespace

DOCTEST_TEST_CASE("PhysicsEngine - pendulum swings with the period from theory") {
    Context context;
    const float length = 0.5f;
    const float start_angle = 10.f * float(M_PI) / 180.f;

    PhysicsEngine engine(&context);
    engine.disableMessages();
    uint pendulumID = engine.addArticulation(makePendulum("pendulum", 1.f, length, start_angle));
    PhysicsEngineParameters params;
    params.timestep = 0.0005f;
    params.contact_time_constant = 0.002f;
    engine.initialize(params);

    // The bob starts at one extreme of the swing along x, and has reached the other half a period later
    float previous_x = engine.getLinkPosition(pendulumID, 1).x;
    float half_period = 0.f;
    float min_x = previous_x;
    for (uint s = 0; s < 10000 && half_period == 0.f; s++) {
        engine.step();
        float x = engine.getLinkPosition(pendulumID, 1).x;
        if (x > previous_x && previous_x < 0.f) {
            half_period = engine.getSimulationTime() - params.timestep;
            min_x = previous_x;
        }
        previous_x = x;
    }

    // Large-amplitude correction to first order: T = 2*pi*sqrt(L/g)*(1 + theta^2/16)
    float expected_half_period = float(M_PI) * std::sqrt(length / 9.81f) * (1.f + start_angle * start_angle / 16.f);
    INFO("half period " << half_period << " s, expected " << expected_half_period << " s");
    DOCTEST_CHECK(std::abs(half_period - expected_half_period) < 0.01f * expected_half_period);
    // No joint damping, so the swing reaches the same amplitude on the other side
    DOCTEST_CHECK(std::abs(min_x + length * std::sin(start_angle)) < 0.02f * length * std::sin(start_angle));
}

DOCTEST_TEST_CASE("PhysicsEngine - kinematic box pushes a link it hits, and misses one out of reach") {
    auto maxDisplacement = [](float box_y) {
        Context context;
        PhysicsEngine engine(&context);
        engine.disableMessages();
        // The pendulum hangs straight down at x = 0, so only a box passing through it can move it
        engine.addArticulation(makePendulum("pendulum", 1.f, 0.5f, 0.f));
        vec3 box_start = make_vec3(-0.3f, box_y, 0.5f);
        uint boxID = engine.addKinematicBox(box_start, make_vec3(0.1f, 0.1f, 0.1f));
        engine.initialize();

        const vec3 velocity = make_vec3(0.5f, 0, 0);
        float max_displacement = 0.f;
        const uint steps = 500;
        for (uint s = 0; s < steps; s++) {
            engine.setKinematicBoxPosition(boxID, box_start + float(s) * engine.getTimestep() * velocity, velocity);
            engine.step();
            max_displacement = std::max(max_displacement, engine.getMaxLinkDisplacement());
        }
        return max_displacement;
    };

    DOCTEST_CHECK(maxDisplacement(0.f) > 0.05f);
    DOCTEST_CHECK(maxDisplacement(1.f) < 1e-4f);
}

DOCTEST_TEST_CASE("PhysicsEngine - instances are independent and step in parallel as they do serially") {
    Context context;
    PhysicsEngine engine(&context);
    engine.disableMessages();
    uint pendulumID = engine.addArticulation(makePendulum("pendulum", 1.f, 0.5f, 0.3f));
    engine.initialize();
    DOCTEST_CHECK(engine.getInstanceCount() == 1);

    const uint instance_count = 4;
    while (engine.getInstanceCount() < instance_count) {
        engine.createInstance();
    }
    DOCTEST_CHECK(engine.getInstanceCount() == instance_count);

    const uint steps = 300;

    // Only instance 1 moves
    engine.step(steps, 1);
    DOCTEST_CHECK(engine.getSimulationTime(0) == doctest::Approx(0.f));
    DOCTEST_CHECK(engine.getSimulationTime(1) == doctest::Approx(float(steps) * engine.getTimestep()));
    vec3 serial_position = engine.getLinkPosition(pendulumID, 1, 1);
    DOCTEST_CHECK((serial_position - engine.getLinkPosition(pendulumID, 1, 0)).magnitude() > 0.01f);

    // Back at the initial state, every instance reproduces exactly what the serial run gave
    engine.resetInstance(1);
    DOCTEST_CHECK(engine.getSimulationTime(1) == doctest::Approx(0.f));
    DOCTEST_CHECK((engine.getLinkPosition(pendulumID, 1, 1) - engine.getLinkPosition(pendulumID, 1, 0)).magnitude() == doctest::Approx(0.f));

    engine.stepInstances(steps, 2);
    for (uint i = 0; i < instance_count; i++) {
        vec3 position = engine.getLinkPosition(pendulumID, 1, i);
        DOCTEST_CHECK(position.x == serial_position.x);
        DOCTEST_CHECK(position.y == serial_position.y);
        DOCTEST_CHECK(position.z == serial_position.z);
    }
}

DOCTEST_TEST_CASE("PhysicsEngine - kinematic box state is per instance, and Context follows the requested instance") {
    Context context;
    PhysicsEngine engine(&context);
    engine.disableMessages();
    engine.addArticulation(makePendulum("pendulum", 1.f, 0.5f, 0.f));
    vec3 box_center = make_vec3(2.f, 0, 1.f);
    uint boxID = engine.addKinematicBox(box_center, make_vec3(0.1f, 0.1f, 0.1f));
    engine.initialize();
    uint moved_instance = engine.createInstance();

    const vec3 velocity = make_vec3(0, 0, 0.1f);
    engine.setKinematicBoxPosition(boxID, box_center, velocity, moved_instance);
    engine.stepInstances(100, 2);

    float box_top_rest = 0.f;
    {
        std::vector<uint> box_objIDs = context.getAllObjectIDs();
        DOCTEST_REQUIRE(box_objIDs.size() == 1);
        engine.updateContextGeometry(0);
        for (const vec3 &vertex: getAllVertices(context, box_objIDs)) {
            box_top_rest = std::max(box_top_rest, vertex.z);
        }
        engine.updateContextGeometry(moved_instance);
        float box_top_moved = 0.f;
        for (const vec3 &vertex: getAllVertices(context, box_objIDs)) {
            box_top_moved = std::max(box_top_moved, vertex.z);
        }
        DOCTEST_CHECK(box_top_moved - box_top_rest == doctest::Approx(100.f * engine.getTimestep() * velocity.z).epsilon(0.01));
    }
}

DOCTEST_TEST_CASE("PhysicsEngine - copying to the Context only touches geometry that moved") {
    Context context;
    PhysicsEngine engine(&context);
    engine.disableMessages();

    // A link fixed to the world, whose sphere never moves, and a swinging pendulum, whose sphere does
    PhysicsArticulation pendulum = makePendulum("pendulum", 1.f, 0.5f, 0.3f);
    uint pendulumID = engine.addArticulation(pendulum);
    uint fixed_sphere = context.addSphereObject(6, pendulum.links[0].position, 0.05f);
    uint moving_sphere = context.addSphereObject(6, pendulum.links[1].position, 0.05f);
    uint tube = context.addTubeObject(6, {pendulum.links[0].position, pendulum.links[0].position + make_vec3(0, 0, 0.2f)}, {0.01f, 0.01f});
    engine.bindObjectToLink(fixed_sphere, pendulumID, 0);
    engine.bindObjectToLink(moving_sphere, pendulumID, 1);
    engine.bindTubeNodesToLinks(tube, pendulumID, {0, 0});
    engine.initialize();

    const std::vector<uint> fixed_UUIDs = context.getObjectPrimitiveUUIDs(fixed_sphere);
    const std::vector<uint> moving_UUIDs = context.getObjectPrimitiveUUIDs(moving_sphere);
    const std::vector<uint> tube_UUIDs = context.getObjectPrimitiveUUIDs(tube);

    engine.step(100);
    engine.updateContextGeometry();
    context.markGeometryClean();
    engine.step(100);
    engine.updateContextGeometry();

    // A renderer can find what moved from the dirty flags, instead of checking everything
    DOCTEST_CHECK(context.isPrimitiveDirty(moving_UUIDs.front()));
    DOCTEST_CHECK(!context.isPrimitiveDirty(fixed_UUIDs.front()));
    DOCTEST_CHECK(!context.isPrimitiveDirty(tube_UUIDs.front()));

    // Nothing has stepped, so a second copy has nothing to touch
    context.markGeometryClean();
    engine.updateContextGeometry();
    DOCTEST_CHECK(!context.isPrimitiveDirty(moving_UUIDs.front()));

    // Showing another instance moves the geometry back
    uint other = engine.createInstance();
    engine.updateContextGeometry(other);
    DOCTEST_CHECK(context.isPrimitiveDirty(moving_UUIDs.front()));
    vec3 mean = make_vec3(0, 0, 0);
    std::vector<vec3> vertices = getAllVertices(context, {moving_sphere});
    for (const vec3 &vertex: vertices) {
        mean = mean + vertex;
    }
    mean = mean / float(vertices.size());
    DOCTEST_CHECK((mean - pendulum.links[1].position).magnitude() < 1e-3f);
}

DOCTEST_TEST_CASE("PhysicsEngine - body poses can be recorded, and shown again to move the Context geometry") {
    Context context;
    PhysicsEngine engine(&context);
    engine.disableMessages();
    PhysicsArticulation pendulum = makePendulum("pendulum", 1.f, 0.5f, 0.3f);
    uint pendulumID = engine.addArticulation(pendulum);
    uint moving_sphere = context.addSphereObject(6, pendulum.links[1].position, 0.05f);
    engine.bindObjectToLink(moving_sphere, pendulumID, 1);
    engine.initialize();

    // One body per link, each once even though the bob also carries the sphere
    DOCTEST_REQUIRE(engine.getDisplayBodyCount() == 2);
    const std::vector<std::string> names = engine.getDisplayBodyNames();
    DOCTEST_CHECK(names == std::vector<std::string>{"pendulum_pivot", "pendulum_bob"});

    // A recorded pose is where the body was, and showing it again puts the geometry back there
    engine.step(100);
    std::vector<float> recorded(7 * 2);
    engine.getDisplayBodyPoses(recorded.data());
    const vec3 recorded_bob = make_vec3(recorded[7], recorded[8], recorded[9]);
    DOCTEST_CHECK((recorded_bob - engine.getLinkPosition(pendulumID, 1)).magnitude() < 1e-6f);
    DOCTEST_CHECK(recorded[10] * recorded[10] + recorded[11] * recorded[11] + recorded[12] * recorded[12] + recorded[13] * recorded[13] == doctest::Approx(1.f));
    engine.step(200);
    engine.updateContextGeometry();

    auto sphereCenter = [&]() {
        vec3 mean = make_vec3(0, 0, 0);
        const std::vector<vec3> vertices = getAllVertices(context, {moving_sphere});
        for (const vec3 &vertex: vertices) {
            mean = mean + vertex;
        }
        return mean / float(vertices.size());
    };
    DOCTEST_REQUIRE((sphereCenter() - recorded_bob).magnitude() > 0.01f);
    engine.showDisplayBodyPoses(recorded.data());
    DOCTEST_CHECK((sphereCenter() - recorded_bob).magnitude() < 1e-3f);

    // A pose from elsewhere, such as another simulator: the bob moved a meter along x, with an unnormalized orientation
    std::vector<float> shifted = recorded;
    shifted[7] += 1.f;
    for (int k = 10; k < 14; k++) {
        shifted[k] *= 2.f;
    }
    engine.showDisplayBodyPoses(shifted.data());
    DOCTEST_CHECK((sphereCenter() - (recorded_bob + make_vec3(1, 0, 0))).magnitude() < 1e-3f);

    std::vector<float> degenerate = recorded;
    std::fill(degenerate.begin() + 10, degenerate.begin() + 14, 0.f);
    DOCTEST_CHECK_THROWS(engine.showDisplayBodyPoses(degenerate.data()));
    DOCTEST_CHECK_THROWS(engine.getDisplayBodyPoses(recorded.data(), 3));
}

DOCTEST_TEST_CASE("PhysicsEngine - a tolerance ignores small motion, and slow drift still arrives") {
    Context context;
    PhysicsEngine engine(&context);
    engine.disableMessages();
    uint pendulumID = engine.addArticulation(makePendulum("pendulum", 1.f, 0.5f, 0.2f));
    uint sphere = context.addSphereObject(6, make_vec3(0.1f, 0, 0.5f), 0.05f);
    engine.bindObjectToLink(sphere, pendulumID, 1);
    engine.setContextUpdateTolerance(0.01f);
    DOCTEST_CHECK_THROWS(engine.setContextUpdateTolerance(-1.f));
    engine.initialize();
    const uint UUID = context.getObjectPrimitiveUUIDs(sphere).front();

    engine.updateContextGeometry();
    context.markGeometryClean();

    // One step moves the bob by much less than a centimeter
    engine.step();
    engine.updateContextGeometry();
    DOCTEST_CHECK(!context.isPrimitiveDirty(UUID));

    // Keep stepping: each step is under the tolerance, but what they add up to is not, so the geometry has to move at some point
    bool moved = false;
    for (int s = 0; s < 300 && !moved; s++) {
        engine.step();
        engine.updateContextGeometry();
        moved = context.isPrimitiveDirty(UUID);
    }
    DOCTEST_CHECK(moved);
}

DOCTEST_TEST_CASE("PhysicsEngine - model and state are available directly") {
    Context context;
    PhysicsEngine engine(&context);
    engine.disableMessages();
    uint pendulumID = engine.addArticulation(makePendulum("pendulum", 1.f, 0.5f, 0.3f));
    engine.initialize();
    engine.step(50);

    const mjModel *model = engine.getMuJoCoModel();
    const mjData *data = engine.getMuJoCoData();
    int body_ID = mj_name2id(model, mjOBJ_BODY, "pendulum_bob");
    DOCTEST_REQUIRE(body_ID >= 0);
    vec3 position = engine.getLinkPosition(pendulumID, 1);
    DOCTEST_CHECK(float(data->xpos[3 * body_ID]) == position.x);
    DOCTEST_CHECK(float(data->xpos[3 * body_ID + 2]) == position.z);
    DOCTEST_CHECK(float(data->time) == engine.getSimulationTime());
}

DOCTEST_TEST_CASE("PhysicsEngine - shapes and joints of every type compile") {
    Context context;
    PhysicsEngine engine(&context);
    engine.disableMessages();

    PhysicsArticulation articulation = makePendulum("shapes", 1.f, 0.5f, 0.f);
    PhysicsLink &bob = articulation.links[1];
    bob.stiffness = 1.f;
    bob.damping = 0.1f;
    bob.armature = 1e-4f;
    bob.max_rotation = 1.f;
    PhysicsCollisionShape capsule;
    capsule.type = PHYSICS_SHAPE_CAPSULE;
    capsule.size = make_vec3(0.01f, 0.05f, 0.f);
    bob.shapes.push_back(capsule);
    PhysicsCollisionShape box;
    box.type = PHYSICS_SHAPE_BOX;
    box.size = make_vec3(0.01f, 0.02f, 0.03f);
    box.position = make_vec3(0.1f, 0, 0);
    box.orientation[0] = std::sqrt(0.5);
    box.orientation[3] = std::sqrt(0.5);
    bob.shapes.push_back(box);
    PhysicsCollisionShape ellipsoid;
    ellipsoid.type = PHYSICS_SHAPE_ELLIPSOID;
    ellipsoid.size = make_vec3(0.01f, 0.02f, 0.03f);
    bob.shapes.push_back(ellipsoid);
    PhysicsCollisionShape mesh;
    mesh.type = PHYSICS_SHAPE_CONVEX_MESH;
    mesh.mesh_vertices = {make_vec3(0, 0, 0), make_vec3(0.1f, 0, 0), make_vec3(0, 0.1f, 0), make_vec3(0, 0, 0.1f)};
    bob.shapes.push_back(mesh);

    PhysicsLink welded;
    welded.name = "welded";
    welded.parent_index = 1;
    welded.position = bob.position + make_vec3(0.1f, 0, 0);
    welded.mass = 0.1f;
    welded.inertia_diagonal = make_vec3(1e-5f, 1e-5f, 1e-5f);
    articulation.links.push_back(welded);

    engine.addArticulation(articulation);
    DOCTEST_CHECK_NOTHROW(engine.initialize());
    DOCTEST_CHECK(engine.getLinkCount() == 3);

    const mjModel *model = engine.getMuJoCoModel();
    DOCTEST_CHECK(model->njnt == 1);
    DOCTEST_CHECK(model->nmesh == 1);
    DOCTEST_CHECK_NOTHROW(engine.step(10));
}

DOCTEST_TEST_CASE("PhysicsEngine - a strip of hinged plates droops under its own weight as beam theory says") {
    // Size and weight of a leaflet, stiff enough that the droop is small and the linear theory holds: w L^4 / (8 D) for a uniform strip clamped at one end
    const float length = 0.06f;
    const float width = 0.03f;
    const float mass_per_area = 0.05f;
    const float expected_droop = 0.02f * length;
    const float bending_stiffness = mass_per_area * 9.81f * powf(length, 4) / (8.f * expected_droop);

    for (uint plate_count: {1u, 2u, 3u, 6u}) {
        DOCTEST_CAPTURE(plate_count);
        Context context;
        PhysicsEngine engine(&context);
        const uint strip = engine.addArticulation(makeHingedStrip(plate_count, length, width, mass_per_area * length * width, bending_stiffness, false));
        engine.initialize();
        engine.step(1000);
        const vec3 tip = engine.getLinkPointPosition(strip, plate_count, make_vec3(length, 0, 0));
        DOCTEST_CHECK(-tip.z == doctest::Approx(expected_droop).epsilon(0.02));
        // Hinges about y leave the strip in its own vertical plane
        DOCTEST_CHECK(std::abs(tip.y) < 1e-6f);
    }
}

DOCTEST_TEST_CASE("PhysicsEngine - a spring preload holds a soft strip in its rest pose against gravity, and it springs back when pushed") {
    const float length = 0.06f;
    const float width = 0.03f;
    const float mass_per_area = 0.05f;
    const uint plate_count = 3;
    const vec3 rest_tip = make_vec3(length, 0, 0);
    // Soft enough that the strip hangs far down without the preload
    const float bending_stiffness = mass_per_area * 9.81f * powf(length, 4) / (8.f * 0.3f * length);

    for (PhysicsJointType base_joint: {PHYSICS_JOINT_HINGE, PHYSICS_JOINT_BALL}) {
        DOCTEST_CAPTURE(base_joint);
        float sag[2];
        for (bool preloaded: {false, true}) {
            Context context;
            PhysicsEngine engine(&context);
            const uint strip = engine.addArticulation(makeHingedStrip(plate_count, length, width, mass_per_area * length * width, bending_stiffness, preloaded, base_joint));
            engine.initialize();
            engine.step(1000);
            sag[preloaded] = (engine.getLinkPointPosition(strip, plate_count, rest_tip) - rest_tip).magnitude();

            if (preloaded) {
                // Bend every joint by hand, and let go
                mjData *data = engine.getMuJoCoData();
                const mjModel *model = engine.getMuJoCoModel();
                for (int joint = 0; joint < model->njnt; joint++) {
                    mjtNum *q = data->qpos + model->jnt_qposadr[joint];
                    if (model->jnt_type[joint] == mjJNT_HINGE) {
                        q[0] = 0.5;
                    } else {
                        const mjtNum axis[3] = {0, 1, 0};
                        mju_axisAngle2Quat(q, axis, 0.5);
                    }
                }
                mj_forward(model, data);
                DOCTEST_CHECK((engine.getLinkPointPosition(strip, plate_count, rest_tip) - rest_tip).magnitude() > 0.3f * length);
                // One second is many times the damping time constant
                engine.step(static_cast<uint>(std::lround(1.0 / model->opt.timestep)));
                DOCTEST_CHECK((engine.getLinkPointPosition(strip, plate_count, rest_tip) - rest_tip).magnitude() < 0.01f * length);
            }
        }
        DOCTEST_CHECK(sag[0] > 0.15f * length);
        DOCTEST_CHECK(sag[1] < 1e-3f * length);
    }
}

DOCTEST_TEST_CASE("PhysicsEngine - a spring preload does not lift links when gravity is off") {
    Context context;
    PhysicsEngine engine(&context);
    const uint strip = engine.addArticulation(makeHingedStrip(3, 0.06f, 0.03f, 1e-4f, 1e-5f, true, PHYSICS_JOINT_BALL));
    PhysicsEngineParameters params;
    params.gravity = false;
    engine.initialize(params);
    engine.step(500);
    DOCTEST_CHECK((engine.getLinkPointPosition(strip, 3, make_vec3(0.06f, 0, 0)) - make_vec3(0.06f, 0, 0)).magnitude() < 1e-6f);
}

DOCTEST_TEST_CASE("PhysicsEngine - a hinge turns about its own axis only, up to its limit") {
    Context context;
    PhysicsEngine engine(&context);
    PhysicsArticulation strip = makeHingedStrip(2, 0.06f, 0.03f, 1e-4f, 1e-6f, false);
    // A pivot whose axis is vertical does not give way to gravity, and one that is horizontal swings until its limit stops it
    strip.links[1].hinge_axis = make_vec3(0, 0, 2.f);
    strip.links[2].max_rotation = 0.4f;
    const uint stripID = engine.addArticulation(strip);
    engine.initialize();
    engine.step(2000);
    DOCTEST_CHECK((engine.getLinkPosition(stripID, 1) - strip.links[1].position).magnitude() < 1e-5f);
    const vec3 direction = engine.getLinkPointPosition(stripID, 2, make_vec3(0.06f, 0, 0)) - engine.getLinkPointPosition(stripID, 2, make_vec3(0.03f, 0, 0));
    DOCTEST_CHECK(std::atan2(-direction.z, direction.x) == doctest::Approx(0.4f).epsilon(0.05));
}

DOCTEST_TEST_CASE("PhysicsEngine - a polymesh bound by its vertices bends with the links and stays in one piece") {
    Context context;
    // A flat strip of 6 x 2 cells along x, with shared vertices
    const float length = 0.06f;
    const float width = 0.03f;
    const uint Nx = 6;
    const uint Ny = 2;
    std::vector<vec3> vertices;
    for (uint j = 0; j <= Ny; j++) {
        for (uint i = 0; i <= Nx; i++) {
            vertices.push_back(make_vec3(length * float(i) / float(Nx), width * (float(j) / float(Ny) - 0.5f), 0));
        }
    }
    std::vector<int3> faces;
    std::vector<uint> face_UUIDs;
    for (uint j = 0; j < Ny; j++) {
        for (uint i = 0; i < Nx; i++) {
            const int a = int(j * (Nx + 1) + i);
            for (const int3 &face: {make_int3(a, a + 1, a + int(Nx) + 2), make_int3(a, a + int(Nx) + 2, a + int(Nx) + 1)}) {
                faces.push_back(face);
                face_UUIDs.push_back(context.addTriangle(vertices[face.x], vertices[face.y], vertices[face.z], RGB::green));
            }
        }
    }
    const uint objID = context.addPolymeshObject(face_UUIDs);
    context.setPolymeshObjectTopology(objID, vertices, faces, face_UUIDs, {}, {}, NORMAL_SOURCE_NONE);

    const uint plate_count = 3;
    PhysicsEngine engine(&context);
    const uint strip = engine.addArticulation(makeHingedStrip(plate_count, length, width, 1e-4f, 2e-6f, false));
    std::vector<uint> link_of_vertex;
    for (const vec3 &vertex: vertices) {
        link_of_vertex.push_back(1 + std::min(plate_count - 1, uint(vertex.x / length * float(plate_count) + 1e-3f)));
    }
    DOCTEST_CHECK_THROWS(engine.bindPolymeshVerticesToLinks(objID, strip, std::vector<uint>(3, 1)));
    DOCTEST_CHECK_THROWS(engine.bindPolymeshVerticesToLinks(objID, strip, std::vector<uint>(vertices.size(), 9)));
    engine.bindPolymeshVerticesToLinks(objID, strip, link_of_vertex);
    engine.initialize();
    engine.step(500);
    engine.updateContextGeometry();

    const std::vector<vec3> bent = context.getPolymeshObjectVertices(objID);
    DOCTEST_CHECK(bent.back().z < -0.01f);
    float largest_error = 0.f;
    for (size_t v = 0; v < bent.size(); v++) {
        largest_error = std::max(largest_error, (bent[v] - engine.getLinkPointPosition(strip, link_of_vertex[v], vertices[v])).magnitude());
    }
    DOCTEST_CHECK(largest_error < 1e-5f);
    // Every facet still has its corners at the shared vertices, and the strip bends without stretching
    float area = 0.f;
    for (size_t f = 0; f < faces.size(); f++) {
        const std::vector<vec3> corners = context.getPrimitiveVertices(face_UUIDs[f]);
        DOCTEST_CHECK((corners[0] - bent[faces[f].x]).magnitude() < 1e-6f);
        DOCTEST_CHECK((corners[1] - bent[faces[f].y]).magnitude() < 1e-6f);
        DOCTEST_CHECK((corners[2] - bent[faces[f].z]).magnitude() < 1e-6f);
        area += context.getPrimitiveArea(face_UUIDs[f]);
    }
    DOCTEST_CHECK(area == doctest::Approx(length * width).epsilon(1e-3));
}

DOCTEST_TEST_CASE("PhysicsEngine - unusable hinges and preloads are reported") {
    Context context;
    PhysicsEngine engine(&context);
    PhysicsArticulation strip = makeHingedStrip(2, 0.06f, 0.03f, 1e-4f, 1e-4f, false);
    strip.links[1].hinge_axis = make_vec3(0, 0, 0);
    DOCTEST_CHECK_THROWS(static_cast<void>(engine.addArticulation(strip)));
    // A preload needs a spring to carry it
    strip = makeHingedStrip(2, 0.06f, 0.03f, 1e-4f, 1e-4f, true);
    strip.links[2].stiffness = 0.f;
    DOCTEST_CHECK_THROWS(static_cast<void>(engine.addArticulation(strip)));
    strip = makeHingedStrip(2, 0.06f, 0.03f, 1e-4f, 1e-4f, true);
    strip.links[2].joint_type = PHYSICS_JOINT_WELDED;
    DOCTEST_CHECK_THROWS(static_cast<void>(engine.addArticulation(strip)));
    // A ball joint cannot be wound up by more than half a turn
    strip = makeHingedStrip(2, 0.06f, 0.03f, 1e-4f, 1e-4f, true, PHYSICS_JOINT_BALL);
    strip.links[1].spring_preload = make_vec3(0, 4.f * strip.links[1].stiffness, 0);
    DOCTEST_CHECK_THROWS(static_cast<void>(engine.addArticulation(strip)));
}

DOCTEST_TEST_CASE("PhysicsEngine - misuse is reported") {
    Context context;

    PhysicsEngine engine(&context);
    engine.disableMessages();

    // Nothing to simulate yet
    DOCTEST_CHECK_THROWS(engine.initialize());
    DOCTEST_CHECK_THROWS(engine.step());
    DOCTEST_CHECK_THROWS(engine.stepInstances());
    DOCTEST_CHECK_THROWS(engine.createInstance());
    DOCTEST_CHECK_THROWS(static_cast<void>(engine.getMuJoCoModel()));
    DOCTEST_CHECK_THROWS(static_cast<void>(engine.getMuJoCoData()));
    DOCTEST_CHECK_THROWS(static_cast<void>(engine.getLinkOverlapCount()));
    DOCTEST_CHECK_THROWS(static_cast<void>(engine.getMaxLinkOverlapDepth()));
    DOCTEST_CHECK_THROWS(static_cast<void>(engine.getMaxLinkSpeed()));
    DOCTEST_CHECK_THROWS(engine.addKinematicBox(nullorigin, make_vec3(0.1f, 0.f, 0.1f)));

    // Invalid articulations
    DOCTEST_CHECK_THROWS(engine.addArticulation(PhysicsArticulation()));
    PhysicsArticulation no_links;
    no_links.name = "no_links";
    DOCTEST_CHECK_THROWS(engine.addArticulation(no_links));
    PhysicsArticulation child_first = makePendulum("child_first", 1.f, 0.5f, 0.f);
    std::swap(child_first.links[0], child_first.links[1]);
    DOCTEST_CHECK_THROWS(engine.addArticulation(child_first));
    PhysicsArticulation bad_exclusion = makePendulum("bad_exclusion", 1.f, 0.5f, 0.f);
    bad_exclusion.contact_exclusions.emplace_back(0, 2);
    DOCTEST_CHECK_THROWS(engine.addArticulation(bad_exclusion));

    uint pendulumID = engine.addArticulation(makePendulum("pendulum", 1.f, 0.5f, 0.f));
    DOCTEST_CHECK_THROWS(engine.addArticulation(makePendulum("pendulum", 1.f, 0.5f, 0.f)));

    // Invalid bindings
    uint sphere_objID = context.addSphereObject(10, make_vec3(0, 0, 0), 0.1f);
    DOCTEST_CHECK_THROWS(engine.bindObjectToLink(sphere_objID + 100, pendulumID, 0));
    DOCTEST_CHECK_THROWS(engine.bindObjectToLink(sphere_objID, pendulumID, 2));
    DOCTEST_CHECK_THROWS(engine.bindObjectToLink(sphere_objID, pendulumID + 1, 0));
    DOCTEST_CHECK_THROWS(engine.bindObjectToBody(sphere_objID + 100, "pendulum_bob"));
    DOCTEST_CHECK_THROWS(engine.addModelFile("does_not_exist.urdf", "x/"));
    DOCTEST_CHECK_THROWS(engine.addPositionServo("j", 0.f, 1.f));
    DOCTEST_CHECK_THROWS(engine.bindTubeNodesToLinks(sphere_objID, pendulumID, {0}));
    uint tube_objID = context.addTubeObject(4, {make_vec3(0, 0, 0), make_vec3(0, 0, 1)}, {0.1f, 0.1f});
    DOCTEST_CHECK_THROWS(engine.bindTubeNodesToLinks(tube_objID, pendulumID, {0}));
    DOCTEST_CHECK_THROWS(engine.bindTubeNodesToLinks(tube_objID, pendulumID, {0, 5}));

    // Invalid settings
    PhysicsEngineParameters params;
    params.contact_time_constant = 1.5f * params.timestep;
    DOCTEST_CHECK_THROWS(engine.initialize(params));
    params = PhysicsEngineParameters();
    params.articulation_collision_margin = -0.001f;
    DOCTEST_CHECK_THROWS(engine.initialize(params));
    params = PhysicsEngineParameters();
    params.timestep = 0.f;
    DOCTEST_CHECK_THROWS(engine.initialize(params));
    params = PhysicsEngineParameters();
    params.memory_arena_megabytes = -1.f;
    DOCTEST_CHECK_THROWS(engine.initialize(params));

    engine.initialize();

    DOCTEST_CHECK_THROWS(engine.initialize());
    DOCTEST_CHECK_THROWS(engine.addArticulation(makePendulum("late", 1.f, 0.5f, 0.f)));
    DOCTEST_CHECK_THROWS(engine.addKinematicBox(nullorigin, make_vec3(0.1f, 0.1f, 0.1f)));
    DOCTEST_CHECK_THROWS(engine.bindObjectToLink(sphere_objID, pendulumID, 0));
    DOCTEST_CHECK_THROWS(engine.setKinematicBoxPosition(0, nullorigin, nullorigin));
    DOCTEST_CHECK_THROWS(engine.step(1, 1));
    DOCTEST_CHECK_THROWS(engine.resetInstance(1));
    DOCTEST_CHECK_THROWS(engine.updateContextGeometry(1));
    DOCTEST_CHECK_THROWS(static_cast<void>(engine.getMuJoCoData(1)));
    DOCTEST_CHECK_THROWS(static_cast<void>(engine.getLinkPosition(pendulumID + 1, 0)));
    DOCTEST_CHECK_THROWS(static_cast<void>(engine.getLinkPosition(pendulumID, engine.getLinkCount())));
}

DOCTEST_TEST_CASE("PhysicsEngine - detachable link is held until released, then falls freely") {
    Context context;
    PhysicsArticulation branch = makePendulum("branch", 1.f, 0.5f, 0.f);
    branch.links[1].joint_type = PHYSICS_JOINT_DETACHABLE;
    PhysicsEngine engine(&context);
    engine.disableMessages();
    uint branchID = engine.addArticulation(branch);
    engine.initialize();
    uint other_instance = engine.createInstance();

    vec3 rest = engine.getLinkPosition(branchID, 1);
    engine.stepInstances(500, 2);

    // Held rigidly against gravity in every instance
    DOCTEST_CHECK(!engine.isLinkDetached(branchID, 1));
    DOCTEST_CHECK((engine.getLinkPosition(branchID, 1) - rest).magnitude() < 5e-3f);
    DOCTEST_CHECK((engine.getLinkPosition(branchID, 1, other_instance) - rest).magnitude() < 5e-3f);

    // Released in one instance only: that one falls as a free body, and the other stays put
    vec3 before_fall = engine.getLinkPosition(branchID, 1);
    engine.detachLink(branchID, 1);
    DOCTEST_CHECK(engine.isLinkDetached(branchID, 1));
    DOCTEST_CHECK(!engine.isLinkDetached(branchID, 1, other_instance));
    const uint fall_steps = 150;
    engine.stepInstances(fall_steps, 2);
    const float fall_time = float(fall_steps) * engine.getTimestep();
    const float fallen = before_fall.z - engine.getLinkPosition(branchID, 1).z;
    DOCTEST_CHECK(fallen == doctest::Approx(0.5f * 9.81f * fall_time * fall_time).epsilon(0.05));
    DOCTEST_CHECK((engine.getLinkPosition(branchID, 1, other_instance) - rest).magnitude() < 5e-3f);

    // Resetting restores the joint
    engine.resetInstance(0);
    DOCTEST_CHECK(!engine.isLinkDetached(branchID, 1));
    DOCTEST_CHECK((engine.getLinkPosition(branchID, 1) - rest).magnitude() < 1e-4f);

    // Only detachable links can be released
    DOCTEST_CHECK_THROWS(engine.detachLink(branchID, 0));
    DOCTEST_CHECK_THROWS(static_cast<void>(engine.isLinkDetached(branchID, 0)));
}

DOCTEST_TEST_CASE("PhysicsEngine - the load on a detachable link is what holds it") {
    Context context;
    PhysicsArticulation branch = makePendulum("branch", 1.f, 0.5f, 0.f);
    branch.links[1].joint_type = PHYSICS_JOINT_DETACHABLE;
    PhysicsEngine engine(&context);
    engine.disableMessages();
    uint branchID = engine.addArticulation(branch);
    engine.initialize();
    engine.step(500);

    // Holding up a 1 kg link
    DOCTEST_CHECK(engine.getDetachableLinkLoad(branchID, 1) == doctest::Approx(9.81f).epsilon(0.02));

    // Pulling down on it with another 20 N adds to the load
    mjData *data = engine.getMuJoCoData();
    const int body = mj_name2id(engine.getMuJoCoModel(), mjOBJ_BODY, "branch_bob");
    DOCTEST_REQUIRE(body >= 0);
    data->xfrc_applied[6 * body + 2] = -20.;
    engine.step(500);
    DOCTEST_CHECK(engine.getDetachableLinkLoad(branchID, 1) == doctest::Approx(29.81f).epsilon(0.02));

    // Nothing holds it once released
    data->xfrc_applied[6 * body + 2] = 0.;
    engine.detachLink(branchID, 1);
    engine.step();
    DOCTEST_CHECK(engine.getDetachableLinkLoad(branchID, 1) == doctest::Approx(0.f));

    DOCTEST_CHECK_THROWS(static_cast<void>(engine.getDetachableLinkLoad(branchID, 0)));
}

DOCTEST_TEST_CASE("PhysicsEngine - a link with a detach force is released by itself when the load passes it, in its own instance only") {
    Context context;
    PhysicsArticulation branch = makePendulum("branch", 1.f, 0.5f, 0.f);
    branch.links[1].joint_type = PHYSICS_JOINT_DETACHABLE;
    PhysicsEngine engine(&context);
    engine.disableMessages();
    uint branchID = engine.addArticulation(branch);
    engine.initialize();
    engine.createInstance();
    const int body = mj_name2id(engine.getMuJoCoModel(), mjOBJ_BODY, "branch_bob");

    // Holding up its 1 kg, the link stays below a 15 N limit; pulled down with 10 N more, it passes it
    engine.setDetachForce(branchID, 1, 15.f, 0);
    engine.setDetachForce(branchID, 1, 50.f, 1);
    for (uint instance = 0; instance < 2; instance++) {
        engine.step(300, instance);
        DOCTEST_CHECK_FALSE(engine.isLinkDetached(branchID, 1, instance));
        engine.getMuJoCoData(instance)->xfrc_applied[6 * body + 2] = -10.;
        engine.step(300, instance);
    }
    DOCTEST_CHECK(engine.isLinkDetached(branchID, 1, 0));
    DOCTEST_CHECK(engine.getLoadDetachmentCount(0) == 1);
    DOCTEST_CHECK_FALSE(engine.isLinkDetached(branchID, 1, 1));
    DOCTEST_CHECK(engine.getLoadDetachmentCount(1) == 0);

    // The load at release can be read until the next step
    {
        Context fresh_context;
        PhysicsEngine fresh(&fresh_context);
        fresh.disableMessages();
        uint freshID = fresh.addArticulation(branch);
        fresh.initialize();
        fresh.step(300);
        fresh.setDetachForce(freshID, 1, 15.f);
        fresh.getMuJoCoData()->xfrc_applied[6 * body + 2] = -10.;
        uint steps = 0;
        while (!fresh.isLinkDetached(freshID, 1) && steps < 1000) {
            fresh.step();
            steps++;
        }
        DOCTEST_REQUIRE(fresh.isLinkDetached(freshID, 1));
        DOCTEST_CHECK(fresh.getDetachableLinkLoad(freshID, 1) > 15.f);
    }

    // Reset attaches the link again, clears the count, and keeps the force
    engine.resetInstance(0);
    DOCTEST_CHECK_FALSE(engine.isLinkDetached(branchID, 1, 0));
    DOCTEST_CHECK(engine.getLoadDetachmentCount(0) == 0);
    engine.getMuJoCoData(0)->xfrc_applied[6 * body + 2] = -10.;
    engine.step(300, 0);
    DOCTEST_CHECK(engine.isLinkDetached(branchID, 1, 0));

    // A cleared force releases nothing
    engine.resetInstance(0);
    engine.clearDetachForces(0);
    engine.getMuJoCoData(0)->xfrc_applied[6 * body + 2] = -10.;
    engine.step(300, 0);
    DOCTEST_CHECK_FALSE(engine.isLinkDetached(branchID, 1, 0));

    DOCTEST_CHECK_THROWS(engine.setDetachForce(branchID, 0, 10.f));
    DOCTEST_CHECK_THROWS(engine.setDetachForce(branchID, 1, 0.f));
    DOCTEST_CHECK_THROWS(engine.setDetachForce(branchID, 1, 10.f, 5));
}

DOCTEST_TEST_CASE("PhysicsEngine - memory arena of each instance") {
    auto arenaBytes = [](bool articulation_collisions, float megabytes) {
        Context context;
        PhysicsEngine engine(&context);
        engine.disableMessages();
        PhysicsArticulation pendulum;
        pendulum.name = "pendulum";
        PhysicsLink link;
        link.name = "bob";
        link.position = make_vec3(0, 0, 1);
        link.mass = 0.1f;
        link.inertia_diagonal = make_vec3(1e-4f, 1e-4f, 1e-4f);
        link.joint_type = PHYSICS_JOINT_BALL;
        PhysicsCollisionShape shape;
        shape.type = PHYSICS_SHAPE_SPHERE;
        shape.size.x = 0.02f;
        link.shapes.push_back(shape);
        pendulum.links.push_back(link);
        engine.addArticulation(pendulum);
        PhysicsEngineParameters params;
        params.articulation_collisions = articulation_collisions;
        params.memory_arena_megabytes = megabytes;
        engine.initialize(params);
        engine.createInstance();
        engine.step(10);
        return static_cast<double>(engine.getMuJoCoModel()->narena);
    };
    const double megabyte = 1024.0 * 1024.0;
    // Chosen automatically, a large arena for articulation collisions and one sized by the collision search otherwise
    DOCTEST_CHECK(arenaBytes(true, 0.f) == doctest::Approx(512 * megabyte));
    DOCTEST_CHECK(arenaBytes(false, 0.f) < 512 * megabyte);
    // Or the size asked for, either way
    DOCTEST_CHECK(arenaBytes(true, 8.f) == doctest::Approx(8 * megabyte).epsilon(0.001));
    DOCTEST_CHECK(arenaBytes(false, 24.f) == doctest::Approx(24 * megabyte).epsilon(0.001));
}

DOCTEST_TEST_CASE("PhysicsEngine - welded links merged into the body that carries them simulate as they would on their own") {
    // A post welded to the world, an arm welded to it, a swinging link hung from the arm with a tip welded below it, and a detachable fruit on the post
    auto makeTree = []() {
        PhysicsArticulation tree;
        tree.name = "tree";
        auto addLink = [&](const std::string &name, int parent, const vec3 &position, PhysicsJointType joint, float mass, const vec3 &shape_offset) {
            PhysicsLink link;
            link.name = name;
            link.parent_index = parent;
            link.position = position;
            link.mass = mass;
            link.inertia_diagonal = make_vec3(1e-3f, 2e-3f, 3e-3f) * mass;
            link.joint_type = joint;
            link.stiffness = 0.5f;
            link.damping = 0.05f;
            link.label = name;
            PhysicsCollisionShape shape;
            shape.type = PHYSICS_SHAPE_SPHERE;
            shape.size.x = 0.02f;
            shape.position = shape_offset;
            link.shapes.push_back(shape);
            tree.links.push_back(link);
        };
        addLink("post", -1, make_vec3(0, 0, 1), PHYSICS_JOINT_WELDED, 1.f, make_vec3(0, 0, 0));
        addLink("arm", 0, make_vec3(0.3f, 0, 1.1f), PHYSICS_JOINT_WELDED, 0.5f, make_vec3(0.05f, 0, 0));
        addLink("swing", 1, make_vec3(0.5f, 0, 0.9f), PHYSICS_JOINT_BALL, 0.4f, make_vec3(0, 0, 0));
        addLink("tip", 2, make_vec3(0.6f, 0.05f, 0.7f), PHYSICS_JOINT_WELDED, 0.3f, make_vec3(0, 0.02f, 0));
        addLink("fruit", 0, make_vec3(-0.2f, 0, 0.9f), PHYSICS_JOINT_DETACHABLE, 0.15f, make_vec3(0, 0, 0));
        return tree;
    };

    struct Run {
        std::vector<vec3> positions;
        float speed;
        float displacement;
        int bodies;
    };
    auto simulate = [&](bool merge, uint steps) {
        Context context;
        PhysicsEngine engine(&context);
        engine.disableMessages();
        uint treeID = engine.addArticulation(makeTree());
        PhysicsEngineParameters params;
        params.merge_welded_links = merge;
        engine.initialize(params);
        engine.step(steps);
        Run run;
        for (uint i = 0; i < 5; i++) {
            run.positions.push_back(engine.getLinkPosition(treeID, i));
        }
        run.speed = engine.getMaxLinkSpeed();
        run.displacement = engine.getMaxLinkDisplacement();
        run.bodies = engine.getMuJoCoModel()->nbody;
        return run;
    };

    // The swinging link and its tip swing the same, carried as one body or as two, and the fruit hangs from its weld the same
    const Run separate = simulate(false, 300);
    const Run merged = simulate(true, 300);
    DOCTEST_CHECK(merged.bodies < separate.bodies);
    for (uint i = 0; i < 5; i++) {
        INFO("link " << i);
        DOCTEST_CHECK((merged.positions[i] - separate.positions[i]).magnitude() < 2e-4f);
    }
    DOCTEST_CHECK((separate.positions[3] - make_vec3(0.6f, 0.05f, 0.7f)).magnitude() > 0.01f); // the tip did swing
    DOCTEST_CHECK((merged.positions[4] - make_vec3(-0.2f, 0, 0.9f)).magnitude() < 1e-3f); // the fruit stays where its weld holds it
    DOCTEST_CHECK(merged.speed == doctest::Approx(separate.speed).epsilon(0.02));
    DOCTEST_CHECK(merged.displacement == doctest::Approx(separate.displacement).epsilon(0.02));

    // Which links have bodies of their own, and which body carries each of the others
    Context context;
    PhysicsEngine engine(&context);
    engine.disableMessages();
    uint treeID = engine.addArticulation(makeTree());
    engine.initialize();
    DOCTEST_CHECK_FALSE(engine.hasOwnBody(treeID, 0)); // welded to the world, with no jointed child
    DOCTEST_CHECK(engine.getLinkBodyID(treeID, 0) == 0);
    DOCTEST_CHECK(engine.hasOwnBody(treeID, 1)); // the swinging link must not collide with it, as a child never does with its parent body
    DOCTEST_CHECK(engine.hasOwnBody(treeID, 2));
    DOCTEST_CHECK_FALSE(engine.hasOwnBody(treeID, 3));
    DOCTEST_CHECK(engine.getLinkBodyID(treeID, 3) == engine.getLinkBodyID(treeID, 2));
    DOCTEST_CHECK(engine.hasOwnBody(treeID, 4));
    DOCTEST_CHECK_THROWS(static_cast<void>(engine.hasOwnBody(treeID, 5)));

    // Every collision shape still names its link, including those carried by another body or the world
    const mjModel *model = engine.getMuJoCoModel();
    std::vector<int> shapes_per_link(5, 0);
    for (int geom_ID = 0; geom_ID < model->ngeom; geom_ID++) {
        uint articulationID = 0;
        uint link = 0;
        if (engine.getGeomLink(geom_ID, articulationID, link)) {
            DOCTEST_CHECK(articulationID == treeID);
            DOCTEST_CHECK(model->geom_bodyid[geom_ID] == engine.getLinkBodyID(treeID, link));
            shapes_per_link[link]++;
        }
    }
    DOCTEST_CHECK(shapes_per_link == std::vector<int>{1, 1, 1, 1, 1});
    uint articulationID = 0;
    uint link = 0;
    const int ground = mj_name2id(model, mjOBJ_GEOM, "ground");
    DOCTEST_REQUIRE(ground >= 0);
    DOCTEST_CHECK_FALSE(engine.getGeomLink(ground, articulationID, link));
    DOCTEST_CHECK_THROWS(static_cast<void>(engine.getGeomLink(model->ngeom, articulationID, link)));
}

DOCTEST_TEST_CASE("PhysicsEngine - instances reset to a pose set from a settled instance") {
    Context context;
    PhysicsEngine engine(&context);
    engine.disableMessages();
    uint pendulumID = engine.addArticulation(makePendulum("pendulum", 1.f, 0.5f, 0.6f));
    engine.initialize();
    const vec3 built = engine.getLinkPosition(pendulumID, 1);

    // Damped by nothing, so stop it where it is by keeping only its pose
    engine.step(100);
    // Body positions are found at the start of each step, so bring them up to the joint positions the step ended with
    mj_forward(engine.getMuJoCoModel(), engine.getMuJoCoData());
    const vec3 moved = engine.getLinkPosition(pendulumID, 1);
    DOCTEST_REQUIRE((moved - built).magnitude() > 0.01f);
    engine.setResetPose(0);

    const uint later = engine.createInstance();
    DOCTEST_CHECK((engine.getLinkPosition(pendulumID, 1, later) - moved).magnitude() < 1e-6f);
    engine.step(50, 0);
    engine.resetInstance(0);
    DOCTEST_CHECK((engine.getLinkPosition(pendulumID, 1, 0) - moved).magnitude() < 1e-6f);
    DOCTEST_CHECK(engine.getMaxLinkSpeed(0) == doctest::Approx(0.f));

    // Both reset instances then move the same way
    engine.resetInstance(later);
    engine.step(50, 0);
    engine.step(50, later);
    DOCTEST_CHECK((engine.getLinkPosition(pendulumID, 1, 0) - engine.getLinkPosition(pendulumID, 1, later)).magnitude() < 1e-7f);

    engine.clearResetPose();
    engine.resetInstance(0);
    DOCTEST_CHECK((engine.getLinkPosition(pendulumID, 1, 0) - built).magnitude() < 1e-6f);
    DOCTEST_CHECK_THROWS(engine.setResetPose(9));
}

DOCTEST_TEST_CASE("PhysicsEngine - a detached link comes to rest on the ground when ground collisions are enabled") {
    auto finalHeight = [](bool ground_collisions) {
        Context context;
        PhysicsArticulation branch = makePendulum("branch", 1.f, 0.5f, 0.f);
        branch.links[1].joint_type = PHYSICS_JOINT_DETACHABLE;
        PhysicsEngine engine(&context);
        engine.disableMessages();
        uint branchID = engine.addArticulation(branch);
        PhysicsEngineParameters params;
        params.ground_collisions = ground_collisions;
        engine.initialize(params);
        engine.detachLink(branchID, 1);
        engine.step(1000);
        return engine.getLinkPosition(branchID, 1).z;
    };
    // The bob's collision sphere has a radius of 2 cm
    DOCTEST_CHECK(finalHeight(true) == doctest::Approx(0.02f).epsilon(0.1));
    DOCTEST_CHECK(finalHeight(false) < -1.f);
}

DOCTEST_TEST_CASE("PhysicsEngine - a joint whose elastic moment passes its rupture moment breaks, and then moves as a joint without a spring") {
    // A 0.5 m pendulum held out at 0.8 rad by a joint spring that gravity overloads at once
    auto makeBreakable = [](float stiffness, float damping, float rupture_moment, float max_rotation) {
        PhysicsArticulation pendulum = makePendulum("pendulum", 1.f, 0.5f, 0.8f);
        pendulum.links[1].stiffness = stiffness;
        pendulum.links[1].damping = damping;
        pendulum.links[1].max_rotation = max_rotation;
        pendulum.links[1].rupture_moment = rupture_moment;
        return pendulum;
    };
    Context context;
    PhysicsEngine engine(&context);
    engine.disableMessages();
    uint pendulumID = engine.addArticulation(makeBreakable(2.f, 0.2f, 1.f, 1.f));
    PhysicsEngineParameters params;
    engine.initialize(params);
    DOCTEST_CHECK(engine.getMuJoCoModel(0) == engine.getMuJoCoModel());
    uint steps = 0;
    while (!engine.isLinkBroken(pendulumID, 1) && steps < 500) {
        engine.step(1);
        steps++;
    }
    DOCTEST_REQUIRE(engine.isLinkBroken(pendulumID, 1));
    DOCTEST_CHECK(engine.getBrokenLinkCount() == 1);
    DOCTEST_CHECK(steps >= static_cast<uint>(params.rupture_persistence_steps));
    // The broken instance runs on its own copy of the model; the shared model keeps the spring
    DOCTEST_CHECK(engine.getMuJoCoModel(0) != engine.getMuJoCoModel());

    // From the moment it broke, it moves exactly as the same pendulum compiled without a spring, with the damping a broken joint keeps and
    // its rotation limit widened to a full half turn
    Context reference_context;
    PhysicsEngine reference(&reference_context);
    reference.disableMessages();
    reference.addArticulation(makeBreakable(0.f, 0.2f * params.broken_joint_damping_fraction, 0.f, float(M_PI)));
    reference.initialize(params);
    const mjModel *broken_model = engine.getMuJoCoModel(0);
    mjData *broken = engine.getMuJoCoData(0);
    mjData *unsprung = reference.getMuJoCoData(0);
    mju_copy(unsprung->qpos, broken->qpos, broken_model->nq);
    mju_copy(unsprung->qvel, broken->qvel, broken_model->nv);
    engine.step(300);
    reference.step(300);
    for (int i = 0; i < broken_model->nq; i++) {
        DOCTEST_CHECK(broken->qpos[i] == doctest::Approx(unsprung->qpos[i]).epsilon(1e-9));
    }
}

DOCTEST_TEST_CASE("PhysicsEngine - breaking is per instance, a reset restores the joint, and breakage can be turned off") {
    // A pendulum hanging straight down: gravity does not bend its joint, a sideways push on the bob does
    PhysicsArticulation pendulum = makePendulum("pendulum", 1.f, 0.5f, 0.f);
    pendulum.links[1].stiffness = 20.f;
    pendulum.links[1].damping = 2.f;
    pendulum.links[1].rupture_moment = 1.f;
    Context context;
    PhysicsEngine engine(&context);
    engine.disableMessages();
    uint pendulumID = engine.addArticulation(pendulum);
    engine.initialize();
    engine.createInstance();
    const int bob = engine.getLinkBodyID(pendulumID, 1);
    auto push = [&](uint instance, float force, uint steps) {
        engine.getMuJoCoData(instance)->xfrc_applied[6 * bob] = force;
        engine.step(steps, instance);
        engine.getMuJoCoData(instance)->xfrc_applied[6 * bob] = 0;
    };
    // 5 N on a 0.5 m arm is 2.5 N m, past the 1 N m rupture moment; 1 N is 0.5 N m, within it
    push(0, 5.f, 500);
    push(1, 1.f, 500);
    DOCTEST_CHECK(engine.isLinkBroken(pendulumID, 1, 0));
    DOCTEST_CHECK(!engine.isLinkBroken(pendulumID, 1, 1));
    DOCTEST_CHECK(engine.getBrokenLinkCount(0) == 1);
    DOCTEST_CHECK(engine.getBrokenLinkCount(1) == 0);
    DOCTEST_CHECK(engine.getMuJoCoModel(1) == engine.getMuJoCoModel());

    // A reset restores the joint: the instance is back on the shared model and the bob springs back from a push within the rupture moment
    engine.resetInstance(0);
    DOCTEST_CHECK(!engine.isLinkBroken(pendulumID, 1, 0));
    DOCTEST_CHECK(engine.getBrokenLinkCount(0) == 0);
    DOCTEST_CHECK(engine.getMuJoCoModel(0) == engine.getMuJoCoModel());
    push(0, 1.f, 500);
    engine.step(1000, 0);
    DOCTEST_CHECK(!engine.isLinkBroken(pendulumID, 1, 0));
    DOCTEST_CHECK(std::abs(engine.getLinkPosition(pendulumID, 1, 0).x) < 1e-3f);

    // With breakage off, the same overload bends the joint without breaking it
    engine.setBreakageEnabled(false);
    push(1, 5.f, 500);
    DOCTEST_CHECK(!engine.isLinkBroken(pendulumID, 1, 1));
    engine.setBreakageEnabled(true);

    DOCTEST_CHECK_THROWS(static_cast<void>(engine.isLinkBroken(pendulumID, 2, 0)));
    DOCTEST_CHECK_THROWS(static_cast<void>(engine.getBrokenLinkCount(2)));
}

DOCTEST_TEST_CASE("PhysicsEngine - a body sliding on the ground stops only when the ground has friction") {
    // A sphere held to the bob of a swinging pendulum is let go near the bottom of the swing, so that it lands moving sideways
    auto distanceTravelledLate = [](float ground_friction, float ground_rolling_friction) {
        Context context;
        PhysicsArticulation pendulum = makePendulum("pendulum", 0.6f, 0.5f, 1.2f);
        PhysicsLink sphere = pendulum.links[1];
        sphere.name = "sphere";
        sphere.parent_index = 1;
        sphere.joint_type = PHYSICS_JOINT_DETACHABLE;
        sphere.mass = 0.15f;
        pendulum.links[1].shapes.clear();
        pendulum.links.push_back(sphere);
        PhysicsEngine engine(&context);
        engine.disableMessages();
        uint pendulumID = engine.addArticulation(pendulum);
        PhysicsEngineParameters params;
        params.ground_collisions = true;
        params.articulation_collisions = true;
        params.ground_friction = ground_friction;
        params.ground_rolling_friction = ground_rolling_friction;
        engine.initialize(params);
        // A quarter of the period of a 0.5 m pendulum
        engine.step(177);
        engine.detachLink(pendulumID, 2);
        engine.step(1000);
        const vec3 after_2s = engine.getLinkPosition(pendulumID, 2);
        engine.step(1000);
        const vec3 after_4s = engine.getLinkPosition(pendulumID, 2);
        DOCTEST_CHECK(after_4s.z < 0.05f);
        return (after_4s - after_2s).magnitude();
    };
    // Without ground friction (the default), the bob slides on indefinitely
    DOCTEST_CHECK(distanceTravelledLate(0.f, 0.f) > 0.5f);
    // With sliding and rolling friction, it has stopped within two seconds
    DOCTEST_CHECK(distanceTravelledLate(1.f, 0.003f) < 0.01f);

    PhysicsEngineParameters params;
    params.ground_collisions = true;
    params.ground_rolling_friction = -0.1f;
    Context context;
    PhysicsEngine engine(&context);
    engine.disableMessages();
    engine.addArticulation(makePendulum("pendulum", 0.6f, 0.5f, 0.f));
    DOCTEST_CHECK_THROWS(engine.initialize(params));
}

DOCTEST_TEST_CASE("PhysicsEngine - links that overlap as built can be kept overlapped while every other pair still collides") {
    // Pendulums a and b hang with their bobs 2 cm apart, so that the 2 cm spheres overlap. Pendulum c starts swung out to the side and swings
    // through where a's bob hangs, about 0.35 s later.
    struct Outcome {
        uint excluded_pairs;
        uint overlaps_at_start;
        float a_moved_before_c_arrives;
        float a_moved_by_end;
    };
    auto run = [](bool keep_initial_link_overlaps) {
        Context context;
        PhysicsEngine engine(&context);
        engine.disableMessages();
        uint a = engine.addArticulation(makePendulum("a", 1.f, 0.5f, 0.f));
        PhysicsArticulation b = makePendulum("b", 1.f, 0.5f, 0.f);
        for (PhysicsLink &link: b.links) {
            link.position.x += 0.02f;
        }
        engine.addArticulation(b);
        PhysicsArticulation c = makePendulum("c", 1.f, 0.5f, -1.f);
        for (PhysicsLink &link: c.links) {
            link.position.x -= 0.1f;
        }
        engine.addArticulation(c);
        PhysicsEngineParameters params;
        params.articulation_collisions = true;
        params.keep_initial_link_overlaps = keep_initial_link_overlaps;
        engine.initialize(params);
        Outcome outcome;
        outcome.excluded_pairs = engine.getExcludedInitialOverlapCount();
        outcome.overlaps_at_start = engine.getLinkOverlapCount();
        const vec3 a_start = engine.getLinkPosition(a, 1);
        engine.step(50);
        outcome.a_moved_before_c_arrives = (engine.getLinkPosition(a, 1) - a_start).magnitude();
        engine.step(450);
        outcome.a_moved_by_end = (engine.getLinkPosition(a, 1) - a_start).magnitude();
        return outcome;
    };

    // By default the overlapping bobs push each other apart
    const Outcome pushed = run(false);
    DOCTEST_CHECK(pushed.excluded_pairs == 0);
    DOCTEST_CHECK(pushed.overlaps_at_start == 1);
    DOCTEST_CHECK(pushed.a_moved_before_c_arrives > 0.001f);

    // Kept overlapped, a and b stay as they hang, until c strikes a, which still collides with it
    const Outcome kept = run(true);
    DOCTEST_CHECK(kept.excluded_pairs == 1);
    DOCTEST_CHECK(kept.overlaps_at_start == 0);
    DOCTEST_CHECK(kept.a_moved_before_c_arrives < 1e-4f);
    DOCTEST_CHECK(kept.a_moved_by_end > 0.01f);
}

static void checkTubeSplit(const std::vector<uint> &node_link_indices) {
    Context context;

    // A chain of four links up the z-axis, the third one detachable, and one tube with a node at the base of each link and one at the top
    PhysicsArticulation chain;
    chain.name = "chain";
    const float segment = 0.2f;
    for (int i = 0; i < 4; i++) {
        PhysicsLink link;
        link.name = "s" + std::to_string(i);
        link.parent_index = i - 1;
        link.position = make_vec3(0, 0, (float(i) + 0.5f) * segment);
        link.mass = 0.1f;
        link.inertia_diagonal = make_vec3(1e-4f, 1e-4f, 1e-4f);
        link.anchor_in_parent = make_vec3(0, 0, 0.5f * segment);
        chain.links.push_back(link);
    }
    chain.links[2].joint_type = PHYSICS_JOINT_DETACHABLE;

    std::vector<vec3> nodes;
    for (int i = 0; i <= 4; i++) {
        nodes.push_back(make_vec3(0, 0, float(i) * segment));
    }
    uint tube = context.addTubeObject(6, nodes, std::vector<float>(5, 0.01f));

    PhysicsEngine engine(&context);
    engine.disableMessages();
    uint chainID = engine.addArticulation(chain);
    engine.bindTubeNodesToLinks(tube, chainID, node_link_indices);
    engine.initialize();

    const size_t objects_before = context.getAllObjectIDs().size();
    engine.detachLink(chainID, 2);
    engine.splitTubesAtLink(chainID, 2);
    DOCTEST_CHECK(context.getAllObjectIDs().size() == objects_before + 1);

    engine.step(150);
    engine.updateContextGeometry();

    // The original tube keeps the lower links and stays where it was; the new one holds the upper links and has fallen with them
    std::vector<vec3> lower = context.getTubeObjectNodes(tube);
    DOCTEST_REQUIRE(lower.size() == 3);
    DOCTEST_CHECK(lower.back().z == doctest::Approx(2.f * segment).epsilon(0.02));

    uint upper_tube = 0;
    for (uint objID: context.getAllObjectIDs()) {
        if (objID != tube) {
            upper_tube = objID;
        }
    }
    std::vector<vec3> upper = context.getTubeObjectNodes(upper_tube);
    DOCTEST_REQUIRE(upper.size() == 3);
    const float fall = 0.5f * 9.81f * std::pow(150.f * engine.getTimestep(), 2.f);
    DOCTEST_CHECK(upper.front().z == doctest::Approx(2.f * segment - fall).epsilon(0.05));
    // The upper piece fell as one rigid body, so its segments keep their length rather than stretching
    DOCTEST_CHECK((upper[1] - upper[0]).magnitude() == doctest::Approx(segment).epsilon(0.01));
}

DOCTEST_TEST_CASE("PhysicsEngine - a tube split at a detached link parts cleanly") {
    // A node at the junction of two links can be bound to either, and both must part the tube at the same node
    DOCTEST_SUBCASE("junction nodes bound to the lower link") {
        checkTubeSplit({0, 0, 1, 2, 3});
    }
    DOCTEST_SUBCASE("junction nodes bound to the upper link") {
        checkTubeSplit({0, 1, 2, 3, 3});
    }
}

namespace {

    // A hinged arm along +x: base link, then an upper arm on a hinge about y with a sphere collision shape at its tip
    const char *hinged_arm_urdf = R"(<?xml version="1.0"?>
<robot name="hinged_arm">
  <mujoco><compiler fusestatic="false" discardvisual="true"/></mujoco>
  <link name="base"><inertial><mass value="1"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <link name="arm">
    <inertial><origin xyz="0.5 0 0"/><mass value="2"/><inertia ixx="0.001" iyy="0.001" izz="0.001" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><origin xyz="0.5 0 0"/><geometry><sphere radius="0.05"/></geometry></collision>
  </link>
  <joint name="hinge" type="revolute"><parent link="base"/><child link="arm"/><axis xyz="0 -1 0"/><limit lower="-3" upper="3" effort="1000" velocity="5"/></joint>
</robot>
)";

    std::string writeHingedArmFile() {
        std::string filename = "physicsengine_test_hinged_arm.urdf";
        std::ofstream file(filename);
        file << hinged_arm_urdf;
        return filename;
    }

} // namespace

DOCTEST_TEST_CASE("PhysicsEngine - a URDF model loads, is placed, is driven by a servo, and carries Context geometry") {
    std::string arm_file = writeHingedArmFile();
    Context context;
    PhysicsEngine engine(&context);
    engine.disableMessages();
    const vec3 base = make_vec3(1, 1, 1);
    engine.addModelFile(arm_file, "a/", base, 90.f);
    engine.addPositionServo("a/hinge", 500.f, 50.f);
    const vec3 tip_rest = base + make_vec3(0, 0.5f, 0);
    uint sphere = context.addSphereObject(10, tip_rest, 0.05f);
    engine.bindObjectToBody(sphere, "a/arm");
    engine.initialize();

    const mjModel *model = engine.getMuJoCoModel();
    mjData *data = engine.getMuJoCoData();
    DOCTEST_REQUIRE(mj_name2id(model, mjOBJ_JOINT, "a/hinge") >= 0);
    const int actuator = mj_name2id(model, mjOBJ_ACTUATOR, "a/hinge_servo");
    DOCTEST_REQUIRE(actuator >= 0);

    // Placed with its yaw: the arm's +x points along world +y
    const int arm_body = mj_name2id(model, mjOBJ_BODY, "a/arm");
    DOCTEST_REQUIRE(arm_body >= 0);
    DOCTEST_CHECK(float(data->xpos[3 * arm_body]) == doctest::Approx(base.x).epsilon(1e-4));
    DOCTEST_CHECK(float(data->xpos[3 * arm_body + 1]) == doctest::Approx(base.y).epsilon(1e-4));

    // The hinge axis is -y in the model, so positive angles lift the tip
    const double target = 0.5;
    data->ctrl[actuator] = target;
    engine.step(2000);
    const int joint = mj_name2id(model, mjOBJ_JOINT, "a/hinge");
    DOCTEST_CHECK(float(data->qpos[model->jnt_qposadr[joint]]) == doctest::Approx(float(target)).epsilon(0.02));

    // The bound object rides on the body. The sphere's center is at the tip, which has risen along the arc.
    engine.updateContextGeometry();
    vec3 mean = make_vec3(0, 0, 0);
    std::vector<vec3> vertices = getAllVertices(context, {sphere});
    for (const vec3 &vertex: vertices) {
        mean = mean + vertex;
    }
    mean = mean / float(vertices.size());
    DOCTEST_CHECK(mean.z - base.z == doctest::Approx(0.5f * std::sin(float(target))).epsilon(0.05));
    DOCTEST_CHECK(mean.y - base.y == doctest::Approx(0.5f * std::cos(float(target))).epsilon(0.05));

    // The whole model including the loaded file can be written out, and MuJoCo can load it back
    engine.writeMJCF("physicsengine_test_written.xml");
    char error[1024] = "";
    mjModel *reloaded = mj_loadXML("physicsengine_test_written.xml", nullptr, error, sizeof(error));
    INFO(error);
    DOCTEST_REQUIRE(reloaded != nullptr);
    DOCTEST_CHECK(reloaded->nu == model->nu);
    mj_deleteModel(reloaded);
    std::filesystem::remove("physicsengine_test_written.xml");
    std::filesystem::remove(arm_file);
}

DOCTEST_TEST_CASE("PhysicsEngine - a bound object's own transform moves with its primitives, so a cone keeps its shared-vertex topology") {
    std::string arm_file = writeHingedArmFile();
    Context context;
    PhysicsEngine engine(&context);
    engine.disableMessages();
    const vec3 base = make_vec3(1, 1, 1);
    engine.addModelFile(arm_file, "a/", base, 90.f);
    engine.addPositionServo("a/hinge", 500.f, 50.f);
    // A cone along the arm, which lies along world +y
    const uint cone = context.addConeObject(12, base + make_vec3(0, 0.1f, 0), base + make_vec3(0, 0.45f, 0), 0.04f, 0.02f);
    engine.bindObjectToBody(cone, "a/arm");
    engine.initialize();

    const std::vector<uint> facets = context.getObjectPrimitiveUUIDs(cone);
    DOCTEST_REQUIRE(context.doesObjectHaveSharedVertexTopology(cone));
    std::vector<std::vector<int>> indices = context.getObjectPrimitiveSharedVertexIndices(cone, facets, helios::WELD_FULL);
    DOCTEST_REQUIRE(std::all_of(indices.begin(), indices.end(), [](const std::vector<int> &corners) { return !corners.empty(); }));

    mjData *data = engine.getMuJoCoData();
    data->ctrl[mj_name2id(engine.getMuJoCoModel(), mjOBJ_ACTUATOR, "a/hinge_servo")] = 0.8;
    engine.step(2000);
    engine.updateContextGeometry();

    // The cone's nodes have risen with its facets: the tip node is where the tip of the facets is
    const std::vector<vec3> nodes = context.getConeObjectNodes(cone);
    DOCTEST_CHECK(nodes.at(1).z - base.z == doctest::Approx(0.45f * std::sin(0.8f)).epsilon(0.05));
    float highest_vertex = -1e6f;
    for (const vec3 &vertex: getAllVertices(context, {cone})) {
        highest_vertex = std::max(highest_vertex, vertex.z);
    }
    DOCTEST_CHECK(highest_vertex == doctest::Approx(nodes.at(1).z + 0.02f * std::cos(0.8f)).epsilon(0.02));

    // Every facet still finds its corners on the cone's rings, as the radiation model's camera flux smoothing needs
    indices = context.getObjectPrimitiveSharedVertexIndices(cone, facets, helios::WELD_FULL);
    DOCTEST_CHECK(std::all_of(indices.begin(), indices.end(), [](const std::vector<int> &corners) { return !corners.empty(); }));
    std::filesystem::remove(arm_file);
}

DOCTEST_TEST_CASE("PhysicsEngine - a model with thousands of colliding shapes has the memory to step") {
    // MuJoCo's collision search needs memory that grows with the square of the number of shapes, and it ends the program when it runs out
    std::string arm_file = writeHingedArmFile();
    Context context;
    PhysicsArticulation forest;
    forest.name = "forest";
    PhysicsLink root;
    root.name = "root";
    root.position = make_vec3(0, 0, 5);
    root.mass = 1.f;
    root.inertia_diagonal = make_vec3(1e-3f, 1e-3f, 1e-3f);
    forest.links.push_back(root);
    const int shape_count = 3000;
    for (int i = 0; i < shape_count; i++) {
        PhysicsLink link;
        link.name = "s" + std::to_string(i);
        link.parent_index = 0;
        link.position = make_vec3(float(i % 60), float(i / 60), 5);
        link.mass = 0.01f;
        link.inertia_diagonal = make_vec3(1e-5f, 1e-5f, 1e-5f);
        PhysicsCollisionShape sphere;
        sphere.type = PHYSICS_SHAPE_SPHERE;
        sphere.size.x = 0.05f;
        link.shapes.push_back(sphere);
        forest.links.push_back(link);
    }
    PhysicsEngine engine(&context);
    engine.disableMessages();
    engine.addArticulation(forest);
    engine.addModelFile(arm_file, "a/");
    engine.initialize();
    DOCTEST_CHECK_NOTHROW(engine.step(5));
    std::filesystem::remove(arm_file);
}

DOCTEST_TEST_CASE("PhysicsEngine - force/torque sensor reads the load on a body") {
    std::string arm_file = writeHingedArmFile();
    Context context;
    PhysicsEngine engine(&context);
    engine.disableMessages();
    engine.addModelFile(arm_file, "a/");
    engine.addPositionServo("a/hinge", 500.f, 50.f);
    engine.addForceTorqueSensor("wrist", "a/arm");
    engine.initialize();
    engine.step(1000);

    const mjModel *model = engine.getMuJoCoModel();
    const mjData *data = engine.getMuJoCoData();
    const int sensor = mj_name2id(model, mjOBJ_SENSOR, "wrist_force");
    DOCTEST_REQUIRE(sensor >= 0);
    const mjtNum *force = data->sensordata + model->sensor_adr[sensor];

    // At rest, holding up a 2 kg arm
    DOCTEST_CHECK(float(mju_norm3(force)) == doctest::Approx(2.f * 9.81f).epsilon(0.02));
    std::filesystem::remove(arm_file);
}

DOCTEST_TEST_CASE("PhysicsEngine - a loaded model pushes articulations, and the contact force matches the joint spring") {
    std::string arm_file = writeHingedArmFile();
    Context context;

    // A horizontal rod along y on an elastic joint at its end, just above the arc of the arm's tip at x = 0.5
    const float rod_half_length = 0.3f;
    const float joint_stiffness = 2.f; // N*m/rad
    const float rod_height = 0.12f;
    PhysicsArticulation rod;
    rod.name = "rod";
    PhysicsLink root;
    root.name = "root";
    root.position = make_vec3(0.5f, -rod_half_length, rod_height);
    root.mass = 0.01f;
    root.inertia_diagonal = make_vec3(1e-6f, 1e-6f, 1e-6f);
    rod.links.push_back(root);
    PhysicsLink shaft;
    shaft.name = "shaft";
    shaft.parent_index = 0;
    shaft.position = make_vec3(0.5f, 0, rod_height);
    // Local z, the capsule axis, along world y
    shaft.qw = std::sqrt(0.5f);
    shaft.qx = -std::sqrt(0.5f);
    shaft.mass = 0.05f;
    shaft.inertia_diagonal = make_vec3(1e-3f, 1e-3f, 1e-5f);
    shaft.joint_type = PHYSICS_JOINT_BALL;
    shaft.stiffness = joint_stiffness;
    shaft.damping = 0.5f;
    PhysicsCollisionShape capsule;
    capsule.type = PHYSICS_SHAPE_CAPSULE;
    capsule.size = make_vec3(0.005f, rod_half_length, 0);
    shaft.shapes.push_back(capsule);
    rod.links.push_back(shaft);

    PhysicsEngine engine(&context);
    engine.disableMessages();
    uint rodID = engine.addArticulation(rod);
    engine.addModelFile(arm_file, "a/");
    engine.addPositionServo("a/hinge", 500.f, 50.f);
    PhysicsEngineParameters params;
    params.gravity = false;
    engine.initialize(params);

    mjData *data = engine.getMuJoCoData();
    const int actuator = mj_name2id(engine.getMuJoCoModel(), mjOBJ_ACTUATOR, "a/hinge_servo");
    DOCTEST_REQUIRE(actuator >= 0);

    // Clear of the rod at the start
    engine.step(10);
    DOCTEST_REQUIRE(engine.getContactCount() == 0);
    DOCTEST_CHECK(engine.getExternalContactForce(rodID).magnitude() == doctest::Approx(0.f));

    // Lift the tip into the rod slowly, and hold
    const uint ramp_steps = 1500;
    for (uint s = 0; s < ramp_steps; s++) {
        data->ctrl[actuator] = 0.3 * double(s + 1) / double(ramp_steps);
        engine.step();
    }
    engine.step(1000);
    DOCTEST_REQUIRE(engine.getContactCount() > 0);

    // The rod is pushed upward, and at rest the contact torque about its joint balances the spring: F * L = K * angle
    const vec3 force = engine.getExternalContactForce(rodID);
    const float angle = engine.getMaxLinkDisplacement() / rod_half_length;
    const float expected_force = joint_stiffness * angle / rod_half_length;
    INFO("force " << force.x << " " << force.y << " " << force.z << " N, angle " << rad2deg(angle) << " deg, expected " << expected_force << " N");
    DOCTEST_CHECK(angle > deg2rad(1.f));
    DOCTEST_CHECK(force.z > 0.f);
    DOCTEST_CHECK(force.z == doctest::Approx(expected_force).epsilon(0.15));
    std::filesystem::remove(arm_file);
}

DOCTEST_TEST_CASE("ContactSensor - splits the force on a loaded model by the label of what it touches, with a target per instance") {
    std::string arm_file = writeHingedArmFile();
    Context context;

    // A horizontal rod labeled as wood just above the arc of the arm's tip, as in the test above
    const float rod_height = 0.12f;
    PhysicsArticulation rod;
    rod.name = "rod";
    PhysicsLink root;
    root.name = "root";
    root.position = make_vec3(0.5f, -0.3f, rod_height);
    root.mass = 0.01f;
    root.inertia_diagonal = make_vec3(1e-6f, 1e-6f, 1e-6f);
    rod.links.push_back(root);
    PhysicsLink shaft;
    shaft.name = "shaft";
    shaft.label = "wood";
    shaft.parent_index = 0;
    shaft.position = make_vec3(0.5f, 0, rod_height);
    shaft.qw = std::sqrt(0.5f);
    shaft.qx = -std::sqrt(0.5f);
    shaft.mass = 0.05f;
    shaft.inertia_diagonal = make_vec3(1e-3f, 1e-3f, 1e-5f);
    shaft.joint_type = PHYSICS_JOINT_BALL;
    shaft.stiffness = 2.f;
    shaft.damping = 0.5f;
    PhysicsCollisionShape capsule;
    capsule.type = PHYSICS_SHAPE_CAPSULE;
    capsule.size = make_vec3(0.005f, 0.3f, 0);
    shaft.shapes.push_back(capsule);
    rod.links.push_back(shaft);

    PhysicsEngine engine(&context);
    engine.disableMessages();
    uint rodID = engine.addArticulation(rod);
    engine.addModelFile(arm_file, "a/");
    engine.addPositionServo("a/hinge", 500.f, 50.f);
    PhysicsEngineParameters params;
    params.gravity = false;
    engine.initialize(params);
    engine.createInstance();

    DOCTEST_CHECK(engine.getArticulationCount() == 1);
    DOCTEST_CHECK(engine.getArticulationLinkCount(rodID) == 2);
    DOCTEST_CHECK(engine.getLinkLabel(rodID, 1) == "wood");
    DOCTEST_CHECK(engine.getLinkLabel(rodID, 0).empty());
    DOCTEST_CHECK(engine.getLinkBodyID(rodID, 1) == mj_name2id(engine.getMuJoCoModel(), mjOBJ_BODY, "rod_shaft"));

    ContactSensor sensor(&engine, "a/base");
    const std::vector<std::string> &partners = sensor.getPartnerNames();
    for (const std::string &expected: {"wood", "articulation", "target", "ground", "other"}) {
        DOCTEST_CHECK(std::find(partners.begin(), partners.end(), expected) != partners.end());
    }
    DOCTEST_CHECK(sensor.getPreparedInstanceCount() == 2);

    // Lift the tip into the rod in both instances, with the rod as the target in instance 1 only
    sensor.setTargetLink(rodID, 1, 1);
    const int actuator = mj_name2id(engine.getMuJoCoModel(), mjOBJ_ACTUATOR, "a/hinge_servo");
    for (uint instance = 0; instance < 2; instance++) {
        engine.step(10, instance);
        DOCTEST_CHECK(sensor.getTotalForce({}, instance).magnitude() == doctest::Approx(0.f));
        DOCTEST_CHECK_FALSE(sensor.isPenetrating({}, instance));
        for (uint s = 0; s < 1500; s++) {
            engine.getMuJoCoData(instance)->ctrl[actuator] = 0.3 * double(s + 1) / 1500.0;
            engine.step(1, instance);
        }
        engine.step(1000, instance);
    }

    // The arm feels the reaction to the force on the rod, and only under the rod's label
    const vec3 on_rod = engine.getExternalContactForce(rodID, 0);
    DOCTEST_REQUIRE(on_rod.z > 0.01f);
    const vec3 wood = sensor.getForce("wood", 0);
    DOCTEST_CHECK((wood + on_rod).magnitude() < 1e-4f * on_rod.magnitude());
    DOCTEST_CHECK((sensor.getTotalForce({}, 0) - wood).magnitude() < 1e-6f);
    DOCTEST_CHECK(sensor.getTotalForce({"wood"}, 0).magnitude() == doctest::Approx(0.f));
    DOCTEST_CHECK(sensor.getForce("target", 0).magnitude() == doctest::Approx(0.f));
    const std::vector<vec3> forces = sensor.getForces(0);
    DOCTEST_REQUIRE(forces.size() == partners.size());
    const size_t wood_index = std::find(partners.begin(), partners.end(), "wood") - partners.begin();
    DOCTEST_CHECK((forces[wood_index] - wood).magnitude() < 1e-6f);

    // In instance 1 the same contact is with the target
    DOCTEST_CHECK(sensor.getForce("wood", 1).magnitude() == doctest::Approx(0.f));
    DOCTEST_CHECK((sensor.getForce("target", 1) - wood).magnitude() < 1e-3f * wood.magnitude());
    sensor.clearTargetLink(1);
    DOCTEST_CHECK((sensor.getForce("wood", 1) - wood).magnitude() < 1e-3f * wood.magnitude());

    // The tip rests slightly inside the rod, held there by the contact
    DOCTEST_CHECK(sensor.isPenetrating({}, 0));
    DOCTEST_CHECK_FALSE(sensor.isPenetrating({"wood"}, 0));

    // Sensing the arm body alone sees the same contact, since the tip is on it
    ContactSensor arm_sensor(&engine, "a/arm");
    DOCTEST_CHECK((arm_sensor.getForce("wood", 0) - wood).magnitude() < 1e-6f);

    // Instances created after the sensor need prepareInstances()
    const uint late_instance = engine.createInstance();
    DOCTEST_CHECK_THROWS(sensor.setTargetLink(rodID, 1, late_instance));
    sensor.prepareInstances();
    DOCTEST_CHECK_NOTHROW(sensor.setTargetLink(rodID, 1, late_instance));

    DOCTEST_CHECK_THROWS(static_cast<void>(sensor.getForce("leaf", 0)));
    DOCTEST_CHECK_THROWS(static_cast<void>(sensor.getTotalForce({"leaf"}, 0)));
    DOCTEST_CHECK_THROWS(static_cast<void>(sensor.getForces(5)));
    DOCTEST_CHECK_THROWS(ContactSensor(&engine, "a/missing"));
    DOCTEST_CHECK_THROWS(ContactSensor(&engine, "world"));
    std::filesystem::remove(arm_file);
}

DOCTEST_TEST_CASE("ContactSensor - cannot be created before the simulation is initialized") {
    Context context;
    PhysicsEngine engine(&context);
    engine.disableMessages();
    DOCTEST_CHECK_THROWS(ContactSensor(&engine, "a/base"));
    DOCTEST_CHECK_THROWS(ContactSensor(nullptr, "a/base"));
}

namespace {
    // A box on a servo-driven slide along x, like a robot part that pushes into a branch
    const char *pusher_mjcf = R"(<mujoco model="pusher">
  <worldbody>
    <body name="box" pos="0 0 0.3">
      <joint name="slide" type="slide" axis="1 0 0"/>
      <geom type="box" size="0.05 0.05 0.05" mass="2"/>
    </body>
  </worldbody>
</mujoco>
)";

    struct PushResult {
        float lean;        // how far the rod's tip moved along x, in meters
        float box_x;       // where the box got to
        float peak_force;  // largest total soft contact force in a step
    };

    // A rod of the given radius stands on an elastic joint at the origin; the box starts 0.3 m away at mid-height and is driven 0.35 m toward and through it
    PushResult pushRod(float rod_radius, float soft_radius, float max_force) {
        const std::string filename = "physicsengine_test_pusher.xml";
        {
            std::ofstream file(filename);
            file << pusher_mjcf;
        }
        Context context;
        PhysicsEngine engine(&context);
        engine.disableMessages();
        PhysicsArticulation rod;
        rod.name = "rod";
        PhysicsLink root;
        root.name = "root";
        root.position = make_vec3(0, 0, 0);
        root.mass = 0.01f;
        root.inertia_diagonal = make_vec3(1e-6f, 1e-6f, 1e-6f);
        rod.links.push_back(root);
        PhysicsLink stem;
        stem.name = "stem";
        stem.label = "wood";
        stem.parent_index = 0;
        stem.position = make_vec3(0, 0, 0.3f);
        stem.mass = 0.05f;
        stem.inertia_diagonal = make_vec3(1.5e-3f, 1.5e-3f, 1e-6f);
        stem.joint_type = PHYSICS_JOINT_BALL;
        stem.stiffness = 5.f;
        stem.damping = 0.5f;
        PhysicsCollisionShape capsule;
        capsule.type = PHYSICS_SHAPE_CAPSULE;
        capsule.size = make_vec3(rod_radius, 0.3f, 0);
        stem.shapes.push_back(capsule);
        rod.links.push_back(stem);
        const uint rodID = engine.addArticulation(rod);
        engine.addModelFile(filename, "bot/", make_vec3(-0.3f, 0, 0));
        engine.addPositionServo("bot/slide", 2000.f, 200.f, 200.f);
        PhysicsEngineParameters parameters;
        parameters.gravity = false;
        parameters.soft_contact_radius = soft_radius;
        parameters.soft_contact_max_force = max_force;
        engine.initialize(parameters);
        const mjModel *model = engine.getMuJoCoModel();
        mjData *data = engine.getMuJoCoData();
        data->ctrl[mj_name2id(model, mjOBJ_ACTUATOR, "bot/slide_servo")] = 0.35;
        PushResult result{0.f, 0.f, 0.f};
        for (int s = 0; s < 2000; s++) {
            engine.step();
            result.peak_force = std::max(result.peak_force, engine.getSoftContactForce());
        }
        result.lean = engine.getLinkPointPosition(rodID, 1, make_vec3(0, 0, 0.6f)).x;
        result.box_x = float(data->xpos[3 * mj_name2id(model, mjOBJ_BODY, "bot/box")]);
        std::filesystem::remove(filename);
        return result;
    }
} // namespace

DOCTEST_TEST_CASE("PhysicsEngine - soft contact pushes thin wood aside with a capped force, and leaves thicker wood rigid") {
    const float max_force = 4.f;
    // Rigid contact: the servo, which can push with 200 N, shoves the rod far over and is held back by it
    const PushResult rigid = pushRod(0.005f, 0.f, max_force);
    // Soft contact: at most 4 N pushes the 5 N m/rad rod over a little, and the box passes on through it
    const PushResult soft = pushRod(0.005f, 0.01f, max_force);
    // A rod thicker than the soft contact radius stays rigid
    const PushResult thick = pushRod(0.02f, 0.01f, max_force);
    INFO("rigid lean " << rigid.lean << ", box " << rigid.box_x << "; soft lean " << soft.lean << ", box " << soft.box_x << ", peak force " << soft.peak_force << "; thick lean " << thick.lean);
    DOCTEST_CHECK(rigid.peak_force == 0.f);
    DOCTEST_CHECK(thick.peak_force == 0.f);
    DOCTEST_CHECK(soft.peak_force > 0.5f * max_force);
    DOCTEST_CHECK(soft.peak_force <= max_force + 1e-4f);
    DOCTEST_CHECK(soft.lean > 0.f);
    DOCTEST_CHECK(soft.lean < 0.5f * rigid.lean);
    // The box reached its target (0.35 m from its start at -0.3 m) with the soft rod, but was held back by the rigid one or pushed it far over
    DOCTEST_CHECK(soft.box_x == doctest::Approx(0.05f).epsilon(0.05));
    DOCTEST_CHECK(thick.lean > 0.5f * rigid.lean);
    // The rod's spring balances the capped contact force: K * theta = F * h, with the contact near the rod's mid-height. Once the box has passed, the force is gone and the rod stands back up.
    DOCTEST_CHECK(std::abs(soft.lean) < 0.6f * std::sin(max_force * 0.35f / 5.f) + 0.02f);

    PhysicsEngineParameters bad;
    bad.soft_contact_radius = -1.f;
    Context context;
    PhysicsEngine engine(&context);
    engine.disableMessages();
    DOCTEST_CHECK_THROWS(engine.initialize(bad));
    PhysicsEngine engine2(&context);
    engine2.disableMessages();
    PhysicsEngineParameters bad_force;
    bad_force.soft_contact_radius = 0.01f;
    bad_force.soft_contact_max_force = 0.f;
    DOCTEST_CHECK_THROWS(engine2.initialize(bad_force));
}

#ifdef HELIOS_PHYSICS_ENGINE_PLANTS

DOCTEST_TEST_CASE("PlantPhysics - model compiles with one body per articulation link") {
    Context context;
    PlantArchitecture plantarchitecture(&context);
    uint plantID = buildTestPlant(context, plantarchitecture);

    PlantArticulation articulation = plantarchitecture.getPlantArticulation(plantID);
    DOCTEST_REQUIRE(articulation.links.size() > 10);

    PhysicsEngine engine(&context);
    engine.disableMessages();
    uint articulationID = addPlantToPhysicsEngine(engine, context, plantarchitecture, plantID);
    DOCTEST_CHECK_NOTHROW(engine.initialize());

    DOCTEST_CHECK(engine.getLinkCount() == articulation.links.size());
    DOCTEST_CHECK(engine.getSimulationTime() == doctest::Approx(0.f));

    // Before any step, every link is at its articulation rest position
    for (uint i = 0; i < articulation.links.size(); i++) {
        vec3 position = engine.getLinkPosition(articulationID, i);
        DOCTEST_CHECK((position - articulation.links[i].position).magnitude() < 1e-5f);
    }
}

DOCTEST_TEST_CASE("PlantPhysics - plant settles under gravity without diverging") {
    Context context;
    PlantArchitecture plantarchitecture(&context);
    uint plantID = buildTestPlant(context, plantarchitecture);

    vec3 lower, upper;
    context.getObjectBoundingBox(plantarchitecture.getAllPlantObjectIDs(plantID), lower, upper);
    float height = upper.z - lower.z;

    PhysicsEngine engine(&context);
    engine.disableMessages();
    addPlantToPhysicsEngine(engine, context, plantarchitecture, plantID);
    engine.initialize();

    uint steps = static_cast<uint>(std::round(1.f / engine.getTimestep()));
    DOCTEST_CHECK_NOTHROW(engine.step(steps));
    float sag_after_1s = engine.getMaxLinkDisplacement();
    DOCTEST_CHECK_NOTHROW(engine.step(steps));
    float sag_after_2s = engine.getMaxLinkDisplacement();

    // Gravity bends the plant a little, and it comes to rest rather than drifting or collapsing
    DOCTEST_CHECK(sag_after_1s > 0.f);
    DOCTEST_CHECK(sag_after_2s < 0.25f * height);
    DOCTEST_CHECK(std::abs(sag_after_2s - sag_after_1s) < 0.1f * sag_after_1s + 1e-3f);
}

DOCTEST_TEST_CASE("PlantPhysics - kinematic box sweeping through the plant displaces it") {
    Context context;
    PlantArchitecture plantarchitecture(&context);
    uint plantID = buildTestPlant(context, plantarchitecture);

    // The box crosses the stem three quarters of the way up it, from beyond the plant on one side to beyond it on the other. It is aimed
    // by the stem rather than the whole plant, whose bounding box the leaves set, so that it meets wood whatever shape the leaves take.
    vec3 lower, upper;
    context.getObjectBoundingBox(plantarchitecture.getAllPlantObjectIDs(plantID), lower, upper);
    vec3 stem_lower, stem_upper;
    context.getObjectBoundingBox(plantarchitecture.getPlantInternodeObjectIDs(plantID), stem_lower, stem_upper);
    vec3 stem_center = 0.5f * (stem_lower + stem_upper);
    float height = upper.z - lower.z;
    float box_size = 0.2f * height;
    vec3 box_start = make_vec3(lower.x - box_size, stem_center.y, stem_lower.z + 0.75f * (stem_upper.z - stem_lower.z));
    vec3 box_end = make_vec3(upper.x + box_size, stem_center.y, box_start.z);

    // Gravity-only reference run, so that the sweep is judged against the sag it would have anyway
    float sag_only = 0.f;
    {
        Context reference_context;
        PlantArchitecture reference_plantarchitecture(&reference_context);
        uint reference_plantID = buildTestPlant(reference_context, reference_plantarchitecture);
        PhysicsEngine reference(&reference_context);
        reference.disableMessages();
        addPlantToPhysicsEngine(reference, reference_context, reference_plantarchitecture, reference_plantID);
        reference.initialize();
        uint steps = static_cast<uint>(std::round(1.5f / reference.getTimestep()));
        for (uint s = 0; s < steps; s++) {
            reference.step();
            sag_only = std::max(sag_only, reference.getMaxLinkDisplacement());
        }
    }

    PhysicsEngine engine(&context);
    engine.disableMessages();
    addPlantToPhysicsEngine(engine, context, plantarchitecture, plantID);
    uint boxID = engine.addKinematicBox(box_start, make_vec3(box_size, box_size, box_size));
    engine.initialize();

    const float travel_time = 1.5f;
    uint steps = static_cast<uint>(std::round(travel_time / engine.getTimestep()));
    uint max_contacts = 0;
    float max_displacement = 0.f;
    for (uint s = 0; s < steps; s++) {
        float fraction = float(s + 1) / float(steps);
        engine.setKinematicBoxPosition(boxID, box_start + fraction * (box_end - box_start), (box_end - box_start) / travel_time);
        DOCTEST_REQUIRE_NOTHROW(engine.step());
        max_contacts = std::max(max_contacts, engine.getContactCount());
        max_displacement = std::max(max_displacement, engine.getMaxLinkDisplacement());
    }

    DOCTEST_CHECK(max_contacts > 0);
    DOCTEST_CHECK(max_displacement > 5.f * sag_only);
    DOCTEST_CHECK(max_displacement > 0.05f * height);
}

DOCTEST_TEST_CASE("PlantPhysics - giving the box velocity and stiff contacts keeps branches out of it") {

    struct SweepPenetration {
        float mean = 0.f; // mean over the steps with contact of the deepest penetration
        float max = 0.f;
        uint contact_steps = 0;
    };

    // Sweep a box through an identical plant each time, so that the two contact settings are compared on the same geometry
    auto sweep = [](float contact_time_constant, bool give_box_velocity) {
        Context context;
        context.seedRandomGenerator(11);
        PlantArchitecture plantarchitecture(&context);
        uint plantID = buildTestPlant(context, plantarchitecture);

        // Only stems and petioles collide here, so the box sweeps through them, three quarters of the way up the tallest, across the plant's base: the leaves of
        // a bush bean rise well above its stems
        vec3 lower, upper;
        context.getObjectBoundingBox(plantarchitecture.getAllPlantObjectIDs(plantID), lower, upper);
        float stem_top = lower.z;
        for (const PlantArticulationLink &link: plantarchitecture.getPlantArticulation(plantID).links) {
            if (link.type == ARTICULATION_LINK_INTERNODE || link.type == ARTICULATION_LINK_PETIOLE) {
                stem_top = std::max(stem_top, link.position.z);
            }
        }
        float height = stem_top - lower.z;
        float box_size = 0.2f * height;
        vec3 box_start = make_vec3(lower.x - box_size, 0, lower.z + 0.75f * height);
        vec3 box_end = make_vec3(upper.x + box_size, 0, box_start.z);

        // Leaves are thin plates whose contact depth against a box is poorly defined, so only stems and petioles collide here
        PlantPhysicsParameters plant_params;
        plant_params.leaf_collisions = false;
        PhysicsEngineParameters params;
        params.contact_time_constant = contact_time_constant;

        PhysicsEngine engine(&context);
        engine.disableMessages();
        addPlantToPhysicsEngine(engine, context, plantarchitecture, plantID, USDExportParameters(), plant_params);
        uint boxID = engine.addKinematicBox(box_start, make_vec3(box_size, box_size, box_size));
        engine.initialize(params);

        const float speed = 0.5f;
        const float travel_time = (box_end.x - box_start.x) / speed;
        uint steps = static_cast<uint>(std::round(travel_time / engine.getTimestep()));
        SweepPenetration result;
        for (uint s = 0; s < steps; s++) {
            float fraction = float(s) / float(steps);
            engine.setKinematicBoxPosition(boxID, box_start + fraction * (box_end - box_start), give_box_velocity ? make_vec3(speed, 0, 0) : make_vec3(0, 0, 0));
            engine.step();
            if (engine.getContactCount() > 0) {
                float penetration = engine.getMaxKinematicBoxPenetration();
                result.mean += penetration;
                result.max = std::max(result.max, penetration);
                result.contact_steps++;
            }
        }
        if (result.contact_steps > 0) {
            result.mean /= float(result.contact_steps);
        }
        return result;
    };

    SweepPenetration recommended = sweep(PhysicsEngineParameters().contact_time_constant, true);
    SweepPenetration soft_teleported = sweep(0.02f, false);

    DOCTEST_REQUIRE(recommended.contact_steps > 10);
    DOCTEST_REQUIRE(soft_teleported.contact_steps > 10);
    DOCTEST_CHECK(recommended.mean < 0.5f * soft_teleported.mean);
    DOCTEST_CHECK(recommended.max < soft_teleported.max);
    DOCTEST_CHECK(recommended.mean < 0.003f);
}

DOCTEST_TEST_CASE("PlantPhysics - Context geometry follows the simulated links") {
    Context context;
    PlantArchitecture plantarchitecture(&context);
    uint plantID = buildTestPlant(context, plantarchitecture);
    std::vector<uint> plant_objIDs = plantarchitecture.getAllPlantObjectIDs(plantID);

    vec3 lower, upper;
    context.getObjectBoundingBox(plant_objIDs, lower, upper);
    vec3 center = 0.5f * (lower + upper);
    float height = upper.z - lower.z;
    vec3 box_center = make_vec3(lower.x - height, center.y, center.z);

    std::vector<vec3> rest_vertices = getAllVertices(context, plant_objIDs);

    PhysicsEngine engine(&context);
    engine.disableMessages();
    addPlantToPhysicsEngine(engine, context, plantarchitecture, plantID);
    uint boxID = engine.addKinematicBox(box_center, make_vec3(0.1f, 0.1f, 0.1f));
    engine.initialize();

    // At the rest pose the write-back leaves the plant where it was
    engine.updateContextGeometry();
    std::vector<vec3> vertices = getAllVertices(context, plant_objIDs);
    DOCTEST_REQUIRE(vertices.size() == rest_vertices.size());
    float max_change = 0.f;
    for (size_t i = 0; i < vertices.size(); i++) {
        max_change = std::max(max_change, (vertices[i] - rest_vertices[i]).magnitude());
    }
    DOCTEST_CHECK(max_change < 1e-4f);

    // Moving the box, which is out of reach of the plant, moves its Context box object by the same amount
    std::vector<uint> box_objIDs;
    for (uint objID: context.getAllObjectIDs()) {
        if (std::find(plant_objIDs.begin(), plant_objIDs.end(), objID) == plant_objIDs.end()) {
            box_objIDs.push_back(objID);
        }
    }
    DOCTEST_REQUIRE(box_objIDs.size() == 1);
    vec3 box_rest_center = context.getObjectCenter(box_objIDs.front());
    vec3 shift = make_vec3(0.f, 0.f, 0.05f);
    engine.setKinematicBoxPosition(boxID, box_center + shift, make_vec3(0, 0, 0));
    engine.step(static_cast<uint>(std::round(0.5f / engine.getTimestep())));
    engine.updateContextGeometry();
    vec3 box_moved = make_vec3(0, 0, 0);
    for (const vec3 &vertex: getAllVertices(context, box_objIDs)) {
        box_moved = box_moved + vertex;
    }
    box_moved = box_moved / float(getAllVertices(context, box_objIDs).size()) - box_rest_center;
    DOCTEST_CHECK((box_moved - shift).magnitude() < 1e-4f);

    // After sagging under gravity the plant geometry has moved by about the largest link displacement, and the plant base has not moved
    vertices = getAllVertices(context, plant_objIDs);
    max_change = 0.f;
    for (size_t i = 0; i < vertices.size(); i++) {
        max_change = std::max(max_change, (vertices[i] - rest_vertices[i]).magnitude());
    }
    float max_link_displacement = engine.getMaxLinkDisplacement();
    DOCTEST_CHECK(max_change > 0.5f * max_link_displacement);
    DOCTEST_CHECK(max_change < 2.f * max_link_displacement + 0.01f);

    uint base_tube = plantarchitecture.getPlantInternodeObjectIDs(plantID).front();
    vec3 base_node = context.getTubeObjectNodes(base_tube).front();
    DOCTEST_CHECK(base_node.magnitude() < 1e-4f);
}

DOCTEST_TEST_CASE("PlantPhysics - plant self-collisions push overlapping organs apart") {
    // Two plants 3 cm apart, whose leaves and stems interpenetrate as built
    Context context;
    context.seedRandomGenerator(5);
    PlantArchitecture plantarchitecture(&context);
    plantarchitecture.disableMessages();
    plantarchitecture.loadPlantModelFromLibrary("bean");
    std::vector<uint> plantIDs = {plantarchitecture.buildPlantInstanceFromLibrary(make_vec3(0, 0, 0), 25), plantarchitecture.buildPlantInstanceFromLibrary(make_vec3(0.03f, 0, 0), 25)};

    PlantPhysicsParameters plant_params;
    plant_params.leaf_collision_shape = "ellipsoid";
    PhysicsEngineParameters params;
    params.gravity = false;

    {
        PhysicsEngine engine(&context);
        engine.disableMessages();
        for (uint plantID: plantIDs) {
            addPlantToPhysicsEngine(engine, context, plantarchitecture, plantID, USDExportParameters(), plant_params);
        }
        engine.initialize(params);
        DOCTEST_CHECK(engine.getLinkOverlapCount() == 0);
        DOCTEST_CHECK(engine.getMaxLinkOverlapDepth() == doctest::Approx(0.f));
    }

    params.articulation_collisions = true;
    PhysicsEngine engine(&context);
    engine.disableMessages();
    for (uint plantID: plantIDs) {
        addPlantToPhysicsEngine(engine, context, plantarchitecture, plantID, USDExportParameters(), plant_params);
    }
    engine.initialize(params);
    const float tolerance = 0.0005f;
    uint overlaps_before = engine.getLinkOverlapCount(tolerance);
    float depth_before = engine.getMaxLinkOverlapDepth();
    DOCTEST_REQUIRE(overlaps_before >= 5);
    DOCTEST_CHECK(engine.getMaxLinkSpeed() == doctest::Approx(0.f));

    engine.step(500);
    uint overlaps_after = engine.getLinkOverlapCount(tolerance);
    INFO("overlaps " << overlaps_before << " -> " << overlaps_after << ", deepest " << 1000.f * depth_before << " -> " << 1000.f * engine.getMaxLinkOverlapDepth() << " mm");
    DOCTEST_CHECK(overlaps_after * 3 <= overlaps_before);
    DOCTEST_CHECK(engine.getMaxLinkOverlapDepth() < depth_before);
    DOCTEST_CHECK(engine.getMaxLinkDisplacement() > 0.001f);
}

DOCTEST_TEST_CASE("PlantPhysics - per-triangle leaf shapes push leaves out of stems") {
    // A young apple tree, whose leaves have few triangles and some of whose blades cross the shoot above them as built. Not every tree has such a leaf, so the
    // first of a few seeds that grows one is used: how a seed grows changes with the random number generator and the plant model.
    PlantPhysicsParameters plant_params;
    plant_params.rigid_internodes = true;
    plant_params.leaf_collision_shape = "triangles";
    PhysicsEngineParameters params;
    params.gravity = false;
    params.articulation_collisions = true;
    const float tolerance = 0.0005f;

    std::unique_ptr<Context> context;
    std::unique_ptr<PlantArchitecture> plantarchitecture;
    std::unique_ptr<PhysicsEngine> engine;
    uint overlaps_before = 0;
    for (uint seed = 7; seed < 17 && overlaps_before == 0; seed++) {
        engine.reset();
        plantarchitecture.reset();
        context = std::make_unique<Context>();
        context->seedRandomGenerator(seed);
        plantarchitecture = std::make_unique<PlantArchitecture>(context.get());
        plantarchitecture->disableMessages();
        plantarchitecture->loadPlantModelFromLibrary("apple");
        uint plantID = plantarchitecture->buildPlantInstanceFromLibrary(make_vec3(0, 0, 0), 165);
        plantarchitecture->advanceTime(plantID, 5);
        engine = std::make_unique<PhysicsEngine>(context.get());
        engine->disableMessages();
        addPlantToPhysicsEngine(*engine, *context, *plantarchitecture, plantID, USDExportParameters(), plant_params);
        engine->initialize(params);
        overlaps_before = engine->getLinkOverlapCount(tolerance);
    }
    DOCTEST_REQUIRE(overlaps_before >= 1);

    // The leaves must come to rest clear of the stems, not just pass through a moment with fewer overlaps, so every step after the first 200 counts
    engine->step(200);
    uint most_overlaps_after = 0;
    float highest_speed_after = 0.f;
    for (int i = 0; i < 100; i++) {
        engine->step(1);
        most_overlaps_after = std::max(most_overlaps_after, engine->getLinkOverlapCount(tolerance));
        highest_speed_after = std::max(highest_speed_after, engine->getMaxLinkSpeed());
    }
    INFO("overlaps " << overlaps_before << " -> at most " << most_overlaps_after << ", at up to " << highest_speed_after << " m/s");
    DOCTEST_CHECK(most_overlaps_after * 3 <= overlaps_before);
    DOCTEST_CHECK(highest_speed_after < 0.1f);
}

DOCTEST_TEST_CASE("PlantPhysics - compound leaves collide without being pushed off where they are attached") {
    // Opposite leaflets are attached at the same point of the petiole, often where two of its segments meet. Turning about that point cannot
    // clear an overlap there, so if those pairs collided the leaflets would be driven ever faster until the simulation diverged.
    Context context;
    context.seedRandomGenerator(8);
    PlantArchitecture plantarchitecture(&context);
    plantarchitecture.disableMessages();
    plantarchitecture.loadPlantModelFromLibrary("cherrytomato");
    uint plantID = plantarchitecture.buildPlantInstanceFromLibrary(make_vec3(0, 0, 0), 120);

    PlantPhysicsParameters plant_params;
    plant_params.rigid_internodes = true;
    PhysicsEngineParameters params;
    params.gravity = false;
    params.articulation_collisions = true;
    PhysicsEngine engine(&context);
    engine.disableMessages();
    addPlantToPhysicsEngine(engine, context, plantarchitecture, plantID, USDExportParameters(), plant_params);
    engine.initialize(params);
    const float tolerance = 0.0005f;
    const uint overlaps_before = engine.getLinkOverlapCount(tolerance);
    DOCTEST_REQUIRE(overlaps_before >= 10);

    DOCTEST_REQUIRE_NOTHROW(engine.step(100));
    uint most_overlaps_after = 0;
    float highest_speed_after = 0.f;
    for (int i = 0; i < 100; i++) {
        DOCTEST_REQUIRE_NOTHROW(engine.step(1));
        most_overlaps_after = std::max(most_overlaps_after, engine.getLinkOverlapCount(tolerance));
        highest_speed_after = std::max(highest_speed_after, engine.getMaxLinkSpeed());
    }
    INFO("overlaps " << overlaps_before << " -> at most " << most_overlaps_after << ", at up to " << highest_speed_after << " m/s");
    DOCTEST_CHECK(most_overlaps_after * 3 <= overlaps_before);
    DOCTEST_CHECK(highest_speed_after < 10.f);
}

DOCTEST_TEST_CASE("PlantPhysics - divided leaves keep their grown shape under gravity, bend when pushed, and recover") {
    Context context;
    context.seedRandomGenerator(7);
    PlantArchitecture plantarchitecture(&context);
    plantarchitecture.disableMessages();
    plantarchitecture.loadPlantModelFromLibrary("tomato");
    const uint plantID = plantarchitecture.buildPlantInstanceFromLibrary(make_vec3(0, 0, 0), 40);

    USDExportParameters plant_physics;
    plant_physics.leaf_segments = 3;
    plant_physics.leaf_bending_stiffness = 2e-4f;
    plant_physics.petiole_elastic_modulus = 1e8f;
    // Soft petioles would otherwise sway for several seconds
    plant_physics.damping_ratio = 0.5f;
    PlantPhysicsParameters params;
    params.rigid_internodes = true;

    const std::vector<uint> leaves = plantarchitecture.getPlantLeafObjectIDs(plantID);
    // The largest leaflet, and its vertex farthest from its base
    const std::vector<float> areas = plantarchitecture.getPlantLeafAreas(plantID);
    const size_t largest = std::max_element(areas.begin(), areas.end()) - areas.begin();
    const uint leaf_objID = leaves.at(largest);
    const vec3 leaf_base = plantarchitecture.getPlantLeafBases(plantID).at(largest);

    // Without the preload that carries the weight of the petioles, the plant sags
    float sag[2];
    for (bool preload: {false, true}) {
        plant_physics.gravity_preload = preload;
        const PlantArticulation articulation = plantarchitecture.getPlantArticulation(plantID, plant_physics);
        const std::vector<vec3> rest = context.getPolymeshObjectVertices(leaf_objID);
        size_t tip = 0;
        for (size_t v = 0; v < rest.size(); v++) {
            if ((rest[v] - leaf_base).magnitude() > (rest[tip] - leaf_base).magnitude()) {
                tip = v;
            }
        }
        std::vector<uint> segments;
        for (uint i = 0; i < articulation.links.size(); i++) {
            if (articulation.links[i].source_objID == leaf_objID) {
                segments.push_back(i);
            }
        }
        DOCTEST_REQUIRE(segments.size() == 3);

        PhysicsEngine engine(&context);
        const uint plant = addPlantToPhysicsEngine(engine, context, plantarchitecture, plantID, plant_physics, params);
        engine.initialize();
        const mjModel *model = engine.getMuJoCoModel();
        const uint steps_per_second = static_cast<uint>(std::lround(1.0 / model->opt.timestep));
        engine.step(2 * steps_per_second);
        engine.updateContextGeometry();
        sag[preload] = (context.getPolymeshObjectVertices(leaf_objID)[tip] - rest[tip]).magnitude();

        if (preload) {
            // Push on the outer segment with a small fraction of a newton, then let go
            const float length = (rest[tip] - leaf_base).magnitude();
            mjData *data = engine.getMuJoCoData();
            const int body = engine.getLinkBodyID(plant, segments.back());
            DOCTEST_CHECK(model->jnt_type[model->body_jntadr[body]] == mjJNT_HINGE);
            const mjtNum *R = data->xmat + 9 * body;
            for (int k = 0; k < 3; k++) {
                data->xfrc_applied[6 * body + k] = -0.005 * R[3 * k + 2];
            }
            engine.step(steps_per_second);
            engine.updateContextGeometry();
            const float pushed = (context.getPolymeshObjectVertices(leaf_objID)[tip] - rest[tip]).magnitude();
            // The blade bends within itself, and not only at its base
            const double blade_bend = std::abs(data->qpos[model->jnt_qposadr[model->body_jntadr[body]]]) + std::abs(data->qpos[model->jnt_qposadr[model->body_jntadr[engine.getLinkBodyID(plant, segments[1])]]]);
            DOCTEST_CHECK(pushed > 0.1f * length);
            DOCTEST_CHECK(blade_bend > 0.05);

            for (int k = 0; k < 3; k++) {
                data->xfrc_applied[6 * body + k] = 0;
            }
            engine.step(2 * steps_per_second);
            engine.updateContextGeometry();
            DOCTEST_CHECK((context.getPolymeshObjectVertices(leaf_objID)[tip] - rest[tip]).magnitude() < 0.02f * length);
        }
        // Put the leaf back for the next pass
        context.setPolymeshObjectVertices(leaf_objID, rest);
    }
    DOCTEST_CHECK(sag[1] < 5e-4f);
    DOCTEST_CHECK(sag[0] > 5.f * sag[1]);
}

DOCTEST_TEST_CASE("PlantPhysics - plants with leaves that have only just emerged compile and settle") {
    // The youngest leaves are a fraction of a millimeter long and weigh next to nothing
    for (const std::string plant_model: {"tomato", "bean", "strawberry"}) {
        for (float age: {6.f, 21.f}) {
            for (bool divided: {false, true}) {
                DOCTEST_CAPTURE(plant_model);
                DOCTEST_CAPTURE(age);
                DOCTEST_CAPTURE(divided);
                Context context;
                context.seedRandomGenerator(3);
                PlantArchitecture plantarchitecture(&context);
                plantarchitecture.disableMessages();
                plantarchitecture.loadPlantModelFromLibrary(plant_model);
                const uint plantID = plantarchitecture.buildPlantInstanceFromLibrary(make_vec3(0, 0, 0), age);
                USDExportParameters plant_physics;
                if (divided) {
                    plant_physics.leaf_segments = 3;
                    plant_physics.leaf_bending_stiffness = 2e-4f;
                    plant_physics.petiole_elastic_modulus = 1e8f;
                    plant_physics.gravity_preload = true;
                }
                PhysicsEngine engine(&context);
                engine.disableMessages();
                addPlantToPhysicsEngine(engine, context, plantarchitecture, plantID, plant_physics);
                DOCTEST_REQUIRE_NOTHROW(engine.initialize());
                DOCTEST_REQUIRE_NOTHROW(engine.step(300));
                DOCTEST_CHECK(engine.getMaxLinkSpeed() < 0.5f);
            }
        }
    }
}

DOCTEST_TEST_CASE("PlantPhysics - divided leaves collide with the plant without diverging") {
    for (const std::string plant_model: {"cherrytomato", "strawberry"}) {
        DOCTEST_CAPTURE(plant_model);
        Context context;
        context.seedRandomGenerator(8);
        PlantArchitecture plantarchitecture(&context);
        plantarchitecture.disableMessages();
        plantarchitecture.loadPlantModelFromLibrary(plant_model);
        const uint plantID = plantarchitecture.buildPlantInstanceFromLibrary(make_vec3(0, 0, 0), plant_model == "strawberry" ? 60 : 120);

        USDExportParameters plant_physics;
        plant_physics.leaf_segments = 3;
        plant_physics.leaf_bending_stiffness = 5e-4f;
        plant_physics.petiole_elastic_modulus = 1e8f;
        plant_physics.gravity_preload = true;
        PlantPhysicsParameters params;
        params.rigid_internodes = true;
        PhysicsEngine engine(&context);
        const uint plant = addPlantToPhysicsEngine(engine, context, plantarchitecture, plantID, plant_physics, params);
        PhysicsEngineParameters engine_params;
        engine_params.articulation_collisions = true;
        engine.initialize(engine_params);

        // Segments of one leaf never touch each other
        const PlantArticulation articulation = plantarchitecture.getPlantArticulation(plantID, plant_physics);
        std::map<int, uint> leaf_of_body;
        for (uint i = 0; i < articulation.links.size(); i++) {
            if (articulation.links[i].type == ARTICULATION_LINK_LEAF) {
                leaf_of_body[engine.getLinkBodyID(plant, i)] = articulation.links[i].source_objID;
            }
        }
        const mjModel *model = engine.getMuJoCoModel();
        const mjData *data = engine.getMuJoCoData();
        uint contacts_within_a_leaf = 0;
        DOCTEST_REQUIRE_NOTHROW(engine.step(300));
        double fastest = 0;
        for (int step = 0; step < 200; step++) {
            DOCTEST_REQUIRE_NOTHROW(engine.step(1));
            for (int c = 0; c < data->ncon; c++) {
                const auto leaf_0 = leaf_of_body.find(model->geom_bodyid[data->contact[c].geom[0]]);
                const auto leaf_1 = leaf_of_body.find(model->geom_bodyid[data->contact[c].geom[1]]);
                if (leaf_0 != leaf_of_body.end() && leaf_1 != leaf_of_body.end() && leaf_0->second == leaf_1->second) {
                    contacts_within_a_leaf++;
                }
            }
            for (const auto &[body, objID]: leaf_of_body) {
                mjtNum velocity[6];
                mj_objectVelocity(model, data, mjOBJ_BODY, body, velocity, 0);
                fastest = std::max(fastest, mju_norm3(velocity + 3));
            }
        }
        DOCTEST_CHECK(contacts_within_a_leaf == 0);
        DOCTEST_CHECK(fastest < 10.0);
    }
}

DOCTEST_TEST_CASE("PlantPhysics - rigid internodes hold the stems still") {
    Context context;
    PlantArchitecture plantarchitecture(&context);
    uint plantID = buildTestPlant(context, plantarchitecture);
    PlantArticulation articulation = plantarchitecture.getPlantArticulation(plantID);

    // Largest motion of the internode links after sagging under gravity
    auto internodeSag = [&](bool rigid_internodes) {
        PlantPhysicsParameters plant_params;
        plant_params.rigid_internodes = rigid_internodes;
        PhysicsEngine engine(&context);
        engine.disableMessages();
        uint articulationID = addPlantToPhysicsEngine(engine, context, plantarchitecture, plantID, USDExportParameters(), plant_params);
        engine.initialize();
        engine.step(250);
        float max_motion = 0.f;
        for (uint i = 0; i < articulation.links.size(); i++) {
            if (articulation.links[i].type == ARTICULATION_LINK_INTERNODE) {
                max_motion = std::max(max_motion, (engine.getLinkPosition(articulationID, i) - articulation.links[i].position).magnitude());
            }
        }
        return max_motion;
    };

    float flexible_sag = internodeSag(false);
    float rigid_sag = internodeSag(true);
    INFO("internode sag: flexible " << 1000.f * flexible_sag << " mm, rigid " << 1000.f * rigid_sag << " mm");
    DOCTEST_CHECK(flexible_sag > 2e-4f);
    DOCTEST_CHECK(rigid_sag < 1e-5f);
}

DOCTEST_TEST_CASE("PlantPhysics - listed internodes stay flexible when the others are rigid") {
    Context context;
    context.seedRandomGenerator(3);
    PlantArchitecture plantarchitecture(&context);
    uint plantID = buildTestPlant(context, plantarchitecture);
    const PlantArticulation articulation = plantarchitecture.getPlantArticulation(plantID);

    // The top internode segment, and its parent, which is a stem joint with something to bend
    uint top_link = 0;
    float top = -1.f;
    for (uint i = 0; i < articulation.links.size(); i++) {
        const PlantArticulationLink &link = articulation.links[i];
        if (link.type == ARTICULATION_LINK_INTERNODE && link.parent_index >= 0 && link.position.z > top) {
            top = link.position.z;
            top_link = i;
        }
    }

    auto modelSize = [&](const std::vector<uint> &flexible_links) {
        PlantPhysicsParameters params;
        params.rigid_internodes = true;
        params.leaf_collisions = false;
        params.flexible_links = flexible_links;
        PhysicsEngine engine(&context);
        engine.disableMessages();
        uint articulationID = addPlantToPhysicsEngine(engine, context, plantarchitecture, plantID, USDExportParameters(), params);
        engine.initialize();
        engine.step(250);
        return std::make_pair(static_cast<int>(engine.getMuJoCoModel()->nv), (engine.getLinkPosition(articulationID, top_link) - articulation.links[top_link].position).magnitude());
    };

    const auto [rigid_dof, rigid_sag] = modelSize({});
    const auto [flexible_dof, flexible_sag] = modelSize({top_link});

    // One ball joint more, and that link now moves when it did not before
    DOCTEST_CHECK(flexible_dof == rigid_dof + 3);
    DOCTEST_CHECK(flexible_sag > rigid_sag);

    PlantPhysicsParameters params;
    params.flexible_links = {static_cast<uint>(articulation.links.size())};
    PhysicsEngine engine(&context);
    engine.disableMessages();
    DOCTEST_CHECK_THROWS(addPlantToPhysicsEngine(engine, context, plantarchitecture, plantID, USDExportParameters(), params));
}

DOCTEST_TEST_CASE("PlantPhysics - the stiffness of chosen joints is scaled, together with their damping and armature") {
    Context context;
    context.seedRandomGenerator(3);
    PlantArchitecture plantarchitecture(&context);
    uint plantID = buildTestPlant(context, plantarchitecture);
    const PlantArticulation articulation = plantarchitecture.getPlantArticulation(plantID);

    std::vector<uint> internodes;
    for (uint i = 0; i < articulation.links.size(); i++) {
        if (articulation.links[i].type == ARTICULATION_LINK_INTERNODE && articulation.links[i].parent_index >= 0) {
            internodes.push_back(i);
        }
    }
    DOCTEST_REQUIRE(internodes.size() >= 2);
    const uint flexible = internodes.back();
    const uint rigid = internodes.front();

    // Stiffness, damping, and armature of the flexible link's joint
    auto jointOf = [&](const std::vector<uint> &scaled_links, const std::vector<float> &scales) {
        PlantPhysicsParameters params;
        params.rigid_internodes = true;
        params.leaf_collisions = false;
        params.apply_joint_armature = true;
        params.flexible_links = {flexible};
        params.stiffness_scaled_links = scaled_links;
        params.stiffness_scales = scales;
        PhysicsEngine engine(&context);
        engine.disableMessages();
        uint articulationID = addPlantToPhysicsEngine(engine, context, plantarchitecture, plantID, USDExportParameters(), params);
        engine.initialize();
        const mjModel *model = engine.getMuJoCoModel();
        const int body = engine.getLinkBodyID(articulationID, flexible);
        const int dof = model->jnt_dofadr[model->body_jntadr[body]];
        return std::make_tuple(double(model->jnt_stiffness[model->body_jntadr[body]]), double(model->dof_damping[dof]), double(model->dof_armature[dof]));
    };

    const auto [k1, d1, a1] = jointOf({}, {});
    const auto [k4, d4, a4] = jointOf({flexible}, {0.25f});
    DOCTEST_REQUIRE(k1 > 0.0);
    DOCTEST_CHECK(k4 == doctest::Approx(0.25 * k1).epsilon(1e-5));
    DOCTEST_CHECK(d4 == doctest::Approx(0.25 * d1).epsilon(1e-5));
    DOCTEST_CHECK(a4 == doctest::Approx(0.25 * a1).epsilon(1e-5));

    // A link without a joint of its own, a missing link, a mismatched list, or a scale that is not positive are errors
    auto fails = [&](const std::vector<uint> &scaled_links, const std::vector<float> &scales) {
        PlantPhysicsParameters params;
        params.rigid_internodes = true;
        params.leaf_collisions = false;
        params.flexible_links = {flexible};
        params.stiffness_scaled_links = scaled_links;
        params.stiffness_scales = scales;
        PhysicsEngine engine(&context);
        engine.disableMessages();
        bool threw = false;
        try {
            addPlantToPhysicsEngine(engine, context, plantarchitecture, plantID, USDExportParameters(), params);
        } catch (const std::exception &) {
            threw = true;
        }
        return threw;
    };
    DOCTEST_CHECK(fails({rigid}, {0.5f}));
    DOCTEST_CHECK(fails({static_cast<uint>(articulation.links.size())}, {0.5f}));
    DOCTEST_CHECK(fails({flexible}, {}));
    DOCTEST_CHECK(fails({flexible}, {0.f}));
    DOCTEST_CHECK(!fails({flexible}, {2.f}));
}

DOCTEST_TEST_CASE("PlantPhysics - a modulus of rupture gives each flexible internode the rupture moment of its section") {
    Context context;
    context.seedRandomGenerator(3);
    PlantArchitecture plantarchitecture(&context);
    uint plantID = buildTestPlant(context, plantarchitecture);
    const PlantArticulation articulation = plantarchitecture.getPlantArticulation(plantID);
    std::vector<uint> internodes;
    for (uint i = 0; i < articulation.links.size(); i++) {
        if (articulation.links[i].type == ARTICULATION_LINK_INTERNODE && articulation.links[i].parent_index >= 0) {
            internodes.push_back(i);
        }
    }
    DOCTEST_REQUIRE(internodes.size() >= 2);
    const uint flexible = internodes.back();
    const uint rigid = internodes.front();

    auto ruptureMoments = [&](float modulus_of_rupture) {
        PlantPhysicsParameters params;
        params.rigid_internodes = true;
        params.leaf_collisions = false;
        params.flexible_links = {flexible};
        params.modulus_of_rupture = modulus_of_rupture;
        PhysicsEngine engine(&context);
        engine.disableMessages();
        uint articulationID = addPlantToPhysicsEngine(engine, context, plantarchitecture, plantID, USDExportParameters(), params);
        return std::make_pair(engine.getLinkRuptureMoment(articulationID, flexible), engine.getLinkRuptureMoment(articulationID, rigid));
    };
    // sigma pi r^3 / 4 for a solid circular section; welded internodes have no joint to break
    const float r = articulation.links[flexible].radius;
    const auto [flexible_moment, rigid_moment] = ruptureMoments(50e6f);
    DOCTEST_CHECK(flexible_moment == doctest::Approx(50e6f * float(M_PI) * r * r * r / 4.f).epsilon(1e-5));
    DOCTEST_CHECK(rigid_moment == 0.f);
    // The default is wood that does not break
    DOCTEST_CHECK(ruptureMoments(0.f).first == 0.f);
    DOCTEST_CHECK_THROWS(ruptureMoments(-1.f));
}

DOCTEST_TEST_CASE("PlantPhysics - rigid leaves have no joints of their own, and follow the wood") {
    Context context;
    context.seedRandomGenerator(3);
    PlantArchitecture plantarchitecture(&context);
    uint plantID = buildTestPlant(context, plantarchitecture);
    const PlantArticulation articulation = plantarchitecture.getPlantArticulation(plantID);

    // The relative position of each leaf and its parent, in the rest pose and after sagging
    auto simulate = [&](bool rigid_leaves) {
        PlantPhysicsParameters params;
        params.leaf_collisions = false;
        params.rigid_leaves = rigid_leaves;
        PhysicsEngine engine(&context);
        engine.disableMessages();
        uint articulationID = addPlantToPhysicsEngine(engine, context, plantarchitecture, plantID, USDExportParameters(), params);
        engine.initialize();
        engine.step(250);
        float largest_leaf_motion_in_world = 0.f;
        float largest_change_from_parent = 0.f;
        for (uint i = 0; i < articulation.links.size(); i++) {
            const PlantArticulationLink &link = articulation.links[i];
            if (link.type != ARTICULATION_LINK_LEAF) {
                continue;
            }
            const vec3 position = engine.getLinkPosition(articulationID, i);
            const vec3 parent_position = engine.getLinkPosition(articulationID, static_cast<uint>(link.parent_index));
            largest_leaf_motion_in_world = std::max(largest_leaf_motion_in_world, (position - link.position).magnitude());
            const float rest_distance = (link.position - articulation.links[link.parent_index].position).magnitude();
            largest_change_from_parent = std::max(largest_change_from_parent, std::abs((position - parent_position).magnitude() - rest_distance));
        }
        return std::make_tuple(static_cast<int>(engine.getMuJoCoModel()->nv), largest_leaf_motion_in_world, largest_change_from_parent);
    };

    const auto [flexible_dof, flexible_motion, unused_change] = simulate(false);
    static_cast<void>(unused_change);
    const auto [rigid_dof, rigid_motion, rigid_change] = simulate(true);

    int leaf_and_petiole_joints = 0;
    for (const PlantArticulationLink &link: articulation.links) {
        if (link.type == ARTICULATION_LINK_LEAF || link.type == ARTICULATION_LINK_PETIOLE) {
            leaf_and_petiole_joints++;
        }
    }
    DOCTEST_REQUIRE(leaf_and_petiole_joints > 0);
    // A ball joint has three degrees of freedom
    DOCTEST_CHECK(flexible_dof - rigid_dof == 3 * leaf_and_petiole_joints);
    // The stem is still flexible, so the leaves still move with it, but each keeps its place on what it grows from
    DOCTEST_CHECK(rigid_motion > 1e-4f);
    DOCTEST_CHECK(rigid_change < 1e-5f);
    DOCTEST_CHECK(flexible_motion > 0.f);
}

DOCTEST_TEST_CASE("PlantPhysics - links are labeled by organ, and a contact sensor reports them by label") {
    Context context;
    PlantArchitecture plantarchitecture(&context);
    uint plantID = buildTestPlant(context, plantarchitecture);
    const PlantArticulation articulation = plantarchitecture.getPlantArticulation(plantID);

    DOCTEST_CHECK(plantLinkLabel(ARTICULATION_LINK_INTERNODE) == "wood");
    DOCTEST_CHECK(plantLinkLabel(ARTICULATION_LINK_FRUIT) == "fruit");
    DOCTEST_CHECK(plantLinkLabel(ARTICULATION_LINK_LEAF) == "leaf");

    PhysicsEngine engine(&context);
    engine.disableMessages();
    uint articulationID = addPlantToPhysicsEngine(engine, context, plantarchitecture, plantID);
    engine.addModelFile(writeHingedArmFile(), "a/", make_vec3(2, 2, 0));
    engine.initialize();
    std::filesystem::remove("physicsengine_test_hinged_arm.urdf");

    std::set<std::string> labels;
    for (uint i = 0; i < articulation.links.size(); i++) {
        DOCTEST_CHECK(engine.getLinkLabel(articulationID, i) == plantLinkLabel(articulation.links[i].type));
        labels.insert(engine.getLinkLabel(articulationID, i));
    }
    DOCTEST_CHECK(labels.count("wood") == 1);
    DOCTEST_CHECK(labels.count("leaf") == 1);

    ContactSensor sensor(&engine, "a/base");
    const std::vector<std::string> &partners = sensor.getPartnerNames();
    for (const std::string &label: labels) {
        DOCTEST_CHECK(std::find(partners.begin(), partners.end(), label) != partners.end());
    }
    // Every link has a label, so none is reported as an unlabeled articulation
    DOCTEST_CHECK(std::find(partners.begin(), partners.end(), "articulation") == partners.end());
}

DOCTEST_TEST_CASE("PlantPhysics - the nearest organ to a point is found among organs of one type at rest") {
    Context context;
    PlantArchitecture plantarchitecture(&context);
    uint plantID = buildTestPlant(context, plantarchitecture);
    const PlantArticulation articulation = plantarchitecture.getPlantArticulation(plantID);
    NearestPlantOrgan nearest_wood(articulation, ARTICULATION_LINK_INTERNODE);

    // On the axis of an internode, the point is inside that internode by its radius
    uint probe_link = 0;
    for (uint i = 0; i < articulation.links.size(); i++) {
        if (articulation.links[i].type == ARTICULATION_LINK_INTERNODE && articulation.links[i].radius > articulation.links[probe_link].radius) {
            probe_link = i;
        }
    }
    const PlantArticulationLink &probe = articulation.links[probe_link];
    const NearestPlantOrganResult inside = nearest_wood.find(probe.position);
    DOCTEST_CHECK(inside.surface_distance == doctest::Approx(-probe.radius).epsilon(1e-3));
    DOCTEST_CHECK(inside.axis_offset.magnitude() < 1e-5f);
    DOCTEST_CHECK(articulation.links[inside.link_index].type == ARTICULATION_LINK_INTERNODE);

    // Away from the plant, the nearest internode is the one a search of every internode finds, and the offset reaches its axis
    const vec3 point = make_vec3(0.3f, -0.2f, 0.25f);
    const NearestPlantOrganResult found = nearest_wood.find(point);
    float best = std::numeric_limits<float>::max();
    for (const PlantArticulationLink &link: articulation.links) {
        if (link.type != ARTICULATION_LINK_INTERNODE) {
            continue;
        }
        const vec3 axis = make_vec3(2.f * (link.qx * link.qz + link.qw * link.qy), 2.f * (link.qy * link.qz - link.qw * link.qx), 1.f - 2.f * (link.qx * link.qx + link.qy * link.qy));
        const vec3 start = link.position - link.half_length * axis;
        const float t = std::clamp((point - start) * axis, 0.f, 2.f * link.half_length);
        best = std::min(best, (start + t * axis - point).magnitude() - link.radius);
    }
    DOCTEST_CHECK(found.surface_distance == doctest::Approx(best).epsilon(1e-4));
    DOCTEST_CHECK(found.surface_distance > 0.f);
    DOCTEST_CHECK(found.axis_offset.magnitude() - articulation.links[found.link_index].radius == doctest::Approx(found.surface_distance).epsilon(1e-4));

    DOCTEST_CHECK_THROWS(NearestPlantOrgan(articulation, ARTICULATION_LINK_LEAF));
    PlantArticulation no_wood;
    DOCTEST_CHECK_THROWS(NearestPlantOrgan(no_wood, ARTICULATION_LINK_INTERNODE));
}

DOCTEST_TEST_CASE("PlantPhysics - the nearest organ is found where the simulated plant is now") {
    // A two-internode "plant": a short stub fixed at the pivot, and a horizontal rod on a free ball joint that swings down under gravity
    const float c45 = std::sqrt(0.5f);
    PlantArticulation plant;
    PlantArticulationLink stub;
    stub.name = "stub";
    stub.position = make_vec3(0, 0, 1);
    stub.radius = 0.005f;
    stub.half_length = 0.005f;
    PlantArticulationLink rod;
    rod.name = "rod";
    rod.parent_index = 0;
    rod.position = make_vec3(0.1f, 0, 1);
    rod.qw = c45; // its axis (local z) along world x
    rod.qy = c45;
    rod.radius = 0.01f;
    rod.half_length = 0.1f;
    plant.links = {stub, rod};

    PhysicsArticulation simulated;
    simulated.name = "plant";
    PhysicsLink pivot;
    pivot.name = "stub";
    pivot.position = stub.position;
    pivot.mass = 0.01f;
    pivot.inertia_diagonal = make_vec3(1e-6f, 1e-6f, 1e-6f);
    PhysicsLink arm;
    arm.name = "rod";
    arm.parent_index = 0;
    arm.position = rod.position;
    arm.qw = rod.qw;
    arm.qy = rod.qy;
    arm.mass = 0.1f;
    arm.inertia_diagonal = make_vec3(3.3e-4f, 3.3e-4f, 5e-6f);
    arm.joint_type = PHYSICS_JOINT_BALL;
    simulated.links = {pivot, arm};

    Context context;
    PhysicsEngine engine(&context);
    engine.disableMessages();
    uint articulationID = engine.addArticulation(simulated);
    engine.initialize();
    engine.step(100);

    const vec3 now = engine.getLinkPosition(articulationID, 1);
    DOCTEST_REQUIRE((now - rod.position).magnitude() > 0.03f);

    // A point fixed to the rod, given in its rest pose, moves with it, keeping its distance from the rod's center
    DOCTEST_CHECK((engine.getLinkPointPosition(articulationID, 1, rod.position) - now).magnitude() < 1e-5f);
    const vec3 rest_offset = make_vec3(0.05f, 0.f, 0.02f);
    DOCTEST_CHECK((engine.getLinkPointPosition(articulationID, 1, rod.position + rest_offset) - now).magnitude() == doctest::Approx(rest_offset.magnitude()).epsilon(1e-4));
    // The pivot does not move: its own points stay where they were
    DOCTEST_CHECK((engine.getLinkPointPosition(articulationID, 0, stub.position) - stub.position).magnitude() < 1e-5f);

    // At the rod's center now: the live search finds it with the point inside it by its radius; the search of the rest shape does not
    NearestPlantOrgan nearest_wood(plant, ARTICULATION_LINK_INTERNODE);
    const NearestPlantOrganResult live = nearest_wood.find(now, engine, articulationID);
    DOCTEST_CHECK(live.link_index == 1);
    DOCTEST_CHECK(live.surface_distance == doctest::Approx(-rod.radius).epsilon(1e-3));
    DOCTEST_CHECK(live.axis_offset.magnitude() < 1e-4f);
    const NearestPlantOrganResult at_rest = nearest_wood.find(now);
    DOCTEST_CHECK(at_rest.surface_distance > 0.01f);

    DOCTEST_CHECK_THROWS(static_cast<void>(engine.getLinkPointPosition(articulationID, 2, now)));
    DOCTEST_CHECK_THROWS(static_cast<void>(nearest_wood.find(now, engine, articulationID + 1)));
}

DOCTEST_TEST_CASE("PlantPhysics - organs are found in a box, and the internodes that carry an organ are found toward the root") {
    Context context;
    PlantArchitecture plantarchitecture(&context);
    uint plantID = buildTestPlant(context, plantarchitecture);
    const PlantArticulation articulation = plantarchitecture.getPlantArticulation(plantID);
    const float unbounded = std::numeric_limits<float>::infinity();

    // An unbounded box holds every leaf; one bounded in height only those in that band
    const std::vector<uint> leaves = findPlantLinksInBox(articulation, ARTICULATION_LINK_LEAF, make_vec3(-unbounded, -unbounded, -unbounded), make_vec3(unbounded, unbounded, unbounded));
    const size_t leaf_count = std::count_if(articulation.links.begin(), articulation.links.end(), [](const PlantArticulationLink &link) { return link.type == ARTICULATION_LINK_LEAF; });
    DOCTEST_REQUIRE(leaves.size() == leaf_count);
    DOCTEST_REQUIRE(leaf_count > 2);
    float top = -unbounded;
    for (uint leaf: leaves) {
        top = std::max(top, articulation.links[leaf].position.z);
    }
    const std::vector<uint> high_leaves = findPlantLinksInBox(articulation, ARTICULATION_LINK_LEAF, make_vec3(-unbounded, -unbounded, 0.5f * top), make_vec3(unbounded, unbounded, unbounded));
    DOCTEST_CHECK_FALSE(high_leaves.empty());
    DOCTEST_CHECK(high_leaves.size() < leaves.size());
    for (uint leaf: high_leaves) {
        DOCTEST_CHECK(articulation.links[leaf].position.z >= 0.5f * top);
    }
    DOCTEST_CHECK(std::is_sorted(high_leaves.begin(), high_leaves.end()));

    // The internodes carrying the highest leaf: each the ancestor of the one before, none at the root, the first the one bearing the leaf
    const uint highest = *std::max_element(leaves.begin(), leaves.end(), [&](uint a, uint b) { return articulation.links[a].position.z < articulation.links[b].position.z; });
    const uint bearing = findBearingInternode(articulation, highest);
    DOCTEST_CHECK(articulation.links[bearing].type == ARTICULATION_LINK_INTERNODE);
    const std::vector<uint> supporting = findSupportingInternodes(articulation, highest, 3);
    DOCTEST_REQUIRE(supporting.size() == 3);
    DOCTEST_CHECK(supporting.front() == bearing);
    auto isAncestor = [&](uint ancestor, uint link) {
        for (int parent = articulation.links[link].parent_index; parent >= 0; parent = articulation.links[parent].parent_index) {
            if (static_cast<uint>(parent) == ancestor) {
                return true;
            }
        }
        return false;
    };
    for (size_t k = 0; k < supporting.size(); k++) {
        DOCTEST_CHECK(articulation.links[supporting[k]].type == ARTICULATION_LINK_INTERNODE);
        DOCTEST_CHECK(articulation.links[supporting[k]].parent_index >= 0);
        if (k > 0) {
            DOCTEST_CHECK(isAncestor(supporting[k], supporting[k - 1]));
        }
    }
    // Asking for more than there are returns all of them but the root
    const std::vector<uint> all_supporting = findSupportingInternodes(articulation, highest, 100000);
    for (uint link: all_supporting) {
        DOCTEST_CHECK(articulation.links[link].parent_index >= 0);
    }
    DOCTEST_CHECK(all_supporting.size() >= supporting.size());

    // The root has nothing below it
    uint root = 0;
    while (articulation.links[root].parent_index >= 0) {
        root++;
    }
    DOCTEST_CHECK(findSupportingInternodes(articulation, root, 5).empty());
    DOCTEST_CHECK_THROWS(static_cast<void>(findBearingInternode(articulation, root)));
    DOCTEST_CHECK_THROWS(static_cast<void>(findBearingInternode(articulation, static_cast<uint>(articulation.links.size()))));
    DOCTEST_CHECK_THROWS(static_cast<void>(findSupportingInternodes(articulation, static_cast<uint>(articulation.links.size()), 1)));
}

DOCTEST_TEST_CASE("PlantPhysics - misuse is reported") {
    Context context;
    PlantArchitecture plantarchitecture(&context);
    uint plantID = buildTestPlant(context, plantarchitecture);

    PhysicsEngine engine(&context);
    engine.disableMessages();

    PlantPhysicsParameters plant_params;
    plant_params.leaf_collision_shape = "mesh";
    DOCTEST_CHECK_THROWS(addPlantToPhysicsEngine(engine, context, plantarchitecture, plantID, USDExportParameters(), plant_params));
    DOCTEST_CHECK_THROWS(addPlantToPhysicsEngine(engine, context, plantarchitecture, plantID + 100));

    addPlantToPhysicsEngine(engine, context, plantarchitecture, plantID);
    DOCTEST_CHECK_THROWS(addPlantToPhysicsEngine(engine, context, plantarchitecture, plantID));
    engine.initialize();
    DOCTEST_CHECK_THROWS(addPlantToPhysicsEngine(engine, context, plantarchitecture, plantID));
}

#endif // HELIOS_PHYSICS_ENGINE_PLANTS
