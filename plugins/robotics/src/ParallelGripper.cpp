/** \file "ParallelGripper.cpp" A two-finger gripper that grasps round objects such as fruit centred between its fingers.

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

#include "ParallelGripper.h"
#include "SpringHold.h"

#include <algorithm>
#include <mujoco/mujoco.h>

using namespace helios;

namespace {
    vec3 toVec3(const mjtNum *p) {
        return make_vec3(float(p[0]), float(p[1]), float(p[2]));
    }
} // namespace

ParallelGripper::ParallelGripper(Robot *robot, const std::string &body_name, const vec3 &grasp_point, const vec3 &approach_axis, const std::vector<std::string> &finger_joints,
                                 const ParallelGripperParameters &parameters) : robot(robot), grasp_point(grasp_point), approach_axis(approach_axis), finger_joints(finger_joints), parameters(parameters) {
    if (robot == nullptr) {
        helios_runtime_error("ERROR (ParallelGripper): The Robot pointer must not be null.");
    }
    engine = robot->getPhysicsEngine();
    const mjModel *model = engine->getMuJoCoModel();
    if (model == nullptr) {
        helios_runtime_error("ERROR (ParallelGripper): The simulation has not been initialized. Create the gripper after PhysicsEngine::initialize().");
    }
    body_ID = mj_name2id(model, mjOBJ_BODY, (robot->getName() + "/" + body_name).c_str());
    if (body_ID < 0) {
        helios_runtime_error("ERROR (ParallelGripper): Body " + body_name + " is not in the model of robot " + robot->getName() + ".");
    }
    if (approach_axis.magnitude() < 1e-6f) {
        helios_runtime_error("ERROR (ParallelGripper): The approach axis must not be a zero vector.");
    }
    this->approach_axis.normalize();
    const std::vector<std::string> servo_joints = robot->getJointNames();
    for (const std::string &finger: finger_joints) {
        if (std::find(servo_joints.begin(), servo_joints.end(), finger) == servo_joints.end()) {
            helios_runtime_error("ERROR (ParallelGripper): Finger joint " + finger + " is not a servo-driven joint of robot " + robot->getName() + ". Drive it with Robot::addJointServo() before PhysicsEngine::initialize().");
        }
    }
    const ParallelGripperParameters &p = parameters;
    if (!(p.capture_radius > 0.f) || !(p.open_position >= 0.f) || !(p.stiffness > 0.f) || !(p.damping >= 0.f) || !(p.ramp_seconds >= 0.f) || !(p.slip_force > 0.f) || !(p.slip_moment > 0.f)) {
        helios_runtime_error("ERROR (ParallelGripper): The capture radius, stiffness, and slip limits must be positive, and the open position, damping, and ramp time must not be negative.");
    }
    prepareInstances();
}

void ParallelGripper::prepareInstances() {
    instances.resize(std::max(instances.size(), static_cast<size_t>(engine->getInstanceCount())));
}

const ParallelGripper::InstanceState &ParallelGripper::state(uint instance, const std::string &method) const {
    if (instance >= instances.size()) {
        if (instance < engine->getInstanceCount()) {
            helios_runtime_error("ERROR (ParallelGripper::" + method + "): Instance " + std::to_string(instance) + " was created after the gripper. Call prepareInstances() after creating instances.");
        }
        helios_runtime_error("ERROR (ParallelGripper::" + method + "): Instance " + std::to_string(instance) + " does not exist.");
    }
    return instances[instance];
}

ParallelGripper::InstanceState &ParallelGripper::state(uint instance, const std::string &method) {
    return const_cast<InstanceState &>(static_cast<const ParallelGripper *>(this)->state(instance, method));
}

const ParallelGripper::InstanceState &ParallelGripper::targetState(uint instance, const std::string &method) const {
    const InstanceState &gripper = state(instance, method);
    if (gripper.target_body_ID < 0) {
        helios_runtime_error("ERROR (ParallelGripper::" + method + "): Instance " + std::to_string(instance) + " has no target. Call setTarget() first.");
    }
    return gripper;
}

void ParallelGripper::clearAppliedForces(const InstanceState &gripper, uint instance) {
    robotics_internal::clearSpringHold(engine->getMuJoCoData(instance), body_ID, gripper.target_body_ID);
}

void ParallelGripper::resetInstance(uint instance) {
    InstanceState &gripper = state(instance, "resetInstance");
    clearAppliedForces(gripper, instance);
    const int target_body_ID = gripper.target_body_ID;
    const float target_radius = gripper.target_radius;
    gripper = InstanceState();
    gripper.target_body_ID = target_body_ID;
    gripper.target_radius = target_radius;
}

void ParallelGripper::setTarget(uint articulationID, uint link_index, uint instance) {
    InstanceState &gripper = state(instance, "setTarget");
    // The grip pulls on the target's body, so the target must be a body of its own rather than part of the body of what it grows on
    if (!engine->hasOwnBody(articulationID, link_index)) {
        helios_runtime_error("ERROR (ParallelGripper::setTarget): Link " + std::to_string(link_index) + " of articulation " + std::to_string(articulationID) +
                             " is welded to its parent and simulated as part of another body, so the gripper cannot pull on it alone. Make it detachable (PHYSICS_JOINT_DETACHABLE, or PlantPhysicsParameters::detachable_links), or give it a ball joint or hinge.");
    }
    const int target_body_ID = engine->getLinkBodyID(articulationID, link_index);
    const mjModel *model = engine->getMuJoCoModel();
    if (model->body_geomnum[target_body_ID] < 1 || model->geom_type[model->body_geomadr[target_body_ID]] != mjGEOM_SPHERE) {
        helios_runtime_error("ERROR (ParallelGripper::setTarget): Link " + std::to_string(link_index) + " of articulation " + std::to_string(articulationID) + " does not have a sphere as its first collision shape, so the gripper cannot grasp it.");
    }
    release(instance);
    gripper.target_body_ID = target_body_ID;
    gripper.target_radius = float(model->geom_size[3 * model->body_geomadr[target_body_ID]]);
}

bool ParallelGripper::grasp(uint instance) {
    InstanceState &gripper = state(instance, "grasp");
    if (gripper.holding) {
        return true;
    }
    if (getTargetDistance(instance) > parameters.capture_radius) {
        return false;
    }
    // Hold the target where it is relative to the hand, as closed fingers would
    const mjData *data = engine->getMuJoCoData(instance);
    mjtNum to_target[3], hand_inverse[4];
    mju_sub3(to_target, data->xipos + 3 * gripper.target_body_ID, data->xpos + 3 * body_ID);
    mju_mulMatTVec3(gripper.hold_center, data->xmat + 9 * body_ID, to_target);
    mju_negQuat(hand_inverse, data->xquat + 4 * body_ID);
    mju_mulQuat(gripper.hold_orientation, hand_inverse, data->xquat + 4 * gripper.target_body_ID);
    gripper.holding = true;
    gripper.slipped = false;
    gripper.grip_seconds = 0.f;
    return true;
}

void ParallelGripper::release(uint instance) {
    InstanceState &gripper = state(instance, "release");
    clearAppliedForces(gripper, instance);
    gripper.holding = false;
}

void ParallelGripper::beforePhysicsStep(uint instance, float dt) {
    applyForces(dt, instance);
}

bool ParallelGripper::afterPhysicsStep(uint instance) {
    InstanceState &gripper = state(instance, "afterPhysicsStep");
    if (!gripper.holding || getGripLoad(instance) <= 1.f) {
        return false;
    }
    release(instance);
    gripper.slipped = true;
    return true;
}

float ParallelGripper::getFingerTarget(uint instance) const {
    const InstanceState &gripper = state(instance, "getFingerTarget");
    return gripper.holding ? std::min(parameters.open_position, gripper.target_radius) : parameters.open_position;
}

void ParallelGripper::applyForces(float dt, uint instance) {
    InstanceState &gripper = state(instance, "applyForces");
    const float finger_target = getFingerTarget(instance);
    for (const std::string &finger: finger_joints) {
        robot->setJointTarget(finger, finger_target, instance);
    }
    clearAppliedForces(gripper, instance);
    gripper.force = 0.f;
    gripper.moment = 0.f;
    gripper.pull = 0.f;
    gripper.force_on_target = make_vec3(0, 0, 0);
    if (!gripper.holding) {
        return;
    }
    const mjModel *model = engine->getMuJoCoModel();
    mjData *data = engine->getMuJoCoData(instance);
    gripper.grip_seconds += dt;
    const float ramp = parameters.ramp_seconds > 0.f ? std::min(1.f, gripper.grip_seconds / parameters.ramp_seconds) : 1.f;
    const robotics_internal::SpringHoldLoad load = robotics_internal::applySpringHold(model, data, body_ID, gripper.target_body_ID, gripper.hold_center, gripper.hold_orientation, parameters.stiffness, parameters.damping, ramp);

    // The load on the grip: the springs' force, and their moment about the grasp point; the pull is the part of the force drawing the target back toward the hand
    const vec3 grasp = getGraspPosition(instance);
    gripper.force = load.force_on_target.magnitude();
    gripper.moment = (load.torque_on_target + cross(load.held - grasp, load.force_on_target)).magnitude();
    gripper.pull = std::max(0.f, -(load.force_on_target * getAxis(instance)));
    gripper.force_on_target = load.force_on_target;
}

bool ParallelGripper::isHolding(uint instance) const {
    return state(instance, "isHolding").holding;
}

bool ParallelGripper::hasSlipped(uint instance) const {
    return state(instance, "hasSlipped").slipped;
}

float ParallelGripper::getGripLoad(uint instance) const {
    const InstanceState &gripper = state(instance, "getGripLoad");
    return std::max(gripper.force / parameters.slip_force, gripper.moment / parameters.slip_moment);
}

float ParallelGripper::getPullForce(uint instance) const {
    return state(instance, "getPullForce").pull;
}

vec3 ParallelGripper::getForceOnTarget(uint instance) const {
    return state(instance, "getForceOnTarget").force_on_target;
}

vec3 ParallelGripper::getGraspPosition(uint instance) const {
    static_cast<void>(state(instance, "getGraspPosition"));
    const mjData *data = engine->getMuJoCoData(instance);
    const mjtNum point[3] = {grasp_point.x, grasp_point.y, grasp_point.z};
    mjtNum rotated[3];
    mju_mulMatVec3(rotated, data->xmat + 9 * body_ID, point);
    const mjtNum *origin = data->xpos + 3 * body_ID;
    return make_vec3(float(origin[0] + rotated[0]), float(origin[1] + rotated[1]), float(origin[2] + rotated[2]));
}

vec3 ParallelGripper::getAxis(uint instance) const {
    static_cast<void>(state(instance, "getAxis"));
    const mjtNum axis[3] = {approach_axis.x, approach_axis.y, approach_axis.z};
    mjtNum rotated[3];
    mju_mulMatVec3(rotated, engine->getMuJoCoData(instance)->xmat + 9 * body_ID, axis);
    return toVec3(rotated);
}

vec3 ParallelGripper::getTargetPosition(uint instance) const {
    const InstanceState &gripper = targetState(instance, "getTargetPosition");
    return toVec3(engine->getMuJoCoData(instance)->xipos + 3 * gripper.target_body_ID);
}

float ParallelGripper::getTargetDistance(uint instance) const {
    return (getTargetPosition(instance) - getGraspPosition(instance)).magnitude();
}

float ParallelGripper::getTargetRadius(uint instance) const {
    return targetState(instance, "getTargetRadius").target_radius;
}

ParallelGripperAction::ParallelGripperAction(ParallelGripper *gripper, bool release_unless_positive) : gripper(gripper), release_unless_positive(release_unless_positive) {
    if (gripper == nullptr) {
        helios_runtime_error("ERROR (ParallelGripperAction): The ParallelGripper pointer must not be null.");
    }
}

void ParallelGripperAction::prepareInstances() {
}

void ParallelGripperAction::resetInstance(uint instance) {
}

uint ParallelGripperAction::getActionSize() const {
    return 1;
}

void ParallelGripperAction::applyAction(const float *action, float dt, uint instance) {
    if (action[0] > 0.f) {
        static_cast<void>(gripper->grasp(instance));
    } else if (release_unless_positive && gripper->isHolding(instance)) {
        gripper->release(instance);
    }
}
