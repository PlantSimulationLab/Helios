/** \file "ParallelGripper.h" A two-finger gripper that grasps round objects such as fruit centred between its fingers.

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

#ifndef HELIOS_PARALLEL_GRIPPER_H
#define HELIOS_PARALLEL_GRIPPER_H

#include "Robot.h"
#include "RobotComponent.h"

//! Properties of a parallel gripper
struct ParallelGripperParameters {
    //! The gripper grasps its target only when the target's center is within this distance in meters of the grasp point, centred between the fingers
    float capture_radius = 0.022f;
    //! Position of each finger joint when open, in meters for a slide (degrees for a hinge): the Franka hand's fingers open to 0.04 m each, an 80 mm opening
    float open_position = 0.04f;
    //! Stiffness in N/m of the springs that hold a grasped target where the fingers have it
    float stiffness = 4000.f;
    //! Damping in N*s/m of the springs that hold a grasped target
    float damping = 40.f;
    //! Time in seconds over which the grip builds up after grasping, as the fingers close
    float ramp_seconds = 0.2f;
    //! Load in N on the grip above which the target slips out of the fingers. Two pads of friction coefficient 0.8 squeezing with the Franka hand's continuous 70 N hold about 110 N.
    float slip_force = 110.f;
    //! Moment in N*m about the grasp point above which the target turns out of the fingers
    float slip_moment = 2.f;
};

//! An ideal two-finger gripper on a robot body, which grasps a spherical target such as a fruit centred between its fingers and holds it where it grasped it
/**
 * The gripper closes its fingers on the target only when the target's center is within ParallelGripperParameters::capture_radius of the grasp point. Springs then hold the target where it was
 * relative to the hand, reacting on the robot, as friction between closed fingers would; the target slips out when the load on the grip passes ParallelGripperParameters::slip_force or
 * slip_moment. This is how OrchardBench models a Franka hand's grasp, rather than resolving friction at the finger pads.
 *
 * The fingers are servo-driven joints of the robot (Robot::addJointServo()), which the gripper drives: open, or closed on a grasped target's radius. It sets their targets before every
 * physics step, so other actions that set every joint's target do not move them.
 *
 * The target of each instance is an articulation link whose first collision shape is a sphere, such as a fruit added by addPlantToPhysicsEngine().
 * Add it to a ControlLoop, which applies the grip before every physics step and lets go of the target when it slips; or call applyForces() before every physics step yourself.
 * Construct it after Robot::initialize(). Different instances can be used at the same time from different threads.
 */
class ParallelGripper : public RobotComponent {
public:
    //! Constructor
    /**
     * \param[in] robot Initialized robot carrying the gripper.
     * \param[in] body_name Name in the robot's model file of the body carrying the fingers, such as the hand.
     * \param[in] grasp_point Point centred between the fingertips in the body's frame, where a grasped target's center belongs.
     * \param[in] approach_axis Direction in the body's frame in which the hand approaches a target, from the hand toward the grasp point.
     * \param[in] finger_joints Names of the robot's servo-driven finger joints, which the gripper opens and closes. May be empty for a gripper without modeled fingers.
     * \param[in] parameters Properties of the gripper.
     */
    ParallelGripper(Robot *robot, const std::string &body_name, const helios::vec3 &grasp_point, const helios::vec3 &approach_axis, const std::vector<std::string> &finger_joints,
                    const ParallelGripperParameters &parameters = ParallelGripperParameters());
    //! Allocate per-instance state for every simulation instance that exists now. Call it after creating instances, before using them from several threads.
    void prepareInstances() override;
    //! Let go of any target and open the fingers, as when an instance is reset. The target is kept.
    /**
     * \param[in] instance ID of the simulation instance.
     */
    void resetInstance(uint instance = 0) override;
    //! Drive the fingers and apply the grip for a physics step (applyForces()). Called by ControlLoop.
    /**
     * \param[in] instance ID of the simulation instance.
     * \param[in] dt Physics time step in seconds.
     */
    void beforePhysicsStep(uint instance, float dt) override;
    //! Let go of the target if the load on the grip in the step was more than it holds. Called by ControlLoop.
    /**
     * \param[in] instance ID of the simulation instance.
     * \return Whether the target slipped out in this step.
     */
    bool afterPhysicsStep(uint instance) override;
    //! Set the object the gripper can grasp, letting go of any held one
    /**
     * \param[in] articulationID ID of the articulation returned by PhysicsEngine::addArticulation().
     * \param[in] link_index Index of a link whose first collision shape is a sphere.
     * \param[in] instance ID of the simulation instance.
     */
    void setTarget(uint articulationID, uint link_index, uint instance = 0);
    //! Close the fingers on the target if its center is within the capture radius of the grasp point. Does nothing if the gripper is already holding it.
    /**
     * \param[in] instance ID of the simulation instance.
     * \return Whether the gripper is holding the target after the call.
     */
    bool grasp(uint instance = 0);
    //! Open the fingers and let go of the target
    /**
     * \param[in] instance ID of the simulation instance.
     */
    void release(uint instance = 0);
    //! Set the finger servo targets, and apply the grip's force and torque to the target and, in reaction, to the robot. Call it before every physics step, holding or not, since it also clears the forces of the last step.
    /**
     * \param[in] dt Physics time step in seconds, over which the grip builds up after grasping.
     * \param[in] instance ID of the simulation instance.
     */
    void applyForces(float dt, uint instance = 0);
    //! Check whether the gripper is holding its target
    /**
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] bool isHolding(uint instance = 0) const;
    //! Check whether the target slipped out of the fingers under load since the instance was reset or the gripper last grasped
    /**
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] bool hasSlipped(uint instance = 0) const;
    //! Get the load on the grip in the last physics step as a fraction of what makes the target slip: the larger of the force over slip_force and the moment over slip_moment
    /**
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] float getGripLoad(uint instance = 0) const;
    //! Get the pull in N on the target toward the hand, against the approach axis, in the last physics step: what pulls a fruit off its stem
    /**
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] float getPullForce(uint instance = 0) const;
    //! Get the force in N of the grip on the target in the last physics step, in the world frame. Zero if the gripper was not holding it in that step.
    /**
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] helios::vec3 getForceOnTarget(uint instance = 0) const;
    //! Get the world position of the grasp point
    /**
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] helios::vec3 getGraspPosition(uint instance = 0) const;
    //! Get the world direction of the approach axis
    /**
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] helios::vec3 getAxis(uint instance = 0) const;
    //! Get the world position of the target's center of mass
    /**
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] helios::vec3 getTargetPosition(uint instance = 0) const;
    //! Get the distance in meters from the grasp point to the target's center. The gripper can grasp when it is within the capture radius.
    /**
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] float getTargetDistance(uint instance = 0) const;
    //! Get the radius in meters of the target's sphere
    /**
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] float getTargetRadius(uint instance = 0) const;
    //! Get the finger joint position the fingers are driven to: open, or closed on the held target's radius (no wider than open)
    /**
     * \param[in] instance ID of the simulation instance.
     */
    [[nodiscard]] float getFingerTarget(uint instance = 0) const;

private:
    struct InstanceState {
        int target_body_ID = -1;
        float target_radius = 0.f;
        bool holding = false;
        bool slipped = false;
        // Where the gripper holds the target, in the hand body's frame: the target's center and orientation
        double hold_center[3] = {0, 0, 0};
        double hold_orientation[4] = {1, 0, 0, 0};
        float grip_seconds = 0.f;
        float force = 0.f; // N on the grip in the last physics step
        float moment = 0.f; // N m about the grasp point in the last physics step
        float pull = 0.f; // N toward the hand in the last physics step
        helios::vec3 force_on_target;
    };
    [[nodiscard]] const InstanceState &state(uint instance, const std::string &method) const;
    [[nodiscard]] InstanceState &state(uint instance, const std::string &method);
    [[nodiscard]] const InstanceState &targetState(uint instance, const std::string &method) const;
    void clearAppliedForces(const InstanceState &gripper, uint instance);
    Robot *robot;
    PhysicsEngine *engine;
    int body_ID = -1;
    helios::vec3 grasp_point;
    helios::vec3 approach_axis;
    std::vector<std::string> finger_joints;
    ParallelGripperParameters parameters;
    std::vector<InstanceState> instances;
};

//! A grasp command for a ParallelGripper, taking one number each control step
/**
 * A positive number closes the gripper on its target if the target is centred between the fingers (ParallelGripper::grasp()). A number that is not positive opens it and lets go, unless the action was
 * made to hold until the target slips or the instance is reset. It keeps no state of its own, so it need not be added to the ControlLoop that runs the gripper.
 */
class ParallelGripperAction : public RobotAction {
public:
    //! Constructor
    /**
     * \param[in] gripper Gripper to command.
     * \param[in] release_unless_positive Let go on a command that is not positive. Otherwise the gripper holds until the target slips or the instance is reset.
     */
    explicit ParallelGripperAction(ParallelGripper *gripper, bool release_unless_positive = true);
    //! Does nothing: the action keeps no state
    void prepareInstances() override;
    //! Does nothing: the action keeps no state
    /**
     * \param[in] instance ID of the simulation instance.
     */
    void resetInstance(uint instance) override;
    //! Get the number of numbers in the action: one, the grasp command
    [[nodiscard]] uint getActionSize() const override;
    //! Grasp if the command is positive, and otherwise let go if the action was made to
    /**
     * \param[in] action The grasp command.
     * \param[in] dt Duration of the control step in seconds, which is not used.
     * \param[in] instance ID of the simulation instance.
     */
    void applyAction(const float *action, float dt, uint instance) override;

private:
    ParallelGripper *gripper;
    bool release_unless_positive;
};

#endif
